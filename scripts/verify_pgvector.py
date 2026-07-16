"""
FinLens — scripts/verify_pgvector.py

Phase 1 pgvector verification script.

What it proves:
  1. The `vector` extension is installed and active in the finlens database.
  2. The `chunks` table exists with the correct schema.
  3. An embedding can be inserted and retrieved.
  4. Exact cosine similarity (operator <=>  with SET enable_indexscan=OFF) works
     correctly — this is the Phase 1 proof and does NOT rely on the IVFFlat
     ANN index (which requires a minimum number of rows to be useful anyway).

Verification passes when:
  - The self-similarity of the inserted vector equals 1.000 (within float
    tolerance) — i.e. the same vector matches itself with distance 0.
  - At least one row is returned by the similarity query.

Usage (from repo root, with docker compose running):
    python scripts/verify_pgvector.py
    # or from ml-service/ directory:
    python ../scripts/verify_pgvector.py

Exit codes:
    0 — all checks passed
    1 — any check failed (error printed to stderr)
"""

from __future__ import annotations

import math
import os
import random
import sys

# psycopg2 + pgvector adapter
try:
    import psycopg2
    from pgvector.psycopg2 import register_vector
except ImportError as exc:
    print(f"[FAIL] Missing dependency: {exc}", file=sys.stderr)
    print("       Run: pip install psycopg2-binary pgvector", file=sys.stderr)
    sys.exit(1)

from dotenv import load_dotenv

# Load .env from ml-service/ if run from there, or from repo root
load_dotenv()
_env_path = os.path.join(os.path.dirname(__file__), "..", "ml-service", ".env")
if os.path.exists(_env_path):
    load_dotenv(_env_path)

# ── Config (defaults match docker-compose.yml) ────────────────────────────────
DB_CONFIG = {
    "host":     os.environ.get("POSTGRES_HOST",     "localhost"),
    "port":     int(os.environ.get("POSTGRES_PORT", "5432")),
    "dbname":   os.environ.get("POSTGRES_DB",       "finlens"),
    "user":     os.environ.get("POSTGRES_USER",     "finlens"),
    "password": os.environ.get("POSTGRES_PASSWORD", "finlens_secret"),
}

EMBEDDING_DIM: int = int(os.environ.get("EMBEDDING_DIMENSION", "1024"))

_PASS = "\033[92m[PASS]\033[0m"
_FAIL = "\033[91m[FAIL]\033[0m"
_INFO = "\033[94m[INFO]\033[0m"


def _run_checks() -> bool:
    """Run all verification checks. Returns True if all pass."""
    all_passed = True

    # ── 1. Connect ────────────────────────────────────────────
    print(f"{_INFO} Connecting to PostgreSQL at {DB_CONFIG['host']}:{DB_CONFIG['port']} …")
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        conn.autocommit = True          # must be set before any query/register call
        register_vector(conn)
        print(f"{_PASS} Connected to database '{DB_CONFIG['dbname']}'")
    except Exception as exc:
        print(f"{_FAIL} Cannot connect: {exc}", file=sys.stderr)
        return False

    cur = conn.cursor()

    # ── 2. pgvector extension installed ──────────────────────
    cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
    row = cur.fetchone()
    if row:
        print(f"{_PASS} pgvector extension installed (version {row[1]})")
    else:
        print(f"{_FAIL} pgvector extension NOT found — was db/init.sql applied?", file=sys.stderr)
        all_passed = False

    # ── 3. chunks table exists ────────────────────────────────
    cur.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'chunks'
        ORDER BY ordinal_position;
        """
    )
    columns = [r[0] for r in cur.fetchall()]
    required = {"id", "filing_id", "company", "section_type", "page_no",
                "embedding", "raw_text", "is_table", "table_json"}
    if required.issubset(set(columns)):
        print(f"{_PASS} 'chunks' table exists with all required columns")
    else:
        missing = required - set(columns)
        print(f"{_FAIL} 'chunks' table missing columns: {missing}", file=sys.stderr)
        all_passed = False

    # ── 4. Insert a synthetic test vector ────────────────────
    # Generate a random unit vector of the configured dimension
    raw = [random.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
    magnitude = math.sqrt(sum(x * x for x in raw))
    unit_vec = [x / magnitude for x in raw]

    TEST_FILING_ID = "__verify_pgvector_test__"
    TEST_TEXT      = "Verification test chunk — safe to delete."

    try:
        cur.execute(
            """
            INSERT INTO chunks (filing_id, company, page_no, embedding, raw_text, is_table)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id;
            """,
            (TEST_FILING_ID, "__test__", 0, unit_vec, TEST_TEXT, False),
        )
        inserted_id = cur.fetchone()[0]
        print(f"{_PASS} Inserted test vector (id={inserted_id}, dim={EMBEDDING_DIM})")
    except Exception as exc:
        print(f"{_FAIL} INSERT failed: {exc}", file=sys.stderr)
        conn.rollback()
        conn.close()
        return False

    # ── 5. Exact cosine-similarity query ─────────────────────
    # Disable index scan to force an EXACT sequential scan — this is the
    # Phase 1 correctness proof, independent of the IVFFlat ANN index.
    # (The ANN index is useful for performance at scale, not for correctness.)
    try:
        # Session-level SET — safe with autocommit (SET LOCAL requires a txn block)
        cur.execute("SET enable_indexscan = OFF;")
        cur.execute("SET enable_bitmapscan = OFF;")
        cur.execute("SET enable_seqscan = ON;")
        cur.execute(
            """
            SELECT id,
                   1 - (embedding <=> %s::vector) AS cosine_similarity
            FROM chunks
            WHERE filing_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 1;
            """,
            (unit_vec, TEST_FILING_ID, unit_vec),
        )
        result = cur.fetchone()
        if result is None:
            print(f"{_FAIL} Similarity query returned no rows", file=sys.stderr)
            all_passed = False
        else:
            result_id, similarity = result
            if abs(similarity - 1.0) < 1e-4:
                print(
                    f"{_PASS} Exact cosine similarity = {similarity:.6f} "
                    f"(self-match, exact sequential scan — ANN index not used)"
                )
            else:
                print(
                    f"{_FAIL} Expected similarity ≈ 1.0 but got {similarity:.6f}",
                    file=sys.stderr,
                )
                all_passed = False
    except Exception as exc:
        print(f"{_FAIL} Similarity query failed: {exc}", file=sys.stderr)
        all_passed = False

    # ── 6. Clean up test row (always, even on failure) ───────
    try:
        cur.execute("DELETE FROM chunks WHERE filing_id = %s;", (TEST_FILING_ID,))
        # autocommit=True — no explicit commit needed
        print(f"{_INFO} Test row cleaned up.")
    except Exception as exc:
        print(f"{_INFO} Cleanup warning: {exc}")

    cur.close()
    conn.close()

    return all_passed


def main() -> None:
    print("\n-- FinLens pgvector Verification ------------------------------")
    passed = _run_checks()
    print("----------------------------------------------------------------")
    if passed:
        print(f"{_PASS} All checks passed -- pgvector is working correctly.\n")
        sys.exit(0)
    else:
        print(f"{_FAIL} One or more checks failed. See errors above.\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
