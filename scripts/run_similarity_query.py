# -*- coding: utf-8 -*-
"""
FinLens — scripts/run_similarity_query.py

Phase 1 smoke test: embed a natural-language query and run a pgvector
cosine-similarity search against the chunks table.

This is a raw retrieval probe — no agents, no LLM generation.
Output is printed to stdout and can be piped to a file for README evidence.

Usage (from repo root, venv active):
    # Run from ml-service/ so that package imports resolve correctly:
    cd ml-service
    python ../scripts/run_similarity_query.py --query "risk factors"
    python ../scripts/run_similarity_query.py --query "long-term debt" --top-k 5 --company "Apple Inc."
    python ../scripts/run_similarity_query.py --query "litigation" --show-table-chunks
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import textwrap
from pathlib import Path

# Force UTF-8 output on Windows to avoid charmap errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Path bootstrap ────────────────────────────────────────────────────────────
# Allows running from repo root or any directory; resolves ml-service imports.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ML_SERVICE = _REPO_ROOT / "ml-service"
if str(_ML_SERVICE) not in sys.path:
    sys.path.insert(0, str(_ML_SERVICE))

# ── Imports (after path fix) ──────────────────────────────────────────────────
import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector

from retrieval.embeddings import SentenceTransformerEmbedder

# Load .env from ml-service/ (preferred) then repo root as fallback
load_dotenv(_ML_SERVICE / ".env")
load_dotenv(_REPO_ROOT / ".env")

# ── DB connection ─────────────────────────────────────────────────────────────

def _connect() -> psycopg2.extensions.connection:
    conn = psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=os.environ.get("POSTGRES_DB", "finlens"),
        user=os.environ.get("POSTGRES_USER", "finlens"),
        password=os.environ.get("POSTGRES_PASSWORD", "finlens_secret"),
    )
    conn.autocommit = True  # must be set before register_vector / any query
    register_vector(conn)
    return conn


# ── Query ─────────────────────────────────────────────────────────────────────

def run_query(
    query_text: str,
    top_k: int = 5,
    company: str | None = None,
    show_table_chunks: bool = False,
) -> list[dict]:
    """Embed query_text and return the top-k most similar chunks.

    The SQL uses an exact sequential cosine scan (no ANN approximation).
    Results include similarity score, page number, section type, and a
    200-character excerpt — enough to verify retrieval quality visually.
    """
    print(f"\n── FinLens Phase 1 — Similarity Query ─────────────────────────────")
    print(f"   Query : {query_text!r}")
    if company:
        print(f"   Filter: company = {company!r}")
    print(f"   Top-k : {top_k}")

    # 1. Embed (lazy-loaded on first embed call)
    print("\n[1/3] Embedding query …")
    embedder = SentenceTransformerEmbedder()
    query_vector = embedder.embed(query_text)
    print(f"      Model     : {embedder.model_name}")
    print(f"      Dimension : {len(query_vector)}")

    # 2. Build SQL
    # Exact scan: SET enable_indexscan=OFF forces sequential cosine computation.
    # This guarantees correct results regardless of IVFFlat index state.
    filters: list[str] = []
    params: list = []

    # cosine_similarity column uses the first %s placeholder
    params.append(query_vector)

    if company:
        filters.append("company = %s")
        params.append(company)
    if not show_table_chunks:
        filters.append("is_table = FALSE")

    where_clause = ("WHERE " + " AND ".join(filters)) if filters else ""

    # ORDER BY uses the second %s placeholder for the vector
    params.append(query_vector)
    params.append(top_k)

    sql = f"""
        SELECT
            filing_id,
            company,
            COALESCE(section_type, 'unknown') AS section_type,
            page_no,
            is_table,
            ROUND((1 - (embedding <=> %s::vector))::numeric, 4) AS cosine_sim,
            LEFT(raw_text, 250)               AS excerpt
        FROM chunks
        {where_clause}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """

    # 3. Execute
    print("\n[2/3] Running pgvector cosine-similarity query …")
    conn = _connect()
    cur = conn.cursor()
    # Session-level SET — safe with autocommit (SET LOCAL requires a txn block)
    cur.execute("SET enable_indexscan = OFF;")
    cur.execute("SET enable_bitmapscan = OFF;")
    cur.execute("SET enable_seqscan = ON;")
    cur.execute(sql, params)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()

    results = [dict(zip(cols, row)) for row in rows]

    # 4. Print
    print(f"\n[3/3] Results — top {len(results)} chunks (exact cosine scan)\n")
    _SEP = "-" * 80

    for rank, r in enumerate(results, 1):
        table_tag = " [TABLE]" if r["is_table"] else ""
        print(_SEP)
        print(
            f"  #{rank:<2}  sim={r['cosine_sim']:.4f}  "
            f"filing={r['filing_id']}  page={r['page_no']}{table_tag}"
        )
        print(f"       section: {r['section_type']}")
        excerpt = textwrap.fill(
            r["excerpt"].replace("\n", " "),
            width=76,
            initial_indent="       ",
            subsequent_indent="       ",
        )
        print(excerpt)

    print(_SEP)

    if not results:
        print("  [!] No results - is the corpus ingested? Run ingest_filing.py first.")

    # Print raw SQL for README evidence
    print(f"\n-- Raw SQL (for README) ----------------------------------------")
    print(f"   -- Exact cosine similarity, no ANN approximation")
    print(f"   SELECT filing_id, company, section_type, page_no, is_table,")
    print(f"          ROUND((1 - (embedding <=> '<{len(query_vector)}-d vector>'))::numeric, 4) AS cosine_sim,")
    print(f"          LEFT(raw_text, 250) AS excerpt")
    print(f"   FROM chunks")
    if where_clause:
        print(f"   {where_clause}")
    print(f"   ORDER BY embedding <=> '<{len(query_vector)}-d vector>'")
    print(f"   LIMIT {top_k};")
    print()

    return results


# ── DB stats helper ───────────────────────────────────────────────────────────

def print_db_stats() -> None:
    """Print a summary of what's in the chunks table."""
    print(f"\n-- DB Stats (v_chunks_summary) ----------------------------------")
    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT company, filing_id, section_type,
               total_chunks, table_chunks, prose_chunks
        FROM v_chunks_summary
        ORDER BY company, filing_id, section_type;
        """
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        print("  (no data — run ingest_filing.py first)")
        return

    # Simple fixed-width table
    header = f"  {'company':<20} {'filing_id':<20} {'section':<20} {'total':>6} {'table':>6} {'prose':>6}"
    print(header)
    print("  " + "─" * 76)
    for row in rows:
        company, filing_id, section, total, tables, prose = row
        print(
            f"  {str(company):<20} {str(filing_id):<20} "
            f"{str(section):<20} {total:>6} {tables:>6} {prose:>6}"
        )
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FinLens Phase 1 — pgvector similarity search smoke test.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--query", required=True, help="Natural language query to embed.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results (default: 5).")
    parser.add_argument("--company", default=None, help="Filter chunks to a single company.")
    parser.add_argument(
        "--show-table-chunks",
        action="store_true",
        help="Include table chunks in results (default: prose only).",
    )
    parser.add_argument(
        "--stats", action="store_true", help="Print DB summary before query."
    )
    args = parser.parse_args()

    if args.stats:
        print_db_stats()

    run_query(
        query_text=args.query,
        top_k=args.top_k,
        company=args.company,
        show_table_chunks=args.show_table_chunks,
    )


if __name__ == "__main__":
    main()
