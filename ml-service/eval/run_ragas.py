"""
FinLens Phase 4 evaluation harness.

This module is deliberately runnable without paid LLM judge credentials. It
computes lightweight retrieval metrics over the hand-written golden dataset and
writes eval_report.md. When RAGAS and judge credentials are available, this file
is the handoff point for replacing the local term-overlap metrics with RAGAS
faithfulness, answer relevancy, context precision, and context recall.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.router_agent import classify_query
from agents.retrieval_agent import execute_retrieval

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "golden_dataset.json"
REPORT_PATH = HERE / "eval_report.md"


@dataclass
class EvalResult:
    id: str
    query: str
    expected_type: str
    routed_type: str
    dense_precision: float
    hybrid_precision: float
    dense_recall: float
    hybrid_recall: float
    dense_hits: int
    hybrid_hits: int


def _load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _term_hits(chunks: list[dict[str, Any]], expected_terms: list[str]) -> tuple[int, set[str]]:
    matched_terms: set[str] = set()
    hit_chunks = 0
    for chunk in chunks:
        text = (chunk.get("raw_text") or "").lower()
        chunk_matched = False
        for term in expected_terms:
            if term.lower() in text:
                matched_terms.add(term.lower())
                chunk_matched = True
        if chunk_matched:
            hit_chunks += 1
    return hit_chunks, matched_terms


def _score(chunks: list[dict[str, Any]], expected_terms: list[str]) -> tuple[float, float, int]:
    if not chunks:
        return 0.0, 0.0, 0
    hit_chunks, matched_terms = _term_hits(chunks, expected_terms)
    precision = hit_chunks / len(chunks)
    recall = len(matched_terms) / max(len(set(t.lower() for t in expected_terms)), 1)
    return round(precision, 4), round(recall, 4), hit_chunks


def run_eval(top_k: int = 5) -> list[EvalResult]:
    results: list[EvalResult] = []
    for item in _load_dataset():
        query = item["query"]
        company = item.get("company")
        filing_id = item.get("filing_id")
        expected_terms = item.get("expected_terms", [])
        routed_type = classify_query(query).query_type

        dense = execute_retrieval(
            question=query,
            company=company,
            filing_id=filing_id,
            top_k=top_k,
            min_similarity=0.25,
            search_mode="dense",
        )
        hybrid = execute_retrieval(
            question=query,
            company=company,
            filing_id=filing_id,
            top_k=top_k,
            min_similarity=0.25,
            search_mode="hybrid",
        )

        dense_precision, dense_recall, dense_hits = _score(dense, expected_terms)
        hybrid_precision, hybrid_recall, hybrid_hits = _score(hybrid, expected_terms)
        results.append(
            EvalResult(
                id=item["id"],
                query=query,
                expected_type=item["query_type"],
                routed_type=routed_type,
                dense_precision=dense_precision,
                hybrid_precision=hybrid_precision,
                dense_recall=dense_recall,
                hybrid_recall=hybrid_recall,
                dense_hits=dense_hits,
                hybrid_hits=hybrid_hits,
            )
        )
    return results


def write_report(results: list[EvalResult], path: Path = REPORT_PATH) -> None:
    dense_precision_avg = statistics.mean(r.dense_precision for r in results) if results else 0.0
    hybrid_precision_avg = statistics.mean(r.hybrid_precision for r in results) if results else 0.0
    dense_recall_avg = statistics.mean(r.dense_recall for r in results) if results else 0.0
    hybrid_recall_avg = statistics.mean(r.hybrid_recall for r in results) if results else 0.0

    lines = [
        "# FinLens Phase 4 Eval Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Summary",
        "",
        "| Metric | Dense-only | Hybrid | Delta |",
        "|---|---:|---:|---:|",
        f"| Context precision proxy | {dense_precision_avg:.2%} | {hybrid_precision_avg:.2%} | {(hybrid_precision_avg - dense_precision_avg):+.2%} |",
        f"| Context recall proxy | {dense_recall_avg:.2%} | {hybrid_recall_avg:.2%} | {(hybrid_recall_avg - dense_recall_avg):+.2%} |",
        "",
        "> These are local proxy metrics based on golden-dataset term overlap. Full RAGAS",
        "> faithfulness and answer relevancy require an LLM judge and should be run when",
        "> judge credentials are available.",
        "",
        "## Per-Question Results",
        "",
        "| ID | Expected Route | Routed | Dense P/R | Hybrid P/R |",
        "|---|---|---|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result.id} | {result.expected_type} | {result.routed_type} | "
            f"{result.dense_precision:.2f}/{result.dense_recall:.2f} | "
            f"{result.hybrid_precision:.2f}/{result.hybrid_recall:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Known Limitations",
            "",
            "- Dataset is intentionally small for Phase 4 scaffolding; expand to 50-100 verified questions.",
            "- Term-overlap context metrics do not replace RAGAS faithfulness or answer relevancy.",
            "- Numeric evaluation depends on structured table extraction quality.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    results = run_eval()
    write_report(results)
    print(f"[PASS] Evaluated {len(results)} golden questions")
    print(f"[PASS] Wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
