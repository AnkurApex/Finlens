from __future__ import annotations

from pathlib import Path

from eval.run_ragas import DATASET_PATH, REPORT_PATH, run_eval, write_report


def main() -> int:
    assert DATASET_PATH.exists(), f"missing dataset: {DATASET_PATH}"
    results = run_eval(top_k=3)
    assert results, "expected at least one eval result"
    assert all(0.0 <= r.hybrid_precision <= 1.0 for r in results)
    assert all(0.0 <= r.hybrid_recall <= 1.0 for r in results)
    write_report(results, REPORT_PATH)
    assert REPORT_PATH.exists(), f"missing report: {REPORT_PATH}"
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "Context precision proxy" in text
    assert "Known Limitations" in text
    print(f"[PASS] Phase 4 eval harness verified with {len(results)} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
