# FinLens Phase 4 Eval Report

Generated: 2026-07-16T11:26:13.988117+00:00

## Summary

| Metric | Dense-only | Hybrid | Delta |
|---|---:|---:|---:|
| Context precision proxy | 80.00% | 73.33% | -6.67% |
| Context recall proxy | 85.00% | 95.00% | +10.00% |

> These are local proxy metrics based on golden-dataset term overlap. Full RAGAS
> faithfulness and answer relevancy require an LLM judge and should be run when
> judge credentials are available.

## Per-Question Results

| ID | Expected Route | Routed | Dense P/R | Hybrid P/R |
|---|---|---|---:|---:|
| aapl_risk_001 | factual | factual | 0.67/0.75 | 0.33/0.75 |
| aapl_litigation_001 | factual | factual | 1.00/1.00 | 1.00/1.00 |
| aapl_revenue_numeric_001 | numeric | numeric | 0.67/1.00 | 0.67/1.00 |
| aapl_trend_001 | trend | trend | 1.00/1.00 | 0.67/1.00 |
| aapl_comparison_001 | comparison | comparison | 0.67/0.50 | 1.00/1.00 |

## Known Limitations

- Dataset is intentionally small for Phase 4 scaffolding; expand to 50-100 verified questions.
- Term-overlap context metrics do not replace RAGAS faithfulness or answer relevancy.
- Numeric evaluation depends on structured table extraction quality.
