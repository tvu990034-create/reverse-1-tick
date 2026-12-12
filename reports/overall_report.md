# Overall VN30F1M One-Trade-Tick-Ahead Benchmark

- Eligible observed decisions: 28,570,664
- Predictions: 28,570,664 (100.000000%)
- Scored next-tick outcomes: 28,570,648 (99.999944%)
- Uncovered: 16
- Conditional DA: 58.840776%
- 95% Wilson CI: [58.810318%, 58.871227%]
- 95% five-session moving-block bootstrap CI: [56.086036%, 60.800700%]
- All-outcome hit rate: 20.658114%
- Flat outcome rate: 64.891500%
- 3-class baseline Conditional DA: 1.309008%
- 3-class baseline all-outcome hit rate: 0.459573%
- Correct / incorrect directional / flat: 5902157 / 4128569 / 18539922

## Interpretation

The primary model trains only on matured UP/DOWN labels because the headline metric is Conditional DA. Actual FLAT outcomes remain in the scored denominator for all-outcome hit rate; when the model predicts FLAT, that prediction is incorrect on every directional outcome for Conditional DA.
The three-class baseline was inspected through February 2026. Its FLAT-dominant collapse motivated the directional-only primary classifier; September 2025-February 2026 is therefore development/selection data, not confirmatory holdout.
The directional-only model specification was frozen after February 2026. March-December 2026 is reported separately as a chronological holdout, but remains retrospective evaluation within one unverified third-party archive.
| Period | Eligible | Scored | Coverage | Correct | Incorrect | Flat | Conditional DA | Wilson 95% CI | 5-session block bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Development/selection 2025-09 to 2026-02 | 9,744,000 | 9,743,994 | 99.999938% | 1,927,958 | 1,610,887 | 6,205,149 | 54.479866% | [54.427976%, 54.531745%] | [47.254597%, 59.991322%] |
| Temporal holdout 2026-03 to 2026-12 | 18,826,664 | 18,826,654 | 99.999947% | 3,974,199 | 2,517,682 | 12,334,773 | 61.217989% | [61.180501%, 61.255464%] | [60.511692%, 61.768498%] |
The score is conditional next-trade price direction on the observed archive. It is not executable fill accuracy, profitability, or proof of full exchange coverage.
The source timezone and uploader provenance are not independently verified. Side codes are not interpreted.
