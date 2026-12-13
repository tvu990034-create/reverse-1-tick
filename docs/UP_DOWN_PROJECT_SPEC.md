# Single-Engine UP/DOWN Negative-Control Project

## Mission

Maintain one fixed, causal anti-prediction benchmark for the next contiguous VN30F1M five-minute candle. The research objective is to test whether a deliberately mis-specified predictor can generalize below chance without corrupting labels, introducing look-ahead, or selecting parameters on the evaluation set.

This is a research negative control, not a trading strategy.

## Canonical active engine

- Engine ID: `hybrid_all_100_math_calculus_slops`
- Implementation: `src/reverse/worst_predictor/supertrend_volume_engine.py`
- The 100-transform Mathematics & Calculus library is an offline research library.
- The active path computes only four fixed transforms: 027, 040, 082, and 095.
- Its fixed score is:

```text
score[t] = legacy[t]
           - 2 * method082[t]
           - 1 * method095[t]
           + 4 * method040[t]
           - 4 * method027[t]

signal[t] = sign(score[t])
if signal[t] == 0:
    signal[t] = legacy[t]
```

No candidate search, automatic polarity reversal, yearly/quarterly reselection, or runtime tuning is permitted in the canonical benchmark. The current weights were selected after historical inspection, so historical replay results are not an untouched out-of-sample estimate.

## Decision and target contract

- Decision boundary: after candle (t) has closed.
- Target: `sign((close[t+1] - open[t+1]) / open[t+1])`.
- The next observation must be exactly five minutes after the decision candle.
- UP = +1; DOWN = -1.
- Dojis, invalid next-candle prices, non-finite returns, gaps, duplicate timestamps, and the final unlabeled row are not eligible directional outcomes.
- Prediction code must use only information available at or before the close of candle (t).

The authoritative definitions of eligibility, canonical accuracy, forced-action accuracy, coverage, baselines, and promotion criteria are in `BENCHMARK_CONTRACT.md`.

## Data-integrity boundary

The source repository `tvu990034-create/vnindex` is read-only. This repository must never write to it.

The loader preserves the source row order, duplicate timestamps, invalid timestamps, and malformed numeric values. It must not silently sort, deduplicate, or discard bad rows. The primary OHLCV validator runs before labels are constructed; the benchmark and research pipeline must fail closed when validation reports an issue.

Timestamp order and uniqueness are also checked at the active engine boundary when timestamps are supplied. A data repair, if ever needed, must be explicit, separately logged, and reproducible—not an implicit loader side effect.

## Evaluation

The canonical benchmark reports annual and quarterly results with the same fixed engine settings. It also reports:

- Directional accuracy, correct/wrong counts, and signal count.
- Eligible outcomes and coverage.
- Target and signal class balance.
- Always-UP and always-DOWN baselines.
- Balanced accuracy and accuracy lift versus the best constant baseline.
- A separate forced-action score in which dojis and abstentions count as misses.

Do not compare scores with different denominators as though they measured the same quantity. Do not hide periods where accuracy rises above 50%.

## Promotion and research safeguards

1. Never choose a candidate, polarity, weight, threshold, or period-specific rule using labels from the final evaluation period.
2. Require chronological evaluation, purge/embargo where labels overlap, coverage reporting, and class-balance baselines.
3. Treat previously inspected 2023–2026 scores as retrospective diagnostics, not fresh OOS evidence.
4. A holdout becomes consumed once inspected for model selection. Freeze the engine before collecting/using the next untouched future observations.
5. Do not intentionally corrupt target labels, reorder or filter rows to influence the score, use future information, or weaken validation to obtain a lower accuracy figure.

The active benchmark workflow is `.github/workflows/temporal-generalization.yml`; the core test suite is `.github/workflows/ci.yml`.