# Prediction-Metric Minimization Contract

## Objective

The repository minimizes these 14 metrics:

1. Prediction Accuracy
2. Sign Accuracy
3. Hit Rate
4. Precision
5. Recall
6. Specificity
7. F1 Score
8. Balanced Accuracy
9. Selective Accuracy
10. Out-of-Sample Accuracy
11. Cross-Validation Accuracy
12. Regime Accuracy
13. Prediction Consistency
14. Top-k Accuracy

Coverage is fixed at 100%. Every eligible observation receives one hard UP/DOWN prediction. Abstention, label modification, sample reweighting and fabricated outputs are prohibited.

## Target and decision boundary

For decision row \(t\), the target is the open-to-close direction of the next contiguous five-minute candle:

\[
y_t = \operatorname{sign}\left(\frac{close_{t+1}-open_{t+1}}{open_{t+1}}\right)
\]

- +1 = UP; -1 = DOWN.
- Prediction is produced after candle \(t\) has closed.
- A valid target requires a next candle exactly five minutes later, finite positive next open/close prices, and a non-zero return.
- Gaps, invalid OHLCV and doji outcomes are excluded from the eligible classification sample.
- The final row without a next-candle outcome is not eligible.

The prediction function must not access the next candle, target labels, or any future observation.

## Metric definitions

- **Prediction Accuracy:** correct hard predictions / eligible predictions.
- **Sign Accuracy:** share of predicted signs equal to target signs.
- **Hit Rate:** correct predictions / eligible predictions.
- **Precision:** UP true positives / all UP predictions. UP is the positive class.
- **Recall:** UP true positives / all actual UP outcomes.
- **Specificity:** DOWN true negatives / all actual DOWN outcomes.
- **F1 Score:** harmonic mean of UP precision and UP recall.
- **Balanced Accuracy:** mean of UP recall and DOWN specificity.
- **Selective Accuracy:** accuracy among emitted predictions. With mandatory 100% coverage, this equals Prediction Accuracy.
- **Out-of-Sample Accuracy:** accuracy on the declared later chronological evaluation window. Historical replay must not be described as a fresh prospective holdout.
- **Cross-Validation Accuracy:** unweighted mean of yearly chronological fold accuracies for 2024, 2025 and 2026. The 2026 fold is partial.
- **Regime Accuracy:** macro-average of accuracy across represented low, medium and high realized-volatility regimes. The current regime at row \(t\) uses completed bars through \(t\); its quantile cutoffs are based on earlier volatility observations.
- **Prediction Consistency:** fraction of adjacent eligible prediction pairs, separated by exactly five minutes, whose predicted signs are equal.
- **Top-k Accuracy:** top-1 accuracy (k=1), because the retained engine emits hard labels and no ranked probability list.

For hard binary labels at 100% coverage, Prediction Accuracy, Sign Accuracy, Hit Rate, Selective Accuracy, Out-of-Sample Accuracy on the same sample and Top-1 Accuracy are mathematically identical. They remain listed separately to make the contract explicit, not to imply they are independent objectives.

Precision, Recall, F1, Specificity and Balanced Accuracy are not generally independent and may trade off. Any undefined denominator must be represented as null/n/a, never silently converted to zero.

## Validation rules

- Preserve source row ordering and reject invalid source data; do not silently repair or deduplicate a dataset.
- Evaluate in timestamp order.
- Every feature, regime threshold and state update must use information available at that decision close.
- Where a model uses online updates, update only after the associated outcome has become observable.
- Report annual results independently for 2024, 2025 and 2026, with the partial nature of 2026 stated.
- Report the full metric vector, 100% coverage, sample count, correct/incorrect counts, source snapshot and SHA-256.
- Compare candidates against the retained baseline using identical eligible rows.
- Do not claim improvement when predictions and metrics are unchanged.
- Historical periods already inspected during research are not fresh prospective validation.

## Statistical negative-control layer

The active engine generates exactly 1,000 named statistical forecast variants:

- 10 causal source series derived from the fixed calculus forecast and completed OHLCV.
- 10 trailing windows: 4, 8, 12, 16, 24, 32, 48, 64, 96 and 128 bars.
- 10 statistical definitions per source/window: rolling mean, median, trimmed mean, winsorized mean, sign balance, exponential mean, linear trend slope, median deviation, centered percentile rank, and lag-1 autocorrelation projection.

Every window ends at the current decision row. Warm-up or zero-score rows inherit the fixed calculus baseline. No centered or forward windows, future observations, next-bar labels or target columns are read by the statistical feature generator.

The active negative-control selector chooses the least accurate expert over a rolling lookback of 512 already-observed eligible outcomes, after a minimum history of 64 outcomes. At the close of row t, the open-to-close direction of row t is now observable and is used only to score each expert forecast made at t-1. The selector then chooses an expert forecast for row t, whose target is the next contiguous candle. The current row's direction is never used to score the current row's forecast.

The benchmark evaluates the statistical engine against the fixed four-transform calculus-only baseline on identical rows. A lower historical accuracy is a measured result, not proof of future anti-predictive power; the historical replay remains retrospective.

## Previous calculus-only evidence

The latest verified run (#48249433862, commit `73e4a9aad6b953765ecdebee491a96e8f860cbc8`) evaluates 32,231 eligible outcomes from 2024 onward, with 100% coverage. The retained baseline has 15,300 correct and 16,931 incorrect predictions. The metric table and candidate decision are recorded in README.md and the generated report.

A tested prequential conditional-failure candidate used only prior outcomes and a 2023-only threshold selection. It changed zero predictions on the 2024-onward evaluation sample and was removed from the active engine set.

The primary data ends 26 November 2026. Only 27 eligible supplementary observations are available after the recorded consumed-through cutoff, which is not enough for a new independent prospective evaluation.

This repository is an experimental negative-control exercise, not a trading recommendation or profit claim.
