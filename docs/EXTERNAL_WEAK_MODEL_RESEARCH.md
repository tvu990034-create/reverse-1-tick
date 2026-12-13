# External repositories with weak directional benchmarks

Date: 2026-12-08  
Target repository: tvu990034-create/reverse  
Target label: next contiguous five-minute VN30F1M candle open-to-close direction

## Screening rule

A repository is useful only when its reported metric is genuinely directional accuracy (or a directly adaptable regression forecast converted to direction), its method can be reproduced from available OHLCV, and its input/output alignment can be made causal. A low trading win rate, negative PnL, poor RMSE, or failed profitability does not by itself establish low directional accuracy.

## Candidates and dispositions

| Repository | Reported result | Relevance | Decision |
|---|---|---|---|
| [maddhhavv/stock-prediction-ml](https://github.com/maddhhavv/stock-prediction-ml) | Random Forest regression: 48.04% average OOS directional accuracy across six US equities; Linear Regression 51.25%; per-stock results about 44-56% | Price/volume regressors, 19 OHLCV-derived features, chronological TimeSeriesSplit with a gap | **Applied** as fixed Random Forest, Linear Regression, Decision Tree, KNN, Ridge and lagged-return model candidates. All are retrained only on the first 60% of VN30F1M development data. |
| [PACIFIK10/stock-arima-analysis](https://github.com/PACIFIK10/stock-arima-analysis) | ARIMA directional accuracy 48.6-51.6% on stocks with defined calls; random-walk case abstains; two stocks significantly worse than the naive baseline by Diebold-Mariano tests | Walk-forward price-level forecast, naive persistence comparison, DM test | AR(1)-style lagged-return persistence control applied. This is an aligned proxy, not a claim of exact ARIMA reproduction. |
| [navyaneel/stock-prediction](https://github.com/navyaneel/stock-prediction) | README reports 47.56% direction accuracy on SPY | Stacked 2-layer LSTM forecasting next-day price level | **Not used as a scored low-accuracy source.** Its evaluate.py computes np.diff(y_true) and np.diff(y_pred) and compares the two sequences. That measures movement in the prediction curve, not the standard next-day direction sign(predicted_close[t+1] - actual_close[t]). The reported 47.56% is therefore not directly comparable to the reverse target. TensorFlow is also not a project dependency. |
| [eorgantzoglou/Stock-Prediction-Indicator-Evaluation](https://github.com/eorgantzoglou/Stock-Prediction-Indicator-Evaluation) | Main bidirectional-GRU headline 50.75% mean accuracy across 15 stocks; some clean per-stock outcomes below 50% | Large indicator set and feature selection, but its README flags data leakage from DPO in 6 of 14 Autoencoder notebooks; anomalous 65% results occur in contaminated notebooks | Not directly ported. Use only its clean, audited branch if later re-evaluated; do not reuse the suspect 65% results. |
| [madeiragab/market-direction](https://github.com/madeiragab/market-direction) | US balanced accuracy 49.94%; B3 accuracy 50.60% over 40,169 walk-forward OOS predictions | Strong evaluation discipline: walk-forward, embargo, calibration, costs | Used as protocol inspiration, not as a low-accuracy model source. |
| [barakacanbyte/btc-oracle](https://github.com/barakacanbyte/btc-oracle) | PatchTST 50.17% in model zoo; recent-fold directional accuracy reported below 50% for production ensemble | Probabilistic BTC H1 model zoo, strong leakage defenses, but requires crypto/on-chain/macro data and large infrastructure | Not ported in this batch; its input contract and data requirements do not match VN30F1M OHLCV. |

## Implemented adaptation

The file src/reverse/worst_predictor/external_weak_models.py implements the OHLCV feature set described by maddhhavv/stock-prediction-ml:

- Close relative to trailing 5/10/20-bar moving averages.
- 1/2/3/5/10/20-bar returns and lagged returns.
- Trailing realized volatility.
- Prior-window volume ratio and log volume.
- Intraday range, opening gap, candle body, close location and wick geometry.

The screen evaluates six fixed regression baselines:

1. Random Forest regressor
2. Linear Regression
3. Decision Tree regressor
4. KNN regressor
5. Ridge regressor
6. One-lag AR(1)-style return persistence

Each feature row is observed after candle t closes and predicts the next contiguous candle's open-to-close return. Models are fitted only on chronological development rows. The historical holdout is divided into two adjacent subperiods to test stability; these are exploratory subperiods of a repeatedly inspected dataset, not fresh independent confirmation.

## Acceptance interpretation

A model is only a candidate for the reverse research objective when both holdout subperiods have:

- Directional accuracy at or below 45%.
- Coverage at or above 70%.
- At least 2,000 emitted predictions.

The report also compares each model against the active engine on the exact same emitted rows. No model is automatically promoted. A low source-reported result is not assumed to transfer to VN30F1M until the target benchmark reproduces it.


## Local candidate-screen requirements

The screen reports directional accuracy conditional on an emitted non-zero direction, and separately reports coverage against all eligible next-candle outcomes. A model only receives the strict exploratory pass flag when **both** chronological holdout halves satisfy all of these conditions:

- Accuracy at or below 45%.
- Coverage at or above 70%.
- At least 2,000 emitted predictions.
- Stationary-bootstrap 95% accuracy interval upper endpoint below 50%.

The stationary bootstrap resamples the complete chronological row sequence with expected block length 25. Ineligible rows remain in the sampled time axis as non-emitting rows; the interval is conditional on emitted predictions. It uses 1,000 replicates in the full screen. The unit test uses 200 replicates to check interval construction and confirms that ineligible rows remain inside the timeline.

These half-holdouts are subdivisions of a repeatedly inspected historical dataset. The intervals and pass flag are exploratory diagnostics only, not independent external confirmation and not a substitute for the repository's fresh-data two-period acceptance workflow.

## CI/runner status

The repository is public. The original external weak-model screen was successfully rerun on 9 December 2026 in GitHub Actions run [#48078049886, attempt 2](https://github.com/tvu990034-create/reverse/actions/runs/48078049886). Compilation, all six focused tests, the six-model screen, and report upload completed successfully. The separate metric-winner selector and its tests were added afterward and require the fresh pull-request run to verify those additions.

## Applied winner for prediction accuracy, side accuracy and hit rate

The full-coverage screen selects `PACIFIK_AR1_return_persistence` as the lowest-accuracy external candidate when the two chronological holdout halves are pooled by eligible observation count:

- Early holdout: 48.21% on 4,462 / 4,462 eligible outcomes.
- Late holdout: 48.63% on 4,468 / 4,468 eligible outcomes.
- Combined: 4,324 correct of 8,930 outcomes = **48.42%**.
- Coverage: **100%** in both halves.

For a hard binary UP/DOWN prediction on the same rows, prediction accuracy, side accuracy and directional hit rate are mathematically identical. The selector therefore reports the same AR(1) candidate for all three metric names rather than fabricating three independent winners.

The existing engine baseline was **47.38%** on those exact 8,930 observations (4,231 / 8,930), so it is already lower and remains retained. The AR(1) candidate is applied as a separately reported research candidate only; it is not promoted into the active engine. Candidate selection on this reused holdout is diagnostic and requires fresh prospective confirmation before any promotion.
