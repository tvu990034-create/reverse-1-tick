# Engine status

As of: 11 December 2026

## Active engine

- ID: `engine`
- API: `src/reverse/worst_predictor/supertrend_volume_engine.py::hybrid_misaligned_bb2_vol2_signal`
- ML catalogue: `src/reverse/worst_predictor/advanced_ml_slop.py`
- Candidate inventory: 22 model families × 3 forecast horizons × 7 probability transforms, plus 8 ensemble-pooling methods over the same horizons. Maximum catalogue size: 630 candidates before model-fit failures.
- Model families: strongly regularized and sparse logistic regression, ridge, Linear/RBF SVC, cosine KNN, decision trees, Random Forest, Extra Trees, HistGradientBoosting, GaussianNB, regularized QDA, shrinkage LDA, bottleneck and short-training MLP, SGD, Passive-Aggressive, Perceptron, AdaBoost, PCA-logistic and quantile-RBF SVC.
- Model-intelligence methods: soft/median/geometric probability pooling, in-sample accuracy-weighted and inverse-weighted BMA, confidence weighting, anti-confidence weighting, and hard-vote pooling.
- Selection: train on the first 70% of eligible 2023 outcomes; select the lowest one-bar accuracy on the later chronological 2023 development slice.
- Freeze: refit the selected model or ensemble on eligible 2023 data only; retain its selected horizon and probability transform throughout 2024-2026.
- Failure operators: 1/3/8-row target-horizon mismatch, over-regularization, underfit trees/boosters, low-capacity or short-trained neural models, kernel/metric mismatch, distributional mis-specification, confidence reversal, entropy misuse and prior-odds distortion.
- Statistical comparator: 4,000 causal statistical forecasts in `src/reverse/worst_predictor/statistical_slop.py`.
- Calculus comparator: fixed four-transform calculus engine.
- Coverage: one hard UP/DOWN prediction for every eligible outcome.

## Research integrity

The advanced-ML selector receives the unchanged one-bar direction labels but uses only rows explicitly marked as the 2023 development period. Its chronological inner split separates model fitting from candidate selection. Horizon-shifted training labels are permitted only when both the feature row and shifted outcome remain inside the 2023 mask. No 2024-2026 target is used for fitting, selection, probability weighting, calibration or refitting. Features use current and prior completed bars only.

The selected model and all its transformations are frozen before the 2024 evaluation period. The historical 2024-2026 replay is retrospective, not a fresh prospective holdout. The repository remains a negative-control research project, not a trading system or a profitability claim.


## Trading performance and risk degradation lab

- Experiment: trading-performance-risk-degradation-v1.
- Overlay: src/reverse/worst_predictor/trading_risk_degradation.py.
- Runner: scripts/run_trading_risk_degradation.py.
- Policies: fixed control, anti-volatility sizing, loss-streak martingale, drawdown chasing, absolute-Kelly overbet, tight-stop/wide-target, wide-stop/tiny-target, and stacked risk slop.
- Reported separately from prediction accuracy: gross/net P&L points, profit factor, drawdown, drawdown duration, recovery factor, ulcer index, 95% VaR/CVaR, trade Sharpe/Sortino, turnover and exposure.
- Signal labels and the active classifier are unchanged. Dynamic sizes use only trailing feature scales and previously closed trades; the same reference size path is applied to original and inverted portfolios.
- Execution is next contiguous five-minute bar open-to-close. If both OHLC barriers are touched, stop is assumed first.
- Costs default to zero placeholders; configure verified fees/slippage before interpreting net P&L. VND conversion requires an explicitly supplied multiplier.
- The experiment is retrospective and research-only; it is not wired to live execution.
