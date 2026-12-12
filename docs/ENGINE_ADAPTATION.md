# Engine Adaptation: 1-Second Research → Next Trade Tick

## Source inspection

The reference repository is `tvu990034-create/reverse-1-second`. Its public `main` branch describes a one-second benchmark and reports one-second entry/exit matching. The branch `research/native-1s-weak-model-2026-12-12` contains `src/reverse/native_1s.py`, which explicitly groups trades into active calendar seconds in `build_second_features()` and uses a first future trade plus one-second exit in `generate_one_second_targets()`.

That architecture is not the target protocol here. Reusing its second aggregation or one-second target would turn this repository into a relabelled time-horizon model rather than a next-trade predictor.

## Reused research principles

- Preserve a deterministic, auditable event tape and source manifest.
- Keep data loading, feature creation, model fit/predict, target matching and metrics as separate modules.
- Use chronological splits, training-only preprocessing and stored prediction provenance.
- Maintain tests for leakage, coverage, source integrity and row-level scoring.

## New tick-native baseline

This project introduces an event-level feature builder, exact same-contract `N → N+1` matcher, and a chronological expanding-window classifier. Each month is predicted using only earlier labels whose next-event outcome has already occurred before the month boundary. Standardization is part of the fitted sklearn pipeline and is trained only on that month’s permitted history.

The first engine is intentionally modest: regularized multinomial logistic regression with a train-majority fallback and explicit cold-start FLAT predictions. It is a transparent baseline, not an assertion that the one-second engine's fitted weights/selection are valid at tick frequency. Further microstructure candidates should be added only with causal tests and source fields that are actually present.

## No inherited benchmark scores

No DA, coverage, ledger, data count or test status from `reverse-1-second` is copied into this project's results. The source repo remains read-only for this task.
