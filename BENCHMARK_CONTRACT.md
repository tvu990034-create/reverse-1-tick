# VN30F1M One-Trade-Tick-Ahead Conditional DA Benchmark Contract

## Objective

Measure whether an engine predicts the direction of the **next eligible actual matched trade event** for the same VN30F1M expiry contract. The target is not one second, one millisecond, one quote update, or one row from a mixed event stream.

For each observed trade event `i`:

```text
next_i = first subsequent canonical trade with same symbol and exact contract_id
target_i = sign(price[next_i] - price[i])
```

`UP=+1`, `DOWN=-1`, `FLAT=0`. A next trade may have the same exchange timestamp if its sequence/source ordering is later. When there is no provable exact contract match, the outcome is uncovered.

## Prediction protocol

1. Canonicalize and validate the trade event stream.
2. After observing event `i`, compute features from event `i` and earlier events only.
3. Emit one `UP`, `DOWN`, or `FLAT` prediction for that event, recording event identity, ordering index, prediction and model/training provenance.
4. Match `i` to its next later event with the same symbol and exact contract.
5. Score only after that outcome event is identified. No price/time proxy can replace the actual event.

For historical replay, `prediction_timestamp_ns` denotes the observed event timestamp and event order establishes predict-before-next-event. Same-timestamp outcomes must be distinguished by event order/sequence rather than timestamp alone.

## Canonical event ordering and quality

- Include matched trades only. Quote/order-book updates are not target events.
- Primary order: exchange timestamp ascending.
- Within equal timestamps: use exchange sequence only if every event in that timestamp group has a non-null, unique sequence. Otherwise preserve source order for the whole group.
- Preserve same-price trades and same-timestamp trades.
- Deduplicate only when a provider event ID repeats and all event fields agree. Conflicting records sharing an ID are a hard error. Without an ID, retain repeated rows.
- Out-of-order events are stably sorted by timestamp; the original row/file ordering is the deterministic tie-breaker when sequence cannot resolve ties.
- Exact `contract_id` is required. Continuous aliases and missing identifiers never match through contract roll.
- Invalid/non-positive prices, negative or non-finite volumes, malformed timestamps, and ambiguous identity are rejected or left uncovered with explicit reason counts; never silently repaired.

The HF public archive's `MarketOrderType` codes are not mapped to aggressor side unless a source-specific specification establishes that meaning. Only explicit normalized `BUY` or `SELL` values are used as side features.

## OOS and training rules

- Month `M` is predicted using only information available by the current event in `M`.
- The expanding training set contains only prior events whose **next-trade outcome timestamp is strictly earlier than the first instant of month `M`**.
- All scaling, fitting, feature choices and class fallback calculations are fit on that training set only.
- No random shuffling, future normalization, retrospective prediction edit, or OOS outcome use for training/model selection.
- If training is unavailable, emit a documented cold-start `FLAT` prediction so prediction coverage is visible; do not claim that it is an informative forecast.
- Historical walk-forward output is newly replayed data, not a previously frozen live prediction stream.

## Metrics

Let `C` be correct non-flat predictions, `I` incorrect predictions on directional outcomes, `F` flat outcomes, `S=C+I+F` scored outcomes, and `E` eligible OOS decisions.

- `Conditional DA = C / (C + I)`; flat outcomes excluded from this denominator.
- `All-outcome hit rate = C / S`; all flats count as incorrect.
- `Flat rate = F / S`.
- `Prediction coverage = predictions generated / E`.
- `Next-tick availability = decisions with identifiable next same-contract trade / E`.
- `Matched-trade coverage = valid current/next trade pairs / E`.
- `Final scoring coverage = scored predictions / E`.

Report correct, incorrect directional, flat, scored, eligible, missing prediction, uncovered and reason counts separately. Wilson intervals are reported for Conditional DA and all-outcome hit rate. A circular moving-block bootstrap interval is also reported for Conditional DA where enough data exists, to partially account for adjacent-tick dependence.

## Coverage acceptance

Preferred prediction and final scoring coverage is **100%**. Do not lower event eligibility after looking at model scores to improve coverage. Do not invent a next event, carry forward a price, interpolate or substitute a clock-time horizon. A sub-100% result must include exact uncovered counts, percentages, months, source dates and reason counts. Distinguish all four coverage rates above; do not label matched-subset Conditional DA as full-universe accuracy.

## Monthly / yearly reporting

Publish every month from 2023-01 through 2026-12, including zero-observation months with `N/A` accuracy and `0%` coverage only when the eligible universe is independently known to be zero/missing as specified. Do not convert missing observations into a 0% DA. Monthly fields include eligible, predictions, scored, coverage, correct, incorrect, flat, Conditional DA, all-outcome hit rate and 95% interval. Include exact available source date range, event count, uncovered reason counts and complete/partial status.

Annual and overall metrics must be pooled from counts, not averaged monthly percentages.

## Source provenance

Raw files remain byte-for-byte unchanged outside Git. Record source URL, pinned revision, retrieval timestamp, file name, exact bytes, SHA-256, row count, earliest/latest source timestamps, symbol, contract, event semantics and timezone confidence. Failed download dates are explicit. Compare overlapping sources before promoting to canonical status. Raw archives and signed URLs/credentials are never committed.

## Current verified state (12 December 2026)

The project code scaffold and tests are separate from the `reverse-1-second` repository. This initial workspace run did not obtain raw historical tick files and did not execute an OOS benchmark; current reports are `N/A`. The public Hugging Face dataset page advertises a daily tick archive beginning 15 September 2025, but its Dataset Viewer row count is a page snapshot and is not a verified local download count. The source repository separately reports a later 28,570,664-row snapshot; that figure is not re-certified by this run. No canonical public trade-tick source before 15 September 2025 has been verified here.

## Explicit exclusions

A score from this contract is event-to-event trade-price direction accuracy. It is not a claim about executable fills, latency, spread, market impact, profitability, or live trading capability.
