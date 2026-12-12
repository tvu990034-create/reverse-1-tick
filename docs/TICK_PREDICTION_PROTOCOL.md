# Tick Prediction Protocol

## What constitutes one tick

One tick is one eligible matched trade/execution event in the canonical tape. A row is not a tick merely because it appears in a file: event type, symbol, contract, timestamp, price and volume must be validated. Quotes and book changes are excluded from this directional target.

## Event N → event N+1

The current trade's features may use its own price/volume/side (where documented) and prior events for the same exact contract. The model emits its prediction immediately after the current event is observed. The outcome is the price of the next event in canonical order for the same symbol and exact contract.

For two trades with the same timestamp, exchange sequence is authoritative only when all events in that timestamp batch have unique sequence values. Otherwise source ordering is retained. Event index is therefore part of the prediction/outcome provenance.

## Causal feature set

The baseline currently computes:

- Current log volume, inter-trade duration, and historical event count.
- Normalized BUY/SELL indicators only when side values are explicitly interpretable.
- Returns, signed tick imbalance, realized volatility and mean absolute return across 1, 2, 5, 10, 20 and 50 preceding/current trade intervals.
- Same-price share, current-price run length, recent mean volume and volume dispersion.

No rolling statistic uses a later event. No quote-derived feature is created from trade-only data. HF `B/M/-` categories are not interpreted as trade aggressor labels.

## Contract identity

The next event must share both symbol and exact listed-contract ID. A continuous future alias such as `VN30F1M` does not itself identify which expiry was traded. When a feed only exposes an alias and no verified contract mapping, the affected decision remains uncovered. This is deliberately conservative at rolls.

## Replay provenance

Each ledger row records month, decision index, source event identity, current price, exact contract, prediction, model name, number/classes of training examples, training cutoff, outcome event identity/time/price, target, correctness and uncovered reason. The whole ledger is SHA-256 hashed in the summary.
