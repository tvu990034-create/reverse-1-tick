# Reverse-1-Tick — VN30F1M Next-Trade Direction Benchmark

**This project predicts the next actual eligible matched trade, not the next second.** After observing trade event `N`, the engine emits `UP`, `DOWN`, or `FLAT` using only data available through event `N`. The canonical target is:

```text
target[N] = sign(price[next eligible same-contract trade] - price[N])
```

The next eligible event may share the same exchange timestamp as event `N`; deterministic sequence/source ordering resolves that case. Quote updates are not target events.

> **Current status (12 December 2026): scaffold and unit tests only.** No historical archive was downloaded into this execution environment, and no OOS benchmark has been run. The monthly report therefore contains `N/A`; no DA, coverage, or historical data-row result is fabricated. Local and GitHub test/security checks have passed.

## Project state

| Item | Status |
|---|---|
| Separate GitHub repository | `tvu990034-create/reverse-1-tick` |
| Event-level target and matching | Implemented; exact contract identity required |
| Tick-native causal features | Implemented |
| Monthly chronological OOS replay | Implemented; expanding training set with mature labels only |
| Conditional DA / flat / coverage metrics | Implemented |
| Wilson and block-bootstrap confidence intervals | Implemented |
| Public HF downloader | Implemented, pinned revision, checkpointed manifest |
| DNSE historical downloader | Implemented; requires GitHub Actions secrets and board ID |
| Raw tick data locally acquired here | **0 rows** |
| Historical OOS benchmark | **Not run — no local raw archive** |
| Unit tests | **31 passed** locally; GitHub Actions Python 3.11/3.12 and Gitleaks checks PASS |

## Quick start

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
pip install -r requirements-data.txt

# Download public daily trade files at the pinned HF revision.
python scripts/download_hf_archive.py

# Run that source independently; do not concatenate it with another feed.
python scripts/run_benchmark.py \\
  --source huggingface \\
  --start-month 2023-01 \\
  --end-month 2026-12 \\
  --output-dir reports/run-hf-001
```

The default source timezone is `Asia/Ho_Chi_Minh`, matching the documented archive convention used by the source research. Verify it against the raw provider export before treating the result as canonical. A different verified timezone can be supplied with `--source-timezone`.

## DNSE history

The DNSE adapter requests one local calendar day per query and follows `nextPageToken` pagination. Set these as **GitHub Actions repository secrets**, not in chat or committed files:

- `DNSE_API_KEY`
- `DNSE_API_SECRET`
- `DNSE_API_VERSION`
- `DNSE_DATE_HEADER` — the date-header name expected by the DNSE account/API configuration (for example, `X-Aux-Date` only when that is the configured header name).

The downloader also needs the correct `--board-id` for the derivative board and the date range. An API alias such as `VN30F1M` is not automatically treated as a specific expiry contract. If the response does not contain a documented contract code, those events remain unmatched rather than being joined across a roll.

## Metrics and coverage

- **Conditional DA** = correct / (correct + incorrect directional outcomes). FLAT outcomes are excluded from this denominator.
- **All-outcome hit rate** = correct / all scored outcomes; FLAT outcomes count as incorrect.
- **Flat rate** = FLAT outcomes / all scored outcomes.
- **Prediction coverage** = generated predictions / eligible decisions.
- **Next-tick availability** = decisions with an identifiable next same-contract trade / eligible decisions.
- **Matched-trade coverage** = decisions with valid current and next trade prices / eligible decisions.
- **Final scoring coverage** = successfully scored predictions / eligible OOS decisions.

Missing next trades, unidentified contracts, missing predictions, and invalid records must remain visible as uncovered or separately rejected records. The engine emits one prediction per eligible event; when no train history exists, its explicit cold-start prediction is `FLAT`, not a silently dropped row.

The monthly report spans January 2023 through December 2026, including empty months. Overall percentages are recomputed from pooled counts, not averaged monthly percentages.

## Integrity rules

- Same-timestamp trades are ordered by distinct exchange sequence when every event in the group has one; otherwise original source order is retained for the entire group.
- Do not drop repeated rows without an explicit event ID. Exact repeated IDs are deduplicated; conflicting rows with one ID fail closed.
- Match the next trade only within the same symbol and exact expiry/contract identifier.
- Never treat a quote update as a matched trade.
- No interpolation, forward-fill, synthetic next tick, or fixed time-horizon substitute.
- Fit feature scaling and the model month by month on chronological history only. Training labels must have matured strictly before that month starts.
- The generated historical stream is a new replay; it is not represented as a previously frozen prospective prediction ledger.
- Keep raw archives outside Git. Commit manifests, code and reports only.

## Important references

- [Benchmark contract](BENCHMARK_CONTRACT.md)
- [Tick prediction protocol](docs/TICK_PREDICTION_PROTOCOL.md)
- [Engine adaptation notes](docs/ENGINE_ADAPTATION.md)
- [Data-source inventory and limitations](docs/DATA_SOURCES.md)
- [Monthly report](reports/monthly.md)
- [Initial overall report](reports/overall_report.md)
- [Source inventory](data/manifests/source_inventory.csv)

This is a research benchmark, not a live order-routing or profitability claim. Tick direction accuracy does not establish executable fill quality or net trading performance.
