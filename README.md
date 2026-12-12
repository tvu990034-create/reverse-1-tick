# Reverse-1-Tick — VN30F1M Next-Trade Direction Benchmark

This repository tests one actual next trade event ahead. After observing trade-candidate row `N`, the engine emits a prediction from information available through `N`; the target is:

```text
target[N] = sign(price[next later row with the same exact expiry contract] - price[N])
```

This is not a next-second, next-millisecond, quote-update, or candle prediction. Raw daily files and per-row prediction arrays are kept outside Git and published as GitHub Actions artifacts.

## Current verified run — 13 December 2026

The pinned public Hugging Face archive `smtrading/VN30F1M_CSV`, revision `5a2e583e8cfc7c8601e90678f56cc0a39fc52d46`, was downloaded and scanned:

| Item | Verified value |
|---|---:|
| Daily gzip files | 305 |
| Candidate trade rows | 28,570,664 |
| Compressed raw-file bytes | 107,384,731 |
| Earliest / latest source timestamp | 2025-09-15 09:00:00.000001 — 2026-12-11 14:45:00.117963 |
| File-name expiry identities | 16 |
| Failed archive downloads | 0 |
| Prediction coverage | 100.000000% |
| Actual next same-contract row available / scored | 28,570,648 / 28,570,664 |
| Final scoring coverage | 99.999944% |
| Uncovered decisions | 16 (one terminal row per file-name expiry identity) |

### Directional results

The primary classifier is trained on matured UP/DOWN labels only. Actual FLAT outcomes remain in the scoring ledger, are excluded from Conditional DA, and count as misses in all-outcome hit rate.

| Evaluation period | Eligible | Scored | Conditional DA | 95% Wilson CI | 5-session block-bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| Full downloaded archive (exploratory pooled) | 28,570,664 | 28,570,648 | **58.840776%** | 58.810318%–58.871227% | 56.086036%–60.800700% |
| Development / model selection (2025-09 to 2026-02) | 9,744,000 | 9,743,994 | 54.479866% | 54.427976%–54.531745% | 47.254597%–59.991322% |
| Chronological holdout (2026-03 to 2026-12) | 18,826,664 | 18,826,654 | **61.217989%** | 61.180501%–61.255464% | 60.511692%–61.768498% |

The three-class baseline was inspected through February 2026; its FLAT-dominant collapse motivated introducing the directional-only primary variant. Therefore September 2025–February 2026 is development/selection data, not an untouched holdout. The directional-only specification was frozen after February 2026; March–December 2026 is the temporal holdout. The complete period table is in `reports/overall_report.md` and `reports/overall.json`.

Full-archive counts for the primary model: 5,902,157 correct directional outcomes, 4,128,569 incorrect directional outcomes, and 18,539,922 FLAT outcomes. All-outcome hit rate is 20.658114%; FLAT outcome rate is 64.891500%. The original three-class baseline Conditional DA is 1.309008% and its all-outcome hit rate is 0.459573%.

**Interpretation limit:** this is retrospective conditional next-trade price-direction accuracy on one third-party archive, not executable fill accuracy, profitability, a live result, or proof of full exchange-universe coverage. The source uploader, exchange provenance, exact event semantics, and timezone are not independently verified. `DateTime` is timezone-naive; `Asia/Ho_Chi_Minh` is an assumption for local-time interpretation. The file-name expiry `VN30F####` is used as the contract identifier but is not independently confirmed against an exchange contract master.

## Historical coverage gaps

The canonical downloaded source begins on 15 September 2025. There are no verified canonical trade-tick files for 2023 or 2024, or January–August 2025; those months are N/A, not zero market activity. A separate Group7 candidate reportedly spans 2021–2023 but remains quarantined because timezone and contract-roll semantics are unresolved and about 4.55% of quantity values are missing.

DNSE historical acquisition has not been executed in this run. A resumable, one-day-window downloader is included at `scripts/download_dnse_history.py`, with a manual GitHub Actions workflow at `.github/workflows/expand-dnse-ticks.yml`. DNSE documents `GET /price/{symbol}/trades`, one-day `from`/`to` windows, pagination via `nextPageToken`, and account-specific HMAC authentication. A verified derivative `boardId` and rotated credentials configured as GitHub Actions secrets are required. The API's continuous `VN30F1M` alias must not be used to match across expiry changes without a documented exact contract field.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-data.txt

python scripts/download_hf_archive.py
python scripts/run_benchmark_streaming.py \
  --raw-dir data/raw/huggingface \
  --output-dir reports/streaming-run \
  --start-month 2023-01 \
  --end-month 2026-12
```

The streaming runner processes one daily file at a time, creates causal features using current and prior rows only, freezes predictions before reading that file's next-event outcomes, and trains monthly using only labels whose next event matured before the scored month. Training is a predeclared one-in-100 source-row sample; every acquired row still receives a prediction. Each compact `.npy` array maps index zero to CSV data row 2 and is bound to the source-file SHA-256 in `overall.json`.

## Security and data handling

Set DNSE credentials only as GitHub Actions repository secrets:

- `DNSE_API_KEY`
- `DNSE_API_SECRET`
- `DNSE_API_VERSION`
- `DNSE_DATE_HEADER`

Never paste credentials into issues, chat, workflow inputs, code, or artifacts. If a credential is exposed, revoke/rotate it immediately. Raw market data and prediction arrays are not committed to Git; the acquisition and benchmark workflows upload them as time-limited Actions artifacts.

## Main files

- `BENCHMARK_CONTRACT.md` — target, eligibility, ordering, metrics and integrity contract.
- `docs/TICK_PREDICTION_PROTOCOL.md` — event-level prediction protocol.
- `docs/DATA_SOURCES.md` — source acquisition, provenance and known limitations.
- `reports/monthly.md`, `reports/monthly.csv`, `reports/monthly.json` — 48 monthly rows from 2023-01 through 2026-12.
- `reports/yearly.csv`, `reports/yearly.json` — pooled yearly summaries.
- `reports/overall_report.md`, `reports/overall.json`, `reports/overall_summary.json` — benchmark results and provenance.
- `reports/hf_download_manifest.json` — per-file retrieval date, row count, timestamps, bytes and SHA-256.
- `reports/prediction_ledger_integrity.json` — SHA-256 for each row-aligned prediction/target array.
- `reports/data_quality_audit.md` — raw archive audit.
- `scripts/download_dnse_history.py` and `.github/workflows/expand-dnse-ticks.yml` — resumable DNSE backfill, pending fresh secrets and a verified board ID.

The benchmark remains a research evaluation; a strong Conditional DA does not establish net trading returns after spread, fees, latency or market impact.
