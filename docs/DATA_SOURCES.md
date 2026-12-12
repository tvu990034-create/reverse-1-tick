# VN30F1M Historical Tick Data — Acquisition and Quality Audit

Review date: 13 December 2026. This document separates acquired bytes from public source claims and quarantined candidates.

## 1. Acquired public Hugging Face archive

Source: [`smtrading/VN30F1M_CSV`](https://huggingface.co/datasets/smtrading/VN30F1M_CSV)
Pinned revision: `5a2e583e8cfc7c8601e90678f56cc0a39fc52d46`.

| Field | Verified result |
|---|---:|
| Raw files acquired and gzip/CSV-verified | 305 / 305 |
| Failed files | 0 |
| Rows | 28,570,664 |
| Total compressed file size | 107,384,731 bytes |
| Earliest source timestamp | 2025-09-15 09:00:00.000001 |
| Latest source timestamp | 2026-12-11 14:45:00.117963 |
| Available year split | 2025: 6,677,486 rows / 74 files; 2026: 21,893,178 rows / 231 files |
| Contract-like file-name identities | 16 (`VN30F2509` through `VN30F2612`) |
| Calendar months with files | 16 (2025-09 through 2026-12) |

The pinned snapshot has daily gzip files named `VN30F####_YYYYMMDD.csv.gz` with source fields `DateTime`, `Price`, `Volume`, and `MarketOrderType`. The file-name expiry suffix is used as an exact contract ID for matching within this archive. This is the source's own partitioning convention, not an independently verified exchange contract master. The archive rows are treated as matched-trade candidates; public metadata does not establish official exchange provenance or complete capture of every execution.

Per-file row counts, first/last timestamps, retrieval timestamp, source URL, revision, byte size and SHA-256 are preserved in [`reports/hf_download_manifest.json`](../reports/hf_download_manifest.json). The raw daily gzip bytes were preserved and are retained in the acquisition Actions artifact, not Git.

### Raw data audit

| Check | Result |
|---|---:|
| Non-positive or non-finite prices | 0 |
| Negative or non-finite volumes | 0 |
| Adjacent equal-timestamp pairs | 0 |
| Duplicate full rows across available fields | 0 |
| Out-of-order daily files | 0 |
| Out-of-order adjacent rows | 0 |
| Missing/empty daily files among the 305 pinned file paths | 0 |

The downloaded schema does not expose a provider event ID or exchange sequence. An exact duplicate-ID audit is therefore impossible; identical-value rows are not arbitrarily deduplicated. Observed timestamps are unique within each file, so same-timestamp tie-breaking was not needed for this archive. The runner preserves source row order within each daily file.

### Source limitations

- `DateTime` is timezone-naive. The archive does not formally specify its timezone. `Asia/Ho_Chi_Minh` is a working assumption, not a verified source fact.
- `MarketOrderType` categories (such as `B`, `M`, `-`) are preserved but not interpreted as aggressor `BUY`/`SELL` values without documentation.
- The uploader is not independently verified as DNSE or an official exchange export.
- Exchange-universe completeness and missing-date completeness cannot be independently established from the dataset card and downloaded files alone.
- Exact expiry identity is inferred from the source filename; it is not cross-checked against an authoritative contract definition.

Consequently, benchmark coverage is over the 28,570,664 candidate trade rows acquired from this pinned archive, not all trades executed on the exchange.

## 2. DNSE Historical Trades API — Not yet acquired

DNSE documents `GET https://openapi.dnse.com.vn/price/{symbol}/trades`. The documented query supports `boardId`, `from`, `to`, `limit`, and `nextPageToken`; one request's `from`/`to` interval must not exceed one day. The response schema includes `matchPrice`, `matchQtty`, trade time, `side`, and pagination token. See [DNSE history-trades API](https://developers.dnse.com.vn/docs/dnse/get-history-trades/).

Authentication is account-specific and uses HMAC-signed request headers (API key, signature and date/header configuration); see [DNSE authentication documentation](https://developers.dnse.com.vn/docs/guide/intro/authentication/). A fresh timestamp/nonce is needed per signed request. The downloader uses environment variables/GitHub Actions secrets, per-day checkpoints, page pagination, retries and failed-date records.

**No DNSE requests were made for this benchmark.** The credentials pasted into the conversation were exposed and must be revoked/rotated; they were not used. After rotation, configure `DNSE_API_KEY`, `DNSE_API_SECRET`, `DNSE_API_VERSION` and `DNSE_DATE_HEADER` as repository secrets, and supply a verified derivative `boardId`. Do not reuse the exposed values.

The continuous `VN30F1M` alias does not by itself identify a fixed expiry. The loader only promotes rows when an exact contract identity is documented in response metadata; otherwise, records remain unmatched. A successful HTTP request is not proof of historical depth or completeness; every date/page must be audited from returned bytes.

## 3. Cross-check of the existing `reverse` research repository

The `reverse` repository's `main` branch and its `data/dnse-oos-stream`, `experiment/dnse-fresh-oos-acquisition-20261208`, and tick-related experiment branches were inspected. Their Git trees contain `VN30F1M_5m.csv` and small 5-minute test files, but no raw matched-trade tick archive.

The retained `dnse-public-tick-horizon-benchmark` Actions artifact is a result package (CSV/JSON plus a source-revision pointer), not raw trades. Despite its artifact name, its own JSON records `tick_source=smtrading/VN30F1M_CSV` and the same pinned revision used by this project; it reports 28,182,523 input ticks for that separate horizon experiment. That count is not treated as an independent source or substituted for this run's fresh 305-file recount. A separate `dnse-collection-blocked` artifact contains a status note stating that no market data was fetched.

Therefore, there was no raw tick tape to copy from `reverse`, and its saved DNSE-labelled reports do not demonstrate that DNSE historical trades had been acquired. The canonical benchmark here uses the pinned HF archive downloaded and counted directly; DNSE remains pending.

## 4. Group7 2021–2023 candidate — Quarantined

A separate Group7 candidate reported in the source-repository research inventory has 2,147,855 rows from 2021-01-15 to 2023-12-20. It is not part of the canonical benchmark because timezone interpretation and expiry/roll identity are unresolved and approximately 4.55% of its rows have missing quantity. Its advertised count/date range are not locally revalidated in this run. Do not combine it with the HF archive unless the actual data bytes and semantics have been checked.

## 5. Source inventory summary

| Source | Earliest | Latest | Rows locally acquired | Event type | Timezone confidence | Eligibility |
|---|---|---|---:|---|---|---|
| HF pinned archive | 2025-09-15 | 2026-12-11 | 28,570,664 | Source-reported individual trades / candidate matched events | Unverified; Vietnam local time assumed | Used provisionally; provenance and completeness unverified |
| DNSE API | Not retrieved | Not retrieved | 0 | Historical trade response when configured | Documentation indicates Vietnam-local timestamp | Pending rotated secrets and derivative board ID |
| Group7 candidate | 2021-01-15 (reported) | 2023-12-20 (reported) | 0 canonical rows | Candidate tick records | Unverified | Quarantined |

## 6. Historical gaps

The canonical downloaded HF archive begins on 2025-09-15. Therefore, 2023, 2024, and January–August 2025 remain N/A in the monthly report. N/A means no canonical archive file was acquired for that period; it does not mean there were no exchange trades. DNSE backfill and Group7 verification are required before those periods can be evaluated.

## 7. Reproducible acquisition and validation

1. Enumerate files at the pinned HF revision; do not rely on a Dataset Viewer row count.
2. Download every daily file, verify gzip/CSV schema, and record rows, source timestamps, retrieval time, bytes, SHA-256 and explicit failures.
3. Preserve raw files unchanged outside Git.
4. Validate positive finite price, non-negative finite volume, timestamps, source ordering, duplicate rows, and exact file-name contract identity.
5. Compare independent sources by exact timestamp, contract, price and quantity; no fuzzy matching or continuous-alias cross-roll matching.
6. Promote a feed to fully canonical only after official event semantics, exact contract mapping, timezone and source completeness are independently verified.
