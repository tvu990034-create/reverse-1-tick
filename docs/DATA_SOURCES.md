# Historical VN30F1M Tick-Data Sources and Acquisition Plan

Review date: 12 December 2026. This inventory distinguishes a source advertised online from bytes actually acquired and audited in this workspace.

## Public trade archive

**Hugging Face:** [smtrading/VN30F1M_CSV](https://huggingface.co/datasets/smtrading/VN30F1M_CSV)

- The dataset page advertises compressed daily files with columns `DateTime`, `Volume`, `Price`, `MarketOrderType`.
- The source repository's research notes pin revision `5a2e583e8cfc7c8601e90678f56cc0a39fc52d46` and describe dates beginning 2025-09-15.
- The source research has reported different row totals at different snapshots. A Dataset Viewer number is not a local acquisition count and may lag the pinned repository head. The downloader therefore enumerates the pinned revision, downloads every filename matching `VN30F####_YYYYMMDD.csv.gz`, verifies each gzip/CSV, and records per-file rows, min/max source timestamps, bytes and SHA-256.
- `MarketOrderType` is preserved in source files, but `B/M/-` must not be mapped to aggressor side without verified documentation.
- **Workspace status:** not downloaded in this run; no row count or file hash is claimed as acquired.

## DNSE authenticated historical trade API

The documented historical endpoint is `GET /price/{symbol}/trades` on `https://openapi.dnse.com.vn`, with `boardId`, `from`, `to`, `limit`, and `nextPageToken` query fields in DNSE's SDK ([endpoint documentation](https://developers.dnse.com.vn/docs/dnse/get-history-trades/), [official SDK](https://github.com/dnse-tech/openapi-sdk/blob/main/python/dnse/api/client.py)). The adapter uses one-day request windows and paginates with `nextPageToken`. It checkpoints after each page, preserves each response body as received, verifies SHA-256, retries transient failures and honours `Retry-After` when returned. It records safe rate-limit response headers and a separate failed-day record. DNSE's published normal limits list Get Trades at 10,000 requests/hour and 100,000 requests/day ([rate-limit documentation](https://developers.dnse.com.vn/docs/guide/ratelimits/)); the default 0.5-second inter-request pause stays below the published hourly rate in the absence of a stricter account-specific limit. The API authentication requires account-specific values and HMAC signing ([authentication documentation](https://developers.dnse.com.vn/docs/guide/intro/authentication/)); no credential is embedded or printed.

Required GitHub Actions secrets: `DNSE_API_KEY`, `DNSE_API_SECRET`, `DNSE_API_VERSION`, `DNSE_DATE_HEADER`. The board ID is a CLI argument, not inferred. Provider limits, permissions, available historical depth and actual response schema must be verified from successful API responses; a requested date is not evidence that the API returned it.

The endpoint's `VN30F1M` alias is not assumed to be an exact listed contract. It is eligible for canonical next-trade matching only when response metadata supplies a documented exact contract code or a separately verified mapping. DNSE authentication uses `X-Api-Key`, `X-Signature`, and `Date` (or the configured custom date header); the signature is HMAC-SHA256 over the HTTP method/path, date and unique nonce. The date must be close to server time. A 403 quota-exceeded response is recorded as a failed day, not retried indefinitely.

## Other sources / non-canonical candidates

- Vnstock documents DNSE/SSI futures OHLCV and DNSE trades access, but provider access/entitlement and returned historical depth must be checked from actual files. A documented order-book method is not proof of historical L1/L2 archive availability.
- Stockup documents minute-bar history from August 2018 depending on account package. Minute candles are not individual matched trades and cannot be used as substitute target ticks.
- Vietstock's documented derivative ticker is a streaming product, not proof of a publicly downloadable historical archive.
- A Group7 historical candidate cited in source-repo notes reportedly covers 2021–2023, but its timezone and contract-roll rules are not sufficiently documented and some quantity values are missing. Keep it quarantined until those semantics are verified; do not report it as canonical history.

## Current source-quality view

| Source | Earliest advertised | Latest advertised | Rows advertised in references | Event type | Timezone confidence | Canonical eligibility now |
|---|---|---|---:|---|---|---|
| HF `smtrading/VN30F1M_CSV` | 2025-09-15 | snapshot dependent | Viewer snapshot reported 21,371,469; source repo later reported 28,570,664 | Individual trades (third-party provenance) | Must verify against raw timestamps | Candidate; not downloaded here |
| DNSE historical API | Entitlement-dependent | Entitlement-dependent | Not known until pages retrieved | Historical trade records | API docs indicate Vietnam-local trade times; verify response | Candidate; missing secrets/board configuration |
| Group7 candidate | 2021-01-15 (source-repo note) | 2023-12-20 (source-repo note) | 2,147,855 (source-repo note) | Claimed tick rows | Unverified | Quarantined |
| Vnstock DNSE/SSI | Request-dependent | Request-dependent | Not known | Trades / OHLCV depending method | Must verify per provider | Do not assume historical availability |
| Stockup | 2018-08 (minute bars) | Request-dependent | Not known | 1-minute bars | Must verify raw export | Not a trade-tick target source |

All reported source-repo numbers above are secondary source-research statements, not freshly downloaded counts in this run. The local `source_inventory.csv` records the workspace acquisition state separately.

## Acquisition procedure

1. Download all daily files for the pinned HF revision with `scripts/download_hf_archive.py`.
2. Use the Actions-only DNSE downloader for account-enabled dates, with one local day per request and pagination.
3. Preserve raw archives unchanged; store manifests/hashes in `data/manifests/` and raw binary files under ignored `data/raw/`.
4. Audit each file's symbol, contract, row count, timestamps, timezone, price/volume validity, duplicates, ordering and gaps.
5. Compare overlapping sources by timestamp, exact contract, price and size. Any ambiguous/disagreeing matches remain flagged.
6. Promote a feed to canonical only after event semantics and contract/timezone mapping have passed the audit.

## Data still missing / uncertain

- Verified individual trade ticks before 2025-09-15.
- Officially documented mapping of HF `MarketOrderType` categories to aggressor side.
- Archived historical best-bid/ask or L2 snapshots.
- Contract metadata and roll mappings where the feed exposes only a continuous alias.
- Verified completeness of DNSE historical access for every date from 2023 to 2026.
