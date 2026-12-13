# VN30F1M market-data acquisition map

## Why more than one dataset is needed

The active target is the next contiguous five-minute candle's open-to-close direction. Retain the rawest available observations and their availability timestamps; no single discovered source contains everything.

| Dataset | Required fields | Best use | Verified availability |
|---|---|---|---|
| 1-minute futures bars | timestamp, OHLC, volume, total value if available | 2018+ context, resampling, gap/session checks | Vnstock documents continuous VN30F1M OHLCV from DNSE/SSI; Stockup states minute history starts Aug 2018. Access depth/provider limits may apply. |
| Individual trades | exchange timestamp, price, quantity, contract, aggressor side only if documented | trade intensity, tick returns, volume-at-price, inter-trade timing | Public HF archive below; Vnstock documents DNSE futures trades, but actual historical depth depends on provider/API access. |
| Historical quotes/order book | timestamp, bid/ask prices and sizes at each level | spread, quote imbalance, OFI, queue dynamics | Not present in the public HF tick schema. Vnstock documents an order-book method, but that alone does not establish historical quote archives. |
| Spot/index + futures | synchronized timestamps, spot index, futures price | basis, lead/lag, fair-value context | Must be acquired separately; do not synthesize contemporaneous spot from futures. |
| Contract metadata | contract code, expiry, multiplier, tick size, roll date | roll-safe features and labels | Required to prevent continuous-contract roll jumps being mistaken for market moves. |

## Sources found

1. **Public trade/tick archive:** https://huggingface.co/datasets/smtrading/VN30F1M_CSV. Dataset Viewer showed 21,371,469 rows, schema DateTime, Volume, Price, MarketOrderType, with data starting 2025-09-15. The source declares Apache-2.0. The uploader's upstream provenance is not independently attested as an official DNSE export. Preserve B/M/- literally; do not infer buy/sell aggressor meaning.
2. **Historical 1-minute bars:** https://stockup.vn/vn30f1m/du-lieu-lich-su/ states it stores minute bars for VN30 futures contracts from August 2018 and offers deeper history according to account package. Its documentation says the continuous F1M series stitches nearest-month contracts without price adjustment; roll dates must be retained.
3. **Programmatic futures data:** https://www.vnstocks.com/docs/vnstock/v6/thi-truong-market documents futures("VN30F1M").ohlcv(start, end, interval) for DNSE/SSI, trades(start, end, limit, board) for DNSE, and order_book() for DNSE/TCBS. Treat trades history as provider/entitlement-dependent. An order-book method is not proof that historical depth is available.
4. **Live detailed derivative trades:** https://datafeed.vietstock.vn/Streaming documents A-DERIVATIVE-TICKER:VN30F1M with trade timestamp, price, volume, total volume and total value. This is a streaming product, not a free historical archive.

## Download the public tick archive

~~~
pip install -r requirements.txt
python scripts/prepare_dnse_tick_training.py --download
~~~

This downloads the published compressed daily files to ignored local storage and writes a file-level SHA-256 inventory plus five-minute features and canonical target joins. Do not commit raw archives or generated Parquet files to Git; use the pinned upstream revision and manifest for reproducibility.

## Acquire longer 1-minute and trade history

Install Vnstock separately (optional; not a mandatory project dependency):

~~~
pip install vnstock
python scripts/acquire_vn30f1m_vnstock.py --start 2023-01-01 --end 2026-12-09 --source dnse
~~~

The adapter saves raw provider responses locally under data/raw/provider_vnstock/. Run again with --source ssi if DNSE does not provide the requested historical range. Provider permissions, rate limits, and actual returned dates must be recorded from the output manifest. The script does not claim that requested dates were returned.

## What is still missing

- Verified tick coverage before 2025-09-15, especially 2024.
- Historical bid/ask quote and multi-level order-book snapshots.
- A documented mapping from MarketOrderType categories to aggressor side.
- Synchronized VN30 spot-index history and contract-specific futures history/roll metadata.

Until those are obtained, do not report tick-based 2024 results, quote-based OFI/queue imbalance, or full-history tick coverage. Use one-minute OHLCV for longer context and the available tick subset for microstructure experiments; keep the two source types clearly distinguished.

## Training-data rules

- Preserve raw source files, source timestamps, provider, contract code, retrieval time, and checksums.
- Convert timestamps only with a documented source timezone; never infer timezone from values alone.
- Join features only after their availability time. A completed five-minute feature bucket may predict the next contiguous five-minute candle, not the candle already used to build the feature.
- Split chronologically by trading date and contract regime. Fit transformations on training data only.
- Do not interpolate missing trades, quotes, or bars; do not invent bid/ask or aggressor-side fields.


## Acquisition priority and hard availability boundaries

1. **Long-history 1-minute OHLCV (highest immediate value):** request the maximum permitted history from Stockup (documented from Aug 2018; depth depends on account package) and independently retrieve DNSE/SSI through Vnstock. Save provider-native contract codes where possible, not only the stitched continuous symbol. Record returned coverage, timezone, interval, contract code, roll dates, and SHA-256. Never assume the requested start date was fulfilled.
2. **Trade/tick archive (microstructure):** download all currently published files from `smtrading/VN30F1M_CSV`. The currently indexed viewer shows roughly 21.4–22.2M rows spanning 2025-09-15 to 2026-09-15, but the third-party uploader's upstream provenance is not independently verified. It cannot supply 2024. Do not infer aggressor side from B/M/-.
3. **Historical quotes/depth (high-value missing source):** ask DNSE/SSI/TCBS/Vietstock for an explicitly historical, timestamped VN30 futures best-bid/ask and preferably multi-level depth export. Required fields: exchange timestamp, contract code, bid/ask price and size at each level, sequence/update ID, and source timezone. Vnstock documents a futures `order_book()` method, but its existence alone does not prove historical replay is available. Vietstock's documented derivative ticker is a live trade stream, not historical L2. Do not use SSI's account `orderBook` endpoint as market-wide exchange depth; it describes the customer's own orders/history.
4. **Synchronized spot/index context:** acquire VN30 index minute bars with timestamps and source metadata, then align by exchange time with the exact futures contract. Do not fabricate spot values from futures or use daily close values intraday.
5. **Contract/roll reference:** retain each listed contract's exact code, expiry, first/last trading dates, multiplier, tick size, settlement and roll mapping. Continuous F1M series may jump at rolls; Stockup explicitly says its continuous series is stitched without price adjustment. Prefer individual contract data and construct a documented causal roll series.

### Minimum training-data package

- Canonical futures: 1-minute OHLCV from 2018 onward if obtainable; preserve raw and normalized copies.
- Tick/trades: all available individual trades with timestamp, price, quantity, contract, and only documented side fields.
- Quotes: historical L1/L2 only if a provider can supply actual archived snapshots; otherwise mark unavailable.
- Context: synchronized VN30 spot/index bars and contract/expiry/roll metadata.
- Every source: retrieval timestamp, provider, license/terms, timezone, raw-file hash, actual min/max timestamps, row count, trading-session count, missing-session report, duplicate count, and schema version.

Do not commit raw market-data archives or generated Parquet files to Git. Commit acquisition code, source documentation, manifests/templates, and model code. Keep provider credentials outside the repository. If a source requires a paid entitlement or authenticated account, report that blocker rather than bypassing it.
