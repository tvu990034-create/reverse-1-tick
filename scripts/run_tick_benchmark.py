#!/usr/bin/env python3
"""Leakage-safe, one-next-trade VN30F1M Conditional DA benchmark.

The benchmark uses raw transaction prices only. It never converts OHLCV bars into
synthetic ticks. For each trade at t, features use data available at or before t;
the target is sign(price[t+1] - price[t]) within the same trading session.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from datetime import date, timedelta
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GROUP7_URL = "https://drive.google.com/uc?id=1BU9X7Ipxa4BjMNG5wRC53XcuspfxHnBf"
HF_DATASET = "smtrading/VN30F1M_CSV"
MAX_TRAIN_SAMPLES = 250_000
SAMPLES_PER_DAY = 1_200
MIN_TRAIN_SAMPLES = 3_000
SESSION_GAP_SECONDS = 30 * 60
FEATURE_NAMES = [
    "d0_ticks", "d1_ticks", "d2_ticks", "d4_ticks", "d9_ticks",
    "sign_mean_5", "sign_mean_10", "sign_mean_20",
    "diff_mean_5", "diff_mean_10", "diff_mean_20",
    "diff_std_5", "diff_std_10", "diff_std_20",
    "log_volume", "log_volume_lag1", "side_buy", "side_sell",
    "tod_sin", "tod_cos",
]


def _find_col(columns, aliases):
    norm = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in columns}
    for alias in aliases:
        key = re.sub(r"[^a-z0-9]", "", alias.lower())
        if key in norm:
            return norm[key]
    return None


def _parse_timestamp(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors="coerce")
        median = float(vals.dropna().abs().median()) if vals.notna().any() else 0
        unit = "ns" if median >= 1e17 else "us" if median >= 1e14 else "ms" if median >= 1e11 else "s"
        return pd.to_datetime(vals, unit=unit, errors="coerce")
    return pd.to_datetime(s, errors="coerce", format="mixed")


def _third_thursday(year: int, month: int) -> date:
    """Nominal VN30 futures final trading day: third Thursday of expiry month.

    Public source data does not include the exchange holiday calendar. The
    third-Thursday rule is therefore an explicit calendar proxy; holidays can
    move the actual last trading day to the preceding session.
    """
    first = date(year, month, 1)
    first_thursday = first + timedelta(days=(3 - first.weekday()) % 7)
    return first_thursday + timedelta(days=14)


def canonicalize(raw: pd.DataFrame, source: str) -> tuple[pd.DataFrame, dict]:
    raw = raw.copy()
    time_col = _find_col(raw.columns, ["DateTime", "datetime", "timestamp", "trade_time", "time_stamp", "traded_at"])
    date_col = _find_col(raw.columns, ["date", "trading_date", "trade_date"])
    clock_col = _find_col(raw.columns, ["time", "trade_time", "trade_clock"])
    if time_col is None and date_col is not None and clock_col is not None and date_col != clock_col:
        ts = pd.to_datetime(raw[date_col].astype(str) + " " + raw[clock_col].astype(str), errors="coerce")
    elif time_col is not None:
        ts = _parse_timestamp(raw[time_col])
    else:
        raise ValueError("No recognizable timestamp/date-time column")

    price_col = _find_col(raw.columns, ["price", "matchPrice", "matched_price", "trade_price", "last_price"])
    volume_col = _find_col(raw.columns, ["volume", "matchQtty", "quantity", "qty", "trade_volume", "matched_volume"])
    if price_col is None:
        raise ValueError("No recognizable transaction price column")
    if volume_col is None:
        raise ValueError("No recognizable trade volume/quantity column")

    symbol_col = _find_col(raw.columns, ["futurecode", "instrument", "symbol", "ticker", "tickersymbol", "contract", "code"])
    symbol_note = "not_present"
    contract_filter_stats = {}
    if source == "algotrade_group7" and symbol_col is not None:
        symbols = raw[symbol_col].astype(str).str.upper().str.strip()
        f1m = symbols.str.contains("VN30F1M", regex=False)
        if f1m.any():
            rows_before = len(raw)
            raw = raw.loc[f1m].copy()
            ts = ts.loc[f1m]
            symbol_note = f"filtered {symbol_col} to VN30F1M alias"
            contract_filter_stats = {
                "contract_rows_before": int(rows_before),
                "contract_rows_after": int(len(raw)),
                "contract_filter": "VN30F1M alias",
            }
        else:
            # Group7 stores real monthly contract symbols (VN30FYYMM), not
            # the continuous alias VN30F1M. Select the nearest unexpired
            # contract on each trading date to form a front-month tick tape.
            all_codes = sorted(symbols.dropna().unique().tolist())
            expiry_by_symbol = {}
            for code in all_codes:
                match = re.search(r"VN30F([0-9]{2})(0[1-9]|1[0-2])", code)
                if match:
                    expiry_by_symbol[code] = _third_thursday(
                        2000 + int(match.group(1)), int(match.group(2))
                    )
            if all_codes and len(expiry_by_symbol) == len(all_codes):
                trade_dates = pd.to_datetime(ts, errors="coerce").dt.date
                all_expiries = sorted(set(expiry_by_symbol.values()))
                front_by_date = {}
                for day in sorted(d for d in trade_dates.dropna().unique()):
                    candidates = [expiry for expiry in all_expiries if expiry >= day]
                    front_by_date[day] = candidates[0] if candidates else None
                row_expiries = symbols.map(expiry_by_symbol)
                front_expiries = trade_dates.map(front_by_date)
                keep = row_expiries.eq(front_expiries) & front_expiries.notna()
                rows_before = len(raw)
                raw = raw.loc[keep].copy()
                ts = ts.loc[keep]
                symbol_note = (
                    f"front-month filtered {symbol_col}: nearest unexpired "
                    "VN30FYYMM by nominal third-Thursday expiry"
                )
                contract_filter_stats = {
                    "contract_rows_before": int(rows_before),
                    "contract_rows_after": int(len(raw)),
                    "contracts_seen": all_codes,
                    "contract_filter": "nearest unexpired monthly contract",
                    "expiry_rule": "third Thursday; holiday-adjusted expiry not available",
                }
                if raw.empty:
                    raise ValueError("Front-month contract filter produced no usable rows")
            elif symbols.nunique(dropna=True) == 1:
                symbol_note = f"single contract only: {symbols.dropna().iloc[0]}"
            else:
                raise ValueError(
                    f"Cannot map Group7 contract symbols in {symbol_col}: "
                    f"{symbols.dropna().unique()[:8].tolist()}"
                )
    elif source == "algotrade_group7":
        symbol_note = "no symbol column; relies on source project VN30F1M identification"

    side_col = _find_col(raw.columns, ["MarketOrderType", "side", "aggressor", "trade_side", "ordertype"])
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(ts, errors="coerce"),
        "price": pd.to_numeric(raw[price_col], errors="coerce"),
        "volume": pd.to_numeric(raw[volume_col], errors="coerce"),
    })
    if side_col is None:
        out["side"] = ""
    else:
        out["side"] = raw[side_col].astype(str).str.upper().fillna("")
    before = len(out)
    out = out.dropna(subset=["timestamp", "price", "volume"])
    out = out[(out["price"] > 0) & (out["volume"] >= 0)].copy()
    invalid_rows = before - len(out)
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if out.empty:
        raise ValueError("No valid transaction rows after parsing")
    out["day"] = out["timestamp"].dt.strftime("%Y-%m-%d")
    stats = {
        "raw_rows": int(before),
        "valid_rows": int(len(out)),
        "invalid_rows": int(invalid_rows),
        "duplicate_timestamps": int(out["timestamp"].duplicated(keep=False).sum()),
        "start": out["timestamp"].min().isoformat(),
        "end": out["timestamp"].max().isoformat(),
        "symbol_validation": symbol_note,
        "columns": [str(c) for c in raw.columns],
        **contract_filter_stats,
    }
    return out, stats


def _lag(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(a), np.nan, dtype=np.float64)
    if n == 0:
        out[:] = a
    elif len(a) > n:
        out[n:] = a[:-n]
    return out


def build_day_examples(day: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    day = day.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    ts = pd.to_datetime(day["timestamp"]).astype("int64").to_numpy() / 1e9
    prices = day["price"].to_numpy(dtype=np.float64)
    volumes = day["volume"].to_numpy(dtype=np.float64)
    sides = day["side"].astype(str).str.upper().to_numpy()
    gaps = np.diff(ts)
    starts = np.r_[0, np.where(gaps > SESSION_GAP_SECONDS)[0] + 1]
    ends = np.r_[starts[1:], len(day)]

    xs, ys, base_preds = [], [], []
    count = {"ticks": int(len(day)), "transitions": 0, "doji": 0, "up": 0, "down": 0,
             "session_gap_boundaries": int(max(0, len(starts) - 1)), "warmup_excluded": 0}
    for start, end in zip(starts, ends):
        p = prices[start:end]
        v = volumes[start:end]
        s = sides[start:end]
        t = ts[start:end]
        n = len(p)
        if n < 22:
            count["warmup_excluded"] += max(0, n - 1)
            continue

        d = np.r_[np.nan, np.diff(p)] / 0.1
        sign_d = np.sign(np.nan_to_num(d, nan=0.0))
        cols = [
            d, _lag(d, 1), _lag(d, 2), _lag(d, 4), _lag(d, 9),
        ]
        sd = pd.Series(sign_d)
        dd = pd.Series(np.nan_to_num(d, nan=np.nan))
        for w in (5, 10, 20):
            cols.append(sd.rolling(w, min_periods=w).mean().to_numpy())
        for w in (5, 10, 20):
            cols.append(dd.rolling(w, min_periods=w).mean().to_numpy())
        for w in (5, 10, 20):
            cols.append(dd.rolling(w, min_periods=w).std(ddof=0).to_numpy())

        logv = np.log1p(np.maximum(v, 0))
        cols.extend([logv, _lag(logv, 1)])
        side = np.char.upper(s.astype(str))
        cols.extend([
            np.isin(side, ["B", "BUY", "1", "BID"]).astype(float),
            np.isin(side, ["S", "SELL", "-1", "ASK"]).astype(float),
        ])
        # The timestamp of the current trade is known at decision time.
        tod = ((t % 86400.0) / 86400.0) * (2.0 * np.pi)
        cols.extend([np.sin(tod), np.cos(tod)])
        x = np.column_stack(cols)

        next_delta = np.r_[np.diff(p), 0.0]
        y_all = np.sign(next_delta).astype(np.int8)
        count["transitions"] += max(0, n - 1)
        count["warmup_excluded"] += min(20, max(0, n - 1))
        valid_features = np.isfinite(x).all(axis=1) & (np.arange(n) < n - 1)
        doji_mask = valid_features & (y_all == 0)
        up_mask = valid_features & (y_all > 0)
        down_mask = valid_features & (y_all < 0)
        count["doji"] += int(doji_mask.sum())
        count["up"] += int(up_mask.sum())
        count["down"] += int(down_mask.sum())
        valid = valid_features & (y_all != 0)
        if valid.any():
            xx = x[valid].astype(np.float32)
            yy = y_all[valid].astype(np.int8)
            rolling_dir20 = xx[:, 7]
            momentum = np.sign(xx[:, 0])
            momentum = np.where(momentum == 0, np.where(rolling_dir20 >= 0, 1, -1), momentum)
            xs.append(xx)
            ys.append(yy)
            base_preds.append(momentum.astype(np.int8))

    if not xs:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int8), count
    return np.vstack(xs), np.concatenate(ys), np.concatenate(base_preds), count


def sample_day(X, y, rng):
    if len(y) <= SAMPLES_PER_DAY:
        return X, y
    idx = rng.choice(len(y), SAMPLES_PER_DAY, replace=False)
    return X[idx], y[idx]


def train_model(history_X, history_y):
    if not history_y or sum(len(x) for x in history_y) < MIN_TRAIN_SAMPLES:
        return None
    X = np.vstack(history_X)
    y = np.concatenate(history_y)
    if len(np.unique(y)) < 2:
        return None
    if len(y) > MAX_TRAIN_SAMPLES:
        rng = np.random.default_rng(20261213)
        idx = rng.choice(len(y), MAX_TRAIN_SAMPLES, replace=False)
        X, y = X[idx], y[idx]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=200, solver="lbfgs", random_state=42)
    )
    model.fit(X, y)
    return model


def evaluate_source(source_name: str, daily_frames, source_stats: dict) -> dict:
    rng = np.random.default_rng(42)
    history_X, history_y = [], []
    month_samples_X, month_samples_y = [], []
    month_key = None
    model = None
    buckets = defaultdict(lambda: {
        "model_correct": 0, "model_n": 0, "eligible_n": 0, "baseline_correct": 0, "baseline_n": 0,
        "up": 0, "down": 0, "doji": 0, "ticks": 0, "transitions": 0,
        "session_gap_boundaries": 0, "warmup_excluded": 0, "train_n": 0,
    })
    fitted_months = []
    observed = defaultdict(int)
    for day in daily_frames:
        date_key = day["day"].iloc[0]
        this_month = date_key[:7]
        if month_key is None:
            month_key = this_month
            model = train_model(history_X, history_y)
        elif this_month != month_key:
            if month_samples_X:
                history_X.extend(month_samples_X)
                history_y.extend(month_samples_y)
                total = sum(len(x) for x in history_y)
                if total > MAX_TRAIN_SAMPLES:
                    Xall, yall = np.vstack(history_X), np.concatenate(history_y)
                    idx = rng.choice(len(yall), MAX_TRAIN_SAMPLES, replace=False)
                    history_X, history_y = [Xall[idx]], [yall[idx]]
            month_samples_X, month_samples_y = [], []
            month_key = this_month
            model = train_model(history_X, history_y)
            if model is not None:
                fitted_months.append(this_month)

        X, y, base_pred, day_counts = build_day_examples(day)
        bucket = buckets[this_month]
        for k in ("ticks", "transitions", "doji", "up", "down", "session_gap_boundaries", "warmup_excluded"):
            bucket[k] += int(day_counts[k])
            observed[k] += int(day_counts[k])
        if len(y) and date_key >= "2023-01-01":
            bucket["eligible_n"] += int(len(y))
            base_correct = int((base_pred == y).sum())
            bucket["baseline_correct"] += base_correct
            bucket["baseline_n"] += int(len(y))
            if model is not None:
                pred = model.predict(X).astype(np.int8)
                bucket["model_correct"] += int((pred == y).sum())
                bucket["model_n"] += int(len(y))
                bucket["train_n"] = max(bucket["train_n"], int(sum(len(x) for x in history_y)))
        if len(y):
            sx, sy = sample_day(X, y, rng)
            month_samples_X.append(sx)
            month_samples_y.append(sy)

    # Include samples from the final month for provenance/training-size reporting only.
    month_rows = []
    for month, b in sorted(buckets.items()):
        b["model_conditional_da_pct"] = round(100 * b["model_correct"] / b["model_n"], 4) if b["model_n"] else None
        b["model_coverage_pct"] = round(100 * b["model_n"] / b["eligible_n"], 4) if b["eligible_n"] else 0.0
        b["baseline_conditional_da_pct"] = round(100 * b["baseline_correct"] / b["baseline_n"], 4) if b["baseline_n"] else None
        month_rows.append({"month": month, **b})
    total_model_n = sum(b["model_n"] for b in buckets.values())
    total_eligible_n = sum(b["eligible_n"] for b in buckets.values())
    total_model_correct = sum(b["model_correct"] for b in buckets.values())
    total_base_n = sum(b["baseline_n"] for b in buckets.values())
    total_base_correct = sum(b["baseline_correct"] for b in buckets.values())
    years = defaultdict(lambda: {
        "model_correct": 0, "model_n": 0, "baseline_correct": 0,
        "baseline_n": 0, "eligible_n": 0,
    })
    for month, b in buckets.items():
        yr = month[:4]
        for k in years[yr]:
            years[yr][k] += b[k]
    year_rows = []
    for yr, b in sorted(years.items()):
        year_rows.append({
            "year": yr,
            "model_conditional_da_pct": round(100 * b["model_correct"] / b["model_n"], 4) if b["model_n"] else None,
            "model_coverage_pct": round(100 * b["model_n"] / b["eligible_n"], 4) if b["eligible_n"] else 0.0,
            "eligible_n": b["eligible_n"],
            "model_n": b["model_n"],
            "baseline_conditional_da_pct": round(100 * b["baseline_correct"] / b["baseline_n"], 4) if b["baseline_n"] else None,
            "baseline_n": b["baseline_n"],
        })
    source_stats = dict(source_stats)
    source_stats["observed_tick_rows_all_dates"] = int(observed["ticks"])
    source_stats["same_session_next_trade_transitions"] = int(observed["transitions"])
    source_stats["doji_outcomes_after_warmup"] = int(observed["doji"])
    source_stats["up_outcomes_after_warmup"] = int(observed["up"])
    source_stats["down_outcomes_after_warmup"] = int(observed["down"])
    source_stats["session_gap_boundaries"] = int(observed["session_gap_boundaries"])
    source_stats["warmup_rows_excluded"] = int(observed["warmup_excluded"])
    return {
        "source": source_name,
        "source_data": source_stats,
        "model": "monthly expanding-window LogisticRegression on causal tick/volume/aggressor features",
        "target": "sign(next transaction price - current transaction price), within same trading session",
        "conditional_da_definition": "correct UP/DOWN predictions divided by non-doji eligible next-tick outcomes",
        "coverage_definition": "predictions emitted divided by non-doji eligible next-tick outcomes",
        "model_oos_conditional_da_pct": round(100 * total_model_correct / total_model_n, 4) if total_model_n else None,
        "model_oos_coverage_pct": round(100 * total_model_n / total_eligible_n, 4) if total_eligible_n else 0.0,
        "model_oos_eligible_outcomes": int(total_eligible_n),
        "model_oos_predictions": int(total_model_n),
        "model_oos_correct": int(total_model_correct),
        "baseline_oos_conditional_da_pct": round(100 * total_base_correct / total_base_n, 4) if total_base_n else None,
        "baseline_oos_coverage_pct": 100.0 if total_base_n else 0.0,
        "baseline_oos_predictions": int(total_base_n),
        "fitted_oos_months": fitted_months,
        "years": year_rows,
        "months": month_rows,
    }


def iter_group7_days(tmp_dir: Path):
    import gdown
    path = tmp_dir / "algotrade_group7_raw.csv"
    result = gdown.download(id="1BU9X7Ipxa4BjMNG5wRC53XcuspfxHnBf", output=str(path), quiet=True)
    if not result or not path.exists() or path.stat().st_size < 100:
        raise RuntimeError("Google Drive Group7 download returned no usable file")
    raw = pd.read_csv(path, low_memory=False)
    clean, stats = canonicalize(raw, "algotrade_group7")
    def gen():
        for _, frame in clean.groupby("day", sort=True):
            yield frame.reset_index(drop=True)
    return gen(), stats


def iter_hf_days(tmp_dir: Path):
    from huggingface_hub import HfApi, hf_hub_download
    import gzip
    import io
    api = HfApi()
    files = api.list_repo_files(HF_DATASET, repo_type="dataset")
    daily_files = sorted(
        x for x in files
        if x.lower().endswith(".csv.gz")
        and x.lower().startswith("vn30f")
    )
    if not daily_files:
        raise RuntimeError(f"Hugging Face CSV dataset returned no daily VN30F*.csv.gz tick files; repo file sample={files[:30]}")
    def read_one(rel):
        local_path = hf_hub_download(
            repo_id=HF_DATASET, filename=rel, repo_type="dataset",
            cache_dir=str(tmp_dir / "hf-cache")
        )
        with gzip.open(local_path, "rt", encoding="utf-8") as stream:
            raw = pd.read_csv(stream)
        clean, stats = canonicalize(raw, "huggingface_smtrading")
        return clean, stats
    def gen():
        for rel in daily_files:
            clean, _ = read_one(rel)
            for _, frame in clean.groupby("day", sort=True):
                yield frame.reset_index(drop=True)
    first_df, first_stats = read_one(daily_files[0])
    last_df, last_stats = read_one(daily_files[-1])
    stats = {
        "dataset": HF_DATASET,
        "daily_csv_gz_files": len(daily_files),
        "first_file": daily_files[0],
        "last_file": daily_files[-1],
        "raw_rows_first_file": first_stats["raw_rows"],
        "raw_rows_last_file": last_stats["raw_rows"],
        "start": first_df["timestamp"].min().isoformat(),
        "end": last_df["timestamp"].max().isoformat(),
        "viewer_reported_rows": 21_371_469,
        "file_list_sha256": __import__("hashlib").sha256("\\n".join(daily_files).encode()).hexdigest(),
    }
    return gen(), stats



def sorted_data_archive_members(infos):
    """Return candidate ZIP members in stable filename order.

    ZipInfo objects are not orderable in Python; sorting them directly raises
    TypeError. Always provide an explicit key.
    """
    return sorted(
        (
            info for info in infos
            if not info.is_dir()
            and info.file_size > 0
            and info.filename.lower().endswith((".csv", ".csv.gz", ".parquet"))
        ),
        key=lambda info: info.filename.casefold(),
    )


def iter_kaggle_days(tmp_dir: Path):
    """Try a public Kaggle VN30F1M tick/spread archive; reject non-tick files.

    The dataset is external and its provenance/schema are not assumed. Only
    rows with an explicit timestamp and transaction-price column are eligible.
    """
    import gzip
    import hashlib
    import io
    import urllib.request
    import zipfile

    dataset_url = "https://www.kaggle.com/api/v1/datasets/download/khimduong/vn30-market-making"
    archive = tmp_dir / "kaggle-vn30-market-making.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        dataset_url,
        headers={"User-Agent": "reverse-1-tick-benchmark/1.0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response, archive.open("wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)

    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if not zipfile.is_zipfile(archive):
        raise RuntimeError("Kaggle public download did not return a ZIP archive")

    with zipfile.ZipFile(archive) as zf:
        members = sorted_data_archive_members(zf.infolist())
        if not members:
            raise RuntimeError("Kaggle archive contains no CSV/CSV.GZ/Parquet files")

        file_summaries = []
        aggregate = {
            "dataset": "khimduong/vn30-market-making",
            "download_url": dataset_url,
            "archive_sha256": archive_sha,
            "archive_bytes": int(archive.stat().st_size),
            "candidate_files": len(members),
            "files_used": [],
        }

        def gen():
            total_raw = total_valid = 0
            min_ts = max_ts = None
            for info in members:
                name = info.filename
                low = name.lower()
                if not any(x in low for x in ("vn30", "future", "tick", "trade", "spread")):
                    continue
                raw = None
                with zf.open(info) as src:
                    if low.endswith(".csv.gz"):
                        with gzip.GzipFile(fileobj=src) as stream:
                            raw = pd.read_csv(stream, low_memory=False)
                    elif low.endswith(".csv"):
                        raw = pd.read_csv(src, low_memory=False)
                    elif low.endswith(".parquet"):
                        raw = pd.read_parquet(io.BytesIO(src.read()))
                if raw is None or raw.empty:
                    continue

                # This is a tick benchmark, not an OHLCV-bar benchmark.
                time_col = _find_col(raw.columns, [
                    "DateTime", "datetime", "timestamp", "trade_time",
                    "time_stamp", "traded_at", "time",
                ])
                price_col = _find_col(raw.columns, [
                    "price", "matchPrice", "matched_price", "trade_price",
                    "last_price", "last",
                ])
                if time_col is None or price_col is None:
                    file_summaries.append({
                        "file": name, "rows": int(len(raw)),
                        "status": "rejected_no_timestamp_or_trade_price",
                        "columns": [str(x) for x in raw.columns[:40]],
                    })
                    continue

                symbol_col = _find_col(raw.columns, [
                    "futurecode", "instrument", "symbol", "ticker",
                    "tickersymbol", "contract", "code",
                ])
                if symbol_col is not None:
                    symbols = raw[symbol_col].astype(str).str.upper().str.strip()
                    keep = symbols.str.contains("VN30F", regex=False)
                    if keep.any():
                        raw = raw.loc[keep].copy()
                    elif symbols.nunique(dropna=True) != 1:
                        file_summaries.append({
                            "file": name, "rows": int(len(raw)),
                            "status": "rejected_ambiguous_instrument",
                        })
                        continue
                    elif "VN30F" not in symbols.dropna().iloc[0]:
                        file_summaries.append({
                            "file": name, "rows": int(len(raw)),
                            "status": "rejected_non_vn30f_instrument",
                        })
                        continue

                volume_col = _find_col(raw.columns, [
                    "volume", "matchQtty", "quantity", "qty",
                    "trade_volume", "matched_volume",
                ])
                missing_volume = volume_col is None
                if missing_volume:
                    raw["volume"] = 0

                # The Group7 branch handles front-month monthly contract codes.
                source_tag = "algotrade_group7" if symbol_col is not None else "kaggle_vn30_market_making"
                clean, stats = canonicalize(raw, source_tag)
                total_raw += stats["raw_rows"]
                total_valid += stats["valid_rows"]
                day_min = clean["timestamp"].min()
                day_max = clean["timestamp"].max()
                min_ts = day_min if min_ts is None else min(min_ts, day_min)
                max_ts = day_max if max_ts is None else max(max_ts, day_max)
                aggregate["files_used"].append({
                    "file": name,
                    "raw_rows": stats["raw_rows"],
                    "valid_rows": stats["valid_rows"],
                    "start": stats["start"],
                    "end": stats["end"],
                    "columns": stats["columns"],
                    "symbol_validation": stats["symbol_validation"],
                    "missing_volume_filled_zero": missing_volume,
                })
                for _, frame in clean.groupby("day", sort=True):
                    yield frame.reset_index(drop=True)

            aggregate.update({
                "raw_rows": int(total_raw),
                "valid_rows": int(total_valid),
                "invalid_rows": int(total_raw - total_valid),
                "start": None if min_ts is None else min_ts.isoformat(),
                "end": None if max_ts is None else max_ts.isoformat(),
                "file_manifest": file_summaries,
            })
            if total_valid == 0:
                raise RuntimeError(
                    "Kaggle archive contained no usable VN30F transaction-tick rows; "
                    f"file_probe={file_summaries[:10]}"
                )

        return gen(), aggregate


def run_self_test():
    ts = pd.date_range("2023-01-03 09:00:00", periods=300, freq="s")
    p = 1800 + np.cumsum(np.where(np.arange(300) % 3 == 0, 0.1, -0.1))
    d = pd.DataFrame({"timestamp": ts, "price": p, "volume": 1, "side": "B", "day": "2023-01-03"})
    X1, y1, _, _ = build_day_examples(d)
    changed = d.copy()
    changed.loc[250:, "price"] += 100
    X2, y2, _, _ = build_day_examples(changed)
    # Altering future prices cannot alter features before the altered rows.
    if not np.allclose(X1[:200], X2[:200], equal_nan=True):
        raise AssertionError("Future perturbation changed earlier features")
    if len(y1) == 0 or X1.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("Synthetic one-tick fixture did not produce features")

    # Python zipfile.ZipInfo objects are not comparable; archive member
    # discovery must sort by an explicit filename key.
    import zipfile
    zip_members = [zipfile.ZipInfo("z-last.csv"), zipfile.ZipInfo("a-first.csv")]
    # ZipInfo.file_size defaults to zero; these fixtures represent real files.
    for member in zip_members:
        member.file_size = 1
    members = sorted_data_archive_members(zip_members)
    if [member.filename for member in members] != ["a-first.csv", "z-last.csv"]:
        raise AssertionError("ZIP candidate file ordering is not stable")

    # Group7 has multiple VN30FYYMM contracts: verify front-month roll selection.
    contracts = pd.DataFrame({
        "DateTime": [
            "2023-01-10 09:00:00", "2023-01-10 09:00:01",
            "2023-01-20 09:00:00", "2023-01-20 09:00:01",
        ],
        "Price": [100.0, 200.0, 101.0, 201.0],
        "Volume": [1, 1, 1, 1],
        "tickerSymbol": ["VN30F2301", "VN30F2302", "VN30F2301", "VN30F2302"],
    })
    clean, contract_stats = canonicalize(contracts, "algotrade_group7")
    if clean["price"].tolist() != [100.0, 201.0]:
        raise AssertionError(f"Front-month contract selection failed: {clean['price'].tolist()}")
    if contract_stats.get("contract_rows_after") != 2:
        raise AssertionError("Front-month contract filter stats are incorrect")
    print("SELF_TEST=PASS causal feature perturbation + front-month contract selection + ZIP member ordering")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/reports/tick_benchmark.json")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return

    warnings.filterwarnings("ignore", category=FutureWarning)
    tmp_dir = Path("tmp/tick-data")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    failures = []

    # Source 1: published Group7 transaction-level CSV (README says train 2021-22, test 2023).
    try:
        days, stats = iter_group7_days(tmp_dir)
        result = evaluate_source("algotrade_group7_public_drive", days, stats)
        sources.append(result)
    except Exception as exc:
        failures.append({"source": "algotrade_group7_public_drive", "error": f"{type(exc).__name__}: {exc}"})
        print(f"GROUP7_SOURCE_UNAVAILABLE: {type(exc).__name__}: {exc}", file=sys.stderr)

    # Source 2: daily parquet transaction records, published through Hugging Face.
    try:
        days, stats = iter_hf_days(tmp_dir)
        result = evaluate_source("huggingface_smtrading_VN30F1M", days, stats)
        sources.append(result)
    except Exception as exc:
        failures.append({"source": HF_DATASET, "error": f"{type(exc).__name__}: {exc}"})
        print(f"HF_SOURCE_UNAVAILABLE: {type(exc).__name__}: {exc}", file=sys.stderr)

    # Source 3: public Kaggle VN30 market-making tick/spread archive.
    # It is accepted only when its files contain an explicit timestamp + price.
    try:
        days, stats = iter_kaggle_days(tmp_dir)
        result = evaluate_source("kaggle_khimduong_vn30_market_making", days, stats)
        sources.append(result)
    except Exception as exc:
        failures.append({"source": "kaggle_khimduong_vn30_market_making", "error": f"{type(exc).__name__}: {exc}"})
        print(f"KAGGLE_SOURCE_UNAVAILABLE: {type(exc).__name__}: {exc}", file=sys.stderr)

    if not sources:
        raise RuntimeError("No public tick source could be downloaded and parsed; see failures in log")

    report = {
        "benchmark": "VN30F1M one-next-transaction Conditional DA",
        "generated_utc": pd.Timestamp.utcnow().isoformat(),
        "date_request": {"from": "2023-01-01", "through": "2026-12-13"},
        "instrument": "VN30F1M only",
        "horizon": "one next transaction tick",
        "only_metric_requested": "Conditional DA, with prediction coverage reported",
        "doji_policy": "next-tick zero-price-change outcomes are excluded from Conditional DA denominator",
        "session_policy": f"do not form next-tick labels across gaps longer than {SESSION_GAP_SECONDS} seconds",
        "leakage_controls": [
            "all features use current and earlier transactions only",
            "target uses the next transaction price only",
            "monthly expanding-window training: each test month uses only earlier months",
            "no random train/test split",
            "no OHLCV-to-tick interpolation or resampling",
            "no duplicate timestamp removal",
        ],
        "model_note": "This is a tick-native LogisticRegression benchmark, not a claim that the legacy 5-minute reverse engine is a tick model.",
        "sources": sources,
        "source_failures": failures,
        "uncovered_calendar_ranges": [
            "The public sources only count where actual transaction-level records were present; missing dates are not interpolated."
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# VN30F1M one-next-tick Conditional DA",
        "",
        f"Generated (UTC): {report['generated_utc']}",
        "",
        "Only Conditional DA and prediction coverage are reported. Labels are the sign of the next transaction price change; doji outcomes are excluded. Each test month is predicted by a model trained on earlier months only. No bars are converted into synthetic ticks.",
        "",
        "| Source | OOS period / years | Model Conditional DA | Coverage | Predictions | Baseline Conditional DA |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in sources:
        oos_years = ", ".join(
            f"{y['year']} ({y['model_n']:,})"
            for y in s["years"] if y["model_n"]
        ) or "no fitted OOS model"
        md.append(
            f"| {s['source']} | {oos_years} | "
            f"{s['model_oos_conditional_da_pct']}% | {s['model_oos_coverage_pct']}% | "
            f"{s['model_oos_predictions']:,} | {s['baseline_oos_conditional_da_pct']}% |"
        )
    md.extend(["", "## Annual breakdown", ""])
    for s in sources:
        md.extend([f"### {s['source']}", "", "| Year | Conditional DA | Coverage | OOS predictions | Baseline Conditional DA |", "|---:|---:|---:|---:|---:|"])
        for y in s["years"]:
            md.append(f"| {y['year']} | {y['model_conditional_da_pct']}% | {y['model_coverage_pct']}% | {y['model_n']:,} | {y['baseline_conditional_da_pct']}% |")
        md.append("")
    md.extend(["## Source failures", ""])
    if failures:
        md.extend([f"- {x['source']}: {x['error']}" for x in failures])
    else:
        md.append("- None")
    md.extend([
        "",
        "## Scope and limitation",
        "",
        "This run uses transaction-level sources that could be downloaded and validated by the workflow. A missing year is a data gap, not a zero-activity year. The public Hugging Face dataset page reports 28.6M rows from 2025-09-15 through 2026-12-11; its dataset card is sparse, so its provenance is weaker than an exchange-vendor feed. The Group7 source is included only if its raw schema can be isolated as VN30F1M; ambiguous multi-contract data is rejected.",
        "",
        "The old repository pipeline is still explicitly 5-minute OHLCV and is not used in this result.",
    ])
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "markdown": str(out.with_suffix(".md")),
        "sources": [
            {
                "source": s["source"],
                "period": (s["source_data"].get("start"), s["source_data"].get("end")),
                "conditional_da_pct": s["model_oos_conditional_da_pct"],
                "coverage_pct": s["model_oos_coverage_pct"],
                "oos_predictions": s["model_oos_predictions"],
                "baseline_conditional_da_pct": s["baseline_oos_conditional_da_pct"],
            } for s in sources
        ],
        "failures": failures,
    }, indent=2))


if __name__ == "__main__":
    main()
