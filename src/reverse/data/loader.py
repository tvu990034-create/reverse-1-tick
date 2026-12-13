from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import yaml

from reverse.data.validator import validate_ohlcv
from reverse.paths import CONFIG, MANIFESTS, RAW, ensure_dirs

DATASETS = ("primary", "additional_eval")


def load_data_config() -> dict:
    with (CONFIG / "data.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_or_download(src: Path | None, url: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src is not None and src.is_file():
        shutil.copy2(src, dest)
        return f"copy:{src}"
    with urlopen(url, timeout=120) as response, dest.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return f"download:{url}"


def _schema(df: pd.DataFrame) -> dict:
    return {col: str(dtype) for col, dtype in df.dtypes.items()}


def ingest_datasets() -> dict:
    """Copy read-only source files into reverse/data/raw. Never writes to vnindex."""
    ensure_dirs()
    cfg = load_data_config()
    # CI and portable environments can supply a read-only sibling checkout.
    # Preserve the configured local clone as the default for existing workflows.
    local_root = Path(
        os.environ.get(
            "REVERSE_VNINDEX_READONLY_CLONE",
            cfg.get("local_readonly_clone", ""),
        )
    )
    snapshot = cfg["source_snapshot_sha"]
    records = []
    for key in DATASETS:
        spec = cfg.get(key) or {}
        filename = spec.get("filename")
        if not filename:
            continue
        dest = RAW / filename
        local_src = local_root / spec["source_path"] if local_root.exists() else None
        url = f"{cfg['github_raw_base']}/{snapshot}/{spec['source_path']}"
        try:
            method = _copy_or_download(local_src if local_src and local_src.is_file() else None, url, dest)
            df = pd.read_csv(dest)
        except Exception as exc:
            records.append(
                {
                    "dataset_key": key,
                    "filename": filename,
                    "acquisition_error": str(exc),
                    "optional": key in {"recent_ref", "daily", "microstructure", "secondary"},
                }
            )
            continue
        time_col = next((c for c in ("timestamp", "DateTime", "datetime") if c in df.columns), df.columns[0])
        ts = pd.to_datetime(df[time_col], errors="coerce")
        record = {
            "dataset_key": key,
            "filename": filename,
            "source_repo": cfg["source_repo"],
            "requested_snapshot_sha": snapshot,
            "original_path": spec["source_path"],
            "acquisition": method,
            "sha256": sha256_file(dest),
            "row_count": int(len(df)),
            "columns": list(map(str, df.columns)),
            "schema": _schema(df),
            "timestamp_min": None if ts.dropna().empty else str(ts.min()),
            "timestamp_max": None if ts.dropna().empty else str(ts.max()),
            "bytes": dest.stat().st_size,
        }
        records.append(record)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "writable_repo": "tvu990034-create/reverse",
        "source_readonly": True,
        "datasets": records,
    }
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    path = MANIFESTS / "data_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        key = str(col).strip().lower()
        mapping[col] = {"datetime": "timestamp", "date": "timestamp"}.get(key, key)
    out = df.rename(columns=mapping).copy()
    if "timestamp" not in out.columns:
        raise ValueError(f"missing timestamp columns: {list(out.columns)}")
    duplicate_columns = out.columns[out.columns.duplicated()].astype(str).tolist()
    if duplicate_columns:
        raise ValueError(
            f"duplicate columns after OHLCV normalization: {duplicate_columns}"
        )
    # Preserve source ordering, duplicate timestamps, and malformed rows.
    # The validator must see the original data problems; sorting, deduplicating,
    # or dropping null rows here would silently rewrite the benchmark sample.
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=False)
    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            raise ValueError(f"missing {col}")
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.reset_index(drop=True)


def load_csv(name: str) -> pd.DataFrame:
    """Load only validated OHLCV, preserving source evidence before rejection.

    Normalization is intentionally non-destructive. It preserves source row
    order and malformed values; the strict validator rejects a corrupt file
    before it can be labeled or passed into a model.
    """
    path = RAW / name
    if not path.is_file():
        ingest_datasets()
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset was not materialized after ingestion: {path}"
        )

    normalized = _normalize_ohlcv(pd.read_csv(path))
    report = validate_ohlcv(normalized)
    if not report["ok"]:
        details = "; ".join(report["issues"])
        raise ValueError(f"Invalid OHLCV input: {details}")
    return normalized


def load_primary_5m() -> pd.DataFrame:
    cfg = load_data_config()
    return load_csv(cfg["primary"]["filename"])

def load_configured_dataset(key: str) -> pd.DataFrame:
    """Load one configured dataset, fetching only that dataset when absent.

    This is intentionally separate from load_csv(): a pre-existing tracked
    primary file must not prevent an optional evaluation dataset from being
    acquired. All downloads use the pinned, read-only source snapshot.
    """
    if key not in DATASETS:
        raise KeyError(f"unknown configured dataset key: {key}")

    cfg = load_data_config()
    spec = cfg.get(key) or {}
    filename = spec.get("filename")
    source_path = spec.get("source_path")
    if not filename or not source_path:
        raise FileNotFoundError(f"dataset {key!r} is not configured")

    dest = RAW / filename
    if not dest.is_file():
        local_root = Path(
            os.environ.get(
                "REVERSE_VNINDEX_READONLY_CLONE",
                cfg.get("local_readonly_clone", ""),
            )
        )
        local_src = local_root / source_path if local_root.exists() else None
        url = f"{cfg['github_raw_base']}/{cfg['source_snapshot_sha']}/{source_path}"
        _copy_or_download(
            local_src if local_src and local_src.is_file() else None,
            url,
            dest,
        )

    if not dest.is_file():
        raise FileNotFoundError(f"configured dataset {key!r} was not acquired: {dest}")

    normalized = _normalize_ohlcv(pd.read_csv(dest))
    report = validate_ohlcv(normalized)
    if not report["ok"]:
        details = "; ".join(report["issues"])
        raise ValueError(f"Invalid configured OHLCV input ({key}): {details}")
    return normalized
