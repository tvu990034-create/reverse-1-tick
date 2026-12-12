from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "smtrading/VN30F1M_CSV"
REVISION = "5a2e583e8cfc7c8601e90678f56cc0a39fc52d46"
FILE_PATTERN = re.compile(r"^VN30F\d{4}_\d{8}\.csv\.gz$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_file(path: Path) -> dict:
    rows = 0
    first = last = None
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"DateTime", "Price", "Volume"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path.name}: schema missing required columns")
        for row in reader:
            stamp = row["DateTime"]
            price = float(row["Price"])
            volume = float(row["Volume"])
            if price <= 0 or volume < 0:
                raise ValueError(f"{path.name}: invalid price or volume at row {rows + 2}")
            first = first or stamp
            last = stamp
            rows += 1
    if rows == 0:
        raise ValueError(f"{path.name}: empty archive file")
    return {
        "file": path.name, "rows": rows, "bytes": path.stat().st_size,
        "sha256": sha256(path), "first_source_timestamp": first,
        "last_source_timestamp": last,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the pinned public VN30F1M HF tick archive")
    parser.add_argument("--output", type=Path, default=Path("data/raw/huggingface"))
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=2.0)
    args = parser.parse_args()
    if args.retries < 1:
        parser.error("--retries must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("data/manifests/huggingface_download_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "repo_id": REPO_ID, "revision": REVISION,
        "dataset_url": f"https://huggingface.co/datasets/{REPO_ID}",
        "pinned_revision_url": f"https://huggingface.co/datasets/{REPO_ID}/tree/{REVISION}",
        "source_timezone_assumption": "Asia/Ho_Chi_Minh; verify against original export",
        "retrieved_at_utc": None, "files": [], "failed_files": [],
    }
    known = {item["file"]: item for item in manifest["files"]}
    failed = {item["file"]: item for item in manifest["failed_files"]}

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset", revision=REVISION)
    targets = sorted(name for name in repo_files if FILE_PATTERN.fullmatch(Path(name).name))
    if not targets:
        raise RuntimeError("Pinned dataset revision contains no daily VN30F####_YYYYMMDD.csv.gz archives")

    for index, repo_path in enumerate(targets, start=1):
        name = Path(repo_path).name
        existing = args.output / name
        if existing.exists():
            try:
                observed = inspect_file(existing)
                if name in known and known[name].get("sha256") == observed["sha256"]:
                    print(f"[{index}/{len(targets)}] verified existing {name}")
                    continue
                known[name] = observed | {
                    "repo_path": repo_path, "revision": REVISION,
                    "source_url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{repo_path}",
                    "symbol": "VN30F1M", "contract_id": name.split("_")[0],
                    "event_type": "individual matched-trade candidate",
                    "source_timezone_assumption": "Asia/Ho_Chi_Minh",
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                failed.pop(name, None)
                continue
            except Exception as exc:
                existing.unlink(missing_ok=True)
                failed[name] = {"error_type": type(exc).__name__, "message": str(exc)[:200]}

        last_error = None
        for attempt in range(args.retries):
            try:
                downloaded = Path(hf_hub_download(
                    repo_id=REPO_ID, repo_type="dataset", filename=repo_path,
                    revision=REVISION, local_dir=args.output,
                ))
                # hf_hub_download may preserve nested repo paths; normalize to raw basename.
                if downloaded.name != name:
                    target = args.output / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    downloaded.replace(target)
                    downloaded = target
                observed = inspect_file(downloaded)
                known[name] = observed | {
                    "repo_path": repo_path, "revision": REVISION,
                    "source_url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{repo_path}",
                    "symbol": "VN30F1M", "contract_id": name.split("_")[0],
                    "event_type": "individual matched-trade candidate",
                    "source_timezone_assumption": "Asia/Ho_Chi_Minh",
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                failed.pop(name, None)
                last_error = None
                print(f"[{index}/{len(targets)}] downloaded {name}: {observed['rows']} rows")
                break
            except Exception as exc:  # do not write credentials/headers to logs
                last_error = exc
                if attempt + 1 < args.retries:
                    time.sleep(args.sleep * (attempt + 1))
        if last_error is not None:
            failed[name] = {"repo_path": repo_path, "error_type": type(last_error).__name__,
                            "message": str(last_error)[:200], "attempts": args.retries}
            print(f"[{index}/{len(targets)}] FAILED {name}: {type(last_error).__name__}", file=sys.stderr)
        manifest["files"] = [known[key] for key in sorted(known)]
        manifest["failed_files"] = [{"file": key, **failed[key]} for key in sorted(failed)]
        manifest["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest["files"] = [known[key] for key in sorted(known)]
    manifest["failed_files"] = [{"file": key, **failed[key]} for key in sorted(failed)]
    manifest["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified files: {len(known)}; failed files: {len(failed)}")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
