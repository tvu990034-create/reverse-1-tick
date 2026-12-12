from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reverse_tick.benchmark import run_benchmark
from reverse_tick.io import load_dnse_json_pages, load_huggingface_files


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the one-trade-tick-ahead OOS benchmark")
    parser.add_argument("--source", choices=("huggingface", "dnse"), required=True,
                        help="run each source independently; do not concatenate overlapping feeds")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-month", default="2023-01")
    parser.add_argument("--end-month", default="2026-12")
    parser.add_argument("--source-timezone", default="Asia/Ho_Chi_Minh")
    parser.add_argument("--min-training-rows", type=int, default=100)
    args = parser.parse_args()
    raw_dir = args.raw_dir or (Path("data/raw/huggingface") if args.source == "huggingface" else Path("data/raw/dnse"))
    if args.source == "huggingface":
        files = sorted(raw_dir.glob("*.csv.gz"))
        events = load_huggingface_files(files, source_timezone=args.source_timezone)
    else:
        files = sorted(raw_dir.glob("*.json"))
        events = load_dnse_json_pages(files, source_timezone=args.source_timezone)
    if not files:
        raise FileNotFoundError(f"no raw {args.source} files in {raw_dir}")
    source_inventory = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        source_inventory.append({"file": path.name, "bytes": path.stat().st_size,
                                 "sha256": digest.hexdigest()})
    report = run_benchmark(
        events, args.output_dir, start_month=args.start_month, end_month=args.end_month,
        min_training_rows=args.min_training_rows,
        source_timezone=args.source_timezone,
    )
    report["source"] = args.source
    report["source_files"] = source_inventory
    report["source_file_count"] = len(files)
    report["source_event_count"] = len(events)
    report["first_event_timestamp_ns"] = events[0].timestamp_ns
    report["last_event_timestamp_ns"] = events[-1].timestamp_ns
    report["source_timezone_assumption"] = args.source_timezone
    report["source_retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    (args.output_dir / "overall.json").write_text(serialized, encoding="utf-8")
    (args.output_dir / "overall_summary.json").write_text(json.dumps(report["overall"], indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
