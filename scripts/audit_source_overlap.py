from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reverse_tick.io import load_dnse_json_pages, load_huggingface_files


def event_key(event, include_size: bool) -> tuple:
    base = (event.timestamp_ns, event.symbol, event.contract_id, event.price)
    return base + ((event.volume,) if include_size else ())


def compare(left, right) -> dict:
    left_full = Counter(event_key(item, True) for item in left)
    right_full = Counter(event_key(item, True) for item in right)
    left_price = Counter(event_key(item, False) for item in left)
    right_price = Counter(event_key(item, False) for item in right)
    exact = sum((left_full & right_full).values())
    same_price = sum((left_price & right_price).values())
    left_keys = set(left_price)
    right_keys = set(right_price)
    shared_time_contract = {
        (key[0], key[1], key[2]) for key in left_keys
    } & {
        (key[0], key[1], key[2]) for key in right_keys
    }
    mismatched_price_keys = len(shared_time_contract) - sum(
        1 for time_contract in shared_time_contract
        if any((key[0], key[1], key[2]) == time_contract for key in left_keys & right_keys)
    )
    return {
        "left_events": len(left), "right_events": len(right),
        "exact_timestamp_contract_price_volume_matches_multiset": exact,
        "timestamp_contract_price_matches_multiset": same_price,
        "shared_timestamp_exact_contract_keys": len(shared_time_contract),
        "shared_timestamp_contracts_without_price_match": max(0, mismatched_price_keys),
        "note": "No fuzzy time alignment, interpolation, alias-to-expiry guessing, or silent duplicate removal is applied.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two canonical event sources independently")
    parser.add_argument("--left-source", choices=("huggingface", "dnse"), required=True)
    parser.add_argument("--left-dir", type=Path, required=True)
    parser.add_argument("--right-source", choices=("huggingface", "dnse"), required=True)
    parser.add_argument("--right-dir", type=Path, required=True)
    parser.add_argument("--timezone", default="Asia/Ho_Chi_Minh")
    parser.add_argument("--output", type=Path, default=Path("reports/source_overlap_audit.json"))
    args = parser.parse_args()

    def load(kind: str, directory: Path):
        if kind == "huggingface":
            return load_huggingface_files(sorted(directory.glob("*.csv.gz")), args.timezone)
        return load_dnse_json_pages(sorted(directory.glob("*.json")), args.timezone)

    left, right = load(args.left_source, args.left_dir), load(args.right_source, args.right_dir)
    report = {"left_source": args.left_source, "right_source": args.right_source,
              "comparison": compare(left, right)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
