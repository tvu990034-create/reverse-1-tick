from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date, datetime, time as dt_time, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

BASE_URL = "https://openapi.dnse.com.vn"


class DNSEHttpError(RuntimeError):
    def __init__(self, status: int, retry_after: float | None = None):
        self.status = int(status)
        self.retry_after = retry_after
        super().__init__(f"DNSE HTTP {status}")


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required GitHub Actions secret/environment variable: {name}")
    return value


def sign_request(method: str, path_and_query: str, date_value: str,
                 api_key: str, api_secret: str) -> str:
    nonce = uuid.uuid4().hex
    signing_text = f"(request-target): {method.lower()} {path_and_query}\ndate: {date_value}\nnonce: {nonce}"
    digest = hmac.new(api_secret.encode(), signing_text.encode(), hashlib.sha256).digest()
    signature = urllib.parse.quote(base64.b64encode(digest).decode(), safe="")
    return (f'Signature keyId="{api_key}",algorithm="hmac-sha256",'
            f'headers="(request-target) date",signature="{signature}",nonce="{nonce}"')


def request_page(symbol: str, board_id: str, start: date, end_exclusive: date,
                 next_token: str | None, timeout: int = 30) -> tuple[dict, str, dict]:
    api_key = required_env("DNSE_API_KEY")
    api_secret = required_env("DNSE_API_SECRET")
    version = required_env("DNSE_API_VERSION")
    date_header_name = required_env("DNSE_DATE_HEADER")
    if not date_header_name.replace("-", "").isalnum():
        raise RuntimeError("DNSE_DATE_HEADER must be a valid HTTP header name")
    start_dt = datetime.combine(start, dt_time.min).replace(tzinfo=timezone(timedelta(hours=7)))
    end_dt = datetime.combine(end_exclusive, dt_time.min).replace(tzinfo=timezone(timedelta(hours=7)))
    params = {"boardId": board_id, "from": str(int(start_dt.timestamp())),
              "to": str(int(end_dt.timestamp())), "limit": "1000"}
    if next_token:
        params["nextPageToken"] = next_token
    path = f"/price/{urllib.parse.quote(symbol, safe='')}/trades"
    query = urllib.parse.urlencode(params)
    path_and_query = f"{path}?{query}"
    date_value = format_datetime(datetime.now(timezone.utc), usegmt=True)
    signature = sign_request("GET", path_and_query, date_value, api_key, api_secret)
    headers = {
        "Accept": "application/json", "version": version,
        "X-API-Key": api_key, "X-Signature": signature,
        date_header_name: date_value,
    }
    request = urllib.request.Request(BASE_URL + path_and_query, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw_response = response.read().decode("utf-8")
            safe_rate_headers = {
                key: response.headers.get(key)
                for key in ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset")
                if response.headers.get(key) is not None
            }
            return json.loads(raw_response), raw_response, safe_rate_headers
    except urllib.error.HTTPError as exc:
        # Never print headers, signed URLs, response authorization echoes or tokens.
        retry_after = None
        if exc.code == 429:
            try:
                retry_after = max(0.0, float(exc.headers.get("Retry-After", "0")))
            except (TypeError, ValueError):
                retry_after = None
        raise DNSEHttpError(exc.code, retry_after) from None


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumable one-day-window DNSE historical trade downloader")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True,
                        help="inclusive final date; each request is at most one local calendar day")
    parser.add_argument("--symbol", default="VN30F1M")
    parser.add_argument("--board-id", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/raw/dnse"))
    parser.add_argument("--pause", type=float, default=0.5)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    if args.end < args.start or args.pause < 0 or args.retries < 1:
        parser.error("invalid date range, pause or retry count")
    # Validate all required secrets once, without displaying their values.
    for key in ("DNSE_API_KEY", "DNSE_API_SECRET", "DNSE_API_VERSION", "DNSE_DATE_HEADER"):
        required_env(key)

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("data/manifests/dnse_download_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "source": "DNSE OpenAPI historical trades endpoint",
        "endpoint": f"{BASE_URL}/price/{args.symbol}/trades",
        "symbol": args.symbol, "board_id": args.board_id, "source_timezone": "Asia/Ho_Chi_Minh",
        "requested_start": args.start.isoformat(), "requested_end": args.end.isoformat(),
        "days": [], "failed_days": [], "requested_ranges": [],
    }
    manifest.setdefault("requested_ranges", []).append({
        "start_inclusive": args.start.isoformat(), "end_inclusive": args.end.isoformat(),
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    done = {item["date"] for item in manifest["days"]}
    failed = {item["date"]: item for item in manifest["failed_days"]}

    day = args.start
    while day <= args.end:
        day_text = day.isoformat()
        output = args.output / f"{args.symbol}_{day:%Y%m%d}.json"
        if day_text in done and output.exists():
            expected = next(item.get("sha256") for item in manifest["days"] if item["date"] == day_text)
            if hashlib.sha256(output.read_bytes()).hexdigest() == expected:
                day += timedelta(days=1)
                continue
            output.unlink(missing_ok=True)
            manifest["days"] = [item for item in manifest["days"] if item["date"] != day_text]
            done.discard(day_text)

        checkpoint = args.output / f"{args.symbol}_{day:%Y%m%d}.checkpoint.json"
        if checkpoint.exists():
            checkpoint_data = json.loads(checkpoint.read_text(encoding="utf-8"))
            pages = checkpoint_data.get("pages", [])
            page_hashes = checkpoint_data.get("page_sha256", [])
            page = checkpoint_data.get("next_page_token")
            pages_complete = bool(checkpoint_data.get("complete", False))
            seen_tokens = {str(token) for token in checkpoint_data.get("seen_page_tokens", [])}
            if page:
                seen_tokens.add(str(page))
        else:
            pages = []
            page_hashes = []
            page = None
            pages_complete = False
            seen_tokens = set()
        try:
            for page_number in range(10000):
                if not pages_complete:
                    for attempt in range(args.retries):
                        try:
                            response_page, raw_response, rate_headers = request_page(
                                args.symbol, args.board_id, day, day + timedelta(days=1), page
                            )
                            break
                        except Exception as exc:
                            if isinstance(exc, DNSEHttpError) and exc.status in (400, 401, 403, 404):
                                raise
                            if attempt + 1 == args.retries:
                                raise
                            if isinstance(exc, DNSEHttpError) and exc.status == 429 and exc.retry_after is not None:
                                wait_seconds = max(exc.retry_after, args.pause)
                            else:
                                wait_seconds = min(60, (2 ** attempt) + args.pause)
                            time.sleep(wait_seconds)
                    if not isinstance(response_page, dict):
                        raise RuntimeError("DNSE response is not a JSON object")
                    trades = response_page.get("trades") or response_page.get("data") or []
                    pages.append({"page_number": len(pages), "raw_response_utf8": raw_response,
                                  "rate_limit_headers": rate_headers})
                    page_hashes.append(hashlib.sha256(raw_response.encode("utf-8")).hexdigest())
                    token = response_page.get("nextPageToken") or response_page.get("next_page_token")
                    if token and str(token) in seen_tokens:
                        raise RuntimeError("DNSE pagination returned a repeated page token")
                    if token:
                        seen_tokens.add(str(token))
                    pages_complete = not bool(token)
                    checkpoint.write_text(json.dumps({"pages": pages, "page_sha256": page_hashes,
                                                      "next_page_token": token, "complete": pages_complete,
                                                      "seen_page_tokens": sorted(seen_tokens)}, ensure_ascii=False),
                                          encoding="utf-8")
                    page = token
                if pages_complete:
                    break
                time.sleep(args.pause)
            else:
                raise RuntimeError("DNSE pagination exceeded 10000 pages")
            payload = {"date": day_text, "symbol": args.symbol, "board_id": args.board_id,
                       "pages": pages}
            temp = output.with_suffix(".json.tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temp.replace(output)
            checkpoint.unlink(missing_ok=True)
            rows = 0
            for item in pages:
                raw_page = json.loads(item["raw_response_utf8"])
                rows += len(raw_page.get("trades") or raw_page.get("data") or [])
            manifest["days"].append({"date": day_text, "file": output.name, "pages": len(pages),
                                     "rows": rows, "bytes": output.stat().st_size,
                                     "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                                     "page_sha256": page_hashes,
                                     "source_url": f"{BASE_URL}/price/{args.symbol}/trades",
                                     "event_type": "historical matched-trade API response; verify schema",
                                     "source_timezone": "Asia/Ho_Chi_Minh",
                                     "retrieved_at_utc": datetime.now(timezone.utc).isoformat()})
            done.add(day_text)
            failed.pop(day_text, None)
        except Exception as exc:
            failure = {"date": day_text, "error_type": type(exc).__name__,
                       "message": str(exc)[:250], "attempts": args.retries,
                       "checkpoint_present": checkpoint.exists()}
            manifest["failed_days"].append(failure)
            failed[day_text] = failure
        manifest["failed_days"] = [failed[key] for key in sorted(failed)]
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        day += timedelta(days=1)
        time.sleep(args.pause)
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
