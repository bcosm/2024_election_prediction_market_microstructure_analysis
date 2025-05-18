"""Download every public trade for the 2024 presidential markets from Kalshi.

Uses the unauthenticated trades endpoint ``GET
/trade-api/v2/markets/trades?ticker=...``. Writes one gzipped JSON-lines file
per ticker under ``raw``, so the whole analysis is reproducible from the stored
payload and can be checked against the content hashes in ``verify_raw.py``.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import requests

BASE = "https://api.elections.kalshi.com/trade-api/v2/markets/trades"
TICKERS = ("PRES-2024-DJT", "PRES-2024-KH")


def fetch(ticker: str, out: Path, pause: float = 0.12) -> int:
    n, cursor = 0, None
    tmp = out.with_suffix(".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        while True:
            params = {"ticker": ticker, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            for attempt in range(8):
                r = requests.get(BASE, params=params, timeout=60)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                break
            else:
                raise RuntimeError(f"giving up on {ticker} at cursor {cursor}")
            page = r.json()
            for t in page["trades"]:
                rec = {
                    "trade_id": t["trade_id"],
                    "ticker": t["ticker"],
                    "created_time": t["created_time"],
                    "count": t["count"],
                    "yes_price": t["yes_price"],
                    "no_price": t["no_price"],
                    "taker_side": t["taker_side"],
                }
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            n += len(page["trades"])
            cursor = page.get("cursor")
            if not cursor or not page["trades"]:
                break
            if n % 50000 < 1000:
                print(ticker, n, flush=True)
            time.sleep(pause)
    tmp.replace(out)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for tk in TICKERS:
        print(tk, fetch(tk, out / f"{tk}.jsonl.gz"), "trades")