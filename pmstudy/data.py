"""Loading, validating and aggregating Kalshi trade prints.

Direction convention (Kalshi API, ``Trade`` schema, docs.kalshi.com,
retrieved 2025-05-09):

* ``yes_price`` is the trade price in cents on the YES scale and
  ``no_price = 100 - yes_price``; both describe the same trade.
* ``taker_side == "yes"`` means the taker bought YES or sold NO, i.e. took
  long-YES exposure. ``"no"`` means the taker bought NO or sold YES.

So every trade has a well-defined YES price and a well-defined aggressor
sign: +1 for long-YES takers, -1 for long-NO takers. Signed order flow is
``sign * count`` in YES-equivalent contracts (each contract pays $1).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

MARKETS = ("PRES-2024-DJT", "PRES-2024-KH")
MARKET_OPEN = pd.Timestamp("2024-10-04 12:15", tz="UTC")
# First polls close 7 p.m. ET (00:00 UTC Nov 6); use 23:00 UTC Nov 5 as a
# conservative start of election-night trading.
ELECTION_NIGHT = pd.Timestamp("2024-11-05 23:00", tz="UTC")
# AP called the race at 5:34 a.m. EST on Nov 6, 2024 (10:34 UTC). After this
# both contracts are pinned near 0 or 1 and carry no forecasting content.
RACE_CALL = pd.Timestamp("2024-11-06 10:34", tz="UTC")


def load_raw(raw_dir: str | Path) -> pd.DataFrame:
    """Read the gzipped JSON-lines files written by ``fetch_trades.py``."""
    rows = []
    for mkt in MARKETS:
        path = Path(raw_dir) / f"{mkt}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            lines = fh.readlines()
        # the API returns newest first; reverse so api_seq is chronological,
        # which also orders trades that share a timestamp
        for seq, line in enumerate(reversed(lines)):
            t = json.loads(line)
            rows.append((
                t["trade_id"], t["ticker"], t["created_time"], float(t["count"]),
                float(t["yes_price"]) / 100.0, float(t["no_price"]) / 100.0,
                t.get("taker_side"), seq,
            ))
    df = pd.DataFrame(rows, columns=[
        "trade_id", "market", "time", "count", "yes_price", "no_price",
        "taker_side", "api_seq"])
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df


def validate(df: pd.DataFrame) -> dict:
    """Data-quality checks; returns a report and raises on fatal problems."""
    rep = {
        "n_trades": int(len(df)),
        "n_by_market": {k: int(v) for k, v in df["market"].value_counts().items()},
        "duplicate_trade_ids": int(df["trade_id"].duplicated().sum()),
        "missing_values": int(df[["time", "count", "yes_price", "taker_side"]]
                              .isna().sum().sum()),
        "nonpositive_count": int((df["count"] <= 0).sum()),
        "fractional_count": int((df["count"] % 1 != 0).sum()),
        "price_out_of_range": int(((df["yes_price"] <= 0) | (df["yes_price"] >= 1)).sum()),
        "yes_plus_no_not_one": int((np.abs(df["yes_price"] + df["no_price"] - 1) > 1e-9).sum()),
        "first_trade_utc": str(df["time"].min()),
        "last_trade_utc": str(df["time"].max()),
        "timestamps_not_monotone_in_api_order": int(sum(
            (g.sort_values("api_seq")["time"].diff().dt.total_seconds() < 0).sum()
            for _, g in df.groupby("market"))),
    }
    if rep["duplicate_trade_ids"] or rep["missing_values"] or rep["nonpositive_count"]:
        raise ValueError(f"fatal data problem: {rep}")
    return rep


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the aggressor sign and signed size; sort chronologically."""
    out = df.copy()
    side = out["taker_side"]
    if not side.isin(["yes", "no"]).all():
        raise ValueError("taker_side must be 'yes' or 'no'")
    out["sign"] = np.where(side == "yes", 1.0, -1.0)
    out["signed_count"] = out["sign"] * out["count"]
    out["log_size"] = np.log(out["count"])
    out = out.sort_values(["market", "time", "api_seq"]).reset_index(drop=True)
    return out


def in_window(df: pd.DataFrame, start=MARKET_OPEN, end=RACE_CALL, col="time") -> pd.DataFrame:
    return df[(df[col] >= start) & (df[col] < end)]


def make_bars(trades: pd.DataFrame, freq: str = "1min", start=MARKET_OPEN,
              end=RACE_CALL, group_cols: dict | None = None) -> pd.DataFrame:
    """Aggregate prepared trades into regular bars, per market.

    ``group_cols`` maps an output prefix to a per-trade weight column in
    ``[0, 1]`` (a hard 0/1 group indicator or a posterior probability). For
    each prefix ``g`` the bar gets ``Q_g`` (net signed flow, contracts),
    ``V_g`` (gross volume) and ``N_g`` (weighted trade count).

    ``price`` is the last YES trade price in the bar, carried forward over
    bars with no trades (``n_trades == 0``): the last traded price is the
    information available at that time, but such bars are flagged so that
    analyses can exclude them.
    """
    group_cols = group_cols or {}
    out = []
    for mkt, g in trades.groupby("market"):
        g = g[(g["time"] >= start) & (g["time"] < end)].set_index("time")
        idx = pd.date_range(start.floor(freq), end, freq=freq, inclusive="left", tz="UTC")
        rs = g.resample(freq)
        bar = pd.DataFrame({
            "price": rs["yes_price"].last(),
            "n_trades": rs["count"].size(),
            "volume": rs["count"].sum(),
            "Q": rs["signed_count"].sum(),
            "buy_volume": g["count"].where(g["sign"] > 0, 0.0).resample(freq).sum(),
            "sell_volume": g["count"].where(g["sign"] < 0, 0.0).resample(freq).sum(),
        }).reindex(idx)
        for pfx, wcol in group_cols.items():
            w = g[wcol].astype(float)
            bar[f"Q_{pfx}"] = (w * g["signed_count"]).resample(freq).sum().reindex(idx)
            bar[f"V_{pfx}"] = (w * g["count"]).resample(freq).sum().reindex(idx)
            bar[f"N_{pfx}"] = w.resample(freq).sum().reindex(idx)
        flow_cols = [c for c in bar.columns if c != "price"]
        bar[flow_cols] = bar[flow_cols].fillna(0.0)
        # bars before the first trade have no price; drop them
        bar["price"] = bar["price"].ffill()
        bar = bar[bar["price"].notna()].copy()
        bar["stale"] = bar["n_trades"] == 0
        bar["market"] = mkt
        bar.index.name = "time"
        out.append(bar.reset_index())
    return pd.concat(out, ignore_index=True)
