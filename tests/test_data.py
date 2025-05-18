import gzip
import json

import numpy as np
import pandas as pd
import pytest

from pmstudy import data as D

T0 = pd.Timestamp("2024-10-10 15:00", tz="UTC")


def _trades(rows):
    """rows: (seconds after T0, count, yes_price, taker_side)."""
    df = pd.DataFrame([{
        "trade_id": f"t{i}", "market": "PRES-2024-DJT", "time": T0 + pd.Timedelta(seconds=s),
        "count": float(c), "yes_price": y, "no_price": round(1 - y, 4),
        "taker_side": side, "api_seq": i,
    } for i, (s, c, y, side) in enumerate(rows)])
    return D.prepare(df)


def test_sign_and_signed_count():
    t = _trades([(0, 10, 0.55, "yes"), (1, 4, 0.54, "no")])
    assert t["sign"].tolist() == [1.0, -1.0]
    assert t["signed_count"].tolist() == [10.0, -4.0]


def test_no_taker_trade_keeps_yes_price():
    """A taker buying NO at 46c trades at a YES price of 54c; the price series must stay on the YES scale."""
    t = _trades([(0, 5, 0.55, "yes"), (1, 5, 0.54, "no"), (2, 5, 0.55, "yes")])
    b = D.make_bars(t, start=T0, end=T0 + pd.Timedelta(minutes=1))
    assert b["price"].iloc[0] == pytest.approx(0.55)
    assert t["yes_price"].between(0.5, 0.6).all()


def test_bar_flows_known_directions():
    rows = [
        (5, 100, 0.50, "yes"),   # minute 0: +100
        (20, 30, 0.49, "no"),    # minute 0: -30
        (65, 7, 0.51, "yes"),    # minute 1: +7
        (70, 7, 0.51, "yes"),    # minute 1: +7
        (80, 50, 0.50, "no"),    # minute 1: -50
        # minute 2: no trades
        (190, 1000, 0.52, "yes"),  # minute 3: +1000 (large)
    ]
    t = _trades(rows)
    t["is_L"] = (t["count"] >= 1000).astype(float)
    t["is_S"] = 1 - t["is_L"]
    b = D.make_bars(t, start=T0, end=T0 + pd.Timedelta(minutes=4),
                    group_cols={"L": "is_L", "S": "is_S"})
    assert b["Q"].tolist() == [70.0, -36.0, 0.0, 1000.0]
    assert b["volume"].tolist() == [130.0, 64.0, 0.0, 1000.0]
    assert b["buy_volume"].tolist() == [100.0, 14.0, 0.0, 1000.0]
    assert b["sell_volume"].tolist() == [30.0, 50.0, 0.0, 0.0]
    assert b["n_trades"].tolist() == [2, 3, 0, 1]
    assert b["Q_L"].tolist() == [0.0, 0.0, 0.0, 1000.0]
    assert b["Q_S"].tolist() == [70.0, -36.0, 0.0, 0.0]
    # price carried forward over the empty minute and flagged stale
    assert b["price"].tolist() == pytest.approx([0.49, 0.50, 0.50, 0.52])
    assert b["stale"].tolist() == [False, False, True, False]


def test_posterior_weighted_flow_partitions_total():
    t = _trades([(1, 10, 0.5, "yes"), (2, 300, 0.5, "no"), (3, 2000, 0.5, "yes")])
    t["pL"] = [0.0, 0.5, 1.0]
    t["pS"] = 1 - t["pL"]
    b = D.make_bars(t, start=T0, end=T0 + pd.Timedelta(minutes=1), group_cols={"L": "pL", "S": "pS"})
    assert b["Q_L"].iloc[0] + b["Q_S"].iloc[0] == pytest.approx(b["Q"].iloc[0])
    assert b["Q_L"].iloc[0] == pytest.approx(-150 + 2000)


def test_validate_flags_duplicates(tmp_path):
    t = _trades([(0, 1, 0.5, "yes"), (1, 1, 0.5, "no")])
    rep = D.validate(t)
    assert rep["duplicate_trade_ids"] == 0
    dup = pd.concat([t, t.iloc[[0]]])
    with pytest.raises(ValueError):
        D.validate(dup)


def test_load_raw_orders_chronologically(tmp_path):
    for m in D.MARKETS:
        with gzip.open(tmp_path / f"{m}.jsonl.gz", "wt") as fh:
            # newest first, as the API returns them
            for i, ts in enumerate(["2024-10-05T00:00:02Z", "2024-10-05T00:00:01Z"]):
                fh.write(json.dumps({"trade_id": f"{m}{i}", "ticker": m, "created_time": ts,
                                     "count": 3, "yes_price": 50, "no_price": 50,
                                     "taker_side": "yes"}) + "\n")
    df = D.load_raw(tmp_path)
    g = df[df["market"] == D.MARKETS[0]].sort_values("api_seq")
    assert g["time"].is_monotonic_increasing
    assert np.all(df["count"] == 3.0)
