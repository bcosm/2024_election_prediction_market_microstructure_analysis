import numpy as np
import pandas as pd

from pmstudy import events as E


def _bars(prices, q_l=None, q_s=None):
    n = len(prices)
    b = pd.DataFrame({
        "time": pd.date_range("2024-10-10", periods=n, freq="1min", tz="UTC"),
        "price": prices, "stale": np.zeros(n, bool),
        "Q_L": np.zeros(n) if q_l is None else q_l,
        "Q_S": np.zeros(n) if q_s is None else q_s,
    })
    b["Q"] = b["Q_L"] + b["Q_S"]
    return b


def test_deviation_is_causal():
    rng = np.random.default_rng(0)
    p = pd.Series(0.5 + np.cumsum(rng.normal(0, 0.003, 400)))
    base = E.deviation(p, 5, 60)
    bumped = p.copy()
    bumped.iloc[300:] += 0.2
    after = E.deviation(bumped, 5, 60)
    pd.testing.assert_frame_equal(base.iloc[:300], after.iloc[:300])
    assert not np.allclose(base["z"].iloc[300:305], after["z"].iloc[300:305])


def test_no_backfill_warmup_is_nan():
    p = pd.Series(np.linspace(0.4, 0.6, 100))
    d = E.deviation(p, 5, 60)
    assert d["ma"].iloc[:4].isna().all()
    assert d["z"].iloc[:64].isna().all()


def test_detect_is_non_overlapping():
    rng = np.random.default_rng(1)
    b = _bars(0.5 + np.cumsum(rng.normal(0, 0.01, 3000)))
    dv = E.deviation(b["price"], 5, 60)
    b["dev"], b["z"] = dv["dev"], dv["z"]
    idx = E.detect(b, "z", 1.0, horizon=30)
    assert len(idx) > 10
    assert np.all(np.diff(idx) > 30)
    assert idx.max() + 30 < len(b)


def test_outcome_orientation():
    # price jumps up 5c at bar 70 then falls back 3c by bar 80; small-trade sellers push it back
    p = np.full(120, 0.50)
    p[70:] = 0.55
    p[80:] = 0.52
    q_s = np.zeros(120)
    q_s[69] = 400.0   # buying that built the deviation
    q_s[75] = -300.0  # selling afterwards (corrective)
    b = _bars(p, q_s=q_s)
    dv = E.deviation(b["price"], 5, 60)
    b["dev"], b["z"] = dv["dev"], dv["z"]
    o = E.outcomes(b, np.array([70]), horizon=10, pre=5)
    assert o["s"].iloc[0] == 1
    assert o["reversal_cents"].iloc[0] == np.float64(3.0) or abs(o["reversal_cents"].iloc[0] - 3.0) < 1e-9
    assert o["corrective_Q_S"].iloc[0] == 300.0
    assert o["pushing_Q_S"].iloc[0] == 400.0
    assert o["corrective_Q_L"].iloc[0] == 0.0


def test_shuffled_path_keeps_increments():
    rng = np.random.default_rng(2)
    b = _bars(0.5 + np.cumsum(rng.normal(0, 0.01, 500)))
    s = E.shuffled_path(b, np.random.default_rng(3))
    assert np.allclose(np.sort(np.diff(s["price"])), np.sort(np.diff(b["price"])))
    assert s["price"].iloc[0] == b["price"].iloc[0]


def test_gap_closure_is_mechanical_on_a_random_walk():
    """On a pure random walk the '75% gap closed' criterion still fires often:
    the MA catches up with the price, so gap closure is not evidence of correction."""
    rng = np.random.default_rng(4)
    b = _bars(0.5 + np.cumsum(rng.normal(0, 0.005, 20000)))
    dv = E.deviation(b["price"], 5, 60)
    b["dev"], b["z"] = dv["dev"], dv["z"]
    idx = E.detect(b, "z", 2.0, horizon=30)
    o = E.outcomes(b, idx, 30)
    assert (o["gap_closed"] >= 0.75).mean() > 0.3
    # whereas the price itself does not revert on average
    assert abs(o["reversal_cents"].mean()) < 3 * o["reversal_cents"].std() / np.sqrt(len(o))
