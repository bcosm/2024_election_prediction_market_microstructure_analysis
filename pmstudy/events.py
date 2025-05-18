"""Moving-average deviation episodes ("mispricing" events).

A deviation from a short moving average is a *price-path statistic*, not a
measure of mispricing: there is no independent fair-value benchmark for
these contracts at minute frequency. The quantities below are therefore
called MA-deviation episodes.

Everything is causal: the moving average at bar t uses bars t-w+1..t, and
the z-score of the deviation at t is standardised by the mean and standard
deviation of deviations over bars t-z_window..t-1. No backward filling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CENTS = 100.0


def deviation(price: pd.Series, ma_window: int = 5, z_window: int = 60,
              kind: str = "cents") -> pd.DataFrame:
    """Causal MA deviation and its trailing z-score for one market's bars."""
    p = price.astype(float)
    ma = p.rolling(ma_window, min_periods=ma_window).mean()
    if kind == "cents":
        d = (p - ma) * CENTS
    elif kind == "pct":
        d = (p - ma) / ma
    else:
        raise ValueError(kind)
    prior = d.shift(1).rolling(z_window, min_periods=z_window)
    z = (d - prior.mean()) / prior.std()
    z = z.where(np.isfinite(z))
    return pd.DataFrame({"ma": ma, "dev": d, "z": z})


def detect(b: pd.DataFrame, rule: str = "z", thr: float = 2.0, horizon: int = 60,
           require_trade: bool = True) -> np.ndarray:
    """Indices (positions in ``b``) of non-overlapping episodes.

    An episode starts at bar t when the rule fires (|z| >= thr, or
    |pct deviation| >= thr for ``rule='pct'``) and the bar printed a trade.
    After an episode no new one may start within ``horizon`` bars, so outcome
    windows never overlap. Episodes whose window runs past the sample end
    are dropped.
    """
    stat = b["z"].to_numpy() if rule == "z" else b["dev_pct"].to_numpy()
    fire = np.abs(stat) >= thr
    fire &= np.isfinite(stat)
    if require_trade:
        fire &= ~b["stale"].to_numpy()
    n = len(b)
    out, nxt = [], 0
    for i in np.flatnonzero(fire):
        if i < nxt or i + horizon >= n:
            continue
        out.append(i)
        nxt = i + horizon + 1
    return np.array(out, dtype=int)


def controls(b: pd.DataFrame, horizon: int, rng: np.random.Generator,
             n_max: int = 5000, zmax: float = 1.0) -> np.ndarray:
    """Non-overlapping active bars with |z| < zmax, used as the no-event baseline."""
    ok = (~b["stale"].to_numpy()) & (np.abs(b["z"].to_numpy()) < zmax) & np.isfinite(b["z"].to_numpy())         & (b["dev"].to_numpy() != 0)
    cand = np.flatnonzero(ok)
    cand = cand[cand + horizon < len(b)]
    rng.shuffle(cand)
    taken, used = [], np.zeros(len(b), bool)
    for i in cand:
        if used[max(0, i - horizon):i + horizon + 1].any():
            continue
        taken.append(i)
        used[i] = True
        if len(taken) >= n_max:
            break
    return np.sort(np.array(taken, dtype=int))


def tick_controls(b: pd.DataFrame, horizon: int, rng: np.random.Generator,
                  n_max: int = 5000, zmax: float = 2.0) -> np.ndarray:
    """Non-event bars whose last price moved by at least one tick, in the
    direction of the MA deviation: isolates ordinary tick reversal (bid-ask
    bounce) from anything specific to large standardised deviations."""
    p = b["price"].to_numpy()
    dp = np.r_[0.0, np.diff(p)]
    dev = b["dev"].to_numpy()
    z = b["z"].to_numpy()
    ok = (~b["stale"].to_numpy()) & (np.abs(dp) > 0.005) & np.isfinite(z) & (np.abs(z) < zmax)         & (np.sign(dp) == np.sign(dev))
    cand = np.flatnonzero(ok)
    cand = cand[cand + horizon < len(b)]
    rng.shuffle(cand)
    taken, used = [], np.zeros(len(b), bool)
    for i in cand:
        if used[max(0, i - horizon):i + horizon + 1].any():
            continue
        taken.append(i)
        used[i] = True
        if len(taken) >= n_max:
            break
    return np.sort(np.array(taken, dtype=int))


def outcomes(b: pd.DataFrame, idx: np.ndarray, horizon: int, groups=("L", "S"),
             pre: int = 5, dev_col: str = "dev") -> pd.DataFrame:
    """Per-episode outcomes, all oriented so that positive = toward the MA.

    s = sign of the deviation at t.
    * reversal_cents = -s * (P_{t+h} - P_t): price move back toward the MA.
    * gap_closed = 1 - |dev_{t+h}| / |dev_t| (the gap-closure metric).
    * corrective_Q_g = -s * sum of group-g net signed flow over (t, t+h].
    * pushing_Q_g = s * sum of group-g net signed flow over (t-pre, t]
      (flow in the direction of the deviation, i.e. that built it).
    """
    p = b["price"].to_numpy() * CENTS
    dev = b[dev_col].to_numpy()
    s = np.sign(dev[idx])
    rows = {
        "time": b["time"].to_numpy()[idx],
        "s": s,
        "abs_dev": np.abs(dev[idx]),
        "abs_z": np.abs(b["z"].to_numpy()[idx]),
        "price": p[idx],
        "reversal_cents": -s * (p[idx + horizon] - p[idx]),
        "gap_closed": 1 - np.abs(dev[idx + horizon]) / np.abs(dev[idx]),
    }
    for g in groups + ("",):
        col = f"Q_{g}" if g else "Q"
        q = b[col].to_numpy()
        cs = np.r_[0.0, np.cumsum(q)]
        post = cs[idx + horizon + 1] - cs[idx + 1]
        pre_sum = cs[idx + 1] - cs[np.maximum(idx + 1 - pre, 0)]
        name = g if g else "all"
        rows[f"corrective_Q_{name}"] = -s * post
        rows[f"pushing_Q_{name}"] = s * pre_sum
    return pd.DataFrame(rows)


def shuffled_path(b: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Random-walk placebo: same price changes in random order (same start price).

    Under this null the price is a martingale-like walk with the empirical
    increment distribution, so any 'gap closure' measured on it is produced
    by the construction of the deviation statistic itself.
    """
    p = b["price"].to_numpy()
    dp = np.diff(p)
    rng.shuffle(dp)
    out = b.copy()
    out["price"] = np.r_[p[0], p[0] + np.cumsum(dp)]
    return out
