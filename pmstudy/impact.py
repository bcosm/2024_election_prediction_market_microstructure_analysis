"""Contemporaneous/predictive flow regressions, impact curves and persistence."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import logit

from pmstudy.stats import block_bootstrap_indices, coef_table, ols_hac

CENTS = 100.0
PER = 1000.0  # flows are expressed per 1,000 contracts


def add_returns(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-market price changes in cents and in log-odds."""
    out = []
    for _, b in bars.groupby("market"):
        b = b.sort_values("time").copy()
        p = b["price"].clip(0.005, 0.995)
        b["dp"] = b["price"].diff() * CENTS
        b["dlogit"] = pd.Series(logit(p), index=b.index).diff()
        b["dp_next"] = b["dp"].shift(-1)
        out.append(b)
    return pd.concat(out, ignore_index=True)


def flow_regression(b: pd.DataFrame, flows: list[str], dep: str = "dp",
                    predictive: bool = False, maxlags: int | None = None,
                    active_only: bool = False, per: float = PER) -> dict:
    """Regress price change on signed flows (per 1,000 contracts), HAC errors.

    Contemporaneous: dp_t ~ Q_t. Predictive: dp_{t+1} ~ Q_t + dp_t.
    """
    d = b.copy()
    for f in flows:
        d[f + "_k"] = d[f] / per
    xcols = [f + "_k" for f in flows]
    y = dep
    if predictive:
        d["y_next"] = d[dep].shift(-1)
        d["dep_lag0"] = d[dep]
        y = "y_next"
        xcols = xcols + ["dep_lag0"]
    if active_only:
        d = d[~d["stale"]]
    d = d.dropna(subset=[y] + xcols)
    res = ols_hac(d[y], d[xcols], maxlags=maxlags)
    out = {
        "n": int(res.nobs), "r2": float(res.rsquared), "hac_lags": int(res.cov_kwds["maxlags"])
        if hasattr(res, "cov_kwds") and "maxlags" in res.cov_kwds else None,
        "coefs": coef_table(res, xcols),
    }
    # standardised effect: change in dep per one-SD move in each flow
    for row in out["coefs"]:
        if row["term"].endswith("_k"):
            row["per_sd"] = row["coef"] * float(d[row["term"]].std())
    # equality of per-contract coefficients across the first two flow groups
    if len(flows) >= 2:
        w = res.t_test(f"{xcols[0]} - {xcols[1]} = 0")
        out["diff_first_two"] = {"est": float(np.squeeze(w.effect)),
                                 "se": float(np.squeeze(w.sd)),
                                 "p": float(np.squeeze(w.pvalue))}
    return out


def resample_bars(bars: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Aggregate 1-minute bars to a coarser frequency (sum flows, last price)."""
    out = []
    flow = [c for c in bars.columns if c.startswith(("Q", "V_", "N_", "volume", "n_trades",
                                                     "buy_volume", "sell_volume"))]
    for m, b in bars.groupby("market"):
        r = b.set_index("time").resample(freq)
        nb = r[flow].sum()
        nb["price"] = r["price"].last()
        nb["stale"] = nb["n_trades"] == 0
        nb["market"] = m
        out.append(nb.reset_index())
    return pd.concat(out, ignore_index=True)


def impact_curve(b: pd.DataFrame, flow: str, n_bins: int = 15, n_boot: int = 500,
                 block: int = 60, seed: int = 0, trim: float | None = None) -> dict:
    """Sign-aligned price response vs |net flow|, with a power-law exponent.

    For bars with non-zero net flow ``Q``, y = sign(Q) * dp (cents) and
    x = |Q|. Bars are grouped into equal-count bins of x; the exponent delta
    of mean y = a (mean x)^delta, fitted to the bin means by nonlinear least
    squares in levels (a log-log fit breaks down when a bin mean is ~0), is
    the power-law exponent. Uncertainty: moving-block bootstrap over bars.
    """
    d = b[(b[flow] != 0) & b["dp"].notna()]
    if trim is not None:
        d = d[d[flow].abs() <= d[flow].abs().quantile(1 - trim)]
    x = np.abs(d[flow].to_numpy())
    y = np.sign(d[flow].to_numpy()) * d["dp"].to_numpy()

    def fit(xv, yv):
        q = np.quantile(xv, np.linspace(0, 1, n_bins + 1))
        q[-1] += 1
        k = np.clip(np.searchsorted(q, xv, side="right") - 1, 0, n_bins - 1)
        mx = np.array([xv[k == j].mean() if (k == j).any() else np.nan for j in range(n_bins)])
        my = np.array([yv[k == j].mean() if (k == j).any() else np.nan for j in range(n_bins)])
        ok = np.isfinite(mx) & np.isfinite(my) & (mx > 0)
        if ok.sum() < 3:
            return np.nan, mx, my, ok
        # power law y = a x^delta fitted to the bin means by nonlinear least
        # squares in levels (a log-log fit breaks down when a bin mean is ~0)
        pos = ok & (my > 0)
        try:
            d0 = np.polyfit(np.log(mx[pos]), np.log(my[pos]), 1)[0] if pos.sum() >= 3 else 0.0
            d0 = float(np.clip(d0, -1.5, 1.5))
            a0 = float(np.mean(my[ok]) / np.mean(mx[ok] ** d0))
            (a, slope), _ = curve_fit(lambda xx, a, d: a * xx ** d, mx[ok], my[ok], p0=[a0, d0], maxfev=20000)
        except (RuntimeError, ValueError):
            slope = np.nan
        return float(slope), mx, my, ok

    slope, mx, my, ok = fit(x, y)
    rng = np.random.default_rng(seed)
    boots = [np.nan]
    for _ in range(n_boot):
        idx = block_bootstrap_indices(len(x), block, rng)
        boots.append(fit(x[idx], y[idx])[0])
    boots = np.array(boots)
    lo, hi = (np.nanquantile(boots, [0.025, 0.975]) if np.isfinite(boots).any()
              else (np.nan, np.nan))
    # alternative specifications on the bar level: linear, sqrt and log in |Q|
    alt = {}
    for name, f in {"linear": x, "sqrt": np.sqrt(x), "log1p": np.log1p(x)}.items():
        X = np.column_stack([np.ones_like(f), f])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        alt[name] = {"r2": float(1 - resid.var() / y.var())}
    return {"flow": flow, "n_bars": int(len(x)), "slope": float(slope),
            "slope_ci": [float(lo), float(hi)],
            "n_bins_used": int(ok.sum()),
            "bins": {"mean_abs_flow": mx.tolist(), "mean_aligned_dp": my.tolist()},
            "mean_aligned_dp_all": float(y.mean()),
            "alt_specs": alt}


def binned_median_powerlaw(b: pd.DataFrame, vol_col: str) -> float:
    """Binned median |dp| vs unsigned volume: a coarse alternative to the
    sign-aligned fit above. Kept for comparison; not used for inference.
    """
    d = b[(b[vol_col] > 1e-9) & (b["dp"].abs() > 1e-9)]
    x = d[vol_col].to_numpy()
    y = d["dp"].abs().to_numpy()
    bins = np.logspace(np.log10(x.min()), np.log10(x.max()), 60)
    k = np.digitize(x, bins)
    mx, my = [], []
    for j in range(1, len(bins)):
        m = k == j
        if m.any():
            mx.append(x[m].mean())
            my.append(np.median(y[m]))
    mx, my = np.array(mx), np.array(my)
    ok = (mx > 0) & (my > 0)
    return float(np.polyfit(np.log10(mx[ok]), np.log10(my[ok]), 1)[0])


def trade_response(trades: pd.DataFrame, horizons=(1, 5, 20, 50, 100)) -> pd.DataFrame:
    """Sign-aligned YES-price change from just before trade i to trade i+k-1.

    R_i(k) = sign_i * (p_{i+k-1} - p_{i-1}) in cents, computed within market in
    chronological order. k=1 is the trade's own price relative to the previous
    print (it includes bid-ask bounce: no quote data are available).
    """
    out = []
    for _, g in trades.groupby("market"):
        g = g.sort_values(["time", "api_seq"]).copy()
        p = g["yes_price"].to_numpy() * CENTS
        prev = np.r_[np.nan, p[:-1]]
        for k in horizons:
            fwd = np.r_[p[k - 1:], np.full(k - 1, np.nan)]
            g[f"R{k}"] = g["sign"].to_numpy() * (fwd - prev)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def persistence(resp: pd.DataFrame, group_col: str, groups=("L", "S"),
                horizons=(1, 5, 20, 50, 100), n_boot: int = 500, block: int = 500,
                seed: int = 0) -> list[dict]:
    """Mean sign-aligned response by group and the ratio-of-means G(k)/G(1).

    The ratio of means is stable where the mean/median of per-trade ratios
    is not (that ratio divides by a one-tick first move). CIs: moving-block
    bootstrap over the trade sequence of each market.
    """
    rng = np.random.default_rng(seed)
    rows = []
    cols = [f"R{k}" for k in horizons]
    for mkt, g in resp.groupby("market"):
        g = g.dropna(subset=cols)
        lab = g[group_col].to_numpy()
        R = g[cols].to_numpy()
        n = len(g)

        def stats_for(idx):
            res = {}
            for grp in groups:
                m = lab[idx] == grp
                mean = R[idx][m].mean(axis=0)
                res[grp] = mean
            return res

        point = stats_for(np.arange(n))
        boots = {grp: [] for grp in groups}
        for _ in range(n_boot):
            idx = block_bootstrap_indices(n, block, rng)
            s = stats_for(idx)
            for grp in groups:
                boots[grp].append(s[grp])
        for grp in groups:
            B = np.array(boots[grp])
            for j, k in enumerate(horizons):
                ratio_b = B[:, j] / B[:, 0]
                rows.append({
                    "market": mkt, "group": grp, "k": k,
                    "n_trades": int((lab == grp).sum()),
                    "mean_response_cents": float(point[grp][j]),
                    "ci": [float(x) for x in np.nanquantile(B[:, j], [0.025, 0.975])],
                    "ratio_to_k1": float(point[grp][j] / point[grp][0]),
                    "ratio_ci": [float(x) for x in np.nanquantile(ratio_b, [0.025, 0.975])],
                })
        # difference in persistence ratio between the first two groups
        if len(groups) >= 2:
            A, Bm = np.array(boots[groups[0]]), np.array(boots[groups[1]])
            for j, k in enumerate(horizons):
                d_b = A[:, j] / A[:, 0] - Bm[:, j] / Bm[:, 0]
                d = point[groups[0]][j] / point[groups[0]][0] - point[groups[1]][j] / point[groups[1]][0]
                rows.append({"market": mkt, "group": f"{groups[0]}-{groups[1]}", "k": k,
                             "ratio_diff": float(d),
                             "ratio_diff_ci": [float(x) for x in np.nanquantile(d_b, [0.025, 0.975])]})
    return rows
