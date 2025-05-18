"""Inference helpers: HAC regression, block bootstrap, multiple testing, DM test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def nw_lags(n: int) -> int:
    """Newey-West (1994) plug-in bandwidth floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def ols_hac(y, X, maxlags: int | None = None, add_const: bool = True):
    """OLS with Newey-West HAC covariance (Bartlett kernel, small-sample correction)."""
    X = sm.add_constant(X, has_constant="add") if add_const else X
    L = nw_lags(len(y)) if maxlags is None else maxlags
    return sm.OLS(y, X, missing="drop").fit(cov_type="HAC",
                                            cov_kwds={"maxlags": L, "use_correction": True})


def coef_table(res, names, scale: float = 1.0) -> list[dict]:
    ci = res.conf_int()
    rows = []
    for n in names:
        rows.append({
            "term": n,
            "coef": float(res.params[n]) * scale,
            "se": float(res.bse[n]) * scale,
            "ci_low": float(ci.loc[n, 0]) * scale,
            "ci_high": float(ci.loc[n, 1]) * scale,
            "t": float(res.tvalues[n]),
            "p": float(res.pvalues[n]),
        })
    return rows


def block_bootstrap_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap: concatenate random length-``block`` runs to length n."""
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=k)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:n]


def cluster_bootstrap(values: dict[str, np.ndarray], clusters: np.ndarray, stat,
                      n_boot: int = 2000, seed: int = 0, ci: float = 0.95):
    """Resample whole clusters (e.g. trading days) with replacement.

    ``stat`` maps a dict of arrays (same keys as ``values``) to a float.
    Returns (point estimate, lower, upper, bootstrap draws).
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(uniq))]
    point = stat(values)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[j] for j in pick])
        draws[b] = stat({k: v[idx] for k, v in values.items()})
    a = (1 - ci) / 2
    lo, hi = np.nanquantile(draws, [a, 1 - a])
    return float(point), float(lo), float(hi), draws


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (FDR)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (FWER)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (n - np.arange(n)))
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def diebold_mariano(e_base: np.ndarray, e_model: np.ndarray, h: int = 1):
    """DM test of equal squared-error loss; positive stat favours ``e_model``.

    Uses a Newey-West long-run variance with ``max(h - 1, nw_lags(n))`` lags
    and the Harvey-Leybourne-Newbold small-sample correction.
    """
    d = np.asarray(e_base, float) ** 2 - np.asarray(e_model, float) ** 2
    d = d[np.isfinite(d)]
    n = len(d)
    L = max(h - 1, nw_lags(n))
    dc = d - d.mean()
    lrv = dc @ dc / n
    for k in range(1, L + 1):
        w = 1 - k / (L + 1)
        lrv += 2 * w * (dc[k:] @ dc[:-k]) / n
    dm = d.mean() / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


def clark_west(y: np.ndarray, f_small: np.ndarray, f_large: np.ndarray) -> tuple[float, float]:
    """Clark-West (2007) MSPE-adjusted test for nested forecasting models.

    H0: the larger model adds no predictive content. One-sided p-value
    (H1: the larger model forecasts better); Newey-West long-run variance.
    """
    y, a, b = (np.asarray(v, float) for v in (y, f_small, f_large))
    f = (y - a) ** 2 - ((y - b) ** 2 - (a - b) ** 2)
    f = f[np.isfinite(f)]
    n = len(f)
    L = nw_lags(n)
    fc = f - f.mean()
    lrv = fc @ fc / n
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (fc[k:] @ fc[:-k]) / n
    stat = f.mean() / np.sqrt(lrv / n)
    return float(stat), float(stats.norm.sf(stat))


def lagmat(s: pd.Series, lags: int, name: str) -> pd.DataFrame:
    return pd.concat({f"{name}_l{k}": s.shift(k) for k in range(1, lags + 1)}, axis=1)
