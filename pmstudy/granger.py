"""Granger-type predictability tests and chronological out-of-sample checks.

Design choices:

* Net signed flows and one-minute price changes are already stationary
  (checked by ADF and KPSS), so they enter in levels; differencing a
  stationary series over-differences it and induces a unit-root MA
  component.
* Primary tests are bivariate (one flow series against one-minute price
  changes, or against a mispricing measure); a four-variable conditional
  system (dp, Q_L, Q_S, Q_U) at the BIC lag is reported as robustness, so
  each group's flow can be tested conditional on the other flows and on
  lagged returns.
* Wald tests use Newey-West (HAC) covariance, robust to heteroskedasticity and
  to the residual autocorrelation that remains in these regressions; HC1
  p-values are kept for comparison.
* The lag order is chosen once by BIC; other lag orders are reported as
  sensitivity, and p-values are adjusted for every test reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, coint, kpss

from pmstudy.stats import clark_west, diebold_mariano, lagmat, nw_lags


def ljung_box(e: np.ndarray, m: int = 20) -> float:
    """Ljung-Box p-value for residual autocorrelation up to lag m (O(n m))."""
    e = e - e.mean()
    n = len(e)
    d = e @ e
    q = sum((e[k:] @ e[:-k] / d) ** 2 / (n - k) for k in range(1, m + 1)) * n * (n + 2)
    return float(sps.chi2.sf(q, m))


def unit_root(s: pd.Series, max_n: int | None = None) -> dict:
    x = s.dropna().to_numpy()
    if max_n:
        x = x[:max_n]
    adf = adfuller(x, autolag="AIC")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp = kpss(x, regression="c", nlags="auto")
    return {"n": int(len(x)), "adf_stat": float(adf[0]), "adf_p": float(adf[1]),
            "kpss_stat": float(kp[0]), "kpss_p_bounded": float(kp[1])}


def select_lag(df: pd.DataFrame, maxlags: int = 30) -> dict:
    sel = VAR(df.to_numpy()).select_order(maxlags=maxlags)
    return {"bic": int(max(sel.bic, 1)), "aic": int(max(sel.aic, 1)), "hqic": int(max(sel.hqic, 1))}


def design(df: pd.DataFrame, target: str, lags: int) -> tuple[pd.Series, pd.DataFrame]:
    X = pd.concat([lagmat(df[c], lags, c) for c in df.columns], axis=1)
    d = pd.concat([df[target].rename("y"), X], axis=1).dropna()
    return d["y"], sm.add_constant(d.drop(columns="y"))


def granger_wald(df: pd.DataFrame, target: str, cause: str, lags: int) -> dict:
    """HAC (Newey-West) Wald test that all lags of ``cause`` are zero in the
    ``target`` equation; the HC1 p-value is reported alongside."""
    y, X = design(df, target, lags)
    fit = sm.OLS(y, X)
    res = fit.fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags(len(y))})
    names = [f"{cause}_l{k}" for k in range(1, lags + 1)]
    R = np.zeros((lags, X.shape[1]))
    for i, n in enumerate(names):
        R[i, list(X.columns).index(n)] = 1.0
    w = res.wald_test(R, scalar=True)
    w_hc1 = fit.fit(cov_type="HC1").wald_test(R, scalar=True)
    lb_p = ljung_box(res.resid.to_numpy(), 20)
    # partial R^2 of the cause lags (non-robust; descriptive effect size)
    res_r = sm.OLS(y, X.drop(columns=names)).fit()
    partial_r2 = (res_r.ssr - res.ssr) / res_r.ssr
    return {"target": target, "cause": cause, "lags": lags, "n": int(res.nobs),
            "wald_chi2": float(w.statistic), "df": lags, "p": float(w.pvalue),
            "p_hc1": float(w_hc1.pvalue), "hac_lags": nw_lags(len(y)),
            "partial_r2": float(partial_r2), "r2_full": float(res.rsquared),
            "ljung_box_20_p": lb_p,
            "sum_cause_coefs": float(res.params[names].sum())}


def shift_placebo(df: pd.DataFrame, target: str, cause: str, lags: int,
                  n_rep: int = 99, min_shift: int = 1440, seed: int = 0) -> dict:
    """Circularly shift the cause series by >= one day and recompute the Wald statistic.

    Preserves each series' own autocorrelation and heavy tails while
    breaking their temporal alignment; the empirical p-value is the share of
    shifted statistics at least as large as the observed one.
    """
    rng = np.random.default_rng(seed)
    obs = granger_wald(df, target, cause, lags)["wald_chi2"]
    n = len(df)
    stats_ = []
    for _ in range(n_rep):
        k = int(rng.integers(min_shift, n - min_shift))
        d = df.copy()
        d[cause] = np.roll(d[cause].to_numpy(), k)
        stats_.append(granger_wald(d, target, cause, lags)["wald_chi2"])
    stats_ = np.array(stats_)
    return {"observed": float(obs), "placebo_median": float(np.median(stats_)),
            "placebo_p95": float(np.quantile(stats_, 0.95)),
            "empirical_p": float((1 + (stats_ >= obs).sum()) / (n_rep + 1))}


def oos_forecast(train: pd.DataFrame, test: pd.DataFrame, target: str,
                 lags: int, extra: list[str]) -> dict:
    """Compare an AR(lags) forecast of ``target`` with AR + lagged ``extra`` series.

    Fitted on ``train`` only; one-step-ahead forecasts on ``test`` with
    coefficients held fixed. Also reports the zero forecast.
    """
    cols_ar = [target]
    cols_full = [target] + extra

    def fit_predict(cols):
        y_tr, X_tr = design(train[cols], target, lags)
        beta = np.linalg.lstsq(X_tr.to_numpy(), y_tr.to_numpy(), rcond=None)[0]
        y_te, X_te = design(test[cols], target, lags)
        return y_te, X_te.to_numpy() @ beta

    y_te, f_ar = fit_predict(cols_ar)
    y_te2, f_full = fit_predict(cols_full)
    common = y_te.index.intersection(y_te2.index)
    y = y_te.loc[common].to_numpy()
    f_ar = pd.Series(f_ar, index=y_te.index).loc[common].to_numpy()
    f_full = pd.Series(f_full, index=y_te2.index).loc[common].to_numpy()
    e0, e_ar, e_full = y, y - f_ar, y - f_full
    dm_full, p_full = diebold_mariano(e_ar, e_full)
    dm_ar, p_ar = diebold_mariano(e0, e_ar)
    # the models are nested: DM is not normal under the null, Clark-West is the standard test
    cw, p_cw = clark_west(y, f_ar, f_full)
    mse = lambda e: float(np.mean(e ** 2))
    return {"target": target, "extra": extra, "lags": lags, "n_test": int(len(y)),
            "mse_zero": mse(e0), "mse_ar": mse(e_ar), "mse_full": mse(e_full),
            "oos_r2_ar_vs_zero": float(1 - mse(e_ar) / mse(e0)),
            "oos_r2_full_vs_ar": float(1 - mse(e_full) / mse(e_ar)),
            "dm_full_vs_ar": dm_full, "dm_full_vs_ar_p": p_full,
            "dm_ar_vs_zero": dm_ar, "dm_ar_vs_zero_p": p_ar,
            "cw_full_vs_ar": cw, "cw_full_vs_ar_p_one_sided": p_cw}


def engle_granger(price: pd.Series, cum_flow: pd.Series) -> dict:
    d = pd.concat([price, cum_flow], axis=1).dropna()
    t, p, _ = coint(d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy())
    return {"eg_stat": float(t), "eg_p": float(p), "n": int(len(d))}
