import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from pmstudy import granger as G
from pmstudy import impact as I
from pmstudy import segmentation as S
from pmstudy.stats import bh, block_bootstrap_indices, diebold_mariano, holm, ols_hac


def test_bh_and_holm_match_statsmodels():
    p = np.array([0.001, 0.04, 0.03, 0.5, 0.2, 0.0004, 0.049])
    assert np.allclose(bh(p), multipletests(p, method="fdr_bh")[1])
    assert np.allclose(holm(p), multipletests(p, method="holm")[1])


def test_block_bootstrap_length_and_range():
    idx = block_bootstrap_indices(1003, 50, np.random.default_rng(0))
    assert len(idx) == 1003 and idx.min() >= 0 and idx.max() < 1003


def test_dm_detects_better_model():
    rng = np.random.default_rng(0)
    e_base = rng.normal(0, 1.2, 5000)
    e_model = rng.normal(0, 1.0, 5000)
    stat, p = diebold_mariano(e_base, e_model)
    assert stat > 0 and p < 0.01


def test_hac_recovers_flow_coefficient():
    rng = np.random.default_rng(1)
    n = 20000
    q = rng.standard_t(3, n) * 1000
    y = 0.4 * q / 1000 + rng.normal(0, 1, n)
    res = ols_hac(pd.Series(y), pd.DataFrame({"q": q / 1000}))
    lo, hi = res.conf_int().loc["q"]
    assert lo < 0.4 < hi


def _sim_var(n, b, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        y[t] = 0.2 * y[t - 1] + b * x[t - 1] + e[t]
    return pd.DataFrame({"y": y, "x": x})


def test_granger_power_and_size():
    caused = G.granger_wald(_sim_var(5000, 0.1, 0), "y", "x", 2)
    assert caused["p"] < 1e-4
    ps = [G.granger_wald(_sim_var(2000, 0.0, s), "y", "x", 2)["p"] for s in range(60)]
    # nominal size: rejections at 5% should be rare under the null
    assert np.mean(np.array(ps) < 0.05) < 0.15


def test_oos_forecast_prefers_true_predictor():
    df = _sim_var(8000, 0.3, 3)
    r = G.oos_forecast(df.iloc[:5000], df.iloc[5000:], "y", 2, ["x"])
    assert r["oos_r2_full_vs_ar"] > 0.03 and r["dm_full_vs_ar_p"] < 0.01


def test_trade_response_alignment_and_persistence():
    # every buy moves the price up 1c permanently, every sell down 1c
    rng = np.random.default_rng(5)
    n = 4000
    sign = rng.choice([-1.0, 1.0], n)
    price = 0.5 + np.cumsum(sign) * 0.0001
    t = pd.DataFrame({"market": "M", "time": pd.date_range("2024-10-10", periods=n, freq="s", tz="UTC"),
                      "api_seq": np.arange(n), "yes_price": price, "sign": sign,
                      "lab": np.where(rng.random(n) < 0.3, "L", "S")})
    r = I.trade_response(t, horizons=(1, 5))
    assert np.allclose(r["R1"].dropna(), 0.01)
    rows = I.persistence(r, "lab", horizons=(1, 5), n_boot=50)
    ratio = [x for x in rows if x.get("group") == "L" and x["k"] == 5][0]["ratio_to_k1"]
    assert ratio == pytest.approx(1.0, abs=0.1)


def test_hard_labels_and_cutoffs():
    p = np.array([0.05, 0.3, 0.85, 0.99])
    lab = S.hard_labels(p, 0.8, 0.2)
    assert lab.tolist() == ["S", "U", "L", "L"]
    c = S.implied_cutoffs(np.array([10, 200, 900, 5000]), lab)
    assert c["max_S"] == 10 and c["min_L"] == 900 and c["monotone"]


def test_ljung_box_matches_statsmodels():
    from statsmodels.stats.diagnostic import acorr_ljungbox
    e = np.random.default_rng(0).normal(size=3000)
    e[1:] += 0.05 * e[:-1]
    assert np.isclose(G.ljung_box(e, 20), acorr_ljungbox(e, lags=[20])["lb_pvalue"].iloc[0])


def test_impact_curve_recovers_power_law_exponent():
    rng = np.random.default_rng(2)
    n = 40000
    q = rng.choice([-1, 1], n) * np.exp(rng.uniform(np.log(10), np.log(1e5), n))
    dp = np.sign(q) * 0.02 * np.abs(q) ** 0.3 + rng.normal(0, 0.5, n)
    out = I.impact_curve(pd.DataFrame({"Q": q, "dp": dp}), "Q", n_bins=15, n_boot=0)
    assert abs(out["slope"] - 0.3) < 0.05


def test_clark_west_nested():
    from pmstudy.stats import clark_west
    rng = np.random.default_rng(3)
    n = 4000
    x = rng.normal(size=n)
    y = 0.3 * x + rng.normal(size=n)
    _, p_true = clark_west(y, np.zeros(n), 0.3 * x)
    noise = 0.05 * rng.normal(size=n)  # larger model with an irrelevant, noisy term
    _, p_null = clark_west(y - 0.3 * x, np.zeros(n), noise)
    assert p_true < 0.001 and p_null > 0.05
