"""Stage 3: MA-deviation episodes with non-overlapping windows, controls and placebos.

Output: results/events.json, work/events_main.parquet
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmstudy import events as E  # noqa: E402
from pmstudy.stats import bh, cluster_bootstrap  # noqa: E402

RES, WORK = ROOT / "results", ROOT / "work"
N_BOOT = 2000
N_PLACEBO = 20


def dump(obj, name):
    with open(RES / name, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, default=float)


TRADES = None
# bar-column prefix -> trade-label column, for the main and the robustness groupings
LABEL_COL = {"dpgmm_hard": "lab", "dpgmm_refit": "lab_refit", "quantile_q80": "lab_q80", "quantile_q90": "lab_q90"}


def first_large_corrective(mkt, times, s, h, grouping="dpgmm_hard"):
    """Direction of the first large-trade print after each bar (within h minutes):
    1 if corrective, 0 if not, NaN if no large trade occurred."""
    t = TRADES[(TRADES["market"] == mkt) & (TRADES[LABEL_COL[grouping]] == "L")]
    tt = pd.DatetimeIndex(t["time"]).as_unit("ns").asi8  # ns since epoch (UTC)
    sg = t["sign"].to_numpy()
    minute = 60 * 10**9
    start = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).as_unit("ns").asi8 + minute
    j = np.searchsorted(tt, start, side="left")
    out = np.full(len(start), np.nan)
    ok = j < len(tt)
    jj = np.minimum(j, len(tt) - 1)
    ok &= tt[jj] < start + h * minute
    out[ok] = (-s[ok] * sg[jj[ok]] > 0).astype(float)
    return out


def window_stats(b, idx, h):
    nl = np.r_[0.0, np.cumsum(b["N_L"].to_numpy())]
    vl = np.r_[0.0, np.cumsum(b["V_L"].to_numpy())]
    vv = np.r_[0.0, np.cumsum(b["volume"].to_numpy())]
    n_l = nl[idx + h + 1] - nl[idx + 1]
    vol = vv[idx + h + 1] - vv[idx + 1]
    share = np.where(vol > 0, (vl[idx + h + 1] - vl[idx + 1]) / np.where(vol > 0, vol, 1), np.nan)
    return n_l > 0, share


def prep_market(b, ma, grouping="dpgmm_hard"):
    g = grouping
    b = b.sort_values("time").reset_index(drop=True).rename(columns={
        f"Q_{g}_L": "Q_L", f"Q_{g}_S": "Q_S", f"Q_{g}_U": "Q_U", f"N_{g}_L": "N_L", f"V_{g}_L": "V_L"})
    if "Q_U" not in b:  # quantile groupings have no unclassified band
        b["Q_U"] = 0.0
    # z-score definition: standardised percentage deviation from the MA
    dv = E.deviation(b["price"], ma_window=ma, z_window=60, kind="pct")
    b["dev"], b["z"], b["dev_pct"] = dv["dev"].to_numpy(), dv["z"].to_numpy(), dv["dev"].to_numpy()
    return b


def mean_ci(y, days, seed=0):
    ok = np.isfinite(y)
    pt, lo, hi, _ = cluster_bootstrap({"y": y[ok]}, days[ok], lambda v: np.mean(v["y"]),
                                      n_boot=N_BOOT, seed=seed)
    return {"mean": pt, "ci": [lo, hi], "median": float(np.median(y[ok])), "n": int(ok.sum())}


def diff_ci(y_ev, d_ev, y_c, d_c, seed=0):
    y = np.r_[y_ev, y_c]
    ev = np.r_[np.ones(len(y_ev), bool), np.zeros(len(y_c), bool)]
    days = np.r_[d_ev, d_c]
    ok = np.isfinite(y)

    def stat(v):
        e = v["ev"]
        if e.all() or (~e).all():
            return np.nan
        return v["y"][e].mean() - v["y"][~e].mean()

    pt, lo, hi, draws = cluster_bootstrap({"y": y[ok], "ev": ev[ok]}, days[ok], stat,
                                          n_boot=N_BOOT, seed=seed)
    # two-sided bootstrap p-value for difference = 0 (share of draws on the far side)
    d = draws[np.isfinite(draws)]
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan
    return {"diff": pt, "ci": [lo, hi], "p_boot": max(p, 1.0 / N_BOOT)}


def run_config(bars, ma, rule, thr, h, seed=0, keep=False, grouping="dpgmm_hard", placebo=True):
    rows, store = {}, []
    for mkt, b0 in bars.groupby("market"):
        b = prep_market(b0, ma, grouping)
        idx = E.detect(b, rule=rule, thr=thr, horizon=h)
        ev = E.outcomes(b, idx, h)
        rng = np.random.default_rng(seed)
        cidx = E.controls(b, h, rng)
        ct = E.outcomes(b, cidx, h)
        ev_days = pd.to_datetime(ev["time"]).dt.strftime("%Y-%m-%d").to_numpy()
        ct_days = pd.to_datetime(ct["time"]).dt.strftime("%Y-%m-%d").to_numpy()
        r = {"n_events": int(len(ev)), "n_controls": int(len(ct)),
             "n_event_days": int(len(np.unique(ev_days)))}
        r["reversal_cents"] = mean_ci(ev["reversal_cents"].to_numpy(), ev_days, seed)
        r["reversal_cents_controls"] = mean_ci(ct["reversal_cents"].to_numpy(), ct_days, seed)
        r["reversal_event_minus_control"] = diff_ci(ev["reversal_cents"].to_numpy(), ev_days,
                                                    ct["reversal_cents"].to_numpy(), ct_days, seed)
        tidx = E.tick_controls(b, h, np.random.default_rng(seed + 7))
        tk = E.outcomes(b, tidx, h)
        tk_days = pd.to_datetime(tk["time"]).dt.strftime("%Y-%m-%d").to_numpy()
        r["n_tick_controls"] = int(len(tk))
        r["share_events_one_tick_move"] = float(np.mean(np.round(np.abs(np.r_[0.0, np.diff(b["price"].to_numpy() * 100)][idx])) == 1))
        r["reversal_cents_tick_controls"] = mean_ci(tk["reversal_cents"].to_numpy(), tk_days, seed)
        r["reversal_event_minus_tick_control"] = diff_ci(ev["reversal_cents"].to_numpy(), ev_days,
                                                         tk["reversal_cents"].to_numpy(), tk_days, seed)
        # event metrics: large-trade activity, volume share, first large trade
        for name, ix, frame in (("events", idx, ev), ("controls", cidx, ct)):
            act, share = window_stats(b, ix, h)
            fc = first_large_corrective(mkt, frame["time"], frame["s"].to_numpy(), h, grouping)
            r[f"large_active_share_{name}"] = float(act.mean())
            r[f"large_volume_share_{name}"] = float(np.nanmean(share))
            r[f"first_large_corrective_share_{name}"] = float(np.nanmean(fc))
            r[f"first_large_n_{name}"] = int(np.isfinite(fc).sum())
        r["gap75_success_rate"] = float((ev["gap_closed"] >= 0.75).mean())
        r["gap75_success_rate_controls"] = float((ct["gap_closed"] >= 0.75).mean())
        for g in ("L", "S", "all"):
            yv, yc = ev[f"corrective_Q_{g}"].to_numpy(), ct[f"corrective_Q_{g}"].to_numpy()
            r[f"corrective_Q_{g}"] = mean_ci(yv, ev_days, seed)
            r[f"corrective_Q_{g}"]["share_positive"] = float((yv > 0).mean())
            r[f"corrective_Q_{g}_controls"] = mean_ci(yc, ct_days, seed)
            r[f"corrective_Q_{g}_event_minus_control"] = diff_ci(yv, ev_days, yc, ct_days, seed)
            r[f"pushing_Q_{g}"] = mean_ci(ev[f"pushing_Q_{g}"].to_numpy(), ev_days, seed)
        # episodes built by small-trade flow only
        sd = (ev["pushing_Q_S"] > 0) & (ev["pushing_Q_L"] <= 0)
        r["n_small_driven"] = int(sd.sum())
        if sd.sum() >= 20:
            r["small_driven_corrective_Q_L"] = mean_ci(ev.loc[sd, "corrective_Q_L"].to_numpy(), ev_days[sd.to_numpy()], seed)
            r["small_driven_corrective_Q_L_minus_control"] = diff_ci(
                ev.loc[sd, "corrective_Q_L"].to_numpy(), ev_days[sd.to_numpy()],
                ct["corrective_Q_L"].to_numpy(), ct_days, seed)
        # association between reversal and corrective flow (non-overlapping events: HC1)
        if len(ev) >= 30:
            X = sm.add_constant(ev[["corrective_Q_L", "corrective_Q_S"]] / 1000.0)
            res = sm.OLS(ev["reversal_cents"], X).fit(cov_type="HC1")
            r["reversal_on_corrective_flow"] = {
                k: {"coef_per_1k": float(res.params[k]), "ci": [float(x) for x in res.conf_int().loc[k]],
                    "p": float(res.pvalues[k])} for k in ("corrective_Q_L", "corrective_Q_S")}
            r["reversal_on_corrective_flow"]["r2"] = float(res.rsquared)
            rho, p = spearmanr(ev["abs_dev"], ev["corrective_Q_L"])
            r["spearman_absdev_corrective_L"] = {"rho": float(rho), "p": float(p)}
        # random-walk placebo: same increments, shuffled order
        pl_gap, pl_rev, pl_n = [], [], []
        for k in range(N_PLACEBO if placebo else 0):
            bp = E.shuffled_path(b, np.random.default_rng(1000 + k))
            dv = E.deviation(bp["price"], ma_window=ma, z_window=60, kind="pct")
            bp["dev"], bp["z"], bp["dev_pct"] = dv["dev"].to_numpy(), dv["z"].to_numpy(), dv["dev"].to_numpy()
            pi = E.detect(bp, rule=rule, thr=thr, horizon=h)
            po = E.outcomes(bp, pi, h)
            pl_gap.append(float((po["gap_closed"] >= 0.75).mean()))
            pl_rev.append(float(po["reversal_cents"].mean()))
            pl_n.append(len(po))
        r["placebo_random_walk"] = {} if not placebo else {"gap75_success_rate": float(np.mean(pl_gap)),
                                    "gap75_success_rate_range": [float(min(pl_gap)), float(max(pl_gap))],
                                    "mean_reversal_cents": float(np.mean(pl_rev)),
                                    "mean_n_events": float(np.mean(pl_n))}
        rows[mkt] = r
        if keep:
            store.append(ev.assign(market=mkt, kind="event"))
            store.append(ct.assign(market=mkt, kind="control"))
        print(grouping, ma, rule, thr, h, mkt, r["n_events"], r["reversal_cents"]["mean"],
              r["reversal_event_minus_control"], r["gap75_success_rate"], flush=True)
    return rows, store


def main():
    global TRADES
    bars = pd.read_parquet(WORK / "bars_1min.parquet")
    TRADES = pd.read_parquet(WORK / "trades.parquet", columns=["market", "time", "sign", *LABEL_COL.values()]
                             ).sort_values(["market", "time"])
    configs = [
        dict(ma=5, rule="z", thr=2.0, h=30),   # main
        dict(ma=5, rule="z", thr=2.0, h=60),
        dict(ma=5, rule="z", thr=3.0, h=30),
        dict(ma=15, rule="z", thr=2.0, h=30),
        dict(ma=5, rule="pct", thr=0.015, h=30),  # simple percentage-deviation definition
        dict(ma=5, rule="pct", thr=0.015, h=60),
    ]
    out = []
    for i, c in enumerate(configs):
        rows, store = run_config(bars, c["ma"], c["rule"], c["thr"], c["h"], keep=(i == 0))
        out.append({"config": c, "main": i == 0, "by_market": rows})
        if i == 0:
            pd.concat(store).to_parquet(WORK / "events_main.parquet", index=False)
    # BH across every p-value reported in the event family
    refs = []
    for o in out:
        for mkt, r in o["by_market"].items():
            for key, val in r.items():
                if isinstance(val, dict) and "p_boot" in val:
                    refs.append((val, "p_boot"))
                if key == "reversal_on_corrective_flow":
                    for k2 in ("corrective_Q_L", "corrective_Q_S"):
                        refs.append((val[k2], "p"))
                if key == "spearman_absdev_corrective_L":
                    refs.append((val, "p"))
    adj = bh(np.array([v[k] for v, k in refs]))
    for (v, k), a in zip(refs, adj):
        v[k + "_bh"] = float(a)
    dump({"n_tests_in_family": len(refs), "configs": out}, "events.json")
    print("stage 3 done")


if __name__ == "__main__":
    main()
