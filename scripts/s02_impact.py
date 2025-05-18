"""Stage 2: bars, flow regressions, impact curves and persistence.

Outputs
  work/bars_1min.parquet
  results/flow_regressions.json, results/impact_curves.json, results/persistence.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmstudy import data as D  # noqa: E402
from pmstudy import impact as I  # noqa: E402
from pmstudy.stats import bh  # noqa: E402

RES, WORK = ROOT / "results", ROOT / "work"


def dump(obj, name):
    with open(RES / name, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, default=float)


GROUPINGS = {
    # prefix -> (weight column builder)
    "dpgmm_hard": lambda t: {"L": (t["lab"] == "L"), "S": (t["lab"] == "S"), "U": (t["lab"] == "U")},
    "dpgmm_posterior": lambda t: {"L": t["p_L"], "S": 1 - t["p_L"]},
    "dpgmm_refit": lambda t: {"L": (t["lab_refit"] == "L"), "S": (t["lab_refit"] == "S"), "U": (t["lab_refit"] == "U")},
    "quantile_q80": lambda t: {"L": (t["lab_q80"] == "L"), "S": (t["lab_q80"] == "S")},
    "quantile_q90": lambda t: {"L": (t["lab_q90"] == "L"), "S": (t["lab_q90"] == "S")},
}


def build_bars(tr, freq="1min", end=D.RACE_CALL):
    cols = {}
    t = tr.copy()
    for name, f in GROUPINGS.items():
        for g, w in f(t).items():
            c = f"w_{name}_{g}"
            t[c] = w.astype(float)
            cols[f"{name}_{g}"] = c
    bars = D.make_bars(t, freq=freq, end=end, group_cols=cols)
    return I.add_returns(bars)


def use(b, grouping):
    """Rename one grouping's flow columns to Q_L/Q_S(/Q_U)."""
    m = {f"Q_{grouping}_{g}": f"Q_{g}" for g in ("L", "S", "U")}
    m.update({f"V_{grouping}_{g}": f"V_{g}" for g in ("L", "S", "U")})
    return b.rename(columns=m)


def main():
    tr = pd.read_parquet(WORK / "trades.parquet")
    bars = build_bars(tr)
    bars.to_parquet(WORK / "bars_1min.parquet", index=False)

    out = {"main": {}, "sensitivity": [], "predictive": {}}
    # ---- main specification: 1-min, pre-call, GMM hard labels, dp in cents
    for mkt, b in bars.groupby("market"):
        bb = use(b, "dpgmm_hard")
        out["main"][mkt] = {
            "contemporaneous": I.flow_regression(bb, ["Q_L", "Q_S", "Q_U"]),
            "total_flow_only": I.flow_regression(bb, ["Q"]),
        }
        # order-imbalance form: each group's net flow as a share of the bar's volume
        vol = bb["volume"].where(bb["volume"] > 0)
        for g in ("L", "S", "U"):
            bb[f"I_{g}"] = (bb[f"Q_{g}"] / vol).fillna(0.0)
        bb["I"] = (bb["Q"] / vol).fillna(0.0)
        out["main"][mkt]["imbalance"] = I.flow_regression(bb, ["I_L", "I_S", "I_U"], per=1.0)
        out["main"][mkt]["imbalance_total_only"] = I.flow_regression(bb, ["I"], per=1.0)
        out["main"][mkt]["sign_total_only"] = I.flow_regression(bb.assign(sgn=np.sign(bb["Q"])), ["sgn"], per=1.0)
        out["predictive"][mkt] = I.flow_regression(bb, ["Q_L", "Q_S", "Q_U"], predictive=True)
        out["predictive_imbalance"] = out.get("predictive_imbalance", {})
        out["predictive_imbalance"][mkt] = I.flow_regression(bb, ["I_L", "I_S", "I_U"], predictive=True, per=1.0)
        print(mkt, out["main"][mkt]["contemporaneous"]["r2"],
              [(c["term"], round(c["coef"], 4), round(c["p"], 4)) for c in out["main"][mkt]["contemporaneous"]["coefs"]])

    # ---- sensitivity grid
    samples = {
        "pre_call": lambda b: b,
        "pre_election_night": lambda b: b[b["time"] < D.ELECTION_NIGHT],
        "oct4_oct20": lambda b: b[b["time"] < pd.Timestamp("2024-10-21", tz="UTC")],
        "oct21_nov5_23utc": lambda b: b[(b["time"] >= pd.Timestamp("2024-10-21", tz="UTC"))
                                        & (b["time"] < D.ELECTION_NIGHT)],
        "election_night": lambda b: b[b["time"] >= D.ELECTION_NIGHT],
    }
    for freq in ("1min", "5min", "15min"):
        bf = bars if freq == "1min" else I.add_returns(I.resample_bars(bars.drop(columns=["dp", "dlogit", "dp_next"]), freq))
        for mkt, b in bf.groupby("market"):
            for grouping in ("dpgmm_hard", "dpgmm_posterior", "dpgmm_refit", "quantile_q80", "quantile_q90"):
                flows = ["Q_L", "Q_S"] + (["Q_U"] if grouping in ("dpgmm_hard", "dpgmm_refit") else [])
                for sname, sf in samples.items():
                    if freq != "1min" and sname not in ("pre_call", "pre_election_night"):
                        continue
                    for dep in ("dp", "dlogit"):
                        if dep == "dlogit" and (freq != "1min" or grouping != "dpgmm_hard"):
                            continue
                        for active in (False, True):
                            if active and (freq != "1min" or grouping != "dpgmm_hard" or dep != "dp"):
                                continue
                            r = I.flow_regression(use(sf(b), grouping), flows, dep=dep, active_only=active)
                            c = {x["term"]: x for x in r["coefs"]}
                            out["sensitivity"].append({
                                "market": mkt, "freq": freq, "grouping": grouping, "sample": sname,
                                "dep": dep, "active_only": active, "n": r["n"], "r2": r["r2"],
                                "beta_L": c["Q_L_k"]["coef"], "beta_L_ci": [c["Q_L_k"]["ci_low"], c["Q_L_k"]["ci_high"]],
                                "beta_S": c["Q_S_k"]["coef"], "beta_S_ci": [c["Q_S_k"]["ci_low"], c["Q_S_k"]["ci_high"]],
                                "p_L": c["Q_L_k"]["p"], "p_S": c["Q_S_k"]["p"],
                                "diff_L_minus_S": r["diff_first_two"],
                            })
    dump(out, "flow_regressions.json")

    # ---- impact curves (1-min, pre-call)
    curves = {}
    for mkt, b in bars.groupby("market"):
        bb = use(b, "dpgmm_hard")
        curves[mkt] = {
            "total": I.impact_curve(bb, "Q"),
            "L": I.impact_curve(bb, "Q_L"),
            "S": I.impact_curve(bb, "Q_S"),
            "binning_sensitivity": {
                f"{k}_{nb}bins{'_trim1pct' if tr_ else ''}": I.impact_curve(bb, f, n_bins=nb, n_boot=0, trim=tr_)["slope"]
                for k, f in (("total", "Q"), ("L", "Q_L"), ("S", "Q_S"))
                for nb in (10, 15, 25) for tr_ in (None, 0.01)},
            "binned_median_slope_L": I.binned_median_powerlaw(bb, "V_L"),
            "binned_median_slope_S": I.binned_median_powerlaw(bb, "V_S"),
        }
        print(mkt, {k: (v["slope"], v["slope_ci"]) for k, v in curves[mkt].items() if isinstance(v, dict) and "slope" in v})
    dump(curves, "impact_curves.json")

    # ---- persistence (trade level, pre-call)
    pre = D.in_window(tr)
    resp = I.trade_response(pre)
    pers = {"dpgmm_hard": I.persistence(resp, "lab"),
            "quantile_q80": I.persistence(resp, "lab_q80")}
    # median of per-trade ratios (|first move| >= 2c) on YES prices
    ratio_stat = []
    from scipy.stats import mannwhitneyu
    for mkt, g in resp.groupby("market"):
        g = g.dropna(subset=["R1", "R20", "R50", "R100"])
        g = g[g["R1"].abs() >= 2 - 1e-9]
        for k in (20, 50, 100):
            ratio = (g[f"R{k}"].abs() / g["R1"].abs()).clip(upper=5)
            a, c = ratio[g["lab"] == "L"], ratio[g["lab"] == "S"]
            ratio_stat.append({"market": mkt, "k": k, "n_L": int(len(a)), "n_S": int(len(c)),
                              "median_L": float(a.median()), "median_S": float(c.median()),
                              "mwu_p_naive": float(mannwhitneyu(a, c).pvalue)})
    pers["per_trade_persistence"] = ratio_stat
    dump(pers, "persistence.json")
    print("stage 2 done")


if __name__ == "__main__":
    main()
