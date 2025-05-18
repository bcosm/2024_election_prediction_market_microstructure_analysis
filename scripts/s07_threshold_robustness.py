"""Stage 7: are the large-/small-trade findings robust to the size threshold?

The primary DP-GMM labels (unconverged, row-order dependent) are the main
grouping. This stage re-estimates the
group-specific results under three alternative classifications:

* dpgmm_refit   - the same DP-GMM refitted on the pre-call analysis sample only
* quantile_q80  - large = top 20% of trade sizes (no unclassified band)
* quantile_q90  - large = top 10% of trade sizes

Output: results/threshold_robustness.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmstudy import data as D  # noqa: E402
from pmstudy import granger as G  # noqa: E402
from pmstudy import impact as I  # noqa: E402
from pmstudy.stats import bh, holm  # noqa: E402

RES, WORK = ROOT / "results", ROOT / "work"
GROUPINGS = ["dpgmm_hard", "dpgmm_refit", "quantile_q80", "quantile_q90"]
LABEL_COL = {"dpgmm_hard": "lab", "dpgmm_refit": "lab_refit", "quantile_q80": "lab_q80", "quantile_q90": "lab_q90"}
GRANGER_LAG = 5

spec = importlib.util.spec_from_file_location("s03", ROOT / "scripts" / "s03_events.py")
s03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s03)


def main():
    tr = pd.read_parquet(WORK / "trades.parquet")
    bars = pd.read_parquet(WORK / "bars_1min.parquet")
    fr = json.load(open(RES / "flow_regressions.json", encoding="utf-8"))
    sens = pd.DataFrame(fr["sensitivity"])
    pre = D.in_window(tr)
    resp = I.trade_response(pre)
    s03.TRADES = tr[["market", "time", "sign", *LABEL_COL.values()]].sort_values(["market", "time"])
    out = {"groupings": {}, "granger_lag": GRANGER_LAG}
    for g in GROUPINGS:
        lab = pre[LABEL_COL[g]]
        res = {"n_large": int((lab == "L").sum()), "n_small": int((lab == "S").sum()),
               "min_large_size": float(pre.loc[lab == "L", "count"].min()),
               "max_small_size": float(pre.loc[lab == "S", "count"].max()),
               "large_volume_share": float(pre.loc[lab == "L", "count"].sum() / pre["count"].sum()),
               "by_market": {}}
        pers = pd.DataFrame(I.persistence(resp, LABEL_COL[g]))
        ev_rows, _ = s03.run_config(bars, 5, "z", 2.0, 30, grouping=g, placebo=False)
        for mkt, b in bars.groupby("market"):
            r = {}
            row = sens[(sens["market"] == mkt) & (sens["freq"] == "1min") & (sens["grouping"] == g)
                       & (sens["sample"] == "pre_call") & (sens["dep"] == "dp") & (~sens["active_only"])].iloc[0]
            r["beta_L_per_million"] = 1000 * row["beta_L"]
            r["beta_L_ci"] = [1000 * x for x in row["beta_L_ci"]]
            r["beta_L_p"] = row["p_L"]
            r["beta_S_per_million"] = 1000 * row["beta_S"]
            r["beta_S_p"] = row["p_S"]
            bb = b.rename(columns={f"Q_{g}_L": "Q_L", f"Q_{g}_S": "Q_S"})
            for k in ("L", "S"):
                c = I.impact_curve(bb, f"Q_{k}", n_boot=200)
                r[f"delta_{k}"], r[f"delta_{k}_ci"] = c["slope"], c["slope_ci"]
            d = pers[(pers["market"] == mkt) & (pers["group"] == "L-S") & (pers["k"] == 100)].iloc[0]
            r["persistence_diff_k100_ci"] = d["ratio_diff_ci"]
            e = ev_rows[mkt]
            r["first_large_corrective_events"] = e["first_large_corrective_share_events"]
            r["first_large_corrective_controls"] = e["first_large_corrective_share_controls"]
            r["corrective_L_minus_control"] = e["corrective_Q_L_event_minus_control"]
            r["corrective_S_minus_control"] = e["corrective_Q_S_event_minus_control"]
            r["small_driven_corrective_L_minus_control"] = e.get("small_driven_corrective_Q_L_minus_control", {})
            df = pd.DataFrame({"dp": b.sort_values("time")["dp"].to_numpy(),
                               "QL": (b.sort_values("time")[f"Q_{g}_L"] / 1000).to_numpy(),
                               "QS": (b.sort_values("time")[f"Q_{g}_S"] / 1000).to_numpy()}).dropna()
            r["granger"] = {f"{t}<-{c}": G.granger_wald(df[[t, c]], t, c, GRANGER_LAG)
                            for t, c in (("dp", "QL"), ("dp", "QS"), ("QS", "dp"))}
            res["by_market"][mkt] = r
            print(g, mkt, round(r["beta_L_per_million"], 2), round(r["delta_L"], 2), round(r["delta_S"], 2),
                  {k: round(v["p"], 4) for k, v in r["granger"].items()}, flush=True)
        out["groupings"][g] = res
    # multiplicity: Holm over the Granger family, BH over the event family
    gr = [v for g in out["groupings"].values() for r in g["by_market"].values() for v in r["granger"].values()]
    for v, h in zip(gr, holm(np.array([v["p"] for v in gr]))):
        v["p_holm"] = float(h)
    ev = [r[k] for g in out["groupings"].values() for r in g["by_market"].values()
          for k in ("corrective_L_minus_control", "corrective_S_minus_control", "small_driven_corrective_L_minus_control")
          if "p_boot" in r[k]]
    for v, a in zip(ev, bh(np.array([v["p_boot"] for v in ev]))):
        v["p_boot_bh"] = float(a)
    # The DP-GMM column is the primary classification, so report the same
    # full-analysis adjusted p-values the paper quotes (Holm over the whole
    # Granger family, BH over the whole event family) instead of the within-table
    # adjustment above; the three alternative-classification columns keep the
    # within-table values. Every comparison that appears in both the table and
    # the text then shows one number.
    ev0 = json.load(open(RES / "events.json", encoding="utf-8"))["configs"][0]["by_market"]
    gl5 = {(t["market"], t["target"], t["cause"]): t["p_holm"]
           for t in json.load(open(RES / "granger.json", encoding="utf-8"))["tests"]
           if t["system"] == "bivariate" and t["lags"] == GRANGER_LAG}
    for mkt, r in out["groupings"]["dpgmm_hard"]["by_market"].items():
        r["corrective_L_minus_control"]["p_boot_bh"] = ev0[mkt]["corrective_Q_L_event_minus_control"]["p_boot_bh"]
        r["corrective_S_minus_control"]["p_boot_bh"] = ev0[mkt]["corrective_Q_S_event_minus_control"]["p_boot_bh"]
        if r.get("small_driven_corrective_L_minus_control"):
            r["small_driven_corrective_L_minus_control"]["p_boot_bh"] = \
                ev0[mkt]["small_driven_corrective_Q_L_minus_control"]["p_boot_bh"]
        for t, c in (("dp", "QL"), ("dp", "QS"), ("QS", "dp")):
            r["granger"][f"{t}<-{c}"]["p_holm"] = gl5[(mkt, t, c)]
    with open(RES / "threshold_robustness.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("stage 7 done")


if __name__ == "__main__":
    main()
