"""Stage 6: turn results/*.json into LaTeX macros (paper/numbers.tex) and a flat
key/value file (results/key_numbers.json).

Every number quoted in the paper comes from these macros, so a re-run of the
pipeline updates the paper consistently. Macro names contain letters only
(LaTeX requirement).
"""
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PAPER = ROOT / "results", ROOT / "paper"
sys.path.insert(0, str(ROOT))
MK = {"PRES-2024-DJT": "DJT", "PRES-2024-KH": "KH"}
ALPHA = 0.05


def J(name):
    return json.load(open(RES / name, encoding="utf-8"))


def i(x):
    return f"{int(round(x)):,}"


def f(x, d=2):
    return f"{x:.{d}f}"


def p(x):
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def ci(a, d=2, scale=1.0):
    return f"[{a[0] * scale:.{d}f}, {a[1] * scale:.{d}f}]"


def rng(vals, d=0, pct=True):
    v = np.array(vals) * (100 if pct else 1)
    return f"{v.min():.{d}f}--{v.max():.{d}f}"


def lag_list(lags):
    lags = [str(x) for x in lags]
    if not lags:
        return "none"
    return lags[0] if len(lags) == 1 else ", ".join(lags[:-1]) + " and " + lags[-1]


def write_table(G4):
    """paper/robustness_table.tex: group-specific findings under each size classification."""
    cols = ["dpgmm_hard", "dpgmm_refit", "quantile_q80", "quantile_q90"]
    mk = ["PRES-2024-DJT", "PRES-2024-KH"]

    def pv(x):
        return r"$<$0.001" if x < 0.001 else f"{x:.3f}"

    def star(x):
        return "*" if x < ALPHA else ""

    def row8(label, fn):
        return label + " & " + " & ".join(fn(G4[g]["by_market"][m]) for g in cols for m in mk) + r" \\"

    lines = [
        r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Group-specific results under the DP-GMM classification and three alternative size classifications "
        r"(analysis sample). Coefficients in cents per million contracts; "
        r"$p$-values in the DP-GMM column are the full-analysis Benjamini--Hochberg (events) or Holm "
        r"(Granger) adjusted values quoted in the text; the three alternative-classification columns are "
        r"adjusted within this table's own families; * marks $p<0.05$.}",
        r"\label{tab:robust}",
        r"\begin{tabular}{lcccccccc}", r"\hline",
        r"& \multicolumn{2}{c}{DP-GMM} & \multicolumn{2}{c}{DP-GMM refit} & \multicolumn{2}{c}{80th pct.}"
        r" & \multicolumn{2}{c}{90th pct.} \\",
        "Large trades from (contracts) & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{G4[g]['min_large_size']:,.0f}}}" for g in cols) + r" \\",
        r"& DJT & KH & DJT & KH & DJT & KH & DJT & KH \\",
        r"\hline",
        row8("Large-trade flow coefficient", lambda r: f"{r['beta_L_per_million']:.2f}{star(r['beta_L_p'])}"),
        row8("Small-trade flow coefficient", lambda r: f"{r['beta_S_per_million']:.1f}{star(r['beta_S_p'])}"),
        row8(r"Power-law exponent $\delta_L$", lambda r: f"{r['delta_L']:.2f}"),
        row8(r"Power-law exponent $\delta_S$", lambda r: f"{r['delta_S']:.2f}"),
        row8(r"L$-$S persistence CI ($K{=}100$) covers 0", lambda r: "yes" if r["persistence_diff_k100_ci"][0] <= 0 <= r["persistence_diff_k100_ci"][1] else "no"),
        row8(r"First large trade corrective, events (\%)", lambda r: f"{100 * r['first_large_corrective_events']:.0f}"),
        row8(r"First large trade corrective, controls (\%)", lambda r: f"{100 * r['first_large_corrective_controls']:.0f}"),
        row8(r"Corrective small flow vs.\ controls, $p$", lambda r: pv(r["corrective_S_minus_control"]["p_boot_bh"])),
        row8(r"Corrective large flow vs.\ controls, $p$", lambda r: pv(r["corrective_L_minus_control"]["p_boot_bh"])),
        row8(r"\quad after small-trade-driven events, $p$", lambda r: pv(r["small_driven_corrective_L_minus_control"]["p_boot_bh"])),
        row8(r"Granger large flow $\to \Delta P$ (lag 5), $p$", lambda r: pv(r["granger"]["dp<-QL"]["p_holm"])),
        row8(r"Granger small flow $\to \Delta P$ (lag 5), $p$", lambda r: pv(r["granger"]["dp<-QS"]["p_holm"])),
        row8(r"Granger $\Delta P \to$ small flow (lag 5), $p$", lambda r: pv(r["granger"]["QS<-dp"]["p_holm"])),
        r"\hline", r"\end{tabular}", r"\end{table}",
    ]
    (PAPER / "robustness_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    N = {}
    dq, rep, seg = J("data_quality.json"), J("reproduction.json"), J("segmentation.json")
    fr, ic, pers, ev, gr = (J("flow_regressions.json"), J("impact_curves.json"), J("persistence.json"),
                            J("events.json"), J("granger.json"))

    # ---- data
    N["nTrades"] = i(dq["n_trades"])
    N["nPre"] = i(dq["n_pre_call"])
    N["nPost"] = i(dq["n_post_call"])
    for m, k in MK.items():
        N[f"nPre{k}"] = i(dq["n_pre_call_by_market"][m])
        N[f"tickTest{k}"] = f(100 * dq["tick_test"][m]["share_sign_matches_nonzero_tick"], 1)
    N["fillSplitPct"] = f(100 * dq["fills_vs_orders"]["share_fills_sharing_timestamp_and_side"], 0)

    # ---- segmentation (recorded cutoffs)
    orr = rep["recorded_values"]
    N["maxSmallSize"], N["minLargeSize"] = i(orr["max_small"]), i(orr["min_large"])
    mn = seg["main"]
    N["segL"], N["segS"], N["segU"] = (i(mn["label_counts"][g]) for g in ("L", "S", "U"))
    N["segVolL"], N["segVolS"] = f(100 * mn["volume_share"]["L"], 1), f(100 * mn["volume_share"]["S"], 1)
    ch = rep["fit_chronological_order"]
    N["chronoL"] = i(ch["label_counts"]["L"])
    N["chronoMaxS"], N["chronoMinL"] = i(ch["implied_cutoffs"]["max_S"]), i(ch["implied_cutoffs"]["min_L"])
    rf = seg["refit_pre_call"]["implied_cutoffs"]
    N["refitMaxS"], N["refitMinL"] = i(rf["max_S"]), i(rf["min_L"])
    cuts = [g["cutoffs"]["min_L"] for g in seg["sensitivity"]]
    N["sensMinLlo"], N["sensMinLhi"] = i(min(cuts)), i(max(cuts))
    N["sensNfits"] = i(len(cuts))
    N["sensNconv"] = i(sum(g["converged"] for g in seg["sensitivity"]))

    # ---- contemporaneous regressions (HAC)
    for m, k in MK.items():
        r = fr["main"][m]
        c = {x["term"]: x for x in r["contemporaneous"]["coefs"]}
        N[f"regRtwo{k}"] = f(r["contemporaneous"]["r2"], 3)
        for g in ("L", "S"):
            N[f"beta{g}{k}"] = f(1000 * c[f"Q_{g}_k"]["coef"], 2)  # cents per million contracts
            N[f"beta{g}ci{k}"] = ci([c[f"Q_{g}_k"]["ci_low"], c[f"Q_{g}_k"]["ci_high"]], 2, 1000)
            N[f"beta{g}p{k}"] = p(c[f"Q_{g}_k"]["p"])
        im = {x["term"]: x for x in r["imbalance"]["coefs"]}
        N[f"imbRtwo{k}"] = f(r["imbalance"]["r2"], 3)
        for g in ("L", "S"):
            N[f"imb{g}{k}"] = f(im[f"I_{g}_k"]["coef"], 2)
    sens = pd.DataFrame(fr["sensitivity"])
    for fq, name in (("5min", "five"), ("15min", "fifteen")):
        s = sens[sens["freq"] == fq]
        N[f"sens{name}Lpos"] = f"{int(s['beta_L_ci'].apply(lambda v: v[0] > 0).sum())} of {len(s)}"
        N[f"sens{name}Sneg"] = f"{int((s['beta_S'] < 0).sum())} of {len(s)}"
        N[f"sens{name}Spos"] = f"{int(s['beta_S_ci'].apply(lambda v: v[0] > 0).sum())} of {len(s)}"

    # ---- power law (impact curves)
    for m, k in MK.items():
        for g, gg in (("L", "L"), ("S", "S"), ("total", "T")):
            N[f"delta{gg}{k}"] = f(ic[m][g]["slope"], 2)
            N[f"delta{gg}ci{k}"] = ci(ic[m][g]["slope_ci"], 2)

    # ---- persistence
    O = pd.DataFrame(pers["per_trade_persistence"])
    for m, k in MK.items():
        for kk, name in ((20, "twenty"), (50, "fifty"), (100, "hundred")):
            row = O[(O["market"] == m) & (O["k"] == kk)].iloc[0]
            N[f"persMWU{name}{k}"] = p(row["mwu_p_naive"])
        N[f"persMedL{k}"] = f(O[O["market"] == m]["median_L"].iloc[0], 2)
        N[f"persMedS{k}"] = f(O[O["market"] == m]["median_S"].iloc[0], 2)
    D = pd.DataFrame([r for r in pers["dpgmm_hard"] if r["group"] == "L-S"])
    P = pd.DataFrame([r for r in pers["dpgmm_hard"] if r["group"] in ("L", "S")])
    for m, k in MK.items():
        d = D[(D["market"] == m) & (D["k"] == 100)].iloc[0]
        N[f"persDiffci{k}"] = ci(d["ratio_diff_ci"], 2)
        for g in ("L", "S"):
            q = P[(P["market"] == m) & (P["group"] == g)].set_index("k")
            N[f"persOne{g}{k}"] = f(q.loc[1, "mean_response_cents"], 2)
            N[f"persHundred{g}{k}"] = f(q.loc[100, "mean_response_cents"], 2)
    assert all(r[0] <= 0 <= r[1] for r in D[D["k"] > 1]["ratio_diff_ci"]), "persistence text assumes CIs cover 0"

    # ---- events
    cfgs = ev["configs"]
    main = cfgs[0]
    assert main["config"] == {"ma": 5, "rule": "z", "thr": 2.0, "h": 30}, main["config"]
    allr = [(c["config"], m, r) for c in cfgs for m, r in c["by_market"].items()]
    N["evActive"] = rng([r["large_active_share_events"] for _, _, r in allr])
    N["evActiveCtl"] = rng([r["large_active_share_controls"] for _, _, r in allr])
    N["evFirst"] = rng([r["first_large_corrective_share_events"] for _, _, r in allr])
    N["evFirstCtl"] = rng([r["first_large_corrective_share_controls"] for _, _, r in allr])
    z30 = [r for c, _, r in allr if c["rule"] == "z" and c["ma"] == 5 and c["h"] == 30]
    pc30 = [r for c, _, r in allr if c["rule"] == "pct" and c["h"] == 30]
    N["evGapZ"] = rng([r["gap75_success_rate"] for r in z30])
    N["evGapPct"] = rng([r["gap75_success_rate"] for r in pc30])
    N["evGapPlaceboMain"] = rng([r["placebo_random_walk"]["gap75_success_rate"]
                                 for r in main["by_market"].values()])
    N["evOneTick"] = rng([r["share_events_one_tick_move"] for _, _, r in allr])
    for m, k in MK.items():
        r = main["by_market"][m]
        N[f"evN{k}"] = i(r["n_events"])
        N[f"evRev{k}"] = f(r["reversal_cents"]["mean"], 2)
        N[f"evRevTick{k}"] = f(r["reversal_cents_tick_controls"]["mean"], 2)
        N[f"evRevExc{k}"] = f(r["reversal_event_minus_tick_control"]["diff"], 2)
        N[f"evRevExcci{k}"] = ci(r["reversal_event_minus_tick_control"]["ci"], 2)
        N[f"evCorrS{k}"] = i(r["corrective_Q_S_event_minus_control"]["diff"])
        N[f"evCorrSp{k}"] = p(r["corrective_Q_S_event_minus_control"]["p_boot_bh"])
        N[f"evCorrL{k}"] = i(r["corrective_Q_L_event_minus_control"]["diff"])
        N[f"evCorrLp{k}"] = p(r["corrective_Q_L_event_minus_control"]["p_boot_bh"])
        N[f"evSmallN{k}"] = i(r["n_small_driven"])
        N[f"evSmallLp{k}"] = p(r["small_driven_corrective_Q_L_minus_control"]["p_boot_bh"])
        N[f"evRho{k}"] = f(r["spearman_absdev_corrective_L"]["rho"], 3)
        N[f"evRhop{k}"] = p(r["spearman_absdev_corrective_L"]["p_bh"])
    nL = sum(r["corrective_Q_L_event_minus_control"]["p_boot_bh"] < ALPHA for _, _, r in allr)
    nS = sum(r["corrective_Q_S_event_minus_control"]["p_boot_bh"] < ALPHA for _, _, r in allr)
    nSm = sum(r["small_driven_corrective_Q_L_minus_control"]["p_boot_bh"] < ALPHA for _, _, r in allr)
    nX = sum(r["reversal_event_minus_tick_control"]["ci"][0] > 0 for _, _, r in allr)
    N["evNcfg"] = str(len(allr))
    N["evCorrLsig"], N["evCorrSsig"], N["evSmallsig"], N["evRevExcPos"] = str(nL), str(nS), str(nSm), str(nX)
    N["evNtests"] = str(ev["n_tests_in_family"])

    # ---- Granger (levels, HC1 Wald, Holm over the whole family)
    T = pd.DataFrame(gr["tests"])
    N["grNtests"] = str(len(T))
    B = T[T["system"] == "bivariate"]

    def lags(m, tgt, cause, col):
        q = B[(B["market"] == m) & (B["target"] == tgt) & (B["cause"] == cause)].sort_values("lags")
        return lag_list(q[q[col] < ALPHA]["lags"].tolist())

    for m, k in MK.items():
        for tgt, cause, nm in (("dp", "QS", "SP"), ("QS", "dp", "PS"), ("dp", "QL", "LP"), ("QL", "dp", "PL"),
                               ("dev", "QL", "LD"), ("QL", "dev", "DL"), ("zdev", "QL", "LZ"),
                               ("QL", "zdev", "ZL")):
            N[f"gr{nm}raw{k}"] = lags(m, tgt, cause, "p")
            N[f"gr{nm}holm{k}"] = lags(m, tgt, cause, "p_holm")
    for pl in gr["placebo"]:
        N[f"grPlacebo{'L' if pl['cause'] == 'QL' else 'S'}{MK[pl['market']]}"] = f(pl["empirical_p"], 2)
    for o in gr["oos"]:
        if o["target"] != "dp":
            continue
        sp = "Call" if o["split"].startswith("pre_call") else "Night"
        exn = "All" if len(o["extra"]) > 1 else o["extra"][0][1]
        N[f"oos{exn}{sp}{MK[o['market']]}"] = f(100 * o["oos_r2_full_vs_ar"], 1)
        N[f"oos{exn}{sp}p{MK[o['market']]}"] = p(o["cw_full_vs_ar_p_one_sided"])
    # HAC vs HC1, demeaned-flow robustness (ADF/KPSS conflict)
    from pmstudy.stats import holm as _holm
    N["grHACsig"] = str(int((T["p_holm"] < ALPHA).sum()))
    N["grHCsig"] = str(int((_holm(T["p_hc1"].to_numpy()) < ALPHA).sum()))
    N["grHACmaxlag"] = str(int(T["hac_lags"].max()))
    TD = pd.DataFrame(gr["tests_demeaned"])
    for m, k in MK.items():
        for tgt, cause, nm in (("dp", "QL", "LP"), ("dp", "QS", "SP"), ("QS", "dp", "PS")):
            q = TD[(TD["market"] == m) & (TD["target"] == tgt) & (TD["cause"] == cause)].sort_values("lags")
            N[f"grDem{nm}{k}"] = lag_list(q[q["p_holm"] < ALPHA]["lags"].tolist())
        sd = gr["stationarity_demeaned"][m]
        N[f"kpssDemL{k}"] = f(sd["QL"]["kpss_p_bounded"], 2)
        N[f"kpssDemS{k}"] = f(sd["QS"]["kpss_p_bounded"], 2)
        st = gr["stationarity"][m]
        N[f"kpssRawL{k}"] = f(st["QL"]["kpss_p_bounded"], 2)
    # event-study design details
    for m, k in MK.items():
        r = main["by_market"][m]
        N[f"evNctl{k}"] = i(r["n_controls"])
        N[f"evNtick{k}"] = i(r["n_tick_controls"])
        N[f"evDays{k}"] = i(r["n_event_days"])

    # ---- threshold robustness (stage 7) and Table 1
    tr_ = J("threshold_robustness.json")
    G4 = tr_["groupings"]
    for g, nm in (("dpgmm_refit", "Refit"), ("quantile_q80", "Qeighty"), ("quantile_q90", "Qninety")):
        N[f"thr{nm}minL"] = i(G4[g]["min_large_size"])
        N[f"thr{nm}nL"] = i(G4[g]["n_large"])
    write_table(G4)

    PAPER.mkdir(exist_ok=True)
    with open(PAPER / "numbers.tex", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("% generated by scripts/s06_numbers.py -- do not edit by hand\n")
        for key, val in sorted(N.items()):
            assert key.isalpha(), key
            fh.write(f"\\newcommand{{\\{key}}}{{{val.replace('<', '$<$')}}}\n")
    json.dump(N, open(RES / "key_numbers.json", "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(f"stage 6 done: {len(N)} macros")


if __name__ == "__main__":
    main()
