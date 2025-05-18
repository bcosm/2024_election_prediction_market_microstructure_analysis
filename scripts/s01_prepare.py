"""Stage 1: validate raw trades, check the recorded segmentation counts, fit segmentations.

Outputs
  work/trades.parquet          prepared trades with all segmentation labels
  results/data_quality.json
  results/segmentation.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmstudy import data as D  # noqa: E402
from pmstudy import reference as R  # noqa: E402
from pmstudy import segmentation as S  # noqa: E402

RES = ROOT / "results"
WORK = ROOT / "work"
RES.mkdir(exist_ok=True)
WORK.mkdir(exist_ok=True)


def dump(obj, name):
    with open(RES / name, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, default=float)


def main():
    raw = D.load_raw(ROOT / "raw")
    dq = D.validate(raw)
    tr = D.prepare(raw)
    pre = D.in_window(tr)
    dq["n_pre_call"] = int(len(pre))
    dq["n_pre_call_by_market"] = {k: int(v) for k, v in pre["market"].value_counts().items()}
    dq["n_post_call"] = int(len(tr) - len(pre))
    dq["n_before_open"] = int((tr["time"] < D.MARKET_OPEN).sum())
    dq["volume_pre_call"] = float(pre["count"].sum())
    dq["share_volume_pre_call"] = float(pre["count"].sum() / tr["count"].sum())
    dq["n_election_night_to_call"] = int(((pre["time"] >= D.ELECTION_NIGHT)).sum())
    # prices after the race call
    post = tr[tr["time"] >= D.RACE_CALL]
    dq["post_call_yes_price_quantiles"] = {
        m: [float(x) for x in g["yes_price"].quantile([0.01, 0.5, 0.99])]
        for m, g in post.groupby("market")}
    # one-minute activity in the analysis sample
    mins = pre.assign(m=pre["time"].dt.floor("1min")).groupby("market")["m"].nunique()
    total_min = (D.RACE_CALL - D.MARKET_OPEN).total_seconds() / 60
    dq["share_minutes_with_trade"] = {k: float(v / total_min) for k, v in mins.items()}
    dq["max_trades_same_timestamp"] = int(tr.groupby(["market", "time"]).size().max())
    # tick test: does the aggressor sign agree with the direction of the price change?
    tt = {}
    for m, g in pre.groupby("market"):
        dp = np.sign(g["yes_price"].diff().to_numpy())
        s = g["sign"].to_numpy()
        nz = dp != 0
        tt[m] = {"share_sign_matches_nonzero_tick": float((dp[nz] == s[nz]).mean()),
                 "n_nonzero_ticks": int(nz.sum())}
    dq["tick_test"] = tt
    # fills vs taker orders: prints sharing market, exact timestamp and side
    grp = pre.groupby(["market", "time", "sign"])
    o = grp.agg(n=("count", "size"), vol=("count", "sum"))
    dq["fills_vs_orders"] = {
        "n_fills": int(len(pre)), "n_inferred_orders": int(len(o)),
        "share_fills_sharing_timestamp_and_side": float((grp["count"].transform("size") > 1).mean()),
        "share_orders_with_multiple_fills": float((o["n"] > 1).mean()),
        "max_fills_per_order": int(o["n"].max()),
        "fill_size_quantiles_50_80_90_99": [float(x) for x in pre["count"].quantile([.5, .8, .9, .99])],
        "order_size_quantiles_50_80_90_99": [float(x) for x in o["vol"].quantile([.5, .8, .9, .99])],
        "timestamps_with_both_sides": int((pre.groupby(["market", "time"])["sign"].nunique() > 1).sum()),
    }
    dump(dq, "data_quality.json")
    print("data quality:", json.dumps(dq, indent=1, default=float)[:1500])

    # ---- main segmentation: the primary specification fitted on every trade
    # in API row order (its counts are verified against the recorded values in s00)
    sizes = tr["count"].to_numpy()
    pre_mask = (tr["time"] >= D.MARKET_OPEN) & (tr["time"] < D.RACE_CALL)
    p_m, lab_m, m_main = R.primary_labels(tr, "api")
    tr["p_L"] = p_m
    tr["lab"] = lab_m
    # refit of the same specification on the analysis sample only (sensitivity)
    m_refit = S.fit_dpgmm(tr.loc[pre_mask, "log_size"].to_numpy(), n_components=10,
                          concentration=0.1, seed=42, max_iter=500)
    p_r, lab_r = S.label_from_grid(m_refit, sizes)
    tr["lab_refit"] = lab_r
    # quantile baseline: top 20% / top 10% of trade sizes in the analysis sample
    q80, q90 = np.quantile(tr.loc[pre_mask, "count"], [0.8, 0.9])
    tr["lab_q80"] = np.where(tr["count"] >= q80, "L", "S")
    tr["lab_q90"] = np.where(tr["count"] >= q90, "L", "S")

    seg = {"main": {
        "fit_sample": "all trades in both markets (primary specification, API row order)",
        "n_fit": int(len(tr)),
        "label_counts_all_trades": {k: int(v) for k, v in pd.Series(lab_m).value_counts().items()},
        "size_summary_all_trades": {k: {"mean": float(sizes[lab_m == k].mean()), "median": float(np.median(sizes[lab_m == k]))} for k in ("L", "S")},
        "label_counts": {k: int(v) for k, v in pd.Series(lab_m[pre_mask]).value_counts().items()},
        "volume_share": {k: float(tr.loc[pre_mask & (tr["lab"] == k), "count"].sum()
                                  / tr.loc[pre_mask, "count"].sum()) for k in ("L", "S", "U")},
        "implied_cutoffs": S.implied_cutoffs(sizes[pre_mask], lab_m[pre_mask]),
        "diagnostics": S.diagnostics(m_main),
        "posterior_uncertainty": {
            "share_p_between_0.05_0.95": float(((p_m[pre_mask] > 0.05) & (p_m[pre_mask] < 0.95)).mean()),
            "mean_binary_entropy_bits": float(np.mean(
                -(np.clip(p_m[pre_mask], 1e-12, 1) * np.log2(np.clip(p_m[pre_mask], 1e-12, 1))
                  + np.clip(1 - p_m[pre_mask], 1e-12, 1) * np.log2(np.clip(1 - p_m[pre_mask], 1e-12, 1))))),
        },
        "quantile_cutoffs": {"q80": float(q80), "q90": float(q90)},
    }, "refit_pre_call": {
        "label_counts": {k: int(v) for k, v in pd.Series(lab_r[pre_mask]).value_counts().items()},
        "implied_cutoffs": S.implied_cutoffs(sizes[pre_mask], lab_r[pre_mask]),
        "diagnostics": S.diagnostics(m_refit),
    }}

    # ---- sensitivity of the segmentation (fits on a 100k subsample for speed)
    x_pre = tr.loc[pre_mask, "log_size"].to_numpy()
    s_pre = tr.loc[pre_mask, "count"].to_numpy()
    grid = []
    base = dict(n_components=10, concentration=0.1, seed=42, n_tail=3, hi=0.8, lo=0.2)
    variants = [dict()] + [dict(seed=s) for s in (0, 1, 2, 3)] + \
        [dict(n_components=k) for k in (5, 15, 20)] + \
        [dict(concentration=c) for c in (0.01, 1.0, 10.0)] + \
        [dict(n_tail=k) for k in (1, 2, 4, 5)] + \
        [dict(hi=0.7, lo=0.3), dict(hi=0.9, lo=0.1), dict(hi=0.5, lo=0.5)]
    for v in variants:
        spec = {**base, **v}
        m = S.fit_dpgmm(x_pre, spec["n_components"], spec["concentration"], spec["seed"],
                        max_iter=500, fit_sample=100_000)
        uniq, inv = np.unique(s_pre, return_inverse=True)
        pu = S.p_large(m, np.log(uniq), spec["n_tail"])
        lab = S.hard_labels(pu[inv], spec["hi"], spec["lo"])
        agree = float((lab[lab != "U"] == lab_m[pre_mask][lab != "U"]).mean())
        grid.append({"spec": spec, "converged": bool(m.converged_), "n_iter": int(m.n_iter_),
                     "counts": {k: int((lab == k).sum()) for k in ("L", "S", "U")},
                     "cutoffs": S.implied_cutoffs(s_pre, lab),
                     "agreement_with_main_on_labelled": agree})
        print(spec, grid[-1]["counts"], grid[-1]["cutoffs"])
    seg["sensitivity"] = grid
    dump(seg, "segmentation.json")

    tr.to_parquet(WORK / "trades.parquet", index=False)
    print("stage 1 done")


if __name__ == "__main__":
    main()