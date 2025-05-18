"""Stage 0: recompute the primary segmentation from the raw trades.

Output: results/reproduction.json

The recorded label counts come from scikit-learn 1.6.1; scripts/repro_env.py
re-runs that fit in a clean environment. This script records what the current
environment gives for both row orders, alongside the recorded values.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmstudy import data as D  # noqa: E402
from pmstudy import reference as R  # noqa: E402
from pmstudy import segmentation as S  # noqa: E402

RES = ROOT / "results"


def summarize(tr, lab, m):
    sizes = tr["count"].to_numpy()
    return {
        "label_counts": {k: int(v) for k, v in pd.Series(lab).value_counts().items()},
        "implied_cutoffs": S.implied_cutoffs(sizes, lab),
        "size_summary": {k: {"mean": float(sizes[lab == k].mean()), "median": float(np.median(sizes[lab == k]))}
                         for k in ("L", "S")},
        "diagnostics": S.diagnostics(m),
    }


def main():
    tr = D.prepare(D.load_raw(ROOT / "raw"))
    rep = {"sklearn_version": sklearn.__version__, "n_all_trades": int(len(tr))}
    labs = {}
    for order in ("api", "chronological"):
        p, lab, m = R.primary_labels(tr, order)
        labs[order] = lab
        rep[f"fit_{order}_order"] = summarize(tr, lab, m)
        print(order, rep[f"fit_{order}_order"]["label_counts"], flush=True)
    rep["agreement_api_vs_chronological"] = float((labs["api"] == labs["chronological"]).mean())
    rep["sklearn_1_6_1_api_order"] = {  # recorded under scikit-learn 1.6.1; see scripts/repro_env.py
        "label_counts": {"L": 84761, "S": 371975, "U": 44719}, "max_S": 372, "min_L": 705,
        "converged": False, "n_iter": 500}
    rep["sklearn_1_6_1_chronological_order"] = {
        "label_counts": {"L": 176322, "S": 222713, "U": 102420}, "max_S": 121, "min_L": 249,
        "converged": False, "n_iter": 500}
    # The 372 / 705 cut-offs reproduce the recorded label counts exactly
    sizes = tr["count"].to_numpy()
    lab_exact = np.where(sizes >= 705, "L", np.where(sizes <= 372, "S", "U"))
    rep["labels_from_cutoffs"] = {k: int(v) for k, v in pd.Series(lab_exact).value_counts().items()}
    rep["recorded_values"] = {
        "n_large": 84761, "n_small": 371975, "large_mean": 5543.4, "large_median": 1697,
        "small_mean": 116.6, "small_median": 89, "max_small": 372, "min_large": 705,
    }
    with open(RES / "reproduction.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rep, fh, indent=2, default=float)
    print(rep["labels_from_cutoffs"])


if __name__ == "__main__":
    main()