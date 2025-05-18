"""Reproduce the DP-GMM segmentation counts in a clean scikit-learn 1.6.1 environment.

Run in a clean environment:
    uv venv work/venv_orig -p 3.12.10
    uv pip install -p work/venv_orig numpy==2.2.6 scikit-learn==1.6.1 scipy==1.15.3
    work/venv_orig/Scripts/python scripts/repro_env.py api
    work/venv_orig/Scripts/python scripts/repro_env.py chrono

"api" feeds trades in API order (per market, DJT then KH, newest first).
Expected output:
    api:    L 84761  S 371975  U 44719  max S 372  min L 705  (matches the paper)
    chrono: L 176322 S 222713  U 102420 max S 121  min L 249
The fit does not converge in 500 iterations in either case.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.mixture import BayesianGaussianMixture

RAW = Path(__file__).resolve().parents[1] / "raw"
counts = []
for m in ("PRES-2024-DJT", "PRES-2024-KH"):
    with gzip.open(RAW / f"{m}.jsonl.gz", "rt") as fh:
        lines = fh.readlines()  # newest first, as fetched
    order = lines if sys.argv[1] == "api" else list(reversed(lines))
    counts += [float(json.loads(line)["count"]) for line in order]
x = np.log(np.array(counts)).reshape(-1, 1)
m = BayesianGaussianMixture(n_components=10, weight_concentration_prior_type="dirichlet_process",
                            weight_concentration_prior=0.1, max_iter=500, random_state=42).fit(x)
p = m.predict_proba(x)
tail = np.argsort(m.means_.ravel())[-3:]
pl = p[:, tail].sum(1)
s = np.exp(x.ravel())
L, S = pl > 0.8, pl < 0.2
print(sklearn.__version__, sys.argv[1], "converged", m.converged_, m.n_iter_, "L", L.sum(), "S", S.sum(),
      "U", (~L & ~S).sum(), "maxS", round(s[S].max()), "minL", round(s[L].min()))