"""Trade-size segmentation: the primary DP-GMM.

The mixture is fitted to log(trade size) only, so the resulting groups are
*trade-size groups*. They say nothing verifiable about who traded: one
account can split a large order into small prints or send one large print,
and Kalshi's public trade feed carries no account identifiers. The groups
are called "large-trade" (L) and "small-trade" (S); nothing in the data
establishes who placed the trades.
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import BayesianGaussianMixture

PRIMARY_SPEC = dict(n_components=10, concentration=0.1, n_tail=3, hi=0.8, lo=0.2,
                     seed=42, max_iter=500)


def fit_dpgmm(log_size: np.ndarray, n_components=10, concentration=0.1, seed=42,
              max_iter=500, fit_sample: int | None = None):
    """Fit the truncated Dirichlet-process mixture used for the main segmentation."""
    x = np.asarray(log_size, float).reshape(-1, 1)
    if fit_sample is not None and fit_sample < len(x):
        rng = np.random.default_rng(seed)
        x = x[rng.choice(len(x), fit_sample, replace=False)]
    m = BayesianGaussianMixture(
        n_components=n_components,
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=concentration,
        max_iter=max_iter, random_state=seed)
    m.fit(x)
    return m


def p_large(model, log_size: np.ndarray, n_tail: int = 3) -> np.ndarray:
    """Posterior mass of the ``n_tail`` components with the largest means."""
    probs = model.predict_proba(np.asarray(log_size, float).reshape(-1, 1))
    tail = np.argsort(model.means_.ravel())[-n_tail:]
    return probs[:, tail].sum(axis=1)


def hard_labels(p: np.ndarray, hi: float = 0.8, lo: float = 0.2) -> np.ndarray:
    lab = np.full(len(p), "U", dtype=object)
    lab[p > hi] = "L"
    lab[p < lo] = "S"
    return lab


def implied_cutoffs(sizes: np.ndarray, labels: np.ndarray) -> dict:
    """Because the posterior is a function of size alone, hard labels reduce to size cut-offs."""
    s = np.asarray(sizes)
    out = {"max_S": float(s[labels == "S"].max()) if (labels == "S").any() else np.nan,
           "min_L": float(s[labels == "L"].min()) if (labels == "L").any() else np.nan}
    u = s[labels == "U"]
    out["U_range"] = [float(u.min()), float(u.max())] if len(u) else None
    # is the labelling monotone in size (no S above an L)?
    out["monotone"] = bool(np.isnan(out["max_S"]) or np.isnan(out["min_L"])
                           or out["max_S"] < out["min_L"])
    return out


def label_from_grid(model, sizes: np.ndarray, n_tail=3, hi=0.8, lo=0.2):
    """Evaluate the posterior once per distinct size (sizes are integers)."""
    sizes = np.asarray(sizes, float)
    uniq, inv = np.unique(sizes, return_inverse=True)
    pu = p_large(model, np.log(uniq), n_tail)
    p = pu[inv]
    return p, hard_labels(p, hi, lo)


def diagnostics(model) -> dict:
    order = np.argsort(model.means_.ravel())
    return {
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
        "lower_bound": float(model.lower_bound_),
        "weights_sorted_by_mean": [float(w) for w in model.weights_[order]],
        "means_sorted": [float(m) for m in model.means_.ravel()[order]],
        "sd_sorted": [float(np.sqrt(c)) for c in model.covariances_.ravel()[order]],
        "effective_components_w_gt_1pct": int((model.weights_ > 0.01).sum()),
    }
