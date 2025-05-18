"""Reference implementation of the primary trade-size segmentation.

Fits the primary DP-GMM on log trade size and labels every trade; see
``primary_labels`` for the row-order dependence of the fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pmstudy import segmentation as seg


def primary_labels(trades: pd.DataFrame, order: str = "api") -> tuple[np.ndarray, np.ndarray, object]:
    """Fit the primary DP-GMM on every trade and label every trade.

    ``order="api"`` feeds rows in the order of the Kalshi API response (per
    market, DJT then KH, newest trade first); ``order="chronological"`` feeds
    the same rows oldest first. The fit does not converge in 500 iterations,
    so the result depends on row order. Labels are returned aligned with
    ``trades``' index order.
    """
    mk = trades["market"].map({"PRES-2024-DJT": 0, "PRES-2024-KH": 1})
    key = trades["api_seq"] if order == "chronological" else -trades["api_seq"]
    pos = np.lexsort((key.to_numpy(), mk.to_numpy()))
    x = np.log(trades["count"].to_numpy()[pos])
    m = seg.fit_dpgmm(x, **{
        k: seg.PRIMARY_SPEC[k] for k in ("n_components", "concentration", "seed", "max_iter")})
    p, lab = seg.label_from_grid(m, trades["count"].to_numpy(), n_tail=3, hi=0.8, lo=0.2)
    return p, lab, m