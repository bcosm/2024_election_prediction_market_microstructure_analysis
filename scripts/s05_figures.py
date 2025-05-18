"""Stage 5: figures for the paper (static, print-oriented)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, WORK, FIG = ROOT / "results", ROOT / "work", ROOT / "figures"
FIG.mkdir(exist_ok=True)
# reference categorical palette (light mode), fixed order
C_L, C_S, C_T, C_GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.6, "savefig.dpi": 200, "savefig.bbox": "tight",
})
MKT_NAME = {"PRES-2024-DJT": "DJT contract", "PRES-2024-KH": "KH contract"}


def load(name):
    return json.load(open(RES / name, encoding="utf-8"))


def fig_dpgmm(tr, seg):
    """Figure 1 of the paper: the DP-GMM classification of all collected trades
    (densities scaled by group share), with the alternative thresholds."""
    from scipy.stats import gaussian_kde
    x = np.log(tr["count"].to_numpy())
    lab = tr["lab"].to_numpy()
    grid = np.linspace(0, x.max() + 0.5, 600)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for g, col, name in (("S", C_S, "small trades"), ("L", C_L, "large trades"), ("U", C_GREY, "unclassified")):
        xs = x[lab == g]
        k = gaussian_kde(rng.choice(xs, min(len(xs), 60000), replace=False), bw_method=0.08 if g != "U" else 0.3)
        y = k(grid) * len(xs) / len(x)
        ax.fill_between(grid, y, color=col, alpha=0.35, lw=0)
        ax.plot(grid, y, color=col, lw=1.2, label=f"{name} (n={len(xs):,})")
    cuts = [(seg["refit_pre_call"]["implied_cutoffs"]["min_L"], "refit"),
            (seg["main"]["quantile_cutoffs"]["q80"], "q80"), (seg["main"]["quantile_cutoffs"]["q90"], "q90")]
    ymax = ax.get_ylim()[1]
    for i, (c, name) in enumerate(cuts):
        ax.axvline(np.log(c), color=INK2, lw=0.8, ls="--")
        left = name == "q80"
        ax.text(np.log(c) + (-0.05 if left else 0.05), ymax * (0.95 - 0.1 * i), f"{name}: {c:,.0f}",
                color=INK2, fontsize=7, ha="right" if left else "left")
    ax.set_xlabel("log(trade size, contracts)")
    ax.set_ylabel("density (scaled by group share)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_dpgmm_sizes.png")
    plt.close(fig)


def fig_impact(curves):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, (mkt, c) in zip(axes, curves.items()):
        for key, col, lab in (("L", C_L, "large-trade flow"), ("S", C_S, "small-trade flow"),
                              ("total", C_T, "total flow")):
            b = c[key]["bins"]
            mx, my = np.array(b["mean_abs_flow"]), np.array(b["mean_aligned_dp"])
            ok = np.isfinite(mx) & np.isfinite(my) & (mx > 0)
            ax.plot(mx[ok], my[ok], "o-", color=col, ms=3.5, lw=1.2,
                    label=f"{lab} ($\\delta$={c[key]['slope']:.2f})")
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 0.34)
        ax.axhline(0, color=C_GREY, lw=0.6)
        ax.set_xlabel("|net signed flow| in minute (contracts, bin mean)")
        ax.set_title(MKT_NAME[mkt], loc="left", fontsize=9)
        ax.legend(fontsize=7, loc="upper center")
    axes[0].set_ylabel("mean sign-aligned $\\Delta P$ (cents)")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_impact.png")
    plt.close(fig)


def fig_persistence(pers):
    rows = pd.DataFrame([r for r in pers["dpgmm_hard"] if r.get("group") in ("L", "S")])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, (mkt, g) in zip(axes, rows.groupby("market")):
        for grp, col, lab in (("L", C_L, "large trades"), ("S", C_S, "small trades")):
            h = g[g["group"] == grp].sort_values("k")
            lo = np.array([x[0] for x in h["ci"]])
            hi = np.array([x[1] for x in h["ci"]])
            ax.plot(h["k"], h["mean_response_cents"], "o-", color=col, ms=3.5, label=lab)
            ax.fill_between(h["k"], lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("horizon k (trades)")
        ax.set_title(MKT_NAME[mkt], loc="left", fontsize=9)
        ax.axhline(0, color=C_GREY, lw=0.6)
    axes[0].set_ylabel("sign-aligned price change (cents)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_persistence.png")
    plt.close(fig)


def main():
    tr = pd.read_parquet(WORK / "trades.parquet")
    fig_dpgmm(tr, load("segmentation.json"))
    fig_impact(load("impact_curves.json"))
    fig_persistence(load("persistence.json"))
    print("figures done")


if __name__ == "__main__":
    main()