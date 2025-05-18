"""Stage 4: stationarity, robust Granger tests, placebos and out-of-sample checks.

Output: results/granger.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmstudy import data as D  # noqa: E402
from pmstudy import events as E  # noqa: E402
from pmstudy import granger as G  # noqa: E402
from pmstudy import segmentation as S  # noqa: E402
from pmstudy.stats import bh, holm  # noqa: E402

RES, WORK = ROOT / "results", ROOT / "work"
EMBARGO_MIN = 60
LAGS = (1, 2, 3, 5, 8, 10)


def dump(obj, name):
    with open(RES / name, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, default=float)


def system(b):
    b = b.sort_values("time").reset_index(drop=True)
    df = pd.DataFrame({
        "dp": (b["price"].diff() * 100).to_numpy(),
        "QL": (b["Q_dpgmm_hard_L"] / 1000).to_numpy(), "QS": (b["Q_dpgmm_hard_S"] / 1000).to_numpy(),
        "QU": (b["Q_dpgmm_hard_U"] / 1000).to_numpy(),
    }, index=pd.DatetimeIndex(b["time"]))
    dv = E.deviation(b["price"].reset_index(drop=True), 5, 60, "pct")
    df["dev"] = dv["dev"].to_numpy() * 100   # MA% deviation, in percent
    df["zdev"] = dv["z"].to_numpy()          # z-score of the MA% deviation
    # keep the full minute grid; stale bars have no z-score but defined dp and
    # flows, and dropping them would space the one-minute lags further apart
    return df


def main():
    bars = pd.read_parquet(WORK / "bars_1min.parquet")
    out = {"stationarity": {}, "lag_selection": {}, "tests": [], "placebo": [], "oos": [],
           "cointegration": {}, "stationarity_demeaned": {}, "tests_demeaned": []}
    systems = {m: system(b) for m, b in bars.groupby("market")}
    import time
    t0 = time.time()
    for mkt, df in systems.items():
        out["stationarity"][mkt] = {c: G.unit_root(df[c]) for c in ("dp", "QL", "QS", "QU", "dev", "zdev")}
        # (1) bivariate tests on stationary levels, lags 1-10
        for tgt, cause in [("dp", "QS"), ("QS", "dp"), ("dp", "QL"), ("QL", "dp"),
                           ("dev", "QL"), ("QL", "dev"), ("zdev", "QL"), ("QL", "zdev")]:
            for p in LAGS:
                r = G.granger_wald(df[[tgt, cause]], tgt, cause, p)
                r.update(market=mkt, system="bivariate", lag_is_bic=False)
                out["tests"].append(r)
        print(mkt, "bivariate done", round(time.time() - t0), flush=True)
        # (2) conditional system (dp, QL, QS, QU) at the BIC lag, as robustness
        lag = G.select_lag(df[["dp", "QL", "QS", "QU"]].dropna(), maxlags=30)
        out["lag_selection"][mkt] = lag
        p_bic = lag["bic"]
        for tgt, cause in [("dp", "QL"), ("dp", "QS"), ("QL", "dp"), ("QS", "dp")]:
            r = G.granger_wald(df[["dp", "QL", "QS", "QU"]], tgt, cause, p_bic)
            r.update(market=mkt, system="dp,QL,QS,QU", lag_is_bic=True)
            out["tests"].append(r)
        for tgt, cause in [("dev", "QL"), ("QL", "dev")]:
            r = G.granger_wald(df[["dev", "QL", "QS", "QU"]], tgt, cause, p_bic)
            r.update(market=mkt, system="dev,QL,QS,QU", lag_is_bic=True)
            out["tests"].append(r)
        print(mkt, "system done", lag, round(time.time() - t0), flush=True)
        for tgt, cause in [("dp", "QL"), ("dp", "QS")]:
            pl = G.shift_placebo(df[["dp", "QL", "QS", "QU"]].dropna(), tgt, cause, p_bic, n_rep=99)
            pl.update(market=mkt, target=tgt, cause=cause, lags=p_bic)
            out["placebo"].append(pl)
        print(mkt, "placebo done", round(time.time() - t0), flush=True)
        # (3) ADF rejects a unit root but KPSS rejects level stationarity for the flows:
        # consistent with slowly shifting trading intensity. Re-test after removing a
        # causal trailing one-day mean from each flow series.
        dm = df.copy()
        for c in ("QL", "QS", "QU"):
            dm[c] = df[c] - df[c].shift(1).rolling(1440, min_periods=1440).mean()
        out["stationarity_demeaned"][mkt] = {c: G.unit_root(dm[c]) for c in ("QL", "QS")}
        for tgt, cause in [("dp", "QS"), ("QS", "dp"), ("dp", "QL"), ("QL", "dp"), ("dev", "QL")]:
            for p in LAGS:
                r = G.granger_wald(dm[[tgt, cause]], tgt, cause, p)
                r.update(market=mkt, system="bivariate_demeaned")
                out["tests_demeaned"].append(r)
        print(mkt, "demeaned done", round(time.time() - t0), flush=True)
        b = bars[bars["market"] == mkt].sort_values("time")
        out["cointegration"][mkt] = G.engle_granger(b["price"].reset_index(drop=True) * 100,
                                                     (b["Q"].cumsum() / 1000).reset_index(drop=True))
    p = np.array([t["p"] for t in out["tests"]])
    for t, a, h in zip(out["tests"], bh(p), holm(p)):
        t["p_bh"], t["p_holm"] = float(a), float(h)
    p = np.array([t["p"] for t in out["tests_demeaned"]])
    for t, h in zip(out["tests_demeaned"], holm(p)):
        t["p_holm"] = float(h)

    # ---- chronological out-of-sample evaluation, segmentation refit on training data only
    tr = pd.read_parquet(WORK / "trades.parquet")
    splits = {
        "pre_call_70_30": (D.MARKET_OPEN, D.RACE_CALL),
        "pre_election_night_70_30": (D.MARKET_OPEN, D.ELECTION_NIGHT),
    }
    for sname, (start, end) in splits.items():
        cut = start + 0.7 * (end - start)
        train_tr = tr[(tr["time"] >= start) & (tr["time"] < cut)]
        m = S.fit_dpgmm(train_tr["log_size"].to_numpy(), 10, 0.1, 42, 500)
        _, lab = S.label_from_grid(m, tr["count"].to_numpy())
        t2 = tr.assign(wL=(lab == "L").astype(float), wS=(lab == "S").astype(float),
                       wU=(lab == "U").astype(float))
        b2 = D.make_bars(t2, start=start, end=end,
                         group_cols={"dpgmm_hard_L": "wL", "dpgmm_hard_S": "wS", "dpgmm_hard_U": "wU"})
        cutoffs = S.implied_cutoffs(train_tr["count"].to_numpy(), lab[(tr["time"] >= start) & (tr["time"] < cut)])
        for mkt, b in b2.groupby("market"):
            df = system(b)[["dp", "QL", "QS", "QU"]].dropna()
            train = df[df.index < cut]
            test = df[df.index >= cut + pd.Timedelta(minutes=EMBARGO_MIN)]
            p_bic = G.select_lag(train, maxlags=30)["bic"]
            for tgt, extra in [("dp", ["QL", "QS", "QU"]), ("dp", ["QL"]), ("dp", ["QS"]),
                               ("QL", ["dp"]), ("QS", ["dp"])]:
                r = G.oos_forecast(train, test, tgt, p_bic, extra)
                r.update(market=mkt, split=sname, train_end=str(cut), embargo_min=EMBARGO_MIN,
                         n_train=int(len(train)), train_fitted_cutoffs=cutoffs)
                out["oos"].append(r)
                print(sname, mkt, tgt, extra, round(r["oos_r2_full_vs_ar"], 5), round(r["dm_full_vs_ar_p"], 4),
                      round(r["cw_full_vs_ar_p_one_sided"], 4), flush=True)
    dump(out, "granger.json")
    print("stage 4 done")


if __name__ == "__main__":
    main()
