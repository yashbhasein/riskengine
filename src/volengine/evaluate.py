"""Out-of-sample evaluation of the forecasts.

Two comparison samples are kept strictly apart:
  * common dates   - sessions where EVERY model has a forecast and the target is valid.
                     All models are scored on identical sessions: a fair ranking.
  * pairwise       - each challenger vs the benchmark on the sessions THEY share.
                     More data per comparison, but different challengers use different
                     dates, so pairwise numbers are not one ranking.

Stocks are not independent experiments (they share market shocks). The panel
Diebold-Mariano test therefore averages the loss differential ACROSS stocks for
each date first and then tests that single time series with a Newey-West variance,
which accounts for both serial and cross-sectional dependence on common dates.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .config import EngineConfig
from .risk_filter import qlike


def newey_west_t(d: np.ndarray, lag: int | None = None) -> tuple[float, float, int, int]:
    """t-statistic of mean(d) with a Bartlett-kernel HAC variance. Returns (mean, t, p, lag)."""
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return float("nan"), float("nan"), float("nan"), 0
    if lag is None:
        lag = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    m = d.mean()
    e = d - m
    v = e @ e / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * (e[k:] @ e[:-k]) / n
    if v <= 0:
        return float(m), float("nan"), float("nan"), lag
    t = m / math.sqrt(v / n)
    p = 2 * (1 - stats.norm.cdf(abs(t)))
    return float(m), float(t), float(p), lag


def _window_mask(dates: pd.DatetimeIndex, cfg: EngineConfig) -> np.ndarray:
    return (dates >= pd.Timestamp(cfg.eval.eval_start)) & (dates <= pd.Timestamp(cfg.eval.eval_end))


def evaluate_stock(sym: str, fr: pd.DataFrame, cfg: EngineConfig) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Return (common-date rows, pairwise rows, annual rows, coverage row) for one stock."""
    models = list(cfg.model.models)
    bench = cfg.model.benchmark
    dates = pd.DatetimeIndex(fr.index)
    inwin = _window_mask(dates, cfg)
    listed = fr["listed"].to_numpy(bool)
    sched = inwin & listed
    rv = fr["rv"].to_numpy(float)
    valid_t = sched & np.isfinite(rv) & (rv > 0)
    F = {m: fr[f"F_{m}"].to_numpy(float) for m in models}
    avail = {m: sched & np.isfinite(F[m]) & (F[m] > 0) for m in models}
    common = valid_t.copy()
    for m in models:
        common &= avail[m]

    cov = {"symbol": sym, "scheduled_sessions": int(sched.sum()), "valid_targets": int(valid_t.sum()),
           "common_dates": int(common.sum())}
    for m in models:
        cov[f"avail_{m}"] = int(avail[m].sum())
        cov[f"coverage_{m}"] = float(avail[m].sum() / sched.sum()) if sched.sum() else float("nan")

    common_rows, pair_rows, annual_rows = [], [], []
    if common.sum() > 0:
        lb = qlike(rv[common], F[bench][common])
        for m in models:
            f = F[m][common]
            r = rv[common]
            lm = qlike(r, f)
            common_rows.append({
                "symbol": sym, "model": m, "n": int(common.sum()),
                "qlike": float(np.mean(lm)), "mse": float(np.mean((r - f) ** 2)),
                "calibration": float(r.mean() / f.mean()),
                "qlike_diff_vs_bench": float(np.mean(lm - lb)),
            })
        yrs = dates[common].year
        for y in sorted(set(yrs)):
            sel = np.zeros(len(rv), bool)
            idx = np.nonzero(common)[0][yrs == y]
            sel[idx] = True
            lby = qlike(rv[sel], F[bench][sel])
            for m in models:
                lmy = qlike(rv[sel], F[m][sel])
                annual_rows.append({"symbol": sym, "year": int(y), "model": m, "n": int(sel.sum()),
                                    "qlike": float(np.mean(lmy)), "qlike_diff_vs_bench": float(np.mean(lmy - lby))})
    for m in models:
        if m == bench:
            continue
        sh = valid_t & avail[m] & avail[bench]
        if sh.sum() == 0:
            continue
        d = qlike(rv[sh], F[m][sh]) - qlike(rv[sh], F[bench][sh])
        mean, t, p, lag = newey_west_t(d, cfg.eval.dm_lag)
        pair_rows.append({"symbol": sym, "model": m, "n_shared": int(sh.sum()), "qlike_diff_vs_bench": mean,
                          "dm_t": t, "dm_p": p, "nw_lag": lag})
    return common_rows, pair_rows, annual_rows, cov


def _distribution(diffs: pd.Series, tol: float) -> dict:
    d = diffs.dropna()
    n = len(d)
    if n == 0:
        return {"n_stocks": 0}
    win = int((d < -tol).sum())
    tie = int((d.abs() <= tol).sum())
    return {"n_stocks": n, "beat_bench": win, "ties": tie, "lose": n - win - tie,
            "frac_beat": win / n, "median_diff": float(d.median()), "q25": float(d.quantile(0.25)),
            "q75": float(d.quantile(0.75)), "mean_diff": float(d.mean())}


def summarise(frames: dict[str, pd.DataFrame], cfg: EngineConfig, inventory: pd.DataFrame) -> dict:
    common, pair, annual, cov = [], [], [], []
    for sym, fr in frames.items():
        c, p, a, v = evaluate_stock(sym, fr, cfg)
        common += c
        pair += p
        annual += a
        cov.append(v)
    common_df = pd.DataFrame(common)
    pair_df = pd.DataFrame(pair)
    annual_df = pd.DataFrame(annual)
    cov_df = pd.DataFrame(cov)
    tol = cfg.eval.tie_tolerance
    bench = cfg.model.benchmark
    n_total = len(inventory)

    common_summary = []
    if not common_df.empty:
        for m, g in common_df.groupby("model", sort=False):
            row = {"model": m, "sample": "common_dates", "n_files_total": n_total,
                   "mean_qlike": float(g["qlike"].mean()), "median_qlike": float(g["qlike"].median()),
                   "median_calibration": float(g["calibration"].median())}
            if m != bench:
                row.update(_distribution(g.set_index("symbol")["qlike_diff_vs_bench"], tol))
            else:
                row["n_stocks"] = int(g["symbol"].nunique())
            row["n_excluded"] = n_total - row.get("n_stocks", 0)
            common_summary.append(row)
    pair_summary = []
    if not pair_df.empty:
        for m, g in pair_df.groupby("model", sort=False):
            row = {"model": m, "sample": "pairwise_vs_" + bench, "n_files_total": n_total,
                   "median_shared_sessions": float(g["n_shared"].median()),
                   "frac_dm_sig_better_5pct": float(((g["dm_t"] < 0) & (g["dm_p"] < 0.05)).mean()),
                   "frac_dm_sig_worse_5pct": float(((g["dm_t"] > 0) & (g["dm_p"] < 0.05)).mean())}
            row.update(_distribution(g.set_index("symbol")["qlike_diff_vs_bench"], tol))
            row["n_excluded"] = n_total - row.get("n_stocks", 0)
            pair_summary.append(row)
    annual_summary = []
    if not annual_df.empty:
        for (y, m), g in annual_df.groupby(["year", "model"], sort=True):
            row = {"year": y, "model": m, "mean_qlike": float(g["qlike"].mean())}
            if m != bench:
                row.update(_distribution(g.set_index("symbol")["qlike_diff_vs_bench"], tol))
            else:
                row["n_stocks"] = int(g["symbol"].nunique())
            annual_summary.append(row)

    panel = panel_dm(frames, cfg)
    return {
        "per_stock_common": common_df, "per_stock_pairwise": pair_df, "per_stock_annual": annual_df,
        "coverage": cov_df, "common_summary": pd.DataFrame(common_summary),
        "pairwise_summary": pd.DataFrame(pair_summary), "annual_summary": pd.DataFrame(annual_summary),
        "panel_dm": panel,
    }


def panel_dm(frames: dict[str, pd.DataFrame], cfg: EngineConfig) -> pd.DataFrame:
    """Cross-sectionally averaged loss differential per date, tested with Newey-West."""
    bench = cfg.model.benchmark
    rows = []
    for m in cfg.model.models:
        if m == bench:
            continue
        acc = {}
        for sym, fr in frames.items():
            dates = pd.DatetimeIndex(fr.index)
            win = _window_mask(dates, cfg) & fr["listed"].to_numpy(bool)
            rv = fr["rv"].to_numpy(float)
            d = qlike(rv, fr[f"F_{m}"].to_numpy(float)) - qlike(rv, fr[f"F_{bench}"].to_numpy(float))
            ok = win & np.isfinite(d)
            s = pd.Series(d[ok], index=dates[ok])
            acc[sym] = s
        if not acc:
            continue
        panel = pd.DataFrame(acc)
        avg = panel.mean(axis=1, skipna=True)
        nst = panel.notna().sum(axis=1)
        mean, t, p, lag = newey_west_t(avg.to_numpy(), cfg.eval.dm_lag)
        rows.append({"model": m, "vs": bench, "n_dates": int(avg.notna().sum()),
                     "median_stocks_per_date": float(nst.median()) if len(nst) else float("nan"),
                     "mean_avg_diff": mean, "nw_t": t, "p_value": p, "nw_lag": lag})
    return pd.DataFrame(rows)
