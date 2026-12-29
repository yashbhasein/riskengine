"""Built-in audits that anyone can re-run on real data.

future_shock_test : multiplies every realized variance AFTER a cut-off date by a huge factor and
                    re-runs all models and the filter. Every forecast and status for sessions up
                    to and including the cut-off must be bit-for-bit identical. Any difference
                    means information from the future leaked into the past.
holdout_seal_test : writes a copy of a file with absurd prices appended on/after the holdout date
                    and checks that the loaded measures are identical to the original.
"""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np
import pandas as pd

from .backtest import build_frame, run_models_and_filter
from . import panel
from .config import EngineConfig
from .data import load_stock


def future_shock_test(path: str, cfg: EngineConfig | None = None, cut: str | None = None, factor: float = 1000.0) -> dict:
    cfg = cfg or EngineConfig()
    daily, _, _, rep = load_stock(path, cfg.data)
    cal = pd.DatetimeIndex(daily.index)
    cut_ts = pd.Timestamp(cut) if cut else cal[int(len(cal) * 0.7)]
    base = build_frame(daily, cal)
    shocked_daily = daily.copy()
    after = shocked_daily.index > cut_ts
    shocked_daily.loc[after, "rv"] *= factor
    shocked_daily.loc[after, "bpv"] *= factor
    shocked_daily.loc[after, "jump"] *= factor
    shocked_daily.loc[after, "oc_ret"] *= np.sqrt(factor)
    shocked = build_frame(shocked_daily, cal)
    for c in ("rs_neg", "rq", "rv_sub", "rv_last", "rv_first", "park_var", "range_var", "value"):
        if c in shocked_daily:
            shocked_daily.loc[after, c] *= factor
    # the pooled model is fitted on this one file, with the file standing in for the market as well: the
    # shock then hits its features, its market inputs and its coefficients at once
    pa = panel.forecast_universe({"x": daily}, cal, daily, cfg.model)[0]["x"] if "PANEL" in cfg.model.models else None
    pb = panel.forecast_universe({"x": shocked_daily}, cal, shocked_daily, cfg.model)[0]["x"] if pa is not None else None
    a, _ = run_models_and_filter(base, cfg, pa)
    b, _ = run_models_and_filter(shocked, cfg, pb)
    # rows whose forecasts were made before the shock: targets up to and including the first shocked
    # session (its forecast used data through the cut-off only)
    upto = a.index <= cut_ts
    first_after = np.argmax(~upto)
    keep = upto.copy()
    if first_after > 0:
        keep[first_after] = True
    res = {"symbol": rep.symbol, "cut": str(cut_ts.date()), "factor": factor, "rows_checked": int(keep.sum())}
    max_diff = 0.0
    mismatched = []
    for c in a.columns:
        if c.startswith("F_") or c in ("level_pct", "dispersion", "health_rel_qlike", "health_calib"):
            x, y = a.loc[keep, c].to_numpy(float), b.loc[keep, c].to_numpy(float)
            same_nan = np.array_equal(np.isnan(x), np.isnan(y))
            d = np.nanmax(np.abs(x - y)) if np.isfinite(x).any() else 0.0
            if not same_nan or d > 0:
                mismatched.append(c)
            max_diff = max(max_diff, float(d) if np.isfinite(d) else 0.0)
        elif c in ("status", "reasons", "primary_model"):
            if not a.loc[keep, c].astype(str).equals(b.loc[keep, c].astype(str)):
                mismatched.append(c)
    # sanity: the shock must actually change later forecasts, otherwise the test proves nothing
    later = ~keep
    changed = bool(np.nanmax(np.abs(a.loc[later, "F_EWMA"].to_numpy(float) - b.loc[later, "F_EWMA"].to_numpy(float))) > 0) if later.any() else False
    res.update({"max_abs_diff_before_cut": max_diff, "mismatched_columns": mismatched,
                "shock_changed_later_forecasts": changed, "passed": (not mismatched) and changed})
    return res


def holdout_seal_test(path: str, cfg: EngineConfig | None = None) -> dict:
    cfg = cfg or EngineConfig()
    if not cfg.data.holdout_start:
        return {"passed": False, "message": "holdout disabled"}
    tmp = tempfile.mkdtemp()
    try:
        poisoned = os.path.join(tmp, os.path.basename(path))
        shutil.copy(path, poisoned)
        raw = pd.read_csv(path, dtype=str, nrows=2)
        cols = list(raw.columns)
        ts_col = cols[0]
        rows = []
        day = pd.Timestamp(cfg.data.holdout_start) + pd.Timedelta(days=1)
        for i in range(75):
            t = day + pd.Timedelta(minutes=9 * 60 + 15 + 5 * i)
            r = {c: "999999999" for c in cols}
            r[ts_col] = t.strftime("%Y-%m-%d %H:%M:%S") + ("+05:30" if "+05:30" in str(raw.iloc[0][ts_col]) else "")
            rows.append(r)
        pd.DataFrame(rows, columns=cols).to_csv(poisoned, mode="a", header=False, index=False)
        a, _, _, ra = load_stock(path, cfg.data)
        b, _, _, rb = load_stock(poisoned, cfg.data)
        same = a.equals(b)
        no_late = bool((b.index < pd.Timestamp(cfg.data.holdout_start)).all())
        return {"passed": same and no_late, "identical_measures": same, "no_post_holdout_dates": no_late,
                "rows_dropped_original": ra.rows_holdout_dropped, "rows_dropped_poisoned": rb.rows_holdout_dropped}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
