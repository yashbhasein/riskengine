"""Advisory risk filter: NORMAL / CAUTION / REVIEW / UNAVAILABLE.

The filter answers three separate questions for the NEXT session:
  1. How high is the predicted risk relative to this instrument's own recent history?  (level)
  2. How much should that prediction be trusted?                                       (health, dispersion)
  3. Is there anything unusual an analyst should look at?                               (shock, fallback, data)

It is a review prompt, not a trading signal: a high forecast does not mean "sell"
and a low one does not mean "safe". Thresholds are exploratory (see FilterConfig).
Everything at row t uses only information available before session t opens.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import FilterConfig, ModelConfig

STATUS_ORDER = {"NORMAL": 0, "CAUTION": 1, "REVIEW": 2, "UNAVAILABLE": 3}


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Patton's QLIKE loss, normalised so a perfect forecast scores 0. NaN where undefined."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = rv / f
        out = x - np.log(x) - 1.0
    bad = ~(np.isfinite(rv) & np.isfinite(f) & (rv > 0) & (f > 0))
    out[bad] = np.nan
    return out


def past_percentile(x: np.ndarray, lookback: int, min_hist: int) -> np.ndarray:
    """Percentile (0-100) of x[t] within the finite values of x[t-lookback .. t-1]."""
    n = len(x)
    out = np.full(n, np.nan)
    pad = np.concatenate([np.full(lookback, np.nan), x])
    win = sliding_window_view(pad[:-1], lookback)          # win[t] = x[t-lookback .. t-1]
    cur = x[:, None]
    valid = np.isfinite(win)
    cnt = valid.sum(axis=1)
    with np.errstate(invalid="ignore"):
        below = (np.where(valid, win, np.inf) < cur).sum(axis=1)
        equal = (np.where(valid, win, np.inf) == cur).sum(axis=1)
    pct = 100.0 * (below + 0.5 * equal) / np.maximum(cnt, 1)
    ok = (cnt >= min_hist) & np.isfinite(x)
    out[ok] = pct[ok]
    return out


def _past_rolling_mean(x: np.ndarray, window: int, min_obs: int) -> np.ndarray:
    """Mean of finite x[t-window .. t-1] (strictly past)."""
    s = pd.Series(x).shift(1)
    return s.rolling(window, min_periods=min_obs).mean().to_numpy()


def _past_rolling_sum(x: np.ndarray, window: int, min_obs: int) -> np.ndarray:
    s = pd.Series(x).shift(1)
    return s.rolling(window, min_periods=min_obs).sum().to_numpy()


def apply_filter(frame: pd.DataFrame, mcfg: ModelConfig, fcfg: FilterConfig) -> pd.DataFrame:
    """``frame`` needs columns rv (NaN if unusable), jump, and one forecast column per model (F_<name>).
    Returns a frame of filter outputs on the same index."""
    n = len(frame)
    rv = frame["rv"].to_numpy(dtype=float)
    out = pd.DataFrame(index=frame.index)

    # ---- primary forecast with explicit fallback ---------------------------------------------
    fp = np.full(n, np.nan)
    used = np.array([""] * n, dtype=object)
    # a single series (market, portfolio) has no PANEL forecast: its main model is the next one in the chain
    chain = [m for m in mcfg.fallback_chain if f"F_{m}" in frame] or list(mcfg.fallback_chain)
    for name in chain:
        col = f"F_{name}"
        if col not in frame:
            continue
        f = frame[col].to_numpy(dtype=float)
        take = ~np.isfinite(fp) & np.isfinite(f)
        fp[take] = f[take]
        used[take] = name
    out["primary_model"] = used
    out["F_primary"] = fp
    out["vol_ann_pct"] = np.sqrt(fp * 252.0) * 100.0

    # ---- likely range: the instrument's own past forecast errors, applied to this forecast -------
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.log(np.where(rv > 0, rv, np.nan) / fp)
    past = pd.Series(np.where(np.isfinite(err), err, np.nan)).shift(1).rolling(fcfg.range_window, min_periods=fcfg.range_min_obs)
    a = (1 - fcfg.range_coverage) / 2
    out["vol_low_pct"] = np.sqrt(fp * np.exp(past.quantile(a).to_numpy()) * 252.0) * 100.0
    out["vol_high_pct"] = np.sqrt(fp * np.exp(past.quantile(1 - a).to_numpy()) * 252.0) * 100.0

    # ---- 1. level ------------------------------------------------------------------------------
    level = past_percentile(fp, fcfg.level_lookback, fcfg.level_min_history)
    out["level_pct"] = level

    # ---- 2. model health: primary vs benchmark over the recent past -----------------------------
    # health is judged for the designated primary model itself (not the fallback mix)
    primary_col = f"F_{chain[0]}"
    fprim = frame[primary_col].to_numpy(dtype=float) if primary_col in frame else fp
    fb = frame.get(f"F_{mcfg.benchmark}", pd.Series(np.nan, index=frame.index)).to_numpy(dtype=float)
    lp, lb = qlike(rv, fprim), qlike(rv, fb)
    both = np.isfinite(lp) & np.isfinite(lb)
    diff = np.where(both, lp - lb, np.nan)
    min_obs = max(20, fcfg.health_window // 3)
    rel = _past_rolling_mean(diff, fcfg.health_window, min_obs)
    pair_ok = np.isfinite(rv) & np.isfinite(fp) & (rv > 0)
    num = _past_rolling_sum(np.where(pair_ok, rv, np.nan), fcfg.health_window, min_obs)
    den = _past_rolling_sum(np.where(pair_ok, fp, np.nan), fcfg.health_window, min_obs)
    with np.errstate(invalid="ignore", divide="ignore"):
        calib = num / den
    out["health_rel_qlike"] = rel
    out["health_calib"] = calib
    unhealthy_rel = np.isfinite(rel) & (rel > fcfg.health_rel_margin) & (chain[0] != mcfg.benchmark)
    unhealthy_cal = np.isfinite(calib) & ((calib < fcfg.calib_low) | (calib > fcfg.calib_high))

    # ---- dispersion across comparable models ----------------------------------------------------
    cols = [f"F_{m}" for m in fcfg.dispersion_models if f"F_{m}" in frame]
    if cols:
        M = frame[cols].to_numpy(dtype=float)
        M = np.where(M > 0, M, np.nan)
        cnt = np.isfinite(M).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            disp = np.log(np.nanmax(M, axis=1) / np.nanmin(M, axis=1))
        disp[cnt < 2] = np.nan
    else:
        disp = np.full(n, np.nan)
    out["dispersion"] = disp
    high_disp = np.isfinite(disp) & (disp > fcfg.dispersion_high)

    # ---- 3. shock: previous session was jump-dominated and large --------------------------------
    jump = frame.get("jump", pd.Series(np.nan, index=frame.index)).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        jshare = np.where(rv > 0, jump / rv, np.nan)
    rv_pct = past_percentile(rv, fcfg.level_lookback, fcfg.level_min_history)  # pct of rv[t] vs before
    prev_jshare = np.concatenate([[np.nan], jshare[:-1]])
    prev_rvpct = np.concatenate([[np.nan], rv_pct[:-1]])
    shock = np.isfinite(prev_jshare) & (prev_jshare > fcfg.jump_share_high) & np.isfinite(prev_rvpct) & (prev_rvpct >= fcfg.jump_level_pct)
    out["shock"] = shock

    # ---- combine --------------------------------------------------------------------------------
    status = np.empty(n, dtype=object)
    reasons = np.empty(n, dtype=object)
    primary = chain[0]
    for t in range(n):
        r = []
        if not np.isfinite(fp[t]):
            status[t] = "UNAVAILABLE"
            reasons[t] = "no forecast (previous session missing or insufficient history)"
            continue
        if not np.isfinite(level[t]):
            status[t] = "UNAVAILABLE"
            reasons[t] = f"forecast exists but fewer than {fcfg.level_min_history} past forecasts to rank it against"
            continue
        lv = level[t]
        elevated = lv >= fcfg.elevated_pct
        extreme = lv >= fcfg.extreme_pct
        doubt = bool(unhealthy_rel[t] or unhealthy_cal[t] or high_disp[t])
        if extreme:
            r.append(f"forecast in top {100 - fcfg.extreme_pct:.0f}% of last {fcfg.level_lookback} sessions (pct {lv:.0f})")
        elif elevated:
            r.append(f"forecast elevated (pct {lv:.0f})")
        if unhealthy_rel[t]:
            r.append(f"{primary} worse than {mcfg.benchmark} over last {fcfg.health_window} sessions (QLIKE +{rel[t]:.3f})")
        if unhealthy_cal[t]:
            r.append(f"calibration off (realized/forecast = {calib[t]:.2f})")
        if high_disp[t]:
            r.append(f"models disagree (max/min = {np.exp(disp[t]):.1f}x)")
        if shock[t]:
            r.append("previous session dominated by a jump")
        if used[t] != primary:
            r.append(f"fallback model {used[t]} used")
        if extreme or (elevated and (doubt or shock[t])):
            s = "REVIEW"
        elif elevated or doubt or shock[t] or used[t] != primary:
            s = "CAUTION"
        else:
            s = "NORMAL"
        status[t] = s
        reasons[t] = "; ".join(r) if r else "within normal range"
    out["status"] = status
    out["reasons"] = reasons
    return out
