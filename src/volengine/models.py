"""Per-stock next-session realized-variance forecasting models, run walk-forward (PANEL, the pooled model, is in panel.py).

Alignment convention used everywhere in this package:
    F[t] is the forecast FOR session t, built using information up to and including
    session t-1 only. ``rv[t]`` is the realized value it is judged against.

Arrays are aligned to a calendar of sessions. Missing sessions are NaN and stay NaN.
A model only issues F[t] when session t-1 was observed (so no forecast is ever based
on stale information), and when its own input-window rules are met.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from .config import ModelConfig


@dataclass
class ModelDiagnostics:
    fits: dict = field(default_factory=dict)          # model -> number of fits
    floored: dict = field(default_factory=dict)       # model -> number of forecasts raised to the floor
    last_params: dict = field(default_factory=dict)   # model -> last fitted parameters
    smear: list = field(default_factory=list)         # Log-HAR smearing factors over time
    r2: dict = field(default_factory=dict)            # in-sample R^2 of the last fit


def _window_mean(x: np.ndarray, k: int, max_missing: int) -> np.ndarray:
    """Trailing mean over x[t-k+1..t] (inclusive). NaN if more than max_missing values missing."""
    n = len(x)
    out = np.full(n, np.nan)
    if n < k:
        return out
    valid = np.isfinite(x)
    xs = np.where(valid, x, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(xs)])
    cv = np.concatenate([[0], np.cumsum(valid)])
    s = cs[k:] - cs[:-k]
    c = cv[k:] - cv[:-k]
    ok = (k - c) <= max_missing
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(ok & (c > 0), s / np.maximum(c, 1), np.nan)
    out[k - 1:] = m
    return out


def _shift_to_target(x_info: np.ndarray) -> np.ndarray:
    """Turn a quantity known at the end of session s into a forecast aligned to target s+1."""
    out = np.full_like(x_info, np.nan, dtype=float)
    out[1:] = x_info[:-1]
    return out


# ----------------------------------------------------------------------------- simple models
def forecast_rw(rv: np.ndarray) -> np.ndarray:
    return _shift_to_target(rv)


def forecast_roll(rv: np.ndarray, k: int = 22, max_missing: int = 2) -> np.ndarray:
    m = _window_mean(rv, k, max_missing)
    m[~np.isfinite(rv)] = np.nan              # previous session must be observed
    return _shift_to_target(m)


def forecast_ewma(rv: np.ndarray, lam: float, burn_in: int) -> np.ndarray:
    n = len(rv)
    info = np.full(n, np.nan)
    s = np.nan
    seen = 0
    for t in range(n):
        x = rv[t]
        if np.isfinite(x):
            s = x if not np.isfinite(s) else lam * s + (1.0 - lam) * x
            seen += 1
            if seen >= burn_in:
                info[t] = s
    return _shift_to_target(info)


# ----------------------------------------------------------------------------- HAR family
def har_features(rv: np.ndarray, cfg: ModelConfig, log: bool) -> np.ndarray:
    d = rv.copy()
    w = _window_mean(rv, 5, cfg.har_week_max_missing)
    m = _window_mean(rv, 22, cfg.har_month_max_missing)
    X = np.column_stack([d, w, m])
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.where(X > 0, np.log(X), np.nan)
    return X


def _forecast_har_generic(rv: np.ndarray, cfg: ModelConfig, log: bool, diag: ModelDiagnostics, name: str) -> np.ndarray:
    n = len(rv)
    X = har_features(rv, cfg, log)                       # X[s] known at end of s
    with np.errstate(divide="ignore", invalid="ignore"):
        y_full = np.where(rv > 0, np.log(rv), np.nan) if log else rv.copy()
    # pair s: features X[s] -> target y[s+1]
    Xp = X[:-1]
    yp = y_full[1:]
    pair_ok = np.isfinite(Xp).all(axis=1) & np.isfinite(yp)
    F = np.full(n, np.nan)
    floored = 0
    fits = 0
    beta = None
    smear = 1.0
    feat_ok = np.isfinite(X).all(axis=1) & np.isfinite(rv)
    # first refit: the first t with har_min_train completed pairs (target index <= t-1); then every har_refit_every
    done = np.nonzero(np.cumsum(pair_ok) >= cfg.har_min_train)[0]
    usable = len(done) and not (cfg.har_max_train and cfg.har_max_train < cfg.har_min_train)
    refits = range(int(done[0]) + 2, n, cfg.har_refit_every) if usable else ()
    for t in refits:
        idx = np.nonzero(pair_ok[: t - 1])[0]
        if cfg.har_max_train:
            idx = idx[-cfg.har_max_train:]
        A = np.column_stack([np.ones(len(idx)), Xp[idx]])
        beta, *_ = np.linalg.lstsq(A, yp[idx], rcond=None)
        resid = yp[idx] - A @ beta
        ss_tot = ((yp[idx] - yp[idx].mean()) ** 2).sum()
        diag.r2[name] = float(1 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")
        if log:
            smear = float(np.mean(np.exp(resid)))             # Duan (1983) smearing estimator
            diag.smear.append(smear)
            floor = float(np.exp(np.min(yp[idx])))
        else:
            pos = yp[idx][yp[idx] > 0]
            floor = float(pos.min()) if len(pos) else 1e-12
        fits += 1
        # forecasts for targets t .. next refit - 1 use X of the session before each
        s = np.arange(t - 1, min(t + cfg.har_refit_every, n) - 1)
        s = s[feat_ok[s]]
        z = beta[0] + X[s] @ beta[1:]
        f = np.exp(z) * smear if log else z
        floored += int((f < floor).sum())
        F[s + 1] = np.maximum(f, floor)
    diag.fits[name] = fits
    diag.floored[name] = floored
    if beta is not None:
        diag.last_params[name] = [float(v) for v in beta] + ([smear] if log else [])
    return F


def forecast_har(rv, cfg, diag):
    return _forecast_har_generic(rv, cfg, log=False, diag=diag, name="HAR")


def forecast_loghar(rv, cfg, diag):
    return _forecast_har_generic(rv, cfg, log=True, diag=diag, name="LOGHAR")


# ----------------------------------------------------------------------------- GARCH(1,1)
def _garch_sigma2(r2: np.ndarray, omega: float, alpha: float, beta: float, s0: float) -> np.ndarray:
    """sigma2[i] = omega + alpha*r2[i-1] + beta*sigma2[i-1], sigma2[0] = s0 (vectorised IIR filter)."""
    x = omega + alpha * np.concatenate([[0.0], r2[:-1]])
    x[0] = s0
    zi = np.array([0.0])
    y, _ = lfilter([1.0], [1.0, -beta], x, zi=zi)
    return y


def fit_garch(r: np.ndarray, start: tuple | None = None) -> tuple[float, float, float]:
    """Gaussian QMLE of a zero-mean GARCH(1,1) with variance targeting.
    ``start`` = (alpha, beta) of the previous fit: one search from there replaces the three cold starts."""
    r2 = r ** 2
    v = float(np.mean(r2))

    def nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        om = v * (1 - a - b)
        s2 = _garch_sigma2(r2, om, a, b, v)
        if np.any(s2 <= 0):
            return 1e10
        return 0.5 * np.sum(np.log(s2) + r2 / s2)

    best = None
    cold = ((0.05, 0.90), (0.10, 0.80), (0.03, 0.95))
    warm = start is not None and start[0] > 0.005 and start[1] > 0.3 and start[0] + start[1] < 0.99
    for a0, b0 in ((start,) if warm else cold):
        res = minimize(nll, x0=[a0, b0], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 400})
        if best is None or res.fun < best.fun:
            best = res
    a, b = best.x
    a, b = max(a, 0.0), max(b, 0.0)
    if a + b >= 0.999:
        b = 0.999 - a
    return v * (1 - a - b), a, b


def run_garch(oc: np.ndarray, cfg: ModelConfig, diag: ModelDiagnostics) -> np.ndarray:
    """Clean implementation: parameters refit every ``garch_refit_every`` sessions; between refits
    the variance recursion is advanced one session at a time using only past returns."""
    n = len(oc)
    F = np.full(n, np.nan)
    obs = np.isfinite(oc)
    params = None
    s2 = np.nan          # sigma2 forecast for the current target t (info through t-1)
    next_fit = 0
    fits = 0
    for t in range(1, n):
        # 1) advance the recursion with session t-1 information -> forecast for t
        if params is not None and np.isfinite(s2):
            om, a, b = params
            u = t - 1
            s2 = om + (a * oc[u] ** 2 + b * s2 if obs[u] else (a + b) * s2)
        # 2) maybe refit using returns observed through t-1, rebuilding s2 from the window start
        if t >= next_fit:
            idx = np.nonzero(obs[:t])[0]
            if len(idx) >= cfg.garch_min_train:
                idx = idx[-cfg.garch_max_train:]
                params = fit_garch(oc[idx], params[1:] if params is not None else None)
                om, a, b = params
                s2 = float(np.mean(oc[idx] ** 2))
                for u in range(idx[0], t):
                    s2 = om + (a * oc[u] ** 2 + b * s2 if obs[u] else (a + b) * s2)
                fits += 1
                next_fit = t + cfg.garch_refit_every
            else:
                next_fit = t + 1
        if params is not None and obs[t - 1] and np.isfinite(s2):
            F[t] = s2
    diag.fits["GARCH"] = fits
    if params is not None:
        diag.last_params["GARCH"] = [float(p) for p in params]
    return F


# ----------------------------------------------------------------------------- driver
def forecast_all(rv: np.ndarray, oc: np.ndarray, cfg: ModelConfig, panel: np.ndarray | None = None) -> tuple[dict, ModelDiagnostics]:
    """Run every configured model. ``rv``/``oc`` are calendar-aligned with NaN for missing sessions.
    ``panel`` holds the pooled model's forecasts for this stock; a single series (the market, a portfolio)
    has none and is left with the per-series models."""
    diag = ModelDiagnostics()
    out = {}
    for name in cfg.models:
        if name == "RW":
            out[name] = forecast_rw(rv)
        elif name == "ROLL22":
            out[name] = forecast_roll(rv, 22, cfg.har_month_max_missing)
        elif name == "EWMA":
            out[name] = forecast_ewma(rv, cfg.ewma_lambda, cfg.ewma_burn_in)
        elif name == "HAR":
            out[name] = forecast_har(rv, cfg, diag)
        elif name == "LOGHAR":
            out[name] = forecast_loghar(rv, cfg, diag)
        elif name == "GARCH":
            out[name] = run_garch(oc, cfg, diag)
        elif name == "PANEL":
            if panel is not None:
                out[name] = panel
        else:
            raise ValueError(f"unknown model {name}")
    return out, diag
