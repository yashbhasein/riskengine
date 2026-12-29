"""PANEL: one log-variance regression estimated on ALL stocks together.

Why: a single stock has a few hundred noisy sessions, so a per-stock regression can only afford three
regressors. Pooling every stock gives several hundred thousand observations, enough to use what the
5-minute bars say beyond realized variance (downside share, range, last-hour activity, traded value ...),
the market's own volatility and the calendar of the session being forecast.

    log RV[s+1] - level[s]  =  X[s] b  +  e          level = the stock's own past mean log RV

Every stock keeps its own long-run level and its own smearing factor (shrunk toward the pooled one);
only the slopes are shared. Because the slopes come from the panel, a stock needs ~66 sessions of
history for a forecast instead of the ~272 the per-stock models need.

Timing: X[s] uses sessions <= s, plus the weekday and holiday gap of the target session, which the
exchange calendar gives in advance. Coefficients used for target t come from pairs whose target is
<= t-1. The regression is accumulated in blocks of sufficient statistics (X'X, X'y), so workers send
back small matrices and never the data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ModelConfig

FEATURES = (
    "const", "rv_day", "rv_week", "rv_month", "rv_quarter", "down_day", "down_week", "overnight_gap", "jump_share",
    "mkt_rv_day", "mkt_rv_week", "mkt_rv_month", "mkt_down_day",
    "neg_share", "rq_ratio", "sub_day", "sub_week", "sub_month", "range_day", "range_week", "range_month",
    "park_day", "park_month", "last_hour_share", "first_half_hour_share", "traded_value",
    "target_mon", "target_tue", "target_thu", "target_fri", "after_long_break",
)
K = len(FEATURES)


@dataclass
class PanelModel:
    first_fit: int            # calendar index of the first target that can be forecast
    refit_every: int
    coef: np.ndarray          # (blocks, K); NaN rows = not enough data yet
    resid_var: np.ndarray     # (blocks,) pooled in-sample residual variance
    n_obs: np.ndarray         # (blocks,) pairs used

    def save(self, path: str) -> None:
        np.savez(path, first_fit=self.first_fit, refit_every=self.refit_every, coef=self.coef,
                 resid_var=self.resid_var, n_obs=self.n_obs, features=np.array(FEATURES))


def _log(a: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a) & (a > 0)
    return np.where(ok, np.log(np.where(ok, a, 1.0)), np.nan)


def _mean(a: np.ndarray, k: int, max_missing: int) -> np.ndarray:
    return pd.Series(a).rolling(k, min_periods=k - max_missing).mean().to_numpy()


def _ratio(a: np.ndarray, lo: float = -3.0, hi: float = 3.0) -> np.ndarray:
    """A missing optional measure (no volume column, flat bar ...) is neutral, not a reason to drop the day."""
    return np.clip(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), lo, hi)


def _past_level(y: np.ndarray, min_obs: int) -> np.ndarray:
    ok = np.isfinite(y)
    c = np.cumsum(ok)
    m = np.cumsum(np.where(ok, y, 0.0)) / np.maximum(c, 1)
    return np.where(c >= min_obs, m, np.nan)


def market_arrays(mkt_daily: pd.DataFrame, calendar: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    d = mkt_daily.reindex(calendar)
    ok = d["usable"].fillna(False).astype(bool).to_numpy()
    return np.where(ok, d["rv"].to_numpy(float), np.nan), np.where(ok, d["oc_ret"].to_numpy(float), np.nan)


def features(daily: pd.DataFrame, calendar: pd.DatetimeIndex, mkt_rv: np.ndarray, mkt_oc: np.ndarray,
             cfg: ModelConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns X (T x K, NaN rows where a required input is missing), log RV and the stock's past level."""
    n = len(calendar)
    d = daily.reindex(calendar)
    ok = d["usable"].fillna(False).astype(bool).to_numpy() if "usable" in d else np.zeros(n, bool)

    def col(name):
        return np.where(ok, d[name].to_numpy(float), np.nan) if name in d else np.full(n, np.nan)

    X = np.zeros((n, K))
    X[:, 0] = 1.0
    with np.errstate(all="ignore"):
        rv, oc = col("rv"), col("oc_ret")
        w, m, q = _mean(rv, 5, 0), _mean(rv, 22, 2), _mean(rv, 66, 6)
        y = _log(rv)
        level = _past_level(y, cfg.panel_level_min)
        ly, lw, lm = y, _log(w), _log(m)
        sd = np.sqrt(m)
        for j, v in enumerate((ly, lw, lm, _log(q)), 1):
            X[:, j] = v - level
        X[:, 5] = np.clip(np.minimum(oc / sd, 0), -5, 0)
        X[:, 6] = np.clip(np.minimum(_mean(np.nan_to_num(oc), 5, 0) * 5 / (sd * np.sqrt(5)), 0), -5, 0)
        on = d["on_ret"].to_numpy(float) if "on_ret" in d else np.full(n, np.nan)
        on = np.where(np.abs(on) < 0.25, on, 0.0)               # unadjusted corporate actions are not volatility
        X[:, 7] = np.log1p(on ** 2 / m)
        X[:, 8] = np.nan_to_num(col("jump") / rv)

        mw, mm = _mean(mkt_rv, 5, 1), _mean(mkt_rv, 22, 4)
        ml = _past_level(_log(mkt_rv), cfg.panel_level_min)
        for j, v in ((9, np.where(np.isfinite(mkt_rv), mkt_rv, mw)), (10, mw), (11, mm)):
            X[:, j] = _log(v) - ml
        X[:, 12] = np.clip(np.minimum(np.nan_to_num(mkt_oc / np.sqrt(mm)), 0), -5, 0)

        X[:, 13] = _ratio(col("rs_neg") / rv - 0.5)
        X[:, 14] = _ratio(np.sqrt(col("rq")) / rv - 1, 0, 8)
        sub, rng, park, val = col("rv_sub"), col("range_var"), col("park_var"), col("value")
        X[:, 15], X[:, 18], X[:, 21] = _ratio(_log(sub) - ly), _ratio(_log(rng) - ly), _ratio(_log(park) - ly)
        X[:, 16], X[:, 19] = _ratio(_log(_mean(sub, 5, 0)) - lw), _ratio(_log(_mean(rng, 5, 0)) - lw)
        for j, v in ((17, sub), (20, rng), (22, park)):
            X[:, j] = _ratio(_log(_mean(v, 22, 2)) - lm)
        X[:, 23] = _ratio(col("rv_last") / rv - 0.16)
        X[:, 24] = _ratio(col("rv_first") / rv - 0.30)
        X[:, 25] = _ratio(_log(val) - _log(_mean(val, 22, 2)))

    # the target session's own calendar position (row s describes session s+1)
    dow = calendar.dayofweek.to_numpy()
    gap = np.diff(calendar.values).astype("timedelta64[D]").astype(int)
    for j, wd in ((26, 0), (27, 1), (28, 3), (29, 4)):
        X[:-1, j] = dow[1:] == wd
    X[:-1, 30] = gap > 3
    X[~np.isfinite(X).all(axis=1)] = np.nan
    return X, y, level


def _n_blocks(n: int, cfg: ModelConfig) -> int:
    return 0 if n <= cfg.panel_min_sessions else (n - 1 - cfg.panel_min_sessions) // cfg.panel_refit_every + 1


def block_stats(X, y, level, cfg: ModelConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sufficient statistics of one stock, split by the refit at which each pair first becomes usable."""
    J = _n_blocks(len(y), cfg)
    XX, Xy, yy, cnt = np.zeros((J, K, K)), np.zeros((J, K)), np.zeros(J), np.zeros(J)
    Y = y[1:] - level[:-1]
    s = np.nonzero(np.isfinite(X[:-1, 0]) & np.isfinite(Y))[0]
    # the refit at t_j = min_sessions + j * refit_every may use pairs with target s+1 <= t_j - 1
    blk = np.maximum(-((cfg.panel_min_sessions - s - 2) // cfg.panel_refit_every), 0)
    for j in np.unique(blk[blk < J]):
        i = s[blk == j]
        A, b = X[i], Y[i]
        XX[j], Xy[j], yy[j], cnt[j] = A.T @ A, A.T @ b, b @ b, len(i)
    return XX, Xy, yy, cnt


def solve(stats: list, cfg: ModelConfig) -> PanelModel:
    """Add up the stocks' statistics and solve the expanding-window regression at every refit."""
    XX, Xy, yy, cnt = (np.cumsum(sum(st[i] for st in stats), axis=0) for i in range(4))
    J = len(cnt)
    coef, s2 = np.full((J, K), np.nan), np.full(J, np.nan)
    for j in range(J):
        if cnt[j] < cfg.panel_min_obs:
            continue
        b = np.linalg.solve(XX[j] + 1e-6 * cnt[j] * np.eye(K), Xy[j])
        coef[j] = b
        s2[j] = max((yy[j] - 2 * b @ Xy[j] + b @ XX[j] @ b) / cnt[j], 0.0)
    return PanelModel(cfg.panel_min_sessions, cfg.panel_refit_every, coef, s2, cnt)


def predict(X, y, level, pm: PanelModel, cfg: ModelConfig) -> np.ndarray:
    """Variance forecasts aligned to the target session."""
    n = len(y)
    F = np.full(n, np.nan)
    if not len(pm.coef):
        return F
    t = np.arange(pm.first_fit, n)
    j = (t - pm.first_fit) // pm.refit_every
    dev = np.einsum("ij,ij->i", X[t - 1], pm.coef[j])
    lf = np.full(n, np.nan)
    lf[t] = level[t - 1] + np.clip(dev, -4, 4)
    # smearing: the stock's own past mean of exp(residual), shrunk toward the pooled lognormal value
    e = np.exp(np.clip(y - lf, -4, 4))
    ok = np.isfinite(e)
    c, s = np.cumsum(ok), np.cumsum(np.where(ok, e, 0.0))
    prior = np.exp(0.5 * pm.resid_var[j])
    k = cfg.panel_smear_prior
    F[t] = np.exp(lf[t]) * (s[t - 1] + k * prior) / (c[t - 1] + k)
    return F


def forecast_universe(dailies: dict, calendar: pd.DatetimeIndex, mkt_daily: pd.DataFrame, cfg: ModelConfig):
    """In-memory version of what a run does across worker processes. Returns ({symbol: forecasts}, model)."""
    mrv, moc = market_arrays(mkt_daily, calendar)
    D = {s: features(d, calendar, mrv, moc, cfg) for s, d in dailies.items()}
    pm = solve([block_stats(*v, cfg) for v in D.values()], cfg)
    return {s: predict(*v, pm, cfg) for s, v in D.items()}, pm
