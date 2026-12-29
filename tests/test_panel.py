import numpy as np
import pandas as pd
import pytest

from volengine import panel
from volengine.config import EngineConfig, ModelConfig
from volengine.models import ModelDiagnostics, fit_garch, forecast_all
from volengine.risk_filter import apply_filter, qlike

CFG = ModelConfig(panel_min_sessions=150, panel_min_obs=200)


def _universe(n_stocks=8, n=700, seed=0, late=None):
    """Stocks sharing a persistent market volatility factor, with every measure the bars would give."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=n)
    f = np.zeros(n)
    for t in range(1, n):
        f[t] = 0.97 * f[t - 1] + 0.12 * rng.standard_normal()
    out = {}
    for i in range(n_stocks):
        g = np.zeros(n)
        for t in range(1, n):
            g[t] = 0.9 * g[t - 1] + 0.15 * rng.standard_normal()
        true = np.exp(-9 + 0.3 * i / n_stocks + f + g)
        rv = true * np.exp(0.35 * rng.standard_normal(n) - 0.06)
        d = pd.DataFrame({"rv": rv, "oc_ret": np.sqrt(true) * rng.standard_normal(n), "on_ret": 0.005 * rng.standard_normal(n),
                          "jump": 0.1 * rv, "rs_neg": rv * rng.uniform(0.3, 0.7, n), "rq": rv ** 2 * 1.5,
                          "rv_sub": true * np.exp(0.2 * rng.standard_normal(n)), "range_var": rv, "park_var": rv,
                          "rv_last": 0.16 * rv, "rv_first": 0.3 * rv, "value": 1e6, "usable": True}, index=cal)
        out[f"S{i}"] = d.iloc[late:] if (late and i == 0) else d
    mkt = pd.DataFrame({"rv": np.exp(-10 + f), "oc_ret": 0.003 * rng.standard_normal(n), "usable": True}, index=cal)
    return out, cal, mkt


def test_block_accumulation_equals_direct_least_squares():
    U, cal, mkt = _universe()
    _, pm = panel.forecast_universe(U, cal, mkt, CFG)
    j = 10
    t = CFG.panel_min_sessions + j * CFG.panel_refit_every          # this fit may use targets up to t-1
    mrv, moc = panel.market_arrays(mkt, cal)
    A, b = [], []
    for d in U.values():
        X, y, lv = panel.features(d, cal, mrv, moc, CFG)
        s = np.arange(t - 1)                                          # pairs s -> s+1 <= t-1
        Y = y[s + 1] - lv[s]
        ok = np.isfinite(X[s, 0]) & np.isfinite(Y)
        A.append(X[s][ok]); b.append(Y[ok])
    A, b = np.vstack(A), np.concatenate(b)
    want = np.linalg.solve(A.T @ A + 1e-6 * len(b) * np.eye(panel.K), A.T @ b)
    assert pm.n_obs[j] == len(b)
    np.testing.assert_allclose(pm.coef[j], want, rtol=1e-6, atol=1e-9)
    assert pm.resid_var[j] == pytest.approx(np.mean((b - A @ want) ** 2), rel=1e-6)


@pytest.mark.parametrize("cut", [400, 401, 415])
def test_no_lookahead_when_every_stock_and_the_market_are_shocked(cut):
    U, cal, mkt = _universe()
    base, _ = panel.forecast_universe(U, cal, mkt, CFG)
    U2 = {s: d.copy() for s, d in U.items()}
    mkt2 = mkt.copy()
    num = [c for c in U["S0"].columns if c != "usable"]
    for d in U2.values():
        d.loc[d.index[cut + 1:], num] *= 50.0
    mkt2.loc[mkt2.index[cut + 1:], ["rv", "oc_ret"]] *= 50.0
    shocked, _ = panel.forecast_universe(U2, cal, mkt2, CFG)
    for s in U:                                                       # target cut+1 is forecast from data through cut
        np.testing.assert_array_equal(base[s][: cut + 2], shocked[s][: cut + 2])
        assert not np.allclose(base[s][cut + 2:], shocked[s][cut + 2:])


def test_pooled_model_beats_loghar_and_is_calibrated_when_stocks_share_dynamics():
    U, cal, mkt = _universe(n_stocks=12, n=900, seed=3)
    F, _ = panel.forecast_universe(U, cal, mkt, CFG)
    d = []
    for s, u in U.items():
        rv = u["rv"].to_numpy()
        lh = forecast_all(rv, u["oc_ret"].to_numpy(), ModelConfig(models=("LOGHAR",)))[0]["LOGHAR"]
        ok = np.isfinite(F[s]) & np.isfinite(lh)
        d.append(np.mean(qlike(rv[ok], F[s][ok]) - qlike(rv[ok], lh[ok])))
        assert rv[ok].mean() / F[s][ok].mean() == pytest.approx(1.0, abs=0.2)
    assert np.mean(d) < 0


def test_new_listing_is_forecast_long_before_the_per_stock_models():
    U, cal, mkt = _universe(late=400)
    F, _ = panel.forecast_universe(U, cal, mkt, CFG)
    first = int(np.nonzero(np.isfinite(F["S0"]))[0][0])
    assert 400 + 55 <= first <= 400 + 70
    rv = U["S0"]["rv"].reindex(cal).to_numpy()
    lh = forecast_all(rv, rv * 0, ModelConfig(models=("LOGHAR",)))[0]["LOGHAR"]
    assert int(np.nonzero(np.isfinite(lh))[0][0]) > first + 150


def test_missing_optional_measures_do_not_block_the_forecast():
    U, cal, mkt = _universe()
    U = {s: d.drop(columns=["value", "range_var", "park_var", "rs_neg"]) for s, d in U.items()}
    F, _ = panel.forecast_universe(U, cal, mkt, CFG)
    assert np.isfinite(F["S1"][200:]).all()


def test_no_forecast_after_a_missing_session():
    U, cal, mkt = _universe()
    U["S2"].loc[cal[500], "usable"] = False
    F, _ = panel.forecast_universe(U, cal, mkt, CFG)
    assert np.isnan(F["S2"][501]) and np.isfinite(F["S1"][501])


def test_garch_warm_start_reaches_the_same_optimum():
    rng = np.random.default_rng(5)
    r, s2 = np.zeros(1200), 1e-4
    for t in range(1200):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = 2e-6 + 0.08 * r[t] ** 2 + 0.9 * s2
    cold = fit_garch(r)
    warm = fit_garch(r, start=(0.12, 0.8))
    np.testing.assert_allclose(warm, cold, rtol=0.02, atol=1e-3)


def test_forecast_range_covers_about_the_stated_share():
    rng = np.random.default_rng(1)
    n = 3000
    fc = np.exp(-9 + 0.3 * np.sin(np.arange(n) / 50))
    fr = pd.DataFrame({"rv": fc * np.exp(0.5 * rng.standard_normal(n)), "jump": 0.0, "F_LOGHAR": fc, "F_EWMA": fc},
                      index=pd.bdate_range("2010-01-01", periods=n))
    out = apply_filter(fr, ModelConfig(), EngineConfig().filter)
    vol = np.sqrt(fr["rv"] * 252) * 100
    ok = out["vol_low_pct"].notna()
    assert ((vol >= out["vol_low_pct"]) & (vol <= out["vol_high_pct"]))[ok].mean() == pytest.approx(0.80, abs=0.03)
    assert (out["primary_model"] == "LOGHAR").all()                   # single series: no PANEL, and no "fallback" flag
    assert not out["reasons"].str.contains("fallback").any()
