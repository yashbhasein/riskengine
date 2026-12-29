import numpy as np
import pandas as pd
import pytest

from volengine.riskhist import _tests, backtest_var, overnight_variance, stress_tests


def test_kupiec_accepts_five_percent_and_rejects_fifteen():
    rng = np.random.default_rng(0)
    ok = rng.random(2000) < 0.05
    bad = rng.random(2000) < 0.15
    assert _tests(ok)["kupiec_p"] > 0.05
    r = _tests(bad)
    assert r["kupiec_p"] < 0.01 and r["verdict"].startswith("too many")


def test_clustering_detected():
    e = np.zeros(1000, bool)
    for start in range(0, 1000, 100):
        e[start:start + 5] = True          # breaches arrive in runs of five
    assert _tests(e)["clustering_p"] < 0.01


# ------------------------------------------------------------------ regressions found in review (v0.5)
def _run_dir(tmp_path, n=400, symbols=("AAA", "BBB", "MKT")):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2022-01-03", periods=n, name="date")
    for d in ("forecasts", "cache_daily"):
        (tmp_path / d).mkdir()
    m = rng.normal(0, 0.008, n)
    for s in (*symbols, "_MARKET_EW"):
        oc, on = m + rng.normal(0, 0.006, n), rng.normal(0, 0.004, n)
        pd.DataFrame({"F_primary": 1e-4, "on_ret": on, "oc": oc}, index=idx).to_csv(tmp_path / "forecasts" / f"{s}.csv.gz")
        d = pd.DataFrame({"usable": True, "on_flag": False}, index=idx)
        if s != "_MARKET_EW":
            d["last_close"] = 100 * np.exp(np.cumsum(oc + on))
        d.to_csv(tmp_path / "cache_daily" / f"{s}.csv.gz")
    return str(tmp_path)


def test_backtest_works_for_one_and_two_stock_books(tmp_path):
    rd = _run_dir(tmp_path)
    for pos in ([{"symbol": "AAA", "quantity": 5}], [{"symbol": "AAA", "quantity": 5}, {"symbol": "BBB", "quantity": 5}]):
        assert backtest_var(rd, pos)["n_days"] > 200
    assert backtest_var(rd, [{"symbol": "NOPE", "quantity": 5}])["n_days"] == 0


def test_stress_percentages_keep_their_sign_and_scale(tmp_path):
    rd = _run_dir(tmp_path)
    shock = lambda pos, **k: next(s for s in stress_tests(rd, pos, **k) if s["name"].startswith("Market -5%"))
    s = shock([{"symbol": "AAA", "quantity": -5}], market="MKT")
    assert s["pnl"] > 0 and s["pnl_pct"] > 0
    h = shock([{"symbol": "AAA", "quantity": 5}, {"symbol": "BBB", "quantity": -5}], market="MKT")
    assert abs(h["pnl_pct"]) < 0.05
    assert "not in this run" in shock([{"symbol": "AAA", "quantity": 5}], market="NIFTYBEES")["note"]


def test_overnight_variance_rises_with_the_forecast_and_uses_only_past_gaps():
    n = 300
    on = pd.DataFrame({"A": np.full(n, 0.01)})
    f = pd.DataFrame({"A": np.full(n, 1e-4)})
    f.iloc[-1] = 4e-4
    v = overnight_variance(on, f)["A"]
    assert v.iloc[-2] == pytest.approx(1e-4) and v.iloc[-1] > 2 * v.iloc[-2]
    on2 = on.copy()
    on2.iloc[-1] = 0.2                                                # the gap of the session being forecast
    assert overnight_variance(on2, f)["A"].iloc[-1] == v.iloc[-1]


def test_saved_prices_are_used_only_while_newer_than_the_candles(tmp_path):
    import datetime as dt
    import json
    from volengine.riskbook import build_snapshot
    rd = _run_dir(tmp_path)
    for s in ("AAA", "BBB", "MKT", "_MARKET_EW"):
        p = tmp_path / "forecasts" / f"{s}.csv.gz"
        d = pd.read_csv(p)
        d.assign(rv=1e-4, status="NORMAL", reasons="", primary_model="PANEL", level_pct=50.0).to_csv(p, index=False)
    (tmp_path / "run_manifest.json").write_text(json.dumps({"calendar": {"last": "2024-01-10", "next_session": "2024-01-11"}}))
    pos = [{"symbol": "AAA", "quantity": 1, "price": 12345.0}]
    price = lambda at: build_snapshot(rd, "MKT", positions=pos, prices_at=at)["instruments"]["AAA"]["price"]
    assert price(dt.datetime(2024, 1, 10, 21, 0)) == 12345.0
    assert price(dt.datetime(2024, 1, 9, 21, 0)) != 12345.0
