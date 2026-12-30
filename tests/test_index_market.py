"""The NIFTY index is the market; NIFTYBEES keeps its own price but takes its volatility from the index."""
import gzip
import json
import os

import numpy as np
import pandas as pd
import pytest

from volengine import live
from volengine.backtest import run
from volengine.config import EngineConfig, risk_source
from volengine.data import load_stock
from volengine.riskbook import RiskModel, build_snapshot
from volengine.riskhist import backtest_var, stress_tests
from volengine.synthetic import generate_universe


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Synthetic stocks plus an index and its fund: same path, but the fund's first trade is 5% off one day in five."""
    d = tmp_path_factory.mktemp("index")
    generate_universe(str(d), n_stocks=5, start="2022-01-01", end="2024-12-31", seed=9)
    ix = pd.read_csv(d / "SYN000.csv", dtype={"date": str})
    os.remove(d / "SYN000.csv")
    ix.assign(volume=0).to_csv(d / "NIFTY.csv", index=False)
    fund = ix.copy()
    first = fund.index[fund["date"].str[11:16] == "09:15"][::5]
    fund.loc[first, "open"] *= 1.05
    fund.to_csv(d / "NIFTYBEES.csv", index=False)
    return d


def _run(folder, out):
    cfg = EngineConfig()
    cfg.data.market_instrument = "NIFTY"
    run(str(folder), str(out), cfg, workers=1)
    return str(out)


@pytest.fixture(scope="module")
def run_dir(folder, tmp_path_factory):
    return _run(folder, tmp_path_factory.mktemp("run"))


def test_index_days_survive_zero_volume_but_a_stock_with_no_trades_does_not(folder, tmp_path):
    cfg = EngineConfig().data
    assert load_stock(str(folder / "NIFTY.csv"), cfg)[0]["usable"].sum() > 500
    pd.read_csv(folder / "NIFTY.csv", dtype=str).to_csv(tmp_path / "ABC.csv", index=False)
    assert load_stock(str(tmp_path / "ABC.csv"), cfg)[0]["usable"].sum() == 0


def test_fund_uses_index_volatility_and_its_own_price(run_dir):
    snap = build_snapshot(run_dir, positions=[{"symbol": "NIFTYBEES", "quantity": 100}])
    ix, fund = snap["instruments"]["NIFTY"], snap["instruments"]["NIFTYBEES"]
    assert snap["market_symbol"] == "NIFTY" and snap["hedge_symbol"] == "NIFTYBEES"
    assert fund["var_total"] == ix["var_total"] and fund["risk_from"] == "NIFTY"
    assert fund["price"] > 0 and ix["price"] is None
    own = pd.read_csv(os.path.join(run_dir, "forecasts", "NIFTYBEES.csv.gz"))["F_primary"].iloc[-1]
    assert own > 1.5 * fund["var_intraday"]                       # what the fund's own bars would have said
    r = RiskModel(snap).book_risk(snap["positions"])
    assert r["vol_vs_market"] == pytest.approx(1.0) and r["market_share"] == pytest.approx(1.0)


def test_hedge_is_the_fund_never_the_index(run_dir):
    m = RiskModel(build_snapshot(run_dir))
    h = m.hedge([{"symbol": "SYN001", "quantity": 100}])
    assert h["instrument"] == "NIFTYBEES" and h["quantity"] < 0
    with pytest.raises(ValueError):
        m.hedge([{"symbol": "SYN001", "quantity": 100}], "NIFTY")


def test_history_uses_the_same_rule(run_dir):
    bt = backtest_var(run_dir, [{"symbol": "NIFTYBEES", "quantity": 100}])
    assert 0.03 < bt["normal"]["rate"] < 0.08                     # far below 5% on the fund's own bars
    assert stress_tests(run_dir, [{"symbol": "NIFTYBEES", "quantity": 5}])


def test_index_is_not_scored_as_a_stock(run_dir):
    assert "NIFTY" not in set(pd.read_csv(os.path.join(run_dir, "coverage.csv"))["symbol"])
    assert "F_PANEL" not in pd.read_csv(os.path.join(run_dir, "forecasts", "NIFTY.csv.gz"), nrows=1)


def test_late_index_falls_back_to_the_fund(folder, tmp_path):
    d = tmp_path / "late"
    d.mkdir()
    for f in os.listdir(folder):
        if f.endswith(".csv"):
            t = pd.read_csv(folder / f, dtype=str)
            if f == "NIFTY.csv":
                t = t[t["date"].str[:10] < t["date"].str[:10].max()]
            t.to_csv(d / f, index=False)
    snap = build_snapshot(_run(d, tmp_path / "run"))
    assert snap["market_symbol"] == "NIFTYBEES" and snap["instruments"]["NIFTYBEES"]["var_total"] > 0
    assert snap["instruments"]["NIFTYBEES"]["risk_from"] == "NIFTYBEES"
    assert any("NIFTY has no forecast" in n for n in snap["notes"])


def test_without_the_index_nothing_changes():
    assert risk_source("NIFTYBEES", {"NIFTYBEES", "INFY"}) == "NIFTYBEES"
    assert risk_source("INFY", {"NIFTY", "INFY"}) == "INFY"


def test_upstox_finds_the_index():
    items = [{"segment": "NSE_INDEX", "instrument_type": "INDEX", "trading_symbol": "NIFTY", "instrument_key": "NSE_INDEX|Nifty 50"},
             {"segment": "NSE_INDEX", "instrument_type": "INDEX", "trading_symbol": "OTHER", "instrument_key": "NSE_INDEX|Other"},
             {"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "ABC", "instrument_key": "NSE_EQ|X"}]
    src = live.UpstoxSource("T", rate_per_sec=1000, opener=lambda req: gzip.compress(json.dumps(items).encode()))
    assert src.instrument_keys() == {"NIFTY": "NSE_INDEX|Nifty 50", "ABC": "NSE_EQ|X"}
