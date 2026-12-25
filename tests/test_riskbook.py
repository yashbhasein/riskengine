import json
import math
import threading
import urllib.request

import numpy as np
import pytest

from volengine.riskbook import RiskModel


def _snap():
    syms = ["AAA", "BBB", "MKT"]
    inst = {
        "AAA": {"status": "NORMAL", "reasons": "", "model": "LOGHAR", "var_total": 0.0004, "vol_ann_pct": 31.7, "move_1sd_pct": 2.0,
                "beta": 1.2, "price": 100.0, "adv_value": 1e7, "hist_sessions": 900, "sector": "S1"},
        "BBB": {"status": "REVIEW", "reasons": "top 5%", "model": "EWMA", "var_total": 0.0001, "vol_ann_pct": 15.9, "move_1sd_pct": 1.0,
                "beta": 0.5, "price": 50.0, "adv_value": 1e6, "hist_sessions": 100, "sector": "S2"},
        "MKT": {"status": "NORMAL", "reasons": "", "model": "LOGHAR", "var_total": 0.0001, "vol_ann_pct": 15.9, "move_1sd_pct": 1.0,
                "beta": 1.0, "price": 10.0, "adv_value": 1e9, "hist_sessions": 900, "sector": "ETF"},
    }
    C = [[1, 0.5, 0.6], [0.5, 1, 0.4], [0.6, 0.4, 1]]
    return {"instruments": inst, "corr": {"symbols": syms, "matrix": C}, "market_symbol": "MKT",
            "positions": [{"symbol": "AAA", "quantity": 100, "member": "X"}, {"symbol": "BBB", "quantity": 200, "member": "Y"}],
            "limits": None}


def test_book_risk_matches_closed_form():
    m = RiskModel(_snap())
    r = m.book_risk(m.snap["positions"], group_by=("member", "sector"))
    v = np.array([10000.0, 10000.0])
    s = v * np.array([0.02, 0.01])
    C = np.array([[1, 0.5], [0.5, 1]])
    sd = math.sqrt(s @ C @ s)
    assert r["sd_1d"] == pytest.approx(sd)
    assert r["var95"] == pytest.approx(1.6449 * sd)
    assert sum(p["risk_share"] for p in r["positions"]) == pytest.approx(1.0)
    assert sum(g["risk_share"] for g in r["groups"]["member"].values()) == pytest.approx(1.0)
    assert r["beta"] == pytest.approx((10000 * 1.2 + 10000 * 0.5) / 20000)
    assert r["main_model_value_pct"] == pytest.approx(50.0)


def test_uncovered_positions_are_listed_not_guessed():
    m = RiskModel(_snap())
    r = m.book_risk([{"symbol": "AAA", "quantity": 10}, {"symbol": "ZZZ", "quantity": 5}])
    assert r["covered"] == 1 and r["uncovered"][0]["symbol"] == "ZZZ"


def test_what_if_and_limits():
    m = RiskModel(_snap())
    w = m.what_if(m.snap["positions"], [{"symbol": "BBB", "quantity": 1000}])
    assert w["after"]["var95"] > w["before"]["var95"]
    assert any("REVIEW" in n for n in w["notes"])
    assert any("history" in n for n in w["notes"])
    names = {l["id"]: l for l in w["limits_after"]}
    assert names["name_share"]["value"] > 0


def test_strategy_check_levels():
    m = RiskModel(_snap())
    assert m.strategy_check({"instruments": ["AAA"], "tolerance_pct": 5})["recommendation"] == "GO"
    assert m.strategy_check({"instruments": ["AAA"], "tolerance_pct": 2.5})["recommendation"] == "REDUCE"
    assert m.strategy_check({"instruments": ["AAA"], "tolerance_pct": 1.5})["recommendation"] == "PAUSE"
    assert m.strategy_check({"instruments": ["BBB"], "tolerance_pct": 5})["recommendation"] == "PAUSE"
    pos = [{"symbol": "AAA", "quantity": 100, "strategy": "S"}, {"symbol": "BBB", "quantity": 200}]
    res = m.strategy_check({"name": "S", "instruments": ["AAA"], "tolerance_pct": 5, "budget_pct": 50}, pos)
    assert res["recommendation"] == "PAUSE" and any("club risk" in r for r in res["reasons"])


def test_api_roundtrip(tmp_path):
    from http.server import ThreadingHTTPServer
    from volengine.riskapi import make_handler
    p = tmp_path / "snap.json"
    p.write_text(json.dumps(_snap()))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(str(p)))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    r = json.load(urllib.request.urlopen(base + "/api/risk?group=member"))
    assert r["risk"]["covered"] == 2
    req = urllib.request.Request(base + "/api/whatif", data=json.dumps({"trades": [{"symbol": "AAA", "quantity": -100}]}).encode(),
                                 headers={"Content-Type": "application/json"})
    w = json.load(urllib.request.urlopen(req))
    assert w["after"]["covered"] == 1
    srv.shutdown()
