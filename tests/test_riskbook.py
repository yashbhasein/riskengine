import json
import math
import threading
import urllib.error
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


# ------------------------------------------------------------------ regressions found in review (v0.5)
def test_one_symbol_split_between_members_keeps_both():
    m = RiskModel(_snap())
    pos = [{"symbol": "AAA", "quantity": 100, "member": "X"}, {"symbol": "AAA", "quantity": 300, "member": "Y"}]
    r = m.book_risk(pos, group_by=["member"])
    g = r["groups"]["member"]
    assert g["X"]["value"] == pytest.approx(10000) and g["Y"]["value"] == pytest.approx(30000)
    assert g["X"]["risk_share"] == pytest.approx(0.25)
    assert r["positions"][0]["member"] == "Multiple"


def test_sector_limit_is_checked_whatever_the_grouping():
    m = RiskModel(_snap())
    for g in (["member"], "member"):
        r = m.book_risk([{"symbol": "AAA", "quantity": 10, "member": "X"}], group_by=g)
        assert set(r["groups"]) == {"member", "sector"}
        assert {l["id"]: l for l in m.check_limits(r)}["group_share"]["breach"]


def test_short_and_hedged_books_have_sensible_ratios():
    m = RiskModel(_snap())
    short = m.book_risk([{"symbol": "AAA", "quantity": -100}])
    assert short["beta"] == pytest.approx(-1.2) and short["positions"][0]["weight"] == pytest.approx(-1)
    hedged = m.book_risk([{"symbol": "AAA", "quantity": 100}, {"symbol": "BBB", "quantity": -199}])
    assert hedged["var95_pct"] < 5 and hedged["vol_vs_market"] < 3


def test_non_finite_quantity_is_rejected():
    m = RiskModel(_snap())
    with pytest.raises(ValueError):
        m.what_if(m.snap["positions"], [{"symbol": "AAA", "quantity": "nan"}])


def test_component_and_marginal_var():
    m = RiskModel(_snap())
    pos = m.snap["positions"]
    r = m.book_risk(pos)
    assert sum(p["component_var95"] for p in r["positions"]) == pytest.approx(r["var95"])
    p = next(p for p in r["positions"] if p["symbol"] == "AAA")
    bumped = m.book_risk(pos + [{"symbol": "AAA", "quantity": 0.1}])       # Rs 10 more of AAA
    assert (bumped["var95"] - r["var95"]) * 100 == pytest.approx(p["marginal_var95_per_1000"], rel=1e-3)
    assert r["var99"] > r["var95"] and r["var95_10d"] == pytest.approx(r["var95"] * math.sqrt(10))


def test_hedge_is_the_minimum_variance_amount():
    m = RiskModel(_snap())
    pos = m.snap["positions"]
    h = m.hedge(pos)
    assert h["instrument"] == "MKT" and h["quantity"] < 0 and h["var_reduction_pct"] > 0
    for k in (0.9, 1.1):
        other = m.book_risk(pos + [{"symbol": "MKT", "quantity": h["quantity"] * k}])
        assert other["sd_1d"] > h["after"]["sd_1d"]
    assert m.hedge([{"symbol": "MKT", "quantity": 10}])["after"]["var95"] == pytest.approx(0, abs=1e-6)


def test_api_keeps_other_sites_out_and_survives_bad_input(tmp_path):
    from http.server import ThreadingHTTPServer
    from volengine.riskapi import make_handler
    p = tmp_path / "snap.json"
    p.write_text(json.dumps(_snap()))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(str(p), ("http://wsc.local",)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None, **h):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=h)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.load(e), e.headers

    try:
        assert call("/api/risk", Origin="http://evil.example")[2].get("Access-Control-Allow-Origin") is None
        assert call("/api/risk", Origin="http://wsc.local")[2]["Access-Control-Allow-Origin"] == "http://wsc.local"
        assert call("/api/risk", Host="evil.example")[0] == 403
        assert call("/api/risk", {"positions": []})[1]["risk"]["n_positions"] == 0
        for bad in ([1], {"positions": [1]}, {"positions": [{"symbol": "AAA", "quantity": "nan"}]}):
            assert call("/api/risk", bad)[0] == 400
        assert call("/api/hedge", {})[1]["instrument"] == "MKT"
        p.write_text("{half a file")                                  # caught mid-rewrite
        assert call("/api/risk")[0] == 200
    finally:
        srv.shutdown()


def test_price_supplied_with_an_unmeasured_holding_still_counts_in_the_value():
    m = RiskModel(_snap())
    r = m.book_risk([{"symbol": "AAA", "quantity": 100}, {"symbol": "NEWCO", "quantity": 10, "price": 50.0}])
    assert r["uncovered"][0]["value"] == pytest.approx(500) and r["gross_value"] == pytest.approx(10500)
