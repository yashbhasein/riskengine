import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_riskbook import _snap
from volengine.holdings import FeedError, normalise, read_source, sync_once
from volengine.riskbook import RiskModel


@pytest.fixture
def snap(tmp_path):
    p = tmp_path / "snapshot.json"
    p.write_text(json.dumps(_snap()))
    return p


def _feed(tmp_path, obj):
    f = tmp_path / "feed.json"
    f.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return str(f)


def test_field_names_and_number_styles():
    kotak = {"data": [{"displaySymbol": "IDEA-EQ", "averagePrice": 9.5, "quantity": 35, "closingPrice": 9.36, "symbol": "IDEA"}]}
    assert normalise(kotak) == [{"symbol": "IDEA", "quantity": 35, "price": 9.36, "avg_price": 9.5}]
    assert normalise([{"Symbol": "TESTINV-IV", "QTY": "1,450", "LTP": "₹2,050.50", "Sector": "REITs"}]) == [
        {"symbol": "TESTINV", "quantity": 1450, "price": 2050.5, "sector": "REITs"}]


def test_sync_updates_added_sold_changed_and_prices(tmp_path, snap):
    src = _feed(tmp_path, [{"symbol": "AAA-EQ", "qty": 7, "ltp": 123.0}, {"symbol": "NEWCO-EQ", "qty": 10, "ltp": 50}])
    out = tmp_path / "positions.csv"
    before = {p["symbol"] for p in json.loads(snap.read_text())["positions"]}
    r = sync_once(src, str(snap), str(out))
    assert r["ok"] and r["added"] == ["NEWCO"] and r["unmeasured"] == ["NEWCO"] and r["changed"] == ["AAA"]
    assert set(r["sold"]) == before - {"AAA"}
    s = json.loads(snap.read_text())
    assert s["holdings_sync"]["ok"] and s["holdings_sync"]["history_differs"]
    risk = RiskModel(s).book_risk(s["positions"])
    assert risk["gross_value"] == pytest.approx(7 * 123 + 500)
    assert read_source(str(out)) == s["positions"]                    # the evening rebuild reads the same book


@pytest.mark.parametrize("bad", ["[]", "{}", "<html>Sign in</html>", "{half", [{"symbol": "AAA"}], [{"symbol": "AAA", "qty": "n/a"}],
                                 [{"symbol": "AAA", "qty": 5}, {"symbol": "BBB", "qty": "nan"}], [{"symbol": "AAA", "qty": 0}], [3]])
def test_a_bad_feed_keeps_the_last_good_holdings(tmp_path, snap, bad):
    good = json.loads(snap.read_text())["positions"]
    out = tmp_path / "positions.csv"
    r = sync_once(_feed(tmp_path, bad), str(snap), str(out))
    s = json.loads(snap.read_text())
    assert not r["ok"] and s["positions"] == good and s["holdings_sync"]["error"] and not out.exists()


def test_web_feed_sends_the_token_but_never_follows_a_redirect(monkeypatch):
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.path == "/moved":
                self.send_response(302)
                self.send_header("Location", "/login")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'[{"symbol":"AAA","qty":1}]')

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setenv("WSC_FEED_TOKEN", "t")
    try:
        assert read_source(base + "/ok")[0]["symbol"] == "AAA"
        with pytest.raises(FeedError, match="302"):
            read_source(base + "/moved")
    finally:
        srv.shutdown()
    assert seen == [("/ok", "Bearer t"), ("/moved", "Bearer t")]
    with pytest.raises(FeedError, match="https"):
        read_source("http://example.com/feed")


def test_a_saved_investor_relations_page_is_read(tmp_path):
    row = ('<tr><td><b>{}</b> <span class="muted">nse_cm</span><div>Some Company Ltd</div></td><td>Oil, Gas &amp; Fuels</td><td>Gas</td>'
           '<td class="num">{}</td><td>1,500.25</td><td>1,620.50</td><td>₹16,205</td><td>5.6%</td></tr>')
    head = "".join(f"<th>{h}</th>" for h in ("Symbol", "Sector", "Industry", "Qty", "Avg", "LTP", "Value", "Weight"))
    page = ("<!DOCTYPE html><html><body><table><tr><th>Ex-date</th><th>Stock</th></tr></table><table><thead><tr>" + head
            + "</tr></thead><tbody>" + row.format("INFY-EQ", 10) + row.format("TESTINV-IV", "1,450") + "</tbody></table></body></html>")
    got = read_source(_feed(tmp_path, page))
    assert got[0] == {"symbol": "INFY", "quantity": 10, "price": 1620.5, "avg_price": 1500.25, "sector": "Oil, Gas & Fuels"}
    assert [(p["symbol"], p["quantity"]) for p in got] == [("INFY", 10), ("TESTINV", 1450)]
    with pytest.raises(FeedError, match="incomplete"):
        read_source(_feed(tmp_path, page.replace("<td>5.6%</td></tr></tbody>", "</tr></tbody>").replace("<td>₹16,205</td><td>5.6%</td></tr></tbody>", "</tr></tbody>")))
