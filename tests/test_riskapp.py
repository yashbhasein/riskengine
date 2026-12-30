"""The Risk tab page repeats the engine's maths in JavaScript: both must give the same numbers."""
import json
import re
import shutil
import subprocess

import pytest

from test_riskbook import _snap
from volengine.riskapp import build_html
from volengine.riskbook import DEFAULT_LIMITS, RiskModel

BOOKS = {"long": [("AAA", 100, "X"), ("BBB", 200, "Y")], "short": [("AAA", -100, "X")],
         "hedged": [("AAA", 100, "X"), ("BBB", -199, "X")],
         "shared": [("AAA", 100, "X"), ("AAA", 300, "Y"), ("BBB", 5, "Y")]}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the page's script")
@pytest.mark.parametrize("cal", [None, {"k95": 1.9, "es_mult": 2.6}])
def test_page_maths_equals_the_engine(tmp_path, cal):
    snap = {**_snap(), "limits": DEFAULT_LIMITS}
    if cal:
        snap["calibration"] = cal
    page = tmp_path / "risk.html"
    build_html(snap, str(page))
    js = max(re.findall(r"<script[^>]*>(.*?)</script>", page.read_text(encoding="utf-8"), re.S), key=len)
    (tmp_path / "page.js").write_text(js, encoding="utf-8")
    assert subprocess.run(["node", "--check", str(tmp_path / "page.js")]).returncode == 0
    maths = js[js.index("const sig=s=>"):js.index("function stratCheck")]
    head = js[js.index("const S="):js.index("const ST=")]
    books = {k: [{"symbol": s, "quantity": q, "member": m} for s, q, m in v] for k, v in BOOKS.items()}
    (tmp_path / "t.js").write_text(head + "const LIM=S.limits;\n" + maths + f"""
const out={{}};for(const [k,p] of Object.entries({json.dumps(books)})){{const r=bookRisk(p),h=hedge(p,'MKT');
out[k]={{r,h:[h.quantity,h.value,h.cut,h.after.var95],lim:checkLimits(r).map(l=>l.breach)}}}}
out.bad=hedge({json.dumps(books["long"])},'NOPE').error;console.log(JSON.stringify(out));""", encoding="utf-8")
    run = subprocess.run(["node", str(tmp_path / "t.js")], capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    got, m = json.loads(run.stdout), RiskModel(snap)
    assert got["bad"]
    for name, pos in books.items():
        r, j = m.book_risk(pos, ["member"]), got[name]["r"]
        for a, b in (("sd_1d", "sd"), ("var95", "var95"), ("var99", "var99"), ("var95_10d", "var10d"), ("es95", "es95"),
                     ("var95_pct", "var_pct"), ("beta", "beta"), ("vol_vs_market", "vs_mkt")):
            assert j[b] == pytest.approx(r[a]), (name, a)
        page_rows = {p["symbol"]: p for p in j["per"]}
        for p in r["positions"]:
            assert page_rows[p["symbol"]]["cvar"] == pytest.approx(p["component_var95"])
            assert page_rows[p["symbol"]]["mvar"] == pytest.approx(p["marginal_var95_per_1000"])
        for k, g in r["groups"]["member"].items():
            assert j["groups"]["member"][k]["risk_share"] == pytest.approx(g["risk_share"])
        assert got[name]["lim"] == [x["breach"] for x in m.check_limits(r)]
        h = m.hedge(pos)
        assert got[name]["h"] == pytest.approx([h["quantity"], h["value"], h["var_reduction_pct"], h["after"]["var95"]])


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the page's script")
def test_new_holdings_replace_the_saved_book_but_keep_its_tags(tmp_path):
    from volengine.riskapp import TEMPLATE
    fn = TEMPLATE[TEMPLATE.index("function startBook"):TEMPLATE.index("let POS=")]
    (tmp_path / "s.js").write_text(fn + """
const old=[{symbol:'A',quantity:1,member:'M'},{symbol:'SOLD',quantity:9}],now=[{symbol:'A',quantity:5},{symbol:'B',quantity:2}];
console.log(JSON.stringify([startBook(old,false,now),startBook(old,true,now),startBook(null,false,now)]))""", encoding="utf-8")
    new, same, first = json.loads(subprocess.run(["node", str(tmp_path / "s.js")], capture_output=True, text=True).stdout)
    assert new == [{"symbol": "A", "quantity": 5, "member": "M"}, {"symbol": "B", "quantity": 2}]
    assert [p["quantity"] for p in same] == [1, 9] and [p["quantity"] for p in first] == [5, 2]


def test_page_shows_the_version(tmp_path, monkeypatch):
    monkeypatch.setenv("RISKENGINE_VERSION", "abc1234<b>")
    out = tmp_path / "risk.html"
    build_html({}, str(out))
    assert "version abc1234b<" in out.read_text(encoding="utf-8")
