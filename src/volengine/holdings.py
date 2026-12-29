"""Keep the risk snapshot's positions in step with the club's live holdings. Read-only: nothing is ever sent.

The source is a JSON or CSV holdings feed (https address or file), or a saved copy of WSC's Investor
Relations page. Every fetch is checked before use.
If one fails, or comes back empty or malformed, the last good holdings stay and the failure is recorded.
An access token, if the feed needs one, is read from WSC_FEED_TOKEN and never written to disk or printed.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import re
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Optional
from urllib.parse import urlparse

from .riskbook import apply_positions

LOOPBACK = ("127.0.0.1", "localhost", "::1")
MAX_BYTES = 5_000_000
# our name -> names used by feeds (compared in lower case without spaces or underscores)
FIELDS = {"symbol": ("symbol", "tradingsymbol", "displaysymbol", "stock", "ticker"),
          "quantity": ("quantity", "qty", "sharesheld"),
          "price": ("ltp", "price", "lastprice", "lasttradedprice", "closingprice"),
          "avg_price": ("avgprice", "averageprice", "avg", "avgcost"),
          "sector": ("sector",), "member": ("member",), "strategy": ("strategy",)}


class FeedError(ValueError):
    pass


def clean_symbol(s) -> str:
    return re.sub(r"-(EQ|BE|BZ|SM|ST|IV|RR)$", "", str(s).strip().upper())


def _number(v, what: str) -> float:
    try:
        x = float(str(v).replace(",", "").replace("₹", "").replace("−", "-").strip())
    except ValueError:
        x = math.nan
    if not math.isfinite(x):
        raise FeedError(f"{what} is not a number")
    return x


def normalise(rows) -> list[dict]:
    """Feed rows -> [{symbol, quantity, price?, avg_price?, sector?, ...}]. One bad row rejects the whole feed:
    a partly read book would understate the risk."""
    if isinstance(rows, dict):
        rows = next((rows[k] for k in ("holdings", "positions", "data") if isinstance(rows.get(k), list)), None)
    if not isinstance(rows, list) or not rows:
        raise FeedError("the feed has no holdings")
    out = []
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            raise FeedError(f"row {i} is not a holding")
        low = {re.sub(r"[\s_]", "", str(k).lower()): v for k, v in r.items()}
        got = {}
        for name, names in FIELDS.items():
            v = next((low[n] for n in names if low.get(n) not in (None, "")), None)
            if v is not None:
                got[name] = v
        if "symbol" not in got or "quantity" not in got:
            raise FeedError(f"row {i} has no symbol or quantity")
        got["symbol"] = clean_symbol(got["symbol"])
        for k in ("quantity", "price", "avg_price"):
            if k in got:
                got[k] = _number(got[k], f"{got['symbol']}: {k}")
        if got.get("price", 1) <= 0:
            got.pop("price")                          # not traded yet: fall back to the last candle
        if got["quantity"]:
            out.append(got)
    if not out:
        raise FeedError("every holding in the feed has quantity 0")
    return out


class _Tables(HTMLParser):
    """Every table of a page as a list of rows of cell texts."""

    def __init__(self):
        super().__init__()
        self.tables, self.cell = [], None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th") and self.tables and self.tables[-1]:
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.tables[-1][-1].append(" ".join(" ".join(self.cell).split()))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def _page_rows(text: str) -> list[dict]:
    p = _Tables()
    p.feed(text)
    for t in p.tables:
        head = [h.lower() for h in t[0]] if t else []
        if "symbol" in head and "qty" in head:
            rows = [r for r in t[1:] if r]
            if any(len(r) != len(head) for r in rows):
                raise FeedError("the page's holdings table is incomplete")
            i = head.index("symbol")                  # the cell also shows the exchange and the company's name
            return [dict(zip(head, r)) | {"symbol": (r[i].split() or [""])[0]} for r in rows]
    raise FeedError("the feed returned a web page without a holdings table (probably the login page)")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):              # a redirect is usually a login page, and must not get the token
        return None


def read_source(source: str) -> list[dict]:
    if re.match(r"https?://", source, re.I):
        u = urlparse(source)
        if u.scheme.lower() != "https" and u.hostname not in LOOPBACK:
            raise FeedError("the feed address must start with https://")
        req = urllib.request.Request(source, headers={"Accept": "application/json", "User-Agent": "volengine"})
        token = os.environ.get("WSC_FEED_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.build_opener(_NoRedirect).open(req, timeout=20) as r:
                raw = r.read(MAX_BYTES + 1)
        except urllib.error.HTTPError as e:
            hint = " (sign-in or token needed)" if e.code in (301, 302, 303, 307, 308, 401, 403) else ""
            raise FeedError(f"the feed answered {e.code}{hint}") from None
        except OSError as e:
            raise FeedError(f"the feed could not be reached: {getattr(e, 'reason', e)}") from None
    else:
        try:
            with open(source, "rb") as fh:
                raw = fh.read(MAX_BYTES + 1)
        except OSError as e:
            raise FeedError(f"the holdings file could not be read: {e.strerror}") from None
    if len(raw) > MAX_BYTES:
        raise FeedError("the feed is too large")
    try:
        text = raw.decode("utf-8-sig").strip()
        if text[:1] in "[{":
            return normalise(json.loads(text))
    except ValueError as e:
        raise e if isinstance(e, FeedError) else FeedError("the feed is not valid JSON") from None
    if text.startswith("<"):
        return normalise(_page_rows(text))
    return normalise(list(csv.DictReader(io.StringIO(text))))


def _replace(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _quantities(pos) -> dict:
    q = {}
    for p in pos or []:
        s = clean_symbol(p["symbol"])
        q[s] = q.get(s, 0.0) + float(p["quantity"])
    return q


def sync_once(source: str, snapshot_path: str, positions_path: Optional[str] = None) -> dict:
    """One fetch. Returns what happened; a failed fetch changes nothing but the recorded status."""
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with open(snapshot_path, encoding="utf-8") as fh:
        snap = json.load(fh)
    status = dict(snap.get("holdings_sync") or {})
    try:
        pos = read_source(source)
    except FeedError as e:
        status.update(ok=False, tried=now, error=str(e))
        res = {"ok": False, "error": str(e)}
    else:
        old, new = _quantities(snap["positions"]), _quantities(pos)
        # the VaR history was computed for the book the snapshot was built with
        book = snap.setdefault("history_book", old)
        apply_positions(snap, pos)
        status = {"ok": True, "tried": now, "synced": now, "history_differs": new != book}
        res = {"ok": True, "holdings": len(new), "added": sorted(set(new) - set(old)), "sold": sorted(set(old) - set(new)),
               "changed": sorted(s for s in new if s in old and new[s] != old[s]),
               "unmeasured": sorted(s for s in new if (snap["instruments"].get(s) or {}).get("var_total") is None)}
        if positions_path:                            # the evening rebuild starts from the same book
            cols = [c for c in FIELDS if any(c in p for p in pos)]
            buf = io.StringIO()
            w = csv.DictWriter(buf, cols, lineterminator="\n")
            w.writeheader()
            w.writerows(pos)
            _replace(positions_path, buf.getvalue())
    snap["holdings_sync"] = status
    _replace(snapshot_path, json.dumps(snap))
    page = os.path.join(os.path.dirname(os.path.abspath(snapshot_path)), "risk.html")
    if os.path.exists(page):
        from .riskapp import build_html
        build_html(snap, page + ".tmp")
        os.replace(page + ".tmp", page)
    return res
