"""Minimal JSON API over the risk engine, for WSC's backend or order ticket to call.

GET  /api/snapshot                       the evening snapshot (instruments, statuses, limits)
GET  /api/risk?group=member              club book risk, grouped, plus limit checks
POST /api/risk      {positions, group_by}             risk for any book
POST /api/whatif    {trades, positions?}              before / after / new limit breaches / notes
POST /api/hedge     {instrument?, positions?}         size of the market hedge that minimises 1-day risk
POST /api/strategy-check {strategy, positions?}       GO / REDUCE / PAUSE with reasons
GET  /                                   the Risk tab prototype, if risk.html sits next to the snapshot

Read-only: no endpoint can place, change or block an order. Bind to localhost or a private network.

There is no login, so browsers are kept out by default: a page from another origin gets no CORS
permission, and when bound to localhost a request naming any other host is refused (otherwise any
website open on this machine could read the positions). A browser front end on another origin must be
named with --allow-origin.
"""
from __future__ import annotations

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .riskbook import RiskModel

MAX_BODY = 5_000_000
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def make_handler(snapshot_path: str, allow_origins: tuple = (), local_only: bool = True):
    state = {"mtime": None, "model": None}

    def model() -> RiskModel:
        try:
            m = os.path.getmtime(snapshot_path)
            if state["mtime"] != m:                    # pick up the new evening snapshot without a restart
                with open(snapshot_path) as fh:
                    state["model"] = RiskModel(json.load(fh))
                state["mtime"] = m
        except (OSError, ValueError, KeyError):
            if state["model"] is None:                 # caught mid-rewrite: keep serving the last good one
                raise
        return state["model"]

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(_clean(obj)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            origin = self.headers.get("Origin")
            if origin and origin in allow_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _refused(self) -> bool:
            host = urlparse("//" + (self.headers.get("Host") or "")).hostname
            if local_only and host not in LOOPBACK:
                self._send(403, {"error": "this API only answers requests addressed to localhost"})
                return True
            return False

        def log_message(self, fmt, *a):
            pass

        def do_OPTIONS(self):
            if not self._refused():
                self._send(204, b"", "text/plain")

        def do_GET(self):
            if self._refused():
                return
            u = urlparse(self.path)
            if u.path in ("/", "/risk.html"):
                p = os.path.join(os.path.dirname(os.path.abspath(snapshot_path)), "risk.html")
                if os.path.exists(p):
                    with open(p, "rb") as fh:
                        return self._send(200, fh.read(), "text/html; charset=utf-8")
                return self._send(404, {"error": "not found"})
            try:
                m = model()
                if u.path == "/api/snapshot":
                    return self._send(200, m.snap)
                if u.path == "/api/risk":
                    g = parse_qs(u.query).get("group", ["sector"])
                    r = m.book_risk(m.snap["positions"], group_by=g)
                    return self._send(200, {"risk": r, "limits": m.check_limits(r)})
            except (OSError, ValueError, KeyError) as e:
                return self._send(503, {"error": f"snapshot unavailable: {e}"})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if self._refused():
                return
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= MAX_BODY:
                    return self._send(413, {"error": "request body too large"})
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:                         # includes JSONDecodeError and a bad Content-Length
                return self._send(400, {"error": "invalid JSON"})
            if not isinstance(body, dict):
                return self._send(400, {"error": "the body must be a JSON object"})
            try:
                m = model()
            except (OSError, ValueError, KeyError) as e:
                return self._send(503, {"error": f"snapshot unavailable: {e}"})
            # an empty list is a real (empty) book; only a missing one means "the club"
            pos = m.snap["positions"] if body.get("positions") is None else body["positions"]
            try:
                if u.path == "/api/risk":
                    r = m.book_risk(pos, group_by=body.get("group_by") or ["sector"])
                    return self._send(200, {"risk": r, "limits": m.check_limits(r)})
                if u.path == "/api/whatif":
                    return self._send(200, m.what_if(pos, body.get("trades") or []))
                if u.path == "/api/hedge":
                    return self._send(200, m.hedge(pos, body.get("instrument")))
                if u.path == "/api/strategy-check":
                    return self._send(200, m.strategy_check(body.get("strategy") or {}, pos))
            except (KeyError, TypeError, ValueError, AttributeError) as e:
                return self._send(400, {"error": f"{type(e).__name__}: {e}"})
            return self._send(404, {"error": "not found"})

    return H


def serve(snapshot_path: str, host: str = "127.0.0.1", port: int = 8766, allow_origins: tuple = ()):
    print(f"risk API on http://{host}:{port}  (snapshot {snapshot_path})")
    ThreadingHTTPServer((host, port), make_handler(snapshot_path, allow_origins, host in LOOPBACK)).serve_forever()
