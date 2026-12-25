"""Minimal JSON API over the risk engine, for WSC's backend or order ticket to call.

GET  /api/snapshot                       the evening snapshot (instruments, statuses, limits)
GET  /api/risk?group=member              club book risk, grouped, plus limit checks
POST /api/risk      {positions, group_by}             risk for any book
POST /api/whatif    {trades, positions?}              before / after / new limit breaches / notes
POST /api/strategy-check {strategy, positions?}       GO / REDUCE / PAUSE with reasons
GET  /                                   the Risk tab prototype, if risk.html sits next to the snapshot

Read-only: no endpoint can place, change or block an order. Bind to localhost or a private network.
"""
from __future__ import annotations

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .riskbook import RiskModel


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def make_handler(snapshot_path: str):
    state = {"mtime": None, "model": None}

    def model() -> RiskModel:
        m = os.path.getmtime(snapshot_path)
        if state["mtime"] != m:                        # pick up the new evening snapshot without a restart
            with open(snapshot_path) as fh:
                state["model"] = RiskModel(json.load(fh))
            state["mtime"] = m
        return state["model"]

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(_clean(obj)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *a):
            pass

        def do_OPTIONS(self):
            self._send(204, b"", "text/plain")

        def do_GET(self):
            u = urlparse(self.path)
            m = model()
            if u.path == "/api/snapshot":
                return self._send(200, m.snap)
            if u.path == "/api/risk":
                g = parse_qs(u.query).get("group", ["sector"])
                r = m.book_risk(m.snap["positions"], group_by=g)
                return self._send(200, {"risk": r, "limits": m.check_limits(r)})
            if u.path in ("/", "/risk.html"):
                p = os.path.join(os.path.dirname(os.path.abspath(snapshot_path)), "risk.html")
                if os.path.exists(p):
                    with open(p, "rb") as fh:
                        return self._send(200, fh.read(), "text/html; charset=utf-8")
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "invalid JSON"})
            m = model()
            pos = body.get("positions") or m.snap["positions"]
            try:
                if u.path == "/api/risk":
                    r = m.book_risk(pos, group_by=body.get("group_by") or ["sector"])
                    return self._send(200, {"risk": r, "limits": m.check_limits(r)})
                if u.path == "/api/whatif":
                    return self._send(200, m.what_if(pos, body.get("trades") or []))
                if u.path == "/api/strategy-check":
                    return self._send(200, m.strategy_check(body.get("strategy") or {}, pos))
            except (KeyError, TypeError, ValueError) as e:
                return self._send(400, {"error": str(e)})
            return self._send(404, {"error": "not found"})

    return H


def serve(snapshot_path: str, host: str = "127.0.0.1", port: int = 8766):
    print(f"risk API on http://{host}:{port}  (snapshot {snapshot_path})")
    ThreadingHTTPServer((host, port), make_handler(snapshot_path)).serve_forever()
