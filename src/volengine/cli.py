"""Command line interface: ``volengine <command> ...`` (or ``python -m volengine ...``)."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .config import EngineConfig


def _cfg(path):
    return EngineConfig.load(path) if path else EngineConfig()


def write_feed(run_dir: str, portfolio_dir: str | None = None) -> str:
    """Compact JSON for another system (e.g. the WSC terminal) to read: one entry per instrument."""
    import pandas as pd
    with open(os.path.join(run_dir, "run_manifest.json")) as fh:
        man = json.load(fh)
    latest = pd.read_csv(os.path.join(run_dir, "latest_status.csv"))
    items = []
    for r in latest.to_dict("records"):
        items.append({k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()})
    feed = {"schema": "volengine.feed.v1", "generated": man["created"], "code_hash": man["code_hash"],
            "config_hash": man["config_hash"], "for_session": man["calendar"]["next_session"],
            "advisory_only": True, "holdout_sealed": man["holdout_sealed"],
            "target": "next-session open-to-close realized variance (overnight excluded)", "instruments": items}
    if portfolio_dir and os.path.exists(os.path.join(portfolio_dir, "summary.json")):
        with open(os.path.join(portfolio_dir, "summary.json")) as fh:
            feed["portfolio"] = json.load(fh)
    out = os.path.join(run_dir, "wsc_feed.json")
    with open(out, "w") as fh:
        json.dump(feed, fh, indent=1, default=str)
    return out


def main(argv=None):
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)   # pandas deprecation chatter, not errors
    ap = argparse.ArgumentParser(prog="volengine", description="Next-session volatility forecasting engine + advisory risk filter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("run", help="full backtest + filter + dashboard on a folder of 5-minute CSVs")
    s.add_argument("--data", required=True, help="folder with one CSV per stock (e.g. nifty_500_5min)")
    s.add_argument("--out", required=True, help="new output folder for this run")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--symbols", help="comma-separated subset, e.g. INFY,SBIN")
    s.add_argument("--limit", type=int, help="only the first N files (smoke test)")
    s.add_argument("--config", help="JSON config file (see `volengine config`)")
    s.add_argument("--holdings", help="optional holdings CSV for the market-vs-portfolio view")
    s.add_argument("--history", type=int, default=250, help="sessions of history to embed in the dashboard")
    s.add_argument("--market-symbols", help="text/CSV file of symbols (one per line or a 'symbol' column) for the market proxy")
    s.add_argument("--market-instrument", help="use this instrument (e.g. NIFTY, the index) as the market; enables fast incremental reloads")
    s.add_argument("--unseal-holdout", action="store_true", help="use data on/after the holdout date (live use only)")

    p = sub.add_parser("portfolio", help="market vs portfolio risk for a holdings file, using an existing run")
    p.add_argument("--run", required=True)
    p.add_argument("--holdings", required=True)
    p.add_argument("--data", help="raw data folder (default: the one recorded in the run)")
    p.add_argument("--history", type=int, default=250)

    d = sub.add_parser("dashboard", help="rebuild the HTML dashboard of a run")
    d.add_argument("--run", required=True)
    d.add_argument("--portfolio", help="portfolio output folder inside the run")
    d.add_argument("--history", type=int, default=250)

    a = sub.add_parser("audit", help="look-ahead (future-shock) and holdout-seal tests on real files")
    a.add_argument("--data", required=True)
    a.add_argument("--symbols", help="comma-separated, default: first 2 files")
    a.add_argument("--cut", help="cut-off date for the future-shock test (default: 70%% through the data)")
    a.add_argument("--config")
    a.add_argument("--out", help="write the report to this JSON file")

    c = sub.add_parser("config", help="write the default configuration to a JSON file for editing")
    c.add_argument("--write", required=True)

    y = sub.add_parser("synth", help="generate SYNTHETIC test data (not market data)")
    y.add_argument("--out", required=True)
    y.add_argument("--stocks", type=int, default=12)

    lf = sub.add_parser("live-fetch", help="update a live candle folder from Upstox or Kotak Neo")
    lf.add_argument("--broker", choices=["upstox", "kotak"], required=True)
    lf.add_argument("--live-dir", required=True, help="folder for live candles (never the research folder)")
    lf.add_argument("--base-dir", help="research folder to seed the live folder from (first run only)")
    lf.add_argument("--symbols", help="comma-separated symbols (default: every file in --base-dir or --live-dir)")
    lf.add_argument("--history-start", default="2022-01-01", help="earliest date kept in the live folder")
    lf.add_argument("--to", help="last date to fetch, YYYY-MM-DD (default today)")
    lf.add_argument("--rate", type=float, default=3.0, help="requests per second")
    lf.add_argument("--upstox-instruments", help="local copy of NSE.json.gz (optional)")
    lf.add_argument("--kotak-map", help="CSV symbol,neosymbol (e.g. RELIANCE,nse_cm|2885)")
    lf.add_argument("--totp", help="Kotak TOTP (otherwise prompted)")
    lf.add_argument("--dry-run", action="store_true", help="fetch 3 symbols, write nothing, print what came back")

    lr = sub.add_parser("live-run", help="run the engine on the live folder and publish the feed for WSC")
    lr.add_argument("--live-dir", required=True)
    lr.add_argument("--runs-root", required=True, help="dated runs go here; the newest is copied to <runs-root>/latest")
    lr.add_argument("--config")
    lr.add_argument("--market-symbols")
    lr.add_argument("--market-instrument")
    lr.add_argument("--holdings")
    lr.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))

    sv = sub.add_parser("serve", help="serve wsc_feed.json and the dashboard over local HTTP for WSC")
    sv.add_argument("--dir", required=True, help="usually <runs-root>/latest")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--host", default="127.0.0.1")

    rsn = sub.add_parser("risk-snapshot", help="build the portfolio risk snapshot (and the Risk tab prototype) from a run")
    rsn.add_argument("--run", required=True)
    rsn.add_argument("--positions", required=True, help="CSV: symbol,quantity[,member,strategy,sector]")
    rsn.add_argument("--market", help="instrument used as the market (default: NIFTY if it is in the run, else NIFTYBEES)")
    rsn.add_argument("--limits", help="JSON list of limits (default: the proposed levels)")
    rsn.add_argument("--out", required=True, help="snapshot JSON path")
    rsn.add_argument("--html", help="also write the Risk tab prototype page here")
    rsn.add_argument("--no-history", action="store_true", help="skip the VaR backtest and stress tests")

    rap = sub.add_parser("risk-api", help="serve the risk engine as a JSON API for WSC")
    rap.add_argument("--snapshot", required=True)
    rap.add_argument("--port", type=int, default=8766)
    rap.add_argument("--host", default="127.0.0.1")
    rap.add_argument("--allow-origin", action="append", default=[], help="web origin allowed to call the API from a browser, e.g. http://localhost:3000 (repeatable)")

    hs = sub.add_parser("holdings-sync", help="update a snapshot's positions from the club's holdings feed (read-only)")
    hs.add_argument("--source", required=True, help="https address or file with the holdings (JSON or CSV); token from WSC_FEED_TOKEN")
    hs.add_argument("--snapshot", required=True, help="snapshot JSON to update (risk.html beside it is refreshed too)")
    hs.add_argument("--positions", help="also save the holdings to this CSV, for the next risk-snapshot")
    hs.add_argument("--every", type=float, help="repeat every N minutes until stopped (default: once)")

    args = ap.parse_args(argv)

    if args.cmd == "holdings-sync":
        import time
        from .holdings import sync_once
        while True:
            res = sync_once(args.source, args.snapshot, args.positions)
            print(f"[{time.strftime('%H:%M:%S')}] " + (", ".join(f"{k}: {v}" for k, v in res.items() if v not in ([], True))
                  if res["ok"] else f"kept the last good holdings: {res['error']}"), flush=True)
            if not args.every:
                return 0 if res["ok"] else 1
            time.sleep(max(args.every, 1.0) * 60)

    if args.cmd == "risk-snapshot":
        import pandas as pd
        from .riskbook import build_snapshot
        from .riskapp import build_html
        pos = pd.read_csv(args.positions)
        pos.columns = [c.strip().lower() for c in pos.columns]
        from .holdings import clean_symbol
        pos["symbol"] = pos["symbol"].map(clean_symbol)
        recs = [{k: v for k, v in r.items() if not (isinstance(v, float) and v != v)} for r in pos.to_dict("records")]
        sectors = {r["symbol"]: r["sector"] for r in recs if r.get("sector")}
        limits = json.load(open(args.limits)) if args.limits else None
        import datetime as _dt
        saved = _dt.datetime.fromtimestamp(os.path.getmtime(args.positions), _dt.timezone(_dt.timedelta(hours=5.5)))
        snap = build_snapshot(args.run, args.market, positions=recs, sectors=sectors, limits=limits,
                              prices_at=saved.replace(tzinfo=None))
        if not args.no_history:
            from .riskhist import backtest_var, stress_tests
            bt = backtest_var(args.run, recs)
            if bt.get("n_days", 0) >= 250:
                ser = bt.pop("series")
                snap["calibration"] = {"k95": bt["k95_full"], "es_mult": bt["es_mult"],
                                       "source": f"{bt['n_days']} sessions of today's book, {bt['first']} to {bt['last']}"}
                snap["backtest"] = {k: v for k, v in bt.items()}
                tail = ser.iloc[-500:]
                snap["backtest_series"] = [[str(d.date()), round(r.pnl), round(r.var_normal), round(float(r.var_cal) if r.var_cal == r.var_cal else r.var_normal)]
                                           for d, r in tail.iterrows()]
                print(f"VaR backtest: {bt['normal']['exceedances']}/{bt['normal']['days']} breaches "
                      f"({bt['normal']['rate']:.1%}, Kupiec p={bt['normal']['kupiec_p']}); calibrated k95={bt['k95_full']}, ES x{bt['es_mult']}")
            named = {"2024-06-04": "general election results day", "2025-04-07": "global tariff sell-off",
                     "2020-03-23": "COVID crash low", "2016-11-09": "demonetisation and US election"}
            snap["stress"] = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in sc.items()}
                              for sc in stress_tests(args.run, recs, market=snap["market_symbol"] if snap["market_symbol"] != "_MARKET_EW" else args.market, named=named)]
        for p in (args.out, args.html):
            if p:
                os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        tmp = args.out + ".tmp"                      # the API may be reading: swap the finished file in
        with open(tmp, "w") as fh:
            json.dump(snap, fh)
        os.replace(tmp, args.out)
        print(f"snapshot: {args.out} ({len(snap['instruments'])} instruments, {len(recs)} positions)")
        if args.html:
            print(f"risk tab: {build_html(snap, args.html)}")
        return 0

    if args.cmd == "risk-api":
        from .riskapi import serve
        serve(args.snapshot, args.host, args.port, tuple(args.allow_origin))
        return 0

    if args.cmd == "live-fetch":
        from . import live
        from .data import list_data_files, symbol_from_path
        if args.symbols:
            syms = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
        else:
            src_dir = args.base_dir or args.live_dir
            syms = [symbol_from_path(p) for p in list_data_files(src_dir)]
        if not syms:
            ap.error("no symbols: pass --symbols or --base-dir")
        if args.base_dir and not args.dry_run:
            seeded = live.bootstrap_from_research(args.base_dir, args.live_dir, args.history_start, syms)
            if seeded:
                print(f"seeded {len(seeded)} files from {args.base_dir} (rows from {args.history_start})")
        if args.broker == "upstox":
            inst = args.upstox_instruments or os.path.join(args.live_dir, "_upstox_NSE.json.gz")
            os.makedirs(args.live_dir, exist_ok=True)
            src = live.UpstoxSource(os.environ.get("UPSTOX_ACCESS_TOKEN", ""), args.rate, inst)
        else:
            m = None
            if args.kotak_map:
                import pandas as pd
                mm = pd.read_csv(args.kotak_map, dtype=str)
                m = dict(zip(mm.iloc[:, 0], mm.iloc[:, 1]))
            src = live.KotakSource(live.kotak_login(args.totp), m, rate_per_sec=min(args.rate, 2.0))
        import datetime as _dt
        end = _dt.date.fromisoformat(args.to) if args.to else None
        rep = live.update_folder(src, syms, args.live_dir, args.history_start, end, args.dry_run)
        print(rep.to_string(index=False) if args.dry_run else rep["status"].value_counts().to_string())
        bad = rep[rep["status"] == "error"]
        if len(bad):
            print(f"{len(bad)} symbols failed, e.g. {bad.iloc[0]['symbol']}: {bad.iloc[0]['message']}")
        return 0 if bad.empty else 2

    if args.cmd == "live-run":
        import datetime as _dt
        import shutil
        from .backtest import run
        from .dashboard import build
        cfg = _cfg(args.config)
        if args.market_symbols:
            import pandas as pd
            ms = pd.read_csv(args.market_symbols, header=None, dtype=str).iloc[:, 0].str.strip().str.upper()
            cfg.data.market_symbols = tuple(x for x in ms if x and x != "SYMBOL")
        if args.market_instrument:
            cfg.data.market_instrument = args.market_instrument.upper()
        out = os.path.join(args.runs_root, _dt.datetime.now().strftime("%Y-%m-%d_%H%M"))
        run(args.live_dir, out, cfg, workers=args.workers, unseal_holdout=True)
        pdir = None
        if args.holdings:
            from .portfolio import analyze
            pdir = analyze(out, args.holdings, args.live_dir)["out_dir"]
        build(out, pdir)
        write_feed(out, pdir)
        latest = os.path.join(args.runs_root, "latest")
        os.makedirs(latest, exist_ok=True)
        for f in ("wsc_feed.json", "dashboard.html", "latest_status.csv", "run_manifest.json"):
            shutil.copy(os.path.join(out, f), os.path.join(latest, f))
        with open(os.path.join(latest, "wsc_feed.json")) as fh:
            fd = json.load(fh)
        print(f"feed for session {fd['for_session']} -> {latest}")
        return 0

    if args.cmd == "serve":
        import functools
        import http.server

        class Handler(http.server.SimpleHTTPRequestHandler):
            def end_headers(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                super().end_headers()

        h = functools.partial(Handler, directory=args.dir)
        print(f"serving {args.dir} at http://{args.host}:{args.port}/wsc_feed.json")
        http.server.ThreadingHTTPServer((args.host, args.port), h).serve_forever()
        return 0

    if args.cmd == "config":
        with open(args.write, "w") as fh:
            json.dump(EngineConfig().to_dict(), fh, indent=2)
        print(f"wrote {args.write}")
        return 0

    if args.cmd == "synth":
        from .synthetic import generate_universe
        paths = generate_universe(args.out, n_stocks=args.stocks)
        print(f"wrote {len(paths)} synthetic files to {args.out}")
        return 0

    if args.cmd == "run":
        from .backtest import run
        from .dashboard import build
        cfg = _cfg(args.config)
        if args.market_symbols:
            import pandas as pd
            ms = pd.read_csv(args.market_symbols, header=None, dtype=str).iloc[:, 0].str.strip().str.upper()
            cfg.data.market_symbols = tuple(x for x in ms if x and x != "SYMBOL")
        if args.market_instrument:
            cfg.data.market_instrument = args.market_instrument.upper()
        syms = args.symbols.split(",") if args.symbols else None
        if os.path.exists(os.path.join(args.out, "run_manifest.json")):
            print(f"note: {args.out} already holds a run; cached measures are reused only if files, settings and code match")
        run(args.data, args.out, cfg, workers=args.workers, symbols=syms, limit=args.limit, unseal_holdout=args.unseal_holdout)
        pdir = None
        if args.holdings:
            from .portfolio import analyze
            pdir = analyze(args.out, args.holdings, args.data)["out_dir"]
        html = build(args.out, pdir, history=args.history)
        feed = write_feed(args.out, pdir)
        print(f"dashboard: {html}\nfeed:      {feed}")
        return 0

    if args.cmd == "portfolio":
        from .dashboard import build
        from .portfolio import analyze
        res = analyze(args.run, args.holdings, args.data)
        html = build(args.run, res["out_dir"], history=args.history)
        feed = write_feed(args.run, res["out_dir"])
        sm = res["summary"]
        print(f"portfolio status for {sm['for_session']}: {sm['portfolio_status']} - {sm['portfolio_reasons']}")
        print(f"dashboard: {html}\nfeed:      {feed}")
        return 0

    if args.cmd == "dashboard":
        from .dashboard import build
        print(build(args.run, args.portfolio, history=args.history))
        return 0

    if args.cmd == "audit":
        from .audit import future_shock_test, holdout_seal_test
        from .data import list_data_files, symbol_from_path
        cfg = _cfg(args.config)
        files = list_data_files(args.data)
        if args.symbols:
            want = {x.upper() for x in args.symbols.split(",")}
            files = [f for f in files if symbol_from_path(f) in want]
        else:
            files = files[:2]
        report = []
        for f in files:
            fs = future_shock_test(f, cfg, args.cut)
            hs = holdout_seal_test(f, cfg)
            report.append({"file": f, "future_shock": fs, "holdout_seal": hs})
            print(f"{symbol_from_path(f)}: future-shock {'PASS' if fs['passed'] else 'FAIL'} "
                  f"(max diff {fs['max_abs_diff_before_cut']}, cut {fs['cut']}); holdout seal {'PASS' if hs['passed'] else 'FAIL'}")
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(report, fh, indent=2, default=str)
        return 0 if all(r["future_shock"]["passed"] and r["holdout_seal"]["passed"] for r in report) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
