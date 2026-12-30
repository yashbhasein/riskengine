"""Orchestrates a full run: load -> measures -> calendar -> forecasts -> filter -> evaluation."""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import __version__
from .config import BARS_PER_SESSION, INDICES, EngineConfig
from .data import (NeedFullReload, file_fingerprint, head_hash, list_data_files, load_stock,
                   load_stock_incremental, symbol_from_path)
from . import panel
from .evaluate import summarise
from .models import forecast_all
from .risk_filter import apply_filter

MARKET = "_MARKET_EW"


def code_hash(only: tuple | None = None) -> str:
    here = os.path.dirname(__file__)
    h = hashlib.sha256()
    for f in sorted(os.listdir(here)):
        if f.endswith(".py") and (only is None or f in only):
            with open(os.path.join(here, f), "rb") as fh:
                h.update(f.encode() + fh.read())
    return h.hexdigest()[:16]


def _log(msg: str) -> None:
    print(f"[{_dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------------------- pass 1
def _pass1(args):
    path, cfg_dict, cache_dir, key = args[:4]
    mode = args[4] if len(args) > 4 else None          # None = full read, or (start_byte, key_base, head, size)
    cfg = EngineConfig.from_dict(cfg_dict)
    sym = symbol_from_path(path)
    cpath = os.path.join(cache_dir, f"{sym}.csv.gz")
    mpath = os.path.join(cache_dir, f"{sym}.meta.json")
    use_proxy = not cfg.data.market_instrument
    try:
        daily = None
        if mode is not None and mode[0]:
            try:
                with open(mpath) as fh:
                    old = json.load(fh)
                cached = pd.read_csv(cpath, index_col="date", parse_dates=["date"])
                daily, R, dates, rep = load_stock_incremental(path, cfg.data, cached, old["report"], mode[0])
            except (NeedFullReload, FileNotFoundError, KeyError, ValueError):
                daily = None
        if daily is None:
            daily, R, dates, rep = load_stock(path, cfg.data)
    except Exception as e:  # noqa: BLE001 - every failure is recorded, never hidden
        return {"symbol": sym, "path": path, "status": "load_error", "message": repr(e)[:300]}, None
    daily.to_csv(cpath)
    meta = {"key": key, "report": dataclasses.asdict(rep)}
    if mode is not None:
        meta.update({"key_base": mode[1], "head": mode[2], "size": mode[3]})
    with open(mpath, "w") as fh:
        json.dump(meta, fh)
    acc = None
    if use_proxy and len(dates) and sym not in INDICES:
        ok = daily.loc[dates, "usable"].to_numpy(bool)
        Rv = np.where(np.isfinite(R), R, 0.0)
        acc = (dates[ok], Rv[ok], sym)
    return dataclasses.asdict(rep), acc


def _load_cached(path, cache_dir, key):
    sym = symbol_from_path(path)
    mpath = os.path.join(cache_dir, f"{sym}.meta.json")
    if not os.path.exists(mpath):
        return None
    with open(mpath) as fh:
        meta = json.load(fh)
    if meta.get("key") != key:
        return None
    return meta["report"]


# ------------------------------------------------------------------------------- pass 2
def build_frame(daily: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    fr = pd.DataFrame(index=calendar)
    fr.index.name = "date"
    if daily.empty:
        fr["rv"] = np.nan
        fr["listed"] = False
        return fr
    d = daily.reindex(calendar)
    usable = d["usable"].fillna(False).astype(bool).to_numpy() if "usable" in d else np.zeros(len(calendar), bool)
    fr["rv"] = np.where(usable, d["rv"].to_numpy(float), np.nan)
    # open-to-close returns follow the same validity rule as RV (excludes bad-tick and no-trade sessions)
    fr["oc"] = np.where(usable, d["oc_ret"].to_numpy(float), np.nan) if "oc_ret" in d else np.nan
    fr["jump"] = np.where(usable, d["jump"].to_numpy(float), np.nan) if "jump" in d else np.nan
    fr["on_ret"] = d["on_ret"].to_numpy(float) if "on_ret" in d else np.nan
    first = daily.index.min()
    fr["listed"] = calendar >= first
    fr["observed"] = d["n_bars"].notna().to_numpy() if "n_bars" in d else False
    return fr


def run_models_and_filter(fr: pd.DataFrame, cfg: EngineConfig, panel_fc: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    rv = fr["rv"].to_numpy(float)
    oc = fr["oc"].to_numpy(float) if "oc" in fr else np.full(len(fr), np.nan)
    F, diag = forecast_all(rv, oc, cfg.model, panel_fc)
    for m, f in F.items():
        fr[f"F_{m}"] = f
    filt = apply_filter(fr, cfg.model, cfg.filter)
    fr = pd.concat([fr, filt], axis=1)
    return fr, dataclasses.asdict(diag)


def _panel_stats(args):
    """One stock's contribution to the pooled regression (small matrices, not data)."""
    sym, cache_dir, calendar_ns, cfg_dict, mrv, moc = args
    cfg = EngineConfig.from_dict(cfg_dict)
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_ns))
    daily = pd.read_csv(os.path.join(cache_dir, f"{sym}.csv.gz"), index_col="date", parse_dates=["date"])
    return panel.block_stats(*panel.features(daily, calendar, mrv, moc, cfg.model), cfg.model)


def _pass2(args):
    sym, cache_dir, out_dir, calendar_ns, cfg_dict, pooled = args
    cfg = EngineConfig.from_dict(cfg_dict)
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_ns))
    cpath = os.path.join(cache_dir, f"{sym}.csv.gz")
    daily = pd.read_csv(cpath, index_col="date", parse_dates=["date"])
    fr = build_frame(daily, calendar)
    pf = None
    if pooled is not None:
        pm, mrv, moc = pooled
        pf = panel.predict(*panel.features(daily, calendar, mrv, moc, cfg.model), pm, cfg.model)
    fr, diag = run_models_and_filter(fr, cfg, pf)
    fr.to_csv(os.path.join(out_dir, "forecasts", f"{sym}.csv.gz"))
    diag.pop("smear", None)
    return sym, diag


def next_session_date(last: pd.Timestamp) -> pd.Timestamp:
    return (last + pd.offsets.BDay(1)).normalize()


def market_proxy(accs: list, calendar: pd.DatetimeIndex, min_stocks: int) -> pd.DataFrame:
    """Equal-weighted average of constituent 5-minute returns -> market RV per session.
    Survivorship warning: built from the stocks in the folder today, not historical members."""
    S = np.zeros((len(calendar), BARS_PER_SESSION))
    N = np.zeros(len(calendar))
    pos = {d: i for i, d in enumerate(calendar)}
    for dates, R, *_ in accs:
        idx = np.array([pos[d] for d in dates], dtype=int)
        S[idx] += R
        N[idx] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        M = S / N[:, None]
    rv = (M ** 2).sum(axis=1)
    ok = N >= min_stocks
    daily = pd.DataFrame(index=calendar)
    daily.index.name = "date"
    daily["n_bars"] = np.where(ok, BARS_PER_SESSION, np.nan)
    daily["complete"] = ok
    daily["usable"] = ok & (rv > 0)
    daily["rv"] = np.where(ok, rv, np.nan)
    absr = np.abs(np.where(np.isfinite(M), M, 0.0))
    bpv = (np.pi / 2) * (BARS_PER_SESSION / (BARS_PER_SESSION - 1.0)) * (absr[:, 1:] * absr[:, :-1]).sum(axis=1)
    daily["bpv"] = np.where(ok, bpv, np.nan)
    daily["jump"] = np.maximum(daily["rv"] - daily["bpv"], 0)
    daily["oc_ret"] = np.where(ok, M.sum(axis=1), np.nan)
    daily["on_ret"] = np.nan
    daily["n_stocks"] = N
    return daily.loc[ok]


def run(data_dir: str, out_dir: str, cfg: EngineConfig | None = None, workers: int = 1,
        symbols: list[str] | None = None, limit: int | None = None, unseal_holdout: bool = False) -> dict:
    cfg = cfg or EngineConfig()
    if unseal_holdout:
        cfg.data.holdout_start = None
    elif cfg.data.holdout_start is None:
        raise ValueError("holdout_start is None: pass unseal_holdout=True explicitly to use post-holdout data")
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.join(out_dir, "cache_daily")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "forecasts"), exist_ok=True)
    chash = code_hash()
    files = list_data_files(data_dir)
    if symbols:
        want = {s.upper() for s in symbols}
        files = [f for f in files if symbol_from_path(f) in want]
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"no CSV files found under {data_dir}")
    _log(f"{len(files)} files, code {chash}, config {cfg.hash()}")
    cfg_dict = cfg.to_dict()
    # per-file cache depends only on the loading code and data settings, so model/filter changes reuse it
    data_key_base = json.dumps(cfg_dict["data"], sort_keys=True) + code_hash(("data.py", "config.py", "backtest.py"))

    # ---------------- pass 1: per-file measures (cached by file fingerprint + settings + code)
    reports, accs, todo, keys = [], [], [], []
    key_base = hashlib.sha256(data_key_base.encode()).hexdigest()[:16]
    incremental = bool(cfg.data.market_instrument)     # the proxy needs every file's intraday returns
    n_incr = 0
    for p in files:
        key = hashlib.sha256((file_fingerprint(p) + data_key_base).encode()).hexdigest()[:16]
        keys.append(key)
        rep = _load_cached(p, cache_dir, key)
        if rep is not None:
            reports.append(rep)
            todo.append(None)
            continue
        mode = (0, key_base, head_hash(p), os.path.getsize(p))
        if incremental:
            mp = os.path.join(cache_dir, f"{symbol_from_path(p)}.meta.json")
            if os.path.exists(mp):
                with open(mp) as fh:
                    old = json.load(fh)
                if old.get("key_base") == key_base and old.get("head") == mode[2] and old.get("size", 0) < mode[3]:
                    mode = (old["size"], key_base, mode[2], mode[3])   # only the appended bytes
                    n_incr += 1
        todo.append((p, cfg_dict, cache_dir, key, mode))
    jobs = [j for j in todo if j is not None]
    _log(f"pass 1: {len(files) - len(jobs)} cached, {n_incr} incremental, {len(jobs) - n_incr} full loads")
    market_key = hashlib.sha256("".join(sorted(keys)).encode()).hexdigest()[:16]
    mk_meta = os.path.join(cache_dir, f"{MARKET}.meta.json")
    market_cached = False
    if not jobs and os.path.exists(mk_meta):
        with open(mk_meta) as fh:
            market_cached = json.load(fh).get("key") == market_key
    need_acc_rebuild = len(jobs) < len(files) and not market_cached and not cfg.data.market_instrument
    results = _map(_pass1, jobs, workers, "pass 1")
    for rep, acc in results:
        reports.append(rep)
        if acc is not None:
            accs.append(acc)
    if need_acc_rebuild:
        # cached files still need their intraday returns for the market proxy: reload them (prices only)
        cached = [p for p, j in zip(files, todo) if j is None]
        _log(f"rebuilding market proxy inputs for {len(cached)} cached files")
        for _, acc in _map(_pass1, [(p, cfg_dict, cache_dir, "rebuild") for p in cached], workers, "proxy"):
            if acc is not None:
                accs.append(acc)
        for p in cached:   # restore cache keys overwritten by the rebuild
            key = hashlib.sha256((file_fingerprint(p) + data_key_base).encode()).hexdigest()[:16]
            mp = os.path.join(cache_dir, f"{symbol_from_path(p)}.meta.json")
            with open(mp) as fh:
                meta = json.load(fh)
            meta["key"] = key
            with open(mp, "w") as fh:
                json.dump(meta, fh)

    del results
    inv = pd.DataFrame(reports)
    ok_syms = inv.loc[inv["status"] == "ok", "symbol"].tolist()

    # ---------------- calendar: union of observed session dates across all files
    dates = set()
    for s in ok_syms:
        d = pd.read_csv(os.path.join(cache_dir, f"{s}.csv.gz"), usecols=["date"], parse_dates=["date"])["date"]
        dates.update(d.tolist())
    calendar = pd.DatetimeIndex(sorted(dates))
    nxt = next_session_date(calendar[-1])
    calendar_ext = calendar.append(pd.DatetimeIndex([nxt]))
    _log(f"calendar {calendar[0].date()} .. {calendar[-1].date()} ({len(calendar)} sessions); next session {nxt.date()}")

    # ---------------- market proxy
    min_st = max(1, min(5, len(ok_syms)))
    mi = (cfg.data.market_instrument or "").upper()
    if mi:
        if mi not in ok_syms:
            raise ValueError(f"market_instrument {mi} has no data in {data_dir}")
        md = pd.read_csv(os.path.join(cache_dir, f"{mi}.csv.gz"), index_col="date", parse_dates=["date"])
        md.to_csv(os.path.join(cache_dir, f"{MARKET}.csv.gz"))
        _log(f"market = {mi}")
    elif market_cached:
        _log("market proxy reused from cache")
    else:
        if cfg.data.market_symbols:
            want = {m.upper() for m in cfg.data.market_symbols}
            accs = [a for a in accs if a[2] in want]
            _log(f"market proxy from {len(accs)} of {len(want)} listed symbols")
            min_st = max(1, min(5, len(accs)))
        mkt_daily = market_proxy(accs, calendar, min_st)
        mkt_daily.to_csv(os.path.join(cache_dir, f"{MARKET}.csv.gz"))
        with open(mk_meta, "w") as fh:
            json.dump({"key": market_key}, fh)
    del accs

    # ---------------- pass 2: models + filter. PANEL is a model of stocks: an index is neither trained on nor scored
    stocks = [s for s in ok_syms if s not in INDICES]
    cal_s = [str(d.date()) for d in calendar_ext]
    pooled = None
    if "PANEL" in cfg.model.models:
        md = pd.read_csv(os.path.join(cache_dir, f"{MARKET}.csv.gz"), index_col="date", parse_dates=["date"])
        mrv, moc = panel.market_arrays(md, calendar_ext)
        stats = _map(_panel_stats, [(s, cache_dir, cal_s, cfg_dict, mrv, moc) for s in stocks], workers, "pooled model")
        pm = panel.solve(stats, cfg.model)
        del stats
        pm.save(os.path.join(out_dir, "panel_model.npz"))
        pooled = (pm, mrv, moc)
    jobs2 = [(s, cache_dir, out_dir, cal_s, cfg_dict, pooled if s in stocks else None) for s in ok_syms + [MARKET]]
    diags = dict(_map(_pass2, jobs2, workers, "pass 2"))

    # ---------------- evaluation
    frames = {}
    for s in stocks:
        frames[s] = pd.read_csv(os.path.join(out_dir, "forecasts", f"{s}.csv.gz"), index_col="date", parse_dates=["date"])
    inv["model_ok"] = inv["symbol"].isin(frames.keys())
    res = summarise(frames, cfg, inv)
    cov = res["coverage"]
    inv = inv.merge(cov[["symbol", "scheduled_sessions", "valid_targets", "common_dates"]], on="symbol", how="left")
    inv["eval_status"] = np.where(inv["status"] != "ok", inv["status"],
                                  np.where(inv["common_dates"].fillna(0) > 0, "evaluated", "insufficient_history"))
    for k, v in res.items():
        v.to_csv(os.path.join(out_dir, f"{k}.csv"), index=False)
    inv.drop(columns=["columns_detected"], errors="ignore").to_csv(os.path.join(out_dir, "inventory.csv"), index=False)

    # ---------------- latest advisory status (for the NEXT session)
    latest = []
    for s in ok_syms + [MARKET]:
        fr = frames.get(s)
        if fr is None:
            fr = pd.read_csv(os.path.join(out_dir, "forecasts", f"{s}.csv.gz"), index_col="date", parse_dates=["date"])
        row = fr.iloc[-1]
        last_obs = fr.index[np.isfinite(fr["rv"].to_numpy(float))]
        latest.append({"symbol": s, "for_session": str(fr.index[-1].date()),
                       "last_observed": str(last_obs[-1].date()) if len(last_obs) else "",
                       "status": row["status"], "vol_ann_pct": row["vol_ann_pct"],
                       "vol_low_pct": row["vol_low_pct"], "vol_high_pct": row["vol_high_pct"], "level_pct": row["level_pct"],
                       "primary_model": row["primary_model"], "dispersion": row["dispersion"],
                       "health_rel_qlike": row["health_rel_qlike"], "health_calib": row["health_calib"],
                       "reasons": row["reasons"]})
    latest_df = pd.DataFrame(latest)
    latest_df.to_csv(os.path.join(out_dir, "latest_status.csv"), index=False)

    manifest = {
        "engine_version": __version__, "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "data_dir": os.path.abspath(data_dir), "out_dir": os.path.abspath(out_dir),
        "code_hash": chash, "config_hash": cfg.hash(), "config": cfg_dict,
        "holdout_sealed": cfg.data.holdout_start is not None,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "n_files": len(files), "n_loaded_ok": len(ok_syms),
        "n_evaluated": int((inv["eval_status"] == "evaluated").sum()),
        "calendar": {"first": str(calendar[0].date()), "last": str(calendar[-1].date()), "sessions": len(calendar),
                     "next_session": str(nxt.date()),
                     "note": "observed-date union across files; cannot detect market-wide missing sessions"},
        "market_proxy": {"name": MARKET, "definition": (f"the instrument {mi}" if mi else
                         ("equal-weighted mean of 5-min returns of "
                         + (f"{len(cfg.data.market_symbols)} listed symbols" if cfg.data.market_symbols else "all files")
                         + "; membership as of today (survivorship bias); not the official index")),
                         "symbols": list(cfg.data.market_symbols) if cfg.data.market_symbols else "all",
                         "min_stocks_per_session": min_st},
        "model_diagnostics": diags, "runtime_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    _log(f"done in {manifest['runtime_sec']}s -> {out_dir}")
    return {"manifest": manifest, "inventory": inv, "latest": latest_df, **res}


def _map(fn, jobs, workers, label):
    out = []
    if not jobs:
        return out
    if workers <= 1:
        for i, j in enumerate(jobs, 1):
            out.append(fn(j))
            if i % 25 == 0 or i == len(jobs):
                _log(f"{label}: {i}/{len(jobs)}")
        return out
    from concurrent.futures.process import BrokenProcessPool
    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(fn, jobs, chunksize=1), 1):
                out.append(r)
                if i % 25 == 0 or i == len(jobs):
                    _log(f"{label}: {i}/{len(jobs)}")
    except BrokenProcessPool:
        # a worker was killed (usually low memory on the machine): finish the rest in this process
        _log(f"{label}: a worker process died after {len(out)} jobs; continuing in a single process")
        for i, j in enumerate(jobs[len(out):], len(out) + 1):
            out.append(fn(j))
            if i % 25 == 0 or i == len(jobs):
                _log(f"{label}: {i}/{len(jobs)}")
    return out
