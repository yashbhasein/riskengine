"""Market risk vs your portfolio risk.

For each session the module produces two independent views of the portfolio's
next-session (intraday, open-to-close) variance:

  bottom-up  sigma_p^2 = s' C s,  s_i = w_i * sigma_i
             sigma_i : each holding's own forecast (primary model with fallback)
             C       : correlation of daily open-to-close returns over the past window,
                       shrunk toward the average correlation, forced positive semi-definite
             -> lets us split risk into market (systematic) and stock-specific parts and
                attribute it to holdings (risk contributions).

  direct     the per-series models run on the portfolio's own realized variance, built from
             the weighted 5-minute returns of the holdings (constant weights, rebalanced daily).
             -> a single-series forecast and the same NORMAL/CAUTION/REVIEW filter.

Market = the equal-weighted constituent proxy built in the run (or whatever series the run
labels as market). Beta of each holding is estimated on past daily open-to-close returns.
Everything at row t uses only information available before session t.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .backtest import MARKET, _log, run_models_and_filter
from .config import EngineConfig
from .data import list_data_files, load_stock, symbol_from_path
from .risk_filter import STATUS_ORDER, qlike


def read_holdings(path: str, cache_dir: str) -> tuple[pd.DataFrame, dict]:
    h = pd.read_csv(path)
    h.columns = [c.strip().lower() for c in h.columns]
    if "symbol" not in h:
        raise ValueError("holdings file needs a 'symbol' column")
    h["symbol"] = h["symbol"].astype(str).str.strip().str.upper()
    # value each ROW before adding duplicates up: summing a price column would double-count it
    note = {}
    if "weight" in h:
        w = h["weight"].astype(float)
        note["input"] = "weights"
    elif "quantity" in h:
        if "price" not in h:
            prices = []
            for s in h["symbol"]:
                d = pd.read_csv(os.path.join(cache_dir, f"{s}.csv.gz"), usecols=["date", "last_close"])
                prices.append(float(d["last_close"].dropna().iloc[-1]))
            h["price"] = prices
            note["price_source"] = "last close in the (holdout-sealed) data"
        w = h["quantity"].astype(float) * h["price"].astype(float)
        note["input"] = "quantity x price"
    else:
        raise ValueError("holdings file needs 'weight' or 'quantity' (optionally 'price')")
    if not np.isfinite(w.to_numpy(float)).all():
        raise ValueError("holdings contain a missing or non-numeric weight, quantity or price")
    h = pd.DataFrame({"symbol": h["symbol"], "weight": w}).groupby("symbol", as_index=False).sum()
    # gross exposure keeps the sign of shorts and stays finite for a hedged book; same as before when long-only
    gross = float(h["weight"].abs().sum())
    if gross == 0:
        raise ValueError("holdings have no exposure (all weights are zero)")
    h["weight"] = h["weight"] / gross
    note["raw_sum"] = float(w.sum())
    note["normalised_to"] = "gross exposure = 1"
    note["has_shorts"] = bool((h["weight"] < 0).any())
    return h[["symbol", "weight"]], note


def _shrink_psd(C: np.ndarray, delta: float) -> np.ndarray:
    k = C.shape[0]
    if k == 1:
        return np.ones((1, 1))
    off = C[~np.eye(k, dtype=bool)]
    avg = np.nanmean(off) if np.isfinite(off).any() else 0.0
    C = np.where(np.isfinite(C), C, avg)
    T = np.full((k, k), avg)
    np.fill_diagonal(T, 1.0)
    S = (1 - delta) * C + delta * T
    np.fill_diagonal(S, 1.0)
    vals, vecs = np.linalg.eigh(S)
    if vals.min() < 1e-8:
        vals = np.clip(vals, 1e-8, None)
        S = vecs @ np.diag(vals) @ vecs.T
        d = np.sqrt(np.diag(S))
        S = S / np.outer(d, d)
    return S


def _portfolio_intraday(paths: dict, weights: dict, cfg: EngineConfig, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Realized variance of the constant-weight portfolio from holdings' 5-minute returns.
    A session is used only if EVERY holding has a usable complete session that day."""
    acc = None
    cnt = None
    pos = {d: i for i, d in enumerate(calendar)}
    for s, w in weights.items():
        daily, R, dates, rep = load_stock(paths[s], cfg.data)
        if acc is None:
            acc = np.zeros((len(calendar), R.shape[1] if R.size else 75))
            cnt = np.zeros(len(calendar), int)
        if not len(dates):
            continue
        ok = daily.loc[dates, "usable"].to_numpy(bool)
        idx = np.array([pos.get(d, -1) for d in dates[ok]])
        good = idx >= 0
        acc[idx[good]] += w * R[ok][good]
        cnt[idx[good]] += 1
    full = cnt == len(weights)
    rv = np.where(full, (acc ** 2).sum(axis=1), np.nan)
    absr = np.abs(acc)
    m = acc.shape[1]
    bpv = (np.pi / 2) * (m / (m - 1.0)) * (absr[:, 1:] * absr[:, :-1]).sum(axis=1)
    fr = pd.DataFrame(index=calendar)
    fr.index.name = "date"
    fr["rv"] = np.where(full & (rv > 0), rv, np.nan)
    fr["oc"] = np.where(full, acc.sum(axis=1), np.nan)
    fr["jump"] = np.where(full, np.maximum(rv - bpv, 0), np.nan)
    fr["listed"] = True
    return fr


def analyze(run_dir: str, holdings_path: str, data_dir: str | None = None, name: str | None = None) -> dict:
    with open(os.path.join(run_dir, "run_manifest.json")) as fh:
        manifest = json.load(fh)
    cfg = EngineConfig.from_dict(manifest["config"])
    pc = cfg.portfolio
    data_dir = data_dir or manifest["data_dir"]
    cache_dir = os.path.join(run_dir, "cache_daily")
    name = name or os.path.splitext(os.path.basename(holdings_path))[0]
    out_dir = os.path.join(run_dir, f"portfolio_{name}")
    os.makedirs(out_dir, exist_ok=True)

    hold, note = read_holdings(holdings_path, cache_dir)
    syms = hold["symbol"].tolist()
    avail = {os.path.basename(p).split(".")[0].upper() for p in os.listdir(os.path.join(run_dir, "forecasts"))}
    missing = [s for s in syms if s not in avail]
    if missing:
        raise ValueError(f"holdings not in this run: {missing}")
    w = hold["weight"].to_numpy(float)
    k = len(syms)

    def load(s):
        return pd.read_csv(os.path.join(run_dir, "forecasts", f"{s}.csv.gz"), index_col="date", parse_dates=["date"])

    frames = {s: load(s) for s in syms}
    mkt = load(MARKET)
    cal = mkt.index
    n = len(cal)
    SIG = np.column_stack([np.sqrt(frames[s]["F_primary"].to_numpy(float)) for s in syms])
    OC = np.column_stack([frames[s]["oc"].to_numpy(float) for s in syms])
    STAT = np.column_stack([frames[s]["status"].astype(str).to_numpy() for s in syms])
    m_oc = mkt["oc"].to_numpy(float)
    m_var = mkt["F_primary"].to_numpy(float)

    _log(f"portfolio '{name}': {k} holdings, {n} sessions")
    W = pc.corr_window
    cols = {c: np.full(n, np.nan) for c in ("bu_var", "beta_p", "sys_var", "sys_share", "div_ratio", "top_rc", "n_corr_filled")}
    RC = np.full((n, k), np.nan)
    BETA = np.full((n, k), np.nan)
    top_name = np.array([""] * n, dtype=object)
    for t in range(W, n):
        win = slice(t - W, t)
        X = OC[win]
        mv = m_oc[win]
        okm = np.isfinite(mv)
        # betas on past window
        for i in range(k):
            ok = okm & np.isfinite(X[:, i])
            if ok.sum() >= pc.corr_min_obs:
                xm = mv[ok] - mv[ok].mean()
                xi = X[ok, i] - X[ok, i].mean()
                vm = xm @ xm
                BETA[t, i] = (xi @ xm) / vm if vm > 0 else np.nan
        s = w * SIG[t]
        if not np.all(np.isfinite(s)):
            continue
        if k > 1:
            C = pd.DataFrame(X).corr(min_periods=pc.corr_min_obs).to_numpy()
            cols["n_corr_filled"][t] = int((~np.isfinite(C)).sum() // 2)
            C = _shrink_psd(C, pc.corr_shrinkage)
        else:
            C = np.ones((1, 1))
        Cs = C @ s
        var = float(s @ Cs)
        if var <= 0:
            continue
        cols["bu_var"][t] = var
        rc = s * Cs / var
        RC[t] = rc
        j = int(np.nanargmax(np.abs(rc)))
        cols["top_rc"][t] = rc[j]
        top_name[t] = syms[j]
        cols["div_ratio"][t] = float(np.sum(np.abs(w) * SIG[t]) / np.sqrt(var))
        if np.all(np.isfinite(BETA[t])) and np.isfinite(m_var[t]):
            bp = float(w @ BETA[t])
            cols["beta_p"][t] = bp
            cols["sys_var"][t] = bp ** 2 * m_var[t]
            cols["sys_share"][t] = cols["sys_var"][t] / var

    # ---- direct view: realized portfolio variance and the per-series models on it
    paths = {symbol_from_path(p): p for p in list_data_files(data_dir)}
    lost = [s for s in syms if s not in paths]
    if lost:
        raise ValueError(f"raw files for {lost} not found under {data_dir}")
    pfr = _portfolio_intraday(paths, dict(zip(syms, w)), cfg, cal)
    pfr, _ = run_models_and_filter(pfr, cfg)
    models = [m for m in cfg.model.models if f"F_{m}" in pfr]          # PANEL needs stock data: not run on one series

    ts = pd.DataFrame(index=cal)
    ts.index.name = "date"
    ts["market_var_fc"] = m_var
    ts["market_vol_ann_pct"] = np.sqrt(m_var * 252) * 100
    ts["market_status"] = mkt["status"].to_numpy()
    ts["market_rv"] = mkt["rv"].to_numpy(float)
    for c, v in cols.items():
        ts[c] = v
    ts["bu_vol_ann_pct"] = np.sqrt(ts["bu_var"] * 252) * 100
    # beta^2 * market variance can exceed the bottom-up total because the two come from different
    # estimators; keep the raw number for audit and cap the displayed share at 100%
    ts["sys_share_raw"] = ts["sys_share"]
    ts["sys_share"] = ts["sys_share"].clip(upper=1.0)
    ts["idio_share"] = 1 - ts["sys_share"]
    ts["rel_vol"] = np.sqrt(ts["bu_var"] / ts["market_var_fc"])
    ts["top_rc_symbol"] = top_name
    ts["port_rv"] = pfr["rv"]
    for m in models:
        ts[f"direct_F_{m}"] = pfr[f"F_{m}"]
    ts["direct_vol_ann_pct"] = pfr["vol_ann_pct"]
    ts["direct_status"] = pfr["status"]
    ts["direct_reasons"] = pfr["reasons"]
    ts["direct_level_pct"] = pfr["level_pct"]

    # ---- portfolio status = direct filter + portfolio-specific checks
    status, reasons = [], []
    for t in range(n):
        st = ts["direct_status"].iat[t]
        rs = [] if ts["direct_reasons"].iat[t] in ("within normal range", None) else [ts["direct_reasons"].iat[t]]
        def bump(level):
            nonlocal st
            if STATUS_ORDER.get(level, 0) > STATUS_ORDER.get(st, 0) and st != "UNAVAILABLE":
                st = level
        rel = ts["rel_vol"].iat[t]
        if np.isfinite(rel) and rel > pc.relative_high:
            rs.append(f"portfolio forecast vol {rel:.2f}x the market's")
            bump("CAUTION")
        trc = ts["top_rc"].iat[t]
        if np.isfinite(trc) and trc > pc.concentration_high:
            rs.append(f"{ts['top_rc_symbol'].iat[t]} contributes {trc:.0%} of portfolio risk")
            bump("CAUTION")
        ss = ts["sys_share"].iat[t]
        if np.isfinite(ss) and ss > pc.systematic_high:
            rs.append(f"{min(ss, 1):.0%} of risk is market-driven (diversifying across these names will not reduce it)")
        nrev = int((STAT[t] == "REVIEW").sum())
        nuna = int((STAT[t] == "UNAVAILABLE").sum())
        if nrev:
            rev_rc = float(np.nansum(np.where(STAT[t] == "REVIEW", RC[t], 0.0)))
            rs.append(f"{nrev} holding(s) in REVIEW ({rev_rc:.0%} of portfolio risk)")
            if rev_rc >= pc.review_rc_bump:
                bump("CAUTION")
        if nuna:
            rs.append(f"{nuna} holding(s) UNAVAILABLE")
        if not np.isfinite(ts["bu_var"].iat[t]):
            rs.append("bottom-up decomposition unavailable (a holding lacks a forecast or correlation history)")
        status.append(st)
        reasons.append("; ".join(rs) if rs else "within normal range")
    ts["portfolio_status"] = status
    ts["portfolio_reasons"] = reasons

    # ---- evaluation of the two portfolio views against realized portfolio variance
    win = (cal >= pd.Timestamp(cfg.eval.eval_start)) & (cal <= pd.Timestamp(cfg.eval.eval_end))
    rv = ts["port_rv"].to_numpy(float)
    cands = {"bottom_up": ts["bu_var"].to_numpy(float)}
    for m in models:
        cands[f"direct_{m}"] = ts[f"direct_F_{m}"].to_numpy(float)
    common = win & np.isfinite(rv)
    for v in cands.values():
        common &= np.isfinite(v) & (v > 0)
    ev = []
    for kname, v in cands.items():
        if common.sum():
            ev.append({"forecast": kname, "n": int(common.sum()), "qlike": float(np.mean(qlike(rv[common], v[common]))),
                       "calibration": float(rv[common].mean() / v[common].mean())})
    ev_df = pd.DataFrame(ev)

    last = n - 1
    latest_h = pd.DataFrame({
        "symbol": syms, "weight": w, "forecast_vol_ann_pct": SIG[last] * np.sqrt(252) * 100,
        "beta": BETA[last], "risk_contribution": RC[last], "status": STAT[last],
        "reasons": [frames[s]["reasons"].iat[last] for s in syms],
    }).sort_values("risk_contribution", ascending=False, na_position="last")

    summary = {
        "name": name, "holdings_note": note, "n_holdings": k, "for_session": str(cal[last].date()),
        "portfolio_status": ts["portfolio_status"].iat[last], "portfolio_reasons": ts["portfolio_reasons"].iat[last],
        "market_status": ts["market_status"].iat[last],
        "market_vol_ann_pct": float(ts["market_vol_ann_pct"].iat[last]),
        "portfolio_vol_ann_pct_bottom_up": float(ts["bu_vol_ann_pct"].iat[last]),
        "portfolio_vol_ann_pct_direct": float(ts["direct_vol_ann_pct"].iat[last]),
        "relative_vol": float(ts["rel_vol"].iat[last]), "beta_p": float(ts["beta_p"].iat[last]),
        "systematic_share": float(ts["sys_share"].iat[last]), "diversification_ratio": float(ts["div_ratio"].iat[last]),
        "evaluation": ev, "assumptions": [
            "constant weights, rebalanced every session",
            "target is open-to-close intraday variance: overnight gaps are NOT included",
            "market = " + manifest["market_proxy"]["definition"],
            "correlations from past daily open-to-close returns, shrunk toward their average",
            "thresholds are exploratory, not validated trading limits"],
    }
    ts.to_csv(os.path.join(out_dir, "timeseries.csv"))
    latest_h.to_csv(os.path.join(out_dir, "latest_holdings.csv"), index=False)
    ev_df.to_csv(os.path.join(out_dir, "evaluation.csv"), index=False)
    pd.DataFrame(RC, index=cal, columns=syms).to_csv(os.path.join(out_dir, "risk_contributions.csv"))
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    _log(f"portfolio -> {out_dir}")
    return {"timeseries": ts, "holdings": latest_h, "evaluation": ev_df, "summary": summary, "out_dir": out_dir}
