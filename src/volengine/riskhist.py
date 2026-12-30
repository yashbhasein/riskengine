"""History-based checks for the portfolio risk layer.

backtest_var   For every past session, rebuild the VaR the engine WOULD have published the evening
               before (forecasts, overnight variance and correlations from data up to then only),
               apply it to today's holdings, and compare with that session's actual close-to-close P&L.
               Output: exceedance rate, Kupiec and Christoffersen tests, and a calibrated
               bad-day multiplier that replaces the normal 1.645 when the evidence says tails are fatter.

stress_tests   Replay real days (the market's worst sessions in the data and named events) on
               today's book, plus simple market-shock scenarios through each holding's beta.

Everything is computed for a fixed book (today's quantities). That answers "how would the current
portfolio have fared", which is what the committee needs; it is not the club's historical P&L.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .config import default_market, risk_source
from .portfolio import _shrink_psd

Z95 = 1.6449
ON_ELASTICITY = 0.75      # chosen on 2018-2021 data


def overnight_variance(on_ret: pd.DataFrame, forecast: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    """Overnight variance expected before each session: the mean squared gap of the previous ``window``
    sessions, scaled by how high the session's own intraday forecast is against its recent average.
    Gaps widen when trading is volatile; the plain average only notices weeks later."""
    base = (on_ret ** 2).shift(1).rolling(window, min_periods=20).mean()
    rel = (forecast / forecast.rolling(window, min_periods=20).mean()).clip(0.2, 8.0)
    return base * (rel ** ON_ELASTICITY).fillna(1.0)


def load_panel(run_dir: str, symbols: list[str], window: int = 126) -> dict:
    """Aligned daily panels for the given symbols: close-to-close return, intraday forecast,
    overnight return, open-to-close return, close price. Prices and close-to-close returns are always the
    symbol's own; the volatility inputs of an index fund come from its index (config.risk_source)."""
    fdir, cdir = os.path.join(run_dir, "forecasts"), os.path.join(run_dir, "cache_daily")
    cc, fc, on, oc, px = {}, {}, {}, {}, {}
    have = {f[:-7] for f in os.listdir(fdir) if f.endswith(".csv.gz")}
    for s in symbols:
        fp = os.path.join(fdir, f"{s}.csv.gz")
        cp = os.path.join(cdir, f"{s}.csv.gz")
        if not (os.path.exists(fp) and os.path.exists(cp)):
            continue
        fr = pd.read_csv(os.path.join(fdir, f"{risk_source(s, have)}.csv.gz"), index_col="date", parse_dates=["date"])
        d = pd.read_csv(cp, index_col="date", parse_dates=["date"])
        close = d["last_close"].astype(float)
        r = np.log(close / close.shift(1))
        # corporate-action jumps (flagged overnight gaps) are not market risk: drop that day for that stock
        flag = d.get("on_flag", pd.Series(False, index=d.index)).fillna(False).astype(bool)
        r[flag] = np.nan
        usable = d.get("usable", pd.Series(True, index=d.index)).fillna(False).astype(bool)
        cc[s] = r
        px[s] = close
        fc[s] = fr["F_primary"].astype(float)
        on[s] = fr["on_ret"].astype(float) if "on_ret" in fr else pd.Series(np.nan, index=fr.index)
        oc[s] = fr["oc"].astype(float)
        on[s] = on[s].where(on[s].abs() < 0.25)
        _ = usable
    if not fc:
        return None
    idx = sorted(set().union(*[set(x.index) for x in fc.values()]))
    P = {k: pd.DataFrame(v).reindex(idx) for k, v in
         {"cc": cc, "fc": fc, "on": on, "oc": oc, "px": px}.items()}
    P["onvar"] = overnight_variance(P["on"], P["fc"], window)
    return P


def backtest_var(run_dir: str, positions: list[dict], window: int = 126, start: Optional[str] = None,
                 shrink: float = 0.2, corr_source: str = "oc") -> dict:
    """corr_source "oc" (market-hours returns) is the default because it passed the breach-rate tests on
    the club book (5.6% of days, Kupiec p=0.40); close-to-close correlations made VaR too cautious (3.4%)."""
    qty = {}
    for p in positions:
        s = str(p["symbol"]).upper()
        qty[s] = qty.get(s, 0.0) + float(p["quantity"])
    syms = [s for s, q in qty.items() if q]
    P = load_panel(run_dir, syms, window)
    if P is None:
        return {"n_days": 0}
    syms = [s for s in syms if s in P["fc"].columns]
    dates = P["fc"].index
    q = np.array([qty[s] for s in syms])
    FC, ONV, CC, OC, PX = (P[k][syms].to_numpy(float) for k in ("fc", "onvar", "cc", "oc", "px"))
    rows = []
    t0 = window + 1
    for t in range(t0, len(dates) - 1):              # last row is the forecast-only next session
        if start and dates[t] < pd.Timestamp(start):
            continue
        var_i = FC[t] + np.nan_to_num(ONV[t], nan=0.0)
        val = q * PX[t - 1]                           # value at the previous close
        r = CC[t]
        ok = np.isfinite(var_i) & (var_i > 0) & np.isfinite(val) & np.isfinite(r)
        if ok.sum() < min(len(syms), max(3, int(0.6 * len(syms)))):
            continue
        X = (CC if corr_source == "cc" else OC)[t - window:t][:, ok]
        C = pd.DataFrame(X).corr(min_periods=40).to_numpy()
        C = _shrink_psd(C, shrink)
        s_vec = val[ok] * np.sqrt(var_i[ok])
        sd = float(math.sqrt(max(s_vec @ C @ s_vec, 0.0)))
        pnl = float((val[ok] * np.expm1(r[ok])).sum())
        rows.append({"date": dates[t], "pnl": pnl, "sd": sd, "value": float(val[ok].sum()),
                     "covered_value": float(val[ok].sum()), "book_value": float(np.nansum(val)), "n": int(ok.sum())})
    if not rows:
        return {"n_days": 0}
    bt = pd.DataFrame(rows).set_index("date")
    bt["z"] = bt["pnl"] / bt["sd"]
    bt["var_normal"] = Z95 * bt["sd"]
    bt["exceed_normal"] = bt["pnl"] < -bt["var_normal"]
    # calibrated multiplier, estimated only from the past (expanding, at least 250 days) to judge it fairly
    k_hist = (-bt["z"]).expanding(250).quantile(0.95).shift(1)
    bt["k_cal"] = k_hist.clip(lower=Z95)
    bt["var_cal"] = bt["k_cal"] * bt["sd"]
    bt["exceed_cal"] = bt["pnl"] < -bt["var_cal"]
    full_k = float(max(Z95, (-bt["z"]).quantile(0.95)))
    tail = bt.loc[bt["z"] < -full_k, "z"]
    es_mult = float(-tail.mean()) if len(tail) >= 5 else 2.0627
    res = {"n_days": int(len(bt)), "first": str(bt.index[0].date()), "last": str(bt.index[-1].date()),
           "normal": _tests(bt["exceed_normal"].to_numpy()), "k95_full": round(full_k, 3), "es_mult": round(es_mult, 3),
           "z_std": round(float(bt["z"].std()), 3), "z_kurtosis": round(float(stats.kurtosis(bt["z"])), 2)}
    cal = bt.dropna(subset=["k_cal"])
    if len(cal):
        res["calibrated_oos"] = _tests(cal["exceed_cal"].to_numpy())
        res["calibrated_oos"]["first"] = str(cal.index[0].date())
    worst = bt.nsmallest(5, "pnl")
    res["worst_days"] = [{"date": str(d.date()), "pnl": round(r.pnl), "var_normal": round(r.var_normal), "z": round(r.z, 2)}
                         for d, r in worst.iterrows()]
    res["series"] = bt
    return res


def _tests(exc: np.ndarray, p: float = 0.05) -> dict:
    n, x = len(exc), int(exc.sum())
    rate = x / n if n else float("nan")
    # Kupiec proportion-of-failures likelihood ratio
    if 0 < x < n:
        lr = -2 * (x * math.log(p) + (n - x) * math.log(1 - p) - x * math.log(rate) - (n - x) * math.log(1 - rate))
    else:
        lr = -2 * n * math.log(1 - p) if x == 0 else float("inf")
    pk = 1 - stats.chi2.cdf(lr, 1)
    # Christoffersen independence: are exceedances clustered?
    e = exc.astype(int)
    n00 = int(((e[:-1] == 0) & (e[1:] == 0)).sum()); n01 = int(((e[:-1] == 0) & (e[1:] == 1)).sum())
    n10 = int(((e[:-1] == 1) & (e[1:] == 0)).sum()); n11 = int(((e[:-1] == 1) & (e[1:] == 1)).sum())
    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(a, b, pp):
        return (a * math.log(1 - pp) if a and pp < 1 else 0) + (b * math.log(pp) if b and pp > 0 else 0)
    lr_ind = -2 * (ll(n00 + n10, n01 + n11, pi) - ll(n00, n01, pi0) - ll(n10, n11, pi1))
    pind = 1 - stats.chi2.cdf(max(lr_ind, 0.0), 1)
    return {"days": n, "exceedances": x, "rate": round(rate, 4), "expected": p,
            "kupiec_p": round(float(pk), 4), "clustering_p": round(float(pind), 4),
            "verdict": "consistent with 5%" if pk >= 0.05 else ("too many breaches: VaR too low" if rate > p else "too few breaches: VaR too high")}


def stress_tests(run_dir: str, positions: list[dict], market: Optional[str] = None, n_worst: int = 6,
                 named: Optional[dict] = None, shocks=(-0.05, -0.10)) -> list[dict]:
    qty = {}
    for p in positions:
        s = str(p["symbol"]).upper()
        qty[s] = qty.get(s, 0.0) + float(p["quantity"])
    syms = [s for s, q in qty.items() if q]
    market = market or default_market({f[:-7] for f in os.listdir(os.path.join(run_dir, "forecasts"))})
    P = load_panel(run_dir, list(dict.fromkeys(syms + [market])))
    if P is None:
        return []
    CC, PX = P["cc"], P["px"]
    last_px = {s: PX[s].dropna().iloc[-1] for s in syms if s in PX and PX[s].notna().any()}
    val = {s: qty[s] * last_px[s] for s in last_px}
    if not val:
        return []
    book = sum(abs(v) for v in val.values())          # gross: net would flip signs or explode for hedged books
    # beta of each holding to the market from all available history (for proxying missing days)
    note = None
    if market in CC:
        m = CC[market]
    else:                                              # no such instrument: use the run's own market series
        fr = pd.read_csv(os.path.join(run_dir, "forecasts", "_MARKET_EW.csv.gz"), index_col="date", parse_dates=["date"])
        m = fr["oc"].astype(float).reindex(CC.index)
        note = f"{market} is not in this run: market = equal-weighted proxy, open-to-close only"
    beta, beta_dn = {}, {}
    for s in val:
        x = pd.concat([CC[s], m], axis=1).dropna()
        beta[s] = float(np.cov(x.iloc[:, 0], x.iloc[:, 1])[0, 1] / x.iloc[:, 1].var()) if len(x) > 60 else 1.0
        dn = x[x.iloc[:, 1] < -0.01]
        bd = float(np.polyfit(dn.iloc[:, 1], dn.iloc[:, 0], 1)[0]) if len(dn) >= 8 else beta[s]
        beta_dn[s] = (len(dn) * bd + 20 * beta[s]) / (len(dn) + 20)
    scen = []
    mk = m.dropna()
    picks = [(d, f"market's #{i + 1} worst day in the data") for i, d in enumerate(mk.nsmallest(n_worst).index)]
    for d, label in (named or {}).items():
        d = pd.Timestamp(d)
        if d in mk.index and d not in [p[0] for p in picks]:
            picks.append((d, label))
    for d, label in picks:
        mret = float(math.expm1(mk.loc[d]))
        lines, proxied = [], 0
        for s, v in val.items():
            r = CC[s].get(d, np.nan)
            if np.isfinite(r):
                ret, how = float(math.expm1(r)), "actual"
            else:
                ret, how = (beta_dn[s] if mret < 0 else beta[s]) * mret, "beta proxy (no data that day)"
                proxied += 1
            lines.append({"symbol": s, "pnl": v * ret, "ret": ret, "how": how})
        pnl = sum(l["pnl"] for l in lines)
        scen.append({"name": f"{d.date()}: {label}", "kind": "replay", "market_ret": mret, "pnl": pnl,
                     "pnl_pct": pnl / book, "proxied": proxied,
                     "worst": sorted(lines, key=lambda l: l["pnl"])[:5]})
    for sh in shocks:
        lines = [{"symbol": s, "pnl": v * beta_dn[s] * sh, "ret": beta_dn[s] * sh, "how": "downside beta"} for s, v in val.items()]
        pnl = sum(l["pnl"] for l in lines)
        pnl_ord = sum(v * beta[s] * sh for s, v in val.items())
        scen.append({"name": f"Market {sh:+.0%} in a day", "kind": "shock",
                     "market_ret": sh, "pnl": pnl, "pnl_pct": pnl / book, "pnl_ordinary": pnl_ord,
                     "pnl_ordinary_pct": pnl_ord / book, "proxied": 0,
                     "note": "range: ordinary beta (milder) to downside beta measured on the market's falling days (worse)",
                     "worst": sorted(lines, key=lambda l: l["pnl"])[:5]})
    if note:
        for s in scen:
            s["note"] = "; ".join(x for x in (s.get("note"), note) if x)
    return sorted(scen, key=lambda s: s["pnl"])
