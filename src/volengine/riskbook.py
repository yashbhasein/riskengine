"""Generic portfolio risk engine for any "book": the club, a member, a strategy, a sector.

A book is just a list of positions (symbol, quantity) with free-form tags (member, strategy,
sector, ...). Everything here works on any such list, so the same code answers "how risky is the
club", "how risky is member X", "how risky is strategy Y" and "what if I add this order".

Inputs come from a SNAPSHOT built once per evening from an engine run:
    per instrument: next-session intraday variance forecast (primary model with fallback),
                    overnight variance (from its own opening gaps), status and reasons,
                    beta to the market instrument, last price, average daily traded value,
                    number of sessions of history;
    correlations:   of daily open-to-close returns over the last `window` sessions,
                    shrunk toward their average and forced positive semi-definite.

Risk is close-to-close for one day: sigma_total^2 = intraday forecast + overnight variance.
VaR / expected shortfall use the normal approximation (1.645 and 2.063 sigma) and say so.
Nothing here sends orders or changes positions.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .portfolio import _shrink_psd

Z95, ES95 = 1.6449, 2.0627

DEFAULT_LIMITS = [
    {"id": "vol_vs_market", "label": "Book volatility vs market", "scope": "book", "max": 1.5, "unit": "x"},
    {"id": "var_pct", "label": "1-day VaR 95% as % of book value", "scope": "book", "max": 2.5, "unit": "%"},
    {"id": "name_share", "label": "Single name's share of book risk", "scope": "name", "max": 15.0, "unit": "%"},
    {"id": "group_share", "label": "Single sector's share of book risk", "scope": "sector", "max": 30.0, "unit": "%"},
    {"id": "adv_pct", "label": "Position as % of average daily traded value", "scope": "name", "max": 10.0, "unit": "%"},
    {"id": "low_confidence", "label": "Value without a main-model forecast", "scope": "book", "max": 25.0, "unit": "%"},
    {"id": "review_order", "label": "New order in a REVIEW name above", "scope": "order", "max": 25000.0, "unit": "Rs"},
]


# ----------------------------------------------------------------------------------------------- snapshot
def build_snapshot(run_dir: str, market_symbol: str = "NIFTYBEES", window: int = 126,
                   positions: Optional[list] = None, sectors: Optional[dict] = None,
                   limits: Optional[list] = None, extra: Optional[dict] = None) -> dict:
    with open(os.path.join(run_dir, "run_manifest.json")) as fh:
        man = json.load(fh)
    fdir = os.path.join(run_dir, "forecasts")
    cdir = os.path.join(run_dir, "cache_daily")
    syms = sorted(f[:-7] for f in os.listdir(fdir) if f.endswith(".csv.gz") and not f.startswith("_"))
    frames = {s: pd.read_csv(os.path.join(fdir, f"{s}.csv.gz"), index_col="date", parse_dates=["date"]) for s in syms}
    sectors = {k.upper(): v for k, v in (sectors or {}).items()}
    if market_symbol not in frames:
        market_symbol = "_MARKET_EW"
        frames[market_symbol] = pd.read_csv(os.path.join(fdir, "_MARKET_EW.csv.gz"), index_col="date", parse_dates=["date"])
    mk = frames[market_symbol]
    hist = mk.iloc[:-1].iloc[-window:]          # last `window` observed sessions (row -1 is the next session)
    m_oc = hist["oc"]
    mdaily = pd.read_csv(os.path.join(cdir, f"{market_symbol}.csv.gz"), index_col="date", parse_dates=["date"]) \
        if os.path.exists(os.path.join(cdir, f"{market_symbol}.csv.gz")) else pd.DataFrame()
    m_cc_all = np.log(mdaily["last_close"] / mdaily["last_close"].shift(1)) if "last_close" in mdaily else pd.Series(dtype=float)

    inst, oc_cols = {}, {}
    for s, fr in frames.items():
        if s.startswith("_") and s != market_symbol:
            continue
        nxt, past = fr.iloc[-1], fr.iloc[:-1]
        f_intra = float(nxt["F_primary"]) if pd.notna(nxt["F_primary"]) else float("nan")
        on = past["on_ret"].iloc[-window:] if "on_ret" in past else pd.Series(dtype=float)
        on = on[on.abs() < 0.25].dropna()
        on_var = float((on ** 2).mean()) if len(on) >= 20 else float("nan")
        daily = pd.read_csv(os.path.join(cdir, f"{s}.csv.gz"), index_col="date", parse_dates=["date"]) \
            if os.path.exists(os.path.join(cdir, f"{s}.csv.gz")) else pd.DataFrame()
        price = float(daily["last_close"].dropna().iloc[-1]) if "last_close" in daily and daily["last_close"].notna().any() else float("nan")
        if "volume_total" in daily and daily["volume_total"].notna().any():
            adv = float(daily["volume_total"].dropna().iloc[-20:].mean() * price)
        else:
            adv = float("nan")
        x = pd.concat([past["oc"].iloc[-window:], m_oc], axis=1, keys=["s", "m"]).dropna()
        beta_oc = float(np.cov(x["s"], x["m"])[0, 1] / x["m"].var()) if len(x) >= 40 and x["m"].var() > 0 else float("nan")
        # whole-day betas: close-to-close, which is what a portfolio actually experiences
        cc = np.log(daily["last_close"] / daily["last_close"].shift(1)) if "last_close" in daily else pd.Series(dtype=float)
        if "on_flag" in daily:
            cc[daily["on_flag"].fillna(False).astype(bool)] = np.nan
        y = pd.concat([cc, m_cc_all], axis=1, keys=["s", "m"]).dropna()
        yw = y.iloc[-window:]
        beta = float(np.cov(yw["s"], yw["m"])[0, 1] / yw["m"].var()) if len(yw) >= 40 and yw["m"].var() > 0 else beta_oc
        dn = y[y["m"] < -0.01]
        if len(dn) >= 8 and np.isfinite(beta):
            bd = float(np.polyfit(dn["m"], dn["s"], 1)[0])
            beta_down = (len(dn) * bd + 20 * beta) / (len(dn) + 20)   # shrink toward the ordinary beta
        else:
            beta_down = beta
        n_hist = int(np.isfinite(past["rv"].to_numpy(float)).sum())
        total = f_intra + (on_var if np.isfinite(on_var) else 0.0) if np.isfinite(f_intra) else float("nan")
        inst[s] = {
            "status": str(nxt["status"]), "reasons": str(nxt["reasons"]),
            "model": str(nxt["primary_model"]) if isinstance(nxt["primary_model"], str) else "",
            "level_pct": None if pd.isna(nxt["level_pct"]) else round(float(nxt["level_pct"]), 1),
            "var_intraday": f_intra, "var_overnight": on_var, "var_total": total,
            "vol_ann_pct": round(math.sqrt(total * 252) * 100, 2) if np.isfinite(total) else None,
            "move_1sd_pct": round(math.sqrt(total) * 100, 2) if np.isfinite(total) else None,
            "beta": None if not np.isfinite(beta) else round(beta, 3),
            "beta_down": None if not np.isfinite(beta_down) else round(beta_down, 3),
            "beta_intraday": None if not np.isfinite(beta_oc) else round(beta_oc, 3),
            "price": None if not np.isfinite(price) else price,
            "adv_value": None if not np.isfinite(adv) else round(adv),
            "hist_sessions": n_hist, "sector": sectors.get(s, "Unclassified"),
            "last_observed": str(past.index[np.isfinite(past["rv"].to_numpy(float))][-1].date()) if n_hist else "",
        }
        oc_cols[s] = past["oc"].iloc[-window:]
    names = [s for s in inst if np.isfinite(inst[s]["var_total"])]
    X = pd.DataFrame({s: oc_cols[s] for s in names})
    C = X.corr(min_periods=40).to_numpy()
    C = _shrink_psd(C, 0.2)
    snap = {
        "schema": "volengine.risk_snapshot.v1",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "for_session": man["calendar"]["next_session"], "data_last_session": man["calendar"]["last"],
        "market_symbol": market_symbol, "window": window,
        "instruments": {s: {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}
                        for s, d in inst.items()},
        "corr": {"symbols": names, "matrix": [[round(float(v), 4) for v in row] for row in C]},
        "positions": positions or [], "limits": limits or DEFAULT_LIMITS,
        "notes": ["1-day risk = forecast intraday variance + overnight variance from the stock's own gaps",
                  "VaR and expected shortfall use the normal approximation",
                  "correlations: daily open-to-close returns, last %d sessions, shrunk 20%% toward the average" % window],
    }
    if extra:
        snap.update(extra)
    return snap


# ----------------------------------------------------------------------------------------------- risk maths
class RiskModel:
    def __init__(self, snap: dict):
        self.snap = snap
        self.inst = snap["instruments"]
        self.idx = {s: i for i, s in enumerate(snap["corr"]["symbols"])}
        self.C = np.array(snap["corr"]["matrix"], dtype=float)
        self.market = snap["market_symbol"]

    def sigma(self, s: str) -> Optional[float]:
        v = self.inst.get(s, {}).get("var_total")
        return math.sqrt(v) if v is not None and v > 0 else None

    def book_risk(self, positions: Iterable[dict], group_by: Iterable[str] = ("sector",)) -> dict:
        """positions: dicts with symbol, quantity (and any tags). Returns book-level risk numbers."""
        agg = {}
        tags = {}
        for p in positions:
            s = str(p["symbol"]).upper()
            agg[s] = agg.get(s, 0.0) + float(p["quantity"])
            tags.setdefault(s, {}).update({k: v for k, v in p.items() if k not in ("symbol", "quantity")})
        rows, uncovered = [], []
        agg = {s: q for s, q in agg.items() if abs(q) > 1e-12}     # a fully sold position drops out
        for s, q in agg.items():
            d = self.inst.get(s)
            price = (d or {}).get("price")
            value = q * price if price else None
            sig = self.sigma(s)
            if d is None or value is None or sig is None or s not in self.idx:
                uncovered.append({"symbol": s, "quantity": q, "value": value,
                                  "why": "no data" if d is None else ("no forecast" if sig is None else "no correlation")})
                continue
            rows.append({"symbol": s, "quantity": q, "value": value, "sigma": sig, **tags.get(s, {})})
        gross = sum(abs(r["value"]) for r in rows) + sum(abs(u["value"] or 0) for u in uncovered)
        out = {"n_positions": len(agg), "covered": len(rows), "uncovered": uncovered, "gross_value": gross}
        if not rows:
            return out
        v = np.array([r["value"] for r in rows])
        sg = np.array([r["sigma"] for r in rows])
        ii = [self.idx[r["symbol"]] for r in rows]
        C = self.C[np.ix_(ii, ii)]
        s_vec = v * sg
        cov_s = C @ s_vec
        var = float(s_vec @ cov_s)
        sd = math.sqrt(max(var, 0.0))
        net = float(v.sum())
        rc = s_vec * cov_s / var if var > 0 else np.zeros(len(rows))
        beta = sum(r["value"] * (self.inst[r["symbol"]]["beta"] or 0.0) for r in rows) / net if net else float("nan")
        msig = self.sigma(self.market)
        # market share of risk from the SAME correlation model as the VaR: squared correlation of the book
        # with the market instrument (R-squared), so it is consistent and stays within 0-100%
        mi = self.idx.get(self.market)
        if mi is not None and var > 0:
            rho_m = self.C[ii, mi]
            sys_var = float((s_vec @ rho_m) ** 2)
        else:
            sys_var = float("nan")
        conf = sum(abs(r["value"]) for r in rows if self.inst[r["symbol"]]["model"] in ("LOGHAR",))
        per = []
        for r, c in zip(rows, rc):
            d = self.inst[r["symbol"]]
            per.append({"symbol": r["symbol"], "value": r["value"], "weight": r["value"] / net if net else None,
                        "risk_share": float(c), "vol_ann_pct": d["vol_ann_pct"], "status": d["status"],
                        "beta": d["beta"], "adv_pct": (abs(r["value"]) / d["adv_value"] * 100) if d.get("adv_value") else None,
                        **{k: r.get(k) for k in tags.get(r["symbol"], {})}})
        groups = {}
        for g in group_by:
            acc = {}
            for p in per:
                key = p.get(g) or (self.inst[p["symbol"]].get(g) if g == "sector" else None) or "Untagged"
                a = acc.setdefault(key, {"value": 0.0, "risk_share": 0.0, "n": 0})
                a["value"] += p["value"]
                a["risk_share"] += p["risk_share"]
                a["n"] += 1
            groups[g] = acc
        cal = self.snap.get("calibration") or {}
        k, kes = float(cal.get("k95", Z95)), float(cal.get("es_mult", ES95))
        beta_dn = sum(r["value"] * (self.inst[r["symbol"]].get("beta_down") or self.inst[r["symbol"]]["beta"] or 0.0)
                      for r in rows) / net if net else float("nan")
        out.update({
            "net_value": net, "sd_1d": sd, "vol_ann_pct": sd / abs(net) * math.sqrt(252) * 100 if net else None,
            "var95": k * sd, "es95": kes * sd, "var95_pct": k * sd / abs(net) * 100 if net else None,
            "var95_normal": Z95 * sd, "k95": k, "es_mult": kes, "beta_down": beta_dn,
            "beta": beta, "market_vol_ann_pct": msig * math.sqrt(252) * 100 if msig else None,
            "vol_vs_market": (sd / abs(net)) / msig if (msig and net) else None,
            "market_share": min(sys_var / var, 1.0) if var > 0 and np.isfinite(sys_var) else None,
            "diversification": float(np.abs(s_vec).sum() / sd) if sd > 0 else None,
            "main_model_value_pct": conf / sum(abs(r["value"]) for r in rows) * 100,
            "positions": sorted(per, key=lambda p: -p["risk_share"]), "groups": groups,
        })
        return out

    def check_limits(self, risk: dict, limits: Optional[list] = None) -> list:
        limits = limits or self.snap.get("limits") or DEFAULT_LIMITS
        res = []
        for lim in limits:
            if lim["scope"] == "order":
                continue
            if lim["id"] == "vol_vs_market":
                vals = [("book", risk.get("vol_vs_market"))]
            elif lim["id"] == "var_pct":
                vals = [("book", risk.get("var95_pct"))]
            elif lim["id"] == "low_confidence":
                mm = risk.get("main_model_value_pct")
                vals = [("book", None if mm is None else 100 - mm)]
            elif lim["id"] == "name_share":
                vals = [(p["symbol"], p["risk_share"] * 100) for p in risk.get("positions", [])]
            elif lim["id"] == "adv_pct":
                vals = [(p["symbol"], p["adv_pct"]) for p in risk.get("positions", [])]
            elif lim["id"] == "group_share":
                vals = [(k, a["risk_share"] * 100) for k, a in risk.get("groups", {}).get("sector", {}).items()]
            else:
                continue
            vals = [(k, x) for k, x in vals if x is not None]
            worst = max(vals, key=lambda kv: kv[1]) if vals else (None, None)
            res.append({**lim, "worst": worst[0], "value": worst[1],
                        "breach": worst[1] is not None and worst[1] > lim["max"],
                        "breaches": [k for k, x in vals if x > lim["max"]]})
        return res

    def what_if(self, positions: list, trades: list, group_by=("sector",)) -> dict:
        """trades: [{symbol, quantity (+ buys, - sells), tags...}]. Returns before, after and order notes."""
        before = self.book_risk(positions, group_by)
        after = self.book_risk(list(positions) + list(trades), group_by)
        notes = []
        lim = {l["id"]: l for l in (self.snap.get("limits") or DEFAULT_LIMITS)}
        for t in trades:
            d = self.inst.get(str(t["symbol"]).upper())
            if d is None:
                notes.append(f"{t['symbol']}: no data, risk not measured")
                continue
            val = abs(float(t["quantity"]) * (d.get("price") or 0))
            if d["status"] == "REVIEW" and "review_order" in lim and val > lim["review_order"]["max"]:
                notes.append(f"{t['symbol']} is in REVIEW and the order is Rs {val:,.0f}: add a reason for the IC")
            elif d["status"] in ("CAUTION", "REVIEW"):
                notes.append(f"{t['symbol']} is {d['status']}: {d['reasons']}")
            if d.get("hist_sessions", 0) < 126:
                notes.append(f"{t['symbol']} has only {d.get('hist_sessions', 0)} sessions of history: forecast is a fallback")
        return {"before": before, "after": after, "limits_before": self.check_limits(before),
                "limits_after": self.check_limits(after), "notes": notes}

    def strategy_check(self, strat: dict, positions: Optional[list] = None) -> dict:
        """Generic pre-session check. strat: instruments[], exposure ('long','short','neutral',
        'long_vol','short_vol'), tolerance_pct (1-day move it is built to survive), budget_pct
        (max share of club risk), implied_vol_pct (optional), event_day (bool)."""
        reasons, level = [], 0
        tol = float(strat.get("tolerance_pct") or 0)
        for s in strat.get("instruments", []):
            d = self.inst.get(s.upper())
            if d is None or d.get("move_1sd_pct") is None:
                reasons.append(f"{s}: no forecast")
                level = max(level, 2)
                continue
            if d["status"] == "REVIEW":
                reasons.append(f"{s} in REVIEW: {d['reasons']}")
                level = max(level, 2)
            elif d["status"] == "CAUTION":
                reasons.append(f"{s} in CAUTION")
                level = max(level, 1)
            mv = d["move_1sd_pct"]
            if tol:
                if mv > tol:
                    reasons.append(f"{s}: expected 1-sigma move {mv:.2f}% exceeds tolerance {tol:.2f}%")
                    level = max(level, 2)
                elif mv > 0.75 * tol:
                    reasons.append(f"{s}: expected 1-sigma move {mv:.2f}% is near tolerance {tol:.2f}%")
                    level = max(level, 1)
            iv = strat.get("implied_vol_pct")
            if iv and d.get("vol_ann_pct"):
                fv = d["vol_ann_pct"]
                if strat.get("exposure") == "short_vol" and iv < fv:
                    reasons.append(f"{s}: implied {iv:.1f}% below forecast {fv:.1f}%: premium does not cover expected movement")
                    level = max(level, 1)
                if strat.get("exposure") == "long_vol" and iv > 1.5 * fv:
                    reasons.append(f"{s}: implied {iv:.1f}% is over 1.5x forecast {fv:.1f}%: protection is expensive")
                    level = max(level, 1)
        if strat.get("event_day"):
            reasons.append("event day flagged by club management")
            level = max(level, 2)
        if positions and strat.get("budget_pct"):
            # budget = the strategy's share of club risk (its risk contribution, so diversification counts)
            r = self.book_risk(positions, group_by=("strategy",))
            g = r.get("groups", {}).get("strategy", {}).get(strat.get("name"))
            if g:
                used = g["risk_share"] * 100
                if used > float(strat["budget_pct"]):
                    reasons.append(f"carries {used:.1f}% of club risk, budget {strat['budget_pct']}%")
                    level = max(level, 2)
                elif used > 0.8 * float(strat["budget_pct"]):
                    reasons.append(f"carries {used:.1f}% of club risk, near budget {strat['budget_pct']}%")
                    level = max(level, 1)
        return {"recommendation": ["GO", "REDUCE", "PAUSE"][level], "reasons": reasons or ["all checks clear"]}
