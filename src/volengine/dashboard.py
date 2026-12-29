"""Static, self-contained HTML dashboard (no server, no internet needed).

All data is embedded as JSON; charts are drawn with inline SVG by a small script.
Open the file in any browser.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .backtest import MARKET


def _r(x, nd=3):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return None if not np.isfinite(f) else round(f, nd)


def _records(df: pd.DataFrame, nd=4) -> list:
    if df is None or df.empty:
        return []
    out = []
    for rec in df.to_dict("records"):
        out.append({k: (_r(v, nd) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else v)
                    for k, v in rec.items()})
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _vol(x):
    return np.sqrt(np.asarray(x, float) * 252) * 100


def _series(fr: pd.DataFrame, history: int) -> dict:
    f = fr.iloc[-history:]
    return {
        "d": [str(d.date()) for d in f.index],
        "fc": [_r(v, 2) for v in f["vol_ann_pct"]],
        "rv": [_r(v, 2) for v in _vol(f["rv"])],
        "st": [str(s)[0] if isinstance(s, str) else "U" for s in f["status"]],
        "lv": [_r(v, 0) for v in f["level_pct"]],
    }


def build(run_dir: str, portfolio_dir: str | None = None, history: int = 250, out_path: str | None = None) -> str:
    with open(os.path.join(run_dir, "run_manifest.json")) as fh:
        man = json.load(fh)
    rd = lambda n: pd.read_csv(os.path.join(run_dir, n)) if os.path.exists(os.path.join(run_dir, n)) else pd.DataFrame()
    latest = rd("latest_status.csv")
    inv = rd("inventory.csv")
    data_dir = man.get("data_dir", "")
    synthetic = os.path.exists(os.path.join(data_dir, "README_SYNTHETIC.txt")) or (
        len(inv) > 0 and inv["symbol"].astype(str).str.startswith("SYN").all())

    stocks = {}
    for s in latest["symbol"]:
        p = os.path.join(run_dir, "forecasts", f"{s}.csv.gz")
        fr = pd.read_csv(p, index_col="date", parse_dates=["date"])
        stocks[s] = _series(fr, history)

    pc = rd("per_stock_common.csv")
    hist = {}
    if not pc.empty:
        for m in pc["model"].unique():
            if m == man["config"]["model"]["benchmark"]:
                continue
            hist[m] = [_r(v, 5) for v in pc.loc[pc["model"] == m, "qlike_diff_vs_bench"]]
    dq_cols = ["rows_read", "rows_bad_timestamp", "rows_holdout_dropped", "rows_bad_price", "rows_duplicate_ts",
               "rows_outside_session", "sessions_complete", "sessions_incomplete", "sessions_suspect",
               "sessions_zero_rv", "sessions_no_volume", "zero_volume_bars", "stale_return_bars", "overnight_flags"]
    dq_tot = {c: int(pd.to_numeric(inv[c], errors="coerce").fillna(0).sum()) for c in dq_cols if c in inv}
    inv_rows = _records(inv[[c for c in ["symbol", "status", "eval_status", "first_date", "last_date", "sessions_complete",
                                          "sessions_incomplete", "sessions_suspect", "overnight_flags", "zero_volume_bars",
                                          "common_dates", "bar_label", "message"] if c in inv]], 4)

    port = None
    if portfolio_dir and os.path.exists(os.path.join(portfolio_dir, "summary.json")):
        with open(os.path.join(portfolio_dir, "summary.json")) as fh:
            psum = json.load(fh)
        ts = pd.read_csv(os.path.join(portfolio_dir, "timeseries.csv"), index_col="date", parse_dates=["date"]).iloc[-history:]
        ph = pd.read_csv(os.path.join(portfolio_dir, "latest_holdings.csv"))
        port = {
            "summary": psum, "holdings": _records(ph, 4),
            "d": [str(d.date()) for d in ts.index],
            "mkt": [_r(v, 2) for v in ts["market_vol_ann_pct"]],
            "bu": [_r(v, 2) for v in ts["bu_vol_ann_pct"]],
            "dir": [_r(v, 2) for v in ts["direct_vol_ann_pct"]],
            "prv": [_r(v, 2) for v in _vol(ts["port_rv"])],
            "mrv": [_r(v, 2) for v in _vol(ts["market_rv"])],
            "sys": [_r(v, 3) for v in ts["sys_share"]],
            "rel": [_r(v, 3) for v in ts["rel_vol"]],
            "st": [str(s)[0] for s in ts["portfolio_status"]],
            "mst": [str(s)[0] for s in ts["market_status"]],
            "reasons": [str(s) for s in ts["portfolio_reasons"]],
        }

    payload = {
        "meta": {"created": man["created"], "engine": man["engine_version"], "code_hash": man["code_hash"],
                 "config_hash": man["config_hash"], "n_files": man["n_files"], "n_ok": man["n_loaded_ok"],
                 "n_eval": man["n_evaluated"], "calendar": man["calendar"], "holdout_sealed": man["holdout_sealed"],
                 "holdout_start": man["config"]["data"]["holdout_start"], "synthetic": bool(synthetic),
                 "eval": [man["config"]["eval"]["eval_start"], man["config"]["eval"]["eval_end"]],
                 "primary": man["config"]["model"]["primary"], "benchmark": man["config"]["model"]["benchmark"],
                 "market_def": man["market_proxy"]["definition"], "filter": man["config"]["filter"],
                 "portfolio_cfg": man["config"]["portfolio"]},
        "market_symbol": MARKET,
        "latest": _records(latest, 4),
        "stocks": stocks,
        "common": _records(rd("common_summary.csv"), 5), "pairwise": _records(rd("pairwise_summary.csv"), 5),
        "annual": _records(rd("annual_summary.csv"), 5), "panel": _records(rd("panel_dm.csv"), 6),
        "hist": hist, "dq": dq_tot, "inventory": inv_rows, "portfolio": port,
    }
    payload = _clean(payload)
    html = TEMPLATE.replace("/*__DATA__*/", json.dumps(payload, separators=(",", ":"), allow_nan=False, default=str).replace("</", "<\\/"))
    out_path = out_path or os.path.join(run_dir, "dashboard.html")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out_path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Volatility Engine - Risk Filter Dashboard</title>
<style>
:root{color-scheme:light;--bg:#f6f6f4;--surface:#fcfcfb;--line:#e4e3df;--grid:#ecebe7;--t1:#0b0b0b;--t2:#52514e;--t3:#7a7975;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--real:#9a9893;
--good:#0ca30c;--warn:#fab219;--serious:#ec835a;--crit:#d03b3b;--na:#b9b8b3;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--bg:#121211;--surface:#1a1a19;--line:#2e2e2b;--grid:#262624;--t1:#f0efec;--t2:#c3c2b7;--t3:#8f8e88;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--real:#6e6d68;--na:#55544f}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#121211;--surface:#1a1a19;--line:#2e2e2b;--grid:#262624;--t1:#f0efec;--t2:#c3c2b7;--t3:#8f8e88;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--real:#6e6d68;--na:#55544f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--t1);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:18px 24px 0;display:flex;flex-wrap:wrap;gap:12px;align-items:baseline;justify-content:space-between}
h1{font-size:19px;margin:0;font-weight:650}h2{font-size:15px;margin:0 0 10px;font-weight:650}h3{font-size:13px;margin:14px 0 6px;color:var(--t2);font-weight:600}
.sub{color:var(--t2);font-size:12.5px}
.banner{margin:12px 24px 0;padding:9px 12px;border-radius:8px;border:1px solid var(--line);background:var(--surface);font-size:12.5px;color:var(--t2)}
.banner b{color:var(--t1)}.banner.synth{border-color:var(--warn)}
nav{display:flex;gap:2px;padding:12px 24px 0;border-bottom:1px solid var(--line);overflow-x:auto}
nav button{background:none;border:0;border-bottom:2px solid transparent;color:var(--t2);padding:8px 12px;font:inherit;cursor:pointer;white-space:nowrap}
nav button.on{color:var(--t1);border-bottom-color:var(--accent);font-weight:600}
main{padding:18px 24px 40px;max-width:1400px}
.grid{display:grid;gap:14px}.g2{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}.g4{grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;min-width:0}
.kpi .lab{font-size:12px;color:var(--t2)}.kpi .val{font-size:26px;font-weight:650;margin-top:2px;font-variant-numeric:tabular-nums}.kpi .note{font-size:12px;color:var(--t3);margin-top:2px}
.pill{display:inline-flex;align-items:center;gap:6px;padding:2px 9px 2px 7px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--line);white-space:nowrap}
.pill i{width:9px;height:9px;border-radius:50%;display:inline-block}
.reasons{font-size:12.5px;color:var(--t2);margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--t2);font-weight:600;cursor:pointer;user-select:none;position:sticky;top:0;background:var(--surface)}
td.n,th.n{text-align:right}tr.click{cursor:pointer}tr.click:hover td{background:var(--grid)}
.tablewrap{max-height:520px;overflow:auto}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
input,select{font:inherit;color:var(--t1);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
.chart{position:relative}.chart svg{display:block;width:100%;overflow:visible}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--t2);margin-bottom:4px}
.legend span{display:inline-flex;align-items:center;gap:6px}.legend i{width:14px;height:2px;display:inline-block;border-radius:1px}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:7px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);white-space:nowrap;display:none;z-index:5}
.tip .r{display:flex;justify-content:space-between;gap:14px}.tip .k{color:var(--t2)}
.muted{color:var(--t3)}.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
.statusbar{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}
p{margin:6px 0}ul{margin:6px 0;padding-left:20px}li{margin:3px 0}
.theme{background:none;border:1px solid var(--line);color:var(--t2);border-radius:6px;padding:4px 9px;cursor:pointer;font:inherit;font-size:12px}
.hidden{display:none}
</style></head><body>
<header><div><h1>Volatility Engine — advisory risk filter</h1>
<div class="sub" id="hdr"></div></div><button class="theme" id="themeBtn">Theme</button></header>
<div class="banner" id="banner"></div>
<nav id="tabs"></nav>
<main id="main"></main>
<script>
const D=/*__DATA__*/;
const ST={N:["NORMAL","var(--good)"],C:["CAUTION","var(--warn)"],R:["REVIEW","var(--crit)"],U:["UNAVAILABLE","var(--na)"]};
const fmt=(v,d=1)=>v==null||!isFinite(v)?"—":Number(v).toFixed(d);
const pct=(v,d=0)=>v==null||!isFinite(v)?"—":(100*v).toFixed(d)+"%";
const el=(t,a={},h="")=>{const e=document.createElement(t);for(const k in a)e.setAttribute(k,a[k]);if(h!=null)e.innerHTML=h;return e};
const pill=s=>{const k=(s||"U")[0];const[l,c]=ST[k]||ST.U;const icon={N:"✓",C:"!",R:"!!",U:"?"}[k]||"?";return `<span class="pill"><i style="background:${c}"></i>${icon} ${l}</span>`};
const esc=s=>String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));

// ---------- header
const M=D.meta;
document.getElementById("hdr").textContent=`Run ${M.created} · engine ${M.engine} · code ${M.code_hash} · config ${M.config_hash} · ${M.n_ok}/${M.n_files} files loaded, ${M.n_eval} evaluated · calendar ${M.calendar.first} → ${M.calendar.last}`;
document.getElementById("banner").innerHTML=(M.synthetic?`<b>SYNTHETIC DATA.</b> These numbers come from generated test data, not the market. `:"")+
 (M.holdout_sealed?`<b>Historical preview, not live risk.</b> Statuses are advisory review prompts for the session dated ${M.calendar.next_session} (next after the last data). Data on/after ${M.holdout_start} is sealed out. `
  :`<b>Live run</b> on data up to the close of ${M.calendar.last}. Statuses are advisory review prompts for the session dated ${M.calendar.next_session} (next weekday; check exchange holidays). `)+
 `Target: next-session open-to-close (intraday) variance — overnight gaps are not included. Thresholds are exploratory.`;
if(M.synthetic)document.getElementById("banner").classList.add("synth");
document.getElementById("themeBtn").onclick=()=>{const r=document.documentElement;const dark=r.dataset.theme?r.dataset.theme==="dark":matchMedia("(prefers-color-scheme:dark)").matches;r.dataset.theme=dark?"light":"dark";render(cur)};

// ---------- line chart with crosshair tooltip (one y-axis)
function niceTicks(lo,hi,count=4){if(hi<=lo)hi=lo+1;const raw=(hi-lo)/count,mag=Math.pow(10,Math.floor(Math.log10(raw))),r=raw/mag;const step=(r<=1?1:r<=2?2:r<=2.5?2.5:r<=5?5:10)*mag;
  const a=Math.floor(lo/step)*step,b=Math.ceil(hi/step)*step,t=[];for(let v=a;v<=b+step*1e-9;v+=step)t.push(+v.toFixed(10));return t}
function lineChart(host,{x,series,height=240,yfmt=v=>fmt(v,1),ylab="",strip=null,ymax=null}){
  host.innerHTML="";const wrap=el("div",{class:"chart"});host.appendChild(wrap);
  const lg=el("div",{class:"legend"});series.forEach(s=>lg.innerHTML+=s.dash?`<span><i style="height:0;background:none;border-top:2px dashed ${s.color}"></i>${esc(s.name)}</span>`:`<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`);
  if(series.length>1)wrap.appendChild(lg);
  const W=Math.max(320,host.clientWidth||640),H=height,pl=48,pr=10,pt=8,pb=strip?40:24;
  let lo=Infinity,hi=-Infinity;series.forEach(s=>s.values.forEach(v=>{if(v!=null&&isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}}));
  if(!isFinite(lo)){wrap.innerHTML+=`<p class="muted">No data.</p>`;return}
  lo=Math.min(0,lo);if(ymax!=null)hi=Math.min(hi,ymax);const nt=niceTicks(lo,hi);lo=nt[0];hi=nt[nt.length-1];const n=x.length;
  const X=i=>pl+(W-pl-pr)*(n<=1?0.5:i/(n-1)),Y=v=>pt+(H-pt-pb)*(1-(v-lo)/(hi-lo));
  const ns="http://www.w3.org/2000/svg";const svg=document.createElementNS(ns,"svg");svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.setAttribute("height",H);
  let g="";for(const v of nt){const y=Y(v);g+=`<line x1="${pl}" x2="${W-pr}" y1="${y}" y2="${y}" stroke="var(--grid)"/><text x="${pl-6}" y="${y+4}" text-anchor="end" font-size="11" fill="var(--t3)">${yfmt(v)}</text>`}
  const xt=Math.min(6,n);for(let k=0;k<xt;k++){const i=Math.round(k*(n-1)/Math.max(1,xt-1));g+=`<text x="${X(i)}" y="${H-pb+15}" text-anchor="middle" font-size="11" fill="var(--t3)">${x[i].slice(0,7)}</text>`}
  if(ylab)g+=`<text x="${pl}" y="${pt-0}" font-size="11" fill="var(--t3)" dy="-1">${esc(ylab)}</text>`;
  series.forEach(s=>{let d="",pen=false;s.values.forEach((v,i)=>{if(v==null||!isFinite(v)){pen=false;return}d+=(pen?"L":"M")+X(i).toFixed(1)+","+Y(v).toFixed(1);pen=true});
    g+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w||2}" ${s.dash?'stroke-dasharray="4 3"':""} stroke-linejoin="round" stroke-linecap="round" opacity="${s.op||1}"/>`});
  if(strip){const bw=(W-pl-pr)/n;strip.forEach((c,i)=>{const col=(ST[c]||ST.U)[1];g+=`<rect x="${X(i)-bw/2}" y="${H-14}" width="${Math.max(bw-0.5,0.6)}" height="10" fill="${col}"/>`});
    g+=`<text x="${pl-6}" y="${H-5}" text-anchor="end" font-size="10" fill="var(--t3)">status</text>`}
  g+=`<line id="cx" y1="${pt}" y2="${H-pb}" stroke="var(--t3)" stroke-width="1" visibility="hidden"/>`;
  svg.innerHTML=g;wrap.appendChild(svg);
  const tip=el("div",{class:"tip"});wrap.appendChild(tip);const cx=svg.querySelector("#cx");
  svg.addEventListener("mousemove",ev=>{const r=svg.getBoundingClientRect();const px=(ev.clientX-r.left)*W/r.width;let i=Math.round((px-pl)/(W-pl-pr)*(n-1));i=Math.max(0,Math.min(n-1,i));
    cx.setAttribute("x1",X(i));cx.setAttribute("x2",X(i));cx.setAttribute("visibility","visible");
    let h=`<div><b>${x[i]}</b></div>`;series.forEach(s=>h+=`<div class="r"><span class="k"><span style="color:${s.color}">●</span> ${esc(s.name)}</span><span>${yfmt(s.values[i])}</span></div>`);
    if(strip)h+=`<div class="r"><span class="k">status</span><span>${(ST[strip[i]]||ST.U)[0]}</span></div>`;
    tip.innerHTML=h;tip.style.display="block";const tx=(X(i)/W)*r.width;tip.style.left=Math.min(tx+12,r.width-tip.offsetWidth-4)+"px";tip.style.top=(lg.parentNode?28:6)+"px"});
  svg.addEventListener("mouseleave",()=>{tip.style.display="none";cx.setAttribute("visibility","hidden")});
}
// ---------- histogram
function histogram(host,vals,{bins=30,xfmt=v=>fmt(v,3),color="var(--s1)",zero=true}){
  host.innerHTML="";const v=vals.filter(x=>x!=null&&isFinite(x));if(!v.length){host.innerHTML='<p class="muted">No data.</p>';return}
  const W=Math.max(320,host.clientWidth||600),H=200,pl=40,pr=34,pt=8,pb=26;let lo=Math.min(...v),hi=Math.max(...v);if(zero){lo=Math.min(lo,0);hi=Math.max(hi,0)}if(hi===lo){hi=lo+1e-6}
  const bw=(hi-lo)/bins,c=new Array(bins).fill(0);v.forEach(x=>c[Math.min(bins-1,Math.floor((x-lo)/bw))]++);const cm=Math.max(...c);
  const X=x=>pl+(W-pl-pr)*(x-lo)/(hi-lo),Y=k=>pt+(H-pt-pb)*(1-k/cm);
  let g="";for(let k=0;k<=3;k++){const y=Y(cm*k/3);g+=`<line x1="${pl}" x2="${W-pr}" y1="${y}" y2="${y}" stroke="var(--grid)"/><text x="${pl-6}" y="${y+4}" text-anchor="end" font-size="11" fill="var(--t3)">${Math.round(cm*k/3)}</text>`}
  c.forEach((k,i)=>{if(!k)return;const x0=X(lo+i*bw)+1,x1=X(lo+(i+1)*bw)-1,y=Y(k);g+=`<path d="M${x0},${H-pb}V${y+3}Q${x0},${y} ${x0+3},${y}H${x1-3}Q${x1},${y} ${x1},${y+3}V${H-pb}Z" fill="${color}"><title>${k} stocks in [${xfmt(lo+i*bw)}, ${xfmt(lo+(i+1)*bw)})</title></path>`});
  if(zero){const z=X(0);g+=`<line x1="${z}" x2="${z}" y1="${pt}" y2="${H-pb}" stroke="var(--t2)" stroke-dasharray="3 3"/><text x="${z>W/2?z-4:z+4}" y="${pt+10}" text-anchor="${z>W/2?"end":"start"}" font-size="11" fill="var(--t2)">0 = same as benchmark</text>`}
  for(let k=0;k<=4;k++){const x=lo+(hi-lo)*k/4;g+=`<text x="${X(x)}" y="${H-8}" text-anchor="middle" font-size="11" fill="var(--t3)">${xfmt(x)}</text>`}
  host.innerHTML=`<svg viewBox="0 0 ${W} ${H}" height="${H}" style="width:100%">${g}</svg>`;
}
// ---------- horizontal bars (risk contribution)
function hbars(host,rows,{label,value,fmtv=v=>pct(v,1),color="var(--s2)"}){
  const max=Math.max(...rows.map(r=>Math.abs(r[value]||0)),1e-9);let h="";
  rows.forEach(r=>{const v=r[value]||0;h+=`<div style="display:grid;grid-template-columns:110px 1fr 60px;gap:8px;align-items:center;margin:5px 0;font-size:12.5px"><span>${esc(r[label])}</span>
   <div style="height:12px;background:var(--grid);border-radius:4px;position:relative" title="${esc(r[label])}: ${fmtv(v)}"><div style="position:absolute;left:0;top:0;bottom:0;width:${100*Math.abs(v)/max}%;background:${color};border-radius:4px"></div></div><span style="text-align:right">${fmtv(v)}</span></div>`});
  host.innerHTML=h;
}
// ---------- sortable table
function table(host,rows,cols,{onclick=null,filter=null}={}){
  let sk=null,sd=1;const draw=()=>{let rs=filter?rows.filter(filter):rows.slice();if(sk){const c=cols.find(c=>c.k===sk);rs.sort((a,b)=>{const x=c.sv?c.sv(a):a[sk],y=c.sv?c.sv(b):b[sk];return (x==null)-(y==null)||(x<y?-sd:x>y?sd:0)})}
    let h="<table><thead><tr>"+cols.map(c=>`<th class="${c.n?"n":""}" data-k="${c.k}">${c.h}${sk===c.k?(sd>0?" ▲":" ▼"):""}</th>`).join("")+"</tr></thead><tbody>";
    rs.forEach((r,i)=>h+=`<tr class="${onclick?"click":""}" data-i="${rows.indexOf(r)}">`+cols.map(c=>`<td class="${c.n?"n":""}">${c.f?c.f(r[c.k],r):esc(r[c.k])}</td>`).join("")+"</tr>");
    host.innerHTML=`<div class="tablewrap">${h}</tbody></table></div><div class="muted" style="font-size:12px;margin-top:4px">${rs.length} rows</div>`;
    host.querySelectorAll("th").forEach(th=>th.onclick=()=>{const k=th.dataset.k;sd=sk===k?-sd:1;sk=k;draw()});
    if(onclick)host.querySelectorAll("tr.click").forEach(tr=>tr.onclick=()=>onclick(rows[+tr.dataset.i]))};
  draw();return draw;
}

// ---------- pages
const TABS=[["overview","Overview"],["mvp","Market vs portfolio"],["screener","Screener"],["detail","Stock detail"],["models","Model evaluation"],["dq","Data quality"],["method","Method & limits"]];
let cur="overview",selected=null;
const nav=document.getElementById("tabs");TABS.forEach(([k,l])=>{const b=el("button",{},l);b.onclick=()=>{cur=k;render(k)};b.dataset.k=k;nav.appendChild(b)});
const stocksOnly=D.latest.filter(r=>r.symbol!==D.market_symbol);
const mkt=D.latest.find(r=>r.symbol===D.market_symbol);
function counts(){const c={NORMAL:0,CAUTION:0,REVIEW:0,UNAVAILABLE:0};stocksOnly.forEach(r=>c[r.status]=(c[r.status]||0)+1);return c}

function render(k){
 nav.querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.k===k));
 const m=document.getElementById("main");m.innerHTML="";
 ({overview,mvp,screener,detail,models,dq,method})[k](m);
}
function overview(m){
 const c=counts(),P=D.portfolio;
 m.innerHTML=`<div class="grid g4">
  <div class="card kpi"><div class="lab">Market (${esc(D.market_symbol)}) — next session</div><div class="val">${fmt(mkt?.vol_ann_pct)}%</div><div class="note">forecast vol, annualised · ${pill(mkt?.status)}</div><div class="reasons">${esc(mkt?.reasons)}</div></div>
  <div class="card kpi"><div class="lab">Your portfolio — next session</div><div class="val">${P?fmt(P.summary.portfolio_vol_ann_pct_direct)+"%":"—"}</div><div class="note">${P?"forecast vol · "+pill(P.summary.portfolio_status):"no holdings file supplied"}</div><div class="reasons">${P?esc(P.summary.portfolio_reasons):'Run <span class="mono">volengine portfolio</span> to add it.'}</div></div>
  <div class="card kpi"><div class="lab">Portfolio vs market</div><div class="val">${P?fmt(P.summary.relative_vol,2)+"×":"—"}</div><div class="note">${P?`beta ${fmt(P.summary.beta_p,2)} · ${pct(Math.min(P.summary.systematic_share,1))} of risk from the market`:""}</div></div>
  <div class="card kpi"><div class="lab">Universe status mix</div><div class="val">${c.REVIEW+c.CAUTION} <span style="font-size:14px;color:var(--t2)">flagged</span></div><div class="note">${pill("REVIEW")} ${c.REVIEW} &nbsp; ${pill("CAUTION")} ${c.CAUTION}<br>${pill("NORMAL")} ${c.NORMAL} &nbsp; ${pill("UNAVAILABLE")} ${c.UNAVAILABLE}</div></div>
 </div>
 <div class="grid g2" style="margin-top:14px"><div class="card"><h2>Market forecast vs realized (annualised vol %)</h2><div id="mk"></div><p class="muted" style="font-size:12px">The forecast for each day was made the evening before. Realized is what then happened. Bottom strip: filter status.</p></div>
 <div class="card"><h2>Stocks needing review</h2><div id="rv"></div></div></div>
 <div class="card" style="margin-top:14px"><h2>How to read a status</h2><div class="statusbar">${pill("NORMAL")}${pill("CAUTION")}${pill("REVIEW")}${pill("UNAVAILABLE")}</div>
 <p><b>NORMAL</b> — forecast below the ${M.filter.elevated_pct}th percentile of this name's own last ${M.filter.level_lookback} forecasts and nothing questions the model. <b>CAUTION</b> — elevated forecast, or the model's recent record, its agreement with other models, a jump or a fallback gives a reason to look. <b>REVIEW</b> — forecast in the top ${100-M.filter.extreme_pct}%, or elevated <i>and</i> doubtful. <b>UNAVAILABLE</b> — no trustworthy forecast (missing data or too little history).</p>
 <p class="muted">A high forecast is not a sell signal and a low forecast is not "safe". The status says where to spend analyst attention.</p></div>`;
 const s=D.stocks[D.market_symbol];
 if(s)lineChart(m.querySelector("#mk"),{x:s.d,series:[{name:"Forecast",values:s.fc,color:"var(--s1)"},{name:"Realized",values:s.rv,color:"var(--real)",w:1.2}],strip:s.st,yfmt:v=>fmt(v,0)});
 const rows=stocksOnly.filter(r=>r.status==="REVIEW").sort((a,b)=>(b.level_pct||0)-(a.level_pct||0)).slice(0,15);
 table(m.querySelector("#rv"),rows,[{k:"symbol",h:"Symbol"},{k:"vol_ann_pct",h:"Vol %",n:1,f:v=>fmt(v)},{k:"level_pct",h:"Pctile",n:1,f:v=>fmt(v,0)},{k:"reasons",h:"Why",f:v=>`<span class="muted">${esc(v)}</span>`}],{onclick:r=>{selected=r.symbol;cur="detail";render("detail")}});
 if(!rows.length)m.querySelector("#rv").innerHTML='<p class="muted">No stock is in REVIEW for the next session.</p>';
}
function mvp(m){
 const P=D.portfolio;
 if(!P){m.innerHTML=`<div class="card"><h2>No portfolio loaded</h2><p>Create a holdings CSV with columns <span class="mono">symbol,weight</span> (or <span class="mono">symbol,quantity[,price]</span>) and run:</p><pre class="mono">volengine portfolio --run &lt;run_dir&gt; --holdings my_holdings.csv</pre><p>The dashboard is regenerated with this tab filled in.</p></div>`;return}
 const S=P.summary;
 m.innerHTML=`<div class="grid g4">
 <div class="card kpi"><div class="lab">Market forecast vol</div><div class="val">${fmt(S.market_vol_ann_pct)}%</div><div class="note">${pill(S.market_status)}</div></div>
 <div class="card kpi"><div class="lab">Portfolio forecast vol</div><div class="val">${fmt(S.portfolio_vol_ann_pct_direct)}%</div><div class="note">direct · bottom-up ${fmt(S.portfolio_vol_ann_pct_bottom_up)}% · ${pill(S.portfolio_status)}</div></div>
 <div class="card kpi"><div class="lab">Relative risk</div><div class="val">${fmt(S.relative_vol,2)}×</div><div class="note">portfolio ÷ market forecast vol (bottom-up). CAUTION above ${M.portfolio_cfg.relative_high}×</div></div>
 <div class="card kpi"><div class="lab">Where the risk comes from</div><div class="val">${pct(Math.min(S.systematic_share,1))}</div><div class="note">market-driven (beta ${fmt(S.beta_p,2)}); ${pct(1-Math.min(S.systematic_share,1))} stock-specific · diversification ratio ${fmt(S.diversification_ratio,2)}</div></div></div>
 <div class="card" style="margin-top:14px"><h2>Status for ${esc(S.for_session)}</h2><div>${pill(S.portfolio_status)} <span class="reasons">${esc(S.portfolio_reasons)}</span></div></div>
 <div class="grid g2" style="margin-top:14px">
  <div class="card"><h2>Forecast vol: market vs your portfolio (annualised %)</h2><div id="c1"></div><p class="muted" style="font-size:12px">Strip: portfolio status.</p></div>
  <div class="card"><h2>Portfolio forecast vs realized (annualised %)</h2><div id="c2"></div></div>
  <div class="card"><h2>Share of portfolio risk explained by the market</h2><div id="c3"></div><p class="muted" style="font-size:12px">β²·σ²(market) ÷ σ²(portfolio), capped at 100%. High = diversifying among these names won't help; only hedging or reducing market exposure would.</p></div>
  <div class="card"><h2>Risk contribution by holding (next session)</h2><div id="c4"></div><p class="muted" style="font-size:12px">Share of portfolio variance. Sums to 100%. Weight ≠ risk: a 15% position can carry 30% of the risk.</p></div>
 </div>
 <div class="card" style="margin-top:14px"><h2>Holdings</h2><div id="ht"></div></div>
 <div class="card" style="margin-top:14px"><h2>How well did each portfolio forecast work? (evaluation window)</h2><div id="ev"></div><p class="muted" style="font-size:12px">QLIKE: lower is better. Calibration: realized ÷ forecast on average — 1.00 is perfect, above 1 means risk was under-forecast.</p></div>
 <div class="card" style="margin-top:14px"><h2>Assumptions</h2><ul>${S.assumptions.map(a=>`<li>${esc(a)}</li>`).join("")}</ul></div>`;
 lineChart(m.querySelector("#c1"),{x:P.d,series:[{name:"Market",values:P.mkt,color:"var(--s1)"},{name:"Portfolio (direct)",values:P.dir,color:"var(--s2)"},{name:"Portfolio (bottom-up)",values:P.bu,color:"var(--s2)",dash:1,w:1.5}],strip:P.st,yfmt:v=>fmt(v,0)});
 lineChart(m.querySelector("#c2"),{x:P.d,series:[{name:"Forecast (direct)",values:P.dir,color:"var(--s2)"},{name:"Realized",values:P.prv,color:"var(--real)",w:1.2}],yfmt:v=>fmt(v,0)});
 lineChart(m.querySelector("#c3"),{x:P.d,series:[{name:"Market share of risk",values:P.sys.map(v=>v==null?null:100*v),color:"var(--s3)"}],yfmt:v=>fmt(v,0)+"%",height:200,ymax:100});
 hbars(m.querySelector("#c4"),P.holdings,{label:"symbol",value:"risk_contribution"});
 table(m.querySelector("#ht"),P.holdings,[{k:"symbol",h:"Symbol"},{k:"weight",h:"Weight",n:1,f:v=>pct(v,1)},{k:"forecast_vol_ann_pct",h:"Forecast vol %",n:1,f:v=>fmt(v)},{k:"beta",h:"Beta",n:1,f:v=>fmt(v,2)},{k:"risk_contribution",h:"Risk contrib.",n:1,f:v=>pct(v,1)},{k:"status",h:"Status",f:v=>pill(v)},{k:"reasons",h:"Why",f:v=>`<span class="muted">${esc(v)}</span>`}],{onclick:r=>{selected=r.symbol;cur="detail";render("detail")}});
 table(m.querySelector("#ev"),S.evaluation,[{k:"forecast",h:"Forecast"},{k:"n",h:"Sessions",n:1},{k:"qlike",h:"QLIKE",n:1,f:v=>fmt(v,4)},{k:"calibration",h:"Calibration",n:1,f:v=>fmt(v,3)}]);
}
function screener(m){
 m.innerHTML=`<div class="card"><h2>All instruments — next session</h2><div class="controls"><input id="q" placeholder="Search symbol"><select id="fs"><option value="">All statuses</option><option>REVIEW</option><option>CAUTION</option><option>NORMAL</option><option>UNAVAILABLE</option></select><span class="muted" style="font-size:12px">Click a row for its history. Click a header to sort.</span></div><div id="t"></div></div>`;
 const q=m.querySelector("#q"),fs=m.querySelector("#fs");
 const draw=table(m.querySelector("#t"),D.latest,[{k:"symbol",h:"Symbol"},{k:"status",h:"Status",f:v=>pill(v),sv:r=>-({NORMAL:0,CAUTION:1,REVIEW:2,UNAVAILABLE:-1}[r.status])},{k:"vol_ann_pct",h:"Forecast vol %",n:1,f:v=>fmt(v)},{k:"level_pct",h:"Percentile",n:1,f:v=>fmt(v,0)},{k:"primary_model",h:"Model"},{k:"dispersion",h:"Disagreement",n:1,f:v=>v==null?"—":fmt(Math.exp(v),2)+"×"},{k:"health_calib",h:"Calib.",n:1,f:v=>fmt(v,2)},{k:"last_observed",h:"Last data"},{k:"reasons",h:"Why",f:v=>`<span class="muted">${esc(v)}</span>`}],
  {onclick:r=>{selected=r.symbol;cur="detail";render("detail")},filter:r=>(!q.value||r.symbol.includes(q.value.toUpperCase()))&&(!fs.value||r.status===fs.value)});
 q.oninput=draw;fs.onchange=draw;
}
function detail(m){
 const syms=Object.keys(D.stocks);selected=selected||syms.find(s=>s!==D.market_symbol)||syms[0];
 m.innerHTML=`<div class="card"><div class="controls"><select id="sel">${syms.map(s=>`<option ${s===selected?"selected":""}>${s}</option>`).join("")}</select><span id="pl"></span></div><div id="why" class="reasons"></div></div>
 <div class="card" style="margin-top:14px"><h2>Forecast vs realized (annualised vol %)</h2><div id="c"></div></div>
 <div class="card" style="margin-top:14px"><h2>Where today's forecast sits in its own history (percentile)</h2><div id="p"></div><p class="muted" style="font-size:12px">Elevated at ${M.filter.elevated_pct}, extreme at ${M.filter.extreme_pct}. Percentile of each forecast versus the previous ${M.filter.level_lookback} forecasts.</p></div>`;
 const go=()=>{const s=D.stocks[selected],r=D.latest.find(x=>x.symbol===selected)||{};
  m.querySelector("#pl").innerHTML=pill(r.status)+` <span class="muted">forecast ${fmt(r.vol_ann_pct)}% · pct ${fmt(r.level_pct,0)} · model ${esc(r.primary_model)}</span>`;
  m.querySelector("#why").textContent=r.reasons||"";
  lineChart(m.querySelector("#c"),{x:s.d,series:[{name:"Forecast",values:s.fc,color:"var(--s1)"},{name:"Realized",values:s.rv,color:"var(--real)",w:1.2}],strip:s.st,yfmt:v=>fmt(v,0)});
  lineChart(m.querySelector("#p"),{x:s.d,series:[{name:"Percentile",values:s.lv,color:"var(--s3)"}],yfmt:v=>fmt(v,0),height:180,ymax:100})};
 m.querySelector("#sel").onchange=e=>{selected=e.target.value;go()};go();
}
function models(m){
 const B=M.benchmark;
 m.innerHTML=`<div class="card"><h2>Which model forecasts best? (evaluation ${M.eval[0]} → ${M.eval[1]})</h2>
 <p class="muted">QLIKE is the forecast-error score (lower is better). "Beat ${B}" counts stocks whose average QLIKE was lower than the ${B} benchmark on the same sessions. Stocks share market shocks, so they are not independent experiments: use the panel test below for significance.</p>
 <h3>Common dates — every model scored on identical sessions (fair ranking)</h3><div id="cs"></div>
 <h3>Pairwise vs ${B} — each challenger on the sessions it shares with ${B} (not one ranking)</h3><div id="ps"></div>
 <h3>Panel Diebold–Mariano — loss difference averaged across stocks per date, Newey–West t</h3><div id="pd"></div><p class="muted" style="font-size:12px">Negative t = challenger better than ${B}. Averaging across stocks first handles the shared-shock dependence; Newey–West handles day-to-day dependence.</p></div>
 <div class="grid g2" style="margin-top:14px"><div class="card"><h2>Distribution across stocks: QLIKE(model) − QLIKE(${B})</h2><div class="controls"><select id="hm">${Object.keys(D.hist).map(k=>`<option ${k===M.primary?"selected":""}>${k}</option>`).join("")}</select></div><div id="h"></div><p class="muted" style="font-size:12px">Left of zero = better than ${B} for that stock. A broad shift left means the improvement is widespread, not driven by a few names.</p></div>
 <div class="card"><h2>By year — share of stocks beating ${B}</h2><div id="yr"></div></div></div>`;
 const cols=[{k:"model",h:"Model"},{k:"n_stocks",h:"Stocks",n:1},{k:"mean_qlike",h:"Mean QLIKE",n:1,f:v=>fmt(v,4)},{k:"frac_beat",h:"Beat "+B,n:1,f:(v,r)=>v==null?"benchmark":`${pct(v,1)} (${r.beat_bench}/${r.n_stocks})`},{k:"median_diff",h:"Median Δ",n:1,f:v=>fmt(v,4)},{k:"q25",h:"Q25",n:1,f:v=>fmt(v,4)},{k:"q75",h:"Q75",n:1,f:v=>fmt(v,4)},{k:"median_calibration",h:"Calib.",n:1,f:v=>fmt(v,3)},{k:"n_excluded",h:"Excluded",n:1}];
 table(m.querySelector("#cs"),D.common,cols);
 table(m.querySelector("#ps"),D.pairwise,[{k:"model",h:"Model"},{k:"n_stocks",h:"Stocks",n:1},{k:"median_shared_sessions",h:"Median sessions",n:1,f:v=>fmt(v,0)},{k:"frac_beat",h:"Beat "+B,n:1,f:(v,r)=>`${pct(v,1)} (${r.beat_bench}/${r.n_stocks})`},{k:"median_diff",h:"Median Δ",n:1,f:v=>fmt(v,4)},{k:"frac_dm_sig_better_5pct",h:"Sig. better",n:1,f:v=>pct(v,1)},{k:"frac_dm_sig_worse_5pct",h:"Sig. worse",n:1,f:v=>pct(v,1)},{k:"n_excluded",h:"Excluded",n:1}]);
 table(m.querySelector("#pd"),D.panel,[{k:"model",h:"Model"},{k:"vs",h:"vs"},{k:"n_dates",h:"Dates",n:1},{k:"median_stocks_per_date",h:"Stocks/date",n:1,f:v=>fmt(v,0)},{k:"mean_avg_diff",h:"Mean Δ QLIKE",n:1,f:v=>fmt(v,5)},{k:"nw_t",h:"NW t",n:1,f:v=>fmt(v,2)},{k:"p_value",h:"p",n:1,f:v=>v==null?"—":v<1e-4?"<0.0001":fmt(v,4)}]);
 const hs=m.querySelector("#hm");const dh=()=>histogram(m.querySelector("#h"),D.hist[hs.value]||[],{});hs.onchange=dh;dh();
 const yrs=[...new Set(D.annual.map(r=>r.year))];const ms=[...new Set(D.annual.filter(r=>r.model!==B).map(r=>r.model))];
 let h="<table><thead><tr><th>Model</th>"+yrs.map(y=>`<th class="n">${y}</th>`).join("")+"</tr></thead><tbody>";
 ms.forEach(mm=>{h+=`<tr><td>${mm}</td>`+yrs.map(y=>{const r=D.annual.find(a=>a.year===y&&a.model===mm);return `<td class="n">${r?pct(r.frac_beat,0)+` <span class="muted">(${r.n_stocks})</span>`:"—"}</td>`}).join("")+"</tr>"});
 m.querySelector("#yr").innerHTML=h+"</tbody></table>";
}
function dq(m){
 const Q=D.dq;const rows=Object.entries(Q).map(([k,v])=>({k,v}));
 m.innerHTML=`<div class="grid g2"><div class="card"><h2>Totals across all files</h2><div id="t1"></div></div>
 <div class="card"><h2>What these mean</h2><ul class="reasons">
 <li><b>rows_holdout_dropped</b> — rows on/after the holdout date, removed before prices were read.</li>
 <li><b>sessions_incomplete</b> — sessions without all 75 five-minute bars (e.g. Muhurat trading, data gaps). Excluded and kept as missing — never filled.</li>
 <li><b>sessions_no_volume</b> — complete sessions where not one share traded (vendor placeholder rows, often before a listing). Excluded.</li>
 <li><b>sessions_suspect</b> — a 5-minute move above the configured limit (possible bad tick). Flagged; excluded only if configured.</li>
 <li><b>overnight_flags</b> — very large open-vs-previous-close gaps: possible unadjusted split/bonus. Does not affect the intraday target but matters for any overnight work.</li>
 <li><b>stale_return_bars / zero_volume_bars</b> — bars with no price change / no volume: illiquidity indicators.</li>
 <li>The calendar is the union of dates seen in any file, so a day missing from <i>every</i> file is invisible.</li></ul></div></div>
 <div class="card" style="margin-top:14px"><h2>Per-file inventory (every file, including failures)</h2><div id="t2"></div></div>`;
 table(m.querySelector("#t1"),rows,[{k:"k",h:"Measure"},{k:"v",h:"Count",n:1,f:v=>Number(v).toLocaleString()}]);
 const inv=D.inventory;const cols=Object.keys(inv[0]||{}).map(k=>({k,h:k.replace(/_/g," "),n:typeof inv[0][k]==="number"}));
 table(m.querySelector("#t2"),inv,cols);
}
function method(m){
 const F=M.filter;
 m.innerHTML=`<div class="card"><h2>What the engine does, in one paragraph</h2><p>For every stock it measures how much the price moved inside each trading session (the <b>realized variance</b>: the sum of squared 5-minute log returns from 09:15 to 15:30). Each evening six models forecast tomorrow's realized variance using only data up to that evening. The forecasts are scored against what actually happened, and the best-understood model (${M.primary}) feeds a filter that compares tomorrow's forecast with the stock's own history and checks whether the model can currently be trusted.</p></div>
 <div class="grid g2" style="margin-top:14px"><div class="card"><h2>The seven models</h2><ul>
 <li><b>RW</b> — tomorrow = today. The naive yardstick.</li><li><b>ROLL22</b> — average of the last 22 sessions (~1 month).</li>
 <li><b>EWMA</b> — exponentially weighted average (λ = 0.94, RiskMetrics). The benchmark everything must beat.</li>
 <li><b>HAR</b> — Corsi (2009): regression on yesterday, last week and last month. Captures traders acting at different horizons.</li>
 <li><b>LOGHAR</b> — HAR on logarithms (fewer extreme errors), converted back with Duan's smearing correction so it is not biased low.</li>
 <li><b>PANEL</b> — one regression trained on every stock together, using what the 5-minute bars say beyond realized variance (range, downside share, last hour, traded value), the market and the weekday. The main model for stocks; the market and portfolio series use LOGHAR.</li>
 <li><b>GARCH(1,1)</b> — classic daily-return model, fitted by maximum likelihood on open-to-close returns. Uses less information (one return per day), included as the textbook comparison.</li></ul></div>
 <div class="card"><h2>Filter rules (exploratory)</h2><ul>
 <li>Level: percentile of the forecast within the previous ${F.level_lookback} forecasts (needs ${F.level_min_history}). Elevated ≥ ${F.elevated_pct}, extreme ≥ ${F.extreme_pct}.</li>
 <li>Health: ${M.primary}'s QLIKE over the last ${F.health_window} sessions worse than ${M.benchmark}'s by more than ${F.health_rel_margin}, or realized÷forecast outside [${F.calib_low}, ${F.calib_high}].</li>
 <li>Disagreement: largest÷smallest forecast among ${F.dispersion_models.join(", ")} above ${Math.exp(F.dispersion_high).toFixed(1)}×.</li>
 <li>Shock: the previous session was more than ${100*F.jump_share_high}% jump (RV − bipower variation) and in its top ${100-F.jump_level_pct}%.</li>
 <li>REVIEW = extreme, or elevated with any doubt/shock. CAUTION = elevated, any doubt, shock or fallback model. UNAVAILABLE = no forecast or too little history.</li></ul></div></div>
 <div class="card" style="margin-top:14px"><h2>What is NOT established</h2><ul>
 <li>Nothing here is live: the engine runs on stored files and has not been connected to the WSC terminal.</li>
 <li>Better forecast scores do not prove better trading results. An earlier position-sizing test in this project was negative.</li>
 <li>Overnight gaps are excluded from the target, so this is not total daily risk.</li>
 <li>The market series is an equal-weighted proxy of today's constituents (survivorship bias), not the official index.</li>
 <li>Vendor data provenance, corporate-action adjustment and historical index membership are unverified.</li>
 <li>Thresholds were set by judgment, not validated. Change them in the config and re-run; every run records its config hash.</li></ul></div>`;
}
render(cur);
let rt;addEventListener("resize",()=>{clearTimeout(rt);rt=setTimeout(()=>render(cur),200)});
</script></body></html>
"""
