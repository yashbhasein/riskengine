"""Prototype "Risk" tab for the WSC terminal: one self-contained HTML page.

The page embeds a risk snapshot (see riskbook.build_snapshot) and runs the same risk maths in the
browser, so books, tags, what-if trades, strategy checks and limits all work offline. In production
the same calls would go to the risk API (`volengine risk-api`) instead.
"""
from __future__ import annotations

import json
import os
import re


def build_html(snapshot: dict, out_path: str, title: str = "WSC Risk") -> str:
    data = json.dumps(snapshot, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    version = re.sub(r"[^\w.-]", "", os.environ.get("RISKENGINE_VERSION", "dev"))
    html = TEMPLATE.replace("/*__SNAP__*/", data).replace("__TITLE__", title).replace("__VERSION__", version)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out_path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
/* VOICE: a trading terminal's risk desk, calm and exact.
   IDEA: the pages behave like WSC's own cards, with a risk reading added to each.
   PICTURE: risk share against weight, the gap between money and risk.
   COLOUR and TYPE: WSC's deep navy and teal, status colours always with icon and word.
   LAYOUT: tabbed like WSC; cards first, tables below. */
:root{color-scheme:dark;--bg:#0a1220;--panel:#101b2d;--panel2:#13223a;--line:#22324d;--ink:#e8eef7;--ink2:#9fb0c8;--ink3:#6f819c;
--teal:#1f5f6b;--tealhi:#2aa3a8;--accent:#3d8bfd;--good:#22b07d;--warn:#f0b429;--bad:#e5534b;--na:#6f819c;--weight:#51627c}
:root[data-theme=light]{color-scheme:light;--bg:#f3f5f9;--panel:#ffffff;--panel2:#eef3f8;--line:#d6dee9;--ink:#0d1726;--ink2:#46566e;--ink3:#6c7c93;--teal:#1f5f6b;--tealhi:#1a8a90;--weight:#a8b4c6}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Inter",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:16px clamp(14px,3vw,32px) 0;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.logo{font-weight:700;font-size:18px;letter-spacing:.2px}.logo span{color:var(--tealhi)}
.asof{color:var(--ink3);font-size:13px;margin-left:auto}
nav{display:flex;gap:4px;padding:10px clamp(14px,3vw,32px) 0;border-bottom:1px solid var(--line);overflow-x:auto}
nav button{flex:none;background:none;border:0;border-bottom:2px solid transparent;color:var(--ink2);padding:9px 12px;font:inherit;cursor:pointer;white-space:nowrap;min-height:44px}
nav button.on{color:var(--ink);border-bottom-color:var(--tealhi);font-weight:600}
nav button:focus-visible,button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
main{padding:20px clamp(14px,3vw,32px) 48px;max-width:1240px}
h1{font-size:clamp(24px,3vw,32px);line-height:1.1;margin:0 0 6px;text-wrap:balance}
h2{font-size:17px;margin:0;font-weight:650}
.lead{color:var(--ink2);margin:0 0 18px;max-width:72ch}
.grid{display:grid;gap:14px}.g3{grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}.g2{grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr))}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.card .hd{background:var(--teal);color:#fff;padding:12px 16px;display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.card .hd .big{font-size:24px;font-weight:700;font-variant-numeric:tabular-nums}
.card .bd{padding:12px 16px}
.row{display:flex;justify-content:space-between;gap:12px;padding:7px 0;border-bottom:1px solid var(--line);font-size:14px}.row:last-child{border-bottom:0}
.row .k{color:var(--ink2)}.row .v{font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
.pill{display:inline-flex;align-items:center;gap:5px;padding:1px 9px 1px 7px;border-radius:999px;font-size:12px;font-weight:650;border:1px solid var(--line);white-space:nowrap}
.pill i{width:8px;height:8px;border-radius:50%}
.note{color:var(--ink3);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;font-size:12.5px;background:var(--panel2);position:sticky;top:0}
td.n,th.n{text-align:right}td.n{white-space:nowrap}
.scroll{overflow-x:auto}.tablewrap{max-height:560px;overflow:auto;border:1px solid var(--line);border-radius:10px}
input,select{font:inherit;font-size:16px;color:var(--ink);background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-height:44px}
input.tag{font-size:13.5px;min-height:34px;padding:4px 8px;width:120px}
button.btn{font:inherit;font-weight:600;background:var(--tealhi);color:#04131a;border:0;border-radius:8px;padding:9px 16px;cursor:pointer;min-height:44px}
button.ghost{background:none;color:var(--ink2);border:1px solid var(--line)}
.form{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(100%,180px),1fr));align-items:end}
.form label{display:grid;gap:4px;font-size:13px;color:var(--ink2)}
.bars{display:grid;gap:9px}
.bar{display:grid;grid-template-columns:110px minmax(0,1fr) 120px;gap:10px;align-items:center;font-size:13px}
.bar .tr{position:relative;height:22px}
.bar .w,.bar .r{position:absolute;left:0;height:9px;border-radius:5px}
.bar .w{top:1px;background:var(--weight)}.bar .r{top:12px;background:var(--tealhi)}
.bar .num{color:var(--ink2);text-align:right;white-space:nowrap}
.key{display:flex;gap:16px;font-size:12.5px;color:var(--ink2);margin-bottom:10px}.key i{display:inline-block;width:14px;height:8px;border-radius:4px;margin-right:6px;vertical-align:middle}
.rec{font-size:22px;font-weight:700}
.warn{color:var(--warn)}.bad{color:var(--bad)}.ok{color:var(--good)}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.hidden{display:none}
.rng{position:relative;height:18px;border-radius:5px;background:var(--panel2)}.rng i{position:absolute;top:5px;height:8px;border-radius:4px;background:var(--weight)}.rng b{position:absolute;top:1px;width:3px;height:16px;margin-left:-1px;border-radius:2px;background:var(--tealhi)}
@media(max-width:600px){.bar{grid-template-columns:84px minmax(0,1fr) 92px}table{font-size:13px}}
</style></head><body>
<header><div class="logo">WSC <span>Risk</span> <span class="note">prototype · version __VERSION__</span></div><div class="asof" id="asof"></div></header>
<nav id="tabs"></nav>
<main id="main"></main>
<script>
{
const S=/*__SNAP__*/;
const I=S.instruments, IDX={}; S.corr.symbols.forEach((s,i)=>IDX[s]=i); const CM=S.corr.matrix;
const Z95=1.6449, Z99=2.3263, ES95=2.0627;
const ST={NORMAL:['✓','var(--good)'],CAUTION:['!','var(--warn)'],REVIEW:['!!','var(--bad)'],UNAVAILABLE:['?','var(--na)'],GO:['✓','var(--good)'],REDUCE:['!','var(--warn)'],PAUSE:['!!','var(--bad)']};
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const rs=v=>v==null||!isFinite(v)?'—':(v<0?'−':'')+'₹'+Math.abs(Math.round(v)).toLocaleString('en-IN');
const drs=v=>v==null||!isFinite(v)?'—':(v<0?'−':'+')+'₹'+Math.abs(Math.round(v)).toLocaleString('en-IN');
const f=(v,d=1)=>v==null||!isFinite(v)?'—':Number(v).toFixed(d);
const pc=(v,d=1)=>v==null||!isFinite(v)?'—':(100*v).toFixed(d)+'%';
const pill=s=>{const k=ST[s]||ST.UNAVAILABLE;return `<span class="pill"><i style="background:${k[1]}"></i>${k[0]} ${esc(s)}</span>`};
const store={get(k,d){try{const v=localStorage.getItem('wscrisk.'+k);return v?JSON.parse(v):d}catch(e){return d}},set(k,v){try{localStorage.setItem('wscrisk.'+k,JSON.stringify(v))}catch(e){}}};

// tags typed in this browser are kept, but quantities always come from the newest snapshot
const BOOK=JSON.stringify(S.positions);
function startBook(old,same,fresh){
  if(old&&same)return old;
  const tag={};for(const p of old||[])tag[p.symbol]=p;
  return fresh.map(p=>{const t=tag[p.symbol]||{};return{...p,member:p.member||t.member,strategy:p.strategy||t.strategy}});
}
let POS=startBook(store.get('positions',null),store.get('book',null)===BOOK,S.positions);
let LIM=store.get('limits',null)||S.limits.map(l=>({...l}));
let STRATS=store.get('strategies',[]);
let basket=[];
const save=()=>{store.set('positions',POS);store.set('book',BOOK);store.set('limits',LIM);store.set('strategies',STRATS)};
const sig=s=>{const d=I[s];return d&&d.var_total>0?Math.sqrt(d.var_total):null};

// ------------------------------------------------------------------ the risk engine (same maths as riskbook.py)
function bookRisk(pos){
  const agg={},tags={},lots={};
  for(const p of pos){const s=String(p.symbol).toUpperCase();agg[s]=(agg[s]||0)+Number(p.quantity);(lots[s]||(lots[s]=[])).push(p);const t=tags[s]||(tags[s]={member:p.member,strategy:p.strategy,sector:p.sector,price:p.price});for(const k in t)if(t[k]!==p[k])t[k]='Multiple'}
  const rows=[],unc=[];
  for(const s in agg){if(Math.abs(agg[s])<1e-12){delete agg[s];continue}}
  for(const s in agg){const d=I[s],q=agg[s],pr=(d&&d.price)||Number(tags[s].price)||null,val=pr?q*pr:null,sg=sig(s);
    if(!d||val==null||sg==null||IDX[s]==null){unc.push({symbol:s,quantity:q,value:val,sector:tags[s].sector,why:!d?'no market data':(sg==null?'no forecast':'no correlation history')});continue}
    rows.push({symbol:s,quantity:q,value:val,sigma:sg,...tags[s]})}
  const gross=rows.reduce((a,r)=>a+Math.abs(r.value),0)+unc.reduce((a,u)=>a+Math.abs(u.value||0),0);
  const out={n:Object.keys(agg).length,covered:rows.length,uncovered:unc,gross};
  if(!rows.length)return out;
  const sv=rows.map(r=>r.value*r.sigma), ii=rows.map(r=>IDX[r.symbol]);
  const cs=sv.map((_,a)=>sv.reduce((acc,x,b)=>acc+CM[ii[a]][ii[b]]*x,0));
  const vr=sv.reduce((a,x,k)=>a+x*cs[k],0), sd=Math.sqrt(Math.max(vr,0)), net=rows.reduce((a,r)=>a+r.value,0), expo=rows.reduce((a,r)=>a+Math.abs(r.value),0);
  const rc=sv.map((x,k)=>vr>0?x*cs[k]/vr:0);
  const beta=expo?rows.reduce((a,r)=>a+r.value*(I[r.symbol].beta||0),0)/expo:NaN;
  const ms=sig(S.market_symbol), mi=IDX[S.market_symbol];
  const sysv=mi!=null&&vr>0?Math.pow(sv.reduce((a,x,k)=>a+x*CM[ii[k]][mi],0),2):NaN;
  const cal=S.calibration||{}, K=cal.k95||Z95, KES=cal.es_mult||ES95;
  const betaDn=expo?rows.reduce((a,r)=>a+r.value*((I[r.symbol].beta_down??I[r.symbol].beta)||0),0)/expo:NaN;
  const conf=rows.filter(r=>['PANEL','LOGHAR'].includes(I[r.symbol].model)).reduce((a,r)=>a+Math.abs(r.value),0)/rows.reduce((a,r)=>a+Math.abs(r.value),0)*100;
  const per=rows.map((r,k)=>{const d=I[r.symbol];return{symbol:r.symbol,quantity:r.quantity,value:r.value,weight:expo?r.value/expo:null,risk_share:rc[k],vol:d.vol_ann_pct,cvar:rc[k]*K*sd,mvar:sd>0?cs[k]/sd*r.sigma*K*1000:0,vol_mkt:d.var_intraday>0?Math.sqrt(d.var_intraday*252)*100:null,lo:d.vol_low_pct,hi:d.vol_high_pct,move:d.move_1sd_pct,status:d.status,reasons:d.reasons,beta:d.beta,adv_pct:d.adv_value?Math.abs(r.value)/d.adv_value*100:null,model:d.model,hist:d.hist_sessions,member:r.member,strategy:r.strategy,sector:r.sector||d.sector}}).sort((a,b)=>b.risk_share-a.risk_share);
  const groups={};for(const g of ['sector','member','strategy']){const acc={};for(const p of per)for(const l of lots[p.symbol]){const key=l[g]||(g==='sector'?I[p.symbol].sector:null)||'Untagged',w=Number(l.quantity)/agg[p.symbol];const a=acc[key]||(acc[key]={value:0,risk_share:0,n:0,syms:[]});a.value+=p.value*w;a.risk_share+=p.risk_share*w;if(!a.syms.includes(p.symbol)){a.n++;a.syms.push(p.symbol)}}groups[g]=acc}
  return Object.assign(out,{net,sd,vol:expo?sd/expo*Math.sqrt(252)*100:null,var95:K*sd,var99:Z99*Math.max(K/Z95,1)*sd,var10d:K*sd*Math.sqrt(10),es95:KES*sd,var_pct:expo?K*sd/expo*100:null,beta,beta_dn:betaDn,mvol:ms?ms*Math.sqrt(252)*100:null,vs_mkt:ms&&expo?(sd/expo)/ms:null,mkt_share:vr>0&&isFinite(sysv)?Math.min(sysv/vr,1):null,div:sd>0?sv.reduce((a,x)=>a+Math.abs(x),0)/sd:null,conf,per,groups});
}
function hedge(pos,sym){
  const h=String(sym||S.hedge_symbol||S.market_symbol).trim().toUpperCase(),d=I[h],sh=sig(h),b=bookRisk(pos);
  if(!d)return{error:`${h}: no data for this instrument`};
  if(!d.price)return{error:`${h} has no price in this data, so it cannot be sized as a hedge. Choose another instrument.`};
  if(!sh||IDX[h]==null)return{error:`${h}: no forecast or correlation history, so it cannot be used as a hedge`};
  if(!b.per)return{error:'No position in the book has a forecast'};
  const cov=b.per.reduce((a,p)=>a+p.value*sig(p.symbol)*sh*CM[IDX[p.symbol]][IDX[h]],0),quantity=-cov/(sh*sh)/d.price;
  const a=bookRisk(pos.concat([{symbol:h,quantity}]));
  return{instrument:h,quantity,value:quantity*d.price,before:b,after:a.per?a:{var95:0,var99:0,var10d:0,es95:0},cut:b.var95?(1-(a.var95||0)/b.var95)*100:0};
}
function checkLimits(r){
  const res=[];for(const l of LIM){if(l.scope==='order')continue;let vals=[];
    if(l.id==='vol_vs_market')vals=[['book',r.vs_mkt]];else if(l.id==='var_pct')vals=[['book',r.var_pct]];else if(l.id==='low_confidence')vals=[['book',r.conf==null?null:100-r.conf]];
    else if(l.id==='name_share')vals=(r.per||[]).map(p=>[p.symbol,p.risk_share*100]);else if(l.id==='adv_pct')vals=(r.per||[]).map(p=>[p.symbol,p.adv_pct]);
    else if(l.id==='group_share')vals=Object.entries((r.groups||{}).sector||{}).map(([k,a])=>[k,a.risk_share*100]);
    vals=vals.filter(v=>v[1]!=null&&isFinite(v[1]));const w=vals.length?vals.reduce((a,b)=>b[1]>a[1]?b:a):[null,null];
    res.push({...l,worst:w[0],value:w[1],breach:w[1]!=null&&w[1]>l.max,breaches:vals.filter(v=>v[1]>l.max).map(v=>v[0])})}
  return res}
function stratCheck(st){
  const R=[];let lv=0;const tol=+st.tolerance||0;
  for(const raw of st.instruments){const s=raw.trim().toUpperCase();if(!s)continue;const d=I[s];
    if(!d||d.move_1sd_pct==null){R.push(`${s}: no forecast`);lv=Math.max(lv,2);continue}
    if(d.status==='REVIEW'){R.push(`${s} in REVIEW: ${d.reasons}`);lv=Math.max(lv,2)}else if(d.status==='CAUTION'){R.push(`${s} in CAUTION: ${d.reasons}`);lv=Math.max(lv,1)}
    const mv=d.move_1sd_pct;if(tol){if(mv>tol){R.push(`${s}: expected 1-sigma move ${mv.toFixed(2)}% exceeds tolerance ${tol}%`);lv=2}else if(mv>.75*tol){R.push(`${s}: expected 1-sigma move ${mv.toFixed(2)}% is near tolerance ${tol}%`);lv=Math.max(lv,1)}}
    const iv=+st.iv||0,fv=d.vol_ann_pct;if(iv&&fv){if(st.exposure==='short_vol'&&iv<fv){R.push(`${s}: implied ${iv}% below forecast ${fv.toFixed(1)}%, premium does not cover expected movement`);lv=Math.max(lv,1)}if(st.exposure==='long_vol'&&iv>1.5*fv){R.push(`${s}: implied ${iv}% is over 1.5× forecast ${fv.toFixed(1)}%, protection is expensive`);lv=Math.max(lv,1)}}}
  if(st.event){R.push('event day flagged');lv=2}
  const mine=POS.filter(p=>p.strategy&&p.strategy===st.name);
  if(mine.length&&st.budget){const club=bookRisk(POS),g=(club.groups.strategy||{})[st.name];if(g){const used=g.risk_share*100;if(used>st.budget){R.push(`carries ${used.toFixed(1)}% of club risk, budget ${st.budget}%`);lv=2}else if(used>.8*st.budget){R.push(`carries ${used.toFixed(1)}% of club risk, near budget ${st.budget}%`);lv=Math.max(lv,1)}else R.push(`carries ${used.toFixed(1)}% of club risk (budget ${st.budget}%)`)}}
  return{rec:['GO','REDUCE','PAUSE'][lv],reasons:R.length?R:['all checks clear']}}

// ------------------------------------------------------------------ pages
document.getElementById('asof').textContent=`Forecasts for the session of ${S.for_session} · data to the close of ${S.data_last_session} · market = ${S.market_symbol}`;
const istToday=new Date(Date.now()+19800000).toISOString().slice(0,10);
if(S.for_session<istToday){const w=document.createElement('p');w.id='stale';w.className='warn';w.style.cssText='width:100%;margin:0;font-size:14px';w.textContent=`! These forecasts were made for ${S.for_session}, not today. Refresh the price data before relying on the risk numbers.`;document.querySelector('header').appendChild(w)}
const HS=S.holdings_sync;
if(HS){const p=document.createElement('p'),t=x=>x?new Date(x).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',dateStyle:'medium',timeStyle:'short'}):'never';p.id='sync';p.className=HS.ok?'note':'warn';p.style.cssText='width:100%;margin:0';
  p.textContent=HS.ok?`Holdings synced ${t(HS.synced)} IST`:`! The last holdings sync failed (${HS.error}). Showing holdings from ${HS.synced?t(HS.synced)+' IST':'the snapshot'}.`;document.querySelector('header').appendChild(p)}
const TABS=[['overview','Overview'],['books','Books'],['holdings','Holdings & tags'],['whatif','What-if'],['hedging','Hedge'],['stress','Backtest & stress'],['strategies','Strategies'],['limits','Limits'],['method','How it works']];
let cur=location.hash.slice(1)||'overview';if(!TABS.some(t=>t[0]===cur))cur='overview';
const nav=document.getElementById('tabs');
TABS.forEach(([k,l])=>{const b=document.createElement('button');b.textContent=l;b.dataset.k=k;b.onclick=()=>{location.hash=k};nav.appendChild(b)});
addEventListener('hashchange',()=>{const k=location.hash.slice(1);if(TABS.some(t=>t[0]===k)){cur=k;render()}});
function render(){nav.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.k===cur));const m=document.getElementById('main');m.innerHTML='';({overview,books,holdings,whatif,hedging,stress,strategies,limits,method})[cur](m)}

function riskCard(r,title){
  return `<div class="card"><div class="hd"><span>${esc(title)}</span><span class="big">${rs(r.var95)}</span></div><div class="bd">
  <div class="row"><span class="k">1-day VaR 95%${S.calibration?' (calibrated)':' (normal approx.)'}</span><span class="v">${f(r.var_pct,2)}% of value</span></div>
  <div class="row"><span class="k">1-day VaR 99%</span><span class="v">${rs(r.var99)}</span></div>
  <div class="row"><span class="k">10-day VaR 95%</span><span class="v">${rs(r.var10d)}</span></div>
  <div class="row"><span class="k">Expected shortfall 95%</span><span class="v">${rs(r.es95)}</span></div>
  <div class="row"><span class="k">Forecast volatility, annualised</span><span class="v">${f(r.vol)}%</span></div>
  <div class="row"><span class="k">vs market (${esc(S.market_symbol)} ${f(r.mvol)}%)</span><span class="v">${f(r.vs_mkt,2)}×</span></div>
  <div class="row"><span class="k">Beta: normal days · falling days</span><span class="v">${f(r.beta,2)} · ${f(r.beta_dn,2)}</span></div>
  <div class="row"><span class="k">Share of risk from the market</span><span class="v">${pc(r.mkt_share,0)}</span></div>
  <div class="row"><span class="k">Diversification ratio</span><span class="v">${f(r.div,2)}</span></div>
  <div class="row"><span class="k">Value measured · by main model</span><span class="v">${pc((r.gross-(r.uncovered||[]).reduce((a,u)=>a+Math.abs(u.value||0),0))/r.gross,0)} · ${f(r.conf,0)}%</span></div></div></div>`}
function riskBars(per,n=12){
  const top=per.slice(0,n),mx=Math.max(...top.map(p=>Math.max(Math.abs(p.weight||0),Math.abs(p.risk_share))),1e-9);
  return `<div class="key"><span><i style="background:var(--weight)"></i>share of money</span><span><i style="background:var(--tealhi)"></i>share of risk</span></div><div class="bars">`+
  top.map(p=>`<div class="bar" title="${esc(p.symbol)}: ${pc(p.weight)} of value, ${pc(p.risk_share)} of risk"><span>${esc(p.symbol)}</span><div class="tr"><div class="w" style="width:${100*Math.abs(p.weight||0)/mx}%"></div><div class="r" style="width:${100*Math.abs(p.risk_share)/mx}%"></div></div><span class="num">${pc(p.weight,1)} → <b>${pc(p.risk_share,1)}</b></span></div>`).join('')+'</div>'}
const range=p=>p.lo==null||p.hi==null?'—':f(p.lo,0)+'–'+f(p.hi,0)+'%';
function varTable(per,n=12){
  const top=per.slice(0,n),mx=Math.max(...top.map(p=>p.hi||p.vol_mkt||0),1e-9),x=v=>100*v/mx;
  return `<div class="scroll"><table><thead><tr><th>Holding</th><th class="n">Part of VaR 95%</th><th class="n">Share</th><th class="n">VaR per extra ₹1,000</th><th class="n">Volatility, market hours</th><th class="n">Likely range</th><th style="min-width:150px"></th></tr></thead><tbody>`+
  top.map(p=>`<tr><td>${esc(p.symbol)}</td><td class="n"><b>${rs(p.cvar)}</b></td><td class="n">${pc(p.risk_share)}</td><td class="n">${p.mvar<0?'−':'+'}₹${f(Math.abs(p.mvar),1)}</td><td class="n">${f(p.vol_mkt)}%</td><td class="n">${range(p)}</td><td>${p.lo==null||p.hi==null?'':`<div class="rng" role="img" aria-label="${esc(p.symbol)}: forecast ${f(p.vol_mkt)}%, likely ${range(p)}"><i style="left:${x(p.lo)}%;width:${x(p.hi-p.lo)}%"></i><b style="left:${x(p.vol_mkt)}%"></b></div>`}</td></tr>`).join('')+`</tbody></table></div>${per.length>n?`<p class="note">Largest ${n} of ${per.length}; the rest are on the Holdings tab.</p>`:''}`}
function limitTable(L){return `<div class="scroll"><table><thead><tr><th>Limit</th><th class="n">Level</th><th class="n">Now</th><th>Worst</th><th>Status</th></tr></thead><tbody>`+
  L.map(l=>`<tr><td>${esc(l.label)}</td><td class="n">${l.unit==='x'?f(l.max,2)+'×':f(l.max,1)+l.unit}</td><td class="n">${l.value==null?'—':(l.unit==='x'?f(l.value,2)+'×':f(l.value,1)+l.unit)}</td><td>${esc(l.worst??'')}</td><td>${l.value==null?'<span class="note">not measured</span>':l.breach?`<span class="bad">!! breach${l.breaches.length>1?' ('+l.breaches.length+')':''}</span>`:'<span class="ok">✓ within</span>'}</td></tr>`).join('')+'</tbody></table></div>'}

function overview(m){
  const r=bookRisk(POS),L=checkLimits(r),mix={};(r.per||[]).forEach(p=>mix[p.status]=(mix[p.status]||0)+1);
  const top=r.per.slice(0,3).map(p=>`${p.symbol} ${pc(p.risk_share,0)}`).join(', ');
  m.innerHTML=`<h1>The club could lose about ${rs(r.var95)} on a bad day${S.for_session<istToday?'':' tomorrow'}</h1>
  <p class="lead">That is the 1-day 95% Value-at-Risk of the current book: a day's loss should be larger only about one day in twenty. ${r.per.length} of ${r.n} holdings are measured. The biggest sources of risk are ${esc(top)}.</p>
  <div class="grid g3">${riskCard(r,'Club book')}
   <div class="card"><div class="hd"><span>Holdings by status</span><span class="big">${(mix.REVIEW||0)+(mix.CAUTION||0)} flagged</span></div><div class="bd">
   ${['REVIEW','CAUTION','NORMAL','UNAVAILABLE'].map(s=>`<div class="row"><span class="k">${pill(s)}</span><span class="v">${mix[s]||0}</span></div>`).join('')}
   <div class="row"><span class="k">Not measured</span><span class="v">${r.uncovered.length}</span></div>
   <p class="note">${r.uncovered.length?esc(r.uncovered.map(u=>u.symbol+' ('+u.why+')').join(', ')):'every holding is measured'}</p></div></div>
   <div class="card"><div class="hd"><span>Club limits</span><span class="big">${L.filter(l=>l.breach).length} breached</span></div><div class="bd">${L.map(l=>`<div class="row"><span class="k">${esc(l.label)}</span><span class="v">${l.value==null?'—':l.breach?'<span class="bad">!! '+(l.unit==='x'?f(l.value,2)+'×':f(l.value,1)+l.unit)+'</span>':'<span class="ok">✓</span>'}</span></div>`).join('')}</div></div></div>
  <div class="card" style="margin-top:14px"><div class="bd"><h2 style="margin-bottom:6px">Where the ${rs(r.var95)} comes from, and how volatile each holding could be</h2>
   <p class="note">Each holding's part of the VaR adds up to the total. The likely range should contain the holding's market-hours volatility on 8 days in 10, judged by the engine's own past errors.</p>${varTable(r.per)}</div></div>
  <div class="grid g2" style="margin-top:14px"><div class="card"><div class="bd"><h2 style="margin-bottom:10px">Money is not risk: weight vs share of risk</h2>${riskBars(r.per)}</div></div>
  <div class="card"><div class="bd"><h2 style="margin-bottom:10px">Holdings needing a look</h2>${(r.per.filter(p=>p.status!=='NORMAL').map(p=>`<div class="row"><span class="k">${esc(p.symbol)} ${pill(p.status)}</span><span class="v note" style="white-space:normal;max-width:60%">${esc(p.reasons)}</span></div>`).join(''))||'<p class="note">Nothing flagged.</p>'}</div></div></div>`}

function books(m){
  let by=store.get('groupby','member');
  m.innerHTML=`<h1>Every book gets the same risk treatment</h1><p class="lead">A book is any group of positions: a member, a strategy, a sector. Tag positions on the Holdings tab; risk is recomputed for every book, and each book's share of club risk adds up to 100%.</p>
  <div class="form" style="max-width:420px;margin-bottom:14px"><label>Group by<select id="by"><option value="member">Member</option><option value="strategy">Strategy</option><option value="sector">Sector</option></select></label></div><div id="bt"></div><div id="bd" style="margin-top:14px"></div>`;
  const sel=m.querySelector('#by');sel.value=by;
  const draw=()=>{by=sel.value;store.set('groupby',by);const club=bookRisk(POS),G=club.groups[by]||{};
    const rows=Object.entries(G).sort((a,b)=>b[1].risk_share-a[1].risk_share).map(([k,a])=>{const own=bookRisk(POS.filter(p=>((by==='sector'?(p.sector||(I[p.symbol]||{}).sector):p[by])||'Untagged')===k));return{k,a,own}});
    m.querySelector('#bt').innerHTML=`<div class="scroll"><table><thead><tr><th>Book</th><th class="n">Positions</th><th class="n">Value</th><th class="n">Share of money</th><th class="n">Share of club risk</th><th class="n">Own volatility</th><th class="n">Own VaR 95%</th><th></th></tr></thead><tbody>`+
    rows.map(({k,a,own},i)=>`<tr><td>${esc(k)}</td><td class="n">${a.n}</td><td class="n">${rs(a.value)}</td><td class="n">${pc(a.value/club.net)}</td><td class="n"><b>${pc(a.risk_share)}</b></td><td class="n">${f(own.vol)}%</td><td class="n">${rs(own.var95)}</td><td><button class="btn ghost" data-i="${i}">Open</button></td></tr>`).join('')+`</tbody></table></div><p class="note">Own VaR is the book on its own; share of club risk counts how it combines with everything else, so shares can differ from own VaR.</p>`;
    m.querySelectorAll('button[data-i]').forEach(b=>b.onclick=()=>{const x=rows[+b.dataset.i];m.querySelector('#bd').innerHTML=`<div class="grid g2">${riskCard(x.own,'Book: '+x.k)}<div class="card"><div class="bd"><h2 style="margin-bottom:10px">Inside ${esc(x.k)}</h2>${riskBars(x.own.per)}</div></div></div>`})};
  sel.onchange=draw;draw()}

function holdings(m){
  m.innerHTML=`<h1>Holdings, with risk and tags</h1><p class="lead">Tag any position with a member and a strategy. Tags drive the Books tab and strategy budgets. Edits stay in this browser; in WSC they would come from order tagging.</p><div class="tablewrap" id="ht"></div><p class="note" style="margin-top:8px"><button class="btn ghost" id="reset">Reset to the club's current book</button></p>`;
  const draw=()=>{const r=bookRisk(POS);
    const tag=(s,k)=>{const p=POS.find(x=>x.symbol===s);return `<input class="tag" data-s="${esc(s)}" data-k="${k}" value="${esc((p&&p[k])||'')}" aria-label="${k} for ${esc(s)}">`};
    m.querySelector('#ht').innerHTML=`<table><thead><tr><th>Symbol</th><th>Status</th><th class="n">Value</th><th class="n">Weight</th><th class="n">Risk share</th><th class="n">Part of VaR</th><th class="n">VaR per extra ₹1,000</th><th class="n">Vol %</th><th class="n">Likely range, market hours</th><th class="n">1σ move</th><th class="n">Beta</th><th class="n">% of ADV</th><th>Model</th><th>Member</th><th>Strategy</th><th>Why</th></tr></thead><tbody>`+
    r.per.map(p=>`<tr><td>${esc(p.symbol)}<div class="note">${esc(p.sector)}</div></td><td>${pill(p.status)}${p.hist<126?'<div class="note">new: '+p.hist+' sessions</div>':''}</td><td class="n">${rs(p.value)}</td><td class="n">${pc(p.weight)}</td><td class="n"><b>${pc(p.risk_share)}</b></td><td class="n">${rs(p.cvar)}</td><td class="n">${p.mvar<0?'−':'+'}₹${f(Math.abs(p.mvar),1)}</td><td class="n">${f(p.vol)}</td><td class="n">${range(p)}</td><td class="n">${f(p.move,2)}%</td><td class="n">${f(p.beta,2)}</td><td class="n">${f(p.adv_pct,1)}</td><td>${esc(p.model)}</td><td>${tag(p.symbol,'member')}</td><td>${tag(p.symbol,'strategy')}</td><td class="note">${esc(p.reasons)}</td></tr>`).join('')+
    r.uncovered.map(u=>`<tr><td>${esc(u.symbol)}</td><td>${pill('UNAVAILABLE')}</td><td class="n">${rs(u.value)}</td><td colspan="12" class="note">${esc(u.why)}: not in the risk numbers</td><td></td></tr>`).join('')+'</tbody></table>';
    m.querySelectorAll('input.tag').forEach(inp=>inp.onchange=()=>{POS.forEach(p=>{if(p.symbol===inp.dataset.s)p[inp.dataset.k]=inp.value.trim()||undefined});save()})};
  m.querySelector('#reset').onclick=()=>{POS=S.positions.map(p=>({...p}));save();draw()};draw()}

function whatif(m){
  const syms=Object.keys(I).filter(s=>!s.startsWith('_')).sort();
  m.innerHTML=`<h1>What would this trade do to the club's risk?</h1><p class="lead">Add one or more trades and compare the book before and after. This is the panel the WSC order ticket would show; nothing is sent.</p>
  <div class="card"><div class="bd"><div class="form"><label>Symbol<input id="sym" list="syms" placeholder="e.g. MEESHO" autocomplete="off"></label><datalist id="syms">${syms.map(s=>`<option value="${s}">`).join('')}</datalist>
  <label>Side<select id="side"><option value="1">Buy</option><option value="-1">Sell</option></select></label><label>Quantity<input id="qty" type="number" min="1" value="100" inputmode="numeric"></label>
  <label>Member tag<input id="mem" placeholder="optional"></label><label>Strategy tag<input id="str" placeholder="optional"></label><button class="btn" id="add">Add to basket</button></div>
  <div id="bk" class="chips" style="margin-top:10px"></div></div></div><div id="res" style="margin-top:14px"></div>`;
  const q=id=>m.querySelector(id);
  const draw=()=>{q('#bk').innerHTML=basket.map((t,i)=>`<span class="pill">${t.quantity>0?'Buy':'Sell'} ${Math.abs(t.quantity)} ${esc(t.symbol)} <button class="btn ghost" style="min-height:24px;padding:0 6px" data-i="${i}" aria-label="remove">×</button></span>`).join('')||'<span class="note">Basket is empty.</span>';
    q('#bk').querySelectorAll('button').forEach(b=>b.onclick=()=>{basket.splice(+b.dataset.i,1);draw()});
    if(!basket.length){q('#res').innerHTML='';return}
    const A=bookRisk(POS),B=bookRisk(POS.concat(basket)),LA=checkLimits(A),LB=checkLimits(B);
    const notes=[];basket.forEach(t=>{const d=I[t.symbol];if(!d){notes.push(`${t.symbol}: no data, risk not measured`);return}const val=Math.abs(t.quantity*(d.price||0));const rl=LIM.find(l=>l.id==='review_order');
      if(d.status==='REVIEW'&&rl&&val>rl.max)notes.push(`${t.symbol} is in REVIEW and the order is ${rs(val)}: the member adds a reason for the IC`);else if(d.status!=='NORMAL')notes.push(`${t.symbol} is ${d.status}: ${d.reasons}`);if(d.hist_sessions<126)notes.push(`${t.symbol} has only ${d.hist_sessions} sessions of history: its forecast uses a fallback model`);
      const pa=A.per.find(p=>p.symbol===t.symbol),pb=B.per.find(p=>p.symbol===t.symbol);notes.push(`${t.symbol}: share of club risk ${pc(pa?pa.risk_share:0)} → ${pc(pb?pb.risk_share:0)}; order value ${rs(val)}${d.adv_value?', '+f(val/d.adv_value*100,1)+'% of a day’s traded value':''}`)});
    const newB=LB.filter(l=>l.breach&&!(LA.find(x=>x.id===l.id)||{}).breach);
    const cleared=LA.filter(l=>l.breach&&!(LB.find(x=>x.id===l.id)||{}).breach);
    const line=(k,a,b,fm)=>`<tr><td>${k}</td><td class="n">${fm(a)}</td><td class="n">${fm(b)}</td></tr>`;
    q('#res').innerHTML=`<div class="grid g2"><div class="card"><div class="hd"><span>Before → after</span><span class="big">${drs(B.var95-A.var95)} VaR</span></div><div class="bd"><table><thead><tr><th></th><th class="n">Before</th><th class="n">After</th></tr></thead><tbody>
    ${line('Book value',A.net,B.net,rs)}${line('1-day VaR 95%',A.var95,B.var95,rs)}${line('1-day VaR 99%',A.var99,B.var99,rs)}${line('10-day VaR 95%',A.var10d,B.var10d,rs)}${line('VaR % of value',A.var_pct,B.var_pct,v=>f(v,2)+'%')}${line('Forecast volatility',A.vol,B.vol,v=>f(v)+'%')}${line('vs market',A.vs_mkt,B.vs_mkt,v=>f(v,2)+'×')}${line('Beta',A.beta,B.beta,v=>f(v,2))}${line('Market share of risk',A.mkt_share,B.mkt_share,v=>pc(v,0))}${line('Diversification ratio',A.div,B.div,v=>f(v,2))}</tbody></table></div></div>
    <div class="card"><div class="hd"><span>Order notes</span><span class="big">${newB.length?'<span>!! '+newB.length+' new breach'+(newB.length>1?'es':'')+'</span>':'✓ no new breach'}</span></div><div class="bd">${cleared.map(l=>`<div class="row"><span class="k ok">✓ clears: ${esc(l.label)} (${esc(l.worst)} was ${l.unit==='x'?f(l.value,2)+'×':f(l.value,1)+l.unit})</span></div>`).join('')}${notes.map(n=>`<div class="row"><span class="k">${esc(n)}</span></div>`).join('')}${newB.map(l=>`<div class="row"><span class="k bad">!! ${esc(l.label)}: ${esc(l.worst)} at ${l.unit==='x'?f(l.value,2)+'×':f(l.value,1)+l.unit}</span></div>`).join('')}</div></div></div>
    <div class="card" style="margin-top:14px"><div class="bd"><h2 style="margin-bottom:10px">Club limits after the trades</h2>${limitTable(LB)}</div></div>`};
  q('#add').onclick=()=>{const s=q('#sym').value.trim().toUpperCase(),n=Math.abs(parseInt(q('#qty').value||'0',10));if(!s||!n)return;basket.push({symbol:s,quantity:n*(+q('#side').value),member:q('#mem').value.trim()||undefined,strategy:q('#str').value.trim()||undefined});draw()};
  draw()}

function hedging(m){
  const syms=Object.keys(I).filter(s=>I[s].price&&sig(s)&&IDX[s]!=null).sort(),hd=S.hedge_symbol||S.market_symbol,def=I[hd]&&I[hd].price?hd:'';
  m.innerHTML=`<h1>How big would a hedge need to be?</h1><p class="lead">Pick an instrument to see the amount that would bring the book's 1-day risk as low as that instrument can. It uses the same forecasts and correlations as the VaR. Information only: nothing is sent, and it is not a recommendation to trade.</p>
  <div class="card"><div class="bd"><div class="form" style="max-width:520px"><label>Hedge with<input id="hs" list="hl" value="${esc(store.get('hedge',def))}" placeholder="e.g. RELIANCE" autocomplete="off"></label><datalist id="hl">${syms.map(s=>`<option value="${esc(s)}">`).join('')}</datalist><button class="btn" id="hg">Calculate</button></div>
  ${def?'':`<p class="note">The market in this data (${esc(S.market_symbol)}) is calculated and cannot be bought, and no index fund is in the data to hedge with. Any single stock can still be tried.</p>`}</div></div><div id="hr" style="margin-top:14px"></div>`;
  const inp=m.querySelector('#hs'),out=m.querySelector('#hr');
  const draw=()=>{const s=inp.value.trim().toUpperCase();if(!s){out.innerHTML='';return}store.set('hedge',s);
    const h=hedge(POS,s);if(h.error){out.innerHTML=`<p class="warn">! ${esc(h.error)}</p>`;return}
    const n=Math.round(Math.abs(h.quantity)),line=(k,key)=>`<tr><td>${k}</td><td class="n">${rs(h.before[key])}</td><td class="n">${rs(h.after[key])}</td></tr>`;
    out.innerHTML=`<div class="card"><div class="hd"><span>${n?(h.quantity<0?'Short':'Long')+' about '+n.toLocaleString('en-IN')+' '+esc(h.instrument)+' ('+rs(Math.abs(h.value))+')':'Less than one unit of '+esc(h.instrument)}</span><span class="big">${f(h.cut,1)}% less VaR</span></div><div class="bd"><table><thead><tr><th></th><th class="n">Now</th><th class="n">With the hedge</th></tr></thead><tbody>${line('1-day VaR 95%','var95')}${line('1-day VaR 99%','var99')}${line('10-day VaR 95%','var10d')}${line('Expected shortfall 95%','es95')}</tbody></table>
    <p class="note">The amount is added to what the book already holds. It is the best size for one day only and needs recalculating as prices and forecasts change. Costs, margin and short-selling rules are not included.</p></div></div>`};
  m.querySelector('#hg').onclick=draw;inp.onkeydown=e=>{if(e.key==='Enter')draw()};draw()}

function stress(m){
  const B=S.backtest,SR=S.backtest_series||[],ST=S.stress||[],club=bookRisk(POS);
  if(!B){m.innerHTML='<h1>Backtest & stress</h1><p class="lead">No history in this snapshot. Rebuild it without --no-history.</p>';return}
  const n=B.normal;
  m.innerHTML=`<h1>${n.verdict==='consistent with 5%'?'The VaR has held up: ':'The VaR needs attention: '}${n.exceedances} breaches in ${n.days} days (${pc(n.rate,1)})</h1>
  <p class="lead">For every session since ${esc(B.first)} we rebuilt the VaR the engine would have published the evening before, using only data available then, for today's holdings, and compared it with what those holdings actually did the next day.${HS&&HS.history_differs?' <span class="warn">The holdings have changed since this history was built, so it describes the earlier book until the next rebuild.</span>':''} A well-calibrated 95% VaR is breached on about 5% of days.</p>
  <div class="grid g3">
   <div class="card"><div class="hd"><span>Breach rate</span><span class="big">${pc(n.rate,1)}</span></div><div class="bd">
    <div class="row"><span class="k">Expected</span><span class="v">5.0%</span></div>
    <div class="row"><span class="k">Kupiec test p-value</span><span class="v">${f(n.kupiec_p,2)}</span></div>
    <div class="row"><span class="k">Breaches clustered? (p)</span><span class="v">${f(n.clustering_p,2)}</span></div>
    <p class="note">p above 0.05 means the rate is statistically consistent with 5% and breaches do not bunch together.</p></div></div>
   <div class="card"><div class="hd"><span>Bad-day multipliers</span><span class="big">\u00d7${f(B.k95_full,2)}</span></div><div class="bd">
    <div class="row"><span class="k">VaR multiplier (bell curve 1.645)</span><span class="v">${f(B.k95_full,3)}</span></div>
    <div class="row"><span class="k">Expected-shortfall multiplier (bell curve 2.063)</span><span class="v">${f(B.es_mult,3)}</span></div>
    <div class="row"><span class="k">Excess kurtosis of daily outcomes</span><span class="v">${f(B.z_kurtosis,2)}</span></div>
    <p class="note">Measured on this book's own history. Tails are fatter than a bell curve, so the average bad-day loss is about ${f((B.es_mult/2.0627-1)*100,0)}% larger than the textbook figure.</p></div></div>
   <div class="card"><div class="hd"><span>Worst days for today's book</span><span class="big">${rs(B.worst_days[0].pnl)}</span></div><div class="bd">
    ${B.worst_days.map(w=>`<div class="row"><span class="k">${esc(w.date)}</span><span class="v">${rs(w.pnl)} \u00b7 ${f(-w.z,1)}\u00d7 the typical move</span></div>`).join('')}</div></div></div>
  <div class="card" style="margin-top:14px"><div class="bd"><h2 style="margin-bottom:6px">Daily result vs the VaR set the evening before (last ${SR.length} sessions)</h2>
   <div class="key"><span><i style="background:var(--weight)"></i>daily P&amp;L of today's book</span><span><i style="background:var(--bad)"></i>loss beyond VaR</span><span><i style="background:var(--tealhi);height:2px"></i>\u2212VaR</span></div><div id="btc" style="position:relative"></div></div></div>
  <div class="card" style="margin-top:14px"><div class="bd"><h2 style="margin-bottom:6px">Stress tests on today's book (${rs(club.net)})</h2>
   <p class="note">Replays apply each holding's actual move on that day; a holding not yet listed then uses its beta. Market shocks show a range from ordinary beta to the beta measured on falling days.</p>
   <div class="scroll"><table><thead><tr><th>Scenario</th><th class="n">Market</th><th class="n">Book loss</th><th class="n">% of book</th><th class="n">vs today's VaR</th><th>Biggest losers</th></tr></thead><tbody>
   ${ST.map(x=>`<tr><td>${esc(x.name)}${x.proxied?`<div class="note">${x.proxied} holding(s) proxied</div>`:''}</td><td class="n">${pc(x.market_ret,1)}</td><td class="n"><b>${x.kind==='shock'?rs(x.pnl_ordinary)+' to '+rs(x.pnl):rs(x.pnl)}</b></td><td class="n">${x.kind==='shock'?pc(x.pnl_ordinary_pct,1)+' to '+pc(x.pnl_pct,1):pc(x.pnl_pct,1)}</td><td class="n">${f(Math.abs(x.pnl)/club.var95,1)}\u00d7</td><td class="note">${x.worst.slice(0,3).map(w=>esc(w.symbol)+' '+rs(w.pnl)).join(', ')}</td></tr>`).join('')}
   </tbody></table></div></div></div>`;
  const host=m.querySelector('#btc'),draw=()=>{const W=Math.max(320,host.clientWidth),H=240,pl=64,pr=8,pt=8,pb=24,n=SR.length;
    const lo=Math.min(...SR.map(r=>Math.min(r[1],-r[2])))*1.05,hi=Math.max(...SR.map(r=>r[1]))*1.05;
    const X=i=>pl+(W-pl-pr)*i/(n-1),Y=v=>pt+(H-pt-pb)*(hi-v)/(hi-lo),bw=Math.max(1,(W-pl-pr)/n-0.6);
    let g='';const step=Math.pow(10,Math.floor(Math.log10((hi-lo)/4)));const st=Math.ceil((hi-lo)/4/step)*step;
    for(let v=Math.ceil(lo/st)*st;v<=hi;v+=st)g+=`<line x1="${pl}" x2="${W-pr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${pl-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="var(--ink3)">${(v/1000).toFixed(0)}k</text>`;
    SR.forEach((r,i)=>{const br=r[1]< -r[2];const y0=Y(0),y1=Y(r[1]);g+=`<rect x="${X(i)-bw/2}" y="${Math.min(y0,y1)}" width="${bw}" height="${Math.max(1,Math.abs(y1-y0))}" fill="${br?'var(--bad)':'var(--weight)'}"><title>${r[0]}: ${rs(r[1])}, VaR ${rs(r[2])}${br?' \u2014 breach':''}</title></rect>`});
    g+=`<path d="${SR.map((r,i)=>(i?'L':'M')+X(i).toFixed(1)+','+Y(-r[2]).toFixed(1)).join('')}" fill="none" stroke="var(--tealhi)" stroke-width="1.6"/>`;
    for(let k=0;k<5;k++){const i=Math.round(k*(n-1)/4);g+=`<text x="${X(i)}" y="${H-6}" text-anchor="${k===0?'start':k===4?'end':'middle'}" font-size="11" fill="var(--ink3)">${SR[i][0].slice(0,7)}</text>`}
    host.innerHTML=`<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Daily P&L against VaR">${g}</svg>`};
  draw();const ro=new ResizeObserver(draw);ro.observe(host)}

function strategies(m){
  m.innerHTML=`<h1>One check for any strategy</h1><p class="lead">Register a strategy once: what it trades, how it is exposed, the one-day move it is built to survive and its risk budget. Before each session the same rules give GO, REDUCE or PAUSE. The owner decides what to do with it.</p>
  <div class="card"><div class="bd"><div class="form"><label>Name<input id="sn" placeholder="e.g. Banks momentum"></label><label>Instruments (comma-separated)<input id="si" placeholder="e.g. AXISBANK, KOTAKBANK"></label>
  <label>Exposure<select id="se"><option value="long">Long</option><option value="short">Short</option><option value="neutral">Market-neutral</option><option value="long_vol">Long volatility</option><option value="short_vol">Short volatility</option></select></label>
  <label>Tolerance: 1-day move it can take (%)<input id="st" type="number" step="0.1" value="2"></label><label>Risk budget (% of club risk)<input id="sb" type="number" step="1" value="20"></label>
  <label>Implied volatility, if traded (%)<input id="sv" type="number" step="0.1" placeholder="optional"></label><label style="grid-template-columns:auto 1fr;align-items:center"><input id="sx" type="checkbox" style="min-height:20px"> event day</label><button class="btn" id="sadd">Register and check</button></div></div></div>
  <div id="sl" class="grid g2" style="margin-top:14px"></div>`;
  const q=id=>m.querySelector(id);
  const draw=()=>{q('#sl').innerHTML=STRATS.length?STRATS.map((s,i)=>{const c=stratCheck(s);return `<div class="card"><div class="hd"><span>${esc(s.name)}</span><span class="rec">${pill(c.rec)}</span></div><div class="bd"><div class="note">${esc(s.instruments.join(', '))} · ${esc(s.exposure.replace('_',' '))} · tolerance ${s.tolerance}% · budget ${s.budget}%</div>${c.reasons.map(r=>`<div class="row"><span class="k">${esc(r)}</span></div>`).join('')}<button class="btn ghost" data-i="${i}" style="margin-top:8px">Remove</button></div></div>`}).join(''):'<p class="note">No strategies registered yet. Positions tagged with a strategy name on the Holdings tab count towards its budget.</p>';
    q('#sl').querySelectorAll('button[data-i]').forEach(b=>b.onclick=()=>{STRATS.splice(+b.dataset.i,1);save();draw()})};
  q('#sadd').onclick=()=>{const name=q('#sn').value.trim(),ins=q('#si').value.split(',').map(x=>x.trim().toUpperCase()).filter(Boolean);if(!name||!ins.length)return;
    STRATS.push({name,instruments:ins,exposure:q('#se').value,tolerance:+q('#st').value||0,budget:+q('#sb').value||0,iv:+q('#sv').value||0,event:q('#sx').checked});save();draw()};
  draw()}

function limits(m){
  m.innerHTML=`<h1>Limits the committee sets</h1><p class="lead">Change a level and every page recomputes. A breach never blocks a trade: it is shown to the member and recorded for the CIO and IC.</p><div class="card"><div class="bd" id="lt"></div></div><p class="note" style="margin-top:8px"><button class="btn ghost" id="lr">Reset to proposed levels</button></p>`;
  const draw=()=>{const r=bookRisk(POS),L=checkLimits(r);
    m.querySelector('#lt').innerHTML=`<div class="scroll"><table><thead><tr><th>Limit</th><th class="n">Level</th><th class="n">Now</th><th>Worst</th><th>Status</th></tr></thead><tbody>`+
    LIM.map(l=>{const c=L.find(x=>x.id===l.id)||{};return `<tr><td>${esc(l.label)}</td><td class="n"><input type="number" step="any" value="${l.max}" data-id="${l.id}" style="width:110px;text-align:right"> ${esc(l.unit)}</td><td class="n">${c.value==null?'—':f(c.value,2)}</td><td>${esc(c.worst??(l.scope==='order'?'checked per order':''))}</td><td>${l.scope==='order'?'<span class="note">on the order ticket</span>':c.value==null?'<span class="note">not measured</span>':c.breach?'<span class="bad">!! breach</span>':'<span class="ok">✓ within</span>'}</td></tr>`}).join('')+'</tbody></table></div>';
    m.querySelectorAll('input[data-id]').forEach(i=>i.onchange=()=>{const l=LIM.find(x=>x.id===i.dataset.id);l.max=+i.value;save();draw()})};
  m.querySelector('#lr').onclick=()=>{LIM=S.limits.map(l=>({...l}));save();draw()};draw()}

function method(m){
  m.innerHTML=`<h1>How the numbers are made</h1><div class="card"><div class="bd">
  <div class="row"><span class="k">Per instrument</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">next-session intraday variance from seven models (PANEL, trained on all stocks, is the main one; Log-HAR, HAR and EWMA are fallbacks), plus overnight variance from the stock's own opening gaps, scaled by the forecast</span></div>
  <div class="row"><span class="k">Between instruments</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">correlation of daily open-to-close returns over ${S.window} sessions, shrunk 20% toward the average</span></div>
  <div class="row"><span class="k">Book</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">σ = √(v′Σv) in rupees; VaR 95% = k·σ and expected shortfall = kₑ·σ, with k and kₑ calibrated on the book's own history (bell curve: 1.645 and 2.063); risk share = vᵢ(Σv)ᵢ/σ²</span></div>
  <div class="row"><span class="k">Longer and rarer losses</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">10-day VaR = 1-day VaR × √10, which assumes volatility stays as forecast. 99% VaR uses the bell curve: on test portfolios in 2022–2024 losses passed it on about 1.8% of days instead of 1%, so read it as a low estimate</span></div>
  <div class="row"><span class="k">Part of VaR</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">risk share × the book's VaR, so the parts add up to the total; a negative part means the holding offsets the others. VaR per extra ₹1,000 is the change from buying ₹1,000 more</span></div>
  <div class="row"><span class="k">Likely range</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">80% range for the next session's market-hours volatility, from the instrument's own past forecast errors; overnight gaps are not in it</span></div>
  <div class="row"><span class="k">Hedge size</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">the amount that minimises 1-day variance: −covariance(book, hedge) / variance(hedge)</span></div>
  <div class="row"><span class="k">Checked</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">daily VaR backtest with Kupiec and Christoffersen tests; market-hours correlations chosen because they passed, close-to-close ones made VaR too cautious</span></div>
  <div class="row"><span class="k">Market</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">${esc(S.market_symbol)} ; beta from ${S.window} daily close-to-close returns. ${S.market_symbol==='NIFTY'?'The risk of NIFTYBEES is measured on the index too: the fund&#39;s first trade of the day is often far off the index and would overstate it':S.market_symbol==='NIFTYBEES'?'This fund&#39;s first trade of the day is often far off the index, so its measured volatility runs above it. Add NIFTY to the data to measure the market on the index':''}</span></div>
  <div class="row"><span class="k">Status</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">each forecast ranked against the instrument's own last 504 forecasts, plus model health, model disagreement and jumps</span></div>
  <div class="row"><span class="k">Not covered</span><span class="v" style="white-space:normal;text-align:left;max-width:70%">options and futures (to be added as delta-equivalent exposure); instruments without market data are listed, not guessed</span></div>
  <p class="note">Prototype: prices are the last close in the data, positions are the club book as listed on Investor Relations, member tags are placeholders. Nothing here places, blocks or sizes an order.</p></div></div>`}
render();
}
</script></body></html>
"""
