"""Live mode: keep a folder of 5-minute candles up to date from a broker API, then run the engine on it.

Two sources are supported:

  Upstox  (REST, v3 historical candle API)
          GET https://api.upstox.com/v3/historical-candle/{instrument_key}/minutes/5/{to_date}/{from_date}
          5-minute candles are available from January 2022, at most one month per request.
          Candles come back as [timestamp, open, high, low, close, volume, open_interest],
          timestamp = candle start in ISO format with +05:30.
          Symbols are mapped to instrument keys (e.g. NSE_EQ|INE002A01018) with Upstox's daily
          instrument file https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz

  Kotak Neo (official Python SDK `kotakneoapi`, imported only when used)
          login: NeoAPI(consumer_key) -> totp_login(mobile_number, ucc, totp) -> totp_validate(mpin)
          candles: client.historical_data(neosymbol="nse_cm|<token>", interval="1min",
                                          from_date="YYYY-MM-DD", to_date="YYYY-MM-DD")
          1-minute candles are aggregated here to 5-minute bars stamped with their start time.
          The response's candle layout is parsed defensively; run with --dry-run first.

Credentials are read from environment variables (or prompted), never written to disk or to any output.
The research folder is never modified: live candles go to a separate folder in the same CSV format
(date,open,high,low,close,volume with 'YYYY-MM-DD HH:MM:SS+05:30' timestamps).
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Iterable, Optional

import pandas as pd

from .config import INDICES
from .data import list_data_files, symbol_from_path

IST = "Asia/Kolkata"
COLS = ["date", "open", "high", "low", "close", "volume"]


def _log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def _to_ist_naive(s: pd.Series) -> pd.Series:
    ts = pd.to_datetime(s, utc=True, errors="coerce")
    return ts.dt.tz_convert(IST).dt.tz_localize(None)


def _date_chunks(start: dt.date, end: dt.date, days: int) -> list[tuple[dt.date, dt.date]]:
    out, a = [], start
    while a <= end:
        b = min(end, a + dt.timedelta(days=days - 1))
        out.append((a, b))
        a = b + dt.timedelta(days=1)
    return out


def _join(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Join the candles of several requests. Requests without candles (the months before a stock was listed)
    are left out: their untyped columns would turn the timestamps into plain objects."""
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ts"] + COLS[1:])


def resample_to_5min(df: pd.DataFrame) -> pd.DataFrame:
    """1-minute (or finer) candles -> 5-minute candles labelled by their START time (09:15, 09:20, ...)."""
    if df.empty:
        return df
    g = df.set_index("ts").sort_index()
    agg = g.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return agg.dropna(subset=["open", "close"]).reset_index()


# ------------------------------------------------------------------------------------------ Upstox
class UpstoxSource:
    BASE = "https://api.upstox.com/v3"
    INSTRUMENTS = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    MAX_DAYS = 28                      # 1-15 minute candles: at most one month per request
    USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) volengine/0.2"

    def __init__(self, token: str, rate_per_sec: float = 3.0, instruments_path: Optional[str] = None,
                 opener: Optional[Callable[[urllib.request.Request], bytes]] = None):
        if not token:
            raise ValueError("Upstox access token missing: set UPSTOX_ACCESS_TOKEN")
        self.token = token
        self.wait = 1.0 / max(rate_per_sec, 0.1)
        self.instruments_path = instruments_path
        self._open = opener or self._urlopen
        self._last = 0.0
        self._keys: Optional[dict] = None

    @staticmethod
    def _urlopen(req: urllib.request.Request) -> bytes:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()

    def _get(self, url: str, auth: bool = True) -> bytes:
        # Upstox sits behind Cloudflare, which rejects the default "Python-urllib" signature (error 1010)
        headers = {"Accept": "application/json", "User-Agent": self.USER_AGENT,
                   "Accept-Encoding": "identity"}
        if auth:
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in range(5):
            sleep = self.wait - (time.time() - self._last)
            if sleep > 0:
                time.sleep(sleep)
            self._last = time.time()
            try:
                return self._open(urllib.request.Request(url, headers=headers))
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                body = e.read()[:300].decode("utf-8", "replace") if hasattr(e, "read") else ""
                raise RuntimeError(f"Upstox HTTP {e.code} for {url.split('?')[0]}: {body}") from None
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                # flaky local network (TLS interception, socket blocked for a moment): back off and retry
                if attempt < 4:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise RuntimeError(f"network error for {url.split('?')[0]}: {e}") from None
        raise RuntimeError("unreachable")

    def instrument_keys(self) -> dict:
        """trading symbol -> instrument key for NSE cash equities."""
        if self._keys is None:
            p = self.instruments_path
            fresh = p and os.path.exists(p) and dt.date.fromtimestamp(os.path.getmtime(p)) == dt.date.today()
            if fresh:
                with open(p, "rb") as fh:
                    raw = fh.read()
            else:
                raw = self._get(self.INSTRUMENTS, auth=False)
                if p:
                    with open(p, "wb") as fh:      # keep today's copy for inspection and reuse
                        fh.write(raw)
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            items = json.loads(raw)
            self._keys = {}
            rank = {}
            # cash-segment instruments of any type (EQ shares, ETFs, REITs/InvITs); plain EQ wins a name clash
            for it in items:
                index = it.get("segment") == "NSE_INDEX" and it.get("trading_symbol") in INDICES
                if not (it.get("segment") == "NSE_EQ" or index) or "instrument_key" not in it:
                    continue
                sym = str(it.get("trading_symbol", "")).upper()
                if not sym:
                    continue
                r = 0 if it.get("instrument_type") == "EQ" else 1
                # also index the bare symbol for series-suffixed names such as EMBASSY-RR or PGINVIT-IV
                for name, extra in ((sym, 0), (sym.split("-")[0], 2)):
                    if name not in rank or r + extra < rank[name]:
                        rank[name] = r + extra
                        self._keys[name] = it["instrument_key"]
        return self._keys

    def fetch(self, symbol: str, start: dt.date, end: dt.date) -> pd.DataFrame:
        keys = self.instrument_keys()
        key = keys.get(symbol.upper()) or keys.get(symbol.upper().split("-")[0])
        if key is None:
            raise KeyError(f"{symbol}: no NSE_EQ or index instrument key in the Upstox instrument file")
        enc = urllib.parse.quote(key, safe="")
        frames = []
        for a, b in _date_chunks(start, end, self.MAX_DAYS):
            url = f"{self.BASE}/historical-candle/{enc}/minutes/5/{b.isoformat()}/{a.isoformat()}"
            frames.append(self._parse(self._get(url)))
        if end >= pd.Timestamp.now(tz=IST).date():
            # today's candles come from the intraday endpoint
            frames.append(self._parse(self._get(f"{self.BASE}/historical-candle/intraday/{enc}/minutes/5")))
        df = _join(frames)
        return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)

    @staticmethod
    def _parse(raw: bytes) -> pd.DataFrame:
        js = json.loads(raw)
        if js.get("status") != "success":
            raise RuntimeError(f"Upstox error: {str(js)[:300]}")
        c = js.get("data", {}).get("candles", []) or []
        if not c:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame([row[:6] for row in c], columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = _to_ist_naive(df["ts"])
        return df


# ------------------------------------------------------------------------------------------ Kotak Neo
class KotakSource:
    MAX_DAYS = 30

    def __init__(self, client=None, symbol_map: Optional[dict] = None, interval: str = "1min",
                 rate_per_sec: float = 2.0):
        """``client`` = a logged-in neo_api_client.NeoAPI (see ``kotak_login``)."""
        self.client = client
        self.map = {k.upper(): v for k, v in (symbol_map or {}).items()}
        self.interval = interval
        self.wait = 1.0 / max(rate_per_sec, 0.1)
        self._last = 0.0

    def neosymbol(self, symbol: str) -> str:
        s = symbol.upper()
        if s in self.map:
            return self.map[s]
        # fall back to the SDK's search; field names vary by SDK version, so look for the common ones
        res = self.client.search_scrip(exchange_segment="nse_cm", symbol=symbol)
        rows = res.get("data", res) if isinstance(res, dict) else res
        for r in rows or []:
            if not isinstance(r, dict):
                continue
            trd = str(r.get("pTrdSymbol") or r.get("trading_symbol") or r.get("pSymbolName") or "").upper()
            tok = r.get("pSymbol") or r.get("instrument_token") or r.get("token")
            if tok and (trd in (s, f"{s}-EQ")):
                self.map[s] = f"nse_cm|{tok}"
                return self.map[s]
        raise KeyError(f"{symbol}: not found via search_scrip; add it to the --kotak-map CSV (symbol,neosymbol)")

    @staticmethod
    def _parse(res) -> pd.DataFrame:
        data = res.get("data", res) if isinstance(res, dict) else {}
        c = data.get("candles", []) if isinstance(data, dict) else (data or [])
        rows = []
        for x in c or []:
            if isinstance(x, (list, tuple)):
                rows.append(list(x[:6]))
            elif isinstance(x, dict):
                low = {k.lower(): v for k, v in x.items()}
                pick = lambda *ks: next((low[k] for k in ks if k in low), None)
                rows.append([pick("time", "timestamp", "datetime", "date", "t"), pick("open", "o"), pick("high", "h"),
                             pick("low", "l"), pick("close", "c"), pick("volume", "vol", "v")])
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        if df.empty:
            return df
        if pd.api.types.is_numeric_dtype(df["ts"]):
            unit = "ms" if df["ts"].max() > 1e11 else "s"
            df["ts"] = pd.to_datetime(df["ts"], unit=unit, utc=True).dt.tz_convert(IST).dt.tz_localize(None)
        else:
            s = df["ts"].astype(str)
            has_tz = s.str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$", regex=True).all()
            df["ts"] = _to_ist_naive(s) if has_tz else pd.to_datetime(s, errors="coerce")
        for k in ("open", "high", "low", "close", "volume"):
            df[k] = pd.to_numeric(df[k], errors="coerce")
        return df.dropna(subset=["ts", "open", "close"])

    def fetch(self, symbol: str, start: dt.date, end: dt.date, raw_hook=None) -> pd.DataFrame:
        ns = self.neosymbol(symbol)
        frames = []
        for a, b in _date_chunks(start, end, self.MAX_DAYS):
            sleep = self.wait - (time.time() - self._last)
            if sleep > 0:
                time.sleep(sleep)
            self._last = time.time()
            res = self.client.historical_data(neosymbol=ns, interval=self.interval,
                                              from_date=a.isoformat(), to_date=b.isoformat())
            if raw_hook:
                raw_hook(res)
            frames.append(self._parse(res))
        df = _join(frames)
        df = df.drop_duplicates("ts").sort_values("ts")
        return resample_to_5min(df) if self.interval != "5min" else df.reset_index(drop=True)


def kotak_login(totp: Optional[str] = None):
    """Log in with the official SDK using environment variables:
    KOTAK_CONSUMER_KEY, KOTAK_MOBILE (with +91), KOTAK_UCC, KOTAK_MPIN; TOTP from argument or prompt."""
    try:
        from neo_api_client import NeoAPI  # provided by `pip install kotakneoapi`
    except ImportError as e:
        raise RuntimeError("Kotak Neo SDK missing: pip install kotakneoapi") from e
    need = ["KOTAK_CONSUMER_KEY", "KOTAK_MOBILE", "KOTAK_UCC", "KOTAK_MPIN"]
    missing = [k for k in need if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"set environment variables: {', '.join(missing)}")
    totp = totp or input("Kotak TOTP (6 digits from your authenticator): ").strip()
    client = NeoAPI(consumer_key=os.environ["KOTAK_CONSUMER_KEY"])
    client.totp_login(mobile_number=os.environ["KOTAK_MOBILE"], ucc=os.environ["KOTAK_UCC"], totp=totp)
    client.totp_validate(mpin=os.environ["KOTAK_MPIN"])
    return client


# ------------------------------------------------------------------------------------------ folder upkeep
def _write(df: pd.DataFrame, path: str, append: bool) -> int:
    if df.empty:
        return 0
    out = pd.DataFrame({"date": df["ts"].dt.strftime("%Y-%m-%d %H:%M:%S") + "+05:30",
                        "open": df["open"], "high": df["high"], "low": df["low"],
                        "close": df["close"], "volume": df["volume"]})
    if append:                                   # follow the file's own column order, whatever seeded it
        have = list(pd.read_csv(path, nrows=0).columns)
        names = [c.strip().lower() for c in have]
        names[0] = "date" if names[0] in ("datetime", "timestamp") else names[0]
        names = ["volume" if c in ("vol", "qty") else c for c in names]
        if set(out.columns) - set(names):
            raise ValueError(f"{os.path.basename(path)}: columns {have} cannot take date, open, high, low, close, volume")
        out = out.reindex(columns=names)
    out.to_csv(path, mode="a" if append else "w", header=not append, index=False)
    return len(out)


def last_timestamp(path: str) -> Optional[pd.Timestamp]:
    """Read only the tail of a CSV to find its last timestamp."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    with open(path, "rb") as fh:
        fh.seek(max(0, os.path.getsize(path) - 4096))
        lines = fh.read().decode("utf-8", "replace").strip().splitlines()
    for line in reversed(lines):
        first = line.split(",")[0]
        ts = pd.to_datetime(first, errors="coerce", utc="+" in first[10:])
        if pd.notna(ts):
            if ts.tzinfo is not None:
                ts = ts.tz_convert(IST).tz_localize(None)
            return ts
    return None


def bootstrap_from_research(base_dir: str, live_dir: str, history_start: str, symbols: Iterable[str]) -> dict:
    """Copy the research files' rows from ``history_start`` on into the live folder (once)."""
    os.makedirs(live_dir, exist_ok=True)
    paths = {symbol_from_path(p): p for p in list_data_files(base_dir)}
    done = {}
    for s in symbols:
        dst = os.path.join(live_dir, f"{s}.csv")
        if os.path.exists(dst) or s not in paths:
            continue
        raw = pd.read_csv(paths[s], dtype=str)
        keep = raw[raw.iloc[:, 0].str[:10] >= history_start]
        keep.to_csv(dst, index=False)
        done[s] = len(keep)
    return done


def update_folder(source, symbols: list[str], live_dir: str, history_start: str,
                  end: Optional[dt.date] = None, dry_run: bool = False) -> pd.DataFrame:
    """Append every 5-minute candle after each file's last timestamp, up to ``end`` (default today)."""
    os.makedirs(live_dir, exist_ok=True)
    if end is None:
        # only completed sessions: before 15:35 IST today's session is still running, so stop at yesterday
        now = pd.Timestamp.now(tz=IST)
        end = now.date() if (now.hour, now.minute) >= (15, 35) else (now - pd.Timedelta(days=1)).date()
    rows = []
    for i, s in enumerate(symbols, 1):
        path = os.path.join(live_dir, f"{s}.csv")
        last = last_timestamp(path)
        start = (last.date() if last is not None else pd.Timestamp(history_start).date())
        rec = {"symbol": s, "from": str(start), "to": str(end), "rows_added": 0, "status": "ok", "message": ""}
        try:
            df = source.fetch(s, start, end)
            if last is not None:
                df = df[df["ts"] > last]
            if dry_run:
                rec["status"] = "dry_run"
                rec["rows_added"] = len(df)
                rec["message"] = f"first {df['ts'].min()} last {df['ts'].max()}" if len(df) else "no rows"
            else:
                rec["rows_added"] = _write(df, path, append=last is not None)
        except Exception as e:  # noqa: BLE001 - one symbol failing must not stop the rest
            rec["status"] = "error"
            rec["message"] = str(e)[:300]
        rows.append(rec)
        if i % 25 == 0 or i == len(symbols):
            _log(f"live fetch: {i}/{len(symbols)}")
        if dry_run and i >= 3:
            break
    rep = pd.DataFrame(rows)
    if not dry_run:
        rep.to_csv(os.path.join(live_dir, "_fetch_log.csv"), mode="a",
                   header=not os.path.exists(os.path.join(live_dir, "_fetch_log.csv")), index=False)
    return rep
