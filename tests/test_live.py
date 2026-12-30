import datetime as dt
import gzip
import json

import numpy as np
import pandas as pd

from volengine import live
from volengine.data import load_stock
from volengine.config import EngineConfig


def _session(day, start_price=100.0, step=0.05):
    out = []
    p = start_price
    for i in range(75):
        t = pd.Timestamp(day) + pd.Timedelta(minutes=9 * 60 + 15 + 5 * i)
        out.append([t.strftime("%Y-%m-%dT%H:%M:%S+05:30"), p, p + 0.2, p - 0.2, p + step, 1000 + i, 0])
        p += step
    return out


class FakeUpstox:
    """Stands in for urllib: answers the instrument file and candle URLs like the Upstox API."""
    def __init__(self, days):
        self.days = days
        self.urls = []

    def __call__(self, req):
        url = req.full_url
        self.urls.append(url)
        if url.endswith("NSE.json.gz"):
            items = [{"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "ABC",
                      "instrument_key": "NSE_EQ|INE000A01011"}]
            return gzip.compress(json.dumps(items).encode())
        assert req.headers.get("Authorization") == "Bearer T0KEN"
        if "/intraday/" in url:
            return json.dumps({"status": "success", "data": {"candles": []}}).encode()
        to, frm = url.rstrip("/").split("/")[-2:]
        candles = []
        for d in self.days:
            if frm <= d <= to:
                candles += _session(d)
        candles.reverse()                       # the API returns newest first
        return json.dumps({"status": "success", "data": {"candles": candles}}).encode()


def test_upstox_fetch_chunks_and_parses():
    days = ["2025-01-02", "2025-01-03", "2025-02-10"]
    fake = FakeUpstox(days)
    src = live.UpstoxSource("T0KEN", rate_per_sec=1000, opener=fake)
    df = src.fetch("ABC", dt.date(2025, 1, 1), dt.date(2025, 2, 15))
    assert len(df) == 3 * 75
    assert df["ts"].is_monotonic_increasing
    assert df["ts"].iloc[0] == pd.Timestamp("2025-01-02 09:15")
    hist = [u for u in fake.urls if "/historical-candle/NSE_EQ%7C" in u]
    assert len(hist) == 2                       # 46 days -> two requests of at most 28 days
    assert "/minutes/5/2025-01-28/2025-01-01" in hist[0]


def test_update_folder_is_incremental_and_engine_reads_it(tmp_path):
    fake = FakeUpstox(["2025-01-02", "2025-01-03"])
    src = live.UpstoxSource("T0KEN", rate_per_sec=1000, opener=fake)
    d = tmp_path / "live"
    rep = live.update_folder(src, ["ABC"], str(d), "2025-01-01", end=dt.date(2025, 1, 3))
    assert rep["rows_added"].iloc[0] == 150
    fake.days.append("2025-01-06")
    rep2 = live.update_folder(src, ["ABC"], str(d), "2025-01-01", end=dt.date(2025, 1, 6))
    assert rep2["rows_added"].iloc[0] == 75     # only the new session is appended
    assert live.last_timestamp(str(d / "ABC.csv")) == pd.Timestamp("2025-01-06 15:25")
    cfg = EngineConfig().data
    cfg.holdout_start = None
    daily, R, dates, r = load_stock(str(d / "ABC.csv"), cfg)
    assert r.sessions_complete == 3 and r.rows_duplicate_ts == 0


def test_stock_listed_after_history_start(tmp_path):
    fake = FakeUpstox(["2025-03-03", "2025-03-04"])      # the first requests cover months without candles
    src = live.UpstoxSource("T0KEN", rate_per_sec=1000, opener=fake)
    rep = live.update_folder(src, ["ABC"], str(tmp_path), "2025-01-01", end=dt.date(2025, 3, 4))
    assert rep["status"].iloc[0] == "ok", rep["message"].iloc[0]
    assert rep["rows_added"].iloc[0] == 150
    assert live.last_timestamp(str(tmp_path / "ABC.csv")) == pd.Timestamp("2025-03-04 15:25")


def test_kotak_months_without_candles():
    class Client:
        def historical_data(self, neosymbol, interval, from_date, to_date):
            day = [c[:6] for c in _session("2025-03-03")] if from_date <= "2025-03-03" <= to_date else []
            return {"data": {"candles": day}}
    src = live.KotakSource(Client(), {"ABC": "nse_cm|1"}, interval="5min", rate_per_sec=1000)
    df = src.fetch("ABC", dt.date(2025, 1, 1), dt.date(2025, 3, 4))
    assert len(df) == 75 and pd.api.types.is_datetime64_any_dtype(df["ts"])


def test_kotak_parse_and_resample():
    rows = []
    t0 = pd.Timestamp("2025-03-03 09:15")
    for i in range(375):
        t = t0 + pd.Timedelta(minutes=i)
        rows.append({"time": t.strftime("%Y-%m-%d %H:%M:%S"), "open": 100 + i, "high": 101 + i, "low": 99 + i,
                     "close": 100.5 + i, "volume": 10})

    class FakeClient:
        def historical_data(self, neosymbol, interval, from_date, to_date):
            assert neosymbol == "nse_cm|2885" and interval == "1min"
            return {"status": "SUCCESS", "data": {"candles": rows}}

    src = live.KotakSource(FakeClient(), {"RELIANCE": "nse_cm|2885"}, rate_per_sec=1000)
    df = src.fetch("RELIANCE", dt.date(2025, 3, 3), dt.date(2025, 3, 3))
    assert len(df) == 75
    first = df.iloc[0]
    assert first["ts"] == pd.Timestamp("2025-03-03 09:15")
    assert first["open"] == 100 and first["close"] == 104.5 and first["high"] == 105 and first["volume"] == 50


def test_kotak_list_candles_with_epoch():
    t = int(pd.Timestamp("2025-03-03 09:15", tz="Asia/Kolkata").timestamp())
    res = {"data": {"candles": [[t, 1, 2, 0.5, 1.5, 7]]}}
    df = live.KotakSource._parse(res)
    assert df["ts"].iloc[0] == pd.Timestamp("2025-03-03 09:15")


def test_append_follows_the_files_own_column_order(tmp_path):
    from volengine.live import _write
    p = tmp_path / "AAA.csv"
    p.write_text("date,close,open,high,low,volume\n2024-01-01 15:25:00+05:30,2,1,3,0.5,10\n")
    _write(pd.DataFrame({"ts": [pd.Timestamp("2024-01-02 09:15")], "open": [11.0], "high": [13.0], "low": [10.0], "close": [12.0], "volume": [5]}), str(p), True)
    last = pd.read_csv(p).iloc[-1]
    assert last["open"] == 11 and last["close"] == 12 and last["volume"] == 5
