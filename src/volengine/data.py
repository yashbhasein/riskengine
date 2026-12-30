"""Loading 5-minute bar files and turning them into per-session measures.

Design rules (from the project's audit requirements):
  * Rows on/after ``holdout_start`` are removed right after timestamps are parsed,
    before any price column is converted to numbers. They never reach a model.
  * Missing sessions stay missing. Nothing is forward-filled, interpolated or repaired.
  * Incomplete sessions (fewer than ``min_bars`` bars, e.g. Muhurat trading) are
    excluded explicitly and counted.
  * Every anomaly (duplicates, zero volume, stale prices, huge returns) is counted.
"""
from __future__ import annotations

import hashlib
import io
import os
import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .config import BARS_PER_SESSION, INDICES, DataConfig

_DT_NAMES = ["datetime", "date_time", "timestamp", "time_stamp", "dt"]
_DATE_NAMES = ["date", "trade_date", "tradedate"]
_TIME_NAMES = ["time", "bar_time"]
_PRICE_ALIASES = {
    "open": ["open", "o"],
    "high": ["high", "h"],
    "low": ["low", "l"],
    "close": ["close", "c", "ltp", "last"],
    "volume": ["volume", "vol", "v", "qty", "quantity"],
}


def file_fingerprint(path: str, chunk: int = 1 << 20) -> str:
    """Cheap, stable fingerprint: size + mtime-free hash of the first and last 1 MiB."""
    size = os.path.getsize(path)
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(chunk))
        if size > chunk:
            fh.seek(max(size - chunk, chunk))
            h.update(fh.read(chunk))
    return h.hexdigest()[:16]


def symbol_from_path(path: str) -> str:
    name = os.path.basename(path)
    for ext in (".csv.gz", ".csv", ".txt"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return name.upper()


def list_data_files(folder: str) -> list[str]:
    out = []
    for root, dirs, files in os.walk(folder):
        # skip hidden / tool folders such as .ipynb_checkpoints and __MACOSX
        dirs[:] = [d for d in dirs if not d.startswith((".", "__"))]
        for f in files:
            if f.lower().endswith((".csv", ".csv.gz")) and not f.startswith(("_", ".")) and "checkpoint" not in f.lower():
                out.append(os.path.join(root, f))
    return sorted(out)


def _find(cols: dict, names: list[str]) -> Optional[str]:
    for n in names:
        if n in cols:
            return cols[n]
    return None


def _parse_timestamps(s: pd.Series, dayfirst: bool) -> pd.Series:
    s = s.astype(str).str.strip()
    # the usual NSE vendor layout, "2024-01-31 09:15:00+05:30" on every row, is already IST: decode it directly
    if len(s) and s.str.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\+05:30").all():
        try:
            ts = s.str.slice(0, 19).to_numpy(dtype="U19").astype("datetime64[s]")
            return pd.Series(ts.astype("datetime64[us]"), index=s.index)
        except ValueError:                                     # an impossible date: let the tolerant path mark it
            pass
    if s.str.fullmatch(r"\d{9,13}").all():                      # epoch seconds / milliseconds
        unit = "ms" if s.str.len().max() >= 13 else "s"
        ts = pd.to_datetime(s.astype("int64"), unit=unit, utc=True)
        return ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    has_offset = s.str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$", regex=True)
    if has_offset.any():
        ts = pd.to_datetime(s.where(has_offset), errors="coerce", utc=True, dayfirst=dayfirst)
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        if not has_offset.all():                               # naive rows: assume already IST
            naive = pd.to_datetime(s[~has_offset], errors="coerce", dayfirst=dayfirst)
            ts = ts.copy()
            ts[~has_offset] = naive
        return ts
    return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)


@dataclass
class LoadReport:
    symbol: str
    path: str
    fingerprint: str
    rows_read: int = 0
    rows_bad_timestamp: int = 0
    rows_holdout_dropped: int = 0
    rows_bad_price: int = 0
    rows_duplicate_ts: int = 0
    rows_outside_session: int = 0
    bar_label: str = ""
    sessions_seen: int = 0
    sessions_complete: int = 0
    sessions_incomplete: int = 0
    sessions_suspect: int = 0
    sessions_zero_rv: int = 0
    sessions_no_volume: int = 0
    zero_volume_bars: int = 0
    stale_return_bars: int = 0
    overnight_flags: int = 0
    first_date: str = ""
    last_date: str = ""
    status: str = "ok"
    message: str = ""
    columns_detected: dict = field(default_factory=dict)


def head_hash(path: str, chunk: int = 1 << 20) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read(chunk)).hexdigest()[:16]


def read_bars(path: str, cfg: DataConfig, start_byte: int = 0) -> tuple[pd.DataFrame, LoadReport]:
    """Read one file into a clean bar frame with columns ts, open, high, low, close, volume.
    With ``start_byte`` only the rows appended after that offset are read (header taken from line 1)."""
    rep = LoadReport(symbol=symbol_from_path(path), path=path, fingerprint=file_fingerprint(path))
    if start_byte:
        with open(path, "rb") as fh:
            header = fh.readline()
            fh.seek(start_byte)
            tail = fh.read()
        raw = pd.read_csv(io.BytesIO(header + tail), dtype=str) if tail.strip() else pd.read_csv(io.BytesIO(header), dtype=str)
    else:
        raw = pd.read_csv(path, dtype=str)
    rep.rows_read = len(raw)
    cols = {c.strip().lower(): c for c in raw.columns}

    dt_col = _find(cols, _DT_NAMES)
    date_col = _find(cols, _DATE_NAMES)
    time_col = _find(cols, _TIME_NAMES)
    if dt_col is not None:
        ts_str = raw[dt_col]
    elif date_col is not None and time_col is not None:
        ts_str = raw[date_col].astype(str).str.strip() + " " + raw[time_col].astype(str).str.strip()
    elif date_col is not None:
        ts_str = raw[date_col]
    else:
        raise ValueError(f"{path}: no timestamp column found in {list(raw.columns)}")
    price_cols = {k: _find(cols, v) for k, v in _PRICE_ALIASES.items()}
    missing = [k for k in ("open", "close") if price_cols[k] is None]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    rep.columns_detected = {"timestamp": dt_col or f"{date_col}+{time_col}", **{k: v for k, v in price_cols.items() if v}}

    ts = _parse_timestamps(ts_str, cfg.dayfirst)
    good_ts = ts.notna()
    rep.rows_bad_timestamp = int((~good_ts).sum())
    raw, ts = raw.loc[good_ts], ts[good_ts]

    # ---- holdout seal: drop before any price is decoded --------------------
    if cfg.holdout_start:
        keep = ts < pd.Timestamp(cfg.holdout_start)
        rep.rows_holdout_dropped = int((~keep).sum())
        raw, ts = raw.loc[keep], ts[keep]

    df = pd.DataFrame({"ts": ts.values})
    for k, c in price_cols.items():
        df[k] = pd.to_numeric(raw[c].values, errors="coerce") if c else np.nan
    bad = df[["open", "close"]].isna().any(axis=1) | (df["open"] <= 0) | (df["close"] <= 0)
    rep.rows_bad_price = int(bad.sum())
    df = df.loc[~bad].sort_values("ts", kind="mergesort")
    dup = df["ts"].duplicated(keep="first")
    rep.rows_duplicate_ts = int(dup.sum())
    df = df.loc[~dup].reset_index(drop=True)
    return df, rep


def _slot_minutes(label: str) -> np.ndarray:
    start = 9 * 60 + 15 + (5 if label == "end" else 0)
    return start + 5 * np.arange(BARS_PER_SESSION)


def detect_bar_label(df: pd.DataFrame) -> str:
    mins = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    has_0915 = bool((mins == 555).any())
    has_1530 = bool((mins == 930).any())
    if has_0915:
        return "start"
    if has_1530:
        return "end"
    return "start"


def sessionize(df: pd.DataFrame, rep: LoadReport, cfg: DataConfig):
    """Turn bars into a (sessions x 75) matrix of 5-minute log returns plus daily measures.

    Returns ``daily`` (one row per observed session) and ``R`` (n_complete x 75 log returns,
    the first return being open-to-close of the first bar) with ``R_dates``.
    """
    label = cfg.bar_label if cfg.bar_label in ("start", "end") else detect_bar_label(df)
    rep.bar_label = label
    slots = _slot_minutes(label)
    mins = (df["ts"].dt.hour * 60 + df["ts"].dt.minute).to_numpy()
    on_grid = np.isin(mins, slots) & (df["ts"].dt.second.to_numpy() == 0)
    rep.rows_outside_session = int((~on_grid).sum())
    df = df.loc[on_grid].copy()
    df["slot"] = np.searchsorted(slots, mins[on_grid])
    df["date"] = df["ts"].dt.normalize()

    counts = df.groupby("date", sort=True)["slot"].size()
    rep.sessions_seen = int(len(counts))
    if cfg.min_bars != BARS_PER_SESSION:
        raise ValueError("min_bars must equal 75 in this version: partial sessions are excluded, never repaired")
    complete_dates = counts.index[counts == BARS_PER_SESSION]
    rep.sessions_incomplete = int(rep.sessions_seen - len(complete_dates))

    # open/close of every observed session (complete or not) for overnight returns
    first = df.groupby("date", sort=True).first()
    last = df.groupby("date", sort=True).last()
    daily = pd.DataFrame(index=counts.index)
    daily["n_bars"] = counts
    daily["complete"] = daily.index.isin(complete_dates)
    daily["first_open"] = first["open"]
    daily["last_close"] = last["close"]
    prev_close = daily["last_close"].shift(1)
    daily["on_ret"] = np.log(daily["first_open"] / prev_close)

    sub = df[df["date"].isin(complete_dates)]
    n = len(complete_dates)
    C = np.full((n, BARS_PER_SESSION), np.nan)
    O = np.full((n, BARS_PER_SESSION), np.nan)
    V = np.full((n, BARS_PER_SESSION), np.nan)
    row = pd.Index(complete_dates).get_indexer(sub["date"])
    H = np.full((n, BARS_PER_SESSION), np.nan)
    L = np.full((n, BARS_PER_SESSION), np.nan)
    C[row, sub["slot"].to_numpy()] = sub["close"].to_numpy()
    H[row, sub["slot"].to_numpy()] = sub["high"].to_numpy()
    L[row, sub["slot"].to_numpy()] = sub["low"].to_numpy()
    O[row, sub["slot"].to_numpy()] = sub["open"].to_numpy()
    V[row, sub["slot"].to_numpy()] = sub["volume"].to_numpy()
    R = np.empty_like(C)
    with np.errstate(divide="ignore", invalid="ignore"):
        R[:, 0] = np.log(C[:, 0] / O[:, 0])
        R[:, 1:] = np.diff(np.log(C), axis=1)
    R_valid = np.where(np.isfinite(R), R, 0.0)

    rv = (R_valid ** 2).sum(axis=1)
    absr = np.abs(R_valid)
    m = BARS_PER_SESSION
    bpv = (np.pi / 2.0) * (m / (m - 1.0)) * (absr[:, 1:] * absr[:, :-1]).sum(axis=1)
    oc = np.log(C[:, -1] / O[:, 0]) if n else np.array([])
    max_abs = absr.max(axis=1) if n else np.array([])
    stale = (R_valid == 0).sum(axis=1)
    zero_vol = np.nansum(V == 0, axis=1) if n else np.array([])

    vol_total = np.nansum(V, axis=1) if n else np.array([])
    # an index reports volume 0 every day: that is "not applicable", not "nobody traded"
    has_volume = bool(np.isfinite(V).any()) if n and rep.symbol not in INDICES else False
    meas = pd.DataFrame(
        {"rv": rv, "bpv": bpv, "oc_ret": oc, "max_abs_r": max_abs, "stale_bars": stale, "zero_vol_bars": zero_vol,
         "volume_total": vol_total if has_volume else np.nan},
        index=pd.Index(complete_dates, name="date"),
    )
    # further measures of the same session, inputs of the PANEL model
    r2 = R_valid ** 2
    lc = np.log(C)
    meas["rs_neg"] = (r2 * (R_valid < 0)).sum(axis=1)                         # downside semivariance
    meas["rq"] = (m / 3.0) * (r2 ** 2).sum(axis=1)                             # realized quarticity
    meas["rv_sub"] = sum((np.diff(lc[:, k::3], axis=1) ** 2).sum(axis=1) for k in range(3)) / 3 * (m / (m - 3.0))  # 15-min RV, averaged over 3 grids
    meas["rv_last"] = r2[:, -12:].sum(axis=1)                                  # last hour
    meas["rv_first"] = r2[:, :6].sum(axis=1)                                   # first half hour
    with np.errstate(divide="ignore", invalid="ignore"):
        park = (np.log(H / L) ** 2).sum(axis=1) / (4 * np.log(2))              # Parkinson, bar by bar
        rng = np.log(H.max(axis=1) / L.min(axis=1)) ** 2 / (4 * np.log(2)) if n else np.array([])
    meas["park_var"] = np.where(np.isfinite(park), park, np.nan)
    meas["range_var"] = np.where(np.isfinite(rng), rng, np.nan)
    meas["value"] = (V * C).sum(axis=1) if has_volume else np.nan              # traded value
    meas["jump"] = np.maximum(meas["rv"] - meas["bpv"], 0.0)
    meas["suspect"] = meas["max_abs_r"] > cfg.suspect_abs_return
    daily = daily.join(meas, how="left")
    daily["on_flag"] = daily["on_ret"].abs() > cfg.suspect_overnight_return

    rep.sessions_complete = int(n)
    rep.sessions_suspect = int(meas["suspect"].sum())
    rep.sessions_zero_rv = int((meas["rv"] <= 0).sum())
    rep.zero_volume_bars = int(np.nansum(zero_vol)) if n else 0
    rep.stale_return_bars = int(stale.sum()) if n else 0
    rep.overnight_flags = int(daily["on_flag"].sum())
    if len(daily):
        rep.first_date = str(daily.index[0].date())
        rep.last_date = str(daily.index[-1].date())

    # the usable target: complete, positive, and (optionally) not suspect
    usable = daily["complete"] & (daily["rv"] > 0)
    if has_volume:
        # a "session" in which not a single share traded is a vendor placeholder (seen before listings), not a market
        no_trade = daily["complete"] & (daily["volume_total"].fillna(0) <= 0)
        rep.sessions_no_volume = int(no_trade.sum())
        usable &= ~no_trade
    if cfg.exclude_suspect_sessions:
        usable &= ~daily["suspect"].fillna(False).astype(bool)
    daily["usable"] = usable
    daily.index.name = "date"
    return daily, R, pd.DatetimeIndex(complete_dates)


class NeedFullReload(Exception):
    """The appended rows overlap the cached history: re-read the whole file."""


_COUNTERS = ["rows_read", "rows_bad_timestamp", "rows_holdout_dropped", "rows_bad_price", "rows_duplicate_ts",
             "rows_outside_session", "sessions_seen", "sessions_complete", "sessions_incomplete",
             "sessions_suspect", "sessions_zero_rv", "sessions_no_volume", "zero_volume_bars",
             "stale_return_bars", "overnight_flags"]


def load_stock_incremental(path: str, cfg: DataConfig, cached: pd.DataFrame, cached_report: dict, start_byte: int):
    """Parse only rows appended after ``start_byte`` and splice the new sessions onto the cached daily frame.
    Produces exactly what a full reload would, provided the new rows start a new session."""
    df, rep = read_bars(path, cfg, start_byte)
    if df.empty:
        merged = dataclasses.replace(LoadReport(**{k: v for k, v in cached_report.items() if k in LoadReport.__dataclass_fields__}),
                                     fingerprint=rep.fingerprint)
        return cached, np.empty((0, BARS_PER_SESSION)), pd.DatetimeIndex([]), merged
    last_cached = pd.Timestamp(cached.index.max())
    if df["ts"].min().normalize() <= last_cached:
        raise NeedFullReload(f"{rep.symbol}: appended rows start on or before {last_cached.date()}")
    daily_new, R, dates = sessionize(df, rep, cfg)
    prev_close = float(cached["last_close"].dropna().iloc[-1]) if "last_close" in cached else np.nan
    first = daily_new.index[0]
    daily_new.loc[first, "on_ret"] = np.log(daily_new.loc[first, "first_open"] / prev_close)
    daily_new["on_flag"] = daily_new["on_ret"].abs() > cfg.suspect_overnight_return
    rep.overnight_flags = int(daily_new["on_flag"].sum())
    merged = pd.concat([cached, daily_new[cached.columns.intersection(daily_new.columns)]])
    merged.index.name = "date"
    for c in _COUNTERS:
        setattr(rep, c, int(cached_report.get(c, 0)) + int(getattr(rep, c)))
    rep.first_date = cached_report.get("first_date", rep.first_date)
    rep.bar_label = cached_report.get("bar_label", rep.bar_label)
    rep.columns_detected = cached_report.get("columns_detected", {})
    return merged, R, dates, rep


def load_stock(path: str, cfg: DataConfig):
    """Full pipeline for one file. Returns (daily measures, intraday returns, dates, report)."""
    df, rep = read_bars(path, cfg)
    if df.empty:
        rep.status = "empty"
        rep.message = "no rows left after cleaning/holdout"
        return pd.DataFrame(), np.empty((0, BARS_PER_SESSION)), pd.DatetimeIndex([]), rep
    daily, R, dates = sessionize(df, rep, cfg)
    if rep.sessions_complete == 0:
        rep.status = "no_complete_sessions"
    return daily, R, dates, rep
