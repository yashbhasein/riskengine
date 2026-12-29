import json
import os

import numpy as np
import pandas as pd
import pytest

from volengine.audit import future_shock_test, holdout_seal_test
from volengine.backtest import MARKET, build_frame, run, run_models_and_filter
from volengine.config import EngineConfig, ModelConfig
from volengine.data import _parse_timestamps, load_stock, read_bars
from volengine.models import fit_garch, forecast_all, forecast_ewma, forecast_loghar, ModelDiagnostics
from volengine.portfolio import _shrink_psd, analyze, read_holdings
from volengine.risk_filter import apply_filter, past_percentile, qlike
from volengine.synthetic import generate_universe


def _write_session(rows, day, closes, open0=100.0, label="start", fmt="iso", vol=1000):
    start = 9 * 60 + 15 + (5 if label == "end" else 0)
    prev = open0
    for i, c in enumerate(closes):
        t = pd.Timestamp(day) + pd.Timedelta(minutes=start + 5 * i)
        ts = t.strftime("%Y-%m-%d %H:%M:%S") + "+05:30" if fmt == "iso" else t.strftime("%d-%m-%Y %H:%M")
        rows.append({"date": ts, "open": prev, "high": max(prev, c), "low": min(prev, c), "close": c, "volume": vol})
        prev = c


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    generate_universe(str(d), n_stocks=5, start="2020-01-01", end="2025-02-28", seed=3)
    return str(d)


@pytest.fixture(scope="session")
def run_dir(synth, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("run"))
    run(synth, out, EngineConfig(), workers=1)
    return out


# ------------------------------------------------------------------ data
def test_rv_formula_matches_hand_calculation(tmp_path):
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 75)))
    rows = []
    _write_session(rows, "2023-03-01", closes, open0=100.0)
    p = tmp_path / "AAA.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    daily, R, dates, rep = load_stock(str(p), EngineConfig().data)
    r = np.concatenate([[np.log(closes[0] / 100.0)], np.diff(np.log(closes))])
    assert rep.sessions_complete == 1
    assert daily["rv"].iloc[0] == pytest.approx((r ** 2).sum(), rel=1e-12)
    assert daily["oc_ret"].iloc[0] == pytest.approx(np.log(closes[-1] / 100.0), rel=1e-12)
    bpv = np.pi / 2 * 75 / 74 * np.sum(np.abs(r[1:]) * np.abs(r[:-1]))
    assert daily["bpv"].iloc[0] == pytest.approx(bpv, rel=1e-12)


def test_alternative_formats_and_end_labels(tmp_path):
    rows = []
    _write_session(rows, "2023-03-01", np.linspace(100, 101, 75), label="end", fmt="dmy")
    df = pd.DataFrame(rows).rename(columns={"date": "Date"})
    df[["Day", "Time"]] = df["Date"].str.split(" ", expand=True)
    df = df.drop(columns=["Date"])[["Day", "Time", "open", "high", "low", "close", "volume"]].rename(columns={"Day": "date", "Time": "time"})
    p = tmp_path / "BBB.csv"
    df.to_csv(p, index=False)
    cfg = EngineConfig().data
    cfg.dayfirst = True
    daily, R, dates, rep = load_stock(str(p), cfg)
    assert rep.bar_label == "end"
    assert rep.sessions_complete == 1
    assert str(dates[0].date()) == "2023-03-01"


def test_incomplete_session_is_excluded_not_filled(tmp_path):
    rows = []
    _write_session(rows, "2023-03-01", np.linspace(100, 101, 75))
    _write_session(rows, "2023-03-02", np.linspace(101, 102, 40))      # short session
    _write_session(rows, "2023-03-03", np.linspace(102, 103, 75))
    p = tmp_path / "CCC.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    daily, R, dates, rep = load_stock(str(p), EngineConfig().data)
    assert rep.sessions_incomplete == 1 and rep.sessions_complete == 2
    assert not bool(daily.loc["2023-03-02", "usable"])
    assert np.isnan(daily.loc["2023-03-02", "rv"])


def test_holdout_rows_never_decoded(tmp_path):
    rows = []
    _write_session(rows, "2024-12-31", np.linspace(100, 101, 75))
    _write_session(rows, "2025-01-02", np.linspace(101, 102, 75))
    df = pd.DataFrame(rows).astype({"close": object})
    df.loc[df["date"].str.startswith("2025"), "close"] = "NOT_A_NUMBER"
    p = tmp_path / "DDD.csv"
    df.to_csv(p, index=False)
    bars, rep = read_bars(str(p), EngineConfig().data)
    assert rep.rows_holdout_dropped == 75
    assert rep.rows_bad_price == 0                     # poisoned rows were dropped before parsing prices
    assert bars["ts"].max() < pd.Timestamp("2025-01-01")


def test_holdout_seal_on_synthetic(synth):
    assert holdout_seal_test(os.path.join(synth, "SYN000.csv"))["passed"]


# ------------------------------------------------------------------ models
def test_no_lookahead_future_shock(synth):
    for s in ("SYN001", "SYN004"):
        res = future_shock_test(os.path.join(synth, f"{s}.csv"), cut="2023-03-15")
        assert res["passed"], res


def test_forecast_alignment_uses_only_past():
    rv = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0])
    f = forecast_ewma(rv, 0.5, 1)
    assert np.isnan(f[0])                   # nothing known before session 0
    assert f[1] == 1.0                      # forecast for session 1 = information through session 0
    assert np.isnan(f[4])                   # session 3 missing -> no forecast for 4 (stale)
    assert f[5] == pytest.approx(0.5 * (0.5 * 1 + 0.5 * 2) * 0.5 + 0.5 * 3 * 0.5 + 0.5 * 5)


def test_loghar_recovers_persistence():
    rng = np.random.default_rng(1)
    n = 3000
    lv = np.zeros(n)
    for t in range(22, n):
        lv[t] = -0.5 + 0.4 * lv[t - 1] + 0.3 * lv[t - 5:t].mean() + 0.2 * lv[t - 22:t].mean() + 0.3 * rng.standard_normal()
    rv = np.exp(lv - 9)
    diag = ModelDiagnostics()
    cfg = ModelConfig(har_month_max_missing=0)
    F = forecast_loghar(rv, cfg, diag)
    b = diag.last_params["LOGHAR"]
    assert sum(b[1:4]) == pytest.approx(0.9, abs=0.08)
    ok = np.isfinite(F)
    assert np.mean(rv[ok]) / np.mean(F[ok]) == pytest.approx(1.0, abs=0.05)   # smearing removes the log bias


def test_garch_mle_recovers_parameters():
    rng = np.random.default_rng(2)
    om, a, b = 1e-6, 0.08, 0.9
    n = 6000
    r = np.zeros(n)
    s2 = om / (1 - a - b)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = om + a * r[t] ** 2 + b * s2
    _, ah, bh = fit_garch(r)
    assert ah == pytest.approx(a, abs=0.03)
    assert bh == pytest.approx(b, abs=0.04)


def test_qlike_is_zero_at_perfect_forecast_and_penalises_under_forecasting():
    rv = np.array([1.0, 1.0])
    assert qlike(rv, np.array([1.0, 1.0])) == pytest.approx([0, 0])
    lo, hi = qlike(np.array([1.0]), np.array([0.5]))[0], qlike(np.array([1.0]), np.array([2.0]))[0]
    assert lo > hi > 0                       # under-forecasting risk costs more


# ------------------------------------------------------------------ filter
def test_percentile_uses_strictly_past_values():
    x = np.arange(10, dtype=float)
    p = past_percentile(x, 5, 3)
    assert np.isnan(p[2]) and p[3] == 100.0
    x2 = x.copy()
    x2[9] = -1
    assert past_percentile(x2, 5, 3)[9] == 0.0


def test_filter_statuses():
    n = 400
    rng = np.random.default_rng(4)
    rv = np.exp(rng.normal(-9, 0.3, n))
    fr = pd.DataFrame({"rv": rv, "jump": 0.0}, index=pd.bdate_range("2020-01-01", periods=n))
    base = np.exp(rng.normal(-9, 0.05, n))
    for m in ("EWMA", "ROLL22", "HAR"):
        fr[f"F_{m}"] = base
    fr["F_LOGHAR"] = base
    fr.iloc[-1, fr.columns.get_loc("F_LOGHAR")] = base.max() * 3        # spike -> extreme percentile
    fr.iloc[-2, fr.columns.get_loc("F_LOGHAR")] = np.nan                # fallback to HAR
    fr.iloc[-2, fr.columns.get_loc("F_HAR")] = np.nan
    fr.iloc[-2, fr.columns.get_loc("F_EWMA")] = np.nan                  # nothing -> UNAVAILABLE
    out = apply_filter(fr, ModelConfig(), EngineConfig().filter)
    assert out["status"].iloc[-1] == "REVIEW"
    assert out["status"].iloc[-2] == "UNAVAILABLE"
    assert out["status"].iloc[0] == "UNAVAILABLE"                       # no history yet
    assert (out["status"].iloc[200:-3] == "NORMAL").mean() > 0.6


# ------------------------------------------------------------------ portfolio
def test_holdings_duplicates_and_shorts(tmp_path):
    def w(text):
        p = tmp_path / "h.csv"
        p.write_text(text)
        return read_holdings(str(p), "")[0].set_index("symbol")["weight"].to_dict()
    assert w("symbol,quantity,price\nA,10,100\nA,10,100\nB,10,100\n") == pytest.approx({"A": 2 / 3, "B": 1 / 3})
    assert w("symbol,quantity,price\nA,-10,100\nB,-5,100\n") == pytest.approx({"A": -2 / 3, "B": -1 / 3})
    assert w("symbol,weight\nA,1000\nB,-999\n") == pytest.approx({"A": 0.5, "B": -0.5}, abs=1e-3)


def test_mixed_timestamp_styles_are_all_read():
    s = pd.Series(["2024-01-01 09:15:00", "2024-01-02 09:15:00+05:30"])
    assert _parse_timestamps(s, False).tolist() == [pd.Timestamp("2024-01-01 09:15"), pd.Timestamp("2024-01-02 09:15")]


def test_shrink_psd_is_valid_correlation():
    C = np.array([[1, 0.99, -0.99], [0.99, 1, 0.99], [-0.99, 0.99, 1.0]])   # not PSD
    S = _shrink_psd(C, 0.0)
    assert np.allclose(np.diag(S), 1)
    assert np.linalg.eigvalsh(S).min() > -1e-10


def test_single_holding_portfolio_matches_stock(run_dir, synth, tmp_path):
    h = tmp_path / "one.csv"
    pd.DataFrame({"symbol": ["SYN002"], "weight": [1.0]}).to_csv(h, index=False)
    res = analyze(run_dir, str(h), synth)
    ts = res["timeseries"]
    st = pd.read_csv(os.path.join(run_dir, "forecasts", "SYN002.csv.gz"), index_col="date", parse_dates=["date"])
    ok = ts["bu_var"].notna()
    assert np.allclose(ts.loc[ok, "bu_var"], st.loc[ok, "F_primary"])
    assert np.allclose(ts.loc[ok, "port_rv"].dropna(), st.loc[ts.loc[ok, "port_rv"].dropna().index, "rv"])
    assert res["holdings"]["risk_contribution"].iloc[0] == pytest.approx(1.0)


# ------------------------------------------------------------------ end to end
def test_end_to_end_outputs(run_dir, synth, tmp_path):
    with open(os.path.join(run_dir, "run_manifest.json")) as fh:
        man = json.load(fh)
    assert man["holdout_sealed"] and man["calendar"]["last"] < "2025-01-01"
    inv = pd.read_csv(os.path.join(run_dir, "inventory.csv"))
    assert len(inv) == 5 and (inv["status"] == "ok").all()
    cs = pd.read_csv(os.path.join(run_dir, "common_summary.csv"))
    assert set(cs["model"]) == set(EngineConfig().model.models)
    latest = pd.read_csv(os.path.join(run_dir, "latest_status.csv"))
    assert MARKET in set(latest["symbol"])
    assert set(latest["status"]) <= {"NORMAL", "CAUTION", "REVIEW", "UNAVAILABLE"}
    for f in os.listdir(os.path.join(run_dir, "forecasts")):
        fr = pd.read_csv(os.path.join(run_dir, "forecasts", f), index_col="date", parse_dates=["date"])
        assert fr.index.max() < pd.Timestamp("2025-01-03")      # at most the one forecast-only "next session" row
        assert np.isnan(fr["rv"].iloc[-1])                      # next session has no realized value yet

    h = tmp_path / "h.csv"
    pd.DataFrame({"symbol": ["SYN000", "SYN001", "SYN003"], "quantity": [10, 20, 5]}).to_csv(h, index=False)
    res = analyze(run_dir, str(h), synth)
    rc = res["holdings"]["risk_contribution"]
    assert rc.sum() == pytest.approx(1.0)
    from volengine.dashboard import build
    from volengine.cli import write_feed
    html = build(run_dir, res["out_dir"])
    text = open(html, encoding="utf-8").read()
    assert "SYNTHETIC DATA" in text and "NaN" not in text.split("const D=")[1].split(";\n")[0]
    feed = json.load(open(write_feed(run_dir, res["out_dir"])))
    assert feed["advisory_only"] and feed["portfolio"]["n_holdings"] == 3


def test_fast_timestamp_path_equals_the_general_one():
    s = pd.Series(["2024-01-31 09:15:00+05:30", "2024-02-29 15:25:00+05:30"])
    slow = _parse_timestamps(pd.concat([s, pd.Series(["2024-03-01 09:15:00+0530"])], ignore_index=True), False)[:2]
    fast = _parse_timestamps(s, False)
    assert (fast == slow).all() and fast.dt.tz is None
    bad = _parse_timestamps(pd.Series([s[0], "2024-02-30 09:15:00+05:30"]), False)       # not a real date
    assert bad.notna().tolist() == [True, False]
