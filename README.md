# volengine — volatility forecasting engine (prototype 0.5.0)

`volengine` forecasts **tomorrow's intraday volatility** for every stock in a folder of 5-minute bar files. It checks how good those forecasts have been. It turns each forecast into an advisory status, **NORMAL / CAUTION / REVIEW / UNAVAILABLE**, for a risk-management filter on the WSC terminal. It also compares **market risk with your portfolio's risk**.

It runs locally on stored files, so it is not a live system. Every status is a prompt for a human to look, not a trading signal.

---

## 1. Install (Windows, macOS or Linux)

You need Python 3.9 or newer. The only dependencies are numpy, pandas and scipy.

```bash
cd volengine
python -m venv .venv
# Windows:   .venv\Scripts\activate
# mac/Linux: source .venv/bin/activate
pip install -e .            # installs the `volengine` command
pip install pytest          # optional, to run the test suite
pytest -q                   # about 70 tests, 1-2 min
```

You can skip installing. Run `python -m volengine ...` from inside `src/`, or set `PYTHONPATH=src`.

## 2. Your data

The engine expects one file per stock, with the symbol as the file name (e.g. `INFY.csv`). Files can sit in sub-folders. The column names are detected automatically, ignoring case:

| Needed | Accepted names |
|---|---|
| timestamp | `date` / `datetime` / `timestamp`, or separate `date` + `time` columns. ISO strings with or without `+05:30`, `dd-mm-yyyy` (set `"dayfirst": true`), and epoch seconds/ms are all accepted |
| prices | `open`, `close` (required); `high`, `low` (optional) |
| volume | `volume` / `vol` / `qty` (optional, used only for data-quality counts) |

The NSE session is 09:15–15:30, which is **75 five-minute bars**. The engine works out whether a bar is stamped with its start time (09:15 … 15:25) or its end time (09:20 … 15:30).

## 3. Test it on your real data — step by step

```bash
# 0. sanity-check the engine on synthetic data first (about 1 minute)
volengine synth --out synth_data
volengine run --data synth_data --out runs/synth --holdings examples/holdings_example.csv

# 1. leakage audit on two real stocks (must print PASS twice)
volengine audit --data "C:\STUDY\quant\nifty_500_5min\nifty_500_5min" --symbols INFY,SBIN --out audit_report.json

# 2. smoke test: 10 real files
volengine run --data "C:\STUDY\quant\nifty_500_5min\nifty_500_5min" --out runs/smoke10 --limit 10

# 3. full universe (roughly 15–30 min for 497 files on 4 cores; re-runs reuse a cache)
volengine run --data "C:\STUDY\quant\nifty_500_5min\nifty_500_5min" --out runs/full_v1 --workers 4

# 4. your portfolio vs the market (write my_holdings.csv first, see §6)
volengine portfolio --run runs/full_v1 --holdings my_holdings.csv
```

Open `runs/full_v1/dashboard.html` in any browser. It works offline and needs no server.

## 4. What it computes

**Target.** The engine forecasts the *realized variance* (RV) of the next session: the sum of the 75 squared 5-minute log returns, where the first return runs from the first bar's open to its close. This is **open-to-close (intraday) variance**. The overnight gap is *not* included, so this is not total daily risk.

The engine also computes:
- *bipower variation*, the part of RV that is robust to jumps;
- *jump* = max(RV − BPV, 0);
- the open-to-close return;
- the overnight return, which is used only to flag possible unadjusted corporate actions.

**Seven models.** Each forecast for session *t* uses only sessions up to *t − 1*.

| Model | Idea |
|---|---|
| RW | tomorrow = today |
| ROLL22 | mean of the last 22 sessions |
| EWMA (benchmark) | exponentially weighted RV, λ = 0.94 |
| HAR | Corsi (2009) regression on daily / weekly / monthly RV; refit every 22 sessions on an expanding window |
| **PANEL (primary for stocks)** | one log-variance regression trained on **all stocks together** (section 14) |
| LOGHAR (first fallback; primary for the market and portfolio series) | HAR in logs, converted back with Duan's (1983) smearing factor |
| GARCH(1,1) | QMLE on daily open-to-close returns, refit every 63 sessions on the last 1000 |

**Rules that keep it honest:**
- **Holdout.** Rows on or after the holdout date (`2025-01-01`) are dropped right after the timestamps are parsed, before any price is read.
- **Missing data.** Missing sessions stay missing: nothing is forward-filled or interpolated. A model gives no forecast if the previous session is missing.
- **Partial sessions.** Sessions with fewer than 75 bars (e.g. Muhurat trading) are excluded and counted.
- **Leakage check.** `volengine audit` multiplies all data after a cut-off by 1000. It then checks that every earlier forecast and status is bit-for-bit unchanged.

**Evaluation (2022–2024).**
- QLIKE (lower is better), variance MSE and calibration (realized ÷ forecast) per stock and model.
- Two samples, kept apart:
  - *common dates*: every model is scored on identical sessions, which gives a fair ranking;
  - *pairwise vs EWMA*: each challenger is compared on the dates it shares with EWMA.
- Distribution across stocks (median, quartiles, share beating EWMA, ties) and the result for each year.
- A **panel Diebold–Mariano test**. The loss difference is averaged across stocks for each date, then tested with a Newey–West variance. This allows for stocks sharing the same market shocks, so 497 stocks are not treated as 497 independent experiments.

## 5. The risk filter

For each instrument and next session, the filter looks at four things:

1. **Level.** The percentile of the forecast within that name's own last 504 forecasts.
2. **Model health.** Has the main model's QLIKE been worse than EWMA's over the last 63 sessions? Is realized ÷ forecast outside [0.67, 1.5]?
3. **Disagreement.** Is the largest forecast more than 2× the smallest across EWMA, ROLL22, HAR and LOGHAR?
4. **Shock.** Was the previous session more than half jump, and in its top 10%?

These combine into one status:

| Status | Rule |
|---|---|
| REVIEW | forecast in the top 5%, or elevated (≥ 80th percentile) together with any doubt or a shock |
| CAUTION | elevated, or a model-health/disagreement doubt, a shock, or a fallback model was used |
| NORMAL | none of the above |
| UNAVAILABLE | no forecast (previous session missing, too little history) |

Every status comes with plain-English reasons. All thresholds are in the config and are **exploratory**: they were set by judgment, not validated.

## 6. Market vs your portfolio

Create a holdings file in one of these formats:

```
symbol,weight          or        symbol,quantity[,price]
INFY,0.30                        INFY,100
SBIN,0.25                        SBIN,250
```

If you give quantities without prices, the engine uses the last close in the data. Weights are normalised so that gross exposure is 1 (for a long-only portfolio: they sum to 1). Shorts keep their negative sign.

- **Market.** An equal-weighted average of all files' 5-minute returns, with the per-series models (all except PANEL) run on it. It is built from today's constituents, so it carries survivorship bias and is not the official index.
- **Bottom-up portfolio.**
  - Each holding's forecast vol is combined with a shrunk, positive-semidefinite correlation matrix from the last 126 daily open-to-close returns. This gives the portfolio's forecast vol.
  - Beta to the market splits that risk into a **market-driven share** (β²σ²ₘ ÷ σ²ₚ, shown capped at 100%) and a stock-specific share.
  - Each holding gets a **risk contribution**: its share of portfolio variance. The contributions sum to 100%.
  - The diversification ratio is also reported.
- **Direct portfolio.** The constant-weight portfolio's own 5-minute returns give its realized variance. The per-series models and the same filter are run on that series.
- **Portfolio status.** This is the direct filter plus three portfolio checks:
  - portfolio vol more than 1.5× market vol;
  - one holding carrying more than 40% of the risk;
  - holdings in REVIEW carrying at least 25% of the risk.
- **Evaluation.** All forecasts (bottom-up and direct) are scored against the portfolio's realized variance.

## 7. Outputs (inside the run folder)

| File | Contents |
|---|---|
| `dashboard.html` | the dashboard (overview, market vs portfolio, screener, stock detail, model evaluation, data quality, method) |
| `wsc_feed.json` | compact feed for WSC to read: status, forecast vol, percentile and reasons per instrument, plus the portfolio |
| `latest_status.csv` | the same information as a table |
| `forecasts/<SYM>.csv.gz` | the full history per stock: RV, all forecasts, the likely range, filter fields, status |
| `common_summary.csv`, `pairwise_summary.csv`, `annual_summary.csv`, `panel_dm.csv` | aggregate evaluation |
| `per_stock_common.csv`, `per_stock_pairwise.csv`, `per_stock_annual.csv`, `coverage.csv` | per-stock detail |
| `inventory.csv` | every file and its status, including failures, with all data-quality counts |
| `run_manifest.json` | config, config hash, code hash, versions, calendar, model diagnostics, runtime |
| `portfolio_<name>/` | `timeseries.csv`, `latest_holdings.csv`, `risk_contributions.csv`, `evaluation.csv`, `summary.json` |
| `cache_daily/` | per-file session measures. Reused only when the file fingerprint, data settings and code are unchanged |

## 8. Changing settings

```bash
volengine config --write my_config.json     # edit it, then:
volengine run --data ... --out runs/full_v2 --config my_config.json
```

Use a **new output folder** for every changed setting. The manifest records the config hash, so each run can be traced. Do not tune thresholds on the 2022–2024 results and then report those same results as validation.

For live use, the engine needs data after the holdout. `--unseal-holdout` allows this and records that the holdout was unsealed in the manifest. Do this only after the research results are frozen.

## 9. Known limitations

- The target is intraday open-to-close variance only; overnight risk is not covered.
- Vendor provenance, corporate-action adjustment and historical index membership are unverified.
- The calendar is the union of observed dates, so a day missing from every file cannot be detected.
- Better forecast scores do not show any trading benefit. An earlier position-sizing test in this project was negative.
- The thresholds are exploratory.
- GARCH is fitted on one return per day. During fitting the observed returns are taken in sequence, so rare missing days are skipped over; during forecasting, the variance recursion carries forward across missing days without a shock.
- This is not production software: there is no live data feed, no broker connection and no monitoring.

## 10. Code map

```
src/volengine/
  config.py      every setting (dataclasses, JSON round-trip, hash)
  data.py        file reading, holdout seal, sessionising, RV/BPV/jumps, quality counts
  panel.py       PANEL: the pooled regression on all stocks (features, block sums, solve, predict)
  models.py      RW, ROLL22, EWMA, HAR, LOGHAR(+smearing), GARCH(1,1) walk-forward
  risk_filter.py QLIKE, past-only percentiles, health, dispersion, shock -> status + reasons
  evaluate.py    common-date / pairwise / annual / panel Diebold-Mariano
  backtest.py    orchestration, caching, calendar, market proxy, manifest
  portfolio.py   market vs portfolio: bottom-up decomposition + direct series
  audit.py       future-shock and holdout-seal tests
  dashboard.py   self-contained HTML dashboard
  synthetic.py   synthetic test data (NOT market data)
  live.py        Upstox / Kotak Neo candle fetching for live mode
  riskbook.py    portfolio risk for any book: VaR, risk shares, limits, what-if, strategy checks
  riskapi.py     JSON API over riskbook for WSC
  riskapp.py     the Risk tab prototype page
  cli.py         `volengine` command
tests/
```

## 11. Live mode (Upstox / Kotak Neo) and WSC

```bash
# Upstox: token from the developer console, kept in an environment variable only
set UPSTOX_ACCESS_TOKEN=...
volengine live-fetch --broker upstox --live-dir data\live --base-dir "C:\STUDY\quant\nifty_500_5min\nifty_500_5min" --dry-run
volengine live-fetch --broker upstox --live-dir data\live --base-dir "C:\STUDY\quant\nifty_500_5min\nifty_500_5min"

# Kotak Neo: pip install kotakneoapi; set KOTAK_CONSUMER_KEY, KOTAK_MOBILE, KOTAK_UCC, KOTAK_MPIN
volengine live-fetch --broker kotak --live-dir data\live --kotak-map kotak_symbols.csv --dry-run

# every evening after 15:35 IST
volengine live-fetch --broker upstox --live-dir data\live
volengine live-run --live-dir data\live --runs-root runs\live --market-symbols examples\nifty50_symbols_approx.txt --holdings my_holdings.csv

# WSC reads runs\live\latest\wsc_feed.json from disk, or over local HTTP:
volengine serve --dir runs\live\latest --port 8765      # http://127.0.0.1:8765/wsc_feed.json
```

- Upstox: v3 historical candles, 5-minute data from January 2022, one month per request; today's candles from the v3 intraday endpoint; symbols mapped with `NSE.json.gz`.
- Kotak Neo: `historical_data(neosymbol, interval="1min", from_date, to_date)` via the official SDK, aggregated to 5-minute bars here. Confirm the candle layout with `--dry-run` first.
- The research folder is never changed. Live mode only reads market data and places no orders.
- The broker connectors are tested against simulated responses (tests/test_live.py), not yet against a live account.

## 12. Portfolio risk layer (prototype for WSC)

Any group of positions is a "book": the club, a member, a strategy or a sector. The same engine gives each one VaR, expected shortfall, forecast volatility vs the market, beta, risk contributions, limit checks, what-if trades and a GO / REDUCE / PAUSE check for registered strategies.

```bash
# positions: symbol,quantity[,member,strategy,sector]  (series suffixes like -EQ, -RR, -IV are stripped)
volengine risk-snapshot --run runs_club\latest --positions examples\positions_example.csv --out risk\snapshot.json --html risk\risk.html
volengine risk-api --snapshot risk\snapshot.json --port 8766
#   GET  /api/risk?group=member      POST /api/risk {positions, group_by}
#   POST /api/whatif {trades}        POST /api/strategy-check {strategy}
#   POST /api/hedge {instrument?}    size of the market hedge that minimises 1-day risk (information only)
#   GET  /                           the Risk tab prototype
```

- 1-day risk = forecast intraday variance + overnight variance from each stock's own gaps, scaled by the forecast (section 14); VaR/ES use the normal approximation.
- Also reported: 99% VaR, 10-day VaR (square-root-of-time), and each position's component VaR (they add up to the book's VaR) and marginal VaR (change per Rs 1,000 added).
- Percentages of the book use **gross** exposure, so short and hedged books make sense. For a long-only book nothing changes.
- The API has no login. It refuses requests not addressed to localhost and gives other web origins no access; a browser front end must be named with `--allow-origin http://host:port`.
- Correlations: daily open-to-close returns over 126 sessions, shrunk 20% toward the average. Market = the NIFTY index if it is in the run, else NIFTYBEES.
- Read-only: nothing places, blocks or sizes an order.

## 13. Accuracy checks, stress tests and fast daily runs (v0.4)

- `risk-snapshot` now also runs a **VaR backtest**: for every past session it rebuilds the VaR the engine would have published the evening before (data up to then only), applies it to today's holdings and compares it with the next day's actual P&L. It reports the breach rate, the Kupiec test (is the rate 5%?) and the Christoffersen test (do breaches cluster?), and calibrates the VaR and expected-shortfall multipliers on the book's own history. Club book, 2022-07 to 2026-11: 58 breaches in 1,063 days (5.5%, Kupiec p = 0.50); multipliers 1.68 (VaR) and 2.29 (ES) instead of the bell-curve 1.645 and 2.063.
- Correlations stay on market-hours returns: close-to-close correlations made the VaR too cautious (3.4% breaches, p = 0.01).
- Betas are close-to-close (whole day) plus a **downside beta** measured on days the market fell more than 1%. The club book: 0.67 normally, about 1.2 on falling days.
- **Stress tests** replay the market's worst days in the data and named events on today's book, and apply -5% / -10% market shocks as a range from ordinary to downside beta.
- `--market-instrument NIFTY` uses a real instrument as the market and turns on **incremental loading**: each run parses only the rows appended since the last run (tested to give identical results to a full reload).
- `run_daily.bat` refreshes the club universe and the NIFTY 500, rebuilds the risk snapshot and the Risk tab page.

## 14. The pooled model and other changes (v0.5)

**PANEL** estimates one log-variance regression on every stock together (`panel.py`). With several hundred thousand observations instead of a few hundred per stock, it can use the range, downside share, last-hour activity and traded value of each session, the market's volatility, and the weekday and holiday gap of the session being forecast. Each stock keeps its own long-run level and bias correction. The market proxy and portfolio series still use LOGHAR.

The design was fixed on 2018-2021 forecasts and then scored once on 2022-2024 (NIFTY 500 folder, common dates, 310,143 stock-sessions):

| Model | QLIKE 2018-2021 (design) | QLIKE 2022-2024 (test) | vs LOGHAR, test |
|---|---|---|---|
| EWMA | 0.2596 | 0.2686 | +13.2% |
| HAR | 0.2368 | 0.2563 | +8.0% |
| LOGHAR (main model until v0.4) | 0.2239 | 0.2373 | - |
| **PANEL** | **0.2145** | **0.2269** | **-4.4%** (Newey-West t = -7.2) |

PANEL was better in each of the seven years and for 92% of stocks in the test period. The 2025+ holdout was not used. 2022-2024 has now been looked at for this model: later changes to it need the holdout, or new data, for a fair test. The stock list is today's, so survivorship bias applies to every row.

- **New listings** get a forecast after about 66 sessions instead of about 272.
- **Likely range.** `vol_low_pct` and `vol_high_pct` give the range that should contain tomorrow's realized volatility 80% of the time, from the instrument's own past errors. It contained 79.6% in 2022-2024.
- **Overnight risk** is scaled by (forecast / its 126-session average)^0.75. With PANEL, this lowered the VaR quantile loss on 24 random 15-stock books in 2022-2024 by 0.9% (95% VaR) and 2.5% (99% VaR). Normal-approximation breaches were 4.1% and 1.8%: slightly cautious at 95%, but still too many at 99% (1% expected), so treat the 99% VaR as a low estimate.
- **Calibration history.** The section 13 club figures (multipliers 1.68 and 2.29) were measured with v0.4. Rebuild the snapshot to refresh them.
- **Speed.** Files in the usual NSE timestamp layout load about twice as fast, with identical results. GARCH refits start from the previous fit, which halves its time and can change its forecasts slightly; GARCH is only a comparison model.
- **Risk tab.** The page shows 99% and 10-day VaR, each holding's part of the VaR, its likely volatility range (market hours) and a Hedge tab. `tests/test_riskapp.py` checks that the page's own maths equals the engine's (it needs Node.js and is skipped without it).
- **Holdings files** may carry a `price` column (last traded price). It replaces the last candle's close when valuing the book, as long as the file was saved after that close, and values holdings that have no price history yet. The page warns when its forecasts are for a past session.

### The market is the NIFTY index, not NIFTYBEES

NIFTYBEES often opens on a trade far from the index. On 19 January 2022 it closed at 196.20 the day before, opened at 221.40 and was back at 195.30 five minutes later, while NIFTY hardly moved. These are real trades (NSE's own files show the same opens), but realized variance squares them, and one bar then outweighs the rest of the day.

- The market is measured on **NIFTY**. Fetch it like a stock (`live-fetch --symbols NIFTY`) and run with `--market-instrument NIFTY`.
- A **NIFTYBEES holding** keeps its own price and returns, but its volatility, overnight risk and correlations come from NIFTY. It is also the default hedge, because an index cannot be bought.
- If NIFTY is not in the data, everything works as before, on NIFTYBEES.

## 15. Live holdings from WSC

```
volengine holdings-sync --source <address or file> --snapshot risk\snapshot.json --positions club_positions.csv --every 5
```

It reads the holdings, checks them, updates the snapshot and the Risk tab beside it, and saves the same book for the evening `risk-snapshot`. It never sends anything but the request. If a fetch fails, or any row is malformed, the last good holdings stay and the page says so. Stocks without a forecast are listed as `unmeasured`; fetch their candles with `live-fetch --symbols ...`.

The source can be:

- **A feed on the WSC server** (automatic). WSC's Investor Relations page is built on the server and has no data address, so this needs one new route there:
  - `GET /api/holdings`, https, read-only, answering `401` without the right `Authorization: Bearer <token>`. The token should be long, random and allowed to read this route only. Put the same token in `WSC_FEED_TOKEN` on the engine's computer; never commit it.
  - Response: `{"holdings": [{"symbol": "INFY-EQ", "quantity": 10, "avg_price": 1500.0, "ltp": 1520.5, "sector": "Information Technology"}]}`, one row per holding, from the same data the page uses. `member` and `strategy` are optional.
- **A saved copy of the Investor Relations page** (manual): sign in, press Ctrl+S, and give the saved `.html` file as the source.

Options and futures are not covered. WSC lists them under the allocation, outside the holdings table, so they are not in the risk numbers.
