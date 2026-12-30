"""Central configuration for the volatility forecasting engine.

Every number that changes results lives here so that a run can be reproduced
from its manifest. Thresholds in ``FilterConfig`` are EXPLORATORY: they have
not been validated as live trading controls.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional

BARS_PER_SESSION = 75          # NSE cash session 09:15-15:30 in 5-minute bars
SESSION_OPEN = "09:15"
SESSION_CLOSE = "15:30"
TRADING_DAYS_PER_YEAR = 252

INDICES = ("NIFTY", "BANKNIFTY")       # calculated, not traded: no volume of their own, and not something to buy as a hedge
# A fund that tracks an index moves with it over a day, but its first trade of the morning can be far off the
# index, and squaring that one bar swamps its realized variance. Its risk is therefore measured on the index.
TRACKS = {"NIFTYBEES": "NIFTY"}


def risk_source(symbol: str, available) -> str:
    """The series whose volatility describes ``symbol``: its index if that is in the data, else itself."""
    return TRACKS[symbol] if TRACKS.get(symbol) in available else symbol


def default_market(available) -> str:
    """The index if it is in the data, else the fund that tracks it."""
    return "NIFTY" if "NIFTY" in available else "NIFTYBEES"


@dataclass
class DataConfig:
    holdout_start: Optional[str] = "2025-01-01"   # rows on/after this are dropped before prices are decoded
    bar_label: str = "auto"                       # "start" (09:15..15:25), "end" (09:20..15:30) or "auto"
    min_bars: int = BARS_PER_SESSION              # sessions with fewer bars are excluded (kept as missing)
    dayfirst: bool = False                        # for dd-mm-yyyy timestamps
    suspect_abs_return: float = 0.20              # |5-min log return| above this flags the session
    suspect_overnight_return: float = 0.25        # |overnight log return| above this flags possible corporate action
    exclude_suspect_sessions: bool = True         # a >20% move inside 5 minutes is a data error on NSE cash equities
    market_symbols: Optional[tuple] = None        # build the market proxy from these symbols only (None = every file)
    market_instrument: Optional[str] = None       # use a real instrument (e.g. NIFTYBEES) as the market instead of a proxy;
                                                  # also enables incremental loading of appended rows


@dataclass
class ModelConfig:
    models: tuple = ("RW", "ROLL22", "EWMA", "HAR", "LOGHAR", "GARCH", "PANEL")
    benchmark: str = "EWMA"
    primary: str = "PANEL"
    fallback_chain: tuple = ("PANEL", "LOGHAR", "HAR", "EWMA")
    ewma_lambda: float = 0.94
    ewma_burn_in: int = 22
    har_min_train: int = 250          # minimum completed (feature, target) pairs before first fit
    har_max_train: Optional[int] = None   # None = expanding window
    har_refit_every: int = 22         # refit cadence in calendar sessions
    har_week_max_missing: int = 0     # tolerated missing sessions inside the 5-session window
    har_month_max_missing: int = 2    # tolerated missing sessions inside the 22-session window
    garch_min_train: int = 250
    garch_max_train: int = 1000
    garch_refit_every: int = 63
    # PANEL (panel.py): one regression on all stocks. Set on 2018-2021 forecasts only.
    panel_min_sessions: int = 250     # calendar sessions before the first pooled fit
    panel_refit_every: int = 22
    panel_min_obs: int = 500          # stock-sessions needed for a pooled fit
    panel_level_min: int = 60         # sessions needed for a stock's own long-run level
    panel_smear_prior: float = 100.0  # weight, in sessions, of the pooled smearing factor


@dataclass
class EvalConfig:
    eval_start: str = "2022-01-01"
    eval_end: str = "2024-12-31"
    tie_tolerance: float = 1e-12
    dm_lag: Optional[int] = None      # Newey-West lag; None = floor(4*(n/100)^(2/9))


@dataclass
class FilterConfig:
    level_lookback: int = 504         # sessions of past forecasts used for the percentile
    level_min_history: int = 126
    elevated_pct: float = 80.0
    extreme_pct: float = 95.0
    health_window: int = 63
    health_rel_margin: float = 0.01  # primary flagged if its recent QLIKE exceeds the benchmark's by more than this
    calib_low: float = 0.67
    calib_high: float = 1.50
    dispersion_models: tuple = ("EWMA", "ROLL22", "HAR", "LOGHAR")
    dispersion_high: float = 0.693   # log(max/min) across models; 0.693 = a factor of 2
    jump_share_high: float = 0.5
    jump_level_pct: float = 90.0
    range_window: int = 252          # past forecast errors behind the low-high range around each forecast
    range_min_obs: int = 60
    range_coverage: float = 0.80     # share of sessions the range is meant to contain


@dataclass
class PortfolioConfig:
    corr_window: int = 126
    corr_min_obs: int = 63
    corr_shrinkage: float = 0.2       # shrink sample correlation toward its average off-diagonal value
    beta_window: int = 126
    relative_high: float = 1.5        # portfolio vol / market vol above this -> CAUTION
    concentration_high: float = 0.4   # one holding's share of portfolio variance above this -> CAUTION
    review_rc_bump: float = 0.25      # holdings in REVIEW carrying this much risk lift the portfolio to CAUTION
    systematic_high: float = 0.85     # informational note when market share of risk exceeds this


@dataclass
class EngineConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @classmethod
    def from_dict(cls, d: dict) -> "EngineConfig":
        def build(kls, sub):
            kw = {}
            for f in dataclasses.fields(kls):
                if f.name in sub:
                    v = sub[f.name]
                    kw[f.name] = tuple(v) if isinstance(v, list) else v
            return kls(**kw)
        return cls(
            data=build(DataConfig, d.get("data", {})),
            model=build(ModelConfig, d.get("model", {})),
            eval=build(EvalConfig, d.get("eval", {})),
            filter=build(FilterConfig, d.get("filter", {})),
            portfolio=build(PortfolioConfig, d.get("portfolio", {})),
        )

    @classmethod
    def load(cls, path: str) -> "EngineConfig":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))
