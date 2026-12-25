import os
import shutil

import numpy as np
import pandas as pd

from volengine.backtest import run
from volengine.config import EngineConfig
from volengine.synthetic import generate_universe


def _split_files(src, early, cut):
    """Write each file's rows before `cut` to `early` and return the remaining rows per file."""
    os.makedirs(early, exist_ok=True)
    rest = {}
    for f in os.listdir(src):
        if not f.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(src, f), dtype=str)
        m = df["date"].str[:10] < cut
        df[m].to_csv(os.path.join(early, f), index=False)
        rest[f] = df[~m]
    return rest


def test_incremental_equals_full(tmp_path):
    full_src = tmp_path / "src"
    generate_universe(str(full_src), n_stocks=4, start="2021-01-01", end="2024-12-31", seed=11)
    cfg = EngineConfig()
    cfg.data.market_instrument = "SYN000"
    live = tmp_path / "live"
    rest = _split_files(str(full_src), str(live), "2024-09-01")
    out_inc = tmp_path / "run_inc"
    r1 = run(str(live), str(out_inc), cfg, workers=1)
    # append the remaining sessions, as the daily fetch does, then rerun: only new bytes are parsed
    for f, df in rest.items():
        df.to_csv(live / f, mode="a", header=False, index=False)
    r2 = run(str(live), str(out_inc), cfg, workers=1)
    out_full = tmp_path / "run_full"
    shutil.copytree(live, tmp_path / "live_copy")
    r3 = run(str(tmp_path / "live_copy"), str(out_full), cfg, workers=1)
    for s in ["SYN000", "SYN001", "SYN002", "SYN003"]:
        a = pd.read_csv(out_inc / "cache_daily" / f"{s}.csv.gz", index_col=0)
        b = pd.read_csv(out_full / "cache_daily" / f"{s}.csv.gz", index_col=0)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)
        fa = pd.read_csv(out_inc / "forecasts" / f"{s}.csv.gz", index_col=0)
        fb = pd.read_csv(out_full / "forecasts" / f"{s}.csv.gz", index_col=0)
        pd.testing.assert_frame_equal(fa, fb, check_exact=False, rtol=1e-12)
    ia = pd.read_csv(out_inc / "inventory.csv").set_index("symbol")
    ib = pd.read_csv(out_full / "inventory.csv").set_index("symbol")
    for c in ["sessions_complete", "sessions_incomplete", "rows_read", "overnight_flags"]:
        assert (ia[c] == ib[c]).all(), c
