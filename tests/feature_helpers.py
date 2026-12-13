"""Synthetic H1 gold-like bars with proven UTC times, for input and evaluation tests.

Not real prices. Times follow gold market hours (see ``tests/data_helpers.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.data_helpers import broker_offset_h, market_hours_utc


def synthetic_bars(start: str = "2022-01-02", end: str = "2022-07-01", seed: int = 7,
                   vol: float = 0.002, drift: float = 0.0) -> pd.DataFrame:
    utc = market_hours_utc(start, end)
    n = len(utc)
    rng = np.random.default_rng(seed)
    close = 1800.0 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0, vol / 5, n))
    wig = np.abs(rng.normal(0, vol * 0.6, (2, n))) * close
    high = np.maximum(open_, close) + wig[0]
    low = np.minimum(open_, close) - wig[1]
    off = broker_offset_h(utc)
    return pd.DataFrame({
        "time_raw": pd.Series(utc.tz_localize(None) + pd.to_timedelta(off, unit="h"),
                              dtype="datetime64[ns]"),
        "utc_offset_h": pd.Series(off, dtype="Int16"),
        "time_utc": pd.Series(utc, dtype="datetime64[ns, UTC]"),
        "open": open_.round(2), "high": high.round(2), "low": low.round(2),
        "close": close.round(2),
        "spread_points": pd.array(rng.integers(20, 40, n), dtype="Int64"),
        "tick_volume": pd.array(np.full(n, 100), dtype="Int64"),
    })


def perturb_after(bars: pd.DataFrame, t: int, seed: int = 99) -> pd.DataFrame:
    """Same bars up to row t; rows after t replaced with a different random path."""
    out = bars.copy()
    rng = np.random.default_rng(seed)
    m = len(out) - t - 1
    if m <= 0:
        return out
    base = float(out.loc[t, "close"])
    c = base * np.exp(np.cumsum(rng.normal(0, 0.004, m)))
    o = np.concatenate([[base], c[:-1]])
    h = np.maximum(o, c) + rng.uniform(0.1, 3.0, m)
    lo = np.minimum(o, c) - rng.uniform(0.1, 3.0, m)
    out.loc[t + 1:, "open"] = o.round(2)
    out.loc[t + 1:, "high"] = h.round(2)
    out.loc[t + 1:, "low"] = lo.round(2)
    out.loc[t + 1:, "close"] = c.round(2)
    out.loc[t + 1:, "spread_points"] = pd.array(rng.integers(10, 90, m), dtype="Int64")
    return out
