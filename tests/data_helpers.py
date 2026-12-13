"""Synthetic gold-like bars for offline data tests. Not real prices.

Market hours follow gold: Sunday 18:00 to Friday 17:00 New York time, with a daily
break 17:00-18:00 New York. A broker clock is New York + 7 h (the common
"GMT+2 winter / GMT+3 summer" server time).
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ai_trader.data.bars import empty_offsets

NY = ZoneInfo("America/New_York")


def market_hours_utc(start: str, end: str) -> pd.DatetimeIndex:
    """UTC hourly bar open times when gold trades, between two dates."""
    utc = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    ny = utc.tz_convert(NY)
    wd, hr = ny.day_of_week, ny.hour
    open_ = (
        ((wd <= 3) & (hr != 17))  # Mon-Thu, except the daily break
        | ((wd == 4) & (hr < 17))  # Friday until the close
        | ((wd == 6) & (hr >= 18))  # Sunday open
    )
    return utc[open_]


def random_walk(n: int, seed: int = 1, start: float = 2000.0, vol: float = 0.002) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0, vol, n)))


def bars_from_close(close: np.ndarray, time_raw: pd.Series, seed: int = 2,
                    spread: int = 25) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prev = np.concatenate([[close[0]], close[:-1]])
    wiggle = np.abs(rng.normal(0, 0.5, len(close)))
    high = np.maximum(prev, close) + wiggle
    low = np.minimum(prev, close) - wiggle
    n = len(close)
    return pd.DataFrame({
        "time_raw": pd.Series(time_raw.to_numpy(), dtype="datetime64[ns]"),
        "utc_offset_h": empty_offsets(n),
        "time_utc": pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]"),
        "open": prev.astype(float),
        "high": high.astype(float),
        "low": low.astype(float),
        "close": close.astype(float),
        "spread_points": pd.array(np.full(n, spread), dtype="Int64"),
        "tick_volume": pd.array(np.full(n, 100), dtype="Int64"),
    })


def broker_offset_h(utc: pd.DatetimeIndex) -> np.ndarray:
    """New York + 7 h, expressed as hours ahead of UTC (2 in winter, 3 in US summer)."""
    ny = utc.tz_convert(NY)
    dst = np.array([bool(t.dst()) for t in ny])
    return 2 + dst.astype(int)


def make_pair(start: str = "2024-01-07", end: str = "2024-06-01", seed: int = 1,
              noise: float = 0.0002) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(broker bars with raw times, reference bars with UTC times) from one price path."""
    utc = market_hours_utc(start, end)
    path = random_walk(len(utc), seed)
    rng = np.random.default_rng(seed + 100)
    broker_close = path * np.exp(rng.normal(0, noise, len(path)))
    raw = pd.Series(utc.tz_localize(None) + pd.to_timedelta(broker_offset_h(utc), unit="h"))
    broker = bars_from_close(broker_close, raw)
    ref = bars_from_close(path, pd.Series(utc.tz_localize(None)))
    ref["utc_offset_h"] = ref["utc_offset_h"].fillna(0).astype("Int16")
    ref["time_utc"] = pd.Series(utc, index=ref.index)
    ref["spread_points"] = pd.array([pd.NA] * len(ref), dtype="Int64")
    for col in ("open", "high", "low", "close"):
        ref[f"ask_{col}"] = ref[col] + 0.30
    return broker, ref
