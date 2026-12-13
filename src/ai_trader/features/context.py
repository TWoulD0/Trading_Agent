"""H4 and D1 context built from H1 bars, completed higher bars only (plan §9.2).

Bins follow the gold trading day, from proven UTC times (never from broker time):
the clock "New York time + 7 h" starts a new day at the 17:00 New York daily break.
On that clock D1 bins are calendar days and H4 bins start at 00, 04, 08, ... So a D1
bar is one trading day (Sunday evening belongs to Monday), whatever the broker's
offset does around daylight-saving changes.

A higher bar is used at H1 row ``t`` only when it is **complete**: the trading clock at
the close of bar ``t`` is already in a later bin. So every H1 bar inside it is at or
before ``t``. A higher bar that is still forming is never used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.features.indicators import ema, log_return, safe_div, simple_atr

NEW_YORK = "America/New_York"
H1 = pd.Timedelta(hours=1)
TRADING_CLOCK_SHIFT = pd.Timedelta(hours=7)  # NY 17:00 -> 00:00 on the trading clock
BIN_FREQ = {"H4": "4h", "D1": "D"}
CONTEXT_ATR = 14
# EMA spans for the trend sign: H4 20/50 (about 2 and 5 weeks), D1 10/20 days.
TREND_SPANS = {"H4": (20, 50), "D1": (10, 20)}


def trading_clock(times_utc: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive "New York + 7 h" clock. Non-decreasing in UTC (DST repeats stay in a bin)."""
    ny = pd.DatetimeIndex(times_utc).tz_convert(NEW_YORK).tz_localize(None)
    return ny + TRADING_CLOCK_SHIFT


def bin_keys(times_utc: pd.DatetimeIndex, timeframe: str) -> pd.DatetimeIndex:
    return trading_clock(times_utc).floor(BIN_FREQ[timeframe])


def higher_bars(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate H1 bid bars into ``timeframe`` bins. Columns: key, open, high, low,
    close, first_row, last_row (H1 row positions of the bin's bars)."""
    utc = pd.DatetimeIndex(bars["time_utc"])
    keys = bin_keys(utc, timeframe)
    frame = pd.DataFrame({
        "key": keys, "open": bars["open"].to_numpy(float), "high": bars["high"].to_numpy(float),
        "low": bars["low"].to_numpy(float), "close": bars["close"].to_numpy(float),
        "row": np.arange(len(bars)),
    })
    g = frame.groupby("key", sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "first_row": g["row"].min(), "last_row": g["row"].max(),
    })
    out.index.name = "key"
    return out.reset_index()


def last_complete_bin(bars: pd.DataFrame, higher: pd.DataFrame, timeframe: str,
                      bar_length: pd.Timedelta = H1) -> np.ndarray:
    """For each H1 row, the position in ``higher`` of the last complete bin (-1: none)."""
    close_utc = pd.DatetimeIndex(bars["time_utc"]) + bar_length
    close_key = bin_keys(close_utc, timeframe)
    keys = pd.DatetimeIndex(higher["key"]).to_numpy()
    return np.searchsorted(keys, close_key.to_numpy(), side="left") - 1


def align(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Pick ``values[idx]`` per H1 row, NaN where ``idx`` is -1."""
    values = np.asarray(values, dtype=float)
    out = np.full(len(idx), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def context_inputs(bars: pd.DataFrame) -> pd.DataFrame:
    """H4 and D1 trend, returns, ATR, and the distance to the previous day's high/low."""
    h1_atr = simple_atr(bars["high"].to_numpy(float), bars["low"].to_numpy(float),
                        bars["close"].to_numpy(float), CONTEXT_ATR)
    close = bars["close"].to_numpy(float)
    cols: dict[str, np.ndarray] = {}
    for tf in ("H4", "D1"):
        hb = higher_bars(bars, tf)
        idx = last_complete_bin(bars, hb, tf)
        hc = hb["close"].to_numpy(float)
        ha = simple_atr(hb["high"].to_numpy(float), hb["low"].to_numpy(float), hc,
                        CONTEXT_ATR)
        p = tf.lower()
        fast, slow = TREND_SPANS[tf]
        trend = np.sign(ema(hc, fast) - ema(hc, slow))
        cols[f"{p}_trend"] = align(trend, idx)
        cols[f"{p}_ret_1"] = align(log_return(hc, 1), idx)
        cols[f"{p}_ret_5"] = align(log_return(hc, 5), idx)
        cols[f"{p}_atr_pct"] = align(100.0 * safe_div(ha, hc), idx)
        if tf == "D1":
            cols["d1_prev_high_dist"] = safe_div(close - align(hb["high"].to_numpy(), idx),
                                                 h1_atr)
            cols["d1_prev_low_dist"] = safe_div(close - align(hb["low"].to_numpy(), idx),
                                                h1_atr)
    return pd.DataFrame(cols, index=bars.index)
