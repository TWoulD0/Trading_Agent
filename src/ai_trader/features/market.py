"""H1 market inputs (plan §9.2, "Market (H1)"). Scale-free: no raw prices.

All values at row ``t`` use bars ``0 .. t`` only. Prices are bid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.features.indicators import (
    ema,
    log_return,
    rolling_max,
    rolling_min,
    safe_div,
    simple_atr,
)

RETURN_LAGS: tuple[int, ...] = (1, 3, 6, 12, 24, 48, 120)
EMA_SPANS: tuple[int, ...] = (20, 50, 200)
RANGE_WINDOWS: tuple[int, ...] = (24, 120)
ATR_PERIOD = 14
ATR_LONG_PERIOD = 100
EMA_SLOPE_BARS = 5
CANDLES = 3  # last 3 candles: t, t-1, t-2


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[: len(x) - k]
    return out


def market_inputs(bars: pd.DataFrame, cost_spread_points: np.ndarray, point: float
                  ) -> pd.DataFrame:
    """H1 market inputs. ``cost_spread_points`` is the per-bar cost spread (M2 rule)."""
    o, h, lo, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    a = simple_atr(h, lo, c, ATR_PERIOD)
    a_long = simple_atr(h, lo, c, ATR_LONG_PERIOD)
    cols: dict[str, np.ndarray] = {}
    for lag in RETURN_LAGS:
        cols[f"ret_{lag}"] = log_return(c, lag)
    cols["atr_pct"] = 100.0 * safe_div(a, c)
    cols["atr_ratio"] = safe_div(a, a_long)
    for span in EMA_SPANS:
        e = ema(c, span)
        cols[f"ema{span}_dist"] = safe_div(c - e, a)
        cols[f"ema{span}_slope"] = safe_div(e - _shift(e, EMA_SLOPE_BARS), a)
    for w in RANGE_WINDOWS:
        hi, lw = rolling_max(h, w), rolling_min(lo, w)
        width = hi - lw
        pos = safe_div(c - lw, width)
        cols[f"range{w}_pos"] = np.where(np.isfinite(width) & (width == 0), 0.5, pos)
    body = c - o
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - lo
    for k in range(CANDLES):
        cols[f"body_{k}"] = safe_div(_shift(body, k), a)
        cols[f"upper_wick_{k}"] = safe_div(_shift(upper, k), a)
        cols[f"lower_wick_{k}"] = safe_div(_shift(lower, k), a)
    cols["spread_atr"] = safe_div(np.asarray(cost_spread_points, dtype=float) * point, a)
    return pd.DataFrame(cols, index=bars.index)
