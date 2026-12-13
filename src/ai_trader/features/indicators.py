"""Small causal indicators shared by the input library and the benchmarks.

Every function returns an array where value ``t`` uses only values ``0 .. t``.
"""

from __future__ import annotations

import numpy as np

from ai_trader.risk.sizing import atr as simple_atr

__all__ = ["ema", "simple_atr", "rolling_max", "rolling_min", "log_return", "safe_div",
           "bars_since"]


def ema(x: np.ndarray, span: int) -> np.ndarray:
    """Exponential moving average, alpha = 2 / (span + 1), seeded with the first value.

    Values before ``span - 1`` are NaN (not enough history to trust).
    """
    if span < 1:
        raise ValueError("span must be at least 1")
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    level = x[0]
    for i in range(len(x)):
        level = x[i] if i == 0 else alpha * x[i] + (1 - alpha) * level
        out[i] = level
    out[: span - 1] = np.nan
    return out


def _rolling(x: np.ndarray, window: int, fn: str) -> np.ndarray:
    if window < 1:
        raise ValueError("window must be at least 1")
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) < window:
        return out
    view = np.lib.stride_tricks.sliding_window_view(x, window)
    out[window - 1:] = view.max(axis=1) if fn == "max" else view.min(axis=1)
    return out


def rolling_max(x: np.ndarray, window: int) -> np.ndarray:
    """Max of ``x[t-window+1 .. t]``."""
    return _rolling(x, window, "max")


def rolling_min(x: np.ndarray, window: int) -> np.ndarray:
    """Min of ``x[t-window+1 .. t]``."""
    return _rolling(x, window, "min")


def log_return(close: np.ndarray, lag: int) -> np.ndarray:
    """``log(close[t] / close[t-lag])``."""
    close = np.asarray(close, dtype=float)
    out = np.full(len(close), np.nan)
    if lag < 1:
        raise ValueError("lag must be at least 1")
    if len(close) > lag:
        out[lag:] = np.log(close[lag:] / close[:-lag])
    return out


def safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b`` with NaN where ``b`` is not a positive finite number."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(b) & (b > 0)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=ok)
    return out


def bars_since(flag: np.ndarray) -> np.ndarray:
    """Bars since the last True in ``flag`` (0 on the bar itself). NaN before the first."""
    flag = np.asarray(flag, dtype=bool)
    out = np.full(len(flag), np.nan)
    last = -1
    for i, f in enumerate(flag):
        if f:
            last = i
        if last >= 0:
            out[i] = i - last
    return out
