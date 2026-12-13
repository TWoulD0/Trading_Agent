"""Simple benchmark policies (plan §10, items 1-5). Each decides at the close of t
from data up to t only."""

from __future__ import annotations

import numpy as np

from ai_trader.features.indicators import ema, log_return, rolling_max, rolling_min


def _shift1(x: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[1:] = x[:-1]
    return out


class ArrayPolicy:
    """Targets computed ahead from causal arrays (``targets[t]`` uses data up to t)."""

    def __init__(self, name: str, targets: np.ndarray) -> None:
        self.name = name
        self.targets = np.asarray(targets, dtype=int)

    def decide(self, t: int, position: int) -> int:
        return int(self.targets[t])


class FlatPolicy:
    name = "flat"

    def decide(self, t: int, position: int) -> int:
        return 0


class BuyHoldPolicy:
    """Always long. After an emergency stop it buys again at the next allowed bar."""

    name = "buy_hold"

    def decide(self, t: int, position: int) -> int:
        return 1


class RandomPolicy:
    """Negative control: on each bar, with probability ``p_change``, pick a new random
    target from {-1, 0, +1}; otherwise keep the last one. Seeded."""

    def __init__(self, seed: int, p_change: float = 0.05) -> None:
        self.name = f"random_s{seed}"
        self.rng = np.random.default_rng(seed)
        self.p_change = p_change
        self.target = 0

    def decide(self, t: int, position: int) -> int:
        if self.rng.random() < self.p_change:
            self.target = int(self.rng.integers(-1, 2))
        return self.target


def _hold_signal(enter_long: np.ndarray, enter_short: np.ndarray) -> np.ndarray:
    """+1 after a long signal, -1 after a short signal, keep until the other one."""
    out = np.zeros(len(enter_long), dtype=int)
    state = 0
    for t in range(len(out)):
        if enter_long[t]:
            state = 1
        elif enter_short[t]:
            state = -1
        out[t] = state
    return out


def ema_cross_targets(close: np.ndarray, fast: int, slow: int) -> np.ndarray:
    """Long while EMA(fast) > EMA(slow), short while below, flat before warm-up."""
    d = ema(close, fast) - ema(close, slow)
    return np.where(np.isfinite(d), np.sign(d), 0).astype(int)


def momentum_targets(close: np.ndarray, lookback: int) -> np.ndarray:
    """Time-series momentum: the sign of the return over ``lookback`` bars."""
    r = log_return(close, lookback)
    return np.where(np.isfinite(r), np.sign(r), 0).astype(int)


def donchian_targets(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int
                     ) -> np.ndarray:
    """Long when the close breaks above the high of the previous ``n`` bars, short when
    it breaks below their low; hold the side until the opposite break."""
    upper = _shift1(rolling_max(high, n))
    lower = _shift1(rolling_min(low, n))
    with np.errstate(invalid="ignore"):
        return _hold_signal(close > upper, close < lower)


def prev_day_targets(close: np.ndarray, prev_high: np.ndarray, prev_low: np.ndarray
                     ) -> np.ndarray:
    """Long when the close breaks above the previous trading day's high, short below
    its low; hold until the opposite break."""
    with np.errstate(invalid="ignore"):
        return _hold_signal(close > prev_high, close < prev_low)
