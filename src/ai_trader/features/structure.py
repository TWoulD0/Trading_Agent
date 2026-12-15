"""Market structure as exact, causal code (M5e, D-134): trend, reversal, support and
resistance, breakout and failed breakout.

Everything is built on **confirmed** swing points (the same rule as the approved SMC
swings, ``smc._confirm_swings``: a swing at bar ``j`` is known only at the close of bar
``j + k``). Nothing repaints. Row ``t`` uses bars ``0 .. t`` only. Prices are bid.

Rules (fixed before any result):

- **Trend** (higher highs and higher lows). Compare the last two confirmed swing highs
  and the last two confirmed swing lows. Both higher: up (+1). Both lower: down (-1).
  Otherwise (or fewer than two of each): none (0).
- **Reversal**: the trend becomes up when the last non-zero trend was down (reversal
  up), or the mirror (reversal down), at the bar where the new swing confirms it. A
  pass through "none" in between still counts.
- **Support / resistance levels**: every confirmed swing high and swing low is a level.
  A new swing within ``LEVEL_MERGE_ATR`` x ATR(14) of an existing level is a new
  **touch** of that level (the level price becomes the mean of its touches) instead of
  a new level. Levels older than ``LEVEL_MAX_AGE`` bars (since the last touch) are
  dropped; at most ``LEVEL_MAX`` are kept (the newest). At each close, the nearest
  level above the close is "resistance" and the nearest below is "support" (so a
  broken resistance becomes support).
- **Breakout up**: the nearest resistance at the previous close has at least
  ``BREAKOUT_MIN_TOUCHES`` touches, and this close is more than ``BREAKOUT_MARGIN_ATR``
  x ATR above it. Mirror: down (through the nearest support). At most one per bar.
- **Failed breakout up**: within ``FAIL_WINDOW`` bars after a breakout up, a close
  back below the broken level. It is known at that close. Mirror: down. A breakout can
  fail once; a newer breakout on the same side replaces the one being watched.
- **Support touch**: the support at the previous close has at least
  ``BREAKOUT_MIN_TOUCHES`` touches, the bar's low reaches within ``TOUCH_ATR`` x ATR of
  it, and the close is back above it. Mirror for resistance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.features import context
from ai_trader.features.indicators import bars_since, safe_div, simple_atr
from ai_trader.features.smc import DEFAULT_SWING_K, _confirm_swings

ATR_PERIOD = 14
LEVEL_MERGE_ATR = 0.5
LEVEL_MAX_AGE = 1000
LEVEL_MAX = 60
BREAKOUT_MIN_TOUCHES = 2
BREAKOUT_MARGIN_ATR = 0.25
FAIL_WINDOW = 6
TOUCH_ATR = 0.25
DIST_CAP = 10.0  # ATR; also the value when no level exists on that side
TOUCHES_CAP = 5.0
SINCE_CAP = 120.0
TREND_AGE_CAP = 480.0

STRUCTURE_INPUTS: tuple[str, ...] = (
    "st_trend", "st_trend_age", "st_since_rev_up", "st_since_rev_down",
    "sr_res_dist", "sr_sup_dist", "sr_res_touches", "sr_sup_touches",
    "st_since_bo_up", "st_since_bo_down", "st_since_fbo_up", "st_since_fbo_down",
    "st_sup_touch", "st_res_touch", "h4_st_trend",
)


@dataclass
class StructureEvents:
    """Raw structure state per bar (row t = known at the close of bar t)."""

    trend: np.ndarray  # +1 / 0 / -1
    reversal_up: np.ndarray  # bool
    reversal_down: np.ndarray
    support: np.ndarray  # nearest level below the close (NaN: none)
    resistance: np.ndarray  # nearest level above the close
    support_touches: np.ndarray
    resistance_touches: np.ndarray
    breakout_up: np.ndarray  # bool
    breakout_down: np.ndarray
    breakout_level: np.ndarray  # the level broken at t (NaN: no breakout)
    failed_up: np.ndarray  # bool: a breakout up failed at t (bearish)
    failed_down: np.ndarray  # bool: a breakout down failed at t (bullish)
    support_touch: np.ndarray  # bool: rejected from support at t (bullish)
    resistance_touch: np.ndarray  # bool: rejected from resistance at t (bearish)
    swing_low: np.ndarray  # latest confirmed swing low (for stop placement)
    swing_high: np.ndarray


def _trend_of(highs: list[float], lows: list[float]) -> int:
    if len(highs) < 2 or len(lows) < 2:
        return 0
    if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
        return 1
    if highs[-1] < highs[-2] and lows[-1] < lows[-2]:
        return -1
    return 0


class _Levels:
    """Support / resistance levels from confirmed swings: [price, touches, last bar]."""

    def __init__(self) -> None:
        self.items: list[list[float]] = []

    def add(self, price: float, t: int, merge: float) -> None:
        best: list[float] | None = None
        for lv in self.items:
            d = abs(lv[0] - price)
            if d <= merge and (best is None or d < abs(best[0] - price)):
                best = lv
        if best is None:
            self.items.append([price, 1.0, float(t)])
            if len(self.items) > LEVEL_MAX:
                self.items.pop(0)
        else:
            best[0] = (best[0] * best[1] + price) / (best[1] + 1)
            best[1] += 1
            best[2] = float(t)

    def expire(self, t: int) -> None:
        self.items = [lv for lv in self.items if t - lv[2] <= LEVEL_MAX_AGE]

    def nearest(self, price: float) -> tuple[list[float] | None, list[float] | None]:
        above = below = None
        for lv in self.items:
            if lv[0] > price:
                if above is None or lv[0] < above[0]:
                    above = lv
            elif below is None or lv[0] > below[0]:
                below = lv
        return below, above


def _empty(n: int) -> StructureEvents:
    nan = np.full(n, np.nan)
    b = np.zeros(n, dtype=bool)
    return StructureEvents(
        trend=np.zeros(n), reversal_up=b.copy(), reversal_down=b.copy(),
        support=nan.copy(), resistance=nan.copy(), support_touches=np.zeros(n),
        resistance_touches=np.zeros(n), breakout_up=b.copy(), breakout_down=b.copy(),
        breakout_level=nan.copy(), failed_up=b.copy(), failed_down=b.copy(),
        support_touch=b.copy(), resistance_touch=b.copy(), swing_low=nan.copy(),
        swing_high=nan.copy())


class _Engine:
    """The bar-by-bar state of ``structure_events`` (one method per rule)."""

    def __init__(self, high: np.ndarray, low: np.ndarray, close: np.ndarray, k: int) -> None:
        self.h, self.lo, self.c, self.k = high, low, close, k
        self.atr = simple_atr(high, low, close, ATR_PERIOD)
        self.sh_conf, self.sl_conf = _confirm_swings(high, low, k)
        self.ev = _empty(len(close))
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.levels = _Levels()
        self.last_dir = 0  # the last non-zero trend
        self.watch: dict[int, tuple[float, int] | None] = {1: None, -1: None}
        self.prev_sup = self.prev_res = math.nan
        self.prev_sup_n = self.prev_res_n = 0.0

    def swings_and_trend(self, t: int) -> None:
        ev, k = self.ev, self.k
        merge = LEVEL_MERGE_ATR * self.atr[t] if math.isfinite(self.atr[t]) else 0.0
        if self.sh_conf[t]:
            self.highs = [*self.highs[-1:], self.h[t - k]]
            self.levels.add(self.h[t - k], t, merge)
        if self.sl_conf[t]:
            self.lows = [*self.lows[-1:], self.lo[t - k]]
            self.levels.add(self.lo[t - k], t, merge)
        self.levels.expire(t)
        trend = _trend_of(self.highs, self.lows)
        if trend not in (0, self.last_dir):
            ev.reversal_up[t] = self.last_dir == -1 and trend == 1
            ev.reversal_down[t] = self.last_dir == 1 and trend == -1
            self.last_dir = trend
        ev.trend[t] = trend
        ev.swing_high[t] = self.highs[-1] if self.highs else math.nan
        ev.swing_low[t] = self.lows[-1] if self.lows else math.nan

    def failed_breakouts(self, t: int) -> None:
        flags = {1: self.ev.failed_up, -1: self.ev.failed_down}
        for side, w in self.watch.items():
            if w is None:
                continue
            if t - w[1] > FAIL_WINDOW:
                self.watch[side] = None
            elif side * (self.c[t] - w[0]) < 0:  # closed back through the level
                flags[side][t] = True
                self.watch[side] = None

    def breakouts(self, t: int) -> None:
        ev, a = self.ev, self.atr[t]
        if not math.isfinite(a):
            return
        margin = BREAKOUT_MARGIN_ATR * a
        res, sup = self.prev_res, self.prev_sup
        if self.prev_res_n >= BREAKOUT_MIN_TOUCHES and self.c[t] > res + margin:
            ev.breakout_up[t], ev.breakout_level[t] = True, res
            self.watch[1] = (res, t)
        elif self.prev_sup_n >= BREAKOUT_MIN_TOUCHES and self.c[t] < sup - margin:
            ev.breakout_down[t], ev.breakout_level[t] = True, sup
            self.watch[-1] = (sup, t)

    def touches(self, t: int) -> None:
        if not math.isfinite(self.atr[t]):
            return
        tol = TOUCH_ATR * self.atr[t]
        sup, res = self.prev_sup, self.prev_res
        self.ev.support_touch[t] = (self.prev_sup_n >= BREAKOUT_MIN_TOUCHES
                                    and self.lo[t] <= sup + tol and self.c[t] > sup)
        self.ev.resistance_touch[t] = (self.prev_res_n >= BREAKOUT_MIN_TOUCHES
                                       and self.h[t] >= res - tol and self.c[t] < res)

    def nearest(self, t: int) -> None:
        ev = self.ev
        below, above = self.levels.nearest(self.c[t])
        if below is not None:
            ev.support[t], ev.support_touches[t] = below[0], below[1]
        if above is not None:
            ev.resistance[t], ev.resistance_touches[t] = above[0], above[1]
        self.prev_sup, self.prev_res = ev.support[t], ev.resistance[t]
        self.prev_sup_n, self.prev_res_n = ev.support_touches[t], ev.resistance_touches[t]


def structure_events(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                     k: int = DEFAULT_SWING_K) -> StructureEvents:
    """Run the structure rules bar by bar. Row t uses bars 0..t only."""
    if k < 1:
        raise ValueError("swing width k must be at least 1")
    eng = _Engine(np.asarray(high, dtype=float), np.asarray(low, dtype=float),
                  np.asarray(close, dtype=float), k)
    for t in range(len(eng.c)):
        eng.swings_and_trend(t)
        if t > 0:
            eng.failed_breakouts(t)
            eng.breakouts(t)
            eng.touches(t)
        eng.nearest(t)
    return eng.ev


def _since(flag: np.ndarray, cap: float) -> np.ndarray:
    s = bars_since(flag)
    return np.where(np.isfinite(s), np.minimum(s, cap), cap) / cap


def _dist(level: np.ndarray, c: np.ndarray, a: np.ndarray, sign: float) -> np.ndarray:
    d = safe_div(sign * (level - c), a)
    out = np.where(np.isfinite(level), np.minimum(d, DIST_CAP), DIST_CAP)
    return np.where(np.isfinite(a), out, np.nan)


def _trend_age(trend: np.ndarray) -> np.ndarray:
    change = np.zeros(len(trend), dtype=bool)
    change[0] = True
    change[1:] = trend[1:] != trend[:-1]
    return _since(change, TREND_AGE_CAP)


def structure_inputs(bars: pd.DataFrame, k: int = DEFAULT_SWING_K) -> pd.DataFrame:
    """The ``STRUCTURE_INPUTS`` columns (H1, plus the H4 trend of the last complete H4
    bar). Distances in ATR(14), times scaled to 0..1, touches to 0..1."""
    h, lo, c = (bars[x].to_numpy(float) for x in ("high", "low", "close"))
    a = simple_atr(h, lo, c, ATR_PERIOD)
    ev = structure_events(h, lo, c, k)
    hb = context.higher_bars(bars, "H4")
    idx = context.last_complete_bin(bars, hb, "H4")
    ev4 = structure_events(hb["high"].to_numpy(float), hb["low"].to_numpy(float),
                           hb["close"].to_numpy(float), k)
    return pd.DataFrame({
        "st_trend": ev.trend,
        "st_trend_age": _trend_age(ev.trend),
        "st_since_rev_up": _since(ev.reversal_up, SINCE_CAP),
        "st_since_rev_down": _since(ev.reversal_down, SINCE_CAP),
        "sr_res_dist": _dist(ev.resistance, c, a, 1.0),
        "sr_sup_dist": _dist(ev.support, c, a, -1.0),
        "sr_res_touches": np.minimum(ev.resistance_touches, TOUCHES_CAP) / TOUCHES_CAP,
        "sr_sup_touches": np.minimum(ev.support_touches, TOUCHES_CAP) / TOUCHES_CAP,
        "st_since_bo_up": _since(ev.breakout_up, SINCE_CAP),
        "st_since_bo_down": _since(ev.breakout_down, SINCE_CAP),
        "st_since_fbo_up": _since(ev.failed_up, SINCE_CAP),
        "st_since_fbo_down": _since(ev.failed_down, SINCE_CAP),
        "st_sup_touch": ev.support_touch.astype(float),
        "st_res_touch": ev.resistance_touch.astype(float),
        "h4_st_trend": context.align(ev4.trend, idx),
    }, index=bars.index)
