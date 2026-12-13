"""SMC (smart money concepts) as exact, causal code (plan §9.2, "SMC inputs").

The owner reviews these definitions before M3 is accepted (see
``docs/RESEARCH_PROTOCOL.md`` §4). Prices are bid. ``k`` is the swing width.

Swing high at bar ``j``: ``high[j]`` is **higher than** each of the ``k`` bars before
it, and **at least as high as** each of the ``k`` bars after it. (So of two equal tops
only the first counts.) It is known only at the close of bar ``j + k``: it is
"confirmed" there and never used before. Swing low: the mirror with lows.

Structure (on confirmed swings, closes only):
- The latest confirmed swing high and swing low are the "levels". Each level can be
  broken once.
- Close above the swing-high level: if the structure was down (-1) it is a CHoCH up,
  otherwise a BOS up. The structure becomes +1. Mirror for a close below the swing low.
- Before the first break the structure is 0.

Fair value gap (FVG), known at the close of bar ``t``:
- Bullish: ``low[t] > high[t-2]``. Zone from ``high[t-2]`` (bottom) to ``low[t]`` (top).
- Bearish: ``high[t] < low[t-2]``. Zone from ``high[t]`` (bottom) to ``low[t-2]`` (top).
- A bullish zone is filled when a later low reaches its bottom; a bearish zone when a
  later high reaches its top. Filled zones are dropped. Zones older than
  ``FVG_MAX_AGE`` bars are dropped too.

Liquidity sweep at bar ``t`` (against the latest confirmed, not yet broken level):
- Bearish: ``high[t] > swing-high level`` and ``close[t] < swing-high level``.
- Bullish: ``low[t] < swing-low level`` and ``close[t] > swing-low level``.

Order blocks are not built yet (plan: optional, later).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.features import context
from ai_trader.features.indicators import bars_since, safe_div, simple_atr

DEFAULT_SWING_K = 3
FVG_MAX_AGE = 500
FVG_MAX_ACTIVE = 50
BARS_SINCE_CAP = 240.0
SWEEP_SINCE_CAP = 120.0
FVG_DIST_CAP = 10.0  # ATR; also the value when no zone exists on that side
ATR_PERIOD = 14


@dataclass
class SmcEvents:
    """Raw SMC state per bar (row t = known at the close of bar t)."""

    swing_high_confirmed: np.ndarray  # bool: a swing high at t-k was confirmed at t
    swing_low_confirmed: np.ndarray
    swing_high_level: np.ndarray  # latest confirmed swing high price (NaN: none yet)
    swing_low_level: np.ndarray
    structure: np.ndarray  # +1 / -1 / 0
    bos_up: np.ndarray
    bos_down: np.ndarray
    choch_up: np.ndarray
    choch_down: np.ndarray
    sweep_bull: np.ndarray  # bool
    sweep_bear: np.ndarray
    fvg_bull_new: np.ndarray  # bool: a bullish FVG formed at t
    fvg_bear_new: np.ndarray
    fvg_new_bottom: np.ndarray  # zone of the FVG that formed at t (NaN: none)
    fvg_new_top: np.ndarray
    fvg_above_dist: np.ndarray  # nearest unfilled zone above the close, in price
    fvg_above_size: np.ndarray
    fvg_above_age: np.ndarray
    fvg_below_dist: np.ndarray
    fvg_below_size: np.ndarray
    fvg_below_age: np.ndarray


def _confirm_swings(high: np.ndarray, low: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Bool arrays indexed by the **confirmation** bar t (the swing is at t-k)."""
    n = len(high)
    sh = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    for t in range(2 * k, n):
        j = t - k
        left_h, right_h = high[j - k:j], high[j + 1:t + 1]
        if high[j] > left_h.max() and high[j] >= right_h.max():
            sh[t] = True
        left_l, right_l = low[j - k:j], low[j + 1:t + 1]
        if low[j] < left_l.min() and low[j] <= right_l.min():
            sl[t] = True
    return sh, sl


def smc_events(high: np.ndarray, low: np.ndarray, close: np.ndarray,
               k: int = DEFAULT_SWING_K) -> SmcEvents:
    """Run the SMC rules bar by bar. Row t uses bars 0..t only."""
    if k < 1:
        raise ValueError("swing width k must be at least 1")
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)
    n = len(close)
    sh_conf, sl_conf = _confirm_swings(high, low, k)
    nan = np.full(n, np.nan)
    ev = SmcEvents(
        swing_high_confirmed=sh_conf, swing_low_confirmed=sl_conf,
        swing_high_level=nan.copy(), swing_low_level=nan.copy(),
        structure=np.zeros(n), bos_up=np.zeros(n, bool), bos_down=np.zeros(n, bool),
        choch_up=np.zeros(n, bool), choch_down=np.zeros(n, bool),
        sweep_bull=np.zeros(n, bool), sweep_bear=np.zeros(n, bool),
        fvg_bull_new=np.zeros(n, bool), fvg_bear_new=np.zeros(n, bool),
        fvg_new_bottom=nan.copy(), fvg_new_top=nan.copy(),
        fvg_above_dist=nan.copy(), fvg_above_size=nan.copy(), fvg_above_age=nan.copy(),
        fvg_below_dist=nan.copy(), fvg_below_size=nan.copy(), fvg_below_age=nan.copy(),
    )
    sh_level = sl_level = math.nan
    sh_broken = sl_broken = True
    structure = 0
    zones: list[list[float]] = []  # [bottom, top, born, kind(+1 bull / -1 bear)]
    for t in range(n):
        if sh_conf[t]:
            sh_level, sh_broken = high[t - k], False
        if sl_conf[t]:
            sl_level, sl_broken = low[t - k], False
        # structure breaks (close only)
        if not sh_broken and close[t] > sh_level:
            ev.choch_up[t] = structure == -1
            ev.bos_up[t] = structure != -1
            structure, sh_broken = 1, True
        elif not sl_broken and close[t] < sl_level:
            ev.choch_down[t] = structure == 1
            ev.bos_down[t] = structure != 1
            structure, sl_broken = -1, True
        ev.structure[t] = structure
        ev.swing_high_level[t] = sh_level
        ev.swing_low_level[t] = sl_level
        # sweeps (against unbroken levels, after this bar's break check)
        if not sh_broken and high[t] > sh_level and close[t] < sh_level:
            ev.sweep_bear[t] = True
        if not sl_broken and low[t] < sl_level and close[t] > sl_level:
            ev.sweep_bull[t] = True
        # fill old zones with this bar, then add a new zone formed at t
        zones = [z for z in zones
                 if t - z[2] <= FVG_MAX_AGE
                 and not (z[3] > 0 and low[t] <= z[0])
                 and not (z[3] < 0 and high[t] >= z[1])]
        if t >= 2:
            if low[t] > high[t - 2]:
                zones.append([high[t - 2], low[t], float(t), 1.0])
                ev.fvg_bull_new[t] = True
                ev.fvg_new_bottom[t], ev.fvg_new_top[t] = high[t - 2], low[t]
            elif high[t] < low[t - 2]:
                zones.append([high[t], low[t - 2], float(t), -1.0])
                ev.fvg_bear_new[t] = True
                ev.fvg_new_bottom[t], ev.fvg_new_top[t] = high[t], low[t - 2]
            if len(zones) > FVG_MAX_ACTIVE:
                zones = zones[-FVG_MAX_ACTIVE:]
        _nearest_zones(ev, t, close[t], zones)
    return ev


def _nearest_zones(ev: SmcEvents, t: int, c: float, zones: list[list[float]]) -> None:
    best_above: list[float] | None = None
    best_below: list[float] | None = None
    for z in zones:
        mid = 0.5 * (z[0] + z[1])
        if mid > c:
            if best_above is None or z[0] < best_above[0]:
                best_above = z
        elif best_below is None or z[1] > best_below[1]:
            best_below = z
    if best_above is not None:
        ev.fvg_above_dist[t] = max(0.0, best_above[0] - c)
        ev.fvg_above_size[t] = best_above[1] - best_above[0]
        ev.fvg_above_age[t] = t - best_above[2]
    if best_below is not None:
        ev.fvg_below_dist[t] = max(0.0, c - best_below[1])
        ev.fvg_below_size[t] = best_below[1] - best_below[0]
        ev.fvg_below_age[t] = t - best_below[2]


def _since(flag: np.ndarray, cap: float) -> np.ndarray:
    """Bars since the last event, capped and scaled to 0..1 (1 = never or long ago)."""
    s = bars_since(flag)
    return np.where(np.isfinite(s), np.minimum(s, cap), cap) / cap


def _zone_cols(prefix: str, ev: SmcEvents, a: np.ndarray, side: str) -> dict[str, np.ndarray]:
    dist = getattr(ev, f"fvg_{side}_dist")
    size = getattr(ev, f"fvg_{side}_size")
    age = getattr(ev, f"fvg_{side}_age")
    has = np.isfinite(dist)
    d = np.where(has, np.minimum(safe_div(dist, a), FVG_DIST_CAP), FVG_DIST_CAP)
    return {
        f"{prefix}fvg_{side}_dist": np.where(np.isfinite(a), d, np.nan),
        f"{prefix}fvg_{side}_size": np.where(has, safe_div(size, a), 0.0),
        f"{prefix}fvg_{side}_age": np.where(has, np.minimum(age, BARS_SINCE_CAP),
                                           BARS_SINCE_CAP) / BARS_SINCE_CAP,
    }


def smc_inputs_h1(bars: pd.DataFrame, k: int = DEFAULT_SWING_K) -> pd.DataFrame:
    h, lo, c = (bars[x].to_numpy(float) for x in ("high", "low", "close"))
    a = simple_atr(h, lo, c, ATR_PERIOD)
    ev = smc_events(h, lo, c, k)
    cols: dict[str, np.ndarray] = {
        "smc_structure": ev.structure.astype(float),
        "smc_since_bos": _since(ev.bos_up | ev.bos_down, BARS_SINCE_CAP),
        "smc_since_choch": _since(ev.choch_up | ev.choch_down, BARS_SINCE_CAP),
        "smc_swing_high_dist": safe_div(c - ev.swing_high_level, a),
        "smc_swing_low_dist": safe_div(c - ev.swing_low_level, a),
    }
    cols |= _zone_cols("smc_", ev, a, "above")
    cols |= _zone_cols("smc_", ev, a, "below")
    cols["smc_sweep_bull"] = ev.sweep_bull.astype(float)
    cols["smc_sweep_bear"] = ev.sweep_bear.astype(float)
    cols["smc_since_sweep_bull"] = _since(ev.sweep_bull, SWEEP_SINCE_CAP)
    cols["smc_since_sweep_bear"] = _since(ev.sweep_bear, SWEEP_SINCE_CAP)
    return pd.DataFrame(cols, index=bars.index)


def smc_inputs_h4(bars: pd.DataFrame, k: int = DEFAULT_SWING_K) -> pd.DataFrame:
    """SMC on completed H4 bars, aligned to H1 rows. Distances use the H1 close."""
    hb = context.higher_bars(bars, "H4")
    idx = context.last_complete_bin(bars, hb, "H4")
    h, lo, c = (hb[x].to_numpy(float) for x in ("high", "low", "close"))
    a4 = simple_atr(h, lo, c, ATR_PERIOD)
    ev = smc_events(h, lo, c, k)
    close_h1 = bars["close"].to_numpy(float)
    a4_h1 = context.align(a4, idx)
    since_bos = _since(ev.bos_up | ev.bos_down, SWEEP_SINCE_CAP)
    return pd.DataFrame({
        "h4_smc_structure": context.align(ev.structure, idx),
        "h4_smc_since_bos": context.align(since_bos, idx),
        "h4_smc_swing_high_dist": safe_div(close_h1 - context.align(ev.swing_high_level, idx),
                                           a4_h1),
        "h4_smc_swing_low_dist": safe_div(close_h1 - context.align(ev.swing_low_level, idx),
                                          a4_h1),
    }, index=bars.index)
