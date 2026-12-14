"""Slow-timeframe rule benchmarks (D-111): decide on completed H4 or D1 bars, hold
for days or weeks, and trade on the H1 bars with the same simulator and costs.

Why: on H1 the spread is a large share of each move (D-109). A rule that decides only
when an H4 or D1 bar is complete changes its target rarely, so it pays the spread
rarely and each trade can catch a bigger move.

How (causal, no new data source):

- H4 and D1 bars come from the proven-UTC H1 bars on the trading clock
  (``features.context.higher_bars``; a D1 bar is one gold trading day).
- A rule's target for H1 row ``t`` is its value on the **last complete** higher bar at
  the close of ``t`` (``last_complete_bin``). A higher bar that is still forming is never
  used. So the target only changes at the H1 row that completes a higher bar.
- The emergency stop is 3 x ATR(14) of the **decision timeframe** (also of the last
  complete higher bar). A 3 x H1-ATR stop would stop a daily rule out on normal noise.
  Risk per trade stays 0.25% of equity, so a wider stop means a smaller position.
- Because the stop is wide, 0.25% of 10,000 USD is below the 0.01-lot minimum on gold
  (a D1 stop is often 100-250 USD per ounce). The slow rules therefore run on a
  simulated **100,000 USD** start (``SLOW_ACCOUNT``); returns, Sharpe and drawdown in %
  compare directly with the 10,000 USD H1 runs.

The variant list below is fixed before any result (pre-registered in D-111). Every
active variant is one trial in the trial log.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.benchmarks import rules
from ai_trader.benchmarks.registry import Variant, _v
from ai_trader.environments.specs import AccountSpec
from ai_trader.features import context as ctxf
from ai_trader.features.indicators import simple_atr

STOP_ATR_PERIOD = 14
STOP_ATR_MULT = 3.0  # the same multiple as the H1 rules (D-033), on the slower bars
TIMEFRAMES = ("H4", "D1")
SLOW_ACCOUNT = AccountSpec(initial_balance=100_000.0)

SLOW_FAMILIES: dict[str, tuple[Variant, ...]] = {
    "slow_trend_h4": (
        _v("slow_trend", tf="H4", kind="ema", fast=20, slow=50),
        _v("slow_trend", tf="H4", kind="ema", fast=50, slow=200),
        _v("slow_trend", tf="H4", kind="momentum", lookback=30),
    ),
    "slow_breakout_h4": (
        _v("slow_breakout", tf="H4", n=30),
    ),
    "slow_trend_d1": (
        _v("slow_trend", tf="D1", kind="ema", fast=20, slow=50),
        _v("slow_trend", tf="D1", kind="ema", fast=50, slow=200),
        _v("slow_trend", tf="D1", kind="momentum", lookback=20),
        _v("slow_trend", tf="D1", kind="momentum", lookback=60),
        _v("slow_trend", tf="D1", kind="momentum", lookback=120),
        _v("slow_trend", tf="D1", kind="momentum", lookback=250),
    ),
    "slow_breakout_d1": (
        _v("slow_breakout", tf="D1", n=20),
        _v("slow_breakout", tf="D1", n=55),
    ),
}
# Controls (not trials): buy-and-hold with the same wide stop, per timeframe (G3 bar).
SLOW_CONTROLS: dict[str, tuple[Variant, ...]] = {
    "slow_buy_hold_h4": (_v("slow_buy_hold", tf="H4"),),
    "slow_buy_hold_d1": (_v("slow_buy_hold", tf="D1"),),
}


@dataclass(frozen=True)
class HigherFrame:
    """One higher timeframe, built once per bar table."""

    timeframe: str
    bars: pd.DataFrame  # key, open, high, low, close, first_row, last_row
    idx: np.ndarray  # per H1 row: position of the last complete higher bar (-1: none)

    def to_rows(self, values: np.ndarray) -> np.ndarray:
        """Higher-bar values per H1 row (NaN before the first complete higher bar)."""
        return ctxf.align(values, self.idx)

    def stop_atr(self) -> np.ndarray:
        hb = self.bars
        a = simple_atr(hb["high"].to_numpy(float), hb["low"].to_numpy(float),
                       hb["close"].to_numpy(float), STOP_ATR_PERIOD)
        return self.to_rows(a)


def higher_frames(bars: pd.DataFrame) -> dict[str, HigherFrame]:
    bars = bars.reset_index(drop=True)
    out = {}
    for tf in TIMEFRAMES:
        hb = ctxf.higher_bars(bars, tf)
        out[tf] = HigherFrame(tf, hb, ctxf.last_complete_bin(bars, hb, tf))
    return out


def higher_targets(v: Variant, hf: HigherFrame) -> np.ndarray:
    """The rule's target on each higher bar (uses that bar and earlier ones only)."""
    p = v.p()
    hb = hf.bars
    h, lo, c = (hb[k].to_numpy(float) for k in ("high", "low", "close"))
    if v.family == "slow_buy_hold":
        return np.ones(len(hb), dtype=int)
    if v.family == "slow_trend":
        if p["kind"] == "ema":
            return rules.ema_cross_targets(c, p["fast"], p["slow"])
        if p["kind"] == "momentum":
            return rules.momentum_targets(c, p["lookback"])
    if v.family == "slow_breakout":
        return rules.donchian_targets(h, lo, c, p["n"])
    raise ValueError(f"unknown slow benchmark {v.name!r}")


def slow_targets(v: Variant, hf: HigherFrame) -> np.ndarray:
    """Targets per H1 row: the last complete higher bar's target, flat before one exists
    or while the stop ATR is not ready."""
    tgt = hf.to_rows(higher_targets(v, hf).astype(float))
    ready = np.isfinite(tgt) & np.isfinite(hf.stop_atr())
    return np.where(ready, tgt, 0.0).astype(int)


def slow_policy(v: Variant, frames: dict[str, HigherFrame]) -> rules.ArrayPolicy:
    tf = v.p()["tf"]
    if tf not in frames:
        raise ValueError(f"unknown timeframe {tf!r} in {v.name}")
    return rules.ArrayPolicy(v.name, slow_targets(v, frames[tf]))
