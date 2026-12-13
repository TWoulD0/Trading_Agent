"""SMC rule benchmark (plan §10, item 6). The owner reviews these rules before testing.

LONG setup at the close of bar t (all must be true):
1. H4 structure is up (+1): the last H4 break was upward (BOS or CHoCH).
2. A bullish liquidity sweep happened on H1 in the last ``sweep_window`` bars
   (bars t-sweep_window .. t): price went under a swing low and closed back above it.
3. A new bullish FVG formed on bar t (the "displacement" after the sweep).
Entry: at the open of the next bar (the simulator's rule).
The setup's own stop ("beyond the swing"): the lowest low from the sweep bar to t.
Exit (target flat) at the close of a bar when any is true:
- the close is below that lowest low,
- H1 structure turns down (CHoCH down),
- the trade is ``max_hold`` bars old.
The simulator's emergency stop (3 x ATR) stays on as well. SHORT is the exact mirror.
If an opposite setup appears while in a trade, the policy switches side.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.benchmarks.context import BenchContext

DEFAULT_SWEEP_WINDOW = 6
DEFAULT_MAX_HOLD = 48


class SmcRulePolicy:
    def __init__(self, ctx: BenchContext, sweep_window: int = DEFAULT_SWEEP_WINDOW,
                 max_hold: int = DEFAULT_MAX_HOLD) -> None:
        self.name = f"smc_rules_w{sweep_window}_h{max_hold}"
        self.ev = ctx.smc_h1
        self.h4 = ctx.h4_structure
        self.high, self.low, self.close = ctx.high, ctx.low, ctx.close
        self.window = sweep_window
        self.max_hold = max_hold
        self.side = 0
        self.level = math.nan
        self.entry_t = -1

    def _setup(self, t: int, side: int) -> float | None:
        """Exit level of a new setup on ``side`` at bar t, or None."""
        lo = max(0, t - self.window)
        if side == 1:
            if not (self.h4[t] == 1 and self.ev.fvg_bull_new[t]):
                return None
            hits = np.flatnonzero(self.ev.sweep_bull[lo:t + 1])
            if len(hits) == 0:
                return None
            s = lo + int(hits[-1])
            return float(self.low[s:t + 1].min())
        if not (self.h4[t] == -1 and self.ev.fvg_bear_new[t]):
            return None
        hits = np.flatnonzero(self.ev.sweep_bear[lo:t + 1])
        if len(hits) == 0:
            return None
        s = lo + int(hits[-1])
        return float(self.high[s:t + 1].max())

    def _exit_now(self, t: int) -> bool:
        if t - self.entry_t >= self.max_hold:
            return True
        if self.side == 1:
            return bool(self.close[t] < self.level or self.ev.choch_down[t])
        return bool(self.close[t] > self.level or self.ev.choch_up[t])

    def decide(self, t: int, position: int) -> int:
        if self.side != 0 and t > self.entry_t and position != self.side:
            self.side = 0  # stopped out by the emergency stop, or the entry was refused
        if self.side != 0 and self._exit_now(t):
            self.side = 0
        for side in (1, -1):
            if side == self.side:
                continue
            level = self._setup(t, side)
            if level is not None:
                self.side, self.level, self.entry_t = side, level, t
                break
        return self.side
