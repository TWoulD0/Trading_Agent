"""Shared, causal data for benchmark policies (built once per bar table)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.features import context as ctxf
from ai_trader.features.builder import InputSet
from ai_trader.features.smc import SmcEvents, smc_events


@dataclass
class BenchContext:
    bars: pd.DataFrame  # proven-UTC H1 bid bars, rows 0..n-1
    inputs: InputSet
    smc_h1: SmcEvents
    h4_structure: np.ndarray  # H4 SMC structure of the last complete H4 bar, per H1 row
    prev_day_high: np.ndarray  # last complete trading day's high, per H1 row
    prev_day_low: np.ndarray

    @property
    def close(self) -> np.ndarray:
        return self.bars["close"].to_numpy(float)

    @property
    def high(self) -> np.ndarray:
        return self.bars["high"].to_numpy(float)

    @property
    def low(self) -> np.ndarray:
        return self.bars["low"].to_numpy(float)


def build_context(bars: pd.DataFrame, inputs: InputSet) -> BenchContext:
    bars = bars.reset_index(drop=True)
    h, lo, c = (bars[x].to_numpy(float) for x in ("high", "low", "close"))
    hb4 = ctxf.higher_bars(bars, "H4")
    idx4 = ctxf.last_complete_bin(bars, hb4, "H4")
    ev4 = smc_events(hb4["high"].to_numpy(float), hb4["low"].to_numpy(float),
                     hb4["close"].to_numpy(float), inputs.swing_k)
    hbd = ctxf.higher_bars(bars, "D1")
    idxd = ctxf.last_complete_bin(bars, hbd, "D1")
    return BenchContext(
        bars=bars, inputs=inputs, smc_h1=smc_events(h, lo, c, inputs.swing_k),
        h4_structure=ctxf.align(ev4.structure, idx4),
        prev_day_high=ctxf.align(hbd["high"].to_numpy(float), idxd),
        prev_day_low=ctxf.align(hbd["low"].to_numpy(float), idxd),
    )
