"""Build the input table (plan §9.2): all groups, the v1 default list, the warm-up.

``build_inputs`` returns every input in the library. ``V1_INPUTS`` is the default list
for the first agent (48 inputs, plan: "start with about 30-50"). More inputs join only
through ablation (plan §9.7). Position and account inputs come from the simulator state
and are added by the M4 environment, not here.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.environments.market_data import CostConfig, cost_spread_points
from ai_trader.features.context import context_inputs
from ai_trader.features.market import market_inputs
from ai_trader.features.smc import DEFAULT_SWING_K, smc_inputs_h1, smc_inputs_h4
from ai_trader.features.structure import STRUCTURE_INPUTS, structure_inputs
from ai_trader.features.time_features import time_inputs

logger = logging.getLogger(__name__)

INPUT_VERSION = "m3-v1"

V1_GROUPS: dict[str, tuple[str, ...]] = {
    "market": (
        "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48", "ret_120",
        "atr_pct", "atr_ratio", "ema20_dist", "ema50_dist", "ema200_dist",
        "ema50_slope", "ema200_slope", "range24_pos", "range120_pos", "body_0",
        "spread_atr",
    ),
    "context": (
        "h4_trend", "h4_ret_1", "h4_atr_pct", "d1_trend", "d1_ret_1", "d1_atr_pct",
        "d1_prev_high_dist", "d1_prev_low_dist",
    ),
    "time": (
        "session_asia", "session_london", "session_ny", "hour_sin", "hour_cos",
        "hours_to_break", "hours_to_weekend",
    ),
    "smc": (
        "smc_structure", "smc_since_bos", "smc_since_choch", "smc_swing_high_dist",
        "smc_swing_low_dist", "smc_fvg_above_dist", "smc_fvg_above_size",
        "smc_fvg_below_dist", "smc_fvg_below_size", "smc_since_sweep_bull",
        "smc_since_sweep_bear", "h4_smc_structure", "h4_smc_since_bos",
        "h4_smc_swing_high_dist", "h4_smc_swing_low_dist",
    ),
}
V1_INPUTS: tuple[str, ...] = tuple(c for cols in V1_GROUPS.values() for c in cols)
# M5e market-structure group (D-134). In the library, not in V1_INPUTS, so the inputs of
# earlier agents and their list hashes do not change.
STRUCTURE_GROUP: dict[str, tuple[str, ...]] = {"structure": STRUCTURE_INPUTS}


class InputError(ValueError):
    """Raised when inputs cannot be built safely."""


def _fail(msg: str) -> InputError:
    logger.error(msg)
    return InputError(msg)


@dataclass
class InputSet:
    frame: pd.DataFrame  # one row per H1 bar, all library inputs
    version: str
    swing_k: int
    first_valid_row: int  # first row where every selected input is finite
    valid: np.ndarray  # bool per row: every selected input is finite

    def select(self, names: tuple[str, ...] = V1_INPUTS) -> pd.DataFrame:
        missing = [n for n in names if n not in self.frame.columns]
        if missing:
            raise _fail(f"unknown inputs: {missing}")
        return self.frame.loc[:, list(names)]

    def list_hash(self, names: tuple[str, ...] = V1_INPUTS) -> str:
        text = "|".join((self.version, str(self.swing_k), *names))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def build_inputs(bars: pd.DataFrame, point: float, costs: CostConfig | None = None,
                 swing_k: int = DEFAULT_SWING_K,
                 names: tuple[str, ...] = V1_INPUTS, *,
                 profile_points: pd.Series | None = None) -> InputSet:
    """All inputs for proven-UTC H1 bars. Raw prices never appear in the output."""
    if bars["time_utc"].isna().any():
        raise _fail("inputs need proven UTC times on every bar (plan §7.3)")
    if not pd.DatetimeIndex(bars["time_utc"]).is_monotonic_increasing:
        raise _fail("bars must be sorted by time")
    bars = bars.reset_index(drop=True)
    spread = cost_spread_points(bars, point, costs or CostConfig(), profile_points)
    parts = [
        market_inputs(bars, spread, point),
        context_inputs(bars),
        time_inputs(bars),
        smc_inputs_h1(bars, swing_k),
        smc_inputs_h4(bars, swing_k),
        structure_inputs(bars, swing_k),
    ]
    frame = pd.concat(parts, axis=1)
    if frame.columns.has_duplicates:
        raise _fail("duplicate input names")
    sel = frame.loc[:, list(names)].to_numpy(dtype=float)
    finite = np.isfinite(sel).all(axis=1)
    if not finite.any():
        raise _fail(f"not enough bars for the warm-up ({len(frame)} bars)")
    first = int(np.argmax(finite))
    late_bad = int((~finite[first:]).sum())
    if late_bad:
        logger.warning("%d rows after warm-up have a missing input; they are marked "
                       "invalid (policies must hold there)", late_bad)
    return InputSet(frame=frame, version=INPUT_VERSION, swing_k=swing_k,
                    first_valid_row=first, valid=finite)
