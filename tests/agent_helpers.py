"""Helpers for M4 agent tests: environment data built from synthetic bars with the same
pipeline as the real runs (inputs, splits, TRAIN scaler). Synthetic prices are not real
data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.environments.market_data import CostConfig
from ai_trader.environments.simulator import FLAT, LONG, SHORT
from ai_trader.environments.trading_env import (
    TARGET_TO_ACTION,
    EnvData,
    build_env_data,
)
from ai_trader.evaluation.report import ReportConfig, prepare_research_data
from ai_trader.features.builder import V1_INPUTS
from ai_trader.features.scaler import TrainScaler
from tests.feature_helpers import synthetic_bars
from tests.sim_helpers import xm_spec

SMALL_CFG = ReportConfig(embargo_days=5, wf_train_days=60, wf_val_days=20, wf_step_days=20)


def env_data_from_bars(bars: pd.DataFrame, cfg: ReportConfig = SMALL_CFG,
                       costs: CostConfig | None = None,
                       scaler: TrainScaler | None = None) -> tuple[EnvData, object]:
    costs = costs or CostConfig()
    spec = xm_spec()
    pp = prepare_research_data(bars, spec, costs, cfg)
    sp = pp.splits
    if scaler is None:
        scaler = TrainScaler.fit(pp.inputs.select(V1_INPUTS), sp.train.mask(len(pp.bars)),
                                 pp.bars["time_utc"])
    data = build_env_data(pp.bars, pp.inputs, scaler, names=V1_INPUTS, spec=spec, md=pp.md,
                          train=sp.train, forbid_from=sp.test.start, costs=costs)
    return data, pp


def synthetic_env(seed: int = 11, start: str = "2022-01-02", end: str = "2022-10-01"):
    return env_data_from_bars(synthetic_bars(start, end, seed=seed))


def target_act(targets: np.ndarray, data: EnvData):
    """An ``obs -> action`` function that follows precomputed causal targets by bar.

    The bar is found from the simulator row the environment is at, which the act
    function cannot see; so it walks along the span one decision per call."""
    state = {"i": None}

    def make(start: int):
        state["i"] = start

        def act(obs: np.ndarray) -> int:
            t = state["i"]
            state["i"] = t + 1
            return TARGET_TO_ACTION[int(targets[t])]

        return act

    return make


def const_act(target: int):
    action = TARGET_TO_ACTION[target]
    return lambda obs: action


__all__ = ["FLAT", "LONG", "SHORT", "const_act", "env_data_from_bars", "synthetic_env",
           "target_act"]


def planted_bars(start: str = "2021-01-03", end: str = "2022-01-01", seed: int = 5,
                 edge: float = 0.0015, noise: float = 0.0008) -> pd.DataFrame:
    """Synthetic bars with a **planted pattern**: gold rises in the bars that open
    00:00-11:59 UTC and falls in the bars that open 12:00-23:59 UTC. The hour of the
    next bar is known at the close of this one (time inputs), so a working pipeline
    must learn it. The move per bar is about 9x the cost spread, and small enough that the
    0.25% risk sizing still gives at least the minimum lot."""
    from tests.data_helpers import broker_offset_h, market_hours_utc  # noqa: PLC0415

    utc = market_hours_utc(start, end)
    n = len(utc)
    rng = np.random.default_rng(seed)
    sign = np.where(utc.hour < 12, 1.0, -1.0)
    close = 1800.0 * np.exp(np.cumsum(sign * edge + rng.normal(0, noise, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wig = np.abs(rng.normal(0, noise * 0.5, (2, n))) * close
    off = broker_offset_h(utc)
    return pd.DataFrame({
        "time_raw": pd.Series(utc.tz_localize(None) + pd.to_timedelta(off, unit="h"),
                              dtype="datetime64[ns]"),
        "utc_offset_h": pd.Series(off, dtype="Int16"),
        "time_utc": pd.Series(utc, dtype="datetime64[ns, UTC]"),
        "open": open_.round(2), "high": (np.maximum(open_, close) + wig[0]).round(2),
        "low": (np.minimum(open_, close) - wig[1]).round(2), "close": close.round(2),
        "spread_points": pd.array(rng.integers(20, 40, n), dtype="Int64"),
        "tick_volume": pd.array(np.full(n, 100), dtype="Int64"),
    })
