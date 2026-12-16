"""Cost and timing stress tests (plan §11, gate G6).

The policy's decisions are the same; only the costs or the fill timing get worse.
``G6_CASE`` is the gate case: spread x1.5 plus 10 points of extra slippage per fill
(15 points in total with the default 5).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ai_trader.environments.market_data import CostConfig, MarketData
from ai_trader.environments.specs import SymbolSpec
from ai_trader.evaluation.metrics import run_metrics
from ai_trader.evaluation.runner import Policy, run_policy


@dataclass(frozen=True)
class StressCase:
    name: str
    spread_stress: float = 1.0
    extra_slippage_points: float = 0.0
    delay_bars: int = 0


BASE_CASE = StressCase("base")
G6_CASE = StressCase("g6_spread1.5_slip+10", spread_stress=1.5, extra_slippage_points=10.0)
STRESS_CASES: tuple[StressCase, ...] = (
    BASE_CASE,
    G6_CASE,
    StressCase("spread_x2", spread_stress=2.0),
    StressCase("slippage_x3", extra_slippage_points=10.0),
    StressCase("delay_1_bar", delay_bars=1),
)


DEFAULT_SLIPPAGE_POINTS = 5.0


def stressed_costs(base: CostConfig, case: StressCase) -> CostConfig:
    """The stress case on top of ``base``. A symbol with a bigger base slippage gets a
    bigger extra slippage in the same ratio (D-146); the extra is never made smaller."""
    scale = max(1.0, base.slippage_points / DEFAULT_SLIPPAGE_POINTS)
    return replace(base, spread_stress=base.spread_stress * case.spread_stress,
                   slippage_points=base.slippage_points + scale * case.extra_slippage_points)


def run_stress(policy_factory: Callable[[], Policy], make_md: Callable[[CostConfig], MarketData],
               spec: SymbolSpec, start: int, end: int, *, base_costs: CostConfig,
               valid: np.ndarray | None = None,
               cases: tuple[StressCase, ...] = STRESS_CASES) -> dict[str, dict[str, Any]]:
    """Metrics per stress case. A fresh policy object per case (policies keep state)."""
    out: dict[str, dict[str, Any]] = {}
    cache: dict[CostConfig, MarketData] = {}
    for case in cases:
        costs = stressed_costs(base_costs, case)
        if costs not in cache:
            cache[costs] = make_md(costs)
        run = run_policy(policy_factory(), cache[costs], spec, start, end, valid=valid,
                         costs=costs, delay_bars=case.delay_bars)
        m = run_metrics(run)
        out[case.name] = {k: m[k] for k in ("net_profit", "sharpe", "max_drawdown",
                                            "trades")} | {"costs_total": m["costs"]["total"]}
    return out
