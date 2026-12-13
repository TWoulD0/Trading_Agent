"""Run an agent (any ``obs -> action`` function) over one span with realistic costs.

Used for validation during training, the 5-seed validation report and the stress
tests. The run uses the trading environment with ``randomize=None`` (deterministic,
realistic costs) and one episode over the whole span, so the agent sees the same
risk rules as in training. Spans that reach the sealed test are refused by the
environment.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.environments.trading_env import EnvConfig, EnvData, TradingEnv
from ai_trader.evaluation.metrics import run_metrics
from ai_trader.evaluation.runner import RunResult
from ai_trader.evaluation.splits import Span
from ai_trader.evaluation.stress import STRESS_CASES, StressCase, stressed_costs

logger = logging.getLogger(__name__)

ActFn = Callable[[np.ndarray], int]


@dataclass
class AgentRun:
    run: RunResult
    actions: np.ndarray  # action chosen at each decision (before the risk rules)
    overrides: dict[str, int]  # risk-rule overrides by kind


def run_agent(act: ActFn, data: EnvData, span: Span, *, name: str = "agent",
              config: EnvConfig | None = None, delay_bars: int = 0) -> AgentRun:
    """One deterministic pass over ``span``."""
    cfg = config or EnvConfig()
    env = TradingEnv(data, span, EnvConfig(episode_bars=None, reward=cfg.reward,
                                           brakes=cfg.brakes),
                     randomize=None, delay_bars=delay_bars)
    obs, _ = env.reset(seed=0)
    actions: list[int] = []
    done = False
    while not done:
        a = int(act(obs))
        actions.append(a)
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc
    return AgentRun(env.run_result(name), np.asarray(actions, dtype=int), dict(env.overrides))


def evaluate_span(act: ActFn, data: EnvData, span: Span, *, name: str = "agent",
                  config: EnvConfig | None = None,
                  regimes: pd.DataFrame | None = None) -> dict[str, Any]:
    ar = run_agent(act, data, span, name=name, config=config)
    m = run_metrics(ar.run, regimes)
    m["overrides"] = ar.overrides
    return {"metrics": m, "run": ar.run, "actions": ar.actions}


def stress_agent(act: ActFn, data: EnvData, span: Span, *, config: EnvConfig | None = None,
                 cases: tuple[StressCase, ...] = STRESS_CASES) -> dict[str, dict[str, Any]]:
    """The M3 stress cases for an agent (same cost changes as for the benchmarks)."""
    out: dict[str, dict[str, Any]] = {}
    for case in cases:
        costs = stressed_costs(data.costs, case)
        d = data if costs == data.costs else data.with_costs(costs)
        m = run_metrics(run_agent(act, d, span, name=case.name, config=config,
                                  delay_bars=case.delay_bars).run)
        out[case.name] = {k: m[k] for k in ("net_profit", "sharpe", "max_drawdown",
                                            "trades")} | {"costs_total": m["costs"]["total"]}
    return out
