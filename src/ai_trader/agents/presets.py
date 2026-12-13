"""The fixed M5 experiment list (plan §9.7). Written down in ``docs/M5_PLAN.md`` before
any M5 result; changing a preset after its run would be a new trial with a new name.

Every preset is 5 seeds (5 trials) plus its 5-seed majority ensemble (1 trial).

- ``m5-a-cost``: trading costs count twice in the reward (``trade_cost_penalty = 1``)
  and longer patience (no early stop before 500k steps, patience 10). Answers M4 R-030
  (stopped too early) and R-031 (overtrading).
- ``m5-b-every4``: as A, and the agent decides only every 4 bars (4 hours). At most 1M
  decisions (4M bars), checks every 50k decisions.
- ``m5-c-every12``: as A, and the agent decides only every 12 bars. At most 500k
  decisions (6M bars), checks every 25k decisions.

Gamma stays 0.99 per decision, so a longer interval also looks further ahead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ai_trader.agents.config import PPOConfig
from ai_trader.environments.trading_env import EnvConfig, RewardConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Preset:
    name: str
    env: EnvConfig
    ppo: PPOConfig
    idea: str


_COST = RewardConfig(trade_cost_penalty=1.0)

M5_PRESETS: dict[str, Preset] = {
    p.name: p for p in (
        Preset("m5-a-cost", EnvConfig(reward=_COST),
               PPOConfig(total_timesteps=2_000_000, eval_every=100_000, patience=10,
                         min_steps=500_000),
               "costs count twice in the reward; longer patience"),
        Preset("m5-b-every4", EnvConfig(reward=_COST, decision_every=4),
               PPOConfig(total_timesteps=1_000_000, eval_every=50_000, patience=10,
                         min_steps=250_000),
               "as A; decide every 4 bars"),
        Preset("m5-c-every12", EnvConfig(reward=_COST, decision_every=12),
               PPOConfig(total_timesteps=500_000, eval_every=25_000, patience=10,
                         min_steps=125_000),
               "as A; decide every 12 bars"),
    )
}


def get_preset(name: str) -> Preset:
    if name not in M5_PRESETS:
        logger.error("unknown preset %r (known: %s)", name, ", ".join(M5_PRESETS))
        raise ValueError(f"unknown preset {name!r}; known: {', '.join(M5_PRESETS)}")
    return M5_PRESETS[name]
