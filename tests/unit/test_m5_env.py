"""M5 environment options: the trading-cost penalty in the reward and the decision
interval (D-069). The account itself must not change: costs are charged once."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.agents.evaluate import run_agent
from ai_trader.environments.trading_env import (
    BrakeConfig,
    EnvConfig,
    EnvError,
    RewardConfig,
    TradingEnv,
)
from tests.agent_helpers import LONG, const_act, synthetic_env

LOOSE = BrakeConfig(daily_loss=0.99, spread_ceiling_x=1e9, no_entry_hours_before_break=0.0)


@pytest.fixture(scope="module")
def env_pp():
    return synthetic_env()


def _episode(data, span, cfg, actions, seed=5):
    env = TradingEnv(data, span, cfg)
    env.reset(seed=seed)
    rewards, costs, equities = [], [], []
    for a in actions:
        c0 = env._trading_costs()
        e0 = env.sim.history[-1].equity
        _, r, term, trunc, info = env.step(int(a))
        rewards.append(r)
        costs.append((env._trading_costs() - c0, e0))
        equities.append(info["equity"])
        if term or trunc:
            break
    return env, np.array(rewards), costs, np.array(equities)


def test_trade_cost_penalty_counts_costs_again_in_the_reward_only(env_pp) -> None:
    data, pp = env_pp
    acts = np.random.default_rng(1).integers(0, 3, 400)
    base = EnvConfig(episode_bars=300, brakes=LOOSE)
    pen = EnvConfig(episode_bars=300, brakes=LOOSE,
                    reward=RewardConfig(trade_cost_penalty=1.5))
    e1, r1, _, eq1 = _episode(data, pp.splits.train, base, acts)
    e2, r2, costs, eq2 = _episode(data, pp.splits.train, pen, acts)
    assert np.array_equal(eq1, eq2)  # the account is the same: costs charged once
    assert e1.final_equity == e2.final_equity
    extra = np.array([100.0 * 1.5 * c / e for c, e in costs])
    assert extra.sum() > 0
    assert r2 == pytest.approx(r1 - extra, abs=1e-9)


def test_decision_interval_holds_the_choice_for_k_bars(env_pp) -> None:
    data, pp = env_pp
    k = 4
    acts = np.random.default_rng(2).integers(0, 3, 100)
    every = EnvConfig(episode_bars=200, brakes=LOOSE, decision_every=k)
    one = EnvConfig(episode_bars=200, brakes=LOOSE)
    env_k, r_k, _, _ = _episode(data, pp.splits.train, every, acts)
    env_1, r_1, _, _ = _episode(data, pp.splits.train, one, np.repeat(acts, k))
    assert len(r_k) == 50 and len(r_1) == 200
    assert [h.index for h in env_k.sim.history] == [h.index for h in env_1.sim.history]
    assert env_k.final_equity == pytest.approx(env_1.final_equity, abs=1e-9)
    assert r_k == pytest.approx(r_1.reshape(-1, k).sum(axis=1), abs=1e-9)
    # one step is k bars
    assert len(env_k.sim.history) == 201


def test_decision_interval_in_evaluation_runs(env_pp) -> None:
    data, pp = env_pp
    span = pp.splits.validation
    ar1 = run_agent(const_act(LONG), data, span, config=EnvConfig(brakes=LOOSE))
    ar4 = run_agent(const_act(LONG), data, span,
                    config=EnvConfig(brakes=LOOSE, decision_every=4))
    assert len(ar4.actions) == math.ceil(len(ar1.actions) / 4)
    assert ar4.run.final_equity == pytest.approx(ar1.run.final_equity, abs=1e-9)


def test_bad_m5_settings_fail_closed() -> None:
    with pytest.raises(EnvError):
        EnvConfig(decision_every=0)
    with pytest.raises(EnvError):
        RewardConfig(trade_cost_penalty=-1.0)
    with pytest.raises(EnvError):
        RewardConfig(scale=0.0)
