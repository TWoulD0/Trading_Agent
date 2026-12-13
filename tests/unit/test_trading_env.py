"""The M4 trading environment: same accounting as the M3 runner, causal observations,
reward as in plan §9.4, risk rules outside the model, harder world in training, and
the sealed test locked."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from ai_trader.agents.evaluate import run_agent
from ai_trader.benchmarks.rules import ArrayPolicy, ema_cross_targets
from ai_trader.environments.trading_env import (
    ACCOUNT_INPUTS,
    BrakeConfig,
    EnvConfig,
    EnvError,
    RandomizeConfig,
    RewardConfig,
    TradingEnv,
)
from ai_trader.evaluation.runner import run_policy
from ai_trader.evaluation.splits import Span
from ai_trader.features.builder import V1_INPUTS
from tests.agent_helpers import (
    FLAT,
    LONG,
    const_act,
    env_data_from_bars,
    synthetic_env,
    target_act,
)
from tests.feature_helpers import perturb_after, synthetic_bars

LOOSE = BrakeConfig(daily_loss=0.99, spread_ceiling_x=1e9, no_entry_hours_before_break=0.0)


@pytest.fixture(scope="module")
def env_pp():
    return synthetic_env()


def _run_targets(data, span, targets, cfg):
    make = target_act(targets, data)
    return run_agent(make(span.start), data, span, config=cfg)


def test_spaces_and_first_observation(env_pp) -> None:
    data, pp = env_pp
    env = TradingEnv(data, pp.splits.train, EnvConfig(episode_bars=200))
    obs, info = env.reset(seed=3)
    assert env.action_space.n == 3
    assert obs.shape == (len(V1_INPUTS) + len(ACCOUNT_INPUTS),)
    assert obs.dtype == np.float32 and np.isfinite(obs).all()
    assert obs[len(V1_INPUTS)] == 0.0  # starts flat
    assert pp.splits.train.start <= info["start"]


def test_env_matches_the_m3_runner_when_rules_do_not_bind(env_pp) -> None:
    """Same targets through the env and through the M3 runner: same account."""
    data, pp = env_pp
    span = pp.splits.validation
    targets = ema_cross_targets(pp.bars["close"].to_numpy(float), 20, 50)
    ar = _run_targets(data, span, targets, EnvConfig(episode_bars=None, brakes=LOOSE))
    ref = run_policy(ArrayPolicy("ema", targets), data.md, data.spec, span.start, span.end,
                     valid=data.valid, costs=data.costs)
    assert len(ar.run.trades) == len(ref.trades) > 5
    assert ar.run.final_equity == pytest.approx(ref.final_equity, abs=1e-6)
    assert [r.equity for r in ar.run.history] == pytest.approx(
        [r.equity for r in ref.history], abs=1e-6)
    assert ar.overrides["daily_loss"] == ar.overrides["spread"] == 0


def test_reward_is_scaled_log_equity_change_minus_drawdown_penalty(env_pp) -> None:
    data, pp = env_pp
    rng = np.random.default_rng(0)
    for lam in (0.0, 10.0):
        cfg = EnvConfig(episode_bars=300, reward=RewardConfig(scale=100.0, lambda_dd=lam),
                        brakes=LOOSE)
        env = TradingEnv(data, pp.splits.train, cfg)
        env.reset(seed=5)
        e0 = env.sim.history[-1].equity
        total, dd_up, done = 0.0, 0.0, False
        while not done:
            before = env.sim.history[-1]
            _, r, term, trunc, info = env.step(int(rng.integers(0, 3)))
            after = env.sim.history[-1]
            dd = (after.peak_equity - info["equity"]) / after.peak_equity
            dd_up += max(0.0, dd - before.drawdown)
            total += r
            done = term or trunc
        final = env.final_equity
        assert env.sim.position is None or env.sim.history[-1].events  # ends flat if it can
        assert total == pytest.approx(100.0 * math.log(final / e0) - lam * dd_up, abs=1e-9)


def test_flat_agent_earns_exactly_zero(env_pp) -> None:
    data, pp = env_pp
    ar = run_agent(const_act(FLAT), data, pp.splits.validation)
    assert ar.run.final_equity == ar.run.initial_balance
    assert ar.run.trades == []


def test_episodes_stay_inside_train_and_end_flat(env_pp) -> None:
    data, pp = env_pp
    tr = pp.splits.train
    env = TradingEnv(data, tr, EnvConfig(episode_bars=120))
    for seed in range(15):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, term, trunc, _ = env.step(1)  # always long
            done = term or trunc
        rows = [r.index for r in env.sim.history]
        assert tr.start <= rows[0] and rows[-1] < tr.end
        assert len(rows) == 121
        last = env.sim.history[-1]
        assert last.position == FLAT or any(e.startswith("hold:") for e in last.events)


def test_sealed_test_is_refused(env_pp) -> None:
    data, pp = env_pp
    test = pp.splits.test
    with pytest.raises(EnvError, match="sealed test"):
        TradingEnv(data, test, EnvConfig(episode_bars=None))
    reach = Span("x", pp.splits.validation.start, test.start + 1, "", "")
    with pytest.raises(EnvError, match="sealed test"):
        TradingEnv(data, reach, EnvConfig(episode_bars=None))


def test_observations_never_use_future_bars() -> None:
    bars = synthetic_bars("2022-01-02", "2022-10-01", seed=11)
    data_a, pp = env_data_from_bars(bars)
    span = pp.splits.validation
    cut = span.start + 200
    data_b, _ = env_data_from_bars(perturb_after(bars, cut), scaler=None)
    # same TRAIN rows -> same scaler; replaced bars are after TRAIN
    assert cut > pp.splits.train.end

    def collect(data):
        env = TradingEnv(data, span, EnvConfig(episode_bars=None))
        obs, _ = env.reset(seed=0)
        out = [obs]
        rng = np.random.default_rng(1)
        for _ in range(cut - span.start):
            obs, *_ = env.step(int(rng.integers(0, 3)))
            out.append(obs)
        return np.array(out)

    np.testing.assert_array_equal(collect(data_a), collect(data_b))


def test_daily_loss_brake_forces_flat_until_next_day(env_pp) -> None:
    data, pp = env_pp
    brake = 1e-4
    cfg = EnvConfig(episode_bars=None, brakes=replace(LOOSE, daily_loss=brake))
    ar = run_agent(const_act(LONG), data, pp.splits.validation, config=cfg)
    assert ar.overrides["daily_loss"] > 0
    hist = ar.run.history
    day_start, tripped, day = hist[0].equity, False, data.day[hist[0].index]
    checked = 0
    for k in range(len(hist) - 1):
        t = hist[k].index
        if data.day[t] != day:
            day, day_start, tripped = data.day[t], hist[k].equity, False
        if hist[k].equity <= day_start * (1 - brake):
            tripped = True
        if tripped:
            assert hist[k + 1].position == FLAT or any(
                e.startswith("hold:") for e in hist[k + 1].events)
            checked += 1
    assert checked > 0


def test_spread_and_daily_break_rules_block_new_entries(env_pp) -> None:
    data, pp = env_pp
    va = pp.splits.validation
    no_entries = EnvConfig(episode_bars=None,
                           brakes=replace(LOOSE, no_entry_hours_before_break=24.0))
    ar = run_agent(const_act(LONG), data, va, config=no_entries)
    assert ar.run.trades == [] and ar.overrides["near_break"] > 0
    tight = EnvConfig(episode_bars=None, brakes=replace(LOOSE, spread_ceiling_x=1.0001))
    ar2 = run_agent(const_act(LONG), data, va, config=tight)
    assert ar2.overrides["spread"] > 0
    for tr in ar2.run.trades:
        t = tr.entry_index - 1
        assert data.md.spread_points[t] <= 1.0001 * data.spread_normal[t]


def test_harder_world_randomizes_costs_and_delays(env_pp) -> None:
    data, pp = env_pp
    rz = RandomizeConfig()
    env = TradingEnv(data, pp.splits.train, EnvConfig(episode_bars=100), randomize=rz)
    factors = []
    for seed in range(20):
        env.reset(seed=seed)
        f = env.episode_costs["spread_factor"]
        assert 0.8 <= f <= 2.0
        assert 0.0 <= env.episode_costs["slippage_points"] <= 2 * data.costs.slippage_points
        factors.append(f)
    assert len(set(factors)) == 20
    env.reset(seed=1)
    np.testing.assert_allclose(env.sim.data.spread_points,
                               data.md.spread_points * env.episode_costs["spread_factor"])
    # observation noise is small
    o1, _ = env.reset(seed=2)
    x = data.obs_market[env.sim.history[-1].index]
    assert 0 < np.abs(o1[: len(x)] - x).max() < 0.5
    # a 100% delay means the fill uses the previous choice
    delayed = TradingEnv(data, pp.splits.train, EnvConfig(episode_bars=100, brakes=LOOSE),
                         randomize=replace(rz, delay_prob=1.0))
    delayed.reset(seed=0)
    delayed.step(1)
    assert delayed.sim.history[-1].position == FLAT


def test_validation_runs_are_deterministic(env_pp) -> None:
    data, pp = env_pp
    rng = np.random.default_rng(4)
    acts = rng.integers(0, 3, pp.splits.validation.rows)
    it1, it2 = iter(acts), iter(acts)
    a = run_agent(lambda o: int(next(it1)), data, pp.splits.validation)
    b = run_agent(lambda o: int(next(it2)), data, pp.splits.validation)
    assert a.run.final_equity == b.run.final_equity


def test_bad_action_and_bad_configs_fail_closed(env_pp) -> None:
    data, pp = env_pp
    env = TradingEnv(data, pp.splits.train, EnvConfig(episode_bars=50))
    with pytest.raises(EnvError):
        env.step(0)
    env.reset(seed=0)
    with pytest.raises(EnvError):
        env.step(3)
    with pytest.raises(EnvError):
        BrakeConfig(daily_loss=0.0)
    with pytest.raises(EnvError):
        RandomizeConfig(delay_prob=2.0)
    with pytest.raises(EnvError, match="too short"):
        TradingEnv(data, pp.splits.validation, EnvConfig(episode_bars=10**6))
