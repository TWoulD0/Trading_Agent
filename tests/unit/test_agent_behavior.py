"""Behavior checks (plan §9.8) flag the failure patterns of plan §9.5."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ai_trader.agents.behavior import (
    behavior_report,
    extreme_trades,
    group_importance,
    seed_agreement,
)
from ai_trader.agents.evaluate import run_agent
from ai_trader.environments.trading_env import BrakeConfig, EnvConfig
from ai_trader.features.builder import V1_GROUPS
from tests.agent_helpers import FLAT, LONG, SHORT, const_act, synthetic_env

LOOSE = EnvConfig(episode_bars=None, brakes=BrakeConfig(daily_loss=0.99,
                                                        spread_ceiling_x=1e9,
                                                        no_entry_hours_before_break=0.0))


@pytest.fixture(scope="module")
def env_pp():
    return synthetic_env()


def _report(data, pp, act):
    ar = run_agent(act, data, pp.splits.validation, config=LOOSE)
    return ar, behavior_report(ar.run, ar.actions, pp.inputs.frame, pp.bars)


def test_always_flat_long_short_are_flagged(env_pp) -> None:
    data, pp = env_pp
    assert "always_flat" in _report(data, pp, const_act(FLAT))[1]["warnings"]
    assert "always_long" in _report(data, pp, const_act(LONG))[1]["warnings"]
    assert "always_short" in _report(data, pp, const_act(SHORT))[1]["warnings"]


def test_flip_flop_is_flagged_and_report_is_complete(env_pp) -> None:
    data, pp = env_pp
    cyc = itertools.cycle([1, 2])
    ar, rep = _report(data, pp, lambda o: next(cyc))
    assert "flip_flop" in rep["warnings"]
    assert rep["holding_bars_median"] <= 2
    for key in ("pnl_by_session", "pnl_by_weekday", "pnl_by_gold_month", "action_share",
                "entry_rate_wide_spread", "trades_less_when_spread_wide"):
        assert key in rep
    total = sum(rep["pnl_by_weekday"].values())
    assert total == pytest.approx(ar.run.history[-1].equity - ar.run.initial_balance)
    ext = extreme_trades(ar.run, pp.inputs.frame, pp.bars, n=3)
    assert len(ext["best"]) == len(ext["worst"]) == 3
    assert ext["best"][0]["net_pnl"] >= ext["worst"][0]["net_pnl"]
    assert "smc_structure" in ext["best"][0]["inputs"]


def test_seed_agreement() -> None:
    a = np.array([0, 1, 2, 1])
    out = seed_agreement([a, a.copy(), np.array([0, 1, 0, 0])])
    assert out["0-1"] == 1.0 and out["0-2"] == 0.5
    assert out["mean"] == pytest.approx((1 + 0.5 + 0.5) / 3)


def test_group_importance_is_zero_for_an_agent_that_ignores_inputs(env_pp) -> None:
    data, pp = env_pp
    imp = group_importance(const_act(LONG), data, pp.splits.validation, V1_GROUPS,
                           config=LOOSE)
    assert set(imp) == set(V1_GROUPS)
    assert all(v["sharpe_drop"] == 0.0 for v in imp.values())
    # an agent that reads the trend inputs does depend on them
    idx = data.input_names.index("ema50_dist")
    imp2 = group_importance(lambda o: 1 if o[idx] > 0 else 2, data, pp.splits.validation,
                            {"market": V1_GROUPS["market"]}, config=LOOSE)
    assert imp2["market"]["net_profit_drop"] != 0.0
