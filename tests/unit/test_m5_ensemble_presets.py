"""M5 majority-vote ensemble and the fixed preset list (D-070, D-072)."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from ai_trader.agents.ensemble import ensemble_act, majority_action
from ai_trader.agents.experiment import validation_screen
from ai_trader.agents.presets import M5_PRESETS, get_preset
from ai_trader.cli import train_cmd
from ai_trader.evaluation.report import ReportConfig


@pytest.mark.parametrize(("votes", "want"), [
    ([1, 1, 1, 2, 0], 1), ([2, 2, 2, 1, 1], 2), ([1, 1, 2, 2, 0], 0),
    ([1, 1, 0, 2, 2], 0), ([0, 0, 0, 1, 1], 0), ([1, 1, 2], 1), ([1, 2, 0], 0),
])
def test_majority_or_flat(votes, want) -> None:
    assert majority_action(votes) == want


def test_bad_votes_and_small_ensembles_fail_closed() -> None:
    with pytest.raises(ValueError):
        majority_action([])
    with pytest.raises(ValueError):
        majority_action([1, 3, 1])
    with pytest.raises(ValueError):
        ensemble_act([lambda o: 1, lambda o: 1])


def test_ensemble_asks_every_member() -> None:
    calls = []

    def member(a):
        def act(obs):
            calls.append(a)
            return a
        return act

    ea = ensemble_act([member(1), member(1), member(2), member(1), member(0)])
    assert ea(np.zeros(3)) == 1 and sorted(calls) == [0, 1, 1, 1, 2]


def test_presets_are_the_pre_registered_list() -> None:
    assert list(M5_PRESETS) == ["m5-a-cost", "m5-b-every4", "m5-c-every12"]
    for p in M5_PRESETS.values():
        assert p.env.reward.trade_cost_penalty == 1.0
        assert p.ppo.patience == 10 and p.ppo.min_steps > 0
    assert [p.env.decision_every for p in M5_PRESETS.values()] == [1, 4, 12]
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset("m5-z")


def _args(**kw):
    base = {"preset": "m5-b-every4", "fixture": False, "seeds": [0, 1, 2, 3, 4],
            "timesteps": None, "n_envs": None, "eval_every": None, "patience": None,
            "name": "ppo-v1", "no_importance": False}
    return argparse.Namespace(**(base | kw))


def test_cli_preset_cannot_be_changed() -> None:
    cfg = train_cmd._experiment_config(_args(), ReportConfig())
    assert cfg.name == "m5-b-every4" and cfg.env.decision_every == 4
    assert cfg.ppo == M5_PRESETS["m5-b-every4"].ppo
    for bad in ({"timesteps": 10}, {"patience": 2}, {"seeds": [0, 1]},
                {"name": "other"}):
        with pytest.raises(train_cmd.TrainError):
            train_cmd._experiment_config(_args(**bad), ReportConfig())
    fx = train_cmd._experiment_config(_args(fixture=True), ReportConfig())
    assert fx.env.decision_every == 4 and fx.env.episode_bars == train_cmd.FIXTURE_EPISODE_BARS


def _ens(sharpe, net, g6):
    return {"validation": {"sharpe": sharpe, "net_profit": net},
            "stress_validation": {"base": {"net_profit": net},
                                  "g6_spread1.5_slip+10": {"net_profit": g6}}}


def test_validation_screen_rules() -> None:
    assert validation_screen(_ens(0.9, 500.0, 100.0), 0.51)["passed"] is True
    assert validation_screen(_ens(0.69, 500.0, 100.0), 0.51)["passed"] is False
    assert validation_screen(_ens(0.9, 500.0, 100.0), 0.95)["passed"] is False
    assert validation_screen(_ens(0.9, 500.0, -1.0), 0.51)["passed"] is False
    assert validation_screen(_ens(0.9, -5.0, 100.0), 0.51)["passed"] is False
    assert validation_screen(None, 0.51)["passed"] is False  # missing evidence fails
    assert validation_screen(_ens(0.9, 500.0, 100.0), None)["passed"] is False
