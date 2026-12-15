"""The M5c automatic search end to end **without PyTorch**: scripted rules stand in for
PPO. Checks the fixed plan, the trial log and budget, the screen with the Deflated Sharpe
Ratio, resume after a stop or a crash, the automatic walk-forward, the finalist stop, and
that the sealed test is never opened. It is **not** a PPO test."""

from __future__ import annotations

import inspect
import itertools
import json
from dataclasses import replace

import numpy as np
import pytest

from ai_trader.agents import m5, search
from ai_trader.agents.presets import M5_PRESETS
from ai_trader.evaluation import gates
from ai_trader.evaluation.metrics import deflated_sharpe
from ai_trader.evaluation.report import build_report
from ai_trader.evaluation.trials import TrialLog
from tests.agent_helpers import SMALL_CFG
from tests.feature_helpers import synthetic_bars
from tests.regression.test_ppo_experiment_plumbing import scripted_trainer
from tests.sim_helpers import xm_spec

PLAN_HASH_GOLD = "1cf05515e68c1818"  # pre-registered plan (D-116); a change is a new search


# ----- the plan -----------------------------------------------------------------------
def test_plan_is_fixed_complete_and_skips_the_m5_presets() -> None:
    plan = search.search_plan("GOLD")
    assert search.plan_hash(plan) == PLAN_HASH_GOLD
    assert search.plan_hash(search.search_plan("GOLD")) == PLAN_HASH_GOLD  # same order
    assert len({s.name for s in plan}) == len(plan) == 4 * 3 * 3 * 2 * 2 - 3
    keys = {(s.decision_every, s.trade_cost_penalty, s.inputs, s.ent_coef, s.net_arch)
            for s in plan}
    for p in M5_PRESETS.values():
        assert (p.env.decision_every, p.env.reward.trade_cost_penalty, "all", 0.005,
                (128, 128)) not in keys
    grid = set(itertools.product(search.DECISION_STEPS, search.COST_PENALTIES,
                                 search.INPUT_SETS, search.ENT_COEFS, search.NET_ARCHS))
    assert keys <= grid and len(grid - keys) == 3
    assert all(s.name.startswith("s1-gold-") for s in plan)
    assert {s.name for s in search.search_plan("EURUSD")}.isdisjoint({s.name for s in plan})


def test_setup_configs_follow_the_m5_step_schedule() -> None:
    s = next(x for x in search.search_plan("GOLD") if x.decision_every == 24)
    ppo, env = s.ppo(), s.env()
    assert (ppo.total_timesteps, ppo.eval_every, ppo.min_steps) == search.DECISION_STEPS[24]
    assert ppo.patience == search.PATIENCE and ppo.net_arch == s.net_arch
    assert env.decision_every == 24 and env.reward.trade_cost_penalty == s.trade_cost_penalty
    assert set(search.INPUT_SETS["mktctx"]) < set(search.INPUT_SETS["nosmc"]) < \
        set(search.INPUT_SETS["all"])
    assert not any(c.startswith("smc_") or c.startswith("h4_smc")
                   for c in search.INPUT_SETS["nosmc"])
    assert s.env(fixture=True).episode_bars == search.FIXTURE_EPISODE_BARS


# ----- the screen ---------------------------------------------------------------------
def _report(sharpe=1.2, net=500.0, trades=150, g6=100.0, best_bench=0.3):
    return {"ensemble": {"validation": {"sharpe": sharpe, "net_profit": net,
                                        "trades": trades, "max_drawdown": 0.05},
                         "stress_validation": {"g6_spread1.5_slip+10": {"net_profit": g6}}},
            "benchmarks_validation": {"best_active_sharpe": best_bench}}


def test_screen_needs_every_check_and_fails_on_missing_evidence() -> None:
    assert search.search_screen(_report(), 0.97, 100)["passed"]
    for bad in (dict(sharpe=0.6), dict(net=-1.0), dict(trades=99), dict(g6=-5.0),
                dict(best_bench=1.5)):
        assert not search.search_screen(_report(**bad), 0.97, 100)["passed"], bad
    assert not search.search_screen(_report(), 0.94, 100)["passed"]
    assert not search.search_screen(_report(), None, 100)["passed"]
    assert not search.search_screen({"ensemble": None}, 0.99, 100)["passed"]


def test_screen_floor_and_dsr_get_harder_with_more_trials() -> None:
    assert search.search_screen(_report(sharpe=0.75), 0.99, 300)["passed"]
    over = search.search_screen(_report(sharpe=0.75), 0.99, 301)
    assert not over["passed"] and over["sharpe_floor"] == pytest.approx(0.8)
    rets = np.random.default_rng(3).normal(0.0008, 0.01, 560)
    few = deflated_sharpe(rets, 10, 0.003)["dsr"]
    many = deflated_sharpe(rets, 300, 0.003)["dsr"]
    assert many < few


def test_walk_forward_pass_rule() -> None:
    ok = {"wf_sharpe_all_folds": 0.4, "buy_hold_wf_sharpe": 0.1, "profitable_folds": 0.6}
    assert search.walk_forward_passes(ok)["passed"]
    assert not search.walk_forward_passes(ok | {"wf_sharpe_all_folds": 0.05,
                                                "buy_hold_wf_sharpe": 0.1})["passed"]
    assert not search.walk_forward_passes(ok | {"profitable_folds": 0.5})["passed"]
    assert not search.walk_forward_passes(ok | {"wf_sharpe_all_folds": -0.1,
                                                "buy_hold_wf_sharpe": -0.5})["passed"]


# ----- the runner ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("search_world")
    bars = synthetic_bars("2022-01-02", "2022-10-01", seed=11)
    bench = build_report(bars, xm_spec(), tmp / "m3", cfg=SMALL_CFG, source="syn")
    plan = [s for s in search.search_plan("GOLD") if s.decision_every in (1, 4)][:3]
    return {"bars": bars, "bench": bench, "plan": plan}


def _run(world, tmp, **kw):
    log = kw.pop("log", None) or TrialLog(tmp / "trials.jsonl")
    state = search.run_search(world["bars"], xm_spec(), symbol="GOLD",
                              state_dir=tmp / "state", art_dir=tmp / "art", trial_log=log,
                              bench=world["bench"], report_cfg=SMALL_CFG, source="syn",
                              fixture=True, plan=kw.pop("plan", world["plan"]),
                              trainer=kw.pop("trainer", scripted_trainer), **kw)
    return state, log


def _no_lock(tmp) -> None:
    assert not list(tmp.rglob(m5.LOCK_FILE)), "the sealed test lock must never appear"


def test_search_runs_the_plan_logs_every_trial_and_never_opens_the_test(world, tmp_path):
    state, log = _run(world, tmp_path)
    assert state["last_stop"]["reason"] == "plan_done"
    assert "NO EDGE FOUND" in state["last_stop"]["detail"]
    assert state["finalist"] is None and state["sealed_test_used"] is False
    assert log.count() == 3 * 6
    kinds = [r["kind"] for r in log.read()]
    assert kinds.count("ppo") == 15 and kinds.count("ppo-ensemble") == 3
    for s in world["plan"]:
        e = state["setups"][s.name]
        assert e["status"] == "done" and e["result"] in ("screen fail", "walk-forward fail")
        assert e["dsr"] is not None and 0.0 <= e["dsr"] <= 1.0
        rep = json.loads((tmp_path / "state" / "runs" / s.name / "ppo_report.json")
                         .read_text(encoding="utf-8"))
        assert rep["sealed_test_used"] is False
        assert tuple(rep["config"]["input_names"]) == search.INPUT_SETS[s.inputs]
        assert rep["config"]["env"]["decision_every"] == s.decision_every
    md = (tmp_path / "state" / search.REPORT_FILE).read_text(encoding="utf-8")
    assert "NO EDGE FOUND" in md and "SEALED TEST **not used**" in md
    assert "18 of 300" in md
    _no_lock(tmp_path)


def test_search_resumes_after_a_stop_without_counting_trials_twice(world, tmp_path):
    state, log = _run(world, tmp_path, limits=search.Limits(max_setups=1))
    assert state["last_stop"]["reason"] == "setup_limit"
    assert [v["status"] for v in state["setups"].values()] == ["done", "pending", "pending"]
    assert log.count() == 6
    (tmp_path / "state" / search.STOP_FILE).write_text("stop", encoding="utf-8")
    state, log = _run(world, tmp_path, log=log)
    assert state["last_stop"]["reason"] == "stop_file"
    assert not (tmp_path / "state" / search.STOP_FILE).exists()
    assert log.count() == 6
    state, log = _run(world, tmp_path, log=log)
    assert state["last_stop"]["reason"] == "plan_done" and log.count() == 18


def test_time_limit_stops_between_setups(world, tmp_path):
    ticks = iter([0.0, 0.0, 7200.0, 7200.0])
    state, log = _run(world, tmp_path, limits=search.Limits(max_hours=1.0),
                      clock=lambda: next(ticks))
    assert state["last_stop"]["reason"] == "time_limit"
    assert sum(v["status"] == "done" for v in state["setups"].values()) == 1


def test_a_crash_is_recorded_raised_and_the_setup_runs_again(world, tmp_path):
    def broken(data, train, validation, *, seed, out_dir, cfg):
        if seed == 2:
            raise RuntimeError("power cut")
        return scripted_trainer(data, train, validation, seed=seed, out_dir=out_dir, cfg=cfg)

    with pytest.raises(RuntimeError, match="power cut"):
        _run(world, tmp_path, trainer=broken)
    state = search.read_state(tmp_path / "state")
    first = world["plan"][0].name
    assert state["setups"][first]["status"] == "failed"
    assert state["last_stop"]["reason"] == "error"
    log = TrialLog(tmp_path / "trials.jsonl")
    assert log.count() == 2  # seeds 0 and 1 were logged before the crash
    state, log = _run(world, tmp_path, log=log)
    assert state["setups"][first]["status"] == "done"
    assert log.count() == 18  # seeds 0 and 1 are not counted twice


def test_budget_stops_before_training_and_never_goes_over(world, tmp_path):
    log = TrialLog(tmp_path / "trials.jsonl")
    th = replace(gates.GateThresholds(), trial_budget=11)
    state, log = _run(world, tmp_path, log=log, th=th)
    assert state["last_stop"]["reason"] == "budget"
    assert "owner decision" in state["last_stop"]["detail"]
    assert log.count() == 6 <= th.trial_budget
    assert [v["status"] for v in state["setups"].values()] == ["done", "pending", "pending"]
    md = (tmp_path / "state" / search.REPORT_FILE).read_text(encoding="utf-8")
    assert "NO EDGE FOUND in the setups the trial budget allowed" in md


def test_a_changed_plan_or_other_data_is_refused(world, tmp_path):
    _run(world, tmp_path, limits=search.Limits(max_setups=1))
    with pytest.raises(search.SearchError, match="another plan"):
        _run(world, tmp_path, plan=world["plan"][:2])
    other = synthetic_bars("2022-01-02", "2022-10-01", seed=12)
    with pytest.raises(search.SearchError, match="benchmark report data id"):
        search.run_search(other, xm_spec(), symbol="GOLD", state_dir=tmp_path / "state",
                          art_dir=tmp_path / "art", trial_log=TrialLog(tmp_path / "t.jsonl"),
                          bench=world["bench"], report_cfg=SMALL_CFG, plan=world["plan"],
                          trainer=scripted_trainer)


def test_a_passing_setup_gets_walk_forward_then_the_search_stops_as_finalist(
        world, tmp_path, monkeypatch):
    calls = []

    def fixed_trainer(data, train, *, seed, out_file, steps, env_cfg, randomize, ppo):
        calls.append((train.end, data.forbid_from, env_cfg.decision_every))
        idx = data.input_names.index("ema50_dist")
        return lambda obs: 1 if obs[idx] > 0 else 2

    def no_final(*a, **k):
        raise AssertionError("the search must never call the sealed test")

    monkeypatch.setattr(m5, "final_test", no_final)
    monkeypatch.setattr(search, "search_screen",
                        lambda rep, dsr, n, th=None: {"passed": True, "checks": {"x": True}})
    monkeypatch.setattr(search, "walk_forward_passes",
                        lambda wf, th=None: {"passed": True, "checks": {"x": True}})
    state, log = _run(world, tmp_path, wf_trainer=fixed_trainer)
    first = world["plan"][0]
    assert state["last_stop"]["reason"] == "finalist"
    assert state["finalist"]["setup"] == first.name
    assert "NOT opened" in state["finalist"]["sealed_test"]
    assert state["setups"][first.name]["result"] == "FINALIST"
    assert state["setups"][world["plan"][1].name]["status"] == "pending"
    n_folds = len(world["bench"]["folds"])
    assert len(calls) == 5 * n_folds
    test_start = min(c[1] for c in calls)
    assert all(c[0] <= test_start for c in calls)
    assert {c[2] for c in calls} == {first.decision_every}
    assert (tmp_path / "state" / "runs" / first.name / "walk_forward.json").is_file()
    assert log.count() == 6  # walk-forward adds no trials
    again, _ = _run(world, tmp_path, log=log)
    assert again["last_stop"]["reason"] == "finalist" and log.count() == 6
    _no_lock(tmp_path)


def test_search_code_has_no_path_to_the_sealed_test() -> None:
    src = inspect.getsource(search)
    for name in ("final_test", "_write_lock", "splits.test", "LOCK_FILE"):
        assert name not in src, name
