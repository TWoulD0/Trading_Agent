"""The M5 flow end to end **without PyTorch**: preset runs (scripted rules stand in for
PPO), the candidate choice, walk-forward and the one-time sealed test with its lock.
This checks the plumbing and the protocol locks. It is **not** a PPO test."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_trader.agents import m5
from ai_trader.agents.bundle import BundleError
from ai_trader.agents.experiment import ExperimentConfig, run_experiment
from ai_trader.agents.presets import M5_PRESETS
from ai_trader.evaluation.report import build_report
from ai_trader.evaluation.trials import TrialLog
from ai_trader.features.builder import V1_INPUTS
from tests.agent_helpers import SMALL_CFG
from tests.feature_helpers import synthetic_bars
from tests.regression.test_ppo_experiment_plumbing import scripted_trainer
from tests.sim_helpers import xm_spec

IDX = V1_INPUTS.index("ema50_dist")


def _rule(seed: int):
    thr = 0.1 * seed

    def act(obs):
        return 1 if obs[IDX] > thr else (2 if obs[IDX] < -thr else 0)

    return act


def load_scripted(path: Path):
    """Stands in for ``ppo.load_act``: the scripted model file names its seed."""
    return _rule(int(path.read_text().rsplit(" ", 1)[1]))


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m5")
    bars = synthetic_bars("2022-01-02", "2022-10-01", seed=11)
    bench = build_report(bars, xm_spec(), tmp / "m3", cfg=SMALL_CFG, source="syn")
    log = TrialLog(tmp / "trials.jsonl")
    reports = []
    for p in M5_PRESETS.values():
        cfg = ExperimentConfig(name=p.name, report=SMALL_CFG, env=p.env, ppo=p.ppo,
                               importance=False)
        reports.append(run_experiment(bars, xm_spec(), tmp / p.name, cfg=cfg,
                                      benchmark_report=bench, trial_log=log, source="syn",
                                      trainer=scripted_trainer))
    return {"tmp": tmp, "bars": bars, "bench": bench, "log": log, "reports": reports}


def test_each_preset_logs_five_seeds_and_the_ensemble(flow) -> None:
    assert flow["log"].count() == 3 * 6
    kinds = [r["kind"] for r in flow["log"].read()]
    assert kinds.count("ppo") == 15 and kinds.count("ppo-ensemble") == 3
    for r in flow["reports"]:
        assert r["ensemble"]["members"] == [0, 1, 2, 3, 4]
        assert set(r["validation_screen"]["checks"]) == {
            "sharpe_at_least_0.7", "sharpe_at_least_best_benchmark",
            "net_profit_positive", "g6_stress_net_positive"}
        assert r["sealed_test_used"] is False


def test_selection_rule_and_its_refusals(flow) -> None:
    reps = flow["reports"]
    sel = m5.select_candidate(reps)
    best = max(reps, key=lambda r: (r["ensemble"]["validation"]["sharpe"],
                                    -r["ensemble"]["validation"]["trades"]))
    assert sel["candidate"]["preset"] == best["name"]
    assert sel["sealed_test_allowed"] == best["validation_screen"]["passed"]
    assert len(sel["candidate"]["bundles"]) == 5
    with pytest.raises(m5.M5Error, match="missing"):
        m5.select_candidate(reps[:2])
    with pytest.raises(m5.M5Error, match="one report per preset"):
        m5.select_candidate([reps[0], reps[0], reps[1]])
    changed = json.loads(json.dumps(reps[0]))
    changed["config"]["ppo"]["patience"] = 3
    with pytest.raises(m5.M5Error, match="fixed preset"):
        m5.select_candidate([changed, *reps[1:]])
    other = json.loads(json.dumps(reps[1]))
    other["data_id"] = "x"
    with pytest.raises(m5.M5Error, match="data id"):
        m5.select_candidate([reps[0], other, reps[2]])


def test_walk_forward_trains_on_fold_windows_only(flow) -> None:
    sel = m5.select_candidate(flow["reports"])
    seen = []

    def fixed_trainer(data, train, *, seed, out_file, steps, env_cfg, randomize, ppo):
        seen.append((train, data.forbid_from, steps, env_cfg.decision_every))
        return _rule(seed)

    wf = m5.walk_forward(flow["bars"], xm_spec(), sel, flow["bench"], flow["tmp"] / "wf",
                         report_cfg=SMALL_CFG, trainer=fixed_trainer)
    n_folds = len(flow["bench"]["folds"])
    assert len(wf["folds"]) == n_folds and len(seen) == 5 * n_folds
    test_start_day = flow["bench"]["splits"]["test"]["first_day"]
    for f, fb in zip(wf["folds"], flow["bench"]["folds"], strict=True):
        assert f["validation_first_day"] == fb["validation"]["first_day"]
        assert f["validation_last_day"] < test_start_day
    assert all(s[2] == sel["candidate"]["walk_forward_steps"] for s in seen)
    expect_k = M5_PRESETS[sel["candidate"]["preset"]].env.decision_every
    assert {s[3] for s in seen} == {expect_k}
    assert 0.0 <= wf["profitable_folds"] <= 1.0
    assert wf["buy_hold_wf_sharpe"] == m5._buy_hold_wf(flow["bench"])
    assert wf["sealed_test_used"] is False


def _final(flow, sel, wf, lock_dir, out):
    return m5.final_test(flow["bars"], xm_spec(), sel, wf=wf, bench=flow["bench"],
                         trial_log=flow["log"], lock_dir=lock_dir, out_dir=out,
                         report_cfg=SMALL_CFG, load_act=load_scripted)


def test_sealed_test_stays_closed_when_the_screen_fails(flow, tmp_path) -> None:
    sel = m5.select_candidate(flow["reports"])
    sel = sel | {"sealed_test_allowed": False}
    with pytest.raises(m5.M5Error, match="stays closed"):
        _final(flow, sel, None, tmp_path, tmp_path / "final")
    assert not (tmp_path / m5.LOCK_FILE).exists()


def test_sealed_test_runs_once_and_writes_all_gates(flow, tmp_path) -> None:
    sel = m5.select_candidate(flow["reports"])
    sel = sel | {"sealed_test_allowed": True}
    rep = _final(flow, sel, None, tmp_path, tmp_path / "final")
    assert (tmp_path / m5.LOCK_FILE).is_file()
    assert rep["sealed_test_used"] is True
    assert [g["gate"] for g in rep["gates"]["gates"]] == [f"G{i}" for i in range(1, 10)]
    # no walk-forward evidence: G3 and G7 fail closed, so the verdict is NO EDGE FOUND
    g = {x["gate"]: x for x in rep["gates"]["gates"]}
    assert not g["G3"]["passed"] and not g["G7"]["passed"]
    assert rep["verdict"] == "NO EDGE FOUND"
    assert rep["test_span"]["first_day"] == flow["bench"]["splits"]["test"]["first_day"]
    assert set(rep["benchmarks_test"]) == {"trend", "breakout", "smc_rules", "gbm",
                                           "buy_hold"}
    assert (tmp_path / "final" / "final_report.md").is_file()
    with pytest.raises(m5.M5Error, match="already used"):
        _final(flow, sel, None, tmp_path, tmp_path / "final2")


def test_lock_is_written_before_any_test_bar_is_read(flow, tmp_path, monkeypatch) -> None:
    sel = m5.select_candidate(flow["reports"]) | {"sealed_test_allowed": True}

    def boom(*a, **k):
        raise RuntimeError("crash while running the test")

    monkeypatch.setattr(m5, "evaluate_span", boom)
    with pytest.raises(RuntimeError, match="crash"):
        _final(flow, sel, None, tmp_path, tmp_path / "final")
    assert (tmp_path / m5.LOCK_FILE).is_file()  # a crash still counts as "used"


def test_final_refuses_a_changed_bundle_or_other_walk_forward(flow, tmp_path) -> None:
    sel = m5.select_candidate(flow["reports"]) | {"sealed_test_allowed": True}
    wf_other = {"data_id": sel["data_id"], "candidate": "m5-x", "candidate_config_hash": ""}
    with pytest.raises(m5.M5Error, match="another candidate"):
        _final(flow, sel, wf_other, tmp_path, tmp_path / "f")
    cand = dict(sel["candidate"])
    cand["env"] = json.loads(json.dumps(cand["env"]))
    cand["env"]["decision_every"] = 99
    with pytest.raises(BundleError, match="does not match"):
        _final(flow, sel | {"candidate": cand}, None, tmp_path, tmp_path / "f")
    assert not (tmp_path / m5.LOCK_FILE).exists()  # refused before the lock


def test_preset_env_is_what_the_bundles_hold(flow) -> None:
    rep = flow["reports"][1]
    b = json.loads((Path(rep["seeds"][0]["bundle"]) / "bundle.json").read_text())
    assert b["must_match"]["env"]["decision_every"] == 4
    assert b["must_match"]["env"]["reward"]["trade_cost_penalty"] == 1.0
    assert replace(M5_PRESETS["m5-b-every4"].env).decision_every == 4
