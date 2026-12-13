"""The M4 experiment pipeline end to end **without PyTorch**: a scripted rule stands
in for the trainer. This checks the plumbing (seeds, bundles, report, trial log,
benchmark comparison, sealed-test lock). It is **not** a PPO test: the PPO pipeline
tests are in ``tests/integration/test_ppo_pipeline.py`` (marker ``torch``)."""

from __future__ import annotations

import json

import pytest

from ai_trader.agents.bundle import BundleSpec, load_bundle
from ai_trader.agents.experiment import (
    ExperimentConfig,
    ExperimentError,
    Trained,
    run_experiment,
)
from ai_trader.environments.market_data import CostConfig
from ai_trader.environments.specs import AccountSpec
from ai_trader.environments.trading_env import EnvConfig
from ai_trader.evaluation.report import build_report
from ai_trader.evaluation.trials import TrialLog
from ai_trader.risk.sizing import RiskConfig
from tests.agent_helpers import SMALL_CFG
from tests.feature_helpers import synthetic_bars
from tests.sim_helpers import xm_spec


@pytest.fixture(scope="module")
def bars():
    return synthetic_bars("2022-01-02", "2022-10-01", seed=11)


def scripted_trainer(data, train, validation, *, seed, out_dir, cfg):
    """Not learning: a fixed trend rule on the scaled ema50 input, per seed threshold."""
    assert validation.end <= data.forbid_from
    out_dir.mkdir(parents=True, exist_ok=True)
    model = out_dir / "rule.bin"
    model.write_bytes(f"scripted rule seed {seed}".encode())
    idx = data.input_names.index("ema50_dist")
    thr = 0.1 * seed

    def act(obs):
        return 1 if obs[idx] > thr else (2 if obs[idx] < -thr else 0)

    return Trained(act=act, model_file=model, info={"scripted": True, "seed": seed})


def test_experiment_report_bundles_trials_and_benchmarks(bars, tmp_path) -> None:
    bench = build_report(bars, xm_spec(), tmp_path / "m3", cfg=SMALL_CFG, source="syn")
    log = TrialLog(tmp_path / "trials.jsonl")
    cfg = ExperimentConfig(seeds=(0, 1, 2), report=SMALL_CFG,
                           env=EnvConfig(episode_bars=200))
    out = tmp_path / "m4"
    rep = run_experiment(bars, xm_spec(), out, cfg=cfg, benchmark_report=bench,
                         trial_log=log, source="syn", trainer=scripted_trainer)
    assert rep["sealed_test_used"] is False
    # 3 seeds + the M5 majority-vote ensemble of them (one more trial)
    assert len(rep["seeds"]) == 3 and log.count() == 4
    assert rep["ensemble"]["members"] == [0, 1, 2]
    assert rep["validation_screen"]["checks"]  # a benchmark report was given
    test_first = rep["splits"]["test"]["first_day"]
    for s in rep["seeds"]:
        assert s["validation"]["trades"] > 0
        assert set(s["stress_validation"]) >= {"base", "g6_spread1.5_slip+10"}
        assert set(s["group_importance"]) == {"market", "context", "time", "smc"}
        assert "warnings" in s["behavior"]
    assert rep["across_seeds"]["validation_sharpe"]["min"] <= \
        rep["across_seeds"]["validation_sharpe"]["median"]
    c = rep["comparison"]
    assert c["best_active_benchmark"] == bench["best_active_benchmark_validation"]
    assert c["pass_mark_sharpe"] == 0.7
    assert rep["splits"]["validation"]["last_day"] < test_first
    for name in ("ppo_report.json", "ppo_report.md", "equity_validation.csv",
                 "equity_validation.svg"):
        assert (out / name).is_file()
    md = (out / "ppo_report.md").read_text()
    assert "SEALED TEST **not used**" in md and "Best active benchmark" in md
    # each bundle loads with the same setup and refuses another one
    b0 = json.loads((out / "seed_0" / "bundle" / "bundle.json").read_text())
    mm = b0["must_match"]
    expected = BundleSpec.build(input_version=mm["input_version"],
                                input_names=tuple(mm["input_names"]),
                                input_list_hash=mm["input_list_hash"],
                                env=cfg.env, risk=RiskConfig(), costs=CostConfig(),
                                account=AccountSpec(), symbol=xm_spec(),
                                data_id=rep["data_id"])
    loaded = load_bundle(out / "seed_0" / "bundle", expected)
    assert loaded.manifest["info"]["validation_scores"]["sharpe"] == \
        rep["seeds"][0]["validation"]["sharpe"]
    assert loaded.manifest["info"]["gate_results"].startswith("not run")


def test_benchmark_report_from_other_data_is_refused(bars, tmp_path) -> None:
    other = synthetic_bars("2022-01-02", "2022-10-01", seed=12)
    bench = build_report(other, xm_spec(), tmp_path / "m3", cfg=SMALL_CFG, source="syn")
    cfg = ExperimentConfig(seeds=(0,), report=SMALL_CFG, env=EnvConfig(episode_bars=200),
                           importance=False)
    with pytest.raises(ExperimentError, match="data id"):
        run_experiment(bars, xm_spec(), tmp_path / "m4", cfg=cfg, benchmark_report=bench,
                       trainer=scripted_trainer)
