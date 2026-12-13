"""The M6 dashboard on report files written by the real M3 and M4 code (synthetic bars,
scripted rule instead of PPO). Catches drift between the report formats and the page."""

from __future__ import annotations

from ai_trader.agents.experiment import ExperimentConfig, run_experiment
from ai_trader.dashboard.build import build_dashboard
from ai_trader.dashboard.collect import collect
from ai_trader.environments.trading_env import EnvConfig
from ai_trader.evaluation.report import build_report
from ai_trader.evaluation.trials import TrialLog
from tests.agent_helpers import SMALL_CFG
from tests.feature_helpers import synthetic_bars
from tests.regression.test_ppo_experiment_plumbing import scripted_trainer
from tests.sim_helpers import xm_spec


def test_dashboard_reads_real_m3_and_m4_reports(tmp_path) -> None:
    bars = synthetic_bars("2022-01-02", "2022-10-01", seed=11)
    root = tmp_path / "reports"
    log = TrialLog(root / "trials.jsonl")
    bench = build_report(bars, xm_spec(), root / "m3" / "syn", cfg=SMALL_CFG,
                         trial_log=log, source="syn")
    rep = run_experiment(bars, xm_spec(), root / "m4" / "syn" / "run1",
                         cfg=ExperimentConfig(seeds=(0, 1), report=SMALL_CFG,
                                              env=EnvConfig(episode_bars=200)),
                         benchmark_report=bench, trial_log=log, source="syn",
                         trainer=scripted_trainer)
    col = collect(root)
    assert {r.kind for r in col.reports} == {"benchmarks", "training"}
    assert all(r.curves is not None for r in col.reports)
    assert not any("bundle" in p.parts for p in col.other_files)
    assert not any(p.name.endswith("_report.md") for p in col.other_files)
    html = build_dashboard(root).read_text(encoding="utf-8")
    assert "Current answer: Not decided yet" in html
    assert html.count("<svg ") == 2
    assert f"Distinct trials: <b>{log.count()}</b>" in html
    # every benchmark family and every seed shows up with a number, not n/a
    for fam in bench["benchmarks"]:
        assert f"<td>{fam}</td>" in html
    for s in rep["seeds"]:
        assert f"<td>seed {s['seed']}</td>" in html
    trend = bench["benchmarks"]["trend"]
    sharpe = trend["variants"][trend["selected"]]["validation"]["sharpe"]
    assert f'<td class="n">{sharpe:,.2f}</td>' in html
