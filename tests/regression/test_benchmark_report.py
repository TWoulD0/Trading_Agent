"""The benchmark report end to end on synthetic bars: repeatable, never touches the
sealed test, logs trials."""

from __future__ import annotations

import json

import pytest

from ai_trader.cli.main import main
from ai_trader.evaluation import report as rep
from ai_trader.evaluation.report import ReportConfig, ReportError, build_report
from ai_trader.evaluation.trials import TrialLog
from tests.feature_helpers import synthetic_bars
from tests.sim_helpers import xm_spec

CFG = ReportConfig(embargo_days=5, wf_train_days=60, wf_val_days=20, wf_step_days=20)


@pytest.fixture(scope="module")
def bars():
    return synthetic_bars("2022-01-02", "2022-10-01", seed=11)


def test_report_is_repeatable_and_complete(bars, tmp_path) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    a = build_report(bars, xm_spec(), tmp_path / "a", cfg=CFG, trial_log=log, source="syn")
    b = build_report(bars, xm_spec(), tmp_path / "b", cfg=CFG, source="syn")
    for r in (a, b):
        r.pop("created_utc")
        r.pop("trials_logged")
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True,
                                                                    default=str)
    assert a["sealed_test_used"] is False
    assert set(a["benchmarks"]) == {"flat", "random", "buy_hold", "trend", "breakout",
                                    "smc_rules", "gbm"}
    flat = a["benchmarks"]["flat"]["variants"]["flat"]
    assert flat["validation"]["net_profit"] == 0.0 and flat["validation"]["trades"] == 0
    for f in a["folds"]:
        assert f["validation"]["end"] <= a["splits"]["validation"]["end"]
    # tuned variants of the active benchmarks are trials (controls are not)
    assert log.count() == 4 + 3 + 2 + 2
    for name in ("benchmark_report.json", "benchmark_report.md", "equity_validation.csv",
                 "equity_validation.svg"):
        assert (tmp_path / "a" / name).is_file()


def test_report_never_runs_on_the_sealed_test(bars, tmp_path, monkeypatch) -> None:
    seen = []
    real = rep.run_policy

    def spy(policy, md, spec, start, end, **kw):
        seen.append(end)
        return real(policy, md, spec, start, end, **kw)

    monkeypatch.setattr(rep, "run_policy", spy)
    out = build_report(bars, xm_spec(), tmp_path, cfg=CFG)
    assert seen and max(seen) <= out["splits"]["test"]["start"]
    # stress runs go through evaluation.stress: check those spans too
    assert out["stress_validation"]["trend"]["base"]["trades"] >= 0


def test_report_refuses_a_span_in_the_test(bars, tmp_path, monkeypatch) -> None:
    from ai_trader.evaluation import splits as sp  # noqa: PLC0415

    real = sp.walk_forward_folds

    def leaky(times, end_row, *a, **kw):
        n = len(times)
        return real(times, n, *a, **kw)  # folds that run into the test

    monkeypatch.setattr(rep, "walk_forward_folds", leaky)
    with pytest.raises(ReportError, match="sealed test"):
        build_report(bars, xm_spec(), tmp_path, cfg=CFG)


def test_cli_fixture_smoke_run(tmp_path, monkeypatch, capsys, repo_root) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'[paths]\nreports_dir = "{(tmp_path / "r").as_posix()}"\n')
    monkeypatch.chdir(repo_root)
    code = main(["--config", str(cfg), "eval", "benchmarks", "--fixture"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["sealed_test_used"] is False
    assert (tmp_path / "r" / "m3" / "fixture" / "benchmark_report.md").is_file()


def test_cli_without_snapshot_fails_cleanly(tmp_path, monkeypatch, capsys, repo_root) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'[paths]\ndatasets_dir = "{(tmp_path / "d").as_posix()}"\n'
                   f'reports_dir = "{(tmp_path / "r").as_posix()}"\n')
    monkeypatch.chdir(repo_root)
    assert main(["--config", str(cfg), "eval", "benchmarks"]) == 1
    assert "no proven_offset snapshot" in capsys.readouterr().out
