"""The slow H4/D1 report end to end on synthetic bars: repeatable, never touches the
sealed test, logs the 12 pre-registered trials, and the promise screen can reject."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_trader.cli.main import main
from ai_trader.evaluation import slow_report as sr
from ai_trader.evaluation.report import ReportConfig, ReportError
from ai_trader.evaluation.slow_report import _screen, build_slow_report
from ai_trader.evaluation.trials import TrialLog
from tests.feature_helpers import synthetic_bars
from tests.sim_helpers import xm_spec

CFG = ReportConfig(embargo_days=5, wf_train_days=60, wf_val_days=20, wf_step_days=20)


@pytest.fixture(scope="module")
def bars():
    return synthetic_bars("2022-01-02", "2022-10-01", seed=11)


def test_slow_report_is_repeatable_and_logs_trials(bars, tmp_path) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    a = build_slow_report(bars, xm_spec(), tmp_path / "a", cfg=CFG, trial_log=log)
    b = build_slow_report(bars, xm_spec(), tmp_path / "b", cfg=CFG)
    for r in (a, b):
        r.pop("created_utc")
        r.pop("trials_logged")
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True,
                                                                    default=str)
    assert a["sealed_test_used"] is False
    assert log.count() == 12  # controls are not trials
    assert all(r["kind"] == "benchmark_slow" for r in log.read())
    assert set(a["spread_share_of_atr_validation"]) == {"H1", "H4", "D1"}
    share = a["spread_share_of_atr_validation"]
    assert share["D1"] < share["H4"] < share["H1"]
    for name in ("slow_report.json", "slow_report.md", "slow_equity_validation.csv",
                 "slow_equity_validation.svg"):
        assert (tmp_path / "a" / name).is_file()


def test_slow_report_never_runs_on_the_sealed_test(bars, tmp_path, monkeypatch) -> None:
    seen = []
    real = sr.run_policy

    def spy(policy, md, spec, start, end, **kw):
        seen.append(end)
        return real(policy, md, spec, start, end, **kw)

    monkeypatch.setattr(sr, "run_policy", spy)
    out = build_slow_report(bars, xm_spec(), tmp_path, cfg=CFG)
    assert seen and max(seen) <= out["splits"]["test"]["start"]


def _entry(val_sharpe, wf_sharpe, folds):
    return {"validation": {"sharpe": val_sharpe},
            "walk_forward": {"sharpe_all_folds": wf_sharpe, "profitable_folds": folds}}


def test_promise_screen_needs_every_check() -> None:
    good = _screen(_entry(0.9, 0.5, 0.7), {"net_profit": 10.0}, control_wf=0.2)
    assert good["promise"] is True
    for bad in (_screen(_entry(0.6, 0.5, 0.7), {"net_profit": 10.0}, 0.2),
                _screen(_entry(0.9, 0.1, 0.7), {"net_profit": 10.0}, 0.2),
                _screen(_entry(0.9, -0.1, 0.7), {"net_profit": 10.0}, -0.5),
                _screen(_entry(0.9, 0.5, 0.5), {"net_profit": 10.0}, 0.2),
                _screen(_entry(0.9, 0.5, 0.7), {"net_profit": -1.0}, 0.2)):
        assert bad["promise"] is False


def test_cli_slow_fixture_smoke(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    assert main(["eval", "slow", "--fixture", "--fixtures", str(fixtures)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sealed_test_used"] is False and out["any_promise"] is False


def test_swap_pct_run_logs_its_own_trials_and_is_stricter(bars, tmp_path) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    old = build_slow_report(bars, xm_spec(), tmp_path / "a", cfg=CFG, trial_log=log)
    new = build_slow_report(bars, xm_spec(), tmp_path / "b", cfg=CFG, trial_log=log,
                            swap_pct=True)
    assert old["swap_model"] == "fixed_points" and new["swap_model"] == "pct_of_price"
    assert log.count() == 24
    assert sum(r["kind"] == sr.PCT_TRIAL_KIND for r in log.read()) == 12
    for fam in sr.SLOW_FAMILIES:
        assert "dsr_ge_0.95" in new["benchmarks"][fam]["screen"]["checks"]
        assert "dsr_ge_0.95" not in old["benchmarks"][fam]["screen"]["checks"]


def test_swap_pct_budget_is_checked_before_anything_runs(bars, tmp_path, monkeypatch) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    for i in range(37):  # 37 + 12 > 48
        log.add(sr.PCT_TRIAL_KIND, f"x{i}", {}, "other", split="validation",
                metrics={"sharpe": 0.0})
    monkeypatch.setattr(sr, "run_policy", lambda *a, **k: pytest.fail("a run started"))
    with pytest.raises(ReportError, match="budget"):
        build_slow_report(bars, xm_spec(), tmp_path, cfg=CFG, trial_log=log, swap_pct=True)
    assert log.count() == 37


def test_tighten_uses_the_trial_count_and_can_only_fail() -> None:
    def base(ok: bool = True) -> dict:
        return {"checks": {"a": ok}, "promise": ok}

    for sh, dsr, n, ok, want in ((1.0, 0.96, 546, True, True), (0.99, 0.96, 546, True, False),
                                 (1.5, 0.94, 546, True, False), (1.5, 0.99, 546, False, False),
                                 (0.7, 0.96, 300, True, True)):
        s = base(ok)
        sr._tighten(s, sh, dsr, n)
        assert s["promise"] is want
