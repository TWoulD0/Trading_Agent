"""M5e report end to end on synthetic bars (D-133..D-137): every setup is one logged
trial, the own M5e budget is checked before anything runs, the sealed test is never
touched, a re-run adds no trial, and the replay files work in the live viewer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trader.benchmarks import managed as mg
from ai_trader.cli.main import main
from ai_trader.dashboard import live_log
from ai_trader.evaluation import managed_report as mr
from ai_trader.evaluation.report import ReportConfig, data_id
from ai_trader.evaluation.trials import TrialLog
from ai_trader.features.structure import StructureEvents, structure_events
from tests.feature_helpers import synthetic_bars
from tests.sim_helpers import xm_spec

CFG = ReportConfig(embargo_days=5, wf_train_days=60, wf_val_days=20, wf_step_days=20)
PLAN_HASH = "a24c9d9773919e4b"  # changes only with a new, pre-registered plan


def _bench(bars: pd.DataFrame) -> dict:
    v = {"validation": {"sharpe": 0.1}, "walk_forward": {"sharpe_all_folds": 0.0}}
    return {"data_id": data_id(bars.reset_index(drop=True)), "sealed_test_used": False,
            "best_active_benchmark_validation": "trend",
            "benchmarks": {"trend": {"selected": "t", "variants": {"t": v}},
                           "buy_hold": {"selected": "b", "variants": {"b": v}}}}


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return synthetic_bars("2021-01-03", "2022-07-01", seed=31)


def test_plan_is_the_pre_registered_one() -> None:
    plan = mg.plan()
    assert len(plan) == 24 == len({s.name for s in plan})
    assert mg.plan_hash() == PLAN_HASH
    assert {s.entry for s in plan} == set(mg.ENTRIES)
    assert all(not m.exit_on_signal and m.max_hold_bars for m in mg.MANAGEMENTS.values())
    assert mg.Setup.from_name("breakout|ladder") == mg.Setup("breakout", "ladder")
    with pytest.raises(ValueError):
        mg.Setup.from_name("breakout|magic")


def test_report_logs_every_setup_never_opens_the_test_and_writes_replays(
        bars, tmp_path, monkeypatch) -> None:
    seen = []
    real = mr.run_policy

    def spy(policy, md, spec, start, end, **kw):
        seen.append(end)
        assert kw["management"] is not None
        return real(policy, md, spec, start, end, **kw)

    monkeypatch.setattr(mr, "run_policy", spy)
    log = TrialLog(tmp_path / "trials.jsonl")
    log.add("benchmark", "old", {}, "x", split="validation", metrics={"sharpe": 0.2})
    r = mr.build_managed_report(bars, xm_spec(), tmp_path / "out", trial_log=log,
                                bench=_bench(bars), report_cfg=CFG,
                                replay_dir=tmp_path / "art")
    assert seen and max(seen) <= r["splits"]["test"]["start"]
    assert r["sealed_test_used"] is False
    m5e = [x for x in log.read() if x["kind"] == mg.TRIAL_KIND]
    assert len(m5e) == 24 and all(x["split"] == "validation" for x in m5e)
    assert r["trials_before"] == 1 and r["trials_after"] == 25
    assert r["m5e_trials_after"] == 24
    for e in r["results"].values():
        assert set(e) >= {"validation", "validation_trades", "train", "walk_forward",
                          "g6_stress", "dsr", "screen", "wf_checks"}
        assert e["screen"]["sharpe_floor"] == pytest.approx(0.7)  # 25 trials
    assert "NO EDGE FOUND" in r["status"] or r["finalists"]
    assert set(r["by_management"]) == set(mg.MANAGEMENTS)
    md = (tmp_path / "out" / mr.REPORT_MD).read_text()
    assert "not used" in md and "breakout / ladder" in md
    # the replay files are found by the live viewer and show the trade management
    runs = live_log.find_runs(tmp_path / "art")
    assert len(runs) == 24
    rid = next(x.run_id for x in runs if x.run_id.endswith("breakout-ladder"))
    check = live_log.load_check(tmp_path / "art", rid, "best")
    prices = live_log.load_prices(tmp_path / "art", rid)
    assert set(prices["levels"]) == {"support", "resistance"}
    assert len(prices["levels"]["support"]) == len(prices["t"])
    if check["trades"]:
        t = check["trades"][0]
        assert {"initial_stop", "final_stop", "take_profit", "r_multiple",
                "stop_path"} <= set(t)
        assert t["stop_path"][0][1] == t["initial_stop"]
    # the same run again adds no trial
    mr.build_managed_report(bars, xm_spec(), tmp_path / "out2", trial_log=log,
                            bench=_bench(bars), report_cfg=CFG)
    assert log.count() == 25


def test_m5e_budget_is_checked_before_anything_runs(bars, tmp_path, monkeypatch) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    for i in range(90):
        log.add("m5e_other", f"old{i}", {"i": i}, "x", split="validation",
                metrics={"sharpe": 0.0})
    monkeypatch.setattr(mr, "run_policy", lambda *a, **k: pytest.fail("ran a test"))
    r = mr.build_managed_report(bars, xm_spec(), tmp_path / "out", trial_log=log,
                                bench=_bench(bars), report_cfg=CFG)
    assert r["status"].startswith("budget") and "owner decision" in r["status"]
    assert log.count() == 90 and r["results"] == {}


def test_old_trials_do_not_use_the_m5e_budget(bars, tmp_path) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    for i in range(298):
        log.add("benchmark", f"old{i}", {"i": i}, "x", split="validation",
                metrics={"sharpe": 0.0})
    r = mr.build_managed_report(bars, xm_spec(), tmp_path / "out", trial_log=log,
                                bench=_bench(bars), report_cfg=CFG)
    assert r["m5e_trials_after"] == 24 and log.count() == 322
    # above 300 logged trials the G2 floor is 0.8 (RESEARCH_PROTOCOL §8)
    assert all(e["screen"]["sharpe_floor"] == pytest.approx(0.8)
               for e in r["results"].values())


def test_entry_signals_use_only_past_bars(bars) -> None:
    h, lo, c = (bars[x].to_numpy(float) for x in ("high", "low", "close"))
    ev = structure_events(h, lo, c)
    h4 = ev.trend.copy()  # a stand-in higher-frame trend (causal itself)
    full = mg.entry_signals(ev, h4)
    k = len(c) // 2
    cut = mg.entry_signals(structure_events(h[:k + 1], lo[:k + 1], c[:k + 1]), h4[:k + 1])
    for name in mg.ENTRIES:
        np.testing.assert_array_equal(full[name][:k + 1], cut[name], err_msg=name)
        assert (full[name] != 0).sum() > 0, name


def test_vote_team_enters_when_two_rules_agree() -> None:
    n = 12
    z = np.zeros(n, dtype=bool)
    nan = np.full(n, np.nan)
    ev = StructureEvents(
        trend=np.zeros(n), reversal_up=z.copy(), reversal_down=z.copy(), support=nan,
        resistance=nan, support_touches=np.zeros(n), resistance_touches=np.zeros(n),
        breakout_up=z.copy(), breakout_down=z.copy(), breakout_level=nan,
        failed_up=z.copy(), failed_down=z.copy(), support_touch=z.copy(),
        resistance_touch=z.copy(), swing_low=nan, swing_high=nan)
    ev.breakout_up[2] = True  # breakout votes long on bars 2..5
    ev.reversal_up[4] = True  # reversal votes long on bars 4..7 -> sum 2 at bar 4
    ev.failed_up[9] = True  # failed breakout votes short: alone, no team entry
    sig = mg.entry_signals(ev, np.zeros(n))
    assert sig["vote_team"].tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    assert sig["breakout"][2] == 1 and sig["failed_breakout"][9] == -1


def test_cli_plan_and_fixture_smoke(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["eval", "managed", "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["trials"] == 24 and plan["plan_hash"] == PLAN_HASH
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    assert main(["eval", "managed", "--fixture", "--fixtures", str(fixtures)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sealed_test_used"] is False and len(out["validation"]) == 24
    assert (tmp_path / "reports" / "m5e-fixture" / "trials.jsonl").is_file()
    assert not (tmp_path / "reports" / "trials.jsonl").exists()  # real log untouched
    assert live_log.find_runs(tmp_path / "artifacts" / "m5e-fixture")
