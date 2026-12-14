"""The M5d pattern finder end to end on synthetic bars: it finds a planted pattern,
tests it on VALIDATION as logged trials, walks the method forward, writes the rules;
it never touches the sealed test, never goes over the trial budget, and finds nothing
on bars without a pattern."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trader.benchmarks import patterns as pat
from ai_trader.cli.main import main
from ai_trader.evaluation import pattern_finder as pf
from ai_trader.evaluation.gates import GateThresholds
from ai_trader.evaluation.report import ReportConfig, data_id
from ai_trader.evaluation.trials import TrialLog
from tests.feature_helpers import synthetic_bars
from tests.sim_helpers import xm_spec

CFG = ReportConfig(embargo_days=5, wf_train_days=60, wf_val_days=20, wf_step_days=20)
FINDER = pf.FinderConfig(min_train_events=100, top_k=4)
PLANT_OPEN_HOURS = (10, 11, 12, 13)  # bars that open 10:00-13:00 UTC drift up


def _plant(bars: pd.DataFrame, drift: float) -> pd.DataFrame:
    """Add ``drift`` (log) to the close of bars that open in PLANT_OPEN_HOURS and take
    the same total back on the other bars (no long-run trend, so the price level and
    the ATR stay like gold). So "close hour 10 -> long for 4 bars" has an edge."""
    out = bars.copy()
    hours = pd.DatetimeIndex(out["time_utc"]).hour
    planted = np.isin(hours, PLANT_OPEN_HOURS)
    back = drift * planted.sum() / (~planted).sum()
    add = np.where(planted, drift, -back)
    cum = np.cumsum(add)
    before = np.concatenate([[0.0], cum[:-1]])
    for k in ("open", "high", "low"):
        out[k] = out[k].to_numpy(float) * np.exp(before)
    out["close"] = out["close"].to_numpy(float) * np.exp(cum)
    out["high"] = np.maximum(out["high"], out["close"]).round(2)
    out["low"] = np.minimum(out["low"], out["close"]).round(2)
    out["open"], out["close"] = out["open"].round(2), out["close"].round(2)
    return out


def _bench(bars: pd.DataFrame, best: float = 0.1, buy_hold_wf: float = 0.0) -> dict:
    v = {"validation": {"sharpe": best}, "walk_forward": {"sharpe_all_folds": buy_hold_wf}}
    return {"data_id": data_id(bars.reset_index(drop=True)), "sealed_test_used": False,
            "best_active_benchmark_validation": "trend",
            "benchmarks": {"trend": {"selected": "t", "variants": {"t": v}},
                           "buy_hold": {"selected": "b", "variants": {"b": v}}}}


@pytest.fixture(scope="module")
def planted() -> pd.DataFrame:
    return _plant(synthetic_bars("2021-01-03", "2023-07-01", seed=21), drift=0.0012)


@pytest.fixture(scope="module")
def plain() -> pd.DataFrame:
    return synthetic_bars("2021-01-03", "2023-07-01", seed=22)


def test_finder_finds_the_planted_pattern_and_never_opens_the_test(planted, tmp_path,
                                                                  monkeypatch) -> None:
    seen = []
    real = pf.run_policy

    def spy(policy, md, spec, start, end, **kw):
        seen.append(end)
        return real(policy, md, spec, start, end, **kw)

    monkeypatch.setattr(pf, "run_policy", spy)
    log = TrialLog(tmp_path / "trials.jsonl")
    r = pf.find_patterns(planted, xm_spec(), tmp_path / "out", trial_log=log,
                         bench=_bench(planted), report_cfg=CFG, cfg=FINDER)
    assert seen and max(seen) <= r["splits"]["test"]["start"]
    assert r["sealed_test_used"] is False
    sel = r["train_scan"]["selected"]
    assert sel[0].startswith("hour=10|long|h4") or "hour=10|long|h4" in sel
    assert log.count() == len(sel) == r["trials_after"]  # one trial per VALIDATION test
    assert all(x["kind"] == "pattern" and x["split"] == "validation" for x in log.read())
    e = r["validation"]["hour=10|long|h4"]
    assert e["screen"]["passed"], e["screen"]
    assert r["walk_forward"]["passed"]
    assert "hour=10|long|h4" in r["finalists"]
    rules = json.loads((tmp_path / "out" / pf.RULES_FILE).read_text())
    assert rules["library_hash"] == pat.library_hash() and rules["sealed_test_used"] is False
    assert any(x["name"] == "hour=10|long|h4" for x in rules["rules"])
    md = (tmp_path / "out" / pf.REPORT_MD).read_text()
    assert "FINALIST" in md and "not used" in md
    # the same run again adds no trial (same ids)
    pf.find_patterns(planted, xm_spec(), tmp_path / "out2", trial_log=log,
                     bench=_bench(planted), report_cfg=CFG, cfg=FINDER)
    assert log.count() == len(sel)


def test_finder_finds_nothing_on_bars_without_a_pattern(plain, tmp_path) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    r = pf.find_patterns(plain, xm_spec(), tmp_path, trial_log=log, bench=_bench(plain),
                         report_cfg=CFG, cfg=FINDER)
    assert r["finalists"] == []
    assert "NO EDGE FOUND" in r["status"]
    assert not (tmp_path / pf.RULES_FILE).exists()


def test_budget_is_checked_before_any_validation_run(planted, tmp_path, monkeypatch) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    for i in range(298):
        log.add("benchmark", f"old{i}", {"i": i}, "x", split="validation",
                metrics={"sharpe": 0.0})
    monkeypatch.setattr(pf, "run_policy", lambda *a, **k: pytest.fail("ran a test"))
    r = pf.find_patterns(planted, xm_spec(), tmp_path / "out", trial_log=log,
                         bench=_bench(planted), report_cfg=CFG, cfg=FINDER)
    assert r["status"].startswith("budget") and "owner decision" in r["status"]
    assert log.count() == 298 and r["validation"] == {}


def test_screen_needs_every_check() -> None:
    th = GateThresholds()
    good = {"sharpe": 1.0, "net_profit": 10.0, "trades": 150}

    def ok(val=good, g6=5.0, dsr=0.99, trials=100, best=0.5) -> bool:
        return pf.screen(val, g6, dsr, trials=trials, best_bench_sharpe=best, th=th)["passed"]

    assert ok()
    assert not ok(dsr=0.90)
    assert not ok(dsr=None)  # missing evidence fails
    assert not ok(g6=-1.0)  # G6 stress
    assert not ok(best=1.2)  # best active benchmark
    assert not ok(val={**good, "trades": 99})  # G5
    assert not ok(val={**good, "net_profit": -1.0})
    assert not ok(val={**good, "sharpe": 0.75}, trials=350)  # floor 0.8 above 300 trials


def test_benchmark_report_of_other_data_is_refused(planted, tmp_path) -> None:
    bad = _bench(planted)
    bad["data_id"] = "other"
    with pytest.raises(pf.ReportError):
        pf.find_patterns(planted, xm_spec(), tmp_path, trial_log=TrialLog(tmp_path / "t"),
                         bench=bad, report_cfg=CFG, cfg=FINDER)


def test_cli_patterns_list_and_fixture_smoke(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["patterns", "list"]) == 0
    lst = json.loads(capsys.readouterr().out)
    assert lst["candidates"] == 558 and lst["library_hash"] == pat.library_hash()
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    assert main(["patterns", "run", "--fixture", "--fixtures", str(fixtures)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sealed_test_used"] is False
    assert (tmp_path / "reports" / "patterns-fixture" / "trials.jsonl").is_file()
    assert not (tmp_path / "reports" / "trials.jsonl").exists()  # real log untouched
