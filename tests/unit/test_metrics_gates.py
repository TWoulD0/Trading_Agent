from __future__ import annotations

import math
import re

import numpy as np
import pytest

from ai_trader.evaluation import gates, metrics
from ai_trader.evaluation.trials import TrialLog
from tests.conftest import REPO_ROOT


def test_sharpe_sortino_drawdown_by_hand() -> None:
    r = np.array([0.01, -0.01, 0.02, 0.0])
    sd = np.std(r, ddof=1)
    assert metrics.sharpe(r) == pytest.approx(r.mean() / sd * math.sqrt(252))
    down = math.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert metrics.sortino(r) == pytest.approx(r.mean() / down * math.sqrt(252))
    assert metrics.max_drawdown([100, 120, 90, 130, 117]) == pytest.approx(0.25)
    assert metrics.sharpe([0.0, 0.0, 0.0]) == 0.0


def test_deflated_sharpe_falls_with_more_trials() -> None:
    rng = np.random.default_rng(1)
    r = rng.normal(0.0008, 0.01, 750)
    one = metrics.deflated_sharpe(r, 1, 0.0)["dsr"]
    many = metrics.deflated_sharpe(r, 300, 0.0004)["dsr"]
    assert 0 < many < one < 1
    assert metrics.expected_max_sharpe(1, 0.1) == 0.0
    assert metrics.expected_max_sharpe(100, 0.01) > metrics.expected_max_sharpe(10, 0.01)


def test_psr_against_known_value() -> None:
    # normal returns: PSR = Phi(SR * sqrt(n-1) / sqrt(1 + SR^2/2))
    sr, n = 0.05, 500
    want = metrics._N.cdf(sr * math.sqrt(n - 1) / math.sqrt(1 + sr ** 2 / 2))
    assert metrics.probabilistic_sharpe(sr, n, 0.0, 3.0) == pytest.approx(want)


def _passing() -> gates.Evidence:
    return gates.Evidence(
        test_net_profit=500.0, test_sharpe=1.2, test_max_drawdown=0.05, test_trades=150,
        best_active_benchmark_test_sharpe=0.8, wf_sharpe=1.0, buy_hold_wf_sharpe=0.6,
        stress_net_profit=100.0, fold_net_profits=[1, 2, -1, 3, 4],
        seed_val_net_profits=[1, 2, 3, 4, -1], trials_logged=120, all_trials_logged=True,
        dsr=0.97)


def test_all_gates_pass_only_with_full_evidence() -> None:
    assert gates.evaluate(_passing())["verdict"] == gates.PASS
    empty = gates.evaluate(gates.Evidence())
    assert empty["verdict"] == gates.NO_EDGE
    assert not any(g["passed"] for g in empty["gates"])


@pytest.mark.parametrize(("field", "value", "gate"), [
    ("test_net_profit", -1.0, "G1"), ("test_sharpe", 0.69, "G2"),
    ("best_active_benchmark_test_sharpe", 1.3, "G2"), ("buy_hold_wf_sharpe", 1.0, "G3"),
    ("test_max_drawdown", 0.101, "G4"), ("test_trades", 99, "G5"),
    ("stress_net_profit", 0.0, "G6"), ("fold_net_profits", [1, -1, -1, 2, -3], "G7"),
    ("seed_val_net_profits", [1, 2, 3, -1, -1], "G8"), ("all_trials_logged", False, "G9"),
    ("dsr", None, "G9"), ("test_sharpe", float("nan"), "G2"),
])
def test_each_gate_can_reject(field, value, gate) -> None:
    ev = _passing()
    setattr(ev, field, value)
    out = gates.evaluate(ev)
    assert out["verdict"] == gates.NO_EDGE
    failed = {g["gate"] for g in out["gates"] if not g["passed"]}
    assert failed == {gate}


def test_ensemble_can_pass_g8() -> None:
    ev = _passing()
    ev.seed_val_net_profits = [-1, -1, -1, -1, -1]
    ev.ensemble_passes = True
    assert gates.evaluate(ev)["verdict"] == gates.PASS


def test_trial_budget_tightens_g2() -> None:
    th = gates.GateThresholds()
    assert gates.required_sharpe(th, 300) == pytest.approx(0.7)
    assert gates.required_sharpe(th, 301) == pytest.approx(0.8)
    assert gates.required_sharpe(th, 500) == pytest.approx(0.9)
    ev = _passing()
    ev.test_sharpe, ev.trials_logged = 0.75, 350
    assert gates.evaluate(ev)["verdict"] == gates.NO_EDGE


def test_code_matches_the_protocol_document() -> None:
    text = (REPO_ROOT / "docs" / "RESEARCH_PROTOCOL.md").read_text(encoding="utf-8")
    block = re.search(r"```gate-thresholds\n(.*?)```", text, re.S)
    assert block, "RESEARCH_PROTOCOL.md needs a gate-thresholds block"
    doc = dict(line.split("=", 1) for line in block.group(1).split())
    th = gates.GateThresholds()
    for key, val in doc.items():
        assert float(getattr(th, key)) == pytest.approx(float(val)), key
    assert set(doc) == set(vars(th))


def test_trial_log_counts_distinct_trials(tmp_path) -> None:
    log = TrialLog(tmp_path / "trials.jsonl")
    assert log.count() == 0
    a = log.add("benchmark", "trend", {"fast": 20}, "d1", split="validation", metrics={"sharpe": 1})
    log.add("benchmark", "trend", {"fast": 20}, "d1", split="validation", metrics={"sharpe": 1})
    log.add("benchmark", "trend", {"fast": 50}, "d1", split="validation", metrics={"sharpe": 0})
    assert log.count() == 2
    assert len(log.read()) == 3
    assert a in log.ids()


def test_daily_sharpe_variance_from_the_log(tmp_path) -> None:
    from ai_trader.evaluation.trials import daily_sharpe_variance  # noqa: PLC0415

    log = TrialLog(tmp_path / "t.jsonl")
    for i, sr in enumerate((0.5, 1.5, 1.0)):
        log.add("benchmark", "x", {"i": i}, "d", split="validation", metrics={"sharpe": sr})
    want = np.var(np.array([0.5, 1.5, 1.0]) / math.sqrt(252), ddof=1)
    assert daily_sharpe_variance(log.read()) == pytest.approx(want)
    assert daily_sharpe_variance([]) == 0.0
