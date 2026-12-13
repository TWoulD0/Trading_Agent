from __future__ import annotations

import numpy as np
import pytest

from ai_trader.benchmarks.rules import ArrayPolicy, BuyHoldPolicy, RandomPolicy
from ai_trader.environments.market_data import CostConfig, prepare_market_data
from ai_trader.evaluation.runner import RunError, run_policy
from ai_trader.evaluation.stress import G6_CASE, STRESS_CASES, run_stress, stressed_costs
from tests.sim_helpers import xm_bars_proven, xm_spec


@pytest.fixture(scope="module")
def xm():
    b = xm_bars_proven()
    spec = xm_spec()
    return b, spec, prepare_market_data(b, spec, CostConfig())


def test_run_ends_flat_and_reconciles(xm) -> None:
    b, spec, md = xm
    r = run_policy(BuyHoldPolicy(), md, spec, 100, 600)
    assert r.history[-1].position == 0
    assert r.history[-1].index == 599
    assert r.final_equity == pytest.approx(r.history[-1].equity)


def test_invalid_rows_hold_the_position(xm) -> None:
    b, spec, md = xm
    valid = np.ones(len(b), bool)
    valid[200:260] = False
    r = run_policy(ArrayPolicy("flip", np.where(np.arange(len(b)) % 2, 1, -1)), md, spec,
                   100, 400, valid=valid)
    assert r.invalid_rows == 60
    pos = {h.index: h.position for h in r.history}
    held = [pos[i] for i in range(201, 261)]
    assert len(set(held)) == 1  # no change while inputs are missing


def test_delay_shifts_decisions(xm) -> None:
    b, spec, md = xm
    targets = np.zeros(len(b), int)
    targets[300:340] = 1
    r0 = run_policy(ArrayPolicy("a", targets), md, spec, 250, 400)
    r1 = run_policy(ArrayPolicy("a", targets), md, spec, 250, 400, delay_bars=1)
    assert r0.trades[0].entry_index + 1 == r1.trades[0].entry_index


def test_bad_spans(xm) -> None:
    b, spec, md = xm
    with pytest.raises(RunError):
        run_policy(BuyHoldPolicy(), md, spec, 10, 11)
    with pytest.raises(RunError):
        run_policy(BuyHoldPolicy(), md, spec, 10, len(b) + 1)


def test_stress_never_makes_results_better(xm) -> None:
    b, spec, _ = xm
    base = CostConfig()
    for factory in (BuyHoldPolicy, lambda: RandomPolicy(3, 0.1)):
        out = run_stress(factory, lambda c: prepare_market_data(b, spec, c), spec, 100,
                         len(b), base_costs=base)
        assert set(out) == {c.name for c in STRESS_CASES}
        for name in ("g6_spread1.5_slip+10", "spread_x2", "slippage_x3"):
            assert out[name]["net_profit"] <= out["base"]["net_profit"] + 1e-9
            assert out[name]["costs_total"] >= out["base"]["costs_total"] - 1e-9


def test_g6_case_values() -> None:
    c = stressed_costs(CostConfig(), G6_CASE)
    assert c.spread_stress == 1.5 and c.slippage_points == 15.0
