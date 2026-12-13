"""Simulator on the real XM GOLD H1 fixture, plus the cross-check maths.

The cross-check here uses stand-in calculators written from MT5's documented CFD
formulas. It is **not** a live MT5 test; the real one runs on the owner's PC with
``python -m ai_trader sim mt5-crosscheck --symbol GOLD`` (or ``pytest -m live``).
"""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.cli.main import main
from ai_trader.environments import crosscheck
from ai_trader.environments.simulator import FLAT, LONG, SHORT, Simulator, run_targets
from ai_trader.environments.specs import AccountSpec
from tests.sim_helpers import xm_spec


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_policies_reconcile_on_real_bars(xm_md, seed):
    sim = Simulator(xm_md, xm_spec())
    targets = np.random.default_rng(seed).choice([SHORT, FLAT, LONG], size=len(xm_md),
                                                 p=[0.05, 0.9, 0.05])
    run_targets(sim, targets)
    sim.reconcile()
    assert len(sim.trades) > 20
    assert not sim.halted
    # 0.25% risk per trade with a 3 x ATR stop: no single trade loses much more than that.
    worst = min(t.net_pnl for t in sim.trades)
    assert worst > -0.0025 * 10_000 * 2
    reasons = {r.reason for r in sim.rejections}
    assert reasons <= {"market_closed", "stale_data", "below_min_volume"}


def test_always_long_pays_spread_and_swap(xm_md):
    sim = Simulator(xm_md, xm_spec())
    run_targets(sim, [LONG] * len(xm_md))
    assert sim.cost_totals.spread > 0
    assert sim.cost_totals.swap_paid > 0
    sim.reconcile()


def mt5_like_profit(side, lots, p0, p1):
    # MT5 CFD formula: (close - open) x contract size x lots, rounded to cents.
    return round(side * (p1 - p0) * 100.0 * lots, 2)


def mt5_like_margin(side, lots, price, leverage=100.0):
    return round(lots * 100.0 * price / leverage, 2)


def test_crosscheck_passes_when_formulas_agree():
    report = crosscheck.compare(crosscheck.SAMPLE_CASES, xm_spec(), AccountSpec(),
                                mt5_like_profit, mt5_like_margin)
    assert report["passed"], report


def test_crosscheck_fails_on_margin_rate_mismatch():
    report = crosscheck.compare(
        crosscheck.SAMPLE_CASES, xm_spec(), AccountSpec(), mt5_like_profit,
        lambda s, lots, p: mt5_like_margin(s, lots, p, leverage=50.0))
    assert not report["passed"]
    assert report["mt5_over_sim_margin"] == pytest.approx([2.0] * 8, rel=1e-2)


def test_crosscheck_fails_on_profit_mismatch():
    report = crosscheck.compare(crosscheck.SAMPLE_CASES, xm_spec(), AccountSpec(),
                                lambda s, lots, a, b: 2 * mt5_like_profit(s, lots, a, b),
                                mt5_like_margin)
    assert not report["passed"]


def test_cli_fixture_run(capsys, repo_root, monkeypatch):
    monkeypatch.chdir(repo_root)
    assert main(["sim", "fixture-run", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert '"reconcile"' in out and '"halted": false' in out
