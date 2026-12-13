"""Benchmarks: flat is exactly zero, controls are seeded, rules are causal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.benchmarks import rules
from ai_trader.benchmarks.context import build_context
from ai_trader.benchmarks.gbm import gbm_policy, triple_barrier_labels
from ai_trader.benchmarks.registry import FAMILIES, make_policy
from ai_trader.benchmarks.smc_rules import SmcRulePolicy
from ai_trader.environments.market_data import CostConfig, prepare_market_data
from ai_trader.evaluation.runner import run_policy
from ai_trader.evaluation.splits import Span
from ai_trader.features.builder import build_inputs
from tests.feature_helpers import perturb_after, synthetic_bars
from tests.sim_helpers import xm_bars_proven, xm_spec


@pytest.fixture(scope="module")
def xm():
    b = xm_bars_proven()
    spec = xm_spec()
    inputs = build_inputs(b, spec.point)
    return b, spec, inputs, build_context(b, inputs), prepare_market_data(b, spec, CostConfig())


def test_flat_is_exactly_zero(xm) -> None:
    b, spec, inputs, ctx, md = xm
    r = run_policy(rules.FlatPolicy(), md, spec, 0, len(b), valid=inputs.valid)
    assert r.final_equity == r.initial_balance
    assert r.trades == [] and r.costs["total"] == 0.0


def test_random_is_seeded(xm) -> None:
    b, spec, inputs, ctx, md = xm
    runs = [run_policy(rules.RandomPolicy(s), md, spec, 500, len(b)).final_equity
            for s in (1, 1, 2)]
    assert runs[0] == runs[1] != runs[2]


def test_buy_hold_is_long_and_never_short(xm) -> None:
    b, spec, inputs, ctx, md = xm
    r = run_policy(rules.BuyHoldPolicy(), md, spec, 500, len(b))
    pos = np.array([h.position for h in r.history[:-1]])
    assert (pos >= 0).all() and pos.mean() > 0.9
    assert r.history[-1].position == 0  # the runner ends flat


def _ctx(bars):
    inputs = build_inputs(bars, 0.01)
    return build_context(bars, inputs)


def test_rule_targets_are_causal() -> None:
    b = synthetic_bars("2022-01-02", "2022-04-01")
    t = len(b) // 2
    c1, c2 = _ctx(b), _ctx(perturb_after(b, t))
    for ctx_a, ctx_b in ((c1, c2),):
        for fn in (lambda c: rules.ema_cross_targets(c.close, 20, 50),
                   lambda c: rules.momentum_targets(c.close, 120),
                   lambda c: rules.donchian_targets(c.high, c.low, c.close, 24),
                   lambda c: rules.prev_day_targets(c.close, c.prev_day_high,
                                                    c.prev_day_low)):
            np.testing.assert_array_equal(fn(ctx_a)[: t + 1], fn(ctx_b)[: t + 1])


def _decisions(pol: SmcRulePolicy, n: int) -> list[int]:
    """Feed back each decision as the position (as if every order filled)."""
    out, pos = [], 0
    for t in range(n):
        pos = pol.decide(t, pos)
        out.append(pos)
    return out


def test_smc_policy_is_causal_and_trades() -> None:
    b = synthetic_bars("2022-01-02", "2022-09-01", seed=3)
    t = int(len(b) * 0.7)
    full = _decisions(SmcRulePolicy(_ctx(b)), len(b))
    other = _decisions(SmcRulePolicy(_ctx(perturb_after(b, t))), t + 1)
    assert full[: t + 1] == other
    assert any(d == 1 for d in full) and any(d == -1 for d in full)


def test_smc_policy_exits_follow_the_rules() -> None:
    b = synthetic_bars("2022-01-02", "2022-09-01", seed=3)
    ctx = _ctx(b)
    pol = SmcRulePolicy(ctx, max_hold=10_000)
    pos, exits = 0, 0
    for t in range(len(b)):
        d = pol.decide(t, pos)
        if pos == 1 and d == 0:
            exits += 1
            assert ctx.close[t] < pol.level or ctx.smc_h1.choch_down[t]
        if pos == -1 and d == 0:
            exits += 1
            assert ctx.close[t] > pol.level or ctx.smc_h1.choch_up[t]
        pos = d
    assert exits > 0


def test_triple_barrier_labels_by_hand() -> None:
    o = np.array([100, 100, 100, 100, 100.0])
    h = np.array([100, 101, 103, 100, 100.0])
    lo = np.array([100, 99.5, 99, 100, 100.0])
    c = np.array([100, 100, 100, 100, 100.0])
    atr = np.ones(5)
    y = triple_barrier_labels(o, h, lo, c, atr, horizon=2, barrier_atr=2.0)
    # t=0: entry 100, up 102, down 98: bar 2 high 103 -> 1
    assert y[0] == 1.0
    # t=1: entry 100, bar 2 touches 103 (up) and 99 (no): up first -> 1
    assert y[1] == 1.0
    # t=2: timeout at bar 4, close 100 not above entry 100 -> 0
    assert y[2] == 0.0
    assert np.isnan(y[3]) and np.isnan(y[4])
    # both barriers in one bar: assume the bad case (0)
    y2 = triple_barrier_labels(o, np.array([100, 103, 100, 100, 100.0]),
                               np.array([100, 97, 100, 100, 100.0]), c, atr,
                               horizon=2, barrier_atr=2.0)
    assert y2[0] == 0.0


def test_gbm_fits_train_only_and_predicts_later_span() -> None:
    b = synthetic_bars("2022-01-02", "2022-07-01", seed=5)
    ctx = _ctx(b)
    n = len(b)
    train = Span("train", ctx.inputs.first_valid_row, n // 2, "", "")
    pred = Span("validation", n // 2 + 50, n, "", "")
    pol = gbm_policy(ctx, train, pred, threshold=0.55, embargo_rows=50)
    assert (pol.targets[: pred.start] == 0).all()
    with pytest.raises(RuntimeError):
        gbm_policy(ctx, pred, train, threshold=0.55, embargo_rows=50)
    # predictions do not depend on bars after the predicted span start... only via inputs
    # at each row: replacing the future after pred.start + 100 keeps earlier targets
    t = pred.start + 100
    pol2 = gbm_policy(_ctx(perturb_after(b, t)), train, pred, threshold=0.55,
                      embargo_rows=50)
    np.testing.assert_array_equal(pol.targets[: t + 1], pol2.targets[: t + 1])


def test_registry_builds_every_variant(xm) -> None:
    b, spec, inputs, ctx, md = xm
    n = len(b)
    train = Span("train", inputs.first_valid_row, 800, "", "")
    pred = Span("validation", 850, n, "", "")
    for variants in FAMILIES.values():
        for v in variants:
            pol = make_policy(v, ctx, train, pred, embargo_rows=24)
            r = run_policy(pol, md, spec, pred.start, pred.end, valid=inputs.valid)
            assert r.history[-1].position == 0
            assert isinstance(pd.Series([r.final_equity]).iloc[0], float)
