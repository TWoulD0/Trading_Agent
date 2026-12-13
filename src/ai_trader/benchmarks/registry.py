"""The benchmark list (plan §10) and each one's small, fixed tuning grid.

Tuning is done on validation only, and every variant tried is one trial in the trial
log. ``ACTIVE_FAMILIES`` (items 4-7) are the ones a candidate must beat in gate G2.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ai_trader.benchmarks import rules
from ai_trader.benchmarks.context import BenchContext
from ai_trader.benchmarks.gbm import gbm_policy
from ai_trader.benchmarks.smc_rules import SmcRulePolicy
from ai_trader.evaluation.runner import Policy
from ai_trader.evaluation.splits import Span

RANDOM_SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Variant:
    family: str
    params: tuple[tuple[str, Any], ...]

    @property
    def name(self) -> str:
        if not self.params:
            return self.family
        return self.family + "(" + ",".join(f"{k}={v}" for k, v in self.params) + ")"

    def p(self) -> dict[str, Any]:
        return dict(self.params)


def _v(family: str, **params: Any) -> Variant:
    return Variant(family, tuple(sorted(params.items())))


FAMILIES: dict[str, tuple[Variant, ...]] = {
    "flat": (_v("flat"),),
    "random": tuple(_v("random", seed=s) for s in RANDOM_SEEDS),
    "buy_hold": (_v("buy_hold"),),
    "trend": (_v("trend", kind="ema", fast=20, slow=50), _v("trend", kind="ema", fast=50,
              slow=200), _v("trend", kind="momentum", lookback=120),
              _v("trend", kind="momentum", lookback=480)),
    "breakout": (_v("breakout", kind="donchian", n=24), _v("breakout", kind="donchian", n=120),
                 _v("breakout", kind="prev_day")),
    "smc_rules": (_v("smc_rules", sweep_window=6, max_hold=24),
                  _v("smc_rules", sweep_window=6, max_hold=48)),
    "gbm": (_v("gbm", threshold=0.55), _v("gbm", threshold=0.60)),
}
ACTIVE_FAMILIES = ("trend", "breakout", "smc_rules", "gbm")
CONTROL_FAMILIES = ("flat", "random", "buy_hold")


def _trend(v: Variant, ctx: BenchContext) -> Policy:
    p = v.p()
    if p["kind"] == "ema":
        return rules.ArrayPolicy(v.name, rules.ema_cross_targets(ctx.close, p["fast"],
                                                                 p["slow"]))
    return rules.ArrayPolicy(v.name, rules.momentum_targets(ctx.close, p["lookback"]))


def _breakout(v: Variant, ctx: BenchContext) -> Policy:
    p = v.p()
    if p["kind"] == "donchian":
        return rules.ArrayPolicy(v.name, rules.donchian_targets(ctx.high, ctx.low, ctx.close,
                                                                p["n"]))
    return rules.ArrayPolicy(v.name, rules.prev_day_targets(ctx.close, ctx.prev_day_high,
                                                            ctx.prev_day_low))


def make_policy(v: Variant, ctx: BenchContext, train: Span, predict: Span,
                embargo_rows: int) -> Policy:
    """A fresh policy object for ``predict`` (GBM fits on ``train``)."""
    p = v.p()
    builders: dict[str, Callable[[], Policy]] = {
        "flat": rules.FlatPolicy,
        "random": lambda: rules.RandomPolicy(seed=p["seed"]),
        "buy_hold": rules.BuyHoldPolicy,
        "trend": lambda: _trend(v, ctx),
        "breakout": lambda: _breakout(v, ctx),
        "smc_rules": lambda: SmcRulePolicy(ctx, sweep_window=p["sweep_window"],
                                           max_hold=p["max_hold"]),
        "gbm": lambda: gbm_policy(ctx, train, predict, threshold=p["threshold"],
                                  embargo_rows=embargo_rows),
    }
    if v.family not in builders:
        raise ValueError(f"unknown benchmark family {v.family!r}")
    return builders[v.family]()
