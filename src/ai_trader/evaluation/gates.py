"""Pass/fail gates G1-G9 (plan §11.4). Missing evidence fails the gate (fail closed).

The thresholds are the plan defaults. The owner freezes them in
``docs/RESEARCH_PROTOCOL.md`` before M4; this file must match the frozen protocol
(a test checks the numbers). Failing any gate means NO EDGE FOUND.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

PASS = "PASS"
NO_EDGE = "NO EDGE FOUND"


@dataclass(frozen=True)
class GateThresholds:
    g2_min_sharpe: float = 0.7
    g4_max_drawdown: float = 0.10
    g5_min_trades: int = 100
    g7_min_profitable_folds: float = 0.60
    g8_min_profitable_seeds: int = 4
    g8_seeds: int = 5
    trial_budget: int = 300
    g2_tighten_per_100_extra_trials: float = 0.1


@dataclass
class Evidence:
    """What a candidate brings to the gates. ``None`` means not measured (fails)."""

    test_net_profit: float | None = None
    test_sharpe: float | None = None
    test_max_drawdown: float | None = None
    test_trades: int | None = None
    best_active_benchmark_test_sharpe: float | None = None  # benchmarks 4-7
    wf_sharpe: float | None = None  # all walk-forward folds combined
    buy_hold_wf_sharpe: float | None = None
    stress_net_profit: float | None = None  # spread x1.5 + extra slippage, sealed test
    fold_net_profits: list[float] = field(default_factory=list)
    seed_val_net_profits: list[float] = field(default_factory=list)
    ensemble_passes: bool = False
    trials_logged: int | None = None
    all_trials_logged: bool = False
    dsr: float | None = None


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    value: Any
    rule: str


def required_sharpe(th: GateThresholds, trials: int | None) -> float:
    """G2 Sharpe floor, raised by ``g2_tighten_per_100_extra_trials`` per started 100
    trials above the budget."""
    if trials is None or trials <= th.trial_budget:
        return th.g2_min_sharpe
    extra = math.ceil((trials - th.trial_budget) / 100)
    return th.g2_min_sharpe + extra * th.g2_tighten_per_100_extra_trials


def _known(*values: object) -> bool:
    return all(v is not None and not (isinstance(v, float) and math.isnan(v))
               for v in values)


def evaluate(ev: Evidence, th: GateThresholds | None = None) -> dict[str, Any]:
    th = th or GateThresholds()
    res: list[GateResult] = []
    res.append(GateResult("G1", _known(ev.test_net_profit) and ev.test_net_profit > 0,
                          ev.test_net_profit, "net profit after costs on the sealed test > 0"))
    floor = required_sharpe(th, ev.trials_logged)
    g2 = (_known(ev.test_sharpe, ev.best_active_benchmark_test_sharpe)
          and ev.test_sharpe >= floor
          and ev.test_sharpe >= ev.best_active_benchmark_test_sharpe)
    res.append(GateResult("G2", g2, {"sharpe": ev.test_sharpe, "floor": floor,
                                     "best_benchmark": ev.best_active_benchmark_test_sharpe},
                          f"test Sharpe >= {floor:.2f} and >= best active benchmark"))
    g3 = _known(ev.wf_sharpe, ev.buy_hold_wf_sharpe) and ev.wf_sharpe > ev.buy_hold_wf_sharpe
    res.append(GateResult("G3", g3, {"wf_sharpe": ev.wf_sharpe,
                                     "buy_hold": ev.buy_hold_wf_sharpe},
                          "walk-forward Sharpe > buy-and-hold"))
    res.append(GateResult("G4", _known(ev.test_max_drawdown)
                          and ev.test_max_drawdown <= th.g4_max_drawdown,
                          ev.test_max_drawdown, f"max drawdown <= {th.g4_max_drawdown:.0%}"))
    res.append(GateResult("G5", _known(ev.test_trades) and ev.test_trades >= th.g5_min_trades,
                          ev.test_trades, f"trades >= {th.g5_min_trades}"))
    res.append(GateResult("G6", _known(ev.stress_net_profit) and ev.stress_net_profit > 0,
                          ev.stress_net_profit, "net profit > 0 with spread x1.5 + slippage"))
    folds = ev.fold_net_profits
    share = sum(p > 0 for p in folds) / len(folds) if folds else 0.0
    res.append(GateResult("G7", bool(folds) and share >= th.g7_min_profitable_folds,
                          share, f"profitable folds >= {th.g7_min_profitable_folds:.0%}"))
    seeds = ev.seed_val_net_profits
    good = sum(p > 0 for p in seeds)
    g8 = (len(seeds) >= th.g8_seeds and good >= th.g8_min_profitable_seeds) or \
        ev.ensemble_passes
    res.append(GateResult("G8", g8, {"profitable": good, "seeds": len(seeds),
                                     "ensemble_passes": ev.ensemble_passes},
                          f">= {th.g8_min_profitable_seeds} of {th.g8_seeds} seeds "
                          "profitable on validation, or the ensemble passes"))
    g9 = ev.all_trials_logged and _known(ev.trials_logged, ev.dsr)
    res.append(GateResult("G9", g9, {"trials": ev.trials_logged, "dsr": ev.dsr},
                          "all trials logged and the Deflated Sharpe Ratio reported"))
    verdict = PASS if all(r.passed for r in res) else NO_EDGE
    return {"verdict": verdict, "gates": [asdict(r) for r in res],
            "thresholds": asdict(th)}
