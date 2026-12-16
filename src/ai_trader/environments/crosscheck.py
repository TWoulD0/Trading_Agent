"""Compare simulator profit and margin with MT5's own calculators (plan §8.6).

The MT5 side is passed in as two functions, so this module never imports MT5. On the
owner's PC the CLI (``python -m ai_trader sim mt5-crosscheck``) passes
``connectors.mt5_readonly.calc_profit`` / ``calc_margin``. Those call MT5's
``order_calc_profit`` / ``order_calc_margin``, which only calculate.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass

from ai_trader.environments.specs import CALC_MODE_FOREX, AccountSpec, SymbolSpec
from ai_trader.risk.sizing import margin_required

logger = logging.getLogger(__name__)

PROFIT_ABS_TOL = 0.01  # USD: MT5 rounds money to cents
PROFIT_REL_TOL = 1e-6
MARGIN_REL_TOL = 0.005  # 0.5%

ProfitFn = Callable[[int, float, float, float], float]  # side, lots, open, close
MarginFn = Callable[[int, float, float], float]  # side, lots, price


@dataclass(frozen=True)
class Case:
    side: int
    lots: float
    price_open: float
    price_close: float


# Prices span the fixture range (about 2000-2400) and today's level; lots span min..large.
SAMPLE_CASES: tuple[Case, ...] = (
    Case(1, 0.01, 2030.00, 2031.00),
    Case(-1, 0.01, 2030.00, 2031.00),
    Case(1, 0.013, 2150.55, 2101.10),
    Case(-1, 0.027, 2350.25, 2310.75),
    Case(1, 0.5, 2400.00, 2400.01),
    Case(-1, 1.0, 2000.00, 2050.00),
    Case(1, 2.345, 4200.00, 4185.30),
    Case(-1, 0.1, 4200.00, 4250.00),
)


# Forex pairs (EURUSD): prices across the pair's long-run range, same lot sizes (M5b).
FX_SAMPLE_CASES: tuple[Case, ...] = (
    Case(1, 0.01, 1.08300, 1.08310),
    Case(-1, 0.01, 1.08300, 1.08310),
    Case(1, 0.013, 1.10555, 1.10110),
    Case(-1, 0.027, 1.17025, 1.16075),
    Case(1, 0.5, 1.25000, 1.25001),
    Case(-1, 1.0, 1.00000, 1.05000),
    Case(1, 2.345, 1.42000, 1.41853),
    Case(-1, 0.1, 0.96000, 0.97000),
)


# Cash indices (M5f): contract size 1 and a 0.1-lot minimum. Smaller lots are not tradeable
# and their margin is a few cents, where MT5's rounding to cents is over the tolerance.
INDEX_SAMPLE_CASES: tuple[Case, ...] = (
    Case(1, 0.1, 5030.00, 5031.00),
    Case(-1, 0.1, 5030.00, 5031.00),
    Case(1, 0.3, 2150.55, 2101.10),
    Case(-1, 0.7, 2350.25, 2310.75),
    Case(1, 0.5, 6900.00, 6900.01),
    Case(-1, 1.0, 12000.00, 12050.00),
    Case(1, 2.3, 25700.00, 25585.30),
    Case(-1, 10.0, 4200.00, 4250.00),
)


def sample_cases_for(spec: SymbolSpec) -> tuple[Case, ...]:
    """Cases at the symbol's price level and lot sizes: forex, cash index, or gold."""
    if spec.calc_mode == CALC_MODE_FOREX:
        return FX_SAMPLE_CASES
    return INDEX_SAMPLE_CASES if spec.volume_min >= 0.1 else SAMPLE_CASES


def sim_profit(case: Case, spec: SymbolSpec) -> float:
    return case.side * (case.price_close - case.price_open) * spec.contract_size * case.lots


def sim_margin(case: Case, spec: SymbolSpec, account: AccountSpec) -> float:
    return margin_required(case.lots, case.price_open, spec, account)


@dataclass(frozen=True)
class CaseResult:
    case: Case
    sim_profit: float
    mt5_profit: float
    profit_ok: bool
    sim_margin: float
    mt5_margin: float
    margin_ok: bool


def compare(cases: tuple[Case, ...] | list[Case], spec: SymbolSpec, account: AccountSpec,
            mt5_profit: ProfitFn, mt5_margin: MarginFn) -> dict[str, object]:
    """Run every case through both sides. ``passed`` is True only if all cases match."""
    results: list[CaseResult] = []
    for case in cases:
        sp = sim_profit(case, spec)
        mp = mt5_profit(case.side, case.lots, case.price_open, case.price_close)
        sm = sim_margin(case, spec, account)
        mm = mt5_margin(case.side, case.lots, case.price_open)
        profit_ok = abs(sp - mp) <= max(PROFIT_ABS_TOL, PROFIT_REL_TOL * abs(mp))
        margin_ok = mm > 0 and abs(sm - mm) <= MARGIN_REL_TOL * mm
        results.append(CaseResult(case, sp, mp, profit_ok, sm, mm, margin_ok))
    passed = all(r.profit_ok and r.margin_ok for r in results)
    ratios = [r.mt5_margin / r.sim_margin for r in results if r.sim_margin > 0]
    if not passed:
        logger.error("MT5 cross-check failed on %d of %d cases",
                     sum(not (r.profit_ok and r.margin_ok) for r in results), len(results))
    return {
        "passed": passed,
        "leverage_used": account.leverage,
        "margin_rate_used": account.margin_rate,
        # If margins differ by one constant factor, this is the missing margin rate.
        "mt5_over_sim_margin": ratios,
        "cases": [asdict(r) for r in results],
    }
