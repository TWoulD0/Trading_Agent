"""M5f: silver, US indices and oil. Specs, swap in money per lot, hours and costs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_trader.data import instruments
from ai_trader.environments import crosscheck
from ai_trader.environments.market_data import CostConfig, default_costs
from ai_trader.environments.specs import SpecError, load_symbol_spec, symbol_spec_from_mapping
from ai_trader.evaluation.stress import G6_CASE, stressed_costs

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SYMBOLS = ("SILVER", "US500Cash", "US100Cash", "OILCash")


def _raw(symbol: str) -> dict:
    path = FIXTURES / f"xm_{symbol.lower()}_specs.json"
    return dict(json.loads(path.read_text(encoding="utf-8"))["specs"])


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_specs_load_and_swap_money_is_unchanged(symbol: str) -> None:
    raw = _raw(symbol)
    spec = load_symbol_spec(FIXTURES / f"xm_{symbol.lower()}_specs.json")
    assert spec.name == symbol and spec.swap_mode == 1
    money = spec.swap_long_points * spec.money_per_point_per_lot
    want = raw["swap_long"] * (spec.money_per_point_per_lot if raw["swap_mode"] == 1 else 1.0)
    assert money == pytest.approx(want)
    assert spec.session is instruments.instrument(symbol).session


def test_index_swap_numbers_and_friday_triple() -> None:
    spec = symbol_spec_from_mapping(_raw("US500Cash"))
    assert spec.swap_long_points == pytest.approx(-131.0)  # -1.31 USD per lot, point 0.01
    assert spec.swap_short_points == pytest.approx(23.0)
    assert spec.triple_swap_python_weekday == 4  # Friday


def test_money_swap_in_another_currency_is_refused() -> None:
    with pytest.raises(SpecError, match="only for USD"):
        symbol_spec_from_mapping(_raw("US500Cash") | {"currency_margin": "EUR"})


def test_hours_come_from_the_path() -> None:
    s = instruments.session_from_path("Derivatives\\Cash\\Cash Indices\\US500Cash")
    gold = instruments.METALS
    assert (s.week_open_hour_ny, s.week_close_hour_ny, s.daily_break_hour_ny) == (
        gold.week_open_hour_ny, gold.week_close_hour_ny, gold.daily_break_hour_ny)


def test_slippage_is_never_below_the_frozen_default() -> None:
    for inst in instruments.INSTRUMENTS.values():
        assert inst.slippage_points >= 5.0 and inst.spread_uplift >= 1.0
    costs = default_costs(symbol_spec_from_mapping(_raw("US500Cash")))
    assert costs.slippage_points == 20.0
    assert stressed_costs(costs, G6_CASE).slippage_points == pytest.approx(60.0)  # x3


def test_stress_for_the_default_slippage_did_not_change() -> None:
    for base, want in ((5.0, 15.0), (0.0, 10.0)):
        got = stressed_costs(CostConfig(slippage_points=base), G6_CASE)
        assert got.slippage_points == pytest.approx(want)


def test_index_crosscheck_cases_use_tradeable_lots() -> None:
    for symbol in SYMBOLS:
        spec = symbol_spec_from_mapping(_raw(symbol))
        cases = crosscheck.sample_cases_for(spec)
        assert len(cases) == 8
        assert all(c.lots >= spec.volume_min for c in cases)
