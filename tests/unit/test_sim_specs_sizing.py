"""Symbol specs, lot rounding, min/max volume, sizing caps and margin (plan §8.4)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ai_trader.environments.specs import AccountSpec, SpecError, load_symbol_spec
from ai_trader.risk.sizing import (
    RiskConfig,
    RiskConfigError,
    atr,
    margin_required,
    round_volume_down,
    size_position,
    stop_price,
)
from tests.sim_helpers import SPECS_FILE, xm_spec


def test_xm_spec_loads_with_expected_values():
    spec = xm_spec()
    assert spec.contract_size == 100.0
    assert spec.point == 0.01
    assert (spec.volume_min, spec.volume_step, spec.volume_max) == (0.01, 0.001, 50.0)
    assert spec.money_per_point_per_lot == pytest.approx(1.0)
    assert spec.triple_swap_python_weekday == 2  # MT5 3 = Wednesday = Python 2


@pytest.mark.parametrize(("key", "value"), [
    ("swap_mode", 2), ("trade_calc_mode", 0), ("currency_profit", "EUR"),
    ("trade_tick_value", 2.0), ("volume_step", 0.0), ("swap_rollover3days", 9),
])
def test_unmodelled_or_bad_specs_fail_closed(tmp_path, key, value):
    data = json.loads(SPECS_FILE.read_text())
    data["specs"][key] = value
    path = tmp_path / "specs.json"
    path.write_text(json.dumps(data))
    with pytest.raises(SpecError):
        load_symbol_spec(path)


def test_missing_spec_field_fails(tmp_path):
    data = json.loads(SPECS_FILE.read_text())
    del data["specs"]["volume_step"]
    path = tmp_path / "specs.json"
    path.write_text(json.dumps(data))
    with pytest.raises(SpecError, match="volume_step"):
        load_symbol_spec(path)


@pytest.mark.parametrize(("lots", "expected"), [
    (0.0419, 0.041), (0.03, 0.03), (0.03 - 1e-13, 0.03), (0.0299999, 0.029), (0.0099, 0.009),
    (60.0, 50.0), (-1.0, 0.0), (math.nan, 0.0), (1.23456, 1.234),
])
def test_round_volume_down(lots, expected):
    # Rounds down to the step only; the minimum volume is checked by size_position.
    # Float noise (1e-13) is not a real shortfall, so 0.03 - 1e-13 stays 0.03.
    assert round_volume_down(lots, xm_spec()) == pytest.approx(expected, abs=1e-12)


def test_rounding_never_rounds_up():
    spec = xm_spec()
    rng = np.random.default_rng(3)
    for lots in rng.uniform(0, 60, 2000):
        out = round_volume_down(float(lots), spec)
        assert out <= lots + 1e-12
        assert out <= spec.volume_max
        assert abs(out / spec.volume_step - round(out / spec.volume_step)) < 1e-6


def test_risk_sizing_loses_risk_budget_at_stop():
    spec, acct = xm_spec(), AccountSpec()
    res = size_position(10_000, 10_000, 2000.0, 6.0, spec=spec, account=acct, risk=RiskConfig())
    assert res.ok and res.lots == pytest.approx(0.041)
    assert res.lots * 6.0 * spec.contract_size <= 25.0  # 0.25% of 10,000


def test_exposure_cap_binds():
    spec, acct = xm_spec(), AccountSpec()
    # Tiny stop: risk sizing wants 2.5 lots, 1.0x notional allows 0.05.
    res = size_position(10_000, 10_000, 2000.0, 0.1, spec=spec, account=acct, risk=RiskConfig())
    assert res.ok and res.lots == pytest.approx(0.05)
    assert res.lots * spec.contract_size * 2000.0 <= 10_000 + 1e-9


def test_below_min_volume_is_no_trade():
    res = size_position(1_000, 1_000, 2000.0, 6.0, spec=xm_spec(), account=AccountSpec(),
                        risk=RiskConfig())
    assert not res.ok and res.reason == "below_min_volume" and res.lots == 0.0


def test_margin_rejection():
    acct = AccountSpec(initial_balance=3_000, leverage=1)
    res = size_position(3_000, 3_000, 2000.0, 6.0, spec=xm_spec(), account=acct,
                        risk=RiskConfig(risk_fraction=0.005))
    assert not res.ok and res.reason == "insufficient_margin"


def test_margin_buffer_caps_size():
    acct = AccountSpec(initial_balance=10_000, leverage=2)
    risk = RiskConfig(margin_buffer=0.5)
    res = size_position(10_000, 10_000, 2000.0, 0.1, spec=xm_spec(), account=acct, risk=risk)
    assert res.ok
    assert margin_required(res.lots, 2000.0, xm_spec(), acct) <= 0.5 * 10_000 + 1e-9


def test_fixed_lots_still_capped():
    res = size_position(10_000, 10_000, 2000.0, 6.0, spec=xm_spec(), account=AccountSpec(),
                        risk=RiskConfig(fixed_lots=5.0))
    assert res.ok and res.lots == pytest.approx(0.05)


@pytest.mark.parametrize("kwargs", [
    {"risk_fraction": 0.006}, {"risk_fraction": 0.0}, {"stop_atr_mult": 0.0},
    {"max_exposure": 1.5}, {"margin_buffer": 0.0}, {"fixed_lots": -1.0}, {"atr_period": 0},
])
def test_risk_config_limits(kwargs):
    with pytest.raises(RiskConfigError):
        RiskConfig(**kwargs)


def test_owner_may_approve_half_percent():
    assert RiskConfig(risk_fraction=0.005).risk_fraction == 0.005


def test_no_stop_no_trade():
    for dist in (0.0, -1.0, math.nan):
        res = size_position(10_000, 10_000, 2000.0, dist, spec=xm_spec(),
                            account=AccountSpec(), risk=RiskConfig())
        assert res.reason == "no_stop"


def test_stop_price_both_sides():
    risk = RiskConfig()
    assert stop_price(1, 2000.0, 2.0, risk) == pytest.approx(1994.0)
    assert stop_price(-1, 2000.0, 2.0, risk) == pytest.approx(2006.0)
    with pytest.raises(ValueError):
        stop_price(1, 2000.0, math.nan, risk)


def test_atr_is_causal_and_correct():
    high = np.array([2.0, 3.0, 4.0, 10.0, 5.0])
    low = np.array([1.0, 1.0, 2.0, 3.0, 4.0])
    close = np.array([1.5, 2.5, 3.0, 4.0, 4.5])
    out = atr(high, low, close, 2)
    assert np.isnan(out[:2]).all()
    # TR: [1, 2, 2, 7, 1]
    assert out[2] == pytest.approx(2.0)
    assert out[3] == pytest.approx(4.5)
    assert out[4] == pytest.approx(4.0)
    changed = high.copy()
    changed[4] = 100.0
    assert atr(changed, low, close, 2)[:4] == pytest.approx(out[:4], nan_ok=True)


def test_account_spec_rejects_bad_values():
    for kwargs in ({"leverage": 0.5}, {"initial_balance": 0}, {"currency": "EUR"},
                   {"margin_rate": 0}):
        with pytest.raises(SpecError):
            AccountSpec(**kwargs)
