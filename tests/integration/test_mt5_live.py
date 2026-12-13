"""Manual, local, read-only MT5 checks. Never run in CI (marker ``live``).

Run on the owner's PC with the XM app open and logged in to the demo account:
``pytest -m live tests/integration``
"""

from __future__ import annotations

import pytest

from ai_trader.connectors import mt5_readonly as mr

pytestmark = pytest.mark.live


def test_live_read_only_attach_is_demo_and_reads_bars():
    with mr.connect() as mt5:
        assert mr.account_summary(mt5).trade_mode == "demo"
        term = mr.terminal_summary(mt5)
        name = mr.resolve_gold_symbol(mt5)
        bars, result = mr.copy_bars(mt5, name, "D1", term.max_bars)
    assert len(bars) > 100
    assert bars["time_utc"].isna().all()
    assert not result.hit_bar_limit


def test_live_crosscheck_profit_and_margin():
    """Plan §8.6: simulator vs MT5 order_calc_profit / order_calc_margin (calculators)."""
    from ai_trader.environments import crosscheck  # noqa: PLC0415
    from ai_trader.environments.specs import AccountSpec, symbol_spec_from_mapping  # noqa: PLC0415

    with mr.connect() as mt5:
        acct = mr.account_summary(mt5)
        name = mr.resolve_gold_symbol(mt5)
        spec = symbol_spec_from_mapping(mr.symbol_specs(mt5, name))
        report = crosscheck.compare(
            crosscheck.SAMPLE_CASES, spec, AccountSpec(leverage=float(acct.leverage)),
            lambda s, lots, a, b: mr.calc_profit(mt5, name, s, lots, price_open=a,
                                                 price_close=b),
            lambda s, lots, p: mr.calc_margin(mt5, name, s, lots, p),
        )
    assert report["passed"], report
