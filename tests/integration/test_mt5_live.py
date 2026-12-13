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
