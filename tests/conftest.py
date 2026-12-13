"""Shared test helpers.

Forbidden names are built from parts so that test files never contain them as
literal text (the safety scan covers tests too).
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

MT5 = "Meta" + "Trader5"
SEND = "order" + "_send"
CHECK = "order" + "_check"
TA_DEAL = "TRADE" + "_ACTION_DEAL"
BUY, SELL, CLOSE = "B" + "uy", "S" + "ell", "C" + "lose"
MQL_SEND = "Order" + "Send"
MQL_TRADE = "C" + "Trade"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def xm_md():
    """The real XM fixture prepared for the simulator (default costs)."""
    from ai_trader.environments.market_data import CostConfig, prepare_market_data  # noqa: PLC0415
    from tests.sim_helpers import xm_bars_proven, xm_spec  # noqa: PLC0415

    return prepare_market_data(xm_bars_proven(), xm_spec(), CostConfig())
