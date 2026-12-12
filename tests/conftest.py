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
