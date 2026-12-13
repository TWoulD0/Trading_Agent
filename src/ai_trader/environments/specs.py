"""Symbol and account specs used by the simulator.

Symbol specs come from MT5 ``symbol_info`` (saved by M1, for example
``tests/fixtures/xm_gold_specs.json``). Only the modes we can model exactly are accepted;
anything else is an error (fail closed).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# MT5 enum values (MetaTrader 5 docs, ENUM_SYMBOL_SWAP_MODE and ENUM_SYMBOL_CALC_MODE).
SWAP_MODE_POINTS = 1
CALC_MODE_CFDLEVERAGE = 4
# MT5 ENUM_DAY_OF_WEEK: 0 = Sunday ... 6 = Saturday.
MT5_WEEKDAY_NAMES = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                     "Saturday")


class SpecError(ValueError):
    """Raised when specs are missing, inconsistent or use a mode we cannot model."""


def _fail(msg: str) -> SpecError:
    logger.error(msg)
    return SpecError(msg)


@dataclass(frozen=True)
class SymbolSpec:
    name: str
    digits: int
    point: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    swap_long_points: float
    swap_short_points: float
    swap_mode: int
    swap_rollover3days: int  # MT5 weekday, 0 = Sunday
    calc_mode: int
    tick_size: float
    tick_value: float
    currency_profit: str
    currency_margin: str

    def __post_init__(self) -> None:
        positive = {
            "point": self.point, "contract_size": self.contract_size,
            "volume_min": self.volume_min, "volume_max": self.volume_max,
            "volume_step": self.volume_step, "tick_size": self.tick_size,
            "tick_value": self.tick_value,
        }
        for key, value in positive.items():
            if not value > 0:
                raise _fail(f"symbol spec {key} must be positive, got {value}")
        if self.volume_min > self.volume_max:
            raise _fail("volume_min is larger than volume_max")
        if self.swap_mode != SWAP_MODE_POINTS:
            raise _fail(f"swap_mode {self.swap_mode} is not modelled (only points = 1)")
        if self.calc_mode != CALC_MODE_CFDLEVERAGE:
            raise _fail(f"trade_calc_mode {self.calc_mode} is not modelled (only CFD leverage = 4)")
        if not 0 <= self.swap_rollover3days <= 6:
            raise _fail("swap_rollover3days must be an MT5 weekday 0..6")
        if self.currency_profit != "USD" or self.currency_margin != "USD":
            raise _fail("only USD profit and margin currency are modelled")
        # Money per 1.0 price move per lot must match tick value / tick size.
        per_price = self.tick_value / self.tick_size
        if abs(per_price - self.contract_size) > 1e-9 * self.contract_size:
            raise _fail(f"tick_value/tick_size ({per_price}) does not match contract size "
                        f"({self.contract_size}); profit formula would be wrong")

    @property
    def money_per_point_per_lot(self) -> float:
        return self.point * self.contract_size

    @property
    def triple_swap_python_weekday(self) -> int:
        """The same day as a Python weekday (0 = Monday)."""
        return (self.swap_rollover3days - 1) % 7


def symbol_spec_from_mapping(raw: dict[str, Any]) -> SymbolSpec:
    try:
        return SymbolSpec(
            name=str(raw["name"]),
            digits=int(raw["digits"]),
            point=float(raw["point"]),
            contract_size=float(raw["trade_contract_size"]),
            volume_min=float(raw["volume_min"]),
            volume_max=float(raw["volume_max"]),
            volume_step=float(raw["volume_step"]),
            swap_long_points=float(raw["swap_long"]),
            swap_short_points=float(raw["swap_short"]),
            swap_mode=int(raw["swap_mode"]),
            swap_rollover3days=int(raw["swap_rollover3days"]),
            calc_mode=int(raw["trade_calc_mode"]),
            tick_size=float(raw["trade_tick_size"]),
            tick_value=float(raw["trade_tick_value"]),
            currency_profit=str(raw["currency_profit"]),
            currency_margin=str(raw["currency_margin"]),
        )
    except KeyError as exc:
        raise _fail(f"symbol spec is missing field {exc.args[0]!r}") from exc


def load_symbol_spec(path: Path) -> SymbolSpec:
    """Read a specs JSON file written by M1 (``{"specs": {...}}`` or the bare mapping)."""
    if not path.is_file():
        raise _fail(f"symbol spec file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _fail(f"symbol spec file {path} is not valid JSON: {exc}") from exc
    raw = data.get("specs", data) if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        raise _fail(f"symbol spec file {path} has no specs mapping")
    return symbol_spec_from_mapping(raw)


@dataclass(frozen=True)
class AccountSpec:
    """Account values the margin formula needs. No login or other account data.

    ``leverage`` and ``margin_rate`` are not in the M1 fixture. The defaults were
    confirmed on the XM demo account by the local MT5 cross-check (plan §8.6,
    2026-12-13, D-038): leverage 100, GOLD margin rate 1.0.
    """

    initial_balance: float = 10_000.0
    leverage: float = 100.0
    margin_rate: float = 1.0  # MT5 initial margin rate for the symbol (1.0 = none extra)
    currency: str = "USD"

    def __post_init__(self) -> None:
        if not self.initial_balance > 0:
            raise _fail("initial_balance must be positive")
        if not self.leverage >= 1:
            raise _fail("leverage must be at least 1")
        if not self.margin_rate > 0:
            raise _fail("margin_rate must be positive")
        if self.currency != "USD":
            raise _fail("only a USD account is modelled")
