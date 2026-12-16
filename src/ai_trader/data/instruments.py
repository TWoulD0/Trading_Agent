"""Instruments the project knows: market hours, MT5 symbol names and cost facts.

The project started with gold only (M0-M5). From the M5b track on (D-101) other XM
symbols can be researched. Everything that differs between symbols lives here, so
the rest of the code is not gold-hardcoded:

- ``MarketSession``: when the market is open, in New York time (handles daylight
  saving). Gold (spot metals) opens Sunday 18:00 and pauses daily 17:00-18:00 New
  York. Forex opens Sunday 17:00 and has no daily pause. Both close Friday 17:00.
  The forex hours were checked on XM EURUSD bars in M5b (D-103).
- ``Instrument``: the measured spread uplift (mean tick spread / MT5 bar spread) and
  the names to look for in the terminal.

An unknown symbol or session is an error (fail closed): measure it first.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class InstrumentError(ValueError):
    """Raised for a symbol or market session the project has not measured."""


def _fail(msg: str) -> InstrumentError:
    logger.error(msg)
    return InstrumentError(msg)


@dataclass(frozen=True)
class MarketSession:
    name: str
    week_open_hour_ny: int  # Sunday, New York time
    week_close_hour_ny: int  # Friday, New York time
    daily_break_hour_ny: int | None  # a one-hour daily pause, or None


METALS = MarketSession("metals", week_open_hour_ny=18, week_close_hour_ny=17,
                       daily_break_hour_ny=17)
FX = MarketSession("fx", week_open_hour_ny=17, week_close_hour_ny=17, daily_break_hour_ny=None)
# XM cash indices and cash energies: the same hours as gold (checked on H1 bars, D-145).
CASH_CFD = MarketSession("cash_cfd", week_open_hour_ny=18, week_close_hour_ny=17,
                         daily_break_hour_ny=17)
SESSIONS: dict[str, MarketSession] = {s.name: s for s in (METALS, FX, CASH_CFD)}


def session_by_name(name: str) -> MarketSession:
    try:
        return SESSIONS[name]
    except KeyError:
        raise _fail(f"unknown market session {name!r}; known: {sorted(SESSIONS)}") from None


def session_from_path(path: str) -> MarketSession:
    """Market session from the MT5 symbol path, e.g. ``Forex\\Standard\\Majors\\EURUSD``."""
    parts = [p.lower() for p in path.replace("/", "\\").split("\\")]
    if "spot metals" in parts:
        return METALS
    if parts and parts[0] == "forex":
        return FX
    if "cash indices" in parts or "cash energies" in parts:
        return CASH_CFD
    raise _fail(f"no known market session for symbol path {path!r}; add one after checking "
                "the bars (fail closed)")


@dataclass(frozen=True)
class Instrument:
    symbol: str  # XM demo name
    session: MarketSession
    spread_uplift: float  # mean tick spread / MT5 bar spread (bar field is the minimum)
    uplift_evidence: str
    terminal_names: tuple[str, ...]  # names to try, in order, when none is given
    # Adverse slippage per fill. 5 points is the frozen default (A-005). Raised where 5
    # points is tiny next to the spread (D-146); never below 5.
    slippage_points: float = 5.0


INSTRUMENTS: dict[str, Instrument] = {
    "GOLD": Instrument("GOLD", METALS, 1.12, "D-025 (M1, one week of ticks, 2026-12)",
                       ("GOLD", "GOLD#", "XAUUSD", "XAUUSD#")),
    "EURUSD": Instrument("EURUSD", FX, 1.28, "D-104 (M5b, one week of ticks, 2026-12)",
                         ("EURUSD", "EURUSD#")),
    # M5f: one week of ticks each (2026-12-07..12), rounded up (D-146).
    "SILVER": Instrument("SILVER", METALS, 1.17, "D-146 (M5f, one week of ticks, 2026-12)",
                         ("SILVER",)),
    "US500Cash": Instrument("US500Cash", CASH_CFD, 1.01,
                            "D-146 (M5f, one week of ticks, 2026-12)", ("US500Cash",),
                            slippage_points=20.0),
    "US100Cash": Instrument("US100Cash", CASH_CFD, 1.01,
                            "D-146 (M5f, one week of ticks, 2026-12)", ("US100Cash",),
                            slippage_points=60.0),
    "OILCash": Instrument("OILCash", CASH_CFD, 1.08,
                          "D-146 (M5f, one week of ticks, 2026-12)", ("OILCash",)),
}


def instrument(symbol: str) -> Instrument:
    try:
        return INSTRUMENTS[symbol]
    except KeyError:
        raise _fail(f"symbol {symbol!r} is not measured yet; known: {sorted(INSTRUMENTS)}. "
                    "Measure its spread uplift and market hours first.") from None
