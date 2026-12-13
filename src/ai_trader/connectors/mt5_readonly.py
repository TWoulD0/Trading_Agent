"""Read-only MT5 reader (plan §7.1). Local Windows PC only.

What it does: attach to the running MT5 terminal with its existing login, read the
terminal version, whether the account is demo, the gold symbol's specs, past bars and
the latest tick time. Nothing else.

What it never does: send or check orders, log in with a password, change any terminal
or account setting, or add symbols to Market Watch. It stops (fail closed) if the
account is not a demo account. No login number or other secret is returned or logged.

``MetaTrader5`` is imported only inside functions, so this module loads on Linux.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from ai_trader.data.bars import empty_offsets

logger = logging.getLogger(__name__)

TIMEFRAME_NAMES: tuple[str, ...] = ("H1", "H4", "D1")
GOLD_PREFERENCE: tuple[str, ...] = ("GOLD", "GOLD#", "XAUUSD", "XAUUSD#")
TRADE_MODE_NAMES = {0: "demo", 1: "contest", 2: "real"}
DEMO_TRADE_MODE = 0
# The terminal rejects very large counts ("Invalid params") when "Max. bars in chart" is
# Unlimited (10,000,000). One million H1 bars is over 150 years, far above any history.
REQUEST_CAP = 1_000_000


class MT5ReadError(RuntimeError):
    """Raised when a read-only MT5 call fails or a safety check does not pass."""


def _load() -> Any:
    try:
        import MetaTrader5 as mt5  # noqa: PLC0415 - only here, by project rule
    except ImportError as exc:
        msg = "MetaTrader5 package is not installed (pip install -e \".[dev,mt5]\" on Windows)"
        logger.error(msg)
        raise MT5ReadError(msg) from exc
    return mt5


def _fail(mt5: Any, what: str) -> MT5ReadError:
    err = mt5.last_error()
    msg = f"MT5 {what} failed: last_error={err}"
    logger.error(msg)
    return MT5ReadError(msg)


@contextmanager
def connect() -> Iterator[Any]:
    """Attach to the running terminal (existing login, no password). Always shuts down."""
    mt5 = _load()
    if not mt5.initialize():
        raise _fail(mt5, "initialize()")
    try:
        yield mt5
    finally:
        mt5.shutdown()
        logger.info("MT5 shutdown done")


@dataclass
class TerminalSummary:
    package_version: str
    terminal_version: str
    terminal_build: int
    connected: bool
    max_bars: int
    algo_trading_enabled: bool  # reported only; never changed
    company: str


@dataclass
class AccountSummary:
    trade_mode: str
    currency: str
    leverage: int
    margin_mode: int


def terminal_summary(mt5: Any) -> TerminalSummary:
    version = mt5.version()
    if version is None:
        raise _fail(mt5, "version()")
    info = mt5.terminal_info()
    if info is None:
        raise _fail(mt5, "terminal_info()")
    return TerminalSummary(
        package_version=str(getattr(mt5, "__version__", "unknown")),
        terminal_version=f"{version[0]}.{version[1]}",
        terminal_build=int(version[1]),
        connected=bool(info.connected),
        max_bars=int(info.maxbars),
        algo_trading_enabled=bool(info.trade_allowed),
        company=str(info.company),
    )


def account_summary(mt5: Any) -> AccountSummary:
    """Redacted account info. Raises unless the account is a demo account."""
    info = mt5.account_info()
    if info is None:
        raise _fail(mt5, "account_info()")
    mode = TRADE_MODE_NAMES.get(int(info.trade_mode), f"unknown({info.trade_mode})")
    summary = AccountSummary(mode, str(info.currency), int(info.leverage), int(info.margin_mode))
    if int(info.trade_mode) != DEMO_TRADE_MODE:
        msg = f"account trade mode is {mode!r}, not demo. Stopping (demo only)."
        logger.error(msg)
        raise MT5ReadError(msg)
    return summary


def resolve_gold_symbol(mt5: Any, wanted: str | None = None) -> str:
    """Return the gold symbol name. ``wanted`` forces a name and must exist."""
    symbols = mt5.symbols_get()
    if symbols is None:
        raise _fail(mt5, "symbols_get()")
    names = [s.name for s in symbols]
    if wanted:
        if wanted not in names:
            msg = f"symbol {wanted!r} not found in the terminal"
            logger.error(msg)
            raise MT5ReadError(msg)
        return wanted
    for pref in GOLD_PREFERENCE:
        if pref in names:
            return pref
    candidates = sorted(n for n in names if "GOLD" in n.upper() or "XAU" in n.upper())
    msg = f"no plain gold symbol; candidates: {candidates}. Pass --symbol."
    logger.error(msg)
    raise MT5ReadError(msg)


SPEC_FIELDS: tuple[str, ...] = (
    "name", "description", "path", "digits", "point", "trade_contract_size",
    "volume_min", "volume_max", "volume_step", "spread", "spread_float",
    "trade_stops_level", "trade_freeze_level", "swap_long", "swap_short", "swap_mode",
    "swap_rollover3days", "margin_initial", "margin_maintenance", "margin_hedged",
    "trade_calc_mode", "trade_mode", "currency_base", "currency_profit", "currency_margin",
    "trade_tick_size", "trade_tick_value", "visible",
)


def symbol_specs(mt5: Any, symbol: str) -> dict[str, Any]:
    info = mt5.symbol_info(symbol)
    if info is None:
        raise _fail(mt5, f"symbol_info({symbol!r})")
    specs = {f: getattr(info, f) for f in SPEC_FIELDS if hasattr(info, f)}
    if not specs.get("visible", False):
        msg = (f"{symbol} is not in Market Watch. Owner: add it by hand "
               "(View > Market Watch > right click > Symbols). The bot does not change it.")
        logger.error(msg)
        raise MT5ReadError(msg)
    return specs


@dataclass
class BarsResult:
    timeframe: str
    max_bars_setting: int
    requested: int
    returned: int
    dropped_forming_bar: bool
    hit_bar_limit: bool  # returned == "Max. bars in chart": history may be cut

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def rates_to_bars(rates: Any) -> pd.DataFrame:
    """Convert an MT5 rates array to the bar table. Times stay as the broker wrote them."""
    frame = pd.DataFrame(rates)
    raw = pd.to_datetime(frame["time"], unit="s")  # naive: broker time, NOT assumed UTC
    return pd.DataFrame({
        "time_raw": raw,
        "utc_offset_h": empty_offsets(len(frame)),
        "time_utc": pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]"),
        "open": frame["open"].astype(float),
        "high": frame["high"].astype(float),
        "low": frame["low"].astype(float),
        "close": frame["close"].astype(float),
        "spread_points": frame["spread"].astype("Int64"),
        "tick_volume": frame["tick_volume"].astype("Int64"),
    })


def copy_bars(mt5: Any, symbol: str, timeframe: str, max_bars: int) -> tuple[pd.DataFrame,
                                                                               BarsResult]:
    """Read all bars the terminal gives (up to ``max_bars``); drop the still-forming bar.

    ``max_bars`` is the terminal's "Max. bars in chart" setting (read, never changed).
    """
    if timeframe not in TIMEFRAME_NAMES:
        msg = f"timeframe {timeframe!r} not supported; use {TIMEFRAME_NAMES}"
        logger.error(msg)
        raise MT5ReadError(msg)
    tf = getattr(mt5, f"TIMEFRAME_{timeframe}")
    requested = min(max_bars, REQUEST_CAP)
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, requested)
    if rates is None or len(rates) == 0:
        raise _fail(mt5, f"copy_rates_from_pos({symbol!r}, {timeframe})")
    bars = rates_to_bars(rates)
    returned = len(bars)
    bars = bars.iloc[:-1].reset_index(drop=True)  # last row is the bar still forming
    result = BarsResult(timeframe, max_bars, requested, returned, True,
                        returned >= requested)
    if result.hit_bar_limit:
        logger.warning("%s %s: got %d bars = request limit; history may be cut",
                       symbol, timeframe, returned)
    return bars, result


def latest_tick_raw(mt5: Any, symbol: str) -> datetime:
    """Latest tick time as the broker writes it (naive)."""
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise _fail(mt5, f"symbol_info_tick({symbol!r})")
    millis = int(tick.time_msc) if getattr(tick, "time_msc", 0) else int(tick.time) * 1000
    return datetime.fromtimestamp(millis / 1000, UTC).replace(tzinfo=None)


def copy_ticks(mt5: Any, symbol: str, start_raw: datetime, end_raw: datetime) -> pd.DataFrame:
    """Read bid/ask ticks between two raw (broker-clock) times. Read-only.

    MT5 reads the given times on its own clock, so we pass raw times marked UTC and get
    raw times back. Columns: ``time_raw`` (naive), ``bid``, ``ask``.
    """
    rates = mt5.copy_ticks_range(symbol, start_raw.replace(tzinfo=UTC),
                                 end_raw.replace(tzinfo=UTC), mt5.COPY_TICKS_INFO)
    if rates is None or len(rates) == 0:
        raise _fail(mt5, f"copy_ticks_range({symbol!r})")
    frame = pd.DataFrame(rates)
    return pd.DataFrame({
        "time_raw": pd.to_datetime(frame["time_msc"], unit="ms"),
        "bid": frame["bid"].astype(float),
        "ask": frame["ask"].astype(float),
    })


def copy_bars_range(mt5: Any, symbol: str, timeframe: str, start_raw: datetime,
                    end_raw: datetime) -> pd.DataFrame:
    """Read bars between two raw times (same clock rule as ``copy_ticks``)."""
    tf = getattr(mt5, f"TIMEFRAME_{timeframe}")
    rates = mt5.copy_rates_range(symbol, tf, start_raw.replace(tzinfo=UTC),
                                 end_raw.replace(tzinfo=UTC))
    if rates is None or len(rates) == 0:
        raise _fail(mt5, f"copy_rates_range({symbol!r}, {timeframe})")
    return rates_to_bars(rates)


def calc_profit(mt5: Any, symbol: str, side: int, lots: float, *, price_open: float,
                price_close: float) -> float:
    """MT5 ``order_calc_profit``: a pure calculation, it places nothing (plan §8.6)."""
    if side not in (1, -1):
        msg = "side must be +1 (buy) or -1 (sell)"
        logger.error(msg)
        raise MT5ReadError(msg)
    kind = mt5.ORDER_TYPE_BUY if side == 1 else mt5.ORDER_TYPE_SELL
    value = mt5.order_calc_profit(kind, symbol, lots, price_open, price_close)
    if value is None:
        raise _fail(mt5, f"order_calc_profit({symbol!r})")
    return float(value)


def calc_margin(mt5: Any, symbol: str, side: int, lots: float, price: float) -> float:
    """MT5 ``order_calc_margin``: a pure calculation, it places nothing (plan §8.6)."""
    if side not in (1, -1):
        msg = "side must be +1 (buy) or -1 (sell)"
        logger.error(msg)
        raise MT5ReadError(msg)
    kind = mt5.ORDER_TYPE_BUY if side == 1 else mt5.ORDER_TYPE_SELL
    value = mt5.order_calc_margin(kind, symbol, lots, price)
    if value is None:
        raise _fail(mt5, f"order_calc_margin({symbol!r})")
    return float(value)
