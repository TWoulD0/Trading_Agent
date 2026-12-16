"""The bar table used everywhere in the data layer.

Columns (one row per completed bar, sorted by ``time_raw``):

- ``time_raw``: naive datetime, exactly as the source wrote it. For MT5 this may be
  broker server time written like UTC (plan §7.3), so it is never treated as UTC.
- ``utc_offset_h``: hours to subtract from ``time_raw`` to get UTC. Nullable until proven.
- ``time_utc``: timezone-aware UTC. Null until the offset is proven.
- ``open``, ``high``, ``low``, ``close``: bid prices.
- ``spread_points``: spread in points (MT5 ``spread`` column). Nullable.
- ``tick_volume``: tick count, not real volume.
- Optional ``ask_open``, ``ask_high``, ``ask_low``, ``ask_close`` (Dukascopy).
"""

from __future__ import annotations

import logging
from datetime import timedelta

import pandas as pd

logger = logging.getLogger(__name__)

TIMEFRAMES: dict[str, timedelta] = {
    "M1": timedelta(minutes=1),
    "M5": timedelta(minutes=5),
    "M15": timedelta(minutes=15),
    "M30": timedelta(minutes=30),
    "H1": timedelta(hours=1),
    "H4": timedelta(hours=4),
    "D1": timedelta(days=1),
}

PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
ASK_COLUMNS: tuple[str, ...] = ("ask_open", "ask_high", "ask_low", "ask_close")
REQUIRED_COLUMNS: tuple[str, ...] = (
    "time_raw",
    "utc_offset_h",
    "time_utc",
    *PRICE_COLUMNS,
    "spread_points",
    "tick_volume",
)


class BarDataError(ValueError):
    """Raised when a bar table does not have the expected shape."""


def _fail(msg: str) -> BarDataError:
    logger.error(msg)
    return BarDataError(msg)


def timeframe_delta(timeframe: str) -> timedelta:
    try:
        return TIMEFRAMES[timeframe]
    except KeyError:
        raise _fail(f"unknown timeframe {timeframe!r}; known: {sorted(TIMEFRAMES)}") from None


def empty_offsets(n: int) -> pd.Series:
    return pd.Series(pd.array([pd.NA] * n, dtype="Int16"))


def validate_bars(df: pd.DataFrame) -> None:
    """Check columns and dtypes. Raises ``BarDataError`` on any problem."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise _fail(f"bar table is missing columns: {missing}")
    if isinstance(df["time_raw"].dtype, pd.DatetimeTZDtype):
        raise _fail("time_raw must be naive (as the source wrote it), not timezone-aware")
    if not pd.api.types.is_datetime64_dtype(df["time_raw"]):
        raise _fail("time_raw must be a datetime column")
    utc = df["time_utc"]
    if not (isinstance(utc.dtype, pd.DatetimeTZDtype) and str(utc.dtype.tz) == "UTC"):
        raise _fail("time_utc must be timezone-aware UTC (it may hold nulls)")
    if str(df["utc_offset_h"].dtype) != "Int16":
        raise _fail("utc_offset_h must be nullable Int16")
    for col in PRICE_COLUMNS:
        if not pd.api.types.is_float_dtype(df[col]):
            raise _fail(f"{col} must be float")
    has_ask = [c for c in ASK_COLUMNS if c in df.columns]
    if has_ask and len(has_ask) != len(ASK_COLUMNS):
        raise _fail(f"ask columns must be all present or all absent, got {has_ask}")


def apply_offsets(df: pd.DataFrame, offsets_h: pd.Series) -> pd.DataFrame:
    """Return a copy with ``utc_offset_h`` and ``time_utc`` filled from per-row offsets.

    ``time_utc = time_raw - offset``. Rows with a null offset keep a null ``time_utc``.
    """
    if len(offsets_h) != len(df):
        raise _fail("offsets must have one value per row")
    out = df.copy()
    off = pd.Series(offsets_h.to_numpy(), index=out.index).astype("Int16")
    out["utc_offset_h"] = off
    hours = pd.to_timedelta(off.astype("Float64").to_numpy(dtype=float, na_value=float("nan")),
                            unit="h")
    out["time_utc"] = (out["time_raw"] - hours).dt.tz_localize("UTC")
    return out
