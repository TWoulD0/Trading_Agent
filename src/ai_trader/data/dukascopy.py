"""Import Dukascopy candle CSV files that the owner downloaded by hand (plan §7.2).

We do not download from Dukascopy with a script: their Terms of Use (section 3, read
2026-12-12) forbid automated downloading without written consent. See DECISIONS.md.

Expected export: one BID file and one ASK file, same instrument and timeframe, times in
GMT/UTC (not "local time"). Header like ``Gmt time,Open,High,Low,Close,Volume`` with
times like ``01.01.2024 00:00:00.000``. Other layouts fail closed with a clear error.

Dukascopy fills closed-market hours with flat zero-volume candles. Those are not real
bars, so they are dropped (and counted), never kept as data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ai_trader.data.bars import empty_offsets

logger = logging.getLogger(__name__)

TIME_HEADERS_UTC: tuple[str, ...] = ("gmt time", "utc", "time (utc)", "time (gmt)")
TIME_HEADERS_REJECT: tuple[str, ...] = ("local time",)
TIME_FORMATS: tuple[str, ...] = ("%d.%m.%Y %H:%M:%S.%f", "%d.%m.%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S",
                                 "%Y.%m.%d %H:%M:%S")
PRICE_HEADERS: tuple[str, ...] = ("open", "high", "low", "close")


class DukascopyImportError(ValueError):
    """Raised when a Dukascopy file is not in the expected format."""


def _fail(msg: str) -> DukascopyImportError:
    logger.error(msg)
    return DukascopyImportError(msg)


def _parse_times(values: pd.Series, path: Path) -> pd.Series:
    text = values.astype(str).str.strip()
    text = text.str.replace(r"\s*(GMT|UTC)([+-]0{1,2}(:?00)?)?$", "", regex=True)
    for fmt in TIME_FORMATS:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if parsed.notna().all():
            return parsed
    raise _fail(f"{path.name}: time values are not in a known format, e.g. {text.iloc[0]!r}")


def read_side(path: Path) -> pd.DataFrame:
    """Read one BID or ASK CSV. Returns columns time, open, high, low, close, volume."""
    if not path.is_file():
        raise _fail(f"file not found: {path}")
    raw = pd.read_csv(path)
    cols = {c: c.strip().lower() for c in raw.columns}
    raw = raw.rename(columns=cols)
    names = list(raw.columns)
    if any(h in names for h in TIME_HEADERS_REJECT):
        raise _fail(f"{path.name}: times are local time. Export again with GMT/UTC time.")
    time_col = next((h for h in TIME_HEADERS_UTC if h in names), None)
    if time_col is None:
        raise _fail(f"{path.name}: no GMT/UTC time column in header {names}")
    missing = [h for h in PRICE_HEADERS if h not in names]
    if missing:
        raise _fail(f"{path.name}: missing price columns {missing}")
    out = pd.DataFrame({"time": _parse_times(raw[time_col], path)})
    for col in PRICE_HEADERS:
        out[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)
    out["volume"] = pd.to_numeric(raw["volume"], errors="coerce") if "volume" in names \
        else float("nan")
    if out[list(PRICE_HEADERS)].isna().any().any():
        raise _fail(f"{path.name}: some prices are not numbers")
    return out


@dataclass
class ImportSummary:
    bid_rows: int
    ask_rows: int
    merged_rows: int
    only_bid: int
    only_ask: int
    flat_dropped: int


def _drop_flat_fillers(side: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    flat = (side["high"] == side["low"]) & (side["open"] == side["close"])
    filler = flat & (side["volume"].fillna(0) == 0)
    return side[~filler].reset_index(drop=True), int(filler.sum())


def import_bid_ask(bid_path: Path, ask_path: Path) -> tuple[pd.DataFrame, ImportSummary]:
    """Merge BID and ASK files into one bar table with UTC times."""
    bid, bid_flat = _drop_flat_fillers(read_side(bid_path))
    ask, ask_flat = _drop_flat_fillers(read_side(ask_path))
    for name, side in (("bid", bid), ("ask", ask)):
        if side["time"].duplicated().any():
            raise _fail(f"{name} file has duplicate times")
    merged = bid.merge(ask, on="time", how="inner", suffixes=("", "_ask"))
    merged = merged.sort_values("time").reset_index(drop=True)
    summary = ImportSummary(
        bid_rows=len(bid), ask_rows=len(ask), merged_rows=len(merged),
        only_bid=len(bid) - len(merged), only_ask=len(ask) - len(merged),
        flat_dropped=bid_flat + ask_flat,
    )
    if summary.only_bid or summary.only_ask:
        logger.warning("dukascopy: %d bid-only and %d ask-only bars left out",
                       summary.only_bid, summary.only_ask)
    times = merged["time"]
    bars = pd.DataFrame({
        "time_raw": times,
        "utc_offset_h": empty_offsets(len(merged)).fillna(0).astype("Int16"),
        "time_utc": times.dt.tz_localize("UTC"),
        "open": merged["open"], "high": merged["high"],
        "low": merged["low"], "close": merged["close"],
        "spread_points": pd.array([pd.NA] * len(merged), dtype="Int64"),
        "tick_volume": pd.array([pd.NA] * len(merged), dtype="Int64"),
        "ask_open": merged["open_ask"], "ask_high": merged["high_ask"],
        "ask_low": merged["low_ask"], "ask_close": merged["close_ask"],
        "source_volume": merged["volume"].astype(float),
    })
    return bars, summary
