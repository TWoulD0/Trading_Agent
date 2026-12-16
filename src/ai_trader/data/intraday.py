"""M5h: small-chart bars (M1, M5, M15, M30) with proven UTC times, sealed data left out.

The broker clock belongs to the server, so the rule proven on the symbol's H1 bars is
used (D-021). It is checked, not assumed: the small bars are added up to hours and must
equal the proven H1 bars (``h1_agreement``).

**The sealed period is never stored here.** ``cut_to_day`` drops every bar after the last
VALIDATION day, so the research code cannot see newer data even by mistake (D-154).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ai_trader.data.bars import apply_offsets
from ai_trader.data.timezone import OffsetProof, offsets_for

logger = logging.getLogger(__name__)

INTRADAY_TIMEFRAMES: tuple[str, ...] = ("M30", "M15", "M5", "M1")
CHUNK_DAYS = 60
MIN_H1_AGREEMENT = 0.99
PRICE_TOLERANCE = 1e-6
NEW_YORK = "America/New_York"
DAY_SHIFT = pd.Timedelta(hours=7)  # NY 17:00 -> 00:00: the gold trading day


class IntradayError(ValueError):
    """Raised when small-chart bars cannot be used safely."""


def _fail(msg: str) -> IntradayError:
    logger.error(msg)
    return IntradayError(msg)


def read_in_chunks(read: Callable[[datetime, datetime], pd.DataFrame], start: datetime,
                   end: datetime, chunk_days: int = CHUNK_DAYS) -> pd.DataFrame:
    """Join ``read(a, b)`` over ``start .. end`` (raw broker times), without repeats."""
    if not start < end:
        raise _fail("start must be before end")
    parts = []
    a = start
    while a < end:
        b = min(a + timedelta(days=chunk_days), end)
        parts.append(read(a, b))
        a = b
    bars = pd.concat(parts, ignore_index=True)
    bars = bars.drop_duplicates(subset="time_raw", keep="first")
    return bars.sort_values("time_raw").reset_index(drop=True)


def cut_to_day(bars: pd.DataFrame, last_day: str) -> pd.DataFrame:
    """Keep trading days up to ``last_day`` (a trading day ends at 17:00 New York)."""
    ny = pd.DatetimeIndex(bars["time_utc"]).tz_convert(NEW_YORK).tz_localize(None)
    day = (ny + DAY_SHIFT).floor("D")
    return bars[np.asarray(day <= pd.Timestamp(last_day))].reset_index(drop=True)


def prove_small_bars(raw: pd.DataFrame, proof: OffsetProof, last_day: str) -> pd.DataFrame:
    """Proven UTC times on raw small bars, cut to the last allowed trading day."""
    return cut_to_day(apply_offsets(raw, offsets_for(raw, proof)), last_day)


def h1_agreement(small: pd.DataFrame, h1: pd.DataFrame) -> dict[str, float]:
    """Share of hours whose open, high, low and close from the small bars equal H1."""
    hour = pd.DatetimeIndex(small["time_utc"]).floor("h")
    g = small.groupby(hour)
    agg = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(),
                        "low": g["low"].min(), "close": g["close"].last()})
    ref = h1.set_index(pd.DatetimeIndex(h1["time_utc"]))[["open", "high", "low", "close"]]
    ref = ref[(ref.index >= agg.index[0]) & (ref.index <= agg.index[-1])]
    both = agg.index.intersection(ref.index)
    if not len(both):
        raise _fail("the small bars and the H1 bars share no hour")
    same = (agg.loc[both] - ref.loc[both]).abs().le(PRICE_TOLERANCE).all(axis=1)
    return {"h1_hours": float(len(ref)), "shared_hours": float(len(both)),
            "coverage": len(both) / len(ref), "equal_share": float(same.mean())}


def check_agreement(agreement: dict[str, float]) -> None:
    for key in ("coverage", "equal_share"):
        if agreement[key] < MIN_H1_AGREEMENT:
            raise _fail(f"small bars do not match the proven H1 bars: {key} "
                        f"{agreement[key]:.4f} < {MIN_H1_AGREEMENT}")
