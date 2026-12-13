"""Quality checks for bar tables (plan §7.4).

Finds duplicates, unsorted rows, impossible prices, zero or negative spreads,
stale runs and missing bars. Gaps are classified (weekend, daily break, holiday,
missing) but never filled: we never invent candles. Gaps are marked with the
``gap_before`` mask so later code never forward-fills across them.

Gap classes are based on UTC time when ``time_utc`` is known, otherwise on the raw
time (and the report says so).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any

import pandas as pd

from ai_trader.data.bars import PRICE_COLUMNS, timeframe_delta, validate_bars

logger = logging.getLogger(__name__)

# Gold daily break is around 21:00-23:00 UTC (17:00 New York, moves with US DST).
DAILY_BREAK_UTC_HOURS: frozenset[int] = frozenset({20, 21, 22, 23})
MAX_DAILY_BREAK = timedelta(hours=3)
# Weekend: Friday close to Sunday open is about 47-50 hours.
MIN_WEEKEND = timedelta(hours=40)
MAX_WEEKEND = timedelta(hours=60)
HOLIDAY_DATES: frozenset[tuple[int, int]] = frozenset({(12, 24), (12, 25), (12, 26), (12, 31),
                                                       (1, 1), (1, 2)})
STALE_RUN_BARS = 5  # this many identical flat bars in a row is "stale"
SATURDAY = 5


@dataclass
class Gap:
    start: str  # last bar before the gap (time basis in the report)
    end: str  # first bar after the gap
    missing_bars: int
    kind: str  # weekend | daily_break | short_gap (raw basis) | holiday | missing


@dataclass
class QualityReport:
    timeframe: str
    time_basis: str  # "utc" or "raw"
    rows: int
    first: str | None
    last: str | None
    duplicates: int = 0
    unsorted: int = 0
    impossible_prices: int = 0
    nonpositive_spreads: int = 0
    stale_runs: int = 0
    gap_counts: dict[str, int] = field(default_factory=dict)
    gaps: list[Gap] = field(default_factory=list)

    @property
    def unexplained_gaps(self) -> int:
        return self.gap_counts.get("missing", 0)

    @property
    def hard_errors(self) -> int:
        """Problems that make the data unusable until fixed at the source."""
        return self.duplicates + self.unsorted + self.impossible_prices

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["unexplained_gaps"] = self.unexplained_gaps
        data["hard_errors"] = self.hard_errors
        return data


def _impossible_mask(df: pd.DataFrame) -> pd.Series:
    o, h, lo, c = (df[col] for col in PRICE_COLUMNS)
    bad = df[list(PRICE_COLUMNS)].isna().any(axis=1)
    bad |= (df[list(PRICE_COLUMNS)] <= 0).any(axis=1)
    bad |= h < lo
    bad |= (o > h) | (o < lo) | (c > h) | (c < lo)
    if "ask_close" in df.columns:
        bad |= df["ask_close"] < df["close"]
    return bad


def _stale_runs(df: pd.DataFrame) -> int:
    flat = (df["high"] == df["low"]) & (df["open"] == df["close"])
    same = flat & (df["close"] == df["close"].shift(1))
    runs = 0
    count = 0
    for value in same.to_numpy():
        count = count + 1 if value else 0
        if count == STALE_RUN_BARS:
            runs += 1
    return runs


def classify_gap(prev: pd.Timestamp, nxt: pd.Timestamp, step: timedelta, basis: str) -> str:
    """Name a gap between two bars. ``basis`` 'raw' makes hour-based rules approximate."""
    span = nxt - prev
    hole = span - step
    days = pd.date_range(prev.normalize(), nxt.normalize(), freq="D")
    if MIN_WEEKEND <= hole <= MAX_WEEKEND and any(d.weekday() == SATURDAY for d in days):
        return "weekend"
    after_prev = prev + step
    if hole <= MAX_DAILY_BREAK:
        if basis == "raw":
            return "short_gap"  # UTC hour unknown, so we can't call it the daily break
        if after_prev.hour in DAILY_BREAK_UTC_HOURS:
            return "daily_break"
    if any((d.month, d.day) in HOLIDAY_DATES for d in days):
        return "holiday"
    if span > timedelta(hours=MAX_WEEKEND.total_seconds() / 3600 + 24) and any(
        d.weekday() == SATURDAY for d in days
    ):
        return "holiday"  # long weekend (e.g. Easter, New Year)
    return "missing"


def gap_mask(times: pd.Series, timeframe: str) -> pd.Series:
    """True where the bar does not directly follow the previous bar."""
    step = timeframe_delta(timeframe)
    diff = times.diff()
    mask = diff != step
    mask.iloc[:1] = False
    return mask.fillna(False).astype(bool)


def check_bars(df: pd.DataFrame, timeframe: str, max_listed_gaps: int = 500) -> QualityReport:
    """Run every check. The input is not changed."""
    validate_bars(df)
    step = timeframe_delta(timeframe)
    use_utc = len(df) > 0 and bool(df["time_utc"].notna().all())
    basis = "utc" if use_utc else "raw"
    times = df["time_utc"] if use_utc else df["time_raw"]
    report = QualityReport(
        timeframe=timeframe,
        time_basis=basis,
        rows=len(df),
        first=str(times.iloc[0]) if len(df) else None,
        last=str(times.iloc[-1]) if len(df) else None,
    )
    if len(df) == 0:
        logger.warning("quality check on an empty bar table")
        return report
    report.duplicates = int(times.duplicated().sum())
    report.unsorted = int((times.diff() < pd.Timedelta(0)).sum())
    report.impossible_prices = int(_impossible_mask(df).sum())
    if df["spread_points"].notna().any():
        report.nonpositive_spreads = int((df["spread_points"].dropna() <= 0).sum())
    report.stale_runs = _stale_runs(df)

    counts: dict[str, int] = {}
    if timeframe != "D1":  # D1 gaps are just weekends/holidays; not classified
        diffs = times.diff()
        for idx in diffs.index[diffs > step]:
            pos = times.index.get_loc(idx)
            prev, nxt = times.iloc[pos - 1], times.iloc[pos]
            kind = classify_gap(prev, nxt, step, basis)
            counts[kind] = counts.get(kind, 0) + 1
            if len(report.gaps) < max_listed_gaps:
                missing = int((nxt - prev) / step) - 1
                report.gaps.append(Gap(str(prev), str(nxt), missing, kind))
    report.gap_counts = counts
    if report.hard_errors:
        logger.warning("quality: %d hard errors in %s bars", report.hard_errors, timeframe)
    return report


def add_gap_mask(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Return a copy with a ``gap_before`` column (True after any missing bars)."""
    use_utc = len(df) > 0 and bool(df["time_utc"].notna().all())
    out = df.copy()
    out["gap_before"] = gap_mask(out["time_utc"] if use_utc else out["time_raw"], timeframe)
    return out
