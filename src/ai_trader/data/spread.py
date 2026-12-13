"""Spread profile by weekday and UTC hour (plan §7.6).

The profile is in **points**. Build it from XM bar spreads (MT5 ``spread`` column) or
from Dukascopy ask minus bid. ``combine_profiles`` keeps the larger value per cell,
because when unsure we assume the higher cost.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

PROFILE_COLUMNS: tuple[str, ...] = ("median", "p75", "p95", "mean", "count")


class SpreadError(ValueError):
    """Raised when a spread profile cannot be built."""


def _fail(msg: str) -> SpreadError:
    logger.error(msg)
    return SpreadError(msg)


def dukascopy_spread_points(df: pd.DataFrame, point: float) -> pd.Series:
    """Spread at the bar close, ask minus bid, in points."""
    if "ask_close" not in df.columns:
        raise _fail("no ask prices: cannot measure a spread")
    if point <= 0:
        raise _fail("point must be positive")
    return ((df["ask_close"] - df["close"]) / point).round().astype("Int64")


def spread_profile(df: pd.DataFrame, spread_points: pd.Series | None = None) -> pd.DataFrame:
    """Return a table indexed by (weekday 0=Mon, hour 0-23 UTC) with spread stats.

    Needs proven UTC times. Rows with null or non-positive spreads are left out.
    """
    if df["time_utc"].isna().any():
        raise _fail("spread profile needs proven UTC times for every bar")
    spread = spread_points if spread_points is not None else df["spread_points"]
    data = pd.DataFrame({
        "weekday": df["time_utc"].dt.day_of_week.to_numpy(),
        "hour": df["time_utc"].dt.hour.to_numpy(),
        "spread": pd.to_numeric(pd.Series(spread.to_numpy()), errors="coerce"),
    })
    data = data[data["spread"].notna() & (data["spread"] > 0)]
    if data.empty:
        raise _fail("no positive spreads to profile")
    grouped = data.groupby(["weekday", "hour"])["spread"]
    profile = pd.DataFrame({
        "median": grouped.median(),
        "p75": grouped.quantile(0.75),
        "p95": grouped.quantile(0.95),
        "mean": grouped.mean(),
        "count": grouped.count(),
    })
    return profile.astype(float)


def combine_profiles(xm: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Cell-wise maximum of two profiles (counts are summed). Missing cells take the other."""
    stats = [c for c in PROFILE_COLUMNS if c != "count"]
    joined = xm[stats].combine(other[stats], lambda a, b: pd.concat([a, b], axis=1).max(axis=1))
    counts = xm["count"].add(other["count"], fill_value=0)
    out = joined.copy()
    out["count"] = counts
    return out.sort_index()


def tick_spread_vs_bars(ticks: pd.DataFrame, bars: pd.DataFrame, point: float) -> pd.DataFrame:
    """Compare tick spreads with the H1 bar ``spread`` field, hour by hour.

    ``ticks``: columns ``time_raw`` (naive, ms precision), ``bid``, ``ask``.
    ``bars``: the bar table (``time_raw``, ``spread_points``). Both on the same raw clock.
    Returns one row per hour with the bar spread and tick min/median/mean/p95/max.
    On XM the bar field equals the **lowest** tick spread of the hour (checked
    2026-12-13), so real costs are higher than the bar field suggests.
    """
    if point <= 0:
        raise _fail("point must be positive")
    tk = ticks[(ticks["ask"] > 0) & (ticks["bid"] > 0)].copy()
    if tk.empty:
        raise _fail("no valid ticks")
    tk["spread"] = ((tk["ask"] - tk["bid"]) / point).round()
    tk["hour"] = tk["time_raw"].dt.floor("h")
    grouped = tk.groupby("hour")["spread"]
    stats = pd.DataFrame({
        "tick_min": grouped.min(), "tick_median": grouped.median(), "tick_mean": grouped.mean(),
        "tick_p95": grouped.quantile(0.95), "tick_max": grouped.max(), "ticks": grouped.count(),
    })
    bar = bars.set_index("time_raw")["spread_points"].astype(float).rename("bar_spread")
    return stats.join(bar, how="inner")


def summarize_uplift(table: pd.DataFrame) -> dict[str, float]:
    """How much bigger typical tick spreads are than the bar field."""
    if table.empty:
        raise _fail("no overlapping hours between ticks and bars")
    valid = table[table["bar_spread"] > 0]
    return {
        "hours": float(len(table)),
        "share_bar_equals_tick_min": float((table["bar_spread"] == table["tick_min"]).mean()),
        "median_uplift_mean": float((valid["tick_mean"] / valid["bar_spread"]).median()),
        "median_uplift_p95": float((valid["tick_p95"] / valid["bar_spread"]).median()),
        "bar_spread_median": float(table["bar_spread"].median()),
        "tick_mean_median": float(table["tick_mean"].median()),
    }
