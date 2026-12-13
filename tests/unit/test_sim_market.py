"""Market hours, gap classes and the cost spread (plan §8.2, §7.6)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ai_trader.environments import market_hours as mh
from ai_trader.environments.market_data import (
    GAP_CONTIGUOUS,
    GAP_END,
    GAP_MARKET_CLOSED,
    GAP_OUTSIDE_HOURS,
    GAP_STALE,
    CostConfig,
    MarketDataError,
    cost_spread_points,
    prepare_market_data,
)
from tests.sim_helpers import flat_bars, make_bars, xm_spec

H = timedelta(hours=1)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize(("t", "is_open"), [
    (utc(2024, 1, 8, 12), True),  # Monday midday
    (utc(2024, 1, 8, 22), False),  # 17:00 New York (winter): daily break
    (utc(2024, 1, 8, 23), True),  # 18:00 New York: reopen
    (utc(2024, 7, 8, 21), False),  # 17:00 New York (summer)
    (utc(2024, 7, 8, 22), True),
    (utc(2024, 1, 12, 21), True),  # Friday 16:00 New York
    (utc(2024, 1, 12, 22), False),  # Friday close
    (utc(2024, 1, 13, 12), False),  # Saturday
    (utc(2024, 1, 14, 22), False),  # Sunday 17:00 New York
    (utc(2024, 1, 14, 23), True),  # Sunday open
])
def test_market_hours(t, is_open):
    assert mh.is_market_open(t) is is_open


def test_naive_time_rejected():
    with pytest.raises(ValueError):
        mh.is_market_open(datetime(2024, 1, 8, 12))


def test_next_open_after_friday_close_is_sunday_open():
    assert mh.next_tradeable_open(utc(2024, 1, 12, 22), H) == utc(2024, 1, 14, 23)
    assert mh.next_tradeable_open(utc(2024, 1, 8, 22), H) == utc(2024, 1, 8, 23)


def test_gap_classes():
    times = ["2024-01-08 20:00", "2024-01-08 21:00",  # contiguous, then daily break
             "2024-01-08 23:00", "2024-01-09 00:00",  # contiguous
             "2024-01-09 02:00",  # 01:00 missing on a trading day -> stale
             "2024-01-12 21:00",  # stale (days missing)
             "2024-01-14 23:00",  # Friday close -> Sunday open: market closed
             "2024-01-15 00:00"]
    bars = make_bars(times, [(2000, 2001, 1999, 2000)] * len(times))
    md = prepare_market_data(bars, xm_spec(), CostConfig())
    assert list(md.gap_after) == [GAP_CONTIGUOUS, GAP_MARKET_CLOSED, GAP_CONTIGUOUS, GAP_STALE,
                                  GAP_STALE, GAP_MARKET_CLOSED, GAP_CONTIGUOUS, GAP_END]


def test_bar_in_closed_hours_is_outside_hours():
    bars = make_bars(["2024-01-12 21:00", "2024-01-13 10:00"], [(2000, 2001, 1999, 2000)] * 2)
    md = prepare_market_data(bars, xm_spec(), CostConfig())
    assert md.gap_after[0] == GAP_OUTSIDE_HOURS
    assert not md.tradeable[1]


def test_cost_spread_uses_uplift_and_stress():
    bars = flat_bars("2024-01-08 01:00", 3, spread_points=30)
    pts = cost_spread_points(bars, 0.01, CostConfig())
    assert pts == pytest.approx([33.6] * 3)  # bar spread is the hour's minimum (D-025)
    pts = cost_spread_points(bars, 0.01, CostConfig(spread_stress=2.0))
    assert pts == pytest.approx([67.2] * 3)
    pts = cost_spread_points(bars, 0.01, CostConfig(min_spread_points=40))
    assert pts == pytest.approx([40.0] * 3)


def test_cost_spread_takes_the_larger_source():
    bars = flat_bars("2024-01-08 01:00", 2, spread_points=30)
    for col in ("open", "high", "low", "close"):
        bars[f"ask_{col}"] = bars[col] + 0.50
    pts = cost_spread_points(bars, 0.01, CostConfig())
    assert pts == pytest.approx([50.0, 50.0])
    profile = pd.Series({(0, 1): 80.0})
    pts = cost_spread_points(bars, 0.01, CostConfig(), profile_points=profile)
    assert pts == pytest.approx([80.0, 50.0])


def test_missing_spread_fails_closed():
    bars = flat_bars("2024-01-08 01:00", 3)
    bars["spread_points"] = pd.array([30, pd.NA, 30], dtype="Int64")
    with pytest.raises(MarketDataError, match="no spread source"):
        prepare_market_data(bars, xm_spec(), CostConfig())


def test_unproven_times_fail_closed():
    bars = flat_bars("2024-01-08 01:00", 3)
    bars["time_utc"] = pd.Series(pd.NaT, index=bars.index, dtype="datetime64[ns, UTC]")
    with pytest.raises(MarketDataError, match="proven UTC"):
        prepare_market_data(bars, xm_spec(), CostConfig())


def test_bad_prices_fail_closed():
    bars = flat_bars("2024-01-08 01:00", 3)
    bars.loc[1, "high"] = 1990.0
    with pytest.raises(MarketDataError):
        prepare_market_data(bars, xm_spec(), CostConfig())
    bars = flat_bars("2024-01-08 01:00", 3)
    bars = pd.concat([bars, bars.iloc[[0]]], ignore_index=True)
    with pytest.raises(MarketDataError, match="increasing"):
        prepare_market_data(bars, xm_spec(), CostConfig())


@pytest.mark.parametrize("kwargs", [{"spread_uplift": 0.9}, {"spread_stress": 0.5},
                                    {"slippage_points": -1}, {"commission_per_lot_side": -1}])
def test_cost_config_cannot_lower_costs(kwargs):
    with pytest.raises(MarketDataError):
        CostConfig(**kwargs)


def test_xm_fixture_gaps_match_the_calendar(xm_md):
    counts = pd.Series(xm_md.gap_after).value_counts().to_dict()
    assert counts[GAP_CONTIGUOUS] > 1000
    assert counts[GAP_MARKET_CLOSED] >= 40  # daily breaks and weekends
    assert counts.get(GAP_STALE, 0) <= 2  # holidays (Good Friday) only
    assert xm_md.tradeable.all()
    assert np.all(xm_md.spread_points > 0)
