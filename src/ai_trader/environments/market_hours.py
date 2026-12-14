"""Market hours on proven UTC times (plan §8.2), per market session.

Hours are in New York time, so daylight saving is handled for us. Sessions live in
``ai_trader.data.instruments``:

- metals (gold, the default): Sunday 18:00 to Friday 17:00 New York, with a daily break
  17:00-18:00 New York (assumption A-003, checked on XM bars in M1);
- fx (EURUSD): Sunday 17:00 to Friday 17:00 New York, no daily break (checked on XM bars
  in M5b, D-103).

Holidays are not in this calendar: a missing bar on a holiday shows up as an
unexplained gap, and the simulator then holds (fail closed).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from ai_trader.data.instruments import METALS, MarketSession

NEW_YORK = ZoneInfo("America/New_York")
BREAK_HOUR_NY = METALS.daily_break_hour_ny  # gold: 17:00-18:00 New York daily break
OPEN_HOUR_NY = METALS.week_open_hour_ny  # gold: Sunday 18:00 New York week open
FRIDAY, SATURDAY, SUNDAY = 4, 5, 6


def is_market_open(t_utc: datetime, session: MarketSession = METALS) -> bool:
    """True if the market trades at this instant (``t_utc`` must be timezone-aware)."""
    if t_utc.tzinfo is None:
        raise ValueError("market hours need a timezone-aware time")
    ny = t_utc.astimezone(NEW_YORK)
    wd, hr = ny.weekday(), ny.hour
    if wd == SATURDAY:
        return False
    if wd == SUNDAY:
        return hr >= session.week_open_hour_ny
    if wd == FRIDAY and hr >= session.week_close_hour_ny:
        return False
    return session.daily_break_hour_ny is None or hr != session.daily_break_hour_ny


def is_bar_tradeable(bar_open_utc: datetime, bar_length: timedelta,
                     session: MarketSession = METALS) -> bool:
    """True if the market is open at the bar open and just before the bar close."""
    last_moment = bar_open_utc + bar_length - timedelta(seconds=1)
    return is_market_open(bar_open_utc, session) and is_market_open(last_moment, session)


def next_tradeable_open(after_utc: datetime, bar_length: timedelta,
                        session: MarketSession = METALS) -> datetime:
    """First bar open time at or after ``after_utc`` when the market is open.

    Searches bar by bar (at most 8 days ahead, which covers any weekend).
    """
    t = after_utc
    limit = after_utc + timedelta(days=8)
    while t <= limit:
        if is_bar_tradeable(t, bar_length, session):
            return t
        t += bar_length
    raise ValueError(f"no open market within 8 days after {after_utc.isoformat()}")
