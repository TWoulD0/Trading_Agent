"""Gold market hours on proven UTC times (plan §8.2).

Gold trades from Sunday 18:00 to Friday 17:00 New York time, with a daily break
17:00-18:00 New York (assumption A-003, checked on XM bars in M1). New York time
handles daylight saving for us. Holidays are not in this calendar: a missing bar on a
holiday shows up as an unexplained gap, and the simulator then holds (fail closed).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
BREAK_HOUR_NY = 17  # 17:00-18:00 New York: daily break; Friday 17:00: week close
OPEN_HOUR_NY = 18  # Sunday 18:00 New York: week open
FRIDAY, SATURDAY, SUNDAY = 4, 5, 6


def is_market_open(t_utc: datetime) -> bool:
    """True if gold trades at this instant (``t_utc`` must be timezone-aware)."""
    if t_utc.tzinfo is None:
        raise ValueError("market hours need a timezone-aware time")
    ny = t_utc.astimezone(NEW_YORK)
    wd, hr = ny.weekday(), ny.hour
    if wd == SATURDAY:
        return False
    if wd == SUNDAY:
        return hr >= OPEN_HOUR_NY
    if wd == FRIDAY:
        return hr < BREAK_HOUR_NY
    return hr != BREAK_HOUR_NY


def is_bar_tradeable(bar_open_utc: datetime, bar_length: timedelta) -> bool:
    """True if the market is open at the bar open and just before the bar close."""
    last_moment = bar_open_utc + bar_length - timedelta(seconds=1)
    return is_market_open(bar_open_utc) and is_market_open(last_moment)


def next_tradeable_open(after_utc: datetime, bar_length: timedelta) -> datetime:
    """First bar open time at or after ``after_utc`` when the market is open.

    Searches bar by bar (at most 8 days ahead, which covers any weekend).
    """
    t = after_utc
    limit = after_utc + timedelta(days=8)
    while t <= limit:
        if is_bar_tradeable(t, bar_length):
            return t
        t += bar_length
    raise ValueError(f"no open market within 8 days after {after_utc.isoformat()}")
