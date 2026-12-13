"""Time inputs (plan §9.2, "Time"). Measured at the decision moment: the close of bar t.

Sessions by UTC hour of the close (fixed, no DST): Asia 00-08, London 07-16,
New York 12-21. Hours until the daily break (17:00 New York) and until the weekend
close (Friday 17:00 New York) use New York time, so daylight saving is handled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NEW_YORK = "America/New_York"
H1 = pd.Timedelta(hours=1)
SESSIONS_UTC: dict[str, tuple[int, int]] = {"asia": (0, 8), "london": (7, 16), "ny": (12, 21)}
BREAK_HOUR_NY = 17
FRIDAY = 4
WEEK_HOURS = 24 * 7


def time_inputs(bars: pd.DataFrame, bar_length: pd.Timedelta = H1
                ) -> pd.DataFrame:
    close_utc = pd.DatetimeIndex(bars["time_utc"]) + bar_length
    hour = close_utc.hour.to_numpy() + close_utc.minute.to_numpy() / 60.0
    cols: dict[str, np.ndarray] = {}
    for name, (start, end) in SESSIONS_UTC.items():
        cols[f"session_{name}"] = ((hour >= start) & (hour < end)).astype(float)
    cols["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    cols["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    ny = close_utc.tz_convert(NEW_YORK)
    ny_hour = ny.hour.to_numpy() + ny.minute.to_numpy() / 60.0
    wd = ny.day_of_week.to_numpy()  # 0 = Monday, NY trading week ends Friday 17:00
    cols["weekday_sin"] = np.sin(2 * np.pi * wd / 7.0)
    cols["weekday_cos"] = np.cos(2 * np.pi * wd / 7.0)
    to_break = (BREAK_HOUR_NY - ny_hour) % 24.0
    cols["hours_to_break"] = to_break / 24.0
    # Hours from now to Friday 17:00 NY (same week; after the close it is the next week).
    hours_into_week = wd * 24.0 + ny_hour
    friday_close = FRIDAY * 24.0 + BREAK_HOUR_NY
    cols["hours_to_weekend"] = ((friday_close - hours_into_week) % WEEK_HOURS) / 120.0
    return pd.DataFrame(cols, index=bars.index)
