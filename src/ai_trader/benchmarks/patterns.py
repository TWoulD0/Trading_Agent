"""M5d chart patterns: a fixed library of simple, causal conditions (D-122).

A **condition** is a yes/no flag per H1 row, known at the close of bar ``t`` (it uses
bars up to ``t`` only; swing points only after they are confirmed). A **candidate** is
a condition + a direction (long or short) + a holding time in bars. A candidate trades
like this (``PatternPolicy``):

- On a row where the condition is true and no trade of this candidate is open, enter
  in its direction (the simulator fills at the next bar's open).
- Hold for ``hold`` decisions, then go flat. A new signal during a trade is ignored
  (non-overlapping trades, the same events the TRAIN scan counts).
- After an emergency stop the candidate stays flat until its next signal.

The library below is written before any result on real data (pre-registered in
D-122). Its hash goes in every report, so a changed library is visible.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.features import context as ctxf
from ai_trader.features.indicators import rolling_max, rolling_min
from ai_trader.features.smc import smc_events
from ai_trader.features.time_features import NEW_YORK, SESSIONS_UTC
from ai_trader.risk.sizing import atr

LIBRARY_VERSION = 1
ATR_PERIOD = 14
SLOW_ATR_PERIOD = 100
SWING_K = 3
HOLDS = (4, 12, 24)  # bars (hours)
DIRECTIONS = (1, -1)
MOVE_LOOKBACKS = (1, 4, 24)
MOVE_SIZES = (1.5, 3.0)  # in ATR(14)
SESSION_MOVE_LOOKBACK = 4
SESSION_MOVE_SIZE = 1.5
SQUEEZE_RATIO = 0.75  # ATR(14) / ATR(100) below this = quiet market
SQUEEZE_RANGE = 24  # break of the last 24 bars' high / low
GAP_SIZE = 0.5  # weekend gap, in ATR(14) of the last bar before the gap
WEEK_GAP = pd.Timedelta(hours=24)  # more than this between bars = a new trading week
SMC_EVENTS = ("sweep_bull", "sweep_bear", "fvg_bull_new", "fvg_bear_new", "bos_up",
              "bos_down", "choch_up", "choch_down")
H4_FILTERS = {"any": None, "h4up": 1, "h4down": -1}
SESSIONS = tuple(SESSIONS_UTC)  # asia, london, ny
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri")


class PatternError(ValueError):
    """Raised when a pattern or candidate is not in the fixed library."""


@dataclass(frozen=True)
class Candidate:
    condition: str
    direction: int  # +1 long, -1 short
    hold: int  # bars

    @property
    def name(self) -> str:
        side = "long" if self.direction > 0 else "short"
        return f"{self.condition}|{side}|h{self.hold}"

    def params(self) -> dict[str, object]:
        return {"condition": self.condition, "direction": self.direction,
                "hold": self.hold, "library_version": LIBRARY_VERSION}

    @staticmethod
    def from_name(name: str) -> Candidate:
        try:
            cond, side, hold = name.split("|")
            if side not in ("long", "short") or not hold.startswith("h"):
                raise ValueError(name)
            return Candidate(cond, 1 if side == "long" else -1, int(hold[1:]))
        except ValueError as exc:
            raise PatternError(f"not a candidate name: {name!r}") from exc


# ----- the shared, causal data -----------------------------------------------------------
@dataclass
class PatternData:
    """Everything the conditions need, built once per bar table (causal)."""

    bars: pd.DataFrame
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    open: np.ndarray
    atr: np.ndarray
    atr_slow: np.ndarray
    close_hour_utc: np.ndarray  # hour of the bar's close (0..23)
    weekday_ny: np.ndarray  # 0 = Monday, at the bar's close in New York
    session: dict[str, np.ndarray]
    smc: object
    h4_structure: np.ndarray
    prev_day_high: np.ndarray
    prev_day_low: np.ndarray
    week_start: np.ndarray  # bool: first bar after a break of more than 24 hours


def pattern_data(bars: pd.DataFrame, bar_length: pd.Timedelta = ctxf.H1) -> PatternData:
    bars = bars.reset_index(drop=True)
    o, h, lo, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    open_utc = pd.DatetimeIndex(bars["time_utc"])
    close_utc = open_utc + bar_length
    hour = close_utc.hour.to_numpy()
    session = {n: (hour >= a) & (hour < b) for n, (a, b) in SESSIONS_UTC.items()}
    hb4 = ctxf.higher_bars(bars, "H4")
    idx4 = ctxf.last_complete_bin(bars, hb4, "H4", bar_length)
    ev4 = smc_events(hb4["high"].to_numpy(float), hb4["low"].to_numpy(float),
                     hb4["close"].to_numpy(float), SWING_K)
    hbd = ctxf.higher_bars(bars, "D1")
    idxd = ctxf.last_complete_bin(bars, hbd, "D1", bar_length)
    gap = np.zeros(len(bars), dtype=bool)
    # Compare as timedeltas: the time unit can be ns, us, ... (pandas 3 on the PC uses us).
    gap[1:] = np.diff(open_utc.to_numpy()) > WEEK_GAP.to_timedelta64()
    return PatternData(
        bars=bars, close=c, high=h, low=lo, open=o,
        atr=atr(h, lo, c, ATR_PERIOD), atr_slow=atr(h, lo, c, SLOW_ATR_PERIOD),
        close_hour_utc=hour, weekday_ny=close_utc.tz_convert(NEW_YORK).day_of_week.to_numpy(),
        session=session, smc=smc_events(h, lo, c, SWING_K),
        h4_structure=ctxf.align(ev4.structure, idx4),
        prev_day_high=ctxf.align(hbd["high"].to_numpy(float), idxd),
        prev_day_low=ctxf.align(hbd["low"].to_numpy(float), idxd),
        week_start=gap,
    )


def _lag(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if n < len(x):
        out[n:] = x[:-n]
    return out


def _move(d: PatternData, n: int) -> np.ndarray:
    """Close-to-close move over ``n`` bars, in ATR(14) of bar t."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (d.close - _lag(d.close, n)) / d.atr


def _ge(x: np.ndarray, k: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(x) & (x >= k)


def _le(x: np.ndarray, k: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(x) & (x <= k)


# ----- the library ---------------------------------------------------------------------
Rule = Callable[[PatternData], np.ndarray]


def _library() -> dict[str, tuple[str, Rule]]:
    lib: dict[str, tuple[str, Rule]] = {}

    def add(family: str, name: str, fn: Rule) -> None:
        if name in lib:
            raise PatternError(f"duplicate condition {name}")
        lib[name] = (family, fn)

    for hr in range(24):  # 24
        add("time_hour", f"hour={hr:02d}", lambda d, hr=hr: d.close_hour_utc == hr)
    for wd, wname in enumerate(WEEKDAYS):  # 15
        for s in SESSIONS:
            add("weekday_session", f"{wname}_{s}",
                lambda d, wd=wd, s=s: (d.weekday_ny == wd) & d.session[s])
    for n in MOVE_LOOKBACKS:  # 12
        for k in MOVE_SIZES:
            add("big_move", f"move{n}_up{k}", lambda d, n=n, k=k: _ge(_move(d, n), k))
            add("big_move", f"move{n}_down{k}", lambda d, n=n, k=k: _le(_move(d, n), -k))
    for s in SESSIONS:  # 6
        n, k = SESSION_MOVE_LOOKBACK, SESSION_MOVE_SIZE
        add("session_move", f"{s}_move{n}_up{k}",
            lambda d, s=s, n=n, k=k: d.session[s] & _ge(_move(d, n), k))
        add("session_move", f"{s}_move{n}_down{k}",
            lambda d, s=s, n=n, k=k: d.session[s] & _le(_move(d, n), -k))
    for ev in SMC_EVENTS:  # 24
        for fname, sign in H4_FILTERS.items():
            def smc_rule(d: PatternData, ev: str = ev, sign: int | None = sign) -> np.ndarray:
                flag = np.asarray(getattr(d.smc, ev), dtype=bool)
                if sign is None:
                    return flag
                return flag & (d.h4_structure == sign)
            add("smc", f"{ev}_{fname}", smc_rule)
    for s in (None, *SESSIONS):  # 8
        sfx = "" if s is None else f"_{s}"

        def pd_up(d: PatternData, s: str | None = s) -> np.ndarray:
            with np.errstate(invalid="ignore"):
                x = (d.close > d.prev_day_high) & (_lag(d.close, 1) <= d.prev_day_high)
            return x if s is None else x & d.session[s]

        def pd_down(d: PatternData, s: str | None = s) -> np.ndarray:
            with np.errstate(invalid="ignore"):
                x = (d.close < d.prev_day_low) & (_lag(d.close, 1) >= d.prev_day_low)
            return x if s is None else x & d.session[s]
        add("prev_day", f"prevday_break_up{sfx}", pd_up)
        add("prev_day", f"prevday_break_down{sfx}", pd_down)

    def squeeze(d: PatternData) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.isfinite(d.atr_slow) & (d.atr / d.atr_slow < SQUEEZE_RATIO)

    def sq_up(d: PatternData) -> np.ndarray:  # 2
        with np.errstate(invalid="ignore"):
            return squeeze(d) & (d.close > _lag(rolling_max(d.high, SQUEEZE_RANGE), 1))

    def sq_down(d: PatternData) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return squeeze(d) & (d.close < _lag(rolling_min(d.low, SQUEEZE_RANGE), 1))
    add("squeeze", "squeeze_break_up", sq_up)
    add("squeeze", "squeeze_break_down", sq_down)

    def gap(d: PatternData) -> np.ndarray:  # 2
        with np.errstate(invalid="ignore", divide="ignore"):
            return (d.open - _lag(d.close, 1)) / _lag(d.atr, 1)
    add("weekend_gap", "weekend_gap_up", lambda d: d.week_start & _ge(gap(d), GAP_SIZE))
    add("weekend_gap", "weekend_gap_down", lambda d: d.week_start & _le(gap(d), -GAP_SIZE))
    return lib


LIBRARY = _library()


def condition_names() -> tuple[str, ...]:
    return tuple(LIBRARY)


def family_of(condition: str) -> str:
    if condition not in LIBRARY:
        raise PatternError(f"unknown condition {condition!r}")
    return LIBRARY[condition][0]


def all_candidates() -> list[Candidate]:
    return [Candidate(c, d, h) for c in LIBRARY for d in DIRECTIONS for h in HOLDS]


def library_hash() -> str:
    text = json.dumps({"v": LIBRARY_VERSION, "c": [c.name for c in all_candidates()]})
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def condition(d: PatternData, name: str) -> np.ndarray:
    """The condition's flag per row (False where it cannot be known yet)."""
    if name not in LIBRARY:
        raise PatternError(f"unknown condition {name!r}")
    flag = np.asarray(LIBRARY[name][1](d), dtype=bool)
    if flag.shape != (len(d.close),):
        raise PatternError(f"condition {name} gave shape {flag.shape}")
    return flag


def all_conditions(d: PatternData) -> dict[str, np.ndarray]:
    return {n: condition(d, n) for n in LIBRARY}


# ----- trades --------------------------------------------------------------------------
def entries(flag: np.ndarray, hold: int, start: int, end: int,
            valid: np.ndarray | None = None) -> np.ndarray:
    """Entry rows of non-overlapping trades in rows ``start .. end-1``.

    A trade entered at ``s`` decides flat at ``s + hold``; that row must be at most
    ``end - 2`` (the runner's last decision), so every trade ends inside the span.
    Rows where an input is missing (``valid`` False) give no entry (fail closed).
    """
    sig = np.flatnonzero(flag[start:end]) + start
    if valid is not None:
        sig = sig[valid[sig]]
    out = []
    free = start
    for s in sig:
        if s >= free and s + hold <= end - 2:
            out.append(s)
            free = s + hold
    return np.asarray(out, dtype=int)


class PatternPolicy:
    """Trades one candidate over one span (see the module doc)."""

    def __init__(self, cand: Candidate, flag: np.ndarray, start: int, end: int,
                 valid: np.ndarray | None = None) -> None:
        self.name = cand.name
        self.direction = cand.direction
        n = len(flag)
        self.entry = np.zeros(n, dtype=bool)
        self.active = np.zeros(n, dtype=bool)
        for s in entries(flag, cand.hold, start, end, valid):
            self.entry[s] = True
            self.active[s:s + cand.hold] = True

    def decide(self, t: int, position: int) -> int:
        if self.entry[t]:
            return self.direction
        if self.active[t] and position == self.direction:
            return self.direction
        return 0
