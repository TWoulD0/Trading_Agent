"""Bars prepared for the simulator: proven UTC times, bid prices and the cost spread.

Prices in the bar table are **bid**. The ask is bid + the cost spread of that bar.

Cost spread per bar (points), plan §7.6 and DECISIONS D-025:
``max(bar spread x spread_uplift, ask - bid at the open if ask prices exist,
profile floor for that weekday/hour if given, min_spread_points) x spread_stress``.
The MT5 bar spread is the lowest spread of the hour, so the uplift (default 1.12) is
required, not optional.

Gaps between bars are classified once, from proven UTC times:
- ``contiguous``: the next bar opens when this one closes, in market hours.
- ``market_closed``: the gap is the daily break or the weekend (calendar explains it).
- ``stale``: bars are missing that the calendar says should exist (holiday, outage, data
  hole). The simulator holds.
- ``outside_hours``: the next bar sits in closed hours by the calendar (bad data). Hold.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.data.bars import ASK_COLUMNS, timeframe_delta, validate_bars
from ai_trader.data.instruments import MarketSession, instrument
from ai_trader.environments import market_hours
from ai_trader.environments.specs import SymbolSpec

logger = logging.getLogger(__name__)

DEFAULT_SPREAD_UPLIFT = 1.12  # M1 gold: mean tick spread / bar spread (DECISIONS D-025)
# Other symbols use their own measured uplift: ``instruments.instrument(sym).spread_uplift``.

GAP_CONTIGUOUS = "contiguous"
GAP_MARKET_CLOSED = "market_closed"
GAP_STALE = "stale"
GAP_OUTSIDE_HOURS = "outside_hours"
GAP_END = "end"


class MarketDataError(ValueError):
    """Raised when bars cannot be used by the simulator."""


def _fail(msg: str) -> MarketDataError:
    logger.error(msg)
    return MarketDataError(msg)


@dataclass(frozen=True)
class CostConfig:
    spread_uplift: float = DEFAULT_SPREAD_UPLIFT
    spread_stress: float = 1.0  # extra multiplier for stress tests
    min_spread_points: float = 0.0
    slippage_points: float = 5.0  # adverse, on every fill (assumption A-005)
    commission_per_lot_side: float = 0.0  # USD; XM standard account has none (A-006)
    swap_enabled: bool = True

    def __post_init__(self) -> None:
        if self.spread_uplift < 1.0:
            raise _fail("spread_uplift below 1.0 would make costs lower than the bar spread")
        if self.spread_stress < 1.0:
            raise _fail("spread_stress must be at least 1.0")
        for key in ("min_spread_points", "slippage_points", "commission_per_lot_side"):
            if getattr(self, key) < 0:
                raise _fail(f"{key} must not be negative")


@dataclass
class MarketData:
    timeframe: str
    open_utc: pd.DatetimeIndex  # aware UTC bar open times
    open_raw: np.ndarray  # datetime64[ns] broker clock (server time), for swap rollover
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    spread_points: np.ndarray  # cost spread, already uplifted and stressed
    gap_after: np.ndarray  # object array of GAP_* for bar i -> i+1
    tradeable: np.ndarray  # bool: bar lies in market hours by the calendar

    def __len__(self) -> int:
        return len(self.open)

    @property
    def bar_length(self) -> pd.Timedelta:
        return pd.Timedelta(timeframe_delta(self.timeframe))


def default_costs(spec: SymbolSpec) -> CostConfig:
    """Realistic default costs for this symbol: its own measured spread uplift (D-104).

    Unknown symbols raise (fail closed): measure the uplift first.
    """
    inst = instrument(spec.name)
    return CostConfig(spread_uplift=inst.spread_uplift, slippage_points=inst.slippage_points)


def cost_spread_points(bars: pd.DataFrame, point: float, costs: CostConfig,
                       profile_points: pd.Series | None = None) -> np.ndarray:
    """Cost spread in points for each bar (see module doc). Raises if any bar has none."""
    n = len(bars)
    candidates: list[np.ndarray] = [np.full(n, costs.min_spread_points, dtype=float)]
    have_source = np.zeros(n, dtype=bool)
    bar_spread = pd.to_numeric(bars["spread_points"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan)
    ok = np.isfinite(bar_spread) & (bar_spread > 0)
    candidates.append(np.where(ok, bar_spread * costs.spread_uplift, 0.0))
    have_source |= ok
    if all(c in bars.columns for c in ASK_COLUMNS):
        ask_spread = ((bars["ask_open"] - bars["open"]) / point).to_numpy(dtype=float)
        ok = np.isfinite(ask_spread) & (ask_spread > 0)
        candidates.append(np.where(ok, ask_spread, 0.0))
        have_source |= ok
    if profile_points is not None:
        keys = list(zip(bars["time_utc"].dt.day_of_week, bars["time_utc"].dt.hour, strict=True))
        prof = np.array([float(profile_points.get(k, np.nan)) for k in keys])
        ok = np.isfinite(prof) & (prof > 0)
        candidates.append(np.where(ok, prof, 0.0))
        have_source |= ok
    if not have_source.all():
        bad = int((~have_source).sum())
        raise _fail(f"{bad} bars have no spread source (bar spread, ask or profile); "
                    "cannot price costs")
    return np.max(np.vstack(candidates), axis=0) * costs.spread_stress


def _classify_gaps(open_utc: pd.DatetimeIndex, tradeable: np.ndarray,
                   length: pd.Timedelta, session: MarketSession) -> np.ndarray:
    n = len(open_utc)
    gaps = np.empty(n, dtype=object)
    if n == 0:
        return gaps
    gaps[-1] = GAP_END
    nxt = open_utc[1:]
    close = open_utc[:-1] + length
    for i in range(n - 1):
        if not tradeable[i + 1]:
            gaps[i] = GAP_OUTSIDE_HOURS
        elif nxt[i] == close[i] and market_hours.is_market_open(close[i].to_pydatetime(),
                                                                 session):
            gaps[i] = GAP_CONTIGUOUS
        else:
            expected = market_hours.next_tradeable_open(close[i].to_pydatetime(),
                                                        length.to_pytimedelta(), session)
            gaps[i] = GAP_MARKET_CLOSED if nxt[i] == expected else GAP_STALE
    return gaps


def prepare_market_data(bars: pd.DataFrame, spec: SymbolSpec, costs: CostConfig,
                        timeframe: str = "H1",
                        profile_points: pd.Series | None = None) -> MarketData:
    """Check the bar table and build simulator arrays. Fails closed on any doubt."""
    validate_bars(bars)
    if len(bars) < 2:
        raise _fail("need at least two bars")
    if bars["time_utc"].isna().any():
        raise _fail("simulator needs proven UTC times on every bar (plan §7.3)")
    open_utc = pd.DatetimeIndex(bars["time_utc"])
    if not open_utc.is_monotonic_increasing or open_utc.has_duplicates:
        raise _fail("bar times must be strictly increasing")
    o, h, lo, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    if not (np.isfinite(o).all() and np.isfinite(h).all() and np.isfinite(lo).all()
            and np.isfinite(c).all()):
        raise _fail("prices must be finite")
    if (np.minimum.reduce([o, h, lo, c]) <= 0).any():
        raise _fail("prices must be positive")
    if (h < np.maximum(o, c) - 1e-9).any() or (lo > np.minimum(o, c) + 1e-9).any():
        raise _fail("bars with high below open/close or low above open/close")
    length = pd.Timedelta(timeframe_delta(timeframe))
    tradeable = np.array([market_hours.is_bar_tradeable(t.to_pydatetime(),
                                                        length.to_pytimedelta(), spec.session)
                          for t in open_utc])
    spread = cost_spread_points(bars, spec.point, costs, profile_points)
    if not math.isfinite(float(spread.max())):
        raise _fail("cost spread is not finite")
    return MarketData(
        timeframe=timeframe,
        open_utc=open_utc,
        open_raw=bars["time_raw"].to_numpy(dtype="datetime64[ns]"),
        open=o, high=h, low=lo, close=c,
        spread_points=spread,
        gap_after=_classify_gaps(open_utc, tradeable, length, spec.session),
        tradeable=tradeable,
    )
