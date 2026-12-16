"""Bar-by-bar trading simulator and account (plan §8).

Timing (§8.1). The simulator sits at the close of bar *t*. The caller passes a target
position (-1 short, 0 flat, +1 long) chosen with data up to bar *t* only. Then, in
order, on bar *t+1*:

1. Swap for the old position at each broker-server midnight between the close of *t*
   and the open of *t+1* (triple on ``swap_rollover3days``; none for weekend days).
2. Gap stop: if the old position's stop was jumped by the open of *t+1*, it fills at
   that open (the worse price).
3. The target: fills at the **open of t+1** (buys at ask, sells at bid, plus adverse
   slippage), only if *t -> t+1* is contiguous and in market hours. Otherwise the
   position is kept and the reason is logged (``market_closed``, ``stale_data``,
   ``outside_hours``). New positions are sized by the risk controller and get a stop.
4. Intrabar stop on bar *t+1*: long if bid low <= stop, short if ask high >= stop; fill
   at the stop price plus slippage. No take-profit, so no guessing about the order of
   prices inside a bar.
5. Mark to market at the close of *t+1* (long at bid, short at ask).

Nothing at step *t* reads a bar after *t*. Fills belong to *t+1*.

Trade management (optional, ``TradeManagement``; D-133). When it is given, each new
position gets a stop loss at a chosen distance (this distance is "1R"), an optional take
profit at ``tp_r`` x R, and an optional stepped stop ("ladder": when the best price
reaches 1R the stop moves to break-even, at 2R to +1R, and so on). Inside one H1 bar the
order of the high and the low is unknown, so the simulator assumes the **worst case**:

- the stop is checked before the take profit, so a bar that touches both is a loss;
- a stop move earned by a bar's high (long) or low (short) works only from the **next**
  bar, so the bar that earned it can still hit the old stop;
- a gap through the stop fills at the open (the worse price); a gap through the take
  profit fills at the take-profit price (never better).

Without ``TradeManagement`` the simulator behaves exactly as before (M2-M5c results do
not change; tests check this).

Accounting (§8.5). Every fill stores its bid reference price, spread cost and
slippage cost, so ``net = bid P&L - spread - slippage - commission + swap`` can be
checked against the cash balance. Equity = cash + open P&L.

This module simulates only. It sends nothing anywhere.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.environments.market_data import (
    GAP_CONTIGUOUS,
    GAP_MARKET_CLOSED,
    GAP_OUTSIDE_HOURS,
    GAP_STALE,
    CostConfig,
    MarketData,
    default_costs,
)
from ai_trader.environments.specs import AccountSpec, SymbolSpec
from ai_trader.risk.sizing import RiskConfig, atr, margin_required, size_position, stop_price

logger = logging.getLogger(__name__)

SL_MODES = ("atr", "swing")
MANAGED_EXITS = ("stop", "stop_gap", "tp", "tp_gap", "time")

FLAT, LONG, SHORT = 0, 1, -1
ACTIONS: tuple[int, ...] = (SHORT, FLAT, LONG)
RECONCILE_TOL = 1e-6  # USD per 10,000 USD of balance, see ``reconcile``

_GAP_REASON = {
    GAP_MARKET_CLOSED: "market_closed",
    GAP_STALE: "stale_data",
    GAP_OUTSIDE_HOURS: "outside_hours",
}
_ONE_DAY = np.timedelta64(1, "D")


class SimulatorError(RuntimeError):
    """Raised on misuse (bad action, stepping past the end) or broken invariants."""


def _fail(msg: str) -> SimulatorError:
    logger.error(msg)
    return SimulatorError(msg)


@dataclass(frozen=True)
class TradeManagement:
    """Fixed trade-management rule (plain code outside the model).

    - ``sl_atr``: stop distance in ATR for ``sl_mode="atr"``. This distance is 1R, and
      the position is sized so that 1R loses ``risk.risk_fraction`` of equity.
    - ``sl_mode="swing"``: the stop goes behind the latest confirmed swing low (long) or
      swing high (short), ``swing_buffer_atr`` x ATR beyond it, and the distance is
      clamped to ``[sl_min_atr, sl_max_atr]`` x ATR. Needs ``stop_levels``.
    - ``tp_r``: take profit at ``tp_r`` x R (None: no take profit).
    - ``ladder_start_r`` (None: off), ``ladder_step_r``, ``ladder_lag_r``: when the best
      price since entry reaches ``start + k*step`` R (k = 0, 1, ...), the stop moves to
      ``start + k*step - lag`` R. Defaults: 1R -> 0 (break-even), 2R -> 1R, 3R -> 2R ...
      A stop only moves in the trade's favor.
    - ``exit_on_signal``: if False, a flat or opposite target does not close an open
      position; only the stop, take profit or ``max_hold_bars`` do ("the agent only
      decides when to enter").
    - ``reenter_same_side``: if False, after a stop / take profit / time exit the same
      side is not entered again until the target has changed to something else.
    - ``max_hold_bars``: close at the next allowed open after this many bars (None: off).
    """

    sl_atr: float = 1.5
    sl_mode: str = "atr"
    swing_buffer_atr: float = 0.2
    sl_min_atr: float = 0.5
    sl_max_atr: float = 3.0
    tp_r: float | None = None
    ladder_start_r: float | None = 1.0
    ladder_step_r: float = 1.0
    ladder_lag_r: float = 1.0
    exit_on_signal: bool = True
    reenter_same_side: bool = False
    max_hold_bars: int | None = None

    def __post_init__(self) -> None:
        if self.sl_mode not in SL_MODES:
            raise _fail(f"sl_mode must be one of {SL_MODES}, got {self.sl_mode!r}")
        if not self.sl_atr > 0:
            raise _fail("sl_atr must be positive (every position needs a stop)")
        if not 0 < self.sl_min_atr <= self.sl_max_atr:
            raise _fail("need 0 < sl_min_atr <= sl_max_atr")
        if self.swing_buffer_atr < 0:
            raise _fail("swing_buffer_atr must not be negative")
        if self.tp_r is not None and not self.tp_r > 0:
            raise _fail("tp_r must be positive when set")
        if self.ladder_start_r is not None:
            if not self.ladder_start_r > 0 or not self.ladder_step_r > 0:
                raise _fail("ladder_start_r and ladder_step_r must be positive")
            if not 0 < self.ladder_lag_r <= self.ladder_start_r:
                raise _fail("ladder_lag_r must be in (0, ladder_start_r] (the stop must "
                            "stay behind the price that moved it)")
        if self.max_hold_bars is not None and self.max_hold_bars < 1:
            raise _fail("max_hold_bars must be at least 1 when set")

    def ladder_stop_r(self, best_r: float) -> float | None:
        """Stop level in R earned by a best excursion of ``best_r`` R, or None."""
        if self.ladder_start_r is None or not best_r >= self.ladder_start_r:
            return None
        k = math.floor((best_r - self.ladder_start_r) / self.ladder_step_r + 1e-9)
        return self.ladder_start_r + k * self.ladder_step_r - self.ladder_lag_r


@dataclass(frozen=True)
class Fill:
    index: int  # bar of the fill
    time_utc: str
    side: int  # +1 buy, -1 sell
    lots: float
    price: float  # what we got
    ref_bid: float  # bid reference (the price before spread and slippage)
    spread_cost: float  # USD, buys only (prices are bid)
    slippage_cost: float  # USD
    commission: float  # USD
    reason: str  # "entry", "exit", "stop", "stop_gap", "tp", "tp_gap", "time", "halt"


@dataclass
class Position:
    side: int
    lots: float
    entry_price: float
    stop: float
    entry_fill: Fill
    swap: float = 0.0
    initial_stop: float = math.nan
    r_dist: float = math.nan  # 1R in price (entry fill to the first stop)
    tp: float = math.nan  # NaN: no take profit
    best_r: float = 0.0  # best excursion since entry, in R (managed positions)
    stop_moves: int = 0


@dataclass(frozen=True)
class Trade:
    side: int
    lots: float
    entry_index: int
    exit_index: int
    entry_time_utc: str
    exit_time_utc: str
    entry_price: float
    exit_price: float
    stop: float
    price_pnl: float  # from fill prices (spread and slippage are inside)
    bid_pnl: float  # from bid reference prices (no costs)
    spread_cost: float
    slippage_cost: float
    commission: float
    swap: float
    net_pnl: float  # price_pnl - commission + swap
    exit_reason: str
    initial_stop: float = math.nan
    take_profit: float = math.nan
    r_multiple: float = math.nan  # price P&L / 1R money risk (managed positions)
    stop_moves: int = 0


@dataclass(frozen=True)
class Rejection:
    index: int  # decision bar t
    time_utc: str
    target: int
    reason: str


@dataclass
class CostTotals:
    spread: float = 0.0
    slippage: float = 0.0
    commission: float = 0.0
    swap_paid: float = 0.0  # positive number
    swap_earned: float = 0.0

    @property
    def total_costs(self) -> float:
        return self.spread + self.slippage + self.commission + self.swap_paid


@dataclass(frozen=True)
class StepRecord:
    index: int  # bar whose close this state is marked at
    time_utc: str
    position: int
    lots: float
    stop: float  # NaN when flat
    cash: float
    unrealized: float
    equity: float
    peak_equity: float
    drawdown: float  # fraction of peak, >= 0
    margin: float
    free_margin: float
    turnover: float  # cumulative traded notional, USD
    events: tuple[str, ...]
    take_profit: float = math.nan  # NaN when flat or no take profit


@dataclass
class _Totals:
    turnover: float = 0.0
    costs: CostTotals = field(default_factory=CostTotals)


class Simulator:
    """One account, one symbol, at most one position. Deterministic: no randomness."""

    def __init__(self, data: MarketData, spec: SymbolSpec, account: AccountSpec | None = None,
                 costs: CostConfig | None = None, risk: RiskConfig | None = None, *,
                 stop_atr: np.ndarray | None = None,
                 management: TradeManagement | None = None,
                 stop_levels: tuple[np.ndarray, np.ndarray] | None = None,
                 swap_ref_price: float | None = None) -> None:
        """``stop_atr`` (optional): the ATR used for the emergency stop and sizing, one
        value per bar, known at the close of that bar (for example the ATR of the last
        complete D1 bar for a daily rule). Default: ATR(``risk.atr_period``) of these bars.

        ``management``: see ``TradeManagement`` (None: the M2 emergency stop only).
        ``stop_levels``: (latest confirmed swing low, latest confirmed swing high) per
        bar, known at the close of that bar; needed for ``sl_mode="swing"``.
        ``swap_ref_price`` (optional, D-151): the price at the time the swap specs were
        read. Then swap is a constant share of the price: points x close[t] / reference.
        Default: the same points in every year (the M2 rule).
        """
        if swap_ref_price is not None and not (
                math.isfinite(swap_ref_price) and swap_ref_price > 0):
            raise _fail("swap_ref_price must be a positive number")
        self.swap_ref_price = swap_ref_price
        self.data = data
        self.spec = spec
        self.account = account or AccountSpec()
        self.costs = costs or default_costs(spec)
        self.risk = risk or RiskConfig()
        if stop_atr is None:
            self.atr = atr(data.high, data.low, data.close, self.risk.atr_period)
        else:
            self.atr = np.asarray(stop_atr, dtype=float)
            if self.atr.shape != (len(data),):
                raise _fail(f"stop_atr has {self.atr.shape} values for {len(data)} bars")
        self.mgmt = management
        self.stop_levels: tuple[np.ndarray, np.ndarray] | None = None
        if stop_levels is not None:
            lows, highs = (np.asarray(x, dtype=float) for x in stop_levels)
            if lows.shape != (len(data),) or highs.shape != (len(data),):
                raise _fail("stop_levels need one swing low and one swing high per bar")
            self.stop_levels = (lows, highs)
        if management is not None and management.sl_mode == "swing" and \
                self.stop_levels is None:
            raise _fail("sl_mode 'swing' needs stop_levels")
        self._started = False

    # ----- setup -----------------------------------------------------------------
    def reset(self, start_index: int | None = None) -> StepRecord:
        """Start flat at the close of ``start_index`` (default: first bar with an ATR)."""
        first = self.risk.atr_period if start_index is None else start_index
        if not 0 <= first < len(self.data) - 1:
            raise _fail(f"start_index {first} leaves no bar to trade")
        self.t = first
        self.cash = self.account.initial_balance
        self.position: Position | None = None
        self.peak = self.cash
        self.halted = False
        self.fills: list[Fill] = []
        self.trades: list[Trade] = []
        self.rejections: list[Rejection] = []
        self.history: list[StepRecord] = []
        self._totals = _Totals()
        self._blocked_side = FLAT
        self._started = True
        rec = self._mark(self.t, ())
        self.history.append(rec)
        return rec

    @property
    def done(self) -> bool:
        return self.halted or self.t >= len(self.data) - 1

    @property
    def cost_totals(self) -> CostTotals:
        return self._totals.costs

    # ----- prices ----------------------------------------------------------------
    def _spread_price(self, i: int) -> float:
        return float(self.data.spread_points[i]) * self.spec.point

    def _slip(self) -> float:
        return self.costs.slippage_points * self.spec.point

    def _time(self, i: int) -> str:
        return self.data.open_utc[i].isoformat()

    def _fill(self, i: int, side: int, lots: float, ref_bid: float, reason: str) -> Fill:
        """A fill at bid reference ``ref_bid``: buys add the spread, both add slippage."""
        cs = self.spec.contract_size
        spread = self._spread_price(i) if side == LONG else 0.0
        slip = self._slip()
        price = ref_bid + spread + slip if side == LONG else ref_bid - slip
        fill = Fill(
            index=i, time_utc=self._time(i), side=side, lots=lots, price=price,
            ref_bid=ref_bid, spread_cost=spread * cs * lots, slippage_cost=slip * cs * lots,
            commission=self.costs.commission_per_lot_side * lots, reason=reason,
        )
        self.fills.append(fill)
        tot = self._totals
        tot.turnover += lots * cs * price
        tot.costs.spread += fill.spread_cost
        tot.costs.slippage += fill.slippage_cost
        tot.costs.commission += fill.commission
        self.cash -= fill.commission
        return fill

    # ----- position life ---------------------------------------------------------
    def _managed_distance(self, t: int, side: int, est_price: float, atr_t: float
                          ) -> float | None:
        """1R for a managed entry decided at the close of ``t`` (None: no valid stop)."""
        m = self.mgmt
        assert m is not None
        if m.sl_mode == "atr":
            return m.sl_atr * atr_t
        assert self.stop_levels is not None
        level = self.stop_levels[0][t] if side == LONG else self.stop_levels[1][t]
        if not math.isfinite(level):
            return None
        stop = level - side * m.swing_buffer_atr * atr_t
        dist = side * (est_price - stop)
        return min(max(dist, m.sl_min_atr * atr_t), m.sl_max_atr * atr_t)

    def _open(self, i: int, side: int, equity: float, free_margin: float, atr_t: float, *,
              t: int | None = None) -> str:
        """Open at the open of bar ``i``. Returns "ok" or a rejection reason."""
        if not (math.isfinite(atr_t) and atr_t > 0):
            return "no_atr"
        ref = float(self.data.open[i])
        if side == LONG:
            est_price = ref + self._spread_price(i) + self._slip()
        else:
            est_price = ref - self._slip()
        if self.mgmt is None:
            dist = self.risk.stop_atr_mult * atr_t
        else:
            got = self._managed_distance(i - 1 if t is None else t, side, est_price, atr_t)
            if got is None:
                return "no_swing_level"
            dist = got
        size = size_position(equity, free_margin, est_price, dist, spec=self.spec,
                             account=self.account, risk=self.risk)
        if not size.ok:
            return size.reason
        fill = self._fill(i, side, size.lots, ref, "entry")
        if self.mgmt is None:
            self.position = Position(side, size.lots, fill.price,
                                     stop_price(side, fill.price, atr_t, self.risk), fill)
            return "ok"
        stop = fill.price - side * dist
        tp = math.nan if self.mgmt.tp_r is None else fill.price + side * self.mgmt.tp_r * dist
        self.position = Position(side, size.lots, fill.price, stop, fill,
                                 initial_stop=stop, r_dist=dist, tp=tp)
        return "ok"

    def _close(self, i: int, ref_bid: float, reason: str) -> None:
        pos = self.position
        if pos is None:
            raise _fail("close without a position")
        cs = self.spec.contract_size
        exit_fill = self._fill(i, -pos.side, pos.lots, ref_bid, reason)
        entry = pos.entry_fill
        price_pnl = pos.side * (exit_fill.price - entry.price) * cs * pos.lots
        bid_pnl = pos.side * (exit_fill.ref_bid - entry.ref_bid) * cs * pos.lots
        commission = entry.commission + exit_fill.commission
        self.cash += price_pnl
        self.trades.append(Trade(
            side=pos.side, lots=pos.lots, entry_index=entry.index, exit_index=i,
            entry_time_utc=entry.time_utc, exit_time_utc=exit_fill.time_utc,
            entry_price=entry.price, exit_price=exit_fill.price, stop=pos.stop,
            price_pnl=price_pnl, bid_pnl=bid_pnl,
            spread_cost=entry.spread_cost + exit_fill.spread_cost,
            slippage_cost=entry.slippage_cost + exit_fill.slippage_cost,
            commission=commission, swap=pos.swap,
            net_pnl=price_pnl - commission + pos.swap, exit_reason=reason,
            initial_stop=pos.initial_stop, take_profit=pos.tp,
            r_multiple=(price_pnl / (pos.r_dist * cs * pos.lots)
                        if math.isfinite(pos.r_dist) and pos.r_dist > 0 else math.nan),
            stop_moves=pos.stop_moves,
        ))
        self.position = None
        if self.mgmt is not None and reason in MANAGED_EXITS and \
                not self.mgmt.reenter_same_side:
            self._blocked_side = pos.side

    def _swap(self, t: int, n: int) -> list[str]:
        """Swap for the open position at server midnights in [close of t, open of n]."""
        pos = self.position
        if pos is None or not self.costs.swap_enabled:
            return []
        close_raw = self.data.open_raw[t] + np.timedelta64(self.data.bar_length.value, "ns")
        open_raw = self.data.open_raw[n]
        first_mid = close_raw.astype("datetime64[D]")
        if first_mid < close_raw:
            first_mid += _ONE_DAY
        events: list[str] = []
        points = self.spec.swap_long_points if pos.side == LONG else self.spec.swap_short_points
        if self.swap_ref_price is not None:
            points *= float(self.data.close[t]) / self.swap_ref_price
        mid = first_mid
        while mid <= open_raw:
            ending_day = pd.Timestamp(mid - _ONE_DAY).weekday()  # 0 = Monday
            if ending_day <= 4:  # Mon-Fri rollovers; weekend days are paid by the triple day
                mult = 3 if ending_day == self.spec.triple_swap_python_weekday else 1
                amount = points * self.spec.money_per_point_per_lot * pos.lots * mult
                pos.swap += amount
                self.cash += amount
                if amount < 0:
                    self._totals.costs.swap_paid += -amount
                else:
                    self._totals.costs.swap_earned += amount
                events.append(f"swap x{mult}")
            mid += _ONE_DAY
        return events

    def _stop_hit(self, n: int, at_open: bool) -> float | None:
        """Bid reference price of a stop fill on bar ``n``, or None."""
        pos = self.position
        if pos is None:
            return None
        if pos.side == LONG:
            return self._long_stop(n, pos.stop, at_open)
        return self._short_stop(n, pos.stop, at_open)

    def _long_stop(self, n: int, stop: float, at_open: bool) -> float | None:
        if self.data.open[n] <= stop:
            return float(self.data.open[n])  # gapped through: the worse price
        if not at_open and self.data.low[n] <= stop:
            return stop
        return None

    def _short_stop(self, n: int, stop: float, at_open: bool) -> float | None:
        spread = self._spread_price(n)
        if self.data.open[n] + spread >= stop:
            return float(self.data.open[n])  # ask gapped through: the worse price
        if not at_open and self.data.high[n] + spread >= stop:
            return stop - spread  # bid reference of an ask fill at the stop
        return None

    def _tp_hit(self, n: int, at_open: bool) -> tuple[float, str] | None:
        """Bid reference price and reason of a take-profit fill on bar ``n``, or None.
        Filled at the take-profit price, also after a gap (never a better price)."""
        pos = self.position
        if pos is None or not math.isfinite(pos.tp):
            return None
        spread = self._spread_price(n)
        if pos.side == LONG:  # a long sells at the bid
            o, extreme, ref = float(self.data.open[n]), float(self.data.high[n]), pos.tp
            gap, inside = o >= pos.tp, extreme >= pos.tp
        else:  # a short buys at the ask
            o, extreme, ref = (float(self.data.open[n]) + spread,
                               float(self.data.low[n]) + spread, pos.tp - spread)
            gap, inside = o <= pos.tp, extreme <= pos.tp
        if gap:
            return ref, "tp_gap"
        if inside and not at_open:
            return ref, "tp"
        return None

    def _update_ladder(self, n: int) -> list[str]:
        """After bar ``n``: record the best excursion and move the stop for bar n+1."""
        pos, m = self.position, self.mgmt
        if pos is None or m is None or not pos.r_dist > 0:
            return []
        if pos.side == LONG:
            best_price = float(self.data.high[n])  # a long exits at the bid
        else:
            best_price = float(self.data.low[n]) + self._spread_price(n)  # short at the ask
        pos.best_r = max(pos.best_r, pos.side * (best_price - pos.entry_price) / pos.r_dist)
        lvl = m.ladder_stop_r(pos.best_r)
        if lvl is None:
            return []
        new_stop = pos.entry_price + pos.side * lvl * pos.r_dist
        if pos.side * (new_stop - pos.stop) > 1e-12:
            pos.stop = new_stop
            pos.stop_moves += 1
            return [f"stop_to_{lvl:+g}R"]
        return []

    # ----- marking ---------------------------------------------------------------
    def _unrealized(self, i: int) -> float:
        pos = self.position
        if pos is None:
            return 0.0
        bid = float(self.data.close[i])
        mark = bid if pos.side == LONG else bid + self._spread_price(i)
        return pos.side * (mark - pos.entry_price) * self.spec.contract_size * pos.lots

    def _margin(self, i: int) -> float:
        pos = self.position
        if pos is None:
            return 0.0
        bid = float(self.data.close[i])
        price = bid if pos.side == LONG else bid + self._spread_price(i)
        return margin_required(pos.lots, price, self.spec, self.account)

    def _mark(self, i: int, events: tuple[str, ...]) -> StepRecord:
        unreal = self._unrealized(i)
        equity = self.cash + unreal
        self.peak = max(self.peak, equity)
        margin = self._margin(i)
        pos = self.position
        return StepRecord(
            index=i, time_utc=self._time(i),
            position=pos.side if pos else FLAT, lots=pos.lots if pos else 0.0,
            stop=pos.stop if pos else math.nan,
            cash=self.cash, unrealized=unreal, equity=equity, peak_equity=self.peak,
            drawdown=0.0 if self.peak <= 0 else (self.peak - equity) / self.peak,
            margin=margin, free_margin=equity - margin,
            turnover=self._totals.turnover, events=events,
            take_profit=pos.tp if pos else math.nan,
        )

    # ----- the step --------------------------------------------------------------
    def step(self, target: int, *, final: bool = False) -> StepRecord:
        """Apply ``target`` (decided at the close of bar t) on bar t+1. See module doc.

        ``final``: the last decision of a run; with trade management it closes the
        position even when ``exit_on_signal`` is False.
        """
        if not self._started:
            raise _fail("call reset() first")
        if target not in ACTIONS:
            raise _fail(f"target must be one of {ACTIONS}, got {target!r}")
        if self.done:
            raise _fail("episode is done")
        if self.mgmt is not None:
            return self._step_managed(target, final)
        t, n = self.t, self.t + 1
        decided = self.history[-1]  # state at the close of t
        old_side = decided.position
        events: list[str] = []

        events += self._swap(t, n)

        gap_ref = self._stop_hit(n, at_open=True)
        if gap_ref is not None:
            self._close(n, gap_ref, "stop_gap")
            events.append("stop_gap")

        if target != old_side:
            events += self._apply_target(t, n, target, decided)

        stop_ref = self._stop_hit(n, at_open=False)
        if stop_ref is not None:
            self._close(n, stop_ref, "stop")
            events.append("stop")

        return self._finish(n, events)

    def _finish(self, n: int, events: list[str]) -> StepRecord:
        self.t = n
        rec = self._mark(n, tuple(events))
        if rec.equity <= 0:
            self._halt(n)
            rec = self._mark(n, (*events, "halt"))
        self.history.append(rec)
        return rec

    def _effective_target(self, target: int, final: bool) -> int:
        """Managed mode: the target after the exit and re-entry rules."""
        m = self.mgmt
        assert m is not None
        pos = self.position
        if pos is not None and not m.exit_on_signal and not final:
            return pos.side
        if self._blocked_side != FLAT:
            if target == self._blocked_side:
                return FLAT
            self._blocked_side = FLAT
        return target

    def _step_managed(self, target: int, final: bool) -> StepRecord:
        """The step with trade management (worst case inside the bar, module doc)."""
        m = self.mgmt
        assert m is not None
        t, n = self.t, self.t + 1
        decided = self.history[-1]
        events: list[str] = []
        events += self._swap(t, n)

        gap_ref = self._stop_hit(n, at_open=True)
        if gap_ref is not None:
            self._close(n, gap_ref, "stop_gap")
            events.append("stop_gap")
        tp_gap = self._tp_hit(n, at_open=True)
        if tp_gap is not None:
            self._close(n, tp_gap[0], tp_gap[1])
            events.append(tp_gap[1])

        pos = self.position
        if pos is not None and m.max_hold_bars is not None and \
                n - pos.entry_fill.index >= m.max_hold_bars:
            if self.data.gap_after[t] == GAP_CONTIGUOUS and self.data.tradeable[n]:
                self._close(n, float(self.data.open[n]), "time")
                events.append("time")

        eff = self._effective_target(target, final)
        cur = self.position.side if self.position is not None else FLAT
        if eff != cur:
            events += self._apply_target(t, n, eff, decided)

        stop_ref = self._stop_hit(n, at_open=False)  # the stop first: worst case
        if stop_ref is not None:
            self._close(n, stop_ref, "stop")
            events.append("stop")
        else:
            tp = self._tp_hit(n, at_open=False)
            if tp is not None:
                self._close(n, tp[0], tp[1])
                events.append(tp[1])
        events += self._update_ladder(n)
        return self._finish(n, events)

    def _apply_target(self, t: int, n: int, target: int, decided: StepRecord) -> list[str]:
        """Move to ``target`` at the open of bar n, or log why not."""
        gap = self.data.gap_after[t]
        if gap != GAP_CONTIGUOUS or not self.data.tradeable[n]:
            reason = _GAP_REASON.get(gap, "outside_hours")
            self._reject(t, target, reason)
            return [f"hold:{reason}"]
        events: list[str] = []
        if self.position is not None:
            self._close(n, float(self.data.open[n]), "exit")
            events.append("exit")
        if target == FLAT:
            return events
        # Sizing uses the state known at the close of t. After a close, all equity is free.
        free_now = decided.free_margin if decided.position == FLAT else decided.equity
        result = self._open(n, target, decided.equity, free_now, float(self.atr[t]),
                            t=t)
        if result == "ok":
            events.append("entry")
        else:
            self._reject(t, target, result)
            events.append(f"reject:{result}")
        return events

    def _reject(self, t: int, target: int, reason: str) -> None:
        self.rejections.append(Rejection(t, self._time(t), target, reason))
        logger.debug("bar %d: target %d rejected: %s", t, target, reason)

    def _halt(self, n: int) -> None:
        """Equity at or below zero: close at the bar close and stop (fail closed)."""
        logger.error("equity <= 0 at bar %d; halting the simulation", n)
        if self.position is not None:
            self._close(n, float(self.data.close[n]), "halt")
        self.halted = True

    # ----- checks and output -----------------------------------------------------
    def reconcile(self) -> dict[str, float]:
        """Rebuild cash from the trade ledger and costs; raise if it does not match.

        Checks: cash = initial + sum(net P&L of closed trades) + open position's swap
        - open position's entry commission; and for each trade, price P&L = bid P&L -
        spread - slippage.
        """
        open_adj = 0.0
        if self.position is not None:
            open_adj = self.position.swap - self.position.entry_fill.commission
        rebuilt = self.account.initial_balance + sum(tr.net_pnl for tr in self.trades) + open_adj
        tol = RECONCILE_TOL * max(1.0, self.account.initial_balance / 10_000.0) * (
            1 + len(self.fills))
        diff = abs(rebuilt - self.cash)
        if diff > tol:
            raise _fail(f"cash does not reconcile: ledger {rebuilt:.8f} vs cash "
                        f"{self.cash:.8f}")
        for tr in self.trades:
            parts = tr.bid_pnl - tr.spread_cost - tr.slippage_cost
            if abs(parts - tr.price_pnl) > tol:
                raise _fail(f"trade at bar {tr.entry_index}: cost parts do not add up")
        last = self.history[-1]
        if abs(last.equity - (self.cash + last.unrealized)) > tol:
            raise _fail("equity != cash + open P&L")
        return {"cash": self.cash, "rebuilt": rebuilt, "diff": diff, "tolerance": tol}

    def summary(self) -> dict[str, Any]:
        last = self.history[-1]
        return {
            "bars": len(self.history),
            "final_equity": last.equity,
            "max_drawdown": max(r.drawdown for r in self.history),
            "trades": len(self.trades),
            "rejections": len(self.rejections),
            "turnover": last.turnover,
            "costs": asdict(self.cost_totals),
            "halted": self.halted,
        }


def run_targets(sim: Simulator, targets: list[int] | np.ndarray,
                start_index: int | None = None) -> list[StepRecord]:
    """Reset and apply ``targets[k]`` at the k-th decision until data or targets run out."""
    sim.reset(start_index)
    for target in targets:
        if sim.done:
            break
        sim.step(int(target))
    return sim.history
