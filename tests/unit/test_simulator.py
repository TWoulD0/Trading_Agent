"""Simulator and accounting: the plan §8.7 required tests.

Hand-made bars start on Monday 2024-01-08 01:00 UTC (market open, broker clock UTC+2,
no server midnight inside). Costs: 30-point spread (0.30 USD), uplift 1.0 so the numbers
are exact, slippage 5 points (0.05 USD). ATR period 3 on flat bars gives ATR 2.0, so the
stop is 6.0 away and risk sizing gives 25 / 600 = 0.041 lots.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ai_trader.environments.market_data import CostConfig, prepare_market_data
from ai_trader.environments.simulator import (
    FLAT,
    LONG,
    SHORT,
    Simulator,
    SimulatorError,
    run_targets,
)
from ai_trader.environments.specs import AccountSpec
from ai_trader.risk.sizing import RiskConfig
from tests.data_helpers import market_hours_utc, random_walk
from tests.sim_helpers import make_bars, xm_spec

EXACT = CostConfig(spread_uplift=1.0, slippage_points=5.0)
RISK3 = RiskConfig(atr_period=3)
FLATBAR = (2000.0, 2001.0, 1999.0, 2000.0)


def hand_sim(extra: list[tuple[float, float, float, float]], costs: CostConfig = EXACT,
             account: AccountSpec | None = None, risk: RiskConfig = RISK3) -> Simulator:
    ohlc = [FLATBAR] * 4 + extra
    times = pd.date_range("2024-01-08 01:00", periods=len(ohlc), freq="h", tz="UTC")
    md = prepare_market_data(make_bars(times, ohlc), xm_spec(), costs)
    sim = Simulator(md, xm_spec(), account or AccountSpec(), costs, risk)
    sim.reset()
    return sim


def walk_bars(n_days: int = 60, seed: int = 1, start: str = "2024-01-07") -> pd.DataFrame:
    end = (pd.Timestamp(start) + pd.Timedelta(days=n_days)).strftime("%Y-%m-%d")
    utc = market_hours_utc(start, end)
    close = random_walk(len(utc), seed, vol=0.002)
    rng = np.random.default_rng(seed + 7)
    prev = np.concatenate([[close[0]], close[:-1]])
    gap = prev * np.exp(rng.normal(0, 0.0005, len(close)))  # open != previous close
    wig = np.abs(rng.normal(0, 1.5, len(close)))
    ohlc = list(zip(gap, np.maximum(gap, close) + wig, np.minimum(gap, close) - wig, close,
                    strict=True))
    spreads = list(rng.integers(15, 60, len(close)))
    return make_bars(utc, ohlc, [int(s) for s in spreads])


def random_targets(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice([SHORT, FLAT, LONG], size=n, p=[0.1, 0.8, 0.1])


# ----- flat stays flat -----------------------------------------------------------------
def test_flat_stays_flat(xm_md):
    sim = Simulator(xm_md, xm_spec())
    run_targets(sim, [FLAT] * len(xm_md))
    assert all(r.equity == 10_000.0 and r.cash == 10_000.0 for r in sim.history)
    assert sim.fills == [] and sim.trades == [] and sim.rejections == []
    assert sim.cost_totals.total_costs == 0.0 and sim.cost_totals.swap_earned == 0.0
    assert sim.history[-1].turnover == 0.0


# ----- hand-calculated round trips -----------------------------------------------------
def test_long_round_trip_by_hand():
    sim = hand_sim([(2000, 2001, 1999, 2000), (2000, 2010, 1999, 2010), (2010, 2011, 2009, 2010)])
    rec = sim.step(LONG)  # decided at close of bar 3, fills at open of bar 4
    assert rec.position == LONG and rec.lots == pytest.approx(0.041)
    assert rec.stop == pytest.approx(2000.35 - 6.0)
    assert rec.unrealized == pytest.approx((2000.0 - 2000.35) * 100 * 0.041)
    sim.step(LONG)
    sim.step(FLAT)  # exits at the open of bar 6: bid 2010 - slippage
    (tr,) = sim.trades
    assert tr.entry_price == pytest.approx(2000.35)  # ask 2000.30 + 0.05
    assert tr.exit_price == pytest.approx(2009.95)
    assert tr.price_pnl == pytest.approx(9.60 * 100 * 0.041)  # 39.36
    assert tr.bid_pnl == pytest.approx(41.0)
    assert tr.spread_cost == pytest.approx(1.23)
    assert tr.slippage_cost == pytest.approx(0.41)
    assert tr.net_pnl == pytest.approx(39.36)
    assert sim.history[-1].equity == pytest.approx(10_039.36)
    sim.reconcile()


def test_short_round_trip_by_hand():
    sim = hand_sim([(2000, 2001, 1999, 2000), (2000, 2001, 1990, 1990), (1990, 1991, 1989, 1990)])
    rec = sim.step(SHORT)
    assert rec.position == SHORT and rec.lots == pytest.approx(0.041)
    assert rec.stop == pytest.approx(1999.95 + 6.0)
    # Short is marked at the ask: bid close 2000 + 0.30 spread.
    assert rec.unrealized == pytest.approx((1999.95 - 2000.30) * 100 * 0.041)
    sim.step(SHORT)
    sim.step(FLAT)
    (tr,) = sim.trades
    assert tr.entry_price == pytest.approx(1999.95)  # bid 2000 - 0.05
    assert tr.exit_price == pytest.approx(1990.35)  # ask 1990.30 + 0.05
    assert tr.net_pnl == pytest.approx(39.36)
    sim.reconcile()


def test_fill_is_at_next_open_not_decision_close():
    sim = hand_sim([(2005, 2006, 2004, 2005)])
    sim.step(LONG)
    assert sim.fills[0].index == 4
    assert sim.fills[0].price == pytest.approx(2005.35)


def test_reverse_closes_then_opens_at_same_open():
    sim = hand_sim([(2000, 2001, 1999, 2000), (2002, 2003, 2001, 2002)])
    sim.step(LONG)
    rec = sim.step(SHORT)
    assert rec.position == SHORT
    assert [f.reason for f in sim.fills] == ["entry", "exit", "entry"]
    assert sim.fills[1].index == sim.fills[2].index == 5
    sim.reconcile()


def test_holding_same_target_does_not_trade():
    sim = hand_sim([FLATBAR] * 5)
    for _ in range(5):
        sim.step(LONG)
    assert len(sim.fills) == 1


def test_bad_action_and_misuse():
    sim = hand_sim([FLATBAR])
    with pytest.raises(SimulatorError):
        sim.step(2)
    sim.step(FLAT)
    with pytest.raises(SimulatorError, match="done"):
        sim.step(FLAT)
    md = sim.data
    with pytest.raises(SimulatorError, match="reset"):
        Simulator(md, xm_spec()).step(FLAT)


# ----- costs never help ----------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_costs_never_make_an_identical_trade_better(seed):
    bars = walk_bars(40, seed)
    targets = random_targets(len(bars), seed)
    # Fixed lots, a very wide stop and a big account: the trades are identical in every run.
    risk = RiskConfig(fixed_lots=0.1, stop_atr_mult=500.0)
    acct = AccountSpec(initial_balance=1_000_000)
    levels = [
        CostConfig(spread_uplift=1.0, slippage_points=0.0),
        CostConfig(spread_uplift=1.12, slippage_points=5.0),
        CostConfig(spread_uplift=1.12, slippage_points=5.0, commission_per_lot_side=3.5),
        CostConfig(spread_uplift=1.5, spread_stress=2.0, slippage_points=20.0,
                   commission_per_lot_side=7.0),
    ]
    runs = []
    for costs in levels:
        sim = Simulator(prepare_market_data(bars, xm_spec(), costs), xm_spec(), acct, costs, risk)
        run_targets(sim, targets)
        sim.reconcile()
        runs.append(sim)
    base = [(t.entry_index, t.exit_index, t.side, t.lots) for t in runs[0].trades]
    assert len(base) > 10
    for cheap, dear in zip(runs, runs[1:], strict=False):
        assert [(t.entry_index, t.exit_index, t.side, t.lots) for t in dear.trades] == base
        for a, b in zip(cheap.trades, dear.trades, strict=True):
            assert b.net_pnl <= a.net_pnl + 1e-9
            assert b.bid_pnl == pytest.approx(a.bid_pnl)
        assert dear.history[-1].equity <= cheap.history[-1].equity + 1e-9


# ----- stops ---------------------------------------------------------------------------
def test_long_stop_inside_bar_fills_at_stop():
    sim = hand_sim([(2000, 2001, 1999, 2000), (2000, 2001, 1990, 1992)])
    sim.step(LONG)
    rec = sim.step(LONG)
    (tr,) = sim.trades
    assert tr.exit_reason == "stop" and rec.position == FLAT
    assert tr.exit_price == pytest.approx(1994.35 - 0.05)
    assert tr.net_pnl == pytest.approx((1994.30 - 2000.35) * 100 * 0.041)
    assert -tr.net_pnl <= 25.0  # the 0.25% risk budget


def test_long_stop_gap_fills_at_open_the_worse_price():
    sim = hand_sim([(2000, 2001, 1999, 2000), (1985, 1986, 1980, 1984)])
    sim.step(LONG)
    sim.step(LONG)
    (tr,) = sim.trades
    assert tr.exit_reason == "stop_gap"
    assert tr.exit_price == pytest.approx(1985 - 0.05)
    assert tr.exit_price < tr.stop


def test_short_stop_inside_bar_uses_ask():
    # Bid high 2005.7 is below the stop 2005.95, but the ask (bid + 0.30) is above it.
    sim = hand_sim([(2000, 2001, 1999, 2000), (2000, 2005.7, 1999, 2003)])
    sim.step(SHORT)
    sim.step(SHORT)
    (tr,) = sim.trades
    assert tr.exit_reason == "stop"
    assert tr.exit_price == pytest.approx(2005.95 + 0.05)


def test_short_stop_gap_fills_at_ask_open():
    sim = hand_sim([(2000, 2001, 1999, 2000), (2010, 2012, 2009, 2011)])
    sim.step(SHORT)
    sim.step(SHORT)
    (tr,) = sim.trades
    assert tr.exit_reason == "stop_gap"
    assert tr.exit_price == pytest.approx(2010.35)


def test_stop_on_entry_bar():
    sim = hand_sim([(2000, 2001, 1990, 1995)])
    rec = sim.step(LONG)
    assert rec.position == FLAT
    assert [t.exit_reason for t in sim.trades] == ["stop"]


def test_every_position_has_a_stop(xm_md):
    sim = Simulator(xm_md, xm_spec())
    run_targets(sim, random_targets(len(xm_md), 5))
    held = [r for r in sim.history if r.position != FLAT]
    assert held and all(math.isfinite(r.stop) and r.stop > 0 for r in held)
    for tr in sim.trades:  # long stops sit below the entry, short stops above
        assert tr.side * (tr.entry_price - tr.stop) > 0


def test_stopped_at_gap_does_not_reenter_same_side():
    sim = hand_sim([(2000, 2001, 1999, 2000), (1985, 1986, 1984, 1985)])
    sim.step(LONG)
    rec = sim.step(LONG)  # agent still wants long; stop hit at the open
    assert rec.position == FLAT
    assert len([f for f in sim.fills if f.reason == "entry"]) == 1


# ----- market hours, stale data, margin ------------------------------------------------
def weekend_bars() -> pd.DataFrame:
    times = list(pd.date_range("2024-01-12 15:00", "2024-01-12 21:00", freq="h", tz="UTC"))
    times += list(pd.date_range("2024-01-14 23:00", periods=3, freq="h", tz="UTC"))
    return make_bars(pd.DatetimeIndex(times), [FLATBAR] * len(times))


def test_market_closed_rejection_over_the_weekend():
    md = prepare_market_data(weekend_bars(), xm_spec(), EXACT)
    sim = Simulator(md, xm_spec(), costs=EXACT, risk=RISK3)
    sim.reset(6)  # close of Friday 21:00 UTC = 16:00 New York, the last bar
    rec = sim.step(LONG)
    assert rec.position == FLAT
    assert sim.rejections[-1].reason == "market_closed"
    rec = sim.step(LONG)  # decided at the Sunday open bar close, fills Monday 00:00 UTC
    assert rec.position == LONG
    assert sim.fills[0].time_utc.startswith("2024-01-15T00:00")


def test_daily_break_rejection():
    times = ["2024-01-08 19:00", "2024-01-08 20:00", "2024-01-08 21:00", "2024-01-08 23:00",
             "2024-01-09 00:00"]
    md = prepare_market_data(make_bars(times, [FLATBAR] * 5), xm_spec(), EXACT)
    sim = Simulator(md, xm_spec(), costs=EXACT, risk=RiskConfig(atr_period=2))
    sim.reset(2)
    sim.step(LONG)
    assert sim.rejections[-1].reason == "market_closed"
    assert not sim.fills


def test_weekend_gap_keeps_position_and_takes_the_gap():
    times = list(pd.date_range("2024-01-12 15:00", "2024-01-12 21:00", freq="h", tz="UTC"))
    times += list(pd.date_range("2024-01-14 23:00", periods=2, freq="h", tz="UTC"))
    ohlc = [FLATBAR] * 7 + [(1990, 1991, 1989, 1990), FLATBAR]
    md = prepare_market_data(make_bars(pd.DatetimeIndex(times), ohlc), xm_spec(), EXACT)
    sim = Simulator(md, xm_spec(), costs=EXACT, risk=RISK3)
    sim.reset(5)
    sim.step(LONG)  # fills Friday 21:00 UTC open
    rec = sim.step(FLAT)  # wants out at the Friday close: market closed, stop gapped Sunday
    assert sim.rejections[-1].reason == "market_closed"
    assert rec.position == FLAT
    (tr,) = sim.trades
    assert tr.exit_reason == "stop_gap" and tr.exit_price == pytest.approx(1990 - 0.05)


def test_stale_data_holds():
    times = ["2024-01-09 05:00", "2024-01-09 06:00", "2024-01-09 07:00", "2024-01-09 08:00",
             "2024-01-09 09:00", "2024-01-09 12:00", "2024-01-09 13:00"]
    md = prepare_market_data(make_bars(times, [FLATBAR] * 7), xm_spec(), EXACT)
    sim = Simulator(md, xm_spec(), costs=EXACT, risk=RISK3)
    sim.reset(3)
    sim.step(LONG)  # fills at 09:00
    rec = sim.step(FLAT)  # 10:00 and 11:00 missing: stale data, hold the position
    assert sim.rejections[-1].reason == "stale_data"
    assert rec.position == LONG
    rec = sim.step(FLAT)
    assert rec.position == FLAT


def test_margin_rejection_in_simulator():
    acct = AccountSpec(initial_balance=3_000, leverage=1)
    sim = hand_sim([FLATBAR], account=acct, risk=RiskConfig(atr_period=3, risk_fraction=0.005))
    rec = sim.step(LONG)
    assert rec.position == FLAT
    assert sim.rejections[-1].reason == "insufficient_margin"


def test_below_min_volume_in_simulator():
    sim = hand_sim([FLATBAR], account=AccountSpec(initial_balance=1_000))
    sim.step(SHORT)
    assert sim.rejections[-1].reason == "below_min_volume"


def test_halt_when_equity_gone():
    # A short at 1.0x exposure loses everything if the price more than doubles.
    sim = hand_sim([FLATBAR, (4500, 4600, 4400, 4500)],
                   risk=RiskConfig(atr_period=3, fixed_lots=0.04, stop_atr_mult=5000))
    sim.step(SHORT)
    rec = sim.step(SHORT)
    assert sim.halted and sim.done
    assert rec.position == FLAT and "halt" in rec.events


# ----- swap ----------------------------------------------------------------------------
def swap_sim(times: list[str], side: int, risk: RiskConfig | None = None) -> Simulator:
    md = prepare_market_data(make_bars(times, [FLATBAR] * len(times)), xm_spec(), EXACT)
    sim = Simulator(md, xm_spec(), costs=EXACT,
                    risk=risk or RiskConfig(atr_period=2, fixed_lots=0.04))
    sim.reset(2)
    sim.step(side)  # entry at bar 3
    while not sim.done:
        sim.step(side)
    return sim


def test_swap_one_night_long_and_short():
    # Monday 21:00 UTC bar = 23:00 server; next bar 23:00 UTC = 01:00 server Tuesday.
    times = ["2024-01-08 18:00", "2024-01-08 19:00", "2024-01-08 20:00", "2024-01-08 21:00",
             "2024-01-08 23:00", "2024-01-09 00:00"]
    long = swap_sim(times, LONG)
    assert long.position.swap == pytest.approx(-74.84 * 0.04)
    assert long.cost_totals.swap_paid == pytest.approx(74.84 * 0.04)
    short = swap_sim(times, SHORT)
    assert short.position.swap == pytest.approx(17.79 * 0.04)
    assert short.cost_totals.swap_earned == pytest.approx(17.79 * 0.04)
    long.reconcile()
    short.reconcile()


def test_triple_swap_on_wednesday_rollover():
    times = ["2024-01-10 18:00", "2024-01-10 19:00", "2024-01-10 20:00", "2024-01-10 21:00",
             "2024-01-10 23:00", "2024-01-11 00:00"]
    sim = swap_sim(times, LONG)
    assert sim.position.swap == pytest.approx(-74.84 * 0.04 * 3)
    assert "swap x3" in sim.history[-2].events


def test_no_swap_within_a_day():
    times = ["2024-01-08 05:00", "2024-01-08 06:00", "2024-01-08 07:00", "2024-01-08 08:00",
             "2024-01-08 09:00"]
    sim = swap_sim(times, LONG)
    assert sim.position.swap == 0.0


def test_weekend_charges_friday_once_only():
    times = ["2024-01-12 18:00", "2024-01-12 19:00", "2024-01-12 20:00", "2024-01-12 21:00",
             "2024-01-14 23:00", "2024-01-15 00:00"]
    sim = swap_sim(times, LONG)
    assert sim.position.swap == pytest.approx(-74.84 * 0.04)  # Fri 1x; Sat, Sun 0


def test_one_week_of_swap_is_seven_days():
    utc = market_hours_utc("2024-01-08", "2024-01-15")  # Mon 00:00 .. Sun 23:00 UTC
    md = prepare_market_data(make_bars(utc, [FLATBAR] * len(utc)), xm_spec(), EXACT)
    sim = Simulator(md, xm_spec(), costs=EXACT,
                    risk=RiskConfig(atr_period=2, fixed_lots=0.01))
    sim.reset(2)
    while not sim.done:
        sim.step(LONG)
    # Rollovers Mon..Fri with Wednesday x3 = 7 swap days.
    assert sim.position.swap == pytest.approx(-74.84 * 0.01 * 7)


def test_swap_as_a_share_of_the_price():
    # D-151: price 2000 now, 4000 when the swap was read -> half the points, both sides.
    times = ["2024-01-08 18:00", "2024-01-08 19:00", "2024-01-08 20:00", "2024-01-08 21:00",
             "2024-01-08 23:00", "2024-01-09 00:00"]
    md = prepare_market_data(make_bars(times, [FLATBAR] * len(times)), xm_spec(), EXACT)
    for side, points in ((LONG, -74.84), (SHORT, 17.79)):
        for ref, factor in ((4000.0, 0.5), (2000.0, 1.0), (None, 1.0)):
            sim = Simulator(md, xm_spec(), costs=EXACT, swap_ref_price=ref,
                            risk=RiskConfig(atr_period=2, fixed_lots=0.04))
            sim.reset(2)
            while not sim.done:
                sim.step(side)
            assert sim.position.swap == pytest.approx(points * 0.04 * factor)
            sim.reconcile()


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_swap_reference_price_is_refused(bad):
    times = ["2024-01-08 18:00", "2024-01-08 19:00", "2024-01-08 20:00"]
    md = prepare_market_data(make_bars(times, [FLATBAR] * 3), xm_spec(), EXACT)
    with pytest.raises(SimulatorError, match="swap_ref_price"):
        Simulator(md, xm_spec(), costs=EXACT, swap_ref_price=bad)


def test_swap_can_be_switched_off():
    times = ["2024-01-10 18:00", "2024-01-10 19:00", "2024-01-10 20:00", "2024-01-10 21:00",
             "2024-01-10 23:00"]
    costs = CostConfig(spread_uplift=1.0, swap_enabled=False)
    md = prepare_market_data(make_bars(times, [FLATBAR] * 5), xm_spec(), costs)
    sim = Simulator(md, xm_spec(), costs=costs, risk=RiskConfig(atr_period=2, fixed_lots=0.04))
    run_targets(sim, [LONG] * 5, start_index=2)
    assert sim.position.swap == 0.0


# ----- reconciliation, determinism, no future data -------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_equity_reconciles_over_long_random_runs(seed):
    bars = walk_bars(90, seed)
    costs = CostConfig(commission_per_lot_side=3.5)
    md = prepare_market_data(bars, xm_spec(), costs)
    sim = Simulator(md, xm_spec(), costs=costs)
    sim.reset()
    targets = random_targets(len(md), seed + 50)
    k = 0
    while not sim.done:
        rec = sim.step(int(targets[k]))
        k += 1
        assert rec.equity == pytest.approx(rec.cash + rec.unrealized, abs=1e-9)
        assert 0.0 <= rec.drawdown < 1.0
        assert rec.free_margin == pytest.approx(rec.equity - rec.margin)
        if k % 25 == 0:
            sim.reconcile()
    sim.reconcile()
    assert len(sim.trades) > 50
    ct = sim.cost_totals
    open_fill = [sim.position.entry_fill] if sim.position else []
    fills_spread = sum(f.spread_cost for f in sim.fills)
    assert ct.spread == pytest.approx(fills_spread)
    assert ct.spread == pytest.approx(sum(t.spread_cost for t in sim.trades)
                                      + sum(f.spread_cost for f in open_fill))
    # Equity change = sum of bid P&L - all costs + swap, rebuilt from the ledger.
    closed = sum(t.bid_pnl - t.spread_cost - t.slippage_cost - t.commission + t.swap
                 for t in sim.trades)
    rebuilt_cash = 10_000 + closed + sum(p.swap - p.entry_fill.commission
                                         for p in [sim.position] if p)
    assert sim.cash == pytest.approx(rebuilt_cash, abs=1e-6)


def test_same_data_config_seed_same_result(xm_md):
    def once() -> str:
        sim = Simulator(xm_md, xm_spec())
        run_targets(sim, random_targets(len(xm_md), 11))
        return repr((sim.history, sim.trades, sim.rejections, sim.cost_totals))

    assert once() == once()


def momentum_policy(sim: Simulator) -> int:
    """Uses only bars up to the current bar t (the simulator's decision point)."""
    t = sim.t
    c = sim.data.close
    return int(np.sign(c[t] - c[t - 3])) if t >= 3 else FLAT


def run_policy(md) -> Simulator:
    sim = Simulator(md, xm_spec())
    sim.reset()
    while not sim.done:
        sim.step(momentum_policy(sim))
    return sim


@pytest.mark.parametrize("cut", [100, 400, 777])
def test_future_data_never_changes_the_past(cut):
    bars = walk_bars(60, 9)
    base = run_policy(prepare_market_data(bars, xm_spec(), CostConfig()))
    changed = bars.copy()
    after = changed.index > cut
    rng = np.random.default_rng(cut)
    shock = rng.uniform(0.9, 1.1, after.sum())
    for col in ("open", "high", "low", "close"):
        changed.loc[after, col] = changed.loc[after, col] * shock
    changed.loc[after, "spread_points"] = pd.array(rng.integers(10, 500, after.sum()),
                                                   dtype="Int64")
    other = run_policy(prepare_market_data(changed, xm_spec(), CostConfig()))
    def upto(sim: Simulator) -> tuple:
        hist = [r for r in sim.history if r.index <= cut]
        trades = [t for t in sim.trades if t.exit_index <= cut]
        rej = [r for r in sim.rejections if r.index < cut]
        fills = [f for f in sim.fills if f.index <= cut]
        return repr(hist), repr(trades), repr(rej), repr(fills)

    assert upto(base) == upto(other)
    assert repr(base.history) != repr(other.history)  # the change did matter later
    md_a = prepare_market_data(bars, xm_spec(), CostConfig())
    md_b = prepare_market_data(changed, xm_spec(), CostConfig())
    assert np.array_equal(base.atr[: cut + 1], other.atr[: cut + 1], equal_nan=True)
    assert np.array_equal(md_a.spread_points[: cut + 1], md_b.spread_points[: cut + 1])
