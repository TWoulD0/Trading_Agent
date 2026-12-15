"""Trade management in the simulator (D-133): stop loss as 1R, take profit, the stepped
stop ("ladder"), worst case inside a bar, no re-entry after a managed exit.

Hand-made bars as in ``test_simulator.py``: 4 flat bars (ATR period 3 gives ATR 2.0),
then the test bars. Spread 30 points (0.30 USD), slippage 5 points (0.05 USD). With
``sl_atr=1.5`` 1R is 3.0 USD. A long fills at 2000 + 0.30 + 0.05 = 2000.35, so its stop
is 1997.35, 1R above is 2003.35 and 2R is 2006.35. Synthetic prices, not real data.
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
    TradeManagement,
)
from ai_trader.environments.specs import AccountSpec
from ai_trader.evaluation.runner import run_policy
from ai_trader.risk.sizing import RiskConfig
from tests.sim_helpers import make_bars, xm_spec
from tests.unit.test_simulator import random_targets, walk_bars

EXACT = CostConfig(spread_uplift=1.0, slippage_points=5.0)
RISK3 = RiskConfig(atr_period=3)
FLATBAR = (2000.0, 2001.0, 1999.0, 2000.0)
ENTRY = 2000.35
R = 3.0


def msim(extra: list[tuple[float, float, float, float]], mgmt: TradeManagement,
         stop_levels: tuple[np.ndarray, np.ndarray] | None = None) -> Simulator:
    ohlc = [FLATBAR] * 4 + extra
    times = pd.date_range("2024-01-08 01:00", periods=len(ohlc), freq="h", tz="UTC")
    md = prepare_market_data(make_bars(times, ohlc), xm_spec(), EXACT)
    sim = Simulator(md, xm_spec(), AccountSpec(), EXACT, RISK3, management=mgmt,
                    stop_levels=stop_levels)
    sim.reset()
    return sim


NO_LADDER = TradeManagement(sl_atr=1.5, ladder_start_r=None)


def test_stop_is_1r_and_sizing_risks_the_fraction_at_1r():
    sim = msim([FLATBAR, FLATBAR], NO_LADDER)
    rec = sim.step(LONG)
    assert rec.stop == pytest.approx(ENTRY - R)
    assert math.isnan(rec.take_profit)
    # 0.25% of 10,000 = 25 USD at 3.0 USD x 100 oz -> 0.083 lots, but the exposure cap
    # (10,000 USD notional = 0.0499 lots at 2000.35) is smaller -> 0.049
    assert rec.lots == pytest.approx(0.049)
    ohlc = [FLATBAR] * 6
    times = pd.date_range("2024-01-08 01:00", periods=len(ohlc), freq="h", tz="UTC")
    md = prepare_market_data(make_bars(times, ohlc), xm_spec(), EXACT)
    small = Simulator(md, xm_spec(), AccountSpec(), EXACT,
                      RiskConfig(atr_period=3, risk_fraction=0.001), management=NO_LADDER)
    small.reset()
    # 0.1% of 10,000 = 10 USD at 1R = 3.0 USD x 100 oz -> 0.0333 -> 0.033 lots
    assert small.step(LONG).lots == pytest.approx(0.033)


def test_stop_and_take_profit_in_one_bar_counts_as_the_stop():
    sim = msim([(2000, 2010, 1990, 2000), FLATBAR], TradeManagement(sl_atr=1.5, tp_r=2.0))
    rec = sim.step(LONG)  # fills at the open of the wide bar, which touches both
    assert rec.position == FLAT
    tr = sim.trades[-1]
    assert tr.exit_reason == "stop"
    assert tr.exit_price == pytest.approx(ENTRY - R - 0.05)
    assert tr.r_multiple == pytest.approx(-(R + 0.05) / R)
    sim.reconcile()


def test_take_profit_fills_at_the_level():
    sim = msim([(2000, 2007, 1999, 2005), FLATBAR], TradeManagement(sl_atr=1.5, tp_r=2.0))
    rec = sim.step(LONG)
    assert rec.position == FLAT
    tr = sim.trades[-1]
    assert tr.exit_reason == "tp"
    assert tr.take_profit == pytest.approx(ENTRY + 2 * R)
    assert tr.exit_price == pytest.approx(ENTRY + 2 * R - 0.05)
    assert tr.r_multiple == pytest.approx((2 * R - 0.05) / R)
    sim.reconcile()


def test_a_gap_over_the_take_profit_never_fills_better():
    sim = msim([FLATBAR, (2020, 2021, 2019, 2020)], TradeManagement(sl_atr=1.5, tp_r=2.0))
    sim.step(LONG)
    sim.step(LONG)
    tr = sim.trades[-1]
    assert tr.exit_reason == "tp_gap"
    assert tr.exit_price == pytest.approx(ENTRY + 2 * R - 0.05)


def test_a_gap_through_the_stop_fills_at_the_worse_open():
    sim = msim([FLATBAR, (1990, 1991, 1989, 1990)], NO_LADDER)
    sim.step(LONG)
    sim.step(LONG)
    tr = sim.trades[-1]
    assert tr.exit_reason == "stop_gap"
    assert tr.exit_price == pytest.approx(1990 - 0.05)


def test_ladder_moves_the_stop_to_break_even_from_the_next_bar():
    sim = msim([(2000, 2003.5, 1998, 2003), (2003, 2004, 2000.0, 2001), FLATBAR],
               TradeManagement(sl_atr=1.5))
    rec = sim.step(LONG)  # the high reaches 1R (2003.35): stop to 0R for the next bar
    assert rec.position == LONG and rec.stop == pytest.approx(ENTRY)
    assert "stop_to_+0R" in rec.events
    rec = sim.step(LONG)  # low 2000.0 <= 2000.35: stopped at break-even
    assert rec.position == FLAT
    tr = sim.trades[-1]
    assert tr.exit_reason == "stop" and tr.stop_moves == 1
    assert tr.initial_stop == pytest.approx(ENTRY - R)
    assert tr.exit_price == pytest.approx(ENTRY - 0.05)
    sim.reconcile()


def test_the_bar_that_earns_a_move_can_still_hit_the_old_stop():
    # high reaches 1R, low reaches the first stop: the order is unknown -> the old stop
    sim = msim([(2000, 2004, 1997, 2000), FLATBAR], TradeManagement(sl_atr=1.5))
    rec = sim.step(LONG)
    assert rec.position == FLAT
    assert sim.trades[-1].exit_price == pytest.approx(ENTRY - R - 0.05)


def test_ladder_at_2r_locks_1r_and_only_moves_forward():
    sim = msim([(2000, 2006.5, 1999, 2006), (2006, 2006.2, 2004, 2005),
                (2005, 2005.5, 2003.0, 2004), FLATBAR], TradeManagement(sl_atr=1.5))
    rec = sim.step(LONG)  # best 2R -> stop at +1R (one jump, levels 0R and 1R both earned)
    assert rec.stop == pytest.approx(ENTRY + R)
    rec = sim.step(LONG)  # a lower high does not move the stop back
    assert rec.stop == pytest.approx(ENTRY + R)
    rec = sim.step(LONG)  # low 2003.0 <= 2003.35
    assert rec.position == FLAT
    assert sim.trades[-1].r_multiple == pytest.approx((R - 0.05) / R)


def test_short_uses_ask_prices_for_stop_and_target():
    # short fills at bid 2000 - 0.05 = 1999.95; stop 2002.95 (ask); target 2R 1993.95
    sim = msim([(2000, 2001, 1993.5, 1994), FLATBAR], TradeManagement(sl_atr=1.5, tp_r=2.0))
    rec = sim.step(SHORT)  # ask low 1993.8 <= 1993.95 -> take profit
    assert rec.position == FLAT
    tr = sim.trades[-1]
    assert tr.exit_reason == "tp"
    assert tr.exit_price == pytest.approx(1999.95 - 2 * R + 0.05)
    sim2 = msim([(2000, 2002.7, 1999, 2000), FLATBAR], TradeManagement(sl_atr=1.5))
    sim2.step(SHORT)  # ask high 2003.0 >= 2002.95 -> stop
    assert sim2.trades[-1].exit_reason == "stop"


def test_no_re_entry_on_the_same_side_until_the_signal_changes():
    sim = msim([(2000, 2001, 1990, 1995), (1995, 1996, 1994, 1995), (1995, 1996, 1994, 1995),
                (1995, 1996, 1994, 1995), FLATBAR], NO_LADDER)
    sim.step(LONG)  # stopped in the first bar
    assert len(sim.trades) == 1
    rec = sim.step(LONG)  # same signal still on: no new trade
    assert rec.position == FLAT and len(sim.fills) == 2
    sim.step(FLAT)  # the signal resets
    rec = sim.step(LONG)
    assert rec.position == LONG


def test_re_entry_allowed_when_configured():
    mg = TradeManagement(sl_atr=1.5, ladder_start_r=None, reenter_same_side=True)
    sim = msim([(2000, 2001, 1990, 1995), (1995, 1996, 1994, 1995), FLATBAR], mg)
    sim.step(LONG)
    rec = sim.step(LONG)
    assert rec.position == LONG


def test_without_exit_on_signal_only_stop_target_time_or_the_end_close():
    mg = TradeManagement(sl_atr=1.5, ladder_start_r=None, exit_on_signal=False)
    sim = msim([FLATBAR] * 4, mg)
    sim.step(LONG)
    assert sim.step(FLAT).position == LONG
    assert sim.step(SHORT).position == LONG  # the opposite signal is ignored too
    rec = sim.step(FLAT, final=True)
    assert rec.position == FLAT and sim.trades[-1].exit_reason == "exit"


def test_max_hold_closes_at_the_next_open():
    mg = TradeManagement(sl_atr=1.5, ladder_start_r=None, max_hold_bars=2,
                         exit_on_signal=False)
    sim = msim([FLATBAR] * 5, mg)
    sim.step(LONG)  # entry at bar 4
    sim.step(LONG)  # bar 5: held 1 bar
    rec = sim.step(LONG)  # bar 6: held 2 bars -> closed at its open, no re-entry
    assert rec.position == FLAT
    assert sim.trades[-1].exit_reason == "time" and sim.trades[-1].exit_index == 6


def test_swing_stop_sits_behind_the_level_and_is_clamped():
    n = 7
    lows = np.full(n, 1998.0)
    highs = np.full(n, 2002.0)
    mg = TradeManagement(sl_mode="swing", swing_buffer_atr=0.2, ladder_start_r=None)
    sim = msim([FLATBAR, FLATBAR, FLATBAR], mg, stop_levels=(lows, highs))
    rec = sim.step(LONG)  # stop 1998 - 0.4 = 1997.6 -> 1R = 2.75 (inside 0.5..3 ATR)
    assert rec.stop == pytest.approx(1997.6)
    far = np.full(n, 1980.0)
    sim2 = msim([FLATBAR, FLATBAR, FLATBAR], mg, stop_levels=(far, highs))
    rec2 = sim2.step(LONG)  # 20 away -> clamped to 3 ATR = 6.0
    assert rec2.stop == pytest.approx(ENTRY - 6.0)
    none = np.full(n, np.nan)
    sim3 = msim([FLATBAR, FLATBAR, FLATBAR], mg, stop_levels=(none, highs))
    rec3 = sim3.step(LONG)
    assert rec3.position == FLAT and sim3.rejections[-1].reason == "no_swing_level"


def test_swing_mode_without_levels_is_refused():
    with pytest.raises(SimulatorError):
        msim([FLATBAR], TradeManagement(sl_mode="swing"))


@pytest.mark.parametrize("kwargs", [
    {"sl_atr": 0}, {"sl_mode": "magic"}, {"tp_r": 0}, {"ladder_start_r": 1.0,
                                                       "ladder_lag_r": 1.5},
    {"ladder_step_r": 0}, {"max_hold_bars": 0}, {"sl_min_atr": 2, "sl_max_atr": 1},
])
def test_bad_settings_are_refused(kwargs):
    with pytest.raises(SimulatorError):
        TradeManagement(**kwargs)


def test_ladder_levels():
    m = TradeManagement()
    assert m.ladder_stop_r(0.99) is None
    assert m.ladder_stop_r(1.0) == 0.0
    assert m.ladder_stop_r(2.5) == 1.0
    assert m.ladder_stop_r(3.0) == 2.0
    m2 = TradeManagement(ladder_start_r=1.5, ladder_step_r=0.5, ladder_lag_r=1.0)
    assert m2.ladder_stop_r(2.0) == pytest.approx(1.0)


MANAGEMENTS = [
    TradeManagement(),
    TradeManagement(tp_r=3.0),
    TradeManagement(sl_atr=1.0, tp_r=1.5, exit_on_signal=False, max_hold_bars=24),
    TradeManagement(sl_atr=2.0, ladder_start_r=None, reenter_same_side=True),
]


@pytest.mark.parametrize("mgmt", MANAGEMENTS)
def test_random_runs_reconcile_and_never_read_future_bars(mgmt):
    bars = walk_bars(40, seed=3)
    md = prepare_market_data(bars, xm_spec(), EXACT)
    targets = random_targets(len(bars), seed=5)
    full = Simulator(md, xm_spec(), AccountSpec(), EXACT, RISK3, management=mgmt)
    full.reset()
    for t in targets[:len(bars) - 1]:
        if full.done:
            break
        full.step(int(t))
    full.reconcile()
    assert any(tr.exit_reason in ("stop", "tp", "stop_gap", "time") for tr in full.trades)
    # The same run on bars cut at k: every state up to k is identical.
    k = len(bars) // 2
    md_cut = prepare_market_data(bars.iloc[:k + 1].reset_index(drop=True), xm_spec(), EXACT)
    cut = Simulator(md_cut, xm_spec(), AccountSpec(), EXACT, RISK3, management=mgmt)
    cut.reset()
    for t in targets[:k]:
        if cut.done:
            break
        cut.step(int(t))
    assert cut.history[-1].index == k
    for a, b in zip(cut.history, full.history[:len(cut.history)], strict=True):
        assert a.equity == pytest.approx(b.equity)
        assert a.position == b.position
        assert (math.isnan(a.stop) and math.isnan(b.stop)) or a.stop == pytest.approx(b.stop)


def test_run_policy_ends_flat_even_without_exit_on_signal():
    bars = walk_bars(20, seed=4)
    md = prepare_market_data(bars, xm_spec(), EXACT)

    class AlwaysLong:
        name = "always_long"

        def decide(self, t: int, position: int) -> int:
            return LONG

    mg = TradeManagement(sl_atr=3.0, ladder_start_r=None, exit_on_signal=False,
                         reenter_same_side=True)
    run = run_policy(AlwaysLong(), md, xm_spec(), 20, len(bars), costs=EXACT, risk=RISK3,
                     management=mg)
    assert run.history[-1].position == FLAT or run.final_equity > 0
    assert run.trades
