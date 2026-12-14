"""Slow H4/D1 rule benchmarks (D-111): causal, change only on completed higher bars,
and the simulator uses the slow stop ATR."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.benchmarks.slow import (
    SLOW_CONTROLS,
    SLOW_FAMILIES,
    STOP_ATR_MULT,
    higher_frames,
    slow_targets,
)
from ai_trader.environments.market_data import CostConfig, prepare_market_data
from ai_trader.environments.simulator import FLAT, LONG, Simulator, SimulatorError
from ai_trader.environments.specs import AccountSpec
from tests.feature_helpers import perturb_after, synthetic_bars
from tests.sim_helpers import make_bars, xm_spec

ALL = [v for vs in {**SLOW_CONTROLS, **SLOW_FAMILIES}.values() for v in vs]


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return synthetic_bars("2021-01-03", "2022-06-01", seed=5, drift=0.00002)


@pytest.fixture(scope="module")
def frames(bars):
    return higher_frames(bars)


def test_variant_list_is_the_pre_registered_one() -> None:
    names = [v.name for vs in SLOW_FAMILIES.values() for v in vs]
    assert len(names) == 12 and len(set(names)) == 12  # 12 trials (D-111)
    assert {v.p()["tf"] for v in ALL} == {"H4", "D1"}


@pytest.mark.parametrize("cut_frac", [0.35, 0.6, 0.85])
def test_targets_never_use_future_bars(bars, frames, cut_frac) -> None:
    t = int(len(bars) * cut_frac)
    other = higher_frames(perturb_after(bars, t))
    short = higher_frames(bars.iloc[: t + 1].reset_index(drop=True))
    for v in ALL:
        tf = v.p()["tf"]
        a = slow_targets(v, frames[tf])[: t + 1]
        np.testing.assert_array_equal(a, slow_targets(v, other[tf])[: t + 1], v.name)
        np.testing.assert_array_equal(a, slow_targets(v, short[tf]), v.name)
        sa, sb = frames[tf].stop_atr()[: t + 1], other[tf].stop_atr()[: t + 1]
        np.testing.assert_array_equal(sa, sb)


def test_targets_change_only_when_a_higher_bar_completes(frames) -> None:
    for v in ALL:
        hf = frames[v.p()["tf"]]
        tg = slow_targets(v, hf)
        changed = np.flatnonzero(np.diff(tg) != 0) + 1
        new_bar = np.flatnonzero(np.diff(hf.idx) != 0) + 1
        assert set(changed) <= set(new_bar), v.name


def test_slow_rules_trade_rarely(frames) -> None:
    v = next(x for x in SLOW_FAMILIES["slow_trend_d1"] if x.p().get("lookback") == 20)
    tg = slow_targets(v, frames["D1"])
    days = len(frames["D1"].bars)
    assert np.count_nonzero(np.diff(tg)) <= days  # at most one change per trading day


def test_simulator_uses_the_given_stop_atr() -> None:
    ohlc = [(2000.0, 2001.0, 1999.0, 2000.0)] * 8
    times = pd.date_range("2024-01-08 01:00", periods=len(ohlc), freq="h", tz="UTC")
    costs = CostConfig(spread_uplift=1.0, slippage_points=5.0)
    md = prepare_market_data(make_bars(times, ohlc), xm_spec(), costs)
    stop_atr = np.full(len(md), 20.0)
    sim = Simulator(md, xm_spec(), AccountSpec(initial_balance=100_000.0), costs,
                    stop_atr=stop_atr)
    sim.reset(3)
    rec = sim.step(LONG)
    assert rec.stop == pytest.approx(2000.35 - STOP_ATR_MULT * 20.0)
    # 0.25% of 100,000 = 250 USD over a 60 USD stop x 100 oz -> 0.041 lots
    assert rec.lots == pytest.approx(0.041)
    sim.step(FLAT)


def test_simulator_refuses_a_stop_atr_of_the_wrong_length() -> None:
    ohlc = [(2000.0, 2001.0, 1999.0, 2000.0)] * 5
    times = pd.date_range("2024-01-08 01:00", periods=len(ohlc), freq="h", tz="UTC")
    md = prepare_market_data(make_bars(times, ohlc), xm_spec(), CostConfig())
    with pytest.raises(SimulatorError):
        Simulator(md, xm_spec(), stop_atr=np.ones(3))
