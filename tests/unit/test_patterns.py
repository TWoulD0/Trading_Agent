"""M5d pattern library (D-122): fixed, causal (no future bars), and the trade rule
(non-overlapping trades, fixed hold, no re-entry after a stop)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.benchmarks import patterns as pat
from ai_trader.evaluation.pattern_finder import (
    CostModel,
    benjamini_hochberg,
    event_results,
    rollover_count,
)
from tests.feature_helpers import perturb_after, synthetic_bars
from tests.sim_helpers import xm_bars_proven

PRE_REGISTERED_HASH = "cd691534f790a70b"  # D-122: changing the library changes this


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return synthetic_bars("2021-01-03", "2021-09-01", seed=3)


def test_library_is_the_pre_registered_one() -> None:
    assert len(pat.LIBRARY) == 93
    cands = pat.all_candidates()
    assert len(cands) == 93 * 2 * 3 == 558
    assert len({c.name for c in cands}) == 558
    assert pat.library_hash() == PRE_REGISTERED_HASH
    fams = {pat.family_of(c) for c in pat.LIBRARY}
    assert fams == {"time_hour", "weekday_session", "big_move", "session_move", "smc",
                    "prev_day", "squeeze", "weekend_gap"}


def test_candidate_names_round_trip() -> None:
    for c in pat.all_candidates()[:50]:
        assert pat.Candidate.from_name(c.name) == c
    with pytest.raises(pat.PatternError):
        pat.Candidate.from_name("hour=01|up|h4")
    with pytest.raises(pat.PatternError):
        pat.condition(pat.pattern_data(synthetic_bars("2022-01-02", "2022-01-20")), "nope")


@pytest.mark.parametrize("cut_frac", [0.3, 0.55, 0.8])
def test_conditions_never_use_future_bars(bars, cut_frac) -> None:
    t = int(len(bars) * cut_frac)
    full = pat.all_conditions(pat.pattern_data(bars))
    other = pat.all_conditions(pat.pattern_data(perturb_after(bars, t)))
    short = pat.all_conditions(pat.pattern_data(bars.iloc[: t + 1].reset_index(drop=True)))
    for name in pat.LIBRARY:
        np.testing.assert_array_equal(full[name][: t + 1], other[name][: t + 1], name)
        np.testing.assert_array_equal(full[name][: t + 1], short[name], name)


def test_conditions_on_real_xm_bars_are_causal_and_fire() -> None:
    xm = xm_bars_proven()
    t = int(len(xm) * 0.7)
    full = pat.all_conditions(pat.pattern_data(xm))
    short = pat.all_conditions(pat.pattern_data(xm.iloc[: t + 1].reset_index(drop=True)))
    for name in pat.LIBRARY:
        np.testing.assert_array_equal(full[name][: t + 1], short[name], name)
    fired = sum(bool(f.any()) for f in full.values())
    assert fired >= 60  # most conditions happen in 10 weeks of real gold


def test_time_conditions_use_the_close_hour(bars) -> None:
    d = pat.pattern_data(bars)
    f = pat.condition(d, "hour=10")
    close_hours = (pd.DatetimeIndex(bars["time_utc"]) + pd.Timedelta(hours=1)).hour
    assert (close_hours[f] == 10).all() and f.sum() > 100


def test_entries_do_not_overlap_and_end_inside_the_span() -> None:
    flag = np.zeros(100, dtype=bool)
    flag[[10, 11, 13, 14, 20, 90, 95]] = True
    e = pat.entries(flag, hold=4, start=5, end=98)
    assert e.tolist() == [10, 14, 20, 90]  # 11, 13 inside the trade from 10; 95+4 > 96
    valid = np.ones(100, dtype=bool)
    valid[14] = False
    assert pat.entries(flag, 4, 5, 98, valid).tolist() == [10, 20, 90]
    assert pat.entries(flag, 4, 12, 98).tolist() == [13, 20, 90]


def test_policy_enters_holds_and_does_not_re_enter_after_a_stop() -> None:
    flag = np.zeros(40, dtype=bool)
    flag[[5, 20]] = True
    pol = pat.PatternPolicy(pat.Candidate("x", -1, 3), flag, 0, 40)
    pos, out = 0, []
    for t in range(40):
        tgt = pol.decide(t, pos)
        out.append(tgt)
        pos = tgt
    assert [t for t, v in enumerate(out) if v == -1] == [5, 6, 7, 20, 21, 22]
    # stopped out at t=6: flat until the next signal
    assert pol.decide(6, 0) == 0 and pol.decide(7, 0) == 0 and pol.decide(20, 0) == -1


def test_benjamini_hochberg_step_up() -> None:
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True] + [False] * 8
    assert benjamini_hochberg(np.array([0.01, 0.02, 0.03]), 0.05).all()
    assert not benjamini_hochberg(np.full(5, 0.5), 0.05).any()


def test_rollover_count_follows_the_simulator_swap_days() -> None:
    raw = pd.date_range("2024-01-08 10:00", "2024-01-15 10:00", freq="D").to_numpy()  # Mon..Mon
    c = rollover_count(raw, triple_weekday=2)  # Wednesday is the triple day
    # nights ending Mon 1, Tue 1, Wed 3, Thu 1, Fri 1, Sat 0, Sun 0
    assert np.diff(c).tolist() == [1, 1, 3, 1, 1, 0, 0]


def test_scan_cost_includes_spread_slippage_and_overnight_swap() -> None:
    n = 60
    bars = synthetic_bars("2024-01-08", "2024-01-12", seed=1).iloc[:n].reset_index(drop=True)
    d = pat.pattern_data(bars)
    d.close = np.full(n, 2000.0)  # no move: the result is the cost only
    d.atr = np.full(n, 10.0)
    roll = np.zeros(n)
    roll[30:] = 1.0  # one swap night between rows 29 and 30
    cm = CostModel(spread_points=np.full(n, 30.0), rollovers=roll, point=0.01,
                   slippage_points=5.0, swap_long_points=-50.0, swap_short_points=20.0)
    ent = np.array([5, 25])
    long_r = event_results(d, cm, pat.Candidate("x", 1, 4), ent)
    short_r = event_results(d, cm, pat.Candidate("x", -1, 4), ent)
    base = -(30 + 10) * 0.01 / 10.0
    np.testing.assert_allclose(long_r, [base, base - 0.5 / 10.0])  # night: -50 points
    np.testing.assert_allclose(short_r, [base, base + 0.2 / 10.0])  # night: +20 points


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_weekend_gap_is_found_for_any_time_unit(unit) -> None:
    """D-128: pandas 3 on the PC stores times in microseconds; the week start must not
    depend on the unit (the first PC run found 0 weekend gaps)."""
    bars = synthetic_bars("2022-01-02", "2022-02-01", seed=4)
    bars["time_utc"] = bars["time_utc"].astype(f"datetime64[{unit}, UTC]")
    d = pat.pattern_data(bars)
    weeks = pd.DatetimeIndex(bars["time_utc"])[d.week_start]
    assert len(weeks) == 4  # 4 Sunday opens after the first week
    assert (weeks.day_of_week == 6).all()  # Sunday evening UTC
    ref = pat.pattern_data(synthetic_bars("2022-01-02", "2022-02-01", seed=4))
    for name in ("weekend_gap_up", "weekend_gap_down", "hour=10", "mon_asia"):
        np.testing.assert_array_equal(pat.condition(d, name), pat.condition(ref, name))
