"""Hand cases for the SMC definitions (features/smc.py) and their no-repaint rule."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.features.smc import smc_events
from tests.feature_helpers import synthetic_bars


def _ev(high, low=None, close=None, k=2):
    h = np.asarray(high, dtype=float)
    lo = h - 1 if low is None else np.asarray(low, dtype=float)
    c = (h + lo) / 2 if close is None else np.asarray(close, dtype=float)
    return smc_events(h, lo, c, k)


def test_swing_high_is_known_only_k_bars_later() -> None:
    #       0  1  2   3  4  5  6
    high = [1, 2, 3, 10, 4, 3, 2]
    ev = _ev(high, k=2)
    assert not ev.swing_high_confirmed[:5].any()
    assert ev.swing_high_confirmed[5]  # swing at bar 3, confirmed at 3 + 2
    assert np.isnan(ev.swing_high_level[4])
    assert ev.swing_high_level[5] == 10


def test_equal_tops_count_once_first_one() -> None:
    high = [1, 2, 10, 10, 3, 2, 1]
    ev = _ev(high, k=2)
    # bar 2 is higher than the 2 before and >= the 2 after: swing at 2 (confirmed at 4)
    assert ev.swing_high_confirmed[4]
    # bar 3 is not higher than bar 2: no second swing (would be confirmed at 5)
    assert not ev.swing_high_confirmed[5]


def test_swing_low_mirror() -> None:
    low = [9, 8, 7, 1, 6, 7, 8]
    high = [x + 1 for x in low]
    ev = _ev(high, low, k=2)
    assert ev.swing_low_confirmed[5]
    assert ev.swing_low_level[5] == 1


def test_bos_then_choch() -> None:
    # swing high 10 at bar 3 (confirmed at 5), swing low 1 at bar 7 (confirmed at 9)
    high = [5, 6, 7, 10, 8, 7, 6, 4, 5, 6, 12, 9, 8, 6, 5, 3, 2]
    low = [h - 2 for h in high]
    low[7] = 1
    close = [h - 1 for h in high]
    close[10] = 11  # close above 10 -> BOS up (structure was 0)
    close[16] = 0.5  # close below swing low 1 -> CHoCH down (structure was +1)
    ev = smc_events(np.array(high, float), np.array(low, float), np.array(close, float), 2)
    assert ev.bos_up[10] and not ev.choch_up[10]
    assert ev.structure[10] == 1
    assert ev.choch_down[16] and not ev.bos_down[16]
    assert ev.structure[16] == -1
    assert ev.structure[9] == 0  # nothing broken before bar 10


def test_level_breaks_only_once() -> None:
    high = [5, 6, 7, 10, 8, 7, 6, 11, 12, 13]
    close = [4, 5, 6, 9, 7, 6, 5, 10.5, 11.5, 12.5]
    ev = smc_events(np.array(high, float), np.array(high, float) - 2, np.array(close, float), 2)
    assert ev.bos_up[7]
    assert not ev.bos_up[8:].any()


def test_bullish_and_bearish_fvg_and_fill() -> None:
    high = [10, 11, 15, 16, 17, 13, 12, 11]
    low = [9, 10, 12, 14, 15, 11, 9.5, 8]
    close = [9.5, 10.5, 14, 15, 16, 12, 10, 9]
    ev = smc_events(np.array(high, float), np.array(low, float), np.array(close, float), 2)
    # bar 2: low 12 > high[0] 10 -> bullish FVG zone 10..12
    assert ev.fvg_bull_new[2]
    assert (ev.fvg_new_bottom[2], ev.fvg_new_top[2]) == (10, 12)
    # at bar 5 (close 12) the 10..12 zone is the nearest below; bar 6 low 9.5 <= 10 fills it
    assert ev.fvg_below_dist[5] == pytest.approx(0.0)
    assert not ev.fvg_bear_new[2]


def test_bearish_fvg() -> None:
    high = [20, 19, 15]
    low = [18, 16, 13]
    ev = smc_events(np.array(high, float), np.array(low, float), np.array([19, 17, 14.0]), 1)
    assert ev.fvg_bear_new[2]
    assert (ev.fvg_new_bottom[2], ev.fvg_new_top[2]) == (15, 18)
    assert ev.fvg_above_dist[2] == pytest.approx(1.0)  # bottom 15 - close 14


def test_sweeps() -> None:
    # swing high 10 at bar 3, confirmed at bar 5
    high = [5, 6, 7, 10, 8, 7, 11, 6]
    low = [h - 2 for h in high]
    close = [h - 1 for h in high]
    close[6] = 9.5  # wick above 10, close back below: bearish sweep
    ev = smc_events(np.array(high, float), np.array(low, float), np.array(close, float), 2)
    assert ev.sweep_bear[6]
    assert not ev.bos_up[6]
    assert not ev.sweep_bull.any()


def test_smc_never_repaints() -> None:
    b = synthetic_bars("2022-01-02", "2022-03-01")
    h, lo, c = (b[x].to_numpy(float) for x in ("high", "low", "close"))
    full = smc_events(h, lo, c, 3)
    for t in (100, 333, 700):
        part = smc_events(h[: t + 1], lo[: t + 1], c[: t + 1], 3)
        for name, arr in vars(full).items():
            np.testing.assert_array_equal(np.asarray(arr)[: t + 1], np.asarray(
                getattr(part, name)), err_msg=f"{name} repaints")


def test_bad_k() -> None:
    with pytest.raises(ValueError):
        smc_events(np.ones(5), np.ones(5), np.ones(5), 0)
