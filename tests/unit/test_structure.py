"""Market-structure rules (D-134): trend from confirmed swings, reversal, support and
resistance levels, breakout and failed breakout. Hand-made zigzags, not real data."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.features.builder import V1_INPUTS, build_inputs
from ai_trader.features.structure import (
    STRUCTURE_INPUTS,
    structure_events,
    structure_inputs,
)
from tests.feature_helpers import synthetic_bars


def zigzag(points: list[float], leg: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closes that walk linearly between turning points; high/low = close +- 0.5."""
    c: list[float] = []
    for a, b in zip(points[:-1], points[1:], strict=True):
        c += list(np.linspace(a, b, leg, endpoint=False))
    c.append(points[-1])
    close = np.array(c)
    return close + 0.5, close - 0.5, close


def test_higher_highs_and_lows_make_an_up_trend_then_a_reversal_down():
    up = [100, 110, 105, 115, 110, 120, 114]
    down = [104, 108, 98, 102, 92, 96]
    h, lo, c = zigzag(up + down)
    ev = structure_events(h, lo, c, k=2)
    first_up = int(np.argmax(ev.trend == 1))
    assert first_up > 0 and ev.trend[first_up] == 1
    assert ev.reversal_down.sum() >= 1
    rd = int(np.argmax(ev.reversal_down))
    assert rd > first_up and ev.trend[rd] == -1
    assert not ev.reversal_up[: rd + 1].any()  # the first trend is no reversal


def test_trend_waits_for_the_confirming_bars():
    h, lo, c = zigzag([100, 110, 105, 115, 110, 120, 114])
    k = 2
    ev = structure_events(h, lo, c, k=k)
    first = int(np.argmax(ev.trend == 1))
    # the swing that completes HH + HL confirms k bars after the swing bar itself
    ev_cut = structure_events(h[: first], lo[: first], c[: first], k=k)
    assert (ev_cut.trend != 1).all()


def test_repeated_tops_make_a_level_with_touches_then_breakout_and_failure():
    # three tops near 110 -> a resistance with 3 touches; then a break and a fall back
    h, lo, c = zigzag([100, 110, 102, 110.2, 101, 109.9, 103, 114, 106, 100])
    ev = structure_events(h, lo, c, k=2)
    assert ev.resistance_touches.max() >= 3
    bo = np.flatnonzero(ev.breakout_up)
    assert len(bo) >= 1
    assert ev.breakout_level[bo[0]] == pytest.approx(110.5, abs=0.4)
    assert ev.failed_up.any()
    assert np.flatnonzero(ev.failed_up)[0] > bo[0]


def test_support_touch_needs_a_real_level_and_a_close_back_above():
    h, lo, c = zigzag([110, 100, 108, 100.2, 107, 100.1, 106])
    ev = structure_events(h, lo, c, k=2)
    touches = np.flatnonzero(ev.support_touch)
    assert len(touches) >= 1
    for t in touches:
        assert c[t] > ev.support[t - 1]


@pytest.mark.parametrize("frac", [0.3, 0.5, 0.75])
def test_structure_never_repaints(frac):
    bars = synthetic_bars("2022-01-02", "2022-04-01")
    full = structure_inputs(bars)
    t = int(len(bars) * frac)
    cut = structure_inputs(bars.iloc[: t + 1].copy())
    for col in full.columns:
        np.testing.assert_allclose(full[col].to_numpy()[: t + 1], cut[col].to_numpy(),
                                   atol=1e-12, equal_nan=True, err_msg=col)


def test_structure_inputs_are_in_the_library_but_not_in_v1():
    bars = synthetic_bars("2022-01-02", "2022-03-01")
    frame = build_inputs(bars, 0.01).frame
    assert set(STRUCTURE_INPUTS) <= set(frame.columns)
    assert not set(STRUCTURE_INPUTS) & set(V1_INPUTS)
    vals = frame.loc[:, list(STRUCTURE_INPUTS)].iloc[500:]
    assert np.isfinite(vals.to_numpy()).all()
    assert (vals.abs() <= 10.0).all().all()
    assert vals["st_trend"].isin([-1.0, 0.0, 1.0]).all()


def test_bad_swing_width_is_refused():
    h, lo, c = zigzag([1, 2, 1])
    with pytest.raises(ValueError):
        structure_events(h, lo, c, k=0)
