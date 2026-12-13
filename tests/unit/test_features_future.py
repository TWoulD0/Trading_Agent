"""Future-data tests for every input (plan §9.2, §8.7): a value at bar t must not change
when bars after t are removed or replaced."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.features.builder import V1_INPUTS, build_inputs
from tests.feature_helpers import perturb_after, synthetic_bars
from tests.sim_helpers import xm_bars_proven, xm_spec

POINT = 0.01


@pytest.fixture(scope="module")
def xm() -> pd.DataFrame:
    return xm_bars_proven()


@pytest.fixture(scope="module")
def synth() -> pd.DataFrame:
    return synthetic_bars("2022-01-02", "2022-05-01")


def _same(a: pd.DataFrame, b: pd.DataFrame, upto: int) -> None:
    for col in a.columns:
        np.testing.assert_allclose(a[col].to_numpy()[: upto + 1],
                                   b[col].to_numpy()[: upto + 1], rtol=0, atol=1e-12,
                                   equal_nan=True, err_msg=f"input {col} uses future bars")


@pytest.mark.parametrize("frac", [0.45, 0.6, 0.8, 0.95])
def test_truncation_does_not_change_the_past_xm(xm: pd.DataFrame, frac: float) -> None:
    full = build_inputs(xm, xm_spec().point).frame
    t = int(len(xm) * frac)
    cut = build_inputs(xm.iloc[: t + 1].copy(), xm_spec().point).frame
    _same(full, cut, t)


@pytest.mark.parametrize("frac", [0.4, 0.55, 0.7, 0.9])
def test_replacing_the_future_does_not_change_the_past(synth: pd.DataFrame,
                                                       frac: float) -> None:
    t = int(len(synth) * frac)
    a = build_inputs(synth, POINT).frame
    b = build_inputs(perturb_after(synth, t), POINT).frame
    _same(a, b, t)
    # and the future really changed (the test is not empty)
    assert not np.allclose(a["ret_1"].to_numpy()[t + 2:], b["ret_1"].to_numpy()[t + 2:])


def test_every_library_input_is_checked(synth: pd.DataFrame) -> None:
    frame = build_inputs(synth, POINT).frame
    assert set(V1_INPUTS) <= set(frame.columns)
    assert len(frame.columns) >= 60  # the whole library goes through the tests above


def test_no_raw_prices_in_inputs(xm: pd.DataFrame) -> None:
    s = build_inputs(xm, xm_spec().point)
    x = s.select().iloc[s.first_valid_row:]
    # gold is ~2000-2400 here: no input should look like a price level
    assert float(x.abs().max().max()) < 100


def test_v1_list_size_and_warmup(xm: pd.DataFrame) -> None:
    s = build_inputs(xm, xm_spec().point)
    assert 30 <= len(V1_INPUTS) <= 50
    assert len(set(V1_INPUTS)) == len(V1_INPUTS)
    assert 0 < s.first_valid_row < len(xm) // 2
    assert s.valid[s.first_valid_row:].all()
    assert not s.valid[: s.first_valid_row].any()


def test_inputs_refuse_unproven_times(xm: pd.DataFrame) -> None:
    bad = xm.copy()
    bad.loc[5, "time_utc"] = pd.NaT
    with pytest.raises(ValueError, match="proven UTC"):
        build_inputs(bad, xm_spec().point)


def test_list_hash_changes_with_the_list(xm: pd.DataFrame) -> None:
    s = build_inputs(xm.iloc[:700].copy(), xm_spec().point)
    assert s.list_hash() != s.list_hash(V1_INPUTS[:-1])
