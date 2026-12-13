"""H4/D1 context uses completed bars only; time inputs; the TRAIN-only scaler."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.features import context
from ai_trader.features.scaler import ScalerError, TrainScaler
from ai_trader.features.time_features import time_inputs
from tests.feature_helpers import synthetic_bars


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return synthetic_bars("2022-01-02", "2022-04-01")


def test_d1_bins_end_at_17_ny_in_winter_and_summer() -> None:
    t = pd.DatetimeIndex(["2022-01-11 21:00", "2022-01-11 22:00",  # NY 16:00 / 17:00 EST
                          "2022-07-12 20:00", "2022-07-12 22:00"], tz="UTC")  # EDT
    keys = context.bin_keys(t, "D1")
    assert keys[0] == pd.Timestamp("2022-01-11") and keys[1] == pd.Timestamp("2022-01-12")
    assert keys[2] == pd.Timestamp("2022-07-12") and keys[3] == pd.Timestamp("2022-07-13")


def test_sunday_evening_belongs_to_monday() -> None:
    t = pd.DatetimeIndex(["2022-01-09 23:00"], tz="UTC")  # Sunday 18:00 NY
    assert context.bin_keys(t, "D1")[0] == pd.Timestamp("2022-01-10")


def test_only_complete_higher_bars_are_used(bars: pd.DataFrame) -> None:
    for tf in ("H4", "D1"):
        hb = context.higher_bars(bars, tf)
        idx = context.last_complete_bin(bars, hb, tf)
        rows = np.arange(len(bars))
        used = idx >= 0
        # every H1 bar of the used bin is at or before the current row
        assert (hb["last_row"].to_numpy()[idx[used]] <= rows[used]).all()
        # and the bin of the current row is never used before its last bar closes
        own = np.searchsorted(pd.DatetimeIndex(hb["key"]).to_numpy(),
                              context.bin_keys(pd.DatetimeIndex(bars["time_utc"]), tf)
                              .to_numpy())
        last_of_own = hb["last_row"].to_numpy()[own]
        early = rows < last_of_own
        assert (idx[early] < own[early]).all()


def test_prev_day_high_is_yesterday(bars: pd.DataFrame) -> None:
    hb = context.higher_bars(bars, "D1")
    idx = context.last_complete_bin(bars, hb, "D1")
    row = int(hb["first_row"].iloc[5]) + 3  # inside day 5
    assert idx[row] == 4


def test_time_inputs_by_hand() -> None:
    b = pd.DataFrame({"time_utc": pd.to_datetime(["2022-01-14 20:00"], utc=True)})
    t = time_inputs(b)  # close 21:00 UTC = 16:00 NY Friday
    assert t["hours_to_break"].iloc[0] == pytest.approx(1 / 24)
    assert t["hours_to_weekend"].iloc[0] == pytest.approx(1 / 120)
    assert t["session_ny"].iloc[0] == 0.0  # 21:00 is outside 12-21
    assert t["session_london"].iloc[0] == 0.0


def test_scaler_uses_train_rows_only() -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(5, 2, 200), "session_ny": rng.integers(0, 2, 200)})
    times = pd.Series(pd.date_range("2022-01-01", periods=200, freq="h", tz="UTC"))
    train = np.zeros(200, bool)
    train[:100] = True
    s1 = TrainScaler.fit(x, train, times)
    y = x.copy()
    y.loc[100:, "a"] = 1e6  # change only non-train rows
    s2 = TrainScaler.fit(y, train, times)
    assert s1.mean == s2.mean and s1.std == s2.std
    z = s1.transform(y)
    assert z["a"].max() == s1.clip  # clipped
    assert (z["session_ny"] == y["session_ny"]).all()  # bounded input passes through
    assert s1.fit_end_utc == str(times.iloc[99])


def test_scaler_refuses_mismatch_and_roundtrips(tmp_path) -> None:
    x = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) * 2})
    times = pd.Series(pd.date_range("2022-01-01", periods=10, freq="h", tz="UTC"))
    s = TrainScaler.fit(x, np.ones(10, bool), times)
    with pytest.raises(ScalerError):
        s.transform(x[["b", "a"]])
    s.save(tmp_path / "scaler.json")
    assert TrainScaler.load(tmp_path / "scaler.json") == s
    with pytest.raises(ScalerError):
        TrainScaler.fit(x, np.zeros(10, bool), times)
