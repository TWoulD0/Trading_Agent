"""Helpers for simulator tests: the real XM fixture with proven UTC times, and tiny
hand-made bar tables for hand-calculated cases. Synthetic prices are not real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.data import timezone as tz
from ai_trader.data.bars import apply_offsets, empty_offsets, validate_bars
from ai_trader.environments.specs import SymbolSpec, load_symbol_spec

FIXTURES = Path(__file__).resolve().parent / "fixtures"
XM_FILE = FIXTURES / "xm_gold_h1_2024-02-25_2024-05-04_raw.csv"
SPECS_FILE = FIXTURES / "xm_gold_specs.json"


def xm_spec() -> SymbolSpec:
    return load_symbol_spec(SPECS_FILE)


def xm_bars_proven() -> pd.DataFrame:
    """The real XM H1 fixture with UTC times from the M1 offset proof (EU DST, base 2)."""
    raw = pd.read_csv(XM_FILE, parse_dates=["time_raw"])
    n = len(raw)
    bars = pd.DataFrame({
        "time_raw": raw["time_raw"].astype("datetime64[ns]"),
        "utc_offset_h": empty_offsets(n),
        "time_utc": pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]"),
        "open": raw["open"].astype(float), "high": raw["high"].astype(float),
        "low": raw["low"].astype(float), "close": raw["close"].astype(float),
        "spread_points": raw["spread_points"].astype("Int64"),
        "tick_volume": raw["tick_volume"].astype("Int64"),
    })
    weeks = tz.session_anchor_offsets(bars)
    proof = tz.fit_rule_to_weeks(bars, [(w.week, w.best_lag) for w in weeks if w.clear],
                                 len(weeks))
    assert proof.status == "proven"
    out = apply_offsets(bars, tz.offsets_for(bars, proof))
    validate_bars(out)
    return out


def make_bars(times_utc: list[str] | pd.DatetimeIndex, ohlc: list[tuple[float, float, float,
              float]], spread_points: int | list[int] = 30,
              server_offset_h: int = 2) -> pd.DataFrame:
    """A bar table from UTC open times and bid OHLC. ``time_raw`` = UTC + server offset."""
    utc = pd.DatetimeIndex(pd.to_datetime(times_utc, utc=True))
    n = len(utc)
    arr = np.asarray(ohlc, dtype=float)
    spreads = [spread_points] * n if isinstance(spread_points, int) else list(spread_points)
    df = pd.DataFrame({
        "time_raw": pd.Series(utc.tz_localize(None) + pd.Timedelta(hours=server_offset_h),
                              dtype="datetime64[ns]"),
        "utc_offset_h": pd.Series([server_offset_h] * n, dtype="Int16"),
        "time_utc": pd.Series(utc, dtype="datetime64[ns, UTC]"),
        "open": arr[:, 0], "high": arr[:, 1], "low": arr[:, 2], "close": arr[:, 3],
        "spread_points": pd.array(spreads, dtype="Int64"),
        "tick_volume": pd.array([100] * n, dtype="Int64"),
    })
    validate_bars(df)
    return df


def flat_bars(start_utc: str, n: int, price: float = 2000.0, rng: float = 1.0,
              spread_points: int = 30) -> pd.DataFrame:
    """``n`` contiguous hourly bars, constant open/close, high/low +- ``rng``."""
    times = pd.date_range(start_utc, periods=n, freq="h", tz="UTC")
    return make_bars(times, [(price, price + rng, price - rng, price)] * n, spread_points)
