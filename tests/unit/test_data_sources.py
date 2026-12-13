"""Dukascopy CSV import, spread profile and the MT5 reader.

The MT5 tests use a fake ``mt5`` object. They are mock tests, not live MT5 tests.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ai_trader.connectors import mt5_readonly as mr
from ai_trader.data import dukascopy, spread
from ai_trader.data.bars import apply_offsets, validate_bars
from tests.data_helpers import make_pair

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

BID_CSV = """Gmt time,Open,High,Low,Close,Volume
08.01.2024 00:00:00.000,2028.10,2030.00,2027.50,2029.00,1500.5
08.01.2024 01:00:00.000,2029.00,2031.20,2028.40,2030.10,1320.0
08.01.2024 02:00:00.000,2030.10,2030.10,2030.10,2030.10,0
08.01.2024 03:00:00.000,2030.10,2032.00,2029.90,2031.50,990.0
"""
ASK_CSV = BID_CSV.replace("2028.10,2030.00,2027.50,2029.00",
                          "2028.40,2030.30,2027.80,2029.30")


def _write(tmp_path, bid=BID_CSV, ask=ASK_CSV):
    b, a = tmp_path / "bid.csv", tmp_path / "ask.csv"
    b.write_text(bid, encoding="utf-8")
    a.write_text(ask, encoding="utf-8")
    return b, a


def test_dukascopy_import_merges_and_drops_flat_fillers(tmp_path):
    bars, summary = dukascopy.import_bid_ask(*_write(tmp_path))
    validate_bars(bars)
    assert summary.flat_dropped == 2  # one in each file
    assert len(bars) == 3
    assert str(bars["time_utc"].dt.tz) == "UTC"
    assert bars.loc[0, "ask_close"] == pytest.approx(2029.30)
    assert (bars["utc_offset_h"] == 0).all()


def test_dukascopy_rejects_local_time(tmp_path):
    with pytest.raises(dukascopy.DukascopyImportError, match="local time"):
        dukascopy.import_bid_ask(*_write(tmp_path, bid=BID_CSV.replace("Gmt time", "Local time")))


def test_dukascopy_rejects_bad_time_format(tmp_path):
    bad = BID_CSV.replace("08.01.2024 00:00:00.000", "Jan 8 2024 midnight")
    with pytest.raises(dukascopy.DukascopyImportError, match="format"):
        dukascopy.import_bid_ask(*_write(tmp_path, bid=bad))


def test_committed_fixture_imports():
    bars, summary = dukascopy.import_bid_ask(FIXTURES / "dukascopy_like_bid_h1.csv",
                                             FIXTURES / "dukascopy_like_ask_h1.csv")
    assert summary.merged_rows == len(bars) > 0


def test_spread_profile_and_combine():
    broker, ref = make_pair("2024-01-07", "2024-02-04")
    xm = apply_offsets(broker, pd.Series(np.full(len(broker), 2)))
    xm_prof = spread.spread_profile(xm)
    assert xm_prof["median"].eq(25).all()
    duka_prof = spread.spread_profile(ref, spread.dukascopy_spread_points(ref, 0.01))
    assert duka_prof["median"].eq(30).all()
    combined = spread.combine_profiles(xm_prof, duka_prof)
    assert combined["median"].eq(30).all()  # the larger cost wins
    assert set(combined.index.get_level_values("weekday")) <= {0, 1, 2, 3, 4, 6}


def test_spread_profile_needs_utc():
    broker, _ = make_pair("2024-01-07", "2024-01-14")
    with pytest.raises(spread.SpreadError):
        spread.spread_profile(broker)


# ---- MT5 reader with a fake terminal (mock, not live) ----

def _fake_mt5(trade_mode=0, maxbars=10, n_rates=10, symbols=("EURUSD", "GOLD#")):
    rates = np.zeros(n_rates, dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"),
                                     ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"),
                                     ("spread", "i4"), ("real_volume", "i8")])
    rates["time"] = 1704729600 + 3600 * np.arange(n_rates)
    for col in ("open", "high", "low", "close"):
        rates[col] = 2000.0
    rates["spread"] = 20
    calls: list[str] = []

    def rec(name, value):
        def fn(*args, **kwargs):
            calls.append(name)
            return value
        return fn

    fake = SimpleNamespace(
        TIMEFRAME_H1=16385, TIMEFRAME_H4=16388, TIMEFRAME_D1=16408,
        initialize=rec("initialize", True), shutdown=rec("shutdown", None),
        last_error=rec("last_error", (1, "Success")),
        account_info=rec("account_info", SimpleNamespace(trade_mode=trade_mode, currency="USD",
                                                         leverage=1000, margin_mode=0,
                                                         login=12345)),
        symbols_get=rec("symbols_get", [SimpleNamespace(name=s) for s in symbols]),
        copy_rates_from_pos=rec("copy_rates_from_pos", rates),
    )
    return fake, calls


def test_account_must_be_demo():
    fake, _ = _fake_mt5(trade_mode=2)
    with pytest.raises(mr.MT5ReadError, match="not demo"):
        mr.account_summary(fake)


def test_account_summary_has_no_login():
    fake, _ = _fake_mt5()
    summary = mr.account_summary(fake)
    assert summary.trade_mode == "demo"
    assert "12345" not in str(summary)


def test_resolve_gold_symbol():
    fake, _ = _fake_mt5()
    assert mr.resolve_gold_symbol(fake) == "GOLD#"
    fake2, _ = _fake_mt5(symbols=("EURUSD", "XAUEUR"))
    with pytest.raises(mr.MT5ReadError, match="candidates"):
        mr.resolve_gold_symbol(fake2)


def test_copy_bars_drops_forming_bar_and_flags_limit():
    fake, calls = _fake_mt5(maxbars=10, n_rates=10)
    bars, result = mr.copy_bars(fake, "GOLD#", "H1", 10)
    validate_bars(bars)
    assert len(bars) == 9
    assert result.hit_bar_limit
    assert bars["time_utc"].isna().all()  # broker time is not assumed to be UTC
    assert str(bars.loc[0, "time_raw"]) == "2024-01-08 16:00:00"
    assert set(calls) <= {"copy_rates_from_pos"}


def test_copy_bars_below_limit_has_no_warning():
    fake, _ = _fake_mt5(n_rates=5)
    _, result = mr.copy_bars(fake, "GOLD#", "D1", 10)
    assert not result.hit_bar_limit


def test_connect_failure_raises_and_reports_last_error(monkeypatch):
    fake, _ = _fake_mt5()
    fake.initialize = lambda *a, **k: False
    fake.last_error = lambda: (-6, "Terminal: Authorization failed")
    monkeypatch.setattr(mr, "_load", lambda: fake)
    with pytest.raises(mr.MT5ReadError, match="Authorization failed"):
        mr.connect().__enter__()


def test_tick_spread_vs_bars_finds_bar_is_minimum():
    hours = pd.date_range("2026-12-08 01:00", periods=3, freq="h")
    ticks = pd.DataFrame({
        "time_raw": hours.repeat(4) + pd.to_timedelta(np.tile([0, 10, 20, 30], 3), unit="min"),
        "bid": 2000.0,
        "ask": 2000.0 + np.tile([0.49, 0.55, 0.57, 0.70], 3),
    })
    bars = pd.DataFrame({"time_raw": hours, "spread_points": pd.array([49, 49, 49],
                                                                      dtype="Int64")})
    table = spread.tick_spread_vs_bars(ticks, bars, 0.01)
    summary = spread.summarize_uplift(table)
    assert summary["share_bar_equals_tick_min"] == 1.0
    assert summary["median_uplift_mean"] == pytest.approx((49 + 55 + 57 + 70) / 4 / 49)
