"""Regression on a small real XM GOLD H1 slice (committed fixture, read 2026-12-13).

The slice covers 2024-02-25 to 2024-05-04: the US DST start (10 March) and the EU DST
start (31 March). XM's server clock switched on 31 March, so the proof must find
the EU rule (UTC+2 winter, UTC+3 summer), not the US one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ai_trader.data import quality, spread
from ai_trader.data import timezone as tz
from ai_trader.data.bars import apply_offsets, empty_offsets, validate_bars

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
XM_FILE = FIXTURES / "xm_gold_h1_2024-02-25_2024-05-04_raw.csv"


@pytest.fixture(scope="module")
def xm_raw() -> pd.DataFrame:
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
    validate_bars(bars)
    return bars


def test_fixture_is_clean(xm_raw):
    report = quality.check_bars(xm_raw, "H1")
    assert report.rows == 1127
    assert report.hard_errors == 0


def test_session_anchors_prove_eu_dst_rule(xm_raw):
    weeks = tz.session_anchor_offsets(xm_raw)
    observed = [(w.week, w.best_lag) for w in weeks if w.clear]
    proof = tz.fit_rule_to_weeks(xm_raw, observed, len(weeks))
    assert proof.status == "proven", proof.reason
    assert (proof.rule_kind, proof.rule_base_h) == ("eu_dst", 2)
    # Weeks between the US and the EU switch are still UTC+2 at XM.
    by_week = dict(observed)
    assert by_week["2024-03-17/2024-03-23"] == 2
    assert by_week["2024-04-07/2024-04-13"] == 3


def test_proven_utc_has_daily_break_at_new_york_17(xm_raw):
    weeks = tz.session_anchor_offsets(xm_raw)
    proof = tz.fit_rule_to_weeks(xm_raw, [(w.week, w.best_lag) for w in weeks if w.clear],
                                 len(weeks))
    bars = apply_offsets(xm_raw, tz.offsets_for(xm_raw, proof))
    report = quality.check_bars(bars, "H1")
    assert report.time_basis == "utc"
    assert report.gap_counts.get("daily_break", 0) >= 36  # 4 per week; Good Friday week has 3
    assert report.unexplained_gaps <= 2
    prof = spread.spread_profile(bars)
    assert 10 <= prof["median"].median() <= 100  # points; 1 point = 0.01 USD


def test_specs_fixture_has_no_account_data():
    data = json.loads((FIXTURES / "xm_gold_specs.json").read_text())
    assert data["specs"]["point"] == pytest.approx(0.01)
    assert data["specs"]["trade_contract_size"] == pytest.approx(100.0)
    text = json.dumps(data).lower()
    for word in ("login", "password", "balance", "equity"):
        assert word not in text
