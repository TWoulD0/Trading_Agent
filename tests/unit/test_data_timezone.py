"""Time-offset proof (plan §7.3). Synthetic data only: broker clock = New York + 7 h."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.data import timezone as tz
from tests.data_helpers import make_pair


@pytest.fixture(scope="module")
def pair():
    # Jan to Jun 2024 crosses the US DST start (10 March 2024).
    return make_pair("2024-01-07", "2024-06-02")


def test_tick_offset_clear():
    now = datetime(2024, 1, 10, 12, 0, 5, tzinfo=UTC)
    res = tz.offset_from_tick(datetime(2024, 1, 10, 14, 0, 0), now)
    assert res.status == "clear"
    assert res.offset_h == 2


def test_tick_offset_unclear_when_stale():
    now = datetime(2024, 1, 13, 12, 0, tzinfo=UTC)  # Saturday, last tick was Friday
    res = tz.offset_from_tick(datetime(2024, 1, 12, 23, 37, 0), now)
    assert res.status == "unclear"
    assert res.offset_h is None


def test_tick_offset_needs_naive_and_aware():
    with pytest.raises(tz.TimeOffsetError):
        tz.offset_from_tick(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC))
    with pytest.raises(tz.TimeOffsetError):
        tz.offset_from_tick(datetime(2024, 1, 1), datetime(2024, 1, 1))


def test_weekly_lags_find_dst_step(pair):
    broker, ref = pair
    lags = tz.weekly_lags(broker, ref)
    clear = {w.week: w.best_lag for w in lags if w.clear}
    assert len(clear) >= 18
    assert set(clear.values()) == {2, 3}
    jan = [lag for week, lag in clear.items() if week.startswith("2024-01")]
    may = [lag for week, lag in clear.items() if week.startswith("2024-05")]
    assert set(jan) == {2}
    assert set(may) == {3}


def test_reference_proof_finds_us_dst_rule(pair):
    broker, ref = pair
    proof = tz.fit_offset_rule(broker, tz.weekly_lags(broker, ref))
    assert proof.status == "proven", proof.reason
    assert (proof.rule_kind, proof.rule_base_h) == ("us_dst", 2)
    offs = tz.offsets_for(broker, proof)
    utc = broker["time_raw"] - pd.to_timedelta(offs.astype(int), unit="h")
    assert (utc.to_numpy() == ref["time_utc"].dt.tz_localize(None).to_numpy()).all()


def test_session_anchor_proof_agrees_without_reference(pair):
    broker, _ = pair
    weeks = tz.session_anchor_offsets(broker)
    observed = [(w.week, w.best_lag) for w in weeks if w.clear]
    proof = tz.fit_rule_to_weeks(broker, observed, len(weeks))
    assert proof.status == "proven", proof.reason
    assert (proof.rule_kind, proof.rule_base_h) == ("us_dst", 2)


def test_unrelated_reference_is_unclear(pair):
    broker, ref = pair
    noise = ref.copy()
    rng = np.random.default_rng(7)
    noise["close"] = 2000 * np.exp(np.cumsum(rng.normal(0, 0.002, len(noise))))
    proof = tz.fit_offset_rule(broker, tz.weekly_lags(broker, noise))
    assert proof.status == "unclear"
    with pytest.raises(tz.TimeOffsetError):
        tz.offsets_for(broker, proof)


def test_no_dst_change_is_ambiguous():
    broker, ref = make_pair("2024-01-07", "2024-03-03")  # winter only
    proof = tz.fit_offset_rule(broker, tz.weekly_lags(broker, ref))
    assert proof.status == "unclear"
    assert "more than one rule" in proof.reason


def test_rule_offsets_known_dates():
    raw = pd.Series(pd.to_datetime(["2024-01-15 12:00", "2024-07-15 12:00"]))
    assert list(tz.rule_offsets("us_dst", 2, raw)) == [2, 3]
    assert list(tz.rule_offsets("eu_dst", 0, raw)) == [0, 1]
    assert list(tz.rule_offsets("fixed", 3, raw)) == [3, 3]
    with pytest.raises(tz.TimeOffsetError):
        tz.rule_offsets("moon", 0, raw)
