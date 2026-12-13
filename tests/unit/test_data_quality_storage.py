"""Bars, quality checks and snapshot storage (plan §7.4, §7.5)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pandas as pd
import pytest

from ai_trader.data import quality, storage
from ai_trader.data.bars import BarDataError, apply_offsets, validate_bars
from tests.data_helpers import bars_from_close, make_pair, market_hours_utc, random_walk


def _utc_bars(start: str = "2024-01-07", end: str = "2024-01-20"):
    utc = market_hours_utc(start, end)
    bars = bars_from_close(random_walk(len(utc)), pd.Series(utc.tz_localize(None)))
    return apply_offsets(bars, pd.Series([0] * len(bars)))


def test_validate_rejects_aware_raw_time():
    bars = _utc_bars()
    bars["time_raw"] = bars["time_raw"].dt.tz_localize("UTC")
    with pytest.raises(BarDataError):
        validate_bars(bars)


def test_validate_rejects_missing_column():
    with pytest.raises(BarDataError):
        validate_bars(_utc_bars().drop(columns=["close"]))


def test_apply_offsets_subtracts_offset():
    broker, ref = make_pair("2024-01-07", "2024-01-14")
    out = apply_offsets(broker, pd.Series([2] * len(broker)))
    expected = broker["time_raw"] - pd.Timedelta(hours=2)
    assert (out["time_utc"].dt.tz_localize(None) == expected).all()
    assert (out["time_utc"] == ref["time_utc"]).all()


def test_clean_market_hours_have_only_weekend_and_daily_break_gaps():
    report = quality.check_bars(_utc_bars(), "H1")
    assert report.time_basis == "utc"
    assert report.hard_errors == 0
    assert set(report.gap_counts) <= {"weekend", "daily_break"}
    assert report.gap_counts["weekend"] == 1
    assert report.gap_counts["daily_break"] >= 4
    assert report.unexplained_gaps == 0


def test_missing_bar_is_found_and_not_filled():
    bars = _utc_bars()
    cut = bars.drop(index=[30]).reset_index(drop=True)  # a Monday mid-session bar
    report = quality.check_bars(cut, "H1")
    assert report.unexplained_gaps == 1
    assert len(cut) == len(bars) - 1  # nothing was invented
    masked = quality.add_gap_mask(cut, "H1")
    assert bool(masked.loc[30, "gap_before"]) is True
    assert int(masked["gap_before"].sum()) == sum(report.gap_counts.values())


def test_hard_errors_are_counted():
    bars = _utc_bars()
    bars.loc[5, "high"] = bars.loc[5, "low"] - 1  # impossible
    bars.loc[6, "close"] = -1.0  # impossible
    bars.loc[7, "spread_points"] = 0
    dup = pd.concat([bars, bars.iloc[[10]]]).sort_values("time_raw").reset_index(drop=True)
    report = quality.check_bars(dup, "H1")
    assert report.impossible_prices == 2
    assert report.duplicates == 1
    assert report.nonpositive_spreads == 1


def test_stale_run_is_found():
    bars = _utc_bars()
    for i in range(40, 47):
        for col in ("open", "high", "low", "close"):
            bars.loc[i, col] = 2000.0
    assert quality.check_bars(bars, "H1").stale_runs == 1


def test_raw_basis_does_not_claim_daily_break():
    broker, _ = make_pair("2024-01-07", "2024-01-20")
    report = quality.check_bars(broker, "H1")
    assert report.time_basis == "raw"
    assert "daily_break" not in report.gap_counts
    assert report.gap_counts.get("short_gap", 0) >= 4


def test_snapshot_roundtrip_and_manifest(tmp_path):
    bars = _utc_bars()
    rep = quality.check_bars(bars, "H1")
    meta = storage.SnapshotMeta("fixture", "XAUUSD", "H1", "source_utc")
    folder = storage.write_snapshot(bars, meta, tmp_path, rep,
                                    now=datetime(2026, 1, 1, tzinfo=UTC))
    df, manifest = storage.read_snapshot(folder)
    assert len(df) == len(bars) == manifest["row_count"]
    assert manifest["first_utc"].startswith("2024-01-07")
    assert manifest["gaps"] == rep.gap_counts
    assert (folder / storage.GAPS_FILE).is_file()
    pd.testing.assert_frame_equal(df, bars.reset_index(drop=True))


def test_snapshot_never_overwrites(tmp_path):
    bars = _utc_bars()
    meta = storage.SnapshotMeta("fixture", "XAUUSD", "H1", "source_utc")
    now = datetime(2026, 1, 1, tzinfo=UTC)
    storage.write_snapshot(bars, meta, tmp_path, now=now)
    with pytest.raises(storage.StorageError):
        storage.write_snapshot(bars, meta, tmp_path, now=now)


def test_changed_data_fails_checksum(tmp_path):
    bars = _utc_bars()
    folder = storage.write_snapshot(bars, storage.SnapshotMeta("fixture", "X", "H1",
                                                               "source_utc"), tmp_path)
    bars.iloc[:5].to_parquet(folder / storage.BARS_FILE, index=False)
    with pytest.raises(storage.StorageError, match="checksum"):
        storage.read_snapshot(folder)


def test_proven_basis_needs_utc_times(tmp_path):
    broker, _ = make_pair("2024-01-07", "2024-01-14")
    with pytest.raises(storage.StorageError):
        storage.write_snapshot(broker, storage.SnapshotMeta("mt5_xm", "GOLD", "H1",
                                                            "proven_offset"), tmp_path)


def test_unknown_source_and_unsafe_symbol_rejected():
    with pytest.raises(storage.StorageError):
        storage.SnapshotMeta("somewhere", "GOLD", "H1", "unproven")
    with pytest.raises(storage.StorageError):
        storage.SnapshotMeta("mt5_xm", "../GOLD", "H1", "unproven")


def test_latest_snapshot_filters_by_basis(tmp_path):
    broker, _ = make_pair("2024-01-07", "2024-01-14")
    raw = storage.write_snapshot(broker, storage.SnapshotMeta("mt5_xm", "GOLD", "H1", "unproven"),
                                 tmp_path, now=datetime(2026, 1, 1, tzinfo=UTC))
    proven = apply_offsets(broker, pd.Series([2] * len(broker)))
    storage.write_snapshot(proven, storage.SnapshotMeta("mt5_xm", "GOLD", "H1", "proven_offset"),
                           tmp_path, now=datetime(2026, 1, 2, tzinfo=UTC))
    assert storage.latest_snapshot(tmp_path, "mt5_xm", "GOLD", "H1", "unproven") == raw
    manifest = json.loads((storage.latest_snapshot(tmp_path, "mt5_xm", "GOLD", "H1")
                           / storage.MANIFEST_FILE).read_text())
    assert manifest["time_basis"] == "proven_offset"
    assert manifest["offsets_h"] == [2]
