"""End-to-end M1 pipeline on synthetic data in a temp folder (no MT5)."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from ai_trader.data import pipeline, storage
from tests.data_helpers import make_pair


def _seed(tmp_path, start="2024-01-07", end="2024-06-02"):
    broker, ref = make_pair(start, end)
    storage.write_snapshot(broker, storage.SnapshotMeta("mt5_xm", "GOLD", "H1", "unproven"),
                           tmp_path, now=datetime(2026, 1, 1, tzinfo=UTC))
    storage.write_snapshot(ref, storage.SnapshotMeta("dukascopy", "XAUUSD", "H1", "source_utc"),
                           tmp_path, now=datetime(2026, 1, 1, tzinfo=UTC))
    return broker, ref


def test_prove_with_reference_and_anchors_writes_proven(tmp_path):
    _, ref = _seed(tmp_path)
    result = pipeline.prove_offset("GOLD", "XAUUSD", tmp_path, tick_offset_h=None)
    assert result["verdict"] == "PROVEN"
    assert result["method"] == "reference"
    assert result["rule"] == {"kind": "us_dst", "base_h": 2}
    folder = storage.latest_snapshot(tmp_path, "mt5_xm", "GOLD", "H1", "proven_offset")
    bars, manifest = storage.read_snapshot(folder)
    assert manifest["offsets_h"] == [2, 3]
    assert (bars["time_utc"].to_numpy() == ref["time_utc"].to_numpy()).all()


def test_prove_with_start_limits_bars(tmp_path):
    _seed(tmp_path)
    result = pipeline.prove_offset("GOLD", None, tmp_path, tick_offset_h=None,
                                   start="2024-02-04")
    assert result["verdict"] == "PROVEN"
    assert result["strength"].startswith("medium")
    bars, _ = storage.read_snapshot(
        storage.latest_snapshot(tmp_path, "mt5_xm", "GOLD", "H1", "proven_offset"))
    assert bars["time_raw"].min() >= pd.Timestamp("2024-02-04")


def test_tick_offset_disagreement_stops(tmp_path):
    _seed(tmp_path)
    result = pipeline.prove_offset("GOLD", "XAUUSD", tmp_path, tick_offset_h=5, write=False)
    assert result["verdict"].startswith("UNCLEAR")
    assert "snapshots" not in result


def test_spread_profiles(tmp_path):
    _seed(tmp_path)
    pipeline.prove_offset("GOLD", "XAUUSD", tmp_path, tick_offset_h=None)
    out = pipeline.build_spread_profiles("GOLD", "XAUUSD", 0.01, tmp_path, tmp_path / "rep")
    assert out["combined_median_of_medians"] == 30.0
    assert (tmp_path / "rep" / "spread_profile_combined.csv").is_file()
