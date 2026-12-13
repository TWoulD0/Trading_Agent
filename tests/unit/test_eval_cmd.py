"""The eval CLI: snapshot folder and the D-030 spread-profile floor (D-051)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trader.cli import eval_cmd
from ai_trader.data import pipeline, storage
from ai_trader.environments.market_data import (
    CostConfig,
    MarketDataError,
    cost_spread_points,
)


def test_eval_reads_the_pipeline_source_folder() -> None:
    assert eval_cmd.XM_SOURCE == pipeline.XM_SOURCE
    assert eval_cmd.XM_SOURCE in storage.SOURCES


def _write_profile(d: Path, snapshot: str, value: float = 30.0) -> None:
    rows = [{"weekday": w, "hour": h, "median": value} for w in range(7) for h in range(24)]
    pd.DataFrame(rows).to_csv(d / "spread_profile_mt5_xm_GOLD.csv", index=False)
    (d / "spread_profile.json").write_text(json.dumps({"xm_snapshot": snapshot}))


def test_profile_loads_for_matching_snapshot(tmp_path: Path) -> None:
    _write_profile(tmp_path, "S1")
    prof = eval_cmd.load_spread_profile(tmp_path, "GOLD", "S1")
    assert prof[(0, 0)] == 30.0
    assert len(prof) == 168


def test_profile_from_other_snapshot_is_refused(tmp_path: Path) -> None:
    _write_profile(tmp_path, "S1")
    with pytest.raises(eval_cmd.EvalError, match="not S2"):
        eval_cmd.load_spread_profile(tmp_path, "GOLD", "S2")


def test_missing_profile_is_refused(tmp_path: Path) -> None:
    with pytest.raises(eval_cmd.EvalError, match="missing"):
        eval_cmd.load_spread_profile(tmp_path, "GOLD", "S1")


def test_nonpositive_profile_is_refused(tmp_path: Path) -> None:
    _write_profile(tmp_path, "S1", value=0.0)
    with pytest.raises(eval_cmd.EvalError, match="non-positive"):
        eval_cmd.load_spread_profile(tmp_path, "GOLD", "S1")


def test_profile_fills_zero_spread_bars_and_is_a_floor(tmp_path: Path) -> None:
    _write_profile(tmp_path, "S1", value=30.0)
    prof = eval_cmd.load_spread_profile(tmp_path, "GOLD", "S1")
    t = pd.to_datetime(["2024-03-04 10:00", "2024-03-04 11:00", "2024-03-04 12:00"], utc=True)
    bars = pd.DataFrame({"time_utc": t, "spread_points": [0, 10, 50]})
    with pytest.raises(MarketDataError, match="no spread source"):
        cost_spread_points(bars, 0.01, CostConfig())
    got = cost_spread_points(bars, 0.01, CostConfig(), prof)
    np.testing.assert_allclose(got, [30.0, 30.0, 56.0])
