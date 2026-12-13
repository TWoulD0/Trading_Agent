"""The ``m5`` CLI without PyTorch: the candidate is frozen after ``select``, and
``final`` keeps the sealed test closed when the screen failed (no lock written)."""

from __future__ import annotations

import json
from pathlib import Path

from ai_trader.cli.main import main

REPO = Path(__file__).resolve().parents[2]


def _cfg(tmp_path: Path) -> list[str]:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[paths]\nartifacts_dir = "{(tmp_path / "a").as_posix()}"\n'
                   f'reports_dir = "{(tmp_path / "r").as_posix()}"\n'
                   f'datasets_dir = "{(tmp_path / "d").as_posix()}"\n')
    return ["--config", str(cfg)]


def test_final_refused_when_the_screen_failed(tmp_path) -> None:
    sel = tmp_path / "selection.json"
    sel.write_text(json.dumps({"sealed_test_allowed": False, "data_id": "x",
                               "candidate": {"preset": "m5-a-cost"}}))
    fx = str(REPO / "tests" / "fixtures")
    assert main([*_cfg(tmp_path), "m5", "final", "--fixture", "--fixtures", fx,
                 "--selection", str(sel)]) == 1
    assert not list(tmp_path.rglob("SEALED_TEST_USED.json"))


def test_select_needs_existing_reports(tmp_path) -> None:
    assert main([*_cfg(tmp_path), "m5", "select", "--reports",
                 str(tmp_path / "missing.json")]) == 1
    assert not (tmp_path / "r" / "m5" / "selection.json").exists()
