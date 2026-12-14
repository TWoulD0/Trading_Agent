"""The ``search`` CLI without PyTorch: the fixed plan, status, and fail-closed starts."""

from __future__ import annotations

import json
from pathlib import Path

from ai_trader.agents import search
from ai_trader.cli.main import main

REPO = Path(__file__).resolve().parents[2]


def _cfg(tmp_path: Path) -> list[str]:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[paths]\nartifacts_dir = "{(tmp_path / "a").as_posix()}"\n'
                   f'reports_dir = "{(tmp_path / "r").as_posix()}"\n'
                   f'datasets_dir = "{(tmp_path / "d").as_posix()}"\n')
    return ["--config", str(cfg)]


def test_plan_prints_the_fixed_list(tmp_path, capsys) -> None:
    assert main([*_cfg(tmp_path), "search", "plan", "--symbol", "GOLD"]) == 0
    out = json.loads(capsys.readouterr().out)
    plan = search.search_plan("GOLD")
    assert out["setups"] == len(plan) and out["plan_hash"] == search.plan_hash(plan)
    assert out["order"] == [s.name for s in plan] and out["trials_per_setup"] == 6


def test_status_without_a_search(tmp_path, capsys) -> None:
    fx = str(REPO / "tests" / "fixtures")
    assert main([*_cfg(tmp_path), "search", "status", "--fixture", "--fixtures", fx]) == 0
    assert "no search found" in capsys.readouterr().out


def test_real_run_without_data_fails_closed(tmp_path) -> None:
    assert main([*_cfg(tmp_path), "search", "run", "--symbol", "GOLD"]) == 1
    assert not (tmp_path / "r" / "trials.jsonl").exists()
    assert not (tmp_path / "r" / "search").exists()


def test_explain_without_a_search_fails_closed(tmp_path) -> None:
    fx = str(REPO / "tests" / "fixtures")
    assert main([*_cfg(tmp_path), "search", "explain", "--fixture", "--fixtures", fx]) == 1
