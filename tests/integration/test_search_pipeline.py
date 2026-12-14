"""``search run`` with real PPO on the XM fixture (needs PyTorch: runs on the owner's PC,
not in the cloud or CI). Markers: ``torch``, ``slow``.

One setup of the fixed plan with the tiny fixture PPO budget, then ``search status``.
The fixture is far too short for research; this only proves the command works end to
end, logs its trials in its own fixture log, and never opens the sealed test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_trader.cli.main import main

pytestmark = [pytest.mark.torch, pytest.mark.slow]
pytest.importorskip("stable_baselines3")

REPO = Path(__file__).resolve().parents[2]


def test_search_cli_one_setup_on_the_fixture(tmp_path, capsys) -> None:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[paths]\nartifacts_dir = "{(tmp_path / "a").as_posix()}"\n'
                   f'reports_dir = "{(tmp_path / "r").as_posix()}"\n'
                   f'datasets_dir = "{(tmp_path / "d").as_posix()}"\n')
    fx = str(REPO / "tests" / "fixtures")
    base = ["--config", str(cfg)]
    assert main([*base, "search", "run", "--fixture", "--fixtures", fx,
                 "--max-setups", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stop"]["reason"] in ("setup_limit", "finalist")
    assert out["sealed_test_used"] is False
    log = (tmp_path / "r" / "search-fixture" / "trials.jsonl").read_text().splitlines()
    assert len({json.loads(x)["trial_id"] for x in log}) == 6
    assert not (tmp_path / "r" / "trials.jsonl").exists()  # real log untouched
    assert main([*base, "search", "status", "--fixture", "--fixtures", fx]) == 0
    assert "Automatic edge search" in capsys.readouterr().out
    assert main([*base, "search", "explain", "--fixture", "--fixtures", fx]) == 0
    explained = list((tmp_path / "r" / "search-fixture").rglob("explain.json"))
    assert len(explained) == 1
    ex = json.loads(explained[0].read_text())
    assert ex["sealed_test_used"] is False and len(ex["seeds"]) == 5
    assert not list(tmp_path.rglob("SEALED_TEST_USED.json"))
