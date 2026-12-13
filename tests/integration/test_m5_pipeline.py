"""M5 CLI chain with real PPO on the XM fixture (needs PyTorch: runs on the owner's PC,
not in the cloud or CI). Markers: ``torch``, ``slow``.

train ppo --preset (5 seeds, tiny fixture budget) -> m5 select -> m5 walk-forward ->
m5 final. The fixture is far too short for research; this only proves the commands
work together and keep the locks. All files go to a temporary folder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_trader.cli.main import main

pytestmark = [pytest.mark.torch, pytest.mark.slow]
pytest.importorskip("stable_baselines3")

REPO = Path(__file__).resolve().parents[2]


def test_m5_cli_chain_on_the_fixture(tmp_path) -> None:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[paths]\nartifacts_dir = "{(tmp_path / "a").as_posix()}"\n'
                   f'reports_dir = "{(tmp_path / "r").as_posix()}"\n'
                   f'datasets_dir = "{(tmp_path / "d").as_posix()}"\n')
    fx = str(REPO / "tests" / "fixtures")
    base = ["--config", str(cfg)]
    assert main([*base, "train", "ppo", "--preset", "m5-b-every4", "--fixture",
                 "--fixtures", fx, "--no-importance"]) == 0
    reports = list((tmp_path / "r" / "m5").rglob("ppo_report.json"))
    assert len(reports) == 1
    rep = json.loads(reports[0].read_text())
    assert rep["name"] == "m5-b-every4" and rep["ensemble"]["members"] == [0, 1, 2, 3, 4]
    assert main([*base, "m5", "select", "--fixture", "--fixtures", fx,
                 "--reports", str(reports[0])]) == 0
    sel_path = tmp_path / "r" / "m5-fixture" / "selection.json"
    sel = json.loads(sel_path.read_text())
    assert sel["candidate"]["preset"] == "m5-b-every4"
    # the choice is frozen: a second select is refused
    assert main([*base, "m5", "select", "--fixture", "--fixtures", fx,
                 "--reports", str(reports[0])]) == 1
    assert main([*base, "m5", "walk-forward", "--fixture", "--fixtures", fx,
                 "--selection", str(sel_path)]) == 0
    wf = next((tmp_path / "r" / "m5-fixture").glob("walk_forward_*.json"))
    # fixture runs never write the real trial log
    assert not (tmp_path / "r" / "trials.jsonl").exists()
    assert (tmp_path / "r" / "m5-fixture" / "trials.jsonl").is_file()
    final = [*base, "m5", "final", "--fixture", "--fixtures", fx, "--selection",
             str(sel_path), "--walk-forward", str(wf)]
    lock = tmp_path / "r" / "m5-fixture" / "SEALED_TEST_USED.json"
    if sel["sealed_test_allowed"]:
        assert main(final) == 0 and lock.is_file()
        assert main(final) == 1  # once only
    else:
        assert main(final) == 1 and not lock.exists()  # screen failed: stays closed
    assert not (tmp_path / "r" / "m5" / "SEALED_TEST_USED.json").exists()
