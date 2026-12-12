from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from ai_trader.cli import doctor
from ai_trader.cli.main import main
from ai_trader.config import AppConfig
from tests.conftest import SEND


def test_doctor_offline_passes_on_this_repo(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(repo_root)
    monkeypatch.delenv("AI_TRADER_CONFIG", raising=False)
    code = main(["doctor", "--offline"])
    out = capsys.readouterr().out
    if sys.version_info[:2] not in doctor.SUPPORTED_PYTHON:
        pytest.skip("this Python is outside 3.11-3.12, so doctor fails on purpose")
    assert code == 0, out
    assert "[PASS] safety-scan" in out
    assert "doctor --offline: OK" in out


def test_doctor_json(repo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.chdir(repo_root)
    main(["doctor", "--offline", "--json"])
    report = json.loads(capsys.readouterr().out)
    names = {c["name"] for c in report}
    assert {"python-version", "safety-scan", "no-execution-package", "mt5-package"} <= names


def test_doctor_requires_offline(capsys) -> None:
    assert main(["doctor"]) == 2


def test_doctor_fails_when_repo_has_order_code(repo_root: Path, tmp_path: Path) -> None:
    fake = tmp_path / "repo"
    (fake / "src" / "ai_trader").mkdir(parents=True)
    shutil.copy(repo_root / "pyproject.toml", fake / "pyproject.toml")
    (fake / "src" / "ai_trader" / "bad.py").write_text(f"mt5.{SEND}()\n", encoding="utf-8")
    checks = doctor.run_checks(AppConfig(), doctor.find_repo_root(fake))
    status = {c.name: c.status for c in checks}
    assert status["safety-scan"] == doctor.FAIL
    assert status["safety-hook-files"] == doctor.FAIL


def test_doctor_fails_when_execution_dir_exists(repo_root: Path, tmp_path: Path) -> None:
    fake = tmp_path / "repo"
    (fake / "src" / "ai_trader" / "execution").mkdir(parents=True)
    shutil.copy(repo_root / "pyproject.toml", fake / "pyproject.toml")
    checks = doctor.run_checks(AppConfig(), doctor.find_repo_root(fake))
    status = {c.name: c.status for c in checks}
    assert status["no-execution-package"] == doctor.FAIL


def test_no_repo_root(tmp_path: Path) -> None:
    assert doctor.find_repo_root(tmp_path) is None
    checks = doctor.run_checks(AppConfig(), None)
    assert any(c.name == "repo-root" and c.status == doctor.FAIL for c in checks)


def test_bad_config_exit_code(tmp_path: Path) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text('mode = "real"\n', encoding="utf-8")
    assert main(["--config", str(cfg), "doctor", "--offline"]) == 1
