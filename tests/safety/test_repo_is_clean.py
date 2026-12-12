"""The repo itself holds no order capability (master plan §3).

If one of these fails: stop and report to the owner. Never edit the test to pass.
"""

from __future__ import annotations

import json
from pathlib import Path

from ai_trader.safety import scanner


def test_repo_scan_finds_no_forbidden_code(repo_root: Path) -> None:
    findings = scanner.scan_repo(repo_root)
    assert findings == [], "\n".join(map(str, findings))


def test_scan_covers_this_repo(repo_root: Path) -> None:
    files = list(scanner.iter_code_files(repo_root))
    rels = {f.relative_to(repo_root).as_posix() for f in files}
    assert "src/ai_trader/safety/scanner.py" in rels
    assert ".claude/hooks/block_order_code.py" in rels
    assert "tests/safety/test_repo_is_clean.py" in rels


def test_execution_package_does_not_exist(repo_root: Path) -> None:
    assert not (repo_root / "src" / "ai_trader" / "execution").exists()


def test_order_allowlist_is_empty() -> None:
    # Only the owner changes this, and only after approving M8 in writing.
    assert scanner.ALLOWED_ORDER_CODE_DIRS == ()


def test_scanned_suffixes_match_plan() -> None:
    assert scanner.CODE_SUFFIXES == {".py", ".ipynb", ".mq5", ".ps1", ".bat", ".sh"}


def test_hook_is_configured(repo_root: Path) -> None:
    settings = json.loads((repo_root / ".claude" / "settings.json").read_text(encoding="utf-8"))
    entries = settings["hooks"]["PreToolUse"]
    matchers = " ".join(e["matcher"] for e in entries)
    for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit", "Bash", "PowerShell"):
        assert tool in matchers
    hooks = [h for e in entries for h in e["hooks"]]
    assert any("block_order_code.py" in " ".join(h.get("args", [])) for h in hooks)
    assert all(h.get("onFailure") == "block" for h in hooks)
    assert (repo_root / ".claude" / "hooks" / "block_order_code.py").is_file()


def test_ci_runs_lint_and_offline_tests(repo_root: Path) -> None:
    ci = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "ruff check ." in ci
    assert 'pytest -m "not live"' in ci
    assert "pytest tests/safety" in ci


def test_secret_files_are_ignored(repo_root: Path) -> None:
    ignore = (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    for entry in (".env", "datasets/", "artifacts/", "reports/"):
        assert entry in ignore
