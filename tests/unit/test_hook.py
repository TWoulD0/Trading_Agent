"""The Claude Code hook blocks fake edits with order code (script-level test).

This is not the live hook test. The exit gate also needs the hook shown blocking
a fake edit inside a real local Claude Code thread on the owner's PC.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import BUY, MT5, REPO_ROOT, SEND, TA_DEAL

HOOK = REPO_ROOT / ".claude" / "hooks" / "block_order_code.py"


def run_hook(
    event: object,
    raw: str | None = None,
    project_dir: Path = REPO_ROOT,
    no_site: bool = False,
):
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project_dir)}
    env.pop("PYTHONPATH", None)
    data = raw if raw is not None else json.dumps(event)
    # -S hides site-packages, so an installed ai_trader cannot stand in for src/.
    args = [sys.executable, *(["-S"] if no_site else []), str(HOOK)]
    return subprocess.run(
        args,
        input=data,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )


def _event(tool: str, **tool_input: object) -> dict:
    return {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input}


@pytest.mark.parametrize(
    "event",
    [
        _event("Write", file_path="src/ai_trader/x.py", content=f"mt5.{SEND}(req)\n"),
        _event("Edit", file_path="src/ai_trader/x.py", old_string="a", new_string=f"mt5.{BUY}(s)"),
        _event(
            "MultiEdit",
            file_path="src/a.py",
            edits=[{"old_string": "a", "new_string": "ok"}, {"new_string": TA_DEAL}],
        ),
        _event("NotebookEdit", notebook_path="n.ipynb", new_source=f"mt5.{SEND}(r)"),
        _event("Write", file_path="scripts/a.ps1", content=f"python -c \"m.{SEND}()\""),
        _event("Write", file_path="src/ai_trader/execution/__init__.py", content=""),
        _event("Write", file_path="C:\\repo\\src\\ai_trader\\execution\\x.py", content=""),
        _event("Bash", command=f"python -c 'import {MT5} as m; m.{SEND}({{}})'"),
        _event("PowerShell", command=f"python -c \"m.{BUY}('GOLD', 1)\""),
        _event("Bash", command="mkdir -p src/ai_trader/execution"),
    ],
)
def test_blocks_forbidden(event: dict) -> None:
    result = run_hook(event)
    assert result.returncode == 2, result.stderr
    decision = json.loads(result.stdout)["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny"
    assert "BLOCKED" in result.stderr


@pytest.mark.parametrize(
    "event",
    [
        _event("Write", file_path="src/ai_trader/x.py", content="def f():\n    return 1\n"),
        _event("Write", file_path="docs/NOTES.md", content=f"Never use {SEND} before M8."),
        _event("Edit", file_path="src/a.py", old_string="a", new_string="mt5.order_calc_margin()"),
        _event("Bash", command="pytest -m 'not live'"),
        _event("Read", file_path="src/ai_trader/x.py"),
    ],
)
def test_allows_safe(event: dict) -> None:
    result = run_hook(event)
    assert result.returncode == 0, result.stderr


def test_works_without_install() -> None:
    event = _event("Write", file_path="a.py", content=f"mt5.{SEND}()")
    result = run_hook(event, no_site=True)
    assert result.returncode == 2


def test_bad_json_fails_closed() -> None:
    result = run_hook(None, raw="{not json")
    assert result.returncode == 2


def test_non_object_input_fails_closed() -> None:
    result = run_hook(None, raw="[1, 2]")
    assert result.returncode == 2


def test_missing_scanner_fails_closed(tmp_path: Path) -> None:
    event = _event("Write", file_path="a.py", content="x = 1\n")
    result = run_hook(event, project_dir=tmp_path, no_site=True)
    assert result.returncode == 2
    assert "scanner" in result.stderr
