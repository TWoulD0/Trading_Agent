"""Claude Code PreToolUse hook: block forbidden order code (master plan §3).

Runs in local threads only (cloud threads do not run .claude/settings.json hooks).
It reads the hook JSON from stdin and blocks (exit code 2 + a "deny" decision) when:
- Write / Edit / MultiEdit / NotebookEdit would put forbidden order APIs into a code file,
- any write targets src/ai_trader/execution/ (must not exist before M8),
- a Bash / PowerShell command contains forbidden order APIs or creates the execution package.
It fails closed: bad input or a failed import of the scanner blocks the call.

It uses only the standard library and imports the scanner straight from src/.
At M8 only the owner may change this file.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

EXIT_ALLOW = 0
EXIT_BLOCK = 2

FILE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
SHELL_TOOLS = {"Bash", "PowerShell"}
EXECUTION_MARKERS = ("src/ai_trader/execution", "src\\ai_trader\\execution")


def _deny(reason: str) -> int:
    payload = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }
    print(json.dumps(payload))
    print(f"BLOCKED by block_order_code hook: {reason}", file=sys.stderr)
    return EXIT_BLOCK


def _project_dir() -> Path:
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def _load_scanner(project_dir: Path):
    src = project_dir / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from ai_trader.safety import scanner  # noqa: PLC0415  (path set up first)

    return scanner


def _new_text(tool: str, tool_input: dict) -> str:
    if tool == "Write":
        return str(tool_input.get("content", ""))
    if tool == "Edit":
        return str(tool_input.get("new_string", ""))
    if tool == "MultiEdit":
        edits = tool_input.get("edits", [])
        return "\n".join(str(e.get("new_string", "")) for e in edits if isinstance(e, dict))
    if tool == "NotebookEdit":
        return str(tool_input.get("new_source", ""))
    return ""


def _targets_execution(path_text: str) -> bool:
    normalized = path_text.replace("\\", "/")
    return any(marker.replace("\\", "/") in normalized for marker in EXECUTION_MARKERS)


def _problems(text: str, where: str, scanner) -> list[str]:
    """Scanner text rules, plus a stricter helper rule: any ``.Buy(`` style call.

    Edits and commands are partial code, so an alias of the MT5 module cannot be
    tracked. The hook blocks every such call instead (fail closed).
    """
    problems = [str(f) for f in scanner.check_text(text, where)]
    helpers = "|".join(sorted(scanner.HELPER_NAMES))
    for match in re.finditer(rf"\.\s*(?:{helpers})\s*\(", text):
        problems.append(f"{where}: [helper-call] {match.group(0)}")
    return problems


def _decide_file(tool: str, tool_input: dict, scanner) -> tuple[bool, str]:
    file_path = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
    if _targets_execution(file_path):
        return True, "src/ai_trader/execution/ must not exist before M8 approval"
    suffix = ".ipynb" if tool == "NotebookEdit" else Path(file_path).suffix.lower()
    if suffix not in scanner.CODE_SUFFIXES:
        return False, "not a code file"
    problems = _problems(_new_text(tool, tool_input), file_path, scanner)
    if problems:
        return True, "forbidden order code: " + "; ".join(problems[:5])
    return False, "clean"


def _decide_shell(tool: str, tool_input: dict, scanner) -> tuple[bool, str]:
    command = str(tool_input.get("command", ""))
    if _targets_execution(command):
        return True, "command touches src/ai_trader/execution/, which must not exist before M8"
    problems = _problems(command, f"<{tool}>", scanner)
    if problems:
        return True, "command contains forbidden order code: " + "; ".join(problems[:5])
    return False, "clean"


def decide(event: dict, scanner) -> tuple[bool, str]:
    """Return (blocked, reason)."""
    tool = event.get("tool_name", "")
    tool_input = event.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return True, "tool_input is not an object"
    if tool in FILE_TOOLS:
        return _decide_file(tool, tool_input, scanner)
    if tool in SHELL_TOOLS:
        return _decide_shell(tool, tool_input, scanner)
    return False, "tool not checked"


def main() -> int:
    try:
        event = json.loads(sys.stdin.read() or "null")
    except json.JSONDecodeError as exc:
        return _deny(f"hook could not read its input: {exc}")
    if not isinstance(event, dict):
        return _deny("hook input is not a JSON object")
    try:
        scanner = _load_scanner(_project_dir())
    except ImportError as exc:
        return _deny(f"hook could not load the safety scanner: {exc}")
    blocked, reason = decide(event, scanner)
    if blocked:
        return _deny(reason)
    return EXIT_ALLOW


if __name__ == "__main__":
    sys.exit(main())
