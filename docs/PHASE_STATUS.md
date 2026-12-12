# Phase status

**Current milestone: M0 — Setup and safety guard** (master plan §14). Read §0, 2, 3, 4, 5, 6.

M0 status: **cloud part done, local part open.** M0 is not finished until the local checks below pass.

## M0 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| `doctor --offline` works | Done (cloud, Linux, Python 3.12) | `python -m ai_trader doctor --offline` → `doctor --offline: OK` |
| `ruff` and `pytest` pass locally | Done in cloud (Python 3.11 and 3.12). **Open on the Windows PC** | `ruff check .` → `All checks passed!`; `pytest -m "not live"` → `79 passed` |
| `ruff` and `pytest` pass in CI | Open: waits for the first CI run on the M0 PR | `.github/workflows/ci.yml` (Ubuntu + Windows, Python 3.11 + 3.12) |
| A unit test proves the scanner catches a fake forbidden call | Done | `tests/safety/test_scanner_catches.py` |
| Hook shown blocking a fake edit in a local thread | **Open: needs a local thread** | Script-level test only so far: `tests/unit/test_hook.py` |
| Environment report (Python, packages, MT5 terminal version if checked) | **Open: needs a local thread** | Cloud report only (no MT5) |
| No order capability | Done | `tests/safety/test_repo_is_clean.py` scans the repo; `src/ai_trader/execution/` does not exist |

## Open M0 work (local thread on the Windows PC)

1. Create `.venv` with Python 3.11 or 3.12 (64-bit), `pip install -e ".[dev,mt5]"`.
2. Run `ruff check .`, `pytest -m "not live"`, `python -m ai_trader doctor --offline`. Paste results here.
3. Show the hook blocking a fake edit in a real local Claude Code thread (for example, ask Claude to write a fake forbidden call into a scratch `.py` file and show the block message). Delete nothing; the scratch file is never created.
4. Optional, owner approves the run first: read-only `mt5-info` with redaction (not built yet).

## Not started

M1–M8. The next milestone starts only after the owner accepts M0.
