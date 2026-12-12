# Phase status

**Current milestone: M0 — Setup and safety guard** (master plan §14). Read §0, 2, 3, 4, 5, 6.

M0 status: **all exit-gate items done (cloud, local Windows PC, CI). Waits for the owner's review and merge.**

## M0 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| `doctor --offline` works | Done (cloud Linux 3.12; Windows PC 3.12.3) | `python -m ai_trader doctor --offline` → `doctor --offline: OK` |
| `ruff` and `pytest` pass locally | Done (cloud 3.11 + 3.12; Windows PC 3.12.3) | `ruff check .` → `All checks passed!`; `pytest -m "not live"` → `79 passed`; `pytest tests/safety` → `34 passed` |
| `ruff` and `pytest` pass in CI | Done | PR #1: all 4 jobs green (Ubuntu + Windows, Python 3.11 + 3.12) |
| A unit test proves the scanner catches a fake forbidden call | Done | `tests/safety/test_scanner_catches.py` |
| Hook shown blocking a fake edit in a local thread | Done (2026-12-12, Windows PC) | `docs/ENVIRONMENT_REPORT.md`, section "Hook evidence": a Write and a PowerShell call were blocked; the file was never created |
| Environment report (Python, packages, MT5 terminal version if checked) | Done | `docs/ENVIRONMENT_REPORT.md` (MT5 terminal 5.0.0.5833 from file version info; no connection) |
| No order capability | Done | `tests/safety/test_repo_is_clean.py` scans the repo; `src/ai_trader/execution/` does not exist |

## Still open in M0

1. Owner review and merge.
2. Optional, owner approves the run first: read-only `mt5-info` with redaction (not built yet; could also move to M1).

## Not started

M1–M8. The next milestone starts only after the owner accepts M0.
