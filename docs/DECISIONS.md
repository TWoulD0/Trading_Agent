# Decisions, assumptions and risks

Newest first. Local threads do not load project memory, so every decision goes here.

## 2026-12-12 — M0 (local thread, Windows PC)

### Decisions
- **D-012 Local Python.** The project `.venv` uses the owner's existing Python 3.12.3 (64-bit, user install). System Python (3.13) was not changed. `MetaTrader5` 5.0.6231 installed from a cp312 wheel.
- **D-013 Owner autonomy (repeat for local threads).** The owner said (2026-12-12): threads start and work without waiting for "start". Safety go-aheads in `CLAUDE.md` still apply.
- **D-014 Environment report** lives in `docs/ENVIRONMENT_REPORT.md` (not `reports/`, which is git-ignored). It holds no account data.

### Assumptions checked
- A-001 checked: `python` on PATH is a real install (3.13.5), not the Store stub. The hook runs with it (stdlib only).
- A-002 checked: `${CLAUDE_PROJECT_DIR}` in `args` works. The hook blocked a Write and a PowerShell call in this thread (see `docs/ENVIRONMENT_REPORT.md`).

### Risks / known limits
- R-004 The hook needs `python` on PATH. If the owner removes Python 3.13 or changes PATH, every checked tool call is blocked (fail closed) until fixed.
- R-005 MT5 terminal version (5.0.0.5833) was read from the exe file only. Demo vs real account was not checked; that needs an approved read-only connection.

## 2026-12-12 — M0 (cloud thread)

### Decisions
- **D-001 Repo docs.** `CLAUDE.md` (root) and `docs/PROJECT_MASTER_PLAN.md` are copied unchanged from the owner's files (plan edition 2.0).
- **D-002 Owner autonomy.** The owner said: inside an approved thread, start working without asking again for each step. Hard go-aheads (MT5 connection, downloads over 1 GB, training over ~30 min, M7/M8, changes to `tests/safety/`, `.claude/`, `.github/`, `CLAUDE.md` after M0) still need the owner's OK.
- **D-003 Python.** `requires-python = ">=3.11,<3.13"`. `MetaTrader5` 5.0.6231 on PyPI has wheels for cp311 and cp312 (checked 2026-12-12). `doctor` fails on other versions.
- **D-004 No runtime dependencies in M0.** Config uses stdlib `tomllib` + dataclasses. Dev extra: `ruff`, `pytest`. `mt5` extra: `MetaTrader5; platform_system == 'Windows'`. PyTorch and SB3 come at M4.
- **D-005 Modes.** Only `offline_sim` is accepted in M0. `shadow_demo` is added at M7, `demo_execution` at M8. There is no real-money mode. Unknown config keys are an error.
- **D-006 Safety scanner** lives in `src/ai_trader/safety/scanner.py` (stdlib only), so tests, `doctor` and the hook share one rule set. Forbidden names are built from string parts so the scanner and tests don't trip themselves. Variable names matter too: the scanner flags any name that starts with the trade-action prefix.
- **D-007 Scanner rules.** Regex on all code files (order send/check APIs, trade-action constants, `mt5.`/`MetaTrader5.` Buy/Sell/Close calls, MQL5 order functions and trade class) plus Python AST rules (MT5 imports only in `connectors/` and only inside functions, aliased helper calls, `getattr` with helper/order names, `import_module`/`__import__` of MT5). Code that does not parse is a finding (fail closed). `order_calc_profit` / `order_calc_margin` are allowed.
- **D-008 Allowlist.** `ALLOWED_ORDER_CODE_DIRS = ()` in the scanner, and a safety test asserts it stays empty. At M8 the owner (not Claude) edits it and the hook.
- **D-009 Hook.** `.claude/settings.json` runs `python .claude/hooks/block_order_code.py` (exec form) on `Write|Edit|MultiEdit|NotebookEdit|Bash|PowerShell` with `onFailure: "block"`. It blocks with exit code 2 plus a `deny` decision. It is stricter than the scanner: any `.Buy(` / `.Sell(` / `.Close(` call in an edit or command is blocked, because aliases can't be tracked in partial code. Bad input or a missing scanner blocks the call.
- **D-010 Logging.** UTC timestamps; optional JSON-lines file; a redaction filter masks values after `password`, `login`, `account`, `api_key`, `token`, `secret`.
- **D-011 CI.** GitHub Actions on Ubuntu and Windows, Python 3.11 and 3.12: `ruff check .`, `pytest tests/safety`, `pytest -m "not live"`, `doctor --offline`. No MT5 extra in CI.

### Assumptions
- A-001 The owner's PC has `python` on PATH for the hook (exec form runs `python`). If it resolves to the Windows Store stub, the hook fails and, with `onFailure: "block"`, blocks every checked tool call. To be checked in the local thread.
- A-002 `${CLAUDE_PROJECT_DIR}` in `args` is expanded by Claude Code (exec form, per the hooks docs, 2026-12-12).

### Risks / known limits
- R-001 Static scanning can be fooled by deliberate obfuscation (for example string building at runtime). It is a guard against mistakes, not against a determined attacker. Owner review and CI are the other layers.
- R-002 The hook blocks harmless commands that only mention a forbidden name (for example a `grep` for it). Accepted: fail closed.
- R-003 Cloud threads do not run the hook. Only the scanner tests and CI protect cloud work.
