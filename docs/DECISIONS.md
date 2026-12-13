# Decisions, assumptions and risks

Newest first. Local threads do not load project memory, so every decision goes here.

## 2026-12-13 — M1 (local thread, Windows PC)

### Decisions
- **D-015 Owner approvals (2026-12-13).** The owner said "MT5 yes" to a read-only connection. On Dukascopy the owner was unsure; we start with MT5 only.
- **D-016 Data dependencies.** Runtime deps: `numpy`, `pandas>=2.2`, `pyarrow>=15` (installed: pandas 3.1.2, pyarrow 26.0.1, numpy 2.5.5). Small installs, no approval needed.
- **D-017 Bar table.** `time_raw` (naive, as the source wrote it), `utc_offset_h` (nullable), `time_utc` (aware UTC, null until proven), bid OHLC, `spread_points`, `tick_volume`, optional ask OHLC. MT5 times are never treated as UTC until proven.
- **D-018 Snapshots.** `datasets/<source>/<symbol>/<tf>/<UTC id>/bars.parquet + manifest.json + gaps.json`. Never overwritten. Read checks SHA-256 and row count. `time_basis` is `unproven`, `proven_offset` or `source_utc`.
- **D-019 Time proof method.** Rule fit over weekly evidence: one rule out of {fixed, base+US DST, base+EU DST}, base −5..+5, must match every clear week; zero or several matches = unclear (stop). Evidence: (a) Dukascopy UTC H1 return lag per week (strong, built, not run), (b) gold session anchors: Sunday open 18:00 and daily pause 17:00 New York (medium), (c) live tick vs PC clock.
- **D-020 Dukascopy.** Their Terms of Use (§3, read 2026-12-12) forbid automated downloading without written consent, and limit downloads to personal, non-commercial use. So: no downloader script. Only an importer for files the owner downloads by hand. No Dukascopy data in fixtures (synthetic look-alike files only).
- **D-021 XM time offset.** Proven for raw dates from 2015-06-28: UTC+2 in winter, UTC+3 during EU summer time. Strength medium (session anchors only). Bars before 2015-06-28 are not proven and are left out of the proven snapshots.
- **D-022 Bar request cap.** Ask MT5 for at most 1,000,000 bars; the terminal rejects 10,000,000 (its "Unlimited" setting) with "Invalid params". `hit_bar_limit` = returned ≥ requested.
- **D-023 Forming bar.** Always drop the last bar from `copy_rates_from_pos` (it may still be forming). On weekends this drops one complete bar; accepted (fail closed).
- **D-024 Symbol.** XM demo uses `GOLD` (not `GOLD#`). Auto pick order: GOLD, GOLD#, XAUUSD, XAUUSD#; else ask for `--symbol`. Symbols are never added to Market Watch by code.
- **D-025 Spread cost.** The MT5 bar `spread` field is the lowest spread of the bar (115/115 hours vs ticks). M2 must use at least bar spread × 1.12 (measured mean tick / bar), plus stress.
- **D-026 Fixtures.** Committed: one real XM GOLD H1 slice (2024-02-25..2024-05-04, 1,127 bars, covers US and EU DST start) and the symbol specs (no account data).

### Assumptions
- A-003 Gold's daily pause is 17:00–18:00 New York and the week opens Sunday 18:00 New York (CME/OTC convention). The session-anchor proof depends on it.
- A-004 The PC clock is synced (needed only for the live tick check).

### Risks / known limits
- R-006 Time proof is medium strength until a reference feed (Dukascopy) or a live tick check confirms it.
- R-007 XM "H1" before 2013 is daily-only; before mid-2015 the offset is unproven. Usable history is about 11.5 years.
- R-008 The spread uplift (1.12×) was measured on one week in December 2026; it may differ in fast markets.
- R-009 XM history can change (broker re-writes). Snapshots are immutable, so a re-download is a new snapshot to compare.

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
