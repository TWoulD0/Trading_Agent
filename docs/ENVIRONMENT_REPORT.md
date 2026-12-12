# Environment report (M0, local Windows PC)

Date: 2026-12-12. Local Claude Code thread on the owner's PC. No MT5 connection was made.

## Machine and Python

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26300, 64-bit |
| Project Python (`.venv`) | 3.12.3, 64-bit (from the user install of Python 3.12; system Python not changed) |
| `python` on PATH (used by the hook) | 3.13.5, `C:\Program Files\Python313\python.exe` (real install, not the Store stub) |
| git | 2.54.0.windows.1 |

## Packages in `.venv` (`pip install -e ".[dev,mt5]"`)

```
ai-trader==0.0.1
colorama==0.4.6
iniconfig==2.3.1
metatrader5==5.0.6231
numpy==2.5.5
packaging==26.4
pip==26.3.1
pluggy==1.7.0
Pygments==2.21.0
pytest==9.2.0
ruff==0.17.7
```

## MetaTrader 5 terminal

- `C:\Program Files\XM Global MT5\terminal64.exe`, file version 5.0.0.5833.
- Read from the file's version info only. The terminal was not started, attached to, or connected to. Account type (demo or real) was not checked.

## Checks

| Command | Result |
|---|---|
| `ruff check .` | `All checks passed!` |
| `pytest -m "not live"` | `79 passed in 3.48s` (0 skipped, 0 failed) |
| `pytest tests/safety` | `34 passed in 0.65s` |
| `python -m ai_trader doctor --offline` | `doctor --offline: OK` (exit 0) |

`live` tests were not run (none exist yet, and they need the owner's OK for an MT5 connection).

## Hook evidence (PreToolUse, real local thread)

1. Claude tried to **Write** a scratch file `hook_probe.py` (in the session scratch folder, outside the repo) containing an MT5 import, an order-send call and a trade-action constant. Claude Code refused it:

   ```
   PreToolUse:Write hook error: forbidden order code: ...\hook_probe.py:3: [mt5-order-send] order_send; ...\hook_probe.py:3: [trade-action] TRADE_ACTION_DEAL
   ```

   Afterwards `Test-Path` on the file returned `False`: the file was never created.

2. Claude tried a harmless **PowerShell** command that only printed text with an order-check call in it. Claude Code refused it:

   ```
   PreToolUse:PowerShell hook error: command contains forbidden order code: <PowerShell>:1: [mt5-order-check] order_check
   ```

`git status` stayed clean after both tries.
