"""The scanner catches fake files with forbidden calls, and allows safe ones."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_trader.safety import scanner
from tests.conftest import (
    BUY,
    CHECK,
    CLOSE,
    MQL_SEND,
    MQL_TRADE,
    MT5,
    SELL,
    SEND,
    TA_DEAL,
)


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _rules(root: Path) -> set[str]:
    return {f.rule for f in scanner.scan_repo(root)}


@pytest.mark.parametrize(
    ("rel", "text", "rule"),
    [
        ("src/ai_trader/x.py", f"def f(mt5):\n    mt5.{SEND}({{}})\n", "mt5-order-send"),
        ("src/ai_trader/x.py", f"def f(mt5):\n    mt5.{CHECK}({{}})\n", "mt5-order-check"),
        ("src/ai_trader/x.py", f"ACTION = {TA_DEAL}\n", "trade-action"),
        ("src/ai_trader/x.py", f"def f(mt5):\n    mt5.{BUY}('GOLD', 0.01)\n", "mt5-helper"),
        ("src/ai_trader/x.py", f"def f(mt5):\n    mt5.{SELL}('GOLD', 0.01)\n", "mt5-helper"),
        ("src/ai_trader/x.py", f"def f(mt5):\n    mt5.{CLOSE}('GOLD')\n", "mt5-helper"),
        ("src/ai_trader/x.py", f"def f(m):\n    getattr(m, '{BUY}')()\n", "mt5-getattr-order-api"),
        ("scripts/run.sh", f"python -c 'import mt5; mt5.{SEND}()'\n", "mt5-order-send"),
        ("scripts/run.ps1", f"python -c \"x.{CHECK}()\"\n", "mt5-order-check"),
        ("scripts/run.bat", f"echo {TA_DEAL}\n", "trade-action"),
        ("mql/ea.mq5", f"void OnTick(){{ {MQL_SEND}(req, res); }}\n", "mql5-order"),
        ("mql/ea.mq5", f"{MQL_TRADE} trade;\n", "mql5-order"),
    ],
)
def test_catches_forbidden_call(tmp_path: Path, rel: str, text: str, rule: str) -> None:
    _write(tmp_path, rel, text)
    assert rule in _rules(tmp_path)


def test_catches_helper_import(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/ai_trader/connectors/x.py",
        f"def f():\n    from {MT5} import {BUY}\n    return {BUY}\n",
    )
    assert "mt5-helper-import" in _rules(tmp_path)


def test_catches_aliased_helper(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/ai_trader/connectors/x.py",
        f"def f():\n    import {MT5} as broker\n    broker.{SELL}('GOLD', 1)\n",
    )
    assert "mt5-helper" in _rules(tmp_path)


def test_catches_notebook(tmp_path: Path) -> None:
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["notes"]},
            {"cell_type": "code", "source": ["%matplotlib inline\n", f"mt5.{SEND}(r)\n"]},
        ]
    }
    _write(tmp_path, "notebooks/a.ipynb", json.dumps(nb))
    assert "mt5-order-send" in _rules(tmp_path)


def test_catches_mt5_import_outside_connectors(tmp_path: Path) -> None:
    _write(tmp_path, "src/ai_trader/data/x.py", f"def f():\n    import {MT5}\n")
    assert "mt5-import-outside-connectors" in _rules(tmp_path)


def test_catches_dynamic_mt5_import(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/ai_trader/agents/x.py",
        f"import importlib\nm = importlib.import_module('{MT5}')\n",
    )
    assert "mt5-import-outside-connectors" in _rules(tmp_path)


def test_catches_mt5_import_in_shell(tmp_path: Path) -> None:
    _write(tmp_path, "scripts/a.sh", f"python -c 'import {MT5}'\n")
    assert "mt5-import-outside-connectors" in _rules(tmp_path)


def test_catches_module_level_import_in_connectors(tmp_path: Path) -> None:
    _write(tmp_path, "src/ai_trader/connectors/x.py", f"import {MT5} as mt5\n")
    assert "mt5-import-module-level" in _rules(tmp_path)


def test_catches_execution_dir(tmp_path: Path) -> None:
    _write(tmp_path, "src/ai_trader/execution/__init__.py", "")
    assert "execution-dir-exists" in _rules(tmp_path)


def test_unparseable_python_fails_closed(tmp_path: Path) -> None:
    _write(tmp_path, "src/ai_trader/x.py", "def f(:\n")
    assert "python-syntax-error" in _rules(tmp_path)


def test_allows_function_level_import_in_connectors(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/ai_trader/connectors/mt5_read.py",
        f"def info():\n    import {MT5} as mt5\n    return mt5.account_info()\n",
    )
    assert scanner.scan_repo(tmp_path) == []


def test_allows_calc_functions(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/ai_trader/connectors/calc.py",
        f"def calc():\n    import {MT5} as mt5\n"
        "    p = mt5.order_calc_profit(0, 'GOLD', 0.01, 1.0, 2.0)\n"
        "    m = mt5.order_calc_margin(0, 'GOLD', 0.01, 1.0)\n"
        "    return p, m\n",
    )
    assert scanner.scan_repo(tmp_path) == []


def test_docs_are_not_scanned(tmp_path: Path) -> None:
    _write(tmp_path, "docs/notes.md", f"Never call {SEND} before M8.\n")
    assert scanner.scan_repo(tmp_path) == []


def test_skips_ignored_dirs(tmp_path: Path) -> None:
    _write(tmp_path, ".venv/lib/x.py", f"mt5.{SEND}()\n")
    _write(tmp_path, "datasets/x.py", f"mt5.{SEND}()\n")
    assert scanner.scan_repo(tmp_path) == []


def test_unrelated_buy_name_is_allowed(tmp_path: Path) -> None:
    # A Buy attribute on an object that is not MT5 is not an order helper.
    _write(tmp_path, "src/ai_trader/x.py", f"def f(action):\n    return action.{BUY}\n")
    assert scanner.scan_repo(tmp_path) == []
