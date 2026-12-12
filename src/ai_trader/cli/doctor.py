"""``doctor --offline``: an environment and safety report that needs no MT5 or internet.

It never imports ``MetaTrader5``. It only checks whether the package is installed.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import ai_trader
from ai_trader.config import AppConfig
from ai_trader.safety.scanner import (
    ALLOWED_ORDER_CODE_DIRS,
    EXECUTION_DIR,
    MT5_MODULE,
    execution_dir_exists,
    scan_repo,
)

logger = logging.getLogger(__name__)

SUPPORTED_PYTHON = ((3, 11), (3, 12))
REPORTED_PACKAGES = ("ruff", "pytest", MT5_MODULE)

PASS, FAIL, INFO = "PASS", "FAIL", "INFO"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def find_repo_root(start: Path) -> Path | None:
    """Walk up from ``start`` to the folder that has pyproject.toml and src/ai_trader."""
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").is_file() and (folder / "src" / "ai_trader").is_dir():
            return folder
    return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_checks(config: AppConfig, repo_root: Path | None) -> list[Check]:
    checks: list[Check] = []
    version = sys.version_info[:2]
    py_ok = version in SUPPORTED_PYTHON
    checks.append(
        Check(
            "python-version",
            PASS if py_ok else FAIL,
            f"{platform.python_version()} ({platform.architecture()[0]}); supported: 3.11, 3.12",
        )
    )
    is_64 = sys.maxsize > 2**32
    checks.append(Check("python-64bit", PASS if is_64 else FAIL, f"64-bit: {is_64}"))
    checks.append(Check("platform", INFO, f"{platform.system()} {platform.release()}"))
    checks.append(Check("ai_trader", INFO, f"version {ai_trader.__version__}"))
    checks.append(Check("config-mode", PASS, f"mode={config.mode} (no real-money mode exists)"))

    for name in REPORTED_PACKAGES:
        ver = _package_version(name)
        checks.append(Check(f"package:{name}", INFO, ver or "not installed"))
    # find_spec only looks for the package. It does not import it.
    mt5_found = importlib.util.find_spec(MT5_MODULE) is not None
    checks.append(
        Check(
            "mt5-package",
            INFO,
            f"{MT5_MODULE} {'found' if mt5_found else 'not found'} "
            "(offline: not imported, no terminal check)",
        )
    )

    if repo_root is None:
        checks.append(
            Check("repo-root", FAIL, "repo root not found (pyproject.toml + src/ai_trader)")
        )
        return checks
    checks.append(Check("repo-root", PASS, str(repo_root)))

    has_exec = execution_dir_exists(repo_root)
    checks.append(
        Check(
            "no-execution-package",
            FAIL if has_exec else PASS,
            f"{EXECUTION_DIR} {'EXISTS' if has_exec else 'does not exist'}",
        )
    )
    allowlist_empty = not ALLOWED_ORDER_CODE_DIRS
    checks.append(
        Check(
            "order-allowlist-empty",
            PASS if allowlist_empty else FAIL,
            f"allowlist: {list(ALLOWED_ORDER_CODE_DIRS)}",
        )
    )
    findings = scan_repo(repo_root)
    detail = "no forbidden order code found" if not findings else "; ".join(map(str, findings[:10]))
    checks.append(Check("safety-scan", FAIL if findings else PASS, detail))

    hook = repo_root / ".claude" / "hooks" / "block_order_code.py"
    settings = repo_root / ".claude" / "settings.json"
    hook_ok = hook.is_file() and settings.is_file()
    checks.append(
        Check("safety-hook-files", PASS if hook_ok else FAIL, f"{hook.name}, settings.json")
    )
    return checks


def format_checks(checks: list[Check]) -> str:
    lines = [f"[{c.status}] {c.name}: {c.detail}" for c in checks]
    failed = sum(c.status == FAIL for c in checks)
    lines.append(f"doctor --offline: {'OK' if failed == 0 else f'{failed} check(s) FAILED'}")
    return "\n".join(lines)


def run_doctor(config: AppConfig, start: Path, as_json: bool = False) -> int:
    checks = run_checks(config, find_repo_root(start.resolve()))
    if as_json:
        print(json.dumps([asdict(c) for c in checks], indent=2))
    else:
        print(format_checks(checks))
    failed = [c for c in checks if c.status == FAIL]
    for check in failed:
        logger.error("doctor check failed: %s: %s", check.name, check.detail)
    return 1 if failed else 0
