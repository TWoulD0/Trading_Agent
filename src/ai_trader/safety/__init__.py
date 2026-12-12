"""Safety guard: static scan for forbidden order code (plan §3)."""

from ai_trader.safety.scanner import (
    ALLOWED_ORDER_CODE_DIRS,
    CODE_SUFFIXES,
    Finding,
    check_python_source,
    check_text,
    execution_dir_exists,
    scan_file,
    scan_repo,
)

__all__ = [
    "ALLOWED_ORDER_CODE_DIRS",
    "CODE_SUFFIXES",
    "Finding",
    "check_python_source",
    "check_text",
    "execution_dir_exists",
    "scan_file",
    "scan_repo",
]
