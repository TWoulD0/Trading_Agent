"""Static scanner for forbidden order code (master plan §3).

It finds, in code files (*.py, *.ipynb, *.mq5, *.ps1, *.bat, *.sh):
- the MT5 order-sending and order-checking APIs,
- any MT5 trade-action constant,
- the MetaTrader5 package's Buy / Sell / Close helpers,
- MQL5 order functions and the MQL5 trade class,
- ``MetaTrader5`` imports outside ``src/ai_trader/connectors/`` or at module level.

The exact names are listed in master plan §3 and CLAUDE.md (docs are not scanned).
``order_calc_profit`` and ``order_calc_margin`` are allowed: they only calculate.
Docs (*.md) are not scanned.

The forbidden names are built from parts so that this file does not trip itself.
This module uses only the standard library, so the Claude Code hook can import it
straight from ``src/`` without an install.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

CODE_SUFFIXES: frozenset[str] = frozenset({".py", ".ipynb", ".mq5", ".ps1", ".bat", ".sh"})

# Directories never scanned (not code we own, or git-ignored data).
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "build",
        "dist",
        "datasets",
        "artifacts",
        "reports",
    }
)

# Repo-relative POSIX directory prefixes where order code would be allowed.
# MUST stay empty until the owner approves M8 in writing. Only the owner edits it.
ALLOWED_ORDER_CODE_DIRS: tuple[str, ...] = ()

MT5_MODULE = "Meta" + "Trader5"
CONNECTORS_DIR = "src/ai_trader/connectors/"
EXECUTION_DIR = "src/ai_trader/execution"

_ORD = "order"
_SEND = _ORD + "_send"
_CHECK = _ORD + "_check"
_TA = "TRADE" + "_ACTION_"
HELPER_NAMES: frozenset[str] = frozenset({"B" + "uy", "S" + "ell", "C" + "lose"})
_HELPERS_RE = "|".join(sorted(HELPER_NAMES))

# (rule id, regex) applied to the raw text of every code file and every hook payload.
TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mt5-order-send", re.compile(rf"\b{_SEND}\b")),
    ("mt5-order-check", re.compile(rf"\b{_CHECK}\b")),
    ("trade-action", re.compile(rf"\b{_TA}\w*")),
    (
        "mt5-helper",
        re.compile(rf"\b(?:mt5|{MT5_MODULE})\s*\.\s*(?:{_HELPERS_RE})\s*\("),
    ),
    (
        "mt5-helper-import",
        re.compile(rf"\bfrom\s+{MT5_MODULE}\s+import\b[^\n]*\b(?:{_HELPERS_RE}|\*)"),
    ),
    ("mql5-order", re.compile(r"\b(?:Order" + r"Send(?:Async)?|Order" + r"Check|C" + r"Trade)\b")),
)

# Applied only to non-Python code files (shell, PowerShell, batch, MQL5).
_MT5_IMPORT_TEXT_RE = re.compile(rf"\bimport\s+{MT5_MODULE}\b|\bfrom\s+{MT5_MODULE}\s+import\b")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.text}"


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def check_text(text: str, path: str = "<text>") -> list[Finding]:
    """Regex rules for forbidden order APIs. Works on any text, even partial code."""
    findings: list[Finding] = []
    for rule, pattern in TEXT_RULES:
        for match in pattern.finditer(text):
            findings.append(Finding(path, _line_of(text, match.start()), rule, match.group(0)))
    return findings


def _is_mt5_name(node: ast.expr, aliases: set[str]) -> bool:
    return isinstance(node, ast.Name) and node.id in aliases


class _PythonChecker(ast.NodeVisitor):
    def __init__(self, path: str, in_connectors: bool) -> None:
        self.path = path
        self.in_connectors = in_connectors
        self.findings: list[Finding] = []
        self.mt5_aliases: set[str] = {"mt5", MT5_MODULE}
        self._func_depth = 0

    def _add(self, node: ast.AST, rule: str, text: str) -> None:
        self.findings.append(Finding(self.path, getattr(node, "lineno", 0), rule, text))

    def _check_mt5_import(self, node: ast.AST) -> None:
        if not self.in_connectors:
            self._add(node, "mt5-import-outside-connectors", f"{MT5_MODULE} imported here")
        elif self._func_depth == 0:
            self._add(node, "mt5-import-module-level", f"{MT5_MODULE} imported at module level")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == MT5_MODULE:
                self._check_mt5_import(node)
                if alias.asname:
                    self.mt5_aliases.add(alias.asname)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.module.split(".")[0] == MT5_MODULE:
            self._check_mt5_import(node)
            for alias in node.names:
                if alias.name in HELPER_NAMES or alias.name == "*":
                    self._add(node, "mt5-helper-import", f"from {MT5_MODULE} import {alias.name}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in HELPER_NAMES and _is_mt5_name(node.value, self.mt5_aliases):
            self._add(node, "mt5-helper", f"{MT5_MODULE} helper .{node.attr}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else None
        if isinstance(func, ast.Attribute):
            name = func.attr
        first = node.args[0] if node.args else None
        second = node.args[1] if len(node.args) > 1 else None
        if (
            name in {"import_module", "__import__"}
            and isinstance(first, ast.Constant)
            and isinstance(first.value, str)
            and first.value.split(".")[0] == MT5_MODULE
        ):
            self._check_mt5_import(node)
        if (
            name == "getattr"
            and isinstance(second, ast.Constant)
            and isinstance(second.value, str)
            and (second.value in HELPER_NAMES or second.value in {_SEND, _CHECK})
        ):
            self._add(node, "mt5-getattr-order-api", f"getattr(..., {second.value!r})")
        self.generic_visit(node)


def check_python_source(
    source: str, path: str = "<python>", in_connectors: bool = False
) -> list[Finding]:
    """Text rules plus AST rules for Python source.

    Code that does not parse is reported as a finding (fail closed).
    """
    findings = check_text(source, path)
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        findings.append(Finding(path, exc.lineno or 0, "python-syntax-error", str(exc.msg)))
        return findings
    checker = _PythonChecker(path, in_connectors)
    checker.visit(tree)
    findings.extend(checker.findings)
    return findings


def _notebook_code(text: str, path: str) -> tuple[str | None, list[Finding]]:
    try:
        notebook = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [Finding(path, exc.lineno, "notebook-invalid-json", exc.msg)]
    cells = notebook.get("cells", []) if isinstance(notebook, dict) else []
    chunks: list[str] = []
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        code = "".join(source) if isinstance(source, list) else str(source)
        # IPython magics and shell escapes are not Python; keep the line count.
        lines = ["" if ln.lstrip().startswith(("%", "!")) else ln for ln in code.splitlines()]
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks), []


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _is_allowed_order_dir(rel: str) -> bool:
    return any(rel.startswith(prefix) for prefix in ALLOWED_ORDER_CODE_DIRS)


def scan_file(path: Path, root: Path) -> list[Finding]:
    """Scan one code file. ``root`` is the repo root, used for path rules."""
    rel = _relative(path, root)
    if path.suffix.lower() not in CODE_SUFFIXES or _is_allowed_order_dir(rel):
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [Finding(rel, 0, "unreadable-file", str(exc))]
    in_connectors = rel.startswith(CONNECTORS_DIR)
    suffix = path.suffix.lower()
    if suffix == ".py":
        return check_python_source(text, rel, in_connectors)
    if suffix == ".ipynb":
        code, errors = _notebook_code(text, rel)
        if code is None:
            return errors
        # Notebooks are never connector code.
        return check_python_source(code, rel, in_connectors=False)
    findings = check_text(text, rel)
    for match in _MT5_IMPORT_TEXT_RE.finditer(text):
        line = _line_of(text, match.start())
        findings.append(Finding(rel, line, "mt5-import-outside-connectors", match.group(0)))
    return findings


def iter_code_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts[:-1]):
            continue
        if path.is_file() and path.suffix.lower() in CODE_SUFFIXES:
            yield path


def execution_dir_exists(root: Path) -> bool:
    return (root / EXECUTION_DIR).exists()


def scan_repo(root: Path, files: Iterable[Path] | None = None) -> list[Finding]:
    """Scan the whole repo. Also reports the execution package if it exists."""
    findings: list[Finding] = []
    if execution_dir_exists(root) and not _is_allowed_order_dir(EXECUTION_DIR + "/"):
        findings.append(
            Finding(EXECUTION_DIR, 0, "execution-dir-exists", "must not exist before M8")
        )
    for path in files if files is not None else iter_code_files(root):
        findings.extend(scan_file(path, root))
    return findings
