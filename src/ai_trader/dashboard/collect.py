"""Find and load the stored reports for the dashboard. Read-only.

Known files (by name, anywhere under the reports folder):

- ``benchmark_report.json`` (M3 benchmarks)
- ``ppo_report.json`` (M4 and M5 training runs on VALIDATION)
- ``selection.json`` (M5 candidate choice), ``walk_forward*.json`` (M5 walk-forward)
- ``final_report.json`` (M5 sealed test: PASS or NO EDGE FOUND)
- ``trials.jsonl`` (the trial log)

Other files are listed by name only; their content is never shown. Every value under a
secret-like key is replaced before anything is rendered. Every report is labeled
SIMULATED, unless its path is under a ``shadow`` or ``demo`` folder (M7/M8), then DEMO.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trader.evaluation.trials import TrialLog

logger = logging.getLogger(__name__)

HIDDEN = "[hidden]"
SECRET_KEY_RE = re.compile(
    r"(?i)(password|passwd|pwd|login|api[_-]?key|token|secret|credential|"
    r"account[_-]?(number|no|id|login)|^account$|server)")

SIMULATED = "SIMULATED"
DEMO = "DEMO"
DEMO_DIR_NAMES = frozenset({"shadow", "demo", "m7", "m8"})
DASHBOARD_DIR = "dashboard"

KINDS: dict[str, str] = {
    "benchmark_report.json": "benchmarks",
    "ppo_report.json": "training",
    "selection.json": "selection",
    "final_report.json": "final",
}
WALK_FORWARD_RE = re.compile(r"^walk_forward(_[\w-]+)?\.json$")
TRIAL_LOG = "trials.jsonl"


class DashboardError(RuntimeError):
    """The reports folder cannot be read."""


@dataclass
class Report:
    kind: str
    path: Path  # relative to the reports folder
    label: str  # SIMULATED or DEMO
    data: dict[str, Any]
    curves: pd.DataFrame | None = None

    @property
    def fixture(self) -> bool:
        """A smoke run on the small committed fixture, not research."""
        return any("fixture" in p.lower() for p in self.path.parts[:-1])

    @property
    def created(self) -> str:
        return str(self.data.get("created_utc") or "")


@dataclass
class Collection:
    root: Path
    reports: list[Report] = field(default_factory=list)
    trials: list[dict[str, Any]] = field(default_factory=list)
    trial_log_path: Path | None = None
    other_files: list[Path] = field(default_factory=list)
    broken: list[tuple[Path, str]] = field(default_factory=list)

    def of(self, kind: str) -> list[Report]:
        """Reports of one kind, newest first."""
        return sorted((r for r in self.reports if r.kind == kind),
                      key=lambda r: (r.created, str(r.path)), reverse=True)


def redact(value: Any) -> Any:
    """Copy of ``value`` with every value under a secret-like key replaced."""
    if isinstance(value, dict):
        return {k: (HIDDEN if SECRET_KEY_RE.search(str(k)) else redact(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def label_for(rel: Path) -> str:
    parts = {p.lower() for p in rel.parts[:-1]}
    return DEMO if parts & DEMO_DIR_NAMES else SIMULATED


def kind_for(name: str) -> str | None:
    if name in KINDS:
        return KINDS[name]
    if WALK_FORWARD_RE.match(name):
        return "walk_forward"
    return None


def _load_curves(folder: Path) -> pd.DataFrame | None:
    """The VALIDATION equity table that M3/M4/M5 write next to their report."""
    p = folder / "equity_validation.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def collect(root: Path) -> Collection:
    """Read every known report under ``root``. A broken file is listed, never hidden."""
    if not root.is_dir():
        logger.error("reports folder not found: %s", root)
        raise DashboardError(f"reports folder not found: {root}")
    col = Collection(root=root)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.parts[0] == DASHBOARD_DIR or "bundle" in rel.parts[:-1]:
            continue  # the page itself, and model bundles (not reports)
        if path.name == TRIAL_LOG and rel.parent == Path("."):
            try:
                col.trials = [redact(r) for r in TrialLog(path).read()]
                col.trial_log_path = rel
            except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                logger.error("trial log %s cannot be read: %s", path, exc)
                col.broken.append((rel, str(exc)))
            continue
        kind = kind_for(path.name)
        if kind is None:
            if path.suffix == ".md" and kind_for(path.stem + ".json"):
                continue  # the text twin of a known report
            if path.suffix.lower() in {".json", ".jsonl", ".md"}:
                col.other_files.append(rel)
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("top level is not an object")
            curves = _load_curves(path.parent) if kind in {"benchmarks",
                                                           "training"} else None
        except (json.JSONDecodeError, ValueError, OSError, UnicodeDecodeError) as exc:
            logger.error("report %s cannot be read: %s", path, exc)
            col.broken.append((rel, str(exc)))
            continue
        col.reports.append(Report(kind, rel, label_for(rel), redact(data), curves))
    logger.info("dashboard: %d reports, %d trials, %d broken files", len(col.reports),
                len(col.trials), len(col.broken))
    return col
