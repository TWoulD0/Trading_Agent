"""Trial registry (plan §9.7, G9). Every tuned variant, kept or not, is one line.

A JSON-lines file under ``reports/`` (git-ignored, stays on the PC). Lines are only
appended, never edited. A trial is identified by its kind, name, parameters and data.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def trial_id(kind: str, name: str, params: dict[str, Any], data_id: str) -> str:
    text = json.dumps({"k": kind, "n": name, "p": params, "d": data_id}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class TrialLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.error("trial log %s line %d is broken: %s", self.path, n, exc)
                raise
        return out

    def ids(self) -> set[str]:
        return {r["trial_id"] for r in self.read()}

    def count(self) -> int:
        """Distinct trials (re-running the same trial on the same data counts once)."""
        return len(self.ids())

    def add(self, kind: str, name: str, params: dict[str, Any], data_id: str, *,
            split: str, metrics: dict[str, Any]) -> str:
        tid = trial_id(kind, name, params, data_id)
        rec = {"trial_id": tid, "time_utc": datetime.now(UTC).isoformat(), "kind": kind,
               "name": name, "params": params, "data_id": data_id, "split": split,
               "metrics": metrics}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        return tid


def daily_sharpe_variance(records: list[dict[str, Any]], periods: int = 252) -> float:
    """Variance of the trials' per-day validation Sharpe ratios (for the Deflated Sharpe
    Ratio). One value per distinct trial; the last record of a trial wins."""
    by_id: dict[str, float] = {}
    for r in records:
        sr = r.get("metrics", {}).get("sharpe")
        if sr is not None:
            by_id[r["trial_id"]] = float(sr) / periods ** 0.5
    vals = list(by_id.values())
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
