"""Immutable Parquet snapshots with a manifest (plan §7.5).

Layout::

    datasets/<source>/<symbol>/<timeframe>/<snapshot_id>/bars.parquet
    datasets/<source>/<symbol>/<timeframe>/<snapshot_id>/manifest.json

A snapshot is never overwritten. A new download makes a new snapshot id.
Reading checks the SHA-256 checksum in the manifest and fails on any mismatch.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trader.data.bars import validate_bars
from ai_trader.data.quality import QualityReport

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
SOURCES: frozenset[str] = frozenset({"mt5_xm", "dukascopy", "fixture"})
TIME_BASES: frozenset[str] = frozenset({"unproven", "proven_offset", "source_utc"})
_SAFE_RE = re.compile(r"^[A-Za-z0-9._#-]+$")
BARS_FILE = "bars.parquet"
MANIFEST_FILE = "manifest.json"
GAPS_FILE = "gaps.json"


class StorageError(RuntimeError):
    """Raised when a snapshot cannot be written or fails its checks on read."""


def _fail(msg: str) -> StorageError:
    logger.error(msg)
    return StorageError(msg)


@dataclass
class SnapshotMeta:
    source: str
    symbol: str
    timeframe: str
    time_basis: str
    terminal_version: str | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise _fail(f"unknown source {self.source!r}; known: {sorted(SOURCES)}")
        if self.time_basis not in TIME_BASES:
            raise _fail(f"unknown time_basis {self.time_basis!r}; known: {sorted(TIME_BASES)}")
        for name in ("symbol", "timeframe"):
            if not _SAFE_RE.match(getattr(self, name)):
                raise _fail(f"{name} {getattr(self, name)!r} has unsafe characters")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).isoformat()


def _quality_summary(quality: QualityReport | None) -> dict[str, Any] | None:
    if quality is None:
        return None
    data = quality.to_dict()
    data.pop("gaps")
    return data


def write_snapshot(
    df: pd.DataFrame,
    meta: SnapshotMeta,
    datasets_dir: Path,
    quality: QualityReport | None = None,
    now: datetime | None = None,
) -> Path:
    """Write a new snapshot and return its folder. Never overwrites."""
    validate_bars(df)
    if meta.time_basis != "unproven" and df["time_utc"].isna().any():
        raise _fail(f"time_basis {meta.time_basis!r} but some rows have no time_utc")
    created = (now or datetime.now(UTC)).astimezone(UTC)
    snapshot_id = created.strftime("%Y%m%dT%H%M%SZ")
    folder = datasets_dir / meta.source / meta.symbol / meta.timeframe / snapshot_id
    if folder.exists():
        raise _fail(f"snapshot already exists, refusing to overwrite: {folder}")
    folder.mkdir(parents=True)
    bars_path = folder / BARS_FILE
    df.reset_index(drop=True).to_parquet(bars_path, index=False)
    known_utc = df["time_utc"].dropna()
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "snapshot_id": snapshot_id,
        "source": meta.source,
        "symbol": meta.symbol,
        "timeframe": meta.timeframe,
        "time_basis": meta.time_basis,
        "row_count": len(df),
        "first_raw": _iso(df["time_raw"].iloc[0]) if len(df) else None,
        "last_raw": _iso(df["time_raw"].iloc[-1]) if len(df) else None,
        "first_utc": _iso(known_utc.iloc[0]) if len(known_utc) else None,
        "last_utc": _iso(known_utc.iloc[-1]) if len(known_utc) else None,
        "offsets_h": sorted({int(x) for x in df["utc_offset_h"].dropna()}),
        "columns": list(df.columns),
        "gaps": quality.gap_counts if quality else None,
        "quality": _quality_summary(quality),
        "sha256": sha256_file(bars_path),
        "extracted_at_utc": created.isoformat(),
        "terminal_version": meta.terminal_version,
        "pandas_version": pd.__version__,
        "notes": meta.notes,
        "extra": meta.extra,
    }
    if quality is not None:
        gaps = [g.__dict__ for g in quality.gaps]
        (folder / GAPS_FILE).write_text(json.dumps(gaps, indent=1), encoding="utf-8")
    (folder / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("wrote snapshot %s (%d rows)", folder, len(df))
    return folder


def read_manifest(folder: Path) -> dict[str, Any]:
    path = folder / MANIFEST_FILE
    if not path.is_file():
        raise _fail(f"no manifest in {folder}")
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _fail(f"bad manifest JSON in {folder}: {exc}") from exc
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise _fail(f"unsupported manifest version in {folder}")
    return manifest


def read_snapshot(folder: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a snapshot after checking its checksum and row count."""
    manifest = read_manifest(folder)
    bars_path = folder / BARS_FILE
    if not bars_path.is_file():
        raise _fail(f"no {BARS_FILE} in {folder}")
    actual = sha256_file(bars_path)
    if actual != manifest["sha256"]:
        raise _fail(f"checksum mismatch in {folder}: data changed after it was written")
    df = pd.read_parquet(bars_path)
    if len(df) != manifest["row_count"]:
        raise _fail(f"row count mismatch in {folder}")
    validate_bars(df)
    return df, manifest


def latest_snapshot(datasets_dir: Path, source: str, symbol: str, timeframe: str,
                    time_basis: str | None = None) -> Path:
    """Newest snapshot folder, optionally only one with the given ``time_basis``."""
    base = datasets_dir / source / symbol / timeframe
    folders: list[Path] = []
    if base.is_dir():
        folders = sorted(p for p in base.iterdir() if (p / MANIFEST_FILE).is_file())
    if time_basis is not None:
        folders = [p for p in folders if read_manifest(p)["time_basis"] == time_basis]
    if not folders:
        raise _fail(f"no {time_basis or ''} snapshot for {source}/{symbol}/{timeframe} "
                    f"under {datasets_dir}")
    return folders[-1]
