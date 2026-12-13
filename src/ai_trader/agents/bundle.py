"""Model bundle (plan §9.9): everything needed to use a frozen model, and nothing else.

A bundle is a folder:

- ``model.zip``: the network weights (Stable-Baselines3 format).
- ``scaler.json``: the TRAIN-only input scaler.
- ``bundle.json``: the manifest. Input list and version, action map, risk, cost,
  account and symbol settings, environment (reward and brakes) config, data id,
  git commit, seed, training and validation dates, validation scores, gate results,
  and the SHA-256 of ``model.zip`` and ``scaler.json``.

``load_bundle`` **refuses** to load on any mismatch: a changed file, another bundle
format, or a "must match" field that differs from what the caller runs with now
(``BundleSpec``). There is no override. Models are frozen: nothing here trains.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trader.environments.market_data import CostConfig
from ai_trader.environments.specs import AccountSpec, SymbolSpec
from ai_trader.environments.trading_env import ACCOUNT_INPUTS, ACTION_TO_TARGET, EnvConfig
from ai_trader.features.scaler import TrainScaler
from ai_trader.risk.sizing import RiskConfig

logger = logging.getLogger(__name__)

BUNDLE_VERSION = 1
MODEL_FILE = "model.zip"
SCALER_FILE = "scaler.json"
MANIFEST_FILE = "bundle.json"


class BundleError(RuntimeError):
    """Raised when a bundle is incomplete, changed or does not match (refuse to load)."""


def _fail(msg: str) -> BundleError:
    logger.error(msg)
    return BundleError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo: Path | None = None) -> str:
    """The current commit, with ``+dirty`` if files changed. ``unknown`` without git."""
    cwd = repo or Path.cwd()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=cwd,
                               capture_output=True, text=True, check=True,
                               timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("git commit not readable: %s", exc)
        return "unknown"
    return head + ("+dirty" if dirty else "")


def _norm(value: Any) -> Any:
    """JSON round trip, so tuples and lists compare equal."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


@dataclass(frozen=True)
class BundleSpec:
    """The fields that must match exactly between a bundle and the code that loads it."""

    input_version: str
    input_names: tuple[str, ...]
    input_list_hash: str
    account_inputs: tuple[str, ...]
    action_map: tuple[int, ...]
    env: dict[str, Any]
    risk: dict[str, Any]
    costs: dict[str, Any]
    account: dict[str, Any]
    symbol: dict[str, Any]
    data_id: str

    @classmethod
    def build(cls, *, input_version: str, input_names: tuple[str, ...], input_list_hash: str,
              env: EnvConfig, risk: RiskConfig, costs: CostConfig, account: AccountSpec,
              symbol: SymbolSpec, data_id: str) -> BundleSpec:
        return cls(input_version=input_version, input_names=tuple(input_names),
                   input_list_hash=input_list_hash, account_inputs=ACCOUNT_INPUTS,
                   action_map=ACTION_TO_TARGET, env=asdict(env), risk=asdict(risk),
                   costs=asdict(costs), account=asdict(account), symbol=asdict(symbol),
                   data_id=data_id)

    def to_dict(self) -> dict[str, Any]:
        return _norm(asdict(self))


def save_bundle(out_dir: Path, *, model_file: Path, scaler: TrainScaler, spec: BundleSpec,
                info: dict[str, Any]) -> dict[str, Any]:
    """Write a bundle. ``info``: seed, commit, spans, PPO config, scores, gate results."""
    if not model_file.is_file():
        raise _fail(f"model file {model_file} does not exist")
    if list(spec.input_names) != scaler.columns:
        raise _fail("scaler columns do not match the input list")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / MODEL_FILE
    if model_file.resolve() != target.resolve():
        target.write_bytes(model_file.read_bytes())
    scaler.save(out_dir / SCALER_FILE)
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "algorithm": "PPO",
        "must_match": spec.to_dict(),
        "info": _norm(info),
        "files": {MODEL_FILE: sha256_file(target),
                  SCALER_FILE: sha256_file(out_dir / SCALER_FILE)},
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True),
                                         encoding="utf-8")
    return manifest


@dataclass
class LoadedBundle:
    folder: Path
    manifest: dict[str, Any]
    scaler: TrainScaler

    @property
    def model_path(self) -> Path:
        return self.folder / MODEL_FILE


def load_bundle(folder: Path, expected: BundleSpec) -> LoadedBundle:
    """Check every file hash and every must-match field. Any difference: refuse."""
    mpath = folder / MANIFEST_FILE
    if not mpath.is_file():
        raise _fail(f"{mpath} is missing")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _fail(f"{mpath} is not valid JSON: {exc}") from exc
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        raise _fail(f"bundle version {manifest.get('bundle_version')} is not "
                    f"{BUNDLE_VERSION}")
    files = manifest.get("files", {})
    for name in (MODEL_FILE, SCALER_FILE):
        path = folder / name
        if not path.is_file():
            raise _fail(f"bundle file {name} is missing")
        if files.get(name) != sha256_file(path):
            raise _fail(f"bundle file {name} was changed (SHA-256 differs)")
    have = manifest.get("must_match", {})
    want = expected.to_dict()
    diffs = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
    if diffs:
        raise _fail(f"bundle does not match the current setup: {', '.join(diffs)}")
    scaler = TrainScaler.load(folder / SCALER_FILE)
    if scaler.columns != list(expected.input_names):
        raise _fail("scaler columns do not match the input list")
    return LoadedBundle(folder=folder, manifest=manifest, scaler=scaler)
