"""Typed app configuration.

Rules:
- Unknown keys are an error (fail closed, no silent typos).
- Only ``offline_sim`` mode exists before M7. There is no real-money mode, ever.
- No secrets live in config. MT5 uses the terminal's existing login.
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Modes are added only when their milestone is approved:
#   shadow_demo   -> M7
#   demo_execution -> M8, after the owner's written approval
# A real-money mode is never added.
ALLOWED_MODES: frozenset[str] = frozenset({"offline_sim"})

ALLOWED_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})

ENV_CONFIG_PATH = "AI_TRADER_CONFIG"
ENV_LOG_LEVEL = "AI_TRADER_LOG_LEVEL"


class ConfigError(ValueError):
    """Raised when the configuration is missing, unreadable or invalid."""


@dataclass(frozen=True)
class PathsConfig:
    datasets_dir: Path = Path("datasets")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")


@dataclass(frozen=True)
class AppConfig:
    mode: str = "offline_sim"
    log_level: str = "INFO"
    log_file: Path | None = None
    paths: PathsConfig = field(default_factory=PathsConfig)

    def __post_init__(self) -> None:
        if self.mode not in ALLOWED_MODES:
            msg = (
                f"mode {self.mode!r} is not allowed. Allowed now: {sorted(ALLOWED_MODES)}. "
                "There is no real-money mode in this project."
            )
            logger.error(msg)
            raise ConfigError(msg)
        if self.log_level not in ALLOWED_LOG_LEVELS:
            msg = f"log_level {self.log_level!r} is not one of {sorted(ALLOWED_LOG_LEVELS)}"
            logger.error(msg)
            raise ConfigError(msg)


_TOP_KEYS = {"mode", "log_level", "log_file", "paths"}
_PATH_KEYS = {"datasets_dir", "artifacts_dir", "reports_dir"}


def _fail(msg: str) -> ConfigError:
    logger.error(msg)
    return ConfigError(msg)


def _parse_paths(raw: Any) -> PathsConfig:
    if not isinstance(raw, dict):
        raise _fail("[paths] must be a table")
    unknown = set(raw) - _PATH_KEYS
    if unknown:
        raise _fail(f"unknown keys in [paths]: {sorted(unknown)}")
    values: dict[str, Path] = {}
    for key, value in raw.items():
        if not isinstance(value, str) or not value:
            raise _fail(f"paths.{key} must be a non-empty string")
        values[key] = Path(value)
    return PathsConfig(**values)


def config_from_mapping(raw: dict[str, Any]) -> AppConfig:
    """Build an AppConfig from a parsed TOML mapping. Raises ConfigError if invalid."""
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise _fail(f"unknown config keys: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    if "mode" in raw:
        if not isinstance(raw["mode"], str):
            raise _fail("mode must be a string")
        kwargs["mode"] = raw["mode"]
    if "log_level" in raw:
        if not isinstance(raw["log_level"], str):
            raise _fail("log_level must be a string")
        kwargs["log_level"] = raw["log_level"].upper()
    if "log_file" in raw:
        if not isinstance(raw["log_file"], str) or not raw["log_file"]:
            raise _fail("log_file must be a non-empty string")
        kwargs["log_file"] = Path(raw["log_file"])
    if "paths" in raw:
        kwargs["paths"] = _parse_paths(raw["paths"])
    return AppConfig(**kwargs)


def load_config(path: Path | None = None, env: dict[str, str] | None = None) -> AppConfig:
    """Load config from ``path``, else from $AI_TRADER_CONFIG, else defaults.

    $AI_TRADER_LOG_LEVEL overrides the log level when set.
    """
    environ = os.environ if env is None else env
    if path is None:
        env_path = environ.get(ENV_CONFIG_PATH, "").strip()
        path = Path(env_path) if env_path else None

    if path is None:
        raw: dict[str, Any] = {}
    else:
        if not path.is_file():
            raise _fail(f"config file not found: {path}")
        try:
            with path.open("rb") as fh:
                raw = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise _fail(f"config file {path} is not valid TOML: {exc}") from exc

    env_level = environ.get(ENV_LOG_LEVEL, "").strip()
    if env_level:
        raw = {**raw, "log_level": env_level}

    return config_from_mapping(raw)
