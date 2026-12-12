from __future__ import annotations

from pathlib import Path

import pytest

from ai_trader.config import ALLOWED_MODES, AppConfig, ConfigError, load_config


def test_defaults() -> None:
    cfg = load_config(env={})
    assert cfg.mode == "offline_sim"
    assert cfg.log_level == "INFO"
    assert cfg.paths.datasets_dir == Path("datasets")


def test_only_offline_mode_exists_in_m0() -> None:
    assert ALLOWED_MODES == {"offline_sim"}


@pytest.mark.parametrize("mode", ["live", "real", "demo_execution", "shadow_demo", ""])
def test_other_modes_are_rejected(mode: str) -> None:
    with pytest.raises(ConfigError):
        AppConfig(mode=mode)


def test_load_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        'mode = "offline_sim"\nlog_level = "debug"\n[paths]\ndatasets_dir = "D:/data"\n',
        encoding="utf-8",
    )
    cfg = load_config(path, env={})
    assert cfg.log_level == "DEBUG"
    assert cfg.paths.datasets_dir == Path("D:/data")


def test_env_config_path_and_level(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('log_level = "INFO"\n', encoding="utf-8")
    cfg = load_config(env={"AI_TRADER_CONFIG": str(path), "AI_TRADER_LOG_LEVEL": "warning"})
    assert cfg.log_level == "WARNING"


@pytest.mark.parametrize(
    "text",
    [
        'unknown_key = 1\n',
        '[paths]\nother = "x"\n',
        'mode = "real_money"\n',
        'log_level = "LOUD"\n',
        'mode = 3\n',
        'this is not toml',
    ],
)
def test_bad_config_fails_closed(tmp_path: Path, text: str) -> None:
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path, env={})


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.toml", env={})
