"""Entry point: ``python -m ai_trader <command>``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ai_trader.cli.doctor import run_doctor
from ai_trader.config import ConfigError, load_config
from ai_trader.logging_setup import setup_logging

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai_trader",
        description="AI Trader research tools. Offline and demo only. No real money.",
    )
    parser.add_argument("--config", type=Path, default=None, help="path to a TOML config file")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="check the environment and the safety guard")
    doctor.add_argument(
        "--offline",
        action="store_true",
        help="run checks that need no MT5 terminal and no internet (the only mode in M0)",
    )
    doctor.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}")
        return EXIT_FAIL
    setup_logging(config.log_level, config.log_file)

    if args.command == "doctor":
        if not args.offline:
            logger.error("doctor without --offline needs the MT5 connector, which M0 does not have")
            print("Only 'doctor --offline' exists in M0. Online checks come later.")
            return EXIT_USAGE
        return run_doctor(config, Path.cwd(), as_json=args.json)

    logger.error("unknown command: %s", args.command)
    return EXIT_USAGE
