"""Entry point: ``python -m ai_trader <command>``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ai_trader.cli.dashboard_cmd import add_dashboard_parser, run_dashboard
from ai_trader.cli.data_cmd import add_data_parser, run_data
from ai_trader.cli.doctor import run_doctor
from ai_trader.cli.eval_cmd import add_eval_parser, run_eval
from ai_trader.cli.intraday_cmd import add_intraday_parser, run_intraday
from ai_trader.cli.m5_cmd import add_m5_parser, run_m5
from ai_trader.cli.patterns_cmd import add_patterns_parser, run_patterns_cmd
from ai_trader.cli.search_cmd import add_search_parser, run_search_cmd
from ai_trader.cli.sim_cmd import add_sim_parser, run_sim
from ai_trader.cli.train_cmd import add_train_parser, run_eval_agent, run_train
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
    add_data_parser(sub)
    add_sim_parser(sub)
    add_eval_parser(sub)
    add_train_parser(sub)
    add_m5_parser(sub)
    add_search_parser(sub)
    add_patterns_parser(sub)
    add_intraday_parser(sub)
    add_dashboard_parser(sub)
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
    tools = {"data": (run_data, "data_command"), "sim": (run_sim, "sim_command"),
             "eval": (run_eval, "eval_command"), "train": (run_train, "train_command"),
             "eval-agent": (run_eval_agent, "command"), "m5": (run_m5, "m5_command"),
             "search": (run_search_cmd, "search_command"),
             "patterns": (run_patterns_cmd, "patterns_command"),
             "intraday": (run_intraday, "intraday_command"),
             "dashboard": (run_dashboard, "command")}
    if args.command in tools:
        handler, sub_attr = tools[args.command]
        try:
            return handler(config, args)
        except (ValueError, RuntimeError, OSError) as exc:
            name = f"{args.command} {getattr(args, sub_attr)}"
            logger.error("%s failed: %s", name, exc)
            print(f"{name} failed: {exc}")
            return EXIT_FAIL

    logger.error("unknown command: %s", args.command)
    return EXIT_USAGE
