"""``python -m ai_trader eval ...`` commands for milestone M3.

- ``benchmarks``: the benchmark report on TRAIN, VALIDATION and the walk-forward folds
  (never the sealed test). ``--fixture`` runs on the committed XM slice with a tiny
  split config (a smoke run, not research). Without it, it reads the newest proven XM
  H1 snapshot in ``datasets/`` (local PC only).

Reports go to ``reports/m3/`` (git-ignored). The trial log is ``reports/trials.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ai_trader.config import AppConfig
from ai_trader.data import storage
from ai_trader.environments.specs import load_symbol_spec
from ai_trader.evaluation.report import ReportConfig, build_report
from ai_trader.evaluation.trials import TrialLog

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1
XM_SOURCE = "xm"
FIXTURE_CONFIG = ReportConfig(train_frac=0.6, val_frac=0.2, embargo_days=1,
                              wf_train_days=12, wf_val_days=3, wf_step_days=3)


def add_eval_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    ev = sub.add_parser("eval", help="M3 evaluation tools")
    esub = ev.add_subparsers(dest="eval_command", required=True)
    b = esub.add_parser("benchmarks", help="benchmark report (never the sealed test)")
    b.add_argument("--fixture", action="store_true",
                   help="smoke run on the committed XM fixture (tiny splits)")
    b.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    b.add_argument("--symbol", default="GOLD", help="XM symbol of the snapshot")
    b.add_argument("--specs", type=Path, default=None,
                   help="symbol specs JSON (default: tests/fixtures/xm_gold_specs.json)")


def run_benchmarks(config: AppConfig, args: argparse.Namespace) -> int:
    specs = args.specs or args.fixtures / "xm_gold_specs.json"
    spec = load_symbol_spec(specs)
    if args.fixture:
        from ai_trader.cli.sim_cmd import load_fixture_bars  # noqa: PLC0415

        bars = load_fixture_bars(args.fixtures)
        out = config.paths.reports_dir / "m3" / "fixture"
        report = build_report(bars, spec, out, cfg=FIXTURE_CONFIG,
                              source="fixture:xm_gold_h1_2024-02-25_2024-05-04")
    else:
        folder = storage.latest_snapshot(config.paths.datasets_dir, XM_SOURCE, args.symbol,
                                         "H1", "proven_offset")
        bars, manifest = storage.read_snapshot(folder)
        bars = bars.dropna(subset=["time_utc"]).reset_index(drop=True)
        out = config.paths.reports_dir / "m3" / manifest["snapshot_id"]
        log = TrialLog(config.paths.reports_dir / "trials.jsonl")
        report = build_report(bars, spec, out, trial_log=log,
                              source=f"{XM_SOURCE}/{args.symbol}/H1/{manifest['snapshot_id']}")
    summary = {
        "out_dir": str(out), "data_id": report["data_id"], "bars": report["bars"],
        "splits": report["splits"], "folds": len(report["folds"]),
        "best_active_benchmark_validation": report["best_active_benchmark_validation"],
        "selected_validation": {
            f: {"variant": r["selected"],
                "sharpe": r["variants"][r["selected"]]["validation"]["sharpe"],
                "net_profit": r["variants"][r["selected"]]["validation"]["net_profit"]}
            for f, r in report["benchmarks"].items()},
        "sealed_test_used": report["sealed_test_used"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return EXIT_OK


def run_eval(config: AppConfig, args: argparse.Namespace) -> int:
    if args.eval_command == "benchmarks":
        return run_benchmarks(config, args)
    logger.error("unknown eval command: %s", args.eval_command)
    return EXIT_FAIL
