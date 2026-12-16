"""``python -m ai_trader eval ...`` commands for milestone M3.

- ``benchmarks``: the benchmark report on TRAIN, VALIDATION and the walk-forward folds
  (never the sealed test). ``--fixture`` runs on the committed XM slice with a tiny
  split config (a smoke run, not research). Without it, it reads the newest proven XM
  H1 snapshot in ``datasets/`` (local PC only).
- ``slow``: the slow-timeframe (H4 / D1) rule report of D-111, same data and splits
  (``reports/slow/``, git-ignored).
- ``managed``: M5e, structure entry rules x fixed trade management (D-133..D-137):
  ``reports/m5e/<SYMBOL>/<snapshot>/`` and replay files for ``dashboard --live`` in
  ``artifacts/m5e/``. ``--plan`` prints the fixed plan only. Never the sealed test.

Reports go to ``reports/m3/`` (git-ignored). The trial log is ``reports/trials.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from ai_trader.config import AppConfig
from ai_trader.data import storage
from ai_trader.data.pipeline import XM_SOURCE
from ai_trader.environments.specs import SymbolSpec, load_symbol_spec
from ai_trader.evaluation.report import ReportConfig, build_report
from ai_trader.evaluation.trials import TrialLog

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1
PROFILE_COLUMN = "median"  # D-030 profile floor (D-051)


class EvalError(RuntimeError):
    """Raised when the eval inputs are missing or do not match."""


def load_spread_profile(m1_dir: Path, symbol: str, snapshot_id: str) -> pd.Series:
    """The M1 XM spread profile (points by UTC weekday and hour) of this exact snapshot.

    Fails closed if the profile is missing or was built from another snapshot.
    """
    meta_path = m1_dir / "spread_profile.json"
    csv_path = m1_dir / f"spread_profile_{XM_SOURCE}_{symbol}.csv"
    if not meta_path.is_file() or not csv_path.is_file():
        msg = (f"spread profile missing ({csv_path}); run "
               f"`python -m ai_trader data spread-profile --symbol {symbol}` first")
        logger.error(msg)
        raise EvalError(msg)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("xm_snapshot") != snapshot_id:
        msg = (f"spread profile is from snapshot {meta.get('xm_snapshot')}, "
               f"not {snapshot_id}; rebuild it")
        logger.error(msg)
        raise EvalError(msg)
    table = pd.read_csv(csv_path)
    prof = table.set_index(["weekday", "hour"])[PROFILE_COLUMN].astype(float)
    if prof.isna().any() or (prof <= 0).any():
        msg = f"spread profile {csv_path} has missing or non-positive cells"
        logger.error(msg)
        raise EvalError(msg)
    return prof


FIXTURE_SPECS = "xm_gold_specs.json"  # the committed bar fixture is gold


def specs_path(args: argparse.Namespace) -> Path:
    """Default specs file: the gold fixture specs for ``--fixture`` runs, else
    ``tests/fixtures/xm_<symbol>_specs.json`` (for example ``xm_eurusd_specs.json``)."""
    if args.specs is not None:
        return Path(args.specs)
    if args.fixture:
        return Path(args.fixtures) / FIXTURE_SPECS
    return Path(args.fixtures) / f"xm_{args.symbol.lower()}_specs.json"


def load_spec_for(args: argparse.Namespace) -> SymbolSpec:
    """Specs for the run. Real-data runs refuse specs of another symbol (fail closed)."""
    spec = load_symbol_spec(specs_path(args))
    if not args.fixture and spec.name != args.symbol:
        msg = f"specs are for {spec.name!r}, but --symbol is {args.symbol!r}"
        logger.error(msg)
        raise EvalError(msg)
    return spec


def m1_dir(config: AppConfig, symbol: str) -> Path:
    from ai_trader.cli.data_cmd import m1_report_dir  # noqa: PLC0415

    return m1_report_dir(config.paths.reports_dir, symbol)


FIXTURE_CONFIG = ReportConfig(train_frac=0.6, val_frac=0.2, embargo_days=1,
                              wf_train_days=12, wf_val_days=3, wf_step_days=3)


def add_eval_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    ev = sub.add_parser("eval", help="M3 evaluation tools")
    esub = ev.add_subparsers(dest="eval_command", required=True)
    b = esub.add_parser("benchmarks", help="benchmark report (never the sealed test)")
    b.add_argument("--fixture", action="store_true",
                   help="smoke run on the committed XM fixture (tiny splits)")
    b.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    b.add_argument("--symbol", default="GOLD", help="XM symbol of the snapshot (GOLD, EURUSD)")
    b.add_argument("--specs", type=Path, default=None,
                   help="symbol specs JSON (default: tests/fixtures/xm_<symbol>_specs.json)")
    sl = esub.add_parser("slow", help="slow H4/D1 rule report, D-111 (never the sealed test)")
    sl.add_argument("--fixture", action="store_true",
                    help="smoke run on the committed XM fixture (tiny splits)")
    sl.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    sl.add_argument("--symbol", default="GOLD", help="XM symbol of the snapshot")
    sl.add_argument("--specs", type=Path, default=None,
                    help="symbol specs JSON (default: tests/fixtures/xm_<symbol>_specs.json)")


    sl.add_argument("--swap-pct", action="store_true",
                    help="swap as a constant share of the price (D-151); new trials, "
                         "own folder reports/slow-pct/")

    ma = esub.add_parser("managed", help="M5e: structure rules x trade management "
                                          "(never the sealed test)")
    ma.add_argument("--fixture", action="store_true",
                    help="smoke run on the committed XM fixture (own trial log, tiny splits)")
    ma.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    ma.add_argument("--symbol", default="GOLD", help="XM symbol of the snapshot")
    ma.add_argument("--specs", type=Path, default=None,
                    help="symbol specs JSON (default: tests/fixtures/xm_<symbol>_specs.json)")
    ma.add_argument("--plan", action="store_true", help="print the fixed plan and stop")


def run_managed(config: AppConfig, args: argparse.Namespace) -> int:
    from ai_trader.benchmarks import managed as mg  # noqa: PLC0415
    from ai_trader.evaluation.managed_report import build_managed_report  # noqa: PLC0415

    if args.plan:
        print(json.dumps({"plan_version": mg.PLAN_VERSION, "plan_hash": mg.plan_hash(),
                          "setups": [s.name for s in mg.plan()],
                          "trials": len(mg.plan())}, indent=2))
        return EXIT_OK
    from ai_trader.cli.search_cmd import _fixture_bench  # noqa: PLC0415
    from ai_trader.cli.train_cmd import load_research_data  # noqa: PLC0415

    rd = load_research_data(config, args)
    stage = "m5e-fixture" if args.fixture else "m5e"
    if args.fixture:
        log = TrialLog(config.paths.reports_dir / stage / "trials.jsonl")
        rd["bench"] = _fixture_bench(config, rd)
    else:
        log = TrialLog(config.paths.reports_dir / "trials.jsonl")
    out = config.paths.reports_dir / stage / args.symbol / rd["sid"]
    replay = config.paths.artifacts_dir / stage / args.symbol / rd["sid"]
    report = build_managed_report(rd["bars"], rd["spec"], out, trial_log=log,
                                  bench=rd["bench"], report_cfg=rd["report_cfg"],
                                  profile_points=rd["profile"], source=rd["source"],
                                  replay_dir=replay)
    print(json.dumps({
        "out_dir": str(out), "replay_dir": str(replay), "status": report["status"],
        "plan_hash": report["plan_hash"],
        "validation": {n: {"sharpe": e["validation"]["sharpe"],
                           "net_profit": e["validation"]["net_profit"],
                           "trades": e["validation"]["trades"],
                           "screen": e["screen"]["passed"]}
                       for n, e in report["results"].items()},
        "finalists": report["finalists"],
        "trials": {"before": report["trials_before"], "after": report["trials_after"]},
        "sealed_test_used": report["sealed_test_used"]}, indent=2, default=str))
    return EXIT_OK


def run_benchmarks(config: AppConfig, args: argparse.Namespace) -> int:
    spec = load_spec_for(args)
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
        sid = manifest["snapshot_id"]
        profile = load_spread_profile(m1_dir(config, args.symbol), args.symbol, sid)
        log = TrialLog(config.paths.reports_dir / "trials.jsonl")
        report = build_report(bars, spec, out, trial_log=log,
                              source=f"{XM_SOURCE}/{args.symbol}/H1/{sid}",
                              profile_points=profile,
                              profile_source=f"{m1_dir(config, args.symbol).as_posix()}/"
                                             f"spread_profile_{XM_SOURCE}_"
                                             f"{args.symbol}.csv:{PROFILE_COLUMN} ({sid})")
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


def run_slow(config: AppConfig, args: argparse.Namespace) -> int:
    from ai_trader.evaluation.slow_report import build_slow_report  # noqa: PLC0415

    spec = load_spec_for(args)
    stage = "slow-pct" if args.swap_pct else "slow"
    if args.fixture:
        from ai_trader.cli.sim_cmd import load_fixture_bars  # noqa: PLC0415

        bars = load_fixture_bars(args.fixtures)
        out = config.paths.reports_dir / stage / "fixture"
        report = build_slow_report(bars, spec, out, cfg=FIXTURE_CONFIG, swap_pct=args.swap_pct,
                                   source="fixture:xm_gold_h1_2024-02-25_2024-05-04")
    else:
        folder = storage.latest_snapshot(config.paths.datasets_dir, XM_SOURCE, args.symbol,
                                         "H1", "proven_offset")
        bars, manifest = storage.read_snapshot(folder)
        bars = bars.dropna(subset=["time_utc"]).reset_index(drop=True)
        sid = manifest["snapshot_id"]
        out = config.paths.reports_dir / stage / args.symbol / sid
        profile = load_spread_profile(m1_dir(config, args.symbol), args.symbol, sid)
        log = TrialLog(config.paths.reports_dir / "trials.jsonl")
        report = build_slow_report(bars, spec, out, trial_log=log, swap_pct=args.swap_pct,
                                   source=f"{XM_SOURCE}/{args.symbol}/H1/{sid}",
                                   profile_points=profile,
                                   profile_source=f"{m1_dir(config, args.symbol).as_posix()}"
                                                  f"/spread_profile_{XM_SOURCE}_"
                                                  f"{args.symbol}.csv:{PROFILE_COLUMN} ({sid})")
    summary = {
        "out_dir": str(out), "data_id": report["data_id"], "splits": report["splits"],
        "spread_share_of_atr_validation": report["spread_share_of_atr_validation"],
        "selected": {
            f: {"variant": r["selected"],
                "val_sharpe": r["variants"][r["selected"]]["validation"]["sharpe"],
                "wf_sharpe": r["variants"][r["selected"]]["walk_forward"]["sharpe_all_folds"],
                "promise": r.get("screen", {}).get("promise")}
            for f, r in report["benchmarks"].items()},
        "any_promise": report["any_promise"], "trials_logged": report["trials_logged"],
        "sealed_test_used": report["sealed_test_used"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return EXIT_OK


def run_eval(config: AppConfig, args: argparse.Namespace) -> int:
    if args.eval_command == "benchmarks":
        return run_benchmarks(config, args)
    if args.eval_command == "slow":
        return run_slow(config, args)
    if args.eval_command == "managed":
        return run_managed(config, args)
    logger.error("unknown eval command: %s", args.eval_command)
    return EXIT_FAIL
