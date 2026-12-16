"""``python -m ai_trader intraday extract|run`` (M5h, D-154..D-157). Local PC only.

- ``extract``: read-only MT5 read of M30, M15, M5 and M1 bars up to the last VALIDATION
  day of the H1 benchmark report. The sealed period is not requested from MT5.
- ``run``: the fixed rules on every chart, one process per chart. About 20-30 minutes.

Reports: ``reports/m5h/<SYMBOL>/<H1 snapshot>/``; trials: ``reports/trials.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trader.config import AppConfig
from ai_trader.data import intraday, pipeline, quality, storage, timezone
from ai_trader.data.pipeline import XM_SOURCE

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1


def add_intraday_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("intraday", help="M5h: fixed rules on M1/M5/M15/M30 charts "
                                         "(never the sealed test)")
    isub = p.add_subparsers(dest="intraday_command", required=True)
    for name, text in (("extract", "read-only MT5 read of the small bars"),
                       ("run", "run every chart and write the report")):
        s = isub.add_parser(name, help=text)
        s.add_argument("--symbol", default="GOLD", help="XM symbol")
        s.add_argument("--specs", type=Path, default=None, help="symbol specs JSON")
        s.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
        s.set_defaults(fixture=False)


def _extract(config: AppConfig, args: argparse.Namespace, rd: dict[str, Any]) -> int:
    from ai_trader.connectors import mt5_readonly as mr  # noqa: PLC0415 - local PC only

    folder = storage.latest_snapshot(config.paths.datasets_dir, XM_SOURCE, args.symbol,
                                     "H1", "proven_offset")
    h1, manifest = storage.read_snapshot(folder)
    proof = timezone.OffsetProof(**manifest["extra"]["proof"])
    last_day = rd["bench"]["splits"]["validation"]["last_day"]
    start = h1["time_raw"].iloc[0].to_pydatetime()
    # The trading day ends at about raw midnight; the exact cut is done after the proof.
    end = (pd.Timestamp(last_day) + timedelta(days=1, hours=1)).to_pydatetime()
    out: dict[str, Any] = {"last_day": last_day, "h1_snapshot": rd["sid"], "timeframes": {}}
    with mr.connect() as mt5:
        mr.account_summary(mt5)  # raises unless demo
        term = mr.terminal_summary(mt5)
        for tf in intraday.INTRADAY_TIMEFRAMES:
            raw = intraday.read_in_chunks(
                lambda a, b, tf=tf: mr.copy_bars_range(mt5, args.symbol, tf, a, b), start, end)
            bars = intraday.prove_small_bars(raw, proof, last_day)
            agreement = intraday.h1_agreement(bars, h1)
            intraday.check_agreement(agreement)
            q = quality.check_bars(bars, tf)
            snap = storage.write_snapshot(bars, storage.SnapshotMeta(
                source=XM_SOURCE, symbol=args.symbol, timeframe=tf,
                time_basis="proven_offset",
                terminal_version=f"{term.terminal_version} ({term.package_version} py)",
                notes=f"cut after {last_day}: no sealed data (D-154)",
                extra={"proof": asdict(proof), "h1_snapshot": rd["sid"],
                       "h1_agreement": agreement}), config.paths.datasets_dir, q)
            out["timeframes"][tf] = {
                "snapshot": str(snap), "rows": len(bars), "first": q.first, "last": q.last,
                "hard_errors": q.hard_errors, "gaps": q.gap_counts, **agreement}
            logger.info("%s: %d bars", tf, len(bars))
    pipeline.write_json(config.paths.reports_dir / "m5h" / args.symbol / "extract.json", out)
    print(json.dumps(out, indent=2, default=str))
    return EXIT_OK


def _chart_job(folder: str, timeframe: str, rd: dict[str, Any], buy_hold_wf: float,
               swap_ref: float) -> dict[str, Any]:
    """One chart in its own process."""
    from ai_trader.evaluation import intraday_report as ir  # noqa: PLC0415

    bars, _ = storage.read_snapshot(Path(folder))
    cp = ir.prepare_chart(bars, timeframe, rd["spec"], rd["bench"], swap_ref_price=swap_ref,
                          profile=rd["profile"])
    return ir.run_chart(cp, buy_hold_wf)


def _run(config: AppConfig, args: argparse.Namespace, rd: dict[str, Any]) -> int:
    from ai_trader.evaluation import intraday_report as ir  # noqa: PLC0415
    from ai_trader.evaluation.pattern_finder import bench_bars  # noqa: PLC0415
    from ai_trader.evaluation.trials import TrialLog  # noqa: PLC0415

    folders = {}
    for tf in intraday.INTRADAY_TIMEFRAMES:
        f = storage.latest_snapshot(config.paths.datasets_dir, XM_SOURCE, args.symbol, tf,
                                    "proven_offset")
        if storage.read_manifest(f)["extra"].get("h1_snapshot") != rd["sid"]:
            msg = f"{f} was not made for H1 snapshot {rd['sid']}; run extract again"
            logger.error(msg)
            raise storage.StorageError(msg)
        folders[tf] = str(f)
    swap_ref = float(rd["bars"]["close"].iloc[-1])  # the price when the swap was read (D-151)
    bh = bench_bars(rd["bench"], rd["bench"]["data_id"])["buy_hold_wf_sharpe"]
    job = {k: rd[k] for k in ("spec", "profile", "bench")}

    def charts(pool: ProcessPoolExecutor) -> Iterator[dict[str, Any]]:
        futures = [pool.submit(_chart_job, f, tf, job, bh, swap_ref)
                   for tf, f in folders.items()]
        for fut in futures:
            ch = fut.result()
            print(f"{ch['timeframe']} done: {len(ch['entries'])} trials", flush=True)
            yield ch

    out = config.paths.reports_dir / "m5h" / args.symbol / rd["sid"]
    with ProcessPoolExecutor(max_workers=len(folders)) as pool:
        report = ir.build_intraday_report(
            charts(pool), out, bench=rd["bench"],
            trial_log=TrialLog(config.paths.reports_dir / "trials.jsonl"),
            source=", ".join(f"{tf} {Path(f).name}" for tf, f in folders.items()))
    print(json.dumps({"out_dir": str(out), "status": report["status"],
                      "finalists": report["finalists"],
                      "trials": [report["trials_before"], report["trials_after"]],
                      "sealed_test_used": report["sealed_test_used"]}, indent=2))
    return EXIT_OK


def run_intraday(config: AppConfig, args: argparse.Namespace) -> int:
    from ai_trader.cli.train_cmd import load_research_data  # noqa: PLC0415

    rd = load_research_data(config, args)
    if args.intraday_command == "extract":
        return _extract(config, args, rd)
    if args.intraday_command == "run":
        return _run(config, args, rd)
    logger.error("unknown intraday command: %s", args.intraday_command)
    return EXIT_FAIL
