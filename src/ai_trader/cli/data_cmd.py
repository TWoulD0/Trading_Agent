"""``python -m ai_trader data ...`` commands for milestone M1.

- ``mt5-extract``: read-only MT5 read (local PC, owner approves first).
- ``import-dukascopy``: import BID/ASK CSV files the owner downloaded by hand.
- ``tz-proof``: prove the XM time offset against Dukascopy UTC.
- ``spread-profile``: spread by weekday and UTC hour.

Reports go to ``reports/m1/`` (git-ignored). Snapshots go to ``datasets/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trader.config import AppConfig
from ai_trader.data import instruments, pipeline, quality, spread, storage, timezone

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1
LEGACY_M1_SYMBOL = "GOLD"


def add_data_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    data = sub.add_parser("data", help="M1 data tools")
    dsub = data.add_subparsers(dest="data_command", required=True)

    ext = dsub.add_parser("mt5-extract", help="read-only MT5 read: specs, H1/H4/D1 bars, tick")
    ext.add_argument("--symbol", default=None,
                     help="XM symbol, e.g. GOLD or EURUSD (default: auto-pick gold)")

    tck = dsub.add_parser("mt5-tick", help="read-only: latest tick time vs the PC clock")
    tck.add_argument("--symbol", required=True, help="XM symbol, e.g. GOLD")

    tsp = dsub.add_parser("mt5-tick-spread",
                          help="read-only: compare tick spreads with the bar spread field")
    tsp.add_argument("--symbol", required=True, help="XM symbol, e.g. GOLD")
    tsp.add_argument("--start", required=True, help="raw (broker clock) start, e.g. 2026-12-07")
    tsp.add_argument("--end", required=True, help="raw (broker clock) end, e.g. 2026-12-12")

    imp = dsub.add_parser("import-dukascopy", help="import hand-downloaded BID and ASK CSV")
    imp.add_argument("--bid", type=Path, required=True)
    imp.add_argument("--ask", type=Path, required=True)
    imp.add_argument("--symbol", default="XAUUSD")
    imp.add_argument("--timeframe", default="H1", choices=["H1", "H4", "D1"])

    tz = dsub.add_parser("tz-proof", help="prove the XM time offset against Dukascopy")
    tz.add_argument("--symbol", required=True, help="XM symbol, e.g. GOLD#")
    tz.add_argument("--duka-symbol", default=None,
                    help="also check against Dukascopy UTC bars (e.g. XAUUSD)")
    tz.add_argument("--start", default=None,
                    help="use bars from this raw date on (e.g. 2015-07-01)")
    tz.add_argument("--rule-from", default=None,
                    help="use the clock rule already proven on this symbol of the same "
                         "server (e.g. GOLD), checked with this symbol's session anchors")
    tz.add_argument("--tick-offset", type=int, default=None,
                    help="offset from the live tick (default: from the last mt5-extract report)")

    sp = dsub.add_parser("spread-profile", help="spread by weekday and UTC hour")
    sp.add_argument("--symbol", required=True, help="XM symbol, e.g. GOLD#")
    sp.add_argument("--duka-symbol", default=None, help="also use Dukascopy (e.g. XAUUSD)")
    sp.add_argument("--point", type=float, default=None,
                    help="price point size (default: from the last mt5-extract report)")


def m1_report_dir(reports_dir: Path, symbol: str | None) -> Path:
    """M1 reports of one symbol: ``reports/m1/<symbol>/``.

    The gold track (M1-M5) wrote its files straight into ``reports/m1/`` before
    symbols got their own folders (D-101). For GOLD that old folder is still used when
    ``reports/m1/GOLD/`` does not exist, so the M3-M5 commands keep working.
    """
    base = reports_dir / "m1"
    if not symbol:
        return base
    folder = base / symbol
    if symbol == LEGACY_M1_SYMBOL and not folder.is_dir():
        return base
    return folder


def _report_dir(config: AppConfig, symbol: str | None) -> Path:
    return m1_report_dir(config.paths.reports_dir, symbol)


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def _last_extract(config: AppConfig, symbol: str) -> dict[str, Any]:
    path = _report_dir(config, symbol) / "mt5_extract.json"
    if not path.is_file():
        logger.error("no mt5-extract report at %s", path)
        raise FileNotFoundError(f"run 'data mt5-extract' first (missing {path})")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def run_mt5_extract(config: AppConfig, symbol: str | None) -> int:
    from ai_trader.connectors import mt5_readonly as mr  # noqa: PLC0415 - local PC only

    report: dict[str, Any] = {"started_utc": datetime.now(UTC).isoformat()}
    with mr.connect() as mt5:
        term = mr.terminal_summary(mt5)
        report["terminal"] = asdict(term)
        report["account"] = asdict(mr.account_summary(mt5))  # raises unless demo
        name = mr.resolve_gold_symbol(mt5, symbol)
        report["symbol"] = name
        report["specs"] = mr.symbol_specs(mt5, name)
        tick_raw = mr.latest_tick_raw(mt5, name)
        tick = timezone.offset_from_tick(tick_raw, datetime.now(UTC))
        report["tick_offset"] = asdict(tick) | {"tick_time_raw": tick_raw.isoformat()}
        report["timeframes"] = {}
        for tf in mr.TIMEFRAME_NAMES:
            bars, result = mr.copy_bars(mt5, name, tf, term.max_bars)
            q = quality.check_bars(bars, tf)
            meta = storage.SnapshotMeta(
                source=pipeline.XM_SOURCE, symbol=name, timeframe=tf, time_basis="unproven",
                terminal_version=f"{term.terminal_version} ({term.package_version} py)",
                notes="raw broker time; offset not yet proven",
                extra={"bars_result": result.to_dict()},
            )
            folder = storage.write_snapshot(bars, meta, config.paths.datasets_dir, q)
            report["timeframes"][tf] = {
                "snapshot": str(folder), "bars": result.to_dict(),
                "first_raw": q.first, "last_raw": q.last, "gap_counts": q.gap_counts,
                "hard_errors": q.hard_errors, "nonpositive_spreads": q.nonpositive_spreads,
            }
    report["bar_limit_warning"] = any(
        v["bars"]["hit_bar_limit"] for v in report["timeframes"].values())
    pipeline.write_json(_report_dir(config, name) / "mt5_extract.json", report)
    _print(report)
    return EXIT_OK


def run_mt5_tick(config: AppConfig, symbol: str) -> int:
    """Live offset check. Run while the market is open, with the PC clock synced."""
    from ai_trader.connectors import mt5_readonly as mr  # noqa: PLC0415 - local PC only

    with mr.connect() as mt5:
        mr.account_summary(mt5)  # raises unless demo
        tick_raw = mr.latest_tick_raw(mt5, symbol)
        now = datetime.now(UTC)
    tick = timezone.offset_from_tick(tick_raw, now)
    report = asdict(tick) | {"tick_time_raw": tick_raw.isoformat(), "pc_utc": now.isoformat()}
    path = _report_dir(config, symbol) / f"mt5_tick_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    pipeline.write_json(path, report)
    _print(report)
    return EXIT_OK if tick.status == "clear" else EXIT_FAIL


def run_mt5_tick_spread(config: AppConfig, symbol: str, start: str, end: str) -> int:
    from ai_trader.connectors import mt5_readonly as mr  # noqa: PLC0415 - local PC only

    t0, t1 = datetime.fromisoformat(start), datetime.fromisoformat(end)
    with mr.connect() as mt5:
        mr.account_summary(mt5)  # raises unless demo
        point = float(mr.symbol_specs(mt5, symbol)["point"])
        ticks = mr.copy_ticks(mt5, symbol, t0, t1)
        bars = mr.copy_bars_range(mt5, symbol, "H1", t0, t1)
    table = spread.tick_spread_vs_bars(ticks, bars, point)
    out = _report_dir(config, symbol)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "tick_spread_vs_bars.csv")
    summary = spread.summarize_uplift(table) | {"ticks": len(ticks), "start_raw": start,
                                                "end_raw": end}
    pipeline.write_json(out / "tick_spread_summary.json", summary)
    _print(summary)
    return EXIT_OK


def _import_dukascopy(config: AppConfig, args: argparse.Namespace) -> int:
    result = pipeline.import_dukascopy(args.bid, args.ask, args.symbol, args.timeframe,
                                       config.paths.datasets_dir)
    pipeline.write_json(_report_dir(config, None) / f"dukascopy_{args.timeframe}.json", result)
    _print(result)
    return EXIT_OK


def _tz_proof(config: AppConfig, args: argparse.Namespace) -> int:
    tick = args.tick_offset
    if tick is None:
        tick = _last_extract(config, args.symbol)["tick_offset"]["offset_h"]
    session = instruments.instrument(args.symbol).session
    if args.rule_from:
        result = pipeline.prove_with_server_rule(
            args.symbol, args.rule_from, config.paths.datasets_dir, tick, session=session,
            start=args.start)
    else:
        result = pipeline.prove_offset(args.symbol, args.duka_symbol,
                                       config.paths.datasets_dir, tick, start=args.start,
                                       session=session)
    pipeline.write_json(_report_dir(config, args.symbol) / "tz_proof.json", result)
    _print({k: v for k, v in result.items() if k not in ("weeks", "anchor_weeks")})
    return EXIT_OK if result["verdict"] == "PROVEN" else EXIT_FAIL


def _spread_profile(config: AppConfig, args: argparse.Namespace) -> int:
    point = args.point if args.point is not None else \
        float(_last_extract(config, args.symbol)["specs"]["point"])
    result = pipeline.build_spread_profiles(args.symbol, args.duka_symbol, point,
                                            config.paths.datasets_dir,
                                            _report_dir(config, args.symbol))
    pipeline.write_json(_report_dir(config, args.symbol) / "spread_profile.json", result)
    _print(result)
    return EXIT_OK


_COMMANDS = {
    "mt5-extract": lambda c, a: run_mt5_extract(c, a.symbol),
    "mt5-tick": lambda c, a: run_mt5_tick(c, a.symbol),
    "mt5-tick-spread": lambda c, a: run_mt5_tick_spread(c, a.symbol, a.start, a.end),
    "import-dukascopy": _import_dukascopy,
    "tz-proof": _tz_proof,
    "spread-profile": _spread_profile,
}


def run_data(config: AppConfig, args: argparse.Namespace) -> int:
    handler = _COMMANDS.get(args.data_command)
    if handler is None:
        logger.error("unknown data command: %s", args.data_command)
        return EXIT_FAIL
    return int(handler(config, args))
