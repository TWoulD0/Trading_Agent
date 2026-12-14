"""``python -m ai_trader dashboard``: the read-only results page (M6).

- Default: reads only files under the reports folder and writes one static HTML file.
  It needs no MT5, no internet and no server: open the file in a browser.
- ``--live``: starts the local live training viewer on ``http://127.0.0.1:8765``. It
  reads the live files that PPO training writes under the artifacts folder. Loopback
  only, read-only, SIMULATED results only. Ctrl+C stops it (training is not affected).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ai_trader.config import AppConfig
from ai_trader.dashboard.build import build_dashboard
from ai_trader.dashboard.collect import DashboardError
from ai_trader.dashboard.live_server import DEFAULT_PORT, LOOPBACK_HOSTS, LiveServerError, serve

logger = logging.getLogger(__name__)


def add_dashboard_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("dashboard", help="write a read-only HTML page of the stored reports")
    p.add_argument("--reports", type=Path, default=None,
                   help="reports folder (default: the configured reports folder)")
    p.add_argument("--out", type=Path, default=None,
                   help="output HTML file (default: <reports>/dashboard/index.html)")
    p.add_argument("--live", action="store_true",
                   help="start the local live training viewer (read-only, this PC only)")
    p.add_argument("--runs", type=Path, default=None,
                   help="live mode: folder with training runs (default: the artifacts folder)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="live mode: port")
    p.add_argument("--host", default="127.0.0.1", choices=LOOPBACK_HOSTS,
                   help="live mode: loopback address only")


def run_dashboard(config: AppConfig, args: argparse.Namespace) -> int:
    if args.live:
        runs = args.runs or config.paths.artifacts_dir
        try:
            serve(runs, args.host, args.port,
                  reports=args.reports or config.paths.reports_dir)
        except (LiveServerError, OSError) as exc:
            logger.error("live viewer failed: %s", exc)
            print(f"live viewer failed: {exc}")
            return 1
        return 0
    root = args.reports or config.paths.reports_dir
    try:
        out = build_dashboard(root, args.out)
    except (DashboardError, OSError, ValueError) as exc:
        logger.error("dashboard failed: %s", exc)
        print(f"dashboard failed: {exc}")
        return 1
    print(f"Dashboard written: {out}")
    print("Open it in your browser (double-click the file). It is a static page.")
    return 0
