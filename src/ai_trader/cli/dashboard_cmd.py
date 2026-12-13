"""``python -m ai_trader dashboard``: write the read-only results page (M6).

It reads only files under the reports folder and writes one static HTML file. It needs
no MT5, no internet and no server: open the file in a browser.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ai_trader.config import AppConfig
from ai_trader.dashboard.build import build_dashboard
from ai_trader.dashboard.collect import DashboardError

logger = logging.getLogger(__name__)


def add_dashboard_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("dashboard", help="write a read-only HTML page of the stored reports")
    p.add_argument("--reports", type=Path, default=None,
                   help="reports folder (default: the configured reports folder)")
    p.add_argument("--out", type=Path, default=None,
                   help="output HTML file (default: <reports>/dashboard/index.html)")


def run_dashboard(config: AppConfig, args: argparse.Namespace) -> int:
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
