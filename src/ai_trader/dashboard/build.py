"""Collect the reports and write ``<reports>/dashboard/index.html``."""

from __future__ import annotations

import logging
from pathlib import Path

from ai_trader.dashboard.collect import DASHBOARD_DIR, collect
from ai_trader.dashboard.render import render

logger = logging.getLogger(__name__)


def build_dashboard(reports_dir: Path, out_file: Path | None = None) -> Path:
    out_file = out_file or reports_dir / DASHBOARD_DIR / "index.html"
    html = render(collect(reports_dir))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(html, encoding="utf-8")
    logger.info("dashboard written: %s", out_file)
    return out_file
