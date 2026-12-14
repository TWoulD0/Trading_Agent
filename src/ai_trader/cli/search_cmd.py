"""``python -m ai_trader search run|status|plan`` (M5c automatic edge search, D-115..D-120).

- ``run``: train the setups of the fixed plan one after another (5 PPO seeds + ensemble
  each), screen each one, walk-forward the ones that pass, stop at the first finalist,
  at the trial budget, at ``--hours``, or when a ``STOP`` file appears. Start it again
  with the same command: it continues. Needs PyTorch. Long (days): the owner runs it.
- ``status``: print the progress and the result table (no training).
- ``plan``: print the fixed plan (no training, no data needed).
- ``explain``: for each finished setup, which input groups each agent relies on (shuffle
  one group at a time on VALIDATION). Writes ``runs/<setup>/explain.json``; the live
  viewer shows it. Needs PyTorch; can run while the search runs. Adds no trials.

Real data: state and reports in ``reports/search/<SYMBOL>/<snapshot>/``, models in
``artifacts/search/<SYMBOL>/<snapshot>/``, trials in the shared ``reports/trials.jsonl``.
``--fixture`` (smoke run on the committed XM slice, not research) uses
``reports/search-fixture/`` with its own trial log. **The sealed test is never used.**
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from ai_trader.config import AppConfig

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1


def add_search_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    from ai_trader.cli.train_cmd import _common  # noqa: PLC0415

    se = sub.add_parser("search", help="M5c: automatic edge search (never the sealed test)")
    ssub = se.add_subparsers(dest="search_command", required=True)
    r = ssub.add_parser("run", help="run or continue the search (long; needs PyTorch)")
    _common(r)
    r.add_argument("--hours", type=float, default=None,
                   help="stop after the setup that is running when this time is reached")
    r.add_argument("--max-setups", type=int, default=None,
                   help="stop after this many setups in this session")
    s = ssub.add_parser("status", help="progress and results of the search")
    _common(s)
    e = ssub.add_parser("explain", help="what each finished agent looks at (needs PyTorch)")
    _common(e)
    e.add_argument("--setup", default=None, help="only this setup (default: all finished)")
    e.add_argument("--force", action="store_true", help="redo setups already explained")
    p = ssub.add_parser("plan", help="print the fixed plan")
    p.add_argument("--symbol", default="GOLD")


def _dirs(config: AppConfig, fixture: bool, symbol: str, sid: str) -> tuple[Path, Path]:
    stage = "search-fixture" if fixture else "search"
    return (config.paths.reports_dir / stage / symbol / sid,
            config.paths.artifacts_dir / stage / symbol / sid)


def _fixture_bench(config: AppConfig, rd: dict[str, Any]) -> dict[str, Any]:
    from ai_trader.evaluation.report import build_report  # noqa: PLC0415

    return build_report(rd["bars"], rd["spec"], config.paths.reports_dir / "search-fixture" /
                        "bench", cfg=rd["report_cfg"], source=rd["source"])


def run_search_cmd(config: AppConfig, args: argparse.Namespace) -> int:
    from ai_trader.agents import search  # noqa: PLC0415
    from ai_trader.evaluation.trials import TrialLog  # noqa: PLC0415

    if args.search_command == "plan":
        plan = search.search_plan(args.symbol)
        print(json.dumps({"symbol": args.symbol, "plan_hash": search.plan_hash(plan),
                          "setups": len(plan), "trials_per_setup": len(search.SEEDS) + 1,
                          "order": [s.name for s in plan]}, indent=2))
        return EXIT_OK
    from ai_trader.cli.train_cmd import load_research_data  # noqa: PLC0415

    rd = load_research_data(config, args)
    if args.fixture:
        log = TrialLog(config.paths.reports_dir / "search-fixture" / "trials.jsonl")
    else:
        log = TrialLog(config.paths.reports_dir / "trials.jsonl")
    state_dir, art_dir = _dirs(config, args.fixture, args.symbol, rd["sid"])
    if args.search_command == "status":
        state = search.read_state(state_dir)
        if state is None:
            print(f"no search found in {state_dir}")
            return EXIT_OK
        print("\n".join(search.report_lines(state, log.count())))
        return EXIT_OK
    if args.search_command == "explain":
        return _explain(state_dir, rd, args)
    if args.search_command == "run":
        if rd["bench"] is None:  # fixture: the benchmark report is built on the fly
            rd["bench"] = _fixture_bench(config, rd)
        state = search.run_search(
            rd["bars"], rd["spec"], symbol=args.symbol, state_dir=state_dir,
            art_dir=art_dir, trial_log=log, bench=rd["bench"], report_cfg=rd["report_cfg"],
            profile_points=rd["profile"], source=rd["source"], fixture=args.fixture,
            limits=search.Limits(max_hours=args.hours, max_setups=args.max_setups))
        print(json.dumps({"stop": state["last_stop"], "finalist": state["finalist"],
                          "report": str(state_dir / search.REPORT_FILE),
                          "sealed_test_used": state["sealed_test_used"]}, indent=2,
                         default=str))
        return EXIT_OK
    logger.error("unknown search command: %s", args.search_command)
    return EXIT_FAIL


def _explain(state_dir: Path, rd: dict[str, Any], args: argparse.Namespace) -> int:
    from ai_trader.agents import search  # noqa: PLC0415
    from ai_trader.agents.explain import EXPLAIN_FILE, input_importance  # noqa: PLC0415

    state = search.read_state(state_dir)
    if state is None:
        logger.error("no search found in %s", state_dir)
        print(f"no search found in {state_dir}")
        return EXIT_FAIL
    names = [n for n, e in state["setups"].items() if e.get("status") == "done"]
    if args.setup:
        if args.setup not in names:
            logger.error("setup %s is not a finished setup of this search", args.setup)
            print(f"setup {args.setup} is not a finished setup of this search")
            return EXIT_FAIL
        names = [args.setup]
    done = []
    for name in names:
        folder = state_dir / "runs" / name
        out = folder / EXPLAIN_FILE
        if out.exists() and not args.force:
            continue
        report = json.loads((folder / "ppo_report.json").read_text(encoding="utf-8"))
        logger.info("explaining %s", name)
        res = input_importance(report, rd["bars"], rd["spec"], report_cfg=rd["report_cfg"],
                               profile_points=rd["profile"])
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        tmp.replace(out)
        done.append(name)
    print(json.dumps({"explained": done, "folder": str(state_dir / "runs"),
                      "sealed_test_used": False}, indent=2))
    return EXIT_OK
