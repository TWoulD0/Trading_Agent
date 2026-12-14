"""``python -m ai_trader m5 select|walk-forward|final`` (M5, ``docs/M5_PLAN.md``).

- ``select``: read the M5 preset reports (``reports/m5/<snapshot>/<run>/ppo_report.json``),
  pick the candidate by the pre-registered rule and write ``selection.json``.
- ``walk-forward``: train the candidate's setup on each walk-forward fold (fixed steps)
  and score its ensemble on the fold windows (gates G3, G7). Needs PyTorch. Long.
- ``final``: the sealed test, **once**. Refused if the lock file exists or the
  candidate failed the validation screen. Writes the G1-G9 gate report.

Real data: everything under ``reports/m5/`` (gold) or ``reports/m5-<symbol>/`` (other
symbols, for example ``m5-eurusd``). ``--fixture`` (smoke run on the committed
XM slice, not research) uses ``reports/m5-fixture/`` so it never touches the real lock.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trader.config import AppConfig
from ai_trader.evaluation.trials import TrialLog

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1


class M5CmdError(RuntimeError):
    """Raised when an M5 command input is missing."""


def _fail(msg: str) -> M5CmdError:
    logger.error(msg)
    return M5CmdError(msg)


def add_m5_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    from ai_trader.cli.train_cmd import _common  # noqa: PLC0415

    m5 = sub.add_parser("m5", help="M5: select the candidate, walk-forward, final test")
    msub = m5.add_subparsers(dest="m5_command", required=True)
    s = msub.add_parser("select", help="pick the final candidate from the M5 reports")
    _common(s)
    s.add_argument("--reports", type=Path, nargs="+", required=True,
                   help="ppo_report.json of each M5 preset run")
    w = msub.add_parser("walk-forward", help="candidate on the walk-forward folds (long)")
    _common(w)
    w.add_argument("--selection", type=Path, required=True)
    f = msub.add_parser("final", help="the sealed test, once only")
    _common(f)
    f.add_argument("--selection", type=Path, required=True)
    f.add_argument("--walk-forward", type=Path, default=None,
                   help="walk_forward.json (missing: gates G3 and G7 fail)")


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise _fail(f"{path} is missing")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _fail(f"{path} is not valid JSON: {exc}") from exc


def m5_stage(fixture: bool, symbol: str = "GOLD") -> str:
    """Folder name of an M5 run. Gold keeps ``m5``; other symbols get their own folder
    (``m5-eurusd``), so each symbol has its own selection, walk-forward and sealed-test
    lock (D-105)."""
    if fixture:
        return "m5-fixture"
    return "m5" if symbol == "GOLD" else f"m5-{symbol.lower()}"


def m5_dir(config: AppConfig, fixture: bool, symbol: str = "GOLD") -> Path:
    return config.paths.reports_dir / m5_stage(fixture, symbol)


def run_m5(config: AppConfig, args: argparse.Namespace) -> int:
    from ai_trader.agents import m5  # noqa: PLC0415
    from ai_trader.cli.train_cmd import load_research_data  # noqa: PLC0415

    base = m5_dir(config, args.fixture, args.symbol)
    if args.m5_command == "select":
        sel = m5.select_candidate([_read(p) for p in args.reports],
                                  require_all_presets=not args.fixture,
                                  strict=not args.fixture)
        base.mkdir(parents=True, exist_ok=True)
        out = base / "selection.json"
        if out.exists():
            raise _fail(f"{out} exists: the candidate is already chosen (frozen)")
        out.write_text(json.dumps(sel, indent=2, default=str), encoding="utf-8")
        print(json.dumps({"selection": str(out), "table": sel["table"],
                          "candidate": sel["candidate"]["preset"],
                          "validation_screen": sel["validation_screen"],
                          "sealed_test_allowed": sel["sealed_test_allowed"],
                          "verdict": sel["verdict"]}, indent=2, default=str))
        return EXIT_OK
    rd = load_research_data(config, args)
    if rd["bench"] is None:  # fixture: the benchmark report is built on the fly
        rd["bench"] = _fixture_bench(config, rd)
    sel = _read(args.selection)
    if args.m5_command == "walk-forward":
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        art = config.paths.artifacts_dir / m5_stage(args.fixture, args.symbol) / \
            "walk_forward" / run_id
        wf = m5.walk_forward(rd["bars"], rd["spec"], sel, rd["bench"], art,
                             report_cfg=rd["report_cfg"], profile_points=rd["profile"])
        base.mkdir(parents=True, exist_ok=True)
        out = base / f"walk_forward_{run_id}.json"
        out.write_text(json.dumps(wf, indent=2, default=str), encoding="utf-8")
        print(json.dumps({"walk_forward": str(out), "folds": len(wf["folds"]),
                          "wf_sharpe": wf["wf_sharpe_all_folds"],
                          "profitable_folds": wf["profitable_folds"],
                          "buy_hold_wf_sharpe": wf["buy_hold_wf_sharpe"]}, indent=2))
        return EXIT_OK
    if args.m5_command == "final":
        wf = _read(args.walk_forward) if args.walk_forward else None
        log = TrialLog(config.paths.reports_dir / "trials.jsonl") if not args.fixture \
            else TrialLog(base / "trials.jsonl")
        rep = m5.final_test(rd["bars"], rd["spec"], sel, wf=wf, bench=rd["bench"],
                            trial_log=log, lock_dir=base, out_dir=base / "final",
                            report_cfg=rd["report_cfg"], load_act=_load_act,
                            profile_points=rd["profile"])
        print(json.dumps({"verdict": rep["verdict"], "report": str(base / "final"),
                          "test": {k: rep["test"][k] for k in ("net_profit", "sharpe",
                                                               "max_drawdown", "trades")}},
                         indent=2, default=str))
        return EXIT_OK
    logger.error("unknown m5 command: %s", args.m5_command)
    return EXIT_FAIL


def _load_act(path: Path) -> Any:
    """PPO weights -> act function (PyTorch is imported only here, after the checks)."""
    try:
        from ai_trader.agents.ppo import load_act  # noqa: PLC0415
    except ImportError as exc:
        raise _fail(f"the final test needs the rl extra (PyTorch): {exc}") from exc
    return load_act(path)


def _fixture_bench(config: AppConfig, rd: dict[str, Any]) -> dict[str, Any]:
    from ai_trader.evaluation.report import build_report  # noqa: PLC0415

    return build_report(rd["bars"], rd["spec"], config.paths.reports_dir / "m5-fixture" /
                        "bench", cfg=rd["report_cfg"], source=rd["source"])
