"""``python -m ai_trader patterns run|list`` (M5d chart pattern finder, D-122..D-127).

- ``run``: scan TRAIN for the fixed pattern library, test the best 10 on VALIDATION
  (10 trials in the shared trial log, budget checked first), walk-forward only if one
  passes. A few minutes on the PC; no PyTorch needed. **Never the sealed test.**
- ``list``: print the fixed library (no data needed).

Real data: ``reports/patterns/<SYMBOL>/<snapshot>/`` and the shared
``reports/trials.jsonl``. It needs the M3 benchmark report of the same snapshot.
``--fixture`` (smoke run on the committed XM slice, not research) uses
``reports/patterns-fixture/`` with its own trial log and tiny thresholds.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from ai_trader.config import AppConfig

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1


def add_patterns_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    from ai_trader.cli.train_cmd import _common  # noqa: PLC0415

    pa = sub.add_parser("patterns", help="M5d: chart pattern finder (never the sealed test)")
    psub = pa.add_subparsers(dest="patterns_command", required=True)
    r = psub.add_parser("run", help="scan TRAIN, test the best on VALIDATION")
    _common(r)
    psub.add_parser("list", help="print the fixed pattern library")


def _summary(report: dict[str, Any], out: str) -> dict[str, Any]:
    return {"out_dir": out, "status": report["status"],
            "library_hash": report["library_hash"],
            "train_eligible": report["train_scan"]["eligible"],
            "sent_to_validation": report["train_scan"]["selected"],
            "validation": {n: {"sharpe": e["validation"]["sharpe"],
                               "net_profit": e["validation"]["net_profit"],
                               "trades": e["validation"]["trades"],
                               "screen": e.get("screen", {}).get("passed")}
                           for n, e in report["validation"].items()},
            "finalists": report["finalists"],
            "trials": {"before": report["trials_before"], "after": report["trials_after"]},
            "sealed_test_used": report["sealed_test_used"]}


def run_patterns_cmd(config: AppConfig, args: argparse.Namespace) -> int:
    from ai_trader.benchmarks import patterns as pat  # noqa: PLC0415

    if args.patterns_command == "list":
        fams: dict[str, int] = {}
        for c in pat.LIBRARY:
            fams[pat.family_of(c)] = fams.get(pat.family_of(c), 0) + 1
        print(json.dumps({"library_version": pat.LIBRARY_VERSION,
                          "library_hash": pat.library_hash(),
                          "conditions": len(pat.LIBRARY), "families": fams,
                          "directions": list(pat.DIRECTIONS), "holds": list(pat.HOLDS),
                          "candidates": len(pat.all_candidates()),
                          "condition_names": list(pat.LIBRARY)}, indent=2))
        return EXIT_OK
    if args.patterns_command != "run":
        logger.error("unknown patterns command: %s", args.patterns_command)
        return EXIT_FAIL
    from ai_trader.cli.search_cmd import _fixture_bench  # noqa: PLC0415
    from ai_trader.cli.train_cmd import load_research_data  # noqa: PLC0415
    from ai_trader.evaluation import pattern_finder as pf  # noqa: PLC0415
    from ai_trader.evaluation.trials import TrialLog  # noqa: PLC0415

    rd = load_research_data(config, args)
    if args.fixture:
        stage = "patterns-fixture"
        log = TrialLog(config.paths.reports_dir / stage / "trials.jsonl")
        rd["bench"] = _fixture_bench(config, rd)
        cfg = FIXTURE_FINDER
    else:
        stage = "patterns"
        log = TrialLog(config.paths.reports_dir / "trials.jsonl")
        cfg = pf.FinderConfig()
    out = config.paths.reports_dir / stage / args.symbol / rd["sid"]
    report = pf.find_patterns(rd["bars"], rd["spec"], out, trial_log=log, bench=rd["bench"],
                              report_cfg=rd["report_cfg"], cfg=cfg,
                              profile_points=rd["profile"], source=rd["source"])
    print(json.dumps(_summary(report, str(out)), indent=2, default=str))
    return EXIT_OK


def _fixture_finder() -> Any:
    from ai_trader.evaluation.pattern_finder import FinderConfig  # noqa: PLC0415

    return FinderConfig(min_train_events=5, top_k=3)


FIXTURE_FINDER = _fixture_finder()
