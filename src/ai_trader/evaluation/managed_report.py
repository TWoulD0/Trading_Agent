"""M5e report: structure entry rules x fixed trade management (D-133..D-137).

Same bars, inputs, splits, folds, costs and simulator as the M3 benchmark report
(``report.prepare_research_data``). **The sealed test is never run here**: every span
ends at or before the end of VALIDATION, and a check raises if not.

Steps, all fixed before any result:

1. **Budget** (D-132, owner OK 2026-12-15): M5e has its own budget of
   ``M5E_BUDGET`` = 100 trials (trials of kind ``m5e_*`` in the shared trial log). If
   the new trials would go over it, nothing runs and the report says so.
2. **VALIDATION**: every setup of ``benchmarks.managed.plan()`` runs on VALIDATION
   (one trial each, logged before any screen). TRAIN and the walk-forward folds are
   run too, for information and for step 4 (the rules are fixed, nothing is fitted).
3. **Screen** (the same bar as the search and the pattern finder, D-117/D-125): Sharpe
   >= the G2 floor for the number of logged trials (0.8 from 301 trials) and >= the
   best active benchmark; net > 0; G6 cost stress net > 0; >= 100 trades; Deflated
   Sharpe Ratio >= 0.95 with **every** logged trial (old and new).
4. **Walk-forward** for a setup that passes: Sharpe of all folds joined > 0 and >
   buy-and-hold (G3), >= 60% profitable folds (G7). A setup that passes both is a
   **finalist**. The sealed test stays closed until the owner decides.

Replay files for the live viewer (``dashboard --live``): every setup's VALIDATION run
with its trades, stop loss path, take profit and the support / resistance levels.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.benchmarks import managed as mg
from ai_trader.benchmarks.rules import ArrayPolicy
from ai_trader.dashboard.live_log import LIVE_DIR, LiveRecorder
from ai_trader.environments.market_data import CostConfig, default_costs, prepare_market_data
from ai_trader.environments.specs import SymbolSpec
from ai_trader.evaluation import gates
from ai_trader.evaluation.metrics import daily_returns, deflated_sharpe, run_metrics, sharpe
from ai_trader.evaluation.pattern_finder import bench_bars, screen
from ai_trader.evaluation.report import (
    ReportConfig,
    ReportError,
    _summary,
    prepare_research_data,
)
from ai_trader.evaluation.runner import RunResult, run_policy
from ai_trader.evaluation.splits import Span
from ai_trader.evaluation.stress import G6_CASE, stressed_costs
from ai_trader.evaluation.trials import TrialLog, daily_sharpe_variance, trial_id
from ai_trader.features.structure import structure_events

logger = logging.getLogger(__name__)

REPORT_VERSION = 1
M5E_BUDGET = 100
M5E_KIND_PREFIX = "m5e_"
REPORT_JSON = "managed_report.json"
REPORT_MD = "managed_report.md"


def _fail(msg: str) -> ReportError:
    logger.error(msg)
    return ReportError(msg)


def m5e_trials(log: TrialLog) -> set[str]:
    return {r["trial_id"] for r in log.read() if str(r.get("kind", "")).startswith(
        M5E_KIND_PREFIX)}


class _Ctx:
    """Prepared data shared by all setups."""

    def __init__(self, pp: Any) -> None:
        self.pp = pp
        b = pp.bars
        self.ev = structure_events(b["high"].to_numpy(float), b["low"].to_numpy(float),
                                   b["close"].to_numpy(float), pp.inputs.swing_k)
        h4 = pp.inputs.frame["h4_st_trend"].to_numpy(float)
        self.signals = mg.entry_signals(self.ev, np.nan_to_num(h4))
        self.stop_levels = (self.ev.swing_low, self.ev.swing_high)
        g6_costs = stressed_costs(pp.costs, G6_CASE)
        self.g6 = (prepare_market_data(pp.bars, pp.spec, g6_costs, profile_points=pp.profile),
                   g6_costs)

    def run(self, s: mg.Setup, span: Span, *, stress: bool = False) -> RunResult:
        pp = self.pp
        if span.end > pp.splits.test.start:
            raise _fail(f"span {span.name} reaches the sealed test: refused")
        md, costs = self.g6 if stress else (pp.md, pp.costs)
        return run_policy(ArrayPolicy(s.name, self.signals[s.entry]), md, pp.spec,
                          span.start, span.end, valid=pp.inputs.valid, costs=costs,
                          management=mg.MANAGEMENTS[s.management],
                          stop_levels=self.stop_levels)


def trade_stats(run: RunResult) -> dict[str, Any]:
    """How the management worked: exit reasons, result in R, stop moves."""
    rs = np.array([t.r_multiple for t in run.trades if math.isfinite(t.r_multiple)])
    reasons = Counter(t.exit_reason for t in run.trades)
    hold = [t.exit_index - t.entry_index for t in run.trades]
    return {
        "trades": len(run.trades),
        "exit_reasons": dict(sorted(reasons.items())),
        "avg_r": float(rs.mean()) if rs.size else None,
        "median_r": float(np.median(rs)) if rs.size else None,
        "win_rate": float((rs > 0).mean()) if rs.size else None,
        "reached_break_even_share": float(np.mean([t.stop_moves > 0 for t in run.trades]))
        if run.trades else None,
        "median_hold_bars": float(np.median(hold)) if hold else None,
        "long_share": float(np.mean([t.side > 0 for t in run.trades])) if run.trades
        else None,
    }


def _walk_forward(c: _Ctx, s: mg.Setup) -> dict[str, Any]:
    folds, daily = [], []
    for f in c.pp.folds:
        r = c.run(s, f.validation)
        m = run_metrics(r)
        folds.append({"fold": f.number, "net_profit": m["net_profit"],
                      "sharpe": m["sharpe"], "trades": m["trades"]})
        daily.append(daily_returns(r))
    return {"folds": folds,
            "sharpe_all_folds": sharpe(pd.concat(daily)) if daily else 0.0,
            "profitable_folds": (sum(f["net_profit"] > 0 for f in folds) / len(folds)
                                 if folds else 0.0),
            "trades_all_folds": sum(f["trades"] for f in folds)}


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name)


def write_replay(root: Path, c: _Ctx, s: mg.Setup, run: RunResult,
                 metrics: dict[str, Any]) -> None:
    """Live-viewer files for one setup's VALIDATION run (display only)."""
    rec = LiveRecorder(root / _slug(s.name) / LIVE_DIR, seed=0, total_steps=0, eval_every=0,
                       patience=0, experiment=f"M5e rule {s.name}",
                       config={"entry": s.entry, "management": s.management,
                               **asdict(mg.MANAGEMENTS[s.management])})
    rec.start(c.pp.md, c.pp.splits.validation,
              levels={"support": c.ev.support, "resistance": c.ev.resistance})
    rec.validation(0, metrics, run, [], best=True, no_improve=0)
    rec.finish(steps_done=0, early_stopped=False)


def build_managed_report(bars: pd.DataFrame, spec: SymbolSpec, out_dir: Path, *,
                         trial_log: TrialLog, bench: dict[str, Any],
                         costs: CostConfig | None = None,
                         report_cfg: ReportConfig | None = None,
                         profile_points: pd.Series | None = None, source: str = "",
                         replay_dir: Path | None = None,
                         th: gates.GateThresholds | None = None,
                         budget: int = M5E_BUDGET) -> dict[str, Any]:
    th = th or gates.GateThresholds()
    pp = prepare_research_data(bars, spec, costs or default_costs(spec),
                               report_cfg or ReportConfig(), profile_points)
    bb = bench_bars(bench, pp.did)
    setups = mg.plan()
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION, "kind": "m5e_managed",
        "created_utc": datetime.now(UTC).isoformat(), "source": source,
        "data_id": pp.did, "bars": len(pp.bars), "plan_version": mg.PLAN_VERSION,
        "plan_hash": mg.plan_hash(), "setups": [x.name for x in setups],
        "managements": {k: asdict(v) for k, v in mg.MANAGEMENTS.items()},
        "costs": asdict(pp.costs), "splits": pp.splits.to_dict(),
        "sealed_test_used": False, "benchmarks": bb, "budget": budget,
        "results": {}, "finalists": [], "status": "",
    }
    ids = {trial_id(mg.TRIAL_KIND, x.name, x.params(), pp.did) for x in setups}
    used = m5e_trials(trial_log)
    new = ids - trial_log.ids()
    report["trials_before"] = trial_log.count()
    report["m5e_trials_before"] = len(used)
    if len(used | new) > budget:
        report["status"] = (f"budget: {len(used)} M5e trials logged; {len(new)} new would "
                            f"go over the M5e budget of {budget}. An owner decision is "
                            "needed (D-132)")
        report["trials_after"] = report["trials_before"]
        logger.error(report["status"])
        return _finish(report, out_dir)
    c = _Ctx(pp)
    runs: dict[str, RunResult] = {}
    for s in setups:  # step 2: every setup on VALIDATION, logged before any screen
        run = c.run(s, pp.splits.validation)
        runs[s.name] = run
        m = run_metrics(run, pp.regimes)
        val = _summary(m)
        trial_log.add(mg.TRIAL_KIND, s.name, s.params(), pp.did, split="validation",
                      metrics=val)
        report["results"][s.name] = {
            "params": {"entry": s.entry, "management": s.management},
            "validation": val, "validation_trades": trade_stats(run),
            "train": _summary(run_metrics(c.run(s, pp.splits.train))),
            "walk_forward": _walk_forward(c, s)}
        if replay_dir is not None:
            write_replay(replay_dir, c, s, run, m)
    n = trial_log.count()
    var = daily_sharpe_variance(trial_log.read())
    report["trials_after"] = n
    report["m5e_trials_after"] = len(m5e_trials(trial_log))
    for s in setups:  # step 3 and 4
        e = report["results"][s.name]
        g6 = run_metrics(c.run(s, pp.splits.validation, stress=True))
        e["g6_stress"] = {"case": G6_CASE.name, "net_profit": g6["net_profit"],
                          "sharpe": g6["sharpe"]}
        e["dsr"] = deflated_sharpe(daily_returns(runs[s.name]).to_numpy(), n, var)["dsr"]
        e["screen"] = screen(e["validation"], g6["net_profit"], e["dsr"], trials=n,
                             best_bench_sharpe=bb["best_active_sharpe"], th=th)
        wf = e["walk_forward"]
        e["wf_checks"] = {
            "wf_sharpe_positive": wf["sharpe_all_folds"] > 0,
            "g3_beats_buy_and_hold": wf["sharpe_all_folds"] > bb["buy_hold_wf_sharpe"],
            "g7_profitable_folds": wf["profitable_folds"] >= th.g7_min_profitable_folds}
        if e["screen"]["passed"] and all(e["wf_checks"].values()):
            report["finalists"].append(s.name)
    report["status"] = (
        "FINALIST: the sealed test stays closed until the owner decides"
        if report["finalists"] else
        ("no setup passed the VALIDATION screen: " + gates.NO_EDGE
         if not any(e["screen"]["passed"] for e in report["results"].values())
         else "the walk-forward failed for every setup that passed the screen: "
              + gates.NO_EDGE))
    report["by_management"] = _by_management(report)
    return _finish(report, out_dir)


def _by_management(report: dict[str, Any]) -> dict[str, Any]:
    """Lesson table: the same entries, each management style (median over entries)."""
    out: dict[str, Any] = {}
    for m in mg.MANAGEMENTS:
        rows = [e for e in report["results"].values() if e["params"]["management"] == m]
        out[m] = {
            "median_val_sharpe": float(np.median([e["validation"]["sharpe"] for e in rows])),
            "median_wf_sharpe": float(np.median([e["walk_forward"]["sharpe_all_folds"]
                                                 for e in rows])),
            "median_avg_r": float(np.median([e["validation_trades"]["avg_r"] or 0.0
                                             for e in rows])),
        }
    return out


def _f(x: Any, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


def report_lines(r: dict[str, Any]) -> list[str]:
    sp = r["splits"]
    lines = [
        "# M5e: structure rules with trade management", "",
        f"- Data: `{r['source']}` id `{r['data_id']}`, {r['bars']} H1 bars",
        f"- Plan v{r['plan_version']} hash `{r['plan_hash']}`: {len(r['setups'])} setups",
        f"- TRAIN {sp['train']['first_day']}..{sp['train']['last_day']}, VALIDATION "
        f"{sp['validation']['first_day']}..{sp['validation']['last_day']}, SEALED TEST "
        f"{sp['test']['first_day']}..{sp['test']['last_day']} (**not used**)",
        f"- Trials: {r['trials_before']} before, {r['trials_after']} after; M5e budget "
        f"{r.get('m5e_trials_after', r['m5e_trials_before'])} of {r['budget']}",
        f"- **Result: {r['status']}**", ""]
    if not r["results"]:
        return lines
    lines += ["## VALIDATION (each setup is one trial)", "",
              "| Setup | Net USD | Sharpe | Max DD | Trades | Avg R | Win | Exits | "
              "G6 net | DSR | WF Sharpe | WF folds + | Screen |",
              "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for name, e in r["results"].items():
        v, tr, wf = e["validation"], e["validation_trades"], e["walk_forward"]
        exits = " ".join(f"{k} {n}" for k, n in tr["exit_reasons"].items())
        lines.append(
            f"| {name.replace('|', ' / ')} | {v['net_profit']:,.2f} | {v['sharpe']:.2f} | "
            f"{v['max_drawdown']:.2%} | {v['trades']} | {_f(tr['avg_r'], '+.2f')} | "
            f"{_f(tr['win_rate'], '.0%')} | {exits} | {e['g6_stress']['net_profit']:,.2f} | "
            f"{_f(e['dsr'], '.3f')} | {wf['sharpe_all_folds']:.2f} | "
            f"{wf['profitable_folds']:.0%} | {'pass' if e['screen']['passed'] else 'fail'} |")
    b = r["benchmarks"]
    lines += ["", f"Best active benchmark on VALIDATION: {b['best_active']} "
              f"(Sharpe {b['best_active_sharpe']:.2f}); buy-and-hold walk-forward Sharpe "
              f"{b['buy_hold_wf_sharpe']:.2f}.", "",
              "## Does the management help? (median over the 6 entries)", "",
              "| Management | Val Sharpe | WF Sharpe | Avg R |", "|---|---:|---:|---:|"]
    for m, x in r["by_management"].items():
        lines.append(f"| {m} | {x['median_val_sharpe']:.2f} | {x['median_wf_sharpe']:.2f} | "
                     f"{x['median_avg_r']:+.2f} |")
    return lines


def _finish(report: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / REPORT_JSON).write_text(json.dumps(report, indent=2, default=str),
                                       encoding="utf-8")
    (out_dir / REPORT_MD).write_text("\n".join(report_lines(report)) + "\n",
                                     encoding="utf-8")
    logger.info("M5e managed report: %s", report["status"])
    return report
