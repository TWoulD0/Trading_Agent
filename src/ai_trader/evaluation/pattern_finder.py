"""M5d: the chart pattern finder (owner idea, 2026-12-14; D-122..D-127).

"Read the chart again and again, find what really needs testing, then trade only what
holds." Three steps, all fixed before any result on real data:

1. **Find (TRAIN only).** Every candidate of the fixed library
   (``benchmarks.patterns``, 558 candidates) is measured on TRAIN: the non-overlapping
   trades it would make, each one's close-to-close result after the XM costs (cost spread
   of the entry fill, slippage on both fills, overnight swap), in ATR(14) units. A candidate is kept
   only if all are true:

   - at least ``min_train_events`` trades on TRAIN (300 on real data: VALIDATION and the
     sealed test are each about a third of TRAIN, so about 100 trades there, gate G5);
   - its mean result is above 0 with Benjamini-Hochberg false discovery rate 5% across
     **all** 558 candidates (one-sided t-test; candidates with too few trades count as
     p = 1, so they make the correction harder, not easier);
   - its mean result is above 0 in each of the 3 equal parts of TRAIN (stable in time).

   Near-copies are removed (two candidates whose entry rows overlap by Jaccard > 0.5:
   the one with the higher t-value stays). The best ``top_k`` (10) by t-value go on.
   The TRAIN scan does not look at VALIDATION, so it adds no trial (D-123).

2. **Test (VALIDATION).** Before anything runs, the trial budget is checked: the new
   trials must fit in the frozen budget (300, shared with the PPO search). If not, the
   finder stops and says an owner decision is needed. Each of the ``top_k`` candidates
   is then **one trial**: it runs in the M2 simulator on VALIDATION with realistic costs
   (spread x uplift with the profile floor, 5 points slippage, swap), 0.25% risk per
   trade and the 3 x ATR emergency stop. The screen (the same bar as the PPO search,
   D-117) needs all of: Sharpe >= the G2 floor for the current trial count; Sharpe >=
   the best active benchmark on VALIDATION; net profit > 0; G6 cost stress net > 0; at
   least 100 trades (G5); Deflated Sharpe Ratio >= 0.95 with every logged trial.

3. **Walk-forward (only if a candidate passes the screen).** The *method* is checked,
   not the single pattern, because the early folds lie inside TRAIN, where the pattern
   was found: on each of the 12 folds the same scan runs on the fold's train window only
   and its best candidate trades the fold's validation window. Pass: walk-forward Sharpe
   > 0 and > buy-and-hold (G3), and >= 60% of folds profitable (G7). Candidates that
   pass the screen and a walk-forward that passes are **finalists**; their rules are
   written to ``pattern_rules.json``.

**The sealed test is never used.** Every simulator run ends at or before the start of
the sealed test, and a check raises if not. Nothing here sends orders.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.benchmarks import patterns as pat
from ai_trader.environments.market_data import CostConfig, default_costs, prepare_market_data
from ai_trader.environments.specs import SymbolSpec
from ai_trader.evaluation import gates
from ai_trader.evaluation.metrics import daily_returns, deflated_sharpe, run_metrics, sharpe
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

logger = logging.getLogger(__name__)

FINDER_VERSION = 1
TRIAL_KIND = "pattern"
DSR_MIN = 0.95
REPORT_JSON = "patterns_report.json"
REPORT_MD = "patterns_report.md"
RULES_FILE = "pattern_rules.json"
_N = NormalDist()


@dataclass(frozen=True)
class FinderConfig:
    min_train_events: int = 300
    fdr_q: float = 0.05
    train_parts: int = 3
    max_jaccard: float = 0.5
    top_k: int = 10


def _fail(msg: str) -> ReportError:
    logger.error(msg)
    return ReportError(msg)


# ----- step 1: the scan ----------------------------------------------------------------
@dataclass(frozen=True)
class CostModel:
    """The scan's cost per trade, from the same costs as the simulator."""

    spread_points: np.ndarray  # cost spread per bar (uplift, profile floor)
    rollovers: np.ndarray  # per bar: weighted swap nights up to its server date
    point: float
    slippage_points: float
    swap_long_points: float
    swap_short_points: float


def rollover_count(open_raw: np.ndarray, triple_weekday: int) -> np.ndarray:
    """Per bar: the weighted number of server midnights up to the start of its server
    date. A midnight that ends Monday..Friday counts 1, the triple day counts 3, weekend
    midnights 0 (the simulator's swap rule). Nights between two bars = difference."""
    days = np.asarray(open_raw, dtype="datetime64[ns]").astype("datetime64[D]")
    first, last = days.min(), days.max()
    all_days = np.arange(first, last + np.timedelta64(1, "D"), dtype="datetime64[D]")
    ending = pd.DatetimeIndex(all_days - np.timedelta64(1, "D")).day_of_week.to_numpy()
    mult = np.where(ending <= 4, np.where(ending == triple_weekday, 3, 1), 0)
    cum = np.cumsum(mult)
    return cum[(days - first).astype(int)].astype(float)


def cost_model(md: Any, spec: SymbolSpec, costs: CostConfig) -> CostModel:
    roll = rollover_count(md.open_raw, spec.triple_swap_python_weekday)
    if not costs.swap_enabled:
        roll = np.zeros(len(roll))
    return CostModel(np.asarray(md.spread_points, float), roll, spec.point,
                     costs.slippage_points, spec.swap_long_points, spec.swap_short_points)


def event_results(d: pat.PatternData, cm: CostModel, cand: pat.Candidate,
                  ent: np.ndarray) -> np.ndarray:
    """Per-trade result after costs, in ATR(14) at the entry decision.

    Close-to-close from ``s`` to ``s + hold`` in the trade's direction, minus the cost
    spread of the entry fill bar (``s + 1``) and slippage on both fills, plus the swap
    of the nights between the entry fill and the exit fill (``s + hold + 1``). The
    emergency stop is not in the scan (the VALIDATION test uses the full simulator)."""
    if len(ent) == 0:
        return np.zeros(0)
    c = d.close
    move = cand.direction * (c[ent + cand.hold] - c[ent])
    cost = (cm.spread_points[ent + 1] + 2.0 * cm.slippage_points) * cm.point
    nights = cm.rollovers[ent + cand.hold + 1] - cm.rollovers[ent + 1]
    swap_pts = cm.swap_long_points if cand.direction > 0 else cm.swap_short_points
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (move - cost + nights * swap_pts * cm.point) / d.atr[ent]
    return r[np.isfinite(r)]


def _t_stat(r: np.ndarray) -> float:
    if len(r) < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    if not sd > 1e-15:
        return 0.0
    return float(r.mean() / (sd / math.sqrt(len(r))))


def benjamini_hochberg(pvalues: np.ndarray, q: float) -> np.ndarray:
    """Bool per p-value: a discovery at false discovery rate ``q`` (BH step-up)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="stable")
    ok = p[order] <= q * np.arange(1, m + 1) / m
    out = np.zeros(m, dtype=bool)
    if ok.any():
        last = int(np.flatnonzero(ok).max())
        out[order[: last + 1]] = True
    return out


def scan(d: pat.PatternData, flags: dict[str, np.ndarray], cm: CostModel, span: Span, *,
         valid: np.ndarray, cfg: FinderConfig, min_events: int) -> dict[str, Any]:
    """Score every candidate on ``span`` and select the best (see the module doc)."""
    cands = pat.all_candidates()
    rows: list[dict[str, Any]] = []
    ents: dict[str, np.ndarray] = {}
    bounds = np.linspace(span.start, span.end, cfg.train_parts + 1).astype(int)
    for cand in cands:
        ent = pat.entries(flags[cand.condition], cand.hold, span.start, span.end, valid)
        r = event_results(d, cm, cand, ent)
        ents[cand.name] = ent
        t = _t_stat(r)
        parts = []
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            sub = event_results(d, cm, cand, ent[(ent >= a) & (ent < b)])
            parts.append(float(sub.mean()) if len(sub) else 0.0)
        enough = len(r) >= min_events
        rows.append({"candidate": cand.name, "family": pat.family_of(cand.condition),
                     "events": len(r), "mean_atr": float(r.mean()) if len(r) else 0.0,
                     "t": t, "p": float(1.0 - _N.cdf(t)) if enough else 1.0,
                     "parts_mean_atr": parts})
    disc = benjamini_hochberg(np.array([x["p"] for x in rows]), cfg.fdr_q)
    for x, ok in zip(rows, disc, strict=True):
        x["checks"] = {"enough_events": x["events"] >= min_events,
                       "fdr_discovery": bool(ok), "mean_positive": x["mean_atr"] > 0,
                       "all_parts_positive": all(m > 0 for m in x["parts_mean_atr"])}
        x["eligible"] = all(x["checks"].values())
    eligible = sorted((x for x in rows if x["eligible"]), key=lambda x: -x["t"])
    chosen: list[dict[str, Any]] = []
    for x in eligible:
        a = set(ents[x["candidate"]].tolist())
        dup = None
        for y in chosen:
            b = set(ents[y["candidate"]].tolist())
            if len(a | b) and len(a & b) / len(a | b) > cfg.max_jaccard:
                dup = y["candidate"]
                break
        if dup is not None:
            x["near_copy_of"] = dup
            continue
        chosen.append(x)
        if len(chosen) == cfg.top_k:
            break
    return {"span": asdict(span), "min_events": min_events, "candidates": len(rows),
            "eligible": len(eligible), "selected": [x["candidate"] for x in chosen],
            "rows": sorted(rows, key=lambda x: -x["t"])}


# ----- step 2: VALIDATION --------------------------------------------------------------
def _check_span(pp: Any, span: Span) -> None:
    if span.end > pp.splits.test.start:
        raise _fail(f"span {span.name} reaches the sealed test: refused")


def _run(pp: Any, flags: dict[str, np.ndarray], cand: pat.Candidate, span: Span, *,
         md: Any = None, costs: CostConfig | None = None) -> RunResult:
    _check_span(pp, span)
    pol = pat.PatternPolicy(cand, flags[cand.condition], span.start, span.end,
                            pp.inputs.valid)
    return run_policy(pol, md if md is not None else pp.md, pp.spec, span.start, span.end,
                      valid=pp.inputs.valid, costs=costs or pp.costs,
                      swap_ref_price=pp.swap_ref_price)


def bench_bars(bench: dict[str, Any], did: str) -> dict[str, float]:
    """Best active benchmark Sharpe on VALIDATION and buy-and-hold walk-forward Sharpe
    from the M3 benchmark report of the same data (fail closed)."""
    if bench.get("data_id") != did:
        raise _fail(f"benchmark report is for data {bench.get('data_id')}, not {did}")
    if bench.get("sealed_test_used") is not False:
        raise _fail("benchmark report says the sealed test was used: refused")
    b = bench["benchmarks"]
    best = bench["best_active_benchmark_validation"]
    bh = b["buy_hold"]
    return {"best_active": best,
            "best_active_sharpe": float(
                b[best]["variants"][b[best]["selected"]]["validation"]["sharpe"]),
            "buy_hold_wf_sharpe": float(
                bh["variants"][bh["selected"]]["walk_forward"]["sharpe_all_folds"])}


def screen(val: dict[str, Any], g6_net: float, dsr: float | None, *, trials: int,
           best_bench_sharpe: float, th: gates.GateThresholds) -> dict[str, Any]:
    floor = gates.required_sharpe(th, trials)
    checks = {
        f"sharpe_at_least_{floor:.1f}": val["sharpe"] >= floor,
        "sharpe_at_least_best_benchmark": val["sharpe"] >= best_bench_sharpe,
        "net_profit_positive": val["net_profit"] > 0,
        "g6_stress_net_positive": g6_net > 0,
        f"trades_at_least_{th.g5_min_trades}": val["trades"] >= th.g5_min_trades,
        f"dsr_at_least_{DSR_MIN}": dsr is not None and dsr >= DSR_MIN,
    }
    return {"passed": all(checks.values()), "checks": checks, "sharpe_floor": floor}


# ----- step 3: walk-forward of the method ----------------------------------------------
def method_walk_forward(pp: Any, d: pat.PatternData, flags: dict[str, np.ndarray],
                        cm: CostModel, *, cfg: FinderConfig, buy_hold_wf: float,
                        th: gates.GateThresholds) -> dict[str, Any]:
    """On each fold: scan the fold's train window, trade its best candidate on the fold's
    validation window. A fold with no eligible candidate stays flat (not profitable)."""
    folds, daily = [], []
    for f in pp.folds:
        need = math.ceil(cfg.min_train_events * f.train.rows / pp.splits.train.rows)
        sc = scan(d, flags, cm, f.train, valid=pp.inputs.valid,
                  cfg=FinderConfig(**{**asdict(cfg), "top_k": 1}), min_events=need)
        if not sc["selected"]:
            folds.append({"fold": f.number, "selected": None, "net_profit": 0.0,
                          "sharpe": 0.0, "trades": 0})
            continue
        cand = pat.Candidate.from_name(sc["selected"][0])
        run = _run(pp, flags, cand, f.validation)
        m = run_metrics(run)
        folds.append({"fold": f.number, "selected": cand.name, "net_profit": m["net_profit"],
                      "sharpe": m["sharpe"], "trades": m["trades"]})
        daily.append(daily_returns(run))
    wf = sharpe(pd.concat(daily)) if daily else 0.0
    share = sum(x["net_profit"] > 0 for x in folds) / len(folds)
    checks = {"wf_sharpe_positive": wf > 0, "g3_beats_buy_and_hold": wf > buy_hold_wf,
              "g7_profitable_folds": share >= th.g7_min_profitable_folds}
    return {"folds": folds, "wf_sharpe": wf, "buy_hold_wf_sharpe": buy_hold_wf,
            "profitable_folds": share, "checks": checks, "passed": all(checks.values())}


def _validate(pp: Any, flags: dict[str, np.ndarray], selected: list[pat.Candidate], *,
              report: dict[str, Any], trial_log: TrialLog, bb: dict[str, float],
              th: gates.GateThresholds) -> int:
    """Step 2: each selected candidate on VALIDATION (one trial each), then the screen.
    Returns the trial count after logging."""
    runs: dict[str, RunResult] = {}
    for c in selected:
        run = _run(pp, flags, c, pp.splits.validation)
        runs[c.name] = run
        val = _summary(run_metrics(run))
        trial_log.add(TRIAL_KIND, c.name, c.params(), pp.did, split="validation",
                      metrics=val)
        report["validation"][c.name] = {"params": c.params(), "validation": val}
    n = trial_log.count()
    var = daily_sharpe_variance(trial_log.read())
    g6_costs = stressed_costs(pp.costs, G6_CASE)
    g6_md = prepare_market_data(pp.bars, pp.spec, g6_costs, profile_points=pp.profile)
    for c in selected:
        e = report["validation"][c.name]
        g6 = run_metrics(_run(pp, flags, c, pp.splits.validation, md=g6_md, costs=g6_costs))
        e["g6_stress"] = {"case": G6_CASE.name, "net_profit": g6["net_profit"],
                          "sharpe": g6["sharpe"]}
        e["dsr"] = deflated_sharpe(daily_returns(runs[c.name]).to_numpy(), n, var)["dsr"]
        e["screen"] = screen(e["validation"], g6["net_profit"], e["dsr"], trials=n,
                             best_bench_sharpe=bb["best_active_sharpe"], th=th)
    return n


# ----- the whole run -------------------------------------------------------------------
def find_patterns(bars: pd.DataFrame, spec: SymbolSpec, out_dir: Path, *,
                  trial_log: TrialLog, bench: dict[str, Any],
                  costs: CostConfig | None = None, report_cfg: ReportConfig | None = None,
                  cfg: FinderConfig | None = None, profile_points: pd.Series | None = None,
                  source: str = "", th: gates.GateThresholds | None = None
                  ) -> dict[str, Any]:
    costs = costs or default_costs(spec)
    cfg = cfg or FinderConfig()
    th = th or gates.GateThresholds()
    pp = prepare_research_data(bars, spec, costs, report_cfg or ReportConfig(),
                               profile_points)
    bb = bench_bars(bench, pp.did)
    d = pat.pattern_data(pp.bars)
    flags = pat.all_conditions(d)
    logger.info("pattern scan on TRAIN: %d candidates", len(pat.all_candidates()))
    cm = cost_model(pp.md, spec, pp.costs)
    train_scan = scan(d, flags, cm, pp.splits.train, valid=pp.inputs.valid, cfg=cfg,
                      min_events=cfg.min_train_events)
    selected = [pat.Candidate.from_name(n) for n in train_scan["selected"]]
    report: dict[str, Any] = {
        "finder_version": FINDER_VERSION, "kind": "pattern_finder",
        "created_utc": datetime.now(UTC).isoformat(), "source": source,
        "data_id": pp.did, "bars": len(pp.bars),
        "library_version": pat.LIBRARY_VERSION, "library_hash": pat.library_hash(),
        "conditions": len(pat.LIBRARY), "candidates": len(pat.all_candidates()),
        "config": asdict(cfg), "costs": asdict(pp.costs),
        "splits": pp.splits.to_dict(), "sealed_test_used": False,
        "benchmarks": bb, "train_scan": train_scan, "validation": {},
        "walk_forward": None, "finalists": [], "status": "",
    }
    new = {trial_id(TRIAL_KIND, c.name, c.params(), pp.did) for c in selected} - \
        trial_log.ids()
    have = trial_log.count()
    report["trials_before"] = have
    if not selected:
        report["status"] = "no candidate survived the TRAIN scan: " + gates.NO_EDGE
        report["trials_after"] = have
        return _finish(report, out_dir)
    if have + len(new) > th.trial_budget:
        report["status"] = (f"budget: {have} trials logged; the {len(new)} new VALIDATION "
                            f"tests would go over the budget of {th.trial_budget}. Going "
                            "over it needs an owner decision (RESEARCH_PROTOCOL §8)")
        report["trials_after"] = have
        logger.error(report["status"])
        return _finish(report, out_dir)
    n = _validate(pp, flags, selected, report=report, trial_log=trial_log, bb=bb, th=th)
    report["trials_after"] = n
    passed = [c for c in selected if report["validation"][c.name]["screen"]["passed"]]
    if not passed:
        report["status"] = "no candidate passed the VALIDATION screen: " + gates.NO_EDGE
        return _finish(report, out_dir)
    logger.info("%d candidate(s) passed the screen: walk-forward of the method",
                len(passed))
    wf = method_walk_forward(pp, d, flags, cm, cfg=cfg,
                             buy_hold_wf=bb["buy_hold_wf_sharpe"], th=th)
    report["walk_forward"] = wf
    if not wf["passed"]:
        report["status"] = "the walk-forward of the method failed: " + gates.NO_EDGE
        return _finish(report, out_dir)
    report["finalists"] = [c.name for c in passed]
    report["status"] = ("FINALIST: the sealed test stays closed until the owner decides")
    rules = {"library_version": pat.LIBRARY_VERSION, "library_hash": pat.library_hash(),
             "data_id": pp.did, "sealed_test_used": False,
             "rules": [{"name": c.name, **c.params(),
                        "family": pat.family_of(c.condition)} for c in passed]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RULES_FILE).write_text(json.dumps(rules, indent=2), encoding="utf-8")
    return _finish(report, out_dir)


def _f(x: Any, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


def report_lines(r: dict[str, Any], top: int = 30) -> list[str]:
    sp, sc = r["splits"], r["train_scan"]
    lines = [
        "# Chart pattern finder (M5d)", "",
        f"- Data: `{r['source']}` id `{r['data_id']}`, {r['bars']} H1 bars",
        f"- Library v{r['library_version']} hash `{r['library_hash']}`: "
        f"{r['conditions']} conditions, {r['candidates']} candidates",
        f"- TRAIN {sp['train']['first_day']}..{sp['train']['last_day']}, VALIDATION "
        f"{sp['validation']['first_day']}..{sp['validation']['last_day']}, SEALED TEST "
        f"{sp['test']['first_day']}..{sp['test']['last_day']} (**not used**)",
        f"- TRAIN scan: {sc['eligible']} eligible (min {sc['min_events']} trades, "
        f"BH FDR {r['config']['fdr_q']}, all {r['config']['train_parts']} parts > 0); "
        f"{len(sc['selected'])} sent to VALIDATION",
        f"- Trials: {r['trials_before']} before, {r['trials_after']} after",
        f"- **Result: {r['status']}**", "",
        f"## TRAIN scan (top {top} by t-value)", "",
        "| Candidate | Family | Trades | Mean (ATR) | t | Parts > 0 | Eligible |",
        "|---|---|---:|---:|---:|---|---|"]
    for x in sc["rows"][:top]:
        parts = " ".join(f"{m:+.2f}" for m in x["parts_mean_atr"])
        flag = "yes" if x["eligible"] else ("copy" if "near_copy_of" in x else "no")
        lines.append(f"| {x['candidate']} | {x['family']} | {x['events']} | "
                     f"{x['mean_atr']:+.3f} | {x['t']:.2f} | {parts} | {flag} |")
    if r["validation"]:
        lines += ["", "## VALIDATION (each is one trial)", "",
                  "| Candidate | Net USD | Sharpe | Max DD | Trades | G6 net | DSR | Screen |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for name, e in r["validation"].items():
            v = e["validation"]
            lines.append(f"| {name} | {v['net_profit']:,.2f} | {v['sharpe']:.2f} | "
                         f"{v['max_drawdown']:.2%} | {v['trades']} | "
                         f"{e['g6_stress']['net_profit']:,.2f} | {_f(e['dsr'], '.3f')} | "
                         f"{'pass' if e['screen']['passed'] else 'fail'} |")
        b = r["benchmarks"]
        lines += ["", f"Best active benchmark on VALIDATION: {b['best_active']} "
                  f"(Sharpe {b['best_active_sharpe']:.2f})."]
    wf = r["walk_forward"]
    if wf:
        lines += ["", "## Walk-forward of the method", "",
                  f"Sharpe {wf['wf_sharpe']:.2f} (buy-and-hold {wf['buy_hold_wf_sharpe']:.2f}), "
                  f"profitable folds {wf['profitable_folds']:.0%}: "
                  f"{'pass' if wf['passed'] else 'fail'}", "",
                  "| Fold | Best TRAIN candidate | Net USD | Trades |", "|---:|---|---:|---:|"]
        for f in wf["folds"]:
            lines.append(f"| {f['fold']} | {f['selected'] or '— (none)'} | "
                         f"{f['net_profit']:,.2f} | {f['trades']} |")
    return lines


def _finish(report: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / REPORT_JSON).write_text(json.dumps(report, indent=2, default=str),
                                       encoding="utf-8")
    (out_dir / REPORT_MD).write_text("\n".join(report_lines(report)) + "\n",
                                     encoding="utf-8")
    logger.info("pattern finder: %s", report["status"])
    return report
