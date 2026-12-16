"""M5h: the fixed rules on small gold charts, M1 / M5 / M15 / M30 (D-154..D-157).

Nothing new is tuned. The rules, stops, holds and levels of the H1 tests are used as they
are, counted in bars of the small chart; the big trend is still H4.

- **Managed setups** (``benchmarks.managed.plan()``, 24 per chart): one trial each.
- **Patterns** (``benchmarks.patterns``, 558 per chart): scanned on TRAIN only; at most
  ``PATTERN_TOP_K`` per chart go to VALIDATION, one trial each.

Same calendar days as the gold H1 tests: the split and fold dates come from the M3
benchmark report. **The sealed period is not in the data at all**: bars after the last
VALIDATION day are refused.

Costs: the same as H1 (bar spread x uplift with the hourly profile floor, 5 points
slippage per fill), and the overnight swap as a share of the price (D-151).

Screen (all needed): Sharpe >= the floor for the total number of logged trials and >= the
best active H1 benchmark, net > 0, G6 cost stress net > 0, >= 100 trades, Deflated Sharpe
Ratio >= 0.95. The DSR counts every trial. Its spread of trial Sharpes comes from the
trials logged **before** M5h: costs alone can give small charts hugely negative Sharpes,
and these would make the DSR meaningless. Then the walk-forward (G3, G7). A setup with
net <= 0 on VALIDATION has already failed, so its stress, TRAIN and walk-forward runs are
left out to save time.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.benchmarks import managed as mg
from ai_trader.benchmarks import patterns as pat
from ai_trader.benchmarks.rules import ArrayPolicy
from ai_trader.data.bars import timeframe_delta
from ai_trader.data.intraday import INTRADAY_TIMEFRAMES
from ai_trader.environments.market_data import (
    CostConfig,
    MarketData,
    cost_spread_points,
    default_costs,
    prepare_market_data,
)
from ai_trader.environments.specs import SymbolSpec
from ai_trader.evaluation import gates
from ai_trader.evaluation import pattern_finder as pf
from ai_trader.evaluation.managed_report import trade_stats
from ai_trader.evaluation.metrics import daily_returns, deflated_sharpe, run_metrics, sharpe
from ai_trader.evaluation.report import ReportError, _summary, data_id
from ai_trader.evaluation.runner import RunResult, run_policy
from ai_trader.evaluation.splits import Fold, Span, Splits, trading_days
from ai_trader.evaluation.stress import G6_CASE, stressed_costs
from ai_trader.evaluation.trials import TrialLog, daily_sharpe_variance, trial_id
from ai_trader.features import context as ctxf
from ai_trader.features.indicators import simple_atr
from ai_trader.features.structure import ATR_PERIOD, StructureEvents, structure_events

logger = logging.getLogger(__name__)

REPORT_VERSION = 1
KIND_PREFIX = "m5h_"
MANAGED_KIND = KIND_PREFIX + "managed"
PATTERN_KIND = KIND_PREFIX + "pattern"
PATTERN_TOP_K = 5
BUDGET = len(INTRADAY_TIMEFRAMES) * (24 + PATTERN_TOP_K)  # 116
SWING_K = 3
REPORT_JSON = "intraday_report.json"
REPORT_MD = "intraday_report.md"


def _fail(msg: str) -> ReportError:
    logger.error(msg)
    return ReportError(msg)


@dataclass
class ChartPrep:
    """One chart's data. The field names match ``report._Prep`` (the pattern finder's
    functions read them)."""

    timeframe: str
    bars: pd.DataFrame
    spec: SymbolSpec
    costs: CostConfig
    inputs: Any  # only ``valid`` (bool per row)
    md: MarketData
    splits: Splits
    folds: list[Fold]
    did: str
    profile: pd.Series | None
    swap_ref_price: float
    events: StructureEvents
    h4_trend: np.ndarray


def _days_span(days: np.ndarray, d: dict[str, Any]) -> Span:
    """The rows of the calendar days ``first_day .. last_day``."""
    a = int(np.searchsorted(days, np.datetime64(d["first_day"]), side="left"))
    b = int(np.searchsorted(days, np.datetime64(d["last_day"]), side="right"))
    if b - a < 2:
        raise _fail(f"no bars for {d['name']} {d['first_day']}..{d['last_day']}")
    return Span(str(d["name"]), a, b, str(d["first_day"]), str(d["last_day"]))


def spans_from_bench(times: pd.Series, bench: dict[str, Any]) -> tuple[Splits, list[Fold]]:
    """The H1 report's calendar splits and folds on these bars. Fails if any bar is later
    than VALIDATION (sealed data must not be loaded) or TRAIN is not covered."""
    if bench.get("sealed_test_used") is not False:
        raise _fail("benchmark report says the sealed test was used: refused")
    sp = bench["splits"]
    days = trading_days(times)
    if days[-1] > np.datetime64(sp["validation"]["last_day"]):
        raise _fail("bars after the last VALIDATION day are loaded: refused (sealed data)")
    if days[0] > np.datetime64(sp["train"]["first_day"]):
        raise _fail("the bars start after the first TRAIN day")
    n = len(days)
    empty = Span("test (not loaded)", n, n, str(sp["test"]["first_day"]),
                 str(sp["test"]["last_day"]))
    splits = Splits(_days_span(days, sp["train"]), _days_span(days, sp["validation"]),
                    empty, int(sp["embargo_days"]))
    folds = [Fold(int(f["fold"]), _days_span(days, f["train"]),
                  _days_span(days, f["validation"])) for f in bench["folds"]]
    return splits, folds


def prepare_chart(bars: pd.DataFrame, timeframe: str, spec: SymbolSpec,
                  bench: dict[str, Any], *, swap_ref_price: float,
                  costs: CostConfig | None = None,
                  profile: pd.Series | None = None) -> ChartPrep:
    bars = bars.reset_index(drop=True)
    costs = costs or default_costs(spec)
    splits, folds = spans_from_bench(bars["time_utc"], bench)
    h, lo, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    hb = ctxf.higher_bars(bars, "H4")
    idx = ctxf.last_complete_bin(bars, hb, "H4", pd.Timedelta(timeframe_delta(timeframe)))
    ev4 = structure_events(hb["high"].to_numpy(float), hb["low"].to_numpy(float),
                           hb["close"].to_numpy(float), SWING_K)
    h4 = ctxf.align(ev4.trend, idx)
    valid = np.isfinite(simple_atr(h, lo, c, ATR_PERIOD)) & np.isfinite(h4)
    return ChartPrep(
        timeframe=timeframe, bars=bars, spec=spec, costs=costs,
        inputs=SimpleNamespace(valid=valid),
        md=prepare_market_data(bars, spec, costs, timeframe, profile),
        splits=splits, folds=folds, did=data_id(bars), profile=profile,
        swap_ref_price=swap_ref_price, events=structure_events(h, lo, c, SWING_K),
        h4_trend=np.nan_to_num(h4))


def stress_market(cp: ChartPrep) -> tuple[MarketData, CostConfig]:
    """The G6 market: only the cost spread changes, so the gaps are not worked out again."""
    costs = stressed_costs(cp.costs, G6_CASE)
    md = MarketData(**{**cp.md.__dict__, "spread_points": cost_spread_points(
        cp.bars, cp.spec.point, costs, cp.profile)})
    return md, costs


def pct_swap_cost_model(cp: ChartPrep) -> pf.CostModel:
    """The pattern scan's costs with the swap as a share of the price (D-151): each
    night counts ``close before the night / reference price``."""
    cm = pf.cost_model(cp.md, cp.spec, cp.costs)
    nights = np.diff(cm.rollovers, prepend=cm.rollovers[:1])
    before = np.concatenate([cp.md.close[:1], cp.md.close[:-1]])
    return pf.CostModel(cm.spread_points, np.cumsum(nights * before / cp.swap_ref_price),
                        cm.point, cm.slippage_points, cm.swap_long_points,
                        cm.swap_short_points)


Runner = Callable[..., RunResult]


def _walk_forward(cp: ChartPrep, run: Runner) -> dict[str, Any]:
    nets, daily, trades = [], [], 0
    for f in cp.folds:
        r = run(f.validation)
        nets.append(r.final_equity - r.initial_balance)
        trades += len(r.trades)
        daily.append(daily_returns(r))
    return {"fold_net_profits": nets, "sharpe_all_folds": sharpe(pd.concat(daily)),
            "profitable_folds": sum(x > 0 for x in nets) / len(nets),
            "trades_all_folds": trades}


def _entry(cp: ChartPrep, name: str, params: dict[str, Any], run: Runner,
           stress: tuple[MarketData, CostConfig], *, kind: str, extra: bool) -> dict[str, Any]:
    """VALIDATION, and (only when it made money) the G6 stress, TRAIN and the folds."""
    r = run(cp.splits.validation)
    val = _summary(run_metrics(r))
    out: dict[str, Any] = {
        "kind": kind, "name": f"{cp.timeframe}:{name}",
        "params": {**params, "timeframe": cp.timeframe, "swap_ref_price": cp.swap_ref_price},
        "validation": val, "trade_stats": trade_stats(r),
        "daily": daily_returns(r).to_numpy(),
        "g6_net_profit": None, "train": None, "walk_forward": None}
    if val["net_profit"] > 0:
        md, costs = stress
        s = run(cp.splits.validation, md=md, costs=costs)
        out["g6_net_profit"] = s.final_equity - s.initial_balance
        if extra:
            out["train"] = _summary(run_metrics(run(cp.splits.train)))
            out["walk_forward"] = _walk_forward(cp, run)
    return out


def run_chart(cp: ChartPrep, buy_hold_wf: float, *,
              finder: pf.FinderConfig | None = None) -> dict[str, Any]:
    """Every run of one chart. Writes nothing: the caller logs the trials."""
    th = gates.GateThresholds()
    stress = stress_market(cp)
    signals = mg.entry_signals(cp.events, cp.h4_trend)
    levels = (cp.events.swing_low, cp.events.swing_high)
    entries = []
    for s in mg.plan():
        def run(span: Span, *, md: MarketData | None = None,
                costs: CostConfig | None = None, s: mg.Setup = s) -> RunResult:
            return run_policy(ArrayPolicy(s.name, signals[s.entry]), md or cp.md, cp.spec,
                              span.start, span.end, valid=cp.inputs.valid,
                              costs=costs or cp.costs, management=mg.MANAGEMENTS[s.management],
                              stop_levels=levels, swap_ref_price=cp.swap_ref_price)
        entries.append(_entry(cp, s.name, s.params(), run, stress, kind=MANAGED_KIND,
                              extra=True))
        logger.info("%s %s done", cp.timeframe, s.name)
    cfg = finder or pf.FinderConfig(top_k=PATTERN_TOP_K)
    d = pat.pattern_data(cp.bars, cp.md.bar_length)
    flags = pat.all_conditions(d)
    cm = pct_swap_cost_model(cp)
    sc = pf.scan(d, flags, cm, cp.splits.train, valid=cp.inputs.valid, cfg=cfg,
                 min_events=cfg.min_train_events)
    made_money = False
    for name in sc["selected"]:
        cand = pat.Candidate.from_name(name)

        def prun(span: Span, *, md: MarketData | None = None,
                 costs: CostConfig | None = None, cand: pat.Candidate = cand) -> RunResult:
            return pf._run(cp, flags, cand, span, md=md, costs=costs)
        e = _entry(cp, name, cand.params(), prun, stress, kind=PATTERN_KIND, extra=False)
        made_money |= e["validation"]["net_profit"] > 0
        entries.append(e)
    method = pf.method_walk_forward(cp, d, flags, cm, cfg=cfg, buy_hold_wf=buy_hold_wf,
                                    th=th) if made_money else None
    sp = cp.splits.validation
    atr = simple_atr(cp.md.high, cp.md.low, cp.md.close, ATR_PERIOD)[sp.start:sp.end]
    cost = (cp.md.spread_points[sp.start:sp.end] + 2 * cp.costs.slippage_points) * \
        cp.spec.point
    sc["rows"] = sc["rows"][:20]
    return {"timeframe": cp.timeframe, "data_id": cp.did, "bars": len(cp.bars),
            "first_bar_utc": str(cp.md.open_utc[0]), "last_bar_utc": str(cp.md.open_utc[-1]),
            "cost_share_of_atr_validation": float(np.nanmedian(cost / atr)),
            "entries": entries, "pattern_scan": sc, "pattern_walk_forward": method}


def m5h_trials(log: TrialLog) -> set[str]:
    return {r["trial_id"] for r in log.read()
            if str(r.get("kind", "")).startswith(KIND_PREFIX)}


def _wf_checks(e: dict[str, Any], method: dict[str, Any] | None, buy_hold_wf: float,
               th: gates.GateThresholds) -> dict[str, bool]:
    if e["kind"] == PATTERN_KIND:
        return dict(method["checks"]) if method else {"method_walk_forward": False}
    wf = e["walk_forward"]
    if wf is None:
        return {"walk_forward": False}
    return {"wf_sharpe_positive": wf["sharpe_all_folds"] > 0,
            "g3_beats_buy_and_hold": wf["sharpe_all_folds"] > buy_hold_wf,
            "g7_profitable_folds": wf["profitable_folds"] >= th.g7_min_profitable_folds}


def build_intraday_report(charts: Iterable[dict[str, Any]], out_dir: Path, *,
                          trial_log: TrialLog, bench: dict[str, Any], source: str = "",
                          budget: int = BUDGET) -> dict[str, Any]:
    """Log every trial of ``charts`` (results of ``run_chart``), then screen them all with
    the final trial count. ``charts`` may be a generator (one finished chart at a time)."""
    th = gates.GateThresholds()
    bb = pf.bench_bars(bench, bench["data_id"])
    used = m5h_trials(trial_log)
    old = [r for r in trial_log.read()
           if not str(r.get("kind", "")).startswith(KIND_PREFIX)]
    var_old = daily_sharpe_variance(old)
    before = trial_log.count()
    results = []
    for ch in charts:
        ids = {trial_id(e["kind"], e["name"], e["params"], ch["data_id"])
               for e in ch["entries"]}
        if len(used | ids) > budget:
            raise _fail(f"M5h budget: {len(used | ids)} trials would go over {budget}")
        used |= ids
        for e in ch["entries"]:
            trial_log.add(e["kind"], e["name"], e["params"], ch["data_id"],
                          split="validation", metrics=e["validation"])
        results.append(ch)
    n = trial_log.count()
    var_all = daily_sharpe_variance(trial_log.read())
    finalists = []
    for ch in results:
        for e in ch["entries"]:
            daily = e.pop("daily")
            e["dsr"] = deflated_sharpe(daily, n, var_old)["dsr"]
            e["dsr_all_trials_variance_info"] = deflated_sharpe(daily, n, var_all)["dsr"]
            g6 = e["g6_net_profit"]
            e["screen"] = pf.screen(e["validation"], -math.inf if g6 is None else g6,
                                    e["dsr"], trials=n,
                                    best_bench_sharpe=bb["best_active_sharpe"], th=th)
            e["wf_checks"] = _wf_checks(e, ch["pattern_walk_forward"],
                                        bb["buy_hold_wf_sharpe"], th)
            e["finalist"] = e["screen"]["passed"] and all(e["wf_checks"].values())
            if e["finalist"]:
                finalists.append(e["name"])
    report = {
        "report_version": REPORT_VERSION, "kind": "m5h_intraday",
        "created_utc": datetime.now(UTC).isoformat(), "source": source,
        "plan_hash": mg.plan_hash(), "library_hash": pat.library_hash(),
        "pattern_top_k": PATTERN_TOP_K, "benchmarks": bb, "thresholds": asdict(th),
        "splits": bench["splits"], "sealed_test_used": False, "sealed_data_loaded": False,
        "budget": budget, "trials_before": before, "trials_after": n,
        "m5h_trials": len(m5h_trials(trial_log)), "sharpe_floor": gates.required_sharpe(th, n),
        "charts": results, "finalists": finalists,
        "status": ("FINALIST: see D-157 for the one final test" if finalists
                   else "nothing passed every check: " + gates.NO_EDGE)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / REPORT_JSON).write_text(json.dumps(report, indent=2, default=str),
                                       encoding="utf-8")
    (out_dir / REPORT_MD).write_text("\n".join(report_lines(report)) + "\n",
                                     encoding="utf-8")
    logger.info("M5h intraday report: %s", report["status"])
    return report


def _f(x: Any, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


def report_lines(r: dict[str, Any]) -> list[str]:
    lines = ["# M5h: fixed rules on small gold charts", "", f"- Data: {r['source']}",
             f"- Trials: {r['trials_before']} before, {r['trials_after']} after; M5h "
             f"{r['m5h_trials']} of {r['budget']}; Sharpe floor {r['sharpe_floor']:.1f}",
             "- Sealed data: not loaded, not used", f"- **Result: {r['status']}**", ""]
    for ch in r["charts"]:
        sc = ch["pattern_scan"]
        lines += [f"## {ch['timeframe']}", "",
                  f"{ch['bars']:,} bars, {ch['first_bar_utc']} to {ch['last_bar_utc']}. "
                  f"Median cost of one trade: {ch['cost_share_of_atr_validation']:.0%} of "
                  f"ATR(14). Patterns on TRAIN: {sc['eligible']} of {sc['candidates']} "
                  f"eligible, {len(sc['selected'])} tested.", "",
                  "| Setup | Net USD | Costs USD | Sharpe | Max DD | Trades | Avg R | "
                  "G6 net | DSR | TRAIN Sharpe | WF Sharpe | WF folds + | Pass |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for e in ch["entries"]:
            v, wf, tr = e["validation"], e["walk_forward"] or {}, e["train"] or {}
            lines.append(
                f"| {e['name'].replace('|', ' / ')} | {v['net_profit']:,.0f} | "
                f"{v['costs_total']:,.0f} | {v['sharpe']:.2f} | {v['max_drawdown']:.1%} | "
                f"{v['trades']} | {_f(e['trade_stats']['avg_r'], '+.2f')} | "
                f"{_f(e['g6_net_profit'], ',.0f')} | {_f(e['dsr'], '.3f')} | "
                f"{_f(tr.get('sharpe'), '.2f')} | {_f(wf.get('sharpe_all_folds'), '.2f')} | "
                f"{_f(wf.get('profitable_folds'), '.0%')} | "
                f"{'PASS' if e['finalist'] else 'no'} |")
        lines.append("")
    return lines
