"""The slow-timeframe benchmark report (D-111): the pre-registered H4 and D1 rules on
TRAIN, VALIDATION and the walk-forward folds, plus the G6 cost stress on VALIDATION.

The same bars, inputs, splits, folds, costs and simulator as the M3 benchmark report
(``report.prepare_research_data``). **The sealed test is never run here**: every span
ends at or before the end of VALIDATION, and a check raises if not.

The "promise" screen is fixed before any result (D-111). The best variant of each
active family (by validation Sharpe) shows promise only if all are true:

- validation Sharpe >= 0.7 (the G2 floor),
- walk-forward Sharpe (all folds joined) > 0 **and** > the slow buy-and-hold control of
  the same timeframe (G3),
- at least 60% of the walk-forward folds are profitable (G7),
- the G6 cost stress (spread x1.5, +10 points slippage) on validation is profitable.

``swap_pct=True`` (D-151, owner OK 2026-12-16): the overnight swap is a constant share of
the price instead of today's points in every year. These are new trials (kind
``benchmark_slow_pct``, own budget of 48) and the screen is stricter: the Sharpe floor
follows the number of logged trials (``gates.required_sharpe``) and the Deflated Sharpe
Ratio must be >= 0.95.

Trades are counted too: gate G5 needs >= 100 trades on the sealed test.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.benchmarks.registry import Variant
from ai_trader.benchmarks.slow import (
    SLOW_ACCOUNT,
    SLOW_CONTROLS,
    SLOW_FAMILIES,
    HigherFrame,
    higher_frames,
    slow_policy,
)
from ai_trader.environments.market_data import CostConfig, default_costs, prepare_market_data
from ai_trader.environments.specs import SymbolSpec
from ai_trader.evaluation import chart, gates
from ai_trader.evaluation.metrics import (
    daily_returns,
    deflated_sharpe,
    equity_series,
    run_metrics,
    sharpe,
)
from ai_trader.evaluation.report import (
    ReportConfig,
    ReportError,
    _summary,
    prepare_research_data,
)
from ai_trader.evaluation.runner import run_policy
from ai_trader.evaluation.splits import Span
from ai_trader.evaluation.stress import G6_CASE, stressed_costs
from ai_trader.evaluation.trials import TrialLog, daily_sharpe_variance, trial_id
from ai_trader.risk.sizing import atr as h1_atr

logger = logging.getLogger(__name__)

SLOW_REPORT_VERSION = 1
TRIAL_KIND = "benchmark_slow"
PCT_TRIAL_KIND = "benchmark_slow_pct"
PCT_BUDGET = 48
DSR_MIN = 0.95
PROMISE_MIN_VAL_SHARPE = 0.7
PROMISE_MIN_PROFITABLE_FOLDS = 0.60
G5_MIN_TRADES = 100


def _fail(msg: str) -> ReportError:
    logger.error(msg)
    return ReportError(msg)


def _check_span(pp: Any, span: Span) -> None:
    if span.end > pp.splits.test.start:
        raise _fail(f"span {span.name} reaches the sealed test: refused")


def _run(pp: Any, frames: dict[str, HigherFrame], v: Variant, span: Span, *,
         md: Any = None, costs: CostConfig | None = None,
         swap_ref: float | None = None) -> Any:
    _check_span(pp, span)
    tf = v.p()["tf"]
    return run_policy(slow_policy(v, frames), md if md is not None else pp.md, pp.spec,
                      span.start, span.end, valid=pp.inputs.valid, account=SLOW_ACCOUNT,
                      costs=costs or pp.costs, stop_atr=frames[tf].stop_atr(),
                      swap_ref_price=swap_ref)


def _run_variant(pp: Any, frames: dict[str, HigherFrame], v: Variant,
                 swap_ref: float | None = None) -> tuple[dict[str, Any], pd.Series]:
    entry: dict[str, Any] = {"params": v.p()}
    entry["train"] = _summary(run_metrics(_run(pp, frames, v, pp.splits.train,
                                                     swap_ref=swap_ref)))
    val = _run(pp, frames, v, pp.splits.validation, swap_ref=swap_ref)
    vm = run_metrics(val, pp.regimes)
    entry["validation"] = _summary(vm)
    entry["validation_by_regime"] = vm["by_regime"]
    fold_out, fold_daily = [], []
    for f in pp.folds:
        fr = _run(pp, frames, v, f.validation, swap_ref=swap_ref)
        fold_out.append({"fold": f.number, **_summary(run_metrics(fr))})
        fold_daily.append(daily_returns(fr))
    entry["folds"] = fold_out
    entry["walk_forward"] = {
        "sharpe_all_folds": sharpe(pd.concat(fold_daily)),
        "profitable_folds": sum(f["net_profit"] > 0 for f in fold_out) / len(pp.folds),
        "trades_all_folds": sum(f["trades"] for f in fold_out),
    }
    return entry, equity_series(val)


def _g6(pp: Any, frames: dict[str, HigherFrame], v: Variant,
        swap_ref: float | None = None) -> dict[str, Any]:
    costs = stressed_costs(pp.costs, G6_CASE)
    md = prepare_market_data(pp.bars, pp.spec, costs, profile_points=pp.profile)
    m = run_metrics(_run(pp, frames, v, pp.splits.validation, md=md, costs=costs,
                         swap_ref=swap_ref))
    return {"case": G6_CASE.name, "net_profit": m["net_profit"], "sharpe": m["sharpe"],
            "trades": m["trades"]}


def spread_share(pp: Any, frames: dict[str, HigherFrame]) -> dict[str, float]:
    """Median cost spread / ATR(14) on VALIDATION rows, per timeframe (D-109 measure)."""
    s, e = pp.splits.validation.start, pp.splits.validation.end
    spread = np.asarray(pp.md.spread_points, float)[s:e] * pp.spec.point
    out = {}
    a1 = h1_atr(pp.md.high, pp.md.low, pp.md.close, 14)[s:e]
    out["H1"] = float(np.nanmedian(spread / a1))
    for tf, hf in frames.items():
        out[tf] = float(np.nanmedian(spread / hf.stop_atr()[s:e]))
    return out


def _screen(entry: dict[str, Any], g6: dict[str, Any], control_wf: float) -> dict[str, Any]:
    v, wf = entry["validation"], entry["walk_forward"]
    checks = {
        "val_sharpe_ge_0.7": v["sharpe"] >= PROMISE_MIN_VAL_SHARPE,
        "wf_sharpe_gt_0": wf["sharpe_all_folds"] > 0,
        "wf_sharpe_gt_buy_hold": wf["sharpe_all_folds"] > control_wf,
        "wf_profitable_folds_ge_60pct": wf["profitable_folds"] >= PROMISE_MIN_PROFITABLE_FOLDS,
        "g6_stress_val_net_gt_0": g6["net_profit"] > 0,
    }
    return {"checks": checks, "promise": all(checks.values())}


def _tighten(screen: dict[str, Any], val_sharpe: float, dsr: float, trials: int) -> None:
    """The extra checks of a ``swap_pct`` run: they can only turn a pass into a fail."""
    floor = gates.required_sharpe(gates.GateThresholds(), trials)
    screen["checks"][f"val_sharpe_ge_{floor:.1f}"] = val_sharpe >= floor - 1e-9
    screen["checks"][f"dsr_ge_{DSR_MIN}"] = dsr >= DSR_MIN
    screen["dsr"] = dsr
    screen["promise"] = all(screen["checks"].values())


def _check_pct_budget(log: TrialLog, did: str) -> None:
    """Refuse before anything runs if the new trials would go over the owner's 48."""
    ids = {trial_id(PCT_TRIAL_KIND, v.name, v.p(), did)
           for vs in SLOW_FAMILIES.values() for v in vs}
    used = {r["trial_id"] for r in log.read() if r.get("kind") == PCT_TRIAL_KIND}
    if len(used | ids) > PCT_BUDGET:
        raise _fail(f"{len(used)} {PCT_TRIAL_KIND} trials logged; this run would go over "
                    f"the budget of {PCT_BUDGET} (D-151). An owner decision is needed")


def build_slow_report(bars: pd.DataFrame, spec: SymbolSpec, out_dir: Path, *,
                      costs: CostConfig | None = None, cfg: ReportConfig | None = None,
                      trial_log: TrialLog | None = None, source: str = "",
                      profile_points: pd.Series | None = None,
                      profile_source: str = "", swap_pct: bool = False) -> dict[str, Any]:
    costs = costs or default_costs(spec)
    cfg = cfg or ReportConfig()
    pp = prepare_research_data(bars, spec, costs, cfg, profile_points)
    if swap_pct and trial_log is not None:
        _check_pct_budget(trial_log, pp.did)
    # Last price of the snapshot: the swap specs were read within days of it. It only
    # scales a cost, it is not a signal.
    swap_ref = float(pp.bars["close"].iloc[-1]) if swap_pct else None
    kind = PCT_TRIAL_KIND if swap_pct else TRIAL_KIND
    frames = higher_frames(pp.bars)
    results: dict[str, Any] = {}
    curves: dict[str, pd.Series] = {}
    for family, variants in {**SLOW_CONTROLS, **SLOW_FAMILIES}.items():
        fam: dict[str, Any] = {"variants": {}}
        fam_curves = {}
        for v in variants:
            fam["variants"][v.name], fam_curves[v.name] = _run_variant(
                pp, frames, v, swap_ref)
            if trial_log is not None and family in SLOW_FAMILIES:
                trial_log.add(kind, v.name, v.p(), pp.did, split="validation",
                              metrics=fam["variants"][v.name]["validation"])
        fam["selected"] = max(fam["variants"].items(),
                              key=lambda kv: kv[1]["validation"]["sharpe"])[0]
        fam["selection_rule"] = "best validation Sharpe"
        sel = next(v for v in variants if v.name == fam["selected"])
        fam["g6_stress_validation"] = _g6(pp, frames, sel, swap_ref)
        results[family] = fam
        curves[family] = fam_curves[fam["selected"]]
    for family in SLOW_FAMILIES:
        fam = results[family]
        tf = fam["variants"][fam["selected"]]["params"]["tf"]
        ctrl = results[f"slow_buy_hold_{tf.lower()}"]
        ctrl_wf = ctrl["variants"][ctrl["selected"]]["walk_forward"]["sharpe_all_folds"]
        fam["screen"] = _screen(fam["variants"][fam["selected"]],
                                fam["g6_stress_validation"], ctrl_wf)
        if swap_pct:
            sel = next(v for v in SLOW_FAMILIES[family] if v.name == fam["selected"])
            run = _run(pp, frames, sel, pp.splits.validation, swap_ref=swap_ref)
            records = trial_log.read() if trial_log is not None else []
            n = trial_log.count() if trial_log is not None else len(SLOW_FAMILIES)
            dsr = deflated_sharpe(daily_returns(run).to_numpy(), n,
                                  daily_sharpe_variance(records))["dsr"]
            _tighten(fam["screen"], fam["variants"][fam["selected"]]["validation"]["sharpe"],
                     dsr, n)
    val_days = len(np.unique(pd.DatetimeIndex(
        pp.bars["time_utc"].iloc[pp.splits.validation.start:pp.splits.validation.end]).date))
    test_days = len(np.unique(pd.DatetimeIndex(
        pp.bars["time_utc"].iloc[pp.splits.test.start:pp.splits.test.end]).date))
    c = pp.bars["close"].to_numpy(float)
    vs, ve = pp.splits.validation.start, pp.splits.validation.end
    times = pp.bars["time_utc"]
    report = {
        "report_version": SLOW_REPORT_VERSION, "kind": "slow_timeframe_benchmarks",
        "swap_model": "pct_of_price" if swap_pct else "fixed_points",
        "swap_ref_price": swap_ref,
        "created_utc": datetime.now(UTC).isoformat(),
        "source": source, "data_id": pp.did, "bars": len(pp.bars),
        "first_bar_utc": str(times.iloc[0]), "last_bar_utc": str(times.iloc[-1]),
        "warmup_rows": pp.inputs.first_valid_row,
        "config": asdict(cfg), "costs": asdict(costs), "account": asdict(SLOW_ACCOUNT),
        "spread_profile": profile_source or None,
        "splits": pp.splits.to_dict(), "sealed_test_used": False,
        "folds": [{"fold": f.number, "train": asdict(f.train),
                   "validation": asdict(f.validation)} for f in pp.folds],
        "spread_share_of_atr_validation": spread_share(pp, frames),
        "calendar_days": {"validation": val_days, "sealed_test": test_days},
        "benchmarks": results,
        "any_promise": any(results[f]["screen"]["promise"] for f in SLOW_FAMILIES),
        "price_validation_return": float(c[ve - 1] / c[vs] - 1.0),
        "trials_logged": trial_log.count() if trial_log is not None else None,
    }
    write_slow_report(report, curves, out_dir)
    return report


def _md(report: dict[str, Any]) -> list[str]:
    lines = ["| Family | Selected | Val net | Val Sharpe | Val max DD | Val trades | "
             "WF Sharpe | WF profitable folds | G6 val net | Promise |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for family, fam in report["benchmarks"].items():
        e = fam["variants"][fam["selected"]]
        v, wf = e["validation"], e["walk_forward"]
        promise = fam.get("screen", {}).get("promise")
        ptxt = "control" if promise is None else ("yes" if promise else "no")
        lines.append(f"| {family} | {fam['selected']} | {v['net_profit']:,.2f} | "
                     f"{v['sharpe']:.2f} | {v['max_drawdown']:.2%} | {v['trades']} | "
                     f"{wf['sharpe_all_folds']:.2f} | {wf['profitable_folds']:.0%} | "
                     f"{fam['g6_stress_validation']['net_profit']:,.2f} | {ptxt} |")
    lines += ["", "All variants:", "",
              "| Variant | Val Sharpe | Val net | Val trades | WF Sharpe | WF profitable |",
              "|---|---:|---:|---:|---:|---:|"]
    for fam in report["benchmarks"].values():
        for name, e in fam["variants"].items():
            lines.append(f"| {name} | {e['validation']['sharpe']:.2f} | "
                         f"{e['validation']['net_profit']:,.2f} | "
                         f"{e['validation']['trades']} | "
                         f"{e['walk_forward']['sharpe_all_folds']:.2f} | "
                         f"{e['walk_forward']['profitable_folds']:.0%} |")
    return lines


def write_slow_report(report: dict[str, Any], curves: dict[str, pd.Series],
                      out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "slow_report.json").write_text(json.dumps(report, indent=2, default=str),
                                              encoding="utf-8")
    pd.DataFrame(curves).to_csv(out_dir / "slow_equity_validation.csv")
    (out_dir / "slow_equity_validation.svg").write_text(
        chart.equity_svg(curves, "Equity on VALIDATION, slow rules (USD)"), encoding="utf-8")
    sp = report["splits"]
    share = ", ".join(f"{k} {v:.1%}" for k, v in
                      report["spread_share_of_atr_validation"].items())
    md = [
        "# Slow-timeframe benchmark report (H4 / D1, D-111)", "",
        f"- Data: `{report['source']}` id `{report['data_id']}`, {report['bars']} H1 bars",
        f"- Overnight swap model: {report['swap_model']}",
        f"- Simulated start: {report['account']['initial_balance']:,.0f} USD, 0.25% risk "
        "per trade, stop 3 x ATR(14) of the decision timeframe",
        f"- TRAIN {sp['train']['first_day']}..{sp['train']['last_day']}, VALIDATION "
        f"{sp['validation']['first_day']}..{sp['validation']['last_day']}, SEALED TEST "
        f"{sp['test']['first_day']}..{sp['test']['last_day']} (**not used**)",
        f"- Walk-forward folds: {len(report['folds'])}; trials logged: "
        f"{report['trials_logged']}",
        f"- Cost spread / ATR(14) on validation (median): {share}",
        f"- Price change on validation: {report['price_validation_return']:.1%}",
        f"- **Any family shows promise: {'YES' if report['any_promise'] else 'NO'}**",
        "", *_md(report), "",
    ]
    (out_dir / "slow_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
