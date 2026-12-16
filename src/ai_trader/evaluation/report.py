"""The benchmark report (plan §10, §11.5): every benchmark on TRAIN, VALIDATION and
the walk-forward folds, plus stress tests on VALIDATION.

**The sealed test is never run here.** Every span used ends at or before the end of
VALIDATION, and a check raises if not. Benchmarks are run on the sealed test only
once, together with the final candidate (M5).

Same bars + same config -> the same report (only ``created_utc`` differs).
"""

from __future__ import annotations

import hashlib
import json
import logging
import statistics
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.benchmarks.context import build_context
from ai_trader.benchmarks.registry import (
    ACTIVE_FAMILIES,
    CONTROL_FAMILIES,
    FAMILIES,
    Variant,
    make_policy,
)
from ai_trader.benchmarks.rules import ArrayPolicy
from ai_trader.environments.market_data import (
    CostConfig,
    default_costs,
    prepare_market_data,
)
from ai_trader.environments.specs import SymbolSpec
from ai_trader.evaluation import chart
from ai_trader.evaluation.metrics import daily_returns, equity_series, run_metrics, sharpe
from ai_trader.evaluation.runner import run_policy
from ai_trader.evaluation.splits import Span, make_splits, walk_forward_folds
from ai_trader.evaluation.stress import run_stress
from ai_trader.evaluation.trials import TrialLog
from ai_trader.features.builder import build_inputs

logger = logging.getLogger(__name__)

REPORT_VERSION = 1


class ReportError(RuntimeError):
    """Raised when the report would break the protocol (for example touch the test)."""


def _fail(msg: str) -> ReportError:
    logger.error(msg)
    return ReportError(msg)


@dataclass(frozen=True)
class ReportConfig:
    train_frac: float = 0.6
    val_frac: float = 0.2
    embargo_days: int = 10
    wf_train_days: int = 756
    wf_val_days: int = 126
    wf_step_days: int = 126
    swing_k: int = 3


def data_id(bars: pd.DataFrame) -> str:
    """Stable id of the bar table (rows, times and prices)."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(
        bars[["time_utc", "open", "high", "low", "close", "spread_points"]],
        index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _summary(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("net_profit", "net_return", "sharpe", "sortino", "calmar", "max_drawdown",
            "profit_factor", "trades", "win_rate_info_only", "exposure", "worst_month",
            "turnover_x_balance")
    return {k: m[k] for k in keys} | {"costs_total": m["costs"]["total"]}


def _regimes(inputs: pd.DataFrame) -> pd.DataFrame:
    vol = np.where(inputs["atr_ratio"].to_numpy() > 1.0, "high_vol", "low_vol")
    tr = inputs["d1_trend"].to_numpy()
    trend = np.where(tr > 0, "d1_up", np.where(tr < 0, "d1_down", "d1_none"))
    return pd.DataFrame({"volatility": vol, "d1_trend": trend})


@dataclass
class _Prep:
    bars: pd.DataFrame
    spec: SymbolSpec
    costs: CostConfig
    inputs: Any
    ctx: Any
    md: Any
    splits: Any
    folds: list[Any]
    embargo_rows: int
    regimes: pd.DataFrame
    did: str
    profile: pd.Series | None = None
    swap_ref_price: float | None = None  # D-151; None: swap in fixed points


def _prepare(bars: pd.DataFrame, spec: SymbolSpec, costs: CostConfig,
             cfg: ReportConfig, profile: pd.Series | None = None) -> _Prep:
    bars = bars.reset_index(drop=True)
    inputs = build_inputs(bars, spec.point, costs, swing_k=cfg.swing_k,
                          profile_points=profile)
    times = bars["time_utc"]
    splits = make_splits(times, cfg.train_frac, cfg.val_frac, cfg.embargo_days,
                         first_row=inputs.first_valid_row)
    folds = walk_forward_folds(times, splits.validation.end, train_days=cfg.wf_train_days,
                               val_days=cfg.wf_val_days, step_days=cfg.wf_step_days,
                               embargo_days=cfg.embargo_days,
                               first_row=inputs.first_valid_row)
    rows_per_day = len(bars) / max(1, len(np.unique(times.dt.date)))
    return _Prep(bars=bars, spec=spec, costs=costs, inputs=inputs,
                 ctx=build_context(bars, inputs),
                 md=prepare_market_data(bars, spec, costs, profile_points=profile),
                 splits=splits, folds=folds,
                 embargo_rows=int(round(cfg.embargo_days * rows_per_day)),
                 regimes=_regimes(inputs.frame), did=data_id(bars), profile=profile)


def prepare_research_data(bars: pd.DataFrame, spec: SymbolSpec, costs: CostConfig,
                          cfg: ReportConfig, profile: pd.Series | None = None) -> _Prep:
    """The same inputs, splits, folds and market data as the benchmark report (M4 uses
    this, so the agent and the benchmarks see exactly the same data)."""
    return _prepare(bars, spec, costs, cfg, profile)


def _run(pp: _Prep, v: Variant, train: Span, span: Span) -> dict[str, Any]:
    if span.end > pp.splits.test.start:
        raise _fail(f"span {span.name} reaches the sealed test: refused")
    pol = make_policy(v, pp.ctx, train, span, pp.embargo_rows)
    r = run_policy(pol, pp.md, pp.spec, span.start, span.end, valid=pp.inputs.valid,
                   costs=pp.costs)
    return {"metrics": run_metrics(r, pp.regimes), "run": r}


def _run_variant(pp: _Prep, v: Variant) -> tuple[dict[str, Any], pd.Series]:
    entry: dict[str, Any] = {"params": v.p()}
    if v.family != "gbm":  # GBM on its own train span would be in-sample
        entry["train"] = _summary(_run(pp, v, pp.splits.train, pp.splits.train)["metrics"])
    val = _run(pp, v, pp.splits.train, pp.splits.validation)
    entry["validation"] = _summary(val["metrics"])
    entry["validation_by_regime"] = val["metrics"]["by_regime"]
    fold_out, fold_daily = [], []
    for f in pp.folds:
        fr = _run(pp, v, f.train, f.validation)
        fold_out.append({"fold": f.number, **_summary(fr["metrics"])})
        fold_daily.append(daily_returns(fr["run"]))
    entry["folds"] = fold_out
    entry["walk_forward"] = {
        "sharpe_all_folds": sharpe(pd.concat(fold_daily)),
        "profitable_folds": sum(f["net_profit"] > 0 for f in fold_out) / len(pp.folds),
    }
    return entry, equity_series(val["run"])


def _stress_all(pp: _Prep, results: dict[str, Any]) -> dict[str, Any]:
    md_cache: dict[CostConfig, Any] = {pp.costs: pp.md}

    def make_md(c: CostConfig) -> Any:
        if c not in md_cache:
            md_cache[c] = prepare_market_data(pp.bars, pp.spec, c,
                                              profile_points=pp.profile)
        return md_cache[c]

    tr, va = pp.splits.train, pp.splits.validation
    stress: dict[str, Any] = {}
    for family, fam in results.items():
        if family == "random":
            continue
        v = next(x for x in FAMILIES[family] if x.name == fam["selected"])
        first = make_policy(v, pp.ctx, tr, va, pp.embargo_rows)

        def factory(v: Variant = v, first: Any = first) -> Any:
            if isinstance(first, ArrayPolicy):  # stateless: reuse (no GBM refit)
                return first
            return make_policy(v, pp.ctx, tr, va, pp.embargo_rows)

        stress[family] = run_stress(factory, make_md, pp.spec, va.start, va.end,
                                    base_costs=pp.costs, valid=pp.inputs.valid)
    return stress


def build_report(bars: pd.DataFrame, spec: SymbolSpec, out_dir: Path, *,
                 costs: CostConfig | None = None, cfg: ReportConfig | None = None,
                 trial_log: TrialLog | None = None, source: str = "",
                 profile_points: pd.Series | None = None,
                 profile_source: str = "") -> dict[str, Any]:
    """Benchmark report. ``profile_points`` is the D-030 spread-profile floor in points,
    indexed by (UTC weekday, UTC hour)."""
    costs = costs or default_costs(spec)
    cfg = cfg or ReportConfig()
    pp = _prepare(bars, spec, costs, cfg, profile_points)
    results: dict[str, Any] = {}
    curves: dict[str, pd.Series] = {}
    for family, variants in FAMILIES.items():
        fam: dict[str, Any] = {"variants": {}}
        fam_curves: dict[str, pd.Series] = {}
        for v in variants:
            fam["variants"][v.name], fam_curves[v.name] = _run_variant(pp, v)
            if trial_log is not None and family not in CONTROL_FAMILIES:
                trial_log.add("benchmark", v.name, v.p(), pp.did, split="validation",
                              metrics=fam["variants"][v.name]["validation"])
        _select(family, fam)
        results[family] = fam
        curves[family] = fam_curves[fam["selected"]]
    stress = _stress_all(pp, results)
    best_active = max(ACTIVE_FAMILIES,
                      key=lambda f: results[f]["variants"][results[f]["selected"]]
                      ["validation"]["sharpe"])
    times = pp.bars["time_utc"]
    c = pp.bars["close"].to_numpy(float)
    vs, ve = pp.splits.validation.start, pp.splits.validation.end
    report = {
        "report_version": REPORT_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "source": source, "data_id": pp.did, "bars": len(pp.bars),
        "first_bar_utc": str(times.iloc[0]), "last_bar_utc": str(times.iloc[-1]),
        "input_version": pp.inputs.version, "input_list_hash": pp.inputs.list_hash(),
        "warmup_rows": pp.inputs.first_valid_row,
        "config": asdict(cfg), "costs": asdict(costs),
        "spread_profile": profile_source or None,
        "splits": pp.splits.to_dict(), "sealed_test_used": False,
        "folds": [{"fold": f.number, "train": asdict(f.train),
                   "validation": asdict(f.validation)} for f in pp.folds],
        "benchmarks": results, "stress_validation": stress,
        "best_active_benchmark_validation": best_active,
        "gold_price": {"validation_price_return": float(c[ve - 1] / c[vs] - 1.0)},
        "trials_logged": trial_log.count() if trial_log is not None else None,
    }
    write_report(report, curves, out_dir)
    return report


def _select(family: str, fam: dict[str, Any]) -> None:
    """Best variant by validation Sharpe; for the random control, the median seed."""
    items = list(fam["variants"].items())
    if family == "random":
        sh = [e["validation"]["sharpe"] for _, e in items]
        med = statistics.median_low(sh)
        fam["selected"] = next(n for n, e in items if e["validation"]["sharpe"] == med)
        fam["selection_rule"] = "median seed by validation Sharpe (negative control)"
        return
    fam["selected"] = max(items, key=lambda kv: kv[1]["validation"]["sharpe"])[0]
    fam["selection_rule"] = "best validation Sharpe"


def _md_table(report: dict[str, Any]) -> list[str]:
    lines = ["| Benchmark | Selected | Val net | Val Sharpe | Val max DD | Val trades | "
             "WF Sharpe | WF profitable folds | G6 stress net |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for family, fam in report["benchmarks"].items():
        e = fam["variants"][fam["selected"]]
        v, wf = e["validation"], e["walk_forward"]
        st = report["stress_validation"].get(family, {})
        g6 = next((x["net_profit"] for k, x in st.items() if k.startswith("g6")), None)
        g6s = f"{g6:,.2f}" if g6 is not None else "n/a"
        lines.append(f"| {family} | {fam['selected']} | {v['net_profit']:,.2f} | "
                     f"{v['sharpe']:.2f} | {v['max_drawdown']:.2%} | {v['trades']} | "
                     f"{wf['sharpe_all_folds']:.2f} | {wf['profitable_folds']:.0%} | {g6s} |")
    return lines


def write_report(report: dict[str, Any], curves: dict[str, pd.Series], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(curves).to_csv(out_dir / "equity_validation.csv")
    (out_dir / "equity_validation.svg").write_text(
        chart.equity_svg(curves, "Equity on VALIDATION, selected variant per benchmark (USD)"),
        encoding="utf-8")
    sp = report["splits"]
    md = [
        "# Benchmark report (M3)", "",
        f"- Data: `{report['source']}` id `{report['data_id']}`, {report['bars']} bars, "
        f"{report['first_bar_utc']} to {report['last_bar_utc']}",
        f"- Inputs: `{report['input_version']}` (list hash `{report['input_list_hash']}`), "
        f"warm-up {report['warmup_rows']} bars",
        f"- TRAIN {sp['train']['first_day']}..{sp['train']['last_day']}, VALIDATION "
        f"{sp['validation']['first_day']}..{sp['validation']['last_day']}, SEALED TEST "
        f"{sp['test']['first_day']}..{sp['test']['last_day']} (**not used**)",
        f"- Walk-forward folds: {len(report['folds'])}; trials logged: "
        f"{report['trials_logged']}",
        f"- Best active benchmark on validation: **{report['best_active_benchmark_validation']}**",
        "", *_md_table(report), "",
        "Win rate is for information only. Equity curves: `equity_validation.svg` "
        "(table view: `equity_validation.csv`).",
    ]
    (out_dir / "benchmark_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
