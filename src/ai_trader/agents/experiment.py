"""The M4 experiment: train PPO with several seeds, pick each seed's checkpoint on
VALIDATION, and report against the M3 benchmarks (plan §9.5, §9.8, §14 M4).

Steps, for the same data, inputs and splits as the benchmark report:

1. Fit the input scaler on TRAIN rows only.
2. For each seed: train (TRAIN only, harder world), keep the best validation
   checkpoint, save a model bundle.
3. Evaluate each seed on TRAIN and VALIDATION with realistic costs, run the M3 stress
   cases on VALIDATION, and the behavior checks.
4. Report the median and spread across seeds (never only the best seed), the seed
   agreement, and the comparison with the benchmarks.
5. (M5) The majority-vote ensemble of all seeds on VALIDATION (one more trial), and the
   pre-registered validation screen (``validation_screen``, D-071).

**The sealed test is never used.** The environment refuses any span that reaches it.
The validation comparison is information, not a gate: the gates run once, on the sealed
test, in M5. A checkpoint chosen on validation looks better on validation than it is.

The trainer is a parameter: ``ppo_trainer`` (PyTorch) for real runs. Tests of this
plumbing without PyTorch pass a simple scripted trainer, which is **not** a PPO test.
"""

from __future__ import annotations

import hashlib
import json
import logging
import statistics
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from ai_trader.agents.behavior import (
    behavior_report,
    extreme_trades,
    group_importance,
    seed_agreement,
)
from ai_trader.agents.bundle import BundleSpec, git_commit, save_bundle
from ai_trader.agents.config import PPOConfig
from ai_trader.agents.ensemble import MIN_MEMBERS, ensemble_act
from ai_trader.agents.evaluate import ActFn, evaluate_span, stress_agent
from ai_trader.dashboard.live_log import write_run_plan
from ai_trader.environments.market_data import CostConfig, default_costs
from ai_trader.environments.specs import AccountSpec, SymbolSpec
from ai_trader.environments.trading_env import (
    EnvConfig,
    EnvData,
    RandomizeConfig,
    build_env_data,
)
from ai_trader.evaluation import chart
from ai_trader.evaluation.metrics import daily_returns, equity_series
from ai_trader.evaluation.report import ReportConfig, prepare_research_data
from ai_trader.evaluation.splits import Span
from ai_trader.evaluation.trials import TrialLog
from ai_trader.features.builder import V1_GROUPS, V1_INPUTS
from ai_trader.features.scaler import TrainScaler
from ai_trader.risk.sizing import RiskConfig

logger = logging.getLogger(__name__)

EXPERIMENT_VERSION = 2
PASS_MARK_SHARPE = 0.7  # RESEARCH_PROTOCOL §8 G2 floor (shown for information here)
ENSEMBLE_RULE = "majority (> half of the seeds), else flat"


class ExperimentError(RuntimeError):
    """Raised when the experiment would break the protocol or inputs do not match."""


def _fail(msg: str) -> ExperimentError:
    logger.error(msg)
    return ExperimentError(msg)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "ppo-v1"
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    report: ReportConfig = field(default_factory=ReportConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    randomize: RandomizeConfig | None = field(default_factory=RandomizeConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    input_names: tuple[str, ...] = V1_INPUTS
    importance: bool = True
    ensemble: bool = True  # M5: also evaluate the majority-vote ensemble of the seeds

    def config_hash(self) -> str:
        d = asdict(self)
        d.pop("seeds")
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()
                              ).hexdigest()[:16]


@dataclass
class Trained:
    """What a trainer returns for one seed."""

    act: ActFn
    model_file: Path
    info: dict[str, Any]


class Trainer(Protocol):
    def __call__(self, data: EnvData, train: Span, validation: Span, *, seed: int,
                 out_dir: Path, cfg: ExperimentConfig) -> Trained: ...


def ppo_trainer(data: EnvData, train: Span, validation: Span, *, seed: int, out_dir: Path,
                cfg: ExperimentConfig) -> Trained:
    """The real trainer: PPO from Stable-Baselines3 (needs the ``rl`` extra)."""
    try:
        from ai_trader.agents import ppo  # noqa: PLC0415  (PyTorch only when training)
    except ImportError as exc:
        raise _fail(f"PPO needs the rl extra (PyTorch, Stable-Baselines3): {exc}. "
                    'Install it with: pip install -e ".[dev,rl]"') from exc

    info = ppo.train_seed(data, train, validation, seed=seed, out_dir=out_dir,
                          env_cfg=cfg.env, randomize=cfg.randomize, ppo=cfg.ppo,
                          experiment=cfg.name)
    best = out_dir / ppo.BEST_FILE
    return Trained(act=ppo.load_act(best), model_file=best, info=info)


def _summary(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("net_profit", "net_return", "sharpe", "sortino", "max_drawdown",
            "profit_factor", "trades", "win_rate_info_only", "exposure", "long_share",
            "short_share", "worst_month", "turnover_x_balance")
    return {k: m[k] for k in keys} | {"costs_total": m["costs"]["total"],
                                      "overrides": m.get("overrides", {})}


def _benchmark_rows(bench: dict[str, Any] | None, did: str, list_hash: str
                    ) -> dict[str, Any] | None:
    if bench is None:
        return None
    if bench.get("data_id") != did:
        raise _fail(f"benchmark report data id {bench.get('data_id')} is not {did}")
    if bench.get("input_list_hash") != list_hash:
        raise _fail("benchmark report was built with another input list")
    if bench.get("sealed_test_used") is not False:
        raise _fail("benchmark report says the sealed test was used: refused")
    rows = {}
    for family, fam in bench["benchmarks"].items():
        v = fam["variants"][fam["selected"]]["validation"]
        rows[family] = {"variant": fam["selected"], "sharpe": v["sharpe"],
                        "net_profit": v["net_profit"], "max_drawdown": v["max_drawdown"],
                        "trades": v["trades"]}
    best = bench["best_active_benchmark_validation"]
    return {"rows": rows, "best_active": best, "best_active_sharpe": rows[best]["sharpe"]}


def _spread(vals: list[float]) -> dict[str, float]:
    return {"median": float(statistics.median(vals)), "min": float(min(vals)),
            "max": float(max(vals))}


def g6_net(stress: dict[str, Any]) -> float:
    return float(next(v["net_profit"] for k, v in stress.items() if k.startswith("g6")))


def validation_screen(ensemble: dict[str, Any] | None,
                      best_benchmark_sharpe: float | None) -> dict[str, Any]:
    """The pre-registered M5 validation screen (D-071) for the ensemble of one setup.

    Pass only if, on VALIDATION with realistic costs: the ensemble Sharpe is >= 0.7 and
    >= the best active benchmark, its net profit is > 0, and it is still > 0 in the G6
    cost stress. Missing evidence fails. Information for the selection, not a gate."""
    checks: dict[str, bool] = {}
    if ensemble is not None and best_benchmark_sharpe is not None:
        v = ensemble["validation"]
        checks = {"sharpe_at_least_0.7": v["sharpe"] >= PASS_MARK_SHARPE,
                  "sharpe_at_least_best_benchmark": v["sharpe"] >= best_benchmark_sharpe,
                  "net_profit_positive": v["net_profit"] > 0,
                  "g6_stress_net_positive": g6_net(ensemble["stress_validation"]) > 0}
    return {"passed": bool(checks) and all(checks.values()), "checks": checks,
            "note": "missing evidence fails" if not checks else ""}


def run_experiment(bars: pd.DataFrame, spec: SymbolSpec, out_dir: Path, *,
                   cfg: ExperimentConfig | None = None, costs: CostConfig | None = None,
                   account: AccountSpec | None = None, risk: RiskConfig | None = None,
                   profile_points: pd.Series | None = None,
                   benchmark_report: dict[str, Any] | None = None,
                   trial_log: TrialLog | None = None, source: str = "",
                   trainer: Trainer = ppo_trainer) -> dict[str, Any]:
    cfg = cfg or ExperimentConfig()
    costs = costs or default_costs(spec)
    risk = risk or RiskConfig()
    account = account or AccountSpec()
    if not cfg.seeds:
        raise _fail("at least one seed is needed")
    pp = prepare_research_data(bars, spec, costs, cfg.report, profile_points)
    inputs, sp = pp.inputs, pp.splits
    names = tuple(cfg.input_names)
    list_hash = inputs.list_hash(names)
    # The benchmarks were built with the full V1 input library; an agent may use a subset
    # of it (M5c search), so the check is against the benchmark's own input list.
    bench = _benchmark_rows(benchmark_report, pp.did, inputs.list_hash(V1_INPUTS))
    times = pp.bars["time_utc"]
    scaler = TrainScaler.fit(inputs.select(names), sp.train.mask(len(pp.bars)), times)
    data = build_env_data(pp.bars, inputs, scaler, names=names, spec=spec, md=pp.md,
                          train=sp.train, forbid_from=sp.test.start, costs=costs,
                          account=account, risk=risk, profile_points=profile_points)
    bspec = BundleSpec.build(input_version=inputs.version, input_names=names,
                             input_list_hash=list_hash, env=cfg.env, risk=risk,
                             costs=costs, account=account, symbol=spec, data_id=pp.did)
    commit = git_commit()
    raw_inputs = inputs.frame
    groups = {g: tuple(c for c in cols if c in names) for g, cols in V1_GROUPS.items()}
    seeds_out: list[dict[str, Any]] = []
    curves: dict[str, pd.Series] = {}
    actions_val: list[np.ndarray] = []
    acts: list[ActFn] = []
    done: dict[int, dict[str, Any]] = {}
    write_run_plan(out_dir, experiment=cfg.name, seeds=cfg.seeds, done=done,
                   validation=sp.validation)
    for seed in cfg.seeds:
        sdir = out_dir / f"seed_{seed}"
        logger.info("seed %d: training", seed)
        tr = trainer(data, sp.train, sp.validation, seed=seed, out_dir=sdir, cfg=cfg)
        val = evaluate_span(tr.act, data, sp.validation, name=f"seed_{seed}",
                            config=cfg.env, regimes=pp.regimes)
        trn = evaluate_span(tr.act, data, sp.train, name=f"seed_{seed}", config=cfg.env)
        stress = stress_agent(tr.act, data, sp.validation, config=cfg.env)
        beh = behavior_report(val["run"], val["actions"], raw_inputs, pp.bars)
        imp = group_importance(tr.act, data, sp.validation, groups, seed=seed,
                               config=cfg.env) if cfg.importance else None
        entry = {
            "seed": seed, "train": _summary(trn["metrics"]),
            "validation": _summary(val["metrics"]),
            "validation_by_regime": val["metrics"]["by_regime"],
            "stress_validation": stress, "behavior": beh, "group_importance": imp,
            "extreme_trades_validation": extreme_trades(val["run"], raw_inputs, pp.bars),
            "training": tr.info,
        }
        info = {"seed": seed, "git_commit": commit, "experiment": cfg.name,
                "config_hash": cfg.config_hash(), "source": source,
                "train_span": asdict(sp.train), "validation_span": asdict(sp.validation),
                "ppo": asdict(cfg.ppo),
                "randomize": asdict(cfg.randomize) if cfg.randomize else None,
                "validation_scores": entry["validation"],
                "gate_results": "not run: the sealed test opens only in M5"}
        save_bundle(sdir / "bundle", model_file=tr.model_file, scaler=scaler, spec=bspec,
                    info=info)
        entry["bundle"] = str(sdir / "bundle")
        if trial_log is not None:
            trial_log.add("ppo", cfg.name, {"config_hash": cfg.config_hash(), "seed": seed},
                          pp.did, split="validation", metrics=entry["validation"])
        seeds_out.append(entry)
        curves[f"seed_{seed}"] = equity_series(val["run"])
        actions_val.append(val["actions"])
        acts.append(tr.act)
        done[seed] = {k: entry["validation"][k] for k in ("sharpe", "net_profit",
                                                          "max_drawdown", "trades")}
        write_run_plan(out_dir, experiment=cfg.name, seeds=cfg.seeds, done=done,
                       validation=sp.validation)
    ens = _ensemble_entry(acts, cfg, data, validation=sp.validation, pp=pp,
                          raw_inputs=raw_inputs, curves=curves, trial_log=trial_log)
    across, comparison = _across_seeds(seeds_out, bench)
    report = {
        "experiment_version": EXPERIMENT_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "name": cfg.name, "config_hash": cfg.config_hash(), "config": asdict(cfg),
        "source": source, "data_id": pp.did, "git_commit": commit,
        "input_version": inputs.version, "input_list_hash": list_hash,
        "splits": sp.to_dict(), "sealed_test_used": False,
        "seeds": seeds_out,
        "across_seeds": across | {"action_agreement": seed_agreement(actions_val)},
        "ensemble": ens,
        "validation_screen": validation_screen(
            ens, bench["best_active_sharpe"] if bench else None),
        "benchmarks_validation": bench, "comparison": comparison,
        "trials_logged": trial_log.count() if trial_log is not None else None,
    }
    write_experiment_report(report, curves, out_dir)
    write_run_plan(out_dir, experiment=cfg.name, seeds=cfg.seeds, done=done,
                   phase="finished", validation=sp.validation)
    return report


def _across_seeds(seeds_out: list[dict[str, Any]], bench: dict[str, Any] | None
                  ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Spread across seeds and the comparison with the pass mark and the benchmarks."""
    vs = [s["validation"]["sharpe"] for s in seeds_out]
    vn = [s["validation"]["net_profit"] for s in seeds_out]
    ts = [s["train"]["sharpe"] for s in seeds_out]
    g6 = [g6_net(s["stress_validation"]) for s in seeds_out]
    median_sharpe = statistics.median(vs)
    comparison = {
        "pass_mark_sharpe": PASS_MARK_SHARPE,
        "median_validation_sharpe": median_sharpe,
        "median_at_or_above_pass_mark": median_sharpe >= PASS_MARK_SHARPE,
        "best_active_benchmark": bench["best_active"] if bench else None,
        "best_active_benchmark_sharpe": bench["best_active_sharpe"] if bench else None,
        "median_beats_best_benchmark": (median_sharpe >= bench["best_active_sharpe"])
        if bench else None,
        "profitable_seeds_validation": sum(n > 0 for n in vn),
        "note": "information only; the gates run once on the sealed test in M5",
    }
    across = {"validation_sharpe": _spread(vs), "validation_net": _spread(vn),
              "train_sharpe": _spread(ts), "g6_stress_net": _spread(g6)}
    return across, comparison


def _ensemble_entry(acts: list[ActFn], cfg: ExperimentConfig, data: EnvData, *,
                    validation: Span, pp: Any, raw_inputs: pd.DataFrame,
                    curves: dict[str, pd.Series], trial_log: TrialLog | None
                    ) -> dict[str, Any] | None:
    """The majority-vote ensemble of all seeds on VALIDATION (one more trial)."""
    if not cfg.ensemble or len(acts) < MIN_MEMBERS:
        return None
    ea = ensemble_act(acts)
    val = evaluate_span(ea, data, validation, name="ensemble", config=cfg.env,
                        regimes=pp.regimes)
    ens = {"members": list(cfg.seeds), "rule": ENSEMBLE_RULE,
           "validation": _summary(val["metrics"]),
           "validation_by_regime": val["metrics"]["by_regime"],
           "stress_validation": stress_agent(ea, data, validation, config=cfg.env),
           "behavior": behavior_report(val["run"], val["actions"], raw_inputs, pp.bars),
           # per trading day, for the Deflated Sharpe Ratio of the M5c search
           "validation_daily_returns": [float(x) for x in daily_returns(val["run"])]}
    curves["ensemble"] = equity_series(val["run"])
    if trial_log is not None:
        trial_log.add("ppo-ensemble", cfg.name,
                      {"config_hash": cfg.config_hash(), "seeds": list(cfg.seeds),
                       "rule": ENSEMBLE_RULE},
                      pp.did, split="validation", metrics=ens["validation"])
    return ens


def _md(report: dict[str, Any]) -> list[str]:
    sp = report["splits"]
    lines = [
        f"# PPO validation report: {report['name']}", "",
        f"- Data: `{report['source']}` id `{report['data_id']}`; inputs "
        f"`{report['input_version']}` (hash `{report['input_list_hash']}`); commit "
        f"`{report['git_commit']}`",
        f"- TRAIN {sp['train']['first_day']}..{sp['train']['last_day']}, VALIDATION "
        f"{sp['validation']['first_day']}..{sp['validation']['last_day']}. "
        "SEALED TEST **not used**.",
        "- Each seed's checkpoint was chosen by validation Sharpe, so validation numbers "
        "are optimistic. Information only: the gates run in M5.", "",
        "| Seed | Train Sharpe | Val net USD | Val Sharpe | Val max DD | Val trades | "
        "Exposure | G6 stress net | Warnings |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in report["seeds"]:
        v = s["validation"]
        g6 = next(x["net_profit"] for k, x in s["stress_validation"].items()
                  if k.startswith("g6"))
        lines.append(f"| {s['seed']} | {s['train']['sharpe']:.2f} | {v['net_profit']:,.2f} | "
                     f"{v['sharpe']:.2f} | {v['max_drawdown']:.2%} | {v['trades']} | "
                     f"{v['exposure']:.0%} | {g6:,.2f} | "
                     f"{', '.join(s['behavior']['warnings']) or '-'} |")
    a = report["across_seeds"]
    c = report["comparison"]
    lines += ["", f"- Median validation Sharpe: **{a['validation_sharpe']['median']:.2f}** "
              f"(min {a['validation_sharpe']['min']:.2f}, max "
              f"{a['validation_sharpe']['max']:.2f}); pass mark {c['pass_mark_sharpe']}",
              f"- Profitable seeds on validation: {c['profitable_seeds_validation']} of "
              f"{len(report['seeds'])}",
              f"- Seed action agreement (mean): {a['action_agreement']['mean']:.0%}"]
    e = report.get("ensemble")
    if e:
        v = e["validation"]
        lines += [f"- Ensemble ({e['rule']}): val net {v['net_profit']:,.2f} USD, Sharpe "
                  f"{v['sharpe']:.2f}, max DD {v['max_drawdown']:.2%}, trades {v['trades']}, "
                  f"G6 stress net {g6_net(e['stress_validation']):,.2f}"]
    scr = report.get("validation_screen")
    if scr:
        lines += [f"- Validation screen (D-071): **{'PASS' if scr['passed'] else 'FAIL'}** "
                  f"{scr['checks'] or scr['note']}"]
    b = report["benchmarks_validation"]
    if b:
        lines += ["", "| Benchmark | Variant | Val Sharpe | Val net USD | Val trades |",
                  "|---|---|---:|---:|---:|"]
        for fam, r in b["rows"].items():
            lines.append(f"| {fam} | {r['variant']} | {r['sharpe']:.2f} | "
                         f"{r['net_profit']:,.2f} | {r['trades']} |")
        lines += ["", f"- Best active benchmark: **{b['best_active']}** (Sharpe "
                  f"{b['best_active_sharpe']:.2f}). Median PPO beats it: "
                  f"{c['median_beats_best_benchmark']}"]
    else:
        lines += ["", "- No benchmark report given: no benchmark comparison."]
    return lines


def write_experiment_report(report: dict[str, Any], curves: dict[str, pd.Series],
                            out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ppo_report.json").write_text(json.dumps(report, indent=2, default=str),
                                             encoding="utf-8")
    pd.DataFrame(curves).to_csv(out_dir / "equity_validation.csv")
    (out_dir / "equity_validation.svg").write_text(
        chart.equity_svg(curves, "PPO equity on VALIDATION by seed (USD)"), encoding="utf-8")
    (out_dir / "ppo_report.md").write_text("\n".join(_md(report)) + "\n", encoding="utf-8")
