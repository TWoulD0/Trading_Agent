"""M5: choose the final candidate, check it walk-forward, and run the sealed test once
(plan §11, §14 M5; ``docs/M5_PLAN.md``; ``docs/RESEARCH_PROTOCOL.md`` §8-9).

1. ``select_candidate``: from the finished M5 preset reports, the setup whose 5-seed
   ensemble has the best VALIDATION Sharpe (tie: fewer trades). The candidate is that
   ensemble, frozen: its bundles, config and validation scores are written to a
   selection file. The pre-registered validation screen (D-071) of that report is
   copied there.
2. ``walk_forward``: the candidate's setup is trained again on each walk-forward fold
   (TRAIN + VALIDATION only) for a **fixed** number of steps (the median best step of
   its seeds), with a scaler fit on the fold's train window only, and its 5-seed ensemble
   is scored on the fold's validation window. Nothing is chosen on those windows.
   Evidence for gates G3 and G7.
3. ``final_test``: the **only** code that opens the sealed test. It refuses if the lock
   file exists, writes the lock **before** it reads a single test bar (a crash still
   counts as "used"), loads the frozen bundles (refused on any mismatch), runs the
   ensemble and the selected benchmarks once on the sealed test, and writes the G1-G9
   gate report. Failing any gate means NO EDGE FOUND.

Nothing here learns from the sealed test, and nothing sends orders.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trader.agents.bundle import BundleSpec, git_commit, load_bundle
from ai_trader.agents.config import PPOConfig
from ai_trader.agents.ensemble import ensemble_act
from ai_trader.agents.evaluate import ActFn, evaluate_span, stress_agent
from ai_trader.agents.experiment import ENSEMBLE_RULE, EXPERIMENT_VERSION, g6_net
from ai_trader.agents.presets import M5_PRESETS, get_preset
from ai_trader.benchmarks.registry import ACTIVE_FAMILIES, FAMILIES, make_policy
from ai_trader.environments.market_data import CostConfig, default_costs
from ai_trader.environments.specs import AccountSpec, SymbolSpec
from ai_trader.environments.trading_env import (
    EnvConfig,
    EnvData,
    RandomizeConfig,
    build_env_data,
)
from ai_trader.evaluation import chart, gates
from ai_trader.evaluation.metrics import (
    daily_returns,
    deflated_sharpe,
    equity_series,
    run_metrics,
    sharpe,
)
from ai_trader.evaluation.report import ReportConfig, prepare_research_data
from ai_trader.evaluation.runner import run_policy
from ai_trader.evaluation.splits import Span
from ai_trader.evaluation.stress import G6_CASE
from ai_trader.evaluation.trials import TrialLog, daily_sharpe_variance
from ai_trader.features.scaler import TrainScaler
from ai_trader.risk.sizing import RiskConfig

logger = logging.getLogger(__name__)

SELECTION_VERSION = 1
LOCK_FILE = "SEALED_TEST_USED.json"
# Owner decision D-073: the sealed test opens only for a candidate that passed the
# validation screen. Otherwise the answer is NO EDGE FOUND and the test stays unused.
REQUIRE_SCREEN_FOR_SEALED_TEST = True

LoadAct = Callable[[Path], ActFn]
FixedTrainer = Callable[..., ActFn]


class M5Error(RuntimeError):
    """Raised when a step would break the protocol or the inputs do not match."""


def _fail(msg: str) -> M5Error:
    logger.error(msg)
    return M5Error(msg)


def _env_from_dict(d: dict[str, Any]) -> EnvConfig:
    from ai_trader.environments.trading_env import BrakeConfig, RewardConfig  # noqa: PLC0415

    return EnvConfig(episode_bars=d["episode_bars"], reward=RewardConfig(**d["reward"]),
                     brakes=BrakeConfig(**d["brakes"]),
                     decision_every=int(d["decision_every"]))


# ----- 1. selection -------------------------------------------------------------------
def _norm(value: Any) -> Any:
    """JSON round trip, so tuples and lists compare equal."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _check_report(r: dict[str, Any], data_id: str, strict: bool) -> None:
    name = r.get("name")
    if name not in M5_PRESETS:
        raise _fail(f"report {name!r} is not an M5 preset")
    if r.get("experiment_version") != EXPERIMENT_VERSION:
        raise _fail(f"report {name} has experiment version {r.get('experiment_version')}")
    if r.get("sealed_test_used") is not False:
        raise _fail(f"report {name} says the sealed test was used: refused")
    if r.get("data_id") != data_id:
        raise _fail(f"report {name} has data id {r.get('data_id')}, not {data_id}")
    if [s["seed"] for s in r["seeds"]] != [0, 1, 2, 3, 4]:
        raise _fail(f"report {name} does not have seeds 0-4")
    if not r.get("ensemble"):
        raise _fail(f"report {name} has no ensemble result")
    preset = get_preset(name)
    if strict and (_norm(r["config"]["env"]) != _norm(asdict(preset.env))
                   or _norm(r["config"]["ppo"]) != _norm(asdict(preset.ppo))):
        raise _fail(f"report {name} was not trained with the fixed preset settings")


def _wf_steps(report: dict[str, Any], ppo: PPOConfig) -> int:
    """Median best step of the seeds, rounded up to whole rollouts."""
    best = [int(s["training"].get("best_step", 0)) for s in report["seeds"]]
    rollout = ppo.n_steps * ppo.n_envs
    med = statistics.median(best)
    return max(rollout, int(math.ceil(med / rollout)) * rollout)


def select_candidate(reports: list[dict[str, Any]], *, require_all_presets: bool = True,
                     strict: bool = True) -> dict[str, Any]:
    """Pick the final candidate by the pre-registered rule (D-072). ``strict=False``
    (fixture smoke runs only) allows short episodes and the tiny fixture PPO settings."""
    if not reports:
        raise _fail("no M5 reports given")
    did = reports[0].get("data_id")
    names = [r.get("name") for r in reports]
    if len(set(names)) != len(names):
        raise _fail(f"one report per preset, got {names}")
    for r in reports:
        _check_report(r, str(did), strict)
    if require_all_presets and set(names) != set(M5_PRESETS):
        missing = sorted(set(M5_PRESETS) - set(names))
        raise _fail(f"M5 reports missing for presets: {', '.join(missing)}")
    table = [{"preset": r["name"], "ensemble_val_sharpe": r["ensemble"]["validation"]["sharpe"],
              "ensemble_val_net": r["ensemble"]["validation"]["net_profit"],
              "ensemble_val_trades": r["ensemble"]["validation"]["trades"],
              "median_seed_val_sharpe": r["across_seeds"]["validation_sharpe"]["median"],
              "screen_passed": r["validation_screen"]["passed"]} for r in reports]
    best = max(reports, key=lambda r: (r["ensemble"]["validation"]["sharpe"],
                                       -r["ensemble"]["validation"]["trades"]))
    preset = get_preset(best["name"])
    screen = best["validation_screen"]
    if screen["passed"]:
        verdict = "candidate chosen; walk-forward and the sealed test come next"
    else:
        verdict = (gates.NO_EDGE + " (the best M5 setup fails the validation screen; "
                   "the sealed test stays unused, D-073)")
    return {
        "selection_version": SELECTION_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "rule": "highest ensemble validation Sharpe among the M5 presets (tie: fewer "
                "trades)",
        "data_id": did, "git_commit": git_commit(), "table": table,
        "candidate": {
            "preset": preset.name, "idea": preset.idea, "config_hash": best["config_hash"],
            "env": best["config"]["env"], "ppo": best["config"]["ppo"],
            "randomize": best["config"]["randomize"],
            "input_names": best["config"]["input_names"],
            "ensemble_rule": ENSEMBLE_RULE,
            "bundles": [s["bundle"] for s in best["seeds"]],
            "seed_val_net_profits": [s["validation"]["net_profit"] for s in best["seeds"]],
            "ensemble_validation": best["ensemble"]["validation"],
            "ensemble_g6_validation": g6_net(best["ensemble"]["stress_validation"]),
            "walk_forward_steps": _wf_steps(best, preset.ppo),
            "report_created_utc": best["created_utc"],
        },
        "validation_screen": screen,
        "sealed_test_allowed": bool(screen["passed"]) or not REQUIRE_SCREEN_FOR_SEALED_TEST,
        "verdict": verdict,
    }


# ----- 2. walk-forward ----------------------------------------------------------------
def ppo_fixed_trainer(data: EnvData, train: Span, *, seed: int, out_file: Path,
                      steps: int, env_cfg: EnvConfig, randomize: RandomizeConfig | None,
                      ppo: PPOConfig) -> ActFn:
    try:
        from ai_trader.agents import ppo as ppo_mod  # noqa: PLC0415
    except ImportError as exc:
        raise _fail(f"walk-forward needs the rl extra (PyTorch): {exc}") from exc
    ppo_mod.train_fixed(data, train, seed=seed, out_file=out_file, steps=steps,
                        env_cfg=env_cfg, randomize=randomize, ppo=ppo)
    return ppo_mod.load_act(out_file)


def _buy_hold_wf(bench: dict[str, Any]) -> float:
    fam = bench["benchmarks"]["buy_hold"]
    return float(fam["variants"][fam["selected"]]["walk_forward"]["sharpe_all_folds"])


def walk_forward(bars: pd.DataFrame, spec: SymbolSpec, selection: dict[str, Any],
                 bench: dict[str, Any], out_dir: Path, *, report_cfg: ReportConfig,
                 costs: CostConfig | None = None, account: AccountSpec | None = None,
                 risk: RiskConfig | None = None, profile_points: pd.Series | None = None,
                 trainer: FixedTrainer = ppo_fixed_trainer,
                 seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> dict[str, Any]:
    costs = costs or default_costs(spec)
    account, risk = account or AccountSpec(), risk or RiskConfig()
    cand = selection["candidate"]
    pp = prepare_research_data(bars, spec, costs, report_cfg, profile_points)
    if selection["data_id"] != pp.did or bench.get("data_id") != pp.did:
        raise _fail("selection, benchmark report and data do not have the same data id")
    if len(bench.get("folds", [])) != len(pp.folds):
        raise _fail("benchmark report has other walk-forward folds")
    env = _env_from_dict(cand["env"])
    ppo = PPOConfig(**{k: tuple(v) if k == "net_arch" else v for k, v in cand["ppo"].items()})
    rz = RandomizeConfig(**{k: tuple(v) if isinstance(v, list) else v
                            for k, v in cand["randomize"].items()}) \
        if cand["randomize"] else None
    names = tuple(cand["input_names"])
    steps = int(cand["walk_forward_steps"])
    times = pp.bars["time_utc"]
    folds_out: list[dict[str, Any]] = []
    daily: list[pd.Series] = []
    for f in pp.folds:
        if f.validation.end > pp.splits.test.start:
            raise _fail("a walk-forward fold reaches the sealed test: refused")
        scaler = TrainScaler.fit(pp.inputs.select(names), f.train.mask(len(pp.bars)), times)
        data = build_env_data(pp.bars, pp.inputs, scaler, names=names, spec=spec, md=pp.md,
                              train=f.train, forbid_from=pp.splits.test.start, costs=costs,
                              account=account, risk=risk, profile_points=profile_points)
        acts = []
        for seed in seeds:
            logger.info("walk-forward fold %d seed %d: %d steps", f.number, seed, steps)
            acts.append(trainer(data, f.train, seed=seed,
                                out_file=out_dir / f"fold_{f.number}" / f"seed_{seed}.zip",
                                steps=steps, env_cfg=env, randomize=rz, ppo=ppo))
        res = evaluate_span(ensemble_act(acts), data, f.validation, name="ensemble",
                            config=env)
        m = res["metrics"]
        folds_out.append({"fold": f.number, "validation_first_day": f.validation.first_day,
                          "validation_last_day": f.validation.last_day,
                          "net_profit": m["net_profit"], "sharpe": m["sharpe"],
                          "max_drawdown": m["max_drawdown"], "trades": m["trades"]})
        daily.append(daily_returns(res["run"]))
    nets = [x["net_profit"] for x in folds_out]
    out = {
        "created_utc": datetime.now(UTC).isoformat(), "data_id": pp.did,
        "git_commit": git_commit(), "candidate": cand["preset"],
        "candidate_config_hash": cand["config_hash"], "steps_per_seed": steps,
        "seeds": list(seeds), "folds": folds_out,
        "wf_sharpe_all_folds": sharpe(pd.concat(daily)),
        "profitable_folds": sum(n > 0 for n in nets) / len(nets),
        "buy_hold_wf_sharpe": _buy_hold_wf(bench),
        "sealed_test_used": False,
        "note": "fixed steps, no checkpoint choice on the fold windows; scaler per fold",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "walk_forward.json").write_text(json.dumps(out, indent=2, default=str),
                                               encoding="utf-8")
    return out


# ----- 3. the sealed test (once) ------------------------------------------------------
def _write_lock(lock_dir: Path, selection: dict[str, Any]) -> Path:
    lock_dir.mkdir(parents=True, exist_ok=True)
    path = lock_dir / LOCK_FILE
    rec = {"opened_utc": datetime.now(UTC).isoformat(), "candidate":
           selection["candidate"]["preset"], "data_id": selection["data_id"],
           "git_commit": git_commit(),
           "rule": "the sealed test is used; it never runs again (RESEARCH_PROTOCOL §9)"}
    try:
        with path.open("x", encoding="utf-8") as fh:  # fails if it exists
            fh.write(json.dumps(rec, indent=2))
    except FileExistsError as exc:
        raise _fail(f"the sealed test was already used ({path}): refused") from exc
    return path


def _bench_on_test(pp: Any, bench: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    tr, te = pp.splits.train, pp.splits.test
    for family in (*ACTIVE_FAMILIES, "buy_hold"):
        sel = bench["benchmarks"][family]["selected"]
        v = next(x for x in FAMILIES[family] if x.name == sel)
        pol = make_policy(v, pp.ctx, tr, te, pp.embargo_rows)
        r = run_policy(pol, pp.md, pp.spec, te.start, te.end, valid=pp.inputs.valid,
                       costs=pp.costs)
        m = run_metrics(r)
        out[family] = {"variant": sel, "net_profit": m["net_profit"], "sharpe": m["sharpe"],
                       "max_drawdown": m["max_drawdown"], "trades": m["trades"]}
    return out


def final_test(bars: pd.DataFrame, spec: SymbolSpec, selection: dict[str, Any], *,
               wf: dict[str, Any] | None, bench: dict[str, Any], trial_log: TrialLog,
               lock_dir: Path, out_dir: Path, report_cfg: ReportConfig,
               load_act: LoadAct, costs: CostConfig | None = None,
               account: AccountSpec | None = None, risk: RiskConfig | None = None,
               profile_points: pd.Series | None = None) -> dict[str, Any]:
    costs = costs or default_costs(spec)
    account, risk = account or AccountSpec(), risk or RiskConfig()
    cand = selection["candidate"]
    if not selection.get("sealed_test_allowed"):
        raise _fail("the candidate failed the validation screen: the sealed test stays "
                    "closed (D-073). Verdict: NO EDGE FOUND")
    pp = prepare_research_data(bars, spec, costs, report_cfg, profile_points)
    if selection["data_id"] != pp.did or bench.get("data_id") != pp.did:
        raise _fail("selection, benchmark report and data do not have the same data id")
    if wf is not None and (wf.get("data_id") != pp.did or wf.get("candidate")
                           != cand["preset"]
                           or wf.get("candidate_config_hash") != cand["config_hash"]):
        raise _fail("walk-forward report is for another candidate or data")
    trials = trial_log.read()
    if not any(r.get("name") == cand["preset"] for r in trials):
        raise _fail(f"the trial log has no trial for {cand['preset']}: refused")
    env = _env_from_dict(cand["env"])
    names = tuple(cand["input_names"])
    expected = BundleSpec.build(input_version=pp.inputs.version, input_names=names,
                                input_list_hash=pp.inputs.list_hash(names), env=env,
                                risk=risk, costs=costs, account=account, symbol=spec,
                                data_id=pp.did)
    bundles = [load_bundle(Path(b), expected) for b in cand["bundles"]]
    scaler_hashes = {b.manifest["files"]["scaler.json"] for b in bundles}
    if len(scaler_hashes) != 1:
        raise _fail("the ensemble members have different scalers: refused")
    acts = [load_act(b.model_path) for b in bundles]
    lock = _write_lock(lock_dir, selection)  # from here on the test counts as used
    logger.warning("SEALED TEST OPENED for %s (lock %s)", cand["preset"], lock)
    test = pp.splits.test
    data = build_env_data(pp.bars, pp.inputs, bundles[0].scaler, names=names, spec=spec,
                          md=pp.md, train=pp.splits.train, forbid_from=len(pp.bars),
                          costs=costs, account=account, risk=risk,
                          profile_points=profile_points)
    ea = ensemble_act(acts)
    res = evaluate_span(ea, data, test, name="ensemble", config=env, regimes=pp.regimes)
    m = res["metrics"]
    stress = stress_agent(ea, data, test, config=env)
    seeds_test = []
    for b, act in zip(bundles, acts, strict=True):
        sm = evaluate_span(act, data, test, name="seed", config=env)["metrics"]
        seeds_test.append({"bundle": str(b.folder), "net_profit": sm["net_profit"],
                           "sharpe": sm["sharpe"], "trades": sm["trades"]})
    bench_test = _bench_on_test(pp, bench)
    best_family = max(ACTIVE_FAMILIES, key=lambda f: bench_test[f]["sharpe"])
    n_trials = trial_log.count()
    dsr = deflated_sharpe(daily_returns(res["run"]), n_trials, daily_sharpe_variance(trials))
    ev = gates.Evidence(
        test_net_profit=m["net_profit"], test_sharpe=m["sharpe"],
        test_max_drawdown=m["max_drawdown"], test_trades=m["trades"],
        best_active_benchmark_test_sharpe=bench_test[best_family]["sharpe"],
        wf_sharpe=wf["wf_sharpe_all_folds"] if wf else None,
        buy_hold_wf_sharpe=wf["buy_hold_wf_sharpe"] if wf else None,
        stress_net_profit=stress[G6_CASE.name]["net_profit"],
        fold_net_profits=[f["net_profit"] for f in wf["folds"]] if wf else [],
        seed_val_net_profits=list(cand["seed_val_net_profits"]),
        ensemble_passes=bool(selection["validation_screen"]["passed"]),
        trials_logged=n_trials, all_trials_logged=n_trials > 0, dsr=dsr["dsr"])
    gate_res = gates.evaluate(ev)
    report = {
        "created_utc": datetime.now(UTC).isoformat(), "data_id": pp.did,
        "git_commit": git_commit(), "candidate": cand["preset"],
        "candidate_config_hash": cand["config_hash"], "ensemble_rule": ENSEMBLE_RULE,
        "test_span": asdict(test), "sealed_test_used": True, "lock_file": str(lock),
        "test": {k: m[k] for k in ("net_profit", "net_return", "sharpe", "sortino",
                                   "max_drawdown", "profit_factor", "trades", "exposure",
                                   "long_share", "short_share", "worst_month")}
        | {"costs_total": m["costs"]["total"], "overrides": m["overrides"],
           "by_regime": m["by_regime"]},
        "stress_test": stress, "seeds_test_info_only": seeds_test,
        "benchmarks_test": bench_test, "best_active_benchmark_test": best_family,
        "walk_forward": wf, "deflated_sharpe": dsr, "trials_logged": n_trials,
        "evidence": asdict(ev), "gates": gate_res, "verdict": gate_res["verdict"],
    }
    write_final_report(report, {"ensemble": equity_series(res["run"])}, out_dir)
    return report


def write_final_report(report: dict[str, Any], curves: dict[str, pd.Series],
                       out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_report.json").write_text(json.dumps(report, indent=2, default=str),
                                               encoding="utf-8")
    (out_dir / "equity_test.svg").write_text(
        chart.equity_svg(curves, "Final candidate on the SEALED TEST (USD)"), encoding="utf-8")
    t = report["test"]
    lines = [f"# M5 final report: **{report['verdict']}**", "",
             f"- Candidate: `{report['candidate']}` ({report['ensemble_rule']}); data id "
             f"`{report['data_id']}`; commit `{report['git_commit']}`",
             f"- Sealed test {report['test_span']['first_day']}.."
             f"{report['test_span']['last_day']} (used once; lock `{report['lock_file']}`)",
             f"- Test: net {t['net_profit']:,.2f} USD, Sharpe {t['sharpe']:.2f}, max DD "
             f"{t['max_drawdown']:.2%}, trades {t['trades']}",
             f"- Trials logged: {report['trials_logged']}; DSR "
             f"{report['deflated_sharpe']['dsr']:.3f}", "",
             "| Gate | Pass | Value | Rule |", "|---|---|---|---|"]
    for g in report["gates"]["gates"]:
        lines.append(f"| {g['gate']} | {'yes' if g['passed'] else 'NO'} | {g['value']} | "
                     f"{g['rule']} |")
    lines += ["", "| Benchmark (test) | Variant | Net USD | Sharpe | Trades |",
              "|---|---|---:|---:|---:|"]
    for fam, b in report["benchmarks_test"].items():
        lines.append(f"| {fam} | {b['variant']} | {b['net_profit']:,.2f} | "
                     f"{b['sharpe']:.2f} | {b['trades']} |")
    (out_dir / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

