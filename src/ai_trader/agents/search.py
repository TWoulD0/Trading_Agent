"""M5c: the automatic edge search (owner idea, 2026-12-14; D-115..D-120).

The search trains one setup after another from a **fixed list** (the plan), written in
code before any result. Each setup is the M5 recipe: 5 PPO seeds + their majority-vote
ensemble (6 trials), checkpoints chosen on VALIDATION only.

Rules (pre-registered, ``docs/DECISIONS.md`` D-116..D-119):

1. **Every trial is logged** in the shared trial log (``reports/trials.jsonl``), the same
   log as M4-M5c, so it counts against the same budget.
2. **Budget.** Before a setup starts, the search checks that its new trials still fit in
   the frozen trial budget (300, ``RESEARCH_PROTOCOL`` §8). If not, it stops and says that
   an owner decision is needed. Nothing here can go over the budget.
3. **Screen on VALIDATION** (ensemble, realistic costs), all must be true: Sharpe >= the
   G2 floor for the current trial count and >= the best active benchmark; net profit > 0;
   G6 cost stress net > 0; at least 100 trades (G5); and the **Deflated Sharpe Ratio**
   >= 0.95, with the number of trials logged so far and the spread of their Sharpe
   ratios. The DSR gets harder with every trial.
4. A setup that passes the screen gets the **walk-forward** check automatically (12 folds
   in TRAIN + VALIDATION, fixed steps, M5 code). Pass: walk-forward Sharpe > 0 and >
   buy-and-hold (G3) and >= 60% profitable folds (G7).
5. A setup that passes both is a **finalist**. The search stops there. **It never opens
   the sealed test**: that needs a new owner decision (``m5 final`` path, not this code).

The search can be stopped at any time (Ctrl+C, a ``STOP`` file, ``--hours``) and started
again: the state file says which setups are done. A setup that was cut off runs again
from its start; its trials have the same ids, so they are not counted twice.

Nothing here sends orders or touches the sealed test.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.agents import m5
from ai_trader.agents.config import PPOConfig
from ai_trader.agents.experiment import (
    ENSEMBLE_RULE,
    ExperimentConfig,
    Trainer,
    g6_net,
    ppo_trainer,
    run_experiment,
)
from ai_trader.agents.presets import M5_PRESETS
from ai_trader.environments.specs import SymbolSpec
from ai_trader.environments.trading_env import EnvConfig, RewardConfig
from ai_trader.evaluation import gates
from ai_trader.evaluation.metrics import deflated_sharpe
from ai_trader.evaluation.report import ReportConfig
from ai_trader.evaluation.report import data_id as report_data_id
from ai_trader.evaluation.trials import TrialLog, daily_sharpe_variance, trial_id
from ai_trader.features.builder import V1_GROUPS

logger = logging.getLogger(__name__)

SEARCH_VERSION = 1
PLAN_SEED = 20261214  # fixed order of the plan (D-116)
SEEDS = (0, 1, 2, 3, 4)
DSR_MIN = 0.95
STATE_FILE = "search_state.json"
REPORT_FILE = "search_report.md"
STOP_FILE = "STOP"

# The grid (D-116). Steps per decision interval follow the M5 presets (D-069); 24 bars
# (about one trading day) is new.
DECISION_STEPS: dict[int, tuple[int, int, int]] = {  # total, eval_every, min_steps
    1: (2_000_000, 100_000, 500_000),
    4: (1_000_000, 50_000, 250_000),
    12: (500_000, 25_000, 125_000),
    24: (300_000, 15_000, 75_000),
}
COST_PENALTIES = (0.5, 1.0, 2.0)
INPUT_SETS: dict[str, tuple[str, ...]] = {
    "all": tuple(c for cols in V1_GROUPS.values() for c in cols),
    "nosmc": V1_GROUPS["market"] + V1_GROUPS["context"] + V1_GROUPS["time"],
    "mktctx": V1_GROUPS["market"] + V1_GROUPS["context"],
}
ENT_COEFS = (0.005, 0.02)
NET_ARCHS: tuple[tuple[int, ...], ...] = ((64, 64), (128, 128))
PATIENCE = 10

# Fixture smoke runs only (not research): tiny PPO and short episodes.
FIXTURE_EPISODE_BARS = 150
FIXTURE_PPO = PPOConfig(total_timesteps=4096, n_envs=2, subproc=False, n_steps=256,
                        batch_size=128, n_epochs=2, eval_every=2048, patience=2)

Clock = Callable[[], float]


class SearchError(RuntimeError):
    """Raised when the search would break the protocol or its state does not match."""


def _fail(msg: str) -> SearchError:
    logger.error(msg)
    return SearchError(msg)


# ----- the plan -----------------------------------------------------------------------
@dataclass(frozen=True)
class Setup:
    name: str
    decision_every: int
    trade_cost_penalty: float
    inputs: str
    ent_coef: float
    net_arch: tuple[int, ...]

    def env(self, fixture: bool = False) -> EnvConfig:
        env = EnvConfig(reward=RewardConfig(trade_cost_penalty=self.trade_cost_penalty),
                        decision_every=self.decision_every)
        return replace(env, episode_bars=FIXTURE_EPISODE_BARS) if fixture else env

    def ppo(self, fixture: bool = False) -> PPOConfig:
        if fixture:
            return replace(FIXTURE_PPO, ent_coef=self.ent_coef, net_arch=self.net_arch)
        total, every, min_steps = DECISION_STEPS[self.decision_every]
        return PPOConfig(total_timesteps=total, eval_every=every, patience=PATIENCE,
                         min_steps=min_steps, ent_coef=self.ent_coef,
                         net_arch=self.net_arch)

    def input_names(self) -> tuple[str, ...]:
        return INPUT_SETS[self.inputs]

    def label(self) -> str:
        return (f"every {self.decision_every}h, cost x{self.trade_cost_penalty:g}, "
                f"inputs {self.inputs}, ent {self.ent_coef:g}, net "
                f"{'x'.join(map(str, self.net_arch))}")


def _is_m5_preset(k: int, cost: float, inputs: str, ent: float,
                  net: tuple[int, ...]) -> bool:
    """The three M5 presets were already tried (D-078); the search does not repeat them."""
    default = PPOConfig()
    for p in M5_PRESETS.values():
        if (p.env.decision_every == k and p.env.reward.trade_cost_penalty == cost
                and inputs == "all" and ent == default.ent_coef
                and net == default.net_arch):
            return True
    return False


def search_plan(symbol: str) -> list[Setup]:
    """The full plan for one symbol, in its fixed order (a seeded shuffle of the grid,
    so a search that stops early still covers the whole grid evenly)."""
    grid = [g for g in itertools.product(DECISION_STEPS, COST_PENALTIES, INPUT_SETS,
                                         ENT_COEFS, NET_ARCHS)
            if not _is_m5_preset(*g)]
    order = np.random.default_rng(PLAN_SEED).permutation(len(grid))
    out = []
    for i, j in enumerate(order, 1):
        k, cost, inputs, ent, net = grid[int(j)]
        name = (f"s1-{symbol.lower()}-{i:03d}-k{k}-c{cost:g}-{inputs}-e{ent:g}-"
                f"n{'x'.join(map(str, net))}")
        out.append(Setup(name, k, cost, inputs, ent, net))
    return out


def plan_hash(plan: list[Setup]) -> str:
    text = json.dumps([asdict(s) for s in plan], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ----- the screen ---------------------------------------------------------------------
def search_screen(report: dict[str, Any], dsr: float | None, trials: int,
                  th: gates.GateThresholds | None = None) -> dict[str, Any]:
    """The pre-registered validation screen of the search (D-117). Missing evidence
    fails."""
    th = th or gates.GateThresholds()
    ens = report.get("ensemble")
    bench = report.get("benchmarks_validation")
    floor = gates.required_sharpe(th, trials)
    checks: dict[str, bool] = {}
    if ens is not None and bench is not None and dsr is not None:
        v = ens["validation"]
        checks = {
            f"sharpe_at_least_{floor:.1f}": v["sharpe"] >= floor,
            "sharpe_at_least_best_benchmark": v["sharpe"] >= bench["best_active_sharpe"],
            "net_profit_positive": v["net_profit"] > 0,
            "g6_stress_net_positive": g6_net(ens["stress_validation"]) > 0,
            f"trades_at_least_{th.g5_min_trades}": v["trades"] >= th.g5_min_trades,
            f"dsr_at_least_{DSR_MIN}": dsr >= DSR_MIN,
        }
    return {"passed": bool(checks) and all(checks.values()), "checks": checks,
            "sharpe_floor": floor,
            "note": "missing evidence fails" if not checks else ""}


def walk_forward_passes(wf: dict[str, Any],
                        th: gates.GateThresholds | None = None) -> dict[str, Any]:
    th = th or gates.GateThresholds()
    checks = {
        "wf_sharpe_positive": wf["wf_sharpe_all_folds"] > 0,
        "g3_beats_buy_and_hold": wf["wf_sharpe_all_folds"] > wf["buy_hold_wf_sharpe"],
        "g7_profitable_folds": wf["profitable_folds"] >= th.g7_min_profitable_folds,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _selection(setup: Setup, report: dict[str, Any]) -> dict[str, Any]:
    """The shape ``m5.walk_forward`` reads, for one search setup."""
    ppo = PPOConfig(**{k: tuple(v) if k == "net_arch" else v
                       for k, v in report["config"]["ppo"].items()})
    return {"data_id": report["data_id"], "candidate": {
        "preset": setup.name, "config_hash": report["config_hash"],
        "env": report["config"]["env"], "ppo": report["config"]["ppo"],
        "randomize": report["config"]["randomize"],
        "input_names": report["config"]["input_names"],
        "walk_forward_steps": m5._wf_steps(report, ppo)}}


# ----- state --------------------------------------------------------------------------
def _write_json(path: Path, data: Any) -> None:
    """Temp file + ``os.replace`` (retried on Windows), so a crash never leaves half a
    state file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                logger.error("could not replace %s (file held open?)", path)
                raise
            time.sleep(0.2 * (attempt + 1))


def read_state(state_dir: Path) -> dict[str, Any] | None:
    path = state_dir / STATE_FILE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _fail(f"search state {path} is broken: {exc}") from exc


def _new_state(symbol: str, plan: list[Setup], did: str, source: str) -> dict[str, Any]:
    return {"search_version": SEARCH_VERSION, "symbol": symbol, "plan_hash":
            plan_hash(plan), "plan_size": len(plan), "data_id": did, "source": source,
            "created_utc": datetime.now(UTC).isoformat(), "sealed_test_used": False,
            "finalist": None, "last_stop": None,
            "setups": {s.name: {"status": "pending"} for s in plan}}


def _setup_trial_ids(cfg: ExperimentConfig, did: str) -> set[str]:
    """The ids ``run_experiment`` will log for this setup (5 seeds + the ensemble)."""
    h = cfg.config_hash()
    ids = {trial_id("ppo", cfg.name, {"config_hash": h, "seed": s}, did) for s in cfg.seeds}
    ids.add(trial_id("ppo-ensemble", cfg.name, {"config_hash": h, "seeds": list(cfg.seeds),
                                                "rule": ENSEMBLE_RULE}, did))
    return ids


# ----- the runner ---------------------------------------------------------------------
@dataclass(frozen=True)
class Limits:
    max_hours: float | None = None
    max_setups: int | None = None  # setups started in this session


def _open_state(state_dir: Path, symbol: str, plan: list[Setup], did: str, *, source: str,
                bench: dict[str, Any]) -> dict[str, Any]:
    if bench.get("sealed_test_used") is not False:
        raise _fail("benchmark report says the sealed test was used: refused")
    if bench.get("data_id") != did:
        raise _fail(f"benchmark report data id {bench.get('data_id')} is not {did}")
    state = read_state(state_dir)
    if state is None:
        return _new_state(symbol, plan, did, source)
    if state.get("plan_hash") != plan_hash(plan) or state.get("symbol") != symbol:
        raise _fail("the saved search was made with another plan or symbol; a changed plan "
                    "is a new search and needs an owner decision (D-116)")
    if state.get("data_id") != did:
        raise _fail(f"the saved search used data {state.get('data_id')}, not {did}")
    if state.get("sealed_test_used") is not False:
        raise _fail("search state says the sealed test was used: refused")
    return state


def _why_stop(state_dir: Path, limits: Limits, elapsed_s: float,
              started: int) -> tuple[str, str] | None:
    """A reason to stop before the next setup, or ``None``."""
    stop_file = state_dir / STOP_FILE
    if stop_file.exists():
        stop_file.unlink()
        return "stop_file", f"{stop_file} found (and removed)"
    if limits.max_hours is not None and elapsed_s >= limits.max_hours * 3600:
        return "time_limit", f"{limits.max_hours} h reached"
    if limits.max_setups is not None and started >= limits.max_setups:
        return "setup_limit", f"{limits.max_setups} setups run in this session"
    return None


def run_search(bars: pd.DataFrame, spec: SymbolSpec, *, symbol: str,
               state_dir: Path, art_dir: Path, trial_log: TrialLog,
               bench: dict[str, Any], report_cfg: ReportConfig,
               profile_points: pd.Series | None = None, source: str = "",
               limits: Limits | None = None, fixture: bool = False,
               plan: list[Setup] | None = None, trainer: Trainer = ppo_trainer,
               wf_trainer: m5.FixedTrainer = m5.ppo_fixed_trainer,
               clock: Clock = time.monotonic,
               th: gates.GateThresholds | None = None) -> dict[str, Any]:
    """Run (or continue) the search. Returns the state with ``last_stop`` filled in."""
    limits = limits or Limits()
    th = th or gates.GateThresholds()
    plan = plan if plan is not None else search_plan(symbol)
    did = report_data_id(bars.reset_index(drop=True))
    state = _open_state(state_dir, symbol, plan, did, source=source, bench=bench)
    _write_json(state_dir / STATE_FILE, state)
    start = clock()
    started = 0

    def stop(reason: str, detail: str) -> dict[str, Any]:
        state["last_stop"] = {"reason": reason, "detail": detail,
                              "time_utc": datetime.now(UTC).isoformat(),
                              "trials_logged": trial_log.count()}
        logger.warning("search stopped: %s (%s)", reason, detail)
        _save(state, state_dir, trial_log, th)
        return state

    if state["finalist"]:
        return stop("finalist", "a finalist was already found; the sealed test is an "
                    "owner decision")
    for setup in plan:
        entry = state["setups"][setup.name]
        if entry["status"] == "done":
            continue
        why = _why_stop(state_dir, limits, clock() - start, started)
        if why:
            return stop(*why)
        cfg = ExperimentConfig(name=setup.name, seeds=SEEDS, report=report_cfg,
                               env=setup.env(fixture), ppo=setup.ppo(fixture),
                               input_names=setup.input_names(), importance=False)
        need = len(_setup_trial_ids(cfg, did) - trial_log.ids())
        have = trial_log.count()
        if have + need > th.trial_budget:
            return stop("budget", f"{have} trials logged; {setup.name} needs {need} more, "
                        f"over the budget of {th.trial_budget}. Going over it needs an "
                        "owner decision (RESEARCH_PROTOCOL §8)")
        started += 1
        try:
            _run_setup(setup, cfg, entry, state, bars=bars, spec=spec, art_dir=art_dir,
                       state_dir=state_dir, trial_log=trial_log, bench=bench,
                       report_cfg=report_cfg, profile_points=profile_points,
                       source=source, trainer=trainer, wf_trainer=wf_trainer, th=th)
        except Exception as exc:  # recorded, then raised again (fail closed)
            entry.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            logger.error("setup %s failed: %s", setup.name, exc)
            stop("error", f"{setup.name}: {exc}")
            raise
        _save(state, state_dir, trial_log, th)
        if state["finalist"]:
            return stop("finalist", f"{setup.name} passed the screen and the walk-forward. "
                        "The sealed test stays closed until the owner decides")
    return stop("plan_done", "every setup in the plan has run; no finalist: "
                + gates.NO_EDGE)


def _run_setup(setup: Setup, cfg: ExperimentConfig, entry: dict[str, Any],
               state: dict[str, Any], *, bars: pd.DataFrame, spec: SymbolSpec,
               art_dir: Path, state_dir: Path, trial_log: TrialLog, bench: dict[str, Any],
               report_cfg: ReportConfig, profile_points: pd.Series | None, source: str,
               trainer: Trainer, wf_trainer: m5.FixedTrainer,
               th: gates.GateThresholds) -> None:
    entry.clear()
    entry.update({"status": "training", "label": setup.label(),
                  "started_utc": datetime.now(UTC).isoformat()})
    _save(state, state_dir, trial_log, th)
    out = art_dir / setup.name
    if out.exists():  # a run that was cut off: start this setup again from scratch
        logger.warning("removing the unfinished run folder %s", out)
        shutil.rmtree(out)
    logger.info("search setup %s (%s)", setup.name, setup.label())
    report = run_experiment(bars, spec, out, cfg=cfg, profile_points=profile_points,
                            benchmark_report=bench, trial_log=trial_log, source=source,
                            trainer=trainer)
    keep = state_dir / "runs" / setup.name
    keep.mkdir(parents=True, exist_ok=True)
    for name in ("ppo_report.json", "ppo_report.md"):
        shutil.copy2(out / name, keep / name)
    trials = trial_log.read()
    n = trial_log.count()
    ens = report.get("ensemble")
    dsr = None
    if ens is not None:
        rets = np.asarray(ens["validation_daily_returns"], dtype=float)
        dsr = deflated_sharpe(rets, n, daily_sharpe_variance(trials))["dsr"]
    screen = search_screen(report, dsr, n, th)
    v = ens["validation"] if ens else {}
    entry.update({"status": "screened", "trials_logged_after": n, "dsr": dsr,
                  "screen": screen, "config_hash": report["config_hash"],
                  "ensemble_validation": {k: v.get(k) for k in
                                          ("sharpe", "net_profit", "max_drawdown",
                                           "trades")},
                  "median_seed_val_sharpe":
                      report["across_seeds"]["validation_sharpe"]["median"],
                  "report": str(keep / "ppo_report.json")})
    if not screen["passed"]:
        entry.update({"status": "done", "result": "screen fail",
                      "finished_utc": datetime.now(UTC).isoformat()})
        return
    entry["status"] = "walk_forward"
    _save(state, state_dir, trial_log, th)
    logger.info("setup %s passed the screen: walk-forward (long)", setup.name)
    wf = m5.walk_forward(bars, spec, _selection(setup, report), bench,
                         out / "walk_forward", report_cfg=report_cfg,
                         profile_points=profile_points, trainer=wf_trainer)
    shutil.copy2(out / "walk_forward" / "walk_forward.json", keep / "walk_forward.json")
    wfp = walk_forward_passes(wf, th)
    entry.update({"walk_forward": {"wf_sharpe": wf["wf_sharpe_all_folds"],
                                   "buy_hold_wf_sharpe": wf["buy_hold_wf_sharpe"],
                                   "profitable_folds": wf["profitable_folds"],
                                   "checks": wfp["checks"]},
                  "status": "done", "finished_utc": datetime.now(UTC).isoformat(),
                  "result": "FINALIST" if wfp["passed"] else "walk-forward fail"})
    if wfp["passed"]:
        state["finalist"] = {"setup": setup.name, "label": setup.label(),
                             "config_hash": report["config_hash"],
                             "report": str(keep / "ppo_report.json"),
                             "walk_forward": str(keep / "walk_forward.json"),
                             "bundles": [s["bundle"] for s in report["seeds"]],
                             "sealed_test": "NOT opened; owner decision needed"}


# ----- report -------------------------------------------------------------------------
def _f(x: Any, fmt: str) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return format(x, fmt)


def _save(state: dict[str, Any], state_dir: Path, log: TrialLog,
          th: gates.GateThresholds) -> None:
    state["updated_utc"] = datetime.now(UTC).isoformat()
    _write_json(state_dir / STATE_FILE, state)
    (state_dir / REPORT_FILE).write_text("\n".join(report_lines(state, log.count(), th))
                                         + "\n", encoding="utf-8")


def report_lines(state: dict[str, Any], trials: int,
                 th: gates.GateThresholds | None = None) -> list[str]:
    th = th or gates.GateThresholds()
    done = [(k, v) for k, v in state["setups"].items() if v["status"] == "done"]
    passed = sum(1 for _, v in done if v.get("screen", {}).get("passed"))
    if state["finalist"]:
        verdict = (f"FINALIST: `{state['finalist']['setup']}`. The sealed test is still "
                   "closed; opening it is an owner decision")
    elif (state.get("last_stop") or {}).get("reason") == "plan_done":
        verdict = gates.NO_EDGE
    elif (state.get("last_stop") or {}).get("reason") == "budget":
        verdict = (f"{gates.NO_EDGE} in the setups the trial budget allowed; going on needs "
                   "an owner decision")
    else:
        verdict = "running or paused; no finalist so far"
    stop = state.get("last_stop") or {}
    lines = [f"# Automatic edge search: {state['symbol']}", "",
             f"- **Result: {verdict}**",
             f"- Setups done: {len(done)} of {state['plan_size']}; passed the screen: "
             f"{passed}",
             f"- Trials logged (all research): {trials} of {th.trial_budget}",
             f"- Data `{state['source']}` id `{state['data_id']}`; plan hash "
             f"`{state['plan_hash']}`. SEALED TEST **not used**.",
             f"- Last stop: {stop.get('reason', '-')} ({stop.get('detail', '')})", "",
             "Screen (validation, ensemble): Sharpe >= floor and >= best benchmark, net > 0, "
             f"G6 stress > 0, >= {th.g5_min_trades} trades, Deflated Sharpe >= {DSR_MIN}. "
             "Then walk-forward: Sharpe > 0 and > buy-and-hold, >= 60% profitable folds.", "",
             "| Setup | Val Sharpe | Val net USD | Trades | Median seed Sharpe | DSR | "
             "WF Sharpe | WF folds | Result |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, v in done:
        e = v.get("ensemble_validation", {})
        wf = v.get("walk_forward") or {}
        lines.append(f"| {name} | {_f(e.get('sharpe'), '.2f')} | "
                     f"{_f(e.get('net_profit'), ',.0f')} | {_f(e.get('trades'), 'd')} | "
                     f"{_f(v.get('median_seed_val_sharpe'), '.2f')} | "
                     f"{_f(v.get('dsr'), '.3f')} | {_f(wf.get('wf_sharpe'), '.2f')} | "
                     f"{_f(wf.get('profitable_folds'), '.0%')} | {v.get('result', '-')} |")
    return lines
