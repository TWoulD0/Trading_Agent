"""``python -m ai_trader train ppo`` and ``python -m ai_trader eval-agent`` (M4).

- ``train ppo``: train PPO with several seeds on TRAIN, choose checkpoints on
  VALIDATION, write bundles and the 5-seed validation report. Needs the ``rl`` extra
  (PyTorch). Real data: the newest proven XM H1 snapshot, the M1 spread profile and the
  M3 benchmark report of the same snapshot (all local, fail closed if missing).
  ``--fixture`` is a tiny smoke run on the committed XM slice (not research).
- ``eval-agent``: load a bundle (refused on any mismatch) and evaluate it on
  VALIDATION again. This proves the train -> save -> load -> evaluate cycle.

Bundles go to ``artifacts/m4/`` and reports to ``reports/m4/`` (both git-ignored).
The sealed test is never used.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trader.agents.config import PPOConfig
from ai_trader.config import AppConfig
from ai_trader.data import storage
from ai_trader.data.pipeline import XM_SOURCE
from ai_trader.environments.market_data import default_costs
from ai_trader.environments.specs import AccountSpec
from ai_trader.environments.trading_env import EnvConfig, build_env_data
from ai_trader.evaluation.report import ReportConfig, prepare_research_data
from ai_trader.evaluation.trials import TrialLog
from ai_trader.risk.sizing import RiskConfig

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1
FIXTURE_EPISODE_BARS = 150
M5_SEEDS = (0, 1, 2, 3, 4)
FIXTURE_PPO = PPOConfig(total_timesteps=4096, n_envs=2, subproc=False, n_steps=256,
                        batch_size=128, n_epochs=2, eval_every=2048, patience=2)


class TrainError(RuntimeError):
    """Raised when training inputs are missing or do not match."""


def _fail(msg: str) -> TrainError:
    logger.error(msg)
    return TrainError(msg)


def add_train_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    tr = sub.add_parser("train", help="M4 training (needs the rl extra)")
    tsub = tr.add_subparsers(dest="train_command", required=True)
    p = tsub.add_parser("ppo", help="train PPO seeds; validation report (never the test)")
    _common(p)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--timesteps", type=int, default=None, help="per seed (default 2,000,000)")
    p.add_argument("--n-envs", type=int, default=None, help="parallel environments (8)")
    p.add_argument("--eval-every", type=int, default=None, help="steps between validations")
    p.add_argument("--patience", type=int, default=None,
                   help="validations without improvement before early stop (5)")
    p.add_argument("--no-importance", action="store_true",
                   help="skip the input-group permutation importance")
    p.add_argument("--name", default="ppo-v1", help="experiment name in the trial log")
    p.add_argument("--preset", default=None,
                   help="M5 experiment from the fixed list (agents/presets.py); no "
                        "other training options may be changed with it")
    ev = sub.add_parser("eval-agent", help="load a bundle and evaluate it on VALIDATION")
    _common(ev)
    ev.add_argument("--bundle", type=Path, required=True, help="bundle folder")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fixture", action="store_true",
                   help="smoke run on the committed XM fixture (tiny splits)")
    p.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    p.add_argument("--symbol", default="GOLD", help="XM symbol of the snapshot")
    p.add_argument("--specs", type=Path, default=None,
                   help="symbol specs JSON (default: tests/fixtures/xm_<symbol>_specs.json)")


def load_research_data(config: AppConfig, args: argparse.Namespace) -> dict[str, Any]:
    """Bars, specs, spread profile and the M3 benchmark report (real or fixture)."""
    from ai_trader.cli.eval_cmd import (  # noqa: PLC0415
        FIXTURE_CONFIG,
        load_spec_for,
        load_spread_profile,
        m1_dir,
    )

    spec = load_spec_for(args)
    if args.fixture:
        from ai_trader.cli.sim_cmd import load_fixture_bars  # noqa: PLC0415

        return {"bars": load_fixture_bars(args.fixtures), "spec": spec, "profile": None,
                "bench": None, "report_cfg": FIXTURE_CONFIG, "sid": "fixture",
                "source": "fixture:xm_gold_h1_2024-02-25_2024-05-04"}
    folder = storage.latest_snapshot(config.paths.datasets_dir, XM_SOURCE, args.symbol,
                                     "H1", "proven_offset")
    bars, manifest = storage.read_snapshot(folder)
    bars = bars.dropna(subset=["time_utc"]).reset_index(drop=True)
    sid = manifest["snapshot_id"]
    profile = load_spread_profile(m1_dir(config, args.symbol), args.symbol, sid)
    bench_path = config.paths.reports_dir / "m3" / sid / "benchmark_report.json"
    if not bench_path.is_file():
        raise _fail(f"benchmark report {bench_path} is missing; run "
                    f"`python -m ai_trader eval benchmarks --symbol {args.symbol}` first")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    return {"bars": bars, "spec": spec, "profile": profile, "bench": bench,
            "report_cfg": ReportConfig(), "sid": sid,
            "source": f"{XM_SOURCE}/{args.symbol}/H1/{sid}"}


def _experiment_config(args: argparse.Namespace, report_cfg: ReportConfig) -> Any:
    from ai_trader.agents.experiment import ExperimentConfig  # noqa: PLC0415

    over = {k: v for k, v in (("total_timesteps", args.timesteps), ("n_envs", args.n_envs),
                              ("eval_every", args.eval_every), ("patience", args.patience))
            if v is not None}
    name = args.name
    if args.preset:
        from ai_trader.agents.presets import get_preset  # noqa: PLC0415

        preset = get_preset(args.preset)
        if over and not args.fixture:
            raise _fail(f"preset {preset.name} is fixed (pre-registered): do not change "
                        f"{', '.join(over)}")
        if tuple(args.seeds) != M5_SEEDS and not args.fixture:
            raise _fail(f"preset {preset.name} uses seeds {list(M5_SEEDS)}")
        if name != "ppo-v1":
            raise _fail("--name cannot be used with --preset (the preset is the name)")
        name = preset.name
        env, ppo = preset.env, preset.ppo
        if args.fixture:
            env, ppo = replace(env, episode_bars=FIXTURE_EPISODE_BARS), FIXTURE_PPO
    else:
        ppo = FIXTURE_PPO if args.fixture else PPOConfig()
        env = EnvConfig(episode_bars=FIXTURE_EPISODE_BARS) if args.fixture else EnvConfig()
    ppo = replace(ppo, **over)
    return ExperimentConfig(name=name, seeds=tuple(args.seeds), report=report_cfg,
                            env=env, ppo=ppo, importance=not args.no_importance)


def run_train(config: AppConfig, args: argparse.Namespace) -> int:
    if args.train_command != "ppo":
        logger.error("unknown train command: %s", args.train_command)
        return EXIT_FAIL
    from ai_trader.agents.experiment import run_experiment  # noqa: PLC0415

    rd = load_research_data(config, args)
    cfg = _experiment_config(args, rd["report_cfg"])
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stage = "m4"
    if args.preset:  # gold presets: m5/; other symbols: m5-<symbol>/ (D-105)
        from ai_trader.cli.m5_cmd import m5_stage  # noqa: PLC0415

        stage = "m5" if args.fixture else m5_stage(False, args.symbol)
    out = config.paths.artifacts_dir / stage / rd["sid"] / run_id
    if not args.fixture:
        log: TrialLog | None = TrialLog(config.paths.reports_dir / "trials.jsonl")
    elif args.preset:  # fixture smoke runs never touch the real trial log
        log = TrialLog(config.paths.reports_dir / "m5-fixture" / "trials.jsonl")
    else:
        log = None
    report = run_experiment(rd["bars"], rd["spec"], out, cfg=cfg,
                            profile_points=rd["profile"], benchmark_report=rd["bench"],
                            trial_log=log, source=rd["source"])
    rep_dir = config.paths.reports_dir / stage / rd["sid"] / run_id
    rep_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ppo_report.json", "ppo_report.md", "equity_validation.csv",
                 "equity_validation.svg"):
        shutil.copy2(out / name, rep_dir / name)
    print(json.dumps({"artifacts": str(out), "report": str(rep_dir),
                      "across_seeds": report["across_seeds"]["validation_sharpe"],
                      "comparison": report["comparison"],
                      "ensemble_validation": (report["ensemble"] or {}).get("validation"),
                      "validation_screen": report["validation_screen"],
                      "sealed_test_used": report["sealed_test_used"]}, indent=2,
                     default=str))
    return EXIT_OK


def run_eval_agent(config: AppConfig, args: argparse.Namespace) -> int:
    try:
        from ai_trader.agents import ppo  # noqa: PLC0415
    except ImportError as exc:
        raise _fail(f"eval-agent needs the rl extra (PyTorch): {exc}") from exc
    from ai_trader.agents.bundle import BundleSpec, load_bundle  # noqa: PLC0415
    from ai_trader.agents.evaluate import evaluate_span  # noqa: PLC0415

    rd = load_research_data(config, args)
    raw = json.loads((args.bundle / "bundle.json").read_text(encoding="utf-8"))
    env_d = raw["must_match"]["env"]
    env = _env_from_dict(env_d)
    costs, risk, account = default_costs(rd["spec"]), RiskConfig(), AccountSpec()
    pp = prepare_research_data(rd["bars"], rd["spec"], costs, rd["report_cfg"],
                               rd["profile"])
    names = tuple(raw["must_match"]["input_names"])
    expected = BundleSpec.build(input_version=pp.inputs.version, input_names=names,
                                input_list_hash=pp.inputs.list_hash(names), env=env,
                                risk=risk, costs=costs, account=account, symbol=rd["spec"],
                                data_id=pp.did)
    bundle = load_bundle(args.bundle, expected)
    data = build_env_data(pp.bars, pp.inputs, bundle.scaler, names=names, spec=rd["spec"],
                          md=pp.md, train=pp.splits.train, forbid_from=pp.splits.test.start,
                          costs=costs,
                          account=account, risk=risk, profile_points=rd["profile"])
    res = evaluate_span(ppo.load_act(bundle.model_path), data, pp.splits.validation,
                        config=env)
    m = res["metrics"]
    saved = bundle.manifest["info"].get("validation_scores", {})
    out = {"bundle": str(args.bundle), "validation_sharpe": m["sharpe"],
           "validation_net_profit": m["net_profit"], "trades": m["trades"],
           "matches_saved_scores": abs(m["sharpe"] - saved.get("sharpe", float("nan")))
           < 1e-9 and abs(m["net_profit"] - saved.get("net_profit", float("nan"))) < 1e-6,
           "sealed_test_used": False}
    print(json.dumps(out, indent=2))
    return EXIT_OK if out["matches_saved_scores"] else EXIT_FAIL


def _env_from_dict(d: dict[str, Any]) -> EnvConfig:
    from ai_trader.environments.trading_env import BrakeConfig, RewardConfig  # noqa: PLC0415

    return EnvConfig(episode_bars=d["episode_bars"], reward=RewardConfig(**d["reward"]),
                     brakes=BrakeConfig(**d["brakes"]),
                     decision_every=int(d.get("decision_every", 1)))
