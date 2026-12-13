"""PPO pipeline tests (plan §14 M4). Need PyTorch + Stable-Baselines3 (``rl`` extra), so
they run on the owner's PC, not in the cloud or CI. Markers: ``torch``, ``slow``.

(a) Planted pattern: synthetic gold with a strong, causal hour-of-day pattern. The AI
    must learn it (clear profit on VALIDATION after costs).
(b) Pure random walk: the AI must **not** find an edge after costs. Checked on fresh
    random walks it never saw: the mean net profit must not be significantly above 0.
(c) The CLI train -> save bundle -> load bundle -> evaluate cycle on the XM fixture.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from ai_trader.agents.config import PPOConfig  # noqa: E402
from ai_trader.agents.evaluate import run_agent  # noqa: E402
from ai_trader.agents.experiment import (  # noqa: E402
    ExperimentConfig,
    ppo_trainer,
    run_experiment,
)
from ai_trader.cli.main import main  # noqa: E402
from ai_trader.environments.trading_env import EnvConfig  # noqa: E402
from ai_trader.features.scaler import TrainScaler  # noqa: E402
from tests.agent_helpers import SMALL_CFG, env_data_from_bars, planted_bars  # noqa: E402
from tests.feature_helpers import synthetic_bars  # noqa: E402
from tests.sim_helpers import xm_spec  # noqa: E402

pytestmark = [pytest.mark.torch, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[2]
BUDGET = PPOConfig(total_timesteps=150_000, n_envs=4, subproc=False, n_steps=512,
                   batch_size=256, n_epochs=10, ent_coef=0.01, eval_every=25_000,
                   patience=3)


def _cfg(seed: int = 0) -> ExperimentConfig:
    return ExperimentConfig(name="pipeline-test", seeds=(seed,), report=SMALL_CFG,
                            env=EnvConfig(episode_bars=500), ppo=BUDGET, importance=False)


def _capturing_trainer(store: dict):
    def trainer(data, train, validation, *, seed, out_dir, cfg):
        tr = ppo_trainer(data, train, validation, seed=seed, out_dir=out_dir, cfg=cfg)
        store[seed] = tr.act
        return tr

    return trainer


def test_a_planted_pattern_is_learned(tmp_path) -> None:
    rep = run_experiment(planted_bars(), xm_spec(), tmp_path, cfg=_cfg(),
                         source="planted", trainer=ppo_trainer)
    v = rep["seeds"][0]["validation"]
    assert rep["sealed_test_used"] is False
    assert v["net_profit"] > 0
    assert v["sharpe"] > 2.0, v
    assert v["trades"] >= 20


def test_b_random_walk_shows_no_edge_after_costs(tmp_path) -> None:
    acts: dict = {}
    bars = synthetic_bars("2021-01-03", "2022-01-01", seed=21)
    run_experiment(bars, xm_spec(), tmp_path, cfg=_cfg(), source="random-walk",
                   trainer=_capturing_trainer(acts))
    scaler = TrainScaler.load(tmp_path / "seed_0" / "bundle" / "scaler.json")
    nets = []
    for s in range(100, 110):  # fresh random walks the agent never saw
        data, pp = env_data_from_bars(synthetic_bars("2021-01-03", "2022-01-01", seed=s),
                                      scaler=scaler)
        run = run_agent(acts[0], data, pp.splits.validation, config=_cfg().env).run
        nets.append(run.final_equity - run.initial_balance)
    nets = np.asarray(nets)
    sd = nets.std(ddof=1)
    t_stat = nets.mean() / (sd / math.sqrt(len(nets))) if sd > 0 else 0.0
    assert t_stat < 2.0, (nets.mean(), t_stat)


def test_c_cli_train_save_load_evaluate_cycle(tmp_path, monkeypatch) -> None:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[paths]\nartifacts_dir = "{(tmp_path / "a").as_posix()}"\n'
                   f'reports_dir = "{(tmp_path / "r").as_posix()}"\n'
                   f'datasets_dir = "{(tmp_path / "d").as_posix()}"\n')
    fx = str(REPO / "tests" / "fixtures")
    assert main(["--config", str(cfg), "train", "ppo", "--fixture", "--fixtures", fx,
                 "--seeds", "0", "--no-importance"]) == 0
    bundles = list((tmp_path / "a" / "m4").rglob("bundle.json"))
    assert len(bundles) == 1
    assert main(["--config", str(cfg), "eval-agent", "--fixture", "--fixtures", fx,
                 "--bundle", str(bundles[0].parent)]) == 0
    m = json.loads(bundles[0].read_text())
    assert m["info"]["gate_results"].startswith("not run")
