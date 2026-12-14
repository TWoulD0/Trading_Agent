"""The PPO training hook writes the live dashboard files (needs PyTorch; owner's PC).

Markers: ``torch``. A short real PPO run on synthetic bars: the live files must show the
rollouts with PPO losses, every validation check and a finished status."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("stable_baselines3")

from ai_trader.agents import ppo  # noqa: E402
from ai_trader.agents.config import PPOConfig  # noqa: E402
from ai_trader.dashboard import live_log  # noqa: E402
from ai_trader.environments.trading_env import EnvConfig  # noqa: E402
from tests.agent_helpers import synthetic_env  # noqa: E402

pytestmark = [pytest.mark.torch]


def test_train_seed_writes_live_files(tmp_path) -> None:
    data, pp = synthetic_env()
    cfg = PPOConfig(total_timesteps=4096, n_envs=2, subproc=False, n_steps=512,
                    batch_size=256, n_epochs=2, eval_every=2048, patience=5)
    res = ppo.train_seed(data, pp.splits.train, pp.splits.validation, seed=0,
                         out_dir=tmp_path, env_cfg=EnvConfig(episode_bars=300), ppo=cfg,
                         experiment="live-test")
    folder = tmp_path / live_log.LIVE_DIR
    status = json.loads((folder / live_log.STATUS).read_text())
    assert status["phase"] == "finished" and status["steps"] == res["steps_done"]
    assert status["experiment"] == "live-test"
    prog = live_log.read_jsonl(folder / live_log.PROGRESS)
    assert [p["step"] for p in prog] == [h["step"] for h in res["validation_history"]]
    rolls = live_log.read_jsonl(folder / live_log.ROLLOUTS)
    assert len(rolls) >= 3 and rolls[0]["reward_mean"] is not None
    assert any("approx_kl" in r["stats"] for r in rolls)  # PPO losses after an update
    assert (folder / "check_best.json").is_file()


def test_train_seed_without_live_writes_no_live_files(tmp_path) -> None:
    data, pp = synthetic_env()
    cfg = PPOConfig(total_timesteps=1024, n_envs=2, subproc=False, n_steps=512,
                    batch_size=256, n_epochs=1, eval_every=1024, patience=5)
    ppo.train_seed(data, pp.splits.train, pp.splits.validation, seed=0, out_dir=tmp_path,
                   env_cfg=EnvConfig(episode_bars=300), ppo=cfg, live=False)
    assert not (tmp_path / live_log.LIVE_DIR).exists()
