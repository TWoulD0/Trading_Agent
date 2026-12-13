"""PPO training for one seed (plan §9.5). Needs the ``rl`` extra (PyTorch, SB3).

- Parallel training environments (``SubprocVecEnv``, or ``DummyVecEnv`` when
  ``n_envs == 1`` or ``subproc=False``), each drawing random episodes inside TRAIN only,
  in the harder world of plan §9.6.
- Every ``eval_every`` steps the deterministic policy runs over VALIDATION with
  realistic costs. The checkpoint with the best validation Sharpe is kept (never the
  best training reward). Training stops early after ``patience`` evaluations without
  improvement (but never before ``min_steps``), or at ``total_timesteps``.
- ``train_fixed`` (M5 walk-forward): a fixed number of steps, no checkpoint choice and
  no early stop, so the fold's validation window is not used to pick anything.
- Observations are already scaled by the TRAIN scaler and the reward is scaled by
  ``RewardConfig.scale``, so ``VecNormalize`` is **not** used (no double scaling).

This module trains offline only. It sends nothing anywhere.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from ai_trader.agents.config import BEST_FILE, PPOConfig
from ai_trader.agents.evaluate import ActFn, evaluate_span
from ai_trader.environments.trading_env import EnvConfig, EnvData, RandomizeConfig, TradingEnv
from ai_trader.evaluation.splits import Span

logger = logging.getLogger(__name__)

def model_act(model: Any) -> ActFn:
    """Deterministic action function of an SB3 model."""

    def act(obs: np.ndarray) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(np.asarray(action).item())

    return act


def load_act(path: Path) -> ActFn:
    """Load frozen weights (after ``bundle.load_bundle`` checked them) for inference."""
    return model_act(PPO.load(str(path), device="cpu"))


class _EnvFactory:
    """Picklable factory (SubprocVecEnv on Windows spawns new processes)."""

    def __init__(self, data: EnvData, span: Span, cfg: EnvConfig,
                 randomize: RandomizeConfig | None, seed: int) -> None:
        self.args = (data, span, cfg, randomize)
        self.seed = seed

    def __call__(self) -> TradingEnv:
        env = TradingEnv(*self.args)
        env.reset(seed=self.seed)
        return env


def make_vec_env(data: EnvData, train: Span, cfg: EnvConfig, *,
                 randomize: RandomizeConfig | None, seed: int, n_envs: int,
                 subproc: bool) -> VecEnv:
    fns = [_EnvFactory(data, train, cfg, randomize, seed * 1000 + i) for i in range(n_envs)]
    if subproc and n_envs > 1:
        return SubprocVecEnv(fns)
    return DummyVecEnv(fns)


class ValidationCallback(BaseCallback):
    """Validation runs during training; keeps the best checkpoint; early stop."""

    def __init__(self, data: EnvData, validation: Span, cfg: EnvConfig, ppo: PPOConfig,
                 out_dir: Path) -> None:
        super().__init__()
        self.data, self.validation, self.cfg, self.ppo = data, validation, cfg, ppo
        self.out_dir = out_dir
        self.history: list[dict[str, Any]] = []
        self.best_sharpe = -np.inf
        self.best_step = 0
        self.no_improve = 0
        self.next_eval = ppo.eval_every

    def _evaluate(self) -> None:
        res = evaluate_span(model_act(self.model), self.data, self.validation,
                            name="ppo", config=self.cfg)
        m = res["metrics"]
        rec = {"step": int(self.num_timesteps), "sharpe": m["sharpe"],
               "net_profit": m["net_profit"], "max_drawdown": m["max_drawdown"],
               "trades": m["trades"], "exposure": m["exposure"]}
        self.history.append(rec)
        if m["sharpe"] > self.best_sharpe:
            self.best_sharpe = m["sharpe"]
            self.best_step = int(self.num_timesteps)
            self.no_improve = 0
            self.model.save(str(self.out_dir / BEST_FILE))
        else:
            self.no_improve += 1
        logger.info("validation at %d steps: Sharpe %.2f, net %.2f, trades %d (best %.2f)",
                    rec["step"], rec["sharpe"], rec["net_profit"], rec["trades"],
                    self.best_sharpe)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.ppo.eval_every
            self._evaluate()
            if self.no_improve >= self.ppo.patience \
                    and self.num_timesteps >= self.ppo.min_steps:
                logger.info("early stop: %d evaluations without improvement",
                            self.no_improve)
                return False
        return True

    def _on_training_end(self) -> None:
        if not self.history or self.history[-1]["step"] != self.num_timesteps:
            self._evaluate()


def _lr(cfg: PPOConfig) -> Any:
    if not cfg.linear_lr_decay:
        return cfg.learning_rate
    return lambda progress_remaining: cfg.learning_rate * progress_remaining


def train_seed(data: EnvData, train: Span, validation: Span, *, seed: int, out_dir: Path,
               env_cfg: EnvConfig | None = None, randomize: RandomizeConfig | None = None,
               ppo: PPOConfig | None = None) -> dict[str, Any]:
    """Train one seed. Writes ``best_model.zip`` and ``training.json`` to ``out_dir``."""
    if validation.start < train.end:
        logger.error("validation must come after TRAIN")
        raise ValueError("validation must come after TRAIN")
    if validation.end > data.forbid_from:
        logger.error("validation reaches the sealed test: refused")
        raise ValueError("validation reaches the sealed test: refused")
    env_cfg = env_cfg or EnvConfig()
    ppo = ppo or PPOConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    venv = make_vec_env(data, train, env_cfg, randomize=randomize, seed=seed,
                        n_envs=ppo.n_envs, subproc=ppo.subproc)
    tb = str(out_dir / "tensorboard") if importlib.util.find_spec("tensorboard") else None
    model = PPO("MlpPolicy", venv, learning_rate=_lr(ppo), n_steps=ppo.n_steps,
                batch_size=ppo.batch_size, n_epochs=ppo.n_epochs, gamma=ppo.gamma,
                ent_coef=ppo.ent_coef,
                policy_kwargs={"net_arch": list(ppo.net_arch)},
                seed=seed, device=ppo.device, verbose=0, tensorboard_log=tb)
    cb = ValidationCallback(data, validation, env_cfg, ppo, out_dir)
    t0 = time.monotonic()
    try:
        model.learn(total_timesteps=ppo.total_timesteps, callback=cb, progress_bar=False)
    finally:
        venv.close()
    wall = time.monotonic() - t0
    if not (out_dir / BEST_FILE).is_file():
        logger.error("no validation checkpoint was saved")
        raise RuntimeError("no validation checkpoint was saved")
    result = {"seed": seed, "ppo": asdict(ppo), "steps_done": int(model.num_timesteps),
              "wall_clock_s": wall, "best_step": cb.best_step,
              "best_validation_sharpe": cb.best_sharpe, "validation_history": cb.history,
              "early_stopped": cb.no_improve >= ppo.patience
              and int(model.num_timesteps) < ppo.total_timesteps,
              "randomize": asdict(randomize) if randomize else None,
              "tensorboard": tb}
    (out_dir / "training.json").write_text(json.dumps(result, indent=2, default=str),
                                           encoding="utf-8")
    return result


def train_fixed(data: EnvData, train: Span, *, seed: int, out_file: Path, steps: int,
                env_cfg: EnvConfig | None = None, randomize: RandomizeConfig | None = None,
                ppo: PPOConfig | None = None) -> dict[str, Any]:
    """Train ``steps`` steps on ``train`` and save the final model (walk-forward folds).

    Nothing is chosen on validation data: the fold's validation window is only scored
    afterwards by the caller."""
    if steps < 1:
        logger.error("steps must be positive")
        raise ValueError("steps must be positive")
    env_cfg = env_cfg or EnvConfig()
    ppo = ppo or PPOConfig()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    venv = make_vec_env(data, train, env_cfg, randomize=randomize, seed=seed,
                        n_envs=ppo.n_envs, subproc=ppo.subproc)
    model = PPO("MlpPolicy", venv, learning_rate=_lr(ppo), n_steps=ppo.n_steps,
                batch_size=ppo.batch_size, n_epochs=ppo.n_epochs, gamma=ppo.gamma,
                ent_coef=ppo.ent_coef, policy_kwargs={"net_arch": list(ppo.net_arch)},
                seed=seed, device=ppo.device, verbose=0)
    t0 = time.monotonic()
    try:
        model.learn(total_timesteps=steps, progress_bar=False)
    finally:
        venv.close()
    model.save(str(out_file))
    return {"seed": seed, "steps_done": int(model.num_timesteps),
            "wall_clock_s": time.monotonic() - t0}
