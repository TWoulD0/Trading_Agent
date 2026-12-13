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

- Live dashboard files (``train_seed`` only): after each rollout and each validation
  check the callback hands plain numbers to ``LiveRecorder`` (``<seed>/live/``). The
  recorder only writes files; a failed write never stops training (D-096).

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
from ai_trader.dashboard.live_log import LIVE_DIR, LiveRecorder, action_mix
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
                 out_dir: Path, *, live: LiveRecorder | None = None) -> None:
        super().__init__()
        self.data, self.validation, self.cfg, self.ppo = data, validation, cfg, ppo
        self.out_dir = out_dir
        self.live = live
        self._reward_sum = 0.0
        self._reward_n = 0
        self._actions: list[np.ndarray] = []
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
        improved = m["sharpe"] > self.best_sharpe
        if improved:
            self.best_sharpe = m["sharpe"]
            self.best_step = int(self.num_timesteps)
            self.no_improve = 0
            self.model.save(str(self.out_dir / BEST_FILE))
        else:
            self.no_improve += 1
        if self.live is not None:
            self.live.validation(rec["step"], m, res["run"], res["actions"], best=improved,
                                 no_improve=self.no_improve)
        logger.info("validation at %d steps: Sharpe %.2f, net %.2f, trades %d (best %.2f)",
                    rec["step"], rec["sharpe"], rec["net_profit"], rec["trades"],
                    self.best_sharpe)

    def _on_step(self) -> bool:
        if self.live is not None:
            rewards = np.asarray(self.locals.get("rewards", ()), dtype=float)
            self._reward_sum += float(rewards.sum())
            self._reward_n += int(rewards.size)
            self._actions.append(np.asarray(self.locals.get("actions", ()), dtype=int).ravel())
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.ppo.eval_every
            self._evaluate()
            if self.no_improve >= self.ppo.patience \
                    and self.num_timesteps >= self.ppo.min_steps:
                logger.info("early stop: %d evaluations without improvement",
                            self.no_improve)
                return False
        return True

    def _on_rollout_end(self) -> None:
        if self.live is None:
            return
        # PPO losses of the previous update (SB3 logs them before the next rollout).
        stats = {k.removeprefix("train/"): float(v)
                 for k, v in self.model.logger.name_to_value.items()
                 if k.startswith("train/") and isinstance(v, int | float | np.number)}
        acts = np.concatenate(self._actions) if self._actions else np.zeros(0, dtype=int)
        mean = self._reward_sum / self._reward_n if self._reward_n else None
        self.live.rollout(int(self.num_timesteps), reward_mean=mean,
                          actions=action_mix(acts), stats=stats)
        self._reward_sum, self._reward_n, self._actions = 0.0, 0, []

    def _on_training_end(self) -> None:
        if not self.history or self.history[-1]["step"] != self.num_timesteps:
            self._evaluate()


def _lr(cfg: PPOConfig) -> Any:
    if not cfg.linear_lr_decay:
        return cfg.learning_rate
    return lambda progress_remaining: cfg.learning_rate * progress_remaining


def train_seed(data: EnvData, train: Span, validation: Span, *, seed: int, out_dir: Path,
               env_cfg: EnvConfig | None = None, randomize: RandomizeConfig | None = None,
               ppo: PPOConfig | None = None, live: bool = True,
               experiment: str = "") -> dict[str, Any]:
    """Train one seed. Writes ``best_model.zip`` and ``training.json`` to ``out_dir``
    and, with ``live``, the live dashboard files to ``out_dir/live/``."""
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
    recorder = LiveRecorder(out_dir / LIVE_DIR, seed=seed, total_steps=ppo.total_timesteps,
                            eval_every=ppo.eval_every, patience=ppo.patience,
                            min_steps=ppo.min_steps, experiment=experiment,
                            config=asdict(ppo)) if live else None
    if recorder is not None:
        recorder.start(data.md, validation)
    cb = ValidationCallback(data, validation, env_cfg, ppo, out_dir, live=recorder)
    t0 = time.monotonic()
    try:
        model.learn(total_timesteps=ppo.total_timesteps, callback=cb, progress_bar=False)
    except BaseException as exc:
        logger.error("training seed %d stopped: %s", seed, exc)
        if recorder is not None:
            recorder.fail(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        venv.close()
    wall = time.monotonic() - t0
    if not (out_dir / BEST_FILE).is_file():
        logger.error("no validation checkpoint was saved")
        if recorder is not None:
            recorder.fail("no validation checkpoint was saved")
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
    if recorder is not None:
        recorder.finish(steps_done=result["steps_done"], early_stopped=result["early_stopped"])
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
