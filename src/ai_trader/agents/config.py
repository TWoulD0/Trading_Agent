"""Agent settings that need no PyTorch (so configs, bundles and reports work without it)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

BEST_FILE = "best_model.zip"


def _fail(msg: str) -> ValueError:
    logger.error(msg)
    return ValueError(msg)


@dataclass(frozen=True)
class PPOConfig:
    total_timesteps: int = 2_000_000
    n_envs: int = 8
    subproc: bool = True
    net_arch: tuple[int, ...] = (128, 128)
    gamma: float = 0.99
    n_steps: int = 2048  # per environment
    batch_size: int = 256
    n_epochs: int = 10
    ent_coef: float = 0.005
    learning_rate: float = 3e-4
    linear_lr_decay: bool = True
    eval_every: int = 100_000  # environment steps (all environments together)
    patience: int = 5  # evaluations without a better validation Sharpe
    min_steps: int = 0  # M5: never stop early before this many steps
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.total_timesteps < 1 or self.n_envs < 1 or self.eval_every < 1:
            raise _fail("total_timesteps, n_envs and eval_every must be positive")
        if (self.n_steps * self.n_envs) % self.batch_size:
            raise _fail("n_steps * n_envs must be a multiple of batch_size")
        if self.patience < 1:
            raise _fail("patience must be at least 1")
        if self.min_steps < 0:
            raise _fail("min_steps must not be negative")
