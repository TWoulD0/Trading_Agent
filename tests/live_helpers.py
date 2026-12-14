"""Helpers for the live dashboard tests: a live run written by the real recorder from real
simulator runs of a scripted rule on synthetic bars. **Not PPO and not real prices.**"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_trader.agents.evaluate import run_agent
from ai_trader.dashboard.live_log import LIVE_DIR, LiveRecorder, write_run_plan
from ai_trader.evaluation.metrics import run_metrics
from tests.agent_helpers import synthetic_env


def rule_act(data, threshold: float):
    """Trend rule on the scaled ema50 input (long above, short below, else flat)."""
    idx = data.input_names.index("ema50_dist")

    def act(obs):
        return 1 if obs[idx] > threshold else (2 if obs[idx] < -threshold else 0)

    return act


def write_fake_run(exp_dir: Path, *, seeds: tuple[int, ...] = (0, 1), seed: int = 0,
                   checks: int = 3, finish: bool = False, rollouts: int = 6,
                   start: str = "2022-01-02", end: str = "2022-10-01",
                   eval_every: int = 1000) -> tuple[LiveRecorder, object, object]:
    """One seed folder ``exp_dir/seed_<seed>`` with live files, plus the run plan."""
    data, pp = synthetic_env(start=start, end=end)
    val = pp.splits.validation
    write_run_plan(exp_dir, experiment="fake-rule", seeds=seeds, validation=val)
    rec = LiveRecorder(exp_dir / f"seed_{seed}" / LIVE_DIR, seed=seed,
                       total_steps=eval_every * (checks + 3), eval_every=eval_every,
                       patience=3, experiment="fake-rule",
                       config={"n_envs": 2, "learning_rate": 3e-4})
    rec.start(data.md, val)
    rng = np.random.default_rng(seed)
    best = -np.inf
    no_improve = 0
    per_check = max(1, rollouts // max(checks, 1))
    for c in range(checks):
        for r in range(per_check):
            step = c * eval_every + (r + 1) * eval_every // per_check
            rec.rollout(step, reward_mean=float(rng.normal(0, 1e-4)),
                        actions={"flat": 0.5, "long": 0.3, "short": 0.2},
                        stats={"loss": float(rng.normal()), "approx_kl": 0.01,
                               "entropy_loss": -1.0})
        ar = run_agent(rule_act(data, 0.2 * c), data, val, name="fake")
        m = run_metrics(ar.run)
        improved = m["sharpe"] > best
        best = max(best, m["sharpe"])
        no_improve = 0 if improved else no_improve + 1
        rec.validation((c + 1) * eval_every, m, ar.run, ar.actions, best=improved,
                       no_improve=no_improve)
    if finish:
        rec.finish(steps_done=checks * eval_every, early_stopped=False)
    return rec, data, pp
