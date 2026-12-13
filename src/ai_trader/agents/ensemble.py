"""Seed ensemble (plan §9.7): the frozen seeds of one setup vote on each decision.

Rule (fixed in ``docs/M5_PLAN.md`` before any M5 result): every member gives its
deterministic action; the action with **more than half** of the votes wins. Without such
a majority the ensemble goes **flat** (fail closed: no position when the seeds disagree).
Members never learn; the ensemble is only a vote.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from ai_trader.agents.evaluate import ActFn

logger = logging.getLogger(__name__)

FLAT_ACTION = 0
MIN_MEMBERS = 3


def majority_action(votes: Sequence[int]) -> int:
    """The action with more than half of ``votes``, else flat (0)."""
    if not votes:
        logger.error("majority vote needs at least one vote")
        raise ValueError("majority vote needs at least one vote")
    counts = np.bincount(np.asarray(votes, dtype=int), minlength=3)
    if len(counts) > 3 or (np.asarray(votes) < 0).any():
        logger.error("votes must be actions 0, 1 or 2: %s", list(votes))
        raise ValueError("votes must be actions 0, 1 or 2")
    best = int(np.argmax(counts))
    return best if counts[best] * 2 > len(votes) else FLAT_ACTION


def ensemble_act(members: Sequence[ActFn]) -> ActFn:
    """An ``obs -> action`` function that asks every member and takes the majority."""
    if len(members) < MIN_MEMBERS:
        logger.error("an ensemble needs at least %d members, got %d", MIN_MEMBERS,
                     len(members))
        raise ValueError(f"an ensemble needs at least {MIN_MEMBERS} members")
    acts = tuple(members)

    def act(obs: np.ndarray) -> int:
        return majority_action([int(m(obs)) for m in acts])

    return act
