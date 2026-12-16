"""Run a policy through the M2 simulator over one span of bars.

A policy is asked at the close of each bar ``t`` for a target (-1 / 0 / +1). It gets
the bar index and the simulator's current position, and nothing from after ``t``.
Rules the runner adds (fail closed):

- On rows where an input is missing (``valid`` is False) the target is "keep the
  current position" and the row is counted.
- ``delay_bars`` (stress test): the target decided at ``t`` is used ``delay_bars``
  bars later.
- The last decision of the span is always flat, so the run ends without an open
  position. If the market is closed at that moment the position is valued at the
  close (long at bid, short at ask) minus the exit slippage.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from ai_trader.environments.market_data import CostConfig, MarketData
from ai_trader.environments.simulator import (
    FLAT,
    Simulator,
    StepRecord,
    Trade,
    TradeManagement,
)
from ai_trader.environments.specs import AccountSpec, SymbolSpec
from ai_trader.risk.sizing import RiskConfig

logger = logging.getLogger(__name__)


class Policy(Protocol):
    name: str

    def decide(self, t: int, position: int) -> int:
        """Target at the close of bar ``t`` (uses data up to ``t`` only)."""
        ...


class RunError(RuntimeError):
    """Raised when a run cannot be done safely."""


def _fail(msg: str) -> RunError:
    logger.error(msg)
    return RunError(msg)


@dataclass
class RunResult:
    policy: str
    start: int
    end: int
    history: list[StepRecord]
    trades: list[Trade]
    costs: dict[str, float]
    rejections: dict[str, int]
    invalid_rows: int
    initial_balance: float
    final_equity: float  # after the forced flat (or the liquidation value)
    halted: bool
    times_utc: pd.DatetimeIndex  # bar open times of ``history`` rows (UTC)


def run_policy(policy: Policy, md: MarketData, spec: SymbolSpec, start: int, end: int, *,
               valid: np.ndarray | None = None, account: AccountSpec | None = None,
               costs: CostConfig | None = None, risk: RiskConfig | None = None,
               delay_bars: int = 0, stop_atr: np.ndarray | None = None,
               management: TradeManagement | None = None,
               stop_levels: tuple[np.ndarray, np.ndarray] | None = None,
               swap_ref_price: float | None = None) -> RunResult:
    """Run ``policy`` on rows ``start .. end-1`` (the state is marked at each close).

    ``costs`` must be the same config that built ``md`` (slippage and commission live
    here, the spread lives in ``md``). ``stop_atr``, ``management``, ``stop_levels``,
    ``swap_ref_price``: see ``Simulator``.
    """
    if not 0 <= start < end - 1 or end > len(md):
        raise _fail(f"bad span {start}..{end} for {len(md)} bars")
    if delay_bars < 0:
        raise _fail("delay_bars must not be negative")
    sim = Simulator(md, spec, account=account, costs=costs, risk=risk, stop_atr=stop_atr,
                    management=management, stop_levels=stop_levels,
                    swap_ref_price=swap_ref_price)
    sim.reset(start)
    pending: deque[int] = deque([FLAT] * delay_bars)
    invalid = 0
    for t in range(start, end - 1):
        if sim.done:
            break
        pos = sim.history[-1].position
        if valid is not None and not valid[t]:
            target = pos
            invalid += 1
        else:
            target = int(policy.decide(t, pos))
        if delay_bars:
            pending.append(target)
            target = pending.popleft()
        final = t == end - 2
        if final:
            target = FLAT
        sim.step(target, final=final)
    sim.reconcile()
    last = sim.history[-1]
    final = last.equity
    if sim.position is not None:
        slip = sim.costs.slippage_points * spec.point * spec.contract_size * sim.position.lots
        final -= slip
        logger.info("%s: span ended with an open position (market closed); valued at the "
                    "close minus slippage", policy.name)
    rej: dict[str, int] = {}
    for r in sim.rejections:
        rej[r.reason] = rej.get(r.reason, 0) + 1
    costs = sim.cost_totals
    return RunResult(
        policy=policy.name, start=start, end=end, history=sim.history,
        trades=sim.trades,
        costs={"spread": costs.spread, "slippage": costs.slippage,
               "commission": costs.commission, "swap_paid": costs.swap_paid,
               "swap_earned": costs.swap_earned, "total": costs.total_costs},
        rejections=rej, invalid_rows=invalid,
        initial_balance=sim.account.initial_balance, final_equity=final,
        halted=sim.halted,
        times_utc=md.open_utc[[r.index for r in sim.history]],
    )
