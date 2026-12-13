"""The Gymnasium trading environment for the PPO agent (plan §9.3-9.6).

At the close of each H1 bar ``t`` the agent sees the scaled market inputs of row ``t``
(scaler fit on TRAIN only) plus its own position and account state, and picks an
action: ``0`` flat, ``1`` long, ``2`` short (``Discrete(3)``). Choosing the current side
again means hold. The M2 simulator fills the target at the open of ``t+1``.

Plain risk rules sit **outside** the model and can override it (every override is
counted in ``overrides``):

- ``daily_loss``: today's P&L <= -2% of the equity at the start of the gold trading day
  -> forced flat, no new entries until the next trading day.
- ``spread``: the spread of bar ``t`` is above ``spread_ceiling_x`` x the TRAIN median
  for that UTC hour -> no new entry (exits are allowed).
- ``near_break``: the next fill would be within ``no_entry_hours_before_break`` of the
  daily break -> no new entry.
- ``invalid_row``: an input is missing on row ``t`` -> keep the current position
  (the same rule as the M3 runner).

Reward (plan §9.4): ``r = c * log(E_{t+1} / E_t) - lambda_dd * max(0, DD_{t+1} - DD_t)``
with equity after all costs, minus ``c * trade_cost_penalty * trading_costs / E_t``
(M5, D-069: the spread, slippage and commission paid in the step count once more in the
reward; the equity is not changed, so the account is still charged only once). Nothing
rewards trades or win rate.

Decision interval (M5, D-069): with ``decision_every = k`` the agent decides at every
``k``-th bar and the target is kept for ``k`` bars (one ``step`` = ``k`` bars, the reward
is the sum over them). The risk rules and the stop still act on every bar. The last decision of
an episode is always flat (the open position is closed and pays its exit cost). If the
market is closed at that moment the position is valued at the close minus the exit
slippage, like the M3 runner. Equity <= 0 or a non-finite value ends the episode.

Training uses a harder world (plan §9.6, ``RandomizeConfig``): per episode a random
spread factor (0.8-2.0), slippage (0-2x), commission and swap (+-20%), small input noise
and a 5% chance per step that the fill uses the previous step's choice (1-bar delay).
Validation and test runs use ``randomize=None`` (realistic costs, deterministic).

Episodes start at a random row inside the allowed span and never cross its end. A span
that reaches ``forbid_from`` (the sealed test) is refused.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from ai_trader.environments.market_data import CostConfig, MarketData, prepare_market_data
from ai_trader.environments.simulator import FLAT, LONG, SHORT, Simulator
from ai_trader.environments.specs import AccountSpec, SymbolSpec
from ai_trader.evaluation.runner import RunResult
from ai_trader.evaluation.splits import Span, trading_days
from ai_trader.features.builder import InputSet
from ai_trader.features.scaler import TrainScaler
from ai_trader.risk.sizing import RiskConfig

logger = logging.getLogger(__name__)

ACTION_TO_TARGET: tuple[int, int, int] = (FLAT, LONG, SHORT)
TARGET_TO_ACTION = {FLAT: 0, LONG: 1, SHORT: 2}
ACCOUNT_INPUTS: tuple[str, ...] = (
    "pos_side", "pos_pnl_r", "pos_bars", "pos_stop_atr", "acct_drawdown",
    "acct_day_pnl_vs_brake", "acct_brake_active",
)
OVERRIDE_KINDS = ("daily_loss", "spread", "near_break", "invalid_row")


class EnvError(RuntimeError):
    """Raised on misuse or when a run would break the protocol."""


def _fail(msg: str) -> EnvError:
    logger.error(msg)
    return EnvError(msg)


@dataclass(frozen=True)
class RewardConfig:
    scale: float = 100.0  # c: scales the tiny hourly log returns
    lambda_dd: float = 10.0  # small; tuned on validation only (M5)
    trade_cost_penalty: float = 0.0  # M5: extra reward penalty, x trading costs paid

    def __post_init__(self) -> None:
        if self.scale <= 0 or self.lambda_dd < 0 or self.trade_cost_penalty < 0:
            raise _fail("reward scale must be > 0; lambda_dd and trade_cost_penalty >= 0")


@dataclass(frozen=True)
class BrakeConfig:
    daily_loss: float = 0.02
    spread_ceiling_x: float = 3.0
    no_entry_hours_before_break: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.daily_loss < 1:
            raise _fail("daily_loss brake must be in (0, 1)")
        if not self.spread_ceiling_x > 1:
            raise _fail("spread_ceiling_x must be above 1")
        if self.no_entry_hours_before_break < 0:
            raise _fail("no_entry_hours_before_break must not be negative")


@dataclass(frozen=True)
class RandomizeConfig:
    """The harder training world (plan §9.6). Ranges are (low, high) of a uniform draw."""

    spread_factor: tuple[float, float] = (0.8, 2.0)
    slippage_factor: tuple[float, float] = (0.0, 2.0)
    commission_factor: tuple[float, float] = (0.8, 1.2)
    swap_factor: tuple[float, float] = (0.8, 1.2)
    obs_noise: float = 0.03  # share of each input's TRAIN std
    delay_prob: float = 0.05

    def __post_init__(self) -> None:
        for key in ("spread_factor", "slippage_factor", "commission_factor", "swap_factor"):
            lo, hi = getattr(self, key)
            if not 0 <= lo <= hi:
                raise _fail(f"{key} must be 0 <= low <= high")
        if not 0 <= self.delay_prob <= 1 or self.obs_noise < 0:
            raise _fail("delay_prob must be in [0, 1] and obs_noise >= 0")


@dataclass(frozen=True)
class EnvConfig:
    episode_bars: int | None = 1000  # None: one episode over the whole span
    reward: RewardConfig = field(default_factory=RewardConfig)
    brakes: BrakeConfig = field(default_factory=BrakeConfig)
    decision_every: int = 1  # bars per decision (M5); 1 = decide at every bar

    def __post_init__(self) -> None:
        if self.episode_bars is not None and self.episode_bars < 2:
            raise _fail("episode_bars must be at least 2")
        if self.decision_every < 1:
            raise _fail("decision_every must be at least 1")


@dataclass
class EnvData:
    """Everything the environment reads, built once per bar table and cost config."""

    bars: pd.DataFrame
    spec: SymbolSpec
    account: AccountSpec
    costs: CostConfig
    risk: RiskConfig
    md: MarketData
    input_names: tuple[str, ...]
    obs_market: np.ndarray  # float32, rows x inputs, scaled; 0 where invalid
    valid: np.ndarray  # bool per row
    input_std: np.ndarray  # std of each scaled input on TRAIN rows (for noise)
    day: np.ndarray  # int trading-day number per row
    hours_to_break: np.ndarray  # hours from the close of t to the daily break
    spread_normal: np.ndarray  # TRAIN median spread for the UTC hour of each row
    forbid_from: int  # first row of the sealed test: never used here
    profile_points: pd.Series | None = None

    @property
    def n_obs(self) -> int:
        return self.obs_market.shape[1] + len(ACCOUNT_INPUTS)

    def with_costs(self, costs: CostConfig) -> EnvData:
        """Same data with other costs (stress tests). Rebuilds the cost spread."""
        md = prepare_market_data(self.bars, self.spec, costs,
                                 profile_points=self.profile_points)
        return replace(self, costs=costs, md=md)


def build_env_data(bars: pd.DataFrame, inputs: InputSet, scaler: TrainScaler, *,
                   names: tuple[str, ...], spec: SymbolSpec, md: MarketData,
                   train: Span, forbid_from: int, costs: CostConfig,
                   account: AccountSpec | None = None, risk: RiskConfig | None = None,
                   profile_points: pd.Series | None = None) -> EnvData:
    """Scale the inputs with the TRAIN scaler and add the per-row brake helpers."""
    bars = bars.reset_index(drop=True)
    if len(bars) != len(md) or len(bars) != len(inputs.frame):
        raise _fail("bars, inputs and market data have different lengths")
    if train.end > forbid_from:
        raise _fail("TRAIN reaches the sealed test: refused")
    if list(names) != scaler.columns:
        raise _fail("input list does not match the scaler (refuse to guess)")
    scaled = scaler.transform(inputs.select(names)).to_numpy(dtype=float)
    valid = inputs.valid & np.isfinite(scaled).all(axis=1)
    obs = np.where(valid[:, None], scaled, 0.0).astype(np.float32)
    tr = train.mask(len(bars)) & valid
    std = obs[tr].std(axis=0) if tr.any() else np.ones(obs.shape[1])
    hour = pd.DatetimeIndex(bars["time_utc"]).hour.to_numpy()
    spread = md.spread_points
    med = pd.Series(spread[tr]).groupby(hour[tr]).median()
    overall = float(np.median(spread[tr])) if tr.any() else float(np.median(spread))
    normal = np.array([float(med.get(h, overall)) for h in hour])
    days = trading_days(bars["time_utc"]).astype("int64")
    return EnvData(
        bars=bars, spec=spec, account=account or AccountSpec(), costs=costs,
        risk=risk or RiskConfig(), md=md, input_names=tuple(names), obs_market=obs,
        valid=valid, input_std=np.where(std > 1e-9, std, 1.0).astype(np.float32),
        day=days, hours_to_break=inputs.frame["hours_to_break"].to_numpy(float) * 24.0,
        spread_normal=normal, forbid_from=forbid_from, profile_points=profile_points,
    )


class TradingEnv(gym.Env):
    """One account, one gold symbol, at most one position (see module doc)."""

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012

    def __init__(self, data: EnvData, span: Span, config: EnvConfig | None = None,
                 randomize: RandomizeConfig | None = None, delay_bars: int = 0) -> None:
        super().__init__()
        if span.end > data.forbid_from:
            raise _fail(f"span {span.name} reaches the sealed test: refused")
        if not 0 <= span.start < span.end - 1 or span.end > len(data.md):
            raise _fail(f"bad span {span.start}..{span.end}")
        self.data = data
        self.span = span
        self.config = config or EnvConfig()
        self.randomize = randomize
        if delay_bars < 0:
            raise _fail("delay_bars must not be negative")
        self.delay_bars = delay_bars
        ep = self.config.episode_bars
        if ep is not None and ep + 1 > span.rows:
            raise _fail(f"span {span.name} has {span.rows} rows: too short for "
                        f"{ep}-bar episodes")
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(data.n_obs,),
                                            dtype=np.float32)
        self.sim: Simulator | None = None
        self.overrides: dict[str, int] = dict.fromkeys(OVERRIDE_KINDS, 0)
        self.episode_costs: dict[str, float] = {}

    # ----- episode setup ---------------------------------------------------------
    def _episode_world(self) -> tuple[MarketData, SymbolSpec, CostConfig]:
        d = self.data
        if self.randomize is None:
            return d.md, d.spec, d.costs
        rz, rng = self.randomize, self.np_random
        sf = float(rng.uniform(*rz.spread_factor))
        md = replace(d.md, spread_points=d.md.spread_points * sf)
        costs = replace(d.costs,
                        slippage_points=d.costs.slippage_points
                        * float(rng.uniform(*rz.slippage_factor)),
                        commission_per_lot_side=d.costs.commission_per_lot_side
                        * float(rng.uniform(*rz.commission_factor)))
        swf = float(rng.uniform(*rz.swap_factor))
        spec = replace(d.spec, swap_long_points=d.spec.swap_long_points * swf,
                       swap_short_points=d.spec.swap_short_points * swf)
        self.episode_costs = {"spread_factor": sf, "slippage_points": costs.slippage_points,
                              "swap_factor": swf}
        return md, spec, costs

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        md, spec, costs = self._episode_world()
        self.sim = Simulator(md, spec, account=self.data.account, costs=costs,
                             risk=self.data.risk)
        ep = self.config.episode_bars
        if ep is None:
            start, self.last_decision = self.span.start, self.span.end - 2
        else:
            hi = self.span.end - ep - 1  # last start that leaves ep decisions in the span
            start = int(self.np_random.integers(self.span.start, hi + 1))
            self.last_decision = start + ep - 1
        self.sim.reset(start)
        self.overrides = dict.fromkeys(OVERRIDE_KINDS, 0)
        self.invalid_rows = 0
        self.day_start_equity = self.sim.history[-1].equity
        self.current_day = int(self.data.day[start])
        self.brake_active = False
        self.last_choice = FLAT
        self.pending: deque[int] = deque([FLAT] * self.delay_bars)
        self.entry_t: int | None = None
        self.final_equity: float | None = None
        return self._obs(), {"start": start}

    # ----- observation -----------------------------------------------------------
    def _account_obs(self) -> np.ndarray:
        sim = self.sim
        assert sim is not None
        rec = sim.history[-1]
        t = rec.index
        pos = sim.position
        pnl_r = bars_in = stop_atr = 0.0
        if pos is not None:
            risk_usd = abs(pos.entry_price - pos.stop) * self.data.spec.contract_size \
                * pos.lots
            pnl_r = rec.unrealized / risk_usd if risk_usd > 0 else 0.0
            bars_in = (t - (self.entry_t if self.entry_t is not None else t)) / 100.0
            a = float(sim.atr[t])
            if math.isfinite(a) and a > 0:
                stop_atr = abs(float(self.data.md.close[t]) - pos.stop) / a
        day_pnl = rec.equity / self.day_start_equity - 1.0 if self.day_start_equity > 0 \
            else -1.0
        vals = [rec.position, np.clip(pnl_r, -5, 5), np.clip(bars_in, 0, 5),
                np.clip(stop_atr, 0, 10), np.clip(rec.drawdown / 0.05, 0, 5),
                np.clip(day_pnl / self.data_brake, -5, 5), float(self.brake_active)]
        return np.asarray(vals, dtype=np.float32)

    @property
    def data_brake(self) -> float:
        return self.config.brakes.daily_loss

    def _obs(self) -> np.ndarray:
        assert self.sim is not None
        t = self.sim.history[-1].index
        x = self.data.obs_market[t].copy()
        if self.randomize is not None and self.randomize.obs_noise > 0:
            x += (self.np_random.normal(0.0, 1.0, x.shape) * self.randomize.obs_noise
                  * self.data.input_std).astype(np.float32)
        return np.concatenate([x, self._account_obs()])

    # ----- risk rules (outside the model) ----------------------------------------
    def _update_day(self, t: int, equity: float) -> None:
        if int(self.data.day[t]) != self.current_day:
            self.current_day = int(self.data.day[t])
            self.day_start_equity = equity
            self.brake_active = False
        if equity <= self.day_start_equity * (1.0 - self.config.brakes.daily_loss):
            self.brake_active = True

    def _apply_rules(self, t: int, position: int, target: int) -> int:
        d, b = self.data, self.config.brakes
        if not d.valid[t]:
            self.invalid_rows += 1
            self.overrides["invalid_row"] += 1
            return position
        if self.brake_active:
            if target != FLAT:
                self.overrides["daily_loss"] += 1
            return FLAT
        new_entry = target not in (FLAT, position)
        if not new_entry:
            return target
        if d.md.spread_points[t] > b.spread_ceiling_x * d.spread_normal[t]:
            self.overrides["spread"] += 1
            return FLAT
        if d.hours_to_break[t] <= b.no_entry_hours_before_break:
            self.overrides["near_break"] += 1
            return FLAT
        return target

    def _executed(self, choice: int) -> int:
        """The choice after the random 1-bar fill delay (training) or a fixed delay."""
        if self.randomize is not None and self.np_random.random() < self.randomize.delay_prob:
            executed = self.last_choice  # 1-bar delayed fill
        else:
            executed = choice
        self.last_choice = choice
        if self.delay_bars:
            self.pending.append(executed)
            executed = self.pending.popleft()
        return executed

    # ----- the step --------------------------------------------------------------
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.sim is None or self.final_equity is not None:
            raise _fail("call reset() first")
        a = int(action)
        if a not in (0, 1, 2):
            raise _fail(f"action must be 0, 1 or 2, got {action!r}")
        choice = ACTION_TO_TARGET[a]
        reward = 0.0
        for _ in range(self.config.decision_every):
            r, terminated, truncated, info = self._bar_step(choice)
            reward += r
            if terminated or truncated:
                break
        return self._obs(), float(reward), bool(terminated), \
            bool(truncated and not terminated), info

    def _bar_step(self, choice: int) -> tuple[float, bool, bool, dict[str, Any]]:
        """One bar: the risk rules, the simulator step and the bar's reward."""
        sim = self.sim
        assert sim is not None
        before = sim.history[-1]
        t = before.index
        costs_before = self._trading_costs()
        executed = self._executed(choice)
        self._update_day(t, before.equity)
        target = self._apply_rules(t, before.position, executed)
        last = t >= self.last_decision
        if last:
            target = FLAT
        rec = sim.step(target)
        if sim.position is not None and before.position != rec.position:
            self.entry_t = rec.index
        elif sim.position is None:
            self.entry_t = None
        equity = rec.equity
        if last and sim.position is not None:  # market closed: liquidation value
            equity -= sim.costs.slippage_points * self.data.spec.point \
                * self.data.spec.contract_size * sim.position.lots
        terminated = sim.halted or not math.isfinite(equity) or equity <= 0
        if terminated:
            logger.warning("episode ended early at bar %d: equity %.2f", rec.index, equity)
        rc = self.config.reward
        if before.equity > 0 and equity > 0 and math.isfinite(equity):
            r = rc.scale * math.log(equity / before.equity)
            if rc.trade_cost_penalty:
                paid = self._trading_costs() - costs_before
                r -= rc.scale * rc.trade_cost_penalty * paid / before.equity
        else:
            r = -rc.scale  # wiped out: a large, finite penalty
        dd_now = max(0.0, (rec.peak_equity - equity) / rec.peak_equity) \
            if rec.peak_equity > 0 else 1.0
        r -= rc.lambda_dd * max(0.0, dd_now - before.drawdown)
        truncated = last or sim.done
        if terminated or truncated:
            self.final_equity = equity
        info = {"equity": equity, "position": rec.position, "events": rec.events,
                "overrides": dict(self.overrides)}
        return r, terminated, truncated, info

    def _trading_costs(self) -> float:
        """Spread, slippage and commission paid so far (swap is a holding cost)."""
        assert self.sim is not None
        c = self.sim.cost_totals
        return c.spread + c.slippage + c.commission

    # ----- results ---------------------------------------------------------------
    def run_result(self, name: str) -> RunResult:
        """The finished episode as an M3 ``RunResult`` (for the M3 metrics)."""
        sim = self.sim
        if sim is None or self.final_equity is None:
            raise _fail("episode is not finished")
        sim.reconcile()
        rej: dict[str, int] = {}
        for r in sim.rejections:
            rej[r.reason] = rej.get(r.reason, 0) + 1
        c = sim.cost_totals
        return RunResult(
            policy=name, start=sim.history[0].index, end=sim.history[-1].index + 1,
            history=sim.history, trades=sim.trades,
            costs={"spread": c.spread, "slippage": c.slippage, "commission": c.commission,
                   "swap_paid": c.swap_paid, "swap_earned": c.swap_earned,
                   "total": c.total_costs},
            rejections=rej, invalid_rows=self.invalid_rows,
            initial_balance=sim.account.initial_balance, final_equity=self.final_equity,
            halted=sim.halted,
            times_utc=self.data.md.open_utc[[r.index for r in sim.history]],
        )
