"""Behavior checks (plan §9.8): does the agent trade like a sane trader?

All checks read a finished run (an M3 ``RunResult``), the agent's chosen actions and
the input table. They never change the agent. ``warnings`` lists the failure patterns
of plan §9.5: always flat, always long, always short, flip-flopping and huge turnover.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.agents.evaluate import ActFn, run_agent
from ai_trader.environments.trading_env import EnvConfig, EnvData
from ai_trader.evaluation.metrics import daily_returns, run_metrics
from ai_trader.evaluation.runner import RunResult
from ai_trader.evaluation.splits import Span
from ai_trader.features.time_features import SESSIONS_UTC

logger = logging.getLogger(__name__)

ALWAYS_FLAT_EXPOSURE = 0.01
ONE_SIDE_SHARE = 0.95
FLIP_FLOP_MEDIAN_BARS = 2.0
HUGE_TURNOVER_PER_YEAR = 500.0  # traded notional / balance per year
TOP_TRADES = 10


def _session(hour: int) -> str:
    names = [n for n, (a, b) in SESSIONS_UTC.items() if a <= hour < b]
    return "+".join(names) if names else "off"


def _step_pnl(run: RunResult) -> tuple[np.ndarray, np.ndarray]:
    rows = np.array([r.index for r in run.history])
    eq = np.array([r.equity for r in run.history])
    return rows[:-1], np.diff(eq)


def holding_bars(run: RunResult) -> np.ndarray:
    return np.array([t.exit_index - t.entry_index for t in run.trades], dtype=float)


def _pnl_by(labels: np.ndarray, pnl: np.ndarray) -> dict[str, float]:
    return {str(k): float(pnl[labels == k].sum()) for k in pd.unique(labels)}


def behavior_report(run: RunResult, actions: np.ndarray, inputs: pd.DataFrame,
                    bars: pd.DataFrame) -> dict[str, Any]:
    """Behavior summary of one run. ``inputs``: unscaled input table, rows = bars."""
    m = run_metrics(run)
    hold = holding_bars(run)
    days = max(1, m["days"])
    rows, pnl = _step_pnl(run)
    times = pd.DatetimeIndex(bars["time_utc"]).take(rows)
    by_session = _pnl_by(np.array([_session(h) for h in (times + pd.Timedelta(hours=1)).hour]),
                         pnl)
    by_weekday = _pnl_by(np.asarray(times.day_name()), pnl)
    daily = daily_returns(run)
    close = bars["close"].to_numpy(float)
    month = times.tz_convert(None).to_period("M")
    gold_month = pd.Series(close[rows], index=month).groupby(level=0).agg(["first", "last"])
    up_months = set(gold_month.index[gold_month["last"] >= gold_month["first"]])
    month_lab = np.array(["gold_up_month" if p in up_months else "gold_down_month"
                          for p in month])
    spread_atr = inputs["spread_atr"].to_numpy(float)
    wide = spread_atr > np.nanquantile(spread_atr[rows], 0.8) if len(rows) else spread_atr > 0
    entries = np.array([t.entry_index - 1 for t in run.trades], dtype=int)
    wide_rows = int(wide[rows].sum())
    normal_rows = len(rows) - wide_rows
    entry_rate_wide = float(wide[entries].sum() / wide_rows) if wide_rows else 0.0
    entry_rate_normal = float((~wide[entries]).sum() / normal_rows) if normal_rows else 0.0
    turnover_year = m["turnover_x_balance"] / (days / 252.0)
    warnings: list[str] = []
    if m["exposure"] < ALWAYS_FLAT_EXPOSURE:
        warnings.append("always_flat")
    if m["exposure"] > 0 and m["long_share"] / m["exposure"] > ONE_SIDE_SHARE \
            and m["exposure"] > 0.5:
        warnings.append("always_long")
    if m["exposure"] > 0 and m["short_share"] / m["exposure"] > ONE_SIDE_SHARE \
            and m["exposure"] > 0.5:
        warnings.append("always_short")
    if len(hold) and float(np.median(hold)) <= FLIP_FLOP_MEDIAN_BARS:
        warnings.append("flip_flop")
    if turnover_year > HUGE_TURNOVER_PER_YEAR:
        warnings.append("huge_turnover")
    counts = np.bincount(actions, minlength=3) if len(actions) else np.zeros(3, int)
    return {
        "trades": m["trades"],
        "trades_per_month": m["trades"] / (days / 21.0),
        "holding_bars_median": float(np.median(hold)) if len(hold) else 0.0,
        "holding_bars_mean": float(hold.mean()) if len(hold) else 0.0,
        "exposure": m["exposure"], "long_share": m["long_share"],
        "short_share": m["short_share"],
        "action_share": {"flat": float(counts[0] / max(1, counts.sum())),
                         "long": float(counts[1] / max(1, counts.sum())),
                         "short": float(counts[2] / max(1, counts.sum()))},
        "turnover_x_balance_per_year": turnover_year,
        "pnl_by_session": by_session, "pnl_by_weekday": by_weekday,
        "pnl_by_gold_month": _pnl_by(month_lab, pnl),
        "worst_day": float(daily.min()) if len(daily) else 0.0,
        "entry_rate_wide_spread": entry_rate_wide,
        "entry_rate_normal_spread": entry_rate_normal,
        "trades_less_when_spread_wide": entry_rate_wide <= entry_rate_normal,
        "warnings": warnings,
    }


def extreme_trades(run: RunResult, inputs: pd.DataFrame, bars: pd.DataFrame,
                   n: int = TOP_TRADES) -> dict[str, list[dict[str, Any]]]:
    """The ``n`` best and worst trades with the input values at the decision bar."""
    trades = sorted(run.trades, key=lambda t: t.net_pnl)

    def row(t: Any) -> dict[str, Any]:
        d = t.entry_index - 1  # the decision was made at the close of the bar before
        return {"side": "long" if t.side > 0 else "short",
                "entry_utc": t.entry_time_utc, "exit_utc": t.exit_time_utc,
                "net_pnl": t.net_pnl, "exit_reason": t.exit_reason,
                "bars_held": t.exit_index - t.entry_index,
                "decision_bar_utc": str(bars["time_utc"].iloc[d]),
                "inputs": {k: float(v) for k, v in inputs.iloc[d].items()}}

    return {"best": [row(t) for t in reversed(trades[-n:])],
            "worst": [row(t) for t in trades[:n]]}


def seed_agreement(actions: list[np.ndarray]) -> dict[str, float]:
    """Share of decisions where two seeds chose the same action (pairwise)."""
    out: dict[str, float] = {}
    for (i, a), (j, b) in combinations(enumerate(actions), 2):
        k = min(len(a), len(b))
        out[f"{i}-{j}"] = float(np.mean(a[:k] == b[:k])) if k else 0.0
    vals = list(out.values())
    out["mean"] = float(np.mean(vals)) if vals else 1.0
    return out


def group_importance(act: ActFn, data: EnvData, span: Span,
                     groups: dict[str, tuple[str, ...]], *, seed: int = 0,
                     config: EnvConfig | None = None) -> dict[str, dict[str, float]]:
    """Permutation importance by input group: shuffle the group's rows inside ``span``
    and measure the change in validation Sharpe and net profit (plan §9.8)."""
    base = run_metrics(run_agent(act, data, span, config=config).run)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float]] = {}
    names = list(data.input_names)
    for group, cols in groups.items():
        idx = [names.index(c) for c in cols if c in names]
        if not idx:
            continue
        obs = data.obs_market.copy()
        perm = rng.permutation(np.arange(span.start, span.end))
        obs[span.start:span.end, idx] = data.obs_market[perm][:, idx]
        m = run_metrics(run_agent(act, replace(data, obs_market=obs), span,
                                  config=config).run)
        out[group] = {"sharpe_drop": base["sharpe"] - m["sharpe"],
                      "net_profit_drop": base["net_profit"] - m["net_profit"]}
    return out
