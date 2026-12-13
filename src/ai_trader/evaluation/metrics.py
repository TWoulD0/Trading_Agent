"""Metrics for one run (plan §11.3) and the Deflated Sharpe Ratio (gate G9).

Daily values use the gold trading day (ends 17:00 New York). Sharpe and Sortino are
annualized with sqrt(252) from daily returns of equity (after all costs).
Win rate is for information only: it is never a goal.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.evaluation.runner import RunResult
from ai_trader.features.context import trading_clock

TRADING_DAYS_PER_YEAR = 252
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def equity_series(run: RunResult) -> pd.Series:
    """Equity at each bar close, indexed by bar open time (UTC). Last value = final."""
    eq = pd.Series([r.equity for r in run.history], index=run.times_utc, dtype=float)
    eq.iloc[-1] = run.final_equity
    return eq


def daily_equity(run: RunResult) -> pd.Series:
    eq = equity_series(run)
    day = trading_clock(pd.DatetimeIndex(eq.index)).floor("D")
    return pd.Series(eq.to_numpy(), index=day).groupby(level=0).last()


def daily_returns(run: RunResult) -> pd.Series:
    d = daily_equity(run)
    prev = np.concatenate([[run.initial_balance], d.to_numpy()[:-1]])
    return pd.Series(d.to_numpy() / prev - 1.0, index=d.index)


def sharpe(returns: np.ndarray | pd.Series, periods: int = TRADING_DAYS_PER_YEAR) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    sd = r.std(ddof=1)
    if not sd > 1e-15:
        return 0.0
    return float(r.mean() / sd * math.sqrt(periods))


def sortino(returns: np.ndarray | pd.Series, periods: int = TRADING_DAYS_PER_YEAR) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    down = math.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2)))
    if not down > 1e-15:
        return 0.0
    return float(r.mean() / down * math.sqrt(periods))


def max_drawdown(equity: np.ndarray | pd.Series) -> float:
    e = np.asarray(equity, dtype=float)
    if len(e) == 0:
        return 0.0
    peak = np.maximum.accumulate(e)
    return float(np.max((peak - e) / peak))


def _moments(r: np.ndarray) -> tuple[float, float]:
    """Skew and (non-excess) kurtosis. Normal values (0, 3) if undefined."""
    sd = r.std()
    if len(r) < 3 or not sd > 1e-15:
        return 0.0, 3.0
    z = (r - r.mean()) / sd
    return float(np.mean(z ** 3)), float(np.mean(z ** 4))


def probabilistic_sharpe(sr: float, n_obs: int, skew: float, kurt: float,
                         sr_benchmark: float = 0.0) -> float:
    """PSR (Bailey and Lopez de Prado). ``sr`` is per period (not annualized)."""
    if n_obs < 2:
        return 0.0
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if not denom > 0:
        return 0.0
    return _N.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected best per-period Sharpe of ``n_trials`` unskilled trials (False Strategy
    theorem). ``sr_variance`` is the variance of the trials' per-period Sharpe ratios."""
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    a = (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
    b = EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_variance) * (a + b)


def deflated_sharpe(returns: np.ndarray | pd.Series, n_trials: int,
                    trial_sr_variance: float) -> dict[str, float]:
    """DSR = PSR against the expected best Sharpe of ``n_trials`` lucky trials."""
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    sr = float(r.mean() / sd) if sd > 1e-15 else 0.0
    skew, kurt = _moments(r)
    sr0 = expected_max_sharpe(n_trials, trial_sr_variance)
    return {"sharpe_per_day": sr, "sr0_per_day": sr0, "n_trials": float(n_trials),
            "dsr": probabilistic_sharpe(sr, len(r), skew, kurt, sr0)}


def run_metrics(run: RunResult, regimes: pd.DataFrame | None = None) -> dict[str, Any]:
    """All §11.3 metrics for one run. ``regimes``: one label column per regime kind,
    indexed by bar row; P&L of the step t -> t+1 goes to the label at decision bar t."""
    eq = equity_series(run)
    daily = daily_returns(run)
    days = len(daily)
    init = run.initial_balance
    net = run.final_equity - init
    total_ret = run.final_equity / init - 1.0
    years = days / TRADING_DAYS_PER_YEAR
    ann = (run.final_equity / init) ** (1 / years) - 1.0 if years > 0 and \
        run.final_equity > 0 else -1.0
    mdd = max_drawdown(eq)
    pnl = np.array([tr.net_pnl for tr in run.trades])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    gross_loss = -losses.sum()
    positions = np.array([r.position for r in run.history[:-1]])
    monthly = (1 + daily).groupby(pd.DatetimeIndex(daily.index).to_period("M")).prod() - 1
    out: dict[str, Any] = {
        "policy": run.policy,
        "first_bar_utc": str(run.times_utc[0]), "last_bar_utc": str(run.times_utc[-1]),
        "days": days,
        "net_profit": net, "net_return": total_ret, "annual_return": ann,
        "sharpe": sharpe(daily), "sortino": sortino(daily),
        "calmar": ann / mdd if mdd > 0 else 0.0,
        "max_drawdown": mdd,
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss > 0 else (
            math.inf if wins.sum() > 0 else 0.0),
        "trades": len(pnl),
        "win_rate_info_only": float(len(wins) / len(pnl)) if len(pnl) else 0.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "exposure": float(np.mean(positions != 0)) if len(positions) else 0.0,
        "long_share": float(np.mean(positions > 0)) if len(positions) else 0.0,
        "short_share": float(np.mean(positions < 0)) if len(positions) else 0.0,
        "turnover_x_balance": run.history[-1].turnover / init,
        "costs": run.costs,
        "worst_month": float(monthly.min()) if len(monthly) else 0.0,
        "rejections": run.rejections,
        "invalid_rows": run.invalid_rows,
        "halted": run.halted,
    }
    if regimes is not None:
        out["by_regime"] = _by_regime(run, regimes)
    return out


def _by_regime(run: RunResult, regimes: pd.DataFrame) -> dict[str, dict[str, float]]:
    rows = np.array([r.index for r in run.history])
    eq = np.array([r.equity for r in run.history])
    step_pnl = np.diff(eq)
    decision_rows = rows[:-1]
    out: dict[str, dict[str, float]] = {}
    for col in regimes.columns:
        labels = regimes[col].to_numpy()[decision_rows]
        res: dict[str, float] = {}
        for lab in pd.unique(labels):
            res[str(lab)] = float(step_pnl[labels == lab].sum())
        out[col] = res
    return out
