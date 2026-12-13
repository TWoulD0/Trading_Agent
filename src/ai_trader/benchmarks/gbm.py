"""Gradient-boosting benchmark (plan §10, item 7).

Labels (triple barrier) at bar t: entry reference = open of t+1. Upper barrier
+``barrier_atr`` x ATR(14) at t, lower barrier -``barrier_atr`` x ATR, horizon
``horizon`` bars. Label 1 if the upper barrier is touched first; 0 if the lower one is
touched first or both in the same bar (we can't know the order, so we assume the bad
case); at the horizon, 1 if the close is above the entry, else 0.

Labels look into the future **by design**, so they are only used to fit, and train
rows whose label window reaches the start of the predicted span (plus the embargo) are
dropped (purge). The model is fit on the train span only and predicts the next span:
walk-forward. Position: long if P(up) > threshold, short if P(up) < 1 - threshold,
otherwise flat.
"""

from __future__ import annotations

import logging

import numpy as np

from ai_trader.benchmarks.context import BenchContext
from ai_trader.benchmarks.rules import ArrayPolicy
from ai_trader.evaluation.splits import Span
from ai_trader.features.builder import V1_INPUTS
from ai_trader.features.indicators import simple_atr

logger = logging.getLogger(__name__)

DEFAULT_HORIZON = 24
DEFAULT_BARRIER_ATR = 2.0
MIN_TRAIN_ROWS = 200


class GbmError(RuntimeError):
    """Raised when the model cannot be fit safely."""


def triple_barrier_labels(open_: np.ndarray, high: np.ndarray, low: np.ndarray,
                          close: np.ndarray, atr: np.ndarray, *, horizon: int,
                          barrier_atr: float) -> np.ndarray:
    """Label per row (1.0 / 0.0), NaN where the window is not complete or no ATR."""
    n = len(close)
    out = np.full(n, np.nan)
    for t in range(n - horizon):
        if not np.isfinite(atr[t]):
            continue
        entry = open_[t + 1]
        up, dn = entry + barrier_atr * atr[t], entry - barrier_atr * atr[t]
        label = np.nan
        for j in range(t + 1, t + horizon + 1):
            if low[j] <= dn:
                label = 0.0
                break
            if high[j] >= up:
                label = 1.0
                break
        if np.isnan(label):
            label = 1.0 if close[t + horizon] > entry else 0.0
        out[t] = label
    return out


def gbm_policy(ctx: BenchContext, train: Span, predict: Span, *, threshold: float,
               embargo_rows: int, horizon: int = DEFAULT_HORIZON,
               barrier_atr: float = DEFAULT_BARRIER_ATR, seed: int = 0) -> ArrayPolicy:
    """Fit on ``train`` (purged), predict ``predict``. Targets outside are flat."""
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415

    if predict.start < train.end:
        raise GbmError("the predicted span must come after the train span")
    b = ctx.bars
    o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    a = simple_atr(h, lo, c, 14)
    y = triple_barrier_labels(o, h, lo, c, a, horizon=horizon, barrier_atr=barrier_atr)
    x = ctx.inputs.select(V1_INPUTS).to_numpy(float)
    rows = np.arange(len(c))
    last_ok = predict.start - embargo_rows - horizon - 1
    fit = ((rows >= train.start) & (rows < train.end) & (rows <= last_ok)
           & ctx.inputs.valid & np.isfinite(y))
    if fit.sum() < MIN_TRAIN_ROWS:
        logger.error("gbm: only %d train rows", int(fit.sum()))
        raise GbmError(f"only {int(fit.sum())} train rows (need {MIN_TRAIN_ROWS})")
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=False, random_state=seed)
    model.fit(x[fit], y[fit].astype(int))
    targets = np.zeros(len(c), dtype=int)
    pred = (rows >= predict.start) & (rows < predict.end) & ctx.inputs.valid
    if pred.any():
        p_up = model.predict_proba(x[pred])[:, list(model.classes_).index(1)] \
            if 1 in model.classes_ else np.zeros(int(pred.sum()))
        targets[pred] = np.where(p_up > threshold, 1, np.where(p_up < 1 - threshold, -1, 0))
    return ArrayPolicy(f"gbm_thr{threshold}", targets)
