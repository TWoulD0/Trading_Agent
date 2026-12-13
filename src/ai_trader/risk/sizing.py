"""Emergency stop and position sizing (plan §8.3, §8.4, §12).

These are plain rules outside the model. The model only says flat / long / short.

- Stop: ``stop_atr_mult`` x ATR(H1) away from the entry fill (default 3 x ATR(14)).
- Size: hitting the stop loses ``risk_fraction`` of equity (default 0.25%). Capped by
  ``max_exposure`` x equity notional, by a share of free margin, and by the symbol's
  max volume. Rounded **down** to the volume step. Below the minimum volume: no trade.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from ai_trader.environments.specs import AccountSpec, SymbolSpec

logger = logging.getLogger(__name__)

DEFAULT_RISK_FRACTION = 0.0025
# Plan §8.4: if XM's minimum lot makes 0.25% impossible, the owner may approve up to 0.5%.
MAX_RISK_FRACTION = 0.005
_VOLUME_EPS = 1e-9


class RiskConfigError(ValueError):
    """Raised when risk settings are outside the allowed range."""


def _fail(msg: str) -> RiskConfigError:
    logger.error(msg)
    return RiskConfigError(msg)


@dataclass(frozen=True)
class RiskConfig:
    risk_fraction: float = DEFAULT_RISK_FRACTION
    stop_atr_mult: float = 3.0
    atr_period: int = 14
    max_exposure: float = 1.0  # notional / equity
    margin_buffer: float = 0.5  # use at most this share of free margin
    # Fixed lot size instead of risk sizing (benchmarks and cost tests). Still capped and
    # rounded like a risk-sized order.
    fixed_lots: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.risk_fraction <= MAX_RISK_FRACTION:
            raise _fail(f"risk_fraction must be in (0, {MAX_RISK_FRACTION}], "
                        f"got {self.risk_fraction}")
        if not self.stop_atr_mult > 0:
            raise _fail("stop_atr_mult must be positive (every position needs a stop)")
        if self.atr_period < 1:
            raise _fail("atr_period must be at least 1")
        if not 0 < self.max_exposure <= 1.0:
            raise _fail("max_exposure must be in (0, 1.0]")
        if not 0 < self.margin_buffer <= 1.0:
            raise _fail("margin_buffer must be in (0, 1.0]")
        if self.fixed_lots is not None and not self.fixed_lots > 0:
            raise _fail("fixed_lots must be positive when set")


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True range per bar. The first bar uses high - low (no previous close)."""
    prev_close = np.concatenate([[np.nan], close[:-1]])
    tr = np.fmax(high - low, np.fmax(np.abs(high - prev_close), np.abs(low - prev_close)))
    tr[0] = high[0] - low[0]
    return tr


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Simple-mean ATR. Value at ``t`` uses bars ``t-period+1 .. t`` only (causal).

    The first ``period`` values are NaN (the first true range has no previous close).
    """
    tr = true_range(high, low, close)
    out = np.full(len(tr), np.nan)
    if len(tr) <= period:
        return out
    csum = np.cumsum(np.concatenate([[0.0], tr]))
    # out[t] = mean(tr[t-period+1 .. t]) for t >= period (skip tr[0])
    idx = np.arange(period, len(tr))
    out[idx] = (csum[idx + 1] - csum[idx + 1 - period]) / period
    return out


def stop_price(side: int, entry_price: float, atr_value: float, risk: RiskConfig) -> float:
    """Emergency stop for a new position. ``side`` is +1 (long) or -1 (short)."""
    if side not in (1, -1):
        raise ValueError("side must be +1 or -1")
    if not (math.isfinite(atr_value) and atr_value > 0):
        raise ValueError(f"ATR must be positive and finite, got {atr_value}")
    return entry_price - side * risk.stop_atr_mult * atr_value


def round_volume_down(lots: float, spec: SymbolSpec) -> float:
    """Round down to the volume step and cap at the max volume. May return 0."""
    if not math.isfinite(lots) or lots <= 0:
        return 0.0
    lots = min(lots, spec.volume_max)
    steps = math.floor(lots / spec.volume_step + _VOLUME_EPS)
    decimals = max(0, -math.floor(math.log10(spec.volume_step)) + 1)
    return round(steps * spec.volume_step, decimals)


@dataclass(frozen=True)
class SizeResult:
    lots: float
    reason: str  # "ok" or a rejection reason
    risk_lots: float
    exposure_lots: float
    margin_lots: float

    @property
    def ok(self) -> bool:
        return self.reason == "ok"


def margin_required(lots: float, price: float, spec: SymbolSpec, account: AccountSpec) -> float:
    """MT5 CFD-leverage margin: lots x contract x price x margin rate / leverage."""
    return lots * spec.contract_size * price * account.margin_rate / account.leverage


def size_position(equity: float, free_margin: float, price: float, stop_distance: float, *,
                  spec: SymbolSpec, account: AccountSpec, risk: RiskConfig) -> SizeResult:
    """Lot size for a new position, or a rejection reason."""
    if not (math.isfinite(stop_distance) and stop_distance > 0):
        return SizeResult(0.0, "no_stop", 0.0, 0.0, 0.0)
    if not (math.isfinite(equity) and equity > 0):
        return SizeResult(0.0, "no_equity", 0.0, 0.0, 0.0)
    if not (math.isfinite(price) and price > 0):
        return SizeResult(0.0, "bad_price", 0.0, 0.0, 0.0)
    if risk.fixed_lots is not None:
        risk_lots = risk.fixed_lots
    else:
        risk_lots = risk.risk_fraction * equity / (stop_distance * spec.contract_size)
    exposure_lots = risk.max_exposure * equity / (spec.contract_size * price)
    per_lot_margin = margin_required(1.0, price, spec, account)
    margin_lots = max(0.0, risk.margin_buffer * free_margin) / per_lot_margin
    raw = min(risk_lots, exposure_lots, margin_lots)
    lots = round_volume_down(raw, spec)
    if lots + _VOLUME_EPS < spec.volume_min:
        if margin_lots <= min(risk_lots, exposure_lots):
            reason = "insufficient_margin"
        elif exposure_lots < risk_lots:
            reason = "exposure_cap"
        else:
            reason = "below_min_volume"
        return SizeResult(0.0, reason, risk_lots, exposure_lots, margin_lots)
    return SizeResult(lots, "ok", risk_lots, exposure_lots, margin_lots)
