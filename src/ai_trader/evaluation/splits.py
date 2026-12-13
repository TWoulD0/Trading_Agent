"""Time splits and walk-forward folds (plan §11.1). No shuffling, ever.

Everything is counted in **trading days** (the gold day that ends at 17:00 New York,
see ``features.context``). Between splits and folds an embargo of whole trading days
is left out, at least as long as the longest label horizon (default 10 days).

Splits: TRAIN = oldest ``train_frac`` of the usable days, then the embargo, then
VALIDATION, then the embargo, then the SEALED TEST (the newest days).
Walk-forward folds live inside TRAIN + VALIDATION only: train on ``train_days``,
embargo, validate on the next ``val_days``, roll forward ``step_days``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ai_trader.features.context import trading_clock

logger = logging.getLogger(__name__)

DEFAULT_EMBARGO_DAYS = 10


class SplitError(ValueError):
    """Raised when the data is too short for the requested splits."""


def _fail(msg: str) -> SplitError:
    logger.error(msg)
    return SplitError(msg)


@dataclass(frozen=True)
class Span:
    """Rows ``start .. end-1`` of the bar table, and their first/last trading day."""

    name: str
    start: int
    end: int  # exclusive
    first_day: str
    last_day: str

    @property
    def rows(self) -> int:
        return self.end - self.start

    def mask(self, n: int) -> np.ndarray:
        m = np.zeros(n, dtype=bool)
        m[self.start:self.end] = True
        return m


@dataclass(frozen=True)
class Splits:
    train: Span
    validation: Span
    test: Span
    embargo_days: int

    def to_dict(self) -> dict[str, object]:
        return {"train": asdict(self.train), "validation": asdict(self.validation),
                "test": asdict(self.test), "embargo_days": self.embargo_days}


@dataclass(frozen=True)
class Fold:
    number: int
    train: Span
    validation: Span


def trading_days(times_utc: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Trading day (datetime64[D]) of each bar."""
    return trading_clock(pd.DatetimeIndex(times_utc)).floor("D").to_numpy()


def _whole_days(days: np.ndarray, first_row: int, end_row: int) -> np.ndarray:
    """Trading days of rows ``first_row .. end_row-1``, without a day cut by
    ``first_row`` (its earlier bars are warm-up rows, so it is not whole)."""
    uniq = np.unique(days[first_row:end_row])
    if first_row > 0 and len(uniq) and days[first_row - 1] == uniq[0]:
        uniq = uniq[1:]
    return uniq


def _span(name: str, days: np.ndarray, uniq: np.ndarray, d0: int, d1: int) -> Span:
    """Span over unique days ``uniq[d0:d1]``."""
    start = int(np.searchsorted(days, uniq[d0], side="left"))
    end = int(np.searchsorted(days, uniq[d1 - 1], side="right"))
    return Span(name, start, end, str(uniq[d0])[:10], str(uniq[d1 - 1])[:10])


def make_splits(times_utc: pd.Series | pd.DatetimeIndex, train_frac: float = 0.6,
                val_frac: float = 0.2, embargo_days: int = DEFAULT_EMBARGO_DAYS,
                first_row: int = 0) -> Splits:
    """TRAIN / VALIDATION / SEALED TEST by trading day, from ``first_row`` on."""
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise _fail("fractions must be in (0, 1) and leave room for the test")
    days = trading_days(times_utc)
    if (np.diff(days.astype("int64")) < 0).any():
        raise _fail("bars are not in time order")
    uniq = _whole_days(days, first_row, len(days))
    usable = len(uniq) - 2 * embargo_days
    if usable < 10:
        raise _fail(f"only {len(uniq)} trading days: too few for splits with embargo")
    n_train = round(usable * train_frac)
    n_val = round(usable * val_frac)
    a = n_train
    b = a + embargo_days
    c = b + n_val
    d = c + embargo_days
    return Splits(
        train=_span("train", days, uniq, 0, a),
        validation=_span("validation", days, uniq, b, c),
        test=_span("test", days, uniq, d, len(uniq)),
        embargo_days=embargo_days,
    )


def walk_forward_folds(times_utc: pd.Series | pd.DatetimeIndex, end_row: int, *,
                       train_days: int = 756, val_days: int = 126, step_days: int = 126,
                       embargo_days: int = DEFAULT_EMBARGO_DAYS,
                       first_row: int = 0) -> list[Fold]:
    """Rolling folds over rows ``first_row .. end_row-1`` (TRAIN + VALIDATION only).

    Defaults: 756 trading days (about 3 years) to train, then the embargo, then 126
    trading days (about 6 months) to validate; then roll forward 126 days. A last fold
    whose validation window would be cut short by ``end_row`` is dropped.
    """
    days = trading_days(times_utc)
    uniq = _whole_days(days, first_row, end_row)
    folds: list[Fold] = []
    a = 0
    while a + train_days + embargo_days + val_days <= len(uniq):
        b = a + train_days
        c = b + embargo_days
        folds.append(Fold(
            number=len(folds) + 1,
            train=_span("train", days, uniq, a, b),
            validation=_span("validation", days, uniq, c, c + val_days),
        ))
        a += step_days
    if not folds:
        raise _fail(f"{len(uniq)} trading days: too short for one walk-forward fold")
    return folds
