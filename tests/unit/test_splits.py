from __future__ import annotations

import numpy as np
import pytest

from ai_trader.evaluation.splits import SplitError, make_splits, trading_days, walk_forward_folds
from tests.feature_helpers import synthetic_bars


@pytest.fixture(scope="module")
def times():
    return synthetic_bars("2021-01-03", "2023-01-01")["time_utc"]


def test_splits_are_in_order_with_embargo(times) -> None:
    s = make_splits(times, embargo_days=10, first_row=100)
    days = trading_days(times)
    assert 100 <= s.train.start < s.train.end < s.validation.start < s.validation.end \
        < s.test.start < s.test.end == len(times)
    gap1 = len(np.unique(days[s.train.end:s.validation.start]))
    gap2 = len(np.unique(days[s.validation.end:s.test.start]))
    assert gap1 == 10 and gap2 == 10
    n_tr = len(np.unique(days[s.train.start:s.train.end]))
    n_va = len(np.unique(days[s.validation.start:s.validation.end]))
    n_te = len(np.unique(days[s.test.start:s.test.end]))
    assert n_tr / (n_tr + n_va + n_te) == pytest.approx(0.6, abs=0.01)
    assert n_va / (n_tr + n_va + n_te) == pytest.approx(0.2, abs=0.01)
    # a day is never split between two spans
    assert days[s.train.end - 1] < days[s.validation.start]


def test_folds_stay_inside_train_and_validation(times) -> None:
    s = make_splits(times)
    folds = walk_forward_folds(times, s.validation.end, train_days=120, val_days=30,
                               step_days=30, embargo_days=10)
    assert len(folds) >= 3
    days = trading_days(times)
    for f in folds:
        assert f.validation.end <= s.validation.end <= s.test.start
        assert f.train.end < f.validation.start
        assert len(np.unique(days[f.train.end:f.validation.start])) == 10
        assert len(np.unique(days[f.validation.start:f.validation.end])) == 30
    starts = [f.validation.start for f in folds]
    assert starts == sorted(starts)


def test_too_short_raises(times) -> None:
    with pytest.raises(SplitError):
        make_splits(times[:200])
    with pytest.raises(SplitError):
        walk_forward_folds(times, 500, train_days=756)
    with pytest.raises(SplitError):
        make_splits(times, train_frac=0.9, val_frac=0.2)
