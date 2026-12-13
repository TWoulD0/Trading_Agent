"""Input scaler fit on TRAIN rows only (plan §9.2 "Normalization", §9.11).

z = (x - mean) / std, then clipped to +-``clip``. Inputs that are already bounded
(flags, sin/cos, 0..1 positions) pass through unchanged. The scaler is saved as JSON
with the input list, so a model bundle can refuse a mismatch.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CLIP = 5.0
_BOUNDED_PREFIXES = ("session_", "hour_", "weekday_", "range", "smc_since_", "h4_smc_since_",
                     "hours_to_")
_BOUNDED_NAMES = {"smc_structure", "h4_smc_structure", "h4_trend", "d1_trend",
                  "smc_sweep_bull", "smc_sweep_bear", "smc_fvg_above_age",
                  "smc_fvg_below_age"}


class ScalerError(ValueError):
    """Raised on a fit without train rows or a column mismatch."""


def _fail(msg: str) -> ScalerError:
    logger.error(msg)
    return ScalerError(msg)


def is_bounded(name: str) -> bool:
    return name in _BOUNDED_NAMES or name.startswith(_BOUNDED_PREFIXES)


@dataclass
class TrainScaler:
    columns: list[str]
    mean: list[float]
    std: list[float]
    bounded: list[bool]
    clip: float
    fit_rows: int
    fit_start_utc: str
    fit_end_utc: str

    @classmethod
    def fit(cls, inputs: pd.DataFrame, train_mask: np.ndarray, times_utc: pd.Series,
            clip: float = DEFAULT_CLIP) -> TrainScaler:
        """Fit on rows where ``train_mask`` is True and every input is finite."""
        mask = np.asarray(train_mask, dtype=bool)
        x = inputs.to_numpy(dtype=float)
        rows = mask & np.isfinite(x).all(axis=1)
        if rows.sum() < 2:
            raise _fail("scaler needs at least two finite TRAIN rows")
        fit = x[rows]
        std = fit.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        t = pd.Series(times_utc).reset_index(drop=True)[rows]
        return cls(columns=list(inputs.columns), mean=fit.mean(axis=0).tolist(),
                   std=std.tolist(), bounded=[is_bounded(c) for c in inputs.columns],
                   clip=clip, fit_rows=int(rows.sum()),
                   fit_start_utc=str(t.iloc[0]), fit_end_utc=str(t.iloc[-1]))

    def transform(self, inputs: pd.DataFrame) -> pd.DataFrame:
        if list(inputs.columns) != self.columns:
            raise _fail("input columns do not match the scaler (refuse to guess)")
        x = inputs.to_numpy(dtype=float)
        z = (x - np.asarray(self.mean)) / np.asarray(self.std)
        z = np.clip(z, -self.clip, self.clip)
        out = np.where(np.asarray(self.bounded), x, z)
        return pd.DataFrame(out, index=inputs.index, columns=inputs.columns)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TrainScaler:
        return cls(**json.loads(path.read_text(encoding="utf-8")))
