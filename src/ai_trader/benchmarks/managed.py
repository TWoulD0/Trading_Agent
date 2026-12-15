"""M5e: entry rules from market structure x fixed trade management (D-133..D-137).

The owner's idea (2026-12-15): the agents never used a stop loss, a take profit or the
owner's own habit "at 1R move the stop to break-even, at 2R to 1R". This experiment
asks first whether **fixed** rules with that management have an edge, before any agent
decides it.

Pre-registered (fixed in code before any real-data result, plan hash below):

Entry rules (each gives +1 / -1 on the bar of its signal, 0 otherwise; all from
``features.structure`` on confirmed swings, known at the close of bar t):

- ``trend_pullback``: H1 trend up **and** H4 trend up **and** a support touch -> long.
  Mirror for short.
- ``breakout``: a breakout up while the H4 trend is not down -> long. Mirror.
- ``failed_breakout``: a failed breakout up -> short; a failed breakout down -> long.
- ``reversal``: the H1 trend reverses up -> long; reverses down -> short.
- ``sr_bounce``: a support touch -> long; a resistance touch -> short (no trend filter).
- ``vote_team`` (the owner's "many agents voting", 2026-12-15): the five rules above
  vote. A rule votes +1 (or -1) while its last signal is at most ``VOTE_WINDOW`` bars
  old. The team enters long on the bar where the sum first reaches ``+VOTE_MIN`` (short:
  ``-VOTE_MIN``).

Trade management (``environments.simulator.TradeManagement``); in all of them the rule
only decides the entry: a later signal does not close or reverse an open trade
(``exit_on_signal=False``), and the same side is not entered again right after a stop
or a take profit until the signal has gone away:

- ``plain``: stop 1.5 x ATR(14) (= 1R), no take profit, no stop moves, close after 48
  bars. The "no management" control.
- ``ladder``: stop 1.5 x ATR, the owner's ladder (1R -> stop to 0R, 2R -> 1R, 3R ->
  2R, ...), close after 120 bars.
- ``ladder_tp3``: as ``ladder`` plus a take profit at 3R.
- ``swing_ladder``: the stop behind the latest confirmed swing low (long) or high
  (short), 0.2 x ATR beyond it, distance clamped to 0.5..3 x ATR; then the ladder;
  close after 120 bars.

6 entries x 4 managements = **24 setups = 24 trials** (kind ``m5e_managed``) of the
owner-approved M5e budget of 100 (D-132).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from ai_trader.environments.simulator import TradeManagement
from ai_trader.features.structure import StructureEvents

PLAN_VERSION = 1
TRIAL_KIND = "m5e_managed"
VOTE_WINDOW = 3
VOTE_MIN = 2
MAX_HOLD_PLAIN = 48
MAX_HOLD_MANAGED = 120

ENTRIES: tuple[str, ...] = ("trend_pullback", "breakout", "failed_breakout", "reversal",
                            "sr_bounce", "vote_team")
VOTERS: tuple[str, ...] = ENTRIES[:5]

MANAGEMENTS: dict[str, TradeManagement] = {
    "plain": TradeManagement(sl_atr=1.5, ladder_start_r=None, exit_on_signal=False,
                             max_hold_bars=MAX_HOLD_PLAIN),
    "ladder": TradeManagement(sl_atr=1.5, ladder_start_r=1.0, ladder_step_r=1.0,
                              ladder_lag_r=1.0, exit_on_signal=False,
                              max_hold_bars=MAX_HOLD_MANAGED),
    "ladder_tp3": TradeManagement(sl_atr=1.5, tp_r=3.0, ladder_start_r=1.0,
                                  ladder_step_r=1.0, ladder_lag_r=1.0,
                                  exit_on_signal=False, max_hold_bars=MAX_HOLD_MANAGED),
    "swing_ladder": TradeManagement(sl_mode="swing", swing_buffer_atr=0.2, sl_min_atr=0.5,
                                    sl_max_atr=3.0, ladder_start_r=1.0, ladder_step_r=1.0,
                                    ladder_lag_r=1.0, exit_on_signal=False,
                                    max_hold_bars=MAX_HOLD_MANAGED),
}


@dataclass(frozen=True)
class Setup:
    entry: str
    management: str

    @property
    def name(self) -> str:
        return f"{self.entry}|{self.management}"

    def params(self) -> dict[str, object]:
        return {"entry": self.entry, "management": self.management,
                "management_rule": asdict(MANAGEMENTS[self.management]),
                "plan_version": PLAN_VERSION}

    @classmethod
    def from_name(cls, name: str) -> Setup:
        entry, mgmt = name.split("|")
        if entry not in ENTRIES or mgmt not in MANAGEMENTS:
            raise ValueError(f"unknown setup {name!r}")
        return cls(entry, mgmt)


def plan() -> list[Setup]:
    """All setups, in a fixed order (entries outer, managements inner)."""
    return [Setup(e, m) for e in ENTRIES for m in MANAGEMENTS]


def plan_hash() -> str:
    text = json.dumps({"v": PLAN_VERSION, "entries": ENTRIES, "voters": VOTERS,
                       "vote": [VOTE_WINDOW, VOTE_MIN],
                       "managements": {k: asdict(v) for k, v in MANAGEMENTS.items()}},
                      sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _sig(long: np.ndarray, short: np.ndarray) -> np.ndarray:
    """+1 / -1 / 0 per bar; a bar with both signals is 0 (no clear entry)."""
    out = long.astype(int) - short.astype(int)
    return out


def _recent(signal: np.ndarray, window: int) -> np.ndarray:
    """The rule's vote: its last non-zero signal while at most ``window`` bars old."""
    out = np.zeros(len(signal), dtype=int)
    last, age = 0, window + 1
    for t, s in enumerate(signal):
        if s != 0:
            last, age = int(s), 0
        else:
            age += 1
        out[t] = last if age <= window else 0
    return out


def entry_signals(h1: StructureEvents, h4_trend: np.ndarray) -> dict[str, np.ndarray]:
    """The entry signal of every rule, per H1 row (causal: row t uses bars up to t)."""
    up, down = h1.trend == 1, h1.trend == -1
    h4_up, h4_down = h4_trend == 1, h4_trend == -1
    sig = {
        "trend_pullback": _sig(up & h4_up & h1.support_touch,
                               down & h4_down & h1.resistance_touch),
        "breakout": _sig(h1.breakout_up & ~h4_down, h1.breakout_down & ~h4_up),
        "failed_breakout": _sig(h1.failed_down, h1.failed_up),
        "reversal": _sig(h1.reversal_up, h1.reversal_down),
        "sr_bounce": _sig(h1.support_touch, h1.resistance_touch),
    }
    votes = sum(_recent(sig[r], VOTE_WINDOW) for r in VOTERS)
    prev = np.concatenate([[0], votes[:-1]])
    sig["vote_team"] = _sig((votes >= VOTE_MIN) & (prev < VOTE_MIN),
                            (votes <= -VOTE_MIN) & (prev > -VOTE_MIN))
    return sig
