"""Live training files for the live dashboard (M6 extension, D-094..D-099).

While PPO trains one seed, ``LiveRecorder`` writes small files into ``<seed folder>/live/``:

- ``status.json``: phase, steps done, speed, best and last validation check.
- ``rollouts.jsonl``: one line per PPO rollout (training reward, action mix, losses).
- ``progress.jsonl``: one line per validation check (Sharpe, profit, drawdown, trades).
- ``prices.json``: the VALIDATION price bars (written once, for the price chart).
- ``check_latest.json`` / ``check_best.json``: the simulated trades and equity curve of
  the latest and of the best validation check.

``write_run_plan`` writes ``live_run.json`` in the experiment folder (planned seeds and
the result of each finished seed).

Everything here is **SIMULATED** (a backtest on past data). Nothing is sent anywhere and
nothing trades. The files are a display side channel: when a write fails (disk full, a
file locked by a reader on Windows), the error is logged, the recorder turns itself off
and training goes on (D-096). The reader side (``find_runs``, ``load_run``) never writes.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.dashboard.collect import SIMULATED, redact
from ai_trader.environments.market_data import MarketData
from ai_trader.evaluation.runner import RunResult
from ai_trader.evaluation.splits import Span

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
LIVE_DIR = "live"
STATUS = "status.json"
ROLLOUTS = "rollouts.jsonl"
PROGRESS = "progress.jsonl"
PRICES = "prices.json"
CHECK_FILES = {"latest": "check_latest.json", "best": "check_best.json"}
RUN_PLAN = "live_run.json"
MAX_EQUITY_POINTS = 2000
MAX_ROLLOUT_LINES = 2000  # the reader returns at most this many (the newest)
ACTION_NAMES = ("flat", "long", "short")  # TradingEnv: 0 flat, 1 long, 2 short
PHASES = ("starting", "training", "finished", "failed")
REPLACE_TRIES = 5
METRIC_KEYS = ("sharpe", "net_profit", "max_drawdown", "trades", "exposure",
               "long_share", "short_share", "profit_factor")


class LiveLogError(RuntimeError):
    """A live run cannot be found or read."""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(v: Any) -> Any:
    """JSON-safe copy: NaN and infinity become None, numpy numbers become Python ones."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _write_json(path: Path, data: Any) -> None:
    """Write via a temp file and ``os.replace``, so a reader never sees half a file.

    On Windows the replace fails while a reader holds the file open; it is retried."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_clean(data), separators=(",", ":")), encoding="utf-8")
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05)


def _append_line(path: Path, data: Any) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_clean(data), separators=(",", ":")) + "\n")


def _thin(n: int, limit: int) -> np.ndarray:
    """Row numbers to keep so that at most ``limit`` points remain (first and last kept)."""
    if n <= limit:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, limit).round().astype(int))


def action_mix(actions: Sequence[int] | np.ndarray) -> dict[str, float]:
    """Share of flat / long / short choices (0 / 1 / 2)."""
    a = np.asarray(actions, dtype=int).ravel()
    if a.size == 0:
        return dict.fromkeys(ACTION_NAMES, 0.0)
    return {name: float(np.mean(a == i)) for i, name in enumerate(ACTION_NAMES)}


def unix_seconds(times: Any) -> np.ndarray:
    """UTC seconds since 1970 for any datetime resolution. pandas 3 may store times in
    microseconds, so ``asi8`` is not always nanoseconds (D-121)."""
    return pd.DatetimeIndex(times).as_unit("s").asi8.astype(np.int64)


def _levels_list(x: np.ndarray) -> list[float | None]:
    return [round(float(v), 2) if math.isfinite(v) else None for v in x]


def price_payload(md: MarketData, span: Span,
                  levels: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """The bars of ``span`` (bid prices, bar open time in UTC seconds). ``levels``
    (optional, M5e): ``support`` / ``resistance`` price per bar (all rows, NaN: none),
    known at that bar's close; shown as lines on the chart."""
    sl = slice(span.start, span.end)
    t = unix_seconds(md.open_utc[sl])
    out = {"format": FORMAT_VERSION, "label": SIMULATED, "span": span.name,
           "first_day": span.first_day, "last_day": span.last_day,
           "timeframe": md.timeframe, "start_row": span.start, "price": "bid",
           "t": t.tolist(), "o": np.round(md.open[sl], 2).tolist(),
           "h": np.round(md.high[sl], 2).tolist(), "l": np.round(md.low[sl], 2).tolist(),
           "c": np.round(md.close[sl], 2).tolist()}
    if levels is not None:
        out["levels"] = {k: _levels_list(np.asarray(v, dtype=float)[sl])
                         for k, v in levels.items()}
    return out


def _stop_path(run: RunResult, entry: int, exit_: int) -> list[list[float]]:
    """[bar, stop] at each close where the stop of the open trade changed (relative
    bars). The stop at a close works from the next bar."""
    path: list[list[float]] = []
    k0 = max(0, entry - run.history[0].index)
    for rec in run.history[k0:k0 + (exit_ - entry) + 1]:
        if entry <= rec.index < exit_ and math.isfinite(rec.stop):
            stop = round(rec.stop, 2)
            if not path or path[-1][1] != stop:
                path.append([rec.index - run.start, stop])
    return path


def _managed_fields(run: RunResult, tr: Any) -> dict[str, Any]:
    if not math.isfinite(getattr(tr, "initial_stop", math.nan)):
        return {}
    return {"initial_stop": round(tr.initial_stop, 2), "final_stop": round(tr.stop, 2),
            "take_profit": round(tr.take_profit, 2) if math.isfinite(tr.take_profit)
            else None,
            "r_multiple": round(tr.r_multiple, 2) if math.isfinite(tr.r_multiple) else None,
            "stop_moves": tr.stop_moves,
            "stop_path": _stop_path(run, tr.entry_index, tr.exit_index)}


def check_payload(step: int, metrics: dict[str, Any], run: RunResult,
                  actions: Sequence[int] | np.ndarray, *, best: bool) -> dict[str, Any]:
    """One validation check: its numbers, its simulated trades and its equity curve."""
    trades = [{"side": "long" if tr.side > 0 else "short", "lots": tr.lots,
               "entry_bar": tr.entry_index - run.start, "exit_bar": tr.exit_index - run.start,
               "entry_time": tr.entry_time_utc, "exit_time": tr.exit_time_utc,
               "entry_price": round(tr.entry_price, 2), "exit_price": round(tr.exit_price, 2),
               "net_pnl": round(tr.net_pnl, 2),
               "costs": round(tr.spread_cost + tr.slippage_cost + tr.commission, 2),
               "swap": round(tr.swap, 2), "exit_reason": tr.exit_reason,
               **_managed_fields(run, tr)}
              for tr in run.trades]
    keep = _thin(len(run.history), MAX_EQUITY_POINTS)
    times = unix_seconds(run.times_utc)
    equity = {"t": [int(times[i]) for i in keep],
              "v": [round(run.history[i].equity, 2) for i in keep],
              "dd": [round(run.history[i].drawdown, 4) for i in keep]}
    return {"format": FORMAT_VERSION, "label": SIMULATED, "step": int(step), "best": best,
            "created_utc": _now(), "metrics": {k: metrics.get(k) for k in METRIC_KEYS},
            "costs_total": (metrics.get("costs") or {}).get("total"),
            "initial_balance": run.initial_balance, "final_equity": run.final_equity,
            "halted": run.halted, "actions": action_mix(actions), "trades": trades,
            "equity": equity}


@dataclass
class LiveRecorder:
    """Writes the live files of one training seed. Display only: never stops training."""

    folder: Path
    seed: int
    total_steps: int
    eval_every: int
    patience: int
    min_steps: int = 0
    experiment: str = ""
    config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.enabled = True
        self.status: dict[str, Any] = {
            "format": FORMAT_VERSION, "label": SIMULATED, "experiment": self.experiment,
            "seed": self.seed, "phase": "starting", "started_utc": _now(),
            "updated_utc": _now(), "steps": 0, "total_steps": self.total_steps,
            "fps": None, "eval_every": self.eval_every, "patience": self.patience,
            "min_steps": self.min_steps, "no_improve": 0, "checks": 0, "best": None,
            "last": None, "train_actions": None, "validation": None, "error": None,
            "config": redact(self.config or {}),
        }
        self._t0 = time.monotonic()

    # --- writing ------------------------------------------------------------------

    def _guard(self, what: str, fn: Callable[[], None]) -> None:
        if not self.enabled:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            fn()
        except (OSError, ValueError, TypeError) as exc:
            # Display side channel: log loudly, stop writing, let training go on (D-096).
            logger.error("live dashboard files: %s failed, live files stop for seed %d: %s",
                         what, self.seed, exc)
            self.enabled = False

    def _status(self, **changes: Any) -> None:
        self.status.update(changes, updated_utc=_now())
        _write_json(self.folder / STATUS, self.status)

    def start(self, md: MarketData, validation: Span,
              levels: dict[str, np.ndarray] | None = None) -> None:
        """New run: clear old live files, write the price bars and the first status."""
        def go() -> None:
            for name in (ROLLOUTS, PROGRESS, *CHECK_FILES.values()):
                (self.folder / name).unlink(missing_ok=True)
            _write_json(self.folder / PRICES, price_payload(md, validation, levels))
            self._status(phase="training", validation={
                "first_day": validation.first_day, "last_day": validation.last_day,
                "bars": validation.rows})
        self._guard("start", go)

    def rollout(self, step: int, *, reward_mean: float | None, actions: dict[str, float],
                stats: dict[str, Any]) -> None:
        """After each PPO rollout: training reward, action mix and the PPO losses."""
        def go() -> None:
            wall = time.monotonic() - self._t0
            fps = step / wall if wall > 0 else None
            _append_line(self.folder / ROLLOUTS, {"step": int(step), "time_utc": _now(),
                                                  "reward_mean": reward_mean,
                                                  "actions": actions, "fps": fps,
                                                  "stats": stats})
            self._status(steps=int(step), fps=fps, train_actions=actions)
        self._guard("rollout", go)

    def validation(self, step: int, metrics: dict[str, Any], run: RunResult,
                   actions: Sequence[int] | np.ndarray, *, best: bool,
                   no_improve: int) -> None:
        """After each validation check: one progress line and the check files."""
        def go() -> None:
            check = check_payload(step, metrics, run, actions, best=best)
            row = {"step": int(step), "time_utc": check["created_utc"], "best": best,
                   **check["metrics"], "actions": check["actions"]}
            _append_line(self.folder / PROGRESS, row)
            _write_json(self.folder / CHECK_FILES["latest"], check)
            if best:
                _write_json(self.folder / CHECK_FILES["best"], check)
            self._status(steps=max(int(step), self.status["steps"]),
                         checks=self.status["checks"] + 1, last=row,
                         best=row if best else self.status["best"], no_improve=no_improve)
        self._guard("validation", go)

    def finish(self, *, steps_done: int, early_stopped: bool) -> None:
        self._guard("finish", lambda: self._status(phase="finished", steps=int(steps_done),
                                                   early_stopped=early_stopped))

    def fail(self, error: str) -> None:
        self._guard("fail", lambda: self._status(phase="failed", error=error))


def write_run_plan(out_dir: Path, *, experiment: str, seeds: Sequence[int],
                   done: dict[int, dict[str, Any]] | None = None, phase: str = "training",
                   validation: Span | None = None) -> None:
    """The experiment-level file: planned seeds and the validation result of each done seed.

    Same failure rule as the recorder: logged, never stops the experiment."""
    data = {"format": FORMAT_VERSION, "label": SIMULATED, "experiment": experiment,
            "seeds": list(seeds), "phase": phase, "updated_utc": _now(),
            "done": {str(k): v for k, v in (done or {}).items()},
            "validation": None if validation is None else
            {"first_day": validation.first_day, "last_day": validation.last_day}}
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(out_dir / RUN_PLAN, data)
    except (OSError, ValueError, TypeError) as exc:
        logger.error("live dashboard run plan in %s failed: %s", out_dir, exc)


# --- reading (the viewer) -------------------------------------------------------------

def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.error("live file %s cannot be read: %s", path, exc)
        raise LiveLogError(f"live file cannot be read: {path.name}") from exc


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Lines of a JSONL file. A last line still being written is left out; a broken
    line in the middle is an error."""
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.error("live file %s cannot be read: %s", path, exc)
        raise LiveLogError(f"live file cannot be read: {path.name}") from exc
    lines = text.split("\n")
    complete, tail = lines[:-1], lines[-1]  # tail is "" when the file ends with \n
    if tail.strip():
        logger.info("live file %s: last line still being written, skipped", path.name)
    out: list[dict[str, Any]] = []
    for i, line in enumerate(complete):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            logger.error("live file %s line %d is broken: %s", path, i + 1, exc)
            raise LiveLogError(f"live file {path.name} line {i + 1} is broken") from exc
    return out[-limit:] if limit else out


@dataclass(frozen=True)
class LiveRun:
    run_id: str  # seed folder relative to the search root, POSIX style
    folder: Path  # the live folder
    status: dict[str, Any]


def find_runs(root: Path) -> list[LiveRun]:
    """Every ``live/status.json`` under ``root``, newest update first."""
    if not root.is_dir():
        return []
    runs: list[LiveRun] = []
    for status in root.rglob(f"{LIVE_DIR}/{STATUS}"):
        folder = status.parent
        rel = folder.parent.relative_to(root).as_posix()
        try:
            st = redact(_read_json(status))
        except LiveLogError:
            st = {"phase": "unreadable", "updated_utc": ""}
        runs.append(LiveRun(rel, folder, st))
    runs.sort(key=lambda r: (str(r.status.get("updated_utc") or ""), r.run_id), reverse=True)
    return runs


def get_run(root: Path, run_id: str) -> LiveRun:
    """The run with this id. Only ids found by ``find_runs`` are accepted (no paths)."""
    for r in find_runs(root):
        if r.run_id == run_id:
            return r
    logger.error("live run not found: %s", run_id)
    raise LiveLogError("live run not found")


def load_run(root: Path, run_id: str) -> dict[str, Any]:
    """Status, validation checks, rollouts and the experiment plan of one run."""
    r = get_run(root, run_id)
    exp_dir = r.folder.parent.parent
    inside = exp_dir == root or root in exp_dir.parents
    plan_file = exp_dir / RUN_PLAN
    plan = redact(_read_json(plan_file)) if inside and plan_file.is_file() else None
    base = exp_dir.relative_to(root)
    siblings = sorted((base / x.run_id).as_posix() for x in find_runs(exp_dir)) \
        if plan else []
    return {"id": r.run_id, "status": r.status,
            "progress": redact(read_jsonl(r.folder / PROGRESS)),
            "rollouts": redact(read_jsonl(r.folder / ROLLOUTS, MAX_ROLLOUT_LINES)),
            "plan": plan, "plan_seed_folders": siblings,
            "has_best": (r.folder / CHECK_FILES["best"]).is_file()}


def load_prices(root: Path, run_id: str) -> dict[str, Any]:
    """The price bars, or ``{"empty": true}`` before training wrote them."""
    r = get_run(root, run_id)
    p = r.folder / PRICES
    if not p.is_file():
        return {"empty": True, "label": SIMULATED}
    return _read_json(p)


def load_check(root: Path, run_id: str, which: str) -> dict[str, Any]:
    if which not in CHECK_FILES:
        raise LiveLogError("unknown check")
    r = get_run(root, run_id)
    p = r.folder / CHECK_FILES[which]
    if not p.is_file():  # normal before the first validation check: not an error
        return {"empty": True, "label": SIMULATED, "which": which}
    return redact(_read_json(p))
