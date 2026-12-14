"""Overview of the M5c automatic search for the live viewer (D-122). Read-only.

Reads only fixed file names: ``<reports>/search/<SYMBOL>/<snapshot>/search_state.json``,
the setup reports under ``runs/<setup>/ppo_report.json`` next to it, the shared trial log
``<reports>/trials.jsonl`` and ``live_run.json`` of the running setup under the runs
folder. Nothing is written. Everything is SIMULATED (validation period, past data).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from ai_trader.agents.explain import EXPLAIN_FILE, agent_card
from ai_trader.dashboard.collect import SIMULATED, redact
from ai_trader.dashboard.live_log import RUN_PLAN, _clean, find_runs
from ai_trader.evaluation.gates import GateThresholds

logger = logging.getLogger(__name__)

STATE_FILE = "search_state.json"  # same name as agents/search.py (no PyTorch import here)
SEEDS_PER_SETUP = 5
TRIALS_PER_SETUP = SEEDS_PER_SETUP + 1
_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.error("search file %s cannot be read: %s", path, exc)
        return None


def _seed_rows(report: dict[str, Any] | None, run_prefix: str, known: set[str],
               explain: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if not report:
        return []
    imp = (explain or {}).get("seeds") or {}
    if explain and explain.get("config_hash") != report.get("config_hash"):
        logger.error("explain file of %s is for another setup config: ignored", run_prefix)
        imp = {}
    out = []
    for s in report.get("seeds", []):
        v = s.get("validation", {})
        rid = f"{run_prefix}/seed_{s.get('seed')}"
        out.append({"seed": s.get("seed"), "run_id": rid if rid in known else None,
                    "net_profit": v.get("net_profit"), "sharpe": v.get("sharpe"),
                    "trades": v.get("trades"), "max_drawdown": v.get("max_drawdown"),
                    "card": agent_card(s, importance=imp.get(str(s.get("seed"))))})
    return out


def _agent(plan: dict[str, Any] | None) -> dict[str, Any]:
    if not plan:
        return {"done": 0, "of": SEEDS_PER_SETUP, "phase": "starting"}
    done = len(plan.get("done") or {})
    of = len(plan.get("seeds") or []) or SEEDS_PER_SETUP
    phase = "training" if done < of else "team vote and checks"
    return {"done": done, "of": of, "phase": phase,
            "agent_now": min(done + 1, of) if done < of else None}


def one_search(state_file: Path, runs_root: Path, known: set[str], *,
               trials: int, th: GateThresholds) -> dict[str, Any] | None:
    state = _read(state_file)
    if not state or not isinstance(state.get("setups"), dict):
        return None
    folder = state_file.parent
    symbol, sid = folder.parent.name, folder.name
    if not (_NAME.match(symbol) and _NAME.match(sid)):
        return None
    rows: list[dict[str, Any]] = []
    current = None
    finished = 0
    for i, (name, e) in enumerate(state["setups"].items(), 1):
        status = e.get("status", "pending")
        if status == "pending" or not _NAME.match(name):
            continue
        prefix = f"search/{symbol}/{sid}/{name}"
        rdir = folder / "runs" / name
        report = _read(rdir / "ppo_report.json") if (rdir / "ppo_report.json").is_file() \
            else None
        explain = _read(rdir / EXPLAIN_FILE) if (rdir / EXPLAIN_FILE).is_file() else None
        row = {"index": i, "name": name, "label": e.get("label", ""), "status": status,
               "result": e.get("result"), "team": e.get("ensemble_validation"),
               "median_seed_sharpe": e.get("median_seed_val_sharpe"), "dsr": e.get("dsr"),
               "screen": (e.get("screen") or {}).get("checks"),
               "walk_forward": e.get("walk_forward"), "error": e.get("error"),
               "seeds": _seed_rows(report, prefix, known, explain)}
        if status == "done":
            finished += 1
        else:
            plan_file = runs_root / "search" / symbol / sid / name / RUN_PLAN
            plan = _read(plan_file) if plan_file.is_file() else None
            row["agent"] = _agent(plan)
            if not row["seeds"]:
                row["seeds"] = [{"seed": s, "run_id": f"{prefix}/seed_{s}"
                                 if f"{prefix}/seed_{s}" in known else None}
                                for s in range(SEEDS_PER_SETUP)]
            if status in ("training", "screened", "walk_forward"):
                current = row
        rows.append(row)
    partial = current["agent"]["done"] if current and current.get("agent") else 0
    room = max(0, th.trial_budget - (trials - partial))
    fit = finished + room // TRIALS_PER_SETUP
    return _clean(redact({"symbol": symbol, "snapshot": sid, "plan_size": state.get("plan_size"),
                   "finished": finished, "setups_fit_in_budget": fit,
                   "trials_logged": trials, "trial_budget": th.trial_budget,
                   "finalist": state.get("finalist"), "last_stop": state.get("last_stop"),
                   "updated_utc": state.get("updated_utc"), "current": current,
                   "setups": rows}))


def count_trials(path: Path) -> int:
    """Distinct trial ids in the trial log. A last line still being written is skipped
    (the search may be appending right now); a broken line in the middle is logged and
    skipped too, because this is a viewer and must not stop."""
    if not path.is_file():
        return 0
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.error("trial log %s cannot be read: %s", path, exc)
        return 0
    lines = text.split("\n")
    ids: set[str] = set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            ids.add(str(json.loads(line)["trial_id"]))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            if n < len(lines):
                logger.error("trial log %s line %d is broken: %s", path, n, exc)
    return len(ids)


def load_overview(reports_dir: Path | None, runs_root: Path) -> dict[str, Any]:
    """All searches found under ``<reports>/search/``, newest update first."""
    out: dict[str, Any] = {"label": SIMULATED, "searches": []}
    if reports_dir is None or not (reports_dir / "search").is_dir():
        return out
    known = {r.run_id for r in find_runs(runs_root)}
    trials = count_trials(reports_dir / "trials.jsonl")
    th = GateThresholds()
    for f in sorted((reports_dir / "search").glob(f"*/*/{STATE_FILE}")):
        s = one_search(f, runs_root, known, trials=trials, th=th)
        if s is not None:
            out["searches"].append(s)
    out["searches"].sort(key=lambda s: str(s.get("updated_utc") or ""), reverse=True)
    return out
