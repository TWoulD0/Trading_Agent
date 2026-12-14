"""The search overview of the live viewer (D-122): built from fake search files (no
training). Read-only, JSON-safe, tolerant of a trial line still being written."""

from __future__ import annotations

import http.client
import json
import math
import threading
from pathlib import Path

from ai_trader.dashboard import search_view
from ai_trader.dashboard.live_server import make_server

SID = "20261213T001947Z"
NAMES = ["s1-gold-001-k1-a", "s1-gold-002-k12-b", "s1-gold-003-k4-c", "s1-gold-004-k24-d"]


def _status(folder: Path, phase: str = "finished") -> None:
    live = folder / "live"
    live.mkdir(parents=True, exist_ok=True)
    (live / "status.json").write_text(json.dumps({"phase": phase,
                                                  "updated_utc": "2026-12-14T20:00:00Z"}))


def _report(seed_nets: list[float]) -> dict:
    return {"config_hash": "h1",
            "seeds": [{"seed": i, "validation": {"net_profit": n, "sharpe": n / 1000,
                                                 "trades": 10 + i, "max_drawdown": 0.01},
                       "behavior": {"trades_per_month": 2.0, "long_share": 0.4,
                                    "short_share": 0.1, "exposure": 0.5}}
                      for i, n in enumerate(seed_nets)]}


def make_world(tmp: Path) -> tuple[Path, Path]:
    reports, arts = tmp / "reports", tmp / "artifacts"
    folder = reports / "search" / "GOLD" / SID
    setups = {
        NAMES[0]: {"status": "done", "result": "screen fail", "label": "every 1h",
                   "ensemble_validation": {"sharpe": -0.4, "net_profit": -321.0,
                                           "trades": 120, "max_drawdown": 0.05},
                   "median_seed_val_sharpe": -0.2, "dsr": float("nan")},
        NAMES[1]: {"status": "done", "result": "walk-forward fail", "label": "every 12h",
                   "ensemble_validation": {"sharpe": 1.1, "net_profit": 800.0,
                                           "trades": 130, "max_drawdown": 0.03},
                   "dsr": 0.97, "walk_forward": {"wf_sharpe": -0.1}},
        NAMES[2]: {"status": "training", "label": "every 4h"},
        NAMES[3]: {"status": "pending"},
    }
    folder.mkdir(parents=True)
    (folder / "search_state.json").write_text(json.dumps({
        "symbol": "GOLD", "plan_size": 141, "finalist": None, "last_stop": None,
        "updated_utc": "2026-12-14T20:00:00Z", "setups": setups}, allow_nan=True))
    for name, nets in ((NAMES[0], [-5, 10, -20, 3, -1]), (NAMES[1], [50, 60, -2, 9, 1])):
        (folder / "runs" / name).mkdir(parents=True)
        (folder / "runs" / name / "ppo_report.json").write_text(json.dumps(_report(nets)))
    (folder / "runs" / NAMES[1] / "explain.json").write_text(json.dumps(
        {"config_hash": "h1", "seeds": {"0": {"time": {"sharpe_drop": 0.4,
                                                       "net_profit_drop": 30.0}}}}))
    base = arts / "search" / "GOLD" / SID
    for name in NAMES[:2]:
        for s in range(5):
            _status(base / name / f"seed_{s}")
    cur = base / NAMES[2]
    for s in range(3):
        _status(cur / f"seed_{s}", "finished" if s < 2 else "training")
    (cur / "live_run.json").write_text(json.dumps({"seeds": [0, 1, 2, 3, 4],
                                                   "done": {"0": {}, "1": {}}}))
    lines = [json.dumps({"trial_id": f"t{i}"}) for i in range(70)]
    (reports / "trials.jsonl").write_text("\n".join(lines) + "\n" + '{"trial_id": "half')
    return reports, arts


def test_overview_shows_progress_results_and_charts(tmp_path) -> None:
    reports, arts = make_world(tmp_path)
    ov = search_view.load_overview(reports, arts)
    assert ov["label"] == "SIMULATED" and len(ov["searches"]) == 1
    s = ov["searches"][0]
    assert s["symbol"] == "GOLD" and s["snapshot"] == SID and s["plan_size"] == 141
    assert s["trials_logged"] == 70  # the half-written last line is skipped
    assert s["finished"] == 2
    # 70 trials logged, 2 of them from the running setup: (300 - 68) // 6 = 38 more
    assert s["setups_fit_in_budget"] == 2 + 38
    assert [r["name"] for r in s["setups"]] == NAMES[:3]  # pending setups left out
    cur = s["current"]
    assert cur["index"] == 3 and cur["agent"]["agent_now"] == 3 and cur["agent"]["of"] == 5
    assert [x["run_id"] is not None for x in cur["seeds"]] == [True, True, True, False, False]
    first = s["setups"][0]
    assert first["dsr"] is None  # NaN made JSON-safe
    assert first["team"]["net_profit"] == -321.0
    assert [x["net_profit"] for x in first["seeds"]] == [-5, 10, -20, 3, -1]
    assert first["seeds"][0]["run_id"] == f"search/GOLD/{SID}/{NAMES[0]}/seed_0"
    card = first["seeds"][0]["card"]
    assert card["sentence"].startswith("This agent is mostly long (buys)")
    assert card["looks_at"] == []  # no explain file for this setup
    second = s["setups"][1]["seeds"][0]["card"]
    assert [x["group"] for x in second["looks_at"]] == ["time"]
    json.dumps(ov, allow_nan=False)


def test_overview_without_a_search(tmp_path) -> None:
    assert search_view.load_overview(None, tmp_path)["searches"] == []
    assert search_view.load_overview(tmp_path, tmp_path)["searches"] == []


def test_agent_phase_after_all_seeds() -> None:
    a = search_view._agent({"seeds": [0, 1, 2, 3, 4], "done": {str(i): {} for i in range(5)}})
    assert a["agent_now"] is None and a["phase"] == "team vote and checks"
    assert not math.isnan(a["done"])


def test_viewer_serves_the_search_overview(tmp_path) -> None:
    reports, arts = make_world(tmp_path)
    srv = make_server(arts, "127.0.0.1", 0, reports=reports)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                          daemon=True)
    th.start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.request("GET", "/api/search")
        r = c.getresponse()
        data = json.loads(r.read())
        c.close()
        assert r.status == 200 and data["searches"][0]["current"]["index"] == 3
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.request("GET", f"/api/run?id=search/GOLD/{SID}/{NAMES[0]}/seed_0")
        assert c.getresponse().status == 200
        c.close()
    finally:
        srv.shutdown()
        srv.server_close()
