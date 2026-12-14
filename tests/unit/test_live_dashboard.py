"""Live training dashboard (M6 extension): the live files and the local read-only viewer.

The live runs here come from the real recorder and real simulator runs of a scripted rule
on synthetic bars (``tests/live_helpers.py``). This is **not** a PPO test: the PPO hook
is tested on the PC (``tests/integration/test_live_ppo.py``, marker ``torch``).
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
from pathlib import Path

import pytest

from ai_trader.agents.experiment import ExperimentConfig, run_experiment
from ai_trader.cli.main import build_parser
from ai_trader.dashboard import live_log
from ai_trader.dashboard.collect import HIDDEN, SIMULATED
from ai_trader.dashboard.live_log import LiveRecorder
from ai_trader.dashboard.live_server import (
    CSP,
    LiveServerError,
    _host_ok,
    make_server,
    static_file,
)
from ai_trader.environments.trading_env import EnvConfig
from ai_trader.safety import scanner
from tests.agent_helpers import SMALL_CFG
from tests.feature_helpers import synthetic_bars
from tests.live_helpers import write_fake_run
from tests.regression.test_ppo_experiment_plumbing import scripted_trainer
from tests.sim_helpers import xm_spec

SEED0 = "exp/seed_0"


def _strict(text: str):
    """JSON without NaN or infinity (what browsers can parse)."""
    def bad(c: str):
        raise ValueError(c)
    return json.loads(text, parse_constant=bad)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("live")
    write_fake_run(root / "exp", seeds=(0, 1), seed=0, checks=3, finish=True)
    return root


def test_recorder_writes_all_live_files_with_simulated_label(run_dir: Path) -> None:
    folder = run_dir / "exp" / "seed_0" / live_log.LIVE_DIR
    for name in (live_log.STATUS, live_log.PRICES, live_log.ROLLOUTS, live_log.PROGRESS,
                 *live_log.CHECK_FILES.values()):
        assert (folder / name).is_file(), name
    status = _strict((folder / live_log.STATUS).read_text())
    assert status["label"] == SIMULATED and status["phase"] == "finished"
    assert status["checks"] == 3 and status["best"] is not None
    assert status["validation"]["first_day"] <= status["validation"]["last_day"]
    for name in (live_log.PRICES, *live_log.CHECK_FILES.values()):
        assert _strict((folder / name).read_text())["label"] == SIMULATED
    assert not list(folder.glob("*.tmp"))  # atomic writes leave no temp files
    assert (run_dir / "exp" / live_log.RUN_PLAN).is_file()


def test_progress_and_rollouts_have_one_line_each(run_dir: Path) -> None:
    folder = run_dir / "exp" / "seed_0" / live_log.LIVE_DIR
    prog = live_log.read_jsonl(folder / live_log.PROGRESS)
    assert [p["step"] for p in prog] == [1000, 2000, 3000]
    assert prog[0]["best"] is True
    assert set(live_log.METRIC_KEYS) <= set(prog[0])
    assert abs(sum(prog[0]["actions"].values()) - 1.0) < 1e-9
    assert len(live_log.read_jsonl(folder / live_log.ROLLOUTS)) == 6


def test_trades_and_equity_match_the_price_bars(run_dir: Path) -> None:
    folder = run_dir / "exp" / "seed_0" / live_log.LIVE_DIR
    prices = _strict((folder / live_log.PRICES).read_text())
    check = _strict((folder / "check_latest.json").read_text())
    n = len(prices["t"])
    assert n == len(prices["o"]) == len(prices["h"]) == len(prices["l"]) == len(prices["c"])
    assert prices["t"] == sorted(prices["t"])
    assert check["trades"], "the rule should trade on the synthetic bars"
    for t in check["trades"]:
        assert 0 <= t["entry_bar"] <= t["exit_bar"] < n
        assert t["side"] in {"long", "short"}
    eq = check["equity"]
    assert len(eq["t"]) == len(eq["v"]) == len(eq["dd"]) <= live_log.MAX_EQUITY_POINTS
    assert prices["t"][0] <= eq["t"][0] and eq["t"][-1] <= prices["t"][-1]
    assert check["metrics"]["trades"] == len(check["trades"])


def test_best_check_is_the_best_progress_row(run_dir: Path) -> None:
    folder = run_dir / "exp" / "seed_0" / live_log.LIVE_DIR
    prog = live_log.read_jsonl(folder / live_log.PROGRESS)
    best = json.loads((folder / "check_best.json").read_text())
    assert best["step"] == max(prog, key=lambda p: p["sharpe"])["step"]
    assert best["best"] is True


def test_equity_is_thinned_to_the_limit() -> None:
    idx = live_log._thin(10_000, 2000)
    assert len(idx) <= 2000 and idx[0] == 0 and idx[-1] == 9999
    assert list(live_log._thin(5, 2000)) == [0, 1, 2, 3, 4]


def test_nan_and_numpy_values_become_plain_json() -> None:
    import numpy as np  # noqa: PLC0415

    out = live_log._clean({"a": float("nan"), "b": np.float32(1.5), "c": [float("inf"), 2]})
    assert out == {"a": None, "b": 1.5, "c": [None, 2]}


def test_a_failed_write_is_logged_and_never_stops_training(tmp_path, caplog) -> None:
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("x")
    rec = LiveRecorder(blocker / "live", seed=3, total_steps=10, eval_every=5, patience=1)
    with caplog.at_level(logging.ERROR):
        rec.rollout(5, reward_mean=0.0, actions=live_log.action_mix([0, 1]), stats={})
        rec.finish(steps_done=10, early_stopped=False)  # disabled: no second error
    assert rec.enabled is False
    errors = [r for r in caplog.records if "live dashboard files" in r.getMessage()]
    assert len(errors) == 1


def test_secret_like_config_values_are_hidden(tmp_path) -> None:
    rec = LiveRecorder(tmp_path / "live", seed=0, total_steps=10, eval_every=5, patience=1,
                       config={"password": "x", "n_envs": 8})
    rec.rollout(5, reward_mean=None, actions={}, stats={})
    st = json.loads((tmp_path / "live" / live_log.STATUS).read_text())
    assert st["config"] == {"password": HIDDEN, "n_envs": 8}


def test_jsonl_reader_skips_a_half_written_last_line_but_not_a_broken_one(tmp_path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"a":1}\n{"a":2}\n{"a":')
    assert live_log.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    p.write_text('{"a":1}\nbroken\n{"a":2}\n')
    with pytest.raises(live_log.LiveLogError):
        live_log.read_jsonl(p)
    assert live_log.read_jsonl(tmp_path / "missing.jsonl") == []


def test_runs_are_found_and_unknown_ids_are_refused(run_dir: Path) -> None:
    runs = live_log.find_runs(run_dir)
    assert [r.run_id for r in runs] == [SEED0]
    data = live_log.load_run(run_dir, SEED0)
    assert data["plan"]["seeds"] == [0, 1] and data["plan_seed_folders"] == [SEED0]
    assert data["has_best"] is True and len(data["progress"]) == 3
    for bad in ("../exp/seed_0", "exp", "/etc", "exp/seed_0/live", ""):
        with pytest.raises(live_log.LiveLogError):
            live_log.load_run(run_dir, bad)
    with pytest.raises(live_log.LiveLogError):
        live_log.load_check(run_dir, SEED0, "../status")
    assert live_log.find_runs(run_dir / "missing") == []


def test_before_the_first_check_the_api_gives_empty_results_not_errors(tmp_path) -> None:
    rec = LiveRecorder(tmp_path / "exp" / "seed_0" / live_log.LIVE_DIR, seed=0,
                       total_steps=10, eval_every=5, patience=1)
    rec.rollout(1, reward_mean=None, actions={}, stats={})  # no start(), no check yet
    assert live_log.load_check(tmp_path, SEED0, "latest")["empty"] is True
    assert live_log.load_check(tmp_path, SEED0, "best")["empty"] is True
    assert live_log.load_prices(tmp_path, SEED0)["empty"] is True
    with pytest.raises(live_log.LiveLogError):
        live_log.load_check(tmp_path, "exp/seed_9", "latest")


def test_a_new_start_clears_old_live_files(tmp_path) -> None:
    rec, data, pp = write_fake_run(tmp_path / "exp", checks=2)
    folder = tmp_path / "exp" / "seed_0" / live_log.LIVE_DIR
    again = LiveRecorder(folder, seed=0, total_steps=10, eval_every=5, patience=1)
    again.start(data.md, pp.splits.validation)
    assert not (folder / live_log.PROGRESS).exists()
    assert not (folder / "check_best.json").exists()
    assert json.loads((folder / live_log.STATUS).read_text())["checks"] == 0


def test_experiment_writes_the_run_plan_with_each_done_seed(tmp_path) -> None:
    bars = synthetic_bars("2022-01-02", "2022-10-01", seed=11)
    cfg = ExperimentConfig(seeds=(0,), report=SMALL_CFG, env=EnvConfig(episode_bars=200),
                           importance=False, ensemble=False)
    run_experiment(bars, xm_spec(), tmp_path, cfg=cfg, source="syn",
                   trainer=scripted_trainer)
    plan = json.loads((tmp_path / live_log.RUN_PLAN).read_text())
    assert plan["phase"] == "finished" and plan["seeds"] == [0]
    assert set(plan["done"]["0"]) == {"sharpe", "net_profit", "max_drawdown", "trades"}


# ----- the viewer ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def server(run_dir: Path):
    srv = make_server(run_dir, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                          daemon=True)
    th.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _req(port: int, method: str, path: str, host: str | None = None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": host} if host else {}
    c.request(method, path, headers=headers)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r, body


def test_viewer_serves_the_page_with_strict_headers(server: int) -> None:
    r, body = _req(server, "GET", "/")
    assert r.status == 200 and b"SIMULATED" in body
    assert r.getheader("Content-Security-Policy") == CSP
    assert r.getheader("X-Content-Type-Options") == "nosniff"
    assert r.getheader("Cache-Control") == "no-store"
    for path in ("/live.js", "/live.css"):
        assert _req(server, "GET", path)[0].status == 200


def test_viewer_api_returns_runs_and_data(server: int) -> None:
    r, body = _req(server, "GET", "/api/runs")
    runs = _strict(body.decode())
    assert r.status == 200 and runs["label"] == SIMULATED
    assert [x["id"] for x in runs["runs"]] == [SEED0]
    for path in (f"/api/run?id={SEED0}", f"/api/prices?id={SEED0}",
                 f"/api/check?id={SEED0}&which=latest", f"/api/check?id={SEED0}&which=best"):
        r, body = _req(server, "GET", path)
        assert r.status == 200, path
        _strict(body.decode())


def test_viewer_refuses_unknown_paths_ids_and_methods(server: int) -> None:
    for path in ("/api/run?id=../../etc", "/api/check?id=exp/seed_0&which=status",
                 "/api/nothing", "/../pyproject.toml", "/static/live.js"):
        assert _req(server, "GET", path)[0].status == 404, path
    for method in ("POST", "PUT", "DELETE", "PATCH"):
        assert _req(server, method, "/api/runs")[0].status == 501, method


def test_viewer_refuses_other_host_names(server: int) -> None:
    assert _req(server, "GET", "/api/runs", host="evil.example:80")[0].status == 403
    assert _req(server, "GET", "/", host="localhost:1")[0].status == 200
    assert _host_ok("[::1]:8765") and _host_ok("127.0.0.1") and not _host_ok(None)
    assert not _host_ok("127.0.0.1.evil.com") and not _host_ok("192.168.1.5:8765")


def test_viewer_listens_on_loopback_only(tmp_path) -> None:
    for host in ("0.0.0.0", "192.168.1.5", "", "::"):
        with pytest.raises(LiveServerError):
            make_server(tmp_path, host, 0)
    with pytest.raises(LiveServerError):
        make_server(tmp_path / "missing", "127.0.0.1", 0)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["dashboard", "--live", "--host", "0.0.0.0"])


def test_page_files_load_nothing_from_outside_and_cannot_trade() -> None:
    files = {n: static_file(n).decode("utf-8") for n in ("live.html", "live.js", "live.css")}
    text = "\n".join(files.values())
    # no inline styles or scripts: the page's own CSP would block them
    for bad in ("style=", "style:", "<style", "onclick", "onload=", "<script>",
                "http://", "https://", "//cdn", "<form", "<iframe", "<input", "<button",
                "method:", "XMLHttpRequest", "WebSocket", "eval(", "innerHTML",
                "localStorage", "javascript:"):
        assert bad not in text, bad
    # the page only GETs its own API
    js = files["live.js"]
    assert js.count("fetch(") == 1 and 'getJson("/api/' in js
    for rule, rx in scanner.TEXT_RULES:
        assert not rx.search(text), rule
    assert "SIMULATED" in files["live.html"]


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_chart_times_are_real_dates_for_any_time_resolution(unit) -> None:
    """pandas 3 can store times in microseconds; the chart must still get real UTC
    seconds (the owner's PC showed 1970-01-20 on every bar, D-121)."""
    import pandas as pd  # noqa: PLC0415

    idx = pd.DatetimeIndex(["2022-05-24 00:00", "2024-08-26 23:00"], tz="UTC").as_unit(unit)
    secs = live_log.unix_seconds(idx)
    assert secs.tolist() == [1653350400, 1724713200]
    back = pd.to_datetime(secs, unit="s", utc=True)
    assert back[0].year == 2022 and back[1].year == 2024
