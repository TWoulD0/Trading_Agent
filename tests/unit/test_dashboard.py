"""M6 dashboard: read-only static page from stored reports (hand-made report files in
the M3/M4/M5 formats). No MT5, no network."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ai_trader.cli.main import main
from ai_trader.dashboard.build import build_dashboard
from ai_trader.dashboard.collect import DashboardError, collect, redact
from ai_trader.dashboard.render import render
from ai_trader.safety.scanner import check_text
from tests.conftest import MT5

SECRETS = ("hunter2-pass", "AKIA-secret-key", "12345678-acct", "tok-abc-999", "XMGlobal-Demo-7")


def _w(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _metrics(sharpe: float, net: float, trades: int) -> dict:
    return {"net_profit": net, "sharpe": sharpe, "max_drawdown": 0.05, "trades": trades,
            "exposure": 0.4}


def _stress(net: float) -> dict:
    return {"g6_spread_x1.5_slip": {"net_profit": net}}


def _training(name: str, created: str) -> dict:
    seeds = [{"seed": s, "train": _metrics(1.0, 100.0, 50),
              "validation": _metrics(0.1 * s, 50.0 * s - 60, 40 + s),
              "stress_validation": _stress(-10.0)} for s in range(3)]
    return {
        "created_utc": created, "name": name, "data_id": "abc123", "sealed_test_used": False,
        "seeds": seeds,
        "ensemble": {"validation": _metrics(1.03, 410.0, 20),
                     "stress_validation": _stress(300.0)},
        "validation_screen": {"passed": True, "checks": {"sharpe_at_least_0.7": True}},
        "comparison": {"pass_mark_sharpe": 0.7, "median_validation_sharpe": 0.1,
                       "best_active_benchmark": "trend", "best_active_benchmark_sharpe": 0.51,
                       "median_beats_best_benchmark": False,
                       "profitable_seeds_validation": 1},
        "across_seeds": {"action_agreement": {"mean": 0.4}},
        # planted secrets: must never reach the page
        "config": {"password": SECRETS[0], "nested": [{"api_key": SECRETS[1]}],
                   "account_number": SECRETS[2], "token": SECRETS[3],
                   "server": SECRETS[4]},
    }


def _benchmarks() -> dict:
    v = {"validation": _metrics(0.51, 900.0, 30),
         "walk_forward": {"sharpe_all_folds": 0.2, "profitable_folds": 0.5}}
    return {"created_utc": "2026-12-13T00:20:00+00:00", "data_id": "abc123",
            "sealed_test_used": False, "best_active_benchmark_validation": "trend",
            "gold_price": {"validation_price_return": 0.358},
            "benchmarks": {"trend": {"selected": "ema_50_200", "variants": {"ema_50_200": v}},
                           "flat": {"selected": "flat", "variants": {"flat": v}}},
            "stress_validation": {"trend": _stress(100.0)}}


def _curves(folder: Path, cols: list[str]) -> None:
    idx = pd.date_range("2022-05-24", periods=50, freq="D", tz="UTC")
    pd.DataFrame({c: 10_000 + i * pd.Series(range(50), index=idx) for i, c in enumerate(cols)}
                 ).to_csv(folder / "equity_validation.csv")


def _selection(passed: bool) -> dict:
    verdict = ("candidate chosen; walk-forward and the sealed test come next" if passed else
               "NO EDGE FOUND (the best M5 setup fails the validation screen; the sealed "
               "test stays unused, D-073)")
    return {"created_utc": "2026-12-13T20:00:00+00:00", "data_id": "abc123",
            "rule": "highest ensemble validation Sharpe", "verdict": verdict,
            "sealed_test_allowed": passed,
            "table": [{"preset": "m5-c-every12", "ensemble_val_sharpe": 1.03,
                       "ensemble_val_net": 410.0, "ensemble_val_trades": 20,
                       "median_seed_val_sharpe": 0.2, "screen_passed": passed}],
            "candidate": {"preset": "m5-c-every12",
                          "bundles": ["C:/Users/someone/artifacts/b"]},
            "validation_screen": {"passed": passed, "checks": {"net_profit_positive": passed}}}


def _final(verdict: str) -> dict:
    return {"created_utc": "2026-12-14T10:00:00+00:00", "data_id": "abc123",
            "candidate": "m5-c-every12", "sealed_test_used": True, "verdict": verdict,
            "test": _metrics(0.3, 120.0, 18),
            "gates": {"verdict": verdict,
                      "gates": [{"gate": "G1", "passed": True, "value": 120.0, "rule": "net > 0"},
                                {"gate": "G5", "passed": verdict == "PASS", "value": 18,
                                 "rule": "trades >= 100"}]},
            "benchmarks_test": {"trend": {"variant": "ema_50_200", "net_profit": 50.0,
                                          "sharpe": 0.2, "trades": 30}}}


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    root = tmp_path / "reports"
    _w(root / "m3" / "snap" / "benchmark_report.json", _benchmarks())
    _curves(root / "m3" / "snap", ["trend", "flat"])
    run = root / "m5" / "snap" / "run1" / "ppo_report.json"
    _w(run, _training("m5-c-every12", "2026-12-13T19:00:00+00:00"))
    _curves(run.parent, ["seed_0", "seed_1", "seed_2", "ensemble"])
    _w(root / "m5" / "selection.json", _selection(passed=False))
    _w(root / "m5" / "walk_forward_20261213T210000Z.json",
       {"created_utc": "2026-12-13T21:00:00+00:00", "candidate": "m5-c-every12",
        "folds": [{"fold": 1, "validation_first_day": "2019-01-01",
                   "validation_last_day": "2019-06-30", "net_profit": -20.0, "sharpe": -0.3,
                   "max_drawdown": 0.02, "trades": 3}],
        "wf_sharpe_all_folds": -0.3, "profitable_folds": 0.0, "buy_hold_wf_sharpe": 0.4})
    (root / "trials.jsonl").write_text("\n".join(json.dumps(
        {"trial_id": f"t{i}", "time_utc": "2026-12-13", "kind": "ppo", "name": "x",
         "split": "validation", "metrics": {"sharpe": 0.1, "net_profit": 1.0, "trades": 5},
         "params": {"login": SECRETS[4]}}) for i in range(3)) + "\n", encoding="utf-8")
    _w(root / "m1" / "private_settings.json", {"password": SECRETS[0], "note": SECRETS[1]})
    return root


def test_no_edge_found_is_the_headline(reports: Path) -> None:
    html = render(collect(reports))
    assert "Current answer: NO EDGE FOUND" in html
    assert "v-noedge" in html
    assert "Sealed test: <b>not used</b>" in html


def test_final_report_verdict_wins(reports: Path) -> None:
    _w(reports / "m5" / "final" / "final_report.json", _final("PASS"))
    html = render(collect(reports))
    assert "Current answer: PASS" in html and "Sealed test: <b>USED (once)</b>" in html
    _w(reports / "m5" / "final" / "final_report.json", _final("NO EDGE FOUND"))
    html = render(collect(reports))
    assert "Current answer: NO EDGE FOUND" in html
    assert "Verdict: NO EDGE FOUND" in html


def test_failed_walk_forward_means_no_edge(reports: Path) -> None:
    _w(reports / "m5" / "selection.json", _selection(passed=True))
    html = render(collect(reports))
    assert "Current answer: NO EDGE FOUND" in html
    assert "fails G3 and G7" in html and "Sealed test: <b>not used</b>" in html
    # the candidate box says the later walk-forward failed, not "next steps"
    assert "NO EDGE FOUND: the later walk-forward failed G3 and G7. The sealed test was " \
        "not used." in html
    assert '<div class="verdict v-open">candidate chosen' not in html
    _w(reports / "m5" / "walk_forward_20261213T210000Z.json",
       {"created_utc": "2026-12-13T21:00:00+00:00", "candidate": "m5-c-every12", "folds": [],
        "wf_sharpe_all_folds": 0.9, "profitable_folds": 0.75, "buy_hold_wf_sharpe": 0.4})
    html = render(collect(reports))
    assert "Current answer: Not decided yet" in html
    assert '<div class="verdict v-open">candidate chosen' in html


def test_validation_only_is_not_decided(tmp_path: Path) -> None:
    root = tmp_path / "r"
    _w(root / "m4" / "s" / "r" / "ppo_report.json", _training("ppo-v1", "2026-12-13"))
    html = render(collect(root))
    assert "Current answer: Not decided yet" in html


def test_every_report_is_labeled_and_demo_and_fixture_marked(reports: Path) -> None:
    _w(reports / "shadow" / "x" / "ppo_report.json", _training("shadow", "2027-01-01"))
    _w(reports / "m5-fixture" / "selection.json", _selection(passed=True))
    col = collect(reports)
    html = render(col)
    cards = html.count('<div class="card"><h3>')
    sim = html.count('<span class="tag t-sim">SIMULATED (backtest on past data)</span>')
    demo = html.count('<span class="tag t-demo">DEMO ACCOUNT')
    assert cards == len(col.reports) == sim + demo
    assert demo == 1
    assert html.count("FIXTURE (smoke test, not research)") == 1
    # a fixture smoke run never decides the headline
    assert "Current answer: NO EDGE FOUND" in html


def test_no_secrets_on_the_page(reports: Path) -> None:
    html = render(collect(reports))
    for s in SECRETS:
        assert s not in html
    assert "private_settings.json" in html  # listed by name only
    assert "C:/Users" not in html  # bundle paths are not shown


def test_redact_is_recursive() -> None:
    out = redact({"a": [{"Password": "x"}], "account": {"login": 1}, "accounts_ok": 2,
                  "ok": "y"})
    assert out == {"a": [{"Password": "[hidden]"}], "account": "[hidden]",
                   "accounts_ok": 2, "ok": "y"}


def test_page_has_no_buttons_forms_scripts_links_or_order_code(reports: Path) -> None:
    _w(reports / "m5" / "final" / "final_report.json", _final("PASS"))
    html = render(collect(reports)).lower()
    html = html.replace('xmlns="http://www.w3.org/2000/svg"', "")  # svg namespace, not a link
    for bad in ("<script", "<form", "<button", "<input", "<a ", "<iframe", "<link",
                "javascript:", "http://", "https://"):
        assert bad not in html, bad
    assert re.search(r"\son\w+\s*=", html) is None  # no event handlers
    assert check_text(html) == []


def test_text_is_escaped(tmp_path: Path) -> None:
    root = tmp_path / "r"
    _w(root / "m4" / "s" / "r" / "ppo_report.json",
       _training("<script>x</script>", "2026-12-13"))
    html = render(collect(root))
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_charts_are_inline_svg(reports: Path) -> None:
    html = render(collect(reports))
    assert html.count("<svg ") == 2
    assert "ensemble" in html


def test_broken_file_is_listed_not_hidden(reports: Path) -> None:
    (reports / "m4").mkdir()
    (reports / "m4" / "ppo_report.json").write_text("{broken", encoding="utf-8")
    html = render(collect(reports))
    assert "Files that could not be read" in html and "m4/ppo_report.json" in html


def test_empty_and_missing_folder(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert "Current answer: No results yet" in render(collect(tmp_path / "empty"))
    with pytest.raises(DashboardError):
        collect(tmp_path / "missing")


def test_old_dashboard_is_not_read_as_input(reports: Path) -> None:
    out = build_dashboard(reports)
    assert out == reports / "dashboard" / "index.html"
    _w(reports / "dashboard" / "selection.json", _selection(passed=True))
    assert all(r.path.parts[0] != "dashboard" for r in collect(reports).reports)


def test_cli_writes_the_page(reports: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "page.html"
    assert main(["dashboard", "--reports", str(reports), "--out", str(out)]) == 0
    assert out.is_file() and "NO EDGE FOUND" in out.read_text(encoding="utf-8")
    assert main(["dashboard", "--reports", str(tmp_path / "missing")]) == 1
    assert "dashboard failed" in capsys.readouterr().out


def test_works_without_mt5(reports: Path, tmp_path: Path) -> None:
    """MT5 import is blocked in a fresh interpreter; the dashboard still builds."""
    code = (f"import sys; sys.modules[{MT5!r}] = None\n"
            "from pathlib import Path\n"
            "from ai_trader.dashboard.build import build_dashboard\n"
            f"p = build_dashboard(Path({str(reports)!r}), Path({str(tmp_path / 'o.html')!r}))\n"
            "print(p.is_file())\n")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=False, timeout=120)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "True"
