"""Render the collected reports as one static HTML page.

The page has no JavaScript, no forms, no buttons and no links to anything outside the
page: it only shows numbers. Every text value is HTML-escaped. Every report carries a
SIMULATED or DEMO label, and smoke runs on the fixture carry a FIXTURE label.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from html import escape
from typing import Any

from ai_trader.dashboard.collect import DEMO, Collection, Report
from ai_trader.evaluation import chart, gates

TRIAL_BUDGET = gates.GateThresholds().trial_budget
PASS_MARK = gates.GateThresholds().g2_min_sharpe
LAST_TRIALS = 25

CSS = """
body{font-family:system-ui,sans-serif;margin:0;background:#f7f7f5;color:#1a1a1a}
main{max-width:1100px;margin:0 auto;padding:16px 24px 48px}
h1{font-size:24px;margin:8px 0}h2{font-size:19px;margin:28px 0 8px;
border-bottom:1px solid #ddd;padding-bottom:4px}h3{font-size:15px;margin:18px 0 6px}
.banner{background:#fff4d6;border:1px solid #e0b84a;padding:10px 14px;border-radius:6px}
.verdict{font-size:20px;font-weight:700;padding:12px 14px;border-radius:6px;margin:12px 0}
.v-pass{background:#e3f6e8;border:2px solid #008a17}
.v-noedge{background:#fde8e8;border:2px solid #c0392b}
.v-open{background:#eef3fb;border:2px solid #257de0}
.tag{display:inline-block;font-size:11px;font-weight:700;padding:1px 6px;border-radius:4px;
margin-right:6px;vertical-align:middle;border:1px solid}
.t-sim{background:#eef3fb;border-color:#257de0;color:#1a4f8f}
.t-demo{background:#fff0e6;border-color:#f47230;color:#8a3a0a}
.t-fix{background:#f0f0f0;border-color:#888;color:#444}
table{border-collapse:collapse;margin:6px 0 10px;background:#fff;font-size:13px}
th,td{border:1px solid #ddd;padding:4px 8px;text-align:left}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.no{color:#c0392b;font-weight:700}.yes{color:#008a17;font-weight:700}
.muted{color:#6b6b6b;font-size:12px}.card{background:#fff;border:1px solid #ddd;
border-radius:6px;padding:8px 14px;margin:10px 0}svg{max-width:100%;height:auto}
"""


# ----- small formatting helpers ------------------------------------------------------

def _get(d: Any, *keys: Any) -> Any:
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        else:
            return None
    return d


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return "n/a" if v is None else escape(str(v))
    if isinstance(v, float) and math.isnan(v):
        return "n/a"
    return f"{v:,.{digits}f}" if isinstance(v, float) else f"{v:,}"


def _pct(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return "n/a"
    return f"{v:.1%}"


def _yes(v: Any) -> str:
    if v is None:
        return '<span class="muted">n/a</span>'
    return '<span class="yes">yes</span>' if v else '<span class="no">NO</span>'


def _t(v: Any) -> str:
    return escape("n/a" if v is None else str(v))


def _table(head: list[str], rows: list[list[str]], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    out = ["<table><tr>" + "".join(f"<th>{escape(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        cells = "".join(f'<td class="n">{c}</td>' if i in numeric else f"<td>{c}</td>"
                        for i, c in enumerate(r))
        out.append(f"<tr>{cells}</tr>")
    out.append("</table>")
    return "\n".join(out)


def _tags(r: Report) -> str:
    cls = "t-demo" if r.label == DEMO else "t-sim"
    text = "DEMO ACCOUNT (XM demo, not real money)" if r.label == DEMO else \
        "SIMULATED (backtest on past data)"
    tag = f'<span class="tag {cls}">{text}</span>'
    if r.fixture:
        tag += '<span class="tag t-fix">FIXTURE (smoke test, not research)</span>'
    return tag


def _head(r: Report, title: str) -> str:
    return (f'<h3>{_tags(r)}{escape(title)}</h3><p class="muted">File '
            f"<code>{escape(r.path.as_posix())}</code> · created {_t(r.created or None)} · "
            f"data id <code>{_t(r.data.get('data_id'))}</code></p>")


def _chart(r: Report, title: str) -> str:
    if r.curves is None or r.curves.empty:
        return ""
    cols = list(r.curves.columns)
    note = ""
    if len(cols) > len(chart.SERIES_COLORS):
        note = (f'<p class="muted">Chart shows the first {len(chart.SERIES_COLORS)} of '
                f"{len(cols)} curves.</p>")
        cols = cols[:len(chart.SERIES_COLORS)]
    curves = {str(c): r.curves[c].dropna() for c in cols if r.curves[c].notna().any()}
    if not curves:
        return ""
    return chart.equity_svg(curves, title) + note


# ----- sections ----------------------------------------------------------------------

def _verdict_class(text: str) -> str:
    if text.startswith(gates.PASS):
        return "v-pass"
    return "v-noedge" if gates.NO_EDGE in text else "v-open"


def wf_gates(d: dict[str, Any]) -> dict[str, bool | None]:
    """G3 and G7 on a walk-forward file (same rules as ``gates.evaluate``)."""
    th = gates.GateThresholds()
    wf, bh, share = (d.get("wf_sharpe_all_folds"), d.get("buy_hold_wf_sharpe"),
                     d.get("profitable_folds"))
    nums = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (wf, bh))
    return {"G3": (wf > bh) if nums else None,
            "G7": (share >= th.g7_min_profitable_folds)
            if isinstance(share, int | float) else None}


def current_answer(col: Collection) -> tuple[str, str]:
    """(headline, explanation): the newest final answer the reports support."""
    finals = [r for r in col.of("final") if not r.fixture]
    if finals:
        r = finals[0]
        v = str(r.data.get("verdict") or "unknown")
        return v, f"Sealed test result from {r.path.as_posix()} ({r.created})."
    sels = [r for r in col.of("selection") if not r.fixture]
    if sels and gates.NO_EDGE in str(sels[0].data.get("verdict", "")):
        return gates.NO_EDGE, str(sels[0].data["verdict"])
    wfs = [r for r in col.of("walk_forward") if not r.fixture]
    if wfs:
        failed = [g for g, ok in wf_gates(wfs[0].data).items() if ok is False]
        if failed:
            return gates.NO_EDGE, (f"The walk-forward of candidate {wfs[0].data.get('candidate')}"
                                   f" fails {' and '.join(failed)} ({wfs[0].path.as_posix()}). "
                                   "The sealed test stays unused (D-073).")
    if sels:
        return ("Not decided yet", "A candidate is chosen. The sealed test has not run. "
                f"Selection says: {sels[0].data.get('verdict')}")
    runs = [r for r in col.of("training") if not r.fixture]
    if runs:
        c = runs[0].data.get("comparison") or {}
        return ("Not decided yet", "Only validation results exist (information, not a "
                f"gate). Newest run {runs[0].data.get('name')}: median seed Sharpe "
                f"{_num(c.get('median_validation_sharpe'))}, pass mark "
                f"{_num(c.get('pass_mark_sharpe', PASS_MARK))}.")
    return "No results yet", "No research reports were found in the reports folder."


def _final(r: Report) -> str:
    d = r.data
    t = d.get("test") or {}
    rows = [[_t(g.get("gate")), _yes(g.get("passed")), _t(g.get("value")), _t(g.get("rule"))]
            for g in _get(d, "gates", "gates") or []]
    out = [_head(r, f"Sealed test, candidate {d.get('candidate')}"),
           f'<div class="verdict {_verdict_class(str(d.get("verdict", "")))}">Verdict: '
           f"{_t(d.get('verdict'))}</div>",
           _table(["Net USD", "Sharpe", "Max drawdown", "Trades", "Exposure"],
                  [[_num(t.get("net_profit")), _num(t.get("sharpe")),
                    _pct(t.get("max_drawdown")), _num(t.get("trades")),
                    _pct(t.get("exposure"))]], {0, 1, 2, 3, 4}),
           _table(["Gate", "Pass", "Value", "Rule"], rows)]
    bt = d.get("benchmarks_test") or {}
    if bt:
        out.append(_table(["Benchmark (test)", "Variant", "Net USD", "Sharpe", "Trades"],
                          [[_t(f), _t(b.get("variant")), _num(b.get("net_profit")),
                            _num(b.get("sharpe")), _num(b.get("trades"))]
                           for f, b in bt.items()], {2, 3, 4}))
    return "\n".join(out)


def later_walk_forward(col: Collection, sel: Report) -> tuple[Report, list[str]] | None:
    """The newest walk-forward of this selection's candidate (same fixture-ness, not
    older than the choice) and the walk-forward gates it fails."""
    cand = _get(sel.data, "candidate", "preset")
    for w in col.of("walk_forward"):
        if (w.fixture == sel.fixture and w.data.get("candidate") == cand
                and w.created >= sel.created):
            return w, [g for g, ok in wf_gates(w.data).items() if ok is False]
    return None


def _selection(r: Report, col: Collection) -> str:
    d = r.data
    rows = [[_t(x.get("preset")), _num(x.get("ensemble_val_sharpe")),
             _num(x.get("ensemble_val_net")), _num(x.get("ensemble_val_trades")),
             _num(x.get("median_seed_val_sharpe")), _yes(x.get("screen_passed"))]
            for x in d.get("table") or []]
    checks = _get(d, "validation_screen", "checks") or {}
    sealed_used = any(f.data.get("sealed_test_used") is True and f.fixture == r.fixture
                      for f in col.of("final"))
    later = later_walk_forward(col, r)
    if later is not None and later[1]:
        w, failed = later
        status = (f'<div class="verdict v-noedge">{gates.NO_EDGE}: the later walk-forward '
                  f"failed {' and '.join(failed)}. The sealed test was "
                  f"{'used' if sealed_used else 'not used'}.</div>"
                  f'<p class="muted">Walk-forward file <code>{escape(w.path.as_posix())}'
                  f"</code>. Status written at the time of the choice: "
                  f"{_t(d.get('verdict'))}</p>")
        allowed = (f"Screen allowed the sealed test: {_yes(d.get('sealed_test_allowed'))}. "
                   f"Sealed test used: {_yes(sealed_used)}")
    else:
        status = (f'<div class="verdict {_verdict_class(str(d.get("verdict", "")))}">'
                  f"{_t(d.get('verdict'))}</div>")
        allowed = (f"Sealed test allowed: {_yes(d.get('sealed_test_allowed'))}. "
                   f"Sealed test used: {_yes(sealed_used)}")
    return "\n".join([
        _head(r, f"Candidate choice: {_get(d, 'candidate', 'preset')}"), status,
        f'<p class="muted">Rule: {_t(d.get("rule"))}. {allowed}</p>',
        _table(["Preset", "Ensemble val Sharpe", "Ensemble val net USD", "Ensemble val trades",
                "Median seed val Sharpe", "Screen passed"], rows, {1, 2, 3, 4}),
        _table(["Validation screen check", "Pass"],
               [[_t(k), _yes(v)] for k, v in checks.items()]) if checks else ""])


def _walk_forward(r: Report) -> str:
    d = r.data
    rows = [[_num(f.get("fold")), f"{_t(f.get('validation_first_day'))} .. "
             f"{_t(f.get('validation_last_day'))}", _num(f.get("net_profit")),
             _num(f.get("sharpe")), _pct(f.get("max_drawdown")), _num(f.get("trades"))]
            for f in d.get("folds") or []]
    return "\n".join([
        _head(r, f"Walk-forward, candidate {d.get('candidate')}"),
        f"<p>All folds Sharpe <b>{_num(d.get('wf_sharpe_all_folds'))}</b> vs buy-and-hold "
        f"{_num(d.get('buy_hold_wf_sharpe'))}. Profitable folds "
        f"<b>{_pct(d.get('profitable_folds'))}</b> (gate G7 needs 60%).</p>",
        _table(["Gate", "Pass"], [[g, _yes(ok)] for g, ok in wf_gates(d).items()]),
        _table(["Fold", "Window", "Net USD", "Sharpe", "Max DD", "Trades"], rows,
               {0, 2, 3, 4, 5})])


def _seed_row(name: str, e: dict[str, Any]) -> list[str]:
    v = e.get("validation") or {}
    stress = e.get("stress_validation") or {}
    g6 = next((x.get("net_profit") for k, x in stress.items() if str(k).startswith("g6")),
              None)
    return [_t(name), _num(_get(e, "train", "sharpe")), _num(v.get("net_profit")),
            _num(v.get("sharpe")), _pct(v.get("max_drawdown")), _num(v.get("trades")),
            _pct(v.get("exposure")), _num(g6)]


def _training(r: Report) -> str:
    d = r.data
    rows = [_seed_row(f"seed {s.get('seed')}", s) for s in d.get("seeds") or []]
    ens = d.get("ensemble")
    if isinstance(ens, dict):
        rows.append(_seed_row("ensemble", ens))
    c = d.get("comparison") or {}
    out = [_head(r, f"Training run {d.get('name')} (VALIDATION, information only)"),
           '<p class="muted">Each seed\'s checkpoint was chosen on validation, so these '
           "numbers are optimistic.</p>",
           _table(["Model", "Train Sharpe", "Val net USD", "Val Sharpe", "Val max DD",
                   "Val trades", "Exposure", "G6 stress net"], rows, {1, 2, 3, 4, 5, 6, 7}),
           _table(["Check", "Value"], [
               ["Median seed val Sharpe", _num(c.get("median_validation_sharpe"))],
               ["Pass mark", _num(c.get("pass_mark_sharpe"))],
               ["Best active benchmark", f"{_t(c.get('best_active_benchmark'))} "
                f"({_num(c.get('best_active_benchmark_sharpe'))})"],
               ["Median beats best benchmark", _yes(c.get("median_beats_best_benchmark"))],
               ["Profitable seeds on validation",
                f"{_num(c.get('profitable_seeds_validation'))} of {len(d.get('seeds') or [])}"],
               ["Seed action agreement",
                _pct(_get(d, "across_seeds", "action_agreement", "mean"))]])]
    scr = d.get("validation_screen")
    if isinstance(scr, dict):
        out.append(f"<p>M5 validation screen passed: {_yes(scr.get('passed'))}</p>")
        out.append(_table(["Screen check", "Pass"],
                          [[_t(k), _yes(v)] for k, v in (scr.get("checks") or {}).items()]))
    out.append(_chart(r, "Equity on VALIDATION (USD), SIMULATED"))
    return "\n".join(out)


def _benchmarks(r: Report) -> str:
    d = r.data
    rows = []
    for fam, f in (d.get("benchmarks") or {}).items():
        sel = f.get("selected")
        e = _get(f, "variants", sel) or {}
        v, wf = e.get("validation") or {}, e.get("walk_forward") or {}
        st = _get(d, "stress_validation", fam) or {}
        g6 = next((x.get("net_profit") for k, x in st.items() if str(k).startswith("g6")),
                  None)
        rows.append([_t(fam), _t(sel), _num(v.get("net_profit")), _num(v.get("sharpe")),
                     _pct(v.get("max_drawdown")), _num(v.get("trades")),
                     _num(wf.get("sharpe_all_folds")), _pct(wf.get("profitable_folds")),
                     _num(g6)])
    return "\n".join([
        _head(r, "Benchmarks (VALIDATION)"),
        f"<p>Best active benchmark: <b>{_t(d.get('best_active_benchmark_validation'))}</b>. "
        f"Gold price on validation: "
        f"{_pct(_get(d, 'gold_price', 'validation_price_return'))}.</p>",
        _table(["Benchmark", "Selected", "Val net USD", "Val Sharpe", "Val max DD",
                "Val trades", "WF Sharpe", "WF profitable folds", "G6 stress net"], rows,
               {2, 3, 4, 5, 6, 7, 8}),
        _chart(r, "Equity on VALIDATION, selected variant per benchmark (USD), SIMULATED")])


def _trials(col: Collection) -> str:
    if col.trial_log_path is None:
        return "<p>No trial log found (<code>trials.jsonl</code>).</p>"
    ids = {t.get("trial_id") for t in col.trials}
    kinds: dict[str, int] = {}
    for t in col.trials:
        kinds[str(t.get("kind"))] = kinds.get(str(t.get("kind")), 0) + 1
    last = col.trials[-LAST_TRIALS:][::-1]
    rows = [[_t(t.get("time_utc")), _t(t.get("kind")), _t(t.get("name")), _t(t.get("split")),
             _num(_get(t, "metrics", "sharpe")), _num(_get(t, "metrics", "net_profit")),
             _num(_get(t, "metrics", "trades"))] for t in last]
    return "\n".join([
        f"<p>Distinct trials: <b>{len(ids)}</b> of the budget {TRIAL_BUDGET}. Lines by "
        "kind: " + ", ".join(f"{escape(k)} {n}" for k, n in sorted(kinds.items())) + "</p>",
        f'<p class="muted">Newest {len(last)} lines, newest first.</p>',
        _table(["Time UTC", "Kind", "Name", "Split", "Sharpe", "Net USD", "Trades"], rows,
               {4, 5, 6})])


def _section(title: str, reports: list[Report], fn: Any, empty: str) -> str:
    body = [fn(r) for r in reports] or [f"<p class=\"muted\">{escape(empty)}</p>"]
    return f"<h2>{escape(title)}</h2>\n" + "\n".join(f'<div class="card">{b}</div>'
                                                     for b in body)


def render(col: Collection, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    head, why = current_answer(col)
    sealed_used = any(r.data.get("sealed_test_used") is True for r in col.of("final")
                      if not r.fixture)
    demo = [r for r in col.reports if r.label == DEMO]
    parts = [
        "<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; img-src data:\">",
        "<title>AI Trader results (read-only)</title>", f"<style>{CSS}</style></head>",
        "<body><main>", "<h1>AI Trader research results (read-only)</h1>",
        '<div class="banner"><b>Read-only page.</b> All results are <b>SIMULATED</b> '
        "(backtests on past gold data, with costs) unless a section is marked "
        "<b>DEMO ACCOUNT</b>. No real money. This page cannot trade and has no buttons. "
        f"Demo results found: {len(demo)}.</div>",
        f'<div class="verdict {_verdict_class(head)}">Current answer: {escape(head)}</div>',
        f"<p>{escape(why)}</p>",
        f"<p>Sealed test: <b>{'USED (once)' if sealed_used else 'not used'}</b>. "
        f"Reports found: {len(col.reports)}. Generated {now:%Y-%m-%d %H:%M} UTC from "
        f"<code>{escape(col.root.name)}/</code>.</p>",
        _section("Final test (M5)", col.of("final"), _final, "No final test report."),
        _section("Candidate choice (M5)", col.of("selection"),
                 lambda r: _selection(r, col),
                 "No selection file."),
        _section("Walk-forward (M5)", col.of("walk_forward"), _walk_forward,
                 "No walk-forward file."),
        _section("Training runs (M4, M5)", col.of("training"), _training,
                 "No training report."),
        _section("Benchmarks (M3)", col.of("benchmarks"), _benchmarks,
                 "No benchmark report."),
        "<h2>Trial log</h2>", _trials(col),
    ]
    if col.broken:
        parts += ["<h2>Files that could not be read</h2>",
                  _table(["File", "Error"], [[f"<code>{escape(p.as_posix())}</code>",
                                              escape(e)] for p, e in col.broken])]
    if col.other_files:
        parts += ["<h2>Other files (names only, content not shown)</h2>", "<ul>"] + \
            [f"<li><code>{escape(p.as_posix())}</code></li>" for p in col.other_files] + \
            ["</ul>"]
    parts += ["</main></body></html>"]
    return "\n".join(parts) + "\n"
