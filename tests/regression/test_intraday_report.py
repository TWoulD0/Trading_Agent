"""M5h small charts on synthetic bars (D-154..D-157): no sealed bars, no future data, the
H4 context waits for the H4 bar to finish, every run is a logged trial, own budget."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ai_trader.benchmarks import patterns as pat
from ai_trader.data import intraday
from ai_trader.evaluation import intraday_report as ir
from ai_trader.evaluation import pattern_finder as pf
from ai_trader.evaluation.report import ReportError
from ai_trader.evaluation.splits import make_splits, walk_forward_folds
from ai_trader.evaluation.trials import TrialLog
from tests.data_helpers import broker_offset_h, market_hours_utc
from tests.feature_helpers import perturb_after
from tests.sim_helpers import xm_spec

FINDER = pf.FinderConfig(min_train_events=20, top_k=2)
REF = 1800.0


def small_bars(minutes: int, start: str = "2022-01-02", end: str = "2022-07-01",
               seed: int = 5) -> pd.DataFrame:
    hours = market_hours_utc(start, end)
    k = 60 // minutes
    utc = pd.DatetimeIndex(np.repeat(hours, k)) + pd.to_timedelta(
        np.tile(np.arange(k) * minutes, len(hours)), unit="m")
    n = len(utc)
    rng = np.random.default_rng(seed)
    vol = 0.002 / np.sqrt(k)
    close = REF * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wig = np.abs(rng.normal(0, vol * 0.6, (2, n))) * close
    off = broker_offset_h(utc)
    return pd.DataFrame({
        "time_raw": pd.Series(utc.tz_localize(None) + pd.to_timedelta(off, unit="h"),
                              dtype="datetime64[ns]"),
        "utc_offset_h": pd.Series(off, dtype="Int16"),
        "time_utc": pd.Series(utc, dtype="datetime64[ns, UTC]"),
        "open": open_.round(2), "high": (np.maximum(open_, close) + wig[0]).round(2),
        "low": (np.minimum(open_, close) - wig[1]).round(2), "close": close.round(2),
        "spread_points": pd.array(rng.integers(20, 40, n), dtype="Int64"),
        "tick_volume": pd.array(np.full(n, 100), dtype="Int64"),
    })


def to_h1(bars: pd.DataFrame) -> pd.DataFrame:
    g = bars.groupby(pd.DatetimeIndex(bars["time_utc"]).floor("h"))
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(),
                        "low": g["low"].min(), "close": g["close"].last()})
    out.index.name = "time_utc"
    return out.reset_index()


@pytest.fixture(scope="module")
def full() -> pd.DataFrame:
    return small_bars(30)


@pytest.fixture(scope="module")
def bench(full: pd.DataFrame) -> dict:
    t = full["time_utc"]
    sp = make_splits(t, embargo_days=3, first_row=200)
    folds = walk_forward_folds(t, sp.validation.end, train_days=40, val_days=15,
                               step_days=15, embargo_days=3, first_row=200)
    v = {"validation": {"sharpe": 0.1}, "walk_forward": {"sharpe_all_folds": 0.0}}
    d = sp.to_dict()
    return {"data_id": "h1", "sealed_test_used": False, "splits": d,
            "folds": [{"fold": f.number, "train": f.train.__dict__,
                       "validation": f.validation.__dict__} for f in folds],
            "best_active_benchmark_validation": "trend",
            "benchmarks": {"trend": {"selected": "t", "variants": {"t": v}},
                           "buy_hold": {"selected": "b", "variants": {"b": v}}}}


@pytest.fixture(scope="module")
def open_bars(full: pd.DataFrame, bench: dict) -> pd.DataFrame:
    return intraday.cut_to_day(full, bench["splits"]["validation"]["last_day"])


@pytest.fixture(scope="module")
def prep(open_bars: pd.DataFrame, bench: dict) -> ir.ChartPrep:
    return ir.prepare_chart(open_bars, "M30", xm_spec(), bench, swap_ref_price=REF)


def test_chunks_join_without_repeats_and_in_order() -> None:
    all_t = pd.date_range("2022-01-03", periods=500, freq="h")

    def read(a: datetime, b: datetime) -> pd.DataFrame:
        return pd.DataFrame({"time_raw": all_t[(all_t >= a) & (all_t <= b)]})  # both ends

    got = intraday.read_in_chunks(read, all_t[0].to_pydatetime(), all_t[-1].to_pydatetime(),
                                  chunk_days=4)
    assert list(got["time_raw"]) == list(all_t)
    with pytest.raises(intraday.IntradayError):
        intraday.read_in_chunks(read, datetime(2022, 1, 2), datetime(2022, 1, 2))


def test_h1_agreement_finds_a_wrong_clock(full: pd.DataFrame) -> None:
    h1 = to_h1(full)
    good = intraday.h1_agreement(full, h1)
    assert good["equal_share"] == 1.0 == good["coverage"]
    intraday.check_agreement(good)
    late = full.assign(time_utc=full["time_utc"] + timedelta(hours=1))
    with pytest.raises(intraday.IntradayError):
        intraday.check_agreement(intraday.h1_agreement(late, h1))


def test_sealed_bars_are_refused(full: pd.DataFrame, open_bars: pd.DataFrame,
                                 bench: dict) -> None:
    with pytest.raises(ReportError, match="sealed"):
        ir.spans_from_bench(full["time_utc"], bench)
    splits, folds = ir.spans_from_bench(open_bars["time_utc"], bench)
    assert splits.validation.end == len(open_bars) == splits.test.start == splits.test.end
    assert splits.train.start == bench["splits"]["train"]["start"]
    assert len(folds) == len(bench["folds"])
    assert max(f.validation.end for f in folds) <= len(open_bars)


def test_nothing_uses_future_bars(open_bars: pd.DataFrame, bench: dict,
                                  prep: ir.ChartPrep) -> None:
    d0 = pat.all_conditions(pat.pattern_data(prep.bars, prep.md.bar_length))
    s0 = ir.mg.entry_signals(prep.events, prep.h4_trend)
    for t in (1501, 2310, 3007):
        changed = perturb_after(open_bars, t)
        cp = ir.prepare_chart(changed, "M30", xm_spec(), bench, swap_ref_price=REF)
        np.testing.assert_array_equal(cp.h4_trend[: t + 1], prep.h4_trend[: t + 1])
        np.testing.assert_array_equal(cp.inputs.valid[: t + 1], prep.inputs.valid[: t + 1])
        for k, v in ir.mg.entry_signals(cp.events, cp.h4_trend).items():
            np.testing.assert_array_equal(v[: t + 1], s0[k][: t + 1], err_msg=k)
        d1 = pat.all_conditions(pat.pattern_data(cp.bars, cp.md.bar_length))
        for k, v in d1.items():
            np.testing.assert_array_equal(v[: t + 1], d0[k][: t + 1], err_msg=k)


def test_pattern_clock_uses_the_small_bar_length(prep: ir.ChartPrep) -> None:
    d = pat.pattern_data(prep.bars, prep.md.bar_length)
    close = pd.DatetimeIndex(prep.bars["time_utc"]) + pd.Timedelta(minutes=30)
    np.testing.assert_array_equal(d.close_hour_utc, close.hour)


def test_pct_swap_equals_points_at_the_reference_price(prep: ir.ChartPrep) -> None:
    flat = ir.ChartPrep(**prep.__dict__)
    flat.md = ir.MarketData(**{**prep.md.__dict__, "close": np.full(len(prep.md), REF)})
    plain = pf.cost_model(flat.md, flat.spec, flat.costs).rollovers
    np.testing.assert_allclose(np.diff(ir.pct_swap_cost_model(flat).rollovers), np.diff(plain))
    flat.md.close[:] = REF / 2
    np.testing.assert_allclose(np.diff(ir.pct_swap_cost_model(flat).rollovers),
                               np.diff(plain) / 2)


def test_stress_market_matches_a_full_rebuild(prep: ir.ChartPrep) -> None:
    md, costs = ir.stress_market(prep)
    full_md = ir.prepare_market_data(prep.bars, prep.spec, costs, "M30")
    np.testing.assert_allclose(md.spread_points, full_md.spread_points)
    np.testing.assert_array_equal(md.gap_after, full_md.gap_after)


def test_report_logs_every_run_and_keeps_the_budget(prep: ir.ChartPrep, bench: dict,
                                                    tmp_path) -> None:
    ch = ir.run_chart(prep, 0.0, finder=FINDER)
    assert len(ch["entries"]) == 24 + len(ch["pattern_scan"]["selected"])
    for e in ch["entries"]:
        made_money = e["validation"]["net_profit"] > 0
        assert (e["g6_net_profit"] is not None) == made_money
        if e["kind"] == ir.MANAGED_KIND:
            assert (e["walk_forward"] is not None) == made_money

    def copy() -> dict:
        return {**ch, "entries": [dict(e) for e in ch["entries"]]}

    log = TrialLog(tmp_path / "trials.jsonl")
    rep = ir.build_intraday_report(iter([copy()]), tmp_path / "out", trial_log=log, bench=bench)
    n = len(ch["entries"])
    assert rep["trials_after"] == n == rep["m5h_trials"] == log.count()
    assert rep["sealed_test_used"] is False and rep["sealed_data_loaded"] is False
    assert (tmp_path / "out" / ir.REPORT_MD).read_text(encoding="utf-8").count("M30:") == n
    again = ir.build_intraday_report([copy()], tmp_path / "o2", trial_log=log, bench=bench)
    assert again["trials_after"] == n
    small = TrialLog(tmp_path / "t2.jsonl")
    with pytest.raises(ReportError, match="budget"):
        ir.build_intraday_report([copy()], tmp_path / "o3", trial_log=small, bench=bench,
                                 budget=n - 1)
    assert small.count() == 0


def test_the_budget_is_the_pre_registered_one() -> None:
    assert ir.BUDGET == 116
    assert ir.PATTERN_TOP_K == 5
    assert ir.INTRADAY_TIMEFRAMES == ("M30", "M15", "M5", "M1")
