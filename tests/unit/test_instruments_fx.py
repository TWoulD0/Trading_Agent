"""M5b: more than one instrument (gold and EURUSD). Market hours, specs, costs, the
time-offset check from the same server, and the per-symbol folders.

Bars are the committed real XM fixtures (raw broker time). No MT5, no network.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trader.cli import eval_cmd, m5_cmd
from ai_trader.cli.data_cmd import m1_report_dir
from ai_trader.data import instruments, pipeline, storage
from ai_trader.data import timezone as tz
from ai_trader.data.bars import apply_offsets, empty_offsets
from ai_trader.environments import crosscheck, market_hours
from ai_trader.environments.market_data import (
    GAP_CONTIGUOUS,
    GAP_OUTSIDE_HOURS,
    default_costs,
    prepare_market_data,
)
from ai_trader.environments.specs import (
    CALC_MODE_FOREX,
    AccountSpec,
    SpecError,
    load_symbol_spec,
    symbol_spec_from_mapping,
)
from ai_trader.risk.sizing import margin_required
from tests.sim_helpers import xm_bars_proven, xm_spec

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
EUR_FILE = FIXTURES / "xm_eurusd_h1_2024-02-25_2024-05-04_raw.csv"
EUR_SPECS = FIXTURES / "xm_eurusd_specs.json"
NY = market_hours.NEW_YORK


def _eur_raw() -> pd.DataFrame:
    raw = pd.read_csv(EUR_FILE, parse_dates=["time_raw"])
    n = len(raw)
    return pd.DataFrame({
        "time_raw": raw["time_raw"].astype("datetime64[ns]"),
        "utc_offset_h": empty_offsets(n),
        "time_utc": pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]"),
        **{c: raw[c].astype(float) for c in ("open", "high", "low", "close")},
        "spread_points": raw["spread_points"].astype("Int64"),
        "tick_volume": raw["tick_volume"].astype("Int64"),
    })


def _gold_rule() -> tz.OffsetProof:
    return tz.OffsetProof("proven", "eu_dst", 2, reason="gold proof (D-021)")


def _eur_proven() -> pd.DataFrame:
    raw = _eur_raw()
    return apply_offsets(raw, tz.offsets_for(raw, _gold_rule()))


def _ny(y: int, mo: int, d: int, h: int) -> datetime:
    return datetime(y, mo, d, h, tzinfo=NY).astimezone(UTC)


# --- instruments and market hours -------------------------------------------------


def test_sessions_from_mt5_paths() -> None:
    assert instruments.session_from_path("Forex\\Standard\\Majors\\EURUSD") is instruments.FX
    assert instruments.session_from_path("Derivatives\\Spot Metals\\GOLD") is \
        instruments.METALS
    with pytest.raises(instruments.InstrumentError):
        instruments.session_from_path("Stocks\\US\\AAPL")


def test_unknown_symbol_is_refused() -> None:
    assert instruments.instrument("EURUSD").session is instruments.FX
    assert instruments.instrument("GOLD").spread_uplift == 1.12
    with pytest.raises(instruments.InstrumentError, match="not measured"):
        instruments.instrument("GBPUSD")


def test_fx_hours_open_sunday_17_no_daily_break() -> None:
    fx, gold = instruments.FX, instruments.METALS
    sunday_17 = _ny(2024, 3, 3, 17)  # Sunday
    assert market_hours.is_market_open(sunday_17, fx)
    assert not market_hours.is_market_open(sunday_17, gold)
    assert not market_hours.is_market_open(_ny(2024, 3, 3, 16), fx)
    wed_17 = _ny(2024, 3, 6, 17)
    assert market_hours.is_market_open(wed_17, fx)
    assert not market_hours.is_market_open(wed_17, gold)  # gold daily break
    fri_16, fri_17 = _ny(2024, 3, 8, 16), _ny(2024, 3, 8, 17)
    for s in (fx, gold):
        assert market_hours.is_market_open(fri_16, s)
        assert not market_hours.is_market_open(fri_17, s)
        assert not market_hours.is_market_open(_ny(2024, 3, 9, 12), s)  # Saturday


def test_gold_default_hours_unchanged() -> None:
    wed_17 = _ny(2024, 3, 6, 17)
    assert market_hours.is_market_open(wed_17) is False
    assert market_hours.is_market_open(_ny(2024, 3, 6, 18)) is True
    assert market_hours.BREAK_HOUR_NY == 17 and market_hours.OPEN_HOUR_NY == 18


# --- specs, margin and costs -------------------------------------------------------


def test_eurusd_specs_load_as_forex() -> None:
    spec = load_symbol_spec(EUR_SPECS)
    assert spec.name == "EURUSD" and spec.calc_mode == CALC_MODE_FOREX
    assert spec.session is instruments.FX
    assert spec.currency_margin == "EUR" and spec.currency_base == "EUR"
    assert spec.money_per_point_per_lot == pytest.approx(1.0)
    assert xm_spec().session is instruments.METALS


def test_forex_margin_matches_mt5_numbers() -> None:
    # MT5 order_calc_margin on the XM demo (2026-12-14): 1 lot at 1.05 -> 1050 USD,
    # 1 lot at 1.20 -> 1200 USD (leverage 100). See D-102.
    spec = load_symbol_spec(EUR_SPECS)
    acct = AccountSpec()
    assert margin_required(1.0, 1.05, spec, acct) == pytest.approx(1050.0)
    assert margin_required(1.0, 1.20, spec, acct) == pytest.approx(1200.0)


def _raw_eur_specs() -> dict:
    return dict(json.loads(EUR_SPECS.read_text(encoding="utf-8"))["specs"])


def test_forex_with_other_profit_currency_is_refused() -> None:
    raw = _raw_eur_specs() | {"currency_profit": "JPY"}
    with pytest.raises(SpecError, match="profit currency"):
        symbol_spec_from_mapping(raw)


def test_forex_margin_in_a_third_currency_is_refused() -> None:
    raw = _raw_eur_specs() | {"currency_margin": "GBP"}
    with pytest.raises(SpecError, match="XXXUSD pairs"):
        symbol_spec_from_mapping(raw)


def test_forex_mode_for_a_usd_based_symbol_is_refused() -> None:
    raw = _raw_eur_specs() | {"currency_base": "USD", "currency_margin": "USD"}
    with pytest.raises(SpecError, match="XXXUSD pairs"):
        symbol_spec_from_mapping(raw)


def test_cfd_with_non_usd_margin_is_refused() -> None:
    raw = _raw_eur_specs() | {"trade_calc_mode": 4}
    with pytest.raises(SpecError, match="CFD"):
        symbol_spec_from_mapping(raw)


def test_unknown_symbol_path_is_refused() -> None:
    raw = _raw_eur_specs() | {"path": "Stocks\\US\\X"}
    with pytest.raises(SpecError, match="market session"):
        symbol_spec_from_mapping(raw)


def test_default_costs_use_each_symbols_uplift() -> None:
    assert default_costs(xm_spec()).spread_uplift == 1.12
    assert default_costs(load_symbol_spec(EUR_SPECS)).spread_uplift == 1.28
    with pytest.raises(instruments.InstrumentError):
        default_costs(replace(xm_spec(), name="GOLD#"))


def test_crosscheck_cases_follow_the_price_level() -> None:
    assert crosscheck.sample_cases_for(xm_spec()) is crosscheck.SAMPLE_CASES
    fx = crosscheck.sample_cases_for(load_symbol_spec(EUR_SPECS))
    assert fx is crosscheck.FX_SAMPLE_CASES
    assert all(0.5 < c.price_open < 2.0 for c in fx)


# --- market data on real EURUSD bars -----------------------------------------------


def test_eurusd_bars_are_contiguous_through_17_new_york() -> None:
    bars = _eur_proven()
    spec = load_symbol_spec(EUR_SPECS)
    md = prepare_market_data(bars, spec, default_costs(spec))
    ny = md.open_utc.tz_convert(NY)
    at_17 = np.flatnonzero(ny.hour == 17)
    assert len(at_17) > 40  # one per trading day
    assert md.tradeable[at_17].all()
    weekday_17 = at_17[(ny.day_of_week[at_17] <= 3) & (at_17 > 0)]  # Monday-Thursday
    assert len(weekday_17) > 30
    assert (md.gap_after[weekday_17 - 1] == GAP_CONTIGUOUS).all()
    assert (md.gap_after == GAP_OUTSIDE_HOURS).sum() == 0
    # Uplift 1.28 on the bar spread (the minimum of the hour).
    first = float(bars["spread_points"].iloc[0])
    assert md.spread_points[0] == pytest.approx(first * 1.28)


def test_eurusd_bars_with_gold_hours_would_hold_at_17() -> None:
    """Why the session matters: gold hours mark the 17:00 New York bar as closed."""
    bars = _eur_proven()
    spec = replace(load_symbol_spec(EUR_SPECS), session=instruments.METALS)
    md = prepare_market_data(bars, spec, default_costs(spec))
    assert (md.gap_after == GAP_OUTSIDE_HOURS).sum() > 40


def test_gold_market_data_unchanged() -> None:
    md = prepare_market_data(xm_bars_proven(), xm_spec(), default_costs(xm_spec()))
    ny_hour = md.open_utc.tz_convert(NY).hour
    assert not (ny_hour == 17).any()


# --- time offset: the gold server rule checked on EURUSD ---------------------------


def test_fx_week_open_anchors_agree_with_the_gold_rule() -> None:
    raw = _eur_raw()
    weeks = tz.session_anchor_offsets(raw, 1, instruments.FX)
    assert sum(w.clear for w in weeks) >= 9
    check = tz.check_known_rule(raw, _gold_rule(), weeks)
    assert check.status == "proven", check.reason
    assert (check.rule_kind, check.rule_base_h) == ("eu_dst", 2)


def test_fx_anchors_with_gold_hours_find_nothing_useful() -> None:
    weeks = tz.session_anchor_offsets(_eur_raw())  # gold session, 3 events per week
    assert not any(w.clear for w in weeks)


def test_a_shifted_clock_is_caught() -> None:
    raw = _eur_raw()
    raw["time_raw"] = raw["time_raw"] + pd.Timedelta(hours=1)
    weeks = tz.session_anchor_offsets(raw, 1, instruments.FX)
    check = tz.check_known_rule(raw, _gold_rule(), weeks)
    assert check.status == "unclear"
    assert "disagree" in check.reason


def test_dst_mismatch_weeks_are_the_us_eu_gap() -> None:
    weeks = tz.dst_mismatch_weeks(_eur_raw(), 2)
    # 2024: US DST from 10 March, EU DST from 31 March.
    assert weeks == {"2024-03-10/2024-03-16", "2024-03-17/2024-03-23",
                     "2024-03-24/2024-03-30"}


def test_unproven_reference_rule_is_refused() -> None:
    with pytest.raises(tz.TimeOffsetError):
        tz.check_known_rule(_eur_raw(), tz.OffsetProof("unclear"), [])


def _seed_server(tmp_path: Path) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    gold = xm_bars_proven()
    meta = storage.SnapshotMeta("mt5_xm", "GOLD", "H1", "proven_offset",
                                extra={"proof": _gold_rule().to_dict()})
    storage.write_snapshot(gold, meta, tmp_path, now=now)
    storage.write_snapshot(_eur_raw(), storage.SnapshotMeta("mt5_xm", "EURUSD", "H1",
                                                            "unproven"), tmp_path, now=now)


def test_prove_with_server_rule_writes_proven_eurusd(tmp_path: Path) -> None:
    _seed_server(tmp_path)
    result = pipeline.prove_with_server_rule("EURUSD", "GOLD", tmp_path, None,
                                             session=instruments.FX)
    assert result["verdict"] == "PROVEN", result
    assert result["method"] == "same_server_rule"
    bars, manifest = storage.read_snapshot(
        storage.latest_snapshot(tmp_path, "mt5_xm", "EURUSD", "H1", "proven_offset"))
    assert manifest["extra"]["proof_method"] == "same_server_rule"
    assert (bars["time_utc"] == _eur_proven()["time_utc"]).all()


def test_prove_with_server_rule_stops_on_tick_disagreement(tmp_path: Path) -> None:
    _seed_server(tmp_path)
    result = pipeline.prove_with_server_rule("EURUSD", "GOLD", tmp_path, 7,
                                             session=instruments.FX, write=False)
    assert result["verdict"].startswith("UNCLEAR")
    assert "snapshots" not in result


# --- per-symbol specs and folders --------------------------------------------------


def _args(**kw: object) -> argparse.Namespace:
    base = {"specs": None, "fixture": False, "fixtures": FIXTURES, "symbol": "GOLD"}
    return argparse.Namespace(**(base | kw))


def test_default_specs_follow_the_symbol() -> None:
    assert eval_cmd.specs_path(_args(symbol="EURUSD")).name == "xm_eurusd_specs.json"
    assert eval_cmd.specs_path(_args()).name == "xm_gold_specs.json"
    assert eval_cmd.specs_path(_args(symbol="EURUSD", fixture=True)).name == \
        "xm_gold_specs.json"
    assert eval_cmd.load_spec_for(_args(symbol="EURUSD")).name == "EURUSD"


def test_specs_of_another_symbol_are_refused() -> None:
    with pytest.raises(eval_cmd.EvalError, match="specs are for 'GOLD'"):
        eval_cmd.load_spec_for(_args(symbol="EURUSD",
                                     specs=FIXTURES / "xm_gold_specs.json"))


def test_m1_folders(tmp_path: Path) -> None:
    assert m1_report_dir(tmp_path, "GOLD") == tmp_path / "m1"  # legacy gold folder
    assert m1_report_dir(tmp_path, "EURUSD") == tmp_path / "m1" / "EURUSD"
    (tmp_path / "m1" / "GOLD").mkdir(parents=True)
    assert m1_report_dir(tmp_path, "GOLD") == tmp_path / "m1" / "GOLD"


def test_each_symbol_has_its_own_m5_lock_folder() -> None:
    assert m5_cmd.m5_stage(False, "GOLD") == "m5"
    assert m5_cmd.m5_stage(False, "EURUSD") == "m5-eurusd"
    assert m5_cmd.m5_stage(True, "EURUSD") == "m5-fixture"
