"""``python -m ai_trader sim ...`` commands for milestone M2.

- ``mt5-crosscheck``: read-only, local PC. Compares simulator profit and margin with
  MT5's ``order_calc_profit`` / ``order_calc_margin`` (calculators only). The owner
  approves the MT5 connection first.
- ``fixture-run``: offline. Runs a seeded random policy over the committed XM fixture and
  prints the account summary and the reconciliation result.

Reports go to ``reports/m2/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.config import AppConfig
from ai_trader.data import pipeline
from ai_trader.environments import crosscheck
from ai_trader.environments.specs import AccountSpec, symbol_spec_from_mapping

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAIL = 1


def add_sim_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    sim = sub.add_parser("sim", help="M2 simulator tools")
    ssub = sim.add_subparsers(dest="sim_command", required=True)
    cc = ssub.add_parser("mt5-crosscheck",
                         help="read-only: compare simulator profit/margin with MT5 calculators")
    cc.add_argument("--symbol", required=True, help="XM symbol, e.g. GOLD")
    fr = ssub.add_parser("fixture-run", help="offline: seeded random run on the XM fixture")
    fr.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    fr.add_argument("--seed", type=int, default=0)


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def run_mt5_crosscheck(config: AppConfig, symbol: str) -> int:
    from ai_trader.connectors import mt5_readonly as mr  # noqa: PLC0415 - local PC only

    with mr.connect() as mt5:
        acct = mr.account_summary(mt5)  # raises unless demo
        spec = symbol_spec_from_mapping(mr.symbol_specs(mt5, symbol))
        account = AccountSpec(leverage=float(acct.leverage))
        result = crosscheck.compare(
            crosscheck.sample_cases_for(spec), spec, account,
            lambda side, lots, p0, p1: mr.calc_profit(mt5, symbol, side, lots,
                                                         price_open=p0, price_close=p1),
            lambda side, lots, price: mr.calc_margin(mt5, symbol, side, lots, price),
        )
    report = {"symbol": symbol, "account_leverage": acct.leverage,
              "margin_mode": acct.margin_mode} | result
    name = "mt5_crosscheck.json" if symbol == "GOLD" else f"mt5_crosscheck_{symbol}.json"
    pipeline.write_json(config.paths.reports_dir / "m2" / name, report)
    _print(report)
    return EXIT_OK if result["passed"] else EXIT_FAIL


def load_fixture_bars(fixtures: Path) -> pd.DataFrame:
    """The committed XM H1 fixture with UTC times from the M1 offset proof."""
    from ai_trader.data import timezone as tz  # noqa: PLC0415
    from ai_trader.data.bars import apply_offsets, empty_offsets  # noqa: PLC0415

    raw = pd.read_csv(fixtures / "xm_gold_h1_2024-02-25_2024-05-04_raw.csv",
                      parse_dates=["time_raw"])
    n = len(raw)
    bars = pd.DataFrame({
        "time_raw": raw["time_raw"].astype("datetime64[ns]"),
        "utc_offset_h": empty_offsets(n),
        "time_utc": pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]"),
        **{c: raw[c].astype(float) for c in ("open", "high", "low", "close")},
        "spread_points": raw["spread_points"].astype("Int64"),
        "tick_volume": raw["tick_volume"].astype("Int64"),
    })
    weeks = tz.session_anchor_offsets(bars)
    proof = tz.fit_rule_to_weeks(bars, [(w.week, w.best_lag) for w in weeks if w.clear],
                                 len(weeks))
    if proof.status != "proven":
        msg = f"fixture offset not proven: {proof.reason}"
        logger.error(msg)
        raise ValueError(msg)
    return apply_offsets(bars, tz.offsets_for(bars, proof))


def run_fixture(fixtures: Path, seed: int) -> int:
    """Offline demo run: proves the simulator runs end to end on real XM bars."""
    from ai_trader.environments.market_data import (  # noqa: PLC0415
        default_costs,
        prepare_market_data,
    )
    from ai_trader.environments.simulator import Simulator, run_targets  # noqa: PLC0415
    from ai_trader.environments.specs import load_symbol_spec  # noqa: PLC0415

    bars = load_fixture_bars(fixtures)
    n = len(bars)
    spec = load_symbol_spec(fixtures / "xm_gold_specs.json")
    sim = Simulator(prepare_market_data(bars, spec, default_costs(spec)), spec)
    rng = np.random.default_rng(seed)
    run_targets(sim, rng.choice([-1, 0, 1], size=n, p=[0.05, 0.9, 0.05]))
    report = {"seed": seed, "summary": sim.summary(), "reconcile": sim.reconcile(),
              "rejections": {}}
    for rej in sim.rejections:
        report["rejections"][rej.reason] = report["rejections"].get(rej.reason, 0) + 1
    report["first_trade"] = asdict(sim.trades[0]) if sim.trades else None
    _print(report)
    return EXIT_OK


def run_sim(config: AppConfig, args: argparse.Namespace) -> int:
    if args.sim_command == "mt5-crosscheck":
        return run_mt5_crosscheck(config, args.symbol)
    if args.sim_command == "fixture-run":
        return run_fixture(args.fixtures, args.seed)
    logger.error("unknown sim command: %s", args.sim_command)
    return EXIT_FAIL
