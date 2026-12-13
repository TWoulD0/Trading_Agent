# Phase status

**Current milestone: M2 — Simulator** (master plan §14). Read §8.

M0: done and merged (PR #1, 2026-12-12).
M1: done and merged (PR #2, 2026-12-13). Still open from M1: the live tick offset check when the market is open (`python -m ai_trader data mt5-tick --symbol GOLD`, expected offset 2).

M2 status: **cloud part done (draft PR). The MT5 cross-check (§8.6) needs a local thread.** No training before the M2 gate passes.

## M2 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| Flat stays flat | Done | `tests/unit/test_simulator.py::test_flat_stays_flat` (real XM fixture) |
| Hand-calculated long and short round trips (bid/ask) | Done | `test_long_round_trip_by_hand`, `test_short_round_trip_by_hand`, `test_fill_is_at_next_open_not_decision_close` |
| Costs never make an identical trade better | Done | `test_costs_never_make_an_identical_trade_better` (3 seeds, 4 cost levels) |
| Stop fills, gaps through the stop | Done | `test_long_stop_*`, `test_short_stop_*`, `test_weekend_gap_keeps_position_and_takes_the_gap` |
| Lot rounding, min/max volume | Done | `tests/unit/test_sim_specs_sizing.py` |
| Margin, market-closed, stale data → hold | Done | `test_margin_rejection*`, `test_market_closed_rejection_over_the_weekend`, `test_daily_break_rejection`, `test_stale_data_holds` |
| Swap, triple-swap day | Done | `test_swap_one_night_long_and_short`, `test_triple_swap_on_wednesday_rollover`, `test_one_week_of_swap_is_seven_days` |
| Equity reconciliation, long random runs | Done | `test_equity_reconciles_over_long_random_runs` (5 seeds, 90 days), `tests/regression/test_sim_xm_fixture.py` |
| Same data + config + seed → same result (CPU) | Done | `test_same_data_config_seed_same_result` |
| Future-data test | Done | `test_future_data_never_changes_the_past` (3 cut points) |
| `ruff` and offline `pytest` pass | Done (cloud, Linux, Python 3.12) | `ruff check .` → `All checks passed!`; `pytest -m "not live"` → see the PR |
| MT5 cross-check within tolerance | **Open: local thread** | Run `python -m ai_trader sim mt5-crosscheck --symbol GOLD` and `pytest -m live tests/integration` on the PC (read-only; calculators only) |

## Still open in M2

1. Local thread: MT5 cross-check (`order_calc_profit`, `order_calc_margin`), and read the real account leverage. If margin differs by one factor, the report shows it (`mt5_over_sim_margin`): that is XM's margin rate for GOLD, to be set in `AccountSpec.margin_rate`.
2. Owner review and merge.

## Not started

M3–M8. The next milestone starts only after the owner accepts M2.
