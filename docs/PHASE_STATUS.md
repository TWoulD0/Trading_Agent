# Phase status

**Current milestone: M2 — Simulator** (master plan §14). Read §8.

M0: done and merged (PR #1, 2026-12-12).
M1: done and merged (PR #2, 2026-12-13). Still open from M1: the live tick offset check when the market is open (`python -m ai_trader data mt5-tick --symbol GOLD`, expected offset 2).

M2 status: **all gate items done (draft PR #3). Waiting for owner review.** Cloud part and local MT5 cross-check (2026-12-13) both pass. No training before the owner accepts M2.

The M1 live tick check was tried again on 2026-12-13 01:28 UTC (Sunday): market closed, last tick Friday 23:57 server time, result `unclear` (stale tick). Still open: run it when the market is open.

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
| `ruff` and offline `pytest` pass | Done (cloud, Linux, Python 3.12; local, Windows) | Local 2026-12-13: `ruff check .` → `All checks passed!`; `pytest -m "not live"` → `230 passed, 2 deselected`; `pytest tests/safety` → `34 passed` |
| MT5 cross-check within tolerance | Done (local, XM demo, read-only, 2026-12-13) | `python -m ai_trader sim mt5-crosscheck --symbol GOLD` → `passed: true`, 8/8 cases; profit max diff 0.005 USD (MT5 rounds to cents, tolerance 0.01); margin MT5/sim ratio 0.99999–1.0001 (tolerance 0.5%). `pytest -m live tests/integration -v` → `2 passed`. Real leverage 100, margin rate 1.0 (D-038) |

## Still open in M2

1. Owner review and merge.

## Not started

M3–M8. The next milestone starts only after the owner accepts M2.
