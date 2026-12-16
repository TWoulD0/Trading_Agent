# Phase status

**M5h gold on small charts (1, 5, 15, 30 minutes): done. Result: NO EDGE FOUND (D-158).** 642 trials in total. Next step needs an owner decision (D-159).

## M5h: gold on small charts (2026-12-16)

Owner request 2026-12-16. Plan committed before any result (D-154..D-157). The sealed data was not downloaded and not used.

| Item | Status | Evidence |
|---|---|---|
| M30, M15, M5, M1 bars from 2015-06-28 to 2024-08-26 | Done: 4.2 million bars, 100% match with H1 | `python -m ai_trader intraday extract --symbol GOLD`; `reports/m5h/GOLD/extract.json` (local only) |
| Sealed bars refused, no future data, own budget of 116 | Done | `tests/regression/test_intraday_report.py` |
| 24 managed setups per chart on VALIDATION | Done: **0 of 96 made money** | `python -m ai_trader intraday run --symbol GOLD`; `reports/m5h/GOLD/` (local only) |
| 558 patterns per chart on TRAIN | Done: **0 of 2,232 passed** | same report |
| One final test on the newest year | Not run: nothing passed (D-157) | — |

**M5g overnight fee fixed, slow rules tested again: done. Result: NO EDGE FOUND (D-152).** 546 trials in total. Next step needs an owner decision (D-153).

## M5g: slow rules with the corrected overnight fee (2026-12-16)

Owner OK 2026-12-16 ("go ahead"). Plan committed before any result (D-151). Sealed tests never opened.

| Item | Status | Evidence |
|---|---|---|
| Swap as a constant share of the price (optional, old results stay reproducible) | Done | `swap_ref_price` in `environments/simulator.py`; `tests/unit/test_simulator.py::test_swap_as_a_share_of_the_price` |
| Own budget of 48 trials, checked before anything runs | Done | `tests/regression/test_slow_report.py::test_swap_pct_budget_is_checked_before_anything_runs` |
| Stricter screen (Sharpe floor by trial count, DSR ≥ 0.95) | Done | `test_tighten_uses_the_trial_count_and_can_only_fail` |
| Runs on GOLD, SILVER, US500Cash, US100Cash | Done: **0 of 16 family winners pass** | `python -m ai_trader eval slow --swap-pct --symbol <SYMBOL>`; `reports/slow-pct/` (local only); D-152 |

**M5f other markets: done. Result: NO EDGE FOUND on EUR/USD, silver, US500, US100 and oil (D-144, D-148).** 498 trials in total; M5e budget 96 of 100. A cost-model problem was found (overnight fee too high in old years, D-149); fixing it and re-running the slow rules needs an owner decision (D-150).

## M5f: the same tests on other markets (2026-12-16)

Pre-registered in D-141..D-143 before any M5f result. Same fixed tools, no new rules, no PPO. **The sealed tests are never opened.**

| Market | Data | Patterns (TRAIN scan) | Managed rules | Slow rules (H4 / D1) | Result |
|---|---|---|---|---|---|
| EUR/USD | On disk (`20261214T004126Z`) | 0 of 558 | 0 of 24 | 0 of 4 families | **NO EDGE FOUND** (D-144) |
| SILVER | `20261216T015402Z` | 0 of 558 | not run (D-147) | 0 of 4 families | **NO EDGE FOUND** (D-148) |
| US500Cash | `20261216T015406Z` | 0 of 558 | not run (D-147) | 0 of 4 families | **NO EDGE FOUND** (D-148) |
| US100Cash | `20261216T015411Z` | 0 of 558 | 0 of 24 | 0 of 4 families | **NO EDGE FOUND** (D-148) |
| OILCash | `20261216T015415Z` | 0 of 558 | 0 of 24 | 0 of 4 families | **NO EDGE FOUND** (D-148) |

New code: money-per-lot swap, `cash_cfd` hours, measured costs per symbol, index cross-check cases (D-145, D-146); tests in `tests/unit/test_instruments_m5f.py`. MT5 cross-check 8/8 on all four.

Commands: `python -m ai_trader patterns run|eval managed|eval slow --symbol <SYMBOL>`. Reports (local only): `reports/patterns/<SYMBOL>/`, `reports/m5e/<SYMBOL>/`, `reports/slow/<SYMBOL>/`, `reports/m3/<snapshot>/`.


**M5e trade management + market structure: done. Result: NO EDGE FOUND (D-139).** 24 setups tested on real gold data, none passed; 24 of the 100 M5e trials used (D-132), 322 trials in total. Next step needs an owner decision (D-140). Earlier: M5d and M5c both NO EDGE FOUND (D-129, D-130); 298 of the first 300 trials used. Lessons from all experiments: `docs/LESSONS.md`.

## M5e: trade management + market structure (2026-12-15)

Owner idea (2026-12-15): stop loss and take profit, the owner's stop ladder (1R → break-even, 2R → 1R, …), trend / reversal / support / resistance / breakout / failed breakout, and a vote team of different rules. Pre-registered in code and in D-132..D-138 before any real-data result. **The sealed test is never opened.**

| Item | Status | Evidence |
|---|---|---|
| Lessons from all earlier experiments | Done | `docs/LESSONS.md` |
| New budget: 100 M5e trials; DSR counts all trials; G2 floor 0.8 above 300 | Owner OK (2026-12-15 23:05 UTC) | D-132; `tests/regression/test_managed_report.py::test_m5e_budget_is_checked_before_anything_runs`, `test_old_trials_do_not_use_the_m5e_budget` |
| Simulator: stop loss = 1R, risk sizing at 1R, take profit, ladder, swing stop, time exit, no re-entry after a managed exit | Done (cloud) | D-133; `tests/unit/test_trade_management.py` (hand-calculated cases) |
| Worst case inside an H1 bar (stop before target; a stop move works from the next bar; gaps) | Done (cloud) | D-134; `test_stop_and_take_profit_in_one_bar_counts_as_the_stop`, `test_the_bar_that_earns_a_move_can_still_hit_the_old_stop`, gap tests |
| No future bars in managed runs; cash reconciles | Done (cloud) | `test_random_runs_reconcile_and_never_read_future_bars` (4 management styles) |
| Old behavior unchanged without management | Done (cloud) | all earlier simulator, environment and report tests pass unchanged |
| Market-structure inputs (15, group `structure`, not in V1) | Done (cloud) | D-135; `tests/unit/test_structure.py`, `tests/unit/test_features_future.py` (all library inputs) |
| Fixed plan: 6 entries (incl. vote team) × 4 managements = 24 trials, hash `a24c9d9773919e4b` | Done (cloud) | D-136; `test_plan_is_the_pre_registered_one`, `test_vote_team_enters_when_two_rules_agree`, `test_entry_signals_use_only_past_bars` |
| Report: VALIDATION + screen + walk-forward, never the sealed test, re-run adds no trial | Done (cloud, synthetic bars) | D-137; `test_report_logs_every_setup_never_opens_the_test_and_writes_replays` |
| CLI `eval managed` (`--plan`, `--fixture`) | Done (cloud) | `test_cli_plan_and_fixture_smoke` |
| Dashboard: stop loss path, take profit, support / resistance, R per trade | Done (cloud; looked at in a browser on the fixture replay, no console errors) | D-138 |
| Real run on gold | Done (PC, 2026-12-15 UTC): **0 of 24 passed, NO EDGE FOUND**, trials 298 → 322 | D-139; `reports/m5e/GOLD/20261213T001947Z/` (local only) |
| Dashboard on the real run | Done (PC): all 24 setups listed; stop loss, take profit, support / resistance visible; no console errors | D-138, D-139 |

### Results (VALIDATION 2022-05-24..2024-08-26, after costs, 10,000 USD simulated start)

Best management style of each entry rule by VALIDATION Sharpe. Full table of 24: the local report.

| Entry | Best management | Net USD | Sharpe | Trades | G6 net USD | DSR | WF Sharpe | TRAIN net USD | Screen |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| trend_pullback | plain | +1,037 | 0.78 | 210 | +594 | 0.025 | 0.29 | −1,569 | fail |
| failed_breakout | ladder | +1,070 | 0.74 | 629 | −28 | 0.025 | −0.07 | −2,756 | fail |
| breakout | ladder | +510 | 0.36 | 750 | −625 | 0.006 | −0.56 | −3,726 | fail |
| vote_team | plain | +296 | 0.20 | 504 | −673 | 0.003 | −0.61 | −3,217 | fail |
| sr_bounce | plain | −263 | −0.10 | 589 | −1,530 | 0.001 | −0.40 | −4,169 | fail |
| reversal | swing_ladder | −733 | −0.80 | 348 | −1,017 | 0.000 | −0.71 | −2,490 | fail |

### How to run it (owner, PC, a few minutes, no PyTorch)

1. `git pull`, then `pytest -m "not live"`.
2. `python -m ai_trader eval managed --symbol GOLD` (adds 24 trials to the M5e budget of 100).
3. Read `reports\m5e\GOLD\<snapshot>\managed_report.md`.
4. Look at the trades: `python -m ai_trader dashboard --live --runs artifacts\m5e`, open `http://127.0.0.1:8765`, pick a setup in "Run".

**M5d chart pattern finder: done. Result: NO EDGE FOUND (D-128, D-129).** No pattern passed the TRAIN scan in either PC run; no trial was used (91 of 300). **M5c automatic edge search: done. Result: NO EDGE FOUND (D-130)**: 40 setups, none passed the screen; trial budget used up (298 of 300). It runs in parallel with the M5c automatic edge search (owner OK, 2026-12-14). Both share the trial budget.

## M5d: chart pattern finder (2026-12-14)

Owner idea (2026-12-14): "make him read the chart again and again and find things that really need to tests and then make agent enter the trades from what we notice". Owner OK: "ok" to the coordinator's plan (find on TRAIN, test on VALIDATION, trade only what holds). Pre-registered in code and in D-122..D-127 before any real-data result. **The finder never opens the sealed test.**

| Item | Status | Evidence |
|---|---|---|
| Fixed pattern library: 93 conditions (hour, weekday × session, big moves, session moves, SMC events × H4 trend, previous-day breaks, quiet-market breakouts, weekend gaps) × long/short × hold 4/12/24 h = 558 candidates, hash `cd691534f790a70b` | Done (cloud) | `src/ai_trader/benchmarks/patterns.py`; `tests/unit/test_patterns.py::test_library_is_the_pre_registered_one` |
| Every condition uses only bars up to *t* | Done (cloud) | `test_conditions_never_use_future_bars` (3 cut points, replaced and removed future bars), `test_conditions_on_real_xm_bars_are_causal_and_fire` |
| Trade rule: non-overlapping trades, fixed hold, no re-entry after a stop | Done (cloud) | `test_entries_*`, `test_policy_enters_holds_and_does_not_re_enter_after_a_stop` |
| TRAIN scan after spread × uplift, slippage and swap; ≥ 300 trades; Benjamini-Hochberg 5% over all 558; positive in all 3 parts of TRAIN; near-copies removed; top 10 | Done (cloud) | `src/ai_trader/evaluation/pattern_finder.py`; `test_scan_cost_includes_spread_slippage_and_overnight_swap`, `test_benjamini_hochberg_step_up` |
| Budget checked before VALIDATION; each tested candidate = 1 trial in `reports/trials.jsonl` | Done (cloud) | `test_budget_is_checked_before_any_validation_run`; re-run adds no trial |
| VALIDATION screen (the search's bar: G2 floor, best benchmark, net, G6, 100 trades, DSR ≥ 0.95) | Done (cloud) | `test_screen_needs_every_check` |
| Walk-forward of the method (scan each fold's train window, trade its best on the fold's validation) | Done (cloud) | planted-pattern test below |
| End to end: finds a planted pattern, passes, writes `pattern_rules.json`; finds nothing on plain random bars; never reaches the sealed test | Done (cloud, synthetic bars) | `tests/regression/test_pattern_finder.py` |
| CLI `patterns run`, `patterns list` | Done (cloud) | `test_cli_patterns_list_and_fixture_smoke` |
| Real run on gold (1st) | Done (PC, 2026-12-14): **0 eligible, NO EDGE FOUND**, trials 91 → 91 | `reports/patterns/GOLD/20261213T001947Z/` (local only); D-128 |
| Weekend gaps found 0 trades (pandas 3 microsecond times) | Fixed | D-128; `tests/unit/test_patterns.py::test_weekend_gap_is_found_for_any_time_unit` |
| Real run on gold (2nd, after the fix) | Done (PC, 2026-12-14): **0 eligible, NO EDGE FOUND**, trials 91 → 91; weekend gaps 29–49 trades (below 300) | D-129 |

### How to run it (owner, PC, a few minutes, no PyTorch)

1. `git pull` (the running search is not affected: it already loaded its code).
2. `python -m ai_trader patterns run --symbol GOLD`
3. Read `reports\patterns\GOLD\<snapshot>\patterns_report.md`. If a finalist appears, its rules are in `pattern_rules.json` in the same folder. The sealed test stays closed until the owner decides.

Budget: the run adds up to **10 trials**. The search checks the shared log before each setup, so it can then run about 38 setups instead of 40. If the budget is too small, the finder stops before any VALIDATION run and asks the owner.

## M5c: automatic edge search (2026-12-14)

Owner OK: "ok" to the coordinator's proposal (2026-12-14). Pre-registered in code and in D-116..D-119 before any result. **The search never opens the sealed test.**

| Item | Status | Evidence |
|---|---|---|
| Fixed plan: 141 setups (decision every 1/4/12/24 h × cost penalty 0.5/1/2 × inputs all/no-SMC/market+context × entropy 0.005/0.02 × net 64×64/128×128, minus the 3 M5 presets), fixed seeded order, plan hash `1cf05515e68c1818` | Done (cloud) | `src/ai_trader/agents/search.py`; `tests/regression/test_search_flow.py::test_plan_is_fixed_complete_and_skips_the_m5_presets` |
| Each setup = 5 PPO seeds + ensemble (6 trials), all logged in `reports/trials.jsonl` | Done (cloud) | `test_search_runs_the_plan_logs_every_trial_and_never_opens_the_test` (scripted rules, **not** PPO) |
| Budget: stops before a setup that would go over 300 trials | Done (cloud) | `test_budget_stops_before_training_and_never_goes_over` |
| Screen with Deflated Sharpe Ratio ≥ 0.95 (harder as trials grow) + G2 floor, benchmark, net, G6, ≥ 100 trades | Done (cloud) | `test_screen_*` |
| Automatic walk-forward (G3, G7) for a setup that passes; stop at the first finalist | Done (cloud) | `test_a_passing_setup_gets_walk_forward_then_the_search_stops_as_finalist` |
| Resume after Ctrl+C, crash, `STOP` file or `--hours` | Done (cloud) | `test_search_resumes_*`, `test_a_crash_is_recorded_*`, `test_time_limit_*` |
| CLI `search run`, `search status`, `search plan` | Done (cloud) | `tests/unit/test_search_cmd.py`; `tests/integration/test_search_pipeline.py` (marker `torch`, PC only) |
| Real run on gold | Done (PC, stopped at the budget 2026-12-16 00:13 PC time): **40 setups, none passed the screen, NO EDGE FOUND**; 298 of 300 trials | `reports/search/GOLD/20261213T001947Z/` (local only); D-130 |
| Search overview on the live page (all setups, progress, charts per agent) | Done | D-122; `tests/unit/test_search_overview.py` |
| Agent report cards (habits, where it earns, what it looks at) | Done; `search explain` must run on the PC (PyTorch) | D-123; `tests/unit/test_agent_explain.py`, `tests/integration/test_search_pipeline.py` (torch) |
| Live chart dates (showed 1970) | Fixed (display only) | D-121; `tests/unit/test_live_dashboard.py::test_chart_times_are_real_dates_for_any_time_resolution` |

### How to run it (owner, PC)

1. `git pull`, then `pytest -m "not live"` (includes the PPO search smoke test, a few minutes).
2. `python -m ai_trader search run --symbol GOLD` (runs for about 1–2 days; it stops by itself).
3. Watch: `python -m ai_trader dashboard --live` (search overview, every setup and agent, live training) and `python -m ai_trader search status --symbol GOLD` (results table). `python -m ai_trader search explain --symbol GOLD` adds "what it looks at" for finished setups (a few minutes; can run while the search runs).
4. Pause: Ctrl+C, or create the file `reports\search\GOLD\<snapshot>\STOP`. Continue: the same command as step 2. `--hours 10` stops after 10 hours.

Budget: 58 of 300 trials used, so **40 setups** fit (240 trials). The search stops at the budget and asks the owner. If a finalist appears, the search stops; the sealed test stays closed until the owner decides.

## M5c: gold on slower timeframes (2026-12-14, closed: NO EDGE FOUND)

Owner OK: "OK let's try" (2026-12-14). Pre-registered and committed before the run (D-111). Same gold H1 snapshot, splits and 12 folds as M3–M5; H4/D1 bars built from the H1 bars (no MT5 connection needed). Sealed test **not used**.

| Item | Status | Evidence |
|---|---|---|
| Slow rules on completed H4/D1 bars, simulated on H1 | Done | `src/ai_trader/benchmarks/slow.py`; `tests/unit/test_slow_benchmarks.py` (future-data test at 3 cut points, targets change only when a higher bar completes) |
| Stop 3 × ATR of the decision timeframe | Done | `Simulator(stop_atr=...)`; `tests/unit/test_slow_benchmarks.py::test_simulator_uses_the_given_stop_atr` |
| Report + promise screen, never the sealed test | Done | `src/ai_trader/evaluation/slow_report.py`, `eval slow`; `tests/regression/test_slow_report.py` |
| Real-data run (PC, 40 s) | Done: **no promise** | `reports/slow/GOLD/20261213T001947Z/slow_report.{json,md}` (local only); D-112 |
| Trials | 12 added, **58 of 300** | `reports/trials.jsonl` |

### Results (VALIDATION 2022-05-24..2024-08-26, after costs, 100,000 USD simulated start)

Cost spread / ATR(14): H1 7.0%, H4 3.3%, D1 1.2%. Gold on validation: +35.8%.

| Family | Selected variant | Val net USD | Val Sharpe | Val trades | WF Sharpe | WF profitable folds | Promise |
|---|---|---:|---:|---:|---:|---:|---|
| buy-and-hold H4 (control) | — | −712 | −0.15 | 9 | −0.51 | 17% | control |
| buy-and-hold D1 (control) | — | +51 | 0.03 | 4 | −0.41 | 17% | control |
| H4 trend | EMA 50/200 | +2,706 | 0.40 | 31 | −0.10 | 25% | no |
| H4 breakout | Donchian 30 | −2,043 | −0.36 | 78 | −0.63 | 33% | no |
| D1 trend | momentum 60 | +493 | 0.21 | 27 | −0.08 | 58% | no |
| D1 breakout | Donchian 55 | +1,187 | 0.58 | 5 | −0.20 | 33% | no |

All 12 variants have a negative walk-forward Sharpe. The spread problem is gone on D1, but the gold long swap takes its place: D1 buy-and-hold made +1,941 USD from the price and paid 1,885 USD swap (D-113).

### If the owner wants to re-check the run (PC)

`python -m ai_trader eval slow --symbol GOLD` (about 1 minute; the same trials are not counted twice).

## M5b: EUR/USD research track (2026-12-14, closed: NO EDGE FOUND)

Owner OK (D-101): read-only MT5 for new history; the project is not gold-only. Same frozen protocol and the same trial log as gold (D-106).

| Item | Status | Evidence |
|---|---|---|
| XM symbol and specs (read-only) | Done (PC) | `EURUSD`, forex mode, EUR margin; `tests/fixtures/xm_eurusd_specs.json`; D-102 |
| Simulator profit and margin vs MT5 calculators | Pass 8/8 (PC) | `sim mt5-crosscheck --symbol EURUSD`; D-102 |
| H1/H4/D1 history (read-only) | Done (PC) | 180,579 H1 bars from 1971 (usable from 2015-06-28); D-103 |
| Forex market hours (Sun 17:00–Fri 17:00 New York, no daily break) | Done | `data/instruments.py`, `environments/market_hours.py`; `tests/unit/test_instruments_fx.py` (real EURUSD fixture slice) |
| Time offset (gold server rule, checked) | PROVEN, medium (PC) | 588/593 week opens agree, the 5 others in DST mismatch weeks; live tick +2; D-103 |
| Spread uplift | 1.28 (PC) | 648,784 ticks, one week; D-104 |
| No gold hardcoding in specs, hours, costs, folders | Done | `default_costs(spec)`, per-symbol specs and folders, own sealed-test lock `reports/m5-eurusd/`; D-105 |
| TRAIN / VALIDATION / SEALED splits | Done (PC) | table below; D-107 |
| Benchmark report | Done (PC): **all active benchmarks lose** | `reports/m3/20261214T004126Z/benchmark_report.{json,md}` (local only); D-108 |
| PPO on EUR/USD | Not run (owner decides; long) | commands below |

### EUR/USD splits (fixed for M5b)

Snapshot `mt5_xm/EURUSD/H1/20261214T004126Z`, data id `ca12084cf7dcc491`, 71,174 bars (2015-06-28 21:00 UTC to 2026-12-13 23:00 UTC), warm-up 479 bars.

| Split | First trading day | Last trading day |
|---|---|---|
| TRAIN | 2015-07-27 | 2022-05-06 |
| VALIDATION | 2022-05-23 | 2024-08-23 |
| SEALED TEST (**not used**) | 2024-09-09 | 2026-12-14 |

Walk-forward folds: 12. Trials logged: 46 of 300 (35 gold + 11 EUR/USD benchmarks). EUR/USD price on validation: +6.0%.

### EUR/USD benchmark results (validation, after costs, 10,000 USD start)

| Benchmark | Selected variant | Val net USD | Val Sharpe | Val max DD | Val trades | WF Sharpe | WF profitable folds | G6 stress net USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flat | flat | 0.00 | 0.00 | 0.00% | 0 | 0.00 | 0% | 0.00 |
| random (median seed) | seed 0 | −1,386.03 | −1.61 | 14.13% | 497 | −0.59 | 33% | n/a |
| buy-and-hold | — | −207.56 | −0.38 | 5.32% | 17 | −0.82 | 25% | −263.70 |
| trend | EMA 50/200 | −204.11 | −0.18 | 6.23% | 155 | −0.56 | 33% | −497.49 |
| breakout | Donchian 120 | −557.64 | −0.59 | 11.15% | 138 | −0.72 | 25% | −735.96 |
| SMC rules | max hold 48, sweep 6 | −847.58 | −1.92 | 9.58% | 130 | −0.84 | 42% | −1,128.67 |
| gradient boosting | threshold 0.60 | −1,445.10 | −3.08 | 15.17% | 831 | −3.36 | 0% | −2,648.26 |

Best active benchmark: trend (−0.18). Costs: EUR/USD spread is about 14% of an hourly ATR vs about 8% for gold (D-109), so XM Standard EUR/USD is the more expensive market per move.

### If the owner wants PPO on EUR/USD (PC, long: about 1–2 h for all three)

The same pre-registered M5 presets (15 more trials):

1. `python -m ai_trader train ppo --symbol EURUSD --preset m5-a-cost`
2. `python -m ai_trader train ppo --symbol EURUSD --preset m5-b-every4`
3. `python -m ai_trader train ppo --symbol EURUSD --preset m5-c-every12`
4. `python -m ai_trader m5 select --symbol EURUSD --reports <the three ppo_report.json under reports/m5-eurusd/>`

M0: done and merged (PR #1, 2026-12-12).
M1: done and merged (PR #2, 2026-12-13). The live tick offset check was done on 2026-12-14: offset 2, as expected (D-110).
M2: done and merged (PR #3, 2026-12-13).
M3: done and merged (PR #4, 2026-12-13).
M4: done and merged (PR #5, 2026-12-13). Result: NO EDGE FOUND on validation for PPO v1 (below).

M5: **done and merged (PR #6, 2026-12-13). Result: NO EDGE FOUND (D-080).**

M5 detail: Candidate `m5-c-every12` passed the validation screen (D-078) but failed walk-forward: Sharpe −0.41 vs buy-and-hold −0.39 (G3 fail), 4 of 12 folds profitable (G7 needs 60%). The sealed test is still unused (D-073).

## M5 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| Experiment list fixed before any result | Done (cloud) | `docs/M5_PLAN.md`, `src/ai_trader/agents/presets.py`; D-068 |
| Cost penalty in the reward, decision interval, longer patience | Done (cloud) | `environments/trading_env.py`, `agents/config.py`, `agents/ppo.py`; `tests/unit/test_m5_env.py` |
| 5-seed majority ensemble + validation screen | Done (cloud) | `agents/ensemble.py`, `agents/experiment.py`; `tests/unit/test_m5_ensemble_presets.py` |
| Candidate choice, walk-forward, one-time sealed test, gate report | Code done (cloud); plumbing tested without PPO | `agents/m5.py`, `cli/m5_cmd.py`; `tests/regression/test_m5_flow.py` (scripted rules, **not** PPO), `tests/unit/test_m5_cmd.py` |
| M5 CLI chain with real PPO on the fixture | Pass (PC, 125 s) | `tests/integration/test_m5_pipeline.py` (marker `torch`); full offline suite 372 passed, 0 skipped (D-076) |
| Speed check per preset | Done (PC) | D-077: A about 0.9–1.6 h, B about 0.5–0.9 h, C about 0.4–0.7 h for 5 seeds |
| 3 presets × 5 seeds on real data | Done (PC, 2026-12-13, 71 min total) | D-078; runs 20261213T153336Z, 20261213T160948Z, 20261213T163121Z (local only) |
| Candidate chosen by the fixed rule | Done: `m5-c-every12`, screen passed | D-078; `reports/m5/selection.json` |
| Walk-forward (G3, G7) | Done (PC): **fail**. G3: −0.41 vs −0.39; G7: 33% of folds | D-080; `reports/m5/walk_forward_20261213T210413Z.json` (local only) |
| Sealed test once, gate report | Not run on purpose (walk-forward failed; D-073) | — |
| Full trial log | 35 trials after the 3 presets (walk-forward adds none) | `reports/trials.jsonl` (17 trials before M5; M5 adds 18) |

## M5 PC steps

1. `git pull`, then `pytest -m "not live"` (includes the PPO and M5 pipeline tests).
2. `python -m ai_trader train ppo --preset m5-a-cost`, then `m5-b-every4`, then `m5-c-every12` (long; the owner runs them).
3. `python -m ai_trader m5 select --reports <the three ppo_report.json>`.
4. Only if the screen passed: `m5 walk-forward` (long), then `m5 final` (once).

# M4 (closed)

## M4 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| Environment: actions, reward, risk rules, harder world (§9.3–9.6) | Done (cloud) | `src/ai_trader/environments/trading_env.py`; `tests/unit/test_trading_env.py` (same account as the M3 runner, reward formula, causal observations, brakes, randomization, sealed test refused) |
| Training loop: seeds, validation checkpoints, early stop (§9.5) | Done (PC) | `src/ai_trader/agents/ppo.py`; speed check on real data, 1 seed, 212,992 steps in 83 s (about 2,560 steps/s) |
| Behavior checks (§9.8) | Done (cloud) | `src/ai_trader/agents/behavior.py`; `tests/unit/test_agent_behavior.py` |
| Model bundle, refuse on mismatch (§9.9) | Done (cloud) | `src/ai_trader/agents/bundle.py`; `tests/unit/test_agent_bundle.py` |
| 5-seed validation report vs benchmarks | Code done; plumbing tested without PPO | `src/ai_trader/agents/experiment.py`; `tests/regression/test_ppo_experiment_plumbing.py` (scripted rule, **not** PPO) |
| Pipeline test (a): planted pattern is learned | Pass (PC, 56 s) | `tests/integration/test_ppo_pipeline.py::test_a_planted_pattern_is_learned` |
| Pipeline test (b): random walk shows no edge | Pass (PC, 51 s) | `tests/integration/test_ppo_pipeline.py::test_b_random_walk_shows_no_edge_after_costs` |
| Clean train/load/evaluate cycle | Pass (PC, 3 s; loaded bundle gives the same scores) | `tests/integration/test_ppo_pipeline.py::test_c_cli_train_save_load_evaluate_cycle` |
| Real-data training, 5 seeds, validation report | Done (PC, 2026-12-13, 23 min) | `reports/m4/20261213T001947Z/20261213T131433Z/ppo_report.{md,json}` (local only); table below; D-067 |
| Honest summary | Done | Section below; D-067, R-028–R-031 |
| Bundle reload gives the same scores (real data) | Done | `eval-agent` on seed 2: matches_saved_scores true |

## M4 result: PPO v1 on VALIDATION (real data, after costs, 10,000 USD start)

Run `20261213T131433Z`, commit `77474b2`, data id `b1e403b4ca8a3ac8`, 5 seeds, all stopped early (best checkpoint at 100k–600k steps). Each seed's checkpoint was chosen on validation, so these numbers are **optimistic**.

| Seed | Train Sharpe | Val net USD | Val Sharpe | Val max DD | Val trades | Exposure | G6 stress net |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | −0.40 | −586.26 | −0.89 | 9.66% | 682 | 48% | −890.31 |
| 1 | 3.08 | −91.90 | −0.13 | 4.91% | 688 | 34% | −371.75 |
| 2 | −0.04 | 752.40 | 0.91 | 4.09% | 336 | 39% | 546.93 |
| 3 | −0.23 | 300.36 | 0.38 | 6.10% | 259 | 70% | 161.69 |
| 4 | 1.51 | −286.12 | −0.48 | 6.49% | 374 | 28% | −581.50 |

- **Median validation Sharpe −0.13** (pass mark 0.7). Best active benchmark: trend EMA 50/200, Sharpe 0.51. The median does not beat it.
- Profitable seeds on validation: **2 of 5** (G8 needs 4 of 5).
- Seeds agree on only 40% of their actions: they did not learn the same thing.
- Honest summary: **NO EDGE FOUND for PPO v1.** The pipeline works (planted pattern learned, random walk rejected, bundles reload exactly), but on real gold the agent overfits or learns noise. Validation gets worse after the first checkpoints in every seed; seeds 1 and 4 are good on TRAIN and lose on validation. Seed 2 (0.91) is the best of 5 seeds × about 10 checkpoints and is almost always long in the 2023–24 rally. Details: D-067, R-028–R-031.
- Trials logged: 17 of the 300 budget (11 benchmarks, 1 speed check, 5 PPO seeds).

## M4 local steps (done 2026-12-13)

1. CPU PyTorch + `rl` extra installed. 2. `ruff` clean; `pytest -m "not live"` 345 passed, 2 deselected (live), 0 skipped. 3. Fixture smoke run OK. 4. Speed check about 2,560 steps/s. 5. Full run by the owner: `python -m ai_trader train ppo --symbol GOLD` (23 min, early stopping).

## M3 results (accepted)

### M3 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| Input library incl. SMC (§9.2) | Done (cloud) | `src/ai_trader/features/`; 65 inputs, v1 list of 48 |
| Future-data test for every input | Done (cloud) | `tests/unit/test_features_future.py` (truncate at 4 cut points on the XM fixture; replace the future at 4 cut points on synthetic bars; all 65 inputs), `tests/unit/test_smc.py::test_smc_never_repaints` |
| SMC definitions reviewed by the owner | Done (2026-12-13) | Owner approved (D-050); `docs/RESEARCH_PROTOCOL.md` §4 and §5 |
| Benchmarks 1–7 (§10) | Done (cloud) | `src/ai_trader/benchmarks/`, `tests/unit/test_benchmarks.py` (flat = exactly 0, seeded random, causal rules) |
| Splits, walk-forward, purge/embargo | Done (cloud) | `tests/unit/test_splits.py`, GBM purge in `benchmarks/gbm.py` |
| Metrics, DSR, stress tests, gates | Done (cloud) | `tests/unit/test_metrics_gates.py` (each gate can reject), `tests/unit/test_runner_stress.py` |
| Report generator, repeatable | Done (cloud) | `tests/regression/test_benchmark_report.py` (same data → same report; never touches the sealed test) |
| Protocol frozen with owner approval in DECISIONS.md | Done (2026-12-13) | D-050; `docs/RESEARCH_PROTOCOL.md` status FROZEN |
| Benchmark report on real data | Done (local, 2026-12-13) | `reports/m3/20261213T001947Z/benchmark_report.{json,md}` (local only); table below; D-051–D-054 |
| `ruff` and offline `pytest` pass | Done (cloud Linux 3.12 and local Windows) | see the PR |

## Real-data splits (fixed for M4–M5)

Snapshot `mt5_xm/GOLD/H1/20261213T001947Z`, data id `b1e403b4ca8a3ac8`, 67,639 bars (2015-06-28 22:00 UTC to 2026-12-11 20:00 UTC), inputs `m3-v1` (list hash `c1c45892f7f72275`), warm-up 459 bars. Spread floor: M1 profile median (D-051).

| Split | First trading day | Last trading day |
|---|---|---|
| TRAIN | 2015-07-27 | 2022-05-09 |
| (embargo 10 days) | | |
| VALIDATION | 2022-05-24 | 2024-08-26 |
| (embargo 10 days) | | |
| SEALED TEST (**not used**) | 2024-09-10 | 2026-12-11 |

Walk-forward folds: 12. Trials logged: 11. Gold price on validation: +35.8%.

## Benchmark results (validation, after costs, 10,000 USD start)

| Benchmark | Selected variant | Val net USD | Val Sharpe | Val max DD | Val trades | WF Sharpe | WF profitable folds | G6 stress net USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flat | flat | 0.00 | 0.00 | 0.00% | 0 | 0.00 | 0% | 0.00 |
| random (median seed) | seed 4 | −83.77 | −0.07 | 9.51% | 463 | −0.40 | 50% | n/a |
| buy-and-hold | — | −100.87 | −0.12 | 5.87% | 14 | −0.39 | 25% | −132.00 |
| trend | EMA 50/200 | 605.48 | 0.51 | 6.70% | 138 | −0.43 | 33% | 538.84 |
| breakout | Donchian 120 | 232.57 | 0.23 | 4.60% | 115 | −0.40 | 33% | 162.87 |
| SMC rules | max hold 48, sweep 6 | −494.41 | −1.07 | 5.81% | 109 | −1.18 | 25% | −553.97 |
| gradient boosting | threshold 0.60 | −420.32 | −0.94 | 6.23% | 663 | −2.16 | 0% | −791.21 |

Best active benchmark on validation: **trend** (Sharpe 0.51). No benchmark is stable across the walk-forward folds. See R-020–R-022.

## M6 extension: live training dashboard (2026-12-13)

Owner asked to watch PPO training live. Command: `python -m ai_trader dashboard --live`, then open `http://127.0.0.1:8765`. Training (`train ppo`) writes the live files by itself. D-094–D-099, R-042–R-045.

| Item | Status | Evidence |
|---|---|---|
| Training writes live files (progress, checks, trades, equity) | Done (cloud, recorder) | `tests/unit/test_live_dashboard.py` (real recorder + real simulator runs of a scripted rule on synthetic bars, **not** PPO) |
| PPO hook writes them during real training | Code done; test needs PyTorch | `tests/integration/test_live_ppo.py` (marker `torch`): run on the PC |
| A failed write never stops training | Done (cloud) | `test_a_failed_write_is_logged_and_never_stops_training` |
| Viewer: loopback only, read-only, GET only, no outside loads | Done (cloud) | `test_viewer_*`, `test_page_files_load_nothing_from_outside_and_cannot_trade` |
| SIMULATED label, no secrets | Done (cloud) | `test_recorder_writes_all_live_files_with_simulated_label`, `test_secret_like_config_values_are_hidden` |
| Look at it in a browser | Done (cloud, synthetic sample, no console errors) | screenshot shared in the thread |
| Look at it during a real PPO run | Done (PC, 2026-12-14): 408 passed, 0 skipped; page updated live during a fixture run; 4 small issues fixed (D-100) | PC check |

### PC steps

1. `git pull`, then `pytest -m "not live"` (includes the 2 new `torch` tests).
2. Window 1: `python -m ai_trader dashboard --live`. Open `http://127.0.0.1:8765`.
3. Window 2: `python -m ai_trader train ppo --fixture --seeds 0` (short smoke run). The page should show it live.

## M6 (optional): results dashboard — done (PR #7, 2026-12-13)

Built in parallel with M5 (owner asked, 2026-12-13). Command: `python -m ai_trader dashboard` (writes `reports/dashboard/index.html`; open it in a browser). Options: `--reports <folder>`, `--out <file>`. D-090–D-093, R-040–R-041.

| Gate item (plan §14 M6) | Status | Evidence |
|---|---|---|
| Shows the stored reports | Done (cloud) | `tests/regression/test_dashboard_real_reports.py` (real M3/M4 report code), `tests/unit/test_dashboard.py` (M5 formats) |
| Labels simulated and demo results | Done (cloud) | `test_every_report_is_labeled_and_demo_and_fixture_marked` |
| No secrets | Done (cloud) | `test_no_secrets_on_the_page`, `test_redact_is_recursive` |
| No order buttons | Done (cloud) | `test_page_has_no_buttons_forms_scripts_links_or_order_code` (also runs the safety scanner on the page) |
| Works without MT5 | Done (cloud) | `test_works_without_mt5` (MT5 import blocked) |
| Local, 127.0.0.1 only | Done by design | a static file, no server and no network |
| Look at it on real reports | Done (PC, 2026-12-13) | 9 reports, 35 trials, 0 broken; headline NO EDGE FOUND; walk-forward table matches D-080 |

