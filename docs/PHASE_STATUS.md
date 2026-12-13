# Phase status

**Current milestone: M4 — First PPO agent** (master plan §14). Read §9, §10, §11.

M0: done and merged (PR #1, 2026-12-12).
M1: done and merged (PR #2, 2026-12-13). Still open from M1: the live tick offset check when the market is open (`python -m ai_trader data mt5-tick --symbol GOLD`, expected offset 2).
M2: done and merged (PR #3, 2026-12-13).
M3: done and merged (PR #4, 2026-12-13). Results below.

M4 status: **all parts done (draft PR 5). Full 5-seed run on real data done on the PC (2026-12-13). Result: NO EDGE FOUND on validation for PPO v1.** Waiting for owner review and merge (the PR changes `CLAUDE.md`, so the owner merges it). The sealed test stays locked until M5. Training success is not permission to trade.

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

## M6 (optional): results dashboard — draft PR, cloud part done

Built in parallel with M5 (owner asked, 2026-12-13). Command: `python -m ai_trader dashboard` (writes `reports/dashboard/index.html`; open it in a browser). Options: `--reports <folder>`, `--out <file>`. D-090–D-093.

| Gate item (plan §14 M6) | Status | Evidence |
|---|---|---|
| Shows the stored reports | Done (cloud) | `tests/regression/test_dashboard_real_reports.py` (real M3/M4 report code), `tests/unit/test_dashboard.py` (M5 formats) |
| Labels simulated and demo results | Done (cloud) | `test_every_report_is_labeled_and_demo_and_fixture_marked` |
| No secrets | Done (cloud) | `test_no_secrets_on_the_page`, `test_redact_is_recursive` |
| No order buttons | Done (cloud) | `test_page_has_no_buttons_forms_scripts_links_or_order_code` (also runs the safety scanner on the page) |
| Works without MT5 | Done (cloud) | `test_works_without_mt5` (MT5 import blocked) |
| Local, 127.0.0.1 only | Done by design | a static file, no server and no network |
| Look at it on real reports | Open (PC) | run the command on the PC |

