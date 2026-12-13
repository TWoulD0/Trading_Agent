# Phase status

**Current milestone: M4 — First PPO agent** (master plan §14). Read §9, §10, §11.

M0: done and merged (PR #1, 2026-12-12).
M1: done and merged (PR #2, 2026-12-13). Still open from M1: the live tick offset check when the market is open (`python -m ai_trader data mt5-tick --symbol GOLD`, expected offset 2).
M2: done and merged (PR #3, 2026-12-13).
M3: done and merged (PR #4, 2026-12-13). Results below.

M4 status: **code done; PPO pipeline tests pass on the PC (2026-12-13). Waiting for the owner to start the full 5-seed training run (about 70+ minutes):** `python -m ai_trader train ppo --symbol GOLD`. Then a thread writes the honest summary from `reports/m4/.../ppo_report.md`. Training success is not permission to trade. The sealed test stays locked until M5.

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
| Real-data training, 5 seeds, validation report | Waiting: the owner starts it (about 70+ min) | — |
| Honest summary | Not started | — |

## M4 local steps (PC, in this order). Steps 1–4 done 2026-12-13: ruff clean, `pytest -m "not live"` 345 passed, 2 deselected (live), 0 skipped

1. `pip install torch --index-url https://download.pytorch.org/whl/cpu` then `pip install -e ".[dev,mt5,rl]"` (owner OK'd, D-056).
2. `ruff check .` and `pytest -m "not live"` (now includes the 3 PPO pipeline tests; they take minutes).
3. Smoke run: `python -m ai_trader train ppo --fixture --seeds 0`.
4. Speed check: `python -m ai_trader train ppo --symbol GOLD --seeds 0 --timesteps 200000` (measure steps per second, then estimate the full run).
5. Full run (long, **the owner starts it**): `python -m ai_trader train ppo --symbol GOLD` (5 seeds × up to 2M steps). Report: `reports/m4/<snapshot>/<run>/ppo_report.md`.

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

