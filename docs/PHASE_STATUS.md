# Phase status

**Current milestone: M3 — Inputs, benchmarks and the evaluation harness** (master plan §14). Read §9.2, §10, §11.

M0: done and merged (PR #1, 2026-12-12).
M1: done and merged (PR #2, 2026-12-13). Still open from M1: the live tick offset check when the market is open (`python -m ai_trader data mt5-tick --symbol GOLD`, expected offset 2).
M2: done and merged (PR #3, 2026-12-13).

M3 status: **all parts done (draft PR 4). Benchmark report ran on real data (2026-12-13, local PC). Waiting for owner review and merge.** No training before M3 is accepted.

## M3 exit gate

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

## Still open in M3

1. Owner review and merge of PR 4.

## Not started

M4–M8. The next milestone starts only after the owner accepts M3.
