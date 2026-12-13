# Phase status

**Current milestone: M3 — Inputs, benchmarks and the evaluation harness** (master plan §14). Read §9.2, §10, §11.

M0: done and merged (PR #1, 2026-12-12).
M1: done and merged (PR #2, 2026-12-13). Still open from M1: the live tick offset check when the market is open (`python -m ai_trader data mt5-tick --symbol GOLD`, expected offset 2).
M2: done and merged (PR #3, 2026-12-13).

M3 status: **cloud part done (draft PR). Waiting for (1) the owner's review of the SMC rules and the gates, (2) a local run of the benchmark report on real data.** No training before M3 is accepted.

## M3 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| Input library incl. SMC (§9.2) | Done (cloud) | `src/ai_trader/features/`; 65 inputs, v1 list of 48 |
| Future-data test for every input | Done (cloud) | `tests/unit/test_features_future.py` (truncate at 4 cut points on the XM fixture; replace the future at 4 cut points on synthetic bars; all 65 inputs), `tests/unit/test_smc.py::test_smc_never_repaints` |
| SMC definitions reviewed by the owner | **Waiting** | `docs/RESEARCH_PROTOCOL.md` §4 and §5 (D-043) |
| Benchmarks 1–7 (§10) | Done (cloud) | `src/ai_trader/benchmarks/`, `tests/unit/test_benchmarks.py` (flat = exactly 0, seeded random, causal rules) |
| Splits, walk-forward, purge/embargo | Done (cloud) | `tests/unit/test_splits.py`, GBM purge in `benchmarks/gbm.py` |
| Metrics, DSR, stress tests, gates | Done (cloud) | `tests/unit/test_metrics_gates.py` (each gate can reject), `tests/unit/test_runner_stress.py` |
| Report generator, repeatable | Done (cloud) | `tests/regression/test_benchmark_report.py` (same data → same report; never touches the sealed test) |
| Protocol frozen with owner approval in DECISIONS.md | **Waiting** | `docs/RESEARCH_PROTOCOL.md` (draft), D-048 |
| Benchmark report on real data | **Not run** (needs the local PC) | Command: `python -m ai_trader eval benchmarks --symbol GOLD` |
| `ruff` and offline `pytest` pass | Done (cloud, Linux, Python 3.12) | see the PR |

## Still open in M3

1. Owner: review the SMC rules and the gates (yes or changes).
2. Local thread: `pip install -e ".[dev,mt5]"` (adds scikit-learn), then `python -m ai_trader eval benchmarks --symbol GOLD`, then write the split dates and the results table here.
3. Owner review and merge.

## Not started

M4–M8. The next milestone starts only after the owner accepts M3.
