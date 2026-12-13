# Phase status

**Current milestone: M1 — Data** (master plan §14). Read §7.

M0: done and merged (PR #1, 2026-12-12).

M1 status: **exit-gate items done on the owner's PC (local thread). Waits for the owner's review and merge.** One small follow-up (live tick check) needs the market open; see below.

## M1 exit gate

| Gate item | Status | Evidence |
|---|---|---|
| Counts, date ranges, gap report | Done | `docs/DATA_REPORT_M1.md` §3 and §5; `gaps.json` in each snapshot |
| Time offset proven with evidence | Done for 2015-06-28 onward (strength: medium) | §4: one rule (UTC+2 / UTC+3 on EU DST dates) fits all 595 clear weeks, 0 disagree. Older bars are not proven and not used |
| Warning if the chart-bar limit was hit | Done (not hit) | §3: "Max. bars in chart" is Unlimited; returned counts far below the request |
| Fixtures committed | Done | `tests/fixtures/xm_gold_h1_2024-02-25_2024-05-04_raw.csv` (real XM, 1,127 bars), `xm_gold_specs.json`, Dukascopy-format synthetic CSVs |
| Parquet + manifest | Done | `datasets/mt5_xm/GOLD/{H1,H4,D1}/<id>/` with `bars.parquet`, `manifest.json` (SHA-256, source, times, counts, gaps) |
| Spread profile | Done | §6: by weekday × UTC hour; bar spread is the hour's minimum, tick mean is 1.12× |
| Small real-data import works | Done | `data mt5-extract`: 83,756 H1 / 24,092 H4 / 6,637 D1 raw bars |
| `ruff` and `pytest` pass | Done (Windows PC, Python 3.12.3) | `ruff check .` → `All checks passed!`; `pytest -m "not live"` → `123 passed, 1 deselected`; `pytest tests/safety` → `34 passed`; `pytest -m live tests/integration` → `1 passed` (real read-only MT5) |

## Still open in M1

1. Owner review and merge.
2. Live tick offset check when the market is open (Mon–Fri): `python -m ai_trader data mt5-tick --symbol GOLD`. Expected: offset 2 (winter). The history rule already says 2 for now.
3. Optional: Dukascopy files by hand for a strong second time check (not needed for M2).

## Not started

M2–M8. The next milestone starts only after the owner accepts M1.
