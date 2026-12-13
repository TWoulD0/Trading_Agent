# M1 data report

Local thread on the owner's Windows PC, 2026-12-13 (UTC). Source: XM Global MT5 **demo**,
symbol `GOLD`, read-only (owner approved the connection in the thread). No orders, no
settings changed, no account number or password stored. Dukascopy was **not** used (see
DECISIONS D-020).

Raw files live in `datasets/` and `reports/m1/` on the PC (git-ignored). This file holds
the numbers.

## 1. Terminal and account (redacted)

| Item | Value |
|---|---|
| Terminal build | 6410 (package `MetaTrader5` 5.0.6231) |
| Account trade mode | demo (checked by code; anything else stops the run) |
| Account currency / leverage | USD / 1:100 |
| "Max. bars in chart" | Unlimited (10,000,000) — read only, not changed |
| Algo Trading button | off (read only, not changed) |

## 2. GOLD symbol specs (from `symbol_info`, 2026-12-13)

Digits 2, point 0.01, contract size 100 oz, volume min 0.01 / step 0.001 / max 50,
stops level 0, freeze level 0, swap long −74.84 / short +17.79 (swap mode 1 = points),
triple swap on Wednesday (3), profit/margin currency USD, current spread 53 points
(weekend quote). Full list: `tests/fixtures/xm_gold_specs.json`.

## 3. What MT5 gave (raw broker time, offset not yet applied)

| TF | Rows | First raw | Last raw | Bar limit hit? |
|---|---|---|---|---|
| H1 | 83,756 | 2001-06-04 01:00 | 2026-12-11 22:00 | no |
| H4 | 24,092 | 2001-06-04 00:00 | 2026-12-11 16:00 | no |
| D1 | 6,637 | 2001-06-04 00:00 | 2026-12-10 00:00 | no |

Requests asked for up to 1,000,000 bars (the terminal refuses 10,000,000 with
"Invalid params") and got far fewer, so the history was **not** cut by the bar limit.
The last (possibly still forming) bar is always dropped.

**Warning:** before 2013 the "H1" series has only about 260 bars a year (one a day). It
is not real hourly data. Real H1 starts in mid-2013 (2013: 4,046 bars, 2014+: ~5,900 a
year). Bar spreads are 0 before 2014.

## 4. Time offset proof (plan §7.3)

**Result: PROVEN for 2015-06-28 onward. Rule: broker time = UTC+2 in winter, UTC+3 in
European summer time (EU daylight-saving dates). Strength: medium.**

Method used (`session_anchor_offsets`): gold opens Sunday 18:00 New York time and pauses
daily 17:00–18:00 New York time. For every week we find the offset that puts the week
open and each daily pause at those New York times. A week is "clear" with at least 3
events that all agree.

| Check | Result |
|---|---|
| Weeks from 2015-06-28 | 598, of which 595 clear |
| Rule that fits every clear week | only one: EU DST, base +2 |
| Weeks that disagree with the rule | 0 |
| Fixed offset, or US DST rule | rejected (fail in the 2–3 weeks a year when US and EU clocks differ) |
| Example (regression fixture) | 17–23 Mar 2024 (US already on summer time, EU not): offset +2; from 31 Mar: +3 |
| Live tick vs PC clock | **not available**: market closed (weekend). To do when open: `python -m ai_trader data mt5-tick --symbol GOLD` |

Why "medium": the method assumes gold's New York session times. A second, independent
check (Dukascopy UTC bars, `weekly_lags`) is built and tested but not run, because we
have no Dukascopy files.

Not proven, so **not used**: bars before 2015-06-28. Before mid-2015 the H1 data has no
daily pause to check, and the one clear week in 2014 (26 Oct–1 Nov 2014) shows +3 where
the EU rule says +2.

## 5. Proven snapshots (UTC times added)

| TF | Rows | First UTC | Last UTC | Gaps (kind: count) | Hard errors | Spread ≤ 0 |
|---|---|---|---|---|---|---|
| H1 | 67,639 | 2015-06-28 22:00 | 2026-12-11 20:00 | daily_break 2294, weekend 573, holiday 21, missing 65 | 0 | 20 |
| H4 | 17,676 | 2015-06-28 21:00 | 2026-12-11 14:00 | weekend 573, holiday 21, missing 45 | 0 | 14 |
| D1 | 2,957 | 2015-06-28 21:00 | 2026-12-09 22:00 | not classified | 0 | 9 |

H1 per year: 2015 (half) 3,040; 2016–2025 between 5,876 and 5,928; 2026 5,607.
No duplicates, no unsorted rows, no impossible prices, no stale runs.
"missing" gaps are mostly US holiday early closes (Good Friday, 4 July, Thanksgiving,
Labor Day, Memorial Day, Presidents Day). They are masked (`gap_before`) and never filled.
The gap list per snapshot is in its `gaps.json`.

## 6. Spread

H1 bar spread, 2015-06-28 to 2026-12-11 (points; 1 point = 0.01 USD per ounce):
median 30, mean 31.7, 75% 36, max 397. By UTC hour the median is 30 everywhere except
22:00–23:00 UTC (32). Per cell (weekday × hour) the median of the 95th percentile is 40.
Profile file: `reports/m1/spread_profile_mt5_xm_GOLD.csv` (on the PC).

**Important:** the MT5 bar `spread` field is the **lowest** spread of that hour. Checked
against 1,967,912 ticks (7–11 Dec 2026 raw): bar field = tick minimum in 115 of 115 hours.
The mean tick spread was 1.12 × the bar field (bar median 49, tick mean median 54.9).
So the simulator (M2) must not use the bar field as the cost. Proposal: cost = bar spread
× 1.12 at least, plus a stress margin (plan §9.6).

## 7. Is Dukascopy needed?

Recommendation: **not now.** XM gives 11.5 proven years of real H1 (mid-2015 to today):
quiet years, 2020, the 2022 rate hikes and 2024–2026. That is enough for M2–M4.
Dukascopy would add (a) a strong second time check and (b) 2003–2015 history. We can add
it later by hand download; the importer is ready.

## 8. Commands used

```
python -m ai_trader data mt5-extract
python -m ai_trader data tz-proof --symbol GOLD --start 2015-06-28
python -m ai_trader data spread-profile --symbol GOLD
python -m ai_trader data mt5-tick-spread --symbol GOLD --start 2026-12-07 --end 2026-12-12
```
