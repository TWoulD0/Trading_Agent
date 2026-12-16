# Decisions, assumptions and risks

Newest first. Local threads do not load project memory, so every decision goes here.

## 2026-12-16 — M5h: gold on small charts, M1 / M5 / M15 / M30 (local thread, Windows PC)

Owner request (2026-12-16 00:45 UTC): "you say that gold pass the 0.7 how about test small time charts 1 min and 5 min and 15 min and 30 min and see if better and pass, if he pass give him new data that he never saw just one year or half of year is good".

Correction first: gold did **not** pass. The 0.79 (D-152) was over the old 0.7 mark, but with 5 trades, 33% profitable folds, worse than buy-and-hold in walk-forward, and the mark for that number of trials was 1.0.

### Decisions
**D-154 to D-157 were written and committed before any result on small charts.**
- **D-154 Data.** XM bars M30, M15, M5, M1 for GOLD, read-only, from the first day of the proven H1 data to the last VALIDATION day (2024-08-26). M1 comes in 60-day pieces (one request gives at most 1,000,000 bars). UTC times use the server clock rule proven on H1 (D-021), checked: the small bars added up to hours must equal the H1 bars in ≥ 99% of hours. **Bars of the sealed period are not downloaded.** The code refuses bars after VALIDATION. Already seen of the later period: only the median bar size and the median spread per year for M1 (2024–2026), from the history check. No prices, no rule results.
- **D-155 Rules and number of trials.** Nothing new is tuned: the same 24 managed setups (plan hash `a24c9d9773919e4b`) and the same 558 patterns as on H1. Stops, holds and levels are counted in bars of the small chart; the big trend stays H4. Per chart: 24 managed trials, and at most the best **5** patterns that pass the TRAIN scan. At most 4 × 29 = **116 trials** (kinds `m5h_managed`, `m5h_pattern`; the code refuses more). The owner asked for the test but gave no number; 116 is my choice and it goes further over the old 300 budget. Same days for TRAIN, VALIDATION and the 12 folds as H1. Same costs as H1 (bar spread × 1.12 with the hourly floor, 5 points slippage per fill) and the overnight fee as a share of the price (D-151).
- **D-156 Screen.** All needed on VALIDATION: Sharpe ≥ the floor for the total trial count (1.0 up to 600 trials, 1.1 up to 700), Sharpe ≥ the best active H1 benchmark (0.51), net > 0, net > 0 with the G6 cost stress, ≥ 100 trades, DSR ≥ 0.95 over **all** trials. Then the walk-forward: Sharpe > 0 and > buy-and-hold, ≥ 60% profitable folds. The DSR also needs the spread of the trials' Sharpes; it is taken from the 546 trials **before** M5h. Reason: costs alone can give small charts Sharpes like −20, and this would push every DSR to 0. The stricter number with all trials is reported too. A setup that loses money on VALIDATION has failed, so its stress, TRAIN and fold runs are skipped.
- **D-157 The one final test.** Only if something passes **everything** in D-156. Then the one with the highest DSR (only one) is run **once** on the newest year, 2025-12-11 to 2026-12-11, with unchanged rules. It passes only if: net > 0, net > 0 with the G6 stress, Sharpe ≥ the same floor, max drawdown ≤ 10%, ≥ 100 trades. The owner's message above is the approval for this one case. If nothing passes, the sealed data stays closed. M8 still needs its own written approval.

- **D-158 Result: NO EDGE FOUND on all four charts.** 96 trials (546 → **642**, floor 1.1). **0 of 96** setups made money on VALIDATION and **0 of 2,232** patterns (558 per chart) passed the TRAIN scan, so no pattern went to VALIDATION and 20 of the 116 trials stay unused. Every DSR is 0.000. The final test (D-157) was not run; the sealed data was not downloaded. Data check: hours from the small bars equal H1 in 100% of 54,087 hours, on every chart.

| Chart | Cost of one trade, share of a normal bar move (ATR 14) | Best setup | Best Sharpe | Best net result (start 10,000 USD) | Worst net result |
|---|---:|---|---:|---:|---:|
| M30 | 14% | trend_pullback / plain | −0.15 | −238 USD | −2,967 USD |
| M15 | 20% | trend_pullback / plain | −0.58 | −900 USD | −4,799 USD |
| M5 | 38% | trend_pullback / plain | −2.89 | −3,581 USD | −8,165 USD |
| M1 | 96% | sr_bounce / ladder_tp3 (by Sharpe) | −4.34 | −8,167 USD (another setup) | −8,385 USD |

  - The smaller the chart, the worse the result. Without costs the average setup is about zero (net + costs: +385, +572, −105, −133 USD for M30, M15, M5, M1), so the rules have no real signal there and the costs decide.
  - On M1 the losses stop near −84% only because the account is then too small for the smallest lot at 0.25% risk.
- **D-159 Recommendation (the owner decides): stop testing small charts with price-only rules.** 642 trials now; the next test needs new information, not another chart of the same price. The proposal stays a news-times test (D-153) with its own plan and budget.

### Risks / known limits
- R-076 On small charts the bar's high and low order is still unknown; the simulator takes the worse case (D-134). Fast minutes can have more slippage than 5 points, so real results would be worse, not better.
- R-078 The 96 small-chart trials have very negative Sharpes. Later work that takes the Sharpe spread from **all** trials gets a DSR near 0 for everything. Use the same rule as D-156 (spread from the trials without `m5h_*`, count from all) and fix it before the results.
- R-077 Minutes without a price are missing in the XM data. The simulator treats this as a hole and does not enter there. This skips a few trades, mostly in quiet hours.

## 2026-12-16 — M5g: overnight fee fixed, slow rules tested again (local thread, Windows PC)

Owner OK (2026-12-16 00:09 UTC): "go ahead", in answer to the request to fix the overnight fee and run the 48 slow-rule tests (D-150). The owner also wants to **keep the PC clock as it is** (2 hours fast). So: never use the PC clock as true UTC for the live tick offset check; compare with an internet time header and pass `--tick-offset`.

### Decisions
- **D-151 Swap as a constant share of the price, and the pre-registered re-test (written and committed before any result).**
  - Model: swap per night = today's points × close of the last bar before midnight ÷ reference price. The reference is the last close of the snapshot (the specs were read within days of it); it only scales a cost. Same for long and short. It is **optional** (`swap_ref_price`), so all old results and saved models can still be reproduced exactly.
  - Still not exact: today's **percentage** (gold 7.3% a year, US indices 6.9%, silver 10.8% for longs) is used for all years. Interest rates were lower in 2015–2021, so old years are still a little too expensive for longs. Kept on purpose: it is what the demo account would pay today, and choosing lower rates would be a guess in our favor.
  - Test: the 12 rules of D-111, unchanged, on GOLD, SILVER, US500Cash and US100Cash, same snapshots and splits = **48 trials** (kind `benchmark_slow_pct`, the code refuses more). Command: `eval slow --swap-pct --symbol <SYMBOL>`; reports in `reports/slow-pct/`.
  - Screen: all D-111 checks, plus two stricter ones because of the many trials: Sharpe ≥ the G2 floor for the logged count (**1.0** at 501–600 trials) and Deflated Sharpe Ratio ≥ 0.95 over all trials. The D-111 pass mark of 0.7 alone would be too easy now.
  - Sealed tests stay closed. If a rule passes, the next step is an owner decision, not a sealed test.

- **D-152 Result: NO EDGE FOUND.** All 48 trials ran without errors; trials 498 → **546**. No rule family passes on any market. None would pass the old D-111 screen (0.7, no DSR) either. Every DSR is 0.000. Sealed tests not used.

| Market | Best rule by VALIDATION Sharpe | VALIDATION Sharpe, old fee → new fee | Walk-forward Sharpe (new) | Buy-and-hold D1, VALIDATION / walk-forward (new) | Why it fails |
|---|---|---|---:|---|---|
| GOLD | D1 Donchian 55 (5 trades) | 0.58 → 0.79 | 0.09 | 0.47 / 0.18 | worse than buy-and-hold in walk-forward, 33% profitable folds, floor 1.0, DSR |
| SILVER | D1 momentum 120 (29 trades) | −0.31 → −0.19 | −0.22 | 0.18 / −0.05 | loses money |
| US500Cash | D1 momentum 250 (11 trades) | 0.29 → 0.46 | 0.07 | 1.06 / 0.41 | worse than buy-and-hold, 55% profitable folds, floor, DSR |
| US100Cash | D1 momentum 250 (8 trades) | 0.57 → 0.73 | 0.30 | 1.07 / 0.59 | worse than buy-and-hold, floor, DSR |

  - The fee fix mattered (D-149 was right): almost every result got better, and buy-and-hold on US500 and US100 is now slightly positive on TRAIN (Sharpe 0.07 and 0.21–0.25). It did not change any conclusion.
  - On the two US indices **no rule passed the buy-and-hold check**: the family winners all did worse in walk-forward than simply holding. The profit there is the market going up, not the rules. Buy-and-hold is a control, not a finalist; its Sharpe on TRAIN was near zero.
- **D-153 Recommendation (the owner decides): stop testing price-only rules on hourly to daily bars.** Six markets, 546 trials and 558 patterns per market gave the same answer. Each further try raises the bar and makes a lucky winner more likely. The only test that would be really new needs **new information** (for example news times, or 5- and 15-minute bars), with its own plan and budget fixed first. Shorter bars make the cost problem bigger, so the chance is small.

### Risks / known limits
- R-073 Today's swap percentage is still used for all years (D-151), so old years stay a little pessimistic for longs.
- R-074 The managed rules (M5e, M5f) were not run again with the new fee. They hold at most 5 days, and their longs in old years were also charged too much. All 96 runs (24 on each of GOLD, EURUSD, US100Cash, OILCash) lost on TRAIN.
- R-075 Slow rules make few trades (5–90 here for most), so each Sharpe is uncertain.

## 2026-12-16 — M5f: the same tests on other markets (local thread, Windows PC)

The coordinator offered three options and recommended "same tests on other markets". The owner answered (2026-12-15 23:37 UTC): "we need to find the edge, i don't care how but we need to find out". The owner did not name an option; the coordinator chose this one. Order of work: EUR/USD first (data already on disk), then silver, US indices and oil (these need new read-only MT5 downloads, D-101).

### Decisions
- **D-141 Pre-registered plan for other markets (written and committed before any M5f result).** No new rules: only the existing, fixed tools, unchanged, on each market's own H1 snapshot:
  1. `patterns run`: library hash `cd691534f790a70b`, TRAIN scan first (no trials), at most 10 candidates to VALIDATION.
  2. `eval managed`: plan hash `a24c9d9773919e4b`, 24 trials.
  3. `eval slow`: the 12 rules of D-111, 12 trials, the D-111 screen. It was written for gold; the rules are used without any change.
  4. `eval benchmarks` (11 trials) where it has not run yet (EUR/USD has it, D-108).
  Splits, folds, costs (each symbol's own measured uplift), risk and screens are those of `RESEARCH_PROTOCOL.md`, D-111, D-124..D-126 and D-137. No PPO training. **The sealed test of every market stays closed.**
- **D-142 Trials.** At most 57 per market (11 + 12 + 24 + 10). The managed trials are kind `m5e_managed`, so they use the M5e budget of 100 that the owner approved (D-132): 24 are used, so it fits three more markets. The benchmark, slow and pattern trials go over the old 300 budget. The owner did not approve a number for these; the basis is the owner's message above. Nothing is made easier by the new markets: all trials go to the same `reports/trials.jsonl`, the Deflated Sharpe Ratio counts **all** trials of **all** markets, and the G2 Sharpe floor rises with the total (§8: 0.8 to 400 trials, 0.9 to 500, 1.0 to 600). The pattern finder still refuses VALIDATION above 300 trials; that check is not changed here.
- **D-143 How to read several markets together.** Testing more markets gives luck more chances. One market that passes is a candidate, not an edge: it still needs its walk-forward checks and then the owner's decision on its sealed test.

- **D-144 Result on EUR/USD: NO EDGE FOUND (PC run 2026-12-16 UTC).** Stored snapshot `20261214T004126Z` (data id `ca12084cf7dcc491`, 71,174 H1 bars), no MT5 connection, sealed test not used. Trials 322 → 358 (managed 24, slow 12, patterns 0); M5e budget 48 of 100.
  - Patterns: 0 of 558 candidates passed the TRAIN scan; 21 were positive after costs. Best: `prevday_break_up_asia|short|h24`, t = 1.75, only 269 trades. Nothing went to VALIDATION.
  - Managed rules: 0 of 24 passed. 1 of 24 made money on VALIDATION (`failed_breakout|swing_ladder`: +198 USD, Sharpe 0.22, 436 trades); it lost 2,861 USD on TRAIN and 680 USD in the G6 cost stress, DSR 0.000. **All 24 lost on TRAIN, and all 24 have a negative walk-forward Sharpe.**
  - Slow rules: no family shows promise. Best VALIDATION Sharpe 0.24 (D1 momentum 250, 12 trades; walk-forward 0.14, 58% profitable folds); the screen needs 0.7 and 60%.
  - Cost spread / ATR(14) on VALIDATION: H1 15.9%, H4 7.4%, D1 2.7%. On H1 the spread is about twice the gold share, and the managed results are clearly worse than on gold.
- **D-145 Four new markets, read-only (written before any strategy result on them).** The owner opened MT5 and added the symbols (2026-12-15 23:42 UTC). XM demo `SILVER`, `US500Cash`, `US100Cash`, `OILCash`; H1/H4/D1 bars and one week of ticks, datasets now 29 MB.
  - Hours: all four open Sunday 18:00 New York, close Friday 17:00, daily break 17:00–18:00, like gold (new session name `cash_cfd` for indices and oil).
  - Swap: indices and oil use MT5 swap mode 3 (money per lot in the margin currency). It is turned into the same money in points, USD only; triple day is Friday. OILCash swap is 0.
  - MT5 cross-check passed 8/8 for all four. The index check first failed 3 of 8 margins: the gold test cases use lots down to 0.01, and MT5 rounds margins of 0.20 USD to cents. Index cases now use lots XM allows (0.1 and up); the tolerance is unchanged.
  - Clock: rule from GOLD, checked with the week-open and daily-break anchors: PROVEN for all (SILVER 593 of 593 weeks; US500 542 of 543; US100 543 of 544; OIL 525 of 547; every disagreement is in a US/EU DST mismatch week). **The PC clock was 2 hours fast during this work** (PC 01:52:50 UTC, an internet time header 23:52:51 UTC), so the live tick check first said offset 0. Against the internet time it is +2, the same as the rule; `--tick-offset 2` was passed by hand for this reason. Snapshot names and report times from this session are therefore 2 hours ahead. Bar times come from the broker and are not affected.
  - Start of the hourly history: silver 2015-06-28 (as gold), indices 2016-06-06, oil 2016-02-22 (raw dates).

| Market | Snapshot | Data id | TRAIN | VALIDATION | Sealed test from | Spread / ATR, TRAIN | With slippage |
|---|---|---|---|---|---|---:|---:|
| SILVER | `20261216T015402Z` | `68e752b17a085de2` | 2015-07-27..2022-05-10 | 2022-05-25..2024-08-27 | 2024-09-11 | 66% | 81% |
| US500Cash | `20261216T015406Z` | `c80d9a2cc45ebb43` | 2016-07-04..2022-09-23 | 2022-10-10..2024-11-04 | 2024-11-19 | 12% | 18% |
| US100Cash | `20261216T015411Z` | `33cadc07020f31ae` | 2016-07-04..2022-09-23 | 2022-10-10..2024-11-04 | 2024-11-19 | 11% | 16% |
| OILCash | `20261216T015415Z` | `337fff7fee5ee486` | 2016-03-19..2022-07-29 | 2022-08-15..2024-10-07 | 2024-10-22 | 11% | 45% |
| (GOLD) | | | | | | 12% | 16% |

- **D-146 Costs.** Spread uplift from ticks 2026-12-07..12, rounded up: SILVER 1.17 (measured 1.163), US500 1.01 (1.000), US100 1.01 (1.002), OIL 1.08 (1.071). Slippage stays at 5 points for silver and oil. For the indices 5 points is almost nothing next to the spread (80 and 290 points), so it is raised to 20 (US500) and 60 (US100), and the G6 extra slippage grows in the same ratio. This only makes costs higher. GOLD and EURUSD are unchanged.
- **D-147 Which tests on which market (chosen from costs only).** Correction to D-142: the M5e budget has 52 trials left after EUR/USD, so `eval managed` fits **two** more markets, not three. They are the index and the non-index market with the lowest cost share with slippage: **US100Cash** (16%) and **OILCash** (45%). US500 is left out of `eval managed` because it moves almost like US100. All four markets get `eval benchmarks`, `patterns run` and `eval slow`. Planned new trials: 44 + 48 + 48 = 140, total about 498.
- **D-148 Result on silver, US500, US100 and oil: NO EDGE FOUND (PC run, 2026-12-16 UTC by the fast PC clock).** 12 runs + 2 managed runs, all finished without errors. Trials 358 → **498** in total; M5e budget **96 of 100**. Sealed tests not used.

| Market | Patterns passing the TRAIN scan (of 558) | Best active benchmark, VALIDATION Sharpe / walk-forward | Slow rules with promise | Managed rules passing (of 24) |
|---|---|---|---|---|
| SILVER | 0 (1 positive after costs) | breakout 0.14 / −0.55 | none | not run (D-147) |
| US500Cash | 0 (13 positive) | trend 0.17 / −0.04 | none | not run (D-147) |
| US100Cash | 0 (18 positive) | breakout 0.04 / −0.32 | none | 0 |
| OILCash | 0 (2 positive) | trend −0.51 / −0.67 | none | 0 |

  - Best setup of all: US100 `reversal|ladder`: +1,552 USD on 10,000, Sharpe 1.49, 330 trades, G6 stress +929 USD. It fails: DSR 0.011 (needs 0.95), walk-forward Sharpe 0.11 with 45% profitable folds (needs 60%), and on TRAIN it **lost** 2,999 USD (Sharpe −1.42). One good period after about 500 tries is what luck looks like.
  - US100 managed: 10 of 24 positive on VALIDATION, 9 of 24 in walk-forward, **0 of 24 on TRAIN**. Oil managed: 0 of 24 positive anywhere.
  - Buy-and-hold of the indices had VALIDATION Sharpe 0.81–0.87, because the US market rose 58% (US500) and 83% (US100) in that period. It is a control, not an edge; its walk-forward Sharpe is −0.10 to 0.27.
- **D-149 Problem found: the overnight fee is too high for old years.** The simulator charges today's swap in fixed points for all years (A-007, R-050). Prices were much lower then, so the same points are a much bigger share: US100 long swap is 6.9% a year of today's price but 39.9% at the start of TRAIN (US500 6.9% / 22.7%, silver 10.8% / 31.4%, gold 7.3% / 24.9%; EUR/USD is fine). So TRAIN and early walk-forward results of trades held overnight are too pessimistic for longs (and too generous for shorts), also in the earlier gold work.
  - Checked after the runs, on **TRAIN only, no trials**: the pattern scan again with swap as a constant % of price, and with no swap at all. **Still 0 of 558 pass on all six markets**, so the pattern result stands. The slow rules (days to weeks) and the managed rules (up to 5 days) were **not** re-checked; their results are less certain, the slow rules most of all.
- **D-150 Recommendation (the owner decides).** Fix the swap model (constant % of price) and run only the slow rules again on gold, silver, US500 and US100: 4 × 12 = 48 new trials. It changes the frozen cost model and goes further over the old trial budget, so it needs an owner OK first. More variants of the hourly rules are not recommended.

### Risks / known limits
- R-070 US500 and silver did not get the managed rules (budget, D-147). Crypto and single stocks are not tested.
- R-071 OILCash has no bar spread before 2023-03, so most of its TRAIN costs use the median spread profile of later years (3 points). Real old spreads may have been higher. Its slippage of 5 points is more than the spread, so total costs are still high.
- R-072 Swap and spread facts are those of December 2026, used for all years (like A-007). The zero swap of OILCash may hide roll costs inside the price.

## 2026-12-15 — M5e: real-data result (local thread)

Read-only run on the stored gold snapshot `20261213T001947Z` (data id `b1e403b4ca8a3ac8`, 67,639 H1 bars). No MT5 connection, no PyTorch training, sealed test not used.

### Decisions
- **D-139 Result: NO EDGE FOUND (M5e, PC run 2026-12-15 UTC, 70 seconds).** All 24 pre-registered setups (plan hash `a24c9d9773919e4b`) ran; **none passed the VALIDATION screen**, so there is no finalist. Trials: 298 → 322 in total, **24 of 100** of the M5e budget. Report: `reports/m5e/GOLD/20261213T001947Z/managed_report.{json,md}` (local only).
  - Best setup: `trend_pullback|plain`: +1,037 USD on 10,000, Sharpe 0.78 (needs 0.8), 210 trades, G6 stress +594 USD, but DSR 0.025 (needs 0.95). Walk-forward Sharpe 0.29, 58% profitable folds (needs 60%). On TRAIN it **lost** 1,569 USD (Sharpe −0.49).
  - 10 of 24 setups made money on VALIDATION, **0 of 24 on TRAIN**. Only 2 of 24 have a positive walk-forward Sharpe, only 1 survives the G6 cost stress, and no setup passes all three walk-forward checks.
  - The vote team (the owner's "swarm") did not help: best +296 USD, Sharpe 0.20, walk-forward −0.61.
  - Stop management did not create an edge. Median over the 6 entries (VALIDATION Sharpe / walk-forward Sharpe): plain −0.03 / −0.48, ladder 0.13 / −0.54, ladder + TP 3R −0.30 / −0.99, swing stop + ladder −0.46 / −0.55.
- **D-140 Recommendation: do not spend the other 76 M5e trials on variants of these rules, and do not build the agent that sets its own stop.** That agent was planned only if the fixed rules showed something (M5e plan), and they did not. The owner decides.

### Risks / known limits
- R-068 "Avg R" in the report is price result only; it does not include the overnight swap. So a setup can show a positive average R and still lose money (for example `sr_bounce|plain`: +0.05 R, −263 USD). Net USD and Sharpe include all costs and decide the screen.
- R-069 Small display bugs, no effect on the result: in `managed_report.json` some yes/no checks of the `swing_ladder` setups are saved as the text "True"/"False" instead of true/false (the screen itself is calculated before saving). The dashboard's search table says "trials used 322 of 300", because it counts the M5e trials against the old budget.

## 2026-12-15 — M5e: trade management + market structure (cloud thread)

The owner wrote (2026-12-15): the agents never set a stop loss or take profit; "if the chart go 1RR i put my SL in 0 ... and if go to 2RR i put SL in 1RR", and the agents must also know up/down trend, reversal, support and resistance, breakout and failed breakout. Later: "many agents trading together and voting" (the coordinator proposed one vote team of different rules, fixed in advance; owner: "ok"), and see SL, TP and support/resistance on the dashboard. No MT5, no order code, no real-data run in the cloud, no sealed test. Lessons from all earlier experiments: `docs/LESSONS.md`.

### Decisions
- **D-132 New trial budget for M5e (owner decision, 2026-12-15 23:05 UTC, decision card "Yes: 100 trials, strict checks").** M5e gets its own budget of **100 trials** (log entries of kind `m5e_*` in the shared `reports/trials.jsonl`). The frozen protocol is otherwise unchanged: the **Deflated Sharpe Ratio counts every logged trial** (old and new, about 320+), and the G2 Sharpe floor follows `RESEARCH_PROTOCOL` §8 for the total count (**0.8** from 301 to 400 trials). The sealed test stays closed; opening it needs a new owner decision. `evaluation/managed_report.py` refuses to run when the new trials would go over the M5e budget.
- **D-133 Trade management in the simulator.** `TradeManagement` (`environments/simulator.py`), plain code outside any model: stop loss at `sl_atr` × ATR(14) or behind the latest confirmed swing (`sl_mode="swing"`, 0.2 × ATR beyond it, clamped to 0.5–3 × ATR); this distance is **1R**, and the position is sized so 1R loses 0.25% of equity (the exposure and margin caps still apply). Optional take profit at `tp_r` × R. Optional stepped stop ("ladder"): when the best price since entry reaches start + k × step R, the stop moves to that level − lag R (defaults: 1R → 0R, 2R → 1R, 3R → 2R …), only forward. Optional `max_hold_bars`. `exit_on_signal=False` means the rule only decides entries. After a stop, take profit or time exit, the same side is not entered again until the signal has changed (`reenter_same_side=False`). Without `TradeManagement` the simulator is unchanged (all earlier tests pass unchanged).
- **D-134 Worst case inside an H1 bar (honest fills).** H1 bars do not say whether the high or the low came first, and no lower-timeframe data is stored. So: the stop is checked **before** the take profit (a bar that touches both is a loss); a stop move earned by a bar's high (long) / low (short) works only from the **next** bar (the earning bar can still hit the old stop); a gap through the stop fills at the open (worse); a gap through the take profit fills at the take-profit price (never better). Longs exit at the bid, shorts at the ask (bar spread), plus slippage on every fill. This can make results slightly too pessimistic, never too optimistic. Tests: `tests/unit/test_trade_management.py`.
- **D-135 Market-structure inputs (`features/structure.py`, group `structure`, 15 inputs).** Built only on confirmed swings (the approved SMC swing rule, k = 3; known k bars later; no repainting). Trend: last two swing highs and lows both higher = up, both lower = down, else none. Reversal: the trend becomes up after the last non-zero trend was down (and mirror). Support/resistance: every confirmed swing is a level; a swing within 0.5 × ATR of a level is a new touch (level = mean of touches); levels expire 1,000 bars after their last touch; at most 60. Nearest level above the close = resistance, below = support. Breakout: the nearest level at the previous close has ≥ 2 touches and the close goes more than 0.25 × ATR through it. Failed breakout: a close back through the broken level within 6 bars. Support/resistance touch: the level has ≥ 2 touches, the bar reaches within 0.25 × ATR and closes back on the right side. Also the H4 trend of the last complete H4 bar. The group is in the input library but **not** in `V1_INPUTS`, so earlier agents and their list hashes do not change. Every input is in the future-data tests.
- **D-136 Pre-registered M5e plan (fixed before any real-data result).** `benchmarks/managed.py`, plan v1, hash `a24c9d9773919e4b`: 6 entry rules × 4 management styles = **24 setups = 24 trials** (kind `m5e_managed`). Entries: `trend_pullback` (H1 and H4 trend up + support touch; mirror), `breakout` (breakout not against the H4 trend), `failed_breakout` (fade it), `reversal`, `sr_bounce` (support/resistance touch, no trend filter), and `vote_team` (the owner's "swarm": the 5 rules vote; a rule votes for 3 bars after its signal; enter when 2 or more agree). Managements: `plain` (stop 1.5 ATR, no move, close after 48 bars: the control), `ladder` (the owner's ladder, close after 120 bars), `ladder_tp3` (ladder + take profit 3R), `swing_ladder` (stop behind the swing, then the ladder). All: the rule only enters; same simulator, costs (spread × uplift + profile floor, 5 points slippage, swap), 10,000 USD, 0.25% risk.
- **D-137 Screen, walk-forward, outputs.** Every setup runs on VALIDATION and is logged before any screen. Screen (the same bar as D-117/D-125): Sharpe ≥ G2 floor for the logged trial count and ≥ the best active benchmark; net > 0; G6 stress net > 0; ≥ 100 trades; DSR ≥ 0.95 with every logged trial. Walk-forward (12 folds, fixed rules, adds no trials): Sharpe of all folds > 0 and > buy-and-hold (G3), ≥ 60% profitable folds (G7). Pass both = **finalist**; the sealed test stays closed. The report also shows what the management did (exit reasons, average R, win rate, share of trades that reached break-even) and a "does management help?" table (median per management style). Command: `python -m ai_trader eval managed --symbol GOLD` (PC, minutes, no PyTorch; needs the M3 benchmark report of the same snapshot) → `reports/m5e/<SYMBOL>/<snapshot>/managed_report.{json,md}`. `--plan` prints the plan; `--fixture` is a smoke run with its own trial log.
- **D-138 Dashboard replay of each setup.** The report writes live-viewer files for every setup's VALIDATION run to `artifacts/m5e/<SYMBOL>/<snapshot>/<setup>/live/`. `python -m ai_trader dashboard --live --runs artifacts/m5e` shows them: candles, entries and exits, the **stop loss as a red dashed step line** (each move of the ladder), the **take profit as a green dashed line**, and **support (teal) and resistance (purple)** levels as they were known at each bar. Hover a trade: first and last stop, take profit, result in R. The trade table adds First SL, Last SL, TP and R. Still read-only, local only, no buttons that act (the page safety tests pass).

### Risks / known limits
- R-062 The worst-case rule inside a bar can turn a real winner into a loss when one H1 bar touches both the stop and the target. Lower-timeframe (M1/M5) data would remove this; it is not stored and needs a local thread (MT5 read-only or Dukascopy) and an owner OK.
- R-063 The structure rules are one fixed definition (swing k = 3, merge 0.5 ATR, breakout margin 0.25 ATR, ...). Other definitions may behave differently; each new version is a new set of trials.
- R-064 On random prices the breakout and touch events are frequent (about 14% and 28% of bars on a synthetic walk), because nearby levels are crossed often. The rules only enter when flat, so trades are fewer, but the definitions are not "rare event" filters.
- R-065 VALIDATION has now been looked at by about 320 trials. Even a pass on VALIDATION and walk-forward is weaker evidence than it was at M4; the sealed test is the only clean data left.
- R-066 Tested in the cloud on synthetic bars and the small XM fixture only. The real-data run is for the owner's PC.
- R-067 `CLAUDE.md` "Commands" does not list `eval managed` yet; the owner edits that file (proposed in the PR).

## 2026-12-15 — M5c: automatic edge search result

### Decisions
- **D-130 Result: NO EDGE FOUND (automatic search, PC run 2026-12-14 18:45 UTC to 2026-12-16 00:13 PC time).** The search stopped by itself at the trial budget (298 of 300 trials; the next setup needs 6), with no errors. **40 of the 141 planned setups** were run (240 trials). **No setup passed the screen**, so none reached the walk-forward test and there is no finalist. The sealed test was not used.
  - All 40 failed the Deflated Sharpe check (needs 0.95; best 0.17).
  - 39 of 40 had fewer than 100 validation trades; the only one above (setup 010, 126 trades) had Sharpe 0.07.
  - 32 of 40 had a team validation Sharpe below 0.70. Top 5 by team Sharpe: 040 (1.32, +264 USD, 37 trades), 027 (1.22, +106, 28), 021 (1.20, +265, 48), 038 (1.18, +65, 5), 013 (1.04, +103, 8). They passed Sharpe, benchmark, profit and G6 stress, and failed trades and DSR: high Sharpe on very few trades, which is what luck looks like after many tries.
  - Interruptions: the PC was shut down once (2026-12-15 01:29); the search resumed from its state; repeated trials counted once.
- **D-131 Recommendation: do not raise the trial budget to run the other 101 setups.** More tries of the same kind make a lucky winner more likely, not a real one. Only 2 trials remain; any new experiment needs an owner decision on the budget first (RESEARCH_PROTOCOL §8).
- Note: the M5c dashboard decisions recorded as D-122 and D-123 (search overview, agent report cards) share their numbers with M5d's D-122 and D-123; read each by its section.

## 2026-12-14 — M5d: chart pattern finder (cloud thread)

The owner wrote (2026-12-14): make the agent "read the chart again and again and find things that really need to tests and then make agent enter the trades from what we notice". The coordinator proposed: find patterns on TRAIN, test them on VALIDATION after XM costs with the same strict rules, trade only what passes. The owner answered "ok", and approved running it in parallel with the M5c search. No MT5, no order code, no real-data run in the cloud, no sealed test.

### Decisions
- **D-122 Pre-registered pattern library (fixed before any result).** `src/ai_trader/benchmarks/patterns.py`, version 1, hash `cd691534f790a70b`. 93 conditions, each known at the close of bar *t*: close hour UTC 0–23 (24); New York weekday × session Asia/London/NY (15); close-to-close move over 1, 4, 24 bars ≥ +1.5 / +3 or ≤ −1.5 / −3 ATR(14) (12); 4-bar move ±1.5 ATR inside each session (6); the 8 approved SMC events (bullish/bearish sweep, new FVG, BOS, CHoCH; D-050 rules, confirmed swings only) × H4 structure any/up/down (24); close breaks the previous trading day's high/low, any time or per session (8); quiet market (ATR14/ATR100 < 0.75) breaks the last 24 bars' high/low (2); weekend gap ≥ 0.5 ATR up/down (2). Each condition × long/short × hold 4/12/24 bars = **558 candidates**. Trade rule: enter on the signal when no trade of this candidate is open, go flat after the hold, ignore signals during a trade, no re-entry after an emergency stop. Same simulator, 10,000 USD, 0.25% risk, 3 × ATR stop.
- **D-123 What counts as a trial.** The TRAIN scan never looks at VALIDATION, so scanning adds no trial; the many TRAIN looks are handled by the Benjamini-Hochberg correction over all 558 candidates (D-124). Each candidate tested on VALIDATION is **one trial** (`kind = "pattern"`) in the shared `reports/trials.jsonl`, the same log and budget as M4–M5c and the running search. The protocol is not changed.
- **D-124 TRAIN scan (step 1).** Per candidate: its non-overlapping trades on TRAIN, result per trade = close-to-close move in its direction − cost spread of the entry fill (uplift + profile floor) − 5 points slippage on both fills + overnight swap (simulator days, triple Wednesday), in ATR(14) units. Kept only if: ≥ 300 trades (VALIDATION and the sealed test are each about a third of TRAIN → about 100 trades, G5); one-sided t-test discovery at **Benjamini-Hochberg FDR 5% over all 558** (too few trades = p 1); mean > 0 in each of 3 equal parts of TRAIN. Near-copies (entry rows Jaccard > 0.5) removed, higher t stays. The best **10** by t go to VALIDATION. The emergency stop is not in the scan (the simulator has it).
- **D-125 VALIDATION test (step 2).** First the budget: if the new trials would take the log over 300, stop before any VALIDATION run and ask the owner. Then each of the 10 runs in the simulator on VALIDATION with realistic costs. Screen, all needed (the same bar as the search, D-117): Sharpe ≥ G2 floor for the trial count and ≥ best active benchmark (M3 report of the same snapshot); net > 0; G6 stress net > 0; ≥ 100 trades; Deflated Sharpe Ratio ≥ 0.95 with every logged trial.
- **D-126 Walk-forward of the method (step 3).** Only if a candidate passes the screen. The early folds lie inside TRAIN, where the patterns were found, so a fixed pattern's fold results would be in-sample. Instead the **method** is checked: on each of the 12 folds the same scan runs on the fold's train window (trade minimum scaled to its length) and its best candidate trades the fold's validation window; no candidate = flat fold. Pass: walk-forward Sharpe > 0 and > buy-and-hold (G3), ≥ 60% profitable folds (G7). Adds no trials. Candidates that pass both are **finalists**; their rules go to `pattern_rules.json` ("simple rule strategies"). The sealed test needs a new owner decision.
- **D-127 Command and outputs.** `python -m ai_trader patterns run --symbol GOLD` (PC, minutes, no PyTorch; needs the M3 benchmark report of the same snapshot) writes `reports/patterns/<SYMBOL>/<snapshot>/patterns_report.{json,md}` (+ `pattern_rules.json` for finalists). `patterns list` prints the library. `--fixture` uses its own trial log and tiny thresholds (smoke run, not research).

- **D-128 First PC run and a fix (2026-12-14).** `patterns run --symbol GOLD` on the PC (data `20261213T001947Z`, 67,639 H1 bars): **no candidate survived the TRAIN scan → NO EDGE FOUND**, nothing reached VALIDATION, trials stayed at 91. Only 16 of 558 candidates were positive after costs. Best: `hour=22|long|h4` (590 trades, +0.136 ATR per trade, t = 3.11, all 3 parts positive), which failed only the BH check (p = 0.0009 is not small enough among 558). The run also showed **0 trades for all 12 weekend-gap candidates**: a bug. `pattern_data` compared `asi8` (raw integers) with a nanosecond threshold, but pandas 3 on the PC stores times in microseconds, so no week start was ever found (the same kind of bug as D-121). Now it compares timedeltas; a test covers ns, us, ms and s. Only the 12 weekend-gap candidates change; the library and its hash stay the same. The finder must run again on the PC; its TRAIN scan adds no trials.
- **D-129 Second PC run, after the fix: NO EDGE FOUND (2026-12-14).** Same data, same library hash. Again **0 eligible**, nothing tested on VALIDATION, trials stay **91 of 300**, sealed test not used, no `pattern_rules.json`. Weekend gaps now trade, but rarely: gap up 48–49 trades, gap down 29 trades on TRAIN (minimum 300); best `weekend_gap_up|short|h12` +0.189 ATR, t = 0.81. 18 of 558 candidates are positive after costs. Best overall is still `hour=22|long|h4` (t = 3.11, p = 0.0009, all 3 parts positive), which fails only the BH check. It is noted, not traded: testing it alone now would be a choice made after seeing the result. **M5d result: NO EDGE FOUND.**

### Risks / known limits
- R-057 The finder and the PPO search write the same `reports/trials.jsonl` at the same time. Each trial is one appended line, so a clash is unlikely but not impossible on Windows; a broken line makes the next read fail (fail closed, visible).
- R-058 The finder's 10 trials come out of the search's share: the search will run about 38 setups instead of 40.
- R-059 The scan ignores the emergency stop and the 0.01-lot minimum (a wide stop on a 10,000 USD account can make a trade too small; the simulator then rejects it). VALIDATION uses the full simulator, so this can only make a scan winner look worse there, not better.
- R-060 A larger library would find more by luck; the BH correction and the DSR make that harder, but a new library version is a new set of trials and must be logged again.
- R-061 Tested in the cloud only on synthetic bars (a planted pattern is found; plain random bars give nothing) and on the small XM fixture. The real-data run is the owner's.

## 2026-12-14 — M5c: automatic edge search (cloud thread)

The owner wrote (2026-12-14): make an agent that keeps training until it finds the edge, "for a day or a week". The coordinator explained the overfitting trap (with enough tries one looks good by luck) and proposed a safe version: an automatic search with every try counted, a pass mark that gets harder with the number of tries, walk-forward for winners, and the sealed test only by a new owner decision. The owner answered "ok". No MT5, no order code, no real-data run in the cloud, no sealed test.

### Decisions
- **D-115 What was built.** `python -m ai_trader search run|status|plan` (`src/ai_trader/agents/search.py`, `src/ai_trader/cli/search_cmd.py`). It reuses the M5 code: `run_experiment` (5 PPO seeds, checkpoints on VALIDATION, majority ensemble) and `m5.walk_forward`. One symbol per run; gold first. State and reports: `reports/search/<SYMBOL>/<snapshot>/` (`search_state.json`, `search_report.md`, `runs/<setup>/`); models: `artifacts/search/<SYMBOL>/<snapshot>/` (the live dashboard finds them).
- **D-116 Pre-registered plan (fixed before any result).** Grid: decision every 1, 4, 12 or 24 bars; reward cost penalty 0.5, 1 or 2; inputs `all` (48), `nosmc` (market + context + time, 33) or `mktctx` (market + context, 26); PPO entropy 0.005 or 0.02; network 64×64 or 128×128. The 3 M5 presets are left out (already tried). 141 setups per symbol, in a fixed shuffled order (seed 20261214), plan hash `1cf05515e68c1818` for GOLD. Steps per decision interval follow the M5 presets (D-069); 24 bars: 300k steps, checks every 15k, no stop before 75k, patience 10. Everything else as M5 (harder training world, risk rules, costs, splits, data). Input-group importance is off (saves time; information only). A changed plan is a new search and is refused by the code.
- **D-117 Screen (VALIDATION, ensemble, realistic costs).** All must be true: Sharpe ≥ the G2 floor for the current trial count (0.7 up to 300 trials) and ≥ the best active benchmark; net profit > 0; G6 cost stress net > 0; ≥ 100 trades (G5 needs 100 in the sealed test, and validation is about as long); **Deflated Sharpe Ratio ≥ 0.95** with the number of trials logged so far and the variance of their Sharpe ratios. The DSR gets stricter with every trial. The benchmark check now compares the benchmark report with the full V1 input list (the benchmarks' own inputs), so an agent may use a subset.
- **D-118 Walk-forward and the finalist.** A setup that passes the screen is walk-forwarded automatically (12 folds, TRAIN + VALIDATION only, fixed steps, scaler per fold; M5 code, adds no trials). Pass: walk-forward Sharpe > 0, > buy-and-hold (G3), ≥ 60% profitable folds (G7). A setup that passes is a **finalist**; the search stops and writes it in the state. **The search code has no path to the sealed test** (a test checks this). Opening it needs a new owner decision.
- **D-119 Budget.** Before each setup the search counts its new trials; if the total would go over the frozen budget of 300 (`RESEARCH_PROTOCOL` §8), it stops and says an owner decision is needed. The protocol is not changed. With 58 trials used, 40 setups (240 trials) fit. All trials go to the shared `reports/trials.jsonl`.
- **D-120 Resume and stop.** The state file is written through a temp file. Ctrl+C, a crash, a `STOP` file in the search folder (removed when read) or `--hours` / `--max-setups` stop it; the same command continues. A setup that was cut off runs again from its start (its folder is cleared); its trials have the same ids, so they are not counted twice. A crash inside a setup is recorded in the state and raised (fail closed).

- **D-121 Live chart dates fix (2026-12-14, after the PC start).** The owner saw wrong chart dates for the running search: every bar was labeled 1970-01-20. Cause: `dashboard/live_log.py` turned times into seconds with `asi8 // 1e9`, which assumes nanoseconds; pandas 3.1.2 on the PC stores these times in microseconds. Now `unix_seconds()` converts by unit (`as_unit("s")`); a test covers ns, us, ms and s. Display only: prices, trades, equity and all results were checked on the PC and are correct. Runs written before the fix keep the 1970 labels; a search restarted after `git pull` writes correct dates for new setups.

- **D-122 Search overview in the live viewer (owner request, 2026-12-14).** The owner asked to see all past setups, how they traded and how much they made, and where the search is now. `dashboard --live` now also reads `<reports>/search/*/*/search_state.json`, the setup reports next to it and the trial log (fixed file names only, read-only; `--reports` sets the folder) and serves `/api/search` (`dashboard/search_view.py`). The page shows on top: "Now: setup X of about N · agent Y of 5 is training", the verdict so far, and a table of every started setup (result, team profit, Sharpe, trades, agents in profit, best agent, DSR) with buttons that open each agent's chart and trades. "About N" = setups finished + the setups that still fit in the 300-trial budget. The table shows the 5-seed team result from the report; the chart shows one agent (seed) at a time, because the team's own trades are not stored as live files. No change to the search or to training.

- **D-123 Agent report cards: "what did this agent learn" (owner OK, 2026-12-14).** The owner asked that every agent "tell us what it learned and why it trades". The agent is a small neural network (PPO, 2 layers of 64 or 128) and cannot explain itself, so it is described from outside, on VALIDATION only (`agents/explain.py`): (1) habits and timing from the behavior block every PPO report already has: trades per month, median hold, time in the market, long vs short, win rate, profit by session, weekday and up/down months, whether it avoids wide spreads, warnings; (2) what it looks at: `python -m ai_trader search explain --symbol GOLD` (PC, PyTorch) shuffles one input group at a time (market, context, time, SMC) for each saved agent and records the drop in Sharpe and profit in `runs/<setup>/explain.json` (refused if the bundle does not match; ignored by the viewer if the config hash differs). The live page shows a card with one plain-English sentence, a verdict and the three lists when an agent is clicked. Description only, not proof; it adds no trials and never touches the sealed test. The running search is not changed (its pre-registered config keeps importance off, D-116).

### Risks / known limits
- R-053 40 setups is a small share of the 141-setup grid. The shuffled order spreads them over the whole grid, but most combinations will not be tried within the budget.
- R-054 The DSR uses the Sharpe variance of all logged trials (benchmarks, M4, M5, search). Very different trial kinds can make that variance larger than for the search alone, which makes the DSR stricter (conservative).
- R-055 A cut-off setup is re-trained from scratch (up to about 1.5 h lost). Seed-level resume was not built, to keep the state simple.
- R-056 The search was tested in the cloud with scripted rules instead of PPO; the PPO smoke test (`tests/integration/test_search_pipeline.py`) must run on the PC.

## 2026-12-14 — M5c: gold on slower timeframes (H4 / D1), last careful try (local thread, Windows PC)

Gold H1 (M4, M5) and EUR/USD H1 (M5b) found no edge. Main problem: the spread is a big share of each hourly move (D-109). The coordinator proposed a last try on slower timeframes with few trades; the owner wrote "OK let's try" (2026-12-14, project chat). No MT5 connection was needed (H4/D1 are built from the proven H1 snapshot). No order code, no training run, no sealed test.

### Decisions
- **D-111 Pre-registered slow-rule test (written and committed before any real-data result).**
  - Data and splits: the gold H1 snapshot `mt5_xm/GOLD/H1/20261213T001947Z` (data id `b1e403b4ca8a3ac8`), the same TRAIN / VALIDATION / SEALED TEST and the same 12 walk-forward folds as M3–M5 (D-051). The gold sealed test stays sealed.
  - H4 and D1 bars: built from the H1 bars on the trading clock (`features/context.py`; a D1 bar is one gold trading day, H4 bins start at 00/04/08… of "New York + 7 h", the same as XM's server bars). A rule uses only the **last complete** higher bar at the close of each H1 row, so its target changes only when a higher bar completes. Trades are still simulated on H1 bars with the M2 simulator and the same costs (spread profile floor, uplift 1.12, 5 points slippage, swap).
  - Variants (12 trials, `benchmarks/slow.py`): H4 EMA 20/50, EMA 50/200, momentum 30 bars (5 days), Donchian 30; D1 EMA 20/50, EMA 50/200, momentum 20, 60, 120, 250 days, Donchian 20 and 55. All long/short, like the H1 rules. Controls (not trials): buy-and-hold per timeframe with the same stop.
  - Risk: 0.25% of equity per trade (unchanged); emergency stop 3 × ATR(14) of the **decision timeframe** (a 3 × H1-ATR stop would stop a daily rule on normal noise). With this wide stop, 0.25% of 10,000 USD is below the 0.01-lot minimum on gold (a D1 stop is about 100–250 USD per ounce), so these runs use a simulated **100,000 USD** start. Results in % and Sharpe compare directly with the H1 runs. The simulator got an optional `stop_atr` input for this.
  - "Promise" screen, per family, on its best variant by validation Sharpe — all must be true: validation Sharpe ≥ 0.7 (G2 floor); walk-forward Sharpe (all folds) > 0 and > the buy-and-hold control of the same timeframe (G3); ≥ 60% profitable folds (G7); G6 cost stress on validation net > 0.
  - If no family passes: **NO EDGE FOUND** for slow rules, and the recommendation is to stop the research. If one passes: propose (not run) a slow PPO run for the owner. Command: `python -m ai_trader eval slow --symbol GOLD` (reports under `reports/slow/GOLD/<snapshot>/`, local only).
  - Known before running: gate G5 needs ≥ 100 trades in the sealed test (about 2.2 years). Slow rules may trade less than that; G5 is not changed here (a gate change is the owner's decision).
- **D-112 Result: NO EDGE FOUND on slow timeframes (2026-12-14).** `python -m ai_trader eval slow --symbol GOLD` (40 s, report `reports/slow/GOLD/20261213T001947Z/slow_report.{json,md}`, local only). **No family passes the screen.** Best validation Sharpe 0.58 (D1 Donchian 55, only 5 trades); **every variant has a negative walk-forward Sharpe** (best −0.08, D1 momentum 60, 58% profitable folds). Buy-and-hold controls: H4 WF −0.51, D1 WF −0.41. 12 trials added; trial log now **58 of 300**. Sealed test not used.
- **D-113 Why (cost finding).** The slower timeframe fixed the spread problem: median cost spread / ATR(14) on validation is 7.0% on H1, 3.3% on H4, **1.2% on D1**; spread + slippage were only 5–134 USD per run. But holding for days brings **overnight swap**, and XM's gold long swap (−74.84 USD per lot per night, about 13% a year of the position value) eats the trend: D1 buy-and-hold on validation made +1,941 USD from the price (gold +36%) and paid **1,885 USD swap** (net +51 USD). For the best H4 rule, swap was 3,475 of 3,610 USD costs. So on XM gold the cost moves from spread (fast trading) to swap (slow trading), and simple rules have no edge large enough to pay either.
- **D-114 Recommendation: stop the research.** Gold H1 (M4, M5), EUR/USD H1 (M5b) and gold H4/D1 (M5c) all show NO EDGE FOUND under the frozen protocol. No PPO run on slow timeframes is proposed: no simple slow rule shows promise, and slow PPO (M5 preset C already decided every 12 hours) failed walk-forward (D-080). The pipeline, safety rules and dashboard stay as they are. The owner decides whether to stop.

### Risks / known limits
- R-050 Swap uses today's XM rates for all history (A-007). In 2015–2021 interest rates were near zero and real gold swaps were smaller, so older folds are probably too pessimistic for long positions. The validation period (2022–2024) had high rates, so it is closer to real. A run without swap was not done on purpose: it would be one more trial, and the demo account pays the real swap anyway.
- R-051 Slow rules trade rarely (4–83 trades on validation for most variants), so their Sharpe values rest on few trades, and most would fail gate G5 (≥ 100 sealed-test trades) anyway.
- R-052 The slow runs use a simulated 100,000 USD start (D-111). A 10,000 USD demo account could not open these positions at 0.25% risk (below the 0.01-lot minimum).

## 2026-12-14 — M5b: EUR/USD research track (local thread, Windows PC)

The gold track (M0–M5) ended with NO EDGE FOUND (D-080). The coordinator proposed EUR/USD as a second instrument. Read-only MT5 only. No order code, no training run, no sealed test.

### Decisions
- **D-101 Owner OKs (2026-12-14, project thread).** The owner wrote: "1. i connect to mt5, 2. the project is not specific in gold or something else". Meaning: (1) a **read-only** MT5 connection is OK to download new price history (no trading); (2) the project is **not gold-only**: other instruments may be researched. This new track is called **M5b (EUR/USD)**. The gold results and the gold sealed test stay as they are (D-073, D-080). `CLAUDE.md` still says "gold"; a wording change is proposed in the PR (the owner edits that file, not Claude).
- **D-102 EURUSD symbol and specs.** XM demo name `EURUSD` (path `Forex\Standard\Majors\EURUSD`, in Market Watch). 5 digits, point 0.00001, contract 100,000, volume 0.01–50 step 0.001, swap in points (long −8.04, short +1.83, triple on Wednesday), calc mode 0 (forex), margin currency EUR, profit currency USD. The simulator now accepts forex mode for XXXUSD pairs: MT5 forex margin = lots × contract / leverage in EUR, turned into USD at the pair's price, which is the same formula as CFD leverage (`risk/sizing.py` unchanged). Pairs with another profit currency are refused. **MT5 cross-check passed 8/8** (`sim mt5-crosscheck --symbol EURUSD`, `order_calc_profit` / `order_calc_margin` only; leverage 100, margin rate 1.0). Specs fixture: `tests/fixtures/xm_eurusd_specs.json` (no account data).
- **D-103 Forex market hours and the time offset.** XM EURUSD H1 bars from 2015-06-28: the week opens at raw Monday 00:00 (556 weeks) or Sunday 23:00 (34 weeks, the US/EU daylight-saving mismatch weeks), which is **Sunday 17:00 New York** in both cases; the week closes Friday 17:00 New York; **no daily break** (no single missing hour at all). New session `fx` (`src/ai_trader/data/instruments.py`); gold keeps `metals` (Sunday 18:00, daily break 17:00–18:00). The session comes from the MT5 symbol path; an unknown path is refused. Time offset: the server clock is a server property, so the gold rule (EU DST, base +2, D-021) was **checked, not assumed** (`data tz-proof --symbol EURUSD --start 2015-06-28 --rule-from GOLD`): 588 of 593 clear week-open anchors agree; the 5 others are all US/EU DST mismatch weeks in 2016–2017 (XM then opened forex at server midnight); allowed by rule. The US-DST rule would miss 34 weeks. Live tick offset now +2 = the rule. Verdict PROVEN, strength medium. Proven snapshot `mt5_xm/EURUSD/H1/20261214T004126Z` (from raw 2015-06-28, the same start as gold).
- **D-104 EURUSD spread uplift 1.28.** `data mt5-tick-spread --symbol EURUSD --start 2026-12-07 --end 2026-12-12`: 648,784 ticks, 120 hours, the bar spread field equals the hour's minimum in 100% of hours, median (mean tick spread / bar spread) = 1.279 → **1.28** (gold: 1.12, D-025). Median bar spread 16 points (1.6 pips); the median tick spread 20.5 points. Each symbol's uplift lives in `data/instruments.py`; `default_costs(spec)` uses it everywhere a default cost config was used. An unknown symbol is refused (fail closed).
- **D-105 Per-symbol folders.** M1 reports: `reports/m1/<symbol>/` (gold keeps the old `reports/m1/` while `reports/m1/GOLD/` does not exist). M5: `reports/m5-eurusd/` and `artifacts/m5-eurusd/` (selection, walk-forward, **own sealed-test lock**); gold keeps `m5`. MT5 cross-check: `reports/m2/mt5_crosscheck_EURUSD.json`. Default specs file: `tests/fixtures/xm_<symbol>_specs.json`; a real-data run refuses specs of another symbol.
- **D-106 Same frozen protocol, same trial log.** EUR/USD uses `docs/RESEARCH_PROTOCOL.md` unchanged (splits, benchmarks, variants, gates, costs). Costs in points mean other money per symbol: slippage 5 points = 0.5 pip; G6 stress +10 points = 1 pip. EUR/USD trials go into the same `reports/trials.jsonl`, so they count against the **same 300-trial budget** and the Deflated Sharpe Ratio (conservative).
- **D-107 EUR/USD splits (fixed for M5b).** Snapshot `mt5_xm/EURUSD/H1/20261214T004126Z`, data id `ca12084cf7dcc491`, 71,174 bars (2015-06-28 21:00 UTC to 2026-12-13 23:00 UTC), inputs `m3-v1` (hash `c1c45892f7f72275`), warm-up 479 bars. TRAIN 2015-07-27..2022-05-06, VALIDATION 2022-05-23..2024-08-23, SEALED TEST 2024-09-09..2026-12-14 (**not used**). 12 walk-forward folds. EUR/USD price on validation: +6.0%.
- **D-108 EUR/USD benchmark result (validation, after costs).** `python -m ai_trader eval benchmarks --symbol EURUSD`. **Every active benchmark loses.** Best active: trend EMA 50/200, Sharpe −0.18 (−204 USD); buy-and-hold −0.38; breakout −0.59; SMC −1.92; GBM −3.08; random −1.61. No benchmark is profitable in walk-forward (WF Sharpe −0.56 to −3.36). 11 trials added; trial log now 46 of 300.
- **D-109 Cost finding.** On XM Standard, EUR/USD is **not** cheaper than gold relative to its moves: median (bar spread × uplift) / ATR(14, H1) since mid-2015 = 0.139 for EUR/USD vs 0.082 for gold; in 2024–2026 0.14–0.19 vs 0.02–0.05 (gold became much more volatile). Lower cost in pips does not mean lower cost per move.
- **D-110 M1 leftover closed.** Live GOLD tick check while the market was open (2026-12-14 00:41 UTC): offset +2, the same as the proven rule (D-021).

### Risks / known limits
- R-046 The EUR/USD time proof reuses the gold server rule; the forex anchors check it (one event per week, medium strength). A reference feed would make it strong.
- R-047 The 1.28 uplift is from one December 2026 week. Spreads in 2026 are wider than in earlier years (median bar spread 19 vs 15–17 points).
- R-048 Some report and behavior field names still say "gold" (`gold_price`, `gold_up_month`); they are labels for "the instrument's price". Not renamed, so old reports and the dashboard keep working.
- R-049 PPO on EUR/USD was only smoke-run: 1 seed, 8,192 steps on the real snapshot, in a temp folder, not logged as a trial (90 s, it runs end to end; the score means nothing). Real training is the owner's choice (see PHASE_STATUS).

## 2026-12-13 — M6 extension (cloud thread, live training dashboard)

Owner asked (2026-12-13) to upgrade the M6 dashboard into a live dashboard to watch PPO training on past data. No MT5, no orders, no new package, SIMULATED only.

### Decisions
- **D-094 Training writes live files.** `train_seed` (PPO) writes `<seed folder>/live/`: `status.json`, `rollouts.jsonl` (one line per PPO rollout: mean training reward, flat/long/short mix, SB3 `train/*` losses), `progress.jsonl` (one line per validation check), `prices.json` (VALIDATION bid bars, once) and `check_latest.json` / `check_best.json` (simulated trades and equity of the latest and best check; equity thinned to 2,000 points). `run_experiment` writes `live_run.json` (planned seeds, result of each finished seed). Code: `src/ai_trader/dashboard/live_log.py`. The callback only hands numbers over; the validation checks are the same ones that already choose the checkpoint, so training results do not change. `train_fixed` (walk-forward folds) writes no live files.
- **D-095 Local read-only viewer, standard library only.** `python -m ai_trader dashboard --live` serves one page on `http://127.0.0.1:8765` (`--port`, `--runs <folder>`, default the artifacts folder). It refuses any non-loopback bind address and any request whose `Host` is not 127.0.0.1/localhost/::1 (DNS-rebinding guard). GET/HEAD only (others answer 501). Run ids are matched against runs found on disk; request paths are never opened. Strict Content-Security-Policy (own files only, no outside loads), `no-store`, `nosniff`, no frames. Code: `src/ai_trader/dashboard/live_server.py`, page in `src/ai_trader/dashboard/static/`.
- **D-096 Live files never stop training.** A failed live write (disk full, a file held open by a reader on Windows) is logged as an error, the recorder turns itself off for that seed, and training goes on. Writes go through a temp file and `os.replace` (retried 5 times on Windows `PermissionError`), so the viewer never reads half a file. A half-written last JSONL line is skipped by the reader; a broken line in the middle is an error.
- **D-097 The live page uses JavaScript (on purpose).** It must refresh by itself. The JS only GETs `/api/*` from the same local server, builds the page with `textContent` (no `innerHTML`), stores nothing, and has no forms or buttons that do anything except change the view. The static results page (D-090) is unchanged and still has no JavaScript. `tests/safety/` is unchanged; the new test runs the safety scanner rules on the page files.
- **D-098 Design.** Dark "trading terminal + AI monitor" look. Top: SIMULATED badge, live/finished/stale/failed status, run picker (follows the newest run unless the owner picks one). Key numbers (progress, latest validation Sharpe vs pass mark 0.70, simulated profit after costs, max drawdown, trades, best check), a plain-English "What is the AI doing?" box with the flat/long/short mix and the seeds of the experiment. Price chart (gray candles, colored trade marks: blue ▲ long entry, orange ▼ short entry, green/red line to the exit by result) with zoom, drag and hover details; account value below on the same time axis. Small charts: Sharpe per check, profit per check, training reward. Advanced details (PPO losses, all checks, trade list, settings, glossary) are folded by default.
- **D-099 Status "stale".** If a training run has no update for 3 minutes, the page says "No update for N min" instead of "Training live".
- **D-100 PC check fixes (2026-12-14).** PC check passed (ruff clean, 408 passed, 0 skipped, live page updated during a fixture run). Fixed after it: (1) older M4/M5 runs have no live files, so they are not listed; the page now says so and points to the static results page (`python -m ai_trader dashboard`), no back-fill on purpose; (2) `/api/check` and `/api/prices` answer `{"empty": true}` (200) before the first check instead of 404, so the browser shows no red errors (an unknown run is still 404); (3) the run list refreshes its labels when a run's phase changes (it kept "training" after finish); (4) no inline `style` attribute anymore (the page's CSP blocked one); a test now forbids inline styles and scripts in the page files.

### Risks / known limits
- R-042 The PPO hook (`ValidationCallback` → `LiveRecorder`) needs PyTorch, so it is tested only on the PC: `tests/integration/test_live_ppo.py` (marker `torch`). The cloud tests use the real recorder with real simulator runs of a scripted rule on synthetic bars, not PPO.
- R-043 Trade marks use fill prices (spread and slippage inside); the candles are bid prices. A long entry can sit slightly above the candle.
- R-044 Each validation check writes about 0.1–1 MB (trades + equity) and `prices.json` is about 0.5–1 MB on real data, per seed, under `artifacts/` (git-ignored). A new run of the same seed folder clears the old live files.
- R-045 The "steps per second" and "time left" are rough; early stopping can end training sooner.

## 2026-12-13 — M6 (cloud thread, results dashboard)

### Decisions
- **D-090 Static HTML, not Streamlit.** `python -m ai_trader dashboard` writes one file, `reports/dashboard/index.html`. No new package, no server, no port, no JavaScript (a Content-Security-Policy blocks scripts and outside loads). The owner opens the file in a browser. Plan §14 M6 allows "Streamlit or static HTML"; static is smaller and safer.
- **D-091 What it reads.** Only known report files, by name, under the reports folder: `benchmark_report.json` (M3), `ppo_report.json` (M4/M5), `selection.json`, `walk_forward*.json`, `final_report.json` (M5), and `trials.jsonl`, plus the `equity_validation.csv` next to a report. Other `.json`/`.md` files are listed by name only. Model bundles and the page itself are skipped. A file that cannot be read is listed, never hidden.
- **D-092 Labels and the headline.** Every report is labeled SIMULATED, or DEMO ACCOUNT when its path is under `shadow/`, `demo/`, `m7/` or `m8/`. Runs under a `*fixture*` folder get a FIXTURE label and never set the headline. Headline ("Current answer"): the newest final report's verdict; else NO EDGE FOUND if the newest selection says so, or if the newest walk-forward fails G3 or G7 (as in D-080); else "Not decided yet"; else "No results yet".
- **D-093 No secrets.** Before rendering, every value under a secret-like key (password, login, api key, token, secret, credential, account number/id, `account`, server) is replaced by `[hidden]`. Only chosen fields are shown (no configs, no bundle paths). All text is HTML-escaped.

### Risks / known limits
- R-040 The M5 report formats are tested with hand-made files in the PR 6 format (merged 2026-12-13). If a format changes later, missing fields show as "n/a" (no crash).
- R-041 The final report has no equity CSV (only an SVG), so the final test shows tables, no chart. External SVG files are not embedded on purpose.

## 2026-12-13 — M5 (local thread, Windows PC: checks and speed)

No MT5 connection. No long training. The sealed test was not used. No trial was logged.

### Decisions
- **D-076 Local check (PC, 2026-12-13).** Branch `claude/project-thread-ckizpe` at `0a31874`, torch 2.15.0+cpu, stable-baselines3 2.9.2. `ruff check .`: all checks passed. `pytest -m "not live"`: 372 passed, 2 deselected (live), 0 skipped, 294 s; this includes the PPO pipeline tests and `tests/integration/test_m5_pipeline.py::test_m5_cli_chain_on_the_fixture` (passed, 125 s). No code change was needed.
- **D-077 Speed check per preset (real data, 1 seed, 2 checkpoints, 8 envs, importance and ensemble off, output in a temp folder, not logged as a trial; it is a timing, not a result).** Time includes data prep and 2 validation checks.

  | Preset | Steps timed | Seconds | Steps/s | Max steps per seed | 5 seeds, no early stop | 5 seeds, earliest possible stop |
  |---|---:|---:|---:|---:|---:|---:|
  | `m5-a-cost` | 200,000 | 112.9 | 1,772 | 2,000,000 | about 1.6 h | about 0.9 h (1.1M steps) |
  | `m5-b-every4` | 100,000 | 65.4 | 1,529 | 1,000,000 | about 0.9 h | about 0.5 h (550k) |
  | `m5-c-every12` | 50,000 | 51.9 | 964 | 500,000 | about 0.7 h | about 0.4 h (275k) |

  All three together: about 1.8–3.2 hours, plus a few minutes per preset for the ensemble and stress tests. Each is over 30 minutes, so the owner starts them. Earliest stop = first check is the best, then 10 checks without improvement (patience 10), never before `min_steps`.

- **D-078 M5 runs (PC, owner asked Claude to run them while away, 2026-12-13 15:33–16:44 UTC).** `python -m ai_trader train ppo --preset ...` for A, B, C, one after another, then `m5 select`. Runs `20261213T153336Z` (A, 36 min), `20261213T160948Z` (B, 22 min), `20261213T163121Z` (C, 13 min); data id `b1e403b4ca8a3ac8`. Trial log now 35 lines (17 + 18). Sealed test not used. Results on VALIDATION (optimistic: checkpoints and candidate chosen on validation):

  | Preset | Ensemble Sharpe | Ensemble net USD | Ensemble trades | Median seed Sharpe | Profitable seeds | Screen |
  |---|---:|---:|---:|---:|---:|---|
  | `m5-a-cost` | 0.66 | 163 | 52 | 0.28 | 4 of 5 | fail (Sharpe < 0.7) |
  | `m5-b-every4` | 0.58 | 168 | 82 | 0.47 | 5 of 5 | fail (Sharpe < 0.7) |
  | `m5-c-every12` | **1.03** | 175 | 20 | 0.98 | 5 of 5 | **pass** (all 4 checks) |

  Candidate by the fixed rule (D-072): **`m5-c-every12`**, written to `reports/m5/selection.json`. C seeds: validation Sharpe 0.98, 1.04, 1.07, 0.93, 0.33; best steps 250k, 150k, 250k, 50k, 200k (median 200k decisions); about 2–2.5 minutes of training per seed. Next by the plan: walk-forward (G3, G7), then the sealed test once.
- **D-079 How the long run was started.** A PowerShell script in `artifacts/m5_run/` (not committed), started with `Win32_Process.Create` so it does not stop when Claude's tool call ends, with logs in `artifacts/m5_run/*.log`. Two first tries ended within a minute with no trial logged: the first was stopped together with the tool call, and in the second, PowerShell 5.1 `ErrorActionPreference = Stop` treated Python's log lines on stderr as errors. Fixed with `cmd /c ... > log 2>&1`.

- **D-080 M5 walk-forward result (PC, owner approved 2026-12-13 20:36 UTC): NO EDGE FOUND.** `python -m ai_trader m5 walk-forward --selection reports\m5\selection.json`, candidate `m5-c-every12`, 12 folds × 5 seeds × 212,992 steps (median best step, rounded up to whole rollouts), run 21:04–22:29 UTC; report `reports/m5/walk_forward_20261213T210413Z.json` (local only). Try 1 (20:36) stopped at fold 5 at 21:03 UTC: all its processes ended at once with no error from our code (cause not found; the PC woke from screen-off at that moment); nothing was written. Try 2 finished.

  | Fold | Period | Net USD | Sharpe | Trades |
  |---:|---|---:|---:|---:|
  | 1 | 2018-07 to 2019-01 | 9 | 0.27 | 5 |
  | 2 | 2019-01 to 2019-07 | −3 | −0.04 | 11 |
  | 3 | 2019-07 to 2019-12 | −155 | −1.61 | 16 |
  | 4 | 2020-01 to 2020-06 | −111 | −0.79 | 67 |
  | 5 | 2020-06 to 2020-12 | 250 | 2.57 | 22 |
  | 6 | 2020-12 to 2021-06 | −37 | −0.30 | 37 |
  | 7 | 2021-06 to 2021-12 | −13 | −0.17 | 20 |
  | 8 | 2021-12 to 2022-06 | −187 | −1.82 | 28 |
  | 9 | 2022-06 to 2022-12 | 55 | 0.89 | 21 |
  | 10 | 2022-12 to 2023-06 | −268 | −2.57 | 41 |
  | 11 | 2023-06 to 2023-11 | 97 | 1.26 | 20 |
  | 12 | 2023-11 to 2024-05 | −101 | −0.87 | 46 |

  Walk-forward Sharpe (all folds) **−0.41** vs buy-and-hold −0.39 → **G3 fails**. Profitable folds **4 of 12 (33%)**, G7 needs 60% → **G7 fails**. Sum of fold nets about −464 USD. The validation pass (D-078) did not repeat on other periods: it was luck in the selection, as R-033 and R-037 warned. Following D-073, **the sealed test stays unused**; `m5 final` was not run; any use of the sealed test needs a new owner decision. M5 answer: **NO EDGE FOUND** for PPO with these three presets.

### Risks / known limits
- R-039 The PC connection to Claude dropped twice during long runs (16:36 and 22:07 UTC). The runs themselves are started outside Claude's tool calls (D-079), so the first set and walk-forward try 2 finished anyway. Owner request (2026-12-13): if the connection is cut for more than 15 minutes, tell the owner.
- R-037 The C ensemble made only **20 trades** on validation (exposure 2.6%, mostly short, net +175 USD = 1.7% over the validation period). The Sharpe of 1.03 rests on a very small sample; the seeds alone trade 46–113 times, and the majority vote is mostly flat. Walk-forward and the sealed test must confirm it. Treat it as a lead, not an edge.
- R-038 Training times were far below the D-077 estimate (early stop and fewer steps than the maximum; most wall time is data prep, evaluation, stress tests and importance, not PPO steps).
- R-035 updated: preset times are now measured (D-077). Walk-forward (only if the screen passes) is 12 folds × 5 seeds = 60 trainings of the candidate's median best step count: roughly 2–4 hours for B or C, up to about 10 hours for A. Not measured.
- R-036 A helper script that uses subprocess environments on Windows needs an `if __name__ == "__main__":` guard, or it hangs. The project CLI (`python -m ai_trader ...`) is fine; only ad-hoc scripts are affected (my first speed-check try hung for this reason and was stopped).

## 2026-12-13 — M5 (cloud thread: experiments, candidate choice, final-test code)

No MT5 connection, no real data, no training in the cloud (PyTorch is PC-only, D-056). The sealed test was not used.

### Decisions
- **D-068 Fixed M5 experiment list, written before any result** (`docs/M5_PLAN.md`, `agents/presets.py`). Three presets, 5 seeds each, plus each one's ensemble: `m5-a-cost`, `m5-b-every4`, `m5-c-every12`. 18 trials (about 35 of 300 after M5). Not run on purpose: Optuna, LSTM, SAC, behavior cloning, more instruments, input ablation (complexity must earn its place; budget stays small). A preset cannot be changed from the CLI (timesteps, patience, seeds, name are refused with `--preset`).
- **D-069 Reward cost penalty and decision interval.** `RewardConfig.trade_cost_penalty` (presets: 1.0): the spread, slippage and commission paid in a step are subtracted once more from the reward (`c × k × costs / E_t`). The equity is unchanged, so the account still pays costs once. `EnvConfig.decision_every = k`: one step = k bars with the same target; the risk rules and the stop act on every bar; the reward is the sum over the k bars. Default 1 = M4 behavior (tests prove the same account and rewards).
- **D-070 Longer patience.** `PPOConfig.min_steps`: no early stop before 25% of the budget; patience 10 checks (M4: 5, and no minimum). Answers R-030.
- **D-071 Ensemble and validation screen.** Ensemble = majority (> half of the 5 seeds), else flat. It is evaluated on validation with stress tests and logged as one trial (`ppo-ensemble`). Screen (pass only if all): ensemble validation Sharpe ≥ 0.7, ≥ the best active benchmark (0.51), net > 0, G6 stress net > 0. Gate G8's "or the ensemble of all 5 passes" means this screen.
- **D-072 Candidate rule.** The preset whose ensemble has the highest validation Sharpe (tie: fewer trades). `m5 select` writes `reports/m5/selection.json` once (a second run is refused). Reports must be complete (seeds 0–4, ensemble), from the same data id, and trained with the exact preset settings.
- **D-073 Sealed test only after a passed screen (owner decision, 2026-12-13 14:50 UTC: "Only if validation looks good").** If the candidate fails the screen, the answer is NO EDGE FOUND and the sealed test stays unused for a later idea. `agents/m5.py` `REQUIRE_SCREEN_FOR_SEALED_TEST = True`.
- **D-074 Walk-forward for PPO.** The candidate setup is trained again on each of the 12 folds for a fixed number of steps (median best step of its seeds, rounded up to whole rollouts), with a scaler fit on the fold's train window, no checkpoint choice and no early stop; its 5-seed ensemble is scored on the fold window. Not logged as new trials (same setup, nothing chosen). G3 uses the M3 buy-and-hold walk-forward Sharpe.
- **D-075 The one-time sealed test.** `m5 final` is the only code that builds environment data without the sealed-test lock (`forbid_from = all rows`). Order: all checks (screen, data ids, walk-forward report, trial log, every bundle hash and setup), then the lock file `reports/m5/SEALED_TEST_USED.json` (exclusive create), then the first test bar. Benchmarks on the test use their validation-selected variants; GBM is trained on TRAIN only, like the agent. DSR uses all logged trials. Fixture smoke runs use `reports/m5-fixture/` and never touch the real lock or trial log.

### Risks / known limits
- R-032 M4 bundles do not load with M5 code: the environment setup has two new fields (`decision_every`, `trade_cost_penalty`), and the bundle refuses any setup difference. M4 is not a candidate (D-067), so no M4 bundle is needed.
- R-033 Each seed checkpoint is still chosen on validation, and the candidate is chosen among 3 presets on validation, so validation numbers stay optimistic. The screen and the sealed test are the honest checks.
- R-034 Walk-forward models use linear learning-rate decay over the fixed steps; the main runs decay over the full budget and stop early. Close, not identical.
- R-035 Run times on the PC are not measured yet. Estimate 30–90 minutes per preset; walk-forward is 60 more trainings (likely several hours). The owner runs these.

## 2026-12-13 — M4 (cloud thread, first PPO agent: code)

No MT5 connection, no real data, no training in the cloud. The sealed test was not used.

### Decisions
- **D-055 Owner rule change: merging (2026-12-13 12:16 UTC).** The owner wrote "yeah change that rule and you merge". `CLAUDE.md` and plan §3/§15 now say: Claude may merge a normal milestone PR when CI is green, `ruff` and the offline `pytest` pass, and nothing waits on the owner. The owner still merges PRs that change `tests/safety/`, `.claude/`, `.github/` or `CLAUDE.md`, and all M7/M8 PRs. **This PR changes `CLAUDE.md`, so the owner merges it.**
- **D-056 PyTorch only on the PC (owner choice, 2026-12-13 12:16 UTC).** New optional extra `rl` = `stable-baselines3>=2.4`, `torch>=2.5` (CPU build on the PC: `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -e ".[dev,rl]"`). Not in the cloud (the CPU wheel host is blocked there) and not in CI. `gymnasium>=1.0` is a new small core dependency (the environment needs it; no PyTorch).
- **D-057 Where M4 lives.** `environments/trading_env.py` (Gymnasium env), `agents/` (`config`, `evaluate`, `behavior`, `bundle`, `experiment`; only `agents/ppo.py` imports PyTorch/SB3), CLI `train ppo` and `eval-agent` (`cli/train_cmd.py`). `evaluation.report.prepare_research_data` gives the agent exactly the same inputs, splits and market data as the M3 benchmarks.
- **D-058 Observation.** The 48 `V1_INPUTS` scaled by the TRAIN-only scaler (clip ±5) plus 7 position/account inputs: side, unrealized P&L in R (stop distances), bars in trade / 100, distance to stop in ATR, drawdown / 5%, today's P&L / daily brake, brake flag. Rows with a missing input: keep the current position (same as M3).
- **D-059 Actions and risk rules.** `Discrete(3)`: 0 flat, 1 long, 2 short (same side = hold). Sizing and the 3 × ATR stop are the M2 risk controller. Rules outside the model, every override counted: daily loss brake 2% (forced flat until the next gold trading day), no new entry when the spread of bar t is above 3 × the TRAIN median for that UTC hour, no new entry within 1 hour of the daily break. The 5% total drawdown brake of plan §12 is a demo rule (M7/M8), not used in research runs.
- **D-060 Reward.** `r = 100 * log(E_t+1 / E_t) - 10 * max(0, DD_t+1 - DD_t)` on equity after all costs (lambda_dd = 10 is "small": a 1% new drawdown costs 0.1 extra on top of the 1.0 log term). No trade or win-rate reward. The last decision of an episode is flat (exit cost paid). Equity <= 0 ends the episode with reward −100. `VecNormalize` is not used (inputs already scaled, reward already scaled: no double scaling).
- **D-061 Harder world (training only).** Per episode: spread × U(0.8, 2.0), slippage × U(0, 2), commission and swap × U(0.8, 1.2), input noise 3% of each input's TRAIN std, and a 5% chance per step that the fill uses the previous step's choice. Episodes: 1,000 H1 steps, random start inside TRAIN, never crossing its end. Validation, stress and reports use realistic costs, deterministic policy.
- **D-062 PPO defaults (starting point, plan §9.5).** SB3 `MlpPolicy` [128, 128], gamma 0.99, n_steps 2,048 per env, batch 256, 10 epochs, ent_coef 0.005, learning rate 3e-4 with linear decay, 8 `SubprocVecEnv` environments, 2,000,000 steps per seed. Validation every 100,000 steps; the checkpoint with the best **validation Sharpe** is kept; early stop after 5 validations without improvement. 5 seeds (0–4).
- **D-063 Trial counting.** Each PPO seed is logged as one trial (kind `ppo`, params = config hash + seed). Conservative: 5 trials per configuration.
- **D-064 Model bundle.** `model.zip`, `scaler.json`, `bundle.json` (version 1). Load is refused if a file hash differs, or the input list/version/hash, action map, account inputs, environment (reward, brakes), risk, costs, account, symbol spec or data id differ. No override. Gate results are "not run" until M5.
- **D-065 Pipeline tests.** (a) Planted pattern: synthetic gold that rises in bars opening 00–11 UTC and falls 12–23 UTC (move about 9 × spread); an oracle on the time inputs makes Sharpe > 100 on validation, so a working pipeline must learn it. PPO must reach validation Sharpe > 2 with > 0 net. (b) Random walk: after training, the agent runs on 10 fresh random walks it never saw; the mean net profit must not be significantly above 0 (t < 2). (c) CLI train → bundle → load → evaluate on the XM fixture must give the same validation scores. All three need PyTorch (marker `torch`, `slow`). In the cloud, a scripted rule (not PPO) tests only the plumbing.

- **D-066 Local check (PC, 2026-12-13).** torch 2.15.0+cpu (126.6 MB), stable-baselines3 2.9.2, gymnasium 1.4.0 in `.venv`. `ruff check .` clean; `pytest -m "not live"` 345 passed, 2 deselected (live MT5), 0 skipped, 179 s. The 3 PPO pipeline tests pass (planted pattern 56 s, random walk 51 s, CLI cycle 3 s). Fixture smoke run OK (7 s). Real-data speed check, 1 seed: 212,992 steps in 83 s (about 2,560 steps/s; PPO stops at the end of a 16,384-step rollout). Best validation Sharpe in that short run −0.27 (meaningless, too short). It is logged as trial "speed-check". Full run estimate: about 14 min per seed, about 70 min for 5 seeds plus the importance step (not timed). No MT5 connection, no code change.

- **D-067 M4 result (full run, PC, 2026-12-13 13:14–13:37 UTC).** `python -m ai_trader train ppo --symbol GOLD`, run `20261213T131433Z`, commit `77474b2`. Training 1,003 s for 5 seeds (all early-stopped; best checkpoints at 100k, 600k, 100k, 200k, 500k steps). Validation Sharpe by seed: −0.89, −0.13, 0.91, 0.38, −0.48 (median −0.13; 2 of 5 profitable; G6 stress median −372 USD). Best active benchmark: trend 0.51. Verdict for PPO v1 on validation: **NO EDGE FOUND** (information only; the gates are run once in M5). Seed 2 bundle re-check: `eval-agent` reproduces Sharpe 0.906 / 752.40 USD exactly. 17 trials logged.

### Assumptions
- A-011 checked: the PPO test budget (150,000 steps, 4 envs) learns the planted pattern on the PC.

### Risks / known limits
- R-023 closed: the PPO code and the three pipeline tests ran on the PC (D-066).
- R-024 Each seed's checkpoint is chosen on validation, so the validation report is optimistic. It is information only; the gates run once on the sealed test in M5.
- R-025 The agent has risk brakes (daily loss, spread, daily break) that the M3 benchmarks do not have. The comparison is close, not exact.
- R-026 Real gold H1 ATR makes the 0.25% risk size close to XM's 0.01 lot minimum; some entries may be refused (`below_min_volume`). The report counts rejections.
- R-028 Overfitting or noise. In every seed validation gets worse after the best checkpoint; seeds 1 and 4 have train Sharpe 3.08 and 1.51 but lose on validation. Seeds agree on 40% of actions.
- R-029 The best seed is not a real edge yet. Seed 2 (0.91) is the best of about 50 checkpoints chosen on validation, is 94% long, and earns most of its profit from two long holds in the 2023–24 rally (close to buy-and-hold in a rising market). Seed 3 earns from very long shorts and loses 1,503 USD with a 1-bar delay.
- R-030 Early stopping with patience 5 and validation every 100k steps stopped every seed by 1.1M steps; seeds 0 and 2 were best at the first check. The "best" checkpoint may be an almost untrained policy that got lucky.
- R-031 The agent trades often (259–688 trades on validation, 9–25 per month) and pays 270–680 USD in costs, more than the trend benchmark (138 trades).
- R-027 Training time measured (D-066): about 70 minutes for 5 seeds. Over 30 minutes, so the owner starts it.

## 2026-12-13 — M3 (local thread, benchmark report on real data)

No MT5 connection. Only the proven XM H1 snapshot in `datasets/` and the M1 spread profile were read. The sealed test was not used.

### Decisions
- **D-051 Spread-profile floor in M3 reports.** The first real run stopped (fail closed): 20 H1 bars (2017-03 to 2021-07, all in TRAIN) have spread 0, so D-030 found no spread source. Fix: `eval benchmarks` now passes the M1 XM spread profile (`reports/m1/spread_profile_mt5_xm_GOLD.csv`, column `median`, by UTC weekday and hour) as the D-030 "profile floor", to both the inputs (`spread_atr`) and the simulator, also in the stress runs. This is the rule already written in D-030, not a new cost model. Effect on the whole snapshot: mean cost spread 35.6 → 36.2 points (+2%); the profile is above bar spread × 1.12 on 28% of bars. The command refuses to run if the profile is missing, non-positive, or was built from another snapshot. The report records the profile source.
- **D-052 Bug fix.** `eval benchmarks` looked for snapshots under `datasets/xm/`; the data pipeline writes `datasets/mt5_xm/`. It now uses the pipeline's constant (test: `tests/unit/test_eval_cmd.py`).
- **D-053 Real splits (snapshot `20261213T001947Z`, data id `b1e403b4ca8a3ac8`, 67,639 bars, warm-up 459 bars).** TRAIN 2015-07-27 .. 2022-05-09, VALIDATION 2022-05-24 .. 2024-08-26, SEALED TEST 2024-09-10 .. 2026-12-11 (not opened). 12 walk-forward folds. These dates are fixed for M4–M5 (protocol §1).
- **D-054 Benchmark selection on validation.** trend = EMA 50/200, breakout = Donchian 120, SMC rules = max hold 48, GBM = threshold 0.60. Best active benchmark on validation: **trend** (Sharpe 0.51). 11 trials logged in `reports/trials.jsonl` (of the 300 budget).

### Risks / known limits
- R-020 Benchmarks are weak on real data. Buy-and-hold lost 101 USD on validation although gold rose 36%: positions are small (0.25% risk, 3 × ATR stop), it was stopped 14 times, and long swap plus spread cost 690 USD. So G3 ("beat buy-and-hold over all folds", buy-and-hold WF Sharpe −0.39) is a low bar; G2 (Sharpe ≥ 0.7 and ≥ best active benchmark) is the hard gate.
- R-021 The trend benchmark is good on validation (Sharpe 0.51) but bad over all walk-forward folds (−0.43, 33% profitable). One good period, not a stable edge.
- R-022 SMC rules (−1.07) and GBM (−0.94) lose on validation after costs. GBM trades a lot (663 trades, turnover 509 × balance).
- R-016 is closed (real-data report ran).

## 2026-12-13 — M3 (cloud thread)

### Decisions
- **D-050 Owner approval (2026-12-13 02:00 UTC).** The owner chose "Yes, approve both" for the SMC rules (protocol §4, §5) and the gates G1–G9 with the trial budget (protocol §8). `docs/RESEARCH_PROTOCOL.md` is now **frozen**. The gates never change after M4 starts. D-043 and D-048 are approved.
- **D-040 Where M3 lives.** `src/ai_trader/features/` (inputs, SMC, scaler), `src/ai_trader/benchmarks/` (plan §10 items 1–7), `src/ai_trader/evaluation/` (splits, runner, metrics, stress, gates, trials, report, chart). New command: `python -m ai_trader eval benchmarks [--fixture]`. No order code, no MT5.
- **D-041 Inputs v1.** 65 inputs in the library, default list `V1_INPUTS` = 48 (market 18, context 8, time 7, SMC 15). Position and account inputs come from the simulator state and are added by the M4 environment. Version `m3-v1`; a list hash is saved with every report.
- **D-042 Higher timeframes.** H4 and D1 are built from H1 bars on the clock "New York + 7 h" (a trading day ends at the 17:00 New York break; Sunday evening is Monday). Not from broker time, because XM's offset follows EU DST while the gold day follows New York. A higher bar is used only after its last H1 bar has closed. D1 trend uses EMA 10/20 days, H4 uses EMA 20/50 (shorter D1 spans keep the warm-up near 20 trading days).
- **D-043 SMC rules.** Exact definitions in `docs/RESEARCH_PROTOCOL.md` §4 and `features/smc.py`: swing k = 3, strict on the left and "at least as high" on the right (first of equal tops), confirmed k bars later; BOS/CHoCH on closes; each level breaks once; FVG fill = touch of the far edge; sweeps only against unbroken levels. Order blocks not built (optional). Approved (D-050).
- **D-044 Splits.** Trading days, 60/20/20, embargo 10 trading days, the warm-up day is dropped. Walk-forward 756 / 126 / 126 trading days inside TRAIN + VALIDATION.
- **D-045 Sealed test is locked.** The report code refuses any span that reaches the sealed test. Benchmarks are run on it only once, in M5, with the final candidate.
- **D-046 Benchmark details.** Same simulator, 0.25% risk sizing and 3 × ATR stop for all. Buy-and-hold buys again after a stop. Rule exits (SMC "stop beyond the swing") are decided at a bar close and filled at the next open; the simulator's emergency stop stays on. Each run ends flat. Rows with a missing input keep the position. Tuning grids are fixed in `benchmarks/registry.py`; each tuned variant of benchmarks 4–7 is one trial; the controls (flat, random, buy-and-hold) are not trials.
- **D-047 Gradient boosting.** scikit-learn `HistGradientBoostingClassifier` (new runtime dependency `scikit-learn>=1.4`, about 120 MB with SciPy; small enough, no approval needed). Triple barrier ±2 ATR, 24 bars, both barriers in one bar = the bad case. Purge: train rows whose label reaches the embargo before the predicted span are dropped.
- **D-048 Gates and budget (proposal).** Plan defaults G1–G9. Trial budget 300 for M4 + M5; G2 floor +0.1 per started 100 extra trials. G6 stress = spread × 1.5 + 10 points slippage. G3 compares with the simulated buy-and-hold (same risk rules). DSR uses the logged trial count and the variance of their per-day validation Sharpe. Numbers are in a `gate-thresholds` block in the protocol and a test checks the code matches. Approved (D-050).
- **D-049 Report chart.** A plain SVG (no plotting dependency) plus a CSV table of the same curves.

### Assumptions
- A-009 Session hours by UTC (Asia 00–08, London 07–16, New York 12–21) are good enough as inputs; they ignore DST on purpose.
- A-010 The 10-day embargo is longer than any label horizon (24 bars ≈ 1 day). Inputs are causal, so lookback overlap does not leak.

### Risks / known limits
- R-016 The real-data benchmark report has not run yet (needs the local PC and the proven snapshot). Only the 10-week fixture and synthetic data were used in the cloud.
- R-017 The sealed test (about autumn 2024 – December 2026) is a strong gold rally. Buy-and-hold will look good there; G2 compares only with active benchmarks, G3 uses walk-forward folds.
- R-018 The SMC rule benchmark trades rarely (2 trades on the 10-week fixture). It may have too few trades on validation to judge.
- R-019 Swing levels use the latest confirmed swing even if it is lower than an older one. Simple, but not every SMC style does this.

## 2026-12-13 — M2 (local thread, MT5 cross-check)

Owner approved a read-only MT5 connection for this check (2026-12-13). Only `order_calc_profit` / `order_calc_margin` were called. No orders, no settings changed.

### Decisions
- **D-038 Real leverage and margin rate.** The XM demo account reports leverage **100** (margin mode 2, retail hedging). MT5 `order_calc_margin` matches the simulator with margin rate **1.0** on all 8 cases (ratio 0.99999–1.0001, only cent rounding). So the D-035 defaults are now confirmed values, not placeholders. R-010 is closed.
- **D-039 Cross-check result.** `sim mt5-crosscheck --symbol GOLD` passed 8/8 cases (buy and sell, 0.01–2.345 lots, prices 2000–4250). Profit differences are below 0.01 USD (MT5 rounds money to cents). Report: `reports/m2/mt5_crosscheck.json` (git-ignored, local only).

### Risks / known limits
- R-014 Leverage was read once on 2026-12-13. The broker may change leverage later (not checked). The cross-check command reads the live value each time; re-run it before demo (M7/M8).
- R-015 Swap is still not checked against MT5 (no calculator for it, A-007). Check in demo statements later.
- The M1 live tick clock check could not run: market closed (Sunday). Still open.

## 2026-12-13 — M2 (cloud thread)

### Decisions
- **D-027 Where the simulator lives.** `src/ai_trader/environments/` (specs, market hours, market data, simulator, MT5 cross-check maths) and `src/ai_trader/risk/sizing.py` (stop and sizing). Plain Python engine; the Gymnasium wrapper comes at M4 with the agent (no new dependency now).
- **D-028 Timing.** Decide at the close of bar t with data up to t. Fill at the open of t+1. Order inside a step: swap → gap stop at the open → target fill → intrabar stop → mark at the close (long at bid, short at ask).
- **D-029 When a fill is allowed.** Only if bar t+1 opens exactly when bar t closes, and inside market hours (Sun 18:00 – Fri 17:00 New York, daily break 17:00–18:00 New York). Otherwise the position is kept and the reason is logged: `market_closed` (daily break, weekend), `stale_data` (bars missing that the calendar expects, for example a holiday) or `outside_hours`. So the last bar before a break cannot open or close a trade. Stops still fill at the next open (they are server-side in demo).
- **D-030 Cost spread.** Per bar: `max(bar spread × 1.12, ask−bid at the open if ask prices exist, profile floor, min) × stress`. A bar with no spread source is an error (fail closed). `spread_uplift < 1` or `spread_stress < 1` is rejected. Prices are bid; buys pay the spread.
- **D-031 Slippage and commission.** Default slippage 5 points (0.05 USD) against us on every fill, stops included. Commission default 0 USD per lot per side (XM standard account). Both are config.
- **D-032 Swap.** XM GOLD uses swap in points (`swap_mode` 1): money = points × point × contract × lots (−74.84 / +17.79 USD per lot per night in the fixture). Charged at each **server** midnight (`time_raw`, the broker clock) that a position is held through. Rollovers that end Monday–Friday pay 1×, the day in `swap_rollover3days` (3 = Wednesday) pays 3×, Saturday and Sunday pay 0. So one week = 7 swap days.
- **D-033 Emergency stop.** 3 × ATR(14) from the entry fill, simple-mean ATR of bars up to t. Long stop fills when bid low ≤ stop; short when ask high (bid high + spread) ≥ stop. A gap through the stop fills at the open (worse price). No take-profit. After a gap stop the same side is not re-entered in that step.
- **D-034 Sizing.** Lots = min(0.25% of equity / (stop distance × 100), 1.0× equity notional, 50% of free margin / margin per lot, volume max), rounded **down** to the 0.001 step. Below 0.01 lots: no trade (`below_min_volume`, `exposure_cap` or `insufficient_margin`). `risk_fraction` above 0.5% is rejected. `fixed_lots` exists for benchmarks and cost tests and is capped the same way.
- **D-035 Margin.** MT5 CFD-leverage formula: lots × 100 × price × margin rate / leverage. Defaults leverage 100, margin rate 1.0 are **placeholders** until the local cross-check reads the real values.
- **D-036 Equity ≤ 0.** Close at the bar close and halt the run (fail closed). No broker stop-out model.
- **D-037 New commands.** `python -m ai_trader sim fixture-run` (offline demo run on the XM fixture) and `python -m ai_trader sim mt5-crosscheck --symbol GOLD` (local, read-only, calculators only; needs the owner's MT5 OK, already given for read-only in D-015). `connectors/mt5_readonly.py` gained `calc_profit` / `calc_margin` (`order_calc_profit` / `order_calc_margin`, allowed by CLAUDE.md).

### Assumptions
- A-005 5 points of slippage per fill is enough for H1 market orders on XM GOLD. Not measured yet (only possible in shadow/demo).
- A-006 The XM demo account has no commission on GOLD.
- A-007 XM charges swap at 00:00 server time, triple on Wednesday, and charges the Friday rollover once. Swap is not covered by `order_calc_*`; check in demo statements later.
- A-008 Margin uses the open price given to the calculator (MT5 uses ask for buys and bid for sells).

### Risks / known limits
- R-010 Leverage and margin rate are guesses until the local cross-check. Sizing is mostly limited by the 0.25% risk rule, so the effect is small, but margin rejections may be wrong.
- R-011 Holidays are not in the calendar; missing holiday bars count as stale data (hold). Safe, but trades near holidays are skipped.
- R-012 Spread inside a bar is one number per bar. Fast markets (news) can have wider spreads; stress tests (M3/M4) must raise `spread_stress`.
- R-013 No partial fills, no requotes, no broker stop-out. The stop is assumed to fill with only the normal slippage.

## 2026-12-13 — M1 (local thread, Windows PC)

### Decisions
- **D-015 Owner approvals (2026-12-13).** The owner said "MT5 yes" to a read-only connection. On Dukascopy the owner was unsure; we start with MT5 only.
- **D-016 Data dependencies.** Runtime deps: `numpy`, `pandas>=2.2`, `pyarrow>=15` (installed: pandas 3.1.2, pyarrow 26.0.1, numpy 2.5.5). Small installs, no approval needed.
- **D-017 Bar table.** `time_raw` (naive, as the source wrote it), `utc_offset_h` (nullable), `time_utc` (aware UTC, null until proven), bid OHLC, `spread_points`, `tick_volume`, optional ask OHLC. MT5 times are never treated as UTC until proven.
- **D-018 Snapshots.** `datasets/<source>/<symbol>/<tf>/<UTC id>/bars.parquet + manifest.json + gaps.json`. Never overwritten. Read checks SHA-256 and row count. `time_basis` is `unproven`, `proven_offset` or `source_utc`.
- **D-019 Time proof method.** Rule fit over weekly evidence: one rule out of {fixed, base+US DST, base+EU DST}, base −5..+5, must match every clear week; zero or several matches = unclear (stop). Evidence: (a) Dukascopy UTC H1 return lag per week (strong, built, not run), (b) gold session anchors: Sunday open 18:00 and daily pause 17:00 New York (medium), (c) live tick vs PC clock.
- **D-020 Dukascopy.** Their Terms of Use (§3, read 2026-12-12) forbid automated downloading without written consent, and limit downloads to personal, non-commercial use. So: no downloader script. Only an importer for files the owner downloads by hand. No Dukascopy data in fixtures (synthetic look-alike files only).
- **D-021 XM time offset.** Proven for raw dates from 2015-06-28: UTC+2 in winter, UTC+3 during EU summer time. Strength medium (session anchors only). Bars before 2015-06-28 are not proven and are left out of the proven snapshots.
- **D-022 Bar request cap.** Ask MT5 for at most 1,000,000 bars; the terminal rejects 10,000,000 (its "Unlimited" setting) with "Invalid params". `hit_bar_limit` = returned ≥ requested.
- **D-023 Forming bar.** Always drop the last bar from `copy_rates_from_pos` (it may still be forming). On weekends this drops one complete bar; accepted (fail closed).
- **D-024 Symbol.** XM demo uses `GOLD` (not `GOLD#`). Auto pick order: GOLD, GOLD#, XAUUSD, XAUUSD#; else ask for `--symbol`. Symbols are never added to Market Watch by code.
- **D-025 Spread cost.** The MT5 bar `spread` field is the lowest spread of the bar (115/115 hours vs ticks). M2 must use at least bar spread × 1.12 (measured mean tick / bar), plus stress.
- **D-026 Fixtures.** Committed: one real XM GOLD H1 slice (2024-02-25..2024-05-04, 1,127 bars, covers US and EU DST start) and the symbol specs (no account data).

### Assumptions
- A-003 Gold's daily pause is 17:00–18:00 New York and the week opens Sunday 18:00 New York (CME/OTC convention). The session-anchor proof depends on it.
- A-004 The PC clock is synced (needed only for the live tick check).

### Risks / known limits
- R-006 Time proof is medium strength until a reference feed (Dukascopy) or a live tick check confirms it.
- R-007 XM "H1" before 2013 is daily-only; before mid-2015 the offset is unproven. Usable history is about 11.5 years.
- R-008 The spread uplift (1.12×) was measured on one week in December 2026; it may differ in fast markets.
- R-009 XM history can change (broker re-writes). Snapshots are immutable, so a re-download is a new snapshot to compare.

## 2026-12-12 — M0 (local thread, Windows PC)

### Decisions
- **D-012 Local Python.** The project `.venv` uses the owner's existing Python 3.12.3 (64-bit, user install). System Python (3.13) was not changed. `MetaTrader5` 5.0.6231 installed from a cp312 wheel.
- **D-013 Owner autonomy (repeat for local threads).** The owner said (2026-12-12): threads start and work without waiting for "start". Safety go-aheads in `CLAUDE.md` still apply.
- **D-014 Environment report** lives in `docs/ENVIRONMENT_REPORT.md` (not `reports/`, which is git-ignored). It holds no account data.

### Assumptions checked
- A-001 checked: `python` on PATH is a real install (3.13.5), not the Store stub. The hook runs with it (stdlib only).
- A-002 checked: `${CLAUDE_PROJECT_DIR}` in `args` works. The hook blocked a Write and a PowerShell call in this thread (see `docs/ENVIRONMENT_REPORT.md`).

### Risks / known limits
- R-004 The hook needs `python` on PATH. If the owner removes Python 3.13 or changes PATH, every checked tool call is blocked (fail closed) until fixed.
- R-005 MT5 terminal version (5.0.0.5833) was read from the exe file only. Demo vs real account was not checked; that needs an approved read-only connection.

## 2026-12-12 — M0 (cloud thread)

### Decisions
- **D-001 Repo docs.** `CLAUDE.md` (root) and `docs/PROJECT_MASTER_PLAN.md` are copied unchanged from the owner's files (plan edition 2.0).
- **D-002 Owner autonomy.** The owner said: inside an approved thread, start working without asking again for each step. Hard go-aheads (MT5 connection, downloads over 1 GB, training over ~30 min, M7/M8, changes to `tests/safety/`, `.claude/`, `.github/`, `CLAUDE.md` after M0) still need the owner's OK.
- **D-003 Python.** `requires-python = ">=3.11,<3.13"`. `MetaTrader5` 5.0.6231 on PyPI has wheels for cp311 and cp312 (checked 2026-12-12). `doctor` fails on other versions.
- **D-004 No runtime dependencies in M0.** Config uses stdlib `tomllib` + dataclasses. Dev extra: `ruff`, `pytest`. `mt5` extra: `MetaTrader5; platform_system == 'Windows'`. PyTorch and SB3 come at M4.
- **D-005 Modes.** Only `offline_sim` is accepted in M0. `shadow_demo` is added at M7, `demo_execution` at M8. There is no real-money mode. Unknown config keys are an error.
- **D-006 Safety scanner** lives in `src/ai_trader/safety/scanner.py` (stdlib only), so tests, `doctor` and the hook share one rule set. Forbidden names are built from string parts so the scanner and tests don't trip themselves. Variable names matter too: the scanner flags any name that starts with the trade-action prefix.
- **D-007 Scanner rules.** Regex on all code files (order send/check APIs, trade-action constants, `mt5.`/`MetaTrader5.` Buy/Sell/Close calls, MQL5 order functions and trade class) plus Python AST rules (MT5 imports only in `connectors/` and only inside functions, aliased helper calls, `getattr` with helper/order names, `import_module`/`__import__` of MT5). Code that does not parse is a finding (fail closed). `order_calc_profit` / `order_calc_margin` are allowed.
- **D-008 Allowlist.** `ALLOWED_ORDER_CODE_DIRS = ()` in the scanner, and a safety test asserts it stays empty. At M8 the owner (not Claude) edits it and the hook.
- **D-009 Hook.** `.claude/settings.json` runs `python .claude/hooks/block_order_code.py` (exec form) on `Write|Edit|MultiEdit|NotebookEdit|Bash|PowerShell` with `onFailure: "block"`. It blocks with exit code 2 plus a `deny` decision. It is stricter than the scanner: any `.Buy(` / `.Sell(` / `.Close(` call in an edit or command is blocked, because aliases can't be tracked in partial code. Bad input or a missing scanner blocks the call.
- **D-010 Logging.** UTC timestamps; optional JSON-lines file; a redaction filter masks values after `password`, `login`, `account`, `api_key`, `token`, `secret`.
- **D-011 CI.** GitHub Actions on Ubuntu and Windows, Python 3.11 and 3.12: `ruff check .`, `pytest tests/safety`, `pytest -m "not live"`, `doctor --offline`. No MT5 extra in CI.

### Assumptions
- A-001 The owner's PC has `python` on PATH for the hook (exec form runs `python`). If it resolves to the Windows Store stub, the hook fails and, with `onFailure: "block"`, blocks every checked tool call. To be checked in the local thread.
- A-002 `${CLAUDE_PROJECT_DIR}` in `args` is expanded by Claude Code (exec form, per the hooks docs, 2026-12-12).

### Risks / known limits
- R-001 Static scanning can be fooled by deliberate obfuscation (for example string building at runtime). It is a guard against mistakes, not against a determined attacker. Owner review and CI are the other layers.
- R-002 The hook blocks harmless commands that only mention a forbidden name (for example a `grep` for it). Accepted: fail closed.
- R-003 Cloud threads do not run the hook. Only the scanner tests and CI protect cloud work.
