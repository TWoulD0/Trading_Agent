# Lessons so far (written 2026-12-15, before M5e)

Short summary of what every experiment up to M5c taught us. Details and numbers are in
`docs/DECISIONS.md` and `docs/PHASE_STATUS.md`. All results are on VALIDATION
(2022-05-24..2024-08-26) or the walk-forward folds; the sealed test (2024-09-10..
2026-12-11) has never been opened.

## What we tried and what happened

| Experiment | Result | Key number |
|---|---|---|
| M3 benchmarks (trend, breakout, SMC, gradient boosting) | No benchmark stable | Best validation Sharpe 0.51 (EMA 50/200), but every walk-forward Sharpe < 0 |
| M4 PPO v1 (5 seeds) | NO EDGE FOUND | Median validation Sharpe −0.13, 2 of 5 seeds profitable, seeds agree on 40% of actions |
| M5 PPO with cost penalty, deciding every 4 / 12 hours, 5-seed vote | NO EDGE FOUND | Best (every 12 h) passed the screen with only 20 trades, then failed walk-forward (−0.41 vs buy-and-hold −0.39; 4 of 12 folds) |
| M5b EUR/USD benchmarks | NO EDGE FOUND | Every active benchmark loses; spread is 14% of an hourly move (gold 8%) |
| M5c slow rules (H4, D1) | NO EDGE FOUND | Spread problem gone, but swap eats the trend (D1 buy-and-hold: +1,941 USD from price, −1,885 USD swap) |
| M5d chart pattern finder (558 candidates) | NO EDGE FOUND | 0 passed the TRAIN scan; only 16–18 were positive after costs |
| M5c automatic PPO search (40 setups, 240 trials) | NO EDGE FOUND | Best team Sharpe 1.32 on only 37 trades; best luck check (DSR) 0.17 (needs 0.95) |

## Lessons

1. **Costs decide almost everything.** On XM gold H1 the spread is about 7% of an hourly
   move, so a fast strategy must win by more than that on every trade. Slow strategies
   avoid the spread but pay the long swap (about 13% a year of the position value).
2. **Few trades + high Sharpe = luck.** Every "good" result so far had 5–50 trades. After
   about 300 tries, the Deflated Sharpe Ratio says such a result is expected by chance.
   We keep the rule: at least 100 trades and DSR ≥ 0.95.
3. **One period is not enough.** The 2023–24 gold rally made anything that was mostly long
   look good on VALIDATION. The walk-forward folds (2018–2024) removed every such result.
4. **More of the same does not help.** More PPO setups, seeds or network sizes gave the
   same answer. A vote of 5 copies of the same agent (M5) did not create an edge either,
   because the copies made the same mistakes.
5. **The agents never managed trades.** They could only be long, short or flat each hour,
   with a fixed emergency stop at 3 × ATR. No take profit, no break-even, no stop moves.
   The owner trades with a stop loss and moves it step by step (1R → break-even, 2R → 1R).
   This was never tested. That is the gap M5e fills.
6. **Inputs were mostly "where is the price now".** Trend, support / resistance, breakout
   and failed breakout as a trader sees them (from confirmed swings) were not inputs yet.

## Result of M5e (added after the PC run, 2026-12-15 UTC)

NO EDGE FOUND: 0 of 24 setups passed (D-139). New lessons:

- **A stop ladder changes the shape of the result, not the edge.** With the same entries,
  the owner's ladder was about as good as a fixed stop (median walk-forward Sharpe −0.54
  against −0.48). A 3R take profit made it worse (−0.99).
- **A good period is not an edge.** 10 of 24 setups made money on VALIDATION (2022–2024),
  but all 24 lost money on TRAIN (2015–2022).
- **Voting did not fix weak rules.** The team of five different rules was worse than its
  best member.

## EUR/USD with the same tools (added 2026-12-16)

NO EDGE FOUND (D-144). All 24 managed setups lost on TRAIN and in walk-forward. The spread
is 16% of an hourly move there, about twice the gold share. So a new market helps only if
its costs are small compared with its moves: check that number first.

## Silver, US500, US100 and oil (added 2026-12-16)

NO EDGE FOUND (D-148). Lessons:

- **The same rules fail the same way on every market.** 0 of 558 patterns passed on any of six
  markets, even when the overnight fee is removed (checked on TRAIN).
- **Silver is the most expensive market here:** its spread was about 66% of an hourly move on TRAIN.
- **A strange control result can show a bug in the costs.** Buy-and-hold on US500 lost money
  while the index rose 76%. Reason: today's overnight fee was charged on old, much lower
  prices (D-149). Slow rules should be tested again after this is fixed.

## Slow rules with the corrected overnight fee (added 2026-12-16)

NO EDGE FOUND (D-152). The old fee was too high and the fix made almost every result better,
but no rule passed. On US500 and US100 the winning rules did worse than simply holding the
index. **Always compare with buy-and-hold:** a rule that earns less than holding adds nothing.

## Small charts: 1, 5, 15 and 30 minutes (added 2026-12-16)

NO EDGE FOUND (D-158). All 96 setups lost money, and no pattern passed. The price moves less
in a small bar, but the spread stays the same. So one trade costs 14% of a normal bar move on
the 30-minute chart, 20% on 15, 38% on 5 and **96% on the 1-minute chart**. **Smaller chart =
more trades = more costs.** Before costs the rules are near zero, so there is no hidden signal.

## What this means for M5e

- Trade management changes **how** a trade ends (cut losers, keep winners). It cannot
  turn a random entry into an edge: on random prices a stop and a target only add costs.
  So M5e tests **entry rules with a reason** (structure) × management, and keeps a
  "plain" control (fixed stop, time exit) to see what the management itself adds.
- The test list is fixed before any result (24 setups = 24 trials), with its own
  owner-approved budget of 100 trials. The luck check still counts **every** trial ever
  logged, and the Sharpe pass mark is 0.8 because the total goes over 300.
- Inside one hour we do not know if the high or the low came first, so the simulator
  always takes the worst case. This makes the results a little too pessimistic, never
  too optimistic.
- Rules that vote together (the owner's "swarm") only help if the voters are different.
  M5e's vote team uses five different rules, fixed in advance.
