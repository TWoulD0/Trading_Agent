# Research protocol

**Status: DRAFT (M3, 2026-12-13). Not frozen yet.**
It becomes frozen when the owner approves it. The approval and its date go in
`docs/DECISIONS.md`. After that, nothing here changes before M4 ends except by a new
owner decision, and the gates (§8) never change after M4 starts (plan §11.4).

This file is the rule book for every result from M4 on. It is written **before** any
AI training, so "good" is defined before we see results.

## 1. Data

- Instrument: XM demo `GOLD`, H1 bid bars with the cost spread of plan §7.6 / D-030.
- Source: the newest proven XM H1 snapshot (`time_basis = proven_offset`), bars from
  2015-06-28 on (D-021). The snapshot id and `data_id` are written in the benchmark
  report and must be the same for every M4–M5 run.
- H4 and D1 context are built from these H1 bars (completed bars only, §3).

## 2. Splits (plan §11.1)

- Counted in **trading days**. A trading day ends at 17:00 New York (the gold daily
  break), so Sunday evening belongs to Monday.
- The first trading day starts after the input warm-up.
- TRAIN = oldest 60% of the days, then **10 trading days embargo**, VALIDATION = next
  20%, then 10 days embargo, SEALED TEST = the newest days (about 20%).
- Expected dates for about 11.5 years of data (exact dates come from the local run and
  go in `docs/PHASE_STATUS.md`): TRAIN about mid-2015 to mid-2022, VALIDATION about
  mid-2022 to autumn 2024, SEALED TEST about autumn 2024 to December 2026.
- Walk-forward folds live in TRAIN + VALIDATION only: train on 756 trading days (about
  3 years), 10 days embargo, validate on the next 126 trading days (about 6 months),
  roll forward 126 days. A last fold that would be cut short is dropped.
- Labels that look forward (gradient boosting) are purged: no train row may have a
  label window that reaches into the embargo before the predicted span.

## 3. Inputs (plan §9.2)

- Code: `src/ai_trader/features/`. Version `m3-v1`. Default list `V1_INPUTS`: 48 inputs
  in 4 groups (market 18, context 8, time 7, SMC 15). The full library has 65 inputs;
  more join only through ablation (plan §9.7).
- Every input is known at the close of bar *t*. A test removes and replaces the bars
  after *t* and checks that no input value at or before *t* changes
  (`tests/unit/test_features_future.py`). No raw prices.
- Scaler: z-score fit on TRAIN rows only, clipped to ±5; bounded inputs (flags, sin/cos,
  0..1 values) pass through. Saved with the model.
- Rows with a missing input after the warm-up are invalid: the policy keeps its current
  position there (fail closed).

## 4. SMC definitions (for the owner's review)

Swing width *k* = 3. Prices are bid. Code: `src/ai_trader/features/smc.py`.

| Concept | Exact rule | Known when |
|---|---|---|
| Swing high | Bar *j*'s high is higher than each of the 3 bars before it, and at least as high as each of the 3 bars after it. Of two equal tops only the first counts. | Close of bar *j*+3 |
| Swing low | The mirror, with lows | Close of bar *j*+3 |
| BOS up | A close above the latest swing high, when the structure was not down | That close |
| CHoCH up | A close above the latest swing high, when the structure was down | That close |
| BOS / CHoCH down | The mirror: a close below the latest swing low | That close |
| Structure | +1 after an up break, −1 after a down break, 0 before the first break. Each swing level can be broken only once | — |
| Bullish FVG | low[*t*] > high[*t*−2]. The zone is from high[*t*−2] to low[*t*] | Close of *t* |
| Bearish FVG | high[*t*] < low[*t*−2]. The zone is from high[*t*] to low[*t*−2] | Close of *t* |
| FVG filled | Bullish: a later low reaches the zone bottom. Bearish: a later high reaches the zone top. Filled zones and zones older than 500 bars are dropped | — |
| Bearish sweep | high[*t*] goes above the latest unbroken swing high, but the close is back below it | Close of *t* |
| Bullish sweep | low[*t*] goes below the latest unbroken swing low, but the close is back above it | Close of *t* |
| Order blocks | Not built yet (optional, later) | — |

The same rules run on completed H4 bars for the H4 SMC inputs.

## 5. Benchmarks (plan §10)

All use the same simulator, costs and risk rules (0.25% risk per trade, 3 × ATR emergency
stop, D-033/D-034). Code: `src/ai_trader/benchmarks/`.

| # | Benchmark | Variants tried (each is a trial) |
|---|---|---|
| 1 | Always flat (must be exactly 0) | — |
| 2 | Seeded random (negative control) | seeds 0–4, the median seed is reported |
| 3 | Buy-and-hold (always long; buys again after a stop) | — |
| 4 | Trend | EMA 20/50, EMA 50/200, momentum 120 bars, momentum 480 bars |
| 5 | Breakout | Donchian 24, Donchian 120, previous-day high/low |
| 6 | SMC rules | sweep window 6 bars; max hold 24 or 48 bars |
| 7 | Gradient boosting | triple barrier ±2 ATR, 24 bars; threshold 0.55 or 0.60 |

**SMC rule benchmark (for the owner's review).** LONG when all three are true at the
close of a bar: (1) the H4 structure is up; (2) a bullish sweep happened on H1 in the
last 6 bars; (3) a new bullish FVG formed on this bar. Exit when the close goes below the
lowest low since the sweep, or the H1 structure turns down (CHoCH down), or after the
max hold. SHORT is the mirror. The 3 × ATR emergency stop also stays on.

- Tuning: only on VALIDATION. The variant with the best validation Sharpe is selected
  per benchmark. "Best active benchmark" = the best of 4–7.
- **The sealed test is never used in M3 or M4.** The code refuses any run that reaches
  it. Benchmarks run on the sealed test only once, in M5, together with the final
  candidate, with the variants already selected on validation.

## 6. Costs and stress tests

- Validation and test use realistic costs: the M2 defaults (spread = max(bar spread ×
  1.12, …), slippage 5 points per fill, commission 0, swap on).
- Stress cases: spread × 1.5 + 10 points extra slippage (gate G6), spread × 2,
  slippage × 3 (15 points), 1-bar delayed fills.

## 7. Metrics (plan §11.3)

Net profit, net and annual return, Sharpe and Sortino (daily returns, × √252), Calmar,
max drawdown, profit factor, trades, win rate (information only), average win and loss,
exposure, long/short share, turnover, costs paid, worst month, P&L by volatility regime
(ATR ratio above or below 1) and by D1 trend, and the stress results.

## 8. Gates (plan §11.4)

Failing any gate means **NO EDGE FOUND**. Missing evidence fails the gate.

| # | Gate | Pass if |
|---|---|---|
| G1 | Net profit after all costs, sealed test | > 0 |
| G2 | Sharpe after costs, sealed test | ≥ 0.7 **and** ≥ the best active benchmark (4–7) on the sealed test |
| G3 | Versus buy-and-hold | Higher Sharpe than buy-and-hold over all walk-forward folds combined |
| G4 | Max drawdown, sealed test | ≤ 10% |
| G5 | Trades in the sealed test | ≥ 100 |
| G6 | Cost stress: spread × 1.5 + 10 points slippage, sealed test | Net profit > 0 |
| G7 | Walk-forward folds that are profitable | ≥ 60% |
| G8 | Seeds | ≥ 4 of 5 seeds profitable on validation, or the ensemble of all 5 passes |
| G9 | Multiple testing | All trials logged and the Deflated Sharpe Ratio reported |

**Trial budget.** 300 trials for M4 + M5 together (benchmark tuning counts). If more
are used, the G2 Sharpe floor goes up by 0.1 for each started 100 extra trials (301–400
trials: 0.8; 401–500: 0.9; …). The Deflated Sharpe Ratio uses the number of logged
trials and the spread of their validation Sharpe ratios. Trial log:
`reports/trials.jsonl` (stays on the PC).

The code (`src/ai_trader/evaluation/gates.py`) must use exactly these numbers. A test
reads this block:

```gate-thresholds
g2_min_sharpe=0.7
g4_max_drawdown=0.10
g5_min_trades=100
g7_min_profitable_folds=0.60
g8_min_profitable_seeds=4
g8_seeds=5
trial_budget=300
g2_tighten_per_100_extra_trials=0.1
```

## 9. Sealed-test rule (plan §11.2)

Run it **once**, for the final candidate(s) chosen before it is opened, together with
the benchmarks. The result stands. If anything changes afterwards, the test is "used",
and new unseen data is needed (for example future months from shadow mode).

## 10. Reports

`python -m ai_trader eval benchmarks` (local PC, real data) writes
`reports/m3/<snapshot id>/benchmark_report.{json,md}`, `equity_validation.csv` and
`equity_validation.svg`. Same data and config give the same report.
