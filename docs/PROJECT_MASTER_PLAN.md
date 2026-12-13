# AI TRADER — MASTER PLAN (Claude Code edition)

**Edition:** 2.0 — 2026-12-12. Replaces "Local Trading Agent — Master Design 1.0" (written for Codex).
**Owner:** TWoulD
**Built with:** Claude Code Projects (beta). Cloud threads write code, and local threads on the owner's Windows PC do the MT5 and training work.
**Status:** Design only. Nothing in this file has been built or verified yet.

> This is a research project. It does not promise a profitable AI.
> Its job is to **train the best trading AI we can, and tell the truth about how good it really is.**
> There is no real-money trading in this project.

---

## 0. Read this first

**For Claude (every thread):**

1. Read `CLAUDE.md` (repo rules) and `docs/PHASE_STATUS.md` (current milestone) before anything else.
2. Read only the sections of this plan that the current milestone lists (§14).
3. Work on **one milestone only**. Stop at its exit gate and report (§15). Never start the next milestone on your own.

**What changed from edition 1.0:**

| Change | Why |
|---|---|
| Written for Claude Code Projects instead of Codex | The owner uses Claude Code now |
| Training the AI is the main track (§9 is the biggest section) | The owner's main goal is an AI that trades well |
| Gold (XAU/USD on XM) instead of EUR/USD | It's the owner's market, and the owner already has XM gold tooling |
| The owner's SMC concepts become AI inputs and a benchmark | Puts the owner's trading knowledge inside the AI |
| Discrete actions first (flat / long / short) | Easier for PPO to learn, and fewer tiny trades |
| Pass/fail numbers are written before training (§11) | "Good" must be defined before we look at results |
| MT5 time zone must be proven, not assumed (§7.3) | MT5 bar times may be broker server time, not UTC |
| Longer history from Dukascopy (§7.2) | More years and more market types make better training |
| Training in a "harder world" with random costs and noise (§9.6) | Makes the AI robust instead of lucky |
| Emergency stop-loss on every position, server-side in demo (§8.3, §12) | Protects positions if the PC, the internet or the bot dies |
| Demo runs 2–3 months minimum, and its job is to check that live matches the backtest (§13) | A short demo cannot prove profit |

---

## 1. Goal: what "good at trading" means here

The AI is **good** only if all of these are true:

- It makes money **after all costs** (spread, slippage, commission, swap) on data it has **never seen**.
- Its drawdown stays inside the limits.
- It works across different years and market types, not just one lucky period.
- It works across several random training seeds, not just one lucky run.
- It beats simple strategies. If a simple rule does as well, we use the simple rule.

These do **not** prove anything on their own: high training reward, high win rate, a nice backtest on training data, or one good demo week.

If the AI fails the gates (§11), the correct result is **NO EDGE FOUND**. Trading stays off. We then use what we learned (new inputs, more data, another timeframe) to try again, and every new try is counted as a trial.

---

## 2. Fixed decisions

| Area | Decision |
|---|---|
| PC | Windows, NVIDIA RTX 3060 12 GB, Intel i5-12400F (6 cores / 12 threads), 16 GB RAM, 500 GB SSD |
| Broker | XM **demo** account in the MetaTrader 5 terminal, using the official `MetaTrader5` Python package |
| Instrument | Gold. Resolve the exact XM symbol at runtime (for example `GOLD`, `GOLDmicro`, or `XAUUSD` with a suffix). Never hard-code it |
| Timeframe | Decisions on **completed** H1 candles. H4 and D1 are used only as context |
| Training | Fully local: Gymnasium simulator + Stable-Baselines3 (PyTorch). No LLM in the decision loop |
| First model | PPO (MLP) with discrete actions. Later: RecurrentPPO, SAC/continuous actions, ensembles, but only if they beat PPO on validation |
| Modes | `offline_sim` → `shadow_demo` → `demo_execution` (separately approved). **No real-money mode in this project** |
| Code host | Private GitHub repo on github.com (Claude Code Projects need it for cloud threads) |
| Data and models | Stay on the PC (`datasets/` and `artifacts/` are git-ignored). Only small test fixtures go in git |
| Old `gold_bot` scaffold | Reference only (Appendix A). Do not import its order code or its AI-analyst code |

---

## 3. Safety rules (must always hold)

1. **No order code before M8.** No `order_send`, `order_check`, `TRADE_ACTION_*` order requests, or the `MetaTrader5` package's `Buy` / `Sell` / `Close` helpers anywhere in the repo's code until the owner approves M8 in writing. No "quick test trade". Reading the docs about them is fine. `order_calc_profit` and `order_calc_margin` are allowed (they only calculate).
2. **Demo only, forever.** When M8 exists, refuse to send unless all of these hold, and check them again right before every order: `account_info()` exists, `trade_mode` is `ACCOUNT_TRADE_MODE_DEMO`, the account fingerprint matches the approved demo (stored as a hash, never the number), the symbol is on the allowlist, the data is fresh, and the terminal has not reconnected or switched accounts. There is no override, flag, CLI option or hidden setting for real accounts.
3. **The AI never changes settings.** That covers MT5 settings (including the Algo Trading button), Windows security, the firewall, broker or account settings and passwords. The owner does these by hand.
4. **No secrets anywhere.** No passwords, account numbers or API keys in code, logs, prompts, PRs or reports. Read-only MT5 work uses the terminal's existing login, so no password is needed. Reports redact account IDs.
5. **Fail closed.** On any doubt (disconnect, missing or stale data, wrong symbol, position mismatch, risk-check error), the bot holds: no new orders, an error record, and a visible alert.
6. **No learning while trading.** Train offline, freeze the model, test it, and promote it through the gates. Shadow and demo load one frozen model and never update it.
7. **Safe shutdown.** Close only our own connections. Never close the MT5 terminal. Never touch positions the bot did not open. The stop switch means no new orders.
8. **Demo trades are still trades.** They need M8 approval, reviewed limits, and the owner's manual, expiring arm switch. A model decision, a config flag or a remembered setting alone is never enough.
9. **Full access is not permission.** Auto mode does not authorize trading, destructive commands, deleting unrelated files, touching other projects (NINO, JARVIS, the old `gold_bot`), installing drivers, or leaving background trading processes running.

### How the rules are enforced

Cloud threads do **not** run the repo's `.claude/settings.json` hooks or permission rules, so the rules are enforced in four layers:

| Layer | Where it works | What it does |
|---|---|---|
| `tests/safety/` | Everywhere: local, cloud and CI | Scans every code file (`*.py`, `*.ipynb`, `*.mq5`, `*.ps1`, `*.bat`, `*.sh`) for forbidden order APIs, checks that `src/ai_trader/execution/` does not exist, and checks that `MetaTrader5` is imported only in `src/ai_trader/connectors/`. Docs (`*.md`) are not scanned |
| GitHub Actions CI | Every PR | Runs `ruff` and the offline `pytest` suite, including the safety tests. A red PR is not merged |
| Claude Code hook | Local threads only (Remote Control / desktop app) | A `PreToolUse` hook in `.claude/settings.json` blocks `Edit`, `Write` and `Bash` calls that would put forbidden order APIs into a code file or run them |
| Owner review | Every PR | Claude may merge a normal milestone PR when CI is green and nothing waits on the owner (owner decision 2026-12-13). The owner merges PRs that change safety files, `.claude/`, `.github/`, `CLAUDE.md`, and all M7/M8 PRs. Claude never pushes to `main`, never force-pushes |

After M0, Claude changes `tests/safety/`, `.claude/`, `.github/` or `CLAUDE.md` only when the owner asks for it in that thread. If a safety test fails, Claude stops and reports. It never edits the test to make it pass. At M8, **the owner** (not Claude) unlocks `src/ai_trader/execution/` by editing the safety allowlist and the hook.

---

## 4. How the work runs in Claude Code Projects

A Claude Code project is one ongoing conversation where Claude (the coordinator) starts **threads** for tasks. Threads are cloud sessions by default. A thread can also run **on the owner's PC** through Remote Control ("Work locally").

| Work | Where it runs | Why |
|---|---|---|
| Code, simulator, features, tests on fixtures, docs, reviews | Cloud thread (default) | Needs only the GitHub repo |
| Anything that touches MT5: inspection, data download, symbol specs, `order_calc_*` checks, shadow, demo | Local thread on the Windows PC | MT5 and its Python API only run on Windows with the terminal open |
| Dukascopy downloads and full datasets | Local thread | Big files stay on the PC, and the cloud network may block the site |
| Real training runs and evaluation on real data | Local thread, or the owner runs the command | Needs the data, the CPU/GPU and hours of time |

**One-time setup:**

1. Create a private GitHub repo (for example `ai-trader`). Put `CLAUDE.md` in the root and this file in `docs/`. Install the Claude GitHub App on the repo.
2. At claude.ai/code → **Projects** → **New project**. Name it, add the repo, and keep **Project coordinator** on.
3. Paste `PROJECT_INSTRUCTIONS.md` into **Project settings → General → Project instructions** (the limit is 16,000 characters).
4. For local threads: clone the repo on the PC. In the Claude desktop app, go to **Settings → Code**, turn on **"Let your phone and claude.ai start sessions here"**, and add the repo folder (this needs Claude Code v2.1.302 or later). Another way is to run `claude remote-control` in the folder.
5. Do **not** enable MT5's Algo Trading. Historical data does not need it.

**Things to know:**

- Cloud threads load `CLAUDE.md`, `.claude/CLAUDE.md`, `.claude/rules/` and the repo's skills, agents and commands, but **not** `.claude/settings.json` (hooks, permissions, env). Local threads do use them.
- Local threads start with the project instructions but **not** with project memory files. So every decision goes into `docs/DECISIONS.md` in the repo, which works everywhere.
- Cloud sandboxes can reset between turns. On long tasks, commit and push work in progress.
- Projects use the plan's usage faster than single sessions. Run **one thread at a time**, and ask Claude to propose threads and wait for a go-ahead.
- For M7 and M8 local threads, turn auto mode off so every command needs the owner's OK: start `claude remote-control --settings <file>` with a settings file that sets `disableAutoMode` to `"disable"` (see the Claude Code Projects docs).
- Long processes (training over about 30 minutes, the shadow loop) are started by the owner with the command Claude gives. Threads do not leave them running.

---

## 5. System design and repo layout

```text
MT5 terminal (XM demo, read-only)          Dukascopy history (UTC, bid/ask)
              \                                   /
     data pipeline: time-zone proof, quality checks, Parquet + manifest
                                 |
          features (causal, includes SMC), scalers fit on TRAIN only
                                 |
      +--------------------------+---------------------------+
  benchmarks                 PPO agent                 gradient boosting
  (flat, random,             (SB3 training,            (triple-barrier,
   buy-and-hold,              later models)             walk-forward)
   trend, SMC rules)
      +--------------------------+---------------------------+
                                 |
      Gymnasium simulator (bid/ask, spread, swap, stop, margin, sizing)
                                 |
     walk-forward validation → ONE sealed test → PASS or NO EDGE FOUND
                                 |
              shadow on demo (no orders), 2–3 months minimum
                                 |
   owner approval → demo orders (M8 only) → risk controller → XM demo
```

**Separation rules:** data code never imports execution code. Policies never import MT5. Risk rules are normal code outside the neural network. Evaluation uses frozen models and frozen datasets. Offline tests run without MT5, internet or a GPU.

```text
ai-trader/
  CLAUDE.md
  README.md
  pyproject.toml              # MetaTrader5 is a Windows-only optional extra
  .env.example                # no secrets
  .gitignore                  # datasets/, artifacts/, reports/private/, .env
  .claude/
    settings.json             # PreToolUse safety hook (local threads)
    hooks/block_order_code.py
  .github/workflows/ci.yml    # ruff + offline pytest (includes safety tests)
  docs/
    PROJECT_MASTER_PLAN.md    # this file
    PHASE_STATUS.md           # current milestone + evidence
    DECISIONS.md              # decisions, assumptions, risks
    RESEARCH_PROTOCOL.md      # frozen at M3: splits, gates, trial budget
    RUNBOOK.md                # from M7: start, stop, recovery
  src/ai_trader/
    config/ cli/ connectors/ data/ features/ environments/
    benchmarks/ agents/ evaluation/ risk/ experiments/ shadow/
    execution/                # MUST NOT EXIST before M8
  tests/
    unit/ regression/ safety/
    integration/              # manual, local, read-only MT5 checks
    fixtures/                 # small data slices, committed
  datasets/ artifacts/ reports/   # git-ignored
```

This is a target layout, not an order to create empty modules. Build only what the current milestone needs. No Docker, Kubernetes, remote databases, web services or agent frameworks.

---

## 6. Environment

- Python 3.11 or 3.12, 64-bit. Check which versions the `MetaTrader5` wheel supports on the PC before pinning. Never change the system Python.
- A project `.venv`, `pyproject.toml`, `ruff`, `pytest`, and type checks where they help.
- `MetaTrader5` is an optional extra with a Windows-only marker (`MetaTrader5; platform_system == "Windows"`). Import it only inside `src/ai_trader/connectors/`, and only inside functions, so cloud (Linux) tests run without it.
- PyTorch and SB3 are added at M4. Tests that need them get `@pytest.mark.torch`, so cloud threads can skip them if PyTorch is not installed.
- Start PPO (MLP) on the CPU with 6–8 parallel environments. Use the GPU only if a benchmark shows it helps (RecurrentPPO, bigger networks).
- Storage target is under 50 GB. Use Parquet and load data in chunks.
- Each run records the git commit, config, dataset hashes, seed, package versions and hardware. Never claim bit-exact GPU reproducibility.
- Ask the owner before any download over 1 GB, explaining what it is and why.

---

## 7. Data

### 7.1 MT5 read-only adapter (local only)

- `initialize()` / `shutdown()` with a clear lifecycle and structured errors. Check every return value and `last_error()`.
- Read `version()`, `terminal_info()` and `account_info()` (redacted). `trade_mode` must be demo for anything demo-related.
- `symbols_get()` → resolve the gold symbol. From `symbol_info()` read digits, point, contract size, volume min/max/step, spread, stop and freeze levels, swap long/short, swap mode, triple-swap day, margin settings, trade mode and currencies.
- Get H1, H4 and D1 bars with `copy_rates_range()` / `copy_rates_from_pos()`. Respect the terminal's "Max. bars in chart" limit and warn when history is cut.
- The `spread` column is in **points**. `tick_volume` is not real volume.

### 7.2 Dukascopy history (local only)

- Download XAU/USD bid **and** ask history (UTC) for as many years as are available. Check the terms for personal research use first.
- Build H1 bid/ask bars, or use their candles for both sides.
- Use Dukascopy for long history (many regimes). Use XM data for broker-accurate specs, recent spreads and final checks.
- Every dataset records its source. Never mix sources silently.

### 7.3 Time zones: prove them, don't assume

MQL5 forum users disagree on whether MT5 Python bar times are true UTC or broker server time written like UTC. Treat the time basis as **unknown until tested**:

1. Compare the latest tick time with the real UTC clock (PC clock synced) to get the current offset.
2. For history, find the lag (−5 to +5 hours) that best lines up XM H1 returns with Dukascopy UTC H1 returns, month by month. Check that the offset changes by 1 hour at daylight-saving changes.
3. Store raw broker time, UTC time and the offset for every bar, and test them.

If the result is unclear, stop and report. Do not guess. A wrong time quietly breaks session features, daily limits and swap timing.

### 7.4 Quality checks

Detect missing bars, weekends, gold's daily break, holidays, duplicates, impossible prices, zero or negative spreads, and stale data. Never invent candles. Use masks for gaps and never forward-fill across them.

### 7.5 Storage

Immutable Parquet snapshots plus a manifest (source, symbol, timeframe, first/last UTC, row count, gaps, checksum, extraction time, terminal version). A new download makes a new snapshot version and never overwrites an old one. Small slices go to `tests/fixtures/` for cloud tests.

### 7.6 Spread model

Measure XM's spread by hour of day and weekday (from MT5 bar spreads or ticks) and apply it on top of Dukascopy prices. When unsure, use the larger of the XM and Dukascopy spreads.

---

## 8. Simulator and accounting (must pass before any training)

This is the highest-risk component. If costs or timing are wrong, the AI learns a fake strategy.

### 8.1 Timing

At the close of H1 bar *t*: observe → choose an action → fill at the **open of bar t+1** (buys at ask, sells at bid) → mark to market. Information from bar *t+1* is never used to decide at *t*.

### 8.2 Costs and market hours

Time-varying spread (§7.6), slippage, commission (if the account has one), and swap with the triple-swap day from `symbol_info`. No fills while the market is closed or during gold's daily break. Weekend gaps are handled correctly.

### 8.3 Emergency stop

Every position gets a stop at entry, set by the risk controller (default: 3 × ATR(H1)). OHLC rule: if the bar's low touches the stop (for a long), fill at the stop price, or at the bar's open if the bar gapped through it (the worse price). No guessing about take-profit order inside a bar.

### 8.4 Sizing

The risk controller sets the lot size so that hitting the stop loses the risk budget (default 0.25% of equity). It is capped by 1.0× notional exposure and the margin buffer, and rounded **down** to the volume step. If the size is below the minimum volume, there is no trade. If XM's minimum lot makes 0.25% impossible, the owner may approve up to 0.5%.

### 8.5 Accounting

Track cash, realized and unrealized P&L, equity, peak equity, drawdown, margin, position, turnover, a breakdown of every cost, a trade ledger and rejection reasons. Equity = cash + open P&L (within a documented tolerance) on every step.

### 8.6 Cross-check with MT5

Compare simulator profit and margin with MT5 `order_calc_profit` and `order_calc_margin` on sample cases (local, read-only).

### 8.7 Required tests

- Flat stays flat: zero P&L and zero costs.
- Hand-calculated long and short round trips with bid/ask.
- Costs can never make an otherwise identical trade better.
- Stop fills, including gaps through the stop.
- Lot rounding and min/max volume.
- Margin rejection, market-closed rejection, stale data → hold.
- Swap, including the triple-swap day.
- Equity reconciliation over long random runs.
- The same data, config and seed give the same result on the CPU.
- **Future-data test:** changing any bar after *t* never changes anything computed at *t*.

---

## 9. Training the AI (the core of the project)

### 9.1 How the AI learns, and what makes it good

The AI practices trading in the simulator on past data for millions of steps. At each completed H1 candle it sees a summary of the market and its own position, picks **flat, long or short**, and gets a reward from its real equity change after costs. PPO slowly changes the neural network to earn more reward.

The danger is that with limited data it **memorizes the past** (overfitting). Most of this section is about preventing that. In order of importance, the AI gets good from:

1. An honest simulator (§8).
2. More and more varied data (§7.2): many years, bull, bear and range markets, high and low volatility.
3. Good inputs (§9.2): what a trader looks at, in scale-free form.
4. Training in a harder world than reality (§9.6).
5. Choosing models only on validation data, across many seeds (§9.5).
6. Honest comparison with benchmarks (§10) and the gates (§11).

### 9.2 Inputs (observations)

All inputs are **causal** (known at the close of bar *t*) and **scale-free**. Raw prices are never inputs, because gold has traded from about $1,200 to over $4,000 and raw levels don't generalize.

**Market (H1):**

- log returns over 1, 3, 6, 12, 24, 48 and 120 bars
- ATR(14) as a percentage of price, and short/long ATR ratio (volatility regime)
- distance from EMA 20/50/200 in ATR units, and the EMA slopes
- position inside the last 24- and 120-bar range (0 to 1)
- body and wick sizes of the last 3 candles, in ATR units
- current spread in ATR units

**Context (H4 and D1, completed bars only):** trend direction, returns, ATR, distance to the previous day's high and low.

**Time:** session (Asia / London / New York, by UTC), hour of day (sin/cos), weekday, hours until the weekend close, hours until the daily break.

**SMC inputs (the owner's method, written as exact code):**

- **Swings:** fractal swing high/low with *k* bars on each side (default *k* = 3). A swing is only known *k* bars later, so it becomes an input only after confirmation. Many SMC indicators online repaint (use future bars). Ours must not.
- **Structure:** current direction (+1 / −1 / 0) from BOS and CHoCH on confirmed swings, bars since the last BOS, bars since the last CHoCH, and distance to the last swing high/low in ATR.
- **FVG:** bullish if low[*t*] > high[*t*−2] (bearish is the mirror), known at the close of *t*. For the nearest unfilled FVG above and below: distance, size (in ATR) and age.
- **Liquidity sweep:** the high goes above the last confirmed swing high but the close comes back below it (bearish sweep), and the mirror for bullish. A flag plus bars since the sweep.
- **Order blocks (optional, later):** the last opposite candle before a BOS impulse, with distance, age, and whether it has been touched yet.
- The same SMC inputs on H4, using completed H4 bars only.
- The owner reviews these exact definitions before M3 is accepted.

**Position and account:** position (−1 / 0 / +1), unrealized P&L in R (stop distances), bars in the trade, distance to the stop in ATR, current drawdown, today's P&L versus the daily brake, and a flag when a risk brake is active.

**Normalization:** clip extreme values. Use `VecNormalize`, or a scaler fit on TRAIN only, and save it with the model. Start with about 30–50 inputs. Add more only through ablation (§9.7). Every input has a future-data test (§8.7).

### 9.3 Actions

- **v1:** `Discrete(3)`: 0 = flat, 1 = long, 2 = short, with a fixed risk size from the risk controller (§8.4). Choosing the same action again means hold.
- The risk controller can force flat (brakes, market closed, spread too wide). The environment records every override.
- **Later experiments (M5):** `Discrete(5)` with half sizes, or continuous `Box(-1, 1)` with SAC/PPO.

### 9.4 Reward

**v1:**

```text
r_t = c * log(E_(t+1) / E_t) - lambda_dd * max(0, DD_(t+1) - DD_t)
```

- *E* is equity **after all real costs**. Costs are never charged twice.
- *c* scales the tiny hourly returns (for example 100). Alternatively use `VecNormalize` reward normalization, but don't stack both without checking.
- Start with a small `lambda_dd` and tune it on validation only.
- No reward for "winning trades", win rate, or closing trades. An unrealized loss counts on every bar.
- At the end of an episode, mark the open position to market and subtract the exit cost, so the AI can't hide losses.
- If equity is ≤ 0 or a value is NaN, end the episode and log it.
- **Ablations (M5):** net return only, the differential Sharpe ratio reward (Moody & Saffell), and different `lambda_dd` values.

### 9.5 Training loop

- **Episodes:** random start inside the TRAIN period only, about 1,000 H1 steps (about two months), with warm-up bars for indicators. No episode crosses into validation.
- **Parallel environments:** `SubprocVecEnv` with 6–8 environments (measure the speed).
- **PPO starting point** (only a starting point): SB3 defaults, MLP `[128, 128]` or `[256, 256]`, `gamma = 0.99` (try 0.95–0.995 later), `n_steps = 2048`, `batch_size = 256`, `ent_coef` 0.0–0.01 (a little exploration stops early "always flat"), learning rate 3e-4 with optional linear decay.
- **Budget:** start with 2 million steps per run. Grow only while validation still improves. Record the wall-clock time.
- **Validation during training:** every N steps, run the deterministic policy on the validation period with realistic (not random) costs. Compute net Sharpe, max drawdown and trade count, and save a checkpoint. Keep the **best checkpoint by validation**, never by training reward. Stop early after K evaluations without improvement.
- **Seeds:** 5 per configuration. Report the median and the spread, never only the best seed.
- **Logging:** TensorBoard for training curves, plus a run folder with config, metrics, checkpoints, dataset hashes and the commit.
- **Watch for:** always flat, always long (gold's big uptrend!), flip-flopping every bar, huge turnover, and reward hacking. If results look too good, check the simulator first.

### 9.6 Robustness: train in a harder world than reality

Each training episode randomly draws:

- spread × a random factor between 0.8 and 2.0
- slippage between 0 and 2× typical
- commission and swap ±20%
- small noise on the inputs (a few percent of each input's standard deviation)
- an occasional 1-bar delayed fill (about 5% of orders)
- a random episode start

Validation and test use realistic costs, plus the separate stress tests (§11).

**Optional:** train on several instruments (XAU/USD + XAG/USD, maybe EUR/USD) with the same scale-free inputs. That gives more data and more general patterns. Keep it only if it beats gold-only training on **gold** validation.

### 9.7 Making it better (M5 experiments, each one is a counted trial)

| Experiment | Idea | Keep only if |
|---|---|---|
| Hyperparameter search | Optuna with a fixed budget (for example 40 trials), on walk-forward validation folds only | It beats default PPO on median validation Sharpe across seeds |
| Memory | Stack the last 4–8 observations, or RecurrentPPO (LSTM) | It beats plain PPO on validation |
| Ensemble | 5 seeds vote (majority), or average their action probabilities | Folds become more stable without losing return |
| Gradient-boosting signal as an input | The probability from the §10 gradient-boosting model as an extra input. It must be **out-of-fold** (cross-fitted) on TRAIN, or the AI over-trusts it | It beats PPO without it |
| Warm start | Copy the best rule or SMC strategy with behavior cloning (`imitation` library), then fine-tune with PPO | It beats PPO from scratch |
| Continuous actions / SAC | Freedom to size positions | It beats discrete PPO after costs |
| More instruments | See §9.6 | It beats gold-only on gold validation |
| Input ablation | Remove one input group at a time (SMC, context, time) | Each group must earn its place |

Complexity must earn its place. Every trial goes into the trial registry, including failures.

### 9.8 Behavior checks: does it trade like a sane trader?

- Trade count, holding time, percent of time in the market, long/short balance.
- Results by session, weekday, volatility regime, trend versus range, and up versus down months.
- It trades less when the spread is wide and respects the brakes.
- Similar behavior across seeds.
- Permutation importance: which inputs matter? Does it use the SMC inputs or ignore them?
- The 10 best and 10 worst trades, with input values at entry, for the owner to review on charts.

### 9.9 Model bundle (refuse to load on any mismatch)

Weights, input list and version, scaler / `VecNormalize` stats, action and risk config, simulator and cost config, dataset hashes, git commit, seed, training dates, validation scores and gate results.

### 9.10 After a model passes: keeping it good

- Retrain offline on a schedule (for example every 3 months) with new data and the same protocol. The new model must pass the gates on the newest unseen period before it replaces the old one.
- Never learn from live or demo trades in place.
- Track live versus backtest drift (§13). A big drift means stop and investigate.

### 9.11 Never do this

- Tune on the sealed test, or re-run it after changes.
- Pick the best seed and hide the others.
- Use raw prices as inputs.
- Use indicators that look ahead (repainting swings, centered windows, scalers fit on all data).
- Raise leverage to make returns look bigger.
- Put an LLM in the decision loop.

---

## 10. Benchmarks the AI must beat (built in M3)

All benchmarks use the same simulator, costs and risk rules:

1. **Always flat.** Must give exactly zero.
2. **Seeded random policy.** A negative control.
3. **Buy-and-hold gold.** Important, because gold rose a lot in recent years.
4. **Trend:** EMA cross or time-series momentum.
5. **Breakout:** previous-day high/low, or a Donchian channel.
6. **SMC rules:** the owner's setups as exact rules (for example H4 structure direction + H1 liquidity sweep + FVG entry, with the stop beyond the swing). The owner reviews the rules before testing.
7. **Gradient boosting:** HistGradientBoosting + triple-barrier labels + walk-forward (like the owner's earlier `ml_trader`), turned into positions with a probability threshold.

Each benchmark gets limited parameter tuning on validation only, and that tuning counts as trials.

---

## 11. Evaluation protocol and pass/fail gates

Frozen in `docs/RESEARCH_PROTOCOL.md` at M3, **before** any PPO training.

### 11.1 Splits

By time, from the data actually available: TRAIN (oldest ~60%), VALIDATION (~20%), SEALED TEST (newest ~20%). Leave purge/embargo gaps between splits at least as long as the longest lookback (for example 10 trading days). Walk-forward folds live inside TRAIN + VALIDATION (for example: train on 3–4 years → validate on the next 6 months → roll forward 6 months).

### 11.2 Sealed-test rule

Run it **once**, for the final candidate(s) chosen before it is opened. The result then stands. If anything changes afterwards, the test is "used", and new unseen data is needed (for example future months from shadow mode).

### 11.3 Metrics

Net return, annualized return, Sharpe (on daily returns), Sortino, Calmar, max drawdown, profit factor, trade count, win rate (for information only), average win and loss, exposure, turnover, costs paid, worst month, results by regime, and slippage sensitivity.

### 11.4 Gates

These are defaults. The owner may change them in `RESEARCH_PROTOCOL.md` before M4, and never after.

| # | Gate | Pass if |
|---|---|---|
| G1 | Net profit after all costs, sealed test | > 0 |
| G2 | Sharpe after costs, sealed test | ≥ 0.7 **and** ≥ the best active benchmark (4–7) |
| G3 | Versus buy-and-hold | Higher Sharpe than buy-and-hold over all walk-forward folds combined |
| G4 | Max drawdown, sealed test | ≤ 10% |
| G5 | Trades in the sealed test | ≥ 100 |
| G6 | Cost stress: spread × 1.5 + extra slippage | Still net profit > 0 |
| G7 | Walk-forward folds that are profitable | ≥ 60% |
| G8 | Seeds | ≥ 4 of 5 seeds profitable on validation, or the ensemble of all 5 passes |
| G9 | Multiple testing | All trials logged, Deflated Sharpe Ratio reported, and the protocol says how much G2 tightens if the trial budget is exceeded |

Failing any gate means **NO EDGE FOUND** for that candidate. The pipeline must be able to reject everything.

### 11.5 Report

Tables, equity curves against the benchmarks, results by regime and the trial count go in `reports/` (redacted), with a summary in `docs/PHASE_STATUS.md`.

---

## 12. Risk policy for demo

These are defaults. Verify them against XM's symbol specs.

| Limit | Default |
|---|---|
| Instrument | One gold symbol on the allowlist, resolved at runtime |
| Risk per position | The stop loses ≤ 0.25% of equity. A **server-side stop-loss** is on every order |
| Gross exposure | ≤ 1.0× equity |
| Bot positions | One, tagged with the bot's magic number. Never touch other positions |
| Daily loss brake | 2% → no new orders until the next day |
| Total drawdown brake | 5% from the approved start or peak → no new orders, and the owner decides |
| Spread ceiling | No new entry if the spread is above X × normal for that hour |
| Data freshness | The last completed H1 bar must be the expected one, or hold |
| Daily break and news | No new entries near the daily break. A news blackout only with a reliable, causal calendar |
| Arming | The owner arms by hand, the arming expires (for example after 24 hours), and a local stop file stops new orders |

Also required: idempotent orders (an ID in the order comment), reconciliation after restart, rate limits, duplicate protection, handling of unclear order results (check positions before any retry), and a logged reason for every rejected proposal. `order_check` helps but never replaces our own checks. A real account is always a hard rejection.

---

## 13. Shadow and demo

### 13.1 Shadow (M7)

On each completed H1 bar from the XM demo terminal: build the inputs → run the frozen model → apply the risk controller → record the "would trade" decision, simulated fill and costs. **Never send orders.**

- Compare shadow decisions with a simulator replay on the same bars. They must match exactly.
- Compare live spreads with the spread model, and record data gaps and reconnects.
- Pause and stop controls. Auto-stop on missing data.
- Run for at least **2–3 months** (or at least 50 shadow trades). The purpose is to prove that live matches the backtest, not to prove profit.

### 13.2 Demo orders (M8, only after a new written approval)

A small `DemoExecutionAdapter` with: the demo-only checks before every order (§3, rule 2), a manual expiring arm, a **server-side stop-loss on every order**, `order_check` then `order_send`, a `retcode` check, fill reconciliation, a ledger, a kill switch and a safe restart. The owner turns MT5 Algo Trading on by hand. Mock tests come first. The first tiny order happens only with the owner's explicit OK in the thread.

Run for 2–3 months and compare demo fills and costs with the simulator. Demo fills are usually better than real ones (fewer requotes and less slippage), so treat demo results as optimistic.

---

## 14. Milestones: one at a time

Each milestone lists its goal, where it runs, what to build, its exit gate, and the plan sections to read.

### M0 — Setup and safety guard

- **Runs:** cloud thread for the repo files and tests, then a local thread for the Windows checks.
- **Build:** repo skeleton; `pyproject.toml` (MT5 as an optional extra); `docs/PHASE_STATUS.md` and `docs/DECISIONS.md`; config, logging and a CLI with `doctor --offline`; `tests/safety/` (§3); the CI workflow; the `.claude/settings.json` hook; an optional read-only `mt5-info` command with redaction (local, owner approves the run).
- **Exit gate:** `doctor --offline` works; `ruff` and `pytest` pass locally and in CI; a unit test proves the safety scanner catches a fake file containing a forbidden call; the hook is shown blocking a fake edit in a local thread; an environment report (Python, packages, MT5 terminal version if checked); no order capability.
- **Read:** §0, 2, 3, 4, 5, 6.

### M1 — Data

- **Runs:** local thread.
- **Build:** MT5 read-only extraction (H1/H4/D1) and symbol specs; Dukascopy import; the time-zone proof (§7.3); quality checks; Parquet + manifest; the spread profile; small fixtures for cloud tests.
- **Exit gate:** counts, date ranges and a gap report; the time offset proven with evidence; a warning if the chart-bar limit was hit; fixtures committed; a working small real-data import, or a clear blocker.
- **Read:** §7.

### M2 — Simulator

- **Runs:** mostly cloud (fixtures), plus a local cross-check against `order_calc_*`.
- **Build:** everything in §8.
- **Exit gate:** all §8.7 tests pass, and the MT5 cross-check is within tolerance on sample cases. No training before this gate passes.
- **Read:** §8.

### M3 — Inputs, benchmarks and the evaluation harness

- **Runs:** cloud for the code, local for the runs on real data.
- **Build:** the input library including SMC (§9.2) with future-data tests; the benchmarks (§10); splits and walk-forward; metrics; stress tests; a report generator; `RESEARCH_PROTOCOL.md` with the gates.
- **Exit gate:** a repeatable benchmark report, and the protocol frozen with the owner's approval recorded in `DECISIONS.md`.
- **Read:** §9.2, 10, 11.

### M4 — First PPO agent

- **Runs:** cloud for the code, local for training.
- **Build:** §9.3–9.5, 9.8 and 9.9. Two pipeline tests: (a) synthetic data with a **planted pattern**, which the AI must learn; (b) a pure random walk, where the AI must **not** find an edge after costs. Then real-data training with 5 seeds, and a validation comparison against the benchmarks.
- **Exit gate:** a clean train/load/evaluate cycle; both pipeline tests pass; a 5-seed validation report against the benchmarks; an honest summary. No sealed test yet. Training success is not permission to trade.
- **Read:** §9, 10, 11.

### M5 — Make it better, then the final test

- **Runs:** local.
- **Build:** the §9.6–9.7 experiments within the trial budget; pick the final candidate(s) by the validation protocol; run the sealed test **once**; the gate report.
- **Exit gate:** **PASS** or **NO EDGE FOUND**, with the full trial log.
- **Read:** §9, 11.

### M6 — Reports and dashboard (optional, read-only)

- **Runs:** local, on `127.0.0.1` only (Streamlit or static HTML).
- **Exit gate:** it shows the stored reports, labels simulated and demo results clearly, shows no secrets, has no order buttons, and works without MT5.

### M7 — Shadow on demo

- **Runs:** local, with auto mode off. The owner starts the long process.
- **When:** only if M5 passed, or if the owner explicitly wants shadow mode to collect new unseen data.
- **Build:** §13.1 and `docs/RUNBOOK.md`.
- **Exit gate:** a shadow report covering at least 2–3 months, zero order calls, live matching the replay, disconnection tests, and an owner decision.
- **Read:** §12, 13.1.

### M8 — Demo orders

- **When:** only after a **new explicit written approval** from the owner. The owner unlocks the safety allowlist for `src/ai_trader/execution/` himself.
- **Runs:** local, with auto mode off.
- **Build:** §13.2.
- **Exit gate:** demo-only tests, tests that reject a real account, reconciled trades, shutdown procedures, and a 2–3 month demo report. No real money.
- **Read:** §3, 12, 13.2.

**After M8, or any time a model passes:** the retraining loop in §9.10.

**If a milestone is blocked:** report the blocker and propose a bounded, safe workaround. Never fake success. Never skip a gate for speed.

---

## 15. Claude Code operating contract (every thread)

1. **Start:** read `CLAUDE.md`, `docs/PHASE_STATUS.md` and the plan sections the milestone needs. Look at the repo before changing anything.
2. **Plan first:** post a short plan (files, tests, risks) and wait for the owner's go-ahead, unless the task says "start now".
3. **Scope:** only the named milestone or task. No speculative features.
4. **Libraries:** prefer mature libraries and official APIs (Gymnasium, Stable-Baselines3, sb3-contrib, pandas, pyarrow, Optuna). Check license and version. Never reimplement PPO.
5. **Safety:** §3 always. Never weaken, skip or delete safety tests. If one fails, stop and report.
6. **Tests:** add or update tests for every change. Run `ruff` and the offline `pytest` suite. Label anything that did not run. A mock test is not a live MT5 test.
7. **Git:** own branch, one draft PR per thread, merge only as `CLAUDE.md` allows, never push to `main`, never force-push. Push work in progress on long tasks.
8. **Docs:** update `docs/PHASE_STATUS.md` and `docs/DECISIONS.md` in the same PR. The repo docs are the source of truth, and project memory is only a helper.
9. **Cloud or local:** if a task needs MT5, real data or long training and the thread is in the cloud, say that it needs a local thread and stop. Don't mock around it.
10. **Missing things:** if a secret, file, tool, repo or permission is missing, say exactly what in the first message and stop. Don't substitute or guess.
11. **No outside services:** no external LLM APIs, telemetry, paid data or paid services without new approval.
12. **Final report:** Implemented · Files changed · Commands run and exact results (pass/fail/skip counts) · Evidence (numbers, report paths) · Known limits and open risks · Not done on purpose · Next milestone proposal · Decisions needed from the owner. **Then stop.**

---

## 16. Owner checklist (before accepting a milestone PR)

- [ ] The tests are real, and the commands and outputs are shown. CI is green.
- [ ] Safety tests are unchanged (unless you asked for a change).
- [ ] No profit claims beyond the evidence, and no claims of working live trading.
- [ ] No secrets or account numbers anywhere.
- [ ] No unneeded heavy dependencies or rewrites.
- [ ] Data and cost uncertainty is stated openly.
- [ ] One milestone only. The next step waits for you.

---

## 17. References (check versions at implementation time)

- Claude Code Projects: https://code.claude.com/docs/en/claude-projects.md
- Claude Code hooks: https://code.claude.com/docs/en/hooks-guide.md
- Claude Code memory / CLAUDE.md: https://code.claude.com/docs/en/memory.md
- Claude Code Remote Control: https://code.claude.com/docs/en/remote-control.md
- MetaTrader 5 Python integration: https://www.mql5.com/en/docs/python_metatrader5
- MT5 `copy_rates_range`: https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesrange_py
- MT5 `account_info`: https://www.mql5.com/en/docs/python_metatrader5/mt5accountinfo_py
- MT5 account trade modes: https://www.mql5.com/en/docs/constants/environment_state/accountinformation
- MT5 `order_check`: https://www.mql5.com/en/docs/python_metatrader5/mt5ordercheck_py
- MT5 `order_send` (reading the docs is **not** permission to use it): https://www.mql5.com/en/docs/python_metatrader5/mt5ordersend_py
- MT5 auto-trading settings: https://www.metatrader5.com/en/terminal/help/startworking/settings
- Dukascopy historical data: https://www.dukascopy.com/swiss/english/marketwatch/historical/
- Gymnasium: https://gymnasium.farama.org/
- Stable-Baselines3 PPO: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
- Stable-Baselines3 vectorized envs and `VecNormalize`: https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
- sb3-contrib (RecurrentPPO and others): https://sb3-contrib.readthedocs.io/
- Optuna: https://optuna.org/
- imitation (behavior cloning): https://imitation.readthedocs.io/
- Background reading: Marcos López de Prado, *Advances in Financial Machine Learning* (triple-barrier labels, purging/embargo); Bailey & López de Prado, "The Deflated Sharpe Ratio" (2014); Moody & Saffell, "Learning to Trade via Direct Reinforcement" (2001)

---

## Appendix A — the old `gold_bot` scaffold

The classic "AI Trader" project in claude.ai holds the top-level files of an older `gold_bot` scaffold: an XAUUSD bot with an OpenAI analyst layer, rule-based strategies, an MT5 execution adapter, a live-trading switch, MT5 login and password fields in `.env`, risk of 1.5% per trade with up to 3 open trades, and a local dashboard.

- The new repo **must not** import its execution code or its AI-analyst code.
- Ideas worth reusing after review: session hours, the spread filter, symbol and lot checks, daily and weekly loss gates, JSONL logging, and the dashboard layout.
- Its `.env` values are not verified and must not be copied as facts.

## Appendix B — first message for the project conversation (M0)

> Start milestone M0 from `docs/PROJECT_MASTER_PLAN.md` §14. Use one cloud thread for the repo files, safety tests and CI. Post your plan first and wait for my go-ahead. When the cloud part is done, tell me which checks need a local thread on my Windows PC (Python, MetaTrader5 package, hook test) and wait. No order code, and no MT5 or Windows settings changes.
