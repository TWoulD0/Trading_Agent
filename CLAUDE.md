# CLAUDE.md — AI Trader

A research project: train a reinforcement-learning trading AI for gold (XAU/USD) on past data, test it honestly, and only after separate approval run it on an **XM demo** account. **No real money, ever.**

- Full design: `docs/PROJECT_MASTER_PLAN.md`
- Current milestone and evidence: `docs/PHASE_STATUS.md`
- Decisions, assumptions and risks: `docs/DECISIONS.md`

## Start of every task

1. Read `docs/PHASE_STATUS.md` to find the current milestone. Work only on that milestone, or on the task the owner gave.
2. Read the plan sections that the milestone lists (plan §14).
3. Post a short plan (files, tests, risks) and wait for the owner's go-ahead, unless the task says "start now".

## Hard safety rules (never break these)

- **No order code before M8 is approved in writing.** No `order_send`, `order_check`, `TRADE_ACTION_*` order requests, or the MetaTrader5 package's `Buy` / `Sell` / `Close` helpers in any code file. No "test trade". `src/ai_trader/execution/` must not exist. (`order_calc_profit` and `order_calc_margin` are allowed, because they only calculate.)
- **Demo only.** No real-account mode, override, flag or fallback.
- **Never change settings:** MT5 settings (including Algo Trading), Windows security, the firewall, broker or account settings, passwords.
- **No secrets** in code, logs, PRs or reports: no passwords, account numbers or API keys. Read-only MT5 uses the terminal's existing login.
- **Fail closed:** on any doubt, hold, log the error and raise an alert.
- **No learning during shadow or demo.** Models are frozen bundles.
- Never close the MT5 terminal. Never touch positions the bot did not open.
- Never weaken, skip or delete anything in `tests/safety/`, `.claude/`, `.github/` or this file unless the owner asks in this thread. **If a safety test fails, stop and report.**
- Don't touch other projects (NINO, JARVIS, the old `gold_bot`).

## Cloud thread or local thread?

- **Cloud:** code, docs, and tests on `tests/fixtures/`.
- **Local** (the owner's Windows PC, "Work locally"): anything with MT5, real datasets in `datasets/`, Dukascopy downloads, and real training or evaluation runs.
- If a task needs local resources and you are in the cloud, say so and stop. Don't mock around it.
- Long processes (training over about 30 minutes, the shadow loop): give the owner the exact command. Don't leave them running.

## Code rules

- Package: `src/ai_trader/`. Layers: data → features → environments / benchmarks / agents → evaluation → risk → shadow → (execution at M8 only).
- `import MetaTrader5` only inside `src/ai_trader/connectors/`, and only inside functions. Agents and policies never import MT5. Data code never imports execution code.
- All times are timezone-aware UTC. Keep the raw broker time and the offset as columns. **Never assume MT5 times are UTC** (plan §7.3).
- Inputs use only completed bars up to *t*. Scalers are fit on TRAIN only. No raw prices as model inputs. Every input has a future-data test.
- Swing points (and the SMC inputs built on them) are used only after they are confirmed. No repainting.
- No stubs, `pass` placeholders, TODO features, bare `except`, or swallowed errors. Log before raising.
- Check every `mt5.*` return value and `mt5.last_error()`.
- Risk rules are plain code outside the model.

## Commands

M0 creates these. Keep this list correct if they change.

- Setup (Windows): `python -m venv .venv`, then `.venv\Scripts\activate`, then `pip install -e ".[dev]"` (add the `mt5` extra on the Windows PC: `pip install -e ".[dev,mt5]"`)
- Lint: `ruff check .`
- Offline tests: `pytest -m "not live"`
- Safety tests only: `pytest tests/safety`
- Doctor: `python -m ai_trader doctor --offline`
- PyTorch for M4+ (PC only, CPU build): `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -e ".[dev,mt5,rl]"`
- PPO smoke run: `python -m ai_trader train ppo --fixture --seeds 0`
- PPO real training (long, owner runs it): `python -m ai_trader train ppo --symbol GOLD`
- Re-check a saved model: `python -m ai_trader eval-agent --symbol GOLD --bundle <bundle folder>`

## Tests

- The offline suite needs no MT5, internet or GPU.
- Markers: `live` (manual, local, read-only MT5), `torch` (needs PyTorch), `slow`.
- Every behavior change gets a test. Report exactly which tests ran and which were skipped.
- A mock test is not a live MT5 test.

## Git and PRs

- Own branch, one draft PR per thread. Never push to `main`, never force-push. Push work in progress on long tasks.
- Merging (owner decision 2026-12-13): Claude may merge a normal milestone PR when CI is green, `ruff` and the offline `pytest` pass, and nothing waits on the owner. The owner still merges any PR that changes `tests/safety/`, `.claude/`, `.github/` or this file, and every M7 or M8 PR.
- Never commit `datasets/`, `artifacts/` or `.env`. Commit only small fixtures.
- Update `docs/PHASE_STATUS.md` and `docs/DECISIONS.md` in the same PR.

## Final report (every thread)

Implemented · Files changed · Commands run and exact results · Evidence · Known limits · Not done on purpose · Next step proposal · Decisions needed from the owner. **Then stop.** Never start the next milestone yourself.

Keep messages short and in simple English. English is not the owner's first language.
