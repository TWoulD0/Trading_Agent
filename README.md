# Trading_Agent (AI Trader)

Research project: train a reinforcement-learning trading AI for gold (XAU/USD) on past data,
test it honestly, and only after separate written approval run it on an **XM demo** account.
**No real money, ever.** "NO EDGE FOUND" is an accepted result.

- Rules: [CLAUDE.md](CLAUDE.md)
- Design: [docs/PROJECT_MASTER_PLAN.md](docs/PROJECT_MASTER_PLAN.md)
- Current milestone: [docs/PHASE_STATUS.md](docs/PHASE_STATUS.md)
- Decisions: [docs/DECISIONS.md](docs/DECISIONS.md)

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"        # add ,mt5 on the Windows PC: pip install -e ".[dev,mt5]"
```

## Commands

- Lint: `ruff check .`
- Offline tests: `pytest -m "not live"`
- Safety tests only: `pytest tests/safety`
- Doctor: `python -m ai_trader doctor --offline`
