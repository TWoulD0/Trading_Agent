# M5 plan (pre-registered)

**Written 2026-12-13, before any M5 result.** Plan §9.6–9.7, §11, §14 M5. The gates and
the trial budget of `docs/RESEARCH_PROTOCOL.md` §8 do not change. This file only fixes
*which* experiments run and *how* the final candidate is chosen, so nothing can be
picked after seeing results. Changing anything here after a run is a new trial with a
new name, logged in `docs/DECISIONS.md`.

## 1. Why these experiments

M4 (PPO v1) found no edge on validation (D-067): median Sharpe −0.13, 2 of 5 seeds
profitable, seeds agree on 40% of actions, 259–688 trades, early stopping fired at the
first checks. The M5 ideas answer exactly those problems:

| Problem in M4 | M5 answer |
|---|---|
| Overtrading, costs 270–680 USD (R-031) | Trading costs count twice in the reward |
| Flip-flop, noisy hourly decisions | Decide only every 4 or 12 hours |
| Stopped too early, "best" = almost untrained (R-030) | No early stop before 25% of the budget; patience 10 |
| Seeds disagree, best seed is luck (R-028, R-029) | 5-seed majority ensemble |

## 2. The experiments (fixed list, `src/ai_trader/agents/presets.py`)

All: same data, inputs (`m3-v1`, 48 inputs), splits, costs, risk rules, harder world
(D-061) and PPO network as M4. Seeds 0–4. Each checkpoint is still chosen by validation
Sharpe (as in M4).

| Preset | Reward | Decides every | Max steps (decisions) | Checks every | No stop before | Patience |
|---|---|---|---:|---:|---:|---:|
| `m5-a-cost` | M4 + costs once more | 1 bar | 2,000,000 | 100,000 | 500,000 | 10 |
| `m5-b-every4` | as A | 4 bars | 1,000,000 | 50,000 | 250,000 | 10 |
| `m5-c-every12` | as A | 12 bars | 500,000 | 25,000 | 125,000 | 10 |

Per preset: 5 seed trials + 1 ensemble trial = **6 trials; 18 in total** (17 used before
M5, so about 35 of 300 after M5). Not run on purpose (complexity must earn its place,
and the budget stays small): Optuna search, LSTM, SAC, behavior cloning, more
instruments, input ablation. They can be a later M5b if the owner wants, as new trials.

## 3. Ensemble rule

The 5 frozen seeds vote at each decision. The action with **more than half** of the votes
wins; otherwise the ensemble is **flat**. (`agents/ensemble.py`)

## 4. Validation screen (per preset, on VALIDATION, realistic costs)

The ensemble passes only if all are true (missing evidence fails):

1. Sharpe ≥ 0.7 (the G2 floor),
2. Sharpe ≥ the best active benchmark on validation (trend EMA 50/200, 0.51),
3. net profit > 0,
4. net profit > 0 in the G6 cost stress (spread × 1.5 + 10 points).

This screen is also how gate G8's "or the ensemble of all 5 passes" is read.

## 5. Choosing the final candidate

`python -m ai_trader m5 select`: among the three presets, the one whose **ensemble** has the
highest validation Sharpe (tie: fewer trades). The choice is written to
`reports/m5/selection.json` and is frozen (a second `select` is refused).

- If that candidate **fails** the screen: the answer is **NO EDGE FOUND**, and the sealed
  test **stays unused** (it can still give an honest test to a later, better idea).
  The owner decides this rule (D-073; recommended).
- If it **passes**: walk-forward, then the sealed test once.

## 6. Walk-forward (gates G3, G7)

`python -m ai_trader m5 walk-forward`: the candidate setup is trained again on each of
the 12 walk-forward folds (TRAIN + VALIDATION only): a **fixed** number of steps (the
median best step of its 5 seeds), no checkpoint choice, a scaler fit on the fold's train
window, 5 seeds, then the ensemble is scored on the fold's validation window.
G3: Sharpe over all folds > buy-and-hold's (from the M3 report). G7: ≥ 60% of folds
profitable.

## 7. The sealed test (once)

`python -m ai_trader m5 final`: the only code that opens the sealed test. It refuses if
`reports/m5/SEALED_TEST_USED.json` exists or the screen failed. It writes that lock file
**before** reading a test bar (a crash still counts as used), loads the 5 frozen bundles
(refused on any mismatch), runs the ensemble and the selected benchmarks (trained on
TRAIN only) once on the sealed test, and writes `reports/m5/final/final_report.{json,md}`
with gates G1–G9 and the Deflated Sharpe Ratio. Any failed gate: **NO EDGE FOUND**.

## 8. Commands (owner's PC, in the project folder, `.venv` active)

```powershell
git pull
pytest -m "not live"
python -m ai_trader train ppo --preset m5-a-cost
python -m ai_trader train ppo --preset m5-b-every4
python -m ai_trader train ppo --preset m5-c-every12
python -m ai_trader m5 select --reports <the three reports\m5\...\ppo_report.json>
# only if the screen passed:
python -m ai_trader m5 walk-forward --selection reports\m5\selection.json
python -m ai_trader m5 final --selection reports\m5\selection.json --walk-forward reports\m5\walk_forward_<run>.json
```
