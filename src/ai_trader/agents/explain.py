"""What did an agent learn? Plain-English report cards for search agents (D-123).

The agent is a small neural network: it cannot explain itself. So it is explained from
the outside, on the VALIDATION period only (never the sealed test):

1. **Habits and timing** (``agent_card``, no PyTorch): how often it trades, how long it
   holds, long or short, and where it makes or loses money (session, weekday, months
   when gold went up or down). Read from the ``behavior`` block that every PPO report
   already has.
2. **What it looks at** (``input_importance``, PyTorch, PC only): shuffle one input group
   at a time (market, context, time, SMC) and measure how much worse the agent gets.
   A big drop means the agent relies on that group. Written to
   ``runs/<setup>/explain.json`` by ``python -m ai_trader search explain``.

This is description, not proof: a clear story can still be luck. It adds no trials.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EXPLAIN_FILE = "explain.json"
EXPLAIN_VERSION = 1
GROUP_WORDS = {
    "market": "recent price moves and volatility (market)",
    "context": "the 4-hour and daily trend (context)",
    "time": "the hour, session and day (time)",
    "smc": "SMC structure, sweeps and gaps (SMC)",
}
SESSION_WORDS = {"asia": "Asian hours", "london": "London hours", "ny": "New York hours",
                 "london+ny": "the London / New York overlap",
                 "asia+london": "the Asia / London overlap", "off": "quiet hours"}
WARNING_WORDS = {
    "always_flat": "it almost never trades",
    "always_long": "it is nearly always long (it may just follow gold's rise)",
    "always_short": "it is nearly always short",
    "flip_flop": "it opens and closes very fast (flip-flops)",
    "huge_turnover": "it trades a huge amount (costs eat it)",
}


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, int | float) and math.isfinite(float(x)) else None


def _best_worst(d: dict[str, Any] | None) -> tuple[tuple[str, float] | None,
                                                    tuple[str, float] | None]:
    items = [(k, v) for k, v in (d or {}).items() if _num(v) is not None and v != 0]
    if not items:
        return None, None
    best = max(items, key=lambda kv: kv[1])
    worst = min(items, key=lambda kv: kv[1])
    return (best if best[1] > 0 else None), (worst if worst[1] < 0 else None)


def _usd(v: float) -> str:
    return f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"


def verdict(net: float | None, sharpe: float | None, trades: int | None) -> str:
    if net is None or sharpe is None:
        return "unknown"
    if trades is not None and trades < 10:
        return "too few trades to judge"
    if net <= 0:
        return "weak: lost money after costs"
    if sharpe >= 0.7:
        return "good on validation (still needs the team, DSR and walk-forward checks)"
    return "small profit, below the 0.70 pass mark"


def _habits(v: dict[str, Any], b: dict[str, Any], trades: int | None,
            hours_per_bar: float) -> tuple[list[str], str | None]:
    facts: list[str] = []
    tpm, hold, exp = (_num(b.get(k)) for k in ("trades_per_month", "holding_bars_median",
                                               "exposure"))
    long_s, short_s = _num(b.get("long_share")), _num(b.get("short_share"))
    if tpm is not None:
        facts.append(f"trades about {tpm:.1f} times a month")
    if hold is not None and trades:
        facts.append(f"holds a trade about {hold * hours_per_bar:.0f} hours (median)")
    if exp is not None:
        facts.append(f"is in the market {exp:.0%} of the time")
    side = None
    if long_s is not None and short_s is not None and (long_s + short_s) > 0:
        ls = long_s / (long_s + short_s)
        side = "mostly long (buys)" if ls >= 0.65 else "mostly short (sells)" \
            if ls <= 0.35 else "both long and short"
        facts.append(f"is {side} ({ls:.0%} of its time in the market is long)")
    wr, pf = _num(v.get("win_rate_info_only")), _num(v.get("profit_factor"))
    if wr is not None and trades:
        facts.append(f"wins {wr:.0%} of trades" + (f", profit factor {pf:.2f}" if pf else ""))
    return facts, side


def _where(b: dict[str, Any], trades: int | None) -> list[str]:
    where: list[str] = []
    for key, words, label in (("pnl_by_session", SESSION_WORDS, "in"),
                              ("pnl_by_weekday", None, "on")):
        for kv, verb in zip(_best_worst(b.get(key)), ("makes most", "loses most"),
                            strict=True):
            if kv:
                name = words.get(kv[0], kv[0]) if words else kv[0] + "s"
                where.append(f"{verb} {label} {name} ({_usd(kv[1])})")
    gm = b.get("pnl_by_gold_month") or {}
    up, down = _num(gm.get("gold_up_month")), _num(gm.get("gold_down_month"))
    if up is not None and down is not None:
        where.append(f"{_usd(up)} in months when the price went up, {_usd(down)} when it "
                     "went down")
    wide = b.get("trades_less_when_spread_wide")
    if trades and wide is not None:
        where.append("trades less when the spread is wide (cost-aware)" if wide
                     else "does not avoid wide spreads")
    return where


def _looks(importance: dict[str, dict[str, float]] | None) -> list[dict[str, Any]]:
    looks = []
    for g, d in (importance or {}).items():
        drop = _num(d.get("sharpe_drop"))
        if drop is not None:
            looks.append({"group": g, "words": GROUP_WORDS.get(g, g), "sharpe_drop": drop,
                          "net_profit_drop": _num(d.get("net_profit_drop"))})
    return sorted(looks, key=lambda x: -x["sharpe_drop"])


def agent_card(seed_entry: dict[str, Any], hours_per_bar: float = 1.0,
               importance: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    """Report card of one agent from its PPO report entry (``report["seeds"][i]``)."""
    v = seed_entry.get("validation") or {}
    b = seed_entry.get("behavior") or {}
    net, sharpe = _num(v.get("net_profit")), _num(v.get("sharpe"))
    trades = int(v["trades"]) if _num(v.get("trades")) is not None else None
    facts, side = _habits(v, b, trades, hours_per_bar)
    where = _where(b, trades)
    looks = _looks(importance)
    tpm = _num(b.get("trades_per_month"))
    parts = []
    if tpm is not None:
        parts.append(f"This agent {'is ' + side + ' and ' if side else ''}trades about "
                     f"{tpm:.1f} times a month")
    if looks and looks[0]["sharpe_drop"] > 0.05:
        parts.append(f"it relies most on {looks[0]['words']}")
    if where:
        parts.append(where[0])
    sentence = (", ".join(parts) + ".") if parts else "Not enough data to describe it."
    if trades == 0:
        sentence = "This agent learned to stay out of the market: no trades on validation."
    return {"seed": seed_entry.get("seed"), "sentence": sentence,
            "verdict": verdict(net, sharpe, trades), "habits": facts, "where": where,
            "looks_at": looks,
            "warnings": [WARNING_WORDS.get(w, w) for w in b.get("warnings") or []],
            "importance_note": None if importance else
            "what it looks at: run `python -m ai_trader search explain` on the PC"}


def input_importance(report: dict[str, Any], bars: Any, spec: Any, *, report_cfg: Any,
                     profile_points: Any = None) -> dict[str, Any]:
    """Input-group importance of each agent of one setup on VALIDATION (needs PyTorch).
    Loads each saved bundle (refused on any mismatch), shuffles one group at a time."""
    from ai_trader.agents import ppo  # noqa: PLC0415  (PyTorch only here)
    from ai_trader.agents.behavior import group_importance  # noqa: PLC0415
    from ai_trader.agents.bundle import BundleSpec, git_commit, load_bundle  # noqa: PLC0415
    from ai_trader.agents.m5 import _env_from_dict  # noqa: PLC0415
    from ai_trader.environments.market_data import default_costs  # noqa: PLC0415
    from ai_trader.environments.specs import AccountSpec  # noqa: PLC0415
    from ai_trader.environments.trading_env import build_env_data  # noqa: PLC0415
    from ai_trader.evaluation.report import prepare_research_data  # noqa: PLC0415
    from ai_trader.features.builder import V1_GROUPS  # noqa: PLC0415
    from ai_trader.risk.sizing import RiskConfig  # noqa: PLC0415

    costs, risk, account = default_costs(spec), RiskConfig(), AccountSpec()
    pp = prepare_research_data(bars, spec, costs, report_cfg, profile_points)
    if report.get("data_id") != pp.did:
        logger.error("report data id %s is not %s", report.get("data_id"), pp.did)
        raise ValueError("the setup report was made on other data")
    env = _env_from_dict(report["config"]["env"])
    names = tuple(report["config"]["input_names"])
    expected = BundleSpec.build(input_version=pp.inputs.version, input_names=names,
                                input_list_hash=pp.inputs.list_hash(names), env=env,
                                risk=risk, costs=costs, account=account, symbol=spec,
                                data_id=pp.did)
    groups = {g: tuple(c for c in cols if c in names) for g, cols in V1_GROUPS.items()}
    groups = {g: c for g, c in groups.items() if c}
    seeds: dict[str, Any] = {}
    data = None
    for s in report["seeds"]:
        bundle = load_bundle(Path(s["bundle"]), expected)
        data = build_env_data(pp.bars, pp.inputs, bundle.scaler, names=names, spec=spec,
                              md=pp.md, train=pp.splits.train,
                              forbid_from=pp.splits.test.start, costs=costs,
                              account=account, risk=risk, profile_points=profile_points)
        act = ppo.load_act(bundle.model_path)
        seeds[str(s["seed"])] = group_importance(act, data, pp.splits.validation, groups,
                                                 seed=int(s["seed"]), config=env)
    return {"explain_version": EXPLAIN_VERSION, "setup": report["name"],
            "config_hash": report["config_hash"], "data_id": pp.did,
            "git_commit": git_commit(), "span": "validation", "sealed_test_used": False,
            "method": "shuffle one input group on validation; drop in Sharpe and profit",
            "groups": {g: list(c) for g, c in groups.items()}, "seeds": seeds}

