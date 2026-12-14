"""Agent report cards (D-123): plain-English habits, where it earns, what it looks at.
Built from report entries only (no PyTorch)."""

from __future__ import annotations

from ai_trader.agents.explain import agent_card, verdict


def _entry(**over):
    e = {"seed": 2,
         "validation": {"net_profit": -150.0, "sharpe": -0.3, "trades": 40,
                        "win_rate_info_only": 0.45, "profit_factor": 0.8},
         "behavior": {"trades_per_month": 1.6, "holding_bars_median": 15.0,
                      "exposure": 0.3, "long_share": 0.05, "short_share": 0.25,
                      "pnl_by_session": {"london": 120.0, "asia": -300.0, "ny": 10.0},
                      "pnl_by_weekday": {"Monday": -90.0, "Thursday": 60.0},
                      "pnl_by_gold_month": {"gold_up_month": -400.0,
                                            "gold_down_month": 250.0},
                      "trades_less_when_spread_wide": True,
                      "warnings": ["always_short"]}}
    e.update(over)
    return e


def test_card_describes_habits_and_where_money_is_made() -> None:
    c = agent_card(_entry())
    assert c["seed"] == 2
    assert c["sentence"].startswith("This agent is mostly short (sells) and trades about 1.6")
    assert "holds a trade about 15 hours (median)" in c["habits"]
    assert "wins 45% of trades, profit factor 0.80" in c["habits"]
    assert "makes most in London hours (+$120)" in c["where"]
    assert "loses most in Asian hours (-$300)" in c["where"]
    assert "loses most on Mondays (-$90)" in c["where"]
    assert any("-$400 in months when the price went up" in w for w in c["where"])
    assert "trades less when the spread is wide (cost-aware)" in c["where"]
    assert c["warnings"] == ["it is nearly always short"]
    assert c["verdict"].startswith("weak")
    assert c["looks_at"] == [] and "search explain" in c["importance_note"]


def test_card_uses_input_importance_when_present() -> None:
    imp = {"market": {"sharpe_drop": 0.1, "net_profit_drop": 50.0},
           "context": {"sharpe_drop": 0.6, "net_profit_drop": 300.0},
           "time": {"sharpe_drop": -0.05, "net_profit_drop": -5.0}}
    c = agent_card(_entry(), importance=imp)
    assert [x["group"] for x in c["looks_at"]] == ["context", "market", "time"]
    assert "relies most on the 4-hour and daily trend (context)" in c["sentence"]
    assert c["importance_note"] is None


def test_card_for_an_agent_that_never_trades() -> None:
    e = _entry(validation={"net_profit": 0.0, "sharpe": 0.0, "trades": 0},
               behavior={"trades_per_month": 0.0, "exposure": 0.0, "long_share": 0.0,
                         "short_share": 0.0, "warnings": ["always_flat"]})
    c = agent_card(e)
    assert "stay out of the market" in c["sentence"]
    assert c["verdict"] == "too few trades to judge"
    assert c["warnings"] == ["it almost never trades"]


def test_card_survives_missing_or_nan_fields() -> None:
    c = agent_card({"seed": 0, "validation": {"sharpe": float("nan")}, "behavior": {}})
    assert c["sentence"] == "Not enough data to describe it." and c["verdict"] == "unknown"


def test_verdict_levels() -> None:
    assert verdict(500.0, 0.9, 120).startswith("good")
    assert verdict(50.0, 0.3, 120).startswith("small profit")
    assert verdict(-1.0, -0.1, 120).startswith("weak")
