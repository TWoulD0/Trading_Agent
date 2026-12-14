"""M1 steps that need no MT5: Dukascopy import, time-offset proof, spread profile.

Each step reads and writes immutable snapshots (``storage``) and returns a plain dict
report, so the CLI can print it and save it as evidence.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ai_trader.data import dukascopy, quality, spread, storage, timezone
from ai_trader.data.bars import apply_offsets
from ai_trader.data.instruments import METALS, MarketSession

logger = logging.getLogger(__name__)

XM_SOURCE = "mt5_xm"
DUKA_SOURCE = "dukascopy"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    logger.info("wrote %s", path)


def import_dukascopy(bid: Path, ask: Path, symbol: str, timeframe: str,
                     datasets_dir: Path) -> dict[str, Any]:
    bars, summary = dukascopy.import_bid_ask(bid, ask)
    report = quality.check_bars(bars, timeframe)
    meta = storage.SnapshotMeta(
        source=DUKA_SOURCE, symbol=symbol, timeframe=timeframe, time_basis="source_utc",
        notes="Downloaded by hand by the owner from the Dukascopy website (no script).",
        extra={"import": asdict(summary), "bid_file": bid.name, "ask_file": ask.name},
    )
    folder = storage.write_snapshot(bars, meta, datasets_dir, report)
    return {"snapshot": str(folder), "import": asdict(summary), "quality": report.to_dict()
            | {"gaps": f"{len(report.gaps)} listed in gaps.json"}}


def _from_start(df: pd.DataFrame, start: str | None) -> pd.DataFrame:
    if start is None:
        return df
    return df[df["time_raw"] >= pd.Timestamp(start)].reset_index(drop=True)


def prove_offset(xm_symbol: str, duka_symbol: str | None, datasets_dir: Path,
                 tick_offset_h: int | None, *, write: bool = True,
                 start: str | None = None,
                 session: MarketSession = METALS) -> dict[str, Any]:
    """Prove the XM time offset. Writes proven XM snapshots only if the verdict is PROVEN.

    Method ``reference``: line up XM H1 returns with Dukascopy UTC H1 (strong).
    Method ``session_anchors``: the fixed New York session times of ``session`` (gold:
    week open and daily break; forex: week open only). No other source.
    When both are available both must agree.
    ``start`` limits the proof, and the proven snapshots, to bars from that raw date on.
    """
    xm_h1, _ = storage.read_snapshot(
        storage.latest_snapshot(datasets_dir, XM_SOURCE, xm_symbol, "H1", "unproven"))
    xm_h1 = _from_start(xm_h1, start)
    min_events = 3 if session.daily_break_hour_ny is not None else 1
    anchors = timezone.session_anchor_offsets(xm_h1, min_events, session)
    anchor_proof = timezone.fit_rule_to_weeks(
        xm_h1, [(w.week, w.best_lag) for w in anchors if w.clear and w.best_lag is not None],
        len(anchors))
    result: dict[str, Any] = {
        "session_anchor_proof": anchor_proof.to_dict(),
        "anchor_weeks": [asdict(w) for w in anchors],
        "tick_offset_h": tick_offset_h,
        "start_raw": start,
        "session": session.name,
        "first_raw": str(xm_h1["time_raw"].iloc[0]) if len(xm_h1) else None,
        "last_raw": str(xm_h1["time_raw"].iloc[-1]) if len(xm_h1) else None,
    }
    proofs = [("session_anchors", anchor_proof)]
    if duka_symbol:
        duka_h1, _ = storage.read_snapshot(
            storage.latest_snapshot(datasets_dir, DUKA_SOURCE, duka_symbol, "H1"))
        lags = timezone.weekly_lags(xm_h1, duka_h1)
        ref_proof = timezone.fit_offset_rule(xm_h1, lags)
        result["reference_proof"] = ref_proof.to_dict()
        result["weeks"] = [asdict(w) for w in lags]
        proofs.insert(0, ("reference", ref_proof))
    result["method"] = proofs[0][0]
    unclear = [name for name, p in proofs if p.status != "proven"]
    rules = {(p.rule_kind, p.rule_base_h) for _, p in proofs}
    if unclear:
        result["verdict"] = f"UNCLEAR ({', '.join(unclear)}) - stop and report"
        return result
    if len(rules) != 1:
        result["verdict"] = "UNCLEAR - methods disagree - stop and report"
        return result
    proof = proofs[0][1]
    result["rule"] = {"kind": proof.rule_kind, "base_h": proof.rule_base_h}
    now_rule = int(timezone.rule_offsets(
        proof.rule_kind or "fixed", proof.rule_base_h or 0,
        pd.Series([pd.Timestamp(datetime.now(UTC)).tz_localize(None)])).iloc[0])
    result["rule_offset_now_h"] = now_rule
    if tick_offset_h is not None and tick_offset_h != now_rule:
        result["verdict"] = "UNCLEAR - live tick offset disagrees with the history rule"
        return result
    result["live_tick_check"] = "agrees" if tick_offset_h is not None else \
        "not available (market closed when read)"
    result["verdict"] = "PROVEN"
    result["strength"] = "strong (reference feed)" if result["method"] == "reference" else \
        f"medium (assumes the {session.name} New York session times; confirm with a " \
        "reference feed)"
    if write:
        result["snapshots"] = _write_proven(xm_symbol, datasets_dir, proof, start,
                                            result["method"])
    return result


def prove_with_server_rule(xm_symbol: str, rule_symbol: str, datasets_dir: Path,
                           tick_offset_h: int | None, *, session: MarketSession,
                           write: bool = True, start: str | None = None) -> dict[str, Any]:
    """Use the clock rule proven on ``rule_symbol`` (same XM server) for ``xm_symbol``.

    The server clock is the same for every symbol, so the gold proof (D-021) applies.
    It is checked, not assumed: the session anchors of ``xm_symbol`` must agree with
    the rule in every clear week outside the US/EU DST mismatch weeks, and the live tick
    offset (when known) must equal the rule's offset now (D-103).
    """
    ref_folder = storage.latest_snapshot(datasets_dir, XM_SOURCE, rule_symbol, "H1",
                                         "proven_offset")
    _, ref_manifest = storage.read_snapshot(ref_folder)
    raw_rule = ref_manifest.get("extra", {}).get("proof")
    if not isinstance(raw_rule, dict):
        msg = f"{ref_folder} has no stored proof"
        logger.error(msg)
        raise timezone.TimeOffsetError(msg)
    rule = timezone.OffsetProof(**raw_rule)
    xm_h1, _ = storage.read_snapshot(
        storage.latest_snapshot(datasets_dir, XM_SOURCE, xm_symbol, "H1", "unproven"))
    xm_h1 = _from_start(xm_h1, start)
    min_events = 3 if session.daily_break_hour_ny is not None else 1
    anchors = timezone.session_anchor_offsets(xm_h1, min_events, session)
    check = timezone.check_known_rule(xm_h1, rule, anchors)
    result: dict[str, Any] = {
        "method": "same_server_rule",
        "rule_from": {"symbol": rule_symbol, "snapshot": ref_manifest["snapshot_id"],
                      "kind": rule.rule_kind, "base_h": rule.rule_base_h},
        "session": session.name,
        "anchor_check": check.to_dict(),
        "anchor_weeks": [asdict(w) for w in anchors],
        "tick_offset_h": tick_offset_h,
        "start_raw": start,
        "first_raw": str(xm_h1["time_raw"].iloc[0]) if len(xm_h1) else None,
        "last_raw": str(xm_h1["time_raw"].iloc[-1]) if len(xm_h1) else None,
    }
    if check.status != "proven":
        result["verdict"] = f"UNCLEAR ({check.reason}) - stop and report"
        return result
    result["rule"] = {"kind": check.rule_kind, "base_h": check.rule_base_h}
    now_rule = int(timezone.rule_offsets(
        check.rule_kind or "fixed", check.rule_base_h or 0,
        pd.Series([pd.Timestamp(datetime.now(UTC)).tz_localize(None)])).iloc[0])
    result["rule_offset_now_h"] = now_rule
    if tick_offset_h is not None and tick_offset_h != now_rule:
        result["verdict"] = "UNCLEAR - live tick offset disagrees with the server rule"
        return result
    result["live_tick_check"] = "agrees" if tick_offset_h is not None else \
        "not available (market closed when read)"
    result["verdict"] = "PROVEN"
    result["strength"] = (f"medium (rule from {rule_symbol} on the same server, checked "
                          f"with {session.name} session anchors and the live tick)")
    if write:
        result["snapshots"] = _write_proven(xm_symbol, datasets_dir, check, start,
                                            "same_server_rule")
    return result


def _write_proven(symbol: str, datasets_dir: Path, proof: timezone.OffsetProof,
                  start: str | None, method: str) -> list[str]:
    out = []
    for tf in ("H1", "H4", "D1"):
        try:
            folder = storage.latest_snapshot(datasets_dir, XM_SOURCE, symbol, tf, "unproven")
        except storage.StorageError:
            logger.warning("no raw XM %s snapshot to convert", tf)
            continue
        raw, manifest = storage.read_snapshot(folder)
        raw = _from_start(raw, start)
        bars = apply_offsets(raw, timezone.offsets_for(raw, proof))
        report = quality.check_bars(bars, tf)
        meta = storage.SnapshotMeta(
            source=XM_SOURCE, symbol=symbol, timeframe=tf, time_basis="proven_offset",
            terminal_version=manifest.get("terminal_version"),
            notes=f"time_utc from proven rule {proof.rule_kind}+{proof.rule_base_h}",
            extra={"from_snapshot": manifest["snapshot_id"], "proof": proof.to_dict(),
                   "proof_method": method, "start_raw": start,
                   **{k: v for k, v in manifest.get("extra", {}).items()
                      if k in ("bars_result",)}},
        )
        out.append(str(storage.write_snapshot(bars, meta, datasets_dir, report)))
    return out


def build_spread_profiles(xm_symbol: str, duka_symbol: str | None, point: float,
                          datasets_dir: Path, out_dir: Path) -> dict[str, Any]:
    xm_folder = storage.latest_snapshot(datasets_dir, XM_SOURCE, xm_symbol, "H1",
                                        "proven_offset")
    xm, manifest = storage.read_snapshot(xm_folder)
    xm_prof = spread.spread_profile(xm)
    out_dir.mkdir(parents=True, exist_ok=True)
    xm_prof.to_csv(out_dir / f"spread_profile_{XM_SOURCE}_{xm_symbol}.csv")
    result: dict[str, Any] = {"xm_snapshot": manifest["snapshot_id"],
                              "xm_median_of_medians": float(xm_prof["median"].median())}
    combined = xm_prof
    if duka_symbol:
        duka, dman = storage.read_snapshot(
            storage.latest_snapshot(datasets_dir, DUKA_SOURCE, duka_symbol, "H1"))
        duka_prof = spread.spread_profile(duka, spread.dukascopy_spread_points(duka, point))
        duka_prof.to_csv(out_dir / f"spread_profile_{DUKA_SOURCE}_{duka_symbol}.csv")
        combined = spread.combine_profiles(xm_prof, duka_prof)
        result["duka_snapshot"] = dman["snapshot_id"]
        result["duka_median_of_medians"] = float(duka_prof["median"].median())
    combined.to_csv(out_dir / "spread_profile_combined.csv")
    result["combined_median_of_medians"] = float(combined["median"].median())
    result["cells"] = len(combined)
    return result
