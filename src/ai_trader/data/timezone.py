"""Prove the broker's time basis instead of assuming it (plan §7.3).

Three pieces of evidence:

1. ``offset_from_tick``: latest tick time (as the broker writes it) minus the real UTC
   clock gives the current offset.
2. ``weekly_lags``: for each trading week, the lag (-5..+5 h) that best lines up the
   broker's H1 returns with a UTC reference (Dukascopy H1). Weekly, so the 1-hour
   daylight-saving steps show up cleanly (DST changes happen at weekends, when gold
   is closed).
3. ``session_anchor_offsets``: a weaker check that needs no reference. Gold opens on
   Sunday at 18:00 New York time and pauses daily 17:00-18:00 New York; forex opens on
   Sunday at 17:00 New York with no daily pause. The raw hours of those events imply an
   offset.

``fit_offset_rule`` then finds one simple rule (fixed offset, or a base offset plus US or
EU daylight saving) that agrees with every clear week. If no rule agrees, or too few
weeks are clear, the status is ``unclear`` and the caller must stop and report.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ai_trader.data.instruments import METALS, MarketSession

logger = logging.getLogger(__name__)

LAGS: tuple[int, ...] = tuple(range(-5, 6))
MIN_OVERLAP = 60  # matched hourly returns needed to judge a week
MIN_BEST_CORR = 0.7
MIN_MARGIN = 0.2  # best correlation minus second best
TICK_TOLERANCE = timedelta(minutes=10)
MIN_CLEAR_WEEKS = 8
NEW_YORK = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
WEEK_OPEN_NY_HOUR = 18
RULE_KINDS: tuple[str, ...] = ("fixed", "us_dst", "eu_dst")


class TimeOffsetError(RuntimeError):
    """Raised when the time basis cannot be proven."""


@dataclass
class TickOffset:
    status: str  # "clear" or "unclear"
    offset_h: int | None
    raw_minus_utc_s: float
    reason: str = ""


def offset_from_tick(tick_time_raw: datetime, utc_now: datetime) -> TickOffset:
    """``tick_time_raw`` is the broker's tick time read as naive; ``utc_now`` is aware UTC.

    The tick must be fresh: the market must be open and the PC clock synced.
    """
    if tick_time_raw.tzinfo is not None:
        raise TimeOffsetError("tick_time_raw must be naive (as the broker writes it)")
    if utc_now.tzinfo is None:
        raise TimeOffsetError("utc_now must be timezone-aware")
    now_naive = utc_now.astimezone(UTC).replace(tzinfo=None)
    diff = (tick_time_raw - now_naive).total_seconds()
    hours = round(diff / 3600)
    off_by = abs(diff - hours * 3600)
    if off_by > TICK_TOLERANCE.total_seconds():
        return TickOffset("unclear", None, diff,
                          f"tick is {off_by / 60:.0f} min away from a whole hour; "
                          "market closed, stale tick, or PC clock not synced")
    if not LAGS[0] <= hours <= LAGS[-1]:
        return TickOffset("unclear", None, diff, f"offset {hours} h is outside -5..+5")
    return TickOffset("clear", hours, diff)


def _hourly_returns(times: pd.Series, close: pd.Series) -> pd.Series:
    """Log returns only between bars exactly 1 hour apart. Indexed by bar time."""
    t = pd.Series(times.to_numpy(), dtype="datetime64[ns]")
    c = pd.Series(close.to_numpy(dtype=float))
    ret = np.log(c / c.shift(1))
    ok = (t.diff() == pd.Timedelta(hours=1)).to_numpy()
    return pd.Series(ret.to_numpy()[ok], index=pd.DatetimeIndex(t.to_numpy()[ok]))


def _week_key(times: pd.DatetimeIndex) -> pd.PeriodIndex:
    # Weeks end on Saturday, so the Sunday open belongs to the week that follows.
    return times.to_period("W-SAT")


@dataclass
class WeekLag:
    week: str
    best_lag: int | None
    best_corr: float | None
    second_corr: float | None
    n: int
    clear: bool


def weekly_lags(broker: pd.DataFrame, reference_utc: pd.DataFrame) -> list[WeekLag]:
    """``broker``: bars with naive ``time_raw``. ``reference_utc``: bars with ``time_utc``.

    For lag L the candidate UTC time of a broker bar is ``time_raw - L hours``.
    """
    ref_times = reference_utc["time_utc"].dt.tz_convert("UTC").dt.tz_localize(None)
    ref = _hourly_returns(ref_times, reference_utc["close"])
    brk = _hourly_returns(broker["time_raw"], broker["close"])
    results: list[WeekLag] = []
    for week, chunk in brk.groupby(_week_key(brk.index)):
        corrs: dict[int, tuple[float, int]] = {}
        for lag in LAGS:
            shifted = pd.Series(chunk.to_numpy(), index=chunk.index - pd.Timedelta(hours=lag))
            joined = pd.concat([shifted, ref], axis=1, join="inner").dropna()
            if len(joined) >= MIN_OVERLAP:
                corrs[lag] = (float(joined.iloc[:, 0].corr(joined.iloc[:, 1])), len(joined))
        if not corrs:
            results.append(WeekLag(str(week), None, None, None, 0, False))
            continue
        ranked = sorted(corrs.items(), key=lambda kv: kv[1][0], reverse=True)
        best_lag, (best_corr, n) = ranked[0]
        second = ranked[1][1][0] if len(ranked) > 1 else -1.0
        clear = best_corr >= MIN_BEST_CORR and best_corr - second >= MIN_MARGIN
        results.append(WeekLag(str(week), best_lag, best_corr, second, n, clear))
    return results


def _ny_hour_lag(raw: pd.Timestamp, ny_hour: int) -> int | None:
    """The lag L (-5..5) for which ``raw - L hours`` is ``ny_hour``:00 in New York."""
    for lag in LAGS:
        utc = (raw - pd.Timedelta(hours=lag)).tz_localize("UTC")
        local = utc.tz_convert(NEW_YORK)
        if local.hour == ny_hour and local.minute == 0:
            return lag
    return None


@dataclass
class AnchorWeek:
    week: str
    offsets: list[int]
    best_lag: int | None
    clear: bool


def session_anchor_offsets(broker: pd.DataFrame, min_events: int = 3,
                           session: MarketSession = METALS) -> list[AnchorWeek]:
    """Offsets implied by fixed session times; needs no other data source.

    Gold (CME/OTC, the default ``session``) opens on Sunday at 18:00 New York time and
    pauses daily from 17:00 to 18:00 New York time. So:

    - the first H1 bar after a weekend gap (over 40 h) should be 18:00 New York;
    - a single missing H1 bar on a weekday should be 17:00 New York.

    Forex opens on Sunday at 17:00 New York and has no daily pause, so only the week
    open counts (one event per week: use ``min_events=1``).

    For each such event we find the lag that makes it true. A week is clear when it
    has at least ``min_events`` events and they all agree. This is weaker than a
    reference feed (a broker could use other session times), so the report says
    which method proved the offset.
    """
    t = pd.Series(broker["time_raw"].to_numpy(), dtype="datetime64[ns]")
    diff = t.diff()
    events: list[tuple[pd.Timestamp, int | None]] = []
    for pos in t.index[diff > pd.Timedelta(hours=40)]:
        events.append((t[pos], _ny_hour_lag(t[pos], session.week_open_hour_ny)))
    if session.daily_break_hour_ny is not None:
        for pos in t.index[diff == pd.Timedelta(hours=2)]:
            missing = t[pos] - pd.Timedelta(hours=1)
            events.append((missing, _ny_hour_lag(missing, session.daily_break_hour_ny)))
    by_week: dict[str, list[int | None]] = {}
    for when, lag in events:
        key = str(_week_key(pd.DatetimeIndex([when]))[0])
        by_week.setdefault(key, []).append(lag)
    out: list[AnchorWeek] = []
    for week in sorted(by_week):
        lags = by_week[week]
        known = [x for x in lags if x is not None]
        clear = len(known) >= min_events and len(known) == len(lags) and len(set(known)) == 1
        out.append(AnchorWeek(week, known, known[0] if clear else None, clear))
    return out


def rule_offsets(kind: str, base: int, raw_times: pd.Series) -> pd.Series:
    """Offset (hours) per bar under a rule. DST status is judged at ``raw - base``."""
    if kind not in RULE_KINDS:
        raise TimeOffsetError(f"unknown rule kind {kind!r}")
    if kind == "fixed":
        return pd.Series(base, index=raw_times.index, dtype="Int16")
    zone, standard_h = (NEW_YORK, -5) if kind == "us_dst" else (LONDON, 0)
    approx_utc = (pd.Series(raw_times.to_numpy(), index=raw_times.index)
                  - pd.Timedelta(hours=base)).dt.tz_localize("UTC")
    local = approx_utc.dt.tz_convert(zone)
    utc_offset = local.dt.tz_localize(None) - approx_utc.dt.tz_localize(None)
    dst = (utc_offset != pd.Timedelta(hours=standard_h)).astype(int)
    return (base + dst).astype("Int16")


@dataclass
class OffsetProof:
    status: str  # "proven" or "unclear"
    rule_kind: str | None = None
    rule_base_h: int | None = None
    clear_weeks: int = 0
    total_weeks: int = 0
    disagreeing_weeks: list[str] = field(default_factory=list)
    offsets_seen: list[int] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_offset_rule(
    broker: pd.DataFrame, lags: list[WeekLag], min_clear_weeks: int = MIN_CLEAR_WEEKS
) -> OffsetProof:
    """Find the one rule that matches every clear week of the reference check."""
    clear = [(w.week, w.best_lag) for w in lags if w.clear and w.best_lag is not None]
    return fit_rule_to_weeks(broker, clear, len(lags), min_clear_weeks)


def fit_rule_to_weeks(
    broker: pd.DataFrame, observed: list[tuple[str, int]], total_weeks: int,
    min_clear_weeks: int = MIN_CLEAR_WEEKS,
) -> OffsetProof:
    """Find the one rule whose offset equals the observed offset in every listed week.

    Zero matching rules, or more than one, gives ``unclear``.
    """
    proof = OffsetProof("unclear", clear_weeks=len(observed), total_weeks=total_weeks,
                        offsets_seen=sorted({lag for _, lag in observed}))
    if len(observed) < min_clear_weeks:
        proof.reason = f"only {len(observed)} clear weeks (need {min_clear_weeks})"
        logger.warning("time offset unclear: %s", proof.reason)
        return proof
    times = pd.Series(broker["time_raw"].to_numpy(), dtype="datetime64[ns]")
    weeks = pd.Series(_week_key(pd.DatetimeIndex(times)).astype(str))
    want = dict(observed)
    matches: list[tuple[str, int]] = []
    fewest_bad: list[str] = []
    for kind in RULE_KINDS:
        for base in LAGS:
            offs = rule_offsets(kind, base, times)
            per_week = pd.DataFrame({"week": weeks, "off": offs}).groupby("week")["off"]
            bad = [week for week, lag in want.items()
                   if week in per_week.groups
                   and set(per_week.get_group(week).dropna().astype(int)) != {lag}]
            if not bad:
                matches.append((kind, base))
            elif not fewest_bad or len(bad) < len(fewest_bad):
                fewest_bad = bad
    if not matches:
        proof.disagreeing_weeks = fewest_bad[:50]
        proof.reason = "no simple rule (fixed, US DST, EU DST) matches every clear week"
        logger.warning("time offset unclear: %s", proof.reason)
        return proof
    if len(matches) > 1:
        proof.reason = f"more than one rule fits: {matches}; need data across a DST change"
        logger.warning("time offset unclear: %s", proof.reason)
        return proof
    proof.status = "proven"
    proof.rule_kind, proof.rule_base_h = matches[0]
    proof.reason = "one rule matches every clear week"
    return proof


def offsets_for(broker: pd.DataFrame, proof: OffsetProof) -> pd.Series:
    """Per-bar offsets from a proven rule. Raises if the proof is not ``proven``."""
    if proof.status != "proven" or proof.rule_kind is None or proof.rule_base_h is None:
        msg = f"time offset is not proven: {proof.reason}"
        logger.error(msg)
        raise TimeOffsetError(msg)
    return rule_offsets(proof.rule_kind, proof.rule_base_h, broker["time_raw"])


def dst_mismatch_weeks(broker: pd.DataFrame, base: int) -> set[str]:
    """Weeks in which US and EU daylight saving differ (about 3 weeks a year).

    In those weeks "Sunday 17:00 New York" and "server midnight" are different hours on
    an EU-DST server, and a broker may open forex at either one. So a session anchor in
    such a week says little about the server clock.
    """
    times = pd.Series(broker["time_raw"].to_numpy(), dtype="datetime64[ns]")
    us = rule_offsets("us_dst", base, times)
    eu = rule_offsets("eu_dst", base, times)
    weeks = pd.Series(_week_key(pd.DatetimeIndex(times)).astype(str))
    return set(weeks[(us != eu).to_numpy()])


def check_known_rule(broker: pd.DataFrame, rule: OffsetProof, anchors: list[AnchorWeek],
                     min_clear_weeks: int = MIN_CLEAR_WEEKS) -> OffsetProof:
    """Check a server clock rule proven on another symbol of the same server.

    The clock offset belongs to the server, not to a symbol. The rule passes if every
    clear anchor week outside the US/EU daylight-saving mismatch weeks agrees with it,
    and at least ``min_clear_weeks`` weeks agree. Mismatch weeks that disagree are
    listed in the result (they are allowed, see ``dst_mismatch_weeks``).
    """
    if rule.status != "proven" or rule.rule_kind is None or rule.rule_base_h is None:
        msg = f"the reference rule is not proven: {rule.reason}"
        logger.error(msg)
        raise TimeOffsetError(msg)
    times = pd.Series(broker["time_raw"].to_numpy(), dtype="datetime64[ns]")
    offs = rule_offsets(rule.rule_kind, rule.rule_base_h, times)
    weeks = pd.Series(_week_key(pd.DatetimeIndex(times)).astype(str))
    per_week = pd.DataFrame({"week": weeks, "off": offs}).groupby("week")["off"]
    mismatch = dst_mismatch_weeks(broker, rule.rule_base_h)
    clear = [w for w in anchors if w.clear and w.best_lag is not None]
    agree, bad, allowed = 0, [], []
    for w in clear:
        if w.week not in per_week.groups:
            continue
        if set(per_week.get_group(w.week).dropna().astype(int)) == {w.best_lag}:
            agree += 1
        elif w.week in mismatch:
            allowed.append(w.week)
        else:
            bad.append(w.week)
    out = OffsetProof("unclear", rule.rule_kind, rule.rule_base_h, clear_weeks=len(clear),
                      total_weeks=len(anchors), disagreeing_weeks=bad[:50] + allowed[:50],
                      offsets_seen=sorted({w.best_lag for w in clear if w.best_lag is not None}))
    if bad:
        out.reason = (f"{len(bad)} clear weeks outside the DST mismatch weeks disagree with "
                      f"{rule.rule_kind}+{rule.rule_base_h}")
    elif agree < min_clear_weeks:
        out.reason = f"only {agree} weeks agree (need {min_clear_weeks})"
    else:
        out.status = "proven"
        out.reason = (f"{agree} of {len(clear)} clear weeks agree; {len(allowed)} disagree, "
                      "all in US/EU DST mismatch weeks (allowed)")
    if out.status != "proven":
        logger.warning("known rule check failed: %s", out.reason)
    return out
