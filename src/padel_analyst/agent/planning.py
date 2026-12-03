"""Deterministic routing and planning: the code half of "the LLM reads, code decides".

Pure functions over a :class:`ParsedQuestion`, so routing, abstention and
clarification are tested without any model (docs/DECISIONS.md D-04, D-06).
"""

from dataclasses import dataclass
from typing import Literal

from padel_analyst.agent.state import (
    MAX_CLARIFICATIONS,
    AbstainReason,
    ClarifySlot,
    ParsedQuestion,
    Plan,
    ToolCallRecord,
)
from padel_analyst.schema import MatchMeta
from padel_analyst.tools import ToolErrorCode

SECONDS_PER_MINUTE = 60.0


@dataclass(frozen=True)
class Route:
    """Where the graph goes next: ``plan`` (answer), ``recommend``, ``clarify`` or ``abstain``."""

    kind: Literal["plan", "recommend", "clarify", "abstain"]
    slot: ClarifySlot | None = None
    reason: AbstainReason | None = None


def _has_window(p: ParsedQuestion) -> bool:
    return (
        p.segment is not None
        or p.start_min is not None
        or p.end_min is not None
        or p.last_minutes is not None
    )


def missing_slot(p: ParsedQuestion) -> ClarifySlot | None:
    """The first field the question needs but does not state (D-06), or ``None``.

    Order: player, zone, stat, window. No time reference at all is the whole
    match, not a missing window; only a vague one is.
    """
    needs_player = p.intent == "recommendation" or (
        p.intent == "metric" and p.metric != "partner_spacing"
    )
    if needs_player and p.player is None:
        return "player"
    spacing = p.intent == "metric" and p.metric == "partner_spacing"
    if spacing and p.team is None and p.player is None:
        return "player"  # "which pair?": naming either player is enough
    if p.metric in ("zone_fraction", "zone_seconds") and p.zone is None:
        return "zone"
    if p.metric == "speed" and p.stat is None:
        return "stat"
    if p.vague_time and not _has_window(p):
        return "window"
    return None


def route(parsed: ParsedQuestion | None, clarifications_used: int) -> Route:
    """Decide what to do with a parsed question.

    Unparseable or metric-less questions abstain as unresolved; after
    ``MAX_CLARIFICATIONS`` rounds a still-missing field abstains instead of
    asking again.
    """
    if parsed is None:
        return Route("abstain", reason="unresolved_ambiguity")
    if parsed.intent == "unsupported":
        return Route("abstain", reason=parsed.unsupported_reason or "not_in_data")
    if parsed.intent in ("metric", "ranking") and parsed.metric is None:
        return Route("abstain", reason="unresolved_ambiguity")
    if parsed.intent == "ranking" and parsed.metric == "partner_spacing":
        return Route("abstain", reason="unresolved_ambiguity")
    slot = missing_slot(parsed)
    if slot is not None:
        return clarify_or_give_up(slot, clarifications_used)
    return Route("recommend" if parsed.intent == "recommendation" else "plan")


def clarify_or_give_up(slot: ClarifySlot, clarifications_used: int) -> Route:
    """Ask for ``slot``, unless the clarification budget is spent."""
    if clarifications_used >= MAX_CLARIFICATIONS:
        return Route("abstain", reason="unresolved_ambiguity")
    return Route("clarify", slot=slot)


def route_tool_error(code: ToolErrorCode, clarifications_used: int) -> Route:
    """A failed tool call becomes an abstention or a clarification, never an error message."""
    if code == "insufficient_coverage":
        return Route("abstain", reason="insufficient_coverage")
    if code == "unknown_match":
        return Route("abstain", reason="other_match")
    if code in ("unknown_segment", "invalid_window"):
        return clarify_or_give_up("window", clarifications_used)
    if code == "unknown_player":
        return clarify_or_give_up("player", clarifications_used)
    return Route("abstain", reason="unresolved_ambiguity")


def window_args(p: ParsedQuestion, meta: MatchMeta) -> dict[str, object] | None:
    """The tool ``window`` argument, in seconds; ``None`` means the whole match.

    Explicit minutes are the most specific reference, so they win when the
    model also fills a segment. ``last_minutes`` counts back from the end of
    the match; a range with only one end is closed with the start or the end
    of the match. A segment name alone is passed through (the tool validates it).
    """
    duration = meta.duration_s
    if p.start_min is None and p.end_min is None and p.last_minutes is None:
        return None if p.segment is None else {"segment": p.segment}
    if p.last_minutes is not None:
        return {
            "start_s": max(0.0, duration - p.last_minutes * SECONDS_PER_MINUTE),
            "end_s": duration,
        }
    start = (p.start_min or 0.0) * SECONDS_PER_MINUTE
    end = duration if p.end_min is None else p.end_min * SECONDS_PER_MINUTE
    return {"start_s": start, "end_s": end}


def _call(
    name: str, match_id: str, window: dict[str, object] | None, **args: object
) -> ToolCallRecord:
    full: dict[str, object] = {"match_id": match_id, **args}
    if window is not None:
        full["window"] = window
    return ToolCallRecord(name=name, args=full)


def _rank_metric(p: ParsedQuestion) -> str:
    if p.metric == "distance":
        return "distance"
    if p.metric in ("zone_fraction", "zone_seconds"):
        return f"{p.zone}_fraction"  # seconds rank like fractions over a shared window
    return f"{p.stat}_speed"


def plan_tools(p: ParsedQuestion, meta: MatchMeta) -> Plan:
    """Translate a complete question 1:1 into tool calls (call :func:`route` first)."""
    window = window_args(p, meta)
    mid = meta.match_id
    if p.intent == "ranking":
        return Plan(
            calls=(_call("rank_players", mid, window, metric=_rank_metric(p)),),
            rank_pick="last" if p.order == "least" else "first",
        )
    if p.intent == "recommendation":
        team = meta.team_of(p.player)  # type: ignore[arg-type]
        return Plan(
            calls=(
                _call("zone_time", mid, window, player=p.player),
                _call("distance_covered", mid, window, player=p.player),
                _call("speed_stats", mid, window, player=p.player, stat="mean"),
                _call("speed_stats", mid, window, player=p.player, stat="max"),
                _call("partner_spacing", mid, window, team=team),
            )
        )
    if p.metric == "distance":
        return Plan(
            calls=(_call("distance_covered", mid, window, player=p.player),),
            answer_metric="distance",
        )
    if p.metric in ("zone_fraction", "zone_seconds"):
        return Plan(
            calls=(_call("zone_time", mid, window, player=p.player, zone=p.zone),),
            answer_metric=f"{p.metric}:{p.zone}",
        )
    if p.metric == "speed":
        return Plan(
            calls=(_call("speed_stats", mid, window, player=p.player, stat=p.stat),),
            answer_metric=f"{p.stat}_speed",
        )
    team = p.team or meta.team_of(p.player)  # type: ignore[arg-type]
    return Plan(
        calls=(_call("partner_spacing", mid, window, team=team),),
        answer_metric="partner_spacing",
    )
