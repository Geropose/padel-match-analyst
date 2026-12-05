"""Typed tool contracts over the metrics (docs/ARCHITECTURE.md §6).

Every tool takes a pydantic input model and returns a :class:`ToolResult`:
either evidence (numbers with match, player, window, unit and coverage) or a
:class:`ToolError` with a closed set of codes. Tools never raise: the agent
turns error codes into abstentions or clarifications.

``call_tool`` is the single entry point. It validates raw arguments (as a
model would produce them), so invalid tool calls are counted, not crashed on.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from padel_analyst import metrics
from padel_analyst.court import ZONES, Zone
from padel_analyst.schema import MATCH_ID_PATTERN, PLAYERS, Match, Player, TeamId, load_match

MIN_COVERAGE = 0.5  # docs/DECISIONS.md D-10

ToolErrorCode = Literal[
    "unknown_tool",
    "invalid_arguments",
    "unknown_match",
    "unknown_player",
    "unknown_segment",
    "invalid_window",
    "insufficient_coverage",
]
DrillFocus = Literal["net_time", "transition", "movement", "spacing"]
RankMetric = Literal[
    "distance",
    "net_fraction",
    "middle_fraction",
    "back_fraction",
    "net_seconds",
    "middle_seconds",
    "back_seconds",
    "mean_speed",
    "max_speed",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WindowSpec(_Strict):
    """A time window: a named segment, an explicit ``[start_s, end_s)`` range, or neither.

    Neither means the whole match.
    """

    segment: str | None = None
    start_s: float | None = Field(default=None, ge=0)
    end_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_kind(self) -> "WindowSpec":
        has_range = self.start_s is not None or self.end_s is not None
        if self.segment is not None and has_range:
            raise ValueError("give either a segment or start_s/end_s, not both")
        if has_range and (self.start_s is None or self.end_s is None):
            raise ValueError("a time range needs both start_s and end_s")
        return self


class Evidence(_Strict):
    """One measured value, citable in an answer.

    ``evidence_id`` is assigned by the agent when it collects results ("E1", ...).
    ``unit`` is one of ``m``, ``s``, ``fraction``, ``m/s``.
    """

    evidence_id: str | None = None
    tool: str
    match_id: str
    player: Player | None = None
    team: TeamId | None = None
    start_s: float
    end_s: float
    metric: str
    value: float
    unit: str
    coverage: float


class ToolError(_Strict):
    """Why a tool could not produce evidence."""

    code: ToolErrorCode
    detail: str


class ToolResult(_Strict):
    """Outcome of one tool call: evidence and extra data, or an error."""

    tool: str
    ok: bool
    evidence: tuple[Evidence, ...] = ()
    data: dict[str, Any] = Field(default_factory=dict)
    error: ToolError | None = None


# --- inputs ------------------------------------------------------------------


class MatchInfoInput(_Strict):
    match_id: str


class DistanceInput(_Strict):
    match_id: str
    player: Player
    window: WindowSpec | None = None


class ZoneTimeInput(_Strict):
    match_id: str
    player: Player
    zone: Zone | None = None
    window: WindowSpec | None = None


class SpeedInput(_Strict):
    match_id: str
    player: Player
    stat: Literal["mean", "max"]
    window: WindowSpec | None = None


class SpacingInput(_Strict):
    match_id: str
    team: TeamId
    window: WindowSpec | None = None


class RankInput(_Strict):
    match_id: str
    metric: RankMetric
    window: WindowSpec | None = None


class DrillsInput(_Strict):
    focus: DrillFocus


# --- context -----------------------------------------------------------------


class _ToolFailureError(Exception):
    def __init__(self, code: ToolErrorCode, detail: str) -> None:
        super().__init__(detail)
        self.error = ToolError(code=code, detail=detail)


@dataclass
class ToolContext:
    """Where tools find data: one directory per match, and the drill catalogue."""

    matches_dir: Path
    drills_path: Path
    _cache: dict[str, Match] = field(default_factory=dict, repr=False)

    def match(self, match_id: str) -> Match:
        """The match called ``match_id``, loaded once and cached.

        A match id is a name (``MATCH_ID_PATTERN``), never a path: anything
        else is an unknown match, so no input can reach outside ``matches_dir``.
        """
        if match_id not in self._cache:
            directory = self.matches_dir / match_id
            is_name = re.fullmatch(MATCH_ID_PATTERN, match_id) is not None
            if not is_name or not (directory / "match.json").is_file():
                known = ", ".join(self.match_ids()) or "none"
                raise _ToolFailureError("unknown_match", f"no match {match_id!r}; known: {known}")
            self._cache[match_id] = load_match(directory)
        return self._cache[match_id]

    def match_ids(self) -> list[str]:
        """Ids of every match directory under ``matches_dir``."""
        return sorted(p.parent.name for p in self.matches_dir.glob("*/match.json"))


def _resolve(match: Match, window: WindowSpec | None) -> tuple[float, float]:
    """Window as ``(start_s, end_s)`` in seconds, validated against the match."""
    if window is None or (window.segment is None and window.start_s is None):
        start, end = 0.0, match.meta.duration_s
    elif window.segment is not None:
        try:
            seg = match.meta.segment(window.segment)
        except KeyError:
            names = ", ".join(s.name for s in match.meta.segments) or "none"
            raise _ToolFailureError(
                "unknown_segment", f"no segment {window.segment!r}; segments: {names}"
            ) from None
        start, end = seg.start_s, seg.end_s
    else:
        start, end = window.start_s, window.end_s  # type: ignore[assignment]
    try:
        metrics.window_indices(match, start, end)
    except metrics.InvalidWindowError as exc:
        raise _ToolFailureError("invalid_window", str(exc)) from None
    return start, end


def _require_coverage(value: float, who: str) -> None:
    if value < MIN_COVERAGE:
        raise _ToolFailureError(
            "insufficient_coverage",
            f"{who} visible in {value:.0%} of the window; at least {MIN_COVERAGE:.0%} is needed",
        )


def _require_measured(value: float, who: str) -> None:
    """Refuse a NaN: the metric could not be measured despite enough coverage.

    Enough visible samples is not enough steps: a player seen every other
    sample has no step to measure a distance on, and a maximum speed needs a
    continuous run of ``metrics.SPEED_WINDOW_S``. No NaN is ever evidence.
    """
    if math.isnan(value):
        raise _ToolFailureError(
            "insufficient_coverage",
            f"{who} is not tracked continuously enough in the window to measure this",
        )


# --- tools -------------------------------------------------------------------


def get_match_info(ctx: ToolContext, args: MatchInfoInput) -> ToolResult:
    """Duration, teams, segments, sample rate and per-player coverage of a match."""
    match = ctx.match(args.match_id)
    meta = match.meta
    full = (0.0, meta.duration_s)
    evidence = [
        Evidence(
            tool="get_match_info",
            match_id=meta.match_id,
            start_s=0.0,
            end_s=meta.duration_s,
            metric="duration",
            value=meta.duration_s,
            unit="s",
            coverage=1.0,
        )
    ]
    for player in PLAYERS:
        cov = metrics.coverage(match, player, *full)
        evidence.append(
            Evidence(
                tool="get_match_info",
                match_id=meta.match_id,
                player=player,
                start_s=0.0,
                end_s=meta.duration_s,
                metric="coverage",
                value=cov,
                unit="fraction",
                coverage=cov,
            )
        )
    data = {
        "teams": {team: list(pair) for team, pair in meta.teams.items()},
        "segments": [s.model_dump() for s in meta.segments],
        "sample_rate_hz": meta.sample_rate_hz,
        "source": meta.source,
    }
    return ToolResult(tool="get_match_info", ok=True, evidence=tuple(evidence), data=data)


def distance_covered(ctx: ToolContext, args: DistanceInput) -> ToolResult:
    """Metres covered by a player in a window."""
    match = ctx.match(args.match_id)
    start, end = _resolve(match, args.window)
    cov = metrics.coverage(match, args.player, start, end)
    _require_coverage(cov, f"player {args.player}")
    result = metrics.distance_covered(match, args.player, start, end)
    _require_measured(result.distance_m, f"player {args.player}")
    ev = Evidence(
        tool="distance_covered",
        match_id=args.match_id,
        player=args.player,
        start_s=start,
        end_s=end,
        metric="distance",
        value=result.distance_m,
        unit="m",
        coverage=cov,
    )
    data = {"observed_s": result.observed_s, "dropped_jumps": result.dropped_jumps}
    return ToolResult(tool="distance_covered", ok=True, evidence=(ev,), data=data)


def zone_time(ctx: ToolContext, args: ZoneTimeInput) -> ToolResult:
    """Fraction of visible time and seconds a player spent in one zone, or in all three."""
    match = ctx.match(args.match_id)
    start, end = _resolve(match, args.window)
    cov = metrics.coverage(match, args.player, start, end)
    _require_coverage(cov, f"player {args.player}")
    result = metrics.zone_time(match, args.player, start, end)
    zones = (args.zone,) if args.zone is not None else ZONES
    evidence: list[Evidence] = []
    for zone in zones:
        for metric, value, unit in (
            (f"zone_fraction:{zone.value}", result.fractions[zone], "fraction"),
            (f"zone_seconds:{zone.value}", result.seconds[zone], "s"),
        ):
            evidence.append(
                Evidence(
                    tool="zone_time",
                    match_id=args.match_id,
                    player=args.player,
                    start_s=start,
                    end_s=end,
                    metric=metric,
                    value=value,
                    unit=unit,
                    coverage=cov,
                )
            )
    data = {"visible_s": result.visible_s}
    return ToolResult(tool="zone_time", ok=True, evidence=tuple(evidence), data=data)


def speed_stats(ctx: ToolContext, args: SpeedInput) -> ToolResult:
    """Mean or maximum speed of a player in a window, in m/s."""
    match = ctx.match(args.match_id)
    start, end = _resolve(match, args.window)
    cov = metrics.coverage(match, args.player, start, end)
    _require_coverage(cov, f"player {args.player}")
    result = metrics.speed_stats(match, args.player, start, end)
    value = result.mean_mps if args.stat == "mean" else result.max_mps
    _require_measured(value, f"player {args.player}")
    ev = Evidence(
        tool="speed_stats",
        match_id=args.match_id,
        player=args.player,
        start_s=start,
        end_s=end,
        metric=f"{args.stat}_speed",
        value=value,
        unit="m/s",
        coverage=cov,
    )
    return ToolResult(tool="speed_stats", ok=True, evidence=(ev,))


def partner_spacing(ctx: ToolContext, args: SpacingInput) -> ToolResult:
    """Mean distance between the two players of a team, in metres."""
    match = ctx.match(args.match_id)
    start, end = _resolve(match, args.window)
    result = metrics.partner_spacing(match, args.team, start, end)
    _require_coverage(result.both_visible_fraction, f"team {args.team} (both players)")
    _require_measured(result.mean_m, f"team {args.team} (both players)")
    ev = Evidence(
        tool="partner_spacing",
        match_id=args.match_id,
        team=args.team,
        start_s=start,
        end_s=end,
        metric="partner_spacing",
        value=result.mean_m,
        unit="m",
        coverage=result.both_visible_fraction,
    )
    return ToolResult(tool="partner_spacing", ok=True, evidence=(ev,))


_RANK_UNITS = {
    "distance": "m",
    "net_fraction": "fraction",
    "middle_fraction": "fraction",
    "back_fraction": "fraction",
    "net_seconds": "s",
    "middle_seconds": "s",
    "back_seconds": "s",
    "mean_speed": "m/s",
    "max_speed": "m/s",
}


def rank_players(ctx: ToolContext, args: RankInput) -> ToolResult:
    """All four players ordered by a metric, highest first.

    Refuses when any player is below the coverage threshold, or when the metric
    could not be measured for any player (NaN): a ranking with a half-missing
    player is not a ranking, and a NaN must never sit at either end of one.
    """
    match = ctx.match(args.match_id)
    start, end = _resolve(match, args.window)
    covs = {p: metrics.coverage(match, p, start, end) for p in PLAYERS}
    low = [p for p, c in covs.items() if c < MIN_COVERAGE]
    if low:
        _require_coverage(min(covs[p] for p in low), "player " + ", ".join(low))
    ranking = metrics.rank_players(match, args.metric, start, end)
    unmeasured = [p for p, value in ranking if math.isnan(value)]
    if unmeasured:
        _require_measured(math.nan, "player " + ", ".join(sorted(unmeasured)))
    evidence = tuple(
        Evidence(
            tool="rank_players",
            match_id=args.match_id,
            player=player,
            start_s=start,
            end_s=end,
            metric=args.metric,
            value=value,
            unit=_RANK_UNITS[args.metric],
            coverage=covs[player],
        )
        for player, value in ranking
    )
    data = {"order": [p for p, _ in ranking]}
    return ToolResult(tool="rank_players", ok=True, evidence=evidence, data=data)


def get_drills(ctx: ToolContext, args: DrillsInput) -> ToolResult:
    """Training drills for a focus area, from the curated catalogue. Advice, not evidence."""
    catalogue = yaml.safe_load(ctx.drills_path.read_text(encoding="utf-8"))
    drills = [d for d in catalogue["drills"] if d["focus"] == args.focus]
    return ToolResult(tool="get_drills", ok=True, data={"drills": drills})


@dataclass(frozen=True)
class ToolSpec:
    """A tool's input model and implementation."""

    input_model: type[BaseModel]
    func: Callable[[ToolContext, Any], ToolResult]


TOOLS: dict[str, ToolSpec] = {
    "get_match_info": ToolSpec(MatchInfoInput, get_match_info),
    "distance_covered": ToolSpec(DistanceInput, distance_covered),
    "zone_time": ToolSpec(ZoneTimeInput, zone_time),
    "speed_stats": ToolSpec(SpeedInput, speed_stats),
    "partner_spacing": ToolSpec(SpacingInput, partner_spacing),
    "rank_players": ToolSpec(RankInput, rank_players),
    "get_drills": ToolSpec(DrillsInput, get_drills),
}


def call_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> ToolResult:
    """Validate ``args`` for tool ``name`` and run it. Never raises for bad input."""
    spec = TOOLS.get(name)
    if spec is None:
        error = ToolError(code="unknown_tool", detail=f"no tool {name!r}; tools: {sorted(TOOLS)}")
        return ToolResult(tool=name, ok=False, error=error)
    try:
        parsed = spec.input_model.model_validate(args)
    except ValidationError as exc:
        errors = exc.errors()
        fields = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'args'}: {e['msg']}" for e in errors
        )
        # A bad player label gets its own code: the agent asks which player was meant.
        bad_player = any(e["loc"][:1] == ("player",) and e["type"] != "missing" for e in errors)
        code: ToolErrorCode = "unknown_player" if bad_player else "invalid_arguments"
        return ToolResult(tool=name, ok=False, error=ToolError(code=code, detail=fields))
    try:
        return spec.func(ctx, parsed)
    except _ToolFailureError as failure:
        return ToolResult(tool=name, ok=False, error=failure.error)
