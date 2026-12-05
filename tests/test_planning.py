"""Routing, clarification budget and the ParsedQuestion -> tool call translation."""

import pytest

from padel_analyst.agent.planning import (
    Route,
    missing_slot,
    plan_tools,
    route,
    route_tool_error,
    window_args,
    window_conflict,
)
from padel_analyst.agent.state import MAX_CLARIFICATIONS, ParsedQuestion
from padel_analyst.schema import MatchMeta, Segment


def P(**fields: object) -> ParsedQuestion:  # noqa: N802 - reads like a constructor
    return ParsedQuestion.model_validate({"intent": "metric", **fields})


META = MatchMeta(
    match_id="synthetic-01",
    source="synthetic",
    sample_rate_hz=10.0,
    duration_s=1200.0,
    teams={"1": ("A", "B"), "2": ("C", "D")},
    segments=(
        Segment(name="set_1", start_s=0.0, end_s=600.0),
        Segment(name="set_2", start_s=600.0, end_s=1200.0),
    ),
)


@pytest.mark.parametrize(
    ("parsed", "slot"),
    [
        (P(metric="distance"), "player"),
        (P(metric="distance", player="A"), None),  # no time reference: whole match
        (P(metric="zone_fraction", player="A"), "zone"),
        (P(metric="zone_seconds", player="A", zone="net"), None),
        (P(metric="speed", player="D"), "stat"),
        (P(metric="speed", player="D", stat="max"), None),
        (P(metric="distance", player="A", vague_time=True), "window"),
        (P(metric="distance", player="A", vague_time=True, last_minutes=5), None),
        (P(metric="partner_spacing"), "player"),
        (P(metric="partner_spacing", team="2"), None),
        (P(metric="partner_spacing", player="C"), None),
        (P(intent="ranking", metric="distance"), None),  # "¿quién...?" is not ambiguous
        (P(intent="ranking", metric="speed"), "stat"),
        (P(intent="recommendation"), "player"),
        (P(metric="zone_fraction", zone=None), "player"),  # player is asked first
    ],
)
def test_missing_slot_follows_d06(parsed: ParsedQuestion, slot: str | None) -> None:
    assert missing_slot(parsed) == slot


def test_route() -> None:
    assert route(None, 0, META) == Route("abstain", reason="unresolved_ambiguity")
    assert route(P(intent="unsupported", unsupported_reason="identity"), 0, META) == Route(
        "abstain", reason="identity"
    )
    assert route(P(intent="unsupported"), 0, META).reason == "not_in_data"
    assert route(P(metric=None), 0, META).reason == "unresolved_ambiguity"
    assert route(P(intent="ranking", metric="partner_spacing"), 0, META).kind == "abstain"
    assert route(P(metric="distance"), 0, META) == Route("clarify", slot="player")
    assert route(P(metric="distance"), MAX_CLARIFICATIONS, META) == Route(
        "abstain", reason="unresolved_ambiguity"
    )
    assert route(P(metric="distance", player="A"), 0, META).kind == "plan"
    assert route(P(intent="recommendation", player="A"), 0, META).kind == "recommend"


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("insufficient_coverage", Route("abstain", reason="insufficient_coverage")),
        ("unknown_match", Route("abstain", reason="other_match")),
        ("unknown_segment", Route("clarify", slot="window")),
        ("invalid_window", Route("clarify", slot="window")),
        ("unknown_player", Route("clarify", slot="player")),
        ("invalid_arguments", Route("abstain", reason="unresolved_ambiguity")),
    ],
)
def test_tool_errors_become_routes(code: str, expected: Route) -> None:
    assert route_tool_error(code, 0) == expected  # type: ignore[arg-type]


def test_tool_error_clarification_respects_the_budget() -> None:
    assert route_tool_error("unknown_segment", MAX_CLARIFICATIONS).kind == "abstain"


@pytest.mark.parametrize(
    ("parsed", "window"),
    [
        (P(), None),
        (P(segment="set_2"), {"segment": "set_2"}),
        (P(start_min=5, end_min=10), {"start_s": 300.0, "end_s": 600.0}),
        (P(last_minutes=5), {"start_s": 900.0, "end_s": 1200.0}),
        (P(last_minutes=50), {"start_s": 0.0, "end_s": 1200.0}),
        (P(start_min=15), {"start_s": 900.0, "end_s": 1200.0}),
        (P(end_min=3), {"start_s": 0.0, "end_s": 180.0}),
        # explicit minutes are more specific than a segment the model also filled
        (P(segment="set_1", start_min=5, end_min=10), {"start_s": 300.0, "end_s": 600.0}),
        # REVISION.md #11: "the last N minutes" of a segment count back from its end
        (P(segment="set_1", last_minutes=5), {"start_s": 300.0, "end_s": 600.0}),
        (P(segment="set_2", last_minutes=50), {"start_s": 600.0, "end_s": 1200.0}),
        # an open range with a segment closes at the segment's edges
        (P(segment="set_1", start_min=5), {"start_s": 300.0, "end_s": 600.0}),
    ],
)
def test_window_args_in_seconds(parsed: ParsedQuestion, window: dict | None) -> None:
    assert window_args(parsed, META) == window


@pytest.mark.parametrize(
    ("parsed", "conflict"),
    [
        (P(segment="set_2"), False),
        (P(start_min=0, end_min=5), False),
        (P(segment="set_1", start_min=5, end_min=10), False),  # inside set 1: match clock
        (P(segment="set_2", last_minutes=5), False),  # counted back from the end of set 2
        (P(segment="set_2", start_min=0, end_min=5), True),  # minutes 0-5 are not in set 2
        (P(segment="set_1", start_min=5), False),
        (P(segment="tie-break", start_min=0, end_min=5), True),  # no such segment
        (P(segment="tie-break", last_minutes=5), True),
    ],
)
def test_window_conflict(parsed: ParsedQuestion, conflict: bool) -> None:
    assert window_conflict(parsed, META) is conflict


def test_a_conflicting_window_is_asked_not_guessed() -> None:
    """REVISION.md #11: a segment plus minutes outside it is not silently resolved."""
    parsed = P(metric="distance", player="A", segment="set_2", start_min=0, end_min=5)
    assert route(parsed, 0, META) == Route("clarify", slot="window")
    assert route(parsed, MAX_CLARIFICATIONS, META).kind == "abstain"


def test_plan_translates_each_metric() -> None:
    plan = plan_tools(P(metric="distance", player="C"), META)
    assert [(c.name, c.args) for c in plan.calls] == [
        ("distance_covered", {"match_id": "synthetic-01", "player": "C"})
    ]
    assert plan.answer_metric == "distance"
    plan = plan_tools(P(metric="zone_seconds", player="A", zone="back", segment="set_1"), META)
    assert plan.calls[0].args == {
        "match_id": "synthetic-01",
        "player": "A",
        "zone": "back",
        "window": {"segment": "set_1"},
    }
    assert plan.answer_metric == "zone_seconds:back"
    plan = plan_tools(P(metric="speed", player="D", stat="max"), META)
    assert (plan.calls[0].args["stat"], plan.answer_metric) == ("max", "max_speed")
    plan = plan_tools(P(metric="partner_spacing", player="D"), META)
    assert (plan.calls[0].args["team"], plan.answer_metric) == ("2", "partner_spacing")


@pytest.mark.parametrize(
    ("parsed", "metric", "pick"),
    [
        (P(intent="ranking", metric="distance", order="least"), "distance", "last"),
        (P(intent="ranking", metric="zone_fraction", zone="net"), "net_fraction", "first"),
        # REVISION.md #5: seconds rank by seconds, not by fractions
        (P(intent="ranking", metric="zone_seconds", zone="net"), "net_seconds", "first"),
        (P(intent="ranking", metric="speed", stat="mean", order="most"), "mean_speed", "first"),
    ],
)
def test_plan_rankings(parsed: ParsedQuestion, metric: str, pick: str) -> None:
    plan = plan_tools(parsed, META)
    assert (plan.calls[0].name, plan.calls[0].args["metric"], plan.rank_pick) == (
        "rank_players",
        metric,
        pick,
    )


def test_plan_recommendation_gathers_the_player_profile() -> None:
    plan = plan_tools(P(intent="recommendation", player="B"), META)
    assert [c.name for c in plan.calls] == [
        "zone_time",
        "distance_covered",
        "speed_stats",
        "speed_stats",
        "partner_spacing",
    ]
    assert plan.calls[-1].args["team"] == "1"
