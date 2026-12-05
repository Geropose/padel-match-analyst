import math
from pathlib import Path
from typing import get_args

import pytest
from conftest import build_match

from padel_analyst.metrics import RANK_METRICS
from padel_analyst.schema import PLAYERS, save_match
from padel_analyst.synthetic import synthetic_01, synthetic_03
from padel_analyst.tools import (
    MIN_COVERAGE,
    TOOLS,
    RankMetric,
    ToolContext,
    WindowSpec,
    call_tool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ctx(tmp_path_factory: pytest.TempPathFactory) -> ToolContext:
    matches = tmp_path_factory.mktemp("matches")
    for synth in (synthetic_01(), synthetic_03()):
        save_match(synth.match, matches / synth.match.meta.match_id)
    return ToolContext(matches_dir=matches, drills_path=REPO_ROOT / "data" / "drills.yaml")


def test_rank_metric_literal_matches_metrics_module() -> None:
    assert set(get_args(RankMetric)) == set(RANK_METRICS)


def test_match_info_reports_teams_segments_and_coverage(ctx: ToolContext) -> None:
    result = call_tool(ctx, "get_match_info", {"match_id": "synthetic-03"})
    assert result.ok
    assert result.data["teams"] == {"1": ["A", "B"], "2": ["C", "D"]}
    assert [s["name"] for s in result.data["segments"]] == ["set_1", "set_2"]
    by_metric = {(e.metric, e.player): e.value for e in result.evidence}
    assert by_metric[("duration", None)] == 1200.0
    assert by_metric[("coverage", "D")] == pytest.approx(0.7)  # 0.4 of half the match missing


def test_distance_evidence_carries_window_unit_and_coverage(ctx: ToolContext) -> None:
    result = call_tool(
        ctx,
        "distance_covered",
        {"match_id": "synthetic-01", "player": "A", "window": {"segment": "set_2"}},
    )
    assert result.ok
    (ev,) = result.evidence
    assert (ev.metric, ev.unit, ev.start_s, ev.end_s) == ("distance", "m", 600.0, 1200.0)
    assert ev.value == pytest.approx(1400.0)
    assert ev.coverage == 1.0
    assert result.data["dropped_jumps"] == 0


def test_zone_time_returns_fraction_and_seconds(ctx: ToolContext) -> None:
    result = call_tool(ctx, "zone_time", {"match_id": "synthetic-01", "player": "A", "zone": "net"})
    values = {e.metric: e.value for e in result.evidence}
    assert values == {
        "zone_fraction:net": 0.4,
        "zone_seconds:net": pytest.approx(480.0),
    }


def test_zone_time_without_zone_returns_all_three(ctx: ToolContext) -> None:
    result = call_tool(ctx, "zone_time", {"match_id": "synthetic-01", "player": "B"})
    assert len(result.evidence) == 6


def test_explicit_time_range(ctx: ToolContext) -> None:
    result = call_tool(
        ctx,
        "speed_stats",
        {
            "match_id": "synthetic-01",
            "player": "A",
            "stat": "max",
            "window": {"start_s": 300, "end_s": 600},
        },
    )
    assert result.ok
    assert result.evidence[0].value == pytest.approx(5.0)
    assert result.evidence[0].metric == "max_speed"


def test_partner_spacing_tool(ctx: ToolContext) -> None:
    result = call_tool(ctx, "partner_spacing", {"match_id": "synthetic-01", "team": "1"})
    assert result.ok
    assert result.evidence[0].team == "1"
    assert result.evidence[0].unit == "m"


def test_rank_players_tool(ctx: ToolContext) -> None:
    result = call_tool(ctx, "rank_players", {"match_id": "synthetic-01", "metric": "distance"})
    assert result.data["order"] == ["A", "C", "D", "B"]
    assert [e.player for e in result.evidence] == ["A", "C", "D", "B"]


def test_low_coverage_is_an_error_not_a_number(ctx: ToolContext) -> None:
    """The case the eval calls 'low coverage': phrased like a normal question."""
    result = call_tool(
        ctx,
        "distance_covered",
        {"match_id": "synthetic-03", "player": "D", "window": {"segment": "set_2"}},
    )
    assert not result.ok
    assert result.error is not None
    assert result.error.code == "insufficient_coverage"
    assert "40%" in result.error.detail
    assert result.evidence == ()


def test_ranking_refuses_when_one_player_is_mostly_missing(ctx: ToolContext) -> None:
    result = call_tool(
        ctx,
        "rank_players",
        {"match_id": "synthetic-03", "metric": "distance", "window": {"segment": "set_2"}},
    )
    assert result.error is not None
    assert result.error.code == "insufficient_coverage"
    assert "player D" in result.error.detail


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("ball_speed", {}, "unknown_tool"),
        ("distance_covered", {"match_id": "synthetic-01", "player": "E"}, "unknown_player"),
        ("distance_covered", {"match_id": "synthetic-01"}, "invalid_arguments"),
        (
            "distance_covered",
            {"match_id": "synthetic-01", "player": "A", "colour": "red"},
            "invalid_arguments",
        ),
        ("distance_covered", {"match_id": "tuesday", "player": "A"}, "unknown_match"),
        (
            "distance_covered",
            {"match_id": "synthetic-01", "player": "A", "window": {"segment": "tie-break"}},
            "unknown_segment",
        ),
        (
            "distance_covered",
            {"match_id": "synthetic-01", "player": "A", "window": {"start_s": 1000, "end_s": 5000}},
            "invalid_window",
        ),
        (
            "speed_stats",
            {"match_id": "synthetic-01", "player": "A", "stat": "median"},
            "invalid_arguments",
        ),
        ("partner_spacing", {"match_id": "synthetic-01", "team": "3"}, "invalid_arguments"),
    ],
)
def test_bad_calls_return_typed_errors(
    ctx: ToolContext, name: str, args: dict[str, object], code: str
) -> None:
    result = call_tool(ctx, name, args)
    assert not result.ok
    assert result.error is not None
    assert result.error.code == code


def test_match_id_cannot_leave_the_matches_directory(ctx: ToolContext) -> None:
    """REVISION.md #14: a match id is a name, never a path."""
    sneaky = f"../{ctx.matches_dir.name}/synthetic-01"  # resolves to a real match directory
    result = call_tool(ctx, "get_match_info", {"match_id": sneaky})
    assert result.error is not None
    assert result.error.code == "unknown_match"


# --- nothing unmeasurable is evidence (REVISION.md #1) ---------------------------


@pytest.fixture(scope="module")
def flicker_ctx(tmp_path_factory: pytest.TempPathFactory) -> ToolContext:
    """10 s at 10 Hz. A is visible every other sample: coverage exactly 0.5, yet
    no step between two visible samples. B is visible in runs of 0.6 s (coverage
    0.6): distance and mean speed are measurable, a 1 s maximum is not. C and D
    stand still, which is a measurement of 0 m."""
    a = [(5.0, 2.0 + 0.1 * k) if k % 2 == 0 else None for k in range(100)]
    b = [(5.0, 6.0 + 0.1 * (k % 10)) if k % 10 < 6 else None for k in range(100)]
    match = build_match({"A": a, "B": b}, match_id="flicker")
    matches = tmp_path_factory.mktemp("flicker")
    save_match(match, matches / "flicker")
    return ToolContext(matches_dir=matches, drills_path=REPO_ROOT / "data" / "drills.yaml")


@pytest.mark.parametrize(
    ("name", "args", "who"),
    [
        ("distance_covered", {"player": "A"}, "player A"),
        ("speed_stats", {"player": "A", "stat": "mean"}, "player A"),
        ("speed_stats", {"player": "B", "stat": "max"}, "player B"),
        ("rank_players", {"metric": "distance"}, "player A"),
        ("rank_players", {"metric": "max_speed"}, "player A, B"),
    ],
)
def test_enough_coverage_without_a_measurement_is_refused(
    flicker_ctx: ToolContext, name: str, args: dict[str, object], who: str
) -> None:
    result = call_tool(flicker_ctx, name, {"match_id": "flicker", **args})
    assert not result.ok
    assert result.error is not None
    assert result.error.code == "insufficient_coverage"
    assert who in result.error.detail


def test_measurable_values_with_partial_coverage_still_pass(flicker_ctx: ToolContext) -> None:
    distance = call_tool(flicker_ctx, "distance_covered", {"match_id": "flicker", "player": "B"})
    assert distance.ok and distance.evidence[0].coverage == pytest.approx(0.6)
    still = call_tool(flicker_ctx, "distance_covered", {"match_id": "flicker", "player": "C"})
    assert still.ok and still.evidence[0].value == 0.0


def test_no_tool_returns_nan_as_evidence(flicker_ctx: ToolContext) -> None:
    calls = [
        (name, {"match_id": "flicker", "player": p, **extra})
        for p in PLAYERS
        for name, extra in [
            ("distance_covered", {}),
            ("zone_time", {}),
            ("speed_stats", {"stat": "mean"}),
            ("speed_stats", {"stat": "max"}),
        ]
    ]
    calls += [("partner_spacing", {"match_id": "flicker", "team": t}) for t in ("1", "2")]
    calls += [("rank_players", {"match_id": "flicker", "metric": m}) for m in RANK_METRICS]
    for name, args in calls:
        for e in call_tool(flicker_ctx, name, args).evidence:
            assert math.isfinite(e.value), (name, args, e)


def test_unknown_match_lists_the_known_ones(ctx: ToolContext) -> None:
    result = call_tool(ctx, "get_match_info", {"match_id": "tuesday"})
    assert result.error is not None
    assert "synthetic-01" in result.error.detail


@pytest.mark.parametrize(
    "window",
    [
        {"segment": "set_1", "start_s": 0, "end_s": 10},
        {"start_s": 10},
    ],
)
def test_window_spec_rejects_mixed_or_half_ranges(window: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        WindowSpec.model_validate(window)


def test_drills_come_from_the_catalogue_only(ctx: ToolContext) -> None:
    result = call_tool(ctx, "get_drills", {"focus": "spacing"})
    assert result.ok
    assert result.evidence == ()  # advice is never cited as a measurement
    assert {d["focus"] for d in result.data["drills"]} == {"spacing"}
    assert len(result.data["drills"]) >= 1


def test_every_focus_has_at_least_one_drill(ctx: ToolContext) -> None:
    for focus in ("net_time", "transition", "movement", "spacing"):
        assert call_tool(ctx, "get_drills", {"focus": focus}).data["drills"]


def test_registry_and_threshold() -> None:
    assert set(TOOLS) == {
        "get_match_info",
        "distance_covered",
        "zone_time",
        "speed_stats",
        "partner_spacing",
        "rank_players",
        "get_drills",
    }
    assert MIN_COVERAGE == 0.5
