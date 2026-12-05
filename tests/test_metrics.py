import math

import pytest
from conftest import build_match

from padel_analyst.court import Zone
from padel_analyst.metrics import (
    RANK_METRICS,
    InvalidWindowError,
    MetricInputError,
    UnknownPlayerError,
    coverage,
    distance_covered,
    partner_spacing,
    player_metric,
    rank_players,
    speed_stats,
    window_indices,
    zone_time,
)

# --- windows -----------------------------------------------------------------


def test_window_defaults_to_the_whole_match() -> None:
    match = build_match({"A": [(1.0, 1.0)] * 20})  # 2 s at 10 Hz
    assert window_indices(match) == (0, 20)


def test_window_is_half_open_in_seconds() -> None:
    match = build_match({"A": [(1.0, 1.0)] * 20})
    assert window_indices(match, 0.5, 1.0) == (5, 10)
    assert window_indices(match, 0.55, 1.0) == (6, 10)  # 0.55 s falls between samples


@pytest.mark.parametrize(("start", "end"), [(-1.0, 1.0), (0.0, 3.0), (1.0, 1.0), (1.5, 1.0)])
def test_invalid_windows_are_rejected(start: float, end: float) -> None:
    match = build_match({"A": [(1.0, 1.0)] * 20})
    with pytest.raises(InvalidWindowError):
        window_indices(match, start, end)


def test_window_may_end_at_the_match_end() -> None:
    """REVISION.md #18: the end of the match is a valid window end, and the error says so."""
    match = build_match({"A": [(1.0, 1.0)] * 20})
    assert window_indices(match, 0.0, 2.0) == (0, 20)
    with pytest.raises(InvalidWindowError, match=r"inside \[0, 2\.0\] s"):
        window_indices(match, 0.0, 3.0)


def test_window_without_samples_is_rejected() -> None:
    match = build_match({"A": [(1.0, 1.0)] * 20})
    with pytest.raises(InvalidWindowError, match="no sample"):
        window_indices(match, 0.51, 0.59)


def test_unknown_player_is_rejected() -> None:
    match = build_match({"A": [(1.0, 1.0)] * 5})
    with pytest.raises(UnknownPlayerError):
        coverage(match, "E")  # type: ignore[arg-type]


# --- coverage ----------------------------------------------------------------


def test_coverage_counts_visible_samples() -> None:
    match = build_match({"A": [(1.0, 1.0), None, None, (1.0, 1.0)]})
    assert coverage(match, "A") == 0.5
    assert coverage(match, "A", 0.1, 0.3) == 0.0


# --- distance ----------------------------------------------------------------


def _line(start: float, end: float, steps: int, hold: int = 5) -> list[tuple[float, float]]:
    """Hold, straight move along x in ``steps`` equal steps, hold again (y fixed at 2 m)."""
    moving = [(start + (end - start) * i / steps, 2.0) for i in range(1, steps + 1)]
    return [(start, 2.0)] * hold + moving + [(end, 2.0)] * hold


def test_distance_of_a_straight_move_is_exact_despite_smoothing() -> None:
    match = build_match({"A": _line(1.0, 3.0, steps=10)})  # 2 m at 2 m/s
    result = distance_covered(match, "A")
    assert result.distance_m == pytest.approx(2.0, abs=1e-9)
    assert result.observed_s == pytest.approx(1.9)  # 20 samples -> 19 steps
    assert result.dropped_jumps == 0


def test_out_and_back_counts_both_legs() -> None:
    track = _line(1.0, 3.0, steps=10) + _line(3.0, 1.0, steps=10)[5:]
    assert distance_covered(build_match({"A": track}), "A").distance_m == pytest.approx(4.0)


def test_tracker_jump_is_dropped_and_counted() -> None:
    still = [(5.0, 2.0)] * 6
    track = [*still, (0.5, 2.0), *still]  # one sample 4.5 m away: 45 m/s, twice
    result = distance_covered(build_match({"A": track}), "A")
    assert result.distance_m == pytest.approx(0.0)
    assert result.dropped_jumps == 2


def test_no_distance_is_invented_across_a_gap() -> None:
    track = [(1.0, 2.0)] * 5 + [None] * 10 + [(6.0, 2.0)] * 5  # reappears 5 m away
    result = distance_covered(build_match({"A": track}), "A")
    assert result.distance_m == 0.0
    assert result.observed_s == pytest.approx(0.8)  # 4 + 4 steps inside the two runs


def test_distance_respects_the_window() -> None:
    match = build_match({"A": _line(1.0, 3.0, steps=10)})
    assert distance_covered(match, "A", 0.0, 0.4).distance_m == 0.0  # only the first hold


def test_distance_is_nan_without_a_measurable_step() -> None:
    """No step between two visible samples: the distance is unknown, not 0 m (REVISION.md #1)."""
    invisible = distance_covered(build_match({"A": [None] * 5}), "A")
    assert math.isnan(invisible.distance_m) and invisible.observed_s == 0.0
    flicker = [(5.0, 2.0 + 0.1 * k) if k % 2 == 0 else None for k in range(10)]
    result = distance_covered(build_match({"A": flicker}), "A")
    assert math.isnan(result.distance_m) and result.observed_s == 0.0
    # standing still is a measurement: 0 m over observed steps
    still = distance_covered(build_match({"A": [(5.0, 2.0)] * 5}), "A")
    assert (still.distance_m, still.observed_s) == (0.0, pytest.approx(0.4))


# --- zones -------------------------------------------------------------------


def test_zone_time_counts_visible_samples_per_zone() -> None:
    # y = 9 is 1 m from the net, y = 5 is 5 m (middle), y = 1 is 9 m (back).
    track = [(5.0, 9.0)] * 4 + [(5.0, 5.0)] * 3 + [(5.0, 1.0)] * 2 + [None]
    result = zone_time(build_match({"A": track}), "A")
    assert result.seconds == {
        Zone.NET: pytest.approx(0.4),
        Zone.MIDDLE: pytest.approx(0.3),
        Zone.BACK: pytest.approx(0.2),
    }
    assert result.visible_s == pytest.approx(0.9)
    # Fractions are over visible time: the gap is not counted as "back".
    assert result.fractions[Zone.NET] == pytest.approx(4 / 9)


def test_zone_time_on_the_far_half_uses_distance_to_the_net() -> None:
    result = zone_time(build_match({"C": [(5.0, 11.0)] * 3}), "C")
    assert result.fractions[Zone.NET] == 1.0


def test_zone_fractions_are_nan_when_never_visible() -> None:
    result = zone_time(build_match({"A": [None] * 3}), "A")
    assert math.isnan(result.fractions[Zone.NET])
    assert result.visible_s == 0.0


# --- speed -------------------------------------------------------------------


def test_max_speed_is_exact_when_a_move_lasts_long_enough() -> None:
    # 14 steps at 5 m/s: smoothing ramps 4 steps at each end, leaving 10 steps
    # (exactly the 1 s window) at full speed.
    match = build_match({"A": _line(1.0, 8.0, steps=14)})
    result = speed_stats(match, "A")
    assert result.max_mps == pytest.approx(5.0)
    assert result.mean_mps == pytest.approx(7.0 / 2.3)  # 7 m over 23 steps of 0.1 s


def test_a_short_burst_does_not_reach_its_raw_speed() -> None:
    match = build_match({"A": _line(1.0, 3.0, steps=4)})  # 2 m in 0.4 s = 5 m/s raw
    assert speed_stats(match, "A").max_mps < 5.0


def test_speed_is_nan_without_a_long_enough_run() -> None:
    result = speed_stats(build_match({"A": [(1.0, 2.0)] * 5 + [None] * 5}), "A")
    assert result.mean_mps == 0.0
    assert math.isnan(result.max_mps)
    assert math.isnan(speed_stats(build_match({"A": [None] * 5}), "A").mean_mps)


# --- partner spacing -----------------------------------------------------------


def test_partner_spacing_uses_samples_where_both_are_visible() -> None:
    match = build_match(
        {
            "A": [(1.0, 5.0), (1.0, 5.0), None, (1.0, 5.0)],
            "B": [(4.0, 9.0), (1.0, 9.0), (1.0, 9.0), None],
        }
    )
    result = partner_spacing(match, "1")
    assert result.mean_m == pytest.approx((5.0 + 4.0) / 2)  # 3-4-5 triangle, then 4 m
    assert result.both_visible_fraction == 0.5


def test_partner_spacing_rejects_unknown_team() -> None:
    with pytest.raises(MetricInputError):
        partner_spacing(build_match({"A": [(1.0, 1.0)]}), "3")


def test_partner_spacing_is_nan_when_never_together() -> None:
    match = build_match({"A": [(1.0, 5.0), None], "B": [None, (1.0, 9.0)]})
    assert math.isnan(partner_spacing(match, "1").mean_m)


# --- ranking -----------------------------------------------------------------


def test_rank_players_orders_highest_first_and_puts_nan_last() -> None:
    match = build_match(
        {
            "A": _line(1.0, 2.0, steps=10),
            "B": _line(1.0, 4.0, steps=10),
            "C": [None] * 20,
            "D": _line(1.0, 3.0, steps=10),
        }
    )
    ranking = rank_players(match, "distance")
    assert [p for p, _ in ranking] == ["B", "D", "A", "C"]
    assert ranking[0][1] == pytest.approx(3.0)
    assert [p for p, _ in rank_players(match, "max_speed")][-1] == "C"


def test_rank_players_ties_keep_alphabetical_order() -> None:
    match = build_match({"A": [(5.0, 9.0)] * 3})  # everyone else stands still too
    assert [p for p, _ in rank_players(match, "mean_speed")] == ["A", "B", "C", "D"]


def test_rank_by_zone_seconds_uses_seconds_not_fractions() -> None:
    """REVISION.md #5: with unequal coverage, more seconds can be a lower fraction."""
    net, back = (5.0, 9.0), (5.0, 2.0)
    match = build_match(
        {
            "A": [net] * 30 + [back] * 30 + [None] * 40,  # 3 s at the net, fraction 0.5
            "B": [net] * 40 + [back] * 60,  # 4 s at the net, fraction 0.4
            "C": [(5.0, 19.0)] * 100,  # C and D stay at the back
            "D": [(5.0, 19.0)] * 100,
        }
    )
    assert rank_players(match, "net_fraction")[0][0] == "A"
    ranking = rank_players(match, "net_seconds")
    assert ranking[0] == ("B", pytest.approx(4.0))
    assert ranking[1] == ("A", pytest.approx(3.0))


def test_player_metric_covers_every_rank_metric_and_rejects_others() -> None:
    match = build_match({"A": [(5.0, 9.0)] * 3})
    for metric in RANK_METRICS:
        player_metric(match, "A", metric)
    assert player_metric(match, "A", "net_fraction") == 1.0
    with pytest.raises(MetricInputError, match="unknown metric"):
        player_metric(match, "A", "ball_speed")
