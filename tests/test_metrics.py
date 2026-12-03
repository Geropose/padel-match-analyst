import math

import pytest
from conftest import build_match

from padel_analyst.court import Zone
from padel_analyst.metrics import (
    InvalidWindowError,
    UnknownPlayerError,
    coverage,
    distance_covered,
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


def test_invisible_player_has_zero_distance() -> None:
    result = distance_covered(build_match({"A": [None] * 5}), "A")
    assert (result.distance_m, result.observed_s) == (0.0, 0.0)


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
