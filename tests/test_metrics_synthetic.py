"""Metrics on the synthetic matches against the truth derived from their schedules.

The metric functions only see the event table; the truth only sees the block
schedules. Agreement checks smoothing, run splitting, windowing and the CSV
round trip end to end.
"""

from functools import cache

import pytest

from padel_analyst.court import ZONES, Zone
from padel_analyst.metrics import distance_covered, zone_time
from padel_analyst.schema import PLAYERS
from padel_analyst.synthetic import SyntheticMatch, synthetic_01, synthetic_02, synthetic_03


@cache
def _synth(match_id: str) -> SyntheticMatch:
    return {
        "synthetic-01": synthetic_01,
        "synthetic-02": synthetic_02,
        "synthetic-03": synthetic_03,
    }[match_id]()


def _windows(synth: SyntheticMatch) -> list[tuple[float | None, float | None, int, int]]:
    """Whole match plus every segment, as (start_s, end_s, i0, i1)."""
    hz = synth.match.meta.sample_rate_hz
    out = [(None, None, 0, synth.match.meta.n_samples)]
    for seg in synth.match.meta.segments:
        out.append((seg.start_s, seg.end_s, round(seg.start_s * hz), round(seg.end_s * hz)))
    return out


@pytest.mark.parametrize("match_id", ["synthetic-01", "synthetic-03"])
@pytest.mark.parametrize("player", PLAYERS)
def test_distance_is_exact_on_clean_matches(match_id: str, player: str) -> None:
    synth = _synth(match_id)
    for start, end, i0, i1 in _windows(synth):
        result = distance_covered(synth.match, player, start, end)
        assert result.distance_m == pytest.approx(synth.truth.distance_m(player, i0, i1), abs=1e-6)
        assert result.observed_s == pytest.approx(
            synth.truth.valid_steps(player, i0, i1) * synth.truth.dt_s
        )


def test_design_anchors_of_synthetic_01() -> None:
    match = _synth("synthetic-01").match
    assert distance_covered(match, "A").distance_m == pytest.approx(2800.0)
    assert distance_covered(match, "C", 600, 1200).distance_m == pytest.approx(1400.0)


def test_id_switch_in_synthetic_03_is_dropped_not_counted() -> None:
    result = distance_covered(_synth("synthetic-03").match, "B", 0, 600)
    assert result.dropped_jumps == 2
    assert result.distance_m == pytest.approx(990.0)  # 99 defender units x 10 m


@pytest.mark.parametrize("player", PLAYERS)
def test_noise_inflates_distance_by_a_bounded_amount(player: str) -> None:
    """Characterisation, not exactness: 5 cm of position noise survives 0.5 s smoothing.

    Measured on 2026-12-03: +2.7 % to +4.2 % over the noise-free distance
    (docs/DECISIONS.md D-22). The bound guards against a regression in
    smoothing; it is not tuned to make anything pass downstream, because the
    eval computes its expected values with these same functions.
    """
    synth = _synth("synthetic-02")
    for start, end, i0, i1 in _windows(synth):
        measured = distance_covered(synth.match, player, start, end).distance_m
        true = synth.truth.distance_m(player, i0, i1)
        assert true < measured < true * 1.05


@pytest.mark.parametrize("match_id", ["synthetic-01", "synthetic-02", "synthetic-03"])
@pytest.mark.parametrize("player", PLAYERS)
def test_zone_time_matches_the_schedule(match_id: str, player: str) -> None:
    """Exact on all three matches: noise (5 cm) never reaches a zone boundary.

    Sample depths sit at least 0.2 m (4 noise standard deviations) from every
    boundary, so not even synthetic-02 flips a sample.
    """
    synth = _synth(match_id)
    for start, end, i0, i1 in _windows(synth):
        result = zone_time(synth.match, player, start, end)
        expected = synth.truth.zone_samples(player, i0, i1)
        for zone in ZONES:
            assert result.seconds[zone] == pytest.approx(expected[zone.value] * synth.truth.dt_s)


def test_player_a_is_at_the_net_exactly_forty_percent_of_synthetic_01() -> None:
    result = zone_time(_synth("synthetic-01").match, "A")
    assert result.fractions[Zone.NET] == 0.4
