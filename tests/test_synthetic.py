import numpy as np
import pytest

from padel_analyst.court import zones_of
from padel_analyst.synthetic import (
    BACK_DEPTH_M,
    NET_DEPTH_M,
    Gap,
    Hold,
    Jump,
    Move,
    PlayerPlan,
    back_volleyer_unit,
    defender_unit,
    expand,
    id_switch_unit,
    middle_unit,
    synthetic_01,
    synthetic_02,
    synthetic_03,
    volleyer_unit,
)


@pytest.mark.parametrize(
    ("unit", "home", "expected_zones", "distance_m"),
    [
        (volleyer_unit(), NET_DEPTH_M, {"net": 24, "middle": 16, "back": 20}, 14.0),
        (back_volleyer_unit(), BACK_DEPTH_M, {"net": 21, "middle": 16, "back": 23}, 14.0),
        (defender_unit(2.0), BACK_DEPTH_M, {"net": 0, "middle": 14, "back": 46}, 10.0),
        (middle_unit(1.5), 5.25, {"net": 17, "middle": 43, "back": 0}, 11.0),
    ],
)
def test_units_match_their_hand_derived_counts(
    unit: list, home: float, expected_zones: dict[str, int], distance_m: float
) -> None:
    truth = expand(PlayerPlan(5.0, home, 1, tuple(unit)))
    assert len(truth.x) == 60
    labels = zones_of(truth.y)
    assert {z: int((labels == z).sum()) for z in expected_zones} == expected_zones
    assert np.nansum(truth.step_m) == pytest.approx(distance_m)
    # Every unit returns home, so units can be chained.
    assert truth.y[-1] == pytest.approx(10.0 - home)


def test_volleyer_unit_is_exactly_forty_percent_at_the_net() -> None:
    truth = expand(PlayerPlan(5.0, NET_DEPTH_M, 1, tuple(volleyer_unit())))
    assert (zones_of(truth.y) == "net").mean() == 0.4


def test_side_two_mirrors_y_across_the_net() -> None:
    near = expand(PlayerPlan(5.0, NET_DEPTH_M, 1, (Hold(3),)))
    far = expand(PlayerPlan(5.0, NET_DEPTH_M, 2, (Hold(3),)))
    assert near.y[0] == pytest.approx(8.75)
    assert far.y[0] == pytest.approx(11.25)


def test_gap_and_jump_steps_are_not_measurable() -> None:
    truth = expand(PlayerPlan(5.0, BACK_DEPTH_M, 1, (Hold(3), Gap(2), Hold(3), Jump(4.0), Hold(3))))
    assert truth.visible.tolist() == [True] * 3 + [False] * 2 + [True] * 7
    # step 0 has no predecessor; steps 3-5 touch the gap; step 8 is the jump.
    nan_steps = np.flatnonzero(np.isnan(truth.step_m)).tolist()
    assert nan_steps == [0, 3, 4, 5, 8]
    assert truth.x[8] == pytest.approx(9.0)


@pytest.mark.parametrize(
    "blocks",
    [
        (Hold(5), Move("x", 1.0, 4), Hold(4), Move("x", -1.0, 4), Hold(5)),  # moves too close
        (Hold(2), Move("x", 1.0, 4), Hold(5)),  # move too close to the start
        (Hold(5), Move("x", 1.0, 4), Hold(2), Gap(3), Hold(5)),  # move too close to a gap
    ],
)
def test_schedules_that_would_bias_smoothing_are_rejected(blocks: tuple) -> None:
    with pytest.raises(ValueError, match="hold samples"):
        expand(PlayerPlan(5.0, BACK_DEPTH_M, 1, blocks))


def test_id_switch_unit_jumps_and_comes_back() -> None:
    truth = expand(PlayerPlan(7.5, BACK_DEPTH_M, 1, tuple(id_switch_unit())))
    assert truth.x.min() == pytest.approx(2.5)
    assert truth.x[-1] == pytest.approx(7.5)
    assert int(np.isnan(truth.step_m[1:]).sum()) == 2


def test_synthetic_01_design_values() -> None:
    synth = synthetic_01()
    meta, truth = synth.match.meta, synth.truth
    n = meta.n_samples
    assert meta.duration_s == 1200.0
    assert [s.name for s in meta.segments] == ["set_1", "set_2"]
    assert truth.zone_samples("A", 0, n)["net"] / n == 0.4
    assert truth.distance_m("A", 0, n) == pytest.approx(2800.0)
    assert truth.zone_samples("B", 0, n)["net"] == 0
    # C defends in set 1 and attacks in set 2.
    assert truth.zone_samples("C", 0, 6000)["net"] == 0
    assert truth.zone_samples("C", 6000, n)["net"] == 21 * 100


def test_synthetic_02_has_noise_and_three_sets() -> None:
    synth = synthetic_02()
    assert len(synth.match.meta.segments) == 3
    measured = synth.match.track("C")
    true_x = synth.truth.players["C"].x
    residual = measured.x - true_x
    assert 0.04 < residual.std() < 0.06


def test_synthetic_03_tracking_problems() -> None:
    synth = synthetic_03()
    truth = synth.truth
    assert truth.coverage("D", 6000, 12000) == pytest.approx(0.4)
    assert truth.coverage("D", 0, 6000) == 1.0
    assert int(np.isnan(truth.players["B"].step_m[1:]).sum()) == 2


def test_generation_is_deterministic() -> None:
    first, second = synthetic_02(), synthetic_02()
    assert first.match.events.equals(second.match.events)


def test_events_round_to_the_committed_precision() -> None:
    x = synthetic_02().match.track("A").x
    assert np.allclose(x, np.round(x, 4), atol=0, rtol=0, equal_nan=True)
