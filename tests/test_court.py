import numpy as np
import pytest

from padel_analyst.court import Zone, distance_to_net, within_margin, zone_of, zones_of


def test_distance_to_net_is_symmetric_around_the_net() -> None:
    assert distance_to_net([8.0, 12.0, 10.0]).tolist() == [2.0, 2.0, 0.0]


@pytest.mark.parametrize(
    ("y", "zone"),
    [
        (9.0, Zone.NET),  # 1 m from the net, team 1 half
        (11.0, Zone.NET),  # same distance, team 2 half
        (7.0, Zone.MIDDLE),  # exactly 3.0 m: boundary goes to the farther zone
        (13.0, Zone.MIDDLE),
        (3.06, Zone.MIDDLE),  # 6.94 m from the net, just inside the service line
        (3.05, Zone.BACK),  # exactly on the service line (6.95 m)
        (16.95, Zone.BACK),
        (0.0, Zone.BACK),  # against the back wall
        (-1.0, Zone.BACK),  # outside the court, behind the wall opening
    ],
)
def test_zone_boundaries(y: float, zone: Zone) -> None:
    assert zone_of(y) == zone


def test_zones_of_is_vectorised() -> None:
    assert zones_of([9.0, 5.0, 1.0]).tolist() == ["net", "middle", "back"]


def test_zones_of_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        zones_of([np.nan])


def test_within_margin_accepts_side_exits_and_rejects_far_points() -> None:
    inside = within_margin([5.0, -2.9, 12.9, 5.0], [10.0, 5.0, 5.0, 22.9])
    outside = within_margin([-3.1, 5.0], [5.0, 23.5])
    assert inside.all()
    assert not outside.any()
