import pandas as pd
import pytest

from padel_analyst.ingest.assign import assign_players

HOME = {"A": (2.5, 8.0), "B": (7.5, 8.0), "C": (2.5, 12.0), "D": (7.5, 12.0)}


def _frame(
    frame: int, positions: dict[int, tuple[float, float]], conf: float = 0.9
) -> list[dict[str, float]]:
    return [
        {"frame": frame, "t_s": frame / 10, "track_id": tid, "x_m": x, "y_m": y, "conf": conf}
        for tid, (x, y) in positions.items()
    ]


def _players_at(rows: pd.DataFrame, frame: int) -> dict[str, tuple[float, float]]:
    sub = rows[rows["frame"] == frame]
    return {r.player: (r.x_m, r.y_m) for r in sub.itertuples()}


def _four(frame: int, ids: tuple[int, int, int, int] = (1, 2, 3, 4)) -> list[dict[str, float]]:
    return _frame(frame, dict(zip(ids, HOME.values(), strict=True)))


def test_initial_assignment_by_quadrant() -> None:
    rows, report = assign_players(pd.DataFrame(_four(0, ids=(7, 3, 9, 1))))
    assert report.initial_frame == 0
    assert _players_at(rows, 0) == HOME


def test_waits_for_a_frame_with_all_four_quadrants() -> None:
    first = _frame(0, {1: HOME["A"], 2: HOME["B"]})
    rows, report = assign_players(pd.DataFrame(first + _four(1)))
    assert report.frames_before_init == 1
    assert report.initial_frame == 1
    assert set(rows["frame"]) == {1}


def test_detections_outside_the_court_are_dropped() -> None:
    dets = _four(0) + _frame(0, {99: (-6.0, 5.0)})  # a spectator behind the side glass
    rows, report = assign_players(pd.DataFrame(dets))
    assert report.outside_court == 1
    assert len(rows) == 4


def test_new_track_goes_to_the_player_who_just_disappeared() -> None:
    dets = _four(0)
    dets += _frame(1, {1: HOME["A"], 2: HOME["B"], 3: HOME["C"]})  # D occluded
    dets += _frame(2, {1: HOME["A"], 2: HOME["B"], 3: HOME["C"], 44: (7.2, 12.3)})
    rows, report = assign_players(pd.DataFrame(dets))
    assert _players_at(rows, 2)["D"] == (7.2, 12.3)
    assert report.reassignments == [(pytest.approx(0.2), 44, "D")]


def test_a_new_track_too_far_from_any_missing_player_is_ignored() -> None:
    dets = _four(0)
    dets += _frame(1, {1: HOME["A"], 2: HOME["B"], 3: HOME["C"], 55: (2.0, 19.5)})
    rows, report = assign_players(pd.DataFrame(dets))
    # D was 7.5 m away 0.1 s ago: 75 m/s is not a person. Likely a ball boy.
    assert "D" not in _players_at(rows, 1)
    assert report.ignored == 1


def test_duplicate_box_on_an_assigned_player_is_ignored() -> None:
    dets = _four(0) + _frame(1, {1: HOME["A"], 2: HOME["B"], 3: HOME["C"], 4: HOME["D"]})
    dets += _frame(1, {77: (2.6, 8.1)}, conf=0.3)  # second box on A, lower confidence
    rows, report = assign_players(pd.DataFrame(dets))
    assert len(rows[rows["frame"] == 1]) == 4
    assert report.ignored == 1


def test_old_track_is_released_when_a_player_gets_a_new_one() -> None:
    dets = _four(0)
    dets += _frame(1, {2: HOME["B"], 3: HOME["C"], 4: HOME["D"], 10: (2.6, 8.0)})  # A -> 10
    dets += _frame(2, {10: (2.7, 8.0), 2: HOME["B"], 3: HOME["C"], 4: HOME["D"]})
    rows, _ = assign_players(pd.DataFrame(dets))
    assert _players_at(rows, 2)["A"] == (2.7, 8.0)


def test_missing_columns_are_rejected() -> None:
    with pytest.raises(ValueError, match="lack columns"):
        assign_players(pd.DataFrame({"frame": [0]}))
