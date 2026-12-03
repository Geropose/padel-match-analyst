import json
from pathlib import Path

import numpy as np
import pytest
from conftest import build_events, build_match, build_meta
from pydantic import ValidationError

from padel_analyst.schema import EventTableError, MatchMeta, load_match, save_match, validate_events


def test_valid_match_is_sorted_by_player_then_time() -> None:
    match = build_match({"A": [(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)]})
    assert match.events["player"].tolist()[:3] == ["A", "A", "A"]
    assert match.track("A").y.tolist() == [1.0, 2.0, 3.0]
    assert match.meta.n_samples == 3
    assert match.meta.dt_s == pytest.approx(0.1)


def test_track_marks_invisible_samples_as_nan() -> None:
    track = build_match({"A": [(1.0, 1.0), None]}).track("A")
    assert track.visible.tolist() == [True, False]
    assert np.isnan(track.x[1])


def test_track_rejects_unknown_player() -> None:
    with pytest.raises(KeyError):
        build_match({"A": [(1.0, 1.0)]}).track("E")  # type: ignore[arg-type]


def test_every_violation_is_reported_at_once() -> None:
    events = build_events({"A": [(1.0, 1.0), (1.0, 2.0)]})
    events.loc[0, "x_m"] = np.nan  # visible row without coordinates
    events.loc[1, "x_m"] = 40.0  # far outside the court
    events.loc[2, "player"] = "Z"  # unknown label
    with pytest.raises(EventTableError) as excinfo:
        validate_events(events, build_meta(2))
    text = str(excinfo.value)
    assert "visible rows without x_m/y_m" in text
    assert "outside the court" in text
    assert "unknown players ['Z']" in text
    assert len(excinfo.value.violations) >= 3


def test_missing_row_is_rejected_because_gaps_must_be_explicit() -> None:
    events = build_events({"A": [(1.0, 1.0), (1.0, 2.0)]}).drop(index=1)
    with pytest.raises(EventTableError, match="expected 8 rows"):
        validate_events(events, build_meta(2))


def test_off_grid_time_is_rejected() -> None:
    events = build_events({"A": [(1.0, 1.0), (1.0, 2.0)]})
    events.loc[1, "t_s"] = 0.15
    with pytest.raises(EventTableError, match="not the grid"):
        validate_events(events, build_meta(2))


def test_invisible_row_with_coordinates_is_rejected() -> None:
    events = build_events({"A": [(1.0, 1.0), None]})
    events.loc[1, ["x_m", "y_m"]] = [1.0, 1.0]
    with pytest.raises(EventTableError, match="invisible rows with coordinates"):
        validate_events(events, build_meta(2))


def test_wrong_columns_fail_fast() -> None:
    events = build_events({"A": [(1.0, 1.0)]}).rename(columns={"x_m": "x"})
    with pytest.raises(EventTableError, match="columns must be"):
        validate_events(events, build_meta(1))


def test_non_boolean_visible_is_rejected() -> None:
    events = build_events({"A": [(1.0, 1.0)]})
    events["visible"] = events["visible"].astype(int)
    with pytest.raises(EventTableError, match="visible must be boolean"):
        validate_events(events, build_meta(1))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"teams": {"1": ("A", "A"), "2": ("C", "D")}}, "covering A-D"),
        ({"duration_s": 0.25}, "whole number of samples"),
        (
            {
                "segments": [
                    {"name": "s1", "start_s": 0, "end_s": 1},
                    {"name": "s2", "start_s": 0.5, "end_s": 1},
                ]
            },
            "overlaps",
        ),
        ({"segments": [{"name": "s1", "start_s": 0, "end_s": 99}]}, "ends after the match"),
        ({"segments": [{"name": "s1", "start_s": 1, "end_s": 1}]}, "greater than start_s"),
        (
            {
                "segments": [
                    {"name": "s", "start_s": 0, "end_s": 0.5},
                    {"name": "s", "start_s": 0.5, "end_s": 1},
                ]
            },
            "unique",
        ),
        ({"match_id": "Has Spaces"}, "pattern"),
    ],
)
def test_invalid_metadata(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        build_meta(20, **override)


def test_segment_lookup_and_team_of() -> None:
    meta = build_meta(20, segments=[{"name": "set_1", "start_s": 0, "end_s": 2}])
    assert meta.segment("set_1").end_s == 2
    assert meta.team_of("C") == "2"
    with pytest.raises(KeyError):
        meta.segment("set_9")
    with pytest.raises(KeyError):
        meta.team_of("Z")  # type: ignore[arg-type]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    match = build_match({"A": [(1.0, 1.0), None, (1.23456, 2.0)]}, generator={"seed": 1})
    save_match(match, tmp_path)
    loaded = load_match(tmp_path)
    assert loaded.meta == match.meta
    assert loaded.track("A").visible.tolist() == [True, False, True]
    assert loaded.track("A").x[2] == pytest.approx(1.2346)  # written with 4 decimals
    assert json.loads((tmp_path / "match.json").read_text(encoding="utf-8"))["generator"] == {
        "seed": 1
    }


def test_saved_files_use_lf_line_endings(tmp_path: Path) -> None:
    save_match(build_match({"A": [(1.0, 1.0)]}), tmp_path)
    assert b"\r\n" not in (tmp_path / "events.csv").read_bytes()
    assert b"\r\n" not in (tmp_path / "match.json").read_bytes()


def test_meta_is_immutable() -> None:
    meta: MatchMeta = build_meta(10)
    with pytest.raises(ValidationError):
        meta.duration_s = 5.0  # type: ignore[misc]
