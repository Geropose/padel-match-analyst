"""Ingestion end to end with simulated detections (no model, no video).

Synthetic trajectories are projected into a fake camera image through a known
homography, with the kind of damage a real tracker does: a player lost for a
while and coming back under a new id, an id change mid-rally, a spectator
outside the court. The pipeline must recover the original event table.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from padel_analyst.ingest.homography import apply_homography
from padel_analyst.ingest.pipeline import (
    IngestConfig,
    detections_to_match,
    load_config,
    resample_to_grid,
)
from padel_analyst.schema import PLAYERS
from padel_analyst.synthetic import synthetic_01

COURT_TO_IMAGE = np.array([[95.0, -12.0, 480.0], [0.0, -28.0, 1020.0], [0.0, -0.045, 1.0]])
SERVICE_CORNERS = [(0.0, 3.05), (10.0, 3.05), (0.0, 16.95), (10.0, 16.95)]
FPS = 30.0
SECONDS = 60.0


def _config(**overrides: object) -> IngestConfig:
    image = apply_homography(COURT_TO_IMAGE, np.array(SERVICE_CORNERS))
    fields: dict[str, object] = {
        "match_id": "video-test",
        "court_points": [
            {"image": tuple(px), "court": court}
            for px, court in zip(image, SERVICE_CORNERS, strict=True)
        ],
        "segments": [{"name": "set_1", "start_s": 0, "end_s": SECONDS}],
        "attribution": "test",
    }
    fields.update(overrides)
    return IngestConfig.model_validate(fields)


@pytest.fixture(scope="module")
def truth() -> pd.DataFrame:
    """First minute of synthetic-01 at 10 Hz."""
    events = synthetic_01().match.events
    return events[events["t_s"] < SECONDS].reset_index(drop=True)


def _simulate(truth: pd.DataFrame) -> pd.DataFrame:
    """30 fps detections in pixels with tracker damage."""
    rows = []
    frame_times = np.arange(int(SECONDS * FPS)) / FPS
    track_ids = {"A": 1, "B": 2, "C": 3, "D": 4}
    for player in PLAYERS:
        p = truth[truth["player"] == player]
        x = np.interp(frame_times, p["t_s"], p["x_m"])
        y = np.interp(frame_times, p["t_s"], p["y_m"])
        uv = apply_homography(COURT_TO_IMAGE, np.c_[x, y])
        for frame, (t, (u, v)) in enumerate(zip(frame_times, uv, strict=True)):
            track = track_ids[player]
            if player == "D" and 10.0 <= t < 12.0:
                continue  # occluded for 2 s ...
            if player == "D" and t >= 12.0:
                track = 40  # ... and back with a new id
            if player == "A" and t >= 30.0:
                track = 11  # id change without any gap
            rows.append(
                {"frame": frame, "t_s": t, "track_id": track, "u_px": u, "v_px": v, "conf": 0.9}
            )
    spectator = apply_homography(COURT_TO_IMAGE, np.array([[-6.0, 5.0]]))[0]
    for frame, t in enumerate(frame_times):
        rows.append(
            {
                "frame": frame,
                "t_s": t,
                "track_id": 99,
                "u_px": spectator[0],
                "v_px": spectator[1],
                "conf": 0.8,
            }
        )
    return pd.DataFrame(rows)


def test_pipeline_recovers_the_original_positions(truth: pd.DataFrame) -> None:
    match, report = detections_to_match(_simulate(truth), _config(), duration_s=SECONDS)
    assert match.meta.source == "video"
    assert match.meta.n_samples == 600
    assert report.reprojection_error_m < 1e-9
    assert report.assignment.initial_frame == 0
    assert report.assignment.outside_court == int(SECONDS * FPS)  # the spectator
    assert {(track, player) for _, track, player in report.assignment.reassignments} == {
        (40, "D"),
        (11, "A"),
    }
    for player in PLAYERS:
        got = match.track(player)
        want = truth[truth["player"] == player]
        want_x = want["x_m"].to_numpy().copy()
        want_y = want["y_m"].to_numpy().copy()
        if player == "D":
            # The 10.0 s sample takes the last frame before the occlusion (299, at
            # 9.967 s): its position is that frame's, not the 10.0 s one.
            t_frame = 299 / FPS
            want_x[100] = np.interp(t_frame, want["t_s"], want["x_m"])
            want_y[100] = np.interp(t_frame, want["t_s"], want["y_m"])
        visible = got.visible
        assert np.allclose(got.x[visible], want_x[visible], atol=1e-6)
        assert np.allclose(got.y[visible], want_y[visible], atol=1e-6)


def test_gaps_stay_gaps(truth: pd.DataFrame) -> None:
    match, report = detections_to_match(_simulate(truth), _config(), duration_s=SECONDS)
    d = match.track("D")
    # Occluded for frames in [10.0, 12.0) s. The 10.0 s sample still takes the
    # 9.967 s frame (33 ms away, within half a sample); 10.1-11.9 s stay empty.
    assert not d.visible[101:120].any()
    assert d.visible[:101].all() and d.visible[120:].all()
    assert report.coverage["D"] == pytest.approx(581 / 600)
    assert report.coverage["A"] == 1.0


def test_duration_is_truncated_to_whole_samples(truth: pd.DataFrame) -> None:
    match, _ = detections_to_match(_simulate(truth), _config(segments=[]), duration_s=59.97)
    assert match.meta.n_samples == 599


def test_resample_takes_the_nearest_frame_within_half_a_sample() -> None:
    assigned = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "t_s": [0.0, 0.13, 0.31],  # 0.31 is 0.11 s from 0.2: too far for the 0.2 slot
            "player": ["A", "A", "A"],
            "x_m": [1.0, 2.0, 3.0],
            "y_m": [1.0, 1.0, 1.0],
        }
    )
    events = resample_to_grid(assigned, 10.0, 4)
    a = events[events["player"] == "A"]
    assert a["x_m"].tolist()[:2] == [1.0, 2.0]
    assert np.isnan(a["x_m"].tolist()[2])
    assert a["x_m"].tolist()[3] == 3.0
    assert not events[events["player"] == "B"]["visible"].any()


def test_missing_columns_are_rejected() -> None:
    with pytest.raises(ValueError, match="lack columns"):
        detections_to_match(pd.DataFrame({"frame": [0]}), _config(), 1.0)


def test_config_needs_four_points_and_loads_from_yaml(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _config(court_points=[{"image": (0, 0), "court": (0, 0)}] * 3)
    path = tmp_path / "c.yaml"
    path.write_text(
        "match_id: video-x\ncourt_points:\n"
        + "".join(f"  - {{image: [{i}, {i * i}], court: [{i}, 1]}}\n" for i in range(4)),
        encoding="utf-8",
    )
    assert load_config(path).match_id == "video-x"


def test_example_config_is_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "config" / "example-video.yaml").sample_rate_hz == 10.0


def test_detect_module_imports_without_ultralytics() -> None:
    import padel_analyst.ingest.detect as detect

    assert detect.PERSON_CLASS == 0
