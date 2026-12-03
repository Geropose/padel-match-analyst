"""From tracked pixel detections to a validated event table.

Steps (docs/ARCHITECTURE.md §10): foot point in pixels -> court metres through
the homography -> players A-D (``assign``) -> one sample per player on the
``sample_rate_hz`` grid -> :class:`~padel_analyst.schema.Match`.

Pure numpy/pandas: the detections can come from a real video (``detect.py``)
or be simulated in tests.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from padel_analyst.ingest.assign import AssignmentReport, assign_players
from padel_analyst.ingest.homography import apply_homography, fit_homography, reprojection_error_m
from padel_analyst.schema import PLAYERS, Match, MatchMeta, Segment, make_match

PIXEL_COLUMNS = ("frame", "t_s", "track_id", "u_px", "v_px", "conf")


class CourtPoint(BaseModel):
    """One floor point seen in the image: ``image`` in pixels, ``court`` in metres."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image: tuple[float, float]
    court: tuple[float, float]


class IngestConfig(BaseModel):
    """Per-video settings, written by hand in ``config/<match_id>.yaml``.

    ``start_s``/``end_s`` select the fragment of the video to process, in
    seconds of the video. ``segments`` are in seconds *of the fragment*.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    video: str | None = None
    start_s: float = Field(default=0.0, ge=0)
    end_s: float | None = None
    sample_rate_hz: float = Field(default=10.0, gt=0)
    court_points: tuple[CourtPoint, ...] = Field(min_length=4)
    segments: tuple[Segment, ...] = ()
    attribution: str | None = None
    model: str = "yolo26n.pt"
    tracker: str = "bytetrack.yaml"
    min_confidence: float = Field(default=0.25, gt=0, lt=1)


def load_config(path: str | Path) -> IngestConfig:
    """Read and validate an :class:`IngestConfig` from YAML."""
    return IngestConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class IngestReport:
    """How the ingestion went, to be checked before trusting the event table."""

    reprojection_error_m: float
    assignment: AssignmentReport
    coverage: dict[str, float]


def resample_to_grid(assigned: pd.DataFrame, sample_rate_hz: float, n_samples: int) -> pd.DataFrame:
    """One row per player per grid time ``k / sample_rate_hz``, ``k < n_samples``.

    Each grid time takes the nearest frame of that player within half a sample
    interval; if there is none the sample is invisible. No interpolation (D-10).
    """
    grid = np.arange(n_samples) / sample_rate_hz
    half = 0.5 / sample_rate_hz + 1e-9
    frames = []
    for player in PLAYERS:
        rows = assigned[assigned["player"] == player].sort_values("t_s")
        t = rows["t_s"].to_numpy(dtype=float)
        x = np.full(n_samples, np.nan)
        y = np.full(n_samples, np.nan)
        if len(t):
            right = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
            left = np.clip(right - 1, 0, len(t) - 1)
            nearest = np.where(np.abs(t[left] - grid) <= np.abs(t[right] - grid), left, right)
            ok = np.abs(t[nearest] - grid) <= half
            x[ok] = rows["x_m"].to_numpy(dtype=float)[nearest[ok]]
            y[ok] = rows["y_m"].to_numpy(dtype=float)[nearest[ok]]
        frames.append(
            pd.DataFrame(
                {"t_s": grid, "player": player, "x_m": x, "y_m": y, "visible": ~np.isnan(x)}
            )
        )
    return pd.concat(frames, ignore_index=True)


def detections_to_match(
    detections: pd.DataFrame, config: IngestConfig, duration_s: float
) -> tuple[Match, IngestReport]:
    """Build a validated match from tracked pixel detections.

    ``detections`` has columns ``frame, t_s, track_id, u_px, v_px, conf`` with
    ``t_s`` in seconds from the start of the fragment and ``(u_px, v_px)`` the
    foot point (bottom centre of the box). ``duration_s`` is the fragment length;
    it is truncated to a whole number of samples.
    """
    missing = set(PIXEL_COLUMNS) - set(detections.columns)
    if missing:
        raise ValueError(f"detections lack columns {sorted(missing)}")
    image_pts = [p.image for p in config.court_points]
    court_pts = [p.court for p in config.court_points]
    homography = fit_homography(image_pts, court_pts)
    xy = apply_homography(homography, detections[["u_px", "v_px"]].to_numpy(dtype=float))
    in_metres = detections.assign(x_m=xy[:, 0], y_m=xy[:, 1]).dropna(subset=["x_m", "y_m"])
    assigned, assignment = assign_players(in_metres)

    n_samples = int(np.floor(duration_s * config.sample_rate_hz + 1e-9))
    events = resample_to_grid(assigned, config.sample_rate_hz, n_samples)
    meta = MatchMeta(
        match_id=config.match_id,
        source="video",
        sample_rate_hz=config.sample_rate_hz,
        duration_s=n_samples / config.sample_rate_hz,
        teams={"1": ("A", "B"), "2": ("C", "D")},
        segments=config.segments,
        attribution=config.attribution,
    )
    match = make_match(events, meta)
    coverage = {p: float(match.track(p).visible.mean()) for p in PLAYERS}
    report = IngestReport(
        reprojection_error_m=reprojection_error_m(homography, image_pts, court_pts),
        assignment=assignment,
        coverage=coverage,
    )
    return match, report
