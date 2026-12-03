"""Shared helpers for building tiny, hand-checkable matches."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from padel_analyst.schema import PLAYERS, Match, MatchMeta, make_match

Point = tuple[float, float] | None


def build_events(tracks: dict[str, Sequence[Point]], hz: float = 10.0) -> pd.DataFrame:
    """Event table from per-player position lists; ``None`` marks an invisible sample.

    Players missing from ``tracks`` stand still at a default spot for the whole match.
    """
    n = len(next(iter(tracks.values())))
    defaults = {"A": (2.5, 8.0), "B": (7.5, 8.0), "C": (2.5, 12.0), "D": (7.5, 12.0)}
    rows = []
    for player in PLAYERS:
        points = tracks.get(player, [defaults[player]] * n)
        assert len(points) == n, "every track needs the same number of samples"
        for k, point in enumerate(points):
            x, y = point if point is not None else (np.nan, np.nan)
            rows.append(
                {"t_s": k / hz, "player": player, "x_m": x, "y_m": y, "visible": point is not None}
            )
    return pd.DataFrame(rows)


def build_meta(n_samples: int, hz: float = 10.0, **overrides: object) -> MatchMeta:
    """Valid metadata for a match of ``n_samples`` samples per player."""
    fields: dict[str, object] = {
        "match_id": "test-match",
        "source": "synthetic",
        "sample_rate_hz": hz,
        "duration_s": n_samples / hz,
        "teams": {"1": ("A", "B"), "2": ("C", "D")},
    }
    fields.update(overrides)
    return MatchMeta.model_validate(fields)


def build_match(tracks: dict[str, Sequence[Point]], hz: float = 10.0, **meta: object) -> Match:
    """Validated :class:`Match` from per-player position lists."""
    events = build_events(tracks, hz)
    n = len(next(iter(tracks.values())))
    return make_match(events, build_meta(n, hz, **meta))
