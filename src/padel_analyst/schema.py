"""Event table and match metadata: the contract between ingestion and metrics.

A match lives in a directory with two files (docs/ARCHITECTURE.md §4):

- ``events.csv``: one row per player per sample on a regular time grid,
  columns ``t_s, player, x_m, y_m, visible``. A sample where the tracker lost
  the player is a row with ``visible=false`` and empty coordinates, never a
  missing row, so coverage is a count and not a guess.
- ``match.json``: :class:`MatchMeta`.

Nothing here knows about video or about the agent.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from padel_analyst.court import within_margin

Player = Literal["A", "B", "C", "D"]
TeamId = Literal["1", "2"]
PLAYERS: tuple[Player, ...] = ("A", "B", "C", "D")
EVENT_COLUMNS: tuple[str, ...] = ("t_s", "player", "x_m", "y_m", "visible")
# A match id is also its directory name: lowercase letters, digits and dashes only.
MATCH_ID_PATTERN = r"^[a-z0-9][a-z0-9-]*$"
# t_s is written with 4 decimals; a grid time farther than this from k / hz is an error.
TIME_GRID_TOLERANCE_S = 1e-6
EVENTS_FILE = "events.csv"
META_FILE = "match.json"


class EventTableError(ValueError):
    """An event table or its metadata breaks the schema. Lists every violation found."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__("invalid event table:\n- " + "\n- ".join(violations))


class Segment(BaseModel):
    """A named time range of the match, ``start_s <= t < end_s`` in seconds.

    For a real video, segments (sets) are annotated by hand: the video itself
    cannot tell where a set ends.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    start_s: float = Field(ge=0)
    end_s: float

    @model_validator(mode="after")
    def _end_after_start(self) -> "Segment":
        if self.end_s <= self.start_s:
            raise ValueError(f"segment {self.name!r}: end_s must be greater than start_s")
        return self


class MatchMeta(BaseModel):
    """Metadata of one match (``match.json``). Times in seconds, rates in Hz."""

    model_config = ConfigDict(frozen=True)

    match_id: str = Field(pattern=MATCH_ID_PATTERN)
    source: Literal["synthetic", "video"]
    sample_rate_hz: float = Field(gt=0)
    duration_s: float = Field(gt=0)
    teams: dict[TeamId, tuple[Player, Player]]
    segments: tuple[Segment, ...] = ()
    generator: dict[str, str | int | float] | None = None
    attribution: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "MatchMeta":
        players = sorted(p for pair in self.teams.values() for p in pair)
        if sorted(self.teams) != ["1", "2"] or players != list(PLAYERS):
            raise ValueError("teams must be {'1': two players, '2': two players} covering A-D")
        samples = self.duration_s * self.sample_rate_hz
        if abs(samples - round(samples)) > 1e-6:
            raise ValueError("duration_s * sample_rate_hz must be a whole number of samples")
        previous_end = 0.0
        for seg in self.segments:
            if seg.start_s < previous_end - 1e-9:
                raise ValueError(f"segment {seg.name!r} overlaps the previous one or is unsorted")
            if seg.end_s > self.duration_s + 1e-9:
                raise ValueError(f"segment {seg.name!r} ends after the match")
            previous_end = seg.end_s
        if len({s.name for s in self.segments}) != len(self.segments):
            raise ValueError("segment names must be unique")
        return self

    @property
    def n_samples(self) -> int:
        """Samples per player: ``duration_s * sample_rate_hz``."""
        return round(self.duration_s * self.sample_rate_hz)

    @property
    def dt_s(self) -> float:
        """Seconds between consecutive samples."""
        return 1.0 / self.sample_rate_hz

    def segment(self, name: str) -> Segment:
        """The segment called ``name``. Raises ``KeyError`` if there is none."""
        for seg in self.segments:
            if seg.name == name:
                return seg
        raise KeyError(name)

    def team_of(self, player: Player) -> TeamId:
        """Team id (``"1"`` or ``"2"``) of ``player``."""
        for team, pair in self.teams.items():
            if player in pair:
                return team
        raise KeyError(player)


@dataclass(frozen=True)
class PlayerTrack:
    """One player's samples as arrays on the match time grid.

    ``x`` and ``y`` are in metres and NaN where ``visible`` is False.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    visible: NDArray[np.bool_]


@dataclass(frozen=True)
class Match:
    """A validated match: metadata plus an event table sorted by player, then time."""

    meta: MatchMeta
    events: pd.DataFrame
    _tracks: dict[str, PlayerTrack] = field(default_factory=dict, repr=False, compare=False)

    def track(self, player: Player) -> PlayerTrack:
        """Arrays for ``player``, cached. Raises ``KeyError`` for an unknown player."""
        if player not in PLAYERS:
            raise KeyError(player)
        if player not in self._tracks:
            rows = self.events[self.events["player"] == player]
            self._tracks[player] = PlayerTrack(
                t=rows["t_s"].to_numpy(dtype=float),
                x=rows["x_m"].to_numpy(dtype=float),
                y=rows["y_m"].to_numpy(dtype=float),
                visible=rows["visible"].to_numpy(dtype=bool),
            )
        return self._tracks[player]


def validate_events(events: pd.DataFrame, meta: MatchMeta) -> pd.DataFrame:
    """Check ``events`` against the schema and ``meta``; return it sorted by player, time.

    Collects every violation before raising one :class:`EventTableError`:
    columns, row count (4 players x ``meta.n_samples``), player labels, the
    time grid ``t = k / sample_rate_hz``, duplicates, ``visible`` being boolean,
    coordinates present exactly when visible, and visible positions within the
    court plus margin.
    """
    problems: list[str] = []
    columns = set(events.columns)
    if columns != set(EVENT_COLUMNS):
        problems.append(f"columns must be {list(EVENT_COLUMNS)}, got {list(events.columns)}")
        raise EventTableError(problems)

    n = meta.n_samples
    if len(events) != len(PLAYERS) * n:
        problems.append(f"expected {len(PLAYERS) * n} rows (4 x {n}), got {len(events)}")

    unknown = sorted(set(events["player"].astype(str)) - set(PLAYERS))
    if unknown:
        problems.append(f"unknown players {unknown}; players are A, B, C, D")

    if events.duplicated(["t_s", "player"]).any():
        problems.append("duplicate (t_s, player) rows")

    if not pd.api.types.is_bool_dtype(events["visible"]):
        problems.append("visible must be boolean")
        raise EventTableError(problems)

    sorted_events = events.sort_values(["player", "t_s"], kind="stable").reset_index(drop=True)
    expected_t = np.arange(n) / meta.sample_rate_hz
    for player in PLAYERS:
        t = sorted_events.loc[sorted_events["player"] == player, "t_s"].to_numpy(dtype=float)
        if len(t) != n:
            problems.append(f"player {player}: expected {n} samples, got {len(t)}")
        elif np.abs(t - expected_t).max() > TIME_GRID_TOLERANCE_S:
            problems.append(f"player {player}: t_s is not the grid k / {meta.sample_rate_hz}")

    visible = sorted_events["visible"].to_numpy(dtype=bool)
    has_xy = sorted_events["x_m"].notna().to_numpy() & sorted_events["y_m"].notna().to_numpy()
    no_xy = sorted_events["x_m"].isna().to_numpy() & sorted_events["y_m"].isna().to_numpy()
    if (visible & ~has_xy).any():
        problems.append(f"{int((visible & ~has_xy).sum())} visible rows without x_m/y_m")
    if (~visible & ~no_xy).any():
        problems.append(f"{int((~visible & ~no_xy).sum())} invisible rows with coordinates")

    x = sorted_events["x_m"].to_numpy(dtype=float)[visible & has_xy]
    y = sorted_events["y_m"].to_numpy(dtype=float)[visible & has_xy]
    outside = int((~within_margin(x, y)).sum())
    if outside:
        problems.append(f"{outside} visible positions outside the court plus margin")

    if problems:
        raise EventTableError(problems)
    return sorted_events


def make_match(events: pd.DataFrame, meta: MatchMeta) -> Match:
    """Validate ``events`` against ``meta`` and wrap them in a :class:`Match`."""
    return Match(meta=meta, events=validate_events(events, meta))


def load_match(directory: str | Path) -> Match:
    """Read and validate ``events.csv`` and ``match.json`` from ``directory``."""
    directory = Path(directory)
    meta = MatchMeta.model_validate_json((directory / META_FILE).read_text(encoding="utf-8"))
    events = pd.read_csv(
        directory / EVENTS_FILE,
        dtype={"t_s": float, "player": str, "x_m": float, "y_m": float, "visible": bool},
    )
    return make_match(events, meta)


def save_match(match: Match, directory: str | Path) -> None:
    """Write ``match`` to ``directory`` in a byte-stable form.

    Rows in time order, then player; floats with 4 decimals (0.1 mm); LF line
    endings on every OS, so regenerating identical data yields identical files.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = match.events.sort_values(["t_s", "player"], kind="stable")
    rows = rows.assign(visible=rows["visible"].map({True: "true", False: "false"}))
    rows.to_csv(
        directory / EVENTS_FILE,
        columns=list(EVENT_COLUMNS),
        index=False,
        float_format="%.4f",
        lineterminator="\n",
    )
    payload = match.meta.model_dump(mode="json", exclude_none=True)
    (directory / META_FILE).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
