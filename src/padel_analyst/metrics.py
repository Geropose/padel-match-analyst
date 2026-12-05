"""Deterministic match metrics over the event table.

Every function takes a :class:`~padel_analyst.schema.Match`, a player (or a
team) and an optional time window ``start_s <= t < end_s`` in seconds
(default: the whole match). Results carry their units in the field names.

Shared definitions (docs/ARCHITECTURE.md §5, docs/DECISIONS.md D-10, D-12, D-22):

- **Runs.** A run is a maximal sequence of visible samples joined by plausible
  steps. A step is implausible when it implies a speed above
  ``MAX_PLAUSIBLE_SPEED_MPS``: that is a tracker ID switch, not a player. Gaps
  and implausible steps end a run; nothing is ever interpolated across them.
- **Smoothing.** Distance and speed use positions smoothed with a centred
  moving average of ``SMOOTHING_WINDOW_S`` inside each run, so that detection
  jitter does not add phantom metres. Zone occupancy and partner spacing use
  raw positions.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from padel_analyst.court import MAX_PLAUSIBLE_SPEED_MPS, ZONES, Zone, zones_of
from padel_analyst.schema import PLAYERS, Match, Player

SMOOTHING_WINDOW_S = 0.5
SPEED_WINDOW_S = 1.0
# Window comparisons tolerate this much floating-point error, in seconds.
_TIME_EPS_S = 1e-9


class MetricInputError(ValueError):
    """Base class for invalid metric arguments."""


class UnknownPlayerError(MetricInputError):
    """The player is not one of A, B, C, D."""


class InvalidWindowError(MetricInputError):
    """The time window is empty, reversed or outside the match."""


def window_indices(
    match: Match, start_s: float | None = None, end_s: float | None = None
) -> tuple[int, int]:
    """Sample indices ``[i0, i1)`` covered by the window ``start_s <= t < end_s`` (seconds).

    ``None`` means the start or the end of the match. Raises
    :class:`InvalidWindowError` if the window is reversed, outside
    ``[0, duration_s]`` or contains no sample.
    """
    meta = match.meta
    start = 0.0 if start_s is None else float(start_s)
    end = meta.duration_s if end_s is None else float(end_s)
    if start < -_TIME_EPS_S or end > meta.duration_s + _TIME_EPS_S or end <= start:
        raise InvalidWindowError(
            f"window [{start}, {end}) s is not inside [0, {meta.duration_s}] s"
        )
    hz = meta.sample_rate_hz
    i0 = math.ceil(start * hz - _TIME_EPS_S * hz)
    i1 = min(math.ceil(end * hz - _TIME_EPS_S * hz), meta.n_samples)
    if i1 <= i0:
        raise InvalidWindowError(f"window [{start}, {end}) s contains no sample")
    return i0, i1


@dataclass(frozen=True)
class _Slice:
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    visible: NDArray[np.bool_]
    dt_s: float


def _player_slice(
    match: Match, player: Player, start_s: float | None, end_s: float | None
) -> _Slice:
    if player not in PLAYERS:
        raise UnknownPlayerError(f"unknown player {player!r}; players are A, B, C, D")
    i0, i1 = window_indices(match, start_s, end_s)
    track = match.track(player)
    return _Slice(
        x=track.x[i0:i1],
        y=track.y[i0:i1],
        visible=track.visible[i0:i1],
        dt_s=match.meta.dt_s,
    )


def coverage(
    match: Match, player: Player, start_s: float | None = None, end_s: float | None = None
) -> float:
    """Fraction (0-1) of the window's samples in which ``player`` is visible."""
    return float(_player_slice(match, player, start_s, end_s).visible.mean())


def _runs(s: _Slice) -> tuple[list[tuple[int, int]], int]:
    """Runs as ``[a, b)`` index ranges, and the number of implausible steps dropped."""
    step = np.hypot(np.diff(s.x), np.diff(s.y))
    both_visible = s.visible[:-1] & s.visible[1:]
    implausible = both_visible & (step / s.dt_s > MAX_PLAUSIBLE_SPEED_MPS)
    joined = both_visible & ~implausible
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for k, vis in enumerate(s.visible):
        if vis and start is None:
            start = k
        ends_here = vis and (k == len(s.visible) - 1 or not joined[k])
        if ends_here and start is not None:
            runs.append((start, k + 1))
            start = None
    return runs, int(implausible.sum())


def _smooth(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Centred moving average; partial windows at the edges of the run."""
    return pd.Series(values).rolling(window, center=True, min_periods=1).mean().to_numpy()


def _smoothing_samples(dt_s: float) -> int:
    """Odd number of samples closest to ``SMOOTHING_WINDOW_S``."""
    n = max(1, round(SMOOTHING_WINDOW_S / dt_s))
    return n if n % 2 == 1 else n + 1


def _smoothed_runs(s: _Slice) -> tuple[list[tuple[NDArray, NDArray]], int]:
    runs, dropped = _runs(s)
    window = _smoothing_samples(s.dt_s)
    smoothed = [(_smooth(s.x[a:b], window), _smooth(s.y[a:b], window)) for a, b in runs]
    return smoothed, dropped


@dataclass(frozen=True)
class DistanceResult:
    """Distance covered in a window.

    ``distance_m``: metres along the smoothed path, summed over runs. NaN when
    there is no measurable step (no two consecutive visible samples): an
    unmeasured distance is unknown, not 0 m.
    ``observed_s``: seconds covered by measurable steps (steps inside runs).
    ``dropped_jumps``: implausible steps discarded as tracker ID switches.
    """

    distance_m: float
    observed_s: float
    dropped_jumps: int


def distance_covered(
    match: Match, player: Player, start_s: float | None = None, end_s: float | None = None
) -> DistanceResult:
    """Metres ``player`` covered in the window. See the module docstring for runs and smoothing."""
    s = _player_slice(match, player, start_s, end_s)
    smoothed, dropped = _smoothed_runs(s)
    distance = sum(float(np.hypot(np.diff(x), np.diff(y)).sum()) for x, y in smoothed)
    steps = sum(len(x) - 1 for x, _ in smoothed)
    if steps == 0:
        distance = math.nan
    return DistanceResult(distance_m=distance, observed_s=steps * s.dt_s, dropped_jumps=dropped)


@dataclass(frozen=True)
class ZoneResult:
    """Time in each zone during a window.

    ``seconds``: visible seconds per zone. ``visible_s``: total visible seconds.
    ``fractions``: ``seconds / visible_s`` per zone (NaN if never visible), so a
    tracking gap never counts as time in any zone.
    """

    seconds: dict[Zone, float]
    visible_s: float
    fractions: dict[Zone, float]


def zone_time(
    match: Match, player: Player, start_s: float | None = None, end_s: float | None = None
) -> ZoneResult:
    """Seconds and fraction of visible time ``player`` spent at the net, middle and back.

    Uses raw positions (no smoothing). Zones are defined in ``court.zones_of``.
    """
    s = _player_slice(match, player, start_s, end_s)
    labels = zones_of(s.y[s.visible])
    counts = {zone: int((labels == zone.value).sum()) for zone in ZONES}
    visible = len(labels)
    # Fractions from integer counts, so 4800 of 12000 samples is exactly 0.4.
    fractions = {
        zone: (count / visible if visible > 0 else math.nan) for zone, count in counts.items()
    }
    seconds = {zone: count * s.dt_s for zone, count in counts.items()}
    return ZoneResult(seconds=seconds, visible_s=visible * s.dt_s, fractions=fractions)


@dataclass(frozen=True)
class SpeedResult:
    """Speed statistics in m/s.

    ``mean_mps``: distance / observed time (NaN if nothing was observed).
    ``max_mps``: highest 1 s rolling mean of the smoothed step speed (NaN if no
    run lasts ``SPEED_WINDOW_S``). A raw per-step maximum would be one noisy frame.
    """

    mean_mps: float
    max_mps: float


def speed_stats(
    match: Match, player: Player, start_s: float | None = None, end_s: float | None = None
) -> SpeedResult:
    """Mean and maximum speed of ``player`` in the window, in m/s."""
    s = _player_slice(match, player, start_s, end_s)
    smoothed, _ = _smoothed_runs(s)
    window = max(1, round(SPEED_WINDOW_S / s.dt_s))
    distance = 0.0
    steps = 0
    best = -math.inf
    for x, y in smoothed:
        step_speed = np.hypot(np.diff(x), np.diff(y)) / s.dt_s
        distance += float(step_speed.sum()) * s.dt_s
        steps += len(step_speed)
        if len(step_speed) >= window:
            rolling = pd.Series(step_speed).rolling(window).mean().max()
            best = max(best, float(rolling))
    mean = distance / (steps * s.dt_s) if steps else math.nan
    return SpeedResult(mean_mps=mean, max_mps=best if best > -math.inf else math.nan)


@dataclass(frozen=True)
class SpacingResult:
    """Mean distance in metres between the two players of a team.

    ``both_visible_fraction``: share of the window's samples where both were
    visible; the mean is over those samples only (NaN if there are none).
    """

    mean_m: float
    both_visible_fraction: float


def partner_spacing(
    match: Match, team: str, start_s: float | None = None, end_s: float | None = None
) -> SpacingResult:
    """How far apart the two players of ``team`` (``"1"`` or ``"2"``) stood, on average."""
    if team not in match.meta.teams:
        raise MetricInputError(f"unknown team {team!r}; teams are '1' and '2'")
    first, second = match.meta.teams[team]  # type: ignore[index]
    a = _player_slice(match, first, start_s, end_s)
    b = _player_slice(match, second, start_s, end_s)
    both = a.visible & b.visible
    gaps = np.hypot(a.x[both] - b.x[both], a.y[both] - b.y[both])
    mean = float(gaps.mean()) if both.any() else math.nan
    return SpacingResult(mean_m=mean, both_visible_fraction=float(both.mean()))


RANK_METRICS = (
    "distance",
    "net_fraction",
    "middle_fraction",
    "back_fraction",
    "net_seconds",
    "middle_seconds",
    "back_seconds",
    "mean_speed",
    "max_speed",
)


def player_metric(
    match: Match,
    player: Player,
    metric: str,
    start_s: float | None = None,
    end_s: float | None = None,
) -> float:
    """One number for ``player``: a ``RANK_METRICS`` name -> metres, fraction, seconds or m/s.

    ``<zone>_seconds`` ranks by visible seconds in the zone, which is not the
    same order as ``<zone>_fraction`` when players' coverage differs.
    """
    if metric == "distance":
        return distance_covered(match, player, start_s, end_s).distance_m
    if metric.endswith("_fraction"):
        zone = Zone(metric.removesuffix("_fraction"))
        return zone_time(match, player, start_s, end_s).fractions[zone]
    if metric.endswith("_seconds"):
        zone = Zone(metric.removesuffix("_seconds"))
        return zone_time(match, player, start_s, end_s).seconds[zone]
    if metric == "mean_speed":
        return speed_stats(match, player, start_s, end_s).mean_mps
    if metric == "max_speed":
        return speed_stats(match, player, start_s, end_s).max_mps
    raise MetricInputError(f"unknown metric {metric!r}; choose one of {list(RANK_METRICS)}")


def rank_players(
    match: Match, metric: str, start_s: float | None = None, end_s: float | None = None
) -> list[tuple[Player, float]]:
    """All four players ordered by ``metric``, highest first; ties keep A-D order.

    NaN values (player never visible) go last.
    """
    values = [(p, player_metric(match, p, metric, start_s, end_s)) for p in PLAYERS]
    return sorted(
        values, key=lambda pv: (math.isnan(pv[1]), -pv[1] if not math.isnan(pv[1]) else 0)
    )
