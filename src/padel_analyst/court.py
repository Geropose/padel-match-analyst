"""Padel court geometry and the zone of a position.

Coordinate system (metres, seen from above):

- ``x`` runs across the court, ``0`` to ``COURT_WIDTH_M`` (10 m).
- ``y`` runs along the court, ``0`` to ``COURT_LENGTH_M`` (20 m); the net is at
  ``y = NET_Y_M`` (10 m). Team 1 starts on the ``y < 10`` half.

Zones are defined on the distance to the net, ``d = |y - 10|``, so the same
rule holds on both halves and side changes between games do not matter.

Sources (docs/DECISIONS.md D-05): court size and the service line at 6.95 m
from the net are FIP regulation values. The 3.0 m net/middle boundary is a
coaching convention, not a regulation line.
"""

from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

COURT_WIDTH_M = 10.0
COURT_LENGTH_M = 20.0
NET_Y_M = 10.0
SERVICE_LINE_FROM_NET_M = 6.95
NET_ZONE_MAX_FROM_NET_M = 3.0
# Players legally step outside the lines (side openings); farther than this is
# a detection error, not a player.
OUT_OF_COURT_MARGIN_M = 3.0
# Boundary comparisons allow 1 nm of floating-point error: 16.95 - 10 is
# 6.9499999999999993 in binary floating point, and a point drawn on the service
# line must still count as on it.
BOUNDARY_EPS_M = 1e-9
# Faster than any player over a 10 m half (elite sprints peak around 7 m/s).
# A step implying more is a tracker ID switch, not movement (docs/DECISIONS.md D-12).
MAX_PLAUSIBLE_SPEED_MPS = 8.0


class Zone(StrEnum):
    """Depth zone of a player on their own half."""

    NET = "net"
    MIDDLE = "middle"
    BACK = "back"


ZONES: tuple[Zone, ...] = (Zone.NET, Zone.MIDDLE, Zone.BACK)


def distance_to_net(y: ArrayLike) -> NDArray[np.float64]:
    """Distance from the net in metres, ``|y - 10|``, for one or many ``y`` values (m)."""
    return np.abs(np.asarray(y, dtype=float) - NET_Y_M)


def zones_of(y: ArrayLike) -> NDArray[np.str_]:
    """Zone label (``"net"``, ``"middle"``, ``"back"``) for each ``y`` value in metres.

    Boundaries: net ``d < 3.0``; middle ``3.0 <= d < 6.95``; back ``d >= 6.95``,
    where ``d`` is the distance to the net. A value exactly on a boundary belongs
    to the zone farther from the net (within ``BOUNDARY_EPS_M``). ``y`` must not
    contain NaN.
    """
    d = distance_to_net(y) + BOUNDARY_EPS_M
    if np.isnan(d).any():
        raise ValueError("zones_of() got NaN; filter invisible samples first")
    return np.where(
        d < NET_ZONE_MAX_FROM_NET_M,
        Zone.NET.value,
        np.where(d < SERVICE_LINE_FROM_NET_M, Zone.MIDDLE.value, Zone.BACK.value),
    )


def zone_of(y: float) -> Zone:
    """Zone of a single ``y`` position in metres. See :func:`zones_of`."""
    return Zone(str(zones_of([y])[0]))


def within_margin(x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
    """True where ``(x, y)`` in metres lies inside the court plus ``OUT_OF_COURT_MARGIN_M``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = OUT_OF_COURT_MARGIN_M
    return (x >= -m) & (x <= COURT_WIDTH_M + m) & (y >= -m) & (y <= COURT_LENGTH_M + m)
