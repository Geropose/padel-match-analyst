"""Turn tracker IDs into the four players A-D (docs/ARCHITECTURE.md §10, D-13).

ByteTrack gives each detected person a track id, but ids break: when a player
is occluded, leaves the frame or crosses a partner, the tracker may end the
track and start a new one. There are always exactly four players, so a new
track is most likely a player whose own track just disappeared.

Rules, in order:

1. Detections outside the court plus margin are dropped (spectators,
   reflections on the glass, people walking by).
2. **Initial assignment** on the first frame with one detection in each
   quadrant: team 1 is the ``y < 10`` half, team 2 the other; within a half,
   the player with smaller ``x`` is A (team 1) or C (team 2).
3. A detection whose track is already assigned keeps its player.
4. A detection with a new track goes to the *nearest player not yet seen in
   this frame*, if it is within reach: ``MAX_PLAUSIBLE_SPEED_MPS`` times the
   time since that player was last seen, plus ``REASSIGN_SLACK_M``. Otherwise
   it is ignored (a referee, a ball boy, a duplicate box).

Known blind spot: if the tracker *swaps* two ids while players cross, both
tracks continue smoothly and nothing here can notice. Appearance re-ID would,
at a cost in complexity this project does not pay.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from padel_analyst.court import COURT_WIDTH_M, MAX_PLAUSIBLE_SPEED_MPS, NET_Y_M, within_margin
from padel_analyst.schema import Player

REASSIGN_SLACK_M = 1.0
DETECTION_COLUMNS = ("frame", "t_s", "track_id", "x_m", "y_m", "conf")


@dataclass
class AssignmentReport:
    """What the assignment did, for the ingest log and the Limitations section."""

    initial_frame: int | None = None
    frames_before_init: int = 0
    outside_court: int = 0
    ignored: int = 0
    reassignments: list[tuple[float, int, str]] = field(
        default_factory=list
    )  # (t_s, track, player)


def _quadrant(x: float, y: float) -> Player:
    near = y < NET_Y_M
    left = x < COURT_WIDTH_M / 2
    if near:
        return "A" if left else "B"
    return "C" if left else "D"


def assign_players(detections: pd.DataFrame) -> tuple[pd.DataFrame, AssignmentReport]:
    """Map tracked detections in court metres to players A-D.

    ``detections`` has columns ``frame, t_s, track_id, x_m, y_m, conf``. Returns
    rows ``frame, t_s, player, x_m, y_m`` (at most one per player per frame) and
    an :class:`AssignmentReport`.
    """
    missing = set(DETECTION_COLUMNS) - set(detections.columns)
    if missing:
        raise ValueError(f"detections lack columns {sorted(missing)}")
    report = AssignmentReport()
    inside = within_margin(detections["x_m"], detections["y_m"])
    report.outside_court = int((~inside).sum())
    dets = detections[inside].sort_values(["frame", "conf"], ascending=[True, False])

    track_to_player: dict[int, Player] = {}
    last_seen: dict[Player, tuple[float, float, float]] = {}  # player -> (t, x, y)
    rows: list[dict[str, object]] = []

    for frame, group in dets.groupby("frame", sort=True):
        t = float(group["t_s"].iloc[0])
        if report.initial_frame is None:
            best: dict[Player, pd.Series] = {}
            for _, det in group.iterrows():
                quadrant = _quadrant(det["x_m"], det["y_m"])
                best.setdefault(quadrant, det)  # rows are sorted by confidence
            if len(best) < 4:
                report.frames_before_init += 1
                continue
            report.initial_frame = int(frame)
            for player, det in best.items():
                track_to_player[int(det["track_id"])] = player
            # Detections in the init frame that were not picked are ignored.
            report.ignored += len(group) - len(best)
            group = pd.DataFrame(list(best.values()))

        seen: dict[Player, tuple[float, float]] = {}
        unmatched = []
        for _, det in group.iterrows():
            player = track_to_player.get(int(det["track_id"]))
            if player is not None and player not in seen:
                seen[player] = (float(det["x_m"]), float(det["y_m"]))
            else:
                unmatched.append(det)

        for det in unmatched:
            x, y = float(det["x_m"]), float(det["y_m"])
            candidates = []
            for player, (t_last, x_last, y_last) in last_seen.items():
                if player in seen:
                    continue
                reach = MAX_PLAUSIBLE_SPEED_MPS * (t - t_last) + REASSIGN_SLACK_M
                dist = float(np.hypot(x - x_last, y - y_last))
                if dist <= reach:
                    candidates.append((dist, player))
            if not candidates:
                report.ignored += 1
                continue
            _, player = min(candidates)
            track = int(det["track_id"])
            for old_track in [k for k, v in track_to_player.items() if v == player]:
                del track_to_player[old_track]
            track_to_player[track] = player
            report.reassignments.append((t, track, player))
            seen[player] = (x, y)

        for player, (x, y) in seen.items():
            last_seen[player] = (t, x, y)
            rows.append({"frame": int(frame), "t_s": t, "player": player, "x_m": x, "y_m": y})

    columns = ["frame", "t_s", "player", "x_m", "y_m"]
    return pd.DataFrame(rows, columns=columns), report
