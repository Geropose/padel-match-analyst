"""Synthetic matches whose metrics are known by construction.

A player's movement is a *schedule* of blocks on the sample grid:

- :class:`Hold` stays still for ``samples`` samples.
- :class:`Move` goes in a straight line along one axis (``"x"`` across the
  court, ``"depth"`` towards or away from the net) by ``delta_m`` metres in
  ``steps`` equal steps, one sample per step.
- :class:`Gap` is the tracker losing the player: ``samples`` invisible samples;
  the player reappears where they were.
- :class:`Jump` is a tracker ID switch: one visible sample displaced by
  ``dx_m`` metres in a single step, far faster than a person can move.

Because positions come from block parameters, the expected value of every
metric follows from the schedule (see :class:`Truth`) without reading the
event table. The tests compare the metric functions, which only see the event
table, against that truth.

Schedule rules (checked by :func:`expand`), which keep the 0.5 s position
smoothing in ``metrics`` from changing any distance:

- Two moves are separated by at least ``MIN_HOLD_BETWEEN_MOVES`` hold samples.
- A schedule edge, a gap or a jump is separated from a move by at least
  ``MIN_HOLD_AT_EDGE`` hold samples.

Depths are anchored at 1.25 m (net), 5.25 m (middle) and 8.25 m (back) from the
net and depth moves use 0.5 m steps, so no sample ever lands on a zone boundary
(3.0 m, 6.95 m).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from padel_analyst.court import NET_Y_M, zones_of
from padel_analyst.schema import PLAYERS, Match, MatchMeta, Player, Segment, make_match

GENERATOR_VERSION = "1"
SAMPLE_RATE_HZ = 10.0
NET_DEPTH_M = 1.25
MID_DEPTH_M = 5.25
BACK_DEPTH_M = 8.25
MIN_HOLD_BETWEEN_MOVES = 5
MIN_HOLD_AT_EDGE = 3


@dataclass(frozen=True)
class Hold:
    """Stay still for ``samples`` samples."""

    samples: int


@dataclass(frozen=True)
class Move:
    """Straight move along ``axis`` by ``delta_m`` metres over ``steps`` samples.

    ``axis="depth"`` changes the distance to the net (positive = away from it).
    Speed is ``|delta_m| / steps * sample_rate_hz`` m/s.
    """

    axis: Literal["x", "depth"]
    delta_m: float
    steps: int


@dataclass(frozen=True)
class Gap:
    """The tracker loses the player for ``samples`` samples (invisible, position kept)."""

    samples: int


@dataclass(frozen=True)
class Jump:
    """Tracker ID switch: one visible sample displaced ``dx_m`` metres across the court."""

    dx_m: float


Block = Hold | Move | Gap | Jump


@dataclass(frozen=True)
class PlayerPlan:
    """Starting spot and schedule of one player. ``side`` is the team's half: 1 (y < 10) or 2."""

    x0_m: float
    depth0_m: float
    side: Literal[1, 2]
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class PlayerTruth:
    """Noise-free samples of one player, derived from the schedule alone.

    ``step_m[k]`` is the length in metres of the step from sample ``k-1`` to
    ``k``; NaN for ``k = 0``, for steps touching an invisible sample, and for
    jump steps (which a correct metric must discard).
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    visible: NDArray[np.bool_]
    step_m: NDArray[np.float64]


def _block_samples(block: Block) -> int:
    match block:
        case Hold(samples=n) | Gap(samples=n):
            return n
        case Move(steps=n):
            return n
        case Jump():
            return 1
    raise TypeError(block)


def _check_spacing(blocks: Sequence[Block]) -> None:
    """Enforce the hold-spacing rules described in the module docstring."""
    previous: str = "edge"
    hold_run = 0
    for block in [*blocks, None]:
        if isinstance(block, Hold):
            hold_run += block.samples
            continue
        current = "move" if isinstance(block, Move) else "edge"
        if "move" in (previous, current):
            need = MIN_HOLD_BETWEEN_MOVES if previous == current == "move" else MIN_HOLD_AT_EDGE
            if hold_run < need:
                raise ValueError(f"needs >= {need} hold samples between {previous} and {current}")
        previous, hold_run = current, 0


def expand(plan: PlayerPlan) -> PlayerTruth:
    """Turn a schedule into per-sample positions and the true length of every step."""
    _check_spacing(plan.blocks)
    xs: list[float] = []
    depths: list[float] = []
    visible: list[bool] = []
    steps: list[float] = []
    x, depth = plan.x0_m, plan.depth0_m
    for block in plan.blocks:
        match block:
            case Hold(samples=n):
                for _ in range(n):
                    xs.append(x)
                    depths.append(depth)
                    visible.append(True)
                    steps.append(0.0)
            case Move(axis=axis, delta_m=delta, steps=n):
                start_x, start_depth = x, depth
                for i in range(1, n + 1):
                    if axis == "x":
                        x = start_x + delta * i / n
                    else:
                        depth = start_depth + delta * i / n
                    xs.append(x)
                    depths.append(depth)
                    visible.append(True)
                    steps.append(abs(delta) / n)
            case Gap(samples=n):
                for _ in range(n):
                    xs.append(np.nan)
                    depths.append(np.nan)
                    visible.append(False)
                    steps.append(np.nan)
            case Jump(dx_m=dx):
                x += dx
                xs.append(x)
                depths.append(depth)
                visible.append(True)
                steps.append(np.nan)
    step_m = np.asarray(steps, dtype=float)
    vis = np.asarray(visible, dtype=bool)
    step_m[0] = np.nan
    # A step is only measurable when both of its ends are visible.
    step_m[1:][~vis[:-1]] = np.nan
    sign = -1.0 if plan.side == 1 else 1.0
    y = NET_Y_M + sign * np.asarray(depths, dtype=float)
    return PlayerTruth(x=np.asarray(xs, dtype=float), y=y, visible=vis, step_m=step_m)


@dataclass(frozen=True)
class Truth:
    """Expected metric values computed from the schedules, never from the event table.

    Index windows are ``[i0, i1)`` in samples; a step ``k`` (from ``k-1`` to
    ``k``) belongs to the window when both of its samples do.
    """

    players: dict[str, PlayerTruth]
    dt_s: float

    def distance_m(self, player: Player, i0: int, i1: int) -> float:
        """Sum of valid step lengths inside the window, in metres."""
        step = self.players[player].step_m[i0 + 1 : i1]
        return float(np.nansum(step))

    def valid_steps(self, player: Player, i0: int, i1: int) -> int:
        """Number of measurable steps inside the window."""
        return int(np.count_nonzero(~np.isnan(self.players[player].step_m[i0 + 1 : i1])))

    def zone_samples(self, player: Player, i0: int, i1: int) -> dict[str, int]:
        """Visible samples per zone inside the window."""
        p = self.players[player]
        vis = p.visible[i0:i1]
        labels = zones_of(p.y[i0:i1][vis])
        return {z: int((labels == z).sum()) for z in ("net", "middle", "back")}

    def coverage(self, player: Player, i0: int, i1: int) -> float:
        """Visible fraction of the window's samples."""
        return float(self.players[player].visible[i0:i1].mean())

    def partner_spacing_m(self, first: Player, second: Player, i0: int, i1: int) -> float:
        """Mean distance in metres between two players over samples where both are visible."""
        a, b = self.players[first], self.players[second]
        both = a.visible[i0:i1] & b.visible[i0:i1]
        dx = a.x[i0:i1][both] - b.x[i0:i1][both]
        dy = a.y[i0:i1][both] - b.y[i0:i1][both]
        return float(np.hypot(dx, dy).mean())


@dataclass(frozen=True)
class SyntheticMatch:
    """A generated match plus the truth it was built from."""

    match: Match
    truth: Truth


# --- Reusable 60-sample (6 s) units -------------------------------------------
# Each unit starts and ends at its "home" depth, so units with the same home can
# be chained, and segment boundaries always fall inside a hold.
#
# Hand-derived zone counts (sample depths in metres; boundaries at 3.0 and 6.95):
#   net->back  1.25->8.25, 14 steps of 0.5: 1.75..2.75 net (3), 3.25..6.75 middle (8),
#              7.25..8.25 back (3)
#   back->net  8.25->1.25: 7.75, 7.25 back (2), 6.75..3.25 middle (8), 2.75..1.25 net (4)
#   net->mid   1.25->5.25, 8 steps: net 3, middle 5
#   mid->net   5.25->1.25: middle 4, net 4
#   mid->back  5.25->8.25, 6 steps: middle 3, back 3
#   back->mid  8.25->5.25: back 2, middle 4


def volleyer_unit() -> list[Block]:
    """Home at the net. Net 24/60 samples = exactly 40 %; 14 m per unit."""
    return [
        Hold(8),
        Move("depth", +7.0, 14),
        Hold(15),
        Move("depth", -7.0, 14),
        Hold(9),
    ]


def back_volleyer_unit() -> list[Block]:
    """Home at the back, attacks once. Net 21/60 = 35 %; 14 m per unit."""
    return [
        Hold(6),
        Move("depth", -7.0, 14),
        Hold(14),
        Move("depth", +7.0, 14),
        Hold(12),
    ]


def defender_unit(lateral_m: float) -> list[Block]:
    """Home at the back, shuffles sideways and steps up to the middle. Never at the net.

    Back 46/60, middle 14/60; 2 * |lateral_m| + 6 m per unit.
    """
    return [
        Hold(8),
        Move("x", lateral_m, 8),
        Hold(5),
        Move("x", -lateral_m, 8),
        Hold(8),
        Move("depth", -3.0, 6),
        Hold(7),
        Move("depth", +3.0, 6),
        Hold(4),
    ]


def middle_unit(lateral_m: float) -> list[Block]:
    """Home in the middle ("tierra de nadie"), visits the net. 2 * |lateral_m| + 8 m per unit.

    Net 4 + 10 + 3 = 17/60, middle 43/60.
    """
    return [
        Hold(4),
        Move("depth", -4.0, 8),
        Hold(10),
        Move("depth", +4.0, 8),
        Hold(8),
        Move("x", lateral_m, 6),
        Hold(6),
        Move("x", -lateral_m, 6),
        Hold(4),
    ]


def id_switch_unit() -> list[Block]:
    """Defender standing at the back while the tracker jumps 5 m to someone else and back."""
    return [Hold(8), Jump(-5.0), Hold(29), Jump(+5.0), Hold(21)]


def repeat(unit: list[Block], times: int) -> list[Block]:
    """``unit`` repeated ``times`` times."""
    return [block for _ in range(times) for block in unit]


# --- The three committed matches ---------------------------------------------


def _build(
    match_id: str,
    plans: dict[Player, PlayerPlan],
    segments: Sequence[tuple[str, float, float]],
    seed: int,
    noise_sd_m: float = 0.0,
) -> SyntheticMatch:
    truths = {p: expand(plans[p]) for p in PLAYERS}
    lengths = {len(t.x) for t in truths.values()}
    if len(lengths) != 1:
        raise ValueError(f"{match_id}: schedules have different lengths {sorted(lengths)}")
    n = lengths.pop()
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SAMPLE_RATE_HZ
    frames = []
    for player in PLAYERS:
        truth = truths[player]
        x, y = truth.x.copy(), truth.y.copy()
        if noise_sd_m > 0:
            x[truth.visible] += rng.normal(0.0, noise_sd_m, int(truth.visible.sum()))
            y[truth.visible] += rng.normal(0.0, noise_sd_m, int(truth.visible.sum()))
        # Round as save_match does, so a match in memory equals the committed file.
        frames.append(
            pd.DataFrame(
                {
                    "t_s": np.round(t, 4),
                    "player": player,
                    "x_m": np.round(x, 4),
                    "y_m": np.round(y, 4),
                    "visible": truth.visible,
                }
            )
        )
    meta = MatchMeta(
        match_id=match_id,
        source="synthetic",
        sample_rate_hz=SAMPLE_RATE_HZ,
        duration_s=n / SAMPLE_RATE_HZ,
        teams={"1": ("A", "B"), "2": ("C", "D")},
        segments=tuple(Segment(name=s, start_s=a, end_s=b) for s, a, b in segments),
        generator={"seed": seed, "version": GENERATOR_VERSION, "noise_sd_m": noise_sd_m},
    )
    match = make_match(pd.concat(frames, ignore_index=True), meta)
    return SyntheticMatch(match=match, truth=Truth(players=truths, dt_s=1 / SAMPLE_RATE_HZ))


def synthetic_01() -> SyntheticMatch:
    """20 min, two 10-min sets, clean positions.

    A volleys from the net all match (exactly 40 % at the net, 2800 m).
    B defends from the back (never at the net). C defends in set 1 and attacks
    from the back in set 2. D plays from the middle.
    """
    units = 100  # per set: 100 units x 6 s = 600 s
    plans: dict[Player, PlayerPlan] = {
        "A": PlayerPlan(2.5, NET_DEPTH_M, 1, tuple(repeat(volleyer_unit(), 2 * units))),
        "B": PlayerPlan(7.5, BACK_DEPTH_M, 1, tuple(repeat(defender_unit(-2.0), 2 * units))),
        "C": PlayerPlan(
            2.5,
            BACK_DEPTH_M,
            2,
            tuple(repeat(defender_unit(+2.0), units) + repeat(back_volleyer_unit(), units)),
        ),
        "D": PlayerPlan(7.5, MID_DEPTH_M, 2, tuple(repeat(middle_unit(-1.5), 2 * units))),
    }
    return _build("synthetic-01", plans, [("set_1", 0, 600), ("set_2", 600, 1200)], seed=1)


def synthetic_02() -> SyntheticMatch:
    """30 min, three 10-min sets, Gaussian position noise (sd 5 cm).

    Team 2 plays defensively. A attacks from the back in sets 1-2 and stops
    going to the net in set 3. B plays from the middle.
    """
    units = 100
    plans: dict[Player, PlayerPlan] = {
        "A": PlayerPlan(
            2.5,
            BACK_DEPTH_M,
            1,
            tuple(repeat(back_volleyer_unit(), 2 * units) + repeat(defender_unit(+1.5), units)),
        ),
        "B": PlayerPlan(7.5, MID_DEPTH_M, 1, tuple(repeat(middle_unit(-1.5), 3 * units))),
        "C": PlayerPlan(2.5, BACK_DEPTH_M, 2, tuple(repeat(defender_unit(+2.0), 3 * units))),
        "D": PlayerPlan(7.5, BACK_DEPTH_M, 2, tuple(repeat(defender_unit(-1.0), 3 * units))),
    }
    segments = [("set_1", 0, 600), ("set_2", 600, 1200), ("set_3", 1200, 1800)]
    return _build("synthetic-02", plans, segments, seed=2, noise_sd_m=0.05)


def synthetic_03() -> SyntheticMatch:
    """20 min, two sets; tracking problems on purpose.

    B suffers one tracker ID switch (a 5 m jump and back) early in set 1.
    D is lost by the tracker for 360 of the 600 s of set 2 (coverage 0.4).
    """
    units = 100
    b_blocks = [
        *defender_unit(-2.0),
        *id_switch_unit(),
        *repeat(defender_unit(-2.0), 2 * units - 2),
    ]
    d_blocks = [
        *repeat(defender_unit(-2.0), units),
        *repeat(defender_unit(-2.0), 20),
        Gap(3600),
        *repeat(defender_unit(-2.0), 20),
    ]
    plans: dict[Player, PlayerPlan] = {
        "A": PlayerPlan(2.5, NET_DEPTH_M, 1, tuple(repeat(volleyer_unit(), 2 * units))),
        "B": PlayerPlan(7.5, BACK_DEPTH_M, 1, tuple(b_blocks)),
        "C": PlayerPlan(2.5, MID_DEPTH_M, 2, tuple(repeat(middle_unit(+1.5), 2 * units))),
        "D": PlayerPlan(7.5, BACK_DEPTH_M, 2, tuple(d_blocks)),
    }
    return _build("synthetic-03", plans, [("set_1", 0, 600), ("set_2", 600, 1200)], seed=3)


SYNTHETIC_MATCHES = {
    "synthetic-01": synthetic_01,
    "synthetic-02": synthetic_02,
    "synthetic-03": synthetic_03,
}
