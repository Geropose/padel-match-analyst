"""Image-to-court homography from hand-picked point pairs (docs/DECISIONS.md D-09).

A fixed camera sees the court floor, a plane, through a perspective
projection. A 3x3 homography ``H`` maps an image pixel ``(u, v)`` to court
metres ``(x, y)``::

    [x', y', w']^T = H [u, v, 1]^T,   x = x'/w',  y = y'/w'

With ``H[2, 2]`` fixed to 1 there are 8 unknowns and each point pair gives two
linear equations (Direct Linear Transform), so 4 pairs determine ``H`` and
more pairs are solved by least squares. The points need not be the court
corners: any 4 known floor points with no three on a line work, e.g. where
the service lines meet the side walls.

Coordinates are normalised first (Hartley): pixel values in the thousands and
metres in the units make the linear system badly conditioned otherwise.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _normaliser(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Similarity transform moving the centroid to 0 and the mean distance to sqrt(2)."""
    centroid = points.mean(axis=0)
    mean_dist = np.linalg.norm(points - centroid, axis=1).mean()
    if mean_dist == 0:
        raise ValueError("all points are identical")
    s = np.sqrt(2) / mean_dist
    return np.array([[s, 0, -s * centroid[0]], [0, s, -s * centroid[1]], [0, 0, 1]])


def _as_points(points: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {arr.shape}")
    return arr


def fit_homography(image_points: ArrayLike, court_points: ArrayLike) -> NDArray[np.float64]:
    """Homography mapping image pixels to court metres, from N >= 4 point pairs.

    ``image_points[i]`` (pixels) is the same floor point as ``court_points[i]``
    (metres). Raises ``ValueError`` if there are fewer than 4 pairs or the
    configuration is degenerate (three points on a line).
    """
    img = _as_points(image_points, "image_points")
    court = _as_points(court_points, "court_points")
    if len(img) != len(court) or len(img) < 4:
        raise ValueError("need the same number (>= 4) of image and court points")
    t_img, t_court = _normaliser(img), _normaliser(court)
    img_n = (t_img @ np.c_[img, np.ones(len(img))].T).T[:, :2]
    court_n = (t_court @ np.c_[court, np.ones(len(court))].T).T[:, :2]

    rows, rhs = [], []
    for (u, v), (x, y) in zip(img_n, court_n, strict=True):
        rows.append([u, v, 1, 0, 0, 0, -u * x, -v * x])
        rhs.append(x)
        rows.append([0, 0, 0, u, v, 1, -u * y, -v * y])
        rhs.append(y)
    a = np.asarray(rows)
    if np.linalg.matrix_rank(a, tol=1e-9) < 8:
        raise ValueError("degenerate point configuration: are three points on one line?")
    h, *_ = np.linalg.lstsq(a, np.asarray(rhs), rcond=None)
    h_n = np.append(h, 1.0).reshape(3, 3)
    homography = np.linalg.inv(t_court) @ h_n @ t_img
    return homography / homography[2, 2]


def apply_homography(homography: ArrayLike, points: ArrayLike) -> NDArray[np.float64]:
    """Map ``points`` (N, 2) through ``homography``. Points sent to infinity become NaN."""
    h = np.asarray(homography, dtype=float)
    pts = _as_points(points, "points")
    projected = (h @ np.c_[pts, np.ones(len(pts))].T).T
    w = projected[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = projected[:, :2] / w
    out[np.abs(w[:, 0]) < 1e-12] = np.nan
    return out


def reprojection_error_m(
    homography: ArrayLike, image_points: ArrayLike, court_points: ArrayLike
) -> float:
    """Largest distance in metres between mapped image points and their court points.

    With exactly 4 pairs this is ~0 by construction; with more pairs it measures
    how consistent the hand-picked points are.
    """
    mapped = apply_homography(homography, image_points)
    return float(np.linalg.norm(mapped - _as_points(court_points, "court_points"), axis=1).max())
