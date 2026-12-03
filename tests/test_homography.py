import numpy as np
import pytest

from padel_analyst.ingest.homography import (
    apply_homography,
    fit_homography,
    reprojection_error_m,
)

# A plausible camera behind the near back wall, 1920x1080: court metres -> pixels.
COURT_TO_IMAGE = np.array(
    [
        [95.0, -12.0, 480.0],
        [0.0, -28.0, 1020.0],
        [0.0, -0.045, 1.0],
    ]
)
# Where the service lines meet the side walls: visible even with a low camera.
SERVICE_CORNERS = np.array([[0.0, 3.05], [10.0, 3.05], [0.0, 16.95], [10.0, 16.95]])


def _project(points: np.ndarray) -> np.ndarray:
    return apply_homography(COURT_TO_IMAGE, points)


def test_four_points_recover_the_true_mapping() -> None:
    image = _project(SERVICE_CORNERS)
    h = fit_homography(image, SERVICE_CORNERS)
    probe = np.array([[5.0, 10.0], [1.2, 0.5], [8.7, 19.4], [2.5, 8.75]])
    assert np.allclose(apply_homography(h, _project(probe)), probe, atol=1e-6)
    assert reprojection_error_m(h, image, SERVICE_CORNERS) < 1e-9


def test_extra_points_are_fitted_by_least_squares_and_average_out_click_error() -> None:
    rng = np.random.default_rng(0)
    court = np.array([*SERVICE_CORNERS, [5.0, 3.05], [5.0, 16.95], [0.0, 10.0], [10.0, 10.0]])
    image = _project(court) + rng.normal(0, 1.5, (len(court), 2))  # ~1.5 px clicking error
    h = fit_homography(image, court)
    error = reprojection_error_m(h, image, court)
    assert 0 < error < 0.15


def test_too_few_points_are_rejected() -> None:
    with pytest.raises(ValueError, match=">= 4"):
        fit_homography(_project(SERVICE_CORNERS[:3]), SERVICE_CORNERS[:3])


def test_three_collinear_points_are_rejected() -> None:
    court = np.array([[0.0, 3.05], [5.0, 3.05], [10.0, 3.05], [0.0, 16.95]])
    with pytest.raises(ValueError, match="degenerate"):
        fit_homography(_project(court), court)


def test_identical_points_are_rejected() -> None:
    with pytest.raises(ValueError, match="identical"):
        fit_homography(np.ones((4, 2)), SERVICE_CORNERS)


def test_wrong_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        apply_homography(np.eye(3), [1.0, 2.0])


def test_points_on_the_horizon_become_nan() -> None:
    # Row 3 of this matrix is zero for u = 1, v = 0: that pixel maps to infinity.
    h = np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 1.0]])
    out = apply_homography(h, [[1.0, 0.0], [0.0, 0.0]])
    assert np.isnan(out[0]).all()
    assert np.allclose(out[1], [0.0, 0.0])
