import numpy as np

from motion.transforms import similarity_to_matrix
from stabilization.trajectory import (
    accumulate_trajectory,
    compensation_transforms,
    required_crop_margins,
    smooth_params,
    smooth_trajectory,
    trajectory_to_params,
)


def _traj_from_params(params: np.ndarray) -> np.ndarray:
    return np.array([similarity_to_matrix(p) for p in params])


def test_accumulate_identity_interframe_stays_identity():
    inter = np.tile(np.eye(2, 3), (5, 1, 1))
    traj = accumulate_trajectory(inter)
    assert np.allclose(traj, np.eye(3))


def test_accumulate_composes_in_order():
    # +10px in x per frame -> cumulative x = 0,10,20,...
    step = np.array([[1, 0, 10], [0, 1, 0]], dtype=float)
    traj = accumulate_trajectory(np.tile(step, (4, 1, 1)))
    assert np.allclose(traj[:, 0, 2], [0, 10, 20, 30])


def test_params_roundtrip_through_trajectory():
    params = np.array([[0.0, 0, 0, 0], [5, -3, 0.1, 0.02], [9, -6, 0.2, 0.04]])
    assert np.allclose(trajectory_to_params(_traj_from_params(params)), params, atol=1e-9)


def test_zero_radius_smoothing_is_identity_and_compensation_is_identity():
    params = np.column_stack([np.arange(10.0), np.zeros(10), np.linspace(0, 0.2, 10), np.zeros(10)])
    traj = _traj_from_params(params)
    smoothed = smooth_trajectory(traj, radius=0)
    assert np.allclose(smoothed, traj)
    assert np.allclose(compensation_transforms(traj, smoothed), np.eye(3))


def test_smoothing_reduces_shake_but_preserves_pan():
    n = 61
    t = np.arange(n, dtype=float)
    shake = 8.0 * np.sin(2 * np.pi * t / 5.0)
    params = np.column_stack([2.0 * t + shake, 0.5 * t, np.zeros(n), np.zeros(n)])
    smoothed = smooth_params(params, radius=10)
    # Residual around the true pan line should shrink vs the raw signal.
    raw_resid = np.std(params[:, 0] - 2.0 * t)
    smooth_resid = np.std(smoothed[15:-15, 0] - 2.0 * t[15:-15])
    assert smooth_resid < 0.5 * raw_resid
    # Intentional pan preserved (edge padding flattens the very ends by
    # roughly radius * slope, ~10px here over a 120px pan).
    assert abs((smoothed[-1, 0] - smoothed[0, 0]) - 120.0) < 15.0


def test_smoothing_unwraps_angle_across_pi():
    # Steady rotation crossing +pi/-pi must not smooth through 0.
    params = np.column_stack(
        [np.zeros(25), np.zeros(25), np.linspace(3.0, 3.6, 25), np.zeros(25)]
    )
    smoothed = smooth_params(params, radius=3)
    assert np.allclose(smoothed[:, 2], np.linspace(3.0, 3.6, 25), atol=0.05)


def test_required_crop_margins_zero_for_identity_and_positive_for_shift():
    ident = np.tile(np.eye(3), (10, 1, 1))
    assert required_crop_margins(ident, 320, 240) == (0, 0)
    shifted = _traj_from_params(np.tile([15.0, 5.0, 0.0, 0.0], (10, 1)))
    mx, my = required_crop_margins(shifted, 320, 240)
    assert mx >= 15 and my >= 5


def test_required_crop_margins_clamped_by_max_fraction():
    shifted = _traj_from_params(np.tile([10000.0, 0.0, 0.0, 0.0], (3, 1)))
    mx, my = required_crop_margins(shifted, 320, 240, max_fraction=0.2)
    assert mx == int(320 * 0.2) and my == 0
