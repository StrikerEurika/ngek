"""Camera-trajectory accumulation, smoothing, and compensation.

Conventions (shared with ``motion.transforms``):

- Transforms are 3x3 homogeneous matrices acting on column vectors
  ``[x, y, 1]`` in pixel coordinates (x right, y down).
- ``estimateAffinePartial2D(prev, curr)`` returns ``T`` with
  ``p_curr ~= T @ p_prev`` for a static world point: it maps points
  from the previous frame's coordinates into the current frame's.
  This is the *content* motion in image coordinates (the inverse of
  the physical camera motion), but it is a consistent convention and
  all accumulation below is defined in terms of it.
- The cumulative trajectory ``C[i]`` maps frame-0 coordinates to
  frame-i coordinates: ``C[0] = I``, ``C[i] = T[i] @ C[i-1]``.
- Smoothing is done in similarity-parameter space
  ``[tx, ty, theta, log_scale]`` with ``theta`` unwrapped, so a pan
  crossing +/-pi does not produce a spurious jump.
- The compensation warp for frame i, ``W[i] = S[i] @ inv(C[i])``,
  maps frame-i pixels to the smoothed virtual frame, where ``S`` is
  the smoothed trajectory. ``cv2.warpAffine`` with default flags
  treats its matrix as a source->destination map, so ``W[i]`` is
  passed to it directly.
"""

from __future__ import annotations

import numpy as np

from motion.transforms import (
    invert,
    matrix_to_similarity,
    similarity_to_matrix,
    to_homogeneous,
)


def accumulate_trajectory(interframe: np.ndarray) -> np.ndarray:
    """Accumulate inter-frame transforms into a cumulative trajectory.

    ``interframe`` has shape (N, 2, 3) or (N, 3, 3); entry i (i >= 1)
    maps frame i-1 coordinates to frame i coordinates and entry 0 is
    unused (identity by definition). Returns an (N, 3, 3) array.
    """
    arr = np.asarray(interframe, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1:] not in ((2, 3), (3, 3)):
        raise ValueError(f"expected (N,2,3) or (N,3,3), got {arr.shape}")
    traj = np.empty((len(arr), 3, 3), dtype=np.float64)
    traj[0] = np.eye(3)
    for i in range(1, len(arr)):
        traj[i] = to_homogeneous(arr[i]) @ traj[i - 1]
    return traj


def trajectory_to_params(traj: np.ndarray) -> np.ndarray:
    """(N,3,3) trajectory -> (N,4) ``[tx, ty, theta, log_scale]`` rows."""
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (3, 3):
        raise ValueError(f"expected (N,3,3), got {arr.shape}")
    return np.array([matrix_to_similarity(m) for m in arr], dtype=np.float64)


def params_to_trajectory(params: np.ndarray) -> np.ndarray:
    arr = np.asarray(params, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"expected (N,4), got {arr.shape}")
    return np.array([similarity_to_matrix(p) for p in arr], dtype=np.float64)


def smooth_params(params: np.ndarray, radius: int) -> np.ndarray:
    """Moving-average smoothing of parameter rows; radius 0 is identity.

    ``theta`` is unwrapped before averaging (and stays unwrapped in
    the output); ``log_scale`` is averaged so scale changes are
    multiplicative, not additive.
    """
    arr = np.array(params, dtype=np.float64, copy=True)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"expected (N,4), got {arr.shape}")
    if radius < 0:
        raise ValueError("smoothing radius must be >= 0")
    if radius == 0 or len(arr) <= 1:
        return arr
    arr[:, 2] = np.unwrap(arr[:, 2])
    kernel = np.ones(2 * radius + 1, dtype=np.float64) / (2 * radius + 1)
    pad = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    out = np.column_stack(
        [np.convolve(pad[:, j], kernel, mode="valid") for j in range(4)]
    )
    return out


def smooth_trajectory(traj: np.ndarray, radius: int) -> np.ndarray:
    return params_to_trajectory(smooth_params(trajectory_to_params(traj), radius))


def compensation_transforms(traj: np.ndarray, smoothed: np.ndarray) -> np.ndarray:
    """Warp per frame: ``W[i] = S[i] @ inv(C[i])`` (see module docstring)."""
    orig = np.asarray(traj, dtype=np.float64)
    smooth = np.asarray(smoothed, dtype=np.float64)
    if orig.shape != smooth.shape or orig.ndim != 3 or orig.shape[1:] != (3, 3):
        raise ValueError(f"expected matching (N,3,3), got {orig.shape} and {smooth.shape}")
    return np.array([s @ invert(c) for s, c in zip(smooth, orig)], dtype=np.float64)


def required_crop_margins(
    compensations: np.ndarray, width: int, height: int, max_fraction: float = 0.2
) -> tuple[int, int]:
    """Centered crop margins ``(margin_x, margin_y)`` hiding warp borders.

    For every compensation warp, the four frame corners are mapped
    source->destination; the largest corner excursion from its
    original position bounds the invalid-border band that must be
    cropped. Margins are clamped to ``max_fraction`` of the
    respective dimension so a degenerate estimate cannot crop the
    frame away.
    """
    if not 0.0 < max_fraction < 0.5:
        raise ValueError("max_fraction must be in (0, 0.5)")
    corners = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float64,
    )
    max_dx = max_dy = 0.0
    for w in np.asarray(compensations, dtype=np.float64):
        hom = np.column_stack([corners, np.ones(4)])
        mapped = hom @ w.T
        mapped = mapped[:, :2] / mapped[:, 2:3]
        delta = np.abs(mapped - corners)
        max_dx = max(max_dx, float(delta[:, 0].max()))
        max_dy = max(max_dy, float(delta[:, 1].max()))
    margin_x = min(int(np.ceil(max_dx)), int(width * max_fraction))
    margin_y = min(int(np.ceil(max_dy)), int(height * max_fraction))
    return margin_x, margin_y
