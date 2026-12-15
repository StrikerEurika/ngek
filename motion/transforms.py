"""Transform utilities.

Convention: a transform is a 3x3 homogeneous matrix acting on column
vectors [x, y, 1]. T(p) maps a point in the source frame to the
target frame. Composition T_ab = T_bc @ T_ab maps a -> b -> c.
"""

from __future__ import annotations

import numpy as np


def to_homogeneous(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    if m.shape == (2, 3):
        h = np.eye(3, dtype=np.float64)
        h[:2, :] = m
        return h
    if m.shape == (3, 3):
        return m.copy()
    raise ValueError(f"expected (2,3) or (3,3), got {m.shape}")


def from_homogeneous(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    if h.shape != (3, 3):
        raise ValueError(f"expected (3,3), got {h.shape}")
    return h[:2, :].copy()


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose transforms: result maps through a then b."""
    return to_homogeneous(b) @ to_homogeneous(a)


def invert(t: np.ndarray) -> np.ndarray:
    h = to_homogeneous(t)
    return np.linalg.inv(h)


def identity() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def apply_transform(t: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply homogeneous transform ``t`` to Nx2 points (pixel coords)."""
    h = to_homogeneous(t)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    out = hom @ h.T
    return out[:, :2] / out[:, 2:3]


def similarity_to_matrix(params: np.ndarray) -> np.ndarray:
    """Build a 3x3 similarity from ``[tx, ty, theta, log_scale]``.

    ``tx, ty`` are in pixels, ``theta`` in radians (counter-clockwise in
    mathematical orientation; note image y points down, so a positive
    theta appears clockwise on screen), ``log_scale`` is the natural log
    of the uniform scale factor. This is the Phase-3 TCM-Net output
    parameterization, kept here so learned and classical motion share
    one representation.
    """
    tx, ty, theta, log_scale = (float(v) for v in np.asarray(params, dtype=np.float64).reshape(4))
    s = np.exp(log_scale)
    c, sn = np.cos(theta) * s, np.sin(theta) * s
    return np.array([[c, -sn, tx], [sn, c, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def matrix_to_similarity(t: np.ndarray) -> np.ndarray:
    """Decompose a (near-)similarity transform to ``[tx, ty, theta, log_scale]``.

    Assumes the linear part is a scaled rotation (as produced by
    ``cv2.estimateAffinePartial2D``); the scale/angle are read from the
    first column, which is exact for a true similarity.
    """
    h = to_homogeneous(t)
    scale = float(np.hypot(h[0, 0], h[1, 0]))
    if scale <= 0:
        raise ValueError("degenerate transform with zero scale")
    return np.array(
        [h[0, 2], h[1, 2], float(np.arctan2(h[1, 0], h[0, 0])), float(np.log(scale))],
        dtype=np.float64,
    )