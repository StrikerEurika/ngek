"""Frame degradations for synthetic v2: motion blur + low-light noise.

All functions take/return HWC uint8 stacks ``(T, H, W, 3)`` (the
OpenCV layout); the generator converts to schema NCHW afterwards.
Rolling-shutter-like distortion is applied during rendering
(``synthetic.generator``), not here.
"""

from __future__ import annotations

import cv2
import numpy as np


def _motion_kernel(length: int, angle_rad: float) -> np.ndarray:
    """Square odd kernel with a line segment along ``angle_rad``."""
    size = length if length % 2 == 1 else length + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    centre = size // 2
    dx, dy = np.cos(angle_rad), np.sin(angle_rad)
    for step in range(-(length // 2), length // 2 + 1):
        x = round(centre + step * dx)
        y = round(centre + step * dy)
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    total = kernel.sum()
    if total <= 0:
        kernel[centre, centre] = 1.0
        return kernel
    return kernel / total


def apply_motion_blur(
    frames_hwc: np.ndarray,
    poses: np.ndarray,
    max_kernel: int = 15,
    max_disp_px: float = 30.0,
) -> np.ndarray:
    """Directional blur per frame, length scaled by inter-frame drift.

    Frame ``i`` blurs along its centre displacement from frame
    ``i-1`` (frame 0 along frame 1's displacement). Kernel length
    grows linearly with displacement magnitude, capped at
    ``max_kernel``; near-static frames are left untouched.
    """
    poses = np.asarray(poses, dtype=np.float64)
    out = np.array(frames_hwc, copy=True)
    disp = np.zeros_like(poses[:, :2])
    disp[1:] = np.diff(poses[:, :2], axis=0)
    disp[0] = disp[1] if len(disp) > 1 else 0.0
    for i, (dx, dy) in enumerate(disp):
        mag = float(np.hypot(dx, dy))
        if mag < 1.0 or max_disp_px <= 0:
            continue
        length = round(1 + (max_kernel - 1) * min(mag / max_disp_px, 1.0))
        if length < 3:
            continue
        kernel = _motion_kernel(length, np.arctan2(dy, dx))
        out[i] = cv2.filter2D(out[i], -1, kernel)
    return out


def apply_low_light_noise(
    frames_hwc: np.ndarray,
    seed: int,
    darken_factor: float = 0.45,
    read_noise_std: float = 8.0,
    shot_noise_scale: float = 0.08,
) -> np.ndarray:
    """Darken then add signal-dependent (shot) + read Gaussian noise."""
    rng = np.random.default_rng(seed)
    img = np.asarray(frames_hwc, dtype=np.float64) * darken_factor
    shot_std = shot_noise_scale * np.sqrt(np.clip(img, 0.0, None))
    noisy = img + rng.normal(0.0, shot_std) \
        + rng.normal(0.0, read_noise_std, size=img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
