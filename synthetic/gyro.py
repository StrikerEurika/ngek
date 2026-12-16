"""Synthetic gyroscope simulation for the Phase-2 generator.

The virtual camera films a flat canvas by translation/rotation of a
sampling window, which is *not* physical 3-D rotation. The gyro here
is therefore the equivalent rotational rate of a pinhole camera
whose orientation angles are defined from the window pose:

- ``gz = d(theta)/dt`` -- roll about the forward (z) axis, rad/s.
  Integrating ``gz`` recovers ``theta(t) - theta(0)``.
- ``gy = (dcx/dt) / fx`` -- rotation about the down (y) axis implied
  by horizontal centre drift (small-angle panning equivalent).
- ``gx = -(dcy/dt) / fy`` -- rotation about the right (x) axis
  implied by vertical centre drift.

This is self-consistent synthetic data for fusion experiments
(Phase 4); it is not a calibrated model of any real IMU. On top of
the true rates we add, per clip: a constant bias, white noise, a
constant clock (timestamp) offset, independent sample drops, and
optionally one burst-drop gap. Dropped samples are simply absent,
so gaps in ``gyro[:, 0]`` encode missing data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GyroConfig:
    rate_hz: float = 200.0
    bias_std_rad_s: float = 0.01
    noise_std_rad_s: float = 0.005
    time_offset_std_sec: float = 0.005
    drop_rate: float = 0.02
    burst_drop_prob: float = 0.3
    burst_drop_max_sec: float = 0.15

    def __post_init__(self) -> None:
        if self.rate_hz <= 0:
            raise ValueError("gyro rate_hz must be positive")
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError("drop_rate must be in [0, 1)")


def true_gyro_rates(
    poses: np.ndarray, timestamps: np.ndarray, fx: float, fy: float
) -> np.ndarray:
    """Per-frame ``[gx, gy, gz]`` from poses (see module docstring)."""
    arr = np.asarray(poses, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"expected (T,4) poses, got {arr.shape}")
    if ts.shape != (arr.shape[0],):
        raise ValueError("timestamps must have one entry per pose")
    dcx, dcy, dtheta = (np.gradient(arr[:, j], ts) for j in range(3))
    return np.column_stack([-dcy / fy, dcx / fx, dtheta])


def simulate_gyro(
    poses: np.ndarray,
    timestamps: np.ndarray,
    fx: float,
    fy: float,
    seed: int,
    config: GyroConfig | None = None,
) -> np.ndarray:
    """Sample the gyro stream ``(N, 4)`` ``[t, gx, gy, gz]``.

    Per-frame true rates are interpolated onto the gyro clock grid,
    then bias/noise/offset/drops are applied. ``seed`` fully
    determines the result.
    """
    cfg = config or GyroConfig()
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.ndim != 1 or len(ts) < 2:
        raise ValueError("need at least two frame timestamps")
    rates = true_gyro_rates(poses, ts, fx, fy)
    rng = np.random.default_rng(seed)

    grid = np.arange(ts[0], ts[-1] + 0.5 / cfg.rate_hz, 1.0 / cfg.rate_hz)
    sampled = np.column_stack(
        [np.interp(grid, ts, rates[:, j]) for j in range(3)]
    )
    bias = rng.normal(0.0, cfg.bias_std_rad_s, size=3)
    sampled = sampled + bias
    if cfg.noise_std_rad_s > 0:
        sampled = sampled + rng.normal(
            0.0, cfg.noise_std_rad_s, size=sampled.shape
        )
    offset = float(rng.normal(0.0, cfg.time_offset_std_sec)) \
        if cfg.time_offset_std_sec > 0 else 0.0
    gyro_t = grid + offset

    keep = rng.random(len(grid)) >= cfg.drop_rate
    if cfg.burst_drop_prob > 0 and rng.random() < cfg.burst_drop_prob \
            and len(grid) > 10:
        start = int(rng.integers(0, len(grid) - 5))
        burst_len = int(
            min(len(grid) - start,
                max(1, cfg.burst_drop_max_sec * cfg.rate_hz * rng.random()))
        )
        keep[start:start + burst_len] = False
    if not np.any(keep):
        keep[len(keep) // 2] = True
    return np.column_stack([gyro_t[keep], sampled[keep]])
