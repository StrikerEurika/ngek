"""Phase-2 synthetic sample schema (single source of truth).

A ``Sample`` is one synthetic clip with ground truth, in the exact
layout the Phase-3/4 models will consume:

- ``frames``: ``(T, 3, H, W)`` uint8 RGB, NCHW as in the brief.
- ``gyro``: ``(N, 4)`` float64 rows ``[t_sec, gx, gy, gz]`` rad/s in
  the synthetic camera body frame (x right, y down, z forward).
  ``N`` is independent of ``T`` (gyro-rate sampling, with dropped
  samples simply absent); ``t_sec`` uses the same clock origin as
  ``timestamps`` plus any simulated clock offset.
- ``motion_gt``: ``(T, 4)`` inter-frame similarity parameters
  ``[tx, ty, theta, log_scale]`` in the same convention as the B1
  stabilizer: row ``i >= 1`` is the *content* motion mapping
  frame ``i-1`` pixels to frame ``i`` pixels (see
  ``stabilization/trajectory.py``); row 0 is exactly zero.
- ``confidence``: ``(T,)`` float in [0, 1], a degradation-severity
  heuristic (1.0 = clean frame); an auxiliary target/weight, not a
  measured sensor quantity.
- ``valid_mask``: ``(T, H, W)`` bool, True where the frame pixel was
  sampled from inside the source canvas (False = replicated border).
- ``timestamps``: ``(T,)`` float64 seconds, strictly increasing,
  ``timestamps[0] == 0`` by construction.
- ``intrinsics``: ``(3, 3)`` pinhole ``K`` (square pixels, centred
  principal point) derived from the configured FOV; used for the
  synthetic gyro pan/tilt rates and recorded for Phase 4/5.

On disk a sample is one ``.npz`` (see :func:`save_sample`) plus a
metadata JSON string entry. ``source_id`` identifies the source
canvas/scene; all clips sharing a ``source_id`` must land in the
same split (see ``synthetic.splits``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from motion.transforms import matrix_to_similarity

SCHEMA_VERSION = 2


@dataclass
class Sample:
    """One schema-conformant synthetic clip (see module docstring)."""

    frames: np.ndarray
    gyro: np.ndarray
    motion_gt: np.ndarray
    confidence: np.ndarray
    valid_mask: np.ndarray
    timestamps: np.ndarray
    intrinsics: np.ndarray
    source_id: str
    clip_id: str
    scenario: str
    fps: float
    seed: int
    canvas_seed: int
    split: str | None = None
    degradations: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Centred pinhole ``K`` for a horizontal FOV of ``fov_deg``."""
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    if not 0.0 < fov_deg < 180.0:
        raise ValueError("fov_deg must be in (0, 180)")
    fx = (width / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return np.array(
        [[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _render_matrix(pose: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Inverse render map pose -> 3x3 (dst pixel -> canvas), as in v1."""
    cx, cy, theta, scale = (float(v) for v in pose)
    c, s = np.cos(theta) * scale, np.sin(theta) * scale
    rot = np.array([[c, -s], [s, c]])
    cam = np.array([cx, cy])
    m = np.eye(3)
    m[:2, :2] = rot
    m[:2, 2] = cam - rot @ centre
    return m


def motion_gt_from_poses(
    poses: np.ndarray, frame_width: int, frame_height: int
) -> np.ndarray:
    """Inter-frame content-motion GT ``(T, 4)`` from virtual-camera poses.

    ``poses`` rows are ``[cx, cy, theta, scale]`` (canvas centre, roll,
    sampling scale). A static point's frame-``i-1`` pixel ``p`` maps to
    canvas ``M[i-1] @ p`` and then to frame ``i`` via ``inv(M[i])``, so
    the content transform is ``T[i] = inv(M[i]) @ M[i-1]`` -- exactly
    what ``estimateAffinePartial2D(prev, curr)`` estimates in B1.
    Row 0 is zero (no previous frame).
    """
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] == 0:
        raise ValueError(f"expected (T,4) poses, got {arr.shape}")
    centre = np.array([frame_width / 2.0, frame_height / 2.0])
    mats = np.array([_render_matrix(p, centre) for p in arr])
    out = np.zeros((len(arr), 4), dtype=np.float64)
    for i in range(1, len(arr)):
        content = np.linalg.inv(mats[i]) @ mats[i - 1]
        out[i] = matrix_to_similarity(content)
    return out


def validate_sample(sample: Sample) -> None:
    """Raise ``ValueError`` if ``sample`` violates the schema."""
    frames = np.asarray(sample.frames)
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"frames must be (T,3,H,W), got {frames.shape}")
    if frames.dtype != np.uint8:
        raise ValueError(f"frames must be uint8, got {frames.dtype}")
    t, _, h, w = frames.shape

    gyro = np.asarray(sample.gyro, dtype=np.float64)
    if gyro.ndim != 2 or gyro.shape[1] != 4:
        raise ValueError(f"gyro must be (N,4), got {gyro.shape}")
    if len(gyro) and not np.all(np.diff(gyro[:, 0]) > 0):
        raise ValueError("gyro timestamps must be strictly increasing")

    motion_gt = np.asarray(sample.motion_gt, dtype=np.float64)
    if motion_gt.shape != (t, 4):
        raise ValueError(f"motion_gt must be ({t},4), got {motion_gt.shape}")
    if not np.allclose(motion_gt[0], 0.0):
        raise ValueError("motion_gt[0] must be zero (no previous frame)")

    confidence = np.asarray(sample.confidence, dtype=np.float64)
    if confidence.shape != (t,):
        raise ValueError(f"confidence must be ({t},), got {confidence.shape}")
    if np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError("confidence must lie in [0, 1]")

    valid_mask = np.asarray(sample.valid_mask)
    if valid_mask.shape != (t, h, w):
        raise ValueError(f"valid_mask must be ({t},{h},{w}), got {valid_mask.shape}")

    timestamps = np.asarray(sample.timestamps, dtype=np.float64)
    if timestamps.shape != (t,):
        raise ValueError(f"timestamps must be ({t},), got {timestamps.shape}")
    if t > 1 and not np.all(np.diff(timestamps) > 0):
        raise ValueError("timestamps must be strictly increasing")
    if t > 1:
        expected_dt = 1.0 / float(sample.fps)
        if not np.allclose(np.diff(timestamps), expected_dt, atol=1e-6):
            raise ValueError(
                f"timestamps inconsistent with fps={sample.fps}: "
                f"dt={np.diff(timestamps)[:3]}"
            )

    k = np.asarray(sample.intrinsics, dtype=np.float64)
    if k.shape != (3, 3) or k[2, 2] != 1.0 or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError(f"intrinsics must be a valid (3,3) K, got {k!r}")

    for name in ("frames", "gyro", "motion_gt", "confidence", "timestamps"):
        arr = np.asarray(getattr(sample, name), dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")


def save_sample(path: str | Path, sample: Sample) -> Path:
    """Write ``sample`` as one ``.npz`` (arrays + ``metadata`` JSON)."""
    validate_sample(sample)
    meta = {
        "schema_version": sample.schema_version,
        "source_id": sample.source_id,
        "clip_id": sample.clip_id,
        "scenario": sample.scenario,
        "fps": float(sample.fps),
        "seed": int(sample.seed),
        "canvas_seed": int(sample.canvas_seed),
        "split": sample.split,
        "degradations": sample.degradations,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=sample.frames,
        gyro=np.asarray(sample.gyro, dtype=np.float64),
        motion_gt=np.asarray(sample.motion_gt, dtype=np.float64),
        confidence=np.asarray(sample.confidence, dtype=np.float64),
        valid_mask=np.asarray(sample.valid_mask, dtype=bool),
        timestamps=np.asarray(sample.timestamps, dtype=np.float64),
        intrinsics=np.asarray(sample.intrinsics, dtype=np.float64),
        metadata=json.dumps(meta),
    )
    return path


def load_sample(path: str | Path) -> Sample:
    """Read a ``.npz`` written by :func:`save_sample`."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        sample = Sample(
            frames=data["frames"],
            gyro=data["gyro"],
            motion_gt=data["motion_gt"],
            confidence=data["confidence"],
            valid_mask=data["valid_mask"],
            timestamps=data["timestamps"],
            intrinsics=data["intrinsics"],
            source_id=meta["source_id"],
            clip_id=meta["clip_id"],
            scenario=meta["scenario"],
            fps=meta["fps"],
            seed=meta["seed"],
            canvas_seed=meta["canvas_seed"],
            split=meta["split"],
            degradations=meta["degradations"],
            schema_version=meta["schema_version"],
        )
    validate_sample(sample)
    return sample


def sample_to_dict(sample: Sample) -> dict:
    """Manifest row (JSON-serialisable) describing one sample."""
    row = asdict(sample)
    for key in ("frames", "gyro", "motion_gt", "confidence",
                "valid_mask", "timestamps", "intrinsics"):
        row.pop(key)
    row["n_frames"] = sample.n_frames
    row["n_gyro_samples"] = len(sample.gyro)
    row["duration_sec"] = float(sample.timestamps[-1]) if sample.n_frames else 0.0
    row["valid_fraction"] = float(np.mean(sample.valid_mask)) if sample.n_frames else 0.0
    return row
