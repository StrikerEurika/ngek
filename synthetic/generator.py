"""Synthetic clip generation v2 (Phase 2).

Generalises the Milestone-1 generator: a textured canvas is filmed
by a virtual camera whose per-frame pose is

    pose = intentional(scenario) + shake

additive in ``[cx, cy, theta, log_scale]`` space (the brief's
``T_t = T_intentional_t * T_shake_t``; additive in these parameters
is the small-angle equivalent and matches the v1 implementation).

Preserved v1 behaviour: with the default 60 frames / 30 fps, the
legacy scenarios (``pan_shake``, ``rotation_shake``, ``zoom_pan``,
``low_texture``) draw their shake RNG in exactly the v1 order and
render with the same ``warpAffine`` call, so
``scripts/generate_test_clips.py`` output is unchanged. New
scenarios (``pan``, ``rotation``, ``walking``, ``running``,
``combined``) use time-based (seconds) intentional motion and a
larger shake multiplier for walking/running.

Rendering supports rolling-shutter-like readout: each row band is
sampled at a pose interpolated between frame ``i`` and ``i+1`` by
its fractional row position. Motion blur / low-light noise are
post-render (``synthetic.degradations``). ``valid_mask`` marks
pixels sampled from inside the canvas (the colour render itself
replicates border pixels, as in v1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from synthetic.degradations import apply_low_light_noise, apply_motion_blur
from synthetic.gyro import GyroConfig, simulate_gyro
from synthetic.schema import Sample, intrinsics, motion_gt_from_poses

CANVAS_W, CANVAS_H = 1280, 720
FRAME_W, FRAME_H = 320, 240
FPS = 30
N_FRAMES = 60

LEGACY_SCENARIOS = ("pan_shake", "rotation_shake", "zoom_pan", "low_texture")
SCENARIOS = LEGACY_SCENARIOS + ("pan", "rotation", "walking", "running", "combined")


@dataclass(frozen=True)
class GeneratorConfig:
    """All generator hyperparameters (mirrors configs/synthetic_dataset.json)."""

    frame_width: int = FRAME_W
    frame_height: int = FRAME_H
    canvas_width: int = CANVAS_W
    canvas_height: int = CANVAS_H
    n_frames: int = N_FRAMES
    fps: float = float(FPS)
    fov_deg: float = 60.0
    rolling_shutter_band_rows: int = 8
    blur_max_kernel: int = 15
    gyro: GyroConfig = field(default_factory=GyroConfig)
    simulate_gyro: bool = True

    def __post_init__(self) -> None:
        if self.frame_width > self.canvas_width or self.frame_height > self.canvas_height:
            raise ValueError("frame must fit inside canvas")
        if self.n_frames < 2:
            raise ValueError("n_frames must be >= 2")


@dataclass(frozen=True)
class ClipSpec:
    """One clip to generate; ``source_id`` drives the by-source split."""

    clip_id: str
    source_id: str
    scenario: str
    seed: int
    canvas_seed: int
    fps: float | None = None
    low_texture: bool = False
    motion_blur: bool = False
    low_light: bool = False
    rolling_shutter: bool = False

    @property
    def degradation_flags(self) -> dict:
        return {
            "motion_blur": self.motion_blur,
            "low_light": self.low_light,
            "rolling_shutter": self.rolling_shutter,
            "low_texture": self.low_texture,
        }


def make_canvas(
    seed: int,
    low_texture: bool = False,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> np.ndarray:
    """Random-rectangle canvas (v1-identical draws at default size)."""
    rng = np.random.default_rng(seed)
    if low_texture:
        canvas = np.full((canvas_h, canvas_w, 3), 128, dtype=np.uint8)
        gradient = np.linspace(110, 145, canvas_w, dtype=np.uint8)
        canvas[:, :] = gradient[None, :, None]
        return canvas
    canvas = np.full((canvas_h, canvas_w, 3), 40, dtype=np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, canvas_w)), int(rng.integers(0, canvas_h))
        w, h = int(rng.integers(8, 90)), int(rng.integers(8, 90))
        color = tuple(int(c) for c in rng.integers(60, 256, size=3))
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
        elif kind == 1:
            cv2.circle(canvas, (x, y), max(w, h) // 2, color, -1)
        else:
            cv2.fillPoly(
                canvas,
                [np.array([[x, y], [x + w, y + h // 2], [x + w // 3, y + h]])],
                color,
            )
    for _ in range(3000):
        x, y = int(rng.integers(0, canvas_w)), int(rng.integers(0, canvas_h))
        cv2.circle(canvas, (x, y), 2, tuple(int(c) for c in rng.integers(0, 256, 3)), -1)
    return canvas


def _intentional(
    scenario: str, n_frames: int, fps: float, canvas_w: int, canvas_h: int
) -> tuple[np.ndarray, float]:
    """Deterministic intentional pose component + shake multiplier.

    No RNG draws here, so legacy shake draws stay v1-identical.
    """
    t_frames = np.arange(n_frames, dtype=np.float64)
    t_sec = t_frames / fps
    duration = max(t_sec[-1], 1.0 / fps)
    cx = np.full(n_frames, canvas_w / 2)
    cy = np.full(n_frames, canvas_h / 2)
    theta = np.zeros(n_frames)
    scale = np.ones(n_frames)
    mult = 1.0
    if scenario == "pan_shake":
        cx += np.linspace(-180, 180, n_frames)
        cy += 25 * np.sin(2 * np.pi * t_frames / n_frames)
    elif scenario == "rotation_shake":
        cx += 40 * np.sin(2 * np.pi * t_frames / 45)
        cy += 30 * np.cos(2 * np.pi * t_frames / 50)
    elif scenario == "zoom_pan":
        cx += np.linspace(-120, 120, n_frames)
        cy += np.linspace(-40, 40, n_frames)
        scale = np.linspace(1.15, 0.85, n_frames)
    elif scenario == "low_texture":
        cx += np.linspace(-60, 60, n_frames)
    elif scenario == "pan":
        cx += np.linspace(-180, 180, n_frames)
        mult = 0.5
    elif scenario == "rotation":
        theta = np.linspace(0.0, 0.35, n_frames)
        cx += 30 * np.sin(2 * np.pi * t_sec / (duration / 2))
        mult = 0.7
    elif scenario in ("walking", "running"):
        step_hz, bob, sway, roll = (
            (2.0, 14.0, 6.0, 0.02) if scenario == "walking"
            else (3.0, 26.0, 10.0, 0.035)
        )
        cx += np.linspace(-120, 120, n_frames) \
            + sway * np.sin(2 * np.pi * (step_hz / 2) * t_sec)
        cy += bob * np.sin(2 * np.pi * step_hz * t_sec)
        theta = roll * np.sin(2 * np.pi * (step_hz / 2) * t_sec + 0.7)
        mult = 1.4 if scenario == "walking" else 2.0
    elif scenario == "combined":
        cx += np.linspace(-160, 160, n_frames) + 30 * np.sin(2 * np.pi * t_sec / 8)
        cy += 40 * np.sin(2 * np.pi * t_sec / 10)
        theta = np.linspace(0.0, 0.25, n_frames) + 0.03 * np.sin(2 * np.pi * t_sec / 6)
        scale = np.linspace(1.1, 0.9, n_frames)
        mult = 1.2
    else:
        raise ValueError(f"unknown scenario: {scenario}")
    return np.column_stack([cx, cy, theta, scale]), mult


def camera_poses(
    scenario: str,
    seed: int,
    n_frames: int = N_FRAMES,
    fps: float = float(FPS),
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> np.ndarray:
    """Per-frame ``[cx, cy, theta, scale]``: intentional * shake.

    Shake RNG draw order is v1-identical for legacy scenarios.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames, dtype=np.float64)
    poses, mult = _intentional(scenario, n_frames, fps, canvas_w, canvas_h)
    cx, cy, theta, scale = (poses[:, j].copy() for j in range(4))

    def shake(amp: float) -> np.ndarray:
        s = amp * np.sin(2 * np.pi * t / 7 + rng.uniform(0, 6.28))
        s += 0.6 * amp * np.sin(2 * np.pi * t / 3.1 + rng.uniform(0, 6.28))
        noise = np.convolve(rng.normal(0, 1, n_frames), np.ones(3) / 3, mode="same")
        return mult * (s + 0.4 * amp * noise / (np.std(noise) + 1e-9))

    cx = cx + shake(6.0)
    cy = cy + shake(5.0)
    theta = theta + shake(0.035)
    if scenario == "rotation_shake":
        theta = theta + shake(0.02)
    return np.column_stack([cx, cy, theta, scale])


def _warp_pose(
    canvas: np.ndarray,
    pose: np.ndarray,
    frame_w: int,
    frame_h: int,
    border_mode: int,
) -> np.ndarray:
    centre = np.array([frame_w / 2, frame_h / 2])
    cx, cy, theta, scale = (float(v) for v in pose)
    c, s = np.cos(theta) * scale, np.sin(theta) * scale
    rot = np.array([[c, -s], [s, c]])
    cam = np.array([cx, cy])
    m = np.hstack([rot, (cam - rot @ centre).reshape(2, 1)])
    return cv2.warpAffine(
        canvas, m, (frame_w, frame_h),
        flags=cv2.WARP_INVERSE_MAP, borderMode=border_mode,
    )


def render_frames(
    canvas: np.ndarray,
    poses: np.ndarray,
    frame_w: int = FRAME_W,
    frame_h: int = FRAME_H,
    rolling_shutter: bool = False,
    band_rows: int = 8,
    compute_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Render HWC frames (+ optional valid mask) from poses.

    With ``rolling_shutter``, each band of ``band_rows`` rows uses a
    pose interpolated toward the next frame by its fractional row
    position (row-band approximation of per-row readout).
    """
    poses = np.asarray(poses, dtype=np.float64)
    ones = (
        np.ones(canvas.shape[:2], dtype=np.float32)
        if compute_mask else None
    )
    frames = np.empty((len(poses), frame_h, frame_w, 3), dtype=np.uint8)
    mask = (
        np.empty((len(poses), frame_h, frame_w), dtype=bool)
        if compute_mask else None
    )
    for i, pose in enumerate(poses):
        if not rolling_shutter:
            frames[i] = _warp_pose(
                canvas, pose, frame_w, frame_h, cv2.BORDER_REPLICATE)
            if compute_mask:
                m = _warp_pose(
                    ones, pose, frame_w, frame_h, cv2.BORDER_CONSTANT)
                mask[i] = m > 0.5
            continue
        nxt = poses[i + 1] if i + 1 < len(poses) else pose
        for r0 in range(0, frame_h, band_rows):
            r1 = min(r0 + band_rows, frame_h)
            frac = ((r0 + r1 - 1) / 2.0) / frame_h
            band_pose = (1.0 - frac) * pose + frac * nxt
            frames[i, r0:r1] = _warp_pose(
                canvas, band_pose, frame_w, frame_h,
                cv2.BORDER_REPLICATE)[r0:r1]
            if compute_mask:
                m = _warp_pose(
                    ones, band_pose, frame_w, frame_h,
                    cv2.BORDER_CONSTANT)
                mask[i, r0:r1] = m[r0:r1] > 0.5
    return frames, mask


def render_clip(
    canvas: np.ndarray,
    poses: np.ndarray,
    output_path,
    fps: int = FPS,
    frame_w: int = FRAME_W,
    frame_h: int = FRAME_H,
) -> None:
    """Legacy v1 writer: poses -> mp4 (no degradations)."""
    frames, _ = render_frames(
        canvas, poses, frame_w, frame_h, compute_mask=False)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (frame_w, frame_h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open output video for writing: {output_path}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def _frame_confidence(
    poses: np.ndarray, spec: ClipSpec, max_kernel: int
) -> np.ndarray:
    conf = np.ones(len(poses), dtype=np.float64)
    if spec.motion_blur:
        disp = np.zeros(len(poses))
        disp[1:] = np.hypot(*np.diff(poses[:, :2], axis=0).T)
        disp[0] = disp[1] if len(disp) > 1 else 0.0
        conf -= 0.4 * np.clip(disp / 30.0, 0.0, 1.0)
    if spec.low_light:
        conf -= 0.35
    if spec.rolling_shutter:
        conf -= 0.10
    return np.clip(conf, 0.05, 1.0)


def generate_sample(
    spec: ClipSpec, config: GeneratorConfig | None = None
) -> Sample:
    """Generate one schema-conformant sample from a spec + config."""
    cfg = config or GeneratorConfig()
    fps = float(spec.fps) if spec.fps is not None else cfg.fps
    canvas = make_canvas(
        spec.canvas_seed, low_texture=spec.low_texture,
        canvas_w=cfg.canvas_width, canvas_h=cfg.canvas_height,
    )
    poses = camera_poses(
        spec.scenario, spec.seed, n_frames=cfg.n_frames, fps=fps,
        canvas_w=cfg.canvas_width, canvas_h=cfg.canvas_height,
    )
    frames_hwc, mask = render_frames(
        canvas, poses, cfg.frame_width, cfg.frame_height,
        rolling_shutter=spec.rolling_shutter,
        band_rows=cfg.rolling_shutter_band_rows, compute_mask=True,
    )
    if spec.motion_blur:
        frames_hwc = apply_motion_blur(
            frames_hwc, poses, max_kernel=cfg.blur_max_kernel)
    if spec.low_light:
        frames_hwc = apply_low_light_noise(frames_hwc, seed=spec.seed + 999)

    timestamps = np.arange(cfg.n_frames, dtype=np.float64) / fps
    k = intrinsics(cfg.frame_width, cfg.frame_height, cfg.fov_deg)
    gyro = (
        simulate_gyro(poses, timestamps, k[0, 0], k[1, 1],
                      seed=spec.seed + 555, config=cfg.gyro)
        if cfg.simulate_gyro
        else np.empty((0, 4), dtype=np.float64)
    )
    sample = Sample(
        frames=np.transpose(frames_hwc, (0, 3, 1, 2)),
        gyro=gyro,
        motion_gt=motion_gt_from_poses(poses, cfg.frame_width, cfg.frame_height),
        confidence=_frame_confidence(poses, spec, cfg.blur_max_kernel),
        valid_mask=mask,
        timestamps=timestamps,
        intrinsics=k,
        source_id=spec.source_id,
        clip_id=spec.clip_id,
        scenario=spec.scenario,
        fps=fps,
        seed=spec.seed,
        canvas_seed=spec.canvas_seed,
        degradations=spec.degradation_flags,
    )
    return sample
