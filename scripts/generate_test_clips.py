"""Generate deterministic synthetic test clips with known camera motion.

A large textured canvas is "filmed" by a virtual camera window whose
pose per frame is intentional motion (smooth pan/zoom) composed with
high-frequency shake: ``pose = intentional * shake``. This mirrors
the synthetic-shake design in the research brief (Phase 2) at small
scale, and gives reproducible varied clips -- including a
low-texture failure case -- without needing external footage.

Usage (from repo root):
    uv run python scripts/generate_test_clips.py --output-dir outputs/test_clips

Each clip ``<name>.mp4`` is accompanied by ``<name>.poses.csv`` with
columns ``frame,cx,cy,theta_rad,scale`` (virtual camera centre in
canvas pixels, camera roll, and zoom factor per frame).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

CANVAS_W, CANVAS_H = 1280, 720
FRAME_W, FRAME_H = 320, 240
FPS = 30
N_FRAMES = 60


def make_canvas(seed: int, low_texture: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if low_texture:
        canvas = np.full((CANVAS_H, CANVAS_W, 3), 128, dtype=np.uint8)
        gradient = np.linspace(110, 145, CANVAS_W, dtype=np.uint8)
        canvas[:, :] = gradient[None, :, None]
        return canvas
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 40, dtype=np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, CANVAS_W)), int(rng.integers(0, CANVAS_H))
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
    for _ in range(3000):  # fine speckle so ORB has plenty to track
        x, y = int(rng.integers(0, CANVAS_W)), int(rng.integers(0, CANVAS_H))
        cv2.circle(canvas, (x, y), 2, tuple(int(c) for c in rng.integers(0, 256, 3)), -1)
    return canvas


def camera_poses(scenario: str, seed: int) -> np.ndarray:
    """Per-frame ``[cx, cy, theta, scale]``: intentional * shake."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_FRAMES, dtype=np.float64)
    cx = np.full(N_FRAMES, CANVAS_W / 2)
    cy = np.full(N_FRAMES, CANVAS_H / 2)
    theta = np.zeros(N_FRAMES)
    scale = np.ones(N_FRAMES)
    if scenario == "pan_shake":
        cx += np.linspace(-180, 180, N_FRAMES)
        cy += 25 * np.sin(2 * np.pi * t / N_FRAMES)
    elif scenario == "rotation_shake":
        cx += 40 * np.sin(2 * np.pi * t / 45)
        cy += 30 * np.cos(2 * np.pi * t / 50)
    elif scenario == "zoom_pan":
        cx += np.linspace(-120, 120, N_FRAMES)
        cy += np.linspace(-40, 40, N_FRAMES)
        scale = np.linspace(1.15, 0.85, N_FRAMES)
    elif scenario == "low_texture":
        cx += np.linspace(-60, 60, N_FRAMES)
    else:
        raise ValueError(f"unknown scenario: {scenario}")

    # High-frequency shake: two sinusoids + smoothed noise, per axis.
    def shake(amp: float) -> np.ndarray:
        s = amp * np.sin(2 * np.pi * t / 7 + rng.uniform(0, 6.28))
        s += 0.6 * amp * np.sin(2 * np.pi * t / 3.1 + rng.uniform(0, 6.28))
        noise = np.convolve(rng.normal(0, 1, N_FRAMES), np.ones(3) / 3, mode="same")
        return s + 0.4 * amp * noise / (np.std(noise) + 1e-9)

    cx = cx + shake(6.0)
    cy = cy + shake(5.0)
    theta = theta + shake(0.035)
    if scenario == "rotation_shake":
        theta = theta + shake(0.02)
    return np.column_stack([cx, cy, theta, scale])


def render_clip(canvas: np.ndarray, poses: np.ndarray, output_path: Path) -> None:
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (FRAME_W, FRAME_H)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open output video for writing: {output_path}")
    centre = np.array([FRAME_W / 2, FRAME_H / 2])
    for cx, cy, theta, scale in poses:
        # dst pixel p -> canvas q = R(theta) * scale * (p - centre) + cam_centre
        # (this is an inverse map, hence WARP_INVERSE_MAP below)
        c, s = np.cos(theta) * scale, np.sin(theta) * scale
        rot = np.array([[c, -s], [s, c]])
        cam = np.array([cx, cy])
        m = np.hstack([rot, (cam - rot @ centre).reshape(2, 1)])
        frame = cv2.warpAffine(
            canvas, m, (FRAME_W, FRAME_H), flags=cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        writer.write(frame)
    writer.release()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic stabilization test clips")
    parser.add_argument("--output-dir", default="outputs/test_clips")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = ["pan_shake", "rotation_shake", "zoom_pan", "low_texture"]
    for i, name in enumerate(scenarios):
        canvas = make_canvas(args.seed + i, low_texture=(name == "low_texture"))
        poses = camera_poses(name, args.seed + 100 + i)
        video_path = out_dir / f"{name}.mp4"
        render_clip(canvas, poses, video_path)
        with open(out_dir / f"{name}.poses.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "cx", "cy", "theta_rad", "scale"])
            writer.writerows(
                [i, *(float(v) for v in row)] for i, row in enumerate(poses)
            )
        print(f"Wrote {video_path} ({N_FRAMES} frames @ {FPS} fps)")


if __name__ == "__main__":
    main()
