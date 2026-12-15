"""Evaluate a stabilized video against its original (Milestone 1).

Re-estimates inter-frame motion in both videos with the same B1
estimator used for stabilization -- so residual-motion numbers are
relative to that estimator, not ground truth -- and reports:

- residual inter-frame motion before/after (mean |tx|, |ty|,
  |theta|, and % reduction),
- intentional-motion preservation proxy: mean tx/ty before vs after,
- dimensions/fps/frame counts (crop effect),
- low-confidence frame counts.

Also writes a side-by-side comparison video and a cumulative
trajectory plot (original vs stabilized), drawn with OpenCV.

Usage (from repo root):
    uv run python scripts/evaluate_stabilization.py \
        --original outputs/test_clips/pan_shake.mp4 \
        --stabilized outputs/test_clips/pan_shake.stabilized.mp4 \
        --out-dir outputs/eval/pan_shake
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from motion.transforms import matrix_to_similarity
from stabilization.offline import OfflineStabilizer
from stabilization.trajectory import accumulate_trajectory, trajectory_to_params


def read_video(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"empty video: {path}")
    return frames, fps


def motion_stats(
    frames: list[np.ndarray], estimator: OfflineStabilizer
) -> tuple[dict, np.ndarray, int]:
    """Inter-frame params (N-1,4), cumulative trajectory params, low-conf count."""
    params, low_conf = [], 0
    prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    inter = [np.eye(2, 3)]
    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        est = estimator.estimate_motion(prev, gray)
        inter.append(est.transform)
        low_conf += int(est.low_confidence)
        params.append(matrix_to_similarity(est.transform))
        prev = gray
    arr = np.array(params) if params else np.zeros((0, 4))
    traj = trajectory_to_params(accumulate_trajectory(np.array(inter)))
    stats = {
        "mean_abs_tx_px": float(np.mean(np.abs(arr[:, 0]))) if len(arr) else 0.0,
        "mean_abs_ty_px": float(np.mean(np.abs(arr[:, 1]))) if len(arr) else 0.0,
        "mean_abs_theta_deg": float(np.degrees(np.mean(np.abs(arr[:, 2])))) if len(arr) else 0.0,
        "mean_tx_px": float(np.mean(arr[:, 0])) if len(arr) else 0.0,
        "mean_ty_px": float(np.mean(arr[:, 1])) if len(arr) else 0.0,
        "p95_displacement_px": float(np.percentile(np.hypot(arr[:, 0], arr[:, 1]), 95))
        if len(arr)
        else 0.0,
        "low_confidence_frames": low_conf,
    }
    return stats, traj, low_conf


def reduction(before: float, after: float) -> float:
    return float((before - after) / before * 100) if before > 0 else 0.0


def draw_trajectory_plot(
    orig_traj: np.ndarray, stab_traj: np.ndarray, path: Path
) -> None:
    width, height, margin = 960, 540, 60
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.line(img, (margin, height // 2), (width - margin, height // 2), (200, 200, 200), 1)
    cv2.line(img, (margin, 0), (margin, height), (200, 200, 200), 1)

    def to_px(traj: np.ndarray) -> np.ndarray:
        xy = traj[:, :2].copy()
        xy[:, 1] = -xy[:, 1]  # image y down -> plot y up
        span = np.abs(xy).max()
        scale = min(width, height) / 2 - margin - 10
        factor = scale / span if span > 1e-9 else 0.0
        centre = np.array([margin + 50, height // 2])
        return (centre + xy * factor).astype(np.int32)

    for traj, color, label in (
        (orig_traj, (0, 0, 255), "original"),
        (stab_traj, (0, 160, 0), "stabilized"),
    ):
        pts = to_px(traj).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, color, 2)
        cv2.putText(img, label, (margin + 10, 30 + 25 * (color == (0, 160, 0))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(img, "cumulative trajectory tx,ty (shared scale)", (margin + 10, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"cannot write plot: {path}")


def write_side_by_side(
    orig: list[np.ndarray], stab: list[np.ndarray], fps: float, path: Path
) -> None:
    height, w_orig = orig[0].shape[:2]
    w_stab = max(1, round(stab[0].shape[1] * height / stab[0].shape[0]))
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_orig + w_stab, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open output video for writing: {path}")
    for a, b in zip(orig, stab):
        b_resized = cv2.resize(b, (w_stab, height))
        combo = np.hstack([a, b_resized])
        cv2.putText(combo, "ORIGINAL", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(combo, "STABILIZED", (w_orig + 10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 160, 0), 2)
        writer.write(combo)
    writer.release()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a stabilized video vs original")
    parser.add_argument("--original", required=True)
    parser.add_argument("--stabilized", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_frames, orig_fps = read_video(Path(args.original))
    stab_frames, stab_fps = read_video(Path(args.stabilized))
    estimator = OfflineStabilizer()

    orig_stats, orig_traj, _ = motion_stats(orig_frames, estimator)
    stab_stats, stab_traj, _ = motion_stats(stab_frames, estimator)
    metrics = {
        "original": {
            "frames": len(orig_frames), "fps": orig_fps,
            "width": orig_frames[0].shape[1], "height": orig_frames[0].shape[0],
            **orig_stats,
        },
        "stabilized": {
            "frames": len(stab_frames), "fps": stab_fps,
            "width": stab_frames[0].shape[1], "height": stab_frames[0].shape[0],
            **stab_stats,
        },
        "crop_ratio_retained_area": (
            stab_frames[0].shape[1] * stab_frames[0].shape[0]
        ) / (orig_frames[0].shape[1] * orig_frames[0].shape[0]),
        "residual_reduction_pct": {
            "tx": reduction(orig_stats["mean_abs_tx_px"], stab_stats["mean_abs_tx_px"]),
            "ty": reduction(orig_stats["mean_abs_ty_px"], stab_stats["mean_abs_ty_px"]),
            "theta": reduction(
                orig_stats["mean_abs_theta_deg"], stab_stats["mean_abs_theta_deg"]
            ),
            "p95_displacement": reduction(
                orig_stats["p95_displacement_px"], stab_stats["p95_displacement_px"]
            ),
        },
        "note": "Residual motion re-estimated with the same B1 ORB+RANSAC estimator "
                "used for stabilization; intentional-motion preservation is the "
                "mean inter-frame tx/ty before vs after.",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    draw_trajectory_plot(orig_traj, stab_traj, out_dir / "trajectory.png")
    write_side_by_side(orig_frames, stab_frames, orig_fps, out_dir / "side_by_side.mp4")

    print(f"original   {orig_stats}")
    print(f"stabilized {stab_stats}")
    print(f"reduction %: {metrics['residual_reduction_pct']}")
    print(f"Wrote {out_dir}/metrics.json, trajectory.png, side_by_side.mp4")


if __name__ == "__main__":
    main()
