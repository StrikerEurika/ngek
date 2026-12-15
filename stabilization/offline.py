"""Offline video stabilizer (Baseline B1): ORB matching + RANSAC.

Pipeline: read the input twice (the video is never held in memory).
Pass 1 estimates a similarity transform per frame pair and stores
only the transforms, per-frame timestamps (``CAP_PROP_POS_MSEC``),
and confidence diagnostics. Pass 2 warps each frame by the
compensation transform (see ``stabilization.trajectory``) and crops
a symmetric border large enough to exclude invalid warp regions.

Failure handling: a frame pair with too few matches/inliers (blank
or low-texture frames, heavy blur) yields an identity transform
flagged ``low_confidence`` instead of raising; the affected frame
indices are reported in the result/diagnostics so failures are
visible rather than silent.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2
import numpy as np

from motion.transforms import from_homogeneous, matrix_to_similarity, to_homogeneous
from stabilization.trajectory import (
    accumulate_trajectory,
    compensation_transforms,
    required_crop_margins,
    smooth_trajectory,
)

_BORDER_MODES = {
    "replicate": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT,
    "constant": cv2.BORDER_CONSTANT,
}


@dataclass
class StabilizerConfig:
    smoothing_radius: int = 15
    max_features: int = 2000
    max_matches: int = 500
    min_matches: int = 12
    min_inliers: int = 8
    min_inlier_ratio: float = 0.3
    max_crop_fraction: float = 0.2
    border_mode: str = "replicate"

    def __post_init__(self) -> None:
        if self.smoothing_radius < 0:
            raise ValueError("smoothing_radius must be >= 0")
        if self.min_matches < 3 or self.min_inliers < 3:
            raise ValueError("min_matches/min_inliers must be >= 3")
        if not 0.0 < self.min_inlier_ratio <= 1.0:
            raise ValueError("min_inlier_ratio must be in (0, 1]")
        if not 0.0 < self.max_crop_fraction < 0.5:
            raise ValueError("max_crop_fraction must be in (0, 0.5)")
        if self.border_mode not in _BORDER_MODES:
            raise ValueError(f"border_mode must be one of {sorted(_BORDER_MODES)}")

    @classmethod
    def from_dict(cls, data: dict) -> StabilizerConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> StabilizerConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class MotionEstimate:
    """Inter-frame similarity (2x3) mapping prev-frame px -> curr-frame px."""

    transform: np.ndarray
    confidence: float
    n_matches: int
    n_inliers: int
    low_confidence: bool
    reason: str = ""


@dataclass
class StabilizeResult:
    output_path: Path
    fps: float
    frame_count: int
    input_width: int
    input_height: int
    output_width: int
    output_height: int
    crop_margin_x: int
    crop_margin_y: int
    low_confidence_frames: int
    mean_confidence: float
    config: StabilizerConfig


class OfflineStabilizer:
    def __init__(
        self,
        config: StabilizerConfig | None = None,
        *,
        smoothing_radius: int | None = None,
        max_features: int | None = None,
    ):
        cfg = config or StabilizerConfig()
        overrides = {
            k: v
            for k, v in (("smoothing_radius", smoothing_radius), ("max_features", max_features))
            if v is not None
        }
        self.config = StabilizerConfig.from_dict({**asdict(cfg), **overrides})
        self.detector = cv2.ORB_create(nfeatures=self.config.max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def estimate_motion(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> MotionEstimate:
        """Estimate prev->curr similarity with RANSAC; identity on failure."""
        cfg = self.config

        def fail(reason: str, n_matches: int = 0, n_inliers: int = 0) -> MotionEstimate:
            conf = n_inliers / n_matches if n_matches else 0.0
            return MotionEstimate(
                np.eye(2, 3, dtype=np.float64), conf, n_matches, n_inliers, True, reason
            )

        kp1, des1 = self.detector.detectAndCompute(prev_gray, None)
        kp2, des2 = self.detector.detectAndCompute(curr_gray, None)
        if des1 is None or des2 is None or len(kp1) < cfg.min_matches or len(kp2) < cfg.min_matches:
            return fail("too few keypoints")
        matches = self.matcher.match(des1, des2)
        if len(matches) < cfg.min_matches:
            return fail("too few matches", n_matches=len(matches))
        matches = sorted(matches, key=lambda m: m.distance)[: cfg.max_matches]
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        mat, inliers = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC)
        if mat is None or inliers is None:
            return fail("RANSAC failed", n_matches=len(matches))
        n_inliers = int(np.count_nonzero(inliers))
        ratio = n_inliers / len(matches)
        if n_inliers < cfg.min_inliers or ratio < cfg.min_inlier_ratio:
            return fail(
                f"low inlier support ({n_inliers}/{len(matches)})",
                n_matches=len(matches),
                n_inliers=n_inliers,
            )
        return MotionEstimate(
            mat.astype(np.float64), ratio, len(matches), n_inliers, False, ""
        )

    def _first_pass(self, cap: cv2.VideoCapture) -> tuple[list[MotionEstimate], list[float]]:
        estimates: list[MotionEstimate] = [
            MotionEstimate(np.eye(2, 3, dtype=np.float64), 1.0, 0, 0, False, "first frame")
        ]
        timestamps_ms: list[float] = []
        prev_gray = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamps_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                estimates.append(self.estimate_motion(prev_gray, gray))
            prev_gray = gray
        return estimates, timestamps_ms

    def stabilize(
        self,
        input_path: str | Path,
        output_path: str | Path,
        diagnostics_path: str | Path | None = None,
    ) -> StabilizeResult:
        input_path, output_path = Path(input_path), Path(output_path)
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {input_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        estimates, timestamps_ms = self._first_pass(cap)
        cap.release()
        if len(timestamps_ms) == 0:
            raise RuntimeError(f"empty video: {input_path}")

        interframe = np.array([e.transform for e in estimates], dtype=np.float64)
        traj = accumulate_trajectory(interframe)
        smoothed = smooth_trajectory(traj, self.config.smoothing_radius)
        warps = compensation_transforms(traj, smoothed)
        margin_x, margin_y = required_crop_margins(
            warps, width, height, self.config.max_crop_fraction
        )
        out_w, out_h = width - 2 * margin_x, height - 2 * margin_y

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h)
        )
        if not writer.isOpened():
            raise RuntimeError(f"cannot open output video for writing: {output_path}")
        border = _BORDER_MODES[self.config.border_mode]
        cap = cv2.VideoCapture(str(input_path))
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mat = from_homogeneous(warps[index])
            warped = cv2.warpAffine(
                frame, mat, (width, height), borderMode=border, borderValue=0
            )
            writer.write(warped[margin_y : height - margin_y, margin_x : width - margin_x])
            index += 1
        cap.release()
        writer.release()
        if index != len(warps):
            raise RuntimeError(f"frame count changed between passes ({len(warps)} -> {index})")

        low_conf = [i for i, e in enumerate(estimates) if e.low_confidence]
        result = StabilizeResult(
            output_path=output_path,
            fps=fps,
            frame_count=len(warps),
            input_width=width,
            input_height=height,
            output_width=out_w,
            output_height=out_h,
            crop_margin_x=margin_x,
            crop_margin_y=margin_y,
            low_confidence_frames=len(low_conf),
            mean_confidence=float(np.mean([e.confidence for e in estimates[1:]]))
            if len(estimates) > 1
            else 1.0,
            config=self.config,
        )
        if diagnostics_path is not None:
            self._write_diagnostics(
                Path(diagnostics_path), result, estimates, timestamps_ms, traj
            )
        return result

    @staticmethod
    def _write_diagnostics(
        path: Path,
        result: StabilizeResult,
        estimates: list[MotionEstimate],
        timestamps_ms: list[float],
        traj: np.ndarray,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        traj_params = np.array([matrix_to_similarity(m) for m in traj])
        payload = {
            "input": {
                "fps": result.fps,
                "frame_count": result.frame_count,
                "width": result.input_width,
                "height": result.input_height,
            },
            "output": {
                "width": result.output_width,
                "height": result.output_height,
                "crop_margin_x": result.crop_margin_x,
                "crop_margin_y": result.crop_margin_y,
                "crop_ratio_retained_area": (
                    result.output_width * result.output_height
                )
                / (result.input_width * result.input_height),
            },
            "config": asdict(result.config),
            "low_confidence_frame_indices": [
                i for i, e in enumerate(estimates) if e.low_confidence
            ],
            "mean_confidence": result.mean_confidence,
            "timestamps_ms": timestamps_ms,
            "interframe": [
                {
                    "frame": i,
                    "confidence": e.confidence,
                    "n_matches": e.n_matches,
                    "n_inliers": e.n_inliers,
                    "low_confidence": e.low_confidence,
                    "reason": e.reason,
                    "params_tx_ty_theta_log_scale": matrix_to_similarity(
                        to_homogeneous(e.transform)
                    ).tolist(),
                }
                for i, e in enumerate(estimates)
            ],
            "cumulative_trajectory_params": traj_params.tolist(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
