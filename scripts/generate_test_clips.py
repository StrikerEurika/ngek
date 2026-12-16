"""Generate deterministic synthetic test clips with known camera motion.

Thin Phase-1 CLI over ``synthetic.generator`` (the Phase-2 generator
generalised this code; legacy scenarios/parameters are preserved
exactly, so output clips match the Milestone-1 documentation).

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

from synthetic.generator import (
    FPS,
    N_FRAMES,
    camera_poses,
    make_canvas,
    render_clip,
)

__all__ = ["camera_poses", "make_canvas", "render_clip"]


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
