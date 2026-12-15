"""CLI for offline stabilization (Baseline B1).

Run from the repository root:
    uv run python scripts/stabilize_video.py --input in.mp4 --output out.mp4
    uv run python scripts/stabilize_video.py --input in.mp4 --output out.mp4 \
        --config configs/offline_stabilizer.json --diagnostics out.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stabilization.offline import OfflineStabilizer, StabilizerConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stabilize a video offline")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", help="JSON config (default: built-in defaults)")
    parser.add_argument("--diagnostics", help="optional JSON diagnostics output path")
    parser.add_argument("--radius", type=int, help="override smoothing radius")
    args = parser.parse_args(argv)

    config = StabilizerConfig.from_json(args.config) if args.config else None
    stab = OfflineStabilizer(config, smoothing_radius=args.radius)
    res = stab.stabilize(args.input, args.output, diagnostics_path=args.diagnostics)
    print(
        f"Wrote {res.output_path} ({res.frame_count} frames @ {res.fps:.2f} fps, "
        f"{res.input_width}x{res.input_height} -> {res.output_width}x{res.output_height}, "
        f"low-confidence frames: {res.low_confidence_frames})"
    )


if __name__ == "__main__":
    main()
