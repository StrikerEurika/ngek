"""Generate the Phase-2 synthetic dataset (schema samples + splits).

Usage (from repo root):
    uv run python scripts/generate_synthetic_dataset.py \
        --config configs/synthetic_dataset.json \
        --output-dir outputs/synthetic_v2

Writes per-split ``.npz`` samples (frames/gyro/motion_gt/confidence/
valid_mask/timestamps), legacy ``.mp4``/``.poses.csv``/``.gyro.csv``
sidecars, ``manifest.jsonl``, and ``dataset.json``. Splits are by
source canvas (see ``synthetic.splits``), never by frame.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synthetic.dataset import build_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate Phase-2 synthetic dataset v2")
    parser.add_argument("--config", default="configs/synthetic_dataset.json")
    parser.add_argument("--output-dir", default="outputs/synthetic_v2")
    parser.add_argument("--seed", type=int, default=None,
                        help="override config seed")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        raw = json.load(f)
    rows = build_dataset(raw, args.output_dir, seed_override=args.seed)
    print(f"Wrote {len(rows)} clips to {args.output_dir} "
          f"(see manifest.jsonl / dataset.json)")


if __name__ == "__main__":
    main()
