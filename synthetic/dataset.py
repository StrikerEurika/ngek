"""Dataset build: specs -> schema samples + splits + manifest.

Layout written under the output directory::

    <split>/<clip_id>.npz        schema sample (see synthetic.schema)
    <split>/<clip_id>.mp4        same frames, for B1/evaluation tools
    <split>/<clip_id>.poses.csv  legacy virtual-camera poses
    <split>/<clip_id>.gyro.csv   [t_sec,gx,gy,gz] (empty -> header only)
    manifest.jsonl               one JSON row per clip
    dataset.json                 effective config + split counts

Splits are assigned by ``source_id`` *before* generation
(``synthetic.splits``), so no source can appear in two splits.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from synthetic.generator import (
    ClipSpec,
    GeneratorConfig,
    camera_poses,
    generate_sample,
)
from synthetic.gyro import GyroConfig
from synthetic.schema import Sample, sample_to_dict, save_sample
from synthetic.splits import assign_splits


def config_from_dict(raw: dict) -> tuple[GeneratorConfig, dict]:
    """Parse the JSON dataset config into (generator config, build meta)."""
    gyro_raw = raw.get("gyro", {})
    gen = GeneratorConfig(
        frame_width=int(raw.get("frame_width", 320)),
        frame_height=int(raw.get("frame_height", 240)),
        canvas_width=int(raw.get("canvas_width", 1280)),
        canvas_height=int(raw.get("canvas_height", 720)),
        n_frames=int(raw.get("n_frames", 60)),
        fps=float(raw.get("fps", 30)),
        fov_deg=float(raw.get("fov_deg", 60.0)),
        rolling_shutter_band_rows=int(raw.get("rolling_shutter_band_rows", 8)),
        blur_max_kernel=int(raw.get("blur_max_kernel", 15)),
        gyro=GyroConfig(
            rate_hz=float(gyro_raw.get("rate_hz", 200.0)),
            bias_std_rad_s=float(gyro_raw.get("bias_std_rad_s", 0.01)),
            noise_std_rad_s=float(gyro_raw.get("noise_std_rad_s", 0.005)),
            time_offset_std_sec=float(gyro_raw.get("time_offset_std_sec", 0.005)),
            drop_rate=float(gyro_raw.get("drop_rate", 0.02)),
            burst_drop_prob=float(gyro_raw.get("burst_drop_prob", 0.3)),
            burst_drop_max_sec=float(gyro_raw.get("burst_drop_max_sec", 0.15)),
        ),
        simulate_gyro=bool(gyro_raw.get("enabled", True)),
    )
    meta = {
        "seed": int(raw.get("seed", 0)),
        "n_sources": int(raw.get("n_sources", 10)),
        "scenarios_per_source": int(raw.get("scenarios_per_source", 2)),
        "scenarios": list(raw.get("scenarios", [])),
        "fps_choices": [float(f) for f in raw.get("fps_choices", [raw.get("fps", 30)])],
        "low_texture_source_fraction": float(raw.get("low_texture_source_fraction", 0.1)),
        "degradation_probs": {
            k: float(v) for k, v in raw.get("degradation_probs", {}).items()
        },
        "split_seed": int(raw.get("split", {}).get("seed", 123)),
        "split_ratios": [
            float(r) for r in raw.get("split", {}).get("ratios", [0.7, 0.15, 0.15])
        ],
    }
    if meta["n_sources"] < 1 or meta["scenarios_per_source"] < 1:
        raise ValueError("n_sources and scenarios_per_source must be >= 1")
    if not meta["scenarios"]:
        raise ValueError("config must list at least one scenario")
    return gen, meta


def build_specs(meta: dict) -> list[ClipSpec]:
    """Deterministic spec grid: sources x scenarios, rotating choices."""
    rng = np.random.default_rng(meta["seed"] + 777)
    probs = meta["degradation_probs"]
    n_low = round(meta["n_sources"] * meta["low_texture_source_fraction"])
    specs: list[ClipSpec] = []
    scenarios = meta["scenarios"]
    fps_choices = meta["fps_choices"]
    for s in range(meta["n_sources"]):
        source_id = f"source-{s:03d}"
        low_texture = s >= meta["n_sources"] - n_low and n_low > 0
        for j in range(meta["scenarios_per_source"]):
            scenario = scenarios[(s * meta["scenarios_per_source"] + j) % len(scenarios)]
            if low_texture:
                scenario = "low_texture"
            specs.append(
                ClipSpec(
                    clip_id=f"{source_id}-{scenario}-{j}",
                    source_id=source_id,
                    scenario=scenario,
                    seed=meta["seed"] + s * 100 + j,
                    canvas_seed=meta["seed"] + 1000 + s,
                    fps=fps_choices[(s + j) % len(fps_choices)],
                    low_texture=low_texture,
                    motion_blur=bool(rng.random() < probs.get("motion_blur", 0.0)),
                    low_light=bool(rng.random() < probs.get("low_light", 0.0)),
                    rolling_shutter=bool(
                        rng.random() < probs.get("rolling_shutter", 0.0)),
                )
            )
    return specs


def _write_sidecars(sample: Sample, spec: ClipSpec, cfg: GeneratorConfig,
                    out_dir: Path) -> None:
    frames_hwc = np.transpose(sample.frames, (0, 2, 3, 1))
    writer = cv2.VideoWriter(
        str(out_dir / f"{spec.clip_id}.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"), round(sample.fps),
        (cfg.frame_width, cfg.frame_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open output video: {out_dir / spec.clip_id}.mp4")
    for frame in frames_hwc:
        writer.write(frame)
    writer.release()

    poses = camera_poses(
        spec.scenario, spec.seed, n_frames=cfg.n_frames, fps=sample.fps,
        canvas_w=cfg.canvas_width, canvas_h=cfg.canvas_height,
    )
    with open(out_dir / f"{spec.clip_id}.poses.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "cx", "cy", "theta_rad", "scale"])
        writer.writerows(
            [i, *(float(v) for v in row)] for i, row in enumerate(poses))
    with open(out_dir / f"{spec.clip_id}.gyro.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_sec", "gx_rad_s", "gy_rad_s", "gz_rad_s"])
        writer.writerows(
            [float(v) for v in row] for row in sample.gyro)


def build_dataset(
    raw_config: dict, output_dir: str | Path, seed_override: int | None = None
) -> list[dict]:
    """Generate the whole dataset and return manifest rows."""
    cfg, meta = config_from_dict(raw_config)
    if seed_override is not None:
        meta = {**meta, "seed": int(seed_override)}
    specs = build_specs(meta)
    assignment = assign_splits(
        [s.source_id for s in specs],
        seed=meta["split_seed"],
        ratios=tuple(meta["split_ratios"]),  # type: ignore[arg-type]
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for spec in specs:
        sample = generate_sample(spec, cfg)
        sample.split = assignment[spec.source_id]
        split_dir = out / sample.split
        split_dir.mkdir(parents=True, exist_ok=True)
        save_sample(split_dir / f"{spec.clip_id}.npz", sample)
        _write_sidecars(sample, spec, cfg, split_dir)
        row = sample_to_dict(sample)
        row["files"] = {
            "sample": f"{sample.split}/{spec.clip_id}.npz",
            "video": f"{sample.split}/{spec.clip_id}.mp4",
            "poses": f"{sample.split}/{spec.clip_id}.poses.csv",
            "gyro": f"{sample.split}/{spec.clip_id}.gyro.csv",
        }
        rows.append(row)
        print(f"[{sample.split}] {spec.clip_id} scenario={spec.scenario} "
              f"fps={sample.fps:g} gyro={len(sample.gyro)}")

    with open(out / "manifest.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    summary = {
        "schema_version": 2,
        "generator_config": {
            "frame_width": cfg.frame_width,
            "frame_height": cfg.frame_height,
            "canvas_width": cfg.canvas_width,
            "canvas_height": cfg.canvas_height,
            "n_frames": cfg.n_frames,
            "fps": cfg.fps,
            "fov_deg": cfg.fov_deg,
            "simulate_gyro": cfg.simulate_gyro,
        },
        "build": meta,
        "clip_counts_by_split": counts,
        "source_split": assignment,
        "n_clips": len(rows),
    }
    with open(out / "dataset.json", "w") as f:
        json.dump(summary, f, indent=2)
    return rows
