# ngek

AI-assisted camera stabilization research project (Python-first).
See `docs/ai_camera_stabilization_research_brief_v1.md` for the full
spec and `docs/ai_camera_stabilization_plan_and_tasks_v1.md` for the
tracked plan. **Status: Milestone 1 (conventional OpenCV offline
stabilizer, Baseline B1) complete and verified on synthetic clips.
Phase 2 (dataset survey + synthetic data pipeline v2 with gyro,
degradations, and by-source splits) complete 2026-12-16, except
real-dataset licensing confirmation (still open). No learned model
has been trained yet.**

## Setup

Requires Python 3.10 managed by [uv](https://docs.astral.sh/uv/).
Never use system Python.

```bash
uv sync            # install dependencies into .venv/
uv run pytest      # run tests
uv run ruff check .  # lint
```

Verified environment (2026-12-15): Python 3.10.20, OpenCV 5.1.0,
NumPy 2.2.6, pytest 9.2, ruff 0.17. Dependencies and versions are
pinned in `pyproject.toml` / `uv.lock`. PyTorch is not yet installed;
it arrives with Phase 3 (visual motion model).

## Run the offline stabilizer (B1)

```bash
uv run python scripts/stabilize_video.py \
    --input path/to/in.mp4 --output path/to/out.mp4 \
    --config configs/offline_stabilizer.json \
    --diagnostics out.diagnostics.json
```

- `--config` is optional (built-in defaults match the JSON file).
- `--diagnostics` writes per-frame timestamps, inter-frame transforms,
  confidence, low-confidence frame indices, cumulative trajectory,
  crop margins, and the effective config.
- `--radius N` overrides `smoothing_radius` from the config.

Config keys (`configs/offline_stabilizer.json`): `smoothing_radius`
(frames, moving-average half-window), `max_features`, `max_matches`,
`min_matches`, `min_inliers`, `min_inlier_ratio`, `max_crop_fraction`
(max centered crop per axis, fraction of width/height), `border_mode`
(`replicate`/`reflect`/`constant`).

## Transform conventions

- Transforms are 3x3 homogeneous matrices on column vectors
  `[x, y, 1]` in pixel coordinates (x right, y down). See
  `motion/transforms.py`.
- The inter-frame estimate `T` (from
  `cv2.estimateAffinePartial2D(prev, curr)`) maps a static point's
  previous-frame pixels to its current-frame pixels — content motion,
  the inverse of physical camera motion.
- Cumulative trajectory $C[i] = T[i] \cdot C[i-1]$, $C[0] = I$.
  Smoothing happens in $[t_x, t_y, \theta, log_{scale}]$ space with
  theta unwrapped. Compensation warp $W[i] = S[i] \cdot inv(C[i])$
  (smoothed @ inverse-original) is applied with `cv2.warpAffine`.
  See `stabilization/trajectory.py`.
- Timestamps: frame timestamps are read with `CAP_PROP_POS_MSEC`
  during pass 1 and recorded in diagnostics; output FPS is the
  input FPS.

## Synthetic test clips and evaluation

No real footage is bundled. Reproducible synthetic clips (textured
canvas filmed by a virtual camera with intentional pan/zoom composed
with sinusoidal + noise shake, seed 0) are generated on demand:

```bash
uv run python scripts/generate_test_clips.py --output-dir outputs/test_clips
# -> pan_shake.mp4, rotation_shake.mp4, zoom_pan.mp4, low_texture.mp4
#    (+ <name>.poses.csv with ground-truth virtual camera poses)

for n in pan_shake rotation_shake zoom_pan low_texture; do
  uv run python scripts/stabilize_video.py --input outputs/test_clips/$n.mp4 \
      --output outputs/test_clips/$n.stabilized.mp4 \
      --config configs/offline_stabilizer.json \
      --diagnostics outputs/test_clips/$n.diagnostics.json
  uv run python scripts/evaluate_stabilization.py \
      --original outputs/test_clips/$n.mp4 \
      --stabilized outputs/test_clips/$n.stabilized.mp4 \
      --out-dir outputs/eval/$n   # metrics.json, trajectory.png, side_by_side.mp4
done
```

Actual results from the 2026-12-15 run (60 frames @ 30 fps, 320x240,
default config; residual motion re-estimated with the same B1
estimator, so treat reductions as relative, not ground truth):

| clip | output size | retained area | \|tx\| | \|ty\| | \|theta\| | p95 disp. | notes |
|---|---|---|---|---|---|---|---|
| pan_shake | 264x198 | 68% | -31% | -89% | -94% | -66% | mean tx -5.87 -> -5.24 px/frame: intentional pan preserved |
| rotation_shake | 252x180 | 59% | -77% | -86% | -94% | -88% | |
| zoom_pan | 250x196 | 64% | -57% | -44% | -94% | -74% | mean tx/ty keep sign/magnitude (pan+zoom preserved) |
| low_texture | 320x240 | 100% | 0% | 0% | 0% | 0% | **known failure**: 59/59 inter-frame estimates low-confidence, identity fallback, no crash |

## Synthetic dataset v2 (Phase 2)

Dataset survey (DeepStab, NUS, GoPro-Gyro, GoPro-IMU: download
links verified live 2026-12-16, no license statement found on any
landing page — licensing confirmation still open) and the full
sample-schema/split specification: `docs/dataset_survey.md`.

```bash
uv run python scripts/generate_synthetic_dataset.py \
    --config configs/synthetic_dataset.json \
    --output-dir outputs/synthetic_v2
# -> <split>/<clip_id>.npz (frames (T,3,H,W), gyro (N,4) [t,gx,gy,gz],
#    motion_gt (T,4) content-motion GT, confidence, valid_mask,
#    timestamps, intrinsics K) + .mp4/.poses.csv/.gyro.csv sidecars,
#    manifest.jsonl, dataset.json
```

Scenarios: legacy `pan_shake/rotation_shake/zoom_pan/low_texture`
(bit-identical to v1; the v1 script is now a thin CLI over
`synthetic.generator`) plus `pan`, `rotation`, `walking`,
`running`, `combined`. Per-clip degradations: directional motion
blur, low-light noise, rolling-shutter-like readout. Gyro is a
synthetic equivalent-rotation stream with bias/noise/clock-offset/
drops (see `synthetic/gyro.py` — not a calibrated real IMU).
Splits are by source canvas (70/15/15 target over sources), never
by frame. Default seed-0 run: 20 clips / 10 sources (12 train /
4 val / 4 test clips), all samples pass `validate_sample`.

## Tests

```bash
uv run pytest        # 40 tests: transforms, trajectory, stabilizer, synthetic v2
uv run ruff check .  # lint
```

Coverage: transform composition/inversion/similarity round-trips,
trajectory accumulation, smoothing (shake reduction with pan
preservation, angle unwrap across +/-pi), crop-margin computation,
end-to-end stabilization of a synthetic shaky clip plus a blank
(failure) clip that must not crash — and Phase 2: GT sign
conventions vs poses, schema validation + npz round-trip, gyro
integration/bias/drops, by-source split disjointness/determinism,
legacy-scenario bit-identity (row-0 pose values), degradations,
variable fps/intrinsics, and a tiny end-to-end dataset build.
Last run: 40 passed.

## Limitations and known failures

- **Low texture / blank / heavy blur**: ORB finds too few matches;
  those frame pairs fall back to identity and are flagged
  `low_confidence` in stdout and diagnostics. The output then simply
  contains the original shake for those frames (see `low_texture`
  above) — flagged, but not repaired.
- **Single global similarity transform**: no parallax, rolling
  shutter, or independently moving foreground handling. Expect
  failure/artifacts on such scenes; mesh/depth warping is Phase 5.
- **Crop cost**: borders are removed by a centered crop sized from
  the maximum warp excursion (capped by `max_crop_fraction`); the
  synthetic runs above retained only 59-68% of the frame area.
- **Metric circularity**: the evaluation script re-estimates residual
  motion with the same ORB+RANSAC estimator used to stabilize, so
  reductions are optimistic/relative. Ground-truth comparison
  against `*.poses.csv` is future work (Phase 2/7).
- **Frame-to-frame matching drift**: per-pair descriptor matching
  (not point tracking) can drift on repetitive texture; long pans
  may accumulate error. Not yet tested on real footage.
- **Smoothing edges**: the moving average uses edge padding, which
  partially flattens intentional motion at the first/last
  `smoothing_radius` frames.
- Output codec is `mp4v` via OpenCV `VideoWriter`; exotic input
  codecs that OpenCV cannot decode will raise `cannot open video`.
- **Synthetic v2 is flat:** a 2-D canvas has no parallax/depth, so a
  single global similarity is exact and models trained on it may
  not transfer to real scenes; the gyro is an equivalent-rotation
  model of window motion, not a calibrated IMU; rolling shutter is
  an 8-row-band approximation and blur a straight-line kernel.
  Real-dataset licensing is unconfirmed (see dataset survey), so
  no real footage is bundled yet.

## Layout

```
configs/               experiment configs (offline_stabilizer.json,
                       synthetic_dataset.json)
motion/transforms.py   homogeneous/similarity transform utilities
synthetic/             Phase-2 pipeline: schema.py, gyro.py,
                       degradations.py, splits.py, generator.py,
                       dataset.py
stabilization/
  trajectory.py        accumulation, smoothing, compensation, crop
  offline.py           B1 stabilizer (ORB + RANSAC, 2-pass streaming)
scripts/               stabilize_video.py, generate_test_clips.py,
                       generate_synthetic_dataset.py,
                       evaluate_stabilization.py
tests/                 transform/trajectory/stabilizer/synthetic tests
docs/                  research brief + plan/tasks + dataset survey
outputs/, data/        generated artifacts (git-ignored)
```

`src/ngek/` is the uv-generated package stub and is not yet used by
the stabilizer code (top-level `motion/` and `stabilization/`
packages are imported directly; scripts add the repo root to
`sys.path`).
