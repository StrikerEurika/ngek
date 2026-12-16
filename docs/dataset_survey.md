# Dataset survey + synthetic v2 schema (Phase 2)

Status date: **2026-12-16**. Everything below about external datasets
was checked against the landing pages / download links on that date
(`curl -I` HEAD requests; no dataset was downloaded). Fields marked
*not stated* were absent from the fetched pages, not guessed.

## External candidate datasets

| Dataset | Role if adopted | Download (verified 2026-12-16) | Contents (per landing page) | Annotations / sync / calibration | Frame & sensor rates | License (as fetched) |
|---|---|---|---|---|---|---|
| DeepStab | Paired shaky/stable supervision; Phase-7 evaluation | `http://cg.cs.tsinghua.edu.cn/download/DeepStab.zip` — HTTP 200, 8,459,488,211-byte zip, modified 2018-10-15. Linked from `https://github.com/cxjyxxme/deep-online-video-stabilization` README ("DeepStab dataset (7.9GB)") | Paired unstable/stable video clips (StabNet repo) | No gyro/IMU; no ground-truth poses/flow in the zip (the StabNet README notes flow is zero and suggests generating TVL1 flow) | *Not stated* on repo or download page — verify after download | **No license statement found** on the repo README or download page. Do not redistribute; confirm permitted research use before training on it |
| NUS (Liu et al., SIGGRAPH 2013, "Bundled Camera Paths") | Diverse-scene evaluation (simple/rotation/zoom/parallax/crowd/running) | `http://liushuaicheng.org/SIGGRAPH2013/data/<Category>.zip` — all HTTP 200: Regular 488,966,976 B, QuickRotation 223,948,936 B, Zooming 358,216,047 B, Parallax 246,333,374 B, Crowd 394,606,542 B, Running 203,335,726 B | Shaky input videos plus the authors' stabilized results, by motion category | No IMU/gyro; no GT motion/poses (the paper provides manual foreground masks for metric computation on its webpage) | *Not stated* on the database page — verify after download. Note: the brief's `comp.nus.edu.sg/~tsim/` link is the PI homepage and carries no dataset link as fetched; `liushuaicheng.org` is the live host | **No license statement found** on the database page |
| GoPro-Gyro (LiU CVL) | Gyro sync / rotational-stabilization research; Phase-4 reference | `gopro-gyro-dataset.zip` from `https://www.cvl.isy.liu.se/research/datasets/gopro-gyro-dataset/` — HTTP 200, 234,543,238-byte zip | Wide-angle rolling-shutter sequences with corresponding gyroscope measurements (ICRA 2015, Ovrén & Forssén) | Sync + relative rotation are *not* precomputed labels: the page points to the `crisp` toolbox to synchronize the streams and find the relative rotation | *Not stated* on the landing page — verify after download | **No license statement found**; page asks users to cite the ICRA 2015 paper |
| GoPro-IMU (LiU CVL) | Visual-inertial fusion experiments (Phase 4) | `gopro-imu-dataset.zip` from `https://www.cvl.isy.liu.se/en/research/datasets/gopro-imu-dataset/` — HTTP 200, 376,762,550-byte zip | Wide-angle rolling-shutter sequences with accelerometer+gyroscope, synchronization, extrinsic calibration, and physical scene measurements for scale evaluation (CVPR 2018, Ovrén & Forssén) | The most complete of the four: synced IMU + extrinsic calibration provided per the page | *Not stated* on the landing page — verify after download | **No license statement found**; cite the CVPR 2018 paper |

### Decision (2026-12-16)

- **Synthetic-first for Phase 2** (below). No external dataset has
  been downloaded yet.
- Before any real dataset is used for training/redistribution,
  confirm its license/permitted use (none of the four pages states
  one) and record fps/resolution/sensor rate from the actual files.
  Revisit selection in Phase 7 (evaluation) and Phase 4 (IMU).

## Synthetic v2 pipeline (`synthetic/`, `scripts/generate_synthetic_dataset.py`)

Config: `configs/synthetic_dataset.json` (all hyperparameters;
`--seed` overrides). Command:

```bash
uv run python scripts/generate_synthetic_dataset.py \
    --config configs/synthetic_dataset.json \
    --output-dir outputs/synthetic_v2
```

Generation model: a textured canvas is filmed by a virtual camera,
`pose = intentional(scenario) + shake` in `[cx, cy, theta, log_scale]`
(the additive form of `T_intentional * T_shake`). Scenarios:
`pan_shake`, `rotation_shake`, `zoom_pan`, `low_texture` (legacy v1,
bit-identical), plus `pan`, `rotation`, `walking` (2 Hz bob/sway),
`running` (3 Hz, larger amplitudes/shake), `combined`
(pan+rotation+zoom). Per-clip optional degradations: directional
motion blur (kernel along inter-frame drift), low-light darkening +
shot/read noise, rolling-shutter-like row-band readout.

### Sample schema v2 (one `.npz` per clip, `synthetic/schema.py`)

| Field | Shape / dtype | Meaning |
|---|---|---|
| `frames` | `(T,3,H,W)` uint8 | RGB frames, NCHW |
| `gyro` | `(N,4)` float64 `[t,gx,gy,gz]` | Timestamped gyro, rad/s, camera body frame (x right, y down, z forward); `N` independent of `T`; dropped samples absent. Synthetic equivalent rates: `gz=dθ/dt`, `gy=(dcx/dt)/fx`, `gx=-(dcy/dt)/fy`, plus per-clip bias, white noise, clock offset, independent + burst drops (`synthetic/gyro.py`) |
| `motion_gt` | `(T,4)` float64 `[tx,ty,θ,log_scale]` | Inter-frame **content** motion (frame i−1 pixels → frame i pixels), same convention as B1; row 0 = 0. Derived analytically from poses (`inv(M_i) @ M_{i-1}`) |
| `confidence` | `(T,)` float64 in [0,1] | Degradation-severity heuristic (1 = clean); auxiliary target, not a sensor measurement |
| `valid_mask` | `(T,H,W)` bool | True where sampled from inside the canvas |
| `timestamps` | `(T,)` float64 s | Strictly increasing, `t[0]=0`, step `1/fps` |
| `intrinsics` | `(3,3)` float64 | Centred pinhole K from configured FOV (square pixels) |
| metadata (JSON in npz) | — | schema_version, source_id, clip_id, scenario, fps, seeds, split, degradation flags |

Sidecars per clip: `.mp4` (B1-compatible), `.poses.csv`, `.gyro.csv`.
Dataset level: `manifest.jsonl` (one row/clip), `dataset.json`
(effective config + counts + source→split map).

### Splits (leakage-safe)

Splits are assigned **by `source_id`** (canvas/scene), never by
frame (`synthetic/splits.py`): every clip from one source lands in a
single split, so near-identical frames cannot leak across splits.
Target 70/15/15 over sources; with few sources the realised ratio
differs by rounding (each split ≥1 source when ≥3 sources exist;
<3 sources → all train).

### Default run (2026-12-16, seed 0)

20 clips from 10 sources (2 scenarios/source), 60 frames @
24/30/60 fps, 320x240: splits train 12 / val 4 / test 4 clips
(6/2/2 sources). Degradations: motion blur 7 clips, low-light 8,
rolling shutter 6, low-texture source 2 clips. All 20 samples
load and pass `validate_sample`; sources are split-disjoint.

Sanity check tying v2 back to B1: on
`source-002-walking-1` (blur + low-light), B1's per-frame estimates
vs `motion_gt` gave correlations tx 0.992 / ty 0.965 / θ 0.992 and
MAE(tx) 0.92 px, MAE(ty) 1.26 px, MAE(θ) 0.004 rad over 59 pairs.

### Known synthetic limitations

- Flat canvas: no parallax/depth; single global similarity is exact.
- Gyro is an equivalent-rotation model of window motion, not a
  calibrated real IMU (no scale/lever-arm effects).
- Rolling shutter is a row-band approximation (8-row bands), and
  the blur kernel is a straight line along centre drift.
- `confidence` is a heuristic from degradation flags, not measured.
