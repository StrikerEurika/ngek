# AI Camera Stabilization --- Plan and Tasks v1

Source: `docs/ai_camera_stabilization_research_brief_v1.md`

Track progress by checking boxes. Update as work completes.

## Phase 0: Setup

- [x] Inspect repository and confirm tooling (Python 3.10.20, OpenCV 5.1.0, NumPy 2.2.6 verified 2026-12-15; PyTorch deferred to Phase 3)
- [x] Create reproducible environment (`pyproject.toml` + `uv.lock`, `uv sync`)
- [x] Add README setup/execution/limitations section
- [x] Add config files for experiment settings (`configs/offline_stabilizer.json`; no hard-coded paths)

## Phase 1: Milestone 1: OpenCV offline stabilizer (Weeks 1--2)

- [x] Implement video decoding preserving timestamps/FPS (2-pass streaming; `CAP_PROP_POS_MSEC` timestamps + FPS propagated, see diagnostics JSON)
- [x] Implement feature detection and tracking (ORB descriptors + BFMatcher frame-to-frame matching)
- [x] Implement robust inter-frame motion estimation with RANSAC (`estimateAffinePartial2D`, gated by min matches/inliers/inlier-ratio)
- [x] Document transform convention (direction, units, coordinate system) (`motion/transforms.py`, `stabilization/trajectory.py`, README)
- [x] Implement trajectory accumulation and smoothing (similarity-param space, theta unwrapped, log-scale)
- [x] Implement frame warping ($W = S @ inv(C)$) compensation via `warpAffine`
- [x] Implement border/crop handling (centered crop from max warp-corner excursion, capped by `max_crop_fraction`)
- [x] Implement output video writing (mp4v, parent-dir creation, writer-open check)
- [x] Add evaluation/visualization script (`scripts/evaluate_stabilization.py`: metrics.json, trajectory.png, side_by_side.mp4)
- [x] Add unit tests for transform composition (incl. point-application order)
- [x] Add unit tests for transform inversion (incl. degenerate/singular cases)
- [x] Run on several varied clips, including a failure case (synthetic: pan_shake, rotation_shake, zoom_pan, low_texture failure - see README metrics; real footage still pending)
- [x] Document tracking failures / low-confidence handling (identity fallback flagged in stdout + diagnostics JSON; README limitations)

### Acceptance criteria

- [x] One documented command runs end-to-end on an input video (`uv run python scripts/stabilize_video.py ...`)
- [x] Output has expected dimensions and valid frame rate (asserted in tests; 60f @30fps verified on synthetic clips)
- [x] Tracking failures handled without crashing (blank-video test + low_texture clip: 59/59 flagged, identity output)
- [x] Transform direction and coordinate conventions documented
- [x] Core geometry tests present and passing (20 tests, `uv run pytest`)
- [x] README explains setup, execution, limitations, known failures
- [x] At least several varied clips tested (incl. poor performer) - synthetic variates only; repeat on real footage in Phase 7
- [x] No AI model claimed trained (explicitly stated in README)

## Phase 2: Data pipeline (Weeks 3--4)

- [x] Inspect candidate datasets (DeepStab, NUS, GoPro-Gyro, GoPro-IMU) (survey in `docs/dataset_survey.md`, checked 2026-12-16)
- [x] Verify download availability (all four links HTTP 200 via HEAD, sizes recorded in survey; no dataset downloaded yet)
- [ ] Verify licensing / permitted use — **still open**: no explicit license statement found on any landing page as fetched (2026-12-16); confirm before training on or redistributing any real dataset
- [x] Document coordinate conventions, frame rate, sensor rate, calibration, annotation format per dataset (`docs/dataset_survey.md`; fields absent from landing pages marked "not stated — verify after download", not guessed. Note: NUS live host is `liushuaicheng.org/SIGGRAPH2013`, not the brief's `~tsim` homepage)
- [x] Build synthetic shake generator v2 (`synthetic/generator.py`: `pose = intentional + shake` in `[cx, cy, theta, log_scale]`; legacy v1 scenarios bit-identical, verified by poses.csv hashes)
- [x] Include walking/running, pans, rotation, zoom, combined motion (scenarios: pan_shake, rotation_shake, zoom_pan, pan, rotation, walking, running, combined, low_texture)
- [x] Include motion blur, low-light noise, rolling-shutter-like effects (`synthetic/degradations.py` + row-band readout in render; per-clip flags in config)
- [x] Include gyro bias, noise, timestamp offsets, missing/dropped samples (`synthetic/gyro.py`: bias, white noise, clock offset, independent + burst drops; equivalent-rotation model, documented as synthetic not calibrated)
- [x] Include variable frame rates and intrinsics (fps per clip from config choices 24/30/60; centred pinhole K from configured FOV recorded per sample)
- [x] Define sample schema (frames, gyro, motion_gt, confidence, valid_mask, timestamps) (`synthetic/schema.py` v2: `(T,3,H,W)` frames, `(N,4)` gyro `[t,gx,gy,gz]`, `(T,4)` content-motion GT, `(T,H,W)` valid_mask, K; `validate_sample` + npz round-trip tested)
- [x] Create leakage-safe splits by video/session/scene (70/15/15) (`synthetic/splits.py`: assignment by `source_id` before generation; realised ratios differ by rounding for small source counts)
- [x] Prevent near-identical frames leaking across splits (whole source/canvas in exactly one split, by construction; tested disjointness in `tests/test_synthetic_dataset.py`)

## Phase 3: Visual motion model (Weeks 5--7)

- [ ] Implement ResNet18 + GRU visual motion estimator
- [ ] Input: 3 consecutive RGB frames at 256x256 (prototype)
- [ ] Output: similarity params [$t_x, t_y, \acute{theta}, log_{scale}$] + confidence
- [ ] Train Stage A on synthetic shake with known labels
- [ ] Compare predictions with OpenCV and optical-flow estimates
- [ ] Add ablation: visual-only vs temporal GRU
- [ ] Log dataset versions, splits, seeds, configs, metrics, hardware, deps

## Phase 4: Visual-inertial fusion (Weeks 8--10)

- [ ] IMU synchronization and calibration (camera/IMU transform, timestamp offset)
- [ ] Handle variable IMU rates, dropped/missing samples
- [ ] Model gyro bias and noise
- [ ] Implement confidence-aware fusion gate
- [ ] Stage C training with modality dropout
- [ ] Compare visual-only vs visual+IMU on same test clips

## Phase 5: Stabilization engine (Weeks 11--12)

- [ ] Implement trajectory optimization (fidelity/smooth/crop/distortion)
- [ ] Preserve intentional pans/tracking
- [ ] Implement crop/border handling
- [ ] Implement warping progression: translation/rotation -> similarity -> affine -> homography -> mesh -> depth-aware
- [ ] Implement rotational correction $H_t = K R*_t R_t^{-1} K^{-1}$

## Phase 6: Real-time controller (Weeks 13--14)

- [ ] Causal low-pass / Kalman / learned recurrent controller
- [ ] Strict zero-lookahead mode
- [ ] Small fixed lookahead buffers
- [ ] Timestamp-based (not constant-interval) processing
- [ ] Latency optimization toward 720p 30 FPS (33.3 ms/frame budget)

## Phase 7: Baselines and evaluation (Weeks 15--16)

- [ ] B1: OpenCV feature tracking + RANSAC + smoothing
- [ ] B2: Optical flow + smoothing
- [ ] B3: Visual-only TCM-Net
- [ ] B4: Visual + IMU TCM-Net
- [ ] B5: Final system (offline/real-time)
- [ ] Compare with Deep-FVS / StabNet where feasible (check licenses)
- [ ] Metrics: residual motion, accumulated flow, crop ratio, distortion, intentional-motion preservation, visual quality, temporal consistency, latency/FPS, failure rates
- [ ] Report by scene type and mode; side-by-side videos + trajectory plots
- [ ] Ablations: visual-only, temporal GRU, visual+IMU, fixed vs adaptive smoothing, zero vs buffered lookahead
- [ ] Test hypotheses H1/H2/H3 on held-out data

## Phase 8: Reporting

- [ ] Files created/changed list
- [ ] What works and how to run
- [ ] Tests executed and results
- [ ] Example metrics tied to actual runs
- [ ] Known bugs, limitations, risks
- [ ] Next smallest task with acceptance criteria

## Immediate next action

- [x] Phase 2: inspect candidate datasets (DeepStab, NUS, GoPro-Gyro, GoPro-IMU) for download/license/annotation availability; extend `scripts/generate_test_clips.py` synthetic generator toward the Phase 2 sample schema (gyro, valid_mask, leakage-safe splits). Acceptance: dataset survey table in docs + generator v2 emits schema-conformant samples with a by-source split. (Complete 2026-12-16 except licensing confirmation, still open above: `docs/dataset_survey.md`, `synthetic/`, `configs/synthetic_dataset.json`; default run = 20 clips / 10 sources, train 12 / val 4 / test 4 clips)

- [ ] Phase 3: install PyTorch and implement the visual motion estimator (ResNet18 + GRU, 3-frame 256x256 input, `[tx, ty, theta, log_scale]` + confidence) trained Stage-A on synthetic v2. Acceptance: training runs on the by-source train split, evaluated against OpenCV B1 estimates on held-out val/test sources with per-parameter MAE/correlation logged (dataset version, seeds, config, hardware).

- [ ] Confirm licensing/permitted use for DeepStab / NUS / GoPro datasets before downloading or training on any real data (no license found on landing pages 2026-12-16; see `docs/dataset_survey.md`). Needed before Phase-4 real-IMU work and Phase-7 evaluation selection.

- [x] Begin Milestone 1: implement and validate OpenCV offline stabilizer (complete 2026-12-15; see README for metrics/limitations)