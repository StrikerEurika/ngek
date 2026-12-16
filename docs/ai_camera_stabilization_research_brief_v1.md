# AI Camera Stabilization --- Research and Development Brief

**Document purpose:** Give an AI coding/research agent a clear project
goal, technical direction, architecture, implementation plan, and
acceptance criteria.

**Project status:** Research-first. Build and evaluate the core system
in Python before considering mobile or production deployment.

## Table of contents

1. [Project objective](#1-project-objective)
2. [Recommended technical strategy](#2-recommended-technical-strategy)
3. [Proposed learned model: TCM-Net](#3-proposed-learned-model-tcm-net)
4. [Datasets and data engineering](#4-datasets-and-data-engineering)
5. [Training strategy](#5-training-strategy)
6. [Stabilization engine](#6-stabilization-engine)
7. [Baselines and evaluation](#7-baselines-and-evaluation)
8. [Proposed software architecture](#8-proposed-software-architecture)
9. [Implementation roadmap](#9-implementation-roadmap)
10. [Hardware and development environment](#10-hardware-and-development-environment)
11. [Prior research to review](#11-prior-research-to-review)
12. [Instructions for the AI agent](#12-instructions-for-the-ai-agent)
13. [Immediate next action](#13-immediate-next-action)

------------------------------------------------------------------------

## 1. Project objective

Build an AI-assisted camera stabilization system with two operating
modes:

1.  **Offline video stabilization:** Input a recorded video and produce
    a smoother stabilized video.
2.  **Real-time camera stabilization:** Process a live camera stream
    with low latency and stabilize frames as they arrive.

The central research question is whether a learned temporal
camera-motion estimator---optionally fused with gyroscope data---can
estimate camera motion robustly enough to improve stabilization over
conventional computer-vision baselines.

Do not begin by training an end-to-end network that directly generates
stabilized frames. First build a reliable conventional stabilizer, then
add learned motion estimation and compare results.

### Initial engineering targets

Treat these as goals to test, not achieved performance claims:

-   Offline processing of 1080p video.
-   Real-time processing at 720p and 30 FPS.
-   Reduce unwanted camera shake while preserving intentional panning
    and tracking.
-   Avoid excessive cropping, geometric distortion, and visible warping
    artifacts.

At 30 FPS, the entire real-time pipeline has about **33.3 ms per frame**
for capture, preprocessing, inference, stabilization, warping, and
rendering. Neural-network inference cannot consume the whole budget.

------------------------------------------------------------------------

## 2. Recommended technical strategy

Use a hybrid system:

**AI estimates camera motion; a separate stabilization engine chooses a
smooth virtual camera path; a geometric warper renders the stabilized
frame.**

This separation makes the system easier to debug, evaluate, and improve.

### Main pipeline

1.  Acquire video frames, timestamps, and optional IMU measurements.
2.  Preprocess frames and synchronize sensor measurements.
3.  Estimate camera motion and confidence using visual features, optical
    flow, and optionally IMU data.
4.  Estimate the observed camera trajectory.
5.  Compute a stabilized virtual-camera trajectory.
6.  Warp each frame from the observed camera pose toward the virtual
    pose.
7.  Adapt the crop to keep invalid borders outside the output.
8.  Encode or render the result.

### Offline and real-time modes

Share the motion-estimation model where practical, but use different
trajectory controllers:

-   **Offline:** The entire clip is available. Future context and
    bidirectional temporal processing may be used. Optimize the
    trajectory globally or over large windows.
-   **Real time:** Only past and current observations are guaranteed.
    Use a causal model/controller. A small lookahead buffer may improve
    results but adds latency. Also evaluate a strict zero-lookahead
    mode.

------------------------------------------------------------------------

## 3. Proposed learned model: TCM-Net

**TCM-Net (Temporal Camera Motion Network)** is a proposed project
architecture, not an existing pretrained model. Treat it as a hypothesis
to validate against simpler baselines.

### Initial model

-   Input: Three consecutive RGB frames for the first prototype.
-   Later input: Sequences of 16--32 frames.
-   Initial image resolution: 256 × 256 for motion estimation.
-   Visual encoder: ResNet18 as the initial baseline.
-   Lightweight experiment: MobileNetV3.
-   Temporal module: GRU.
-   Offline experiment: Bidirectional GRU or a temporal transformer.
-   Optional visual motion features: Optical flow from an established
    method or OpenCV.
-   Output: Camera-motion parameters and a confidence/uncertainty
    estimate.

Start with a four-parameter similarity transform:

`[tx, ty, theta, log_scale]`

Then investigate six-parameter affine motion, homography, mesh-based
motion, and depth-aware motion as needed.

Do not increase model complexity until the simpler representation has
been evaluated. A single global transform cannot fully correct parallax
or independently moving objects.

### Visual-inertial extension

Add synchronized gyroscope measurements after the visual-only baseline
works.

Conceptual architecture:

``` text
Consecutive RGB frames
        |
Visual encoder / optical-flow features
        |
        +---------------------+
                              |
Timestamped gyroscope         |
        |                     |
IMU encoder                   |
        |                     |
        +---- confidence-aware fusion
                              |
                         Temporal GRU
                              |
             Camera motion + confidence
```

A simple learned fusion gate can be tested:

`z = sigmoid(W [v, g] + b)`

`f = z * v + (1 - z) * g`

Here, `v` and `g` are visual and IMU feature vectors aligned to
compatible dimensions. Include sensor validity and confidence
information. Do not assume the gate alone solves synchronization or
calibration.

Important sensor considerations:

-   Calibrate the transformation between IMU and camera coordinate
    frames.
-   Estimate or verify camera/IMU timestamp offset.
-   Handle variable IMU sampling rates, dropped samples, and missing
    sensor data.
-   Model gyro bias and noise.
-   Gyroscopes measure angular velocity; they do not directly provide
    absolute position.
-   Monocular video alone generally cannot recover absolute translation
    and scene depth without additional assumptions.

Visual-inertial fusion is established research territory. Review and
compare prior work before making any novelty claim.

------------------------------------------------------------------------

## 4. Datasets and data engineering

Investigate these datasets and verify current download availability,
licensing, annotations, and permitted uses before building the training
pipeline.

| Dataset/resource | Potential role |
|---|---|
| DeepStab | Paired shaky/stable video supervision |
| NUS Video Stabilization dataset | Diverse stabilization scenes and evaluation |
| GoPro-Gyro | Gyroscope and rolling-shutter-related research |
| GoPro-IMU | IMU measurements and visual-inertial research |

Useful starting references:

-   DeepStab-related code:
    https://github.com/cxjyxxme/deep-online-video-stabilization
-   NUS research resource: https://www.comp.nus.edu.sg/\~tsim/
-   GoPro gyro dataset:
    https://www.cvl.isy.liu.se/research/datasets/gopro-gyro-dataset/
-   GoPro IMU dataset:
    https://www.cvl.isy.liu.se/en/research/datasets/gopro-imu-dataset/
-   PWStableNet: https://github.com/mindazhao/PWStableNet
-   Deep-FVS project: https://zhmeishi.github.io/dvs/

Do not assume these datasets provide identical labels or can be mixed
without conversion. Document each dataset's coordinate conventions,
frame rate, sensor rate, calibration, and annotation format.

### Synthetic shake generation

Build a synthetic data pipeline using stable source footage. Apply known
camera perturbations so the exact transformations are available as
ground-truth labels.

Do not generate independent random motion for every frame. That produces
unrealistic high-frequency discontinuities. Instead combine smooth
intentional motion with high-frequency shake:

`T_t = T_intentional_t * T_shake_t`

Include scenarios such as:

-   Walking and running shake.
-   Smooth horizontal and vertical pans.
-   Camera rotation and zoom.
-   Combined translation, rotation, and scale.
-   Motion blur and low-light noise.
-   Rolling-shutter-like effects where feasible.
-   Gyro bias, noise, timestamp offsets, missing samples, and dropped
    measurements.
-   Variable frame rates and camera intrinsics.

Suggested sample schema:

``` python
{
    "frames": frames,              # [T, 3, H, W]
    "gyro": gyro,                  # timestamped samples; not necessarily T entries
    "motion_gt": motion_gt,        # [T, 4] initially, or [T, 6] later
    "confidence": confidence,      # [T]
    "valid_mask": valid_mask,      # [T, H, W]
    "timestamps": timestamps
}
```

Split data by original video, capture session, or scene---not by
individual frames. A recommended starting split is 70% training, 15%
validation, and 15% test. Prevent near-identical frames from the same
source clip leaking across splits.

------------------------------------------------------------------------

## 5. Training strategy

Train in stages so failures can be isolated.

### Stage A --- Supervised visual motion estimation

-   Train on synthetic shake with known motion labels.
-   Start with ResNet18 + GRU.
-   Predict similarity-transform parameters.
-   Predict confidence or uncertainty.
-   Compare predictions with OpenCV and optical-flow estimates.

### Stage B --- Temporal stabilization

Train or tune the trajectory/stabilization components to balance:

-   Motion fidelity: do not unnecessarily change the intended camera
    movement.
-   Smoothness: reduce unwanted movement.
-   Crop constraints: keep invalid borders outside the output.
-   Distortion: avoid implausible warps.

A candidate loss is:

`L = λm L_motion + λv L_velocity + λa L_acceleration + λj L_jerk + λc L_crop`

Compute velocity, acceleration, and jerk using consistent trajectory
representations. Do not directly penalize arbitrary differences between
transform-matrix elements without considering their geometric meaning.

### Stage C --- Visual-inertial fusion

-   Add synchronized real IMU measurements.
-   Include gyro bias, noise, timestamp-offset, and dropout
    augmentation.
-   Use modality dropout so the system does not fail when one sensor is
    unavailable.
-   Compare visual-only and visual-plus-IMU models on the same test
    clips.

### Starting experiment configuration

These are initial values to tune, not fixed requirements:

-   Framework: PyTorch.
-   Encoder: ResNet18.
-   Temporal module: GRU.
-   Input resolution: 256 × 256.
-   Sequence length: 16--32 frames.
-   Batch size: 8--16, subject to GPU memory.
-   Optimizer: AdamW.
-   Learning rate: 1e-4.
-   Weight decay: 1e-4.
-   Mixed precision when supported.
-   Save the best validation checkpoint and log all experiment settings.

------------------------------------------------------------------------

## 6. Stabilization engine

Keep trajectory optimization and frame warping independent from the
neural network.

### Trajectory optimization

Let `P*` be the desired smooth virtual-camera trajectory. A candidate
objective is:

`E(P*) = λ1 E_fidelity + λ2 E_smooth + λ3 E_crop + λ4 E_distortion`

The terms should represent:

-   Fidelity to intended camera motion.
-   Smoothness of unwanted motion.
-   Crop/border constraints.
-   Geometric distortion penalties.

The optimizer must preserve intentional pans and tracking. The goal is
not to make every camera path stationary.

### Real-time controller

For streaming, use a causal low-pass filter, Kalman-style estimator, or
learned recurrent controller. Compare:

-   Strict zero-lookahead.
-   Small fixed lookahead buffers.
-   Different latency-versus-stability settings.

Use timestamps rather than assuming every frame arrives at a perfectly
constant interval.

### Warping progression

Implement progressively:

1.  Translation and rotation.
2.  Similarity transform.
3.  Affine transform.
4.  Homography.
5.  Mesh-based warping.
6.  Depth-aware warping.

For rotational correction, a useful projective relation is:

`H_t = K R*_t R_t^-1 K^-1`

where `K` is the camera intrinsic matrix, `R_t` is the observed camera
rotation, and `R*_t` is the target virtual-camera rotation.

A global affine transform or homography will not solve all parallax. For
scenes with significant depth variation, investigate mesh-based or
depth-aware methods and measure their artifacts.

------------------------------------------------------------------------

## 7. Baselines and evaluation

Build baselines before claiming the AI model improves stabilization.

### Required comparisons

-   **B1:** OpenCV feature tracking + RANSAC + trajectory smoothing.
-   **B2:** Optical flow + trajectory smoothing.
-   **B3:** Visual-only TCM-Net.
-   **B4:** Visual + IMU TCM-Net.
-   **B5:** Final system with the selected offline or real-time
    controller.

Where practical, reproduce or compare with published systems such as
Deep-FVS and StabNet. Check implementation details and licensing before
reusing code.

### Metrics

Measure more than whether the output looks smooth:

-   Residual camera motion / stability.
-   Accumulated optical-flow motion.
-   Crop ratio and retained field of view.
-   Geometric distortion and warping artifacts.
-   Intentional-motion preservation.
-   Visual quality and temporal consistency.
-   Inference latency, end-to-end latency, and FPS.
-   Failure rate under blur, low texture, low light, and moving
    foreground objects.

Report results by scene type and operating mode. Include side-by-side
videos and trajectory plots where possible.

### Ablation studies

At minimum compare:

1.  Visual-only motion estimation.
2.  Visual model with temporal GRU.
3.  Visual + IMU fusion.
4.  Fixed versus adaptive trajectory smoothing.
5.  Zero-lookahead versus buffered real-time operation.

### Research hypotheses to test

-   **H1:** Temporal learned motion estimation is more robust than
    feature tracking in selected difficult scenes.
-   **H2:** Visual + gyro fusion improves robustness under motion blur
    or low-texture conditions.
-   **H3:** Adaptive trajectory smoothing preserves natural camera
    motion better than fixed-window smoothing.

These are hypotheses, not conclusions. Accept or reject them based on
held-out test results.

------------------------------------------------------------------------

## 8. Proposed software architecture

Suggested repository:

``` text
ngek/
  configs/
  data/
  datasets/
  models/
  motion/
  stabilization/
  warping/
  training/
  evaluation/
  inference/
  visualization/
  scripts/
  tests/
  train.py
  evaluate.py
  stabilize_video.py
  README.md
```

Suggested component boundaries:

``` python
class MotionEstimator:
    def estimate(self, frames, imu=None):
        ...

class TrajectoryOptimizer:
    def optimize(self, camera_motion):
        ...

class RealTimeController:
    def update(self, motion, timestamp):
        ...

class FrameWarper:
    def warp(self, frame, source_pose, target_pose):
        ...

class VideoStabilizer:
    def stabilize_offline(self, video_path):
        ...

    def stabilize_realtime(self, frame, timestamp, imu=None):
        ...
```

Keep interfaces typed and document coordinate systems, transform
direction, units, timestamp conventions, and tensor shapes. Add unit
tests for transform composition, inversion, coordinate conversion, and
timestamp alignment.

------------------------------------------------------------------------

## 9. Implementation roadmap

A possible 16-week plan:

| Weeks | Work | Deliverable |
|---|---|---|
| 1--2 | Video loading, OpenCV feature tracking, RANSAC, smoothing, warping | Working conventional baseline |
| 3--4 | Dataset inspection, synthetic shake generator, leakage-safe splits | Reproducible data pipeline |
| 5--7 | ResNet18 + GRU visual model and evaluation | Trained visual motion estimator |
| 8--10 | IMU synchronization, calibration, and fusion experiments | Visual-inertial comparison |
| 11--12 | Offline trajectory optimizer, crop handling, warping improvements | Offline stabilization system |
| 13--14 | Causal real-time controller and latency optimization | Streaming prototype |
| 15--16 | Ablations, difficult-scene testing, report and demo | Final evaluation and research report |

The schedule is a planning estimate; revise it based on dataset access,
hardware, and actual results.

------------------------------------------------------------------------

## 10. Hardware and development environment

Suggested development setup:

-   Modern 6--8 core CPU.
-   32 GB RAM.
-   NVIDIA GPU with 8--12 GB VRAM preferred.
-   500 GB--1 TB SSD.
-   Linux or Windows with WSL2.
-   Python, PyTorch, OpenCV, NumPy, and a reproducible environment
    manager.

The project can begin on CPU with the OpenCV baseline and data tooling.
Use a suitable cloud GPU if local training hardware is unavailable.
Record hardware and software versions for every benchmark.

------------------------------------------------------------------------

## 11. Prior research to review

Read these papers and resources before finalizing the architecture or
claiming novelty:

1.  **Learning Video Stabilization Using Optical Flow (CVPR 2020)**\
    https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_Learning_Video_Stabilization_Using_Optical_Flow_CVPR_2020_paper.pdf

2.  **Deep Online Fused Video Stabilization (WACV 2022)**\
    https://openaccess.thecvf.com/content/WACV2022/papers/Shi_Deep_Online_Fused_Video_Stabilization_WACV_2022_paper.pdf

3.  **Sim2RealVS: A New Benchmark for Video Stabilization With a Strong
    Baseline (WACV 2023)**\
    https://openaccess.thecvf.com/content/WACV2023/papers/Rao_Sim2RealVS_A_New_Benchmark_for_Video_Stabilization_With_a_Strong_WACV_2023_paper.pdf

4.  **StabNet**\
    https://cg.cs.tsinghua.edu.cn/papers/TIP-2019-VideoStab.pdf

5.  **Deep-FVS project**\
    https://zhmeishi.github.io/dvs/

The literature review should identify each method's input assumptions,
motion representation, temporal strategy, use of IMU, latency, datasets,
metrics, and limitations.

------------------------------------------------------------------------

## 12. Instructions for the AI agent

Act as a senior computer-vision and machine-learning research engineer.
Work incrementally and keep the project reproducible.

### Working rules

1.  Inspect the existing repository before changing it. Do not overwrite
    working code without explaining why.
2.  Start with the conventional OpenCV baseline. Do not start by
    training TCM-Net.
3.  Implement small, testable modules with clear interfaces.
4.  Keep data preparation, model training, trajectory optimization, and
    rendering separate.
5.  Add tests for geometric transforms and timestamp/sensor
    synchronization.
6.  Use configuration files for experiment settings; avoid hard-coded
    paths and hyperparameters.
7.  Log dataset versions, splits, seeds, model configurations, metrics,
    hardware, and dependency versions.
8.  Never fabricate benchmark results, dataset access, training
    progress, or paper findings.
9.  Clearly label assumptions and unresolved questions.
10. Before reusing external code or datasets, check their licenses and
    cite the original work.
11. Do not claim the proposed TCM-Net is novel without a proper
    literature review.
12. Preserve intentional camera motion; do not optimize away all
    movement.
13. Report limitations, failure cases, and trade-offs---not only
    successful examples.

### First implementation milestone

Build a runnable OpenCV offline stabilizer with:

-   Video decoding and preservation of frame timestamps/FPS.
-   Feature detection and tracking.
-   Robust inter-frame motion estimation with RANSAC.
-   A documented transform convention.
-   Trajectory accumulation and smoothing.
-   Frame warping and border/crop handling.
-   Output video writing.
-   A simple evaluation/visualization script showing original versus
    stabilized footage and the estimated camera trajectory.
-   Unit tests for transform composition and inversion.

### Acceptance criteria for milestone 1

The milestone is complete only when:

-   A user can run one documented command on an input video and get a
    stabilized output video.
-   The output has the expected dimensions and a valid frame rate.
-   Tracking failures and low-confidence estimates are handled without
    crashing.
-   Transform direction and coordinate conventions are documented.
-   The code includes tests for core geometry.
-   The README explains setup, execution, limitations, and known failure
    cases.
-   At least several varied clips are tested, including a clip where the
    method fails or performs poorly.
-   No AI model is claimed to be trained at this stage.

### What the agent should report after each milestone

Provide:

-   Files created or changed.
-   What works and how to run it.
-   Tests executed and their results.
-   Example metrics and qualitative observations, clearly tied to actual
    runs.
-   Known bugs, limitations, and risks.
-   The next smallest useful task, with explicit acceptance criteria.

------------------------------------------------------------------------

## 13. Immediate next action

**Begin with Milestone 1: implement and validate the OpenCV offline
stabilization baseline.**

Do not train the neural network until the baseline is runnable, its
transform conventions are tested, and there is a repeatable evaluation
procedure. This baseline will become the reference against which every
learned component is measured.
