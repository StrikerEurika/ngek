# ngek explained: geometry, estimation, smoothing, warping, evaluation, and the planned learned system

> **Roadmap (5 lines)**
> 1. §1 decomposes stabilization into *estimate motion → choose a smooth virtual path → warp*, separating implemented B1 from planned TCM-Net/fusion/real-time work.
> 2. §§2–3 define similarity geometry and derive how ORB correspondences + RANSAC yield one inter-frame transform per frame pair.
> 3. §§4–6 accumulate inter-frame transforms, low-pass the trajectory in `[tx,ty,θ,log_scale]`, and turn “smoothed minus observed” into a warp plus a crop.
> 4. §§7–8 generate synthetic clips with known virtual-camera poses and evaluate residual motion, retained area, and intentional-pan preservation.
> 5. §§9–11 specify — *only on paper so far* — TCM-Net, visual–inertial fusion, trajectory optimization, homography/mesh warping, and the causal real-time controller.

**Status truthfulness note (updated 2026-12-16).** §§2–8 describe code that exists and is tested (Milestone 1 / Baseline B1 plus the Phase-2 synthetic pipeline in `synthetic/`, 40 tests; see `README.md`). §§9–11 describe the research brief’s *proposed* stages (`docs/ai_camera_stabilization_research_brief_v1.md`, `docs/ai_camera_stabilization_plan_and_tasks_v1.md` Phases 3–7 now; Phase 2 data pipeline is implemented, real-dataset licensing still open — see `docs/dataset_survey.md`). No neural model has been trained; PyTorch is not yet a dependency (`pyproject.toml` lists only NumPy + OpenCV). Every formula is tagged:

- **[EXACT]** — follows by algebra from stated definitions/assumptions.
- **[APPROXIMATION]** — a modelling or numerical shortcut; error source named.
- **[ASSUMPTION]** — an assumption that must hold for the derivation; named explicitly.
- **[SPEC]** — proposed in the brief, not implemented in this repo; gaps flagged.

External papers named in the brief §11 (Yu et al. CVPR 2020 optical-flow learning; Shi et al. WACV 2022 deep online fused stabilization; Rao et al. WACV 2023 Sim2RealVS; StabNet TIP 2019; Deep-FVS) are a *reading/baseline list*, not code or results reproduced here. No claim about them is made beyond that listing.

---

## 1. Problem formulation and system decomposition

### 1. PURPOSE

Camera shake is unwanted high-frequency camera motion superimposed on intentional motion (a pan, a tracking move, a zoom). Stabilization must remove the former while preserving the latter, and must do so by *re-rendering* frames from a virtual camera that never existed. The central design decision in ngek — stated in the brief §2 — is to split the system into three independently testable parts:

1. a **motion estimator** (what transform relates successive frames?),
2. a **trajectory optimizer/controller** (what smooth virtual path do we wish we had taken?),
3. a **warper** (render each observed frame as if seen from the virtual pose).

That split is why a classical OpenCV baseline (B1) can exist today, and why a learned estimator (TCM-Net, §9) can later be swapped into stage 1 without rewriting stages 2–3.

### 2. MATH

**Notation (used throughout).**

- $i \in \{0,\dots,N-1\}$: frame index; $N$: frame count of a clip.
- $I_i \in \mathbb{Z}^{H\times W\times 3}$: frame $i$ (OpenCV reads BGR `uint8`; $H$ rows, $W$ columns, pixels).
- $\tau_i$: timestamp of frame $i$ in milliseconds, read in pass 1 via `CAP_PROP_POS_MSEC` (`stabilization/offline.py:168`). Output FPS = input FPS (`CAP_PROP_FPS`, fallback $30$ if the container reports $0$).
- $p=(x,y)^\top\in\mathbb{R}^2$: a pixel position, $x$ right, $y$ *down* (image coordinates — the sign convention that matters in §2).
- $T_i\in\mathbb{R}^{3\times3}$: inter-frame transform mapping a static world point’s pixels in frame $i-1$ to frame $i$ (§3). $T_0$ is unused/identity.
- $C_i\in\mathbb{R}^{3\times3}$: cumulative trajectory, frame-0 coordinates → frame-$i$ coordinates (§4).
- $S_i\in\mathbb{R}^{3\times3}$: smoothed/virtual trajectory (§5).
- $W_i=S_iC_i^{-1}$: compensation warp applied to frame $i$ (§6).

**Pipeline as one composition [EXACT, given the definitions of §§3–6].**

$$\hat T_i=\text{Estimate}(I_{i-1},I_i),\qquad
C_i=T_iC_{i-1},\qquad
S=\text{Smooth}(C),\qquad
\tilde I_i=\text{Crop}\bigl(\text{Warp}(I_i,\,W_i)\bigr),\quad W_i=S_iC_i^{-1}.$$

**Offline vs. real-time [definition].** Offline, all $N$ frames are available, so smoothing may use future frames (a centred window, §5). Real-time, at frame $i$ only $I_0,\dots,I_i$ are guaranteed; the controller must be causal (§11). The brief’s engineering target is 720p at 30 FPS real-time, i.e. a total budget of

$$\frac{1000\ \text{ms}}{30\ \text{fps}} = 33.3\ \text{ms/frame} \quad\textbf{[EXACT arithmetic]}$$

for capture + estimation + warping + rendering combined. At 30 fps the *entire* system, not just the network, gets 33.3 ms. That is a target to test, not a measured result.

**The frequency-separation assumption [ASSUMPTION].** B1’s smoother (§5) preserves intentional motion only insofar as intentional motion is *low-frequency* (slowly varying) and shake is *high-frequency* (rapidly varying). If a user intentionally snaps the camera quickly, the same low-pass that removes shake will also remove part of that snap. There is no theorem separating “intentional” from “unwanted” in a single trajectory — the brief’s rule “preserve intentional pans; do not optimize away all movement” is enforced only through this spectral heuristic. Flagged here once, invoked in §§5, 8, 11.

**Scene assumption [ASSUMPTION].** One global similarity explains all pixel motion. That is exact only for a planar scene viewed under small motion, or a distant scene under pure rotation+zoom. Parallax (near/far objects moving differently), rolling shutter, and independently moving foreground violate it — listed as known limitations in `README.md`, addressed (on paper) by the warping progression in §11.

### 3. EXAMPLE

The 33.3 ms budget in miniature: if capture+warp+encode cost 20 ms/frame, the motion estimator has $33.3-20=13.3$ ms. A centred offline smoother with radius $r=15$ (§5) needs 15 future frames; at 30 fps that is $15/30=0.5$ s of lookahead — free offline, forbidden in strict zero-lookahead real-time mode. This single number is why offline and real-time get different controllers (§11) sharing one estimator.

### 4. INTUITION

Shaky video is not “bad pixels”; it is a good recording made from a badly moving camera. If you can measure *how* the camera moved, you can mathematically undo the unwanted part by re-rendering each frame from a corrected viewpoint — the same way a tripod head could have moved smoothly in the first place. Splitting estimation, path choice, and rendering means each failure (bad matches, over-smoothing, border artifacts) can be localized to one stage and measured independently.

### 5. CONNECTION

§2 builds the transform algebra every later stage speaks. §3 fills in $\hat T_i$. §§4–6 turn $\{\hat T_i\}$ into $\tilde I_i$. §§7–8 supply ground truth and score the result. §§9–11 replace/learn each stage in turn.

---

## 2. Similarity geometry — `motion/transforms.py`

### 1. PURPOSE

Every quantity in ngek — estimator output, trajectory, warp — is a 2-D *similarity* transform (rotation + uniform scale + translation). This module fixes one shared representation (3×3 homogeneous matrix ⇔ parameter vector $[t_x,t_y,\theta,\log s]$) so the classical estimator (§3), the smoother (§5), and the future network (§9) all speak the same language. Unit tests (`tests/test_transforms.py`: round-trips, composition order, degenerate cases) pin the convention.

### 2. MATH

**Homogeneous coordinates [definition].** Embed pixel $p=(x,y)^\top$ as $\mathbf p=(x,y,1)^\top\in\mathbb R^3$. A transform acts as $\mathbf p' = T\mathbf p$; the pixel is recovered as $p'=(x'/w',\,y'/w')^\top$ where $(x',y',w')^\top=T\mathbf p$ (`apply_transform`, `motion/transforms.py:45-51`). For similarities/affines $w'\equiv1$ so the division is a no-op **[EXACT]**; it matters only for the future homographies of §11.

**Similarity parametrization [definition].** With $s=e^{\ell}>0$ a uniform scale ($\ell=\texttt{log\_scale}$), $\theta\in(-\pi,\pi]$ an angle in radians, and $t=(t_x,t_y)^\top$ in pixels:

$$R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{pmatrix},
\qquad
T(t_x,t_y,\theta,\ell)=\begin{pmatrix} sR(\theta) & t\\ 0\ 0 & 1\end{pmatrix}
=\begin{pmatrix} s\cos\theta & -s\sin\theta & t_x\\ s\sin\theta & s\cos\theta & t_y\\ 0&0&1\end{pmatrix}.$$

This is `similarity_to_matrix` (`motion/transforms.py:54-67`). $R$ is orthogonal with $\det R=\cos^2\theta+\sin^2\theta=1$, so $\det(sR)=s^2>0$: similarities preserve orientation and shape, change only size/position — 4 degrees of freedom $(t_x,t_y,\theta,\ell)$.

**Sign warning [EXACT consequence of $y$-down pixels].** A point $(1,0)$ maps under $R(\theta)$ to $(\cos\theta,\sin\theta)$. In ordinary math orientation ($y$ up) that is counter-clockwise; on screen ($y$ down) the positive-$\theta$ direction *appears clockwise*. The code’s docstring says exactly this. Every “rotation direction” claim in §§3–7 inherits it.

**Composition order [EXACT].** Applying $A$ then $B$ to a column vector: $B(A\mathbf p)=(BA)\mathbf p$. The code’s `compose(a,b)` returns `b @ a` — “maps through $a$ then $b$” (`transforms.py:31-33`). Matrix product is associative but **not commutative** (worked example below).

**Inverse [derived].** For $T=\begin{pmatrix}A&t\\0&1\end{pmatrix}$ with $A$ invertible, claim $T^{-1}=\begin{pmatrix}A^{-1}&-A^{-1}t\\0&1\end{pmatrix}$. Check by multiplication **[EXACT]**:

$$\begin{pmatrix}A&t\\0&1\end{pmatrix}\begin{pmatrix}A^{-1}&-A^{-1}t\\0&1\end{pmatrix}
=\begin{pmatrix}AA^{-1}&-AA^{-1}t+t\\0&1\end{pmatrix}=\begin{pmatrix}I&0\\0&1\end{pmatrix}.$$

For a similarity $A=sR$, $A^{-1}=\tfrac1s R^\top$ because $R^\top R=I$ **[EXACT]**, hence $T^{-1}=\begin{pmatrix}\tfrac1sR^\top&-\tfrac1sR^\top t\\0&1\end{pmatrix}$: invert = un-translate (rotated/scaled), un-rotate, un-scale. `invert` uses a general numerical inverse (`np.linalg.inv`), equivalent for non-singular $T$; a zero matrix raises `LinAlgError` (tested).

**Matrix → parameters [EXACT for true similarities].** Read the first column of $A=sR$: $(A_{11},A_{21})=s(\cos\theta,\sin\theta)$. Therefore

$$s=\sqrt{A_{11}^2+A_{21}^2},\qquad \theta=\operatorname{atan2}(A_{21},A_{11}),\qquad \ell=\log s,\qquad t=(T_{13},T_{23})^\top,$$

which is `matrix_to_similarity` (`transforms.py:70-84`). **[APPROXIMATION caveat]:** for a general affine/shear $A$, this reads only column 1 and *discards* the discrepancy with column 2 — an implicit projection onto the similarity family. It is exact exactly when $A$ is a scaled rotation, which is what `cv2.estimateAffinePartial2D` returns (§3).

### 3. EXAMPLE

Take the test-suite parameters $[t_x,t_y,\theta,\ell]=[12,-7,0.3,\log 1.2]$, so $s=1.2$ (`tests/test_transforms.py:42-45`):

$$T=\begin{pmatrix}1.2\cos0.3&-1.2\sin0.3&12\\1.2\sin0.3&1.2\cos0.3&-7\\0&0&1\end{pmatrix}
=\begin{pmatrix}1.1464&-0.3546&12\\0.3546&1.1464&-7\\0&0&1\end{pmatrix}.$$

Applying to $p=(10,0)$: $p'=(1.1464\cdot10+12,\;0.3546\cdot10-7)=(23.464,-3.454)$. Inverting first (§2 formula): $T^{-1}=\begin{pmatrix}0.7961&0.2463&-7.8295\\-0.2463&0.7961&8.5280\\0&0&1\end{pmatrix}$, and indeed $T^{-1}(23.464,-3.454)^\top=(10,0)^\top$ (round-trip; the suite asserts this to $10^{-9}$).

Order matters, concretely (suite, `test_transforms.py:35-39`): shift by $(5,3)$ then rotate $180^\circ$ sends $(1,1)\to(6,4)\to(-6,-4)$. Reverse the order: $(1,1)\to(-1,-1)\to(4,2)$. Same two transforms, different result — this is why `compose`’s argument order is documented and tested.

### 4. INTUITION

A similarity is “move, turn, zoom — uniformly.” Homogeneous coordinates turn that into one matrix multiplication, so chaining motions (accumulation, §4), undoing them (compensation, §6), and feeding them to OpenCV’s warper are all the same operation. Keeping the 4-parameter form alongside the matrix matters because *averaging* angles and scales is only sane in parameter space (§5), while *applying* transforms is only sane in matrix space.

### 5. CONNECTION

§3 estimates $T_i$ as matrices; §4 multiplies them; §5 converts the chain to $[t_x,t_y,\theta,\ell]$ rows, smooths, and converts back. The §9 network’s output head is defined to predict exactly this parameter vector.

---

## 3. Inter-frame motion estimation (Baseline B1) — `stabilization/offline.py:123-156`

### 1. PURPOSE

Stage 1 of §1: given two consecutive frames, estimate the single similarity $T_i$ that best explains how static-scene content moved, robustly enough that foreground objects and mismatches don’t poison it — and *know when it has failed* (blank/low-texture frames) instead of crashing.

### 2. MATH

**Pipeline [implemented].** Convert both frames to gray (`COLOR_BGR2GRAY`); detect ORB keypoints/descriptors (`cv2.ORB_create(nfeatures=max_features)`, default 2000); match descriptors with a brute-force Hamming matcher with cross-check (mutual nearest neighbours); keep the `max_matches` (default 500) lowest-distance matches; fit a similarity with `cv2.estimateAffinePartial2D(..., method=cv2.RANSAC)`; accept only if gates pass (§below), else return identity flagged `low_confidence`.

**Descriptors and distance [definition].** An ORB descriptor is a binary vector $d\in\{0,1\}^{256}$ (OpenCV default: 32 bytes — a library default, not set in this repo) **[external-library fact]**. Hamming distance is $d_H(d,d')=\sum_{k}\mathbb 1[d_k\neq d'_k]=\operatorname{popcount}(d\oplus d')$. Cross-check keeps pair $(a,b)$ only if $b$ is $a$’s nearest neighbour *and* $a$ is $b$’s (mutual-NN filter). Sorting by $d_H$ and truncating to 500 is a heuristic **[APPROXIMATION]**: it prefers well-separated corners, at the cost of discarding (possibly valid) matches.

**Least-squares similarity fit [derived].** Suppose correspondences $(p_j,q_j)$, $j=1..M$: $p_j$ in frame $i-1$, $q_j$ in frame $i$, model $q_j\approx sR(\theta)p_j+t$. Minimize $\sum_j\|q_j-sR p_j-t\|^2$.

*Step 1 — eliminate $t$.* Differentiating w.r.t. $t$ and setting to zero gives $t=\bar q-sR\bar p$, where $\bar p,\bar q$ are the centroids. (Exact: at the optimum the residuals sum to zero.) Substituting centred points $\tilde p_j=p_j-\bar p$, $\tilde q_j=q_j-\bar q$ reduces the problem to $\min_{s,\theta}\sum_j\|\tilde q_j-sR\tilde p_j\|^2$.

*Step 2 — expand.* $\|\tilde q-sR\tilde p\|^2=\|\tilde q\|^2+s^2\|\tilde p\|^2-2s\,\tilde q^\top R\tilde p$.

*Step 3 — the cross term in components.* Write $\tilde p=(x,y)$, $\tilde q=(u,v)$. Then $R\tilde p=(\cos\theta\,x-\sin\theta\,y,\ \sin\theta\,x+\cos\theta\,y)$, so

$$\tilde q^\top R\tilde p=\cos\theta\,(ux+vy)+\sin\theta\,(vx-uy).$$

Summing over $j$: $\sum_j\tilde q_j^\top R\tilde p_j=C_1\cos\theta+C_2\sin\theta$ with $C_1=\sum_j(u_jx_j+v_jy_j)$, $C_2=\sum_j(v_jx_j-u_jy_j)$.

*Step 4 — optimize.* For fixed $\theta$, differentiating in $s$: $2s\sum\|\tilde p\|^2-2(C_1\cos\theta+C_2\sin\theta)=0\Rightarrow s^*=(C_1\cos\theta+C_2\sin\theta)/S_{pp}$, $S_{pp}=\sum_j\|\tilde p_j\|^2$. Maximizing $C_1\cos\theta+C_2\sin\theta$ over $\theta$ gives amplitude $\sqrt{C_1^2+C_2^2}$ attained at $\theta^*=\operatorname{atan2}(C_2,C_1)$. Hence **[EXACT for the all-inlier least-squares problem]**:

$$\boxed{\ \theta^*=\operatorname{atan2}(C_2,C_1),\qquad s^*=\frac{\sqrt{C_1^2+C_2^2}}{S_{pp}},\qquad \ell^*=\log s^*,\qquad t^*=\bar q-s^*R(\theta^*)\bar p.\ }$$

(2 point-pairs = 4 equations determine the 4 unknowns $(t_x,t_y,\theta,\ell)$ **[EXACT counting]**, so the minimal RANSAC sample is 2 correspondences.)

**RANSAC [probabilistic; threshold is OpenCV-internal].** Repeatedly: sample a minimal subset, fit as above, count *inliers* (correspondences whose residual passes OpenCV’s internal threshold — not set anywhere in this repo, so treat the threshold as unspecified **[gap]**), keep the best consensus set and refit. If inlier fraction is $w$ and each trial draws $m=2$ correspondences independently, one trial is all-inlier with probability $w^m$; after $k$ independent trials **[APPROXIMATION: independence, sampling with replacement]**

$$P(\text{at least one clean sample})=1-(1-w^m)^k.$$

**Acceptance gates and confidence [implemented, `offline.py:135-156`, defaults in `configs/offline_stabilizer.json`].** Fail → identity + `low_confidence=True` if: descriptors/keypoints missing or $<\texttt{min\_matches}=12$; matches $<12$; RANSAC returns nothing; inliers $<\texttt{min\_inliers}=8$; or inlier ratio $\hat w=n_{\text{inliers}}/n_{\text{matches}}<\texttt{min\_inlier\_ratio}=0.3$. On success, `confidence` $=\hat w$. Note $\hat w$ is computed *after* truncation to the 500 best matches, so it is a confidence proxy, not a calibrated probability **[APPROXIMATION]**.

**Direction/sign [EXACT given the convention].** `estimateAffinePartial2D(pts_prev, pts_curr)` returns $T$ with $p_{\text{curr}}\approx T\,p_{\text{prev}}$ for a static point: *content* motion in image coordinates, i.e. the inverse of physical camera motion (camera pans right → content shifts left). This inverse relationship is the same one appearing in the synthetic generator (§7).

### 3. EXAMPLE

*Least squares recovers an exact transform.* Let the true motion be $t=(2,3)$, $\theta=0$, $s=1$, with correspondences $(0,0)\!\to\!(2,3)$, $(1,0)\!\to\!(3,3)$, $(0,1)\!\to\!(2,4)$. Centroids: $\bar p=(\tfrac13,\tfrac13)$, $\bar q=(\tfrac73,\tfrac{10}3)$. Centred cross-sums: $C_1=\tfrac43$, $C_2=0$, $S_{pp}=\tfrac43$. Then $\theta^*=\operatorname{atan2}(0,\tfrac43)=0$, $s^*=\sqrt{(4/3)^2}/(4/3)=1$, $t^*=\bar q-\bar p=(2,3)$. Exact recovery, as the derivation promises (noiseless data).

*RANSAC odds.* With inlier ratio $w=0.3$ (the gate threshold) and $k=100$ trials: $P=1-(1-0.3^2)^{100}=1-0.91^{100}\approx0.99992$. Even a mediocre inlier fraction is found reliably — *provided* trials are independent and some minimal sample is clean; heavy repeated texture breaks both (§8/drift caveat in README).

*Gate arithmetic.* 400 matches, 100 inliers: $n_{\text{inliers}}=100\ge8$ but $\hat w=0.25<0.3$ → rejected, identity returned. 400 matches, 160 inliers: $\hat w=0.4$ → accepted with confidence $0.4$. Blank frames: no keypoints → “too few keypoints”, confidence $0$ (tested: 9/9 pairs flagged on a blank clip, no crash).

### 4. INTUITION

ORB + Hamming matching proposes thousands of candidate point correspondences; most are right on textured scenes. Least squares alone would be dragged by the wrong ones, so RANSAC’s bet — “a correct model explains *many* points; a wrong one explains few” — plus closed-form refitting on the consensus set gives a motion estimate that tolerates a large outlier minority. The gates convert “suspicious” estimates into a visible identity fallback rather than silent garbage propagating into the trajectory.

### 5. CONNECTION

Pass 1 (`_first_pass`) runs this on every consecutive pair, storing only the $2\times3$ transforms, timestamps, and confidence flags — $O(N)$ numbers, never all frames in memory. The $\{\hat T_i\}$ feed accumulation (§4). Diagnostics JSON records per-pair params/confidence/counts for §§7–8.

---

## 4. Cumulative trajectory accumulation — `stabilization/trajectory.py:37-51`

### 1. PURPOSE

Per-pair transforms $\hat T_i$ are *relative*. Stabilization needs each frame’s pose relative to a fixed reference (frame 0) so that “smoothness” can be defined on the camera’s path, not on frame-to-frame jitters.

### 2. MATH

**Definition [implemented].** $C_0=I_3$ and

$$C_i = T_i\,C_{i-1},\qquad i\ge1,$$

i.e. `accumulate_trajectory` composes left-to-right (`traj[i] = to_homogeneous(arr[i]) @ traj[i-1]`). $C_i$ maps frame-0 pixel coordinates to frame-$i$ coordinates.

**Proof by induction [EXACT].** Base: $C_0=I$ maps frame 0 to itself. Step: a static point has frame-0 coordinates $p_0$ and frame-$i$ coordinates $p_i=C_{i-1}p_0$ (induction hypothesis). By definition of $T_i$ (§3), $p_i$ in frame $i$ is $T_i p_{i-1}=T_iC_{i-1}p_0$. Hence $C_i=T_iC_{i-1}$. ∎

**Error compounding [APPROXIMATION/heuristic, no bound claimed].** If $\hat T_i=T_iE_i$ with small error matrices $E_i\approx I+\varepsilon_i$, then $\hat C_N=\hat T_N\cdots\hat T_1$ accumulates all $\varepsilon_i$ (conjugated through later factors). There is no drift correction in B1; long pans on repetitive texture are the documented risk. **[ASSUMPTION]** per-pair errors are small and unbiased enough that the smoothed path (§5) is meaningful.

### 3. EXAMPLE

Pure translation (suite `test_trajectory.py:24-28`): step $(10,0)$ px/frame over 4 frames gives $C$ translations $(0,0),(10,0),(20,0),(30,0)$ — the recurrence telescopes.

Non-commutativity, numerically: $T_1=$ translate $(10,0)$, $T_2=$ rotate $90^\circ$ (matrix $\begin{pmatrix}0&-1&0\\1&0&0\\0&0&1\end{pmatrix}$). Then $C_2=T_2T_1$ has translation $R(\pi/2)(10,0)^\top=(0,10)^\top$. The reversed product $T_1T_2$ would have translation $(10,0)$. Intuition: “move then turn” leaves you displaced along the *turned* axis; order is physics, not bookkeeping.

### 4. INTUITION

Chaining relative motions is dead reckoning: each step is measured in the frame you’re currently standing in, so composition must apply the newest step *outside* (left of) everything before it. The cumulative path is the odometry trace whose jaggedness we will smooth away next.

### 5. CONNECTION

`trajectory_to_params` converts each $C_i$ to $[t_x,t_y,\theta,\ell]_i$ rows; §5 smooths those rows; §6 needs both $C_i$ and its smoothed twin $S_i$.

---

## 5. Trajectory smoothing — `stabilization/trajectory.py:69-93`

### 1. PURPOSE

Replace the jagged cumulative path $C$ by a smooth virtual path $S$ that follows the intentional (low-frequency) motion but not the shake (high-frequency), by low-pass filtering in parameter space. Default radius $r=15$ frames.

### 2. MATH

**Why parameter space [EXACT for true similarities].** Averaging matrices element-wise does not average motions: the mean of two rotation matrices is a shrunk/sheared matrix, not a rotation. Averaging $(t_x,t_y,\theta,\ell)$ and rebuilding via §2’s formula always yields a valid similarity. Two coordinates need care:

- *Angle unwrapping.* `matrix_to_similarity` returns $\theta\in(-\pi,\pi]$; a steadily rotating camera crosses the $\pm\pi$ seam and the raw sequence jumps by $\approx2\pi$ although the true rotation is continuous. `np.unwrap` chooses integers $k_i$ so consecutive differences satisfy $|\Delta\theta'_i|\le\pi$: $\Delta\theta'_i=((\Delta\theta_i+\pi)\bmod 2\pi)-\pi$, then cumulatively sums **[definition of unwrap]**. Smoothed $\theta$ stays unwrapped (rebuilding $R(\theta)$ is $2\pi$-periodic, so this is harmless).
- *Log-scale.* Averaging $\ell=\log s$ and exponentiating gives the *geometric* mean of scales, $\exp(\overline{\log s})=\bigl(\prod s_i\bigr)^{1/M}$ **[EXACT algebra]**. Zoom-in-then-out by reciprocal factors ($\ell=\pm a$) averages to $\ell=0$ (no net zoom) — the multiplicative symmetry the additive mean of scales lacks.

**Moving average [implemented].** With kernel $w_k=\frac1{2r+1}$, $k=-r..r$:

$$\tilde\varphi_i=\frac1{2r+1}\sum_{k=-r}^{r}\varphi_{i+k},\qquad \varphi=[t_x,t_y,\theta_{\text{unwrapped}},\ell]^\top,$$

where out-of-range indices are filled by edge replication (`np.pad(..., mode="edge")`: $\varphi_{<0}:=\varphi_0$, $\varphi_{\ge N}:=\varphi_{N-1}$). Radius $0$ ⇒ identity (tested: compensation becomes $I$).

**Frequency response [derived].** The symmetric kernel’s response at angular frequency $\omega$ (rad/frame) is the geometric-series sum

$$H(\omega)=\frac1{2r+1}\sum_{k=-r}^{r}e^{-i\omega k}=\frac1{2r+1}\cdot\frac{\sin\bigl((2r+1)\omega/2\bigr)}{\sin(\omega/2)},\qquad H(0)=\lim_{\omega\to0}H(\omega)=1\ \textbf{[EXACT]}.$$

$H(0)=1$: constant/very-slow components pass unchanged. $|H(\omega)|$ decays (with sidelobes — a boxcar is a crude low-pass **[APPROXIMATION]**) for rapid components.

**Pan preservation, interior [EXACT].** For a linear ramp $\varphi_i=ai+b$ (constant-velocity pan), the centred average over a symmetric window is $ai+b+a\cdot\frac1{2r+1}\sum k = ai+b$, since $\sum_{k=-r}^r k=0$. So interior intentional pans pass *exactly*; only shake (and edges, below) are altered. At the edges, replication breaks the symmetry: e.g. the first output averages $r$ copies of $\varphi_0$ against future values, pulling it toward $\varphi_0$ — the documented “edge flattening” of intentional motion over the first/last $r$ frames **[EXACT consequence of the padding choice]**.

### 3. EXAMPLE

Toy (radius $r=1$, kernel length 3). Cumulative $t_x$ = pan $10$/frame plus alternating shake $(0,+6,-6,+6,-6,0)$: raw $x=[0,16,14,36,34,50]$. Edge-padded smoothing: interior outputs are means of triples: $(0{+}16{+}14)/3=10.0$, $(16{+}14{+}36)/3=22.0$, $(14{+}36{+}34)/3=28.0$, $(36{+}34{+}50)/3=40.0$ — residuals vs the true pan $(10,20,30,40)$ shrink from $(6,-6,6,-6)$ to $(0,2,-2,0)$. The first frame becomes $(0{+}0{+}16)/3=5.33$ instead of $0$: edge flattening, visible and quantified.

Frequency check against the test suite’s shake $8\sin(2\pi t/5)$ (period 5 frames, $r=10$, length 21): $\omega=2\pi/5$, $H=\sin(21\omega/2)/(21\sin(\omega/2))\approx0.0476$. Predicted residual amplitude $8\times0.0476\approx0.38$ px — the suite’s assertion (smoothed residual std $<\tfrac12$ raw, pan preserved within tolerance over 61 frames) is consistent with this attenuation.

Angle unwrap miniature: raw $\theta=[3.00,\,3.13,\,-3.13]$ (crossing $\pi$). True step $\approx+0.03$; naïve average of the last two is $\approx0$ (catastrophic). Unwrapped: $[3.00,\,3.13,\,3.153]$; averaging behaves. The suite asserts a $3.0\to3.6$ ramp across the seam smooths to itself within $0.05$ rad.

Log-scale miniature: scales $1$ and $e^{0.2}\approx1.2214$. Geometric mean $e^{0.1}\approx1.1052$ vs arithmetic mean $1.1107$ — close here, but only the geometric mean treats $s$ and $1/s$ symmetrically.

### 4. INTUITION

A cumulative trajectory is a 1-D signal per parameter. Intentional pans are its slow trend; hand shake is fast oscillation around that trend. A centred boxcar is the simplest trend-follower: it cannot tell *why* the camera moved, only *how fast* — which is precisely the §1 spectral assumption, with its failure mode (fast intentional moves get smoothed too) built in.

### 5. CONNECTION

$S=\text{params\_to\_trajectory}(\tilde\varphi)$ replaces $C$ as the virtual path. §6 warps frame $i$ from pose $C_i$ to pose $S_i$; the *difference* $S_iC_i^{-1}$ is exactly the shake at frame $i$ (plus estimation noise), and nothing else — intentional motion cancels because both paths share it.

---

## 6. Compensation warp and crop — `stabilization/trajectory.py:96-133`, `offline.py:193-220`

### 1. PURPOSE

Rendering: produce frame $i$ as it would have looked from the smoothed virtual camera $S_i$, and remove the invalid border that warping creates — trading field of view for the absence of black/streaked edges.

### 2. MATH

**Compensation transform [derived from §4 definitions].** $C_i$ maps frame-0 coordinates to frame-$i$ coordinates, so $p_0=C_i^{-1}p_i$ expresses an observed frame-$i$ pixel in reference coordinates. The virtual frame-$i$ pixel is $p_i^*=S_ip_0$. Chaining:

$$\boxed{\ W_i=S_i\,C_i^{-1},\qquad p_i^*=W_ip_i\ }\qquad\textbf{[EXACT given }C,S\textbf{].}$$

Sanity limits: if $S_i=C_i$ (no smoothing, radius 0, or no shake), $W_i=I$ — frame untouched (tested). If $S_i=I$ (perfectly locked-off virtual camera), $W_i=C_i^{-1}$ fully undoes observed motion. `cv2.warpAffine` receives $W_i$’s top $2\times3$ rows directly (code comment: default flags treat the matrix as source→destination). Border fill (`replicate` default / `reflect` / `constant`) affects only pixels sampled outside the source — those are then cropped away, so the choice mostly matters when the crop cap binds (below).

**Crop margins [implemented heuristic].** Let frame corners $\mathcal K=\{(0,0),(W{-}1,0),(W{-}1,H{-}1),(0,H{-}1)\}$. For every $W_i$, map corners forward and measure excursions:

$$d_x=\max_{i,\,k\in\mathcal K}\bigl|(W_ik)_x-k_x\bigr|,\qquad d_y=\max_{i,\,k\in\mathcal K}\bigl|(W_ik)_y-k_y\bigr|,$$
$$m_x=\min\bigl(\lceil d_x\rceil,\lfloor W f_{\max}\rfloor\bigr),\qquad m_y=\min\bigl(\lceil d_y\rceil,\lfloor H f_{\max}\rfloor\bigr),\qquad f_{\max}=0.2\ \text{(default)},$$

output size $(W-2m_x)\times(H-2m_y)$, retained-area ratio $=(W-2m_x)(H-2m_y)/(WH)$ **[EXACT arithmetic from the definitions]**. **[APPROXIMATION caveats]:** (i) using the single worst corner excursion as a *symmetric* margin over-crops the opposite side — sufficient-intent, not tight; (ii) when $d_x>Wf_{\max}$ the clamp binds and invalid border may remain visible — the cap trades correctness for not cropping the frame away (suite: a $10000$ px shift clamps to $m_x=\lfloor320\cdot0.2\rfloor=64$).

### 3. EXAMPLE

Translations only: $C_i$ = shift $(10,0)$ (accumulated pan+shake), $S_i$ = shift $(9,0)$ (smoothed). Then $W_i=S_iC_i^{-1}$ = shift $(9-10,0)=(-1,0)$: every pixel is resampled 1 px left — precisely removing the 1 px by which the real camera overshot the smooth path, while the shared 9-vs-10 intentional pan is untouched.

Crop: constant warp shift $(15,5)$ on $320\times240$ (suite): $d_x=15$, $d_y=5$ ⇒ margins $(15,5)$, output $290\times230$, retained $290\cdot230/(320\cdot240)\approx86.8\%$. Real rotations do worse: a warp rotating by $\theta=0.01$ rad about the origin moves corner $(319,0)$ to $(318.98,3.19)$ and $(0,239)$ to $(-2.39,238.99)$, so $d=(2.41,3.19)$ ⇒ margins $(3,4)$ — margins grow with distance from the origin/centre, which is why the README’s synthetic runs retain only 59–68% of area (max excursion over all 60 frames, capped at 20% per axis).

### 4. INTUITION

Warping by $W_i$ is a change of viewpoint, not a filter: it asks “what would this frame have contained from the smooth path’s pose?” The shake *is* the discrepancy $C_i$ vs $S_i$, so the warp is automatically zero when there is no shake and large exactly where the camera strayed. Cropping is the price of asking a finite image a question about pixels it never recorded.

### 5. CONNECTION

Pass 2 re-reads the input file (frame count is asserted equal across passes), warps, centre-crops, writes `mp4v` at input FPS. §7 generates the ground-truth poses that §§3–6 implicitly estimate; §8 scores the output.

---

## 7. Synthetic ground truth — `scripts/generate_test_clips.py`

### 1. PURPOSE

No real footage is bundled. To *know* the correct answer (rare in stabilization), the repo films a large static canvas with a virtual camera whose pose = intentional motion ∘ shake, records the exact poses to CSV, and includes a deliberate failure case (low texture). This mirrors the brief §4 synthetic-shake design at small scale.

### 2. MATH

**World and camera [implemented].** Canvas $1280\times720$ (textured: 400 random shapes + 3000 speckles, seed-parameterized; or a smooth $110\!\to\!145$ horizontal gradient for `low_texture`). Frames $320\times240$, 30 fps, $N=60$. Per-frame virtual pose $(c_x,c_y,\theta,s)$: camera centre in canvas pixels, roll, scale. Base centre $(640,360)$.

**Intentional component [exact formulas from `camera_poses`].** With $t$ in frames:

| scenario | $c_x$ intentional | $c_y$ intentional | $\theta$ | $s$ |
|---|---|---|---|---|
| `pan_shake` | $640+\text{linspace}(-180,180)$ | $360+25\sin(2\pi t/60)$ | $0$ | $1$ |
| `rotation_shake` | $640+40\sin(2\pi t/45)$ | $360+30\cos(2\pi t/50)$ | $0$ (+extra shake) | $1$ |
| `zoom_pan` | $640+\text{linspace}(-120,120)$ | $360+\text{linspace}(-40,40)$ | $0$ | $\text{linspace}(1.15,0.85)$ |
| `low_texture` | $640+\text{linspace}(-60,60)$ | $360$ | $0$ | $1$ |

**Shake component [implemented].** Per axis with amplitude $a$ ($a_{cx}=6$ px, $a_{cy}=5$ px, $a_\theta=0.035$ rad $\approx2.0^\circ$, plus $0.02$ rad extra for `rotation_shake`):

$$\text{shake}_a(t)=a\sin\!\bigl(\tfrac{2\pi t}{7}+\phi_1\bigr)+0.6a\sin\!\bigl(\tfrac{2\pi t}{3.1}+\phi_2\bigr)+0.4a\,\frac{n(t)}{\operatorname{std}(n)},\quad \phi_1,\phi_2\sim U[0,2\pi),$$

where $n$ is white noise smoothed by a length-3 boxcar (`mode="same"`). Periods 7 and 3.1 frames at 30 fps are 4.3 Hz and 9.7 Hz — squarely in the §5 smoother’s stop-band for $r=15$. Dividing by the *sample* std makes the noise term approximately unit-variance **[APPROXIMATION]**. Final pose: components add, $c_x=c_x^{\text{int}}+\text{shake}_{6}$, etc. Note the brief writes $T_t=T_{\text{intentional},t}\,T_{\text{shake},t}$; the implementation adds pose parameters (translations/angles add commutatively; scale is never shaken) — equivalent for this decomposition, not a general matrix product **[implementation note]**.

**Rendering = inverse map [derived].** For destination (frame) pixel $p$ and frame centre $o=(160,120)$:

$$q = \underbrace{sR(\theta)}_{\text{rot}}\,(p-o)+c,\qquad c=(c_x,c_y)^\top,$$

implemented as $m=[\,sR\ |\ c-sR\,o\,]$ passed to `warpAffine(..., flags=WARP_INVERSE_MAP)`: OpenCV *samples* the canvas at $q$ for each output $p$. Centre check **[EXACT]**: $p=o\Rightarrow q=c$ — the frame centre always shows the canvas point under the camera centre. Solving for a fixed world point’s frame position, $p=o+s^{-1}R^\top(q-c)$: increasing $c_x$ by $\Delta$ shifts content by $-s^{-1}R^\top(\Delta,0)^\top$ — camera-right ⇒ content-left, the §3 sign again. Also note $s>1$ samples a *wider* canvas span per pixel (zoom-out appearance); the CSV column is named `scale`/`zoom factor` per this sampling convention. Ground truth written per frame: `frame,cx,cy,theta_rad,scale` (`<name>.poses.csv`).

### 3. EXAMPLE

Pose $(c_x,c_y,\theta,s)=(460,360,0,1.15)$ (a `zoom_pan`-like first frame, worked by hand): $o=(160,120)\mapsto q=(460,360)$; pixel $p=(260,120)$ (100 px right of centre) $\mapsto q=(460+1.15\cdot100,\,360)=(575,360)$. Next frame with $c_x$ increased by $6$ (shake step, $\theta=0,s=1$): the canvas point previously at frame position $(200,120)$ now appears at $(194,120)$ — content moves $-6$ px while the camera moves $+6$ px. B1 should estimate $T$ with $t_x\approx-6$ for such a pair; §3’s estimator measures content motion, §7’s CSV records camera motion, and the minus sign is the dictionary between them.

### 4. INTUITION

A canvas + moving window is a camera that can be wrong in exactly known ways. Because poses are composed (slow intentional trend + fast multi-sinusoid shake), the synthetic data encodes the same frequency-separation assumption as the smoother — which makes it a clean unit test of the pipeline, but also means success here does *not* prove success where intentional and unwanted motion share frequencies (real footage still pending, Phase 7).

### 5. CONNECTION

Clips (`pan_shake`, `rotation_shake`, `zoom_pan`, `low_texture`) are the inputs on which §8’s reported metrics were measured. The Phase-2 plan extends this generator toward the brief’s sample schema (frames, gyro, `motion_gt`, confidence, valid mask, timestamps; §9) with by-source 70/15/15 splits — not yet implemented.

---

## 8. Evaluation — `scripts/evaluate_stabilization.py`, README results table

### 1. PURPOSE

Quantify, comparably across clips: residual shake after stabilization, intentional-motion preservation, crop cost, and failure rate — without ground-truth poses (yet).

### 2. MATH

For a video, re-run B1’s estimator (§3) on consecutive frames → inter-frame params $(\hat t_x,\hat t_y,\hat\theta,\hat\ell)_i$. Statistics **[definitions, `evaluate_stabilization.py:57-88`]**, over $i=1..N-1$:

$$\overline{|t_x|}=\tfrac1{N-1}\textstyle\sum_i|\hat t_{x,i}|,\quad
\overline{|t_y|},\ \overline{|\theta|}\ (\text{reported in degrees}),\quad
\bar t_x=\tfrac1{N-1}\textstyle\sum_i\hat t_{x,i}\ (\text{signed mean}),$$
$$d_{95}=\operatorname{percentile}_{95}\bigl\{\sqrt{\hat t_{x,i}^2+\hat t_{y,i}^2}\bigr\},\qquad
\text{reduction}=100\cdot\frac{\text{before}-\text{after}}{\text{before}}\ \%,\qquad
\text{retained}=\frac{W_{\text{out}}H_{\text{out}}}{W_{\text{in}}H_{\text{in}}}.$$

Two different questions use two different means: $\overline{|t_x|}$ (magnitude of jitter) drops if shake is removed; signed $\bar t_x$ should stay similar if intentional pan is preserved (shake averages out in the signed mean). **[Caveat — metric circularity, stated in code/README]:** residual motion is re-estimated with the *same* ORB+RANSAC estimator used to stabilize, so reductions are relative/optimistic — the evaluator shares the stabilizer’s blind spots (e.g. it cannot see motion ORB cannot track). Comparison against §7’s CSV poses (converting camera poses to content trajectories via §7’s inverse map) is future work (Phases 2/7). **[APPROXIMATION]** throughout: estimator noise is part of every number.

### 3. EXAMPLE

Reported 2026-12-15 run (60 f @ 30 fps, $320\times240$, default config; from `README.md`):

| clip | retained | $\overline{|t_x|}$ | $\overline{|t_y|}$ | $\overline{|\theta|}$ | $d_{95}$ |
|---|---|---|---|---|---|
| `pan_shake` | 68% | −31% | −89% | −94% | −66% |
| `rotation_shake` | 59% | −77% | −86% | −94% | −88% |
| `zoom_pan` | 64% | −57% | −44% | −94% | −74% |
| `low_texture` | 100% | 0% | 0% | 0% | 0% (59/59 low-confidence, identity fallback — documented failure) |

Check the retained figure: $264\cdot198/(320\cdot240)=52272/76800\approx68.1\%$ ✓. Check the signed-vs-absolute distinction on `pan_shake`: mean $t_x$ goes $-5.87\to-5.24$ px/frame (89% of magnitude, same sign — pan preserved) while $\overline{|t_x|}$ falls 31% — both true, because removed shake contributed to the absolute mean but cancelled in the signed mean. Reading only one statistic would mislead.

### 4. INTUITION

Stabilization quality is three trade-offs wearing one costume: less residual jitter (good), more crop (bad), less intentional motion (bad). The metric set separates them: absolute means + $d_{95}$ for jitter (including worst moments), signed means for preservation, retained area for cost, low-confidence counts for honesty about failures.

### 5. CONNECTION

B1 is now a fixed yardstick: B2 (optical flow), B3 (visual TCM-Net), B4 (visual+IMU), B5 (final) in the brief §7 must beat these numbers *and* the §7 ground-truth comparison once built. Hypotheses H1–H3 (temporal learning helps in hard scenes; gyro fusion helps under blur/low texture; adaptive smoothing beats fixed) are stated in the brief as hypotheses to test on held-out data — currently untested.

---

## 9. TCM-Net: learned visual motion estimation **[SPEC — brief §§3, 5; Phase 3, not implemented]**

### 1. PURPOSE

Replace/augment §3’s hand-crafted estimator with a network that predicts the same $[t_x,t_y,\theta,\ell]$ (+confidence) from frames, hoping for robustness where ORB fails (blur, low texture, large displacement). The brief is explicit: build B1 first, train nothing end-to-end (no frame generation) — the network only *estimates motion*; §§4–6 still do trajectory + rendering.

### 2. MATH

**I/O specification [SPEC].** Input: sequence of frames $I_{t-L+1..t}$, $I\in\mathbb R^{3\times H\times W}$; prototype $L=3$ frames at $256\times256$, later $L=16$–$32$. Target per step: $\varphi_t=[t_x,t_y,\theta,\ell]_t$ (§2 params, shared representation by design) and a confidence/uncertainty scalar $c_t$ (**target definition unspecified in the brief — a spec gap**; candidates: B1-style inlier ratio, or a learned heteroscedastic variance. Do not confuse the choice with an implemented label.)

**Architecture [SPEC, abstract form].** Encoder $\Phi_\psi:\mathbb R^{3\times256\times256}\to\mathbb R^{d}$ (ResNet18 baseline; MobileNetV3 lightweight variant; optional optical-flow input features) applied per frame (or per frame-pair), temporal module (GRU; bidirectional GRU / temporal transformer for offline), linear head:

$$x_t=\Phi_\psi(I_t)\ \text{(or }\Phi_\psi(I_{t-1},I_t)\text{)},\qquad h_t=\mathrm{GRU}(x_t,h_{t-1}),\qquad \hat\varphi_t=W_o h_t+b_o\in\mathbb R^4,\qquad \hat c_t=\sigma(w_c^\top h_t+b_c).$$

(GRU internal gating is a standard definition, not specified in the repo; the brief pins only encoder/temporal choices and shapes above.) Starting config [SPEC]: PyTorch, AdamW, lr $10^{-4}$, weight decay $10^{-4}$, batch 8–16, mixed precision, best-validation checkpointing, full logging of seeds/data versions/hardware.

**Training losses [SPEC — brief §5 Stage B candidate; terms defined here, weights $\lambda$ untuned].** Let $\varphi_t$ be ground-truth cumulative-trajectory params (from §7-style synthetic labels first) and $\hat\varphi_t$ predictions. Using finite differences on the *trajectory* (brief: “consistent trajectory representations; don’t penalize arbitrary matrix-element differences”):

$$v_t=\varphi_{t+1}-\varphi_t,\qquad a_t=v_{t+1}-v_t,\qquad j_t=a_{t+1}-a_t\quad(\text{velocity, acceleration, jerk}),$$
$$\mathcal L=\lambda_m\mathcal L_{\text{motion}}+\lambda_v\mathcal L_{\text{velocity}}+\lambda_a\mathcal L_{\text{acceleration}}+\lambda_j\mathcal L_{\text{jerk}}+\lambda_c\mathcal L_{\text{crop}},\qquad \mathcal L_{\text{motion}}=\tfrac1T\textstyle\sum_t\|\hat\varphi_t-\varphi_t\|^2,\ \text{etc. on }(\hat v,v),(\hat a,a),(\hat j,j)\ \textbf{[candidate definitions]}.$$

**[Open issue, flagged]:** $\|\cdot\|^2$ mixes pixels ($t_x,t_y$), radians ($\theta$), and dimensionless $\ell$ — raw MSE is dominated by translation. Any real implementation must normalize per-component (e.g. standardization or a geometric point-reprojection error $\sum_k\|T(\hat\varphi)p_k-T(\varphi)p_k\|^2$ over probe points $p_k$). The brief does not fix this; treat the loss above as a template, not a recipe. Angle differences must also respect wrap-around ($\theta$ differences mod $2\pi$, cf. §5 unwrap) **[EXACT requirement]**.

**Stage plan [SPEC].** A: supervised estimation on synthetic shake (exact §7-style labels), compare vs B1/B2 estimators. B: tune trajectory/loss balance (fidelity vs smoothness vs crop vs distortion). C: add IMU (§10). Ablations: visual-only vs +GRU vs +flow vs +IMU.

### 3. EXAMPLE

Toy $T=3$ trajectory (units: px, px, rad, log). Ground truth $\varphi=[(0,0,0,0),(2,0,0.01,0),(4,0,0.02,0)]$ (steady pan+slow rotation); prediction $\hat\varphi=[(0,0,0,0),(2.5,0,0,0),(3.5,0,0.03,0)]$.

- Motion errors: $(0,0,0,0)$, $(0.5,0,-0.01,0)$, $(-0.5,0,0.01,0)$ ⇒ per-element MSE $=\frac{0.25+0.0001+0.25+0.0001}{12}\approx0.0417$ (a meaningless mixed-unit number — exactly the open issue above).
- Velocities: $v=[(2,0,.01,0),(2,0,.01,0)]$, $\hat v=[(2.5,0,0,0),(1,0,.03,0)]$ ⇒ velocity MSE $\approx0.1563$.
- Accelerations: $a=(0,0,0,0)$ (constant velocity), $\hat a=(-1.5,0,0.03,0)$ — the prediction *jittered* (fast then slow) even though its positions are close. This is why $\mathcal L_{\text{jerk/acceleration}}$ exist: position error alone cannot see temporal implausibility, which is what §5’s smoother would otherwise have to hide.

### 4. INTUITION

A per-frame CNN sees two blurry images and must guess the shift; a temporal module sees the *pattern* of shifts and can interpolate through frames where vision momentarily fails — the same reason §4’s accumulation + §5’s smoothing help classically. Learning buys features tuned to motion (including flow-like cues) instead of hand-designed corners, at the cost of needing labelled synthetic data whose §1 spectral assumptions it will inherit.

### 5. CONNECTION

TCM-Net is a drop-in replacement for `estimate_motion` (§3): same $\hat T_i$ output, same gates conceptually (confidence $\hat c_t$ vs inlier ratio), then §§4–6 unchanged. That modularity is the point of the §1 decomposition — and why B1 had to exist first as the comparison (H1).

---

## 10. Visual–inertial fusion **[SPEC — brief §3; Phase 4, not implemented]**

### 1. PURPOSE

Gyroscopes measure camera rotation directly, at high rate, immune to blur/low texture. Fusion aims to keep §3/§9 vision when it works and fall back on gyro rotation when it doesn’t — without pretending the gate alone solves synchronization or calibration (brief’s warning).

### 2. MATH

**Notation [SPEC].** Gyro samples $(s_j,\omega_j^{\text{meas}})$: timestamp $s_j$ (sec), angular velocity $\omega_j\in\mathbb R^3$ in rad/s, in the IMU frame. Unknowns the brief lists: camera↔IMU rotation calibration $R_{CI}$, timestamp offset $\delta$ (gyro time $s$ aligns to frame time $s+\delta$), slowly varying bias $b_g$, noise/dropouts. Frames give timestamps $\tau_i$ (§1); fusion requires resampling gyro onto frame times — an interpolation **[APPROXIMATION]**.

**Gyro integration [derived; trapezoid].** Bias-corrected angular velocity $\omega(s)-b_g$. Angle increment between frames, component-wise:

$$\Delta\theta=\int_{t}^{t+\Delta t}\bigl(\omega(s)-b_g\bigr)ds\ \approx\ \sum_j\tfrac12\bigl(\omega_j+\omega_{j+1}-2b_g\bigr)\,\Delta s_j\qquad\textbf{[APPROXIMATION: trapezoid error }O(\Delta s^3\omega'')\text{ per step; exact for constant }\omega\textbf{].}$$

For a 3-D rotation increment, $\Delta R=\exp([\Delta\theta]_\times)$ (matrix exponential of the skew matrix) **[standard definition]**; only the $z$-component (roll about the optical axis) feeds the 2-D similarity $\theta$ directly — full use needs the §11 homography machinery. Gyroscopes give no absolute position/translation: monocular vision alone likewise cannot recover absolute translation + depth without assumptions (brief §3) **[fundamental limitation, not an implementation gap]**.

**Fusion gate [SPEC, brief §3 eqs.].** Visual feature $v\in\mathbb R^d$, gyro feature $g\in\mathbb R^d$ (projected to a *common* dimension $d$ — alignment projections are part of the model, unspecified in detail), validity/confidence inputs appended in practice:

$$z=\sigma\bigl(W[v;g]+b\bigr)\in\mathbb R^d,\qquad f=z\odot v+(1-z)\odot g,\qquad \sigma(u)=\frac1{1+e^{-u}},$$

with $[v;g]\in\mathbb R^{2d}$, $W\in\mathbb R^{d\times2d}$, $b\in\mathbb R^d$, $\sigma$ applied element-wise, $\odot$ element-wise product. Per-coordinate $z_k\in(0,1)$ **[EXACT algebra]**: $f_k$ is a convex blend of $v_k,g_k$ — the network can trust gyro on some feature channels and vision on others, per timestep. Training [SPEC]: modality dropout (randomly zero $v$ or $g$) so neither single-modality failure is fatal; augmentation with bias/noise/offset/dropout on synthetic gyro (§7 extension).

### 3. EXAMPLE

*Gate, $d=2$.* Let $v=(2,0)$ (vision confident on channel 1), $g=(0,2)$ (gyro on channel 2), and suppose $W[v;g]+b=(1,-1)$. Then $z=(\sigma(1),\sigma(-1))=(0.731,0.269)$, and $f=z\odot v+(1-z)\odot g=(0.731\cdot2+0.269\cdot0,\;0.269\cdot0+0.731\cdot2)=(1.462,1.462)$ — each channel takes mostly the modality the gate favoured for it. If vision were blank ($v=0$) and the gate learned $z\approx0$, $f\approx g$: graceful degradation by construction.

*Gyro increment.* $\omega_z=0.1$ rad/s sustained over one 30 fps frame ($\Delta t=1/30$ s): raw $\Delta\theta=0.1/30=0.00333$ rad $=0.191^\circ$. With bias $b_g=0.01$ rad/s removed: $0.09/30=0.003$ rad. A $0.01$ rad/s bias left uncorrected accumulates $0.01$ rad/s $\approx0.57^\circ$/s of phantom rotation — why bias is a first-class unknown, not a footnote.

### 4. INTUITION

Vision measures where features *went*; a gyro measures how fast the camera *turned* while blind. The gate is a per-channel arbitrator: in good light it leans on vision (which also sees translation/zoom), under motion blur it leans on the gyro (which cannot blur). Convex blending guarantees the fused feature never extrapolates beyond either modality’s claim on any channel.

### 5. CONNECTION

Fused features $f_t$ enter the same GRU head as §9, producing $\hat\varphi_t$ for §§4–6. Comparison B3 vs B4 on identical test clips (especially blur/low-texture) tests hypothesis H2. Real datasets to verify licences/labels first: DeepStab, NUS, GoPro-Gyro, GoPro-IMU (brief §4) — availability unverified in this repo.

---

## 11. Trajectory optimization, richer warping, and the real-time controller **[SPEC — brief §6; Phases 5–6; B1 is the special case radius-$r$ boxcar + similarity]**

### 1. PURPOSE

B1’s smoother is one fixed choice inside a general design space: *choose* the virtual path by optimizing an explicit objective (fidelity/smoothness/crop/distortion), render with richer-than-similarity warps when the scene demands (parallax!), and respect causality+latency when streaming.

### 2. MATH

**Trajectory optimization [SPEC — brief §6].** Let $P^*=\{\varphi_i^*\}$ be the desired virtual trajectory. Candidate objective:

$$E(P^*)=\lambda_1E_{\text{fidelity}}+\lambda_2E_{\text{smooth}}+\lambda_3E_{\text{crop}}+\lambda_4E_{\text{distortion}},\qquad \lambda_k\ge0\ (\textbf{terms/weights not fixed in brief — design space, not recipe}).$$

Reasonable instantiations (labelled as such): fidelity $\sum_i\|\varphi_i^*-\varphi_i^{\text{lowfreq}}\|^2$ (stay near intentional motion — operationally B1’s smoothed path is the fidelity target); smoothness $\sum_i\|\varphi_{i+1}^*-2\varphi_i^*+\varphi_{i-1}^*\|^2$ (penalize acceleration = jerkiness of the *virtual* path **[candidate]**); crop/distortion from §6’s margins and warp Jacobians. B1 corresponds to $E_{\text{smooth}}$ realized non-optimizationally by the §5 boxcar: a linear filter is the exact minimizer of a quadratic fidelity+smoothness objective with specific $\lambda$’s only for particular boundary conditions **[APPROXIMATION — do not overclaim equivalence]**.

**Warping progression [SPEC].** Similarity (4 DOF, current) → affine (6 DOF: $A\in\mathbb R^{2\times2}$ general, adds shear/anisotropic scale) → homography (8 DOF: $3\times3$ up to scale, $h_{33}=1$ normalization, $w'\neq1$ so §2’s division matters) → mesh (local homographies/affines per cell) → depth-aware (per-pixel, needs depth). Each step buys scene generality with artifact risk; the brief orders evaluation along this ladder, not adoption.

**Rotational homography [derived].** *Assumptions [ASSUMPTION]: pinhole camera, pure rotation about a fixed optical centre (no translation ⇒ no parallax), intrinsics $K\in\mathbb R^{3\times3}$.* A pixel $p$ (homogeneous) has normalized ray $x=K^{-1}p$. Camera rotations $R_t$ (observed) and $R_t^*$ (virtual) relate world→camera; the same world ray in virtual-camera coordinates is $x^*=R_t^*R_t^{-1}x$ (un-rotate by observed, re-rotate by virtual **[EXACT under the assumption]**). Projecting back, $p^*\sim Kx^*$:

$$\boxed{\ H_t=K\,R_t^*\,R_t^{-1}\,K^{-1}\ }\qquad\textbf{[EXACT for pure rotation about one centre; APPROXIMATION otherwise].}$$

**Real-time controller [derived lag].** Causal analogue of §5: $\tilde\varphi_t=\frac1{r+1}\sum_{k=0}^{r}\varphi_{t-k}$ (past only). For a ramp $\varphi_t=at$: $\tilde\varphi_t=a\bigl(t-\frac1{r+1}\sum_{k=0}^rk\bigr)=a(t-r/2)$ — the output lags intentional motion by $r/2$ frames **[EXACT]**. Alternatives in the brief: Kalman-style predict/update, learned recurrent controller, strict zero-lookahead vs fixed lookahead buffer (buffer of $r$ frames restores centred smoothing at latency $r/f$ sec, $f$=fps). All processing must key on timestamps $\tau_i$, not assume constant $\Delta\tau$ **[requirement]**.

### 3. EXAMPLE

*Homography.* $K=I$, $R_t=I$, $R_t^*=R(0.1)$: $H_t=R(0.1)$. Pixel $(1,0,1)^\top\mapsto(\cos0.1,\sin0.1,1)^\top=(0.9950,0.0998,1)^\top$ — a $5.73^\circ$ virtual re-aim, exact because nothing translated.

*Causal lag.* $r=15$ at 30 fps: lag $=7.5$ frames $=250$ ms behind a pan — visible (the stabilized view trails the subject). A 15-frame lookahead buffer = 500 ms latency but zero phase lag. There is no free centred smoothing in real time; §5’s offline luxury is paid for in §11’s currency.

### 4. INTUITION

Offline stabilization is a *smoothing* problem (whole signal available); real-time stabilization is a *control* problem (act now, on partial information, pay latency for foresight). Likewise, a homography is the exact language of “same camera, different aim,” while translation/parallax forces local (mesh/depth) models — each warp class is exact on the motions it was derived for and approximate beyond them.

### 5. CONNECTION

B5 (brief §7) = chosen estimator (B1/B3/B4) + chosen controller/warper from this section, evaluated per operating mode. Ablations: fixed vs adaptive smoothing (H3), zero vs buffered lookahead, similarity vs homography vs mesh — each isolating one §1 stage.

---

## 12. Summary: what is exact, what is approximate, what does not exist yet

| Part | Status | Key exact results | Key approximations / gaps |
|---|---|---|---|
| §2 transforms | implemented + tested | composition/inverse/decomposition algebra | first-column read assumes true similarity |
| §3 B1 estimator | implemented + tested | LS similarity closed form; gates | ORB truncation; OpenCV RANSAC threshold unspecified; confidence = inlier ratio, not calibrated $P$ |
| §4 accumulation | implemented + tested | $C_i=T_iC_{i-1}$ by induction | drift compounding uncorrected |
| §5 smoothing | implemented + tested | $H(0)=1$; interior ramp preservation; unwrap; geometric-mean scale | boxcar sidelobes; edge flattening; frequency-separation assumption |
| §6 warp+crop | implemented + tested | $W_i=S_iC_i^{-1}$ | symmetric max-excursion crop (over-crops; clamp can leave borders) |
| §7 synthetic GT | implemented | pose→render inverse map; CSV poses | noise unit-variance approx.; parameter-additive shake; no real footage yet |
| §8 evaluation | implemented | metric definitions; retained-area arithmetic | circular (same estimator); GT comparison future work |
| §9 TCM-Net | **[SPEC]** | shared $[t_x,t_y,\theta,\ell]$ output; candidate loss template | confidence label undefined; mixed-unit loss needs normalization; no code/data/training |
| §10 fusion | **[SPEC]** | gate convex-blend algebra; trapezoid integration | calibration/offset/bias estimation unspecified; no data/code |
| §11 optimizer/real-time | **[SPEC]** (B1 = one point in the space) | $H_t=KR_t^*R_t^{-1}K^{-1}$ under pure rotation; causal lag $r/2$ | objective terms/weights undefined; homography/mesh/depth not implemented |

**Run it:** `uv sync && uv run pytest` (40 tests) · `uv run python scripts/stabilize_video.py --input in.mp4 --output out.mp4 --config configs/offline_stabilizer.json --diagnostics out.diagnostics.json` · generate/evaluate per `README.md` (including `scripts/generate_synthetic_dataset.py` for Phase-2 v2 samples). **Next step per plan:** Phase 3 — install PyTorch, TCM-Net Stage A on synthetic v2 vs B1/B2; Phase-2 licence confirmation for real datasets still open (see `docs/dataset_survey.md`).
