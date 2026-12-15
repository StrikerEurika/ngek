# The NGEK Framework: A Pure-Mathematical Theory of Trajectory Stabilization

> **Status and honesty note (read first).** This document translates the
> `ngek` research project — an AI-assisted camera-stabilization system
> described in `docs/ai_camera_stabilization_research_brief_v1.md`, tracked
> in `docs/ai_camera_stabilization_plan_and_tasks_v1.md`, and explained
> geometrically in `docs/ngek_grad_student_guide.md` — into a pure
> mathematical framework. Names, formulas, and conventions follow the
> repository sources (`motion/transforms.py`, `stabilization/trajectory.py`,
> `stabilization/offline.py`, `README.md`). Three kinds of statement are kept
> strictly apart throughout: **definitions** (what the objects are),
> **structural claims** (what provably holds for every choice inside the
> framework, with proof sketches), and **instances** (particular choices,
> flagged when they are implemented, specified-but-not-implemented, or
> merely notional). No benchmark is claimed beyond the synthetic-clips run
> already reported in `README.md`, and that run's metric circularity is
> flagged where it matters (§9, Claim C8 boundary).

**Running example (used in every section).** One-dimensional reduction:
$G=\mathrm{Trans}_x$, cumulative path $C(i)=6i+8\sin(2\pi i/5)$, $i=0,\dots,60$
— a steady eastbound pan of $6$ px/frame carrying a shake oscillation of
amplitude $8$ px and period $5$ frames. In words: *a trolley rolling east on
rails while its carriage rattles*. The full framework is this picture lifted
to paths in a Lie group, with frames re-rendered along a corrected path.

---

## 1. Translation dictionary: from project language to mathematics

Where a project concept is structurally essential, it is replaced by its
pure counterpart. After this table, the project terms are not used in
definitions (instance names B1–B5 survive only in §8, as labels).

| Project phrase | Pure-mathematical counterpart |
|---|---|
| learned motion estimator / model class | a **family of maps** $\mathcal H \subset \mathrm{Map}(\mathcal O, G\times[0,1])$; selecting one element is selecting a point of $\mathcal H$ |
| training | an **optimization flow on a parameter space** $\Theta$: descent of a functional $\mathcal L(\theta)$; nothing in the framework depends on how the point was reached |
| loss | a **functional** $\mathcal L$ on path space (fidelity + smoothness + crop terms) |
| recurrent temporal module | a **finite-memory operator** $h_t=F(h_{t-1},x_t)$, $h_t\in\mathbb R^d$ — a causal state recurrence on sequences |
| fusion gate $z=\sigma(W[v;g]+b)$, $f=z\odot v+(1-z)\odot g$ | a **coordinatewise convex blending operator** on $\mathbb R^d$ |
| confidence score | a **weight** $c\in[0,1]$ attached to an estimate (calibrated probability only if proved so) |
| dataset / synthetic shake $T_t=T_{\mathrm{int},t}\,T_{\mathrm{shake},t}$ | a **measure / law on path space** supported on composed paths (slow ∘ fast) |
| baseline B1–B5 | **instances**: fixed coordinates in the tuple $\mathfrak N$ (§3) |
| real-time vs offline | **information pattern**: $\mathcal P(C)_i$ measurable w.r.t. $\mathcal F_i^{+L}$ (lookahead $L$), $L=0$ causal, $L=\infty$ global |
| warping progression | a **ladder of groups / fields** $\mathrm{Trans}\subset\mathrm{Sim}\subset\mathrm{Aff}\subset\mathrm{PGL}(3)\subset$ mesh $\subset$ depth (§7, Fig. 7) |

## 2. Skeleton: primitive objects and morphisms

**Primitive objects.** [Definition]

| Object | Symbol / type | Role |
|---|---|---|
| time chain with timestamps | $\mathcal I=\{0,\dots,N-1\}$, $\tau:\mathcal I\to\mathbb R$ strictly increasing | order and spacing; $i$ is an index, $\tau_i$ is time |
| image domain | $D=[0,W]\times[0,H]\subset\mathbb R^2$, $x$ right, $y$ *down* | pixel plane (homogeneous $(\!x,y,1\!)$) |
| frames | $I_i:D\to\mathbb R^3$ | sections of the trivial colour bundle over $D$ |
| motion group | $G\le GL(3,\mathbb R)$, a Lie group; default $\mathrm{Sim}(2)$ | one global map per frame pair; $\dim\mathrm{Sim}(2)=4$, params $[t_x,t_y,\theta,\ell]$, $\ell=\log s$ |
| increments / observed path | $T_i\in G$; $C:\mathcal I\to G$, $C_0=e$ | relative steps vs. absolute pose path |
| virtual path | $S:\mathcal I\to G$ | the path we *wish* had been taken; output of the selector |
| auxiliary rotation path (optional) | $\omega\mapsto[\omega]_\times\in\mathfrak{so}(3)$, $\omega(s)$ in rad/s | angular velocity; integrates to rotations only |
| weights | $c_i\in[0,1]$ | evidence weight per increment; $[0,1]$-valued, not a probability by default |
| selector parameters | $\Lambda=(\lambda_1,\dots,\lambda_4)$ or kernel radius $r$ | fidelity/smoothness/crop/distortion trade-off |
| lookahead & crop cap | $L\in\{0,1,\dots\}\cup\{\infty\}$; $f\in(0,\tfrac12)$ | information pattern; maximal retained fraction per axis |

**Morphisms (the arrows).** [Definition]

- $\mathcal E:(\text{observations})\to G\times[0,1]$ — *estimator*: frame pair
  (plus resampled $\omega$, if present) $\mapsto (T_i,c_i)$.
- $\Pi:(T_i)_{i}\mapsto(C_i)$, $C_i=T_iC_{i-1}$ — *accumulation* (ordered product in $G$).
- $\mathcal P_\Lambda:G^{\mathcal I}\to G^{\mathcal I}$ — *selector*: $C\mapsto S$,
  either a kernel filter in a chart of $G$ or $\arg\min_S \mathcal E_\Lambda(C,S)$.
- $W_i=S_iC_i^{-1}\in G$ — *compensation*; rendering $\tilde I_i=I_i\circ W_i^{-1}$.
- $\kappa_f$ — *valid-domain restriction* $D'\subseteq\bigcap_i W_i(D)$ (exact $\kappa$; capped instance $\kappa_f$).
- $\exp\!\int(\omega-b)\,ds$ — *integration* of the auxiliary path, with calibration data $(R_{CI},\delta,b)$.

## 3. Formal definition

> **Definition (NGEK structure).** An *NGEK structure* is a tuple
> $$\mathfrak N=\bigl(\mathcal I,\tau,\;D,\;G,\;\mathcal E,\;\Lambda,\;L,\;f\bigr)$$
> where $\mathcal E$ produces increments and weights, $\mathcal P_\Lambda$
> selects a virtual path $S=\mathcal P_\Lambda(C)$ from the observed path
> $C=\Pi((T_i))$, rendering uses $W_i=S_iC_i^{-1}$, and output lives on
> $D'=\kappa_f\bigl(\bigcap_iW_i(D)\bigr)$, satisfying:
>
> - **(A1) Group action & convention.** $G$ acts on $D$ by $3\times3$
>   homogeneous matrices on column vectors $(x,y,1)^\top$; direction
>   (source→target) and composition order $B(A\mathbf p)=(BA)\mathbf p$ are
>   fixed once and for all. The default branch has $\det>0$ (orientation
>   preserved). *Instance:* $\mathrm{Sim}(2)$, $T=\bigl(\begin{smallmatrix}sR(\theta)&t\\0&1\end{smallmatrix}\bigr)$,
>   `motion/transforms.py`.
> - **(A2) Factorization.** $C_0=e$ and $C_i=T_iC_{i-1}$; equivalently
>   $T_i=C_iC_{i-1}^{-1}$. Paths through $e$ and increment sequences are in
>   bijection. $T_i$ is *content* motion (inverse of physical camera motion).
> - **(A3) Separation prior.** Path space splits (non-canonically, *via*
>   $\Lambda$) into a slow/intentional part to be preserved and a fast part
>   to be removed; $\mathcal P_\Lambda$ fixes the designated slow modes
>   (constants, and ramps in the interior) and contracts fast modes. This is
>   an **assumption**, not derivable from $C$ alone (Claim C3 boundary).
> - **(A4) Information pattern.** $S_i$ is measurable w.r.t.
>   $\mathcal F_i^{+L}=\sigma\{C_j,\tau_j:j\le i+L\}$: $L=\infty$ offline,
>   finite $L$ buffered, $L=0$ causal. Processing keys on $\tau$, not on the
>   assumption of constant spacing. Latency $\ge L/\mathrm{fps}$.
> - **(A5) Compensation identity.** $W_i=S_iC_i^{-1}$, $\tilde I_i=I_i\circ W_i^{-1}$.
>   If $S_i=C_i$ then $W_i=e$ (frame untouched); if $S_i=e$ then $W_i=C_i^{-1}$
>   (full undo). The shared intentional part cancels: $W$ sees only the
>   discrepancy $C$ vs $S$.
> - **(A6) Validity.** Exact: any $D'\subseteq\bigcap_i W_i(D)$ is border-free.
>   Capped instance $\kappa_f$: margins clamp at $fW,fH$; when the clamp
>   binds the guarantee is *lost* (see Claim C5).
> - **(A7) Totality & fallback.** $\mathcal E$ is a total map: evidence below
>   threshold $\Rightarrow T_i=e$, flagged, $c_i$ recorded. Downstream
>   ($\Pi,\mathcal P,\kappa$) is defined on all of $G^{\mathcal I}$ regardless.
> - **(A8) Auxiliary rotation (optional).** If $\omega$ is present, increments
>   are $\Delta R=\exp\int(\omega-b_g)\,ds$ (trapezoid in instances) after
>   calibration $(R_{CI},\delta)$; fusion with vision is a convex blending
>   in a common representation. A8 creates rotation information only —
>   it does not create translation/depth observability (Claim C7).

**What $\mathfrak N$ is for.** It organizes every problem of the form
*"given observations of a moving viewpoint, walk a corrected viewpoint
along a nearby path and re-render"*. It generalizes classical tripod
smoothing (fixed kernel, $S\equiv$ const), inertial rotational
stabilization ($G=\mathrm{PGL}(3)$, pure rotation), and variational spline
smoothing ($\mathcal P_\Lambda=\arg\min\mathcal E_\Lambda$). It specializes
by freezing coordinates of $\mathfrak N$ (§5).

## 4. Structural claims

Each claim is tagged with its boundary. Proof sketches use only A1–A8 and
elementary algebra; the running example is checked in Fig. 3.

**C1 — Factorization and modularity.** [Claim] The output depends on
$\mathcal E$ *only through* $C=\Pi((T_i))$; $\mathcal P_\Lambda$ and rendering
see nothing else. Hence estimators are interchangeable without touching
selection or rendering, and estimator quality is measurable on $C$ alone.
*Sketch:* by A2/A5 every downstream map factors through $C$; the intentional
component shared by $C$ and $S$ cancels in $S_iC_i^{-1}$. ∎
*Boundary:* “only through $C$” also means estimator errors enter $C$
unfiltered (C7).

**C2 — Closure in the chart, failure under matrix averaging.** [Claim]
For $G=\mathrm{Sim}(2)$ the parametrization $(t_x,t_y,\theta,\ell)$ gives a
bijection $\mathbb R^2\times\mathbb R\times\mathbb R\to$ universal cover,
$\widetilde{\mathrm{Sim}(2)}\to\mathrm{Sim}(2)$; averaging in the chart
($\theta$ lifted by unwrapping, $\ell$ averaged ⇒ geometric mean of scales)
stays in $G$, while entrywise matrix averaging leaves $G$ (the mean of two
rotations is shrunk/sheared, not a rotation). *Sketch:* $s=\sqrt{A_{11}^2+A_{21}^2}$,
$\theta=\mathrm{atan2}(A_{21},A_{11})$ is exact on similarities; $R(\theta)$
is $2\pi$-periodic so the lift is harmless. ∎

**C3 — Fixed points: constants and ramps.** [Claim] Any symmetric centred
kernel fixes constants and linear ramps in the interior
($\sum_{k=-r}^{r}k=0$ ⇒ $\widetilde\varphi_i=\varphi_i$ for $\varphi_i=ai+b$),
and has DC gain $H(0)=1$. A causal kernel fixes constants but shifts ramps
by exactly $r/2$ samples (lag $a\,r/2$). *Sketch:* direct summation.
*Boundary (A3):* edges are *not* fixed (edge padding flattens the first/last
$r$ frames), and a fast *intentional* snap is smoothed away too — the prior,
not a theorem, decides what is “intended”. This is the framework’s central
non-identifiability: $C$ alone cannot split slow/fast along any other axis.

**C4 — Frequency contraction.** [Claim] The centred boxcar of radius $r$
has response $H(\omega)=\sin((2r+1)\omega/2)/\bigl((2r+1)\sin(\omega/2)\bigr)$,
$|H|\le1$, decaying into the stop-band with sidelobes (a crude low-pass).
*Sketch:* geometric series. The running example’s period-5 oscillation at
$r=10$ is attenuated by $|H(2\pi/5)|\approx0.048$ — computed in Fig. 3’s
setting, consistent with the repository test suite’s shake-reduction check.

**C5 — Crop is intersection, and the cap breaks the guarantee.** [Claim]
$D_{\mathrm{valid}}=\bigcap_iW_i(D)$ is the largest border-free domain;
a centred rectangle $D'$ inside it is sufficient, with margins
$m_x=\min(\lceil d_x\rceil,\lfloor Wf\rfloor)$ from the maximal corner
excursion $d$. Retained area $(W-2m_x)(H-2m_y)/WH$ is non-increasing in
excursion. *Sketch:* a pixel of $D'$ is valid iff every $W_i^{-1}$ samples
inside $D$. *Boundary:* symmetric max-excursion margins over-crop the
opposite side; if $d_x>Wf$ the clamp binds and border may remain. Exact
$\kappa$ vs capped $\kappa_f$ are different instances (A6).

**C6 — Correspondence geometry of estimator instances.** [Claim] Any
least-squares similarity fit to correspondences $(p_j,q_j)$ is closed-form:
$\theta^*=\mathrm{atan2}(C_2,C_1)$, $s^*=\sqrt{C_1^2+C_2^2}/S_{pp}$,
$t^*=\bar q-s^*R(\theta^*)\bar p$ (centroids eliminate $t$). Two pairs
determine the four parameters (minimal sample). RANSAC with inlier ratio
$w$, sample size $m=2$, $k$ trials succeeds with probability
$1-(1-w^m)^k$ under independence. *Boundary:* thresholds and the inlier
ratio $c=\hat w$ are instance choices; $\hat w$ is a weight, not a
calibrated probability (A7).

**C7 — Error compounding and exactness classes.** [Claim] If
$\hat T_i=T_iE_i$, then $\hat C_N=\hat T_N\cdots\hat T_1$ compounds all
$E_i$ (conjugated by later factors): drift grows with $N$ absent correction.
A single global $G$ is *exact* only on its exactness class — $\mathrm{Sim}(2)$:
planar scene or distant/small-motion view; $\mathrm{PGL}(3)$ via
$H=KR^*R^{-1}K^{-1}$: pure rotation about one centre. Outside the class
(parallax, rolling shutter, moving foreground) residual error is structural,
not noise. Auxiliary $\omega$ integrates to rotation increments and gives
*no* translation: monocular translation+depth remains unobservable without
extra assumptions. A $0.01$ rad/s gyro bias left uncorrected is
$\approx0.57^\circ$/s of phantom rotation — bias is a first-class unknown.

**C8 — Information monotonicity and latency price.** [Claim] For nested
information patterns ($L_1\le L_2$ ⇒ $\mathcal F^{+L_1}\subseteq\mathcal F^{+L_2}$)
and a variational selector, feasible sets nest, so optimal values satisfy
$\mathcal E^*_\infty\le\mathcal E^*_L\le\mathcal E^*_0$. A buffered centred
window equals the causal window delayed by $L$ frames (latency $L/\mathrm{fps}$,
zero ramp lag); strict zero-lookahead must pay the C3 lag or predict.
*Sketch:* condition on larger $\sigma$-algebras.
*Boundary:* monotonicity is about the *declared* energy $\mathcal E_\Lambda$,
not about ground truth; and metrics re-estimated by the same $\mathcal E$
that stabilized are circular (the evaluator inherits the estimator’s blind
spots) — ground-truth path comparison is the non-circular functional.

## 5. Reductions: what freezing coordinates gives

| Frozen / extremal choice | Reduction | Reading |
|---|---|---|
| $r=0$, or $\lambda_{\mathrm{smooth}}{=}0$ | $S=C$, $W\equiv e$ | identity instance: no stabilization |
| $r\to\infty$ / $\lambda_{\mathrm{fit}}{=}0$, $S\equiv e$ | locked-off tripod | full undo $W=C^{-1}$ |
| $\lambda_{\mathrm{fit}}\to\infty$ | $S\to C$ | fidelity dominates; selector inert |
| $G=\mathrm{Trans}(2)$ | 2-dof shift path | trolley example; $W_i=S_i-C_i$ as shifts |
| $G=\mathrm{Sim}(2)$, centred boxcar, $\mathcal E=$ correspondences+RANSAC | **B1 instance** | the implemented repository system (§8) |
| $G=\mathrm{PGL}(3)$, pure rotation | $H=KR^*R^{-1}K^{-1}$ | rotational stabilization, exact on its class (C7) |
| $L=\infty$ / finite $L$ / $L=0$ | global / buffered / causal selector | offline / delayed / streaming (C8, Fig. 6) |
| $f\to$ unclamped | exact $\kappa$ | border-free guarantee restored (C5) |
| $\mathcal E$ augmented by $\omega$ | fused estimator | rotation fallback when vision degenerates (A8) |
| $G$ = mesh / depth fields | local/per-pixel warp fields | parallax absorbed; artifact risk rises |

*Predicts/enables:* for any coordinate choice the framework predicts the
residual spectrum (C4), the ramp lag (C3), retained area (C5), drift growth
(C7), and the latency bill (C8) — and it enables swapping exactly one
coordinate at a time (ablation = moving one point in $\mathfrak N$).

## 6. Intuition: the shape of the framework

**Shape.** A path $C$ is a curve in a Lie group — the trolley’s eastbound
journey with a rattling carriage, lifted to four coordinates
$(t_x,t_y,\theta,\ell)$. Stabilization *replaces the curve by a nearby
curve* $S$ in the same group and re-renders every frame from the replacement.
Like tracing over shaky handwriting while keeping the letterforms: slow
strokes (intent) survive, tremor (shake) does not.

**Allowed moves.** Replace $C$ by any $S\in G^{\mathcal I}$ reachable under
$\mathcal P_\Lambda$ (kernel filtering in the chart, or energy descent),
subject to A4’s information pattern. Nothing else moves: $D$, $\tau$, and
$G$ are fixed by the instance.

**Conserved.** The slow/intentional component (C3 fixed points), group
validity $S_i\in G$ (C2), time order, and — inside $D'$ — validity (C5).

**Varies.** The fast component (removed or shrunk), field of view (crop
cost), latency (lookahead), and the evidence source ($\mathcal E$).

**Free parameters.** Exactly the tuple: $(G,\ \mathcal E,\ \Lambda,\ L,\ f)$.
Every design argument in this framework is an argument about one of these
five — that is the framework’s discipline.

**Running example, threaded.** $C(i)=6i+8\sin(2\pi i/5)$: the trolley
eastbound at $6$ px/frame, rattling $\pm8$ px every $5$ frames. Fig. 3
splits the curve; Fig. 4 filters it (centred: rattle gone, heading kept;
causal: heading kept but $r/2$ frames late); Fig. 5 spends field of view to
buy the correction; Fig. 6 states who was allowed to know the future;
Fig. 8 assembles all of it.

## 7. Specialization picture (in words)

Ladder of warp families, each exact on its own motions and approximate
beyond (Fig. 7): $\mathrm{Trans}(2)\subset\mathrm{Sim}(2)\subset\mathrm{Aff}(2)
\subset\mathrm{PGL}(3)\subset$ mesh fields $\subset$ depth fields, degrees of
freedom $2,4,6,8,\dots$ Climbing enlarges the exactness class and the artifact
surface at once. Orthogonal axes: estimator $\mathcal E$ (correspondences,
dense flow, fused families — §1 dictionary), selector $\mathcal P_\Lambda$
(kernel vs variational), information $L$. An instance is a point in this
product; B1–B5 (§8) are named points, not separate theories.

## 8. Instances inside the framework

[Instance] **B1 (implemented, tested).** $G=\mathrm{Sim}(2)$;
$\mathcal E=$ ORB correspondences + RANSAC gated by counts/ratio with identity
fallback (`stabilization/offline.py:estimate_motion`);
$\mathcal P=$ centred boxcar $r=15$ in $[t_x,t_y,\theta,\ell]$ with $\theta$
unwrapped (`stabilization/trajectory.py:smooth_params`);
$W=S\,C^{-1}$; $\kappa_{0.2}$ symmetric crop; $L=\infty$ (two-pass streaming,
maths never holds all frames). Verified on synthetic clips (60f@30fps):
retained area 59–68%, large residual reductions, intentional pan preserved in
signed mean; `low_texture` fails honestly (59/59 pairs flagged, identity
fallback, no crash). See `README.md` results table and its circularity caveat.

[Instance — specified, not implemented] **B2** $\mathcal E=$ dense flow;
**B3** $\mathcal E\in\mathcal H$ a learned family (finite-memory operator,
§1) with functional $\mathcal L$ over motion/velocity/acceleration/jerk/crop;
**B4** B3 fused with $\omega$ by convex blending + modality dropout;
**B5** chosen $(\mathcal E,\mathcal P,G,L)$ for a target mode. Hypotheses
H1–H3 of the brief (temporal estimation helps in hard scenes; gyro fusion
helps under blur/low texture; adaptive $\Lambda$ beats fixed) are statements
*about points in* $\mathfrak N$ — currently untested, by the project’s own
account. No trained model exists in the repository (PyTorch is not yet a
dependency); B3–B5 are coordinates awaiting realization, not results.

## 9. Boundaries: where the framework stops

1. **A3 is not identifiable from $C$ alone.** Intentional-vs-unwanted is a
   prior (spectral, here). Fast intentional motion is removed; slow shake
   survives. Any selector is a declaration of this prior.
2. **Global $G$ vs scene.** Parallax, rolling shutter, independent foreground
   (C7) force the ladder (Fig. 7) or accepted residual error.
3. **Observability.** $\omega$ gives rotation only; monocular vision +
   $\omega$ still leaves translation/depth underdetermined (C7). Calibration
   $(R_{CI},\delta,b_g)$ and resampling onto $\tau$ are part of the instance.
4. **Edges, drift, caps.** Edge flattening (C3), compounding error (C7),
   clamped crop (C5) are exact consequences, listed so they are budgeted,
   not discovered.
5. **Metric circularity.** Scoring $S$ with the same $\mathcal E$ that made $C$
   (C8 boundary) flatters every instance equally; the framework’s honest
   functional compares $S$ against a ground-truth path law.

---

## 10. Visual plan

Palette throughout: ink `#22303c`, teal `#0f766e` (virtual/valid), amber
`#b45309` (cost/causal), red `#b91c1c` (shake/residual), blue `#2563eb`
(auxiliary/intentional). All figures $1000\times560$ SVG, generated by
`math/make_figures.py` (stdlib only; rerun to reproduce).

### Priority figures

**(a) Map — Fig. 8** (`figures/fig8_map.svg`). *Drawn:* seven boxes
OBSERVE→ESTIMATE $\mathcal E$→ACCUMULATE→CHOOSE $\mathcal P_\Lambda$→RENDER→
CROP $\kappa_f$→OUTPUT, gyro path feeding $\mathcal E$ from below, banner of
free choices. *Notice:* $\mathcal E$ touches everything downstream only via
$C$ (C1); swapping one box swaps one coordinate of $\mathfrak N$.
*Caption:* “Every NGEK instance is one path through this diagram; the five
free choices $(G,\mathcal E,\Lambda,L,f)$ are the only places a designer may
intervene.”

**(b) Zoom — Fig. 5** (`figures/fig5_crop.svg`). *Drawn:* source frame $D$,
one warped outline $W_i(D)$ (dashed amber, rotated/shifted), shaded valid
rectangle $D'$, corner-excursion and margin arrows. *Notice:* validity is an
intersection over all $i$; the cap $f$ can void the guarantee. *Caption:*
“Correction is bought with field of view: $D'$ must fit inside every warped
frame at once.”

**(c) Specialization — Fig. 7** (`figures/fig7_specialization.svg`).
*Drawn:* nested rings Trans⊂Sim⊂Aff⊂PGL(3)⊂mesh⊂depth with dof labels and an
exactness-boundary panel. *Notice:* Sim(2) is the implemented rung; climbing
trades exactness class against artifacts. *Caption:* “Choosing $G$ chooses
which motions one map can undo; the ladder is the price list.”

### Supporting figures

| Fig. | Drawn | Viewer should notice | Caption (1–2 sentences) |
|---|---|---|---|
| 1 `fig1_primitives.svg` | frame strip $I_i$, time axis $\tau_i$, $\omega(s)$ trace, $G$ panel | primitives precede all maps; index ≠ time | “Domain, times, group: the only raw material the framework assumes.” |
| 2 `fig2_group_action.svg` | motif under identity / translate / rotate+scale / compose; parameter legend | $B\circ A\ne A\circ B$; $+ \theta$ looks clockwise ($y$-down) | “Sim(2) is move–turn–zoom; order and sign conventions are load-bearing.” |
| 3 `fig3_path_decomposition.svg` | $C$, $S$, ramp $6i$, shaded residual $C-S$ | ramps are fixed points; band = exactly what rendering removes | “One path, two frequencies: slow is kept by declaration (A3), fast is removed.” |
| 4 `fig4_kernel.svg` | centred vs causal windows; ramp lag plot | causality costs exactly $r/2$ frames of lag | “Centred sees the future; causal pays in lag; buffers convert time to foresight.” |
| 6 `fig6_information.svg` | $11\times11$ dependence matrices for $L=\infty,2,0$ | nested patterns, nested optima (C8) | “Who may look ahead decides the best achievable energy — and the delay.” |

## 11. Visual walkthrough (primitives → full structure)

### Step 1 — Primitives (Fig. 1)

![Fig. 1 Primitives](figures/fig1_primitives.svg)

- *Drawn:* frames $I_i$ on $D$, timestamps $\tau_i$, optional $\omega(s)$,
  group panel $G=\mathrm{Sim}(2)$.
- *Notice:* the gyro trace carries rotation only; no translation arrow exists.
- *Caption:* “Frames, times, and a group of plane maps — everything later is
  built from these three.”

```text
 I0 I1 I2 I3      τ0<τ1<τ2<τ3        ω(s)∈so(3) ~~~~  G ∋ [tx,ty,θ,ℓ]
```

### Step 2 — The group acts (Fig. 2)

![Fig. 2 Group action](figures/fig2_group_action.svg)

- *Drawn:* one motif, four maps; legend $t,\theta,\ell$.
- *Notice:* composition order changes the outcome; determinant $s^2>0$.
- *Caption:* “A similarity is a single matrix carrying shift, turn, and zoom;
  chaining them is multiplication, and order is physics.”

```text
 A=shift ──then──▶ B=turn+zoom :  B∘A ≠ A∘B
```

### Step 3 — Paths decompose (Fig. 3)

![Fig. 3 Path decomposition](figures/fig3_path_decomposition.svg)

- *Drawn:* running example $C(i)=6i+8\sin(2\pi i/5)$ vs smoothed $S$
  (boxcar $r=10$), pure ramp dashed, residual band shaded.
- *Notice:* $S$ rides the ramp; the red band $C-S$ is all that $W$ will undo;
  edges flatten.
- *Caption:* “Stabilization is curve replacement: keep the drift, discard the
  jitter — by prior A3, not by proof from $C$ alone.”

```text
 C: ─╱─╲─╱─╲─╱   S: ─────╱─────   band C−S = shake
```

### Step 4 — The selector and its information (Figs. 4, 6)

![Fig. 4 Kernel](figures/fig4_kernel.svg)

- *Drawn:* centred window (future allowed) vs causal window (past only);
  ramp-lag construction.
- *Notice:* causal lag on a ramp is exactly $r/2$ frames (C3).

![Fig. 6 Information patterns](figures/fig6_information.svg)

- *Drawn:* dependence matrices for $L=\infty,2,0$.
- *Notice:* patterns nest; optima nest with them (C8); a 2-frame buffer is
  67 ms at 30 fps.
- *Caption:* “Offline, buffered, causal are one axis — lookahead — priced in
  latency.”

```text
 offline: full row shaded   buffered: band   causal: triangle j ≤ i
```

### Step 5 — Zoom: compensation and crop (Fig. 5)

![Fig. 5 Compensation and crop](figures/fig5_crop.svg)

- *Drawn:* $D$, one $W_i(D)$ outline, valid $D'$, excursion/margin arrows.
- *Notice:* $D'\subseteq\bigcap_iW_i(D)$; cap $f=0.2$ can void validity (C5).
- *Caption:* “Rendering asks each frame for pixels it may not have recorded;
  the intersection $D'$ is where every frame can answer.”

```text
 D = [ source frame ]   Wᵢ(D) = dashed rotated copy   D′ = teal core
```

### Step 6 — Specialization (Fig. 7)

![Fig. 7 Specialization ladder](figures/fig7_specialization.svg)

- *Drawn:* nested warp families with dof counts; exactness-boundary panel.
- *Notice:* implemented B1 sits at Sim(2); homography is exact only for pure
  rotation (C7).
- *Caption:* “Climb the ladder only when the scene leaves the current rung’s
  exactness class — each rung costs artifacts.”

```text
 Trans(2) ⊂ Sim(2) ⊂ Aff(2) ⊂ PGL(3) ⊂ mesh ⊂ depth
```

### Step 7 — Instances as coordinates (§8, no new figure)

- *Drawn (in text):* B1 = (Sim(2), correspondences+RANSAC, boxcar $r{=}15$,
  $L{=}\infty$, $f{=}0.2$). B2–B5 move one coordinate each.
- *Notice:* B1’s known failure (blank/low-texture ⇒ identity fallback) is
  A7 operating as specified, not a crash.
- *Caption:* “Baselines are points in $\mathfrak N$; ablations are edges
  between points.”

### Step 8 — The full map (Fig. 8)

![Fig. 8 Map](figures/fig8_map.svg)

- *Drawn:* OBSERVE→ESTIMATE→ACCUMULATE→CHOOSE→RENDER→CROP→OUTPUT with gyro
  feed and free-choice banner.
- *Notice:* every earlier figure is one box or one arrow of this diagram.
- *Caption:* “The framework, whole: estimate a path, choose a better path,
  re-render along it, and pay for the correction in field of view.”

```text
 Iᵢ,τᵢ ─ℰ→ (Tᵢ,cᵢ) ─Π→ C ─𝒫_Λ,L→ S ─W=S C⁻¹→ Ĩᵢ ─κ_f→ D′
 ω ─exp∫→ rotation increments ─fuse→ ℰ
```

## 12. Notation

$\mathcal I,\tau_i$: indices/times · $D,D'$: domain/valid domain ·
$G,\mathrm{Sim}(2)$: motion group · $T_i,C_i,S_i,W_i$: increment, observed,
virtual, compensation · $\mathcal E,\Pi,\mathcal P_\Lambda,\kappa_f$: estimator,
accumulation, selector, crop · $\Lambda,L,f$: weights, lookahead, cap ·
$c_i$: evidence weight · $\omega,b_g,R_{CI},\delta$: angular velocity, bias,
calibration · $\theta,\ell=\log s$: angle (lifted by unwrapping), log-scale ·
$H(\omega)$: kernel frequency response (context distinguishes from homography $H$).

## Appendix: reproducing the figures

```bash
uv run python math/make_figures.py   # writes math/figures/fig1..fig8_*.svg
```

Stdlib-only generator (no dependency added); deterministic data
($C(i)=6i+8\sin(2\pi i/5)$ for Fig. 3). Embed with
`![caption](figures/figN_*.svg)` as in §11. Repository anchors for the
implemented instance: `motion/transforms.py` (A1, C2),
`stabilization/trajectory.py` (A2, C2–C5), `stabilization/offline.py`
(A7, C6), `configs/offline_stabilizer.json` ($r{=}15$, $f{=}0.2$ defaults),
`docs/ngek_grad_student_guide.md` §§2–11 (derivations behind C1–C8).
