"""Generate the eight SVG figures for the NGEK pure-math framework document.

Standard library only (no plotting dependency is added to the project).
Run:  uv run python math/make_figures.py
Outputs: math/figures/fig1..fig8_*.svg  (1000x560 each)
"""

from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figures"

INK = "#22303c"
TEAL = "#0f766e"
AMBER = "#b45309"
RED = "#b91c1c"
BLUE = "#2563eb"
SLATE = "#64748b"
LIGHT = "#f1f5f9"
GRID = "#cbd5e1"
PALE_TEAL = "#ccfbf1"
PALE_AMBER = "#fef3c7"
PALE_RED = "#fee2e2"

W, H = 1000, 560


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, title: str):
        self.parts = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
                f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial, sans-serif">'
            ),
            f"<title>{esc(title)}</title>",
            (
                '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" '
                'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
                '<marker id="arrT" viewBox="0 0 10 10" refX="9" refY="5" '
                'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{TEAL}"/></marker></defs>'
            ),
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="white"/>',
        ]

    def text(self, x, y, s, size=15, fill=INK, anchor="middle", weight="normal", style=""):
        st = f' font-weight="{weight}"' if weight != "normal" else ""
        sty = f' font-style="{style}"' if style else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"{st}{sty}>{esc(s)}</text>'
        )

    def rect(self, x, y, w, h, fill="none", stroke=INK, sw=1.6, rx=8, dash="", opacity=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}{o}/>'
        )

    def line(self, x1, y1, x2, y2, stroke=INK, sw=1.6, dash="", marker=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}{m}/>'
        )

    def poly(self, pts, fill="none", stroke=INK, sw=1.8, dash="", opacity=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' fill-opacity="{opacity}"' if opacity is not None else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.parts.append(
            f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round"{d}{o}/>'
        )

    def polyline(self, pts, stroke=INK, sw=2.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.parts.append(
            f'<polyline points="{p}" fill="none" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{d}/>'
        )

    def circle(self, x, y, r, fill, stroke=INK, sw=1.2):
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def arrow(self, x1, y1, x2, y2, color=INK, sw=2.0):
        m = "arrT" if color == TEAL else "arr"
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{sw}" marker-end="url(#{m})"/>'
        )

    def title(self, s, sub=""):
        self.text(W / 2, 34, s, 21, INK, weight="bold")
        if sub:
            self.text(W / 2, 58, sub, 13.5, SLATE)

    def done(self, name: str):
        self.parts.append("</svg>")
        path = OUT / name
        path.write_text("\n".join(self.parts), encoding="utf-8")
        print(f"wrote {path} ({path.stat().st_size} bytes)")


def frame_box(s: Svg, x, y, w=92, h=62, label="", fill="#e0f2fe"):
    s.rect(x, y, w, h, fill, INK, 1.6, 4)
    s.line(x + 8, y + h - 12, x + w - 8, y + 12, SLATE, 1.0)
    s.line(x + 8, y + 12, x + w - 8, y + h - 12, SLATE, 1.0)
    s.circle(x + w * 0.35, y + h * 0.4, 4, AMBER)
    s.circle(x + w * 0.65, y + h * 0.62, 4, RED)
    if label:
        s.text(x + w / 2, y + h + 20, label, 13, SLATE)


# ---------------------------------------------------------------- fig 1
def fig1():
    s = Svg("Fig 1 - Primitives of an NGEK structure")
    s.title("Fig. 1 — Primitives: a frame strip, a time axis, a group",
            "Nothing else is assumed yet:  domain D,  times τᵢ,  group G acting on D")
    # frame strip
    s.text(70, 108, "frames  Iᵢ : D → colour", 14, INK, "start", "bold")
    for k in range(5):
        frame_box(s, 70 + k * 112, 122, label=f"I{k}" if k < 4 else "I₄")
    s.text(70, 222, "timestamps  τ₀ < τ₁ < … < τ₄   (index i is not time)", 13.5, SLATE, "start")
    s.line(70, 238, 600, 238, SLATE, 1.4)
    for k in range(5):
        x = 70 + k * 112 + 46
        s.line(x, 232, x, 244, SLATE, 1.4)
        s.text(x, 262, f"τ{k}", 12, SLATE)
    # gyro
    s.text(70, 302, "optional auxiliary path  ω(s) ∈ so(3)   (angular velocity)", 14, INK, "start", "bold")
    pts = [(70 + 10 * t, 330 - 14 * math.sin(t * 0.55)) for t in range(53)]
    s.polyline(pts, BLUE, 2)
    s.rect(70, 344, 530, 22, "none", GRID, 1.0, 3)
    s.text(335, 360, "integrates to rotation increments — never to translation", 12, BLUE)
    # group panel right
    s.rect(650, 105, 300, 250, LIGHT, INK, 1.6, 10)
    s.text(800, 132, "G  —  a Lie group of plane maps", 15, INK, weight="bold")
    s.text(800, 158, "default instance:  Sim(2)", 14, TEAL)
    s.text(800, 182, "[tₓ, t_y, θ, ℓ]   ℓ = log scale", 14, INK)
    s.rect(700, 205, 200, 105, "white", TEAL, 2, 4)
    s.circle(760, 250, 6, AMBER)
    s.circle(845, 285, 6, RED)
    s.line(742, 295, 818, 232, TEAL, 2)
    s.text(800, 342, "acts on points  p ↦ sR(θ)p + t", 12.5, SLATE)
    # bottom band
    s.text(500, 420, "The questions the framework will ask of these primitives:", 15, INK, weight="bold")
    s.rect(90, 445, 820, 78, PALE_AMBER, AMBER, 1.6, 10)
    s.text(500, 475, "Where did the camera go between frames?   (increments Tᵢ ∈ G)", 15, INK)
    s.text(500, 500, "Which smooth virtual path should replace the observed one?   (S vs C)", 15, INK)
    s.text(500, 537, "frame strip · time axis · group   →   paths in G", 13, AMBER, style="italic")
    s.done("fig1_primitives.svg")


# ---------------------------------------------------------------- fig 2
def motiff(s: Svg, cx, cy, scale, ang_deg, col):
    a = math.radians(ang_deg)
    ca, sa = math.cos(a), math.sin(a)

    def tr(x, y):
        return (cx + scale * (ca * x - sa * y), cy + scale * (sa * x + ca * y))

    body = [tr(-55, -38), tr(55, -38), tr(55, 38), tr(-55, 38)]
    stem = [tr(-8, 38), tr(8, 38), tr(8, -14), tr(-8, -14)]
    head = [tr(-20, -14), tr(20, -14), tr(0, -38)]
    s.poly(body, "white", col, 1.8)
    s.poly(stem, col, col, 1.2)
    s.poly(head, col, col, 1.2)
    x0, y0 = tr(0, -38)
    s.circle(x0, y0, 3.5, INK)


def fig2():
    s = Svg("Fig 2 - The similarity group Sim(2) acting on the plane")
    s.title("Fig. 2 — The group G = Sim(2):  move, turn, zoom — uniformly",
            "One matrix  T = [ sR(θ)  t ; 0  1 ]  ·  orientation preserved (det = s² > 0)")
    panels = [
        ("identity", 0, 0, 1.0, 0, SLATE),
        ("translation", 1, 22, 1.0, 0, BLUE),
        ("rotation + scale", 2, 0, 1.25, 28, TEAL),
        ("composition  B∘A", 3, 22, 1.25, 28, AMBER),
    ]
    for label, i, dx, sc, ang, col in panels:
        cx = 140 + i * 250
        s.rect(cx - 105, 100, 210, 250, LIGHT, GRID, 1.2, 8)
        motiff(s, cx + dx, 225 - (18 if i == 3 else 0), sc, ang, col)
        s.text(cx, 378, label, 15, col, weight="bold")
    s.text(500, 405, "A = translate,   B = rotate+scale:   B∘A ≠ A∘B  —  order is physics, not bookkeeping", 14, INK)
    s.rect(90, 425, 820, 92, "white", INK, 1.4, 10)
    rows = [
        (TEAL, "t = (tₓ, t_y) ∈ R²", "where the motif went"),
        (AMBER, "θ ∈ (−π, π]   (screen: y-down ⇒ +θ looks clockwise)", "how it turned"),
        (BLUE, "ℓ = log s ∈ R", "how much it zoomed (multiplicative)"),
    ]
    for k, (c, a, b) in enumerate(rows):
        y = 452 + k * 24
        s.circle(125, y - 5, 5, c)
        s.text(145, y, a, 13.5, INK, "start")
        s.text(880, y, b, 13, SLATE, "end", style="italic")
    s.done("fig2_group_action.svg")


# ---------------------------------------------------------------- fig 3
def moving_average(vals, r):
    n = len(vals)
    out = []
    for i in range(n):
        lo, hi = max(0, i - r), min(n - 1, i + r)
        # edge padding: clamp indices
        seg = [vals[min(n - 1, max(0, j))] for j in range(i - r, i + r + 1)]
        out.append(sum(seg) / len(seg))
        _ = (lo, hi)
    return out


def fig3():
    s = Svg("Fig 3 - Path decomposition: intentional trend plus shake")
    s.title("Fig. 3 — One path, two frequencies:  drift + jitter",
            "Running example (1-D reduction):  C(i) = 6i + 8·sin(2πi/5),   i = 0…60")
    x0, y0, w, h = 95, 95, 800, 330
    n = 61
    C = [6 * i + 8 * math.sin(2 * math.pi * i / 5) for i in range(n)]
    S = moving_average(C, 10)
    lo, hi = -25, 385

    def X(i):
        return x0 + w * i / (n - 1)

    def Y(v):
        return y0 + h * (1 - (v - lo) / (hi - lo))

    s.rect(x0, y0, w, h, "white", GRID, 1.2, 2)
    for gv in range(0, 361, 60):
        s.line(x0, Y(gv), x0 + w, Y(gv), GRID, 0.8)
        s.text(x0 - 12, Y(gv) + 4, str(gv), 11, SLATE, "end")
    for gi in range(0, 61, 10):
        s.line(X(gi), y0 + h, X(gi), y0 + h + 6, SLATE, 1.2)
        s.text(X(gi), y0 + h + 24, str(gi), 11, SLATE)
    s.text(x0 + w / 2, y0 + h + 48, "frame index i", 13, SLATE)
    s.text(38, y0 + h / 2, "cumulative tₓ(i)  [px]", 13, SLATE, "middle")
    # residual band
    band = [(X(i), Y(C[i])) for i in range(n)] + [(X(i), Y(S[i])) for i in reversed(range(n))]
    s.poly(band, PALE_RED, "none", 0, opacity=0.75)
    # intentional ramp
    ramp = [(X(i), Y(6 * i)) for i in range(n)]
    s.polyline(ramp, BLUE, 2, dash="6 5")
    s.polyline([(X(i), Y(C[i])) for i in range(n)], RED, 2.4)
    s.polyline([(X(i), Y(S[i])) for i in range(n)], TEAL, 2.6)
    # legend
    lx, ly = 120, y0 + 18
    s.rect(lx - 12, ly - 18, 330, 92, "white", GRID, 1.2, 6)
    s.polyline([(lx, ly), (lx + 44, ly)], RED, 2.4)
    s.text(lx + 54, ly + 4, "C  observed cumulative path", 12.5, INK, "start")
    s.polyline([(lx, ly + 26), (lx + 44, ly + 26)], TEAL, 2.6)
    s.text(lx + 54, ly + 30, "S  smoothed virtual path (boxcar r=10)", 12.5, INK, "start")
    s.polyline([(lx, ly + 52), (lx + 44, ly + 52)], BLUE, 2, dash="6 5")
    s.text(lx + 54, ly + 56, "pure intentional ramp  6i   (fixed point)", 12.5, INK, "start")
    # annotations
    s.text(500, 478, "shaded band = C − S :  exactly the unwanted part   ·   ramps pass through untouched (interior)", 14, INK, weight="bold")
    s.text(500, 505, "Assumption A3 in one picture: slow = intended, fast = shake.  The path alone cannot prove this split.", 13.5, SLATE)
    s.text(500, 535, "Edges (first/last r frames) are flattened by edge padding — visible at both ends.", 13, AMBER, style="italic")
    s.done("fig3_path_decomposition.svg")


# ---------------------------------------------------------------- fig 4
def fig4():
    s = Svg("Fig 4 - Kernels: centred versus causal smoothing")
    s.title("Fig. 4 — The selector 𝒫:  centred (offline) vs causal (streaming)",
            "Same weights, different information:  where the window sits decides what Sᵢ may know")
    # left panel centred
    s.rect(60, 105, 420, 250, LIGHT, INK, 1.4, 10)
    s.text(270, 132, "centred window  (offline, lookahead r)", 14.5, TEAL, weight="bold")
    base = 300
    for k in range(-3, 4):
        x = 270 + k * 48
        tone = TEAL if k == 0 else GRID
        fill = TEAL if k == 0 else "white"
        s.rect(x - 20, base - 90, 40, 90, fill, tone, 1.6, 3)
        s.text(x, base + 20, f"{k:+d}" if k else "0", 12, INK)
    s.line(270, 205, 270, 300, RED, 2)
    s.text(270, 192, "i", 14, RED)
    s.text(270, 340, "uses past and future  ·  zero phase lag on a ramp", 12.5, SLATE)
    # right panel causal
    s.rect(520, 105, 420, 250, LIGHT, INK, 1.4, 10)
    s.text(730, 132, "causal window  (streaming, lookahead 0)", 14.5, AMBER, weight="bold")
    for k in range(4):
        x = 850 - k * 48
        fill = AMBER if k == 0 else "white"
        s.rect(x - 20, base - 90, 40, 90, fill, AMBER if k == 0 else GRID, 1.6, 3)
        s.text(x, base + 20, f"−{k}" if k else "0", 12, INK)
    s.line(850, 205, 850, 300, RED, 2)
    s.text(850, 192, "i", 14, RED)
    buf = [(610, 300), (610, 262), (706, 262), (706, 300)]
    s.poly(buf, "none", AMBER, 1.4, dash="5 4")
    s.text(658, 252, "lookahead buffer", 12, AMBER)
    s.text(730, 340, "uses past only  ·  lags a ramp by r/2 frames", 12.5, SLATE)
    # bottom ramp plot
    s.text(500, 392, "Consequence on an intentional ramp  φ(i) = a·i :", 15, INK, weight="bold")
    s.line(140, 500, 860, 500, SLATE, 1.2)
    s.line(140, 500, 140, 415, SLATE, 1.2)
    s.polyline([(140, 495), (860, 425)], BLUE, 2.2, dash="6 5")
    s.polyline([(140, 495), (860, 425)], TEAL, 2.8)
    s.polyline([(140, 500), (860, 442)], AMBER, 2.4)
    s.arrow(700, 448, 700, 462, AMBER)
    s.text(716, 460, "lag = a·r/2", 13, AMBER, "start", "bold")
    s.text(300, 440, "centred: unchanged", 13, TEAL)
    s.text(300, 472, "causal: shifted right", 13, AMBER)
    s.text(500, 535, "A buffer of L frames buys back the centred window at latency L/fps — foresight is paid for in time.", 13.5, SLATE, style="italic")
    s.done("fig4_kernel.svg")


# ---------------------------------------------------------------- fig 5
def rot_pt(px, py, cx, cy, ang):
    a = math.radians(ang)
    return (cx + math.cos(a) * (px - cx) - math.sin(a) * (py - cy),
            cy + math.sin(a) * (px - cx) + math.cos(a) * (py - cy))


def fig5():
    s = Svg("Fig 5 - Compensation warp and the valid crop domain")
    s.title("Fig. 5 — Zoom:  warp Wᵢ = SᵢCᵢ⁻¹  and the price in field of view",
            "Shading = pixels valid for every frame at once   ·   D′ ⊆ ⋂ᵢ Wᵢ(D)")
    cx, cy = 500, 285
    ow, oh = 560, 320
    ox, oy = cx - ow / 2, cy - oh / 2
    # warped outline (rotate -4deg, shift)
    corners = [(ox, oy), (ox + ow, oy), (ox + ow, oy + oh), (ox, oy + oh)]
    warp = [rot_pt(x + 54, y - 30, cx, cy, -4) for x, y in corners]
    s.poly(warp, PALE_AMBER, AMBER, 2.2, dash="8 5", opacity=0.55)
    s.rect(ox, oy, ow, oh, "white", INK, 2, 2)
    # inner valid rectangle
    mx, my = 52, 38
    s.rect(ox + mx, oy + my, ow - 2 * mx, oh - 2 * my, PALE_TEAL, TEAL, 2.2, 2, opacity=0.6)
    # hatching-ish border band label
    s.text(cx, oy + 20, "source frame D", 13, SLATE)
    s.text(cx, oy + my + 20, "D′  valid output (every Wᵢ(D) covers it)", 13.5, TEAL, weight="bold")
    # excursion arrows at top-left corner
    wx, wy = warp[0]
    s.arrow(ox + 6, oy + 6, wx - 4, wy + 2, RED)
    s.text(ox - 8, oy - 12, "corner excursion d = maxᵢ,ₖ |(Wᵢk) − k|", 12.5, RED, "end")
    s.arrow(ox + mx, oy + my - 26, ox + mx, oy + my - 8, TEAL)
    s.text(ox + mx + 10, oy + my - 14, "margin m = ⌈d⌉", 12.5, TEAL, "start")
    s.text(cx + ow / 2 + 6, cy - oh / 2 - 14, "warped outline (one i)", 12.5, AMBER, "start")
    # bottom notes
    s.rect(90, 462, 820, 62, LIGHT, INK, 1.3, 8)
    s.text(500, 487, "retained area  =  (W−2mₓ)(H−2m_y) / WH        uncapped: border-free guarantee", 14, INK)
    s.text(500, 510, "capped at f·W, f·H (instance f = 0.2):  if the clamp binds, invalid border may remain — guarantee lost", 13, RED)
    s.done("fig5_crop.svg")


# ---------------------------------------------------------------- fig 6
def dep_matrix(s: Svg, ox, oy, title, mode, col):
    n = 11
    cell = 26
    s.text(ox + n * cell / 2, oy - 12, title, 14, col, weight="bold")
    for i in range(n):
        for j in range(n):
            allowed = {"offline": True, "causal": j <= i, "buffer2": j <= i + 2}[mode]
            fill = col if allowed else "white"
            op = ' fill-opacity="0.75"' if allowed else ""
            s.parts.append(
                f'<rect x="{ox + j * cell}" y="{oy + i * cell}" width="{cell - 2}" '
                f'height="{cell - 2}" fill="{fill}" stroke="{GRID}" stroke-width="0.8"{op}/>'
            )
    s.text(ox + n * cell / 2, oy + n * cell + 22, "output i (rows)  ×  input j (cols)", 11.5, SLATE)
    s.text(ox - 8, oy + n * cell / 2, "i", 13, SLATE, "end")


def fig6():
    s = Svg("Fig 6 - Information pattern: offline, buffered, causal")
    s.title("Fig. 6 — Information pattern:  who may look at the future?",
            "Row i = which inputs Sᵢ depends on  ·  filtration ℱᵢ⁺ᴸ  (lookahead L)")
    dep_matrix(s, 70, 140, "offline  L = ∞", "offline", TEAL)
    dep_matrix(s, 370, 140, "buffered  L = 2", "buffer2", BLUE)
    dep_matrix(s, 670, 140, "causal  L = 0", "causal", AMBER)
    s.text(500, 478, "Nested information ⇒ nested optimal values:   E★ offline ≤ E★ buffered ≤ E★ causal", 15, INK, weight="bold")
    s.text(500, 505, "Enlarging what Sᵢ may see can only enlarge the feasible set — never worsen the optimum.", 13.5, SLATE)
    s.text(500, 535, "Streaming rule: key the pattern on timestamps τⱼ, not on the frame counter.", 13, AMBER, style="italic")
    s.done("fig6_information.svg")


# ---------------------------------------------------------------- fig 7
def fig7():
    s = Svg("Fig 7 - Specialization ladder of warp groups")
    s.title("Fig. 7 — Specialization:  one framework, a ladder of groups",
            "Each rung is exact on its own motions and approximate beyond them")
    rings = [
        ("Trans(2)   ·   2 dof", BLUE, "pure shift"),
        ("Sim(2)   ·   4 dof", TEAL, "shift + turn + zoom  ←  implemented instance"),
        ("Aff(2)   ·   6 dof", "#7c3aed", "+ shear / anisotropic scale"),
        ("PGL(3)   ·   8 dof", AMBER, "homography: pure rotation exact"),
        ("mesh fields", RED, "local maps per cell: parallax absorbed"),
        ("depth fields", INK, "per-pixel maps: needs depth"),
    ]
    x0, y0 = 80, 105
    for k, (lab, col, note) in enumerate(rings):
        x = x0 + k * 52
        y = y0 + k * 30
        w = 560 - k * 104
        h = 330 - k * 60
        s.rect(x, y, w, h, "white" if k % 2 else LIGHT, col, 2, 12)
        s.text(x + 18, y + 24, lab, 15, col, "start", "bold")
        s.text(x + w - 18, y + 24, note, 12.5, SLATE, "end", style="italic")
    s.text(360, 462, "⊂  nested inclusions of motion families on the plane", 13.5, SLATE)
    # right annotation column
    s.rect(680, 105, 260, 330, PALE_AMBER, AMBER, 1.5, 10)
    s.text(810, 135, "exactness boundary", 15, AMBER, weight="bold")
    lines = [
        "Sim(2): planar scene or",
        "distant / pure-rotation view",
        "with small motion.",
        "",
        "Beyond it: parallax,",
        "rolling shutter, moving",
        "foreground break the",
        "single-map assumption —",
        "climb the ladder or accept",
        "residual error.",
    ]
    for k, t in enumerate(lines):
        s.text(810, 165 + k * 22, t, 13, INK)
    s.text(500, 522, "Choosing G is choosing which motions are undoable by one map — the framework separates this choice from 𝒫 and ℰ.", 13.5, SLATE, style="italic")
    s.done("fig7_specialization.svg")


# ---------------------------------------------------------------- fig 8
def box(s: Svg, x, y, w, h, head, body, col=TEAL, fill="white"):
    s.rect(x, y, w, h, fill, col, 1.8, 10)
    s.text(x + w / 2, y + 26, head, 14.5, col, weight="bold")
    for k, t in enumerate(body):
        s.text(x + w / 2, y + 52 + k * 20, t, 12.5, INK)


def fig8():
    s = Svg("Fig 8 - Map of the full NGEK structure")
    s.title("Fig. 8 — Map:  the whole NGEK structure at once",
            "Observe  →  accumulate  →  choose virtual path  →  render  →  crop")
    box(s, 40, 110, 190, 130, "OBSERVE", ["frames Iᵢ, times τᵢ", "optional ω(s) ∈ so(3)"], BLUE, LIGHT)
    box(s, 275, 110, 190, 130, "ESTIMATE  ℰ", ["(Tᵢ , cᵢ) per pair", "Tᵢ ∈ G,  cᵢ ∈ [0,1]", "low cᵢ ⇒ Tᵢ = e, flagged"], BLUE)
    box(s, 510, 110, 190, 130, "ACCUMULATE", ["C₀ = e", "Cᵢ = Tᵢ·Cᵢ₋₁", "observed path C ∈ Gᴺ"], TEAL)
    box(s, 745, 110, 215, 130, "CHOOSE  𝒫_Λ", ["virtual path S ∈ Gᴺ", "energy E_Λ(C, S)", "lookahead L (Fig. 6)"], TEAL, LIGHT)
    box(s, 745, 300, 215, 120, "RENDER", ["Wᵢ = SᵢCᵢ⁻¹", "Ĩᵢ = Iᵢ ∘ Wᵢ⁻¹"], AMBER)
    box(s, 510, 300, 190, 120, "CROP  κ_f", ["D′ ⊆ ⋂ᵢ Wᵢ(D)", "retained area ↓ as", "excursion ↑"], AMBER, LIGHT)
    box(s, 275, 300, 190, 120, "OUTPUT", ["stabilized frames Ĩᵢ", "on domain D′"], INK)
    s.arrow(230, 175, 270, 175)
    s.arrow(465, 175, 505, 175)
    s.arrow(700, 175, 740, 175)
    s.arrow(852, 240, 852, 295)
    s.arrow(745, 360, 705, 360)
    s.arrow(510, 360, 470, 360)
    # gyro feed
    s.rect(40, 300, 190, 120, PALE_AMBER, AMBER, 1.6, 10)
    s.text(135, 326, "GYRO PATH", 14.5, AMBER, weight="bold")
    s.text(135, 352, "ΔR = exp ∫(ω − b) ds", 12.5, INK)
    s.text(135, 374, "calibration (R, δ, b)", 12.5, INK)
    s.text(135, 396, "rotation only", 12.5, RED)
    s.arrow(135, 240, 135, 295, AMBER)
    s.line(230, 360, 270, 360, AMBER, 2)
    s.arrow(230, 360, 273, 300, AMBER)
    s.text(250, 335, "fuse", 12, AMBER, "start")
    # energy feed
    s.line(852, 240, 852, 262, TEAL, 1.6, dash="5 4")
    s.text(500, 478, "Free choices (the tuple 𝔑):     G   ·   ℰ   ·   Λ (kernel / energy weights)   ·   L (lookahead)   ·   f (crop cap)", 15, INK, weight="bold")
    s.text(500, 508, "Conserved: slow/intentional component · group validity · time order · valid interior D′", 13.5, TEAL)
    s.text(500, 535, "Any instance = one point in this diagram.  Swapping ℰ never rewrites 𝒫 or ℛ — that is the modularity claim (C1).", 13, SLATE, style="italic")
    s.done("fig8_map.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()


if __name__ == "__main__":
    main()
