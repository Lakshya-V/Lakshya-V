#!/usr/bin/env python3
"""
Builds every image used by the profile README ("Kinetic Editorial Gallery").

    python scripts/build_assets.py            # everything
    python scripts/build_assets.py --no-gif   # skip the slow hero animation

Needs Pillow, NumPy and fontTools. On first run it downloads two OFL fonts
(Instrument Serif, Space Grotesk) from the google/fonts repository into
scripts/.fonts/ (git-ignored). SVG text is converted to outlines, so the
artwork looks identical for every viewer and no font files are published.

Hero pipeline: NumPy renders each frame at 2x with analytic anti-aliasing,
filled gradients, lighting and soft shadows -> Lanczos downsample -> one
global 255-colour palette (median cut + k-means over samples from the whole
loop) -> 8x8 ordered dithering (position-stable, so no frame-to-frame shimmer)
-> unchanged pixels become transparent so each frame stores only motion.
"""
from __future__ import annotations

import math
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONT_DIR = ROOT / "scripts" / ".fonts"
TAU = 2 * math.pi

# ---------------------------------------------------------------- palette
INK = (11, 11, 15)
INK2 = (19, 19, 26)
IVORY = (246, 241, 231)
IVORY2 = (236, 228, 213)
TEXT_D = (21, 20, 26)        # dark text on ivory
MUTE_D = (146, 148, 162)     # muted text on ink
MUTE_L = (118, 110, 100)     # muted text on ivory
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

COBALT = (46, 92, 255)
VIOLET = (124, 77, 242)
DEEPV = (70, 36, 160)
CORAL = (255, 110, 84)
AMBER = (255, 178, 56)
TEAL = (22, 186, 168)
ROSE = (255, 92, 140)

SPECTRUM = [COBALT, VIOLET, ROSE, CORAL, AMBER, TEAL, COBALT]


def mix(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def hx(c):
    return "#{:02X}{:02X}{:02X}".format(*c)


def n(v):
    s = f"{v:.1f}"
    s = s[:-2] if s.endswith(".0") else s
    return "0" if s == "-0" else s


def o(a):
    return f"{a:.2f}".rstrip("0").rstrip(".") or "0"


def pts(P):
    return " ".join(f"{n(x)},{n(y)}" for x, y in P)


def esc(t):
    return t.replace("&amp;", "&").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def save_text(rel, text):
    p = ASSETS / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")
    print(f"  {rel:34s} {p.stat().st_size / 1024:7.1f} KB")


# ---------------------------------------------------------------- fonts
FONT_SRC = {
    "InstrumentSerif-Regular.ttf": "instrumentserif/InstrumentSerif-Regular.ttf",
    "InstrumentSerif-Italic.ttf": "instrumentserif/InstrumentSerif-Italic.ttf",
    "SpaceGrotesk[wght].ttf": "spacegrotesk/SpaceGrotesk%5Bwght%5D.ttf",
}


def ensure_fonts():
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rel in FONT_SRC.items():
        p = FONT_DIR / name
        if not p.exists():
            print(f"  downloading {name}")
            urllib.request.urlretrieve("https://raw.githubusercontent.com/google/fonts/main/ofl/" + rel, p)
    from fontTools.varLib import instancer
    for w in (400, 500, 600):
        p = FONT_DIR / f"SpaceGrotesk-{w}.ttf"
        if not p.exists():
            instancer.instantiateVariableFont(TTFont(FONT_DIR / "SpaceGrotesk[wght].ttf"), {"wght": w}).save(p)


class VFont:
    """Text -> SVG outline paths (no kerning; fine for these faces)."""

    def __init__(self, file):
        self.file = str(FONT_DIR / file)
        self.tt = TTFont(self.file)
        self.gs = self.tt.getGlyphSet()
        self.cmap = self.tt.getBestCmap()
        self.upm = self.tt["head"].unitsPerEm
        self.hmtx = self.tt["hmtx"]

    def _g(self, ch):
        return self.cmap.get(ord(ch), ".notdef")

    def width(self, s, size, sp=0):
        k = size / self.upm
        return sum(self.hmtx[self._g(c)][0] * k for c in s) + sp * max(0, len(s) - 1)

    def path(self, s, size, x, y, sp=0):
        k = size / self.upm
        out = []
        for c in s:
            g = self._g(c)
            pen = SVGPathPen(self.gs, ntos=lambda v: n(v))
            self.gs[g].draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
            out.append(pen.getCommands())
            x += self.hmtx[g][0] * k + sp
        return "".join(out)

    def pil(self, size):
        return ImageFont.truetype(self.file, size)


SERIF = SERIF_I = SANS = SANS_M = SANS_B = None


def load_fonts():
    global SERIF, SERIF_I, SANS, SANS_M, SANS_B
    ensure_fonts()
    SERIF = VFont("InstrumentSerif-Regular.ttf")
    SERIF_I = VFont("InstrumentSerif-Italic.ttf")
    SANS = VFont("SpaceGrotesk-400.ttf")
    SANS_M = VFont("SpaceGrotesk-500.ttf")
    SANS_B = VFont("SpaceGrotesk-600.ttf")


# ---------------------------------------------------------------- SVG builder
def _stops(stops):
    out = []
    for s in stops:
        off, c = s[0], s[1]
        a = s[2] if len(s) > 2 else 1
        op = f' stop-opacity="{o(a)}"' if a != 1 else ""
        out.append(f'<stop offset="{o(off)}" stop-color="{hx(c)}"{op}/>')
    return "".join(out)


class SVG:
    def __init__(self, w, h, title, desc, bg=None):
        self.w, self.h, self.title, self.desc, self.bg = w, h, title, desc, bg
        self.defs, self.body, self._n = [], [], 0

    def uid(self, p):
        self._n += 1
        return f"{p}{self._n}"

    def lin(self, stops, x1=0, y1=0, x2=1, y2=0, user=False):
        i = self.uid("g")
        u = ' gradientUnits="userSpaceOnUse"' if user else ""
        self.defs.append(f'<linearGradient id="{i}" x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}"{u}>'
                         f'{_stops(stops)}</linearGradient>')
        return f"url(#{i})"

    def rad(self, stops, cx=0.5, cy=0.5, r=0.5, fx=None, fy=None):
        i = self.uid("r")
        f = f' fx="{fx}" fy="{fy}"' if fx is not None else ""
        self.defs.append(f'<radialGradient id="{i}" cx="{cx}" cy="{cy}" r="{r}"{f}>{_stops(stops)}</radialGradient>')
        return f"url(#{i})"

    def shadow(self, dy=8, blur=10, op=0.35, color=BLACK, dx=0):
        i = self.uid("f")
        self.defs.append(f'<filter id="{i}" x="-40%" y="-40%" width="180%" height="180%">'
                         f'<feDropShadow dx="{dx}" dy="{dy}" stdDeviation="{blur}" flood-color="{hx(color)}" '
                         f'flood-opacity="{o(op)}"/></filter>')
        return f"url(#{i})"

    def blur(self, sd):
        i = self.uid("b")
        self.defs.append(f'<filter id="{i}" x="-50%" y="-50%" width="200%" height="200%">'
                         f'<feGaussianBlur stdDeviation="{n(sd)}"/></filter>')
        return f"url(#{i})"

    def add(self, *els):
        for e in els:
            if isinstance(e, (list, tuple)):
                self.body.extend(e)
            else:
                self.body.append(e)

    def render(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d">\n'
                f'<title id="t">{esc(self.title)}</title>\n<desc id="d">{esc(self.desc)}</desc>\n')
        self.defs.append(f'<clipPath id="frame"><rect width="{self.w}" height="{self.h}"/></clipPath>')
        defs = "<defs>" + "".join(self.defs) + "</defs>\n"
        bg = f'<rect width="{self.w}" height="{self.h}" fill="{hx(self.bg)}"/>\n' if self.bg else ""
        return head + defs + bg + '<g clip-path="url(#frame)">\n' + "\n".join(self.body) + "\n</g>\n</svg>\n"


def T(font, s, size, x, y, fill, sp=0, anchor="start", op=1.0):
    w = font.width(s, size, sp)
    if anchor == "middle":
        x -= w / 2
    elif anchor == "end":
        x -= w
    opa = f' fill-opacity="{o(op)}"' if op < 1 else ""
    if not isinstance(fill, str):
        fill = hx(fill)
    return f'<path d="{font.path(s, size, x, y, sp)}" fill="{fill}"{opa}/>'


def label(x, y, text, color, accent=CORAL, size=12):
    return [f'<rect x="{x}" y="{y - 5}" width="18" height="2" fill="{hx(accent)}"/>',
            T(SANS_M, text, size, x + 28, y, color, sp=3.2)]


def pill(x, y, text, color):
    w = SANS_B.width(text, 10.5, 2.4) + 34
    return [f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="26" rx="13" fill="none" '
            f'stroke="{hx(color)}" stroke-width="1.3"/>',
            f'<circle cx="{n(x + 13)}" cy="{n(y + 13)}" r="3" fill="{hx(color)}"/>',
            T(SANS_B, text, 10.5, x + 23, y + 17, color, sp=2.4)]


def sphere(svg, cx, cy, r, color, shadow_y=None, op=1.0):
    g = svg.rad([(0, mix(color, WHITE, 0.6)), (0.42, color), (1, mix(color, BLACK, 0.55))],
                cx=0.38, cy=0.34, r=0.72, fx=0.32, fy=0.28)
    hl = svg.rad([(0, WHITE, 0.75), (1, WHITE, 0)], cx=0.34, cy=0.28, r=0.32)
    out = []
    if shadow_y is not None:
        out.append(f'<ellipse cx="{n(cx + r * 0.15)}" cy="{n(shadow_y)}" rx="{n(r * 1.05)}" ry="{n(r * 0.24)}" '
                   f'fill="#000" fill-opacity="0.32" filter="{svg.blur(max(2, r / 5))}"/>')
    opa = f' opacity="{o(op)}"' if op < 1 else ""
    out.append(f'<g{opa}><circle cx="{n(cx)}" cy="{n(cy)}" r="{n(r)}" fill="{g}"/>'
               f'<circle cx="{n(cx)}" cy="{n(cy)}" r="{n(r)}" fill="{hl}"/></g>')
    return out


def arch_d(cx, yb, hw, ht):
    yc = yb - ht + hw
    return f"M{n(cx - hw)},{n(yb)} V{n(yc)} A{n(hw)},{n(hw)} 0 0 1 {n(cx + hw)},{n(yc)} V{n(yb)} Z"


def arches(svg, cx, yb, specs, shadow=True):
    """specs: [(half_width, height, top_colour, bottom_colour)] outermost first."""
    out = []
    sh = svg.shadow(dy=6, blur=9, op=0.45) if shadow else None
    shade = svg.lin([(0, BLACK, 0.32), (0.45, BLACK, 0), (0.7, WHITE, 0.08), (1, BLACK, 0.3)])
    for hw, ht, c0, c1 in specs:
        fill = svg.lin([(0, c0), (1, c1)], 0, 0, 0, 1)
        f = f' filter="{sh}"' if sh else ""
        out.append(f'<path d="{arch_d(cx, yb, hw, ht)}" fill="{fill}"{f}/>')
        out.append(f'<path d="{arch_d(cx, yb, hw, ht)}" fill="{shade}"/>')
    return out


def petals(svg, cx, cy, count, rin, rout, width, stops, rot=0, op=1.0):
    g = svg.lin(stops, 0, 0, 1, 0)
    a = (rout - rin) / 2
    out = [f'<g opacity="{o(op)}">']
    for k in range(count):
        ang = rot + k * 360 / count
        out.append(f'<ellipse cx="{n(cx + rin + a)}" cy="{n(cy)}" rx="{n(a)}" ry="{n(width / 2)}" fill="{g}" '
                   f'transform="rotate({n(ang)} {n(cx)} {n(cy)})"/>')
    out.append("</g>")
    return out


def square_frame(svg, cx, cy, half, rot, width, stops, op=1.0):
    g = svg.lin(stops, 0, 0, 1, 1)
    return (f'<rect x="{n(cx - half)}" y="{n(cy - half)}" width="{n(2 * half)}" height="{n(2 * half)}" fill="none" '
            f'stroke="{g}" stroke-width="{n(width)}" stroke-opacity="{o(op)}" '
            f'transform="rotate({n(rot)} {n(cx)} {n(cy)})"/>')


# ---------------------------------------------------------------- 3D helper (Jigen)
class Cam:
    def __init__(self, cx, cy, d):
        self.cx, self.cy, self.d = cx, cy, d

    def proj(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        f = self.d / (self.d - P[:, 2])
        return np.stack([self.cx + P[:, 0] * f, self.cy - P[:, 1] * f], 1), f


# =====================================================================
# HERO - raster renderer
# =====================================================================
HW, HH, HR = 1000, 520, 2          # design size and render scale
HC = (722.0, 262.0)                 # centre of the installation


def _c(c):
    return np.array(c, np.float32) / 255.0


def ramp(t, stops):
    t = np.clip(t, 0, 1)
    pos = np.linspace(0, 1, len(stops))
    cols = np.array([_c(c) for c in stops])
    return np.stack([np.interp(t, pos, cols[:, i]) for i in range(3)], -1).astype(np.float32)


class Canvas:
    """Premultiplied RGBA float canvas in design units, rendered at scale R."""

    def __init__(self, W=HW, H=HH, R=HR, fill=None):
        self.W, self.H, self.R = W, H, R
        self.rgb = np.zeros((H * R, W * R, 3), np.float32)
        self.a = np.zeros((H * R, W * R), np.float32)
        if fill is not None:
            self.rgb[:] = _c(fill)
            self.a[:] = 1

    def copy(self):
        c = Canvas.__new__(Canvas)
        c.W, c.H, c.R = self.W, self.H, self.R
        c.rgb, c.a = self.rgb.copy(), self.a.copy()
        return c

    def grid(self, x0, y0, x1, y1):
        R = self.R
        i0, i1 = max(0, int(y0 * R)), min(self.H * R, int(math.ceil(y1 * R)))
        j0, j1 = max(0, int(x0 * R)), min(self.W * R, int(math.ceil(x1 * R)))
        if i0 >= i1 or j0 >= j1:
            return None
        ys = (np.arange(i0, i1, dtype=np.float32) + 0.5) / R
        xs = (np.arange(j0, j1, dtype=np.float32) + 0.5) / R
        X, Y = np.meshgrid(xs, ys)
        return (slice(i0, i1), slice(j0, j1)), X, Y

    def aa(self, d):
        return np.clip(0.5 - d * self.R, 0, 1)

    def over(self, sl, rgb, a):
        a3 = a[..., None]
        self.rgb[sl] = rgb * a3 + self.rgb[sl] * (1 - a3)
        self.a[sl] = a + self.a[sl] * (1 - a)

    def comp(self, layer):
        self.rgb = layer.rgb + self.rgb * (1 - layer.a[..., None])
        self.a = layer.a + self.a * (1 - layer.a)

    def image(self, size=None):
        im = Image.fromarray((np.clip(self.rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
        return im.resize(size, Image.LANCZOS) if size else im


def r_glow(cv, cx, cy, r, color, strength):
    g = cv.grid(cx - r, cy - r, cx + r, cy + r)
    if not g:
        return
    sl, X, Y = g
    d = np.hypot(X - cx, Y - cy) / r
    cv.over(sl, _c(color), (np.clip(1 - d, 0, 1) ** 2.2 * strength).astype(np.float32))


def r_square(cv, cx, cy, half, rot, width, alpha, hue_shift=0.0):
    ext = half * 1.42 + width
    g = cv.grid(cx - ext, cy - ext, cx + ext, cy + ext)
    if not g:
        return
    sl, X, Y = g
    dx, dy = X - cx, Y - cy
    c, s = math.cos(rot), math.sin(rot)
    u, v = c * dx + s * dy, -s * dx + c * dy
    qx, qy = np.abs(u) - half, np.abs(v) - half
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    band = np.abs(d) - width / 2
    inner = np.abs(d + 16) - 0.7
    t = (np.arctan2(dy, dx) / TAU + 0.5 + hue_shift) % 1.0
    col = ramp(t, SPECTRUM)
    a = np.maximum(cv.aa(band), cv.aa(inner) * 0.45) * alpha
    cv.over(sl, col, a.astype(np.float32))


def r_petals(cv, cx, cy, count, rin, rout, wratio, rot, stops, alpha):
    g = cv.grid(cx - rout - 2, cy - rout - 2, cx + rout + 2, cy + rout + 2)
    if not g:
        return
    sl, X, Y = g
    dx, dy = X - cx, Y - cy
    rho = np.hypot(dx, dy)
    sec = TAU / count
    phi = (np.arctan2(dy, dx) - rot + sec / 2) % sec - sec / 2
    u, v = rho * np.cos(phi), rho * np.sin(phi)
    a = (rout - rin) / 2              # vesica (pointed lens) of half-length a, half-width b
    b = a * wratio
    Rv = (a * a + b * b) / (2 * b)
    d = np.hypot(u - (rin + a), np.abs(v) + (Rv - b)) - Rv
    tpos = (u - rin) / (rout - rin)
    col = ramp(tpos, stops)
    light = np.clip(1 - (v / b) ** 2, 0, 1)
    col = col * (0.62 + 0.38 * light[..., None]) + 0.10 * (light ** 6)[..., None]
    cv.over(sl, col, (cv.aa(d) * alpha).astype(np.float32))


def r_ring(cv, cx, cy, rx, ry, tilt, width, alpha, half, hue_shift=0.0):
    ext = max(rx, ry) + width + 2
    g = cv.grid(cx - ext, cy - ext, cx + ext, cy + ext)
    if not g:
        return
    sl, X, Y = g
    dx, dy = X - cx, Y - cy
    c, s = math.cos(tilt), math.sin(tilt)
    u, v = c * dx + s * dy, -s * dx + c * dy
    f = (u / rx) ** 2 + (v / ry) ** 2 - 1
    gr = 2 * np.sqrt((u / rx ** 2) ** 2 + (v / ry ** 2) ** 2) + 1e-6
    d = np.abs(f) / gr - width / 2
    m = (v >= 0) if half == "front" else (v < 0)
    t = (np.arctan2(v / ry, u / rx) / TAU + 0.5 + hue_shift) % 1.0
    col = ramp(t, SPECTRUM)
    k = 1.0 if half == "front" else 0.55
    cv.over(sl, col, (cv.aa(d) * m * alpha * k).astype(np.float32))


def ring_point(cx, cy, rx, ry, tilt, ang):
    u, v = rx * math.cos(ang), ry * math.sin(ang)
    c, s = math.cos(tilt), math.sin(tilt)
    return cx + c * u - s * v, cy + s * u + c * v, math.sin(ang)   # depth: >0 is front


def r_sphere(cv, cx, cy, r, color, alpha=1.0, glass=False, rim=TEAL):
    g = cv.grid(cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2)
    if not g:
        return
    sl, X, Y = g
    dx, dy = (X - cx) / r, (Y - cy) / r
    rho2 = dx * dx + dy * dy
    nz = np.sqrt(np.clip(1 - rho2, 0, 1))
    L = np.array([-0.5, -0.62, 0.6])
    L /= np.linalg.norm(L)
    H = L + np.array([0, 0, 1.0])
    H /= np.linalg.norm(H)
    diff = np.clip(dx * L[0] + dy * L[1] + nz * L[2], 0, 1)
    spec = np.clip(dx * H[0] + dy * H[1] + nz * H[2], 0, 1) ** 36
    fres = (1 - nz) ** 2.5
    col = _c(color) * ((0.36 if glass else 0.22) + 0.9 * diff)[..., None] + spec[..., None] * 0.95 + fres[..., None] * _c(rim) * 0.45
    edge = cv.aa((np.sqrt(rho2) - 1) * r)
    if glass:
        a = np.clip(0.58 + 0.42 * fres + spec, 0, 1) * edge * alpha
    else:
        a = edge * alpha
    cv.over(sl, np.clip(col, 0, 1).astype(np.float32), a.astype(np.float32))


def r_shadow(cv, cx, cy, rx, ry, strength):
    g = cv.grid(cx - rx * 1.6, cy - ry * 1.6, cx + rx * 1.6, cy + ry * 1.6)
    if not g:
        return
    sl, X, Y = g
    d = np.hypot((X - cx) / rx, (Y - cy) / ry)
    cv.over(sl, _c(BLACK), (np.clip(1 - d / 1.5, 0, 1) ** 1.6 * strength).astype(np.float32))


def r_arch(cv, cx, yb, hw, ht, stops, alpha=1.0, shadow=True):
    yt = yb - ht
    yc = yt + hw
    g = cv.grid(cx - hw - 30, yt - 30, cx + hw + 30, yb + 2)
    if not g:
        return
    sl, X, Y = g

    def sdf(ox, oy):
        x, y = X - ox, Y - oy
        circ = np.hypot(x - cx, y - yc) - hw
        box = np.maximum(np.abs(x - cx) - hw, y - yb)
        return np.where(y < yc, circ, box)

    if shadow:
        ds = sdf(9, 7)
        cv.over(sl, _c(BLACK), (np.clip(1 - (ds + 3) / 22, 0, 1) ** 1.4 * 0.55 * (Y < yb)).astype(np.float32))
    d = sdf(0, 0)
    col = ramp((Y - yt) / ht, stops)
    s = np.clip((X - cx) / hw, -1, 1)
    shade = 0.70 + 0.36 * (1 - s * s) + 0.10 * np.clip(-s, 0, 1)
    col = col * shade[..., None]
    rim = cv.aa(np.abs(d + 1.6) - 0.7) * 0.35
    col = col + rim[..., None] * 0.6
    cv.over(sl, np.clip(col, 0, 1).astype(np.float32), (cv.aa(d) * alpha).astype(np.float32))


ARCHES = [  # half-width, height, gradient top -> bottom
    (104, 262, [VIOLET, DEEPV, (34, 20, 84)]),
    (80, 222, [COBALT, (30, 60, 190), (18, 34, 110)]),
    (57, 180, [CORAL, ROSE, (150, 40, 90)]),
    (36, 136, [(30, 26, 44), (14, 13, 20), (10, 10, 14)]),
]
ARCH_BASE = HC[1] + 140


def hero_static_layers():
    bg = Canvas(fill=INK)
    r_glow(bg, HC[0], HC[1], 420, DEEPV, 0.55)
    r_glow(bg, HC[0] + 160, HC[1] - 150, 260, COBALT, 0.22)
    r_glow(bg, HC[0] - 140, HC[1] + 210, 240, CORAL, 0.16)
    arch = Canvas()
    for hw, ht, st in ARCHES:
        r_arch(arch, HC[0], ARCH_BASE, hw, ht, st)
    g = arch.grid(HC[0] - 190, ARCH_BASE - 2, HC[0] + 190, ARCH_BASE + 2)
    sl, X, Y = g
    a = arch.aa(np.abs(Y - ARCH_BASE - 0.5) - 0.6) * np.clip(1 - np.abs(X - HC[0]) / 190, 0, 1) * 0.6
    arch.over(sl, ramp((X - HC[0] + 190) / 380, [COBALT, CORAL, AMBER]), a.astype(np.float32))
    return bg, arch


RINGS = [  # rx, ry, tilt, width, alpha, revolutions per loop, phase, sphere radius, sphere colour
    (318, 74, math.radians(-11), 2.2, 0.95, 1, 0.6, 15, AMBER),
    (246, 118, math.radians(24), 1.6, 0.75, -1, 2.4, 10, TEAL),
]

SATELLITES = [  # x, y, radius, colour, float frequency, amplitude, phase
    (505, 92, 11, COBALT, 1, 9, 0.0),
    (958, 418, 17, CORAL, 2, 7, 1.3),
    (598, 470, 8, TEAL, 3, 5, 2.2),
    (930, 96, 7, ROSE, 1, 12, 3.1),
]


def hero_frame(t, bg, arch):
    cv = bg.copy()
    cx, cy = HC
    # interlocking frames: counter-rotating squares (90 degrees = full symmetry)
    # -> they open from one square into an eight-point star and back
    r_square(cv, cx, cy, 196, math.radians(8) + TAU / 4 * t, 5, 0.75)
    r_square(cv, cx, cy, 196, math.radians(8) - TAU / 4 * t, 5, 0.55, hue_shift=0.5)
    # petal mandalas: outer turns clockwise, inner counter-clockwise; both breathe
    breathe = math.sin(TAU * t)
    # (16-fold, so a 22.5 degree turn per loop is seamless)
    # (24- and 16-fold: 15 and 22.5 degree turns per loop are seamless)
    r_petals(cv, cx, cy, 24, 138, 262 + 8 * breathe, 0.26, TAU / 24 * t,
             [DEEPV, VIOLET, ROSE, CORAL], 0.9)
    r_petals(cv, cx, cy, 16, 100, 212 - 6 * breathe, 0.30 + 0.06 * math.sin(2 * TAU * t),
             -TAU / 16 * t + TAU / 32, [COBALT, TEAL, AMBER], 0.95)
    # orbits: back halves, and any sphere currently behind the portal
    pos = []
    for rx, ry, tilt, w, a, rev, ph, sr, sc in RINGS:
        r_ring(cv, cx, cy, rx, ry, tilt, w, a, "back", hue_shift=ph / TAU)
        px, py, depth = ring_point(cx, cy, rx, ry, tilt, TAU * rev * t + ph)
        pos.append((px, py, depth, sr, sc))
    for px, py, depth, sr, sc in pos:
        if depth < 0:
            r_sphere(cv, px, py, sr * (1 + 0.18 * depth), sc)
    cv.comp(arch)
    # the floating glass sphere inside the portal
    fy = 10 * math.sin(TAU * t + 0.8)
    r_shadow(cv, cx, ARCH_BASE - 2, 38 - fy * 0.8, 6, 0.55)
    r_sphere(cv, cx, ARCH_BASE - 92 + fy, 46, AMBER, glass=True, rim=CORAL)
    for rx, ry, tilt, w, a, rev, ph, sr, sc in RINGS:
        r_ring(cv, cx, cy, rx, ry, tilt, w, a, "front", hue_shift=ph / TAU)
    for px, py, depth, sr, sc in pos:
        if depth >= 0:
            r_sphere(cv, px, py, sr * (1 + 0.18 * depth), sc)
    for sx, sy, r, c, freq, amp, ph in SATELLITES:
        r_sphere(cv, sx, sy + amp * math.sin(TAU * freq * t + ph), r, c)
    return cv


def hero_text_layer():
    """Static typography as a premultiplied RGBA layer at render scale."""
    R = HR
    im = Image.new("RGBA", (HW * R, HH * R), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def spaced(x, y, s, font, fill, sp):
        for ch in s:
            d.text((x * R, y * R), ch, font=font, fill=fill, anchor="ls")
            x += font.getlength(ch) / R + sp
        return x

    d.rectangle([56 * R, 82 * R, 74 * R, 84 * R], fill=CORAL)
    spaced(84, 88, "01 — ENTRANCE", SANS_M.pil(12 * R), MUTE_D, 3.2)
    d.text((52 * R, 208 * R), "Lakshya", font=SERIF.pil(122 * R), fill=IVORY, anchor="ls")
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).text((56 * R, 318 * R), "Vats", font=SERIF_I.pil(122 * R), fill=255, anchor="ls")
    xs = np.clip((np.arange(HW * R) / R - 56) / 200, 0, 1)
    grad = np.broadcast_to((ramp(xs, [CORAL, AMBER]) * 255).astype(np.uint8)[None], (HH * R, HW * R, 3))
    im.paste(Image.fromarray(np.ascontiguousarray(grad), "RGB"), (0, 0), mask)
    d.text((58 * R, 372 * R), "I build systems that see, move & act.", font=SANS.pil(20 * R),
           fill=IVORY + (235,), anchor="ls")
    sm = SANS_M.pil(11 * R)
    x = 58
    for i, word in enumerate(("COMPUTER VISION", "ROBOTICS", "AGENTIC AI")):
        if i:
            d.ellipse([(x + 5) * R, 421.5 * R, (x + 10) * R, 426.5 * R], fill=(COBALT, CORAL)[i - 1])
            x += 20
        x = spaced(x, 428, word, sm, IVORY, 2.6) + 2
    spaced(58, 478, "VELLORE, INDIA  ·  @LAKSHYA-V", SANS.pil(int(10.5 * R)), MUTE_D, 2.4)
    arr = np.asarray(im).astype(np.float32) / 255
    layer = Canvas()
    layer.a = arr[..., 3].copy()
    layer.rgb = arr[..., :3] * layer.a[..., None]
    return layer


BAYER8 = (np.array([[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
                    [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
                    [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
                    [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]]) + 0.5) / 64 - 0.5


def build_palette(frames, k=255):
    rng = np.random.default_rng(3)
    px = np.concatenate([f.reshape(-1, 3) for f in frames[::3]])
    px = px[rng.choice(len(px), min(len(px), 600_000), replace=False)]
    side = int(math.sqrt(len(px)))
    im = Image.fromarray(np.ascontiguousarray(px[: side * side].reshape(side, side, 3)), "RGB")
    q = im.quantize(k, method=Image.Quantize.MEDIANCUT, kmeans=3)
    pal = np.array(q.getpalette()[: k * 3], np.float32).reshape(-1, 3)
    if len(pal) < k:
        pal = np.vstack([pal, np.repeat(pal[:1], k - len(pal), 0)])
    lv = np.arange(64, dtype=np.float32) * 255 / 63
    grid = np.stack(np.meshgrid(lv, lv, lv, indexing="ij"), -1).reshape(-1, 3)
    lut = np.empty(len(grid), np.uint8)
    for i in range(0, len(grid), 16384):
        d = ((grid[i:i + 16384, None, :] - pal[None]) ** 2).sum(-1)
        lut[i:i + 16384] = d.argmin(1)
    return pal.astype(np.uint8), lut


def dither_index(frame, lut, strength):
    h, w, _ = frame.shape
    th = np.tile(BAYER8, (h // 8 + 1, w // 8 + 1))[:h, :w, None] * strength
    v = np.clip(frame.astype(np.float32) + th, 0, 255)
    q = np.rint(v * 63 / 255).astype(np.int32)
    return lut[(q[..., 0] * 64 + q[..., 1]) * 64 + q[..., 2]]


def build_hero(frames=52, ms=90, dither=8.0):
    print("  rendering hero ...")
    bg, arch = hero_static_layers()
    text = hero_text_layer()
    still = hero_frame(0.12, bg, arch)
    still.comp(text)
    p = ASSETS / "hero" / "hero-static.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    still.image((HW, HH)).save(p, optimize=True)
    print(f"  {'hero/hero-static.png':34s} {p.stat().st_size / 1024:7.1f} KB")
    out = []
    for i in range(frames):
        cv = hero_frame(i / frames, bg, arch)
        cv.comp(text)
        out.append(np.asarray(cv.image((HW, HH))))
    pal, lut = build_palette(out)
    flat = [int(v) for v in pal.reshape(-1)] + [0, 0, 0]
    idx = [dither_index(f, lut, dither) for f in out]
    ims = []
    for k, a in enumerate(idx):
        b = a.copy()
        if k:
            b[a == idx[k - 1]] = 255           # unchanged -> transparent
        im = Image.fromarray(b, "P")
        im.putpalette(flat)
        ims.append(im)
    p = ASSETS / "hero" / "hero.gif"
    ims[0].save(p, save_all=True, append_images=ims[1:], duration=ms, loop=0, disposal=1,
                transparency=255, optimize=False)
    print(f"  {'hero/hero.gif':34s} {p.stat().st_size / 1024:7.1f} KB  ({frames} frames x {ms} ms)")


# =====================================================================
# SECTION PANELS (self-contained light / dark plates, 1000 wide)
# =====================================================================

def sun(svg, cx, cy, upper=True, op=1.0):
    """Concentric half-discs: the 'rising' architectural motif shared by panels."""
    bands = [(250, DEEPV, VIOLET), (214, COBALT, (30, 64, 200)), (178, VIOLET, ROSE),
             (142, ROSE, CORAL), (106, CORAL, AMBER), (70, AMBER, (255, 214, 140)), (34, IVORY, IVORY2)]
    sh = svg.shadow(dy=-4 if upper else 4, blur=7, op=0.35)
    out = [f'<g opacity="{o(op)}">']
    for r, c0, c1 in bands:
        sweep = 1 if upper else 0
        d = f"M{n(cx - r)},{n(cy)} A{n(r)},{n(r)} 0 0 {sweep} {n(cx + r)},{n(cy)} Z"
        g = svg.lin([(0, c0), (1, c1)], 0, 0, 1, 1)
        out.append(f'<path d="{d}" fill="{g}" filter="{sh}"/>')
    out.append("</g>")
    return out


def panel_person():
    W, H = 1000, 400
    s = SVG(W, H, "02 — The Person",
            "Where AI meets the physical world. A rising sun of concentric half-discs in violet, cobalt, rose, "
            "coral and saffron, ringed by petals, with an orbit and floating spheres.", bg=IVORY)
    cx, cy = 770, 400
    s.add(petals(s, cx, cy, 24, 262, 330, 15, [(0, CORAL), (1, AMBER, 0.15)], rot=-180 + 3.75, op=0.9))
    s.add(sun(s, cx, cy))
    ring = s.lin([(0, COBALT), (0.5, VIOLET), (1, CORAL)])
    s.add(f'<ellipse cx="{cx}" cy="{cy - 120}" rx="300" ry="64" fill="none" stroke="{ring}" '
          f'stroke-width="2" transform="rotate(-8 {cx} {cy - 120})"/>')
    s.add(sphere(s, 495, 280, 16, COBALT))
    s.add(sphere(s, 952, 150, 10, TEAL))
    s.add(label(56, 74, "02 — THE PERSON", MUTE_L))
    s.add(T(SERIF, "Where AI meets", 64, 52, 172, TEXT_D))
    w = SERIF.width("the ", 64)
    s.add(T(SERIF, "the ", 64, 52, 240, TEXT_D))
    s.add(T(SERIF_I, "physical world.", 64, 52 + w, 240, s.lin([(0, CORAL), (1, ROSE)])))
    s.add(T(SANS_M, "PERCEPTION  ·  ROBOTS  ·  AGENTS", 11, 56, 318, MUTE_L, sp=2.6))
    save_text("panels/person.svg", s.render())


def panel_header(slug, number, plain, italic, desc, dark=True, art=None, h=230, sub=None):
    W = 1000
    s = SVG(W, h, f"{number} — {plain}{italic}", desc, bg=INK if dark else IVORY)
    if art:
        art(s, W, h)
    fg, mute = (IVORY, MUTE_D) if dark else (TEXT_D, MUTE_L)
    s.add(label(56, 70, f"{number} — {(sub or (plain + italic)).upper()}", mute))
    w = SERIF.width(plain, 72)
    s.add(T(SERIF, plain, 72, 52, 156, fg))
    grad = s.lin([(0, CORAL), (1, AMBER)]) if dark else s.lin([(0, VIOLET), (1, COBALT)])
    s.add(T(SERIF_I, italic, 72, 52 + w, 156, grad))
    save_text(f"panels/{slug}.svg", s.render())


def art_experiments(s, W, H):
    s.add(petals(s, 770, 0, 24, 262, 330, 15, [(0, VIOLET), (1, COBALT, 0.1)], rot=3.75, op=0.8))
    s.add(sun(s, 770, 0, upper=False, op=0.95))
    s.add(sphere(s, 952, 196, 12, AMBER))


def art_workshop(s, W, H):
    cx, cy, rx, ry, tilt = 760, 125, 200, 70, -0.1
    ring = s.lin([(0, COBALT), (0.5, ROSE), (1, AMBER)])
    s.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="none" stroke="{ring}" '
          f'stroke-width="2" transform="rotate({n(math.degrees(tilt))} {cx} {cy})"/>')
    s.add(sphere(s, cx, cy, 22, VIOLET))
    sh = s.shadow(dy=5, blur=7, op=0.18)
    for k, key in enumerate(WORKSHOP):
        a = TAU * (k / 6) + 0.5
        u, v = rx * math.cos(a), ry * math.sin(a)
        x = cx + u * math.cos(tilt) - v * math.sin(tilt)
        y = cy + u * math.sin(tilt) + v * math.cos(tilt)
        s.add(f'<circle cx="{n(x)}" cy="{n(y)}" r="25" fill="#FFFFFF" filter="{sh}"/>')
        s.add(f'<g transform="translate({n(x - 15)} {n(y - 15)}) scale(1.25)">' + "".join(glyph(key, s)) + "</g>")


def art_field(s, W, H):
    cx, cy = 820, 118
    s.add(f'<circle cx="{cx}" cy="{cy}" r="170" fill="{s.rad([(0, DEEPV, 0.6), (1, DEEPV, 0)])}"/>')
    s.add(square_frame(s, cx, cy, 78, 8, 6, [(0, COBALT), (1, VIOLET)], op=0.9))
    s.add(square_frame(s, cx, cy, 78, 53, 6, [(0, CORAL), (1, AMBER)], op=0.9))
    s.add(arches(s, cx, cy + 70, [(46, 120, VIOLET, DEEPV), (32, 92, CORAL, ROSE), (18, 62, (30, 26, 44), INK)]))
    s.add(sphere(s, cx + 128, cy - 50, 9, TEAL))
    s.add(sphere(s, cx - 140, cy + 40, 13, AMBER))


def panel_exit():
    W, H = 1000, 510
    s = SVG(W, H, "06 — Exit",
            "Thanks for stopping by. Let's build something that moves. A closing installation echoing the "
            "entrance: interlocking frames, petal rings, a portal of arches and an orbit.", bg=INK)
    cx, cy = 500, 190
    s.add(f'<circle cx="{cx}" cy="{cy}" r="280" fill="{s.rad([(0, DEEPV, 0.7), (1, DEEPV, 0)])}"/>')
    s.add(square_frame(s, cx, cy, 150, 8, 5, [(0, COBALT), (0.5, VIOLET), (1, CORAL)], op=0.8))
    s.add(square_frame(s, cx, cy, 150, 53, 5, [(0, AMBER), (0.5, ROSE), (1, TEAL)], op=0.6))
    s.add(petals(s, cx, cy, 12, 98, 200, 32, [(0, DEEPV), (0.4, VIOLET), (0.75, ROSE), (1, CORAL)], rot=0, op=0.92))
    s.add(petals(s, cx, cy, 12, 74, 150, 26, [(0, COBALT), (0.6, TEAL), (1, AMBER)], rot=15, op=0.95))
    ring = s.lin([(0, AMBER), (0.5, CORAL), (1, VIOLET)])
    s.add(f'<ellipse cx="{cx}" cy="{cy}" rx="250" ry="58" fill="none" stroke="{ring}" '
          f'stroke-width="2" transform="rotate(-10 {cx} {cy})"/>')
    yb = cy + 105
    s.add(arches(s, cx, yb, [(80, 200, VIOLET, (34, 20, 84)), (62, 170, COBALT, (18, 34, 110)),
                             (44, 138, CORAL, (150, 40, 90)), (28, 104, (30, 26, 44), INK)]))
    s.add(sphere(s, cx, yb - 66, 30, AMBER, shadow_y=yb - 3))
    s.add(sphere(s, cx + 243, cy - 14, 12, AMBER))
    s.add(sphere(s, cx - 236, cy + 52, 8, TEAL))
    s.add(label(56, 70, "06 — EXIT", MUTE_D))
    lt = "Let's build something that "
    w = SERIF.width(lt, 48) + SERIF_I.width("moves.", 48)
    x0 = cx - w / 2
    s.add(T(SERIF, lt, 48, x0, 456, IVORY))
    s.add(T(SERIF_I, "moves.", 48, x0 + SERIF.width(lt, 48), 456, s.lin([(0, CORAL), (1, AMBER)])))
    s.add(T(SANS_M, "THANKS FOR STOPPING BY", 11, cx, 488, MUTE_D, sp=3, anchor="middle"))
    save_text("panels/exit.svg", s.render())


# =====================================================================
# EXHIBITS
# =====================================================================

def exhibit_text(s, x, y, num, name, status, status_c, numgrad, fg, mute, nsize=150, tsize=64):
    s.add(label(x, y, f"EXHIBIT {num}", mute))
    s.add(T(SERIF, num, nsize, x - 4, y + nsize * 0.86, s.lin(numgrad, 0, 0, 1, 1)))
    s.add(T(SERIF, name, tsize, x - 2, y + nsize * 0.86 + tsize * 0.95, fg))
    s.add(pill(x, y + nsize * 0.86 + tsize * 0.95 + 20, status, status_c))


def exhibit_jigen():
    W, H = 1000, 540
    s = SVG(W, H, "Exhibit 01 — Jigen",
            "Objects on a glowing perspective floor, lit by two camera beams. Each carries an uncertainty halo "
            "and a trail, and is lifted into a floating graph of memory nodes above the scene.", bg=INK2)
    cam = Cam(660, 200, 900)
    GY, MY = -170, 95
    s.add(f'<circle cx="650" cy="330" r="420" fill="{s.rad([(0, DEEPV, 0.55), (1, DEEPV, 0)])}"/>')
    s.defs.append('<linearGradient id="fv" gradientUnits="userSpaceOnUse" x1="0" y1="250" x2="0" y2="520">'
                  '<stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff"/></linearGradient>'
                  '<linearGradient id="fh" gradientUnits="userSpaceOnUse" x1="300" y1="0" x2="520" y2="0">'
                  '<stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff"/></linearGradient>'
                  f'<mask id="mv"><rect width="{W}" height="{H}" fill="url(#fv)"/></mask>'
                  f'<mask id="mh"><rect width="{W}" height="{H}" fill="url(#fh)"/></mask>')
    gstroke = s.lin([(0, COBALT), (0.5, VIOLET), (1, TEAL)], 300, 0, 1000, 0, user=True)
    grid = ['<g mask="url(#mh)"><g mask="url(#mv)">']
    for X in range(-720, 721, 60):
        xy, _ = cam.proj([[X, GY, -760], [X, GY, 300]])
        grid.append(f'<line x1="{n(xy[0][0])}" y1="{n(xy[0][1])}" x2="{n(xy[1][0])}" y2="{n(xy[1][1])}" '
                    f'stroke="{gstroke}" stroke-opacity="0.55"/>')
    for Z in range(-760, 301, 60):
        xy, _ = cam.proj([[-1100, GY, Z], [1100, GY, Z]])
        grid.append(f'<line x1="{n(xy[0][0])}" y1="{n(xy[0][1])}" x2="{n(xy[1][0])}" y2="{n(xy[1][1])}" '
                    f'stroke="{gstroke}" stroke-opacity="0.55"/>')
    grid.append("</g></g>")
    s.add(grid)

    objs = [(-200, -40, 30, CORAL, (1.0, 0.5)), (20, -380, 60, AMBER, (-0.9, 0.8)),
            (200, -120, 24, ROSE, (-1.0, -0.2)), (360, -520, 78, TEAL, (0.5, 1.0))]
    cams = [(452, 112), (960, 104)]
    floor = [cam.proj([[X, GY, Z]])[0][0] for X, Z, *_ in objs]
    xs = [p[0] for p in floor]
    ys = [p[1] for p in floor]
    for cx_, cy_ in cams:
        beam = s.lin([(0, VIOLET, 0.32), (1, VIOLET, 0)], cx_, cy_, sum(xs) / 4, max(ys), user=True)
        s.add(f'<polygon points="{pts([(cx_, cy_), (min(xs) - 30, max(ys) + 20), (max(xs) + 30, max(ys) + 20)])}" '
              f'fill="{beam}"/>')
    nodes = []
    for X, Z, sig, col, (tx, tz) in objs:
        xy, f = cam.proj([[X, GY, Z]])
        (px, py), f = xy[0], f[0]
        halo = s.rad([(0, col, 0.55), (0.6, col, 0.18), (1, col, 0)])
        s.add(f'<ellipse cx="{n(px)}" cy="{n(py)}" rx="{n(sig * 2.2 * f)}" ry="{n(sig * 0.75 * f)}" fill="{halo}"/>')
        s.add(f'<ellipse cx="{n(px)}" cy="{n(py)}" rx="{n(sig * f)}" ry="{n(sig * 0.34 * f)}" fill="none" '
              f'stroke="{hx(col)}" stroke-opacity="0.8" stroke-dasharray="3 4"/>')
        for k in range(1, 9):
            (qx, qy), = cam.proj([[X + tx * 28 * k, GY, Z + tz * 28 * k]])[0]
            s.add(f'<circle cx="{n(qx)}" cy="{n(qy)}" r="{n(2.6 * f)}" fill="{hx(col)}" fill-opacity="{o(0.7 * (1 - k / 9))}"/>')
        r = 17 * f
        oy = py - r * 1.05
        s.add(sphere(s, px, oy, r, col, shadow_y=py))
        L = 8
        x0, y0, x1, y1 = px - r - 8, oy - r - 8, px + r + 8, oy + r + 8
        for (bx, by, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            s.add(f'<polyline points="{pts([(bx + dx * L, by), (bx, by), (bx, by + dy * L)])}" fill="none" '
                  f'stroke="{hx(IVORY)}" stroke-opacity="0.85" stroke-width="1.4"/>')
        (mx, my), = cam.proj([[X, MY, Z]])[0]
        s.add(f'<line x1="{n(px)}" y1="{n(y0)}" x2="{n(mx)}" y2="{n(my)}" stroke="{hx(IVORY)}" stroke-opacity="0.3" '
              f'stroke-dasharray="2 4"/>')
        nodes.append((mx, my, 5 + sig / 12, col))
    for i, j in ((0, 1), (1, 3), (0, 2), (2, 3), (1, 2)):
        (ax, ay, _, ca), (bx, by, _, cb) = nodes[i], nodes[j]
        g = s.lin([(0, ca), (1, cb)], ax, ay, bx, by, user=True)
        s.add(f'<path d="M{n(ax)},{n(ay)} Q{n((ax + bx) / 2)},{n(min(ay, by) - 46)} {n(bx)},{n(by)}" fill="none" '
              f'stroke="{g}" stroke-width="2"/>')
    for mx, my, r, col in nodes:
        s.add(sphere(s, mx, my, r, col))
    for cx_, cy_ in cams:
        s.add(sphere(s, cx_, cy_, 7, IVORY))
        s.add(f'<circle cx="{cx_}" cy="{cy_}" r="13" fill="none" stroke="{hx(IVORY)}" stroke-opacity="0.35"/>')
    exhibit_text(s, 52, 70, "01", "Jigen", "BUILDING", TEAL, [(0, COBALT), (0.6, VIOLET), (1, ROSE)], IVORY, MUTE_D)
    s.add(T(SERIF_I, "Perception with memory.", 26, 52, 470, MUTE_D))
    save_text("exhibits/jigen.svg", s.render())


def exhibit_bolpe():
    W, H = 600, 440
    rng = random.Random(7)
    s = SVG(W, H, "Exhibit 02 — BolPe",
            "A voice ripples out in coloured bands from the corner, becomes a spoken waveform, and settles "
            "into the rows of a ledger card; one entry sends a message onward.", bg=IVORY)
    sx, sy = 48, 440
    sh = s.shadow(dy=3, blur=4, op=0.18)
    for r, c in ((150, VIOLET), (122, ROSE), (94, CORAL), (66, AMBER)):
        s.add(f'<path d="M{sx},{sy - r} A{r},{r} 0 0 1 {sx + r},{sy}" fill="none" stroke="{hx(c)}" '
              f'stroke-width="14" stroke-linecap="round" filter="{sh}"/>')
    s.add(sphere(s, sx + 6, sy - 6, 22, CORAL))
    wg = s.lin([(0, CORAL), (0.5, ROSE), (1, VIOLET)], 215, 0, 420, 0, user=True)
    syl = [(240, 16, 30), (275, 14, 48), (312, 18, 40), (350, 14, 54), (388, 16, 34), (414, 10, 20)]
    for x in range(214, 426, 7):
        env = sum(h * math.exp(-((x - c) / wd) ** 2) for c, wd, h in syl)
        h = max(2.5, env * (0.6 + 0.4 * abs(math.sin(x * 0.27))) + rng.uniform(-2, 2))
        s.add(f'<line x1="{x}" y1="{n(368 - h)}" x2="{x}" y2="{n(368 + h)}" stroke="{wg}" stroke-width="3.6" '
              f'stroke-linecap="round"/>')
    cx0, cy0, cw, ch = 438, 64, 128, 248
    rows = [cy0 + 50 + 24 * k for k in range(8)]
    for y in rows[1::2]:
        s.add(f'<path d="M426,368 C436,368 426,{y} {cx0 - 2},{y}" fill="none" stroke="{hx(VIOLET)}" stroke-opacity="0.25"/>')
    s.add(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" rx="10" fill="#FFFFFF" '
          f'filter="{s.shadow(dy=10, blur=14, op=0.18)}"/>')
    s.add(f'<rect x="{cx0 + 16}" y="{cy0 + 18}" width="58" height="7" rx="3.5" fill="{hx(TEXT_D)}"/>')
    credit = {1, 4, 6}
    for k, y in enumerate(rows):
        s.add(f'<line x1="{cx0 + 12}" y1="{y + 10}" x2="{cx0 + cw - 12}" y2="{y + 10}" stroke="{hx(TEXT_D)}" stroke-opacity="0.08"/>')
        s.add(f'<rect x="{cx0 + 16}" y="{y - 3}" width="{rng.randint(34, 58)}" height="6" rx="3" fill="{hx(TEXT_D)}" fill-opacity="0.55"/>')
        aw = rng.randint(18, 30)
        c = CORAL if k in credit else COBALT
        s.add(f'<rect x="{cx0 + cw - 26 - aw}" y="{y - 3}" width="{aw}" height="6" rx="3" fill="{hx(c)}"/>')
        if k in credit:
            s.add(f'<circle cx="{cx0 + cw - 15}" cy="{y}" r="3" fill="{hx(AMBER)}"/>')
    bx, by = 500, 336
    s.add(f'<path d="M{cx0 + cw - 15},{rows[6] + 4} C{cx0 + cw + 14},{rows[6] + 30} {bx + 70},{by - 24} {bx + 56},{by}" '
          f'fill="none" stroke="{hx(TEAL)}" stroke-width="1.4" stroke-dasharray="2 4"/>')
    s.add(f'<path d="M{bx + 10},{by} h54 a12,12 0 0 1 12,12 v8 a12,12 0 0 1 -12,12 h-40 l-12,9 v-9 '
          f'a12,12 0 0 1 -12,-12 v-8 a12,12 0 0 1 12,-12 z" fill="{hx(TEAL)}" filter="{s.shadow(dy=5, blur=6, op=0.2)}"/>')
    for k in range(3):
        s.add(f'<circle cx="{bx + 24 + k * 12}" cy="{by + 16}" r="2.4" fill="#fff"/>')
    exhibit_text(s, 40, 56, "02", "BolPe", "BUILDING", CORAL, [(0, CORAL), (1, AMBER)], TEXT_D, MUTE_L,
                 nsize=104, tsize=50)
    save_text("exhibits/bolpe.svg", s.render())


def exhibit_tracemark():
    W, H = 400, 440
    rng = random.Random(11)
    s = SVG(W, H, "Exhibit 03 — Trace-Mark",
            "A printed page whose word gaps carry hidden bits, revealed in colour under a glass loupe, "
            "beside a column of codewords with parity symbols.", bg=INK2)
    for y in range(20, 250, 12):
        for x in range(200, 400, 12):
            xx = x + (6 if (y // 12) % 2 else 0)
            d = math.hypot(xx - 330, y - 110)
            if d < 150:
                c = mix(VIOLET, ROSE, min(1, d / 150))
                s.add(f'<circle cx="{xx}" cy="{y}" r="{n(0.7 + 2.0 * (1 - d / 150))}" fill="{hx(c)}" fill-opacity="0.35"/>')
    words, marks = [], []
    for li in range(8):
        y = 288 + li * 17
        x = 52
        while x < 214:
            w = min(rng.randint(10, 32), 222 - x)
            words.append(f'<rect x="{x}" y="{y - 2.5}" width="{w}" height="5" rx="2.5" fill="{hx(TEXT_D)}" fill-opacity="0.6"/>')
            bit = rng.random() < 0.5
            gap = 9 if bit else 5
            marks.append((x + w + gap / 2, y, bit))
            x += w + gap
    s.defs.append(f'<g id="words">{"".join(words)}</g><clipPath id="lens"><circle cx="190" cy="340" r="58"/></clipPath>')
    tf = 'transform="rotate(-5 140 340)"'
    s.add(f'<g {tf}><rect x="34" y="266" width="206" height="160" rx="4" fill="{hx(IVORY)}" '
          f'filter="{s.shadow(dy=10, blur=12, op=0.45)}"/><use href="#words"/></g>')
    s.add(f'<circle cx="190" cy="340" r="58" fill="{hx(IVORY)}"/>')
    mag = [f'<g clip-path="url(#lens)"><g transform="translate(190 340) scale(1.9) translate(-190 -340)"><g {tf}>'
           f'<use href="#words"/>']
    for mx, my, bit in marks:
        c = CORAL if bit else COBALT
        mag.append(f'<circle cx="{n(mx)}" cy="{n(my - 6.5)}" r="{1.6 if bit else 1.1}" fill="{hx(c)}"/>')
    mag.append("</g></g></g>")
    s.add(mag)
    glass = s.rad([(0, WHITE, 0), (0.75, TEAL, 0.10), (0.95, TEAL, 0.45), (1, WHITE, 0.7)])
    s.add(f'<circle cx="190" cy="340" r="58" fill="{glass}"/>')
    s.add('<ellipse cx="172" cy="314" rx="22" ry="11" fill="#fff" fill-opacity="0.35" transform="rotate(-30 172 314)"/>')
    s.add(f'<line x1="232" y1="382" x2="268" y2="418" stroke="{s.lin([(0, AMBER), (1, CORAL)])}" stroke-width="9" stroke-linecap="round"/>')
    s.add(f'<circle cx="190" cy="340" r="58" fill="none" stroke="{s.lin([(0, AMBER), (1, CORAL)], 0, 0, 1, 1)}" stroke-width="3.5"/>')
    x0, y0 = 300, 268
    fixed = {(2, 1), (5, 3)}
    for r in range(9):
        for c in range(5):
            x, y = x0 + c * 14, y0 + r * 14
            if c >= 3:
                s.add(f'<rect x="{x}" y="{y}" width="10" height="10" rx="2" fill="{hx(AMBER)}"/>')
            elif rng.random() < 0.5:
                s.add(f'<rect x="{x}" y="{y}" width="10" height="10" rx="2" fill="{hx(IVORY)}" fill-opacity="0.85"/>')
            else:
                s.add(f'<rect x="{x + .6}" y="{y + .6}" width="8.8" height="8.8" rx="2" fill="none" stroke="{hx(MUTE_D)}" stroke-opacity="0.6"/>')
            if (r, c) in fixed:
                s.add(f'<circle cx="{x + 5}" cy="{y + 5}" r="9.5" fill="none" stroke="{hx(TEAL)}" stroke-width="1.6"/>')
    exhibit_text(s, 32, 52, "03", "Trace-Mark", "COMPLETED", AMBER, [(0, TEAL), (1, COBALT)], IVORY, MUTE_D,
                 nsize=96, tsize=42)
    save_text("exhibits/trace-mark.svg", s.render())


# =====================================================================
# WORKSHOP GLYPHS, CONTACT BUTTONS
# =====================================================================
WORKSHOP = ["languages", "ai-vision", "backend", "robotics", "tools", "exploring"]


def glyph(key, s):
    """24x24 geometric glyph per workshop category."""
    g = lambda st: s.lin(st, 0, 0, 1, 1)
    if key == "languages":
        return [f'<path d="M12,2 L22,20 H2 Z" fill="{g([(0, COBALT), (1, VIOLET)])}"/>',
                f'<path d="M12,9 L16.5,17 H7.5 Z" fill="{hx(AMBER)}"/>']
    if key == "ai-vision":
        return [f'<ellipse cx="12" cy="12" rx="11" ry="7" fill="{g([(0, TEAL), (1, COBALT)])}"/>',
                f'<circle cx="12" cy="12" r="4.6" fill="{hx(CORAL)}"/>', '<circle cx="10.6" cy="10.6" r="1.4" fill="#fff"/>']
    if key == "backend":
        return [f'<path d="M12,{y} L21,{y + 4.5} L12,{y + 9} L3,{y + 4.5} Z" fill="{c}"/>'
                for y, c in ((12, hx(DEEPV)), (7.5, hx(VIOLET)), (3, g([(0, COBALT), (1, TEAL)])))]
    if key == "robotics":
        return [f'<path d="{arch_d(12, 22, 9, 20)}" fill="{g([(0, AMBER), (1, CORAL)])}"/>',
                f'<path d="{arch_d(12, 22, 4.5, 11)}" fill="{hx(INK)}"/>', f'<circle cx="12" cy="16" r="2.4" fill="{hx(AMBER)}"/>']
    if key == "tools":
        return [f'<rect x="4" y="4" width="16" height="16" fill="none" stroke="{hx(ROSE)}" stroke-width="2.6" transform="rotate(45 12 12)"/>',
                f'<rect x="5" y="5" width="14" height="14" fill="none" stroke="{hx(COBALT)}" stroke-width="2.6"/>']
    return [f'<ellipse cx="12" cy="12" rx="11" ry="4.6" fill="none" stroke="{g([(0, VIOLET), (1, ROSE)])}" stroke-width="2" '
            f'transform="rotate(-20 12 12)"/>', f'<circle cx="12" cy="12" r="5" fill="{g([(0, AMBER), (1, CORAL)])}"/>',
            f'<circle cx="21.5" cy="8.3" r="2" fill="{hx(TEAL)}"/>']


def build_workshop_glyphs():
    for key in WORKSHOP:
        names = {"ai-vision": "AI & Vision", "backend": "Backend & Web"}
        s = SVG(24, 24, names.get(key, key.title()), "Workshop category glyph")
        s.add(glyph(key, s))
        save_text(f"workshop/{key}.svg", s.render())


def build_buttons():
    specs = [("mail", "MAIL", "Write to Lakshya", [(0, CORAL), (1, AMBER)]),
             ("linkedin", "LINKEDIN", "Lakshya on LinkedIn", [(0, COBALT), (1, TEAL)]),
             ("repositories", "ALL REPOSITORIES", "All repositories", [(0, VIOLET), (1, ROSE)])]
    for slug, text, title, st in specs:
        w, h = 260, 64
        s = SVG(w, h, title, "Contact button")
        ring = s.lin(st, 0, 0, 1, 1)
        s.add(f'<rect x="1.5" y="1.5" width="{w - 3}" height="{h - 3}" rx="{(h - 3) / 2}" fill="{hx(INK)}" '
              f'stroke="{ring}" stroke-width="2"/>')
        s.add(sphere(s, 34, h / 2, 12, st[0][1]))
        s.add(T(SANS_B, text, 12, 60, h / 2 + 4.5, IVORY, sp=3))
        s.add(f'<path d="M{w - 40},{h / 2} h14 m-5,-5 l5,5 l-5,5" fill="none" stroke="{hx(IVORY)}" '
              f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>')
        save_text(f"connect/{slug}.svg", s.render())


# =====================================================================
def main():
    load_fonts()
    print("building assets/")
    build_workshop_glyphs()
    build_buttons()
    panel_person()
    panel_header("experiments", "03", "Selected ", "Experiments",
                 "Selected Experiments. The rising sun from the previous panel continues here as its reflection.",
                 dark=True, art=art_experiments)
    panel_header("workshop", "04", "The ", "Workshop",
                 "The Workshop. Six geometric glyphs, one per toolkit category, strung on a coloured orbit.",
                 dark=False, art=art_workshop, h=250)
    panel_header("field-notes", "05", "Beyond ", "Code",
                 "Field Notes: Beyond Code. Interlocking frames around a small portal of arches.",
                 dark=True, art=art_field, sub="FIELD NOTES")
    panel_exit()
    exhibit_jigen()
    exhibit_bolpe()
    exhibit_tracemark()
    if "--no-gif" not in sys.argv:
        build_hero()


if __name__ == "__main__":
    main()
