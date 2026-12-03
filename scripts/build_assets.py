#!/usr/bin/env python3
"""
Builds every image used by the profile README.

    python scripts/build_assets.py

Writes into assets/. Needs Pillow and NumPy. The animated hero is rendered
with Georgia and Segoe UI from the system font folder (Windows); on other
systems it falls back to DejaVu, which changes the hero typography.

Palette ("Kinetic Digital Museum"):
    background #101319, plate #151A22, ivory #F0EEE8, grey #A5ABB5,
    blue #6D91D8, cyan #65C6CF, amber #D9A477
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
TAU = 2 * math.pi

BG = (16, 19, 25)
BG2 = (21, 26, 34)
SPOT = (25, 31, 41)
IVORY = (240, 238, 232)
GREY = (165, 171, 181)
BLUE = (109, 145, 216)
CYAN = (101, 198, 207)
AMBER = (217, 164, 119)

SERIF = "Georgia, 'Times New Roman', serif"
SANS = "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"


def mix(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


PLANE = mix(BG2, GREY, 0.035)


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


def write(rel, text):
    p = ASSETS / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")
    print(f"  {rel:34s} {p.stat().st_size / 1024:6.1f} KB")


# --------------------------------------------------------------------------
# 3D helpers
# --------------------------------------------------------------------------

def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Cam:
    """Simple perspective camera looking down -z; +z points at the viewer."""

    def __init__(self, cx, cy, d):
        self.cx, self.cy, self.d = cx, cy, d

    def proj(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        f = self.d / (self.d - P[:, 2])
        return np.stack([self.cx + P[:, 0] * f, self.cy - P[:, 1] * f], 1), P[:, 2]


CUBE_V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
CUBE_E = [(i, j) for i in range(8) for j in range(i + 1, 8)
          if (np.abs(CUBE_V[i] - CUBE_V[j]) > 0).sum() == 1]
_B = math.sqrt(8) / 3
TETRA_V = np.array([[0, 1, 0]] + [[_B * math.cos(a), -1 / 3, _B * math.sin(a)]
                                  for a in (TAU / 4, TAU / 4 + TAU / 3, TAU / 4 + 2 * TAU / 3)])
TETRA_E = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def path3d(P, cam, col, a_front, a_back, w, zc, closed=False):
    """Project a 3D polyline; split it into front / back runs around depth zc."""
    P = np.asarray(P, float)
    if closed:
        P = np.vstack([P, P[:1]])
    xy, z = cam.proj(P)
    out, run, cur = [], [xy[0]], None

    def flush():
        out.append(dict(k="path", pts=run, c=col, a=a_front if cur else a_back,
                        w=w, layer=2 if cur else 0))

    for i in range(len(P) - 1):
        front = (z[i] + z[i + 1]) / 2 >= zc
        if cur is None:
            cur = front
        elif front != cur:
            flush()
            run, cur = [xy[i]], front
        run.append(xy[i + 1])
    flush()
    return out


# --------------------------------------------------------------------------
# Hero: the museum entrance
# --------------------------------------------------------------------------

HERO_W, HERO_H = 1200, 480


def hero_scene(t):
    """All primitives of the sculpture at loop phase t in [0, 1). Seamless at t=1."""
    cam = Cam(880, 232, 1500)
    P = []
    fl = 9 * math.sin(TAU * t)                      # slow float
    O = np.array([0.0, fl, 0.0])
    tilt = rz(math.radians(10)) @ rx(math.radians(-16))

    # plinth shadow: tightens as the sculpture rises
    (sx, sy), = cam.proj([[0, -182, 0]])[0]
    P.append(dict(k="ellipse", c=(sx, sy), r=(150 - fl * 1.8, 14 - fl * 0.2),
                  fill=(GREY, 0.045), stroke=(GREY, 0.10, 1), layer=-2))

    # layered planes drifting at their own pace
    Rp = ry(math.radians(-30)) @ rx(math.radians(5))
    planes = ((-185, 40, -300, 230, 290), (-100, -5, -240, 190, 250), (170, -55, -260, 160, 210))
    for i, (dx, dy, dz, w, h) in enumerate(planes):
        c = np.array([dx + 7 * math.sin(TAU * t + i * 2.1), dy + 4 * math.cos(TAU * t + i * 1.3), dz])
        q = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]]) @ Rp.T + c
        xy, _ = cam.proj(q)
        P.append(dict(k="poly", pts=xy, fill=(PLANE, 0.9), stroke=(GREY, 0.17 - i * 0.03, 1), layer=-1))

    # translucent sphere: 6 meridians turn 30 degrees per loop (one meridian step)
    r = 125
    (ox, oy), = cam.proj([O])[0]
    P.append(dict(k="ellipse", c=(ox, oy), r=(r, r), fill=(BLUE, 0.06), stroke=(CYAN, 0.28, 1.2), layer=1))
    Rs = tilt @ ry(TAU * t / 12)
    th = np.linspace(0, TAU, 97)
    for k in range(6):
        a = k * math.pi / 6
        M = np.stack([np.cos(th) * math.cos(a), np.sin(th), np.cos(th) * math.sin(a)], 1) * r
        P += path3d(M @ Rs.T + O, cam, BLUE, 0.30, 0.08, 1, O[2])
    for lat in (-55, -25, 25, 55):
        la = math.radians(lat)
        L = np.stack([np.cos(th) * math.cos(la), np.full_like(th, math.sin(la)), np.sin(th) * math.cos(la)], 1) * r
        P += path3d(L @ Rs.T + O, cam, BLUE, 0.22, 0.06, 1, O[2])

    # wireframe cube inside the sphere: 90 degrees per loop
    Rc = tilt @ rx(0.62) @ ry(TAU * t / 4)
    cv = CUBE_V * 68 @ Rc.T + O
    for i, j in CUBE_E:
        P += path3d([cv[i], cv[j]], cam, IVORY, 0.92, 0.30, 1.6, O[2])

    # inner cube: counter-rotates (-270 degrees, same vertex permutation) and
    # swells once per loop - the "occasional" transformation
    pulse = math.sin(math.pi * t) ** 4
    Ri = tilt @ rx(0.62) @ ry(-3 * TAU * t / 4)
    iv = CUBE_V * (24 + 16 * pulse) @ Ri.T + O
    for i, j in CUBE_E:
        P += path3d([iv[i], iv[j]], cam, AMBER, 0.85, 0.35, 1.3, O[2])
    for i in range(8):
        P += path3d([cv[i], iv[i]], cam, CYAN, 0.20, 0.08, 0.8, O[2])

    # orbital ring, gently precessing, with a node running once round per loop
    Rr = rz(math.radians(-14 + 3 * math.sin(TAU * t))) @ rx(math.radians(20))
    th2 = np.linspace(0, TAU, 181)
    ring = np.stack([np.cos(th2), np.zeros_like(th2), np.sin(th2)], 1)
    P += path3d(ring * 190 @ Rr.T + O, cam, CYAN, 0.70, 0.20, 1.3, O[2])
    P += path3d(ring * 199 @ Rr.T + O, cam, BLUE, 0.32, 0.09, 1, O[2])
    phi = TAU * t + 0.4
    for k in range(9, -1, -1):
        a = phi - 0.055 * k
        q = np.array([math.cos(a), 0, math.sin(a)]) * 194.5 @ Rr.T + O
        qxy, z = cam.proj([q])
        front = z[0] >= O[2]
        alpha = (1.0 if k == 0 else 0.45 * (1 - k / 10)) * (1 if front else 0.4)
        rad = 4.6 if k == 0 else 2.1
        P.append(dict(k="ellipse", c=tuple(qxy[0]), r=(rad, rad), fill=(AMBER, alpha), stroke=None,
                      layer=3 if front else 0))

    # tetrahedron: 120 degrees per loop, floating at double frequency
    Tc = np.array([222, 118 + 10 * math.sin(TAU * 2 * t + 1.0), 30])
    Rt = rx(math.radians(12)) @ ry(TAU * t / 3)
    tv = TETRA_V * 42 @ Rt.T + Tc
    for i, j in TETRA_E:
        P += path3d([tv[i], tv[j]], cam, CYAN, 0.92, 0.40, 1.4, Tc[2])

    # one fine filament from the tetrahedron's apex to the sphere
    s_pt = O + r * np.array([0.55, 0.75, 0.37]) / np.linalg.norm([0.55, 0.75, 0.37])
    xy, _ = cam.proj([tv[0], s_pt])
    P.append(dict(k="path", pts=list(xy), c=GREY, a=0.30, w=0.8, layer=2))
    P.append(dict(k="ellipse", c=tuple(xy[1]), r=(2.2, 2.2), fill=(IVORY, 0.8), stroke=None, layer=2))
    return P


HERO_TEXT = [
    dict(x=124, y=116, s="ENTRANCE", fam="sans", size=13, col=GREY, a=0.9, sp=3.5),
    dict(x=88, y=208, s="Lakshya Vats", fam="serif", size=78, col=IVORY, a=1.0, sp=0),
    dict(x=90, y=292, s="I build systems that see, move & act.", fam="serif-i", size=29, col=IVORY, a=0.86, sp=0),
    dict(x=90, y=418, s="KINETIC STUDY N\u00b0 1 \u2014 CUBE, SPHERE, ORBIT, TETRAHEDRON", fam="sans",
         size=11, col=GREY, a=0.62, sp=2.2),
]
HERO_LINES = [  # static accents (x1, y1, x2, y2, colour, alpha, width)
    (90, 111, 112, 111, AMBER, 1.0, 1.5),
    (91, 240, 151, 240, AMBER, 1.0, 2),
]


def _font(fam, size):
    files = {"serif": ["georgia.ttf", "DejaVuSerif.ttf"],
             "serif-i": ["georgiai.ttf", "DejaVuSerif-Italic.ttf"],
             "sans": ["segoeui.ttf", "DejaVuSans.ttf"]}[fam]
    for f in files:
        for base in ("C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/", ""):
            try:
                return ImageFont.truetype(base + f, size)
            except OSError:
                pass
    raise SystemExit(f"no font found for {fam}")


def _rgba(c, a):
    return (*c, max(0, min(255, round(a * 255))))


def _draw(d, prims, S):
    for p in sorted(prims, key=lambda p: p.get("layer", 2)):
        k = p["k"]
        if k == "path":
            d.line([(x * S, y * S) for x, y in p["pts"]], fill=_rgba(p["c"], p["a"]),
                   width=max(1, round(p["w"] * S)), joint="curve")
        elif k == "ellipse":
            (cx, cy), (ex, ey) = p["c"], p["r"]
            st = p.get("stroke")
            d.ellipse([(cx - ex) * S, (cy - ey) * S, (cx + ex) * S, (cy + ey) * S],
                      fill=_rgba(*p["fill"]) if p.get("fill") else None,
                      outline=_rgba(st[0], st[1]) if st else None,
                      width=max(1, round(st[2] * S)) if st else 0)
        elif k == "poly":
            st = p["stroke"]
            d.polygon([(x * S, y * S) for x, y in p["pts"]], fill=_rgba(*p["fill"]),
                      outline=_rgba(st[0], st[1]), width=max(1, round(st[2] * S)))


def _svg_prims(prims):
    out = []
    for p in sorted(prims, key=lambda p: p.get("layer", 2)):
        k = p["k"]
        if k == "path":
            out.append(f'<polyline points="{pts(p["pts"])}" stroke="{hx(p["c"])}" '
                       f'stroke-opacity="{o(p["a"])}" stroke-width="{n(p["w"])}"/>')
        elif k == "ellipse":
            (cx, cy), (ex, ey) = p["c"], p["r"]
            f = p.get("fill")
            st = p.get("stroke")
            attrs = f'fill="{hx(f[0])}" fill-opacity="{o(f[1])}"' if f else 'fill="none"'
            if st:
                attrs += f' stroke="{hx(st[0])}" stroke-opacity="{o(st[1])}" stroke-width="{n(st[2])}"'
            out.append(f'<ellipse cx="{n(cx)}" cy="{n(cy)}" rx="{n(ex)}" ry="{n(ey)}" {attrs}/>')
        elif k == "poly":
            f, st = p["fill"], p["stroke"]
            out.append(f'<polygon points="{pts(p["pts"])}" fill="{hx(f[0])}" fill-opacity="{o(f[1])}" '
                       f'stroke="{hx(st[0])}" stroke-opacity="{o(st[1])}" stroke-width="{n(st[2])}"/>')
    return out


def _spotlight(W, H, S, cx, cy, R):
    yy, xx = np.mgrid[0:H * S, 0:W * S] / S
    g = np.clip(1 - np.hypot(xx - cx, (yy - cy) * 1.25) / R, 0, 1) ** 1.6
    arr = np.array(BG)[None, None] * (1 - g[..., None]) + np.array(SPOT)[None, None] * g[..., None]
    return Image.fromarray(arr.round().astype(np.uint8), "RGB")


def _palette():
    cols = [BG] + [mix(BG, SPOT, k / 8) for k in range(1, 9)] + [mix(BG, PLANE, k / 4) for k in range(1, 5)]
    for c in (IVORY, GREY, BLUE, CYAN, AMBER):
        cols += [mix(BG, c, k / 16) for k in range(1, 17)]
        cols += [mix(SPOT, c, k / 5) for k in range(1, 6)]
    cols = list(dict.fromkeys(cols))[:256]
    flat = [v for c in cols for v in c] + [0] * (768 - 3 * len(cols))
    pal = Image.new("P", (1, 1))
    pal.putpalette(flat)
    return pal


def build_hero(frames=72, ms=75, out_w=1000):
    W, H, S = HERO_W, HERO_H, 2
    out_h = round(H * out_w / W)
    base = _spotlight(W, H, S, 880, 232, 440)
    bd = ImageDraw.Draw(base, "RGBA")
    bd.rectangle([16 * S, 16 * S, (W - 16) * S, (H - 16) * S], outline=_rgba(GREY, 0.12), width=S)
    pal = _palette()
    fonts = {(t["fam"], t["size"]): _font(t["fam"], t["size"] * S) for t in HERO_TEXT}

    def overlay(d):
        for x1, y1, x2, y2, c, a, w in HERO_LINES:
            d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=_rgba(c, a), width=round(w * S))
        for t in HERO_TEXT:
            f = fonts[(t["fam"], t["size"])]
            x, y = t["x"] * S, t["y"] * S
            for ch in (t["s"] if t["sp"] else [t["s"]]):
                d.text((x, y), ch, font=f, fill=_rgba(t["col"], t["a"]), anchor="ls")
                x += f.getlength(ch) + t["sp"] * S

    out = []
    for i in range(frames):
        im = base.copy()
        d = ImageDraw.Draw(im, "RGBA")
        _draw(d, hero_scene(i / frames), S)
        overlay(d)
        im = im.resize((out_w, out_h), Image.LANCZOS)
        out.append(im.quantize(palette=pal, dither=Image.Dither.NONE))
    path = ASSETS / "hero" / "hero.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    # pixels that did not change since the previous frame become transparent
    # (index 255, never used by the palette) so they compress to almost nothing
    arrs = [np.array(f) for f in out]
    delta = [out[0]]
    for prev, cur in zip(arrs, arrs[1:]):
        a = cur.copy()
        a[a == prev] = 255
        im = Image.fromarray(a, "P")
        im.putpalette(pal.getpalette())
        delta.append(im)
    delta[0].save(path, save_all=True, append_images=delta[1:], duration=ms, loop=0,
                  disposal=1, transparency=255, optimize=False)
    print(f"  {'hero/hero.gif':34s} {path.stat().st_size / 1024:6.1f} KB  ({frames} frames x {ms} ms)")

    # static twin for reduced-motion viewers: same geometry, same frame
    body = ['<g fill="none" stroke-linecap="round" stroke-linejoin="round">'] + _svg_prims(hero_scene(0.18)) + ["</g>"]
    for x1, y1, x2, y2, c, a, w in HERO_LINES:
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{hx(c)}" stroke-width="{w}"/>')
    for t in HERO_TEXT:
        fam = SANS if t["fam"] == "sans" else SERIF
        style = ' font-style="italic"' if t["fam"] == "serif-i" else ""
        sp = f' letter-spacing="{t["sp"]}"' if t["sp"] else ""
        body.append(f'<text x="{t["x"]}" y="{t["y"]}" font-family="{fam}" font-size="{t["size"]}"{style}{sp} '
                    f'fill="{hx(t["col"])}" fill-opacity="{o(t["a"])}">{t["s"].replace("&", "&amp;")}</text>')
    write("hero/hero-static.svg", plate(
        W, H, "Lakshya Vats \u2014 I build systems that see, move &amp; act.",
        "A wireframe cube inside a translucent sphere, circled by an orbital ring, with a tetrahedron floating beside it.",
        body, spot=(0.73, 0.48), frame=True))


# --------------------------------------------------------------------------
# Shared SVG plate
# --------------------------------------------------------------------------

def plate(w, h, title, desc, body, label=None, spot=(0.6, 0.45), frame=True, defs=""):
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d">',
         f'<title id="t">{title}</title>',
         f'<desc id="d">{desc}</desc>',
         f'<defs><radialGradient id="spot" cx="{spot[0]}" cy="{spot[1]}" r="0.62">'
         f'<stop offset="0" stop-color="{hx(SPOT)}"/><stop offset="1" stop-color="{hx(BG)}"/></radialGradient>'
         f'<clipPath id="inner"><rect x="17" y="17" width="{w - 34}" height="{h - 34}"/></clipPath>{defs}</defs>',
         f'<rect width="{w}" height="{h}" fill="{hx(BG)}"/>',
         f'<rect width="{w}" height="{h}" fill="url(#spot)"/>']
    s.append('<g clip-path="url(#inner)">')
    s += body
    s.append("</g>")
    if frame:
        s.append(f'<rect x="16.5" y="16.5" width="{w - 33}" height="{h - 33}" fill="none" '
                 f'stroke="{hx(GREY)}" stroke-opacity="0.12"/>')
    if label:
        s.append(f'<line x1="48" y1="53" x2="66" y2="53" stroke="{hx(AMBER)}" stroke-width="1.5"/>')
        s.append(f'<text x="76" y="58" font-family="{SANS}" font-size="12" letter-spacing="3.5" '
                 f'fill="{hx(GREY)}" fill-opacity="0.9">{label}</text>')
    s.append("</svg>")
    return "\n".join(s) + "\n"


def line(x1, y1, x2, y2, c, a=1.0, w=1.0, extra=""):
    return (f'<line x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}" stroke="{hx(c)}" '
            f'stroke-opacity="{o(a)}" stroke-width="{n(w)}"{extra}/>')


def poly(P, c, a=1.0, w=1.0, closed=False, extra=""):
    tag = "polygon" if closed else "polyline"
    return (f'<{tag} points="{pts(P)}" fill="none" stroke="{hx(c)}" stroke-opacity="{o(a)}" '
            f'stroke-width="{n(w)}"{extra}/>')


def circ(x, y, r, fill=None, fa=1.0, stroke=None, sa=1.0, sw=1.0, extra=""):
    f = f'fill="{hx(fill)}" fill-opacity="{o(fa)}"' if fill else 'fill="none"'
    s = f' stroke="{hx(stroke)}" stroke-opacity="{o(sa)}" stroke-width="{n(sw)}"' if stroke else ""
    return f'<circle cx="{n(x)}" cy="{n(y)}" r="{n(r)}" {f}{s}{extra}/>'


def rect(x, y, w, h, fill=None, fa=1.0, stroke=None, sa=1.0, sw=1.0, rx=0, extra=""):
    f = f'fill="{hx(fill)}" fill-opacity="{o(fa)}"' if fill else 'fill="none"'
    s = f' stroke="{hx(stroke)}" stroke-opacity="{o(sa)}" stroke-width="{n(sw)}"' if stroke else ""
    r = f' rx="{n(rx)}"' if rx else ""
    return f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}"{r} {f}{s}{extra}/>'


# --------------------------------------------------------------------------
# Exhibit 01 - Jigen: tracking across cameras, uncertainty, spatial memory
# --------------------------------------------------------------------------

def exhibit_jigen():
    W, H = 1200, 400
    cam = Cam(640, 150, 900)
    GY, MY = -150, 62           # ground height, memory-layer height
    b = []

    # floor grid, fading into the distance
    g = ['<g mask="url(#fade)">']
    for X in range(-660, 661, 60):
        xy, _ = cam.proj([[X, GY, -720], [X, GY, 240]])
        g.append(line(*xy[0], *xy[1], GREY, 0.20, 1))
    for Z in range(-720, 241, 60):
        xy, _ = cam.proj([[-900, GY, Z], [900, GY, Z]])
        g.append(line(*xy[0], *xy[1], GREY, 0.20, 1))
    g.append("</g>")
    b += g

    objs = [  # x, z, sigma, (w, h, d), trail direction
        (-330, -60, 26, (46, 62, 40), (1.0, 0.6)),
        (-70, -390, 58, (40, 52, 40), (-0.8, 0.9)),
        (170, -150, 22, (62, 40, 50), (-1.0, -0.3)),
        (430, -520, 74, (44, 72, 44), (0.6, 1.0)),
    ]

    # memory layer plane
    mp, _ = cam.proj([[-560, MY, -640], [620, MY, -640], [620, MY, 120], [-560, MY, 120]])
    b.append(f'<polygon points="{pts(mp)}" fill="{hx(BLUE)}" fill-opacity="0.035" '
             f'stroke="{hx(BLUE)}" stroke-opacity="0.16" stroke-width="1"/>')

    cams = [(118, 176), (1082, 168)]
    nodes = []
    for idx, (X, Z, sig, (w, h, d), (tx, tz)) in enumerate(objs):
        # uncertainty halos on the floor
        th = np.linspace(0, TAU, 65)
        for m, a in ((1, 0.8), (2, 0.35)):
            ring = np.stack([X + np.cos(th) * sig * m, np.full_like(th, GY), Z + np.sin(th) * sig * m], 1)
            xy, _ = cam.proj(ring)
            b.append(poly(xy, CYAN, a, 1, closed=True, extra=' stroke-dasharray="3 5"'))
        # trajectory
        for k in range(1, 9):
            px, pz = X + tx * 26 * k + 3 * k * k * tz, Z + tz * 26 * k
            (qx, qy), = cam.proj([[px, GY, pz]])[0]
            b.append(circ(qx, qy, 2.2, fill=CYAN, fa=0.55 * (1 - k / 9)))
        # object box + bracket
        bx = np.array([[X + sx * w / 2, GY + sy * h, Z + sz * d / 2]
                       for sx in (-1, 1) for sy in (0, 1) for sz in (-1, 1)])
        xy, _ = cam.proj(bx)
        for i, j in CUBE_E:
            b.append(line(*xy[i], *xy[j], CYAN, 0.45, 1))
        x0, y0 = xy.min(0) - 7
        x1, y1 = xy.max(0) + 7
        L = 9
        for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            b.append(poly([(cx + dx * L, cy), (cx, cy), (cx, cy + dy * L)], IVORY, 0.8, 1.3))
        # camera sight lines
        mid = ((x0 + x1) / 2, (y0 + y1) / 2)
        for c in cams:
            b.append(line(*c, *mid, BLUE, 0.16, 0.8, ' stroke-dasharray="2 6"'))
        # lift to memory
        (mx, my), = cam.proj([[X, MY, Z]])[0]
        b.append(line((x0 + x1) / 2, y0, mx, my, GREY, 0.30, 0.8, ' stroke-dasharray="2 4"'))
        nodes.append((mx, my, 4.5 + sig / 14, idx))

    for i, j in ((0, 1), (1, 3), (0, 2), (2, 3), (1, 2)):
        b.append(line(*nodes[i][:2], *nodes[j][:2], BLUE, 0.5, 1))
    for mx, my, r, idx in nodes:
        if idx == 2:
            b.append(circ(mx, my, r + 7, stroke=AMBER, sa=0.35, sw=1))
            b.append(circ(mx, my, r, fill=AMBER, fa=0.95))
        else:
            b.append(circ(mx, my, r, fill=BG, stroke=IVORY, sa=0.85, sw=1.3))

    for cx, cy in cams:  # camera glyphs, lens facing the scene
        b.append(rect(cx - 15, cy - 9, 22, 18, fill=BG, stroke=GREY, sa=0.75, sw=1.2, rx=3))
        f = 1 if cx < W / 2 else -1
        lx = cx + 7 if f == 1 else cx - 15
        b.append(poly([(lx, cy - 4), (lx + 9 * f, cy - 9), (lx + 9 * f, cy + 9), (lx, cy + 4)],
                      GREY, 0.75, 1.2, closed=True))

    defs = ('<linearGradient id="fg" gradientUnits="userSpaceOnUse" x1="0" y1="225" x2="0" y2="380">'
            '<stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff"/></linearGradient>'
            f'<mask id="fade"><rect width="{W}" height="{H}" fill="url(#fg)"/></mask>')
    write("exhibits/jigen.svg", plate(
        W, H, "Exhibit 01 \u2014 Jigen",
        "Objects on a perspective floor grid, watched by two cameras. Each carries an uncertainty halo and a "
        "trail, and is lifted into a floating memory graph above the scene.",
        b, label="EXHIBIT 01", spot=(0.55, 0.55), defs=defs))


# --------------------------------------------------------------------------
# Exhibit 02 - BolPe: voice turning into a ledger
# --------------------------------------------------------------------------

def exhibit_bolpe():
    W, H = 1200, 400
    rng = random.Random(7)
    cy = 205
    b = []

    # voice source
    sx = 156
    for k, r in enumerate((26, 50, 74, 98)):
        a0, a1 = math.radians(-48), math.radians(48)
        p0 = (sx + r * math.cos(a0), cy + r * math.sin(a0))
        p1 = (sx + r * math.cos(a1), cy + r * math.sin(a1))
        b.append(f'<path d="M{n(p0[0])},{n(p0[1])} A{r},{r} 0 0 1 {n(p1[0])},{n(p1[1])}" fill="none" '
                 f'stroke="{hx(AMBER)}" stroke-opacity="{o(0.85 - 0.18 * k)}" stroke-width="1.4" stroke-linecap="round"/>')
    b.append(circ(sx, cy, 4.5, fill=AMBER))

    # spoken phrase as a waveform
    syll = [(330, 22, 46), (380, 20, 78), (440, 26, 62), (500, 18, 88), (560, 24, 54),
            (620, 22, 80), (680, 20, 58), (725, 16, 30)]
    xs = list(range(300, 748, 7))
    for x in xs:
        env = sum(hgt * math.exp(-((x - c) / wd) ** 2) for c, wd, hgt in syll)
        hgt = max(2.5, env * (0.62 + 0.38 * abs(math.sin(x * 0.23))) + rng.uniform(-3, 3))
        b.append(line(x, cy - hgt, x, cy + hgt, AMBER, 0.30 + 0.55 * min(1, hgt / 80), 3,
                      ' stroke-linecap="round"'))

    # ledger page
    lx, ly, lw, lh = 852, 84, 276, 244
    rows = [ly + 46 + k * 25 for k in range(8)]
    for y in rows:  # speech flowing into rows
        b.append(f'<path d="M760,{cy} C805,{cy} 812,{y} {lx + 2},{y}" fill="none" stroke="{hx(GREY)}" '
                 f'stroke-opacity="0.2" stroke-width="1"/>')
    b.append(rect(lx, ly, lw, lh, fill=BG2, stroke=GREY, sa=0.22, rx=4))
    b.append(rect(lx + 22, ly + 16, 90, 7, fill=IVORY, fa=0.85, rx=3.5))
    b.append(line(lx + 34, ly + 34, lx + 34, ly + lh - 10, BLUE, 0.4, 1))
    credit_rows = {1, 4, 6}
    for k, y in enumerate(rows):
        b.append(line(lx + 12, y + 9, lx + lw - 12, y + 9, GREY, 0.13, 1))
        b.append(rect(lx + 46, y - 3, rng.randint(64, 124), 6, fill=IVORY, fa=0.68, rx=3))
        aw = rng.randint(26, 52)
        col = AMBER if k in credit_rows else BLUE
        b.append(rect(lx + lw - 30 - aw, y - 3, aw, 6, fill=col, fa=0.85, rx=3))
        if k in credit_rows:
            b.append(circ(lx + lw - 16, y, 3, fill=AMBER))

    # a follow-up message leaving the ledger
    bx, by = 1062, 338
    yk = rows[6]
    b.append(f'<path d="M{lx + lw - 16},{yk + 4} C{lx + lw - 16},{by - 6} {bx - 30},{by + 14} {bx},{by + 14}" '
             f'fill="none" stroke="{hx(CYAN)}" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="2 4"/>')
    b.append(f'<path d="M{bx + 10},{by} h44 a10,10 0 0 1 10,10 v8 a10,10 0 0 1 -10,10 h-34 l-10,8 v-8 '
             f'a10,10 0 0 1 -10,-10 v-8 a10,10 0 0 1 10,-10 z" fill="{hx(BG)}" stroke="{hx(CYAN)}" '
             f'stroke-opacity="0.8" stroke-width="1.2"/>')
    for k in range(3):
        b.append(circ(bx + 22 + k * 10, by + 14, 1.8, fill=CYAN, fa=0.9))

    write("exhibits/bolpe.svg", plate(
        W, H, "Exhibit 02 \u2014 BolPe",
        "A voice ripples out from a point, becomes a spoken waveform, and settles into the rows of a shop "
        "ledger; one credit entry sends a message onward.",
        b, label="EXHIBIT 02", spot=(0.45, 0.5)))


# --------------------------------------------------------------------------
# Exhibit 03 - Trace-Mark: spacing that hides data, recovered from a photo
# --------------------------------------------------------------------------

def exhibit_tracemark():
    W, H = 1200, 400
    rng = random.Random(11)
    b = []

    # print texture: a faint halftone field
    for y in range(40, 370, 13):
        for x in range(480, 816, 13):
            x2 = x + (6 if (y // 13) % 2 else 0)
            d = math.hypot(x2 - 650, y - 205)
            if d < 230:
                b.append(circ(x2, y, 0.6 + 1.3 * (1 - d / 230), fill=GREY, fa=0.08))

    # the page: words whose gaps carry bits
    words, marks = [], []
    for li in range(10):
        y = 106 + li * 22
        x = 138 + (0 if li else 0)
        end = 410 if li < 9 else 300
        while x < end:
            w = rng.randint(12, 44)
            w = min(w, end - x) if end - x > 10 else w
            words.append(rect(x, y - 3, w, 6, fill=GREY, fa=0.55, rx=3))
            bit = rng.random() < 0.5
            gap = 11 if bit else 7
            marks.append((x + w + gap / 2, y, bit))
            x += w + gap
    page_tf = 'transform="rotate(-3 275 205)"'
    defs = (f'<g id="words">{"".join(words)}</g>'
            f'<clipPath id="lens"><circle cx="318" cy="214" r="82"/></clipPath>')
    b.append(f'<g {page_tf}>' + rect(112, 74, 326, 262, fill=PLANE, stroke=GREY, sa=0.3, rx=2)
             + '<use href="#words" xlink:href="#words"/></g>')

    # loupe: magnified, the gaps become legible
    b.append(circ(318, 214, 82, fill=PLANE))
    mag = [f'<g clip-path="url(#lens)"><g transform="translate(318 214) scale(1.8) translate(-318 -214)">'
           f'<g {page_tf}><use href="#words" xlink:href="#words"/>']
    for mx, my, bit in marks:
        if bit:
            mag.append(line(mx, my - 8.5, mx, my - 4.5, AMBER, 1, 1.3))
        else:
            mag.append(circ(mx, my - 6.5, 1.1, fill=BLUE))
    mag.append("</g></g></g>")
    b += mag
    hx0, hy0 = 318 + 82 * math.cos(math.radians(45)), 214 + 82 * math.sin(math.radians(45))
    b.append(line(hx0 + 3, hy0 + 3, hx0 + 52, hy0 + 52, GREY, 0.55, 7, ' stroke-linecap="round"'))
    b.append(circ(318, 214, 82, stroke=IVORY, sa=0.7, sw=2))

    # to the phone
    b.append(line(412, 200, 590, 200, GREY, 0.45, 2, ' stroke-dasharray="0.1 7" stroke-linecap="round"'))
    px, py = 598, 76
    b.append(rect(px, py, 140, 250, fill=BG, stroke=IVORY, sa=0.55, sw=1.3, rx=18))
    b.append(line(px + 58, py + 12, px + 82, py + 12, IVORY, 0.4, 2, ' stroke-linecap="round"'))
    quad = [(px + 24, py + 50), (px + 118, py + 42), (px + 124, py + 204), (px + 18, py + 212)]
    b.append(f'<polygon points="{pts(quad)}" fill="{hx(PLANE)}" stroke="{hx(GREY)}" stroke-opacity="0.3"/>')
    for k in range(7):
        t = (k + 1) / 8
        l0 = (quad[0][0] + (quad[3][0] - quad[0][0]) * t + 8, quad[0][1] + (quad[3][1] - quad[0][1]) * t)
        r0 = (quad[1][0] + (quad[2][0] - quad[1][0]) * t - 10, quad[1][1] + (quad[2][1] - quad[1][1]) * t)
        b.append(line(*l0, *r0, GREY, 0.35, 3, ' stroke-dasharray="14 4 22 4 9 4" stroke-linecap="round"'))
    for (qx, qy), (dx, dy) in zip(quad, ((1, 1), (-1, 1), (-1, -1), (1, -1))):
        b.append(poly([(qx + dx * 12, qy - 2 * dy + 2 * dy), (qx, qy), (qx, qy + dy * 12)], CYAN, 0.9, 1.4))

    # decoder: codewords with parity (amber); corrected symbols ringed in cyan
    b.append(line(746, 200, 828, 200, GREY, 0.45, 2, ' stroke-dasharray="0.1 7" stroke-linecap="round"'))
    x0, y0, cs, gap = 842, 104, 11, 12
    fixed = {(1, 9), (3, 3), (4, 20)}
    for r in range(6):
        for gidx in range(3):
            for c in range(8):
                col = gidx * 8 + c
                x = x0 + gidx * (8 * cs + gap) + c * cs
                y = y0 + r * 14
                if c >= 6:
                    b.append(rect(x, y, 8, 8, fill=AMBER, fa=0.8, rx=1.5))
                elif rng.random() < 0.5:
                    b.append(rect(x, y, 8, 8, fill=IVORY, fa=0.7, rx=1.5))
                else:
                    b.append(rect(x + 0.5, y + 0.5, 7, 7, stroke=GREY, sa=0.35, rx=1.5))
                if (r, col) in fixed:
                    b.append(circ(x + 4, y + 4, 8, stroke=CYAN, sa=0.9, sw=1.2))
    b.append(line(984, 196, 984, 238, GREY, 0.4, 1.2, ' stroke-dasharray="0.1 6" stroke-linecap="round"'))
    for k, (kw, vw) in enumerate(((44, 150), (36, 118), (52, 132))):
        y = 254 + k * 20
        b.append(rect(892, y, kw, 6, fill=BLUE, fa=0.8, rx=3))
        b.append(rect(892 + kw + 10, y, vw, 6, fill=IVORY, fa=0.75, rx=3))

    write("exhibits/trace-mark.svg", plate(
        W, H, "Exhibit 03 \u2014 Trace-Mark",
        "A printed page whose word gaps carry hidden bits, revealed under a loupe; a phone photographs the "
        "page, and a grid of codewords with parity symbols recovers the metadata.",
        b, label="EXHIBIT 03", spot=(0.5, 0.5), defs=defs))


# --------------------------------------------------------------------------
# Room labels, buttons, exit mark (transparent, readable on light and dark)
# --------------------------------------------------------------------------

ROMAN = ["I", "II", "III", "IV", "V", "VI"]


def _glyph(i):
    cx, cy = 18, 20
    if i == 1:   # cube
        h = [(cx + 11 * math.cos(math.radians(a)), cy + 11 * math.sin(math.radians(a))) for a in range(-90, 270, 60)]
        return [poly(h, BLUE, 1, 1.3, closed=True), poly([h[3], (cx, cy), h[1]], BLUE, 1, 1.3),
                line(cx, cy, *h[5], BLUE, 1, 1.3)]
    if i == 2:   # sphere + orbit
        return [circ(cx, cy, 8, stroke=CYAN, sw=1.3),
                f'<ellipse cx="{cx}" cy="{cy}" rx="14" ry="4.5" fill="none" stroke="{hx(BLUE)}" '
                f'stroke-width="1.2" transform="rotate(-14 {cx} {cy})"/>', circ(cx + 12.5, cy - 4.5, 2.3, fill=AMBER)]
    if i == 3:   # tetrahedron
        a, b2, c, d = (cx, cy - 12), (cx - 12, cy + 9), (cx + 12, cy + 9), (cx + 3, cy + 3)
        return [poly([a, b2, c], CYAN, 1, 1.3, closed=True), poly([a, d], CYAN, 1, 1.3),
                poly([b2, d, c], CYAN, 0.6, 1.1)]
    if i == 4:   # layered planes
        return [rect(cx - 12, cy - 10, 16, 16, stroke=BLUE, sa=0.6, sw=1.2),
                rect(cx - 6, cy - 4, 16, 16, stroke=AMBER, sw=1.3)]
    if i == 5:   # archive grid
        out = []
        for r in range(3):
            for c in range(3):
                out.append(circ(cx - 9 + c * 9, cy - 9 + r * 9, 2.2,
                                fill=AMBER if (r, c) == (1, 2) else BLUE, fa=1 if (r, c) == (1, 2) else 0.25 + 0.2 * c))
        return out
    return [f'<ellipse cx="{cx}" cy="{cy}" rx="13" ry="6" fill="none" stroke="{hx(CYAN)}" stroke-width="1.3"/>',
            circ(cx + 13, cy, 2.6, fill=AMBER), circ(cx, cy, 2, fill=BLUE)]


def build_rooms():
    for i in range(1, 7):
        w, h = 320, 40
        s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
             f'aria-label="Room {ROMAN[i - 1]}"><title>Room {ROMAN[i - 1]}</title>',
             '<g stroke-linecap="round" stroke-linejoin="round">'] + _glyph(i) + ["</g>",
             f'<text x="46" y="24.5" font-family="{SANS}" font-size="12" letter-spacing="3.5" '
             f'fill="{hx(GREY)}">ROOM {ROMAN[i - 1]}</text>',
             line(150, 20, 316, 20, GREY, 0.35, 1), "</svg>"]
        write(f"rooms/room-{i}.svg", "\n".join(s) + "\n")


def build_buttons():
    specs = [("mail", "MAIL", "Write to Lakshya", "envelope"),
             ("linkedin", "LINKEDIN", "Lakshya on LinkedIn", "in"),
             ("repositories", "ALL REPOSITORIES", "All repositories", "grid")]
    for slug, label, title, icon in specs:
        w, h = 240, 52
        g = []
        ix, iy = 26, 26
        if icon == "envelope":
            g += [rect(ix - 9, iy - 6.5, 18, 13, stroke=AMBER, sw=1.3, rx=1.5),
                  poly([(ix - 8.5, iy - 5.5), (ix, iy + 1), (ix + 8.5, iy - 5.5)], AMBER, 1, 1.3)]
        elif icon == "in":
            g += [rect(ix - 8.5, iy - 8.5, 17, 17, stroke=CYAN, sw=1.3, rx=3),
                  line(ix - 4, iy - 1, ix - 4, iy + 4.5, CYAN, 1, 1.6),
                  circ(ix - 4, iy - 4.4, 1, fill=CYAN),
                  f'<path d="M{ix},{iy + 4.5} v-5.5 M{ix},{iy + 1} a3,3 0 0 1 5,-1.5 v5" fill="none" '
                  f'stroke="{hx(CYAN)}" stroke-width="1.6"/>']
        else:
            for r in range(2):
                for c in range(2):
                    g.append(rect(ix - 8 + c * 9, iy - 8 + r * 9, 7, 7, stroke=BLUE, sw=1.3, rx=1))
        s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
             f'aria-label="{title}"><title>{title}</title>',
             rect(0.5, 0.5, w - 1, h - 1, fill=BG, stroke=GREY, sa=0.35, rx=4),
             line(46, 16, 46, 36, GREY, 0.25, 1),
             '<g stroke-linecap="round" stroke-linejoin="round">'] + g + ["</g>",
             f'<text x="60" y="30.5" font-family="{SANS}" font-size="12" letter-spacing="3" '
             f'fill="{hx(IVORY)}">{label}</text>', "</svg>"]
        write(f"connect/{slug}.svg", "\n".join(s) + "\n")


def build_exit():
    w, h = 220, 80
    cx, cy = 110, 40
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
         f'aria-label="Closing mark"><title>Closing mark</title>',
         '<g fill="none" stroke-linecap="round" stroke-linejoin="round">',
         line(10, cy, 62, cy, GREY, 0.4, 1), line(158, cy, 210, cy, GREY, 0.4, 1),
         circ(cx, cy, 18, stroke=CYAN, sa=0.8, sw=1.2),
         f'<ellipse cx="{cx}" cy="{cy}" rx="34" ry="9" stroke="{hx(BLUE)}" stroke-width="1.2" '
         f'transform="rotate(-12 {cx} {cy})"/>',
         rect(cx - 6, cy - 6, 12, 12, stroke=AMBER, sw=1.3, extra=f' transform="rotate(20 {cx} {cy})"'),
         circ(cx + 33, cy - 7, 2.8, fill=AMBER), "</g>", "</svg>"]
    write("decorative/exit.svg", "\n".join(s) + "\n")


if __name__ == "__main__":
    print("building assets/")
    build_rooms()
    build_buttons()
    build_exit()
    exhibit_jigen()
    exhibit_bolpe()
    exhibit_tracemark()
    build_hero()
