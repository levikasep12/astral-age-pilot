#!/usr/bin/env python3
"""Astral Age — pilot clip generator.

Builds a 48-second vertical MP4 (720x1280) for an 80s New Age space-magic
fantasy series, entirely from code: original hooded traveller "Senn" and a
floating crystal companion "Pip", procedural nebula skies, chrome geometry,
glowing sigils and a synth-pad score. No borrowed art, music or characters.

Pipeline: numpy/PIL paint every frame, ffmpeg encodes H.264 + AAC.
Output: video.mp4 next to this script. Deterministic (fixed seed).
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 720, 1280
FPS = 24
DUR = 48.0
NFRAMES = int(FPS * DUR)
SEED = 20261207

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"


def rng(seed):
    return np.random.default_rng(seed)


# ---------- procedural sky ----------

def value_noise(w, h, cells_x, cells_y, r):
    """Smooth value noise in [0,1] via bicubic-upscaled random grid."""
    grid = (r.random((cells_y + 1, cells_x + 1)) * 255).astype(np.uint8)
    img = Image.fromarray(grid, "L").resize((w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def fbm(w, h, r, octaves=5):
    out = np.zeros((h, w), dtype=np.float32)
    amp, tot = 1.0, 0.0
    cx, cy = 3, 5
    for _ in range(octaves):
        out += amp * value_noise(w, h, cx, cy, r)
        tot += amp
        amp *= 0.55
        cx *= 2
        cy *= 2
    return out / tot


def nebula(w, h, seed, palette, density=1.0, bright=1.0):
    """Airbrushed nebula: tinted fbm clouds over a deep-space gradient."""
    r = rng(seed)
    cloud = fbm(w, h, r)
    cloud2 = fbm(w, h, r)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    base = np.zeros((h, w, 3), dtype=np.float32)
    top = np.array([10, 8, 38], dtype=np.float32)
    mid = np.array([26, 14, 64], dtype=np.float32)
    low = np.array([12, 20, 52], dtype=np.float32)
    for c in range(3):
        base[:, :, c] = np.where(yy < 0.55,
                                 top[c] + (mid[c] - top[c]) * (yy / 0.55),
                                 mid[c] + (low[c] - mid[c]) * ((yy - 0.55) / 0.45))
    img = base.copy()
    for (col, thresh, gain) in palette:
        m = np.clip((cloud - thresh) * gain * density, 0, 1) ** 1.6
        m *= 0.55 + 0.45 * cloud2
        col = np.array(col, dtype=np.float32)
        img += m[:, :, None] * col[None, None, :] * bright
    # bright cores where both clouds peak
    core = np.clip((cloud * cloud2 - 0.34) * 3.2, 0, 1) ** 2
    img += core[:, :, None] * np.array([70, 60, 90], dtype=np.float32)[None, None, :] * bright
    return np.clip(img, 0, 255).astype(np.uint8)


def starfield(w, h, seed, n=520):
    r = rng(seed)
    stars = []
    for _ in range(n):
        x = float(r.random() * w)
        y = float(r.random() ** 1.15 * h)
        rad = float(r.choice([0.7, 1.0, 1.4, 2.0], p=[0.55, 0.28, 0.12, 0.05]))
        tint = r.choice([(255, 255, 255), (190, 220, 255), (255, 230, 190), (200, 255, 240)])
        phase = float(r.random() * math.tau)
        stars.append((x, y, rad, tuple(int(v) for v in tint), phase))
    return stars


def draw_stars(draw, stars, t, ox=0.0, oy=0.0, alpha=1.0):
    for (x, y, rad, tint, phase) in stars:
        tw = 0.62 + 0.38 * math.sin(t * 1.7 + phase)
        a = int(255 * alpha * tw)
        col = tint + (a,)
        draw.ellipse([x + ox - rad, y + oy - rad, x + ox + rad, y + oy + rad], fill=col)
        if rad >= 1.9:  # sparkle cross on the brightest
            L = rad * 4.2
            draw.line([x + ox - L, y + oy, x + ox + L, y + oy], fill=tint + (a // 2,), width=1)
            draw.line([x + ox, y + oy - L, x + ox, y + oy + L], fill=tint + (a // 2,), width=1)


# ---------- chrome / geometry ----------

def chrome_gradient(size, vertical=True):
    """Metallic silver ramp with a hard horizon reflection line."""
    stops = [(0.0, (232, 240, 250)), (0.32, (150, 168, 196)), (0.5, (240, 248, 255)),
             (0.56, (96, 112, 150)), (0.8, (170, 188, 216)), (1.0, (70, 84, 120))]
    ramp = np.zeros((size, 3), dtype=np.float32)
    xs = np.linspace(0, 1, size)
    for c in range(3):
        ramp[:, c] = np.interp(xs, [s[0] for s in stops], [s[1][c] for s in stops])
    return ramp


def chrome_fill(draw, poly, ramp, tint=(1.0, 1.0, 1.0)):
    """Fill a polygon with a vertical chrome ramp via a masked strip image."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x0, x1 = int(min(xs)), int(max(xs)) + 1
    y0, y1 = int(min(ys)), int(max(ys)) + 1
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    strip = np.zeros((h, w, 3), dtype=np.uint8)
    idx = (np.linspace(0, len(ramp) - 1, h)).astype(int)
    strip[:, :, :] = (ramp[idx][:, None, :] * np.array(tint)[None, None, :]).astype(np.uint8)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in poly], fill=255)
    draw._image.paste(Image.fromarray(strip), (x0, y0), mask)


_GLOW_SPRITE = None


def _glow_sprite():
    global _GLOW_SPRITE
    if _GLOW_SPRITE is None:
        s = 256
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        dist = np.sqrt(((xx - s / 2) / (s / 2)) ** 2 + ((yy - s / 2) / (s / 2)) ** 2)
        alpha = np.clip(1.0 - dist, 0, 1) ** 2.2
        _GLOW_SPRITE = alpha
    return _GLOW_SPRITE


def glow_dot(layer, x, y, rad, color, strength=1.0):
    """Soft radial-gradient glow sprite (no hard disc edges)."""
    size = max(8, int(rad * 2))
    alpha = _glow_sprite()
    spr = np.zeros((size, size, 4), dtype=np.uint8)
    small = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR),
                       dtype=np.float32) / 255.0
    spr[:, :, 0], spr[:, :, 1], spr[:, :, 2] = color[0], color[1], color[2]
    spr[:, :, 3] = (small * 200 * strength).astype(np.uint8)
    layer.alpha_composite(Image.fromarray(spr, "RGBA"), (int(x - rad), int(y - rad)))
    d = ImageDraw.Draw(layer)
    core = rad * 0.16
    d.ellipse([x - core, y - core, x + core, y + core], fill=(255, 255, 255, int(220 * strength)))


def sigil(draw, cx, cy, rad, t, color=(120, 240, 255), alpha=220, runes=12, spin=0.25):
    """Glowing rune circle: double ring, tick runes, inner triangle star."""
    a = t * spin
    for rr, wdt in [(rad, 3), (rad * 0.86, 2), (rad * 0.62, 2)]:
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=color + (alpha,), width=wdt)
    for i in range(runes):
        ang = a + i * math.tau / runes
        x1 = cx + math.cos(ang) * rad * 0.86
        y1 = cy + math.sin(ang) * rad * 0.86
        x2 = cx + math.cos(ang) * rad * 0.99
        y2 = cy + math.sin(ang) * rad * 0.99
        draw.line([x1, y1, x2, y2], fill=color + (alpha,), width=3)
        # small rune tick perpendicular
        tx, ty = -math.sin(ang), math.cos(ang)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        s = rad * 0.045
        draw.line([mx - tx * s, my - ty * s, mx + tx * s, my + ty * s], fill=color + (alpha,), width=2)
    for k in range(2):  # two rotated triangles
        pts = []
        for i in range(3):
            ang = -a * 0.6 + k * math.pi / 3 + i * math.tau / 3 - math.pi / 2
            pts.append((cx + math.cos(ang) * rad * 0.62, cy + math.sin(ang) * rad * 0.62))
        draw.polygon(pts, outline=color + (alpha,), width=2)
    draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=color + (alpha,))


# ---------- characters ----------

def draw_senn(img, cx, ground_y, height, t, pose="stand", facing=1, staff_raise=0.0,
              cloak_sway=0.0, rim=(140, 230, 255)):
    """Senn, the hooded traveller: teal cloak, gold hem runes, crescent hood
    ornament, shadowed face with soft glowing eyes, chrome staff with an
    orbiting ring and orb. Drawn on a transparent overlay, then composited."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    h = height
    bob = math.sin(t * 2.2) * h * 0.006 if pose == "walk" else math.sin(t * 1.1) * h * 0.004
    top = ground_y - h + bob
    head_r = h * 0.085
    head_cy = top + head_r * 1.15
    sway = cloak_sway + math.sin(t * 1.6) * h * 0.008
    hem_y = ground_y
    shoulder_y = top + h * 0.20
    # cloak body: bell silhouette with a wavy hem
    pts = []
    pts.append((cx - h * 0.055, shoulder_y))
    pts.append((cx - h * 0.13, top + h * 0.52))
    hem_pts = []
    for i in range(9):
        fx = -0.20 + i * 0.05
        hem_pts.append((cx + fx * h + sway * (1 - abs(fx) * 2), hem_y - abs(math.sin(i * 1.3 + t * 2.0)) * h * 0.012))
    pts += hem_pts
    pts.append((cx + h * 0.13, top + h * 0.52))
    pts.append((cx + h * 0.055, shoulder_y))
    cloak = (16, 74, 84, 255)
    cloak_dark = (8, 40, 52, 255)
    d.polygon(pts, fill=cloak)
    # inner shading wedge
    inner = [(cx - h * 0.02, shoulder_y + h * 0.02), (cx - h * 0.09, top + h * 0.55),
             (cx - h * 0.10 + sway * 0.5, hem_y - h * 0.01), (cx + h * 0.02, hem_y - h * 0.01),
             (cx + h * 0.03, top + h * 0.55)]
    d.polygon(inner, fill=cloak_dark)
    # gold hem band + runes
    d.line([(cx - h * 0.185 + sway * 0.6, hem_y - h * 0.055), (cx + h * 0.185 + sway * 0.6, hem_y - h * 0.055)],
           fill=(255, 196, 84, 255), width=max(2, int(h * 0.008)))
    for i in range(7):
        rx = cx - h * 0.15 + i * h * 0.05 + sway * 0.6
        ry = hem_y - h * 0.035
        s = h * 0.011
        d.line([rx - s, ry + s, rx, ry - s, rx + s, ry + s], fill=(255, 214, 110, 255), width=2)
    # chest sigil medallion
    med_y = top + h * 0.30
    d.ellipse([cx - h * 0.028, med_y - h * 0.028, cx + h * 0.028, med_y + h * 0.028],
              outline=(255, 205, 92, 255), width=max(2, int(h * 0.007)))
    d.ellipse([cx - h * 0.010, med_y - h * 0.010, cx + h * 0.010, med_y + h * 0.010],
              fill=(150, 240, 255, 255))
    # hood: outer shell + shadowed face + glowing eyes
    d.ellipse([cx - head_r * 1.25, head_cy - head_r * 1.35, cx + head_r * 1.25, head_cy + head_r * 1.25],
              fill=(20, 92, 104, 255))
    d.pieslice([cx - head_r * 1.25, head_cy - head_r * 1.35, cx + head_r * 1.25, head_cy + head_r * 1.25],
               start=180, end=360, fill=(26, 116, 130, 255))
    face = [cx - head_r * 0.72, head_cy - head_r * 0.55, cx + head_r * 0.72, head_cy + head_r * 0.95]
    d.ellipse(face, fill=(6, 12, 26, 255))
    eye_y = head_cy + head_r * 0.12
    for sgn in (-1, 1):
        ex = cx + sgn * head_r * 0.30 * facing if facing >= 0 else cx + sgn * head_r * 0.30
        d.ellipse([ex - head_r * 0.14, eye_y - head_r * 0.10, ex + head_r * 0.14, eye_y + head_r * 0.10],
                  fill=(170, 245, 255, 255))
    # crescent ornament on the hood brow
    cr = head_r * 0.34
    ccx, ccy = cx, head_cy - head_r * 0.78
    d.ellipse([ccx - cr, ccy - cr, ccx + cr, ccy + cr], fill=(255, 208, 96, 255))
    d.ellipse([ccx - cr * 0.55, ccy - cr * 1.05, ccx + cr * 1.25, ccy + cr * 0.75], fill=(26, 116, 130, 255))
    # staff in the right hand (viewer right when facing=1)
    hand_x = cx + facing * h * 0.16
    hand_y = top + h * (0.42 - 0.20 * staff_raise)
    staff_top_y = hand_y - h * (0.34 + 0.10 * staff_raise)
    staff_bot_y = ground_y - h * 0.02
    d.line([hand_x, staff_bot_y, hand_x, staff_top_y], fill=(196, 210, 230, 255), width=max(3, int(h * 0.012)))
    d.line([hand_x, staff_bot_y, hand_x, staff_top_y], fill=(240, 248, 255, 255), width=max(1, int(h * 0.004)))
    # arm sleeve to the staff
    d.polygon([(cx + facing * h * 0.05, shoulder_y + h * 0.03), (hand_x, hand_y - h * 0.02),
               (hand_x + facing * h * 0.015, hand_y + h * 0.045), (cx + facing * h * 0.06, shoulder_y + h * 0.10)],
              fill=(12, 58, 70, 255))
    orb_y = staff_top_y - h * 0.035
    # orbiting ring around the orb
    ring_r = h * 0.055
    tilt = math.sin(t * 1.3) * 0.35
    ring_pts = []
    for i in range(25):
        ang = i * math.tau / 24
        rx = math.cos(ang) * ring_r
        ry = math.sin(ang) * ring_r * (0.34 + 0.18 * math.sin(tilt))
        ring_pts.append((hand_x + rx, orb_y + ry))
    d.line(ring_pts, fill=(255, 205, 92, 230), width=max(2, int(h * 0.006)))
    # rim light on cloak edge
    d.line([(cx + h * 0.13, top + h * 0.52), (cx + h * 0.055, shoulder_y)], fill=rim + (200,), width=max(2, int(h * 0.006)))
    d.arc([cx - head_r * 1.25, head_cy - head_r * 1.35, cx + head_r * 1.25, head_cy + head_r * 1.25],
          start=300, end=60, fill=rim + (220,), width=max(2, int(h * 0.007)))
    img.alpha_composite(ov)
    # orb glow goes on the glow layer coordinates: return orb position
    return (hand_x, orb_y, h * 0.05)


def draw_pip(img, x, y, size, t):
    """Pip: a small floating crystal companion with a warm core."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bob = math.sin(t * 2.6) * size * 0.10
    y += bob
    s = size
    pts = [(x, y - s), (x + s * 0.62, y - s * 0.18), (x + s * 0.34, y + s * 0.78),
           (x - s * 0.34, y + s * 0.78), (x - s * 0.62, y - s * 0.18)]
    d.polygon(pts, fill=(120, 220, 255, 235))
    d.polygon([(x, y - s), (x + s * 0.62, y - s * 0.18), (x, y + s * 0.05)], fill=(200, 245, 255, 235))
    d.polygon([(x, y - s), (x - s * 0.62, y - s * 0.18), (x, y + s * 0.05)], fill=(90, 190, 245, 235))
    d.ellipse([x - s * 0.16, y - s * 0.28, x + s * 0.16, y + s * 0.04], fill=(255, 230, 160, 255))
    img.alpha_composite(ov)
    return (x, y, s * 0.9)


# ---------- celestial props ----------

def draw_planet(img, cx, cy, rad, seed, hue="violet", ring=True, phase=0.35):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    r = rng(seed)
    bands = {"violet": [(120, 80, 200), (170, 110, 230), (90, 60, 170), (200, 150, 240)],
             "teal": [(40, 160, 180), (80, 200, 210), (30, 120, 150), (140, 230, 225)],
             "rose": [(210, 110, 150), (240, 160, 170), (170, 80, 130), (255, 200, 200)]}[hue]
    # sphere with horizontal bands + terminator shading, built in numpy
    size = int(rad * 2)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx - rad) / rad
    ny = (yy - rad) / rad
    inside = nx * nx + ny * ny <= 1.0
    band = (np.sin(ny * 6.5 + np.sin(nx * 2.0) * 0.4) * 0.5 + 0.5)
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    cols = np.array(bands, dtype=np.float32)
    idx = (band * (len(bands) - 1)).astype(int)
    frac = band * (len(bands) - 1) - idx
    base = cols[idx] * (1 - frac[:, :, None]) + cols[np.minimum(idx + 1, len(bands) - 1)] * frac[:, :, None]
    light = np.clip(0.35 + 0.75 * (nx * math.cos(phase * math.pi) + ny * -0.25 + 0.55), 0.12, 1.15)
    arr[:, :, :3] = np.clip(base * light[:, :, None], 0, 255).astype(np.uint8)
    arr[:, :, 3] = np.where(inside, 255, 0).astype(np.uint8)
    sphere = Image.fromarray(arr, "RGBA")
    ring_specs = [(rad * 1.55, 7, 150), (rad * 1.75, 4, 110), (rad * 1.38, 3, 90)]
    if ring:  # back half of the rings, behind the sphere
        for rr, wd, al in ring_specs:
            d.arc([cx - rr, cy - rr * 0.30, cx + rr, cy + rr * 0.30],
                  start=180, end=360, fill=(220, 225, 255, al), width=wd)
    ov.alpha_composite(sphere, (int(cx - rad), int(cy - rad)))
    if ring:  # front half, crossing the lower face
        for rr, wd, al in ring_specs:
            d.arc([cx - rr, cy - rr * 0.30, cx + rr, cy + rr * 0.30],
                  start=0, end=180, fill=(235, 240, 255, min(255, al + 40)), width=wd)
    img.alpha_composite(ov)


def draw_serpent(img, t, base_y, amp=70, color=(140, 240, 255), head_x=None):
    """A glowing astral serpent: segmented body, fins, horned head.
    head_x places the head; the body trails to the left of it."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    if head_x is None:
        head_x = W * 0.8
    span = W * 1.05
    pts = []
    for i in range(41):
        fx = i / 40  # 0 = tail, 1 = head
        x = head_x - span + fx * span
        y = base_y + math.sin(fx * 5.2 - t * 1.4) * amp * (0.35 + 0.65 * fx) - fx * 50
        pts.append((x, y))
    # body segments, tail thin to head thick, with a bright belly line
    for i, (x, y) in enumerate(pts):
        fx = i / 40
        rad = 3 + fx * 13
        shade = int(150 + fx * 80)
        d.ellipse([x - rad, y - rad * 0.72, x + rad, y + rad * 0.72], fill=color + (shade,))
        d.ellipse([x - rad * 0.55, y - rad * 0.4, x + rad * 0.55, y + rad * 0.2], fill=(225, 250, 255, shade))
        if i % 5 == 2 and 0.15 < fx < 0.95:  # dorsal fins
            d.polygon([(x - rad * 0.5, y - rad * 0.6), (x, y - rad * 2.1), (x + rad * 0.6, y - rad * 0.6)],
                      fill=(255, 210, 110, 210))
    hx, hy = pts[-1]
    d.ellipse([hx - 18, hy - 12, hx + 24, hy + 12], fill=color + (245,))
    d.ellipse([hx + 6, hy - 6, hx + 13, hy + 1], fill=(10, 20, 40, 255))
    d.ellipse([hx + 8, hy - 4, hx + 11, hy - 1], fill=(255, 255, 255, 255))
    for k in range(3):  # horns
        d.polygon([(hx - 10 + k * 7, hy - 11), (hx - 17 + k * 7, hy - 30 - k * 4), (hx - 3 + k * 7, hy - 13)],
                  fill=(255, 210, 110, 235))
    # whisker ribbons
    for sgn in (-1, 1):
        wpts = [(hx + 18 + j * 9, hy + sgn * (4 + j * 3) + math.sin(t * 3 + j) * 3) for j in range(5)]
        d.line(wpts, fill=(255, 230, 170, 200), width=2)
    img.alpha_composite(ov)


# ---------- shots ----------

PALETTES = {
    "violet": [((150, 60, 200), 0.42, 2.4), ((60, 120, 230), 0.48, 2.0), ((240, 90, 190), 0.58, 1.8)],
    "teal": [((30, 170, 190), 0.42, 2.4), ((70, 90, 220), 0.48, 2.0), ((150, 240, 210), 0.60, 1.6)],
    "rose": [((230, 90, 150), 0.42, 2.4), ((150, 70, 210), 0.48, 2.0), ((255, 170, 120), 0.60, 1.6)],
    "dawn": [((255, 150, 80), 0.40, 2.2), ((200, 90, 170), 0.48, 2.0), ((255, 215, 140), 0.58, 1.8)],
}

BG = {}
STARS = {}
RAMP = chrome_gradient(256)


def bg_for(name, seed, palette, density=1.0, bright=1.0):
    if name not in BG:
        arr = nebula(W, H, seed, PALETTES[palette], density=density, bright=bright)
        BG[name] = Image.fromarray(arr).convert("RGBA")
        STARS[name] = starfield(W, H, seed + 7)
    return BG[name], STARS[name]


def finish(frame, glows, t, vignette=True):
    """Bloom the glow points, add grain + vignette, return RGB."""
    if glows:
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        for (x, y, rad, color, strength) in glows:
            glow_dot(layer, x, y, rad, color, strength)
        blurred = layer.filter(ImageFilter.GaussianBlur(14))
        frame.alpha_composite(blurred)
        frame.alpha_composite(layer)
    arr = np.asarray(frame.convert("RGB")).astype(np.float32)
    r = rng(SEED + int(t * FPS))
    grain = (r.random((H, W, 1)).astype(np.float32) - 0.5) * 7.0
    arr += grain
    if vignette:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dist = np.sqrt(((xx - W / 2) / (W * 0.72)) ** 2 + ((yy - H / 2) / (H * 0.72)) ** 2)
        arr *= np.clip(1.12 - 0.34 * dist ** 2, 0.55, 1.0)[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def shot1(tl, t):
    """Opening: chrome pyramid ridge, ringed planet, Senn's staff flares."""
    bg, stars = bg_for("s1", SEED + 1, "violet")
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t)
    draw_planet(f, W * 0.30, H * 0.24, 150, SEED + 11, "violet", ring=True)
    d = ImageDraw.Draw(f, "RGBA")
    # horizon ground band so nothing floats over bare sky
    d.rectangle([0, H * 0.80, W, H], fill=(12, 16, 44, 255))
    # distant pyramid silhouettes
    for (px, pw, ph, tint) in [(60, 300, 210, (0.55, 0.6, 0.8)), (430, 340, 260, (0.6, 0.65, 0.85))]:
        chrome_fill(d, [(px, H * 0.86), (px + pw / 2, H * 0.86 - ph), (px + pw, H * 0.86)], RAMP, tint)
    # main chrome pyramid, right foreground
    chrome_fill(d, [(W * 0.34, H * 0.86), (W * 0.66, H * 0.52), (W * 1.02, H * 0.86)], RAMP)
    d.line([(W * 0.66, H * 0.52), (W * 0.66, H * 0.86)], fill=(255, 255, 255, 160), width=2)
    d.line([(W * 0.34, H * 0.86), (W * 0.66, H * 0.52)], fill=(140, 240, 255, 200), width=3)
    # reflective plain
    d.rectangle([0, H * 0.86, W, H], fill=(10, 14, 38, 255))
    for i in range(26):
        y = H * 0.865 + i * 6.5
        d.line([(0, y), (W, y)], fill=(120, 200, 255, max(8, 60 - i * 2)), width=1)
    # Senn on the plain, big in frame
    orb = draw_senn(f, W * 0.42, H * 0.985, H * 0.46, t, pose="stand", facing=1)
    pip = draw_pip(f, W * 0.66, H * 0.60, 26, t)
    flare = 0.75 + 0.25 * math.sin(t * 2.4)
    glows = [(orb[0], orb[1], 90, (150, 235, 255), flare), (pip[0], pip[1], 46, (255, 220, 150), 0.8),
             (W * 0.66, H * 0.52, 40, (170, 240, 255), 0.7)]
    return finish(f, glows, t)


def shot2(tl, t):
    """The chrome gate: monoliths and a portal ring, Senn walks toward it."""
    bg, stars = bg_for("s2", SEED + 2, "teal")
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t)
    draw_planet(f, W * 0.82, H * 0.16, 74, SEED + 12, "teal", ring=False)
    d = ImageDraw.Draw(f, "RGBA")
    # portal ring, center distance: soft radial heart, not a flat disc
    pcx, pcy, prad = W * 0.5, H * 0.44, 150
    heart = Image.new("RGBA", f.size, (0, 0, 0, 0))
    glow_dot(heart, pcx, pcy, prad * 0.78, (120, 225, 255), 0.95)
    glow_dot(heart, pcx, pcy, prad * 0.34, (235, 252, 255), 0.9)
    f.alpha_composite(heart)
    d = ImageDraw.Draw(f, "RGBA")
    sigil(d, pcx, pcy, prad, t, color=(140, 240, 255), alpha=230, runes=16, spin=0.35)
    # monoliths flanking
    for (mx, mw, mh, tint) in [(18, 86, 520, (0.8, 0.85, 1.0)), (W - 104, 86, 560, (0.8, 0.85, 1.0)),
                               (150, 54, 340, (0.6, 0.7, 0.95)), (W - 204, 54, 320, (0.6, 0.7, 0.95))]:
        chrome_fill(d, [(mx, H * 0.82), (mx + mw * 0.5, H * 0.82 - mh), (mx + mw, H * 0.82)], RAMP, tint)
        d.line([(mx + mw * 0.5, H * 0.82 - mh), (mx + mw * 0.5, H * 0.82)], fill=(150, 240, 255, 170), width=2)
    # ground first, then the lit causeway on top of it
    d.rectangle([0, H * 0.82, W, H], fill=(8, 12, 34, 255))
    d.polygon([(W * 0.30, H), (W * 0.44, H * 0.82), (W * 0.56, H * 0.82), (W * 0.70, H)], fill=(20, 28, 64, 255))
    for i in range(7):
        y = H * 0.84 + i * H * 0.024
        wdt = 30 + i * 16
        d.line([(W * 0.5 - wdt, y), (W * 0.5 + wdt, y)], fill=(150, 240, 255, 150), width=2)
    d.line([(W * 0.30, H), (W * 0.44, H * 0.82)], fill=(150, 240, 255, 120), width=2)
    d.line([(W * 0.70, H), (W * 0.56, H * 0.82)], fill=(150, 240, 255, 120), width=2)
    orb = draw_senn(f, W * 0.5, H * 0.99, H * 0.40, t, pose="walk", facing=1)
    pip = draw_pip(f, W * 0.64, H * 0.70, 22, t)
    glows = [(pcx, pcy, 170, (140, 240, 255), 0.45), (orb[0], orb[1], 70, (150, 235, 255), 0.8),
             (pip[0], pip[1], 40, (255, 220, 150), 0.8)]
    return finish(f, glows, t)


def shot3(tl, t):
    """Crystal garden: Senn wakes a giant crystal."""
    bg, stars = bg_for("s3", SEED + 3, "rose")
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t)
    d = ImageDraw.Draw(f, "RGBA")
    r = rng(SEED + 31)
    # floating crystals, back to front
    crystals = []
    for i in range(16):
        x = float(r.random() * W)
        y = float(0.12 + r.random() * 0.55) * H
        s = float(14 + r.random() * 46)
        crystals.append((x, y, s))
    crystals.sort(key=lambda c: c[2])
    for (x, y, s) in crystals:
        bob = math.sin(t * 0.9 + x * 0.02) * 8
        pts = [(x, y + bob - s), (x + s * 0.55, y + bob - s * 0.1), (x + s * 0.3, y + bob + s * 0.8),
               (x - s * 0.3, y + bob + s * 0.8), (x - s * 0.55, y + bob - s * 0.1)]
        d.polygon(pts, fill=(150, 200, 255, 150))
        d.polygon([(x, y + bob - s), (x + s * 0.55, y + bob - s * 0.1), (x, y + bob)], fill=(225, 245, 255, 170))
    # ground shards
    d.rectangle([0, H * 0.86, W, H], fill=(14, 10, 40, 255))
    for i in range(9):
        x = 20 + i * 82 + (i % 3) * 12
        s = 30 + (i * 37) % 50
        d.polygon([(x, H * 0.90), (x + s * 0.4, H * 0.90 - s), (x + s * 0.8, H * 0.90)], fill=(90, 140, 220, 200))
    # the giant crystal, right of Senn
    gx, gy, gs = W * 0.72, H * 0.62, 150
    pulse = 0.7 + 0.3 * math.sin(t * 2.0)
    d.polygon([(gx, gy - gs), (gx + gs * 0.55, gy - gs * 0.1), (gx + gs * 0.3, gy + gs * 0.85),
               (gx - gs * 0.3, gy + gs * 0.85), (gx - gs * 0.55, gy - gs * 0.1)], fill=(170, 225, 255, 235))
    d.polygon([(gx, gy - gs), (gx + gs * 0.55, gy - gs * 0.1), (gx, gy)], fill=(240, 252, 255, 240))
    d.polygon([(gx, gy - gs), (gx - gs * 0.55, gy - gs * 0.1), (gx, gy)], fill=(120, 200, 250, 235))
    orb = draw_senn(f, W * 0.34, H * 0.99, H * 0.44, t, pose="stand", facing=1, staff_raise=0.55)
    pip = draw_pip(f, W * 0.55, H * 0.52, 24, t)
    # light motes rising from the crystal
    d2 = ImageDraw.Draw(f, "RGBA")
    for i in range(22):
        mx = gx + math.sin(t * 1.3 + i * 2.4) * 70
        my = gy - ((t * 26 + i * 47) % 300)
        d2.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=(200, 245, 255, 200))
    glows = [(gx, gy, 150, (170, 230, 255), pulse), (orb[0], orb[1], 76, (150, 235, 255), 0.85),
             (pip[0], pip[1], 42, (255, 220, 150), 0.8)]
    return finish(f, glows, t)


def shot4(tl, t):
    """Sigil sky: Senn casts beneath a vast rotating rune circle."""
    bg, stars = bg_for("s4", SEED + 4, "violet", bright=1.15)
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t)
    # vast sigil overhead
    sigil(d, W * 0.5, H * 0.30, 265, t, color=(255, 205, 92), alpha=235, runes=18, spin=0.30)
    sigil(d, W * 0.5, H * 0.30, 180, t, color=(140, 240, 255), alpha=200, runes=12, spin=-0.45)
    # light column down to the staff: soft gradient shaft, no hard edges
    col_x = W * 0.5 + H * 0.44 * 0.16
    shaft = np.zeros((H, W, 4), dtype=np.uint8)
    xs = np.arange(W, dtype=np.float32)
    horiz = np.clip(1.0 - np.abs(xs - col_x) / 85.0, 0, 1) ** 1.8
    ys = np.arange(H, dtype=np.float32)
    vert = np.clip((ys - H * 0.24) / (H * 0.12), 0, 1) * np.clip((H * 0.90 - ys) / (H * 0.10), 0, 1)
    shaft[:, :, 0], shaft[:, :, 1], shaft[:, :, 2] = 170, 240, 255
    shaft[:, :, 3] = (horiz[None, :] * vert[:, None] * 120).astype(np.uint8)
    f.alpha_composite(Image.fromarray(shaft, "RGBA").filter(ImageFilter.GaussianBlur(6)))
    d = ImageDraw.Draw(f, "RGBA")
    # chrome spires below
    for (px, pw, ph) in [(-40, 260, 300), (W - 220, 280, 340), (W * 0.36, 180, 190)]:
        chrome_fill(d, [(px, H * 0.88), (px + pw / 2, H * 0.88 - ph), (px + pw, H * 0.88)], RAMP, (0.7, 0.75, 0.95))
    d.rectangle([0, H * 0.88, W, H], fill=(10, 12, 36, 255))
    orb = draw_senn(f, W * 0.5, H * 0.99, H * 0.44, t, pose="stand", facing=1, staff_raise=1.0)
    pip = draw_pip(f, W * 0.26, H * 0.62, 24, t)
    glows = [(W * 0.5, H * 0.30, 240, (255, 205, 92), 0.55), (orb[0], orb[1], 110, (170, 245, 255), 1.0),
             (pip[0], pip[1], 42, (255, 220, 150), 0.8)]
    return finish(f, glows, t)


def shot5(tl, t):
    """Crescent skiff: Senn sails the nebula while the astral serpent arcs by."""
    bg, stars = bg_for("s5", SEED + 5, "teal", bright=1.1)
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t)
    draw_planet(f, W * 0.20, H * 0.18, 92, SEED + 15, "rose", ring=True)
    head_x = W * (0.30 + 0.62 * (tl / SHOT_LEN))  # head crosses the frame during the shot
    draw_serpent(f, t, H * 0.40, amp=64, head_x=head_x)
    d = ImageDraw.Draw(f, "RGBA")
    # nebula sea below
    sea = fbm(W, 320, rng(SEED + 51))
    sea_img = np.zeros((320, W, 4), dtype=np.uint8)
    m = np.clip((sea - 0.30) * 2.2, 0, 1)
    sea_img[:, :, 0] = (70 * m + 30).astype(np.uint8)
    sea_img[:, :, 1] = (150 * m + 40).astype(np.uint8)
    sea_img[:, :, 2] = (190 * m + 60).astype(np.uint8)
    sea_img[:, :, 3] = (np.clip(m * 1.4, 0, 1) * 235).astype(np.uint8)
    f.alpha_composite(Image.fromarray(sea_img, "RGBA"), (0, H - 320))
    d = ImageDraw.Draw(f, "RGBA")
    # chrome crescent skiff
    skiff_y = H * 0.80 + math.sin(t * 1.2) * 7
    cres = []
    for i in range(21):
        ang = math.pi * (0.08 + 0.84 * i / 20)
        cres.append((W * 0.5 + math.cos(ang) * 230, skiff_y + math.sin(ang) * 62))
    cres += [(W * 0.5 + math.cos(math.pi * (0.92 - 0.84 * i / 20)) * 196,
              skiff_y - 26 + math.sin(math.pi * (0.92 - 0.84 * i / 20)) * 40) for i in range(21)]
    chrome_fill(d, cres, RAMP)
    d.line([(W * 0.5 - 230, skiff_y + 8), (W * 0.5 - 196, skiff_y - 20)], fill=(150, 240, 255, 200), width=3)
    d.line([(W * 0.5 + 230, skiff_y + 8), (W * 0.5 + 196, skiff_y - 20)], fill=(150, 240, 255, 200), width=3)
    # sail of light
    sail_top = skiff_y - H * 0.30
    d.polygon([(W * 0.44, skiff_y - 6), (W * 0.44, sail_top), (W * 0.62, skiff_y - 30)], fill=(190, 245, 255, 90))
    d.line([(W * 0.44, skiff_y - 6), (W * 0.44, sail_top)], fill=(255, 210, 110, 220), width=3)
    orb = draw_senn(f, W * 0.52, skiff_y + 4, H * 0.30, t, pose="stand", facing=1, cloak_sway=10)
    pip = draw_pip(f, W * 0.70, skiff_y - H * 0.16, 20, t)
    glows = [(orb[0], orb[1], 64, (150, 235, 255), 0.85), (pip[0], pip[1], 38, (255, 220, 150), 0.8),
             (W * 0.62, H * 0.36, 120, (140, 240, 255), 0.4)]
    return finish(f, glows, t)


def shot6(tl, t):
    """Temple of twin moons: Senn ascends chrome steps."""
    bg, stars = bg_for("s6", SEED + 6, "violet")
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t)
    draw_planet(f, W * 0.22, H * 0.15, 64, SEED + 16, "teal", ring=False)
    draw_planet(f, W * 0.80, H * 0.20, 88, SEED + 17, "violet", ring=True)
    d = ImageDraw.Draw(f, "RGBA")
    # temple silhouette: pediment + pillars, chrome
    base_y = H * 0.66
    chrome_fill(d, [(W * 0.16, base_y - 150), (W * 0.5, base_y - 250), (W * 0.84, base_y - 150)], RAMP, (0.85, 0.88, 1.0))
    sigil(d, W * 0.5, base_y - 175, 34, t, color=(255, 205, 92), alpha=230, runes=8, spin=0.4)
    for i in range(5):
        px = W * 0.20 + i * W * 0.135
        chrome_fill(d, [(px, base_y), (px, base_y - 140), (px + 34, base_y - 140), (px + 34, base_y)], RAMP, (0.75, 0.8, 0.98))
    d.rectangle([W * 0.14, base_y - 156, W * 0.86, base_y - 140], fill=(200, 214, 238, 255))
    # banners of light between pillars
    for i in range(4):
        bx = W * 0.245 + i * W * 0.135
        sway = math.sin(t * 1.8 + i) * 5
        d.polygon([(bx, base_y - 138), (bx + 44, base_y - 138), (bx + 44 + sway, base_y - 44),
                   (bx + 22 + sway, base_y - 66), (bx + sway, base_y - 44)], fill=(255, 150, 200, 150))
    # grand steps
    for i in range(6):
        y = base_y + i * 34
        inset = 90 - i * 14
        d.rectangle([inset, y, W - inset, y + 30], fill=(26 + i * 6, 32 + i * 6, 66 + i * 8, 255))
        d.line([(inset, y), (W - inset, y)], fill=(150, 240, 255, 140), width=2)
    d.rectangle([0, H * 0.86, W, H], fill=(10, 12, 36, 255))
    orb = draw_senn(f, W * 0.5, H * 0.90, H * 0.34, t, pose="walk", facing=1)
    pip = draw_pip(f, W * 0.66, H * 0.74, 20, t)
    glows = [(W * 0.5, base_y - 175, 70, (255, 205, 92), 0.8), (orb[0], orb[1], 64, (150, 235, 255), 0.8),
             (pip[0], pip[1], 38, (255, 220, 150), 0.8)]
    return finish(f, glows, t)


def shot7(tl, t):
    """The door of light: Senn steps through, stars streaming past."""
    bg, stars = bg_for("s7", SEED + 7, "rose", bright=1.1)
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t)
    # streaming star streaks toward the viewer
    r = rng(SEED + 71)
    for i in range(46):
        ang = float(r.random() * math.tau)
        dist = ((t * 0.35 + float(r.random())) % 1.0)
        cx, cy = W * 0.5, H * 0.44
        x1 = cx + math.cos(ang) * dist * W * 0.62
        y1 = cy + math.sin(ang) * dist * H * 0.62
        x2 = cx + math.cos(ang) * (dist + 0.06) * W * 0.62
        y2 = cy + math.sin(ang) * (dist + 0.06) * H * 0.62
        d.line([x1, y1, x2, y2], fill=(210, 240, 255, int(60 + 160 * dist)), width=2)
    # door of light: tall chrome arch with a bright interior
    dx0, dx1, dy0, dy1 = W * 0.30, W * 0.70, H * 0.16, H * 0.86
    chrome_fill(d, [(dx0 - 26, dy1), (dx0 - 26, dy0 + 60), (W * 0.5, dy0 - 40), (dx1 + 26, dy0 + 60), (dx1 + 26, dy1)], RAMP)
    inner = [(dx0, dy1), (dx0, dy0 + 70), (W * 0.5, dy0 - 8), (dx1, dy0 + 70), (dx1, dy1)]
    # inner vista: dawn gradient clipped to the arched doorway + a small sun
    vista = Image.new("RGBA", f.size, (0, 0, 0, 0))
    vd = ImageDraw.Draw(vista)
    for i in range(48):
        yy = (dy0 - 8) + i * (dy1 - dy0 + 8) / 48
        frac = i / 48
        col = (int(120 + 135 * frac), int(200 - 40 * frac), int(255 - 90 * frac), 255)
        vd.rectangle([dx0, yy, dx1, yy + (dy1 - dy0 + 8) / 48 + 1], fill=col)
    mask = Image.new("L", f.size, 0)
    ImageDraw.Draw(mask).polygon(inner, fill=255)
    f.paste(vista, (0, 0), mask)
    d = ImageDraw.Draw(f, "RGBA")
    d.ellipse([W * 0.5 - 34, H * 0.34 - 34, W * 0.5 + 34, H * 0.34 + 34], fill=(255, 240, 200, 255))
    sigil(d, W * 0.5, H * 0.135, 40, t, color=(255, 205, 92), alpha=235, runes=10, spin=0.5)
    d.rectangle([0, H * 0.86, W, H], fill=(12, 10, 34, 255))
    for i in range(18):
        y = H * 0.865 + i * 7
        d.line([(W * 0.30, y), (W * 0.70, y)], fill=(190, 240, 255, max(10, 90 - i * 4)), width=2)
    orb = draw_senn(f, W * 0.5, H * 0.99, H * 0.42, t, pose="walk", facing=1, cloak_sway=14)
    pip = draw_pip(f, W * 0.68, H * 0.64, 22, t)
    glows = [(W * 0.5, H * 0.34, 150, (255, 240, 200), 0.65), (orb[0], orb[1], 80, (150, 235, 255), 0.9),
             (pip[0], pip[1], 42, (255, 220, 150), 0.85)]
    return finish(f, glows, t)


def shot8(tl, t):
    """New dawn: Senn on a crystal shore, sigil constellation, series title."""
    bg, stars = bg_for("s8", SEED + 8, "dawn", bright=1.05)
    f = bg.copy()
    d = ImageDraw.Draw(f, "RGBA")
    draw_stars(d, stars, t, alpha=0.55)
    # dawn sun with rays
    sx, sy = W * 0.5, H * 0.40
    for i in range(12):
        ang = i * math.tau / 12 + t * 0.05
        d.line([sx + math.cos(ang) * 120, sy + math.sin(ang) * 120,
                sx + math.cos(ang) * 210, sy + math.sin(ang) * 210], fill=(255, 205, 110, 90), width=5)
    d.ellipse([sx - 105, sy - 105, sx + 105, sy + 105], fill=(255, 224, 150, 255))
    d.ellipse([sx - 105, sy - 105, sx + 105, sy + 105], outline=(255, 190, 90, 255), width=4)
    # sigil constellation above the sun
    sigil(d, W * 0.5, H * 0.155, 86, t, color=(255, 220, 140), alpha=235, runes=12, spin=0.22)
    # crystal shore + reflective water
    d.rectangle([0, H * 0.72, W, H], fill=(24, 26, 64, 255))
    for i in range(30):
        y = H * 0.73 + i * 9
        wdt = 20 + i * 9
        d.line([(W * 0.5 - wdt, y), (W * 0.5 + wdt, y)], fill=(255, 205, 120, max(12, 110 - i * 3)), width=2)
    for (x, s) in [(30, 90), (110, 60), (W - 120, 80), (W - 210, 55), (190, 42), (W - 300, 38)]:
        d.polygon([(x, H * 0.80), (x + s * 0.4, H * 0.80 - s), (x + s * 0.8, H * 0.80)], fill=(120, 190, 240, 220))
        d.polygon([(x + s * 0.4, H * 0.80 - s), (x + s * 0.8, H * 0.80), (x + s * 0.4, H * 0.80)], fill=(190, 230, 255, 220))
    # Senn stands on the shore above the title band, so the title stays clear
    orb = draw_senn(f, W * 0.5, H * 0.845, H * 0.31, t, pose="stand", facing=1, staff_raise=0.35)
    pip = draw_pip(f, W * 0.68, H * 0.60, 22, t)
    # title, fading in over the last seconds, in its own band below the shore
    fade = min(1.0, max(0.0, (tl - 1.2) / 1.6))
    if fade > 0:
        title = Image.new("RGBA", f.size, (0, 0, 0, 0))
        td = ImageDraw.Draw(title)
        f1 = ImageFont.truetype(FONT_SERIF, 62)
        f2 = ImageFont.truetype(FONT_BOLD, 25)
        a = int(255 * fade)
        td.text((W / 2, H * 0.905), "ASTRAL AGE", font=f1, anchor="mm", fill=(255, 238, 200, a),
                stroke_width=2, stroke_fill=(60, 30, 90, a))
        td.text((W / 2, H * 0.905 + 54), "P I L O T", font=f2, anchor="mm", fill=(190, 235, 255, a))
        f.alpha_composite(title)
    glows = [(sx, sy, 260, (255, 205, 110), 0.8), (orb[0], orb[1], 76, (170, 240, 255), 0.85),
             (pip[0], pip[1], 42, (255, 220, 150), 0.85)]
    return finish(f, glows, t)


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]
SHOT_LEN = DUR / len(SHOTS)


def frame_at(t):
    idx = min(len(SHOTS) - 1, int(t // SHOT_LEN))
    tl = t - idx * SHOT_LEN
    img = SHOTS[idx](tl, t)
    # gentle crossfade in the last 0.35s of each shot (never a flash frame)
    if tl > SHOT_LEN - 0.35 and idx < len(SHOTS) - 1:
        nxt = SHOTS[idx + 1](tl - SHOT_LEN, t)
        img = Image.blend(img, nxt, (tl - (SHOT_LEN - 0.35)) / 0.35)
    return img


# ---------- audio: original synth-pad score ----------

def make_audio(path):
    """48s New Age pad: Am - F - C - G swells, bell arpeggio, soft pulse."""
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n) / sr
    out = np.zeros((n, 2), dtype=np.float64)
    # chord roots (Hz): A2 F2 C3 G2, each 12s with slow crossfades
    chords = [(110.0, [220.0, 261.63, 329.63, 440.0]),
              (87.31, [174.61, 220.0, 261.63, 349.23]),
              (130.81, [196.0, 261.63, 329.63, 392.0]),
              (98.0, [196.0, 246.94, 293.66, 392.0])]
    seg = DUR / len(chords)
    for ci, (root, notes) in enumerate(chords):
        start = int(ci * seg * sr)
        end = int(min(DUR, (ci + 1) * seg + 2.0) * sr)
        tt = t[start:end] - ci * seg
        env = np.minimum(1.0, tt / 2.5) * np.minimum(1.0, np.maximum(0.0, (seg + 2.0 - tt) / 2.5))
        pad = np.zeros(end - start)
        for f0 in notes:
            for det in (-0.6, 0.0, 0.6):  # detuned stack, cents-ish offset
                pad += np.sin(2 * np.pi * f0 * (1 + det / 1200.0) * tt) * 0.16
            pad += np.sin(2 * np.pi * f0 * 2 * tt) * 0.03
        pad += np.sin(2 * np.pi * root * tt) * 0.22  # sub root
        # slow breathing LFO
        pad *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.08 * tt)
        out[start:end, 0] += pad * env
        out[start:end, 1] += pad * env
    # bell arpeggio over the pads (pentatonic, sparse)
    scale = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0]
    r = rng(SEED + 99)
    note_t = 1.5
    while note_t < DUR - 2.0:
        f0 = float(scale[int(r.integers(0, len(scale)))])
        start = int(note_t * sr)
        length = int(2.2 * sr)
        tt = np.arange(length) / sr
        bell = (np.sin(2 * np.pi * f0 * tt) + 0.4 * np.sin(2 * np.pi * f0 * 2.76 * tt)) * np.exp(-tt * 2.2) * 0.12
        pan = float(r.random() * 0.6 + 0.2)
        out[start:start + length, 0] += bell * (1 - pan)
        out[start:start + length, 1] += bell * pan
        note_t += float(r.random() * 1.6 + 0.9)
    # gentle fade in/out
    fade = int(1.5 * sr)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    out *= 0.55 / max(1e-6, np.abs(out).max())
    pcm = (out * 32767).astype(np.int16)
    with open(path, "wb") as fh:
        fh.write(pcm.tobytes())


def main():
    out_mp4 = os.path.join(HERE, "video.mp4")
    audio_raw = os.path.join(HERE, "_score.pcm")
    make_audio(audio_raw)
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-f", "s16le", "-ar", "44100", "-ac", "2", "-i", audio_raw,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out_mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(NFRAMES):
        img = frame_at(i / FPS)
        proc.stdin.write(img.tobytes())
        if i % 96 == 0:
            print(f"frame {i}/{NFRAMES}", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    os.remove(audio_raw)
    if rc != 0:
        sys.exit(f"ffmpeg failed rc={rc}")
    print("wrote", out_mp4)


if __name__ == "__main__":
    main()
