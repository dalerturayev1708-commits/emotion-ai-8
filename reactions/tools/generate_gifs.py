"""Generate the original EMOTION BOT reaction GIFs (3 per expression class).

All artwork is drawn procedurally here, so the animations are 100% our own
and free to use. Run from the project root:

    .venv\\Scripts\\python reactions\\tools\\generate_gifs.py

Output: reactions/gifs/<class>/emotionbot_<class>_<n>.gif
You can add more GIFs (your own or properly licensed ones) to those folders;
the dashboard picks up every .gif / .webp file automatically.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W = 240          # output size (px)
S = 3            # supersampling factor for smooth edges
WS = W * S
N = 24           # frames per loop
DUR = 70         # ms per frame
OUT = Path(__file__).resolve().parents[1] / "gifs"

CLASS_COLORS = {
    "angry": "#eb6263", "neutral": "#00a888", "sad": "#338ced", "happy": "#d28e05",
    "sigma": "#e24d8b", "disgust": "#0aac23", "fear": "#9887ef", "surprise": "#e76624",
}
PARTY = [(255, 99, 132), (99, 102, 241), (6, 182, 212), (250, 204, 21), (168, 85, 247), (34, 197, 94), (249, 115, 22)]


# ----------------------------------------------------------------------------- helpers
def rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def sc(*v):
    return [x * S for x in v]


_FONT_CACHE: dict = {}


def font(size: int):
    if size not in _FONT_CACHE:
        for name in ("arialbd.ttf", "seguibl.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
            try:
                _FONT_CACHE[size] = ImageFont.truetype(name, size * S)
                break
            except OSError:
                continue
        else:
            _FONT_CACHE[size] = ImageFont.load_default(size * S)
    return _FONT_CACHE[size]


_BG: dict = {}


def background(color) -> Image.Image:
    key = color
    if key not in _BG:
        y, x = np.mgrid[0:WS, 0:WS].astype(np.float32)
        d = np.sqrt((x - WS / 2) ** 2 + (y - WS * 0.55) ** 2) / (WS * 0.62)
        g = np.clip(1 - d, 0, 1) ** 1.6
        base = np.array([9, 12, 24], np.float32)
        c = np.array(color, np.float32)
        arr = base * (1 - g[..., None]) + (base * 0.4 + c * 0.42) * g[..., None]
        _BG[key] = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    return _BG[key].copy()


def overlay() -> Image.Image:
    return Image.new("RGBA", (WS, WS), (0, 0, 0, 0))


def heart_poly(cx, cy, r, steps=40):
    pts = []
    for i in range(steps):
        a = 2 * math.pi * i / steps
        x = 16 * math.sin(a) ** 3
        y = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a))
        pts.append(((cx + x * r / 16) * S, (cy + y * r / 16) * S))
    return pts


def star_poly(cx, cy, r, inner=0.45, points=5, rot=0.0):
    pts = []
    for i in range(points * 2):
        a = rot + math.pi * i / points - math.pi / 2
        rr = r if i % 2 == 0 else r * inner
        pts.append(((cx + math.cos(a) * rr) * S, (cy + math.sin(a) * rr) * S))
    return pts


def text(img, s, cx, cy, size, fill=(255, 255, 255), stroke=(15, 18, 32), angle=0.0, scale=1.0, alpha=255):
    f = font(max(6, int(size * scale)))
    layer = overlay()
    d = ImageDraw.Draw(layer)
    d.text((cx * S, cy * S), s, font=f, fill=fill + (alpha,), anchor="mm", stroke_width=max(2, int(size * scale * 0.12)) * S // 2, stroke_fill=stroke + (alpha,))
    if angle:
        layer = layer.rotate(angle, center=(cx * S, cy * S), resample=Image.BICUBIC)
    img.alpha_composite(layer)


# ----------------------------------------------------------------------------- the bot
def draw_bot(img, color, dx=0.0, dy=0.0, angle=0.0, scale=1.0, eyes="dot", mouth="smile", blink=1.0, look=(0, 0),
             brows=None, blush=False, glasses=None, mouth_open=0.5, tears=None, sweat=None, tint=None, antenna_glow=1.0):
    """Draw EMOTION BOT (a friendly screen-faced robot) onto img (RGBA, supersampled)."""
    led = mix(color, (255, 255, 255), 0.35)
    layer = overlay()
    d = ImageDraw.Draw(layer)
    cx, cy = 120, 128

    def R(x0, y0, x1, y1):
        return [(cx + x0) * S, (cy + y0) * S, (cx + x1) * S, (cy + y1) * S]

    shell = (230, 234, 245) if tint is None else mix((230, 234, 245), tint, 0.45)
    edge = (143, 152, 184) if tint is None else mix((143, 152, 184), tint, 0.5)
    # antenna
    d.line(R(0, -56, 0, -76), fill=edge + (255,), width=5 * S)
    gl = mix(led, (255, 255, 255), 0.2 * antenna_glow)
    d.ellipse(R(-12, -92, 12, -68), fill=led + (int(70 * antenna_glow),))
    d.ellipse(R(-8, -88, 8, -72), fill=gl + (255,))
    # ears
    d.rounded_rectangle(R(-78, -18, -62, 18), radius=6 * S, fill=edge + (255,))
    d.rounded_rectangle(R(62, -18, 78, 18), radius=6 * S, fill=edge + (255,))
    # head + screen
    d.rounded_rectangle(R(-66, -56, 66, 56), radius=28 * S, fill=shell + (255,), outline=edge + (255,), width=3 * S)
    d.rounded_rectangle(R(-54, -42, 54, 42), radius=18 * S, fill=(13, 19, 36, 255))
    d.rounded_rectangle(R(-50, -38, 50, -30), radius=4 * S, fill=(255, 255, 255, 14))  # screen reflection

    lw = 5 * S
    for side in (-1, 1):
        ex, ey = 22 * side + look[0], -8 + look[1]
        r = 9
        if eyes == "dot":
            h = max(1.2, r * blink)
            d.ellipse(R(ex - r, ey - h, ex + r, ey + h), fill=led + (255,))
        elif eyes == "happy":
            d.arc(R(ex - 11, ey - 6, ex + 11, ey + 14), start=200, end=340, fill=led + (255,), width=lw)
        elif eyes == "closed":
            d.line(R(ex - 10, ey + 2, ex + 10, ey + 2), fill=led + (255,), width=lw)
        elif eyes == "narrow":
            d.ellipse(R(ex - 10, ey - 3.5, ex + 10, ey + 3.5), fill=led + (255,))
        elif eyes == "wide":
            d.ellipse(R(ex - 14, ey - 14, ex + 14, ey + 14), outline=led + (255,), width=4 * S)
            px, py = ex + look[0] * 0.3, ey + look[1] * 0.3
            d.ellipse(R(px - 5, py - 5, px + 5, py + 5), fill=led + (255,))
        elif eyes == "heart":
            d.polygon(heart_poly(cx + ex, cy + ey, 12), fill=(255, 92, 140, 255))
        elif eyes == "star":
            d.polygon(star_poly(cx + ex, cy + ey, 13, rot=0.3 * side), fill=(255, 214, 90, 255))
        elif eyes == "x":
            d.line(R(ex - 8, ey - 8, ex + 8, ey + 8), fill=led + (255,), width=lw)
            d.line(R(ex - 8, ey + 8, ex + 8, ey - 8), fill=led + (255,), width=lw)
        elif eyes == "sad":
            h = max(1.2, r * blink)
            d.ellipse(R(ex - r, ey - h + 2, ex + r, ey + h + 2), fill=led + (255,))
            d.polygon([((cx + ex - 12) * S, (cy + ey - 12 + (6 if side < 0 else 0) - 4) * S),
                       ((cx + ex + 12) * S, (cy + ey - 12 + (0 if side < 0 else 6) - 4) * S),
                       ((cx + ex + 12) * S, (cy + ey - 2) * S), ((cx + ex - 12) * S, (cy + ey - 2) * S)], fill=(13, 19, 36, 255))
        if brows is not None:
            a = math.radians(brows) * side
            bx, by = ex, ey - 17
            dxb, dyb = math.cos(a) * 11, math.sin(a) * 11
            d.line(R(bx - dxb, by + dyb, bx + dxb, by - dyb), fill=led + (255,), width=4 * S)
        if blush:
            d.ellipse(R(ex - 10 + 6 * side, ey + 12, ex + 6 + 6 * side, ey + 19), fill=(255, 110, 150, 120))

    mx, my = 0, 22
    if mouth == "smile":
        d.arc(R(mx - 20, my - 16, mx + 20, my + 8), start=20, end=160, fill=led + (255,), width=lw)
    elif mouth == "grin":
        h = 8 + 10 * mouth_open
        d.pieslice(R(mx - 20, my - h, mx + 20, my + h), start=0, end=180, fill=led + (255,))
    elif mouth == "flat":
        d.line(R(mx - 14, my, mx + 14, my), fill=led + (255,), width=lw)
    elif mouth == "frown":
        d.arc(R(mx - 18, my - 2, mx + 18, my + 22), start=200, end=340, fill=led + (255,), width=lw)
    elif mouth == "o":
        rr = 5 + 8 * mouth_open
        d.ellipse(R(mx - rr * 0.8, my - rr, mx + rr * 0.8, my + rr), fill=led + (255,))
        d.ellipse(R(mx - rr * 0.45, my - rr * 0.6, mx + rr * 0.45, my + rr * 0.6), fill=(13, 19, 36, 255))
    elif mouth == "wavy":
        pts = [((cx + mx - 20 + i) * S, (cy + my + 4 * math.sin(i / 3.2 + mouth_open * 6)) * S) for i in range(0, 41, 2)]
        d.line(pts, fill=led + (255,), width=lw, joint="curve")
    elif mouth == "smirk":
        pts = [((cx + mx - 16 + i) * S, (cy + my + 2 - 0.012 * (i - 4) ** 2 * (1 if i > 16 else 0.2)) * S) for i in range(0, 33, 2)]
        d.line(pts, fill=led + (255,), width=lw, joint="curve")
    elif mouth == "tongue":
        d.line(R(mx - 16, my - 2, mx + 16, my - 2), fill=led + (255,), width=lw)
        tl = 6 + 8 * mouth_open
        d.rounded_rectangle(R(mx - 2, my - 2, mx + 14, my + tl), radius=7 * S, fill=(255, 110, 150, 255))
    elif mouth == "zigzag":
        pts = [((cx + mx - 18 + i * 6) * S, (cy + my + (3 if i % 2 else -3) * (1 if mouth_open > 0.5 else -1)) * S) for i in range(7)]
        d.line(pts, fill=led + (255,), width=4 * S)

    if glasses is not None:
        gy = -8 + glasses
        for side in (-1, 1):
            gx = 22 * side
            d.polygon([((cx + gx - 20) * S, (cy + gy - 9) * S), ((cx + gx + 20) * S, (cy + gy - 9) * S),
                       ((cx + gx + 16) * S, (cy + gy + 10) * S), ((cx + gx - 14) * S, (cy + gy + 10) * S)], fill=(8, 8, 12, 255))
            d.line([((cx + gx - 12) * S, (cy + gy - 5) * S), ((cx + gx - 5) * S, (cy + gy - 5) * S)], fill=(255, 255, 255, 170), width=3 * S)
        d.line(R(-4, gy - 6, 4, gy - 6), fill=(8, 8, 12, 255), width=4 * S)
        d.line(R(-60, gy - 7, -42, gy - 8), fill=(8, 8, 12, 255), width=4 * S)
        d.line(R(42, gy - 8, 60, gy - 7), fill=(8, 8, 12, 255), width=4 * S)

    if tears is not None:
        for side, off in ((-1, 0.0), (1, 0.5)):
            p = (tears + off) % 1.0
            tx, ty = 22 * side + 4 * side, 2 + p * 46
            a = int(255 * (1 - p) ** 0.5)
            d.ellipse(R(tx - 4, ty - 4, tx + 4, ty + 6), fill=(120, 190, 255, a))
    if sweat is not None:
        p = sweat % 1.0
        sx, sy = 52, -40 + p * 30
        d.polygon([((cx + sx) * S, (cy + sy - 9) * S), ((cx + sx - 6) * S, (cy + sy + 2) * S), ((cx + sx + 6) * S, (cy + sy + 2) * S)], fill=(150, 210, 255, 230))
        d.ellipse(R(sx - 6, sy - 3, sx + 6, sy + 8), fill=(150, 210, 255, 230))

    if scale != 1.0:
        size = int(WS * scale)
        layer = layer.resize((size, size), Image.LANCZOS)
    pcx, pcy = cx * S * scale, cy * S * scale
    if angle:
        layer = layer.rotate(angle, center=(pcx, pcy), resample=Image.BICUBIC)
    img.paste(layer, (int((cx + dx) * S - pcx), int((cy + dy) * S - pcy)), layer)


# ----------------------------------------------------------------------------- particles
def confetti(img, t, seed=1, n=34):
    rnd = random.Random(seed)
    d = ImageDraw.Draw(img)
    for _ in range(n):
        x0, y0, sp, rot0, c = rnd.uniform(0, W), rnd.uniform(0, W), rnd.choice((1, 2)), rnd.uniform(0, 6.28), rnd.choice(PARTY)
        y = (y0 + t * W * sp) % (W + 20) - 10
        x = x0 + 6 * math.sin(t * 6.28 * sp + rot0)
        a = rot0 + t * 6.28 * sp * 2
        w, h = 7 * abs(math.cos(a)) + 1, 4
        d.rectangle(sc(x - w / 2, y - h / 2, x + w / 2, y + h / 2), fill=c + (255,))


def rising(img, t, kind, seed=2, n=8, color=(255, 92, 140), area=(20, 220), size=(8, 14)):
    rnd = random.Random(seed)
    lay = overlay()
    d = ImageDraw.Draw(lay)
    for i in range(n):
        x0, ph, r = rnd.uniform(*area), rnd.uniform(0, 1), rnd.uniform(*size)
        p = (t + ph) % 1.0
        y = W + 10 - p * (W + 30)
        x = x0 + 8 * math.sin(p * 9 + i)
        a = int(255 * min(1, (1 - p) * 2.5))
        if kind == "heart":
            d.polygon(heart_poly(x, y, r), fill=color + (a,))
        elif kind == "star":
            d.polygon(star_poly(x, y, r, rot=p * 3), fill=color + (a,))
        elif kind == "bubble":
            d.ellipse(sc(x - r, y - r, x + r, y + r), outline=color + (a,), width=2 * S)
    img.alpha_composite(lay)


def sparkles(img, t, seed=3, n=7, color=(255, 230, 140)):
    rnd = random.Random(seed)
    lay = overlay()
    d = ImageDraw.Draw(lay)
    for i in range(n):
        x, y, ph = rnd.uniform(15, 225), rnd.uniform(15, 225), rnd.uniform(0, 1)
        if 70 < x < 170 and 50 < y < 200:
            continue
        s = max(0.0, math.sin(2 * math.pi * (t + ph)))
        if s > 0.05:
            d.polygon(star_poly(x, y, 3 + 9 * s, inner=0.3, points=4), fill=color + (int(255 * s),))
    img.alpha_composite(lay)


def rain_cloud(img, t, dx=0):
    lay = overlay()
    d = ImageDraw.Draw(lay)
    for i in range(14):
        p = ((t * 2) + i / 14) % 1.0
        x = 78 + dx + (i * 37) % 86
        y = 38 + p * 150
        d.line(sc(x, y, x - 2, y + 9), fill=(120, 180, 255, int(220 * (1 - p))), width=2 * S)
    for (x, y, r) in ((92, 30, 18), (115, 22, 22), (140, 30, 18), (104, 38, 16), (128, 38, 17)):
        d.ellipse(sc(x + dx - r, y - r, x + dx + r, y + r), fill=(110, 122, 150, 255))
    img.alpha_composite(lay)


def steam(img, t, color=(235, 235, 245)):
    lay = overlay()
    d = ImageDraw.Draw(lay)
    for side in (-1, 1):
        for k in range(3):
            p = (t + k / 3) % 1.0
            x = 120 + side * (78 + p * 26)
            y = 100 - p * 70
            r = 6 + p * 16
            d.ellipse(sc(x - r, y - r, x + r, y + r), fill=color + (int(200 * (1 - p)),))
    img.alpha_composite(lay)


def stink(img, t, color=(140, 220, 120)):
    lay = overlay()
    d = ImageDraw.Draw(lay)
    for k, x0 in enumerate((40, 200, 60, 185)):
        p = (t + k * 0.25) % 1.0
        pts = [((x0 + 6 * math.sin(j / 4 + p * 12)) * S, (200 - p * 120 - j * 2.2) * S) for j in range(18)]
        d.line(pts, fill=color + (int(230 * (1 - p)),), width=3 * S, joint="curve")
    img.alpha_composite(lay)


def burst(img, t, color, n=16, inner=60, outer=130, cx=120, cy=128):
    lay = overlay()
    d = ImageDraw.Draw(lay)
    for i in range(n):
        a = 2 * math.pi * i / n + t * 0.8
        r0 = inner + 10 * math.sin(t * 6.28 * 2 + i)
        d.line(sc(cx + math.cos(a) * r0, cy + math.sin(a) * r0, cx + math.cos(a) * outer, cy + math.sin(a) * outer), fill=color + (90,), width=4 * S)
    img.alpha_composite(lay)


def zzz(img, t):
    for k in range(3):
        p = (t + k / 3) % 1.0
        text(img, "z", 175 + p * 30 + k * 4, 70 - p * 50, 14 + p * 14, fill=(170, 200, 255), alpha=int(255 * (1 - p)))


def bubble_dots(img, t):
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(sc(150, 24, 222, 60), radius=14 * S, fill=(235, 238, 250, 255))
    d.polygon([(158 * S, 56 * S), (150 * S, 72 * S), (172 * S, 58 * S)], fill=(235, 238, 250, 255))
    for i in range(3):
        on = int(t * 4) % 4 > i
        d.ellipse(sc(166 + i * 20 - 5, 37, 166 + i * 20 + 5, 47), fill=(60, 70, 100, 255) if on else (190, 196, 215, 255))


def shake(t, amp, freq=6):
    return amp * math.sin(2 * math.pi * freq * t)


def bounce(t, h=14):
    return -abs(math.sin(2 * math.pi * t)) * h


# ----------------------------------------------------------------------------- animations
def happy(v, t, c):
    img = background(c)
    s = math.sin(2 * math.pi * t)
    if v == 0:
        confetti(img, t, seed=11)
        draw_bot(img, c, dy=bounce(t, 16), eyes="happy", mouth="grin", mouth_open=0.5 + 0.5 * abs(s), blush=True)
        text(img, "TOP!", 120, 218, 26, fill=(255, 214, 90), scale=1 + 0.12 * abs(s))
    elif v == 1:
        rising(img, t, "heart", seed=12, n=9)
        draw_bot(img, c, angle=8 * s, eyes="heart", mouth="smile", blush=True)
    else:
        sparkles(img, t, seed=13, n=12)
        draw_bot(img, c, dy=bounce(t * 2, 8), angle=-5 * s, eyes="happy", mouth="grin", mouth_open=abs(math.sin(4 * math.pi * t)), blush=True)
        text(img, "HA-HA!", 120 + 4 * s, 30, 22, fill=(255, 255, 255), angle=6 * s)
    return img


def angry(v, t, c):
    img = background(mix(c, (255, 40, 40), 0.3))
    s = math.sin(2 * math.pi * t)
    if v == 0:
        steam(img, t)
        draw_bot(img, c, dx=shake(t, 3, 8), eyes="narrow", brows=28, mouth="frown", tint=(255, 120, 110))
    elif v == 1:
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * t * 2)
        draw_bot(img, c, scale=1 + 0.04 * pulse, eyes="dot", brows=30, mouth="zigzag", mouth_open=pulse, tint=mix((230, 234, 245), (255, 80, 80), pulse))
        text(img, "GRRR!", 120 + shake(t, 3, 6), 220, 26, fill=(255, 120, 110), scale=1 + 0.15 * pulse)
    else:
        steam(img, (t * 2) % 1.0, color=(255, 200, 190))
        draw_bot(img, c, dx=shake(t, 2, 10), eyes="narrow", brows=32, mouth="flat", tint=(255, 140, 130))
        text(img, "#@!%", 120, 28, 24, fill=(255, 214, 90), angle=8 * s)
    return img


def sad(v, t, c):
    img = background(mix(c, (20, 40, 90), 0.4))
    s = math.sin(2 * math.pi * t)
    if v == 0:
        draw_bot(img, c, dy=12, eyes="sad", mouth="frown", tears=t, blink=0.9)
        rain_cloud(img, t)
    elif v == 1:
        draw_bot(img, c, dy=6 + 2 * s, angle=-6, eyes="sad", mouth="wavy", mouth_open=t, tears=(t * 1.5) % 1.0, antenna_glow=0.3)
    else:
        draw_bot(img, c, dy=4 + 3 * s, eyes="sad", mouth="frown", blink=1.0 if (t % 0.5) < 0.42 else 0.15)
        text(img, "...", 120, 214, 30, fill=(170, 200, 255), alpha=int(150 + 100 * abs(s)))
        rising(img, t, "bubble", seed=31, n=6, color=(120, 180, 255), size=(4, 9))
    return img


def neutral(v, t, c):
    img = background(c)
    if v == 0:
        blink = 0.12 if 0.45 < t < 0.52 else 1.0
        draw_bot(img, c, eyes="dot", mouth="flat", blink=blink)
        bubble_dots(img, t)
    elif v == 1:
        lx = 9 * math.sin(2 * math.pi * t)
        draw_bot(img, c, eyes="dot", mouth="flat", look=(lx, 0))
        text(img, "IDLE", 120, 220, 18, fill=(140, 230, 210))
    else:
        draw_bot(img, c, dy=2 * math.sin(2 * math.pi * t), eyes="closed", mouth="flat", antenna_glow=0.5 + 0.5 * math.sin(2 * math.pi * t))
        zzz(img, t)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle(sc(70, 208, 170, 218), radius=5 * S, fill=(40, 48, 72, 255))
        d.rounded_rectangle(sc(70, 208, 70 + 100 * t, 218), radius=5 * S, fill=(0, 200, 160, 255))
    return img


def sigma(v, t, c):
    img = background(mix(c, (20, 10, 30), 0.3))
    if v == 0:
        drop = min(1.0, t / 0.45)
        ease = 1 - (1 - drop) ** 3
        draw_bot(img, c, eyes="narrow", mouth="smirk", glasses=-90 + 90 * ease)
        if t > 0.45:
            text(img, "SIGMA", 120, 220, 26, fill=(255, 214, 90), scale=1 + 0.1 * math.sin((t - 0.45) * 20) * (1 - t))
    elif v == 1:
        sparkles(img, t, seed=51, n=10, color=(255, 214, 90))
        draw_bot(img, c, angle=6 + 3 * math.sin(2 * math.pi * t), eyes="narrow", brows=-8, mouth="smirk", glasses=0)
        text(img, "B)", 200, 40, 20, fill=(255, 255, 255), angle=-10)
    else:
        glint = (t * 1.5) % 1.0
        draw_bot(img, c, eyes="narrow", mouth="smirk", glasses=0, dx=2 * math.sin(2 * math.pi * t))
        lay = overlay()
        d = ImageDraw.Draw(lay)
        gx = 80 + glint * 90
        d.polygon(star_poly(gx, 118, 10 * math.sin(math.pi * glint), inner=0.25, points=4), fill=(255, 255, 255, 230))
        img.alpha_composite(lay)
        text(img, "CHARISMA +100", 120, 222, 15, fill=(255, 180, 220))
    return img


def disgust(v, t, c):
    img = background(mix(c, (40, 70, 20), 0.3))
    s = math.sin(2 * math.pi * t)
    green = (160, 220, 140)
    if v == 0:
        stink(img, t)
        draw_bot(img, c, eyes="narrow", brows=12, mouth="wavy", mouth_open=t, tint=green, angle=4 * s)
    elif v == 1:
        draw_bot(img, c, eyes="x", mouth="tongue", mouth_open=0.5 + 0.5 * abs(s), tint=green)
        text(img, "BLEH!", 120 + 3 * s, 218, 24, fill=(170, 255, 140))
    else:
        turn = math.sin(2 * math.pi * t)
        draw_bot(img, c, dx=10 * turn, angle=-10 * turn, eyes="dot", look=(-8 * turn, 0), brows=10, mouth="wavy", mouth_open=t * 2, tint=green)
        stink(img, (t + 0.5) % 1.0)
        text(img, "FUU...", 120, 28, 20, fill=(200, 255, 170))
    return img


def fear(v, t, c):
    img = background(mix(c, (30, 20, 60), 0.4))
    if v == 0:
        draw_bot(img, c, dx=shake(t, 2.5, 12), eyes="wide", mouth="zigzag", mouth_open=1.0 if int(t * 12) % 2 else 0.0, sweat=t)
    elif v == 1:
        p = t * 2 % 2.0
        rise = (p if p < 1 else 2 - p)
        dy = 70 - 70 * (1 - (1 - rise) ** 2)
        draw_bot(img, c, dy=dy, eyes="wide", look=(8 * math.sin(4 * math.pi * t), 0), mouth="o", mouth_open=0.4, sweat=t)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle(sc(20, 196, 220, 240), radius=10 * S, fill=(30, 36, 60, 255))
        text(img, "Hech kim yo'qmi?", 120, 218, 15, fill=(210, 200, 255))
    else:
        dart = 10 * math.copysign(1, math.sin(2 * math.pi * t * 2))
        draw_bot(img, c, dx=shake(t, 1.5, 10), eyes="wide", look=(dart, 0), mouth="zigzag", mouth_open=0.0, sweat=(t * 1.3) % 1.0)
        text(img, "?!", 196, 44, 26, fill=(255, 214, 90), angle=10 * math.sin(2 * math.pi * t))
    return img


def surprise(v, t, c):
    img = background(c)
    if v == 0:
        burst(img, t, (255, 200, 120))
        pop = min(1.0, t / 0.25)
        draw_bot(img, c, scale=0.85 + 0.15 * pop, eyes="wide", mouth="o", mouth_open=pop)
        for k, (x, y, ang) in enumerate(((40, 60, -15), (200, 60, 15), (36, 190, -10))):
            text(img, "!", x, y, 30, fill=(255, 214, 90), angle=ang, scale=0.6 + 0.4 * abs(math.sin(2 * math.pi * (t + k / 3))))
    elif v == 1:
        dy = bounce(t, 30)
        draw_bot(img, c, dy=dy, eyes="star", mouth="o", mouth_open=0.8)
        text(img, "WOW!", 120, 222, 26, fill=(255, 214, 90), scale=1 + 0.2 * (-dy / 30))
    else:
        z = 0.5 + 0.5 * math.sin(2 * math.pi * t)
        burst(img, t, (255, 255, 255), n=24, inner=70 - 10 * z, outer=170)
        draw_bot(img, c, scale=0.95 + 0.12 * z, eyes="wide", look=(0, -4), brows=-20, mouth="o", mouth_open=0.6 + 0.4 * z)
        text(img, "OHOOO!", 120, 26, 22, fill=(255, 255, 255), scale=0.9 + 0.2 * z)
    return img


ANIMATIONS = {"happy": happy, "angry": angry, "sad": sad, "neutral": neutral, "sigma": sigma, "disgust": disgust, "fear": fear, "surprise": surprise}


def render(cls: str, variant: int) -> Path:
    color = rgb(CLASS_COLORS[cls])
    frames = []
    for i in range(N):
        img = ANIMATIONS[cls](variant, i / N, color)
        frames.append(img.convert("RGB").resize((W, W), Image.LANCZOS))
    # One shared palette for all frames avoids colour flicker between frames.
    strip = Image.new("RGB", (W * len(frames), W))
    for i, f in enumerate(frames):
        strip.paste(f, (i * W, 0))
    pal = strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out = OUT / cls / f"emotionbot_{cls}_{variant + 1}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    q[0].save(out, save_all=True, append_images=q[1:], duration=DUR, loop=0, disposal=1, optimize=False)
    return out


if __name__ == "__main__":
    total = 0
    for cls in ANIMATIONS:
        for v in range(3):
            p = render(cls, v)
            total += p.stat().st_size
            print(f"  {p.relative_to(OUT.parent)}  {p.stat().st_size // 1024} KB")
    print(f"Done: 24 GIFs, {total / 1e6:.1f} MB")
