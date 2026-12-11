"""Hand-written Perlin noise (numpy-vectorized) and derived styles.

- ``perlin2d``: classic gradient noise (Ken Perlin, 2002), evaluated on whole
  coordinate arrays, without any per-pixel loop.
- ``fbm``: sum of several octaves (fractional Brownian motion), with
  "ridged" and "turbulence" variants.
- ``domain_warp``: domain warping in the style of Inigo Quilez, f(p + k·fbm(p + k·fbm(p))).

To stay within the time budget, noise fields are computed at a reduced
resolution (``render_scale``) and then upscaled bicubically. Since noise is
smooth, the difference is invisible. Sharp features (contour lines) are then
computed at full resolution on the upscaled field.
"""

from __future__ import annotations

import numpy as np

from utils import banded, coord_grid, pixel_width, resize_field

from .base import RenderContext, StyleSpec, rnd

# 16 gradient directions evenly spread around the circle
_ANG = np.arange(16, dtype=np.float32) * np.float32(2 * np.pi / 16)
_GX = np.cos(_ANG).astype(np.float32)
_GY = np.sin(_ANG).astype(np.float32)

# Rotation applied between octaves: breaks alignment with the grid
_ROT_C, _ROT_S = float(np.cos(0.62)), float(np.sin(0.62))


# --------------------------------------------------------------------------
# Noise primitives
# --------------------------------------------------------------------------

def make_perm(rng: np.random.Generator) -> np.ndarray:
    """Permutation table (256 entries, duplicated to 512): it defines "which" noise we get."""
    p = rng.permutation(256).astype(np.int32)
    return np.concatenate([p, p])


def _fade(t: np.ndarray) -> np.ndarray:
    """Curve 6t⁵ − 15t⁴ + 10t³: zero first and second derivatives at the ends."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin2d(x: np.ndarray, y: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """2D Perlin noise, values ≈ in [-1, 1]. x and y: broadcastable arrays.

    Optimization: gradient components are precomputed for each table entry
    (gx[i] = GX[perm[i] & 15]). Hashing a corner then directly yields its
    gradient, which saves per-pixel indexing.
    """
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    gxt = _GX[perm & 15]
    gyt = _GY[perm & 15]

    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = x - x0
    fy = y - y0
    xi = x0.astype(np.int32) & 255
    yi = y0.astype(np.int32) & 255

    # Corner hashing: a -> (x, y), b -> (x+1, y); +1 -> row y+1 (doubled table: no modulo)
    a = perm[xi] + yi
    b = perm[xi + 1] + yi

    # Dot product gradient · vector (corner -> point)
    fx1 = fx - 1.0
    fy1 = fy - 1.0
    n00 = gxt[a] * fx + gyt[a] * fy
    n10 = gxt[b] * fx1 + gyt[b] * fy
    a += 1
    b += 1
    n01 = gxt[a] * fx + gyt[a] * fy1
    n11 = gxt[b] * fx1 + gyt[b] * fy1

    # Smoothed interpolation
    u = _fade(fx)
    v = _fade(fy)
    nx0 = n00 + u * (n10 - n00)
    nx1 = n01 + u * (n11 - n01)
    return (nx0 + v * (nx1 - nx0)) * np.float32(1.4142)


def fbm(
    x: np.ndarray,
    y: np.ndarray,
    perm: np.ndarray,
    *,
    octaves: int = 5,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    kind: str = "fbm",
) -> np.ndarray:
    """Sum of Perlin octaves, normalized by the sum of amplitudes.

    kind: "fbm" (cloudy, ≈ [-1,1]); "ridged" (thin ridges, [0,1]);
    "turbulence" (|noise|, rounded folds, [0,1]).
    """
    total = None
    amp, norm = 1.0, 0.0
    for o in range(int(octaves)):
        n = perlin2d(x, y, perm)
        if kind == "ridged":
            n = 1.0 - np.abs(n)
            n = n * n
        elif kind == "turbulence":
            n = np.abs(n)
        total = n * amp if total is None else total + n * amp
        norm += amp
        amp *= gain
        # Next octave: higher frequency, rotated and shifted coordinates
        x, y = (x * _ROT_C - y * _ROT_S) * lacunarity + 17.3, (x * _ROT_S + y * _ROT_C) * lacunarity + 5.9
    return total / np.float32(norm)


def domain_warp(
    x: np.ndarray,
    y: np.ndarray,
    perm: np.ndarray,
    *,
    strength: float = 1.0,
    iterations: int = 2,
    octaves: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp the coordinates with noise, optionally recursively.

    Iteration 1: q = (fbm(p + a), fbm(p + b)), then p' = p + strength·q.
    Iteration 2: repeat starting from p'.
    Return the warped coordinates.
    """
    wx, wy = x, y
    offsets = [(0.0, 0.0, 5.2, 1.3), (1.7, 9.2, 8.3, 2.8)]
    for i in range(int(iterations)):
        ax, ay, bx, by = offsets[i % 2]
        qx = fbm(wx + ax, wy + ay, perm, octaves=octaves)
        qy = fbm(wx + bx, wy + by, perm, octaves=octaves)
        wx = x + strength * qx
        wy = y + strength * qy
    return wx, wy


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------

_MIN_WORK_DIM = 640  # minimum working width: the preview stays decent and fast


def work_size(ctx: RenderContext, render_scale: float) -> tuple[int, int]:
    """Reduced working size, never narrower than _MIN_WORK_DIM."""
    s = float(np.clip(render_scale, 0.1, 1.0))
    lw = min(ctx.width, max(round(ctx.width * s), _MIN_WORK_DIM))
    lh = max(2, round(lw * ctx.height / ctx.width))
    return lw, lh


def upscale(field: np.ndarray, ctx: RenderContext) -> np.ndarray:
    if field.shape[:2] == (ctx.height, ctx.width):
        return field
    return resize_field(field, ctx.width, ctx.height)


def normalize(f: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    """Map a field to [0,1] using percentiles (robust to extreme values).

    Percentiles are estimated on a subsample: much faster.
    """
    sub = f[::4, ::4]
    lo, hi = np.percentile(sub, [lo_pct, hi_pct])
    return np.clip((f - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def apply_contrast(t: np.ndarray, contrast: float) -> np.ndarray:
    """Contrast around 0.5 (1 = neutral), as a soft S-curve."""
    if contrast == 1.0:
        return t
    c = np.clip(0.5 + (t - 0.5) * contrast, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c) if contrast > 1.0 else c


def smooth_noise(w: int, h: int, perm: np.ndarray, *, scale: float, octaves: int = 3,
                 max_dim: int = 512) -> np.ndarray:
    """Low-frequency noise field (≈ [-1,1]) of size (h, w), computed small.

    Used to slightly distort geometric patterns.
    """
    s = min(1.0, max_dim / max(w, h))
    lw, lh = max(2, round(w * s)), max(2, round(h * s))
    x, y = coord_grid(lw, lh)
    f = fbm(x * scale, y * scale, perm, octaves=octaves)
    return resize_field(f, w, h) if (lw, lh) != (w, h) else f


# --------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------

def render_fbm(ctx: RenderContext, p: dict) -> np.ndarray:
    """Plain fBm colored by the palette."""
    perm = make_perm(ctx.rng)
    lw, lh = work_size(ctx, p["render_scale"])
    x, y = coord_grid(lw, lh)
    f = fbm(x * p["scale"], y * p["scale"], perm, octaves=p["octaves"],
            lacunarity=p["lacunarity"], gain=p["gain"], kind=p["kind"])
    t = apply_contrast(normalize(upscale(f, ctx)), p["contrast"])
    if p["reverse"]:
        t = 1.0 - t
    return ctx.palette.sample(t)


def render_warp(ctx: RenderContext, p: dict) -> np.ndarray:
    """Domain warping: organic swirls, smoke, fluid marbling."""
    perm = make_perm(ctx.rng)
    lw, lh = work_size(ctx, p["render_scale"])
    x, y = coord_grid(lw, lh)
    x, y = x * p["scale"], y * p["scale"]
    wx, wy = domain_warp(x, y, perm, strength=p["strength"], iterations=p["iterations"],
                         octaves=max(2, p["octaves"] - 1))
    f = fbm(wx, wy, perm, octaves=p["octaves"], kind=p["kind"])
    t = apply_contrast(normalize(upscale(f, ctx)), p["contrast"])
    if p["reverse"]:
        t = 1.0 - t
    return ctx.palette.sample(t)


def render_contours(ctx: RenderContext, p: dict) -> np.ndarray:
    """Contour lines (topographic map) over an fBm field, optionally warped.

    fill: "bands" (flat color per level), "smooth" (continuous gradient), "none" (plain background).
    line_width: stroke thickness as a fraction of the image height.
    """
    perm = make_perm(ctx.rng)
    lw, lh = work_size(ctx, p["render_scale"])
    x, y = coord_grid(lw, lh)
    x, y = x * p["scale"], y * p["scale"]
    if p["warp"] > 0:
        x, y = domain_warp(x, y, perm, strength=p["warp"], iterations=1, octaves=3)
    f = upscale(fbm(x, y, perm, octaves=p["octaves"]), ctx)
    # Normalize by the true min/max, without clipping: a clipped plateau would land
    # exactly on an integer level and be entirely painted as a line.
    lo, hi = float(f.min()), float(f.max())
    f = (f - lo) / max(hi - lo, 1e-6)

    levels = int(p["levels"])
    g = f * levels
    fw = pixel_width(g)
    pal = ctx.palette
    colors = pal.colors
    lum = colors @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    dark, light = colors[np.argmin(lum)], colors[np.argmax(lum)]

    # Fill
    if p["fill"] == "bands":
        img = _banded_levels(pal, g, levels, fw)
    elif p["fill"] == "smooth":
        img = pal.sample(f)
    else:
        img = np.broadcast_to(dark, (ctx.height, ctx.width, 3)).copy()

    # Lines: distance (in pixels) to the nearest integer level
    half = p["line_width"] * ctx.height / 2.0
    if half > 0:
        dist_px = np.abs(g - np.rint(g)) / fw
        alpha = np.clip(half + 0.5 - dist_px, 0.0, 1.0)[..., None]
        mode = p["line_color"]
        if mode == "auto":
            mode = "palette" if p["fill"] == "none" else "dark"
        if mode == "palette":
            line = pal.sample(f)
        else:
            line = dark if mode == "dark" else light
        img = img + (line - img) * alpha * np.float32(p["line_opacity"])
    return img


def _banded_levels(pal, g, levels, fw):
    """Flat color per level: band k takes palette color k/levels."""
    return banded(g, lambda k: pal.sample(np.clip(k, 0, levels) / max(levels, 1)), fw)


def render_marble(ctx: RenderContext, p: dict) -> np.ndarray:
    """Marble: a sine wave perturbed by turbulence -> winding veins."""
    perm = make_perm(ctx.rng)
    lw, lh = work_size(ctx, p["render_scale"])
    x, y = coord_grid(lw, lh)
    a = np.deg2rad(p["angle"])
    ca, sa = float(np.cos(a)), float(np.sin(a))
    turb = fbm(x * p["scale"], y * p["scale"], perm, octaves=p["octaves"], kind="turbulence")
    phase = (x * ca + y * sa) * p["veins"] * np.pi + p["turbulence"] * turb * np.pi
    t = (0.5 + 0.5 * np.sin(phase)) ** p["sharpness"]
    t = upscale(t.astype(np.float32), ctx)
    if p["reverse"]:
        t = 1.0 - t
    return ctx.palette.sample(np.clip(t, 0.0, 1.0))


def render_clouds(ctx: RenderContext, p: dict) -> np.ndarray:
    """Clouds: gradient sky (dark half of the palette) + cloud masses (light half)."""
    perm = make_perm(ctx.rng)
    lw, lh = work_size(ctx, p["render_scale"])
    x, y = coord_grid(lw, lh)
    # Horizontal stretch: more realistic clouds
    f = fbm(x * p["scale"] / p["stretch"], y * p["scale"], perm, octaves=p["octaves"], gain=0.55)
    f = normalize(upscale(f, ctx))
    lo, hi = p["coverage"] - p["softness"], p["coverage"] + p["softness"]
    dens = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    dens = dens * dens * (3.0 - 2.0 * dens)

    _, yy = coord_grid(ctx.width, ctx.height)
    sky_t = np.broadcast_to((yy + 1.0) * 0.5, (ctx.height, ctx.width))  # top -> bottom
    if not p["sky_dark_top"]:
        sky_t = 1.0 - sky_t
    sky = ctx.palette.sample(sky_t * 0.5)
    cloud = ctx.palette.sample(0.55 + 0.45 * f)
    return sky + (cloud - sky) * (dens * p["opacity"])[..., None]


def render_flow(ctx: RenderContext, p: dict) -> np.ndarray:
    """Flow field: brush strokes following the direction of a noise field.

    All particles advance together (vectorized over particles, not pixels):
    at each step, the angle of the flow is read from an fBm evaluated only at
    the particle positions. The resulting polylines are then drawn with
    ImageDraw, with 2x supersampling for anti-aliasing. Counts and lengths are
    relative to the image: the preview has the same strokes as the export.
    """
    from PIL import Image, ImageDraw

    rng = ctx.rng
    perm = make_perm(rng)
    n = max(1, int(p["density"]))
    aspect = ctx.aspect
    step = np.float32(0.006)  # in normalized units (the image height is 2)
    steps = max(2, int(p["length"] * 2.0 / float(step)))

    # Starting points (with a margin so strokes also enter from the edges)
    px = rng.uniform(-aspect * 1.1, aspect * 1.1, n).astype(np.float32)
    py = rng.uniform(-1.1, 1.1, n).astype(np.float32)
    lens = np.maximum(2, (steps * rng.uniform(0.35, 1.0, n)).astype(np.int64))
    widths = p["width"] * rng.uniform(0.5, 1.3, n)
    jitter = rng.uniform(-1, 1, n).astype(np.float32)
    base = np.float32(np.deg2rad(p["angle"]))
    scale = np.float32(p["scale"])
    curl = np.float32(p["curl"] * np.pi)

    trail = np.empty((steps + 1, n, 2), dtype=np.float32)
    trail[0, :, 0], trail[0, :, 1] = px, py
    first_angle = None
    for s in range(steps):
        a = base + curl * fbm(px * scale, py * scale, perm, octaves=3)
        if first_angle is None:
            first_angle = a
        px = px + np.cos(a) * step
        py = py + np.sin(a) * step
        trail[s + 1, :, 0], trail[s + 1, :, 1] = px, py

    # Stroke colors
    by = p["color_by"]
    if by == "angle":
        t = np.mod(first_angle - base, 2 * np.pi) / (2 * np.pi)
        t = 1.0 - np.abs(2.0 * t - 1.0)
    elif by == "random":
        t = rng.random(n)
    else:  # position: diagonal gradient + small variation
        t = (trail[0, :, 0] / (2 * aspect) + trail[0, :, 1] / 2.0) * 0.5 + 0.5
    t = np.clip(t + jitter * 0.08, 0.0, 1.0)
    bg_mode = p["background"]
    if bg_mode == "light":
        t = t * 0.75  # strokes on a light background: avoid the lightest colors
    elif bg_mode == "dark":
        t = 0.25 + t * 0.75
    cols = (ctx.palette.sample(t) * 255 + 0.5).astype(np.uint8)
    alpha = int(np.clip(p["opacity"], 0.0, 1.0) * 255)

    # Background
    ss = 2
    W, H = ctx.width * ss, ctx.height * ss
    if bg_mode == "gradient":
        x, y = coord_grid(ctx.width, ctx.height)
        bg = ctx.palette.sample(np.clip(0.5 + y * 0.25 - x * 0.08, 0, 1) * 0.6)
        img = Image.fromarray((bg * 255 + 0.5).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    else:
        c = ctx.palette.sample(np.float32(0.0 if bg_mode == "dark" else 1.0))
        img = Image.new("RGB", (W, H), tuple(int(v * 255 + 0.5) for v in c))

    # Drawing: normalized -> supersampled pixel coordinates
    pix = np.empty_like(trail)
    pix[..., 0] = (trail[..., 0] / aspect + 1.0) * 0.5 * W
    pix[..., 1] = (trail[..., 1] + 1.0) * 0.5 * H
    wpx = np.maximum(1, np.rint(widths * H)).astype(np.int64)
    # Strokes are opaque within a group (no dark "beads" where segments of one
    # polyline overlap, and no costly round joints); each group is then laid
    # over the canvas with the chosen opacity, so strokes still show through
    # one another from one group to the next.
    canvas = img.convert("RGBA")
    groups = 4
    for g in range(groups):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for i in range(g, n, groups):
            pts = pix[: lens[i] + 1 : 2, i]  # one vertex out of two is plenty for smooth curves
            c = cols[i]
            fill = (int(c[0]), int(c[1]), int(c[2]), 255)
            wi = int(wpx[i])
            draw.line(pts.ravel().tolist(), fill=fill, width=wi)
            if wi >= 3:  # round caps
                r = wi / 2.0
                for qx, qy in (pts[0], pts[-1]):
                    draw.ellipse([qx - r, qy - r, qx + r, qy + r], fill=fill)
        if alpha < 255:
            layer.putalpha(layer.getchannel("A").point(lambda a: a * alpha // 255))
        canvas.alpha_composite(layer)
    img = canvas.convert("RGB").resize((ctx.width, ctx.height), Image.BOX)
    return np.asarray(img, dtype=np.float32) / 255.0


# --------------------------------------------------------------------------
# Random parameters
# --------------------------------------------------------------------------

_KINDS = ["fbm", "ridged", "turbulence"]


def _fbm_params(rng):
    return {
        "scale": rnd(rng.uniform(1.0, 4.0)),
        "octaves": int(rng.integers(4, 8)),
        "lacunarity": rnd(rng.uniform(1.8, 2.4)),
        "gain": rnd(rng.uniform(0.4, 0.6)),
        "kind": str(rng.choice(_KINDS, p=[0.5, 0.3, 0.2])),
        "contrast": rnd(rng.uniform(1.0, 1.8)),
        "reverse": bool(rng.random() < 0.5),
        "render_scale": 0.5,
    }


def _warp_params(rng):
    return {
        "scale": rnd(rng.uniform(0.8, 2.5)),
        "octaves": int(rng.integers(4, 7)),
        "strength": rnd(rng.uniform(0.8, 2.5)),
        "iterations": int(rng.choice([1, 2, 2])),
        "kind": str(rng.choice(_KINDS, p=[0.7, 0.15, 0.15])),
        "contrast": rnd(rng.uniform(1.0, 1.6)),
        "reverse": bool(rng.random() < 0.5),
        "render_scale": 0.4,  # the most expensive style; smooth swirls, invisible loss
    }


def _contours_params(rng):
    return {
        "scale": rnd(rng.uniform(0.8, 2.5)),
        "octaves": int(rng.integers(3, 6)),
        "warp": rnd(rng.uniform(0, 1.2)) if rng.random() < 0.6 else 0.0,
        "levels": int(rng.integers(8, 30)),
        "line_width": rnd(rng.uniform(0.0008, 0.0025), 5),
        "line_opacity": rnd(rng.uniform(0.6, 1.0)),
        "fill": str(rng.choice(["bands", "smooth", "none"], p=[0.45, 0.3, 0.25])),
        "line_color": "auto",
        "render_scale": 0.5,
    }


def _marble_params(rng):
    return {
        "scale": rnd(rng.uniform(1.0, 3.0)),
        "octaves": int(rng.integers(4, 7)),
        "veins": rnd(rng.uniform(1.0, 5.0)),
        "turbulence": rnd(rng.uniform(1.5, 5.0)),
        "angle": rnd(rng.uniform(0, 180), 1),
        "sharpness": rnd(rng.uniform(0.4, 2.5)),
        "reverse": bool(rng.random() < 0.5),
        "render_scale": 0.5,
    }


def _clouds_params(rng):
    return {
        "scale": rnd(rng.uniform(1.0, 2.5)),
        "octaves": int(rng.integers(5, 8)),
        "stretch": rnd(rng.uniform(1.0, 2.2)),
        "coverage": rnd(rng.uniform(0.35, 0.65)),
        "softness": rnd(rng.uniform(0.1, 0.35)),
        "opacity": rnd(rng.uniform(0.75, 1.0)),
        "sky_dark_top": bool(rng.random() < 0.6),
        "render_scale": 0.5,
    }


def _flow_params(rng):
    return {
        "density": int(rng.integers(600, 3000)),
        "length": rnd(rng.uniform(0.15, 0.7)),
        "scale": rnd(rng.uniform(0.6, 2.5)),
        "curl": rnd(rng.uniform(0.5, 2.0)),
        "angle": rnd(rng.uniform(0, 360), 1),
        "width": rnd(rng.uniform(0.0015, 0.008), 5),
        "opacity": rnd(rng.uniform(0.4, 0.9)),
        "background": str(rng.choice(["dark", "light", "gradient"], p=[0.45, 0.25, 0.3])),
        "color_by": str(rng.choice(["position", "angle", "random"], p=[0.45, 0.35, 0.2])),
    }


_RS = ("float", 0.25, 1.0)

STYLES = [
    StyleSpec(
        "noise.fbm", render_fbm, _fbm_params,
        {"scale": 2.0, "octaves": 5, "lacunarity": 2.0, "gain": 0.5, "kind": "fbm",
         "contrast": 1.2, "reverse": False, "render_scale": 0.5},
        "Bruit fBm multi-octaves (fbm / ridged / turbulence)",
        {"scale": ("float", 0.3, 8.0), "octaves": ("int", 1, 9),
         "lacunarity": ("float", 1.5, 3.0), "gain": ("float", 0.2, 0.8),
         "kind": ("choice", _KINDS), "contrast": ("float", 0.5, 3.0),
         "reverse": ("bool",), "render_scale": _RS},
    ),
    StyleSpec(
        "noise.warp", render_warp, _warp_params,
        {"scale": 1.5, "octaves": 5, "strength": 1.5, "iterations": 2, "kind": "fbm",
         "contrast": 1.2, "reverse": False, "render_scale": 0.5},
        "Domain warping : volutes organiques",
        {"scale": ("float", 0.3, 6.0), "octaves": ("int", 2, 8),
         "strength": ("float", 0.0, 4.0), "iterations": ("int", 1, 2),
         "kind": ("choice", _KINDS), "contrast": ("float", 0.5, 3.0),
         "reverse": ("bool",), "render_scale": _RS},
    ),
    StyleSpec(
        "noise.contours", render_contours, _contours_params,
        {"scale": 1.5, "octaves": 4, "warp": 0.0, "levels": 16, "line_width": 0.0015,
         "line_opacity": 1.0, "fill": "bands", "line_color": "auto", "render_scale": 0.5},
        "Courbes de niveau (carte topographique)",
        {"scale": ("float", 0.3, 6.0), "octaves": ("int", 1, 8), "warp": ("float", 0.0, 3.0),
         "levels": ("int", 2, 60), "line_width": ("float", 0.0, 0.01),
         "line_opacity": ("float", 0.0, 1.0),
         "fill": ("choice", ["bands", "smooth", "none"]),
         "line_color": ("choice", ["auto", "dark", "light", "palette"]), "render_scale": _RS},
    ),
    StyleSpec(
        "noise.marble", render_marble, _marble_params,
        {"scale": 2.0, "octaves": 5, "veins": 3.0, "turbulence": 3.0, "angle": 30.0,
         "sharpness": 1.0, "reverse": False, "render_scale": 0.5},
        "Marbre veiné",
        {"scale": ("float", 0.3, 6.0), "octaves": ("int", 1, 8), "veins": ("float", 0.2, 12.0),
         "turbulence": ("float", 0.0, 10.0), "angle": ("float", 0.0, 180.0),
         "sharpness": ("float", 0.2, 5.0), "reverse": ("bool",), "render_scale": _RS},
    ),
    StyleSpec(
        "noise.clouds", render_clouds, _clouds_params,
        {"scale": 1.5, "octaves": 6, "stretch": 1.5, "coverage": 0.5, "softness": 0.2,
         "opacity": 0.9, "sky_dark_top": True, "render_scale": 0.5},
        "Ciel nuageux",
        {"scale": ("float", 0.3, 6.0), "octaves": ("int", 1, 9), "stretch": ("float", 0.5, 4.0),
         "coverage": ("float", 0.0, 1.0), "softness": ("float", 0.02, 0.6),
         "opacity": ("float", 0.0, 1.0), "sky_dark_top": ("bool",), "render_scale": _RS},
    ),
    StyleSpec(
        "noise.flow", render_flow, _flow_params,
        {"density": 1500, "length": 0.4, "scale": 1.2, "curl": 1.0, "angle": 0.0,
         "width": 0.004, "opacity": 0.7, "background": "dark", "color_by": "position"},
        "Champ de flux : coups de pinceau qui suivent le bruit",
        # Cost grows with density × length × width (painted area): the maxima keep
        # the worst case at a few seconds at 2560x1440.
        {"density": ("int", 50, 5000), "length": ("float", 0.02, 1.0),
         "scale": ("float", 0.2, 6.0), "curl": ("float", 0.0, 4.0),
         "angle": ("float", 0.0, 360.0), "width": ("float", 0.0005, 0.015),
         "opacity": ("float", 0.05, 1.0),
         "background": ("choice", ["dark", "light", "gradient"]),
         "color_by": ("choice", ["position", "angle", "random"])},
    ),
]
