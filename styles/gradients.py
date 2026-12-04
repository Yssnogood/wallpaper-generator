"""Gradients: linear, radial, conic and multi-point (mesh).

The first three compute a scalar field t ∈ [0,1], then colored by the
palette. The mesh blends colors directly in OKLab.
"""

from __future__ import annotations

import numpy as np

from palettes import oklab_to_srgb, srgb_to_oklab
from utils import coord_grid, frac_to_coords, mirror_repeat, resize_field

from .base import RenderContext, StyleSpec, rnd


def _finish(ctx: RenderContext, t: np.ndarray, p: dict, *, cyclic: bool = False) -> np.ndarray:
    """Apply the optional reversal, then color the field t."""
    t = np.broadcast_to(t, (ctx.height, ctx.width))
    if p.get("reverse"):
        t = 1.0 - t
    return ctx.palette.sample(t, interp=p.get("interp", "spline"), cyclic=cyclic)


# --------------------------------------------------------------------------
# Linear
# --------------------------------------------------------------------------

def linear(ctx: RenderContext, p: dict) -> np.ndarray:
    """Gradient along a direction. angle in degrees: 0 = left→right, 90 = top→bottom."""
    x, y = ctx.grid()
    a = np.deg2rad(p["angle"])
    dx, dy = float(np.cos(a)), float(np.sin(a))
    proj = x * dx + y * dy
    # Normalize by the projection of the four corners: t covers exactly [0,1]
    corners = np.array([[-ctx.aspect, -1], [ctx.aspect, -1], [-ctx.aspect, 1], [ctx.aspect, 1]])
    c = corners @ np.array([dx, dy])
    lo, hi = float(c.min()), float(c.max())
    t = (proj - lo) / (hi - lo)
    return _finish(ctx, mirror_repeat(t, p["repeat"]), p)


def _linear_params(rng: np.random.Generator) -> dict:
    return {
        "angle": rnd(rng.uniform(0, 360), 1),
        "repeat": int(rng.choice([1, 1, 1, 2])),
        "reverse": bool(rng.random() < 0.5),
        "interp": "spline",
    }


# --------------------------------------------------------------------------
# Radial
# --------------------------------------------------------------------------

def radial(ctx: RenderContext, p: dict) -> np.ndarray:
    """Gradient from a center, optionally elliptical and rotated.

    center: position as an image fraction; radius: relative to the half-diagonal;
    ratio: ellipse flattening; falloff: transition curve (exponent).
    """
    x, y = ctx.grid()
    cx, cy = frac_to_coords(*p["center"], ctx.width, ctx.height)
    a = np.deg2rad(p["angle"])
    ca, sa = float(np.cos(a)), float(np.sin(a))
    u = (x - cx) * ca + (y - cy) * sa
    v = -(x - cx) * sa + (y - cy) * ca
    d = np.sqrt(u * u + (v / p["ratio"]) ** 2)
    half_diag = float(np.hypot(ctx.aspect, 1.0))
    t = np.clip(d / (p["radius"] * half_diag), 0.0, 1.0) ** p["falloff"]
    return _finish(ctx, mirror_repeat(t, p["repeat"]), p)


def _radial_params(rng: np.random.Generator) -> dict:
    return {
        "center": [rnd(rng.uniform(0.15, 0.85)), rnd(rng.uniform(0.15, 0.85))],
        "radius": rnd(rng.uniform(0.6, 1.3)),
        "ratio": rnd(rng.uniform(0.55, 1.0)),
        "angle": rnd(rng.uniform(0, 180), 1),
        "falloff": rnd(rng.uniform(0.7, 1.6)),
        "repeat": int(rng.choice([1, 1, 1, 2, 3])),
        "reverse": bool(rng.random() < 0.5),
        "interp": "spline",
    }


# --------------------------------------------------------------------------
# Conic
# --------------------------------------------------------------------------

def conic(ctx: RenderContext, p: dict) -> np.ndarray:
    """Angular gradient around a center.

    repeats: number of palette turns; twist: spiral twist (proportional to the
    distance); mirror: back-and-forth (otherwise the palette is closed on itself;
    seamless in both cases).
    """
    x, y = ctx.grid()
    cx, cy = frac_to_coords(*p["center"], ctx.width, ctx.height)
    dx, dy = x - cx, y - cy
    ang = np.arctan2(dy, dx) / (2 * np.pi)
    t = ang + p["offset"] / 360.0 + p["twist"] * np.sqrt(dx * dx + dy * dy)
    t = np.mod(t * p["repeats"], 1.0)
    if p["mirror"]:
        return _finish(ctx, 1.0 - np.abs(2.0 * t - 1.0), p)
    return _finish(ctx, t, p, cyclic=True)


def _conic_params(rng: np.random.Generator) -> dict:
    return {
        "center": [rnd(rng.uniform(0.2, 0.8)), rnd(rng.uniform(0.2, 0.8))],
        "offset": rnd(rng.uniform(0, 360), 1),
        "repeats": int(rng.choice([1, 1, 2, 3])),
        "twist": rnd(rng.uniform(-0.8, 0.8)) if rng.random() < 0.5 else 0.0,
        "mirror": bool(rng.random() < 0.5),
        "reverse": False,
        "interp": "spline",
    }


# --------------------------------------------------------------------------
# Multi-point (mesh)
# --------------------------------------------------------------------------

_MESH_MAX_DIM = 640  # the mesh is very smooth: render it small, then upscale


def _spread_points(rng: np.random.Generator, n: int, aspect: float) -> np.ndarray:
    """n points spread over a jittered grid covering the image.

    More even than a uniform draw: no clusters and no large gaps.
    Points may slightly overflow the edges.
    """
    gx = max(1, int(np.ceil(np.sqrt(n * aspect))))
    gy = max(1, int(np.ceil(n / gx)))
    cells = rng.permutation(gx * gy)[:n]
    cx, cy = cells % gx, cells // gx
    fx = (cx + rng.uniform(0.0, 1.0, n)) / gx
    fy = (cy + rng.uniform(0.0, 1.0, n)) / gy
    pts = np.stack([fx, fy], axis=1)
    return (pts - 0.5) * 1.15 + 0.5  # slight overflow beyond the edges


def mesh(ctx: RenderContext, p: dict) -> np.ndarray:
    """Free-form gradient from n colored points ("mesh gradient" style).

    Shepard interpolation: each pixel is the average of the point colors,
    weighted by 1 / d^power. Each point keeps its pure color in its
    neighborhood and transitions are continuous. Low power (≈2) -> very soft;
    high power (≈4+) -> more distinct areas. Blending happens in OKLab.
    """
    n = int(p["points"])
    rng = ctx.rng
    pts = _spread_points(rng, n, ctx.aspect)
    # Colors spread over the whole palette, in random order
    ts = (np.arange(n) + rng.uniform(0, 1, n)) / n
    cols = srgb_to_oklab(ctx.palette.sample(rng.permutation(ts), interp=p.get("interp", "spline")))

    # Low-resolution render, since the result is very smooth
    s = min(1.0, _MESH_MAX_DIM / max(ctx.width, ctx.height))
    lw, lh = max(2, round(ctx.width * s)), max(2, round(ctx.height * s))
    x, y = coord_grid(lw, lh)
    half_power = float(p["power"]) / 2.0

    acc = np.zeros((lh, lw, 3), dtype=np.float32)
    wsum = np.zeros((lh, lw), dtype=np.float32)
    for (fx, fy), col in zip(pts, cols):
        cx, cy = frac_to_coords(float(fx), float(fy), lw, lh)
        d2 = (x - cx) ** 2 + (y - cy) ** 2 + 1e-5  # ε: no division by zero
        w = d2**-half_power
        wsum += w
        acc += w[..., None] * col
    rgb = oklab_to_srgb(acc / wsum[..., None])

    if (lw, lh) != (ctx.width, ctx.height):
        rgb = np.clip(resize_field(rgb, ctx.width, ctx.height), 0.0, 1.0)
    return rgb


def _mesh_params(rng: np.random.Generator) -> dict:
    return {
        "points": int(rng.integers(4, 10)),
        "power": rnd(rng.uniform(2.5, 4.0)),
        "interp": "spline",
    }


# --------------------------------------------------------------------------
# Style declarations
# --------------------------------------------------------------------------

STYLES = [
    StyleSpec(
        "gradient.linear", linear, _linear_params,
        {"angle": 0.0, "repeat": 1, "reverse": False, "interp": "spline"},
        "Dégradé linéaire orienté",
    ),
    StyleSpec(
        "gradient.radial", radial, _radial_params,
        {"center": [0.5, 0.5], "radius": 1.0, "ratio": 1.0, "angle": 0.0,
         "falloff": 1.0, "repeat": 1, "reverse": False, "interp": "spline"},
        "Dégradé radial / elliptique",
    ),
    StyleSpec(
        "gradient.conic", conic, _conic_params,
        {"center": [0.5, 0.5], "offset": 0.0, "repeats": 1, "twist": 0.0,
         "mirror": False, "reverse": False, "interp": "spline"},
        "Dégradé conique, spirale optionnelle",
    ),
    StyleSpec(
        "gradient.mesh", mesh, _mesh_params,
        {"points": 6, "power": 3.0, "interp": "spline"},
        "Dégradé multi-points fondu (mesh)",
    ),
]
