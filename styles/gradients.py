"""Dégradés : linéaire, radial, conique et multi-points (mesh).

Les trois premiers calculent un champ scalaire t ∈ [0,1], colorisé ensuite par
la palette. Le mesh mélange directement les couleurs en OKLab.
"""

from __future__ import annotations

import numpy as np

from palettes import oklab_to_srgb, srgb_to_oklab
from utils import coord_grid, frac_to_coords, mirror_repeat, resize_field

from .base import RenderContext, StyleSpec, rnd


def _finish(ctx: RenderContext, t: np.ndarray, p: dict, *, cyclic: bool = False) -> np.ndarray:
    """Applique l'inversion éventuelle puis colorise le champ t."""
    t = np.broadcast_to(t, (ctx.height, ctx.width))
    if p.get("reverse"):
        t = 1.0 - t
    return ctx.palette.sample(t, interp=p.get("interp", "spline"), cyclic=cyclic)


# --------------------------------------------------------------------------
# Linéaire
# --------------------------------------------------------------------------

def linear(ctx: RenderContext, p: dict) -> np.ndarray:
    """Dégradé selon une direction. angle en degrés : 0 = gauche→droite, 90 = haut→bas."""
    x, y = ctx.grid()
    a = np.deg2rad(p["angle"])
    dx, dy = float(np.cos(a)), float(np.sin(a))
    proj = x * dx + y * dy
    # Normalisation par la projection des quatre coins : t couvre exactement [0,1]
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
    """Dégradé depuis un centre, éventuellement elliptique et tourné.

    center : position en fraction d'image ; radius : relatif à la demi-diagonale ;
    ratio : aplatissement de l'ellipse ; falloff : courbe (exposant) de la transition.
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
# Conique
# --------------------------------------------------------------------------

def conic(ctx: RenderContext, p: dict) -> np.ndarray:
    """Dégradé angulaire autour d'un centre.

    repeats : nombre de tours de palette ; twist : torsion en spirale (proportionnelle
    à la distance) ; mirror : aller-retour (sinon palette refermée sur elle-même,
    sans couture dans les deux cas).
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
# Multi-points (mesh)
# --------------------------------------------------------------------------

_MESH_MAX_DIM = 640  # le mesh est très lisse : on le calcule petit puis on l'agrandit


def _spread_points(rng: np.random.Generator, n: int, aspect: float) -> np.ndarray:
    """n points répartis sur une grille perturbée (jittered grid) couvrant l'image.

    Plus homogène qu'un tirage uniforme : pas de grappes ni de grands vides.
    Les points peuvent déborder légèrement des bords.
    """
    gx = max(1, int(np.ceil(np.sqrt(n * aspect))))
    gy = max(1, int(np.ceil(n / gx)))
    cells = rng.permutation(gx * gy)[:n]
    cx, cy = cells % gx, cells // gx
    fx = (cx + rng.uniform(0.0, 1.0, n)) / gx
    fy = (cy + rng.uniform(0.0, 1.0, n)) / gy
    pts = np.stack([fx, fy], axis=1)
    return (pts - 0.5) * 1.15 + 0.5  # léger débord au-delà des bords


def mesh(ctx: RenderContext, p: dict) -> np.ndarray:
    """Dégradé libre à partir de n points colorés (façon « mesh gradient »).

    Interpolation de Shepard : chaque pixel est la moyenne des couleurs des points,
    pondérée par 1 / d^power. Chaque point garde sa couleur pure à son voisinage
    et les transitions sont continues. power faible (≈2) -> très fondu ;
    power élevé (≈4+) -> zones plus franches. Le mélange a lieu en OKLab.
    """
    n = int(p["points"])
    rng = ctx.rng
    pts = _spread_points(rng, n, ctx.aspect)
    # Couleurs bien réparties sur toute la palette, dans un ordre aléatoire
    ts = (np.arange(n) + rng.uniform(0, 1, n)) / n
    cols = srgb_to_oklab(ctx.palette.sample(rng.permutation(ts), interp=p.get("interp", "spline")))

    # Rendu basse résolution, le résultat étant très lisse
    s = min(1.0, _MESH_MAX_DIM / max(ctx.width, ctx.height))
    lw, lh = max(2, round(ctx.width * s)), max(2, round(ctx.height * s))
    x, y = coord_grid(lw, lh)
    half_power = float(p["power"]) / 2.0

    acc = np.zeros((lh, lw, 3), dtype=np.float32)
    wsum = np.zeros((lh, lw), dtype=np.float32)
    for (fx, fy), col in zip(pts, cols):
        cx, cy = frac_to_coords(float(fx), float(fy), lw, lh)
        d2 = (x - cx) ** 2 + (y - cy) ** 2 + 1e-5  # ε : pas de division par zéro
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
# Déclaration des styles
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
