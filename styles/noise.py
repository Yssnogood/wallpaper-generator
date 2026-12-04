"""Bruit de Perlin maison (vectorisé numpy) et styles dérivés.

- ``perlin2d`` : bruit de gradient classique (Ken Perlin, 2002), évalué sur des
  tableaux entiers de coordonnées, sans aucune boucle par pixel.
- ``fbm`` : somme de plusieurs octaves (fractional Brownian motion), avec
  variantes « ridged » (crêtes) et « turbulence ».
- ``domain_warp`` : déformation du domaine façon Inigo Quilez, f(p + k·fbm(p + k·fbm(p))).

Pour tenir le budget de temps, les champs de bruit sont calculés à une résolution
réduite (``render_scale``) puis agrandis en bicubique. Comme le bruit est lisse,
la différence est invisible. Les éléments nets (courbes de niveau) sont ensuite
calculés à pleine résolution sur le champ agrandi.
"""

from __future__ import annotations

import numpy as np

from utils import banded, coord_grid, pixel_width, resize_field

from .base import RenderContext, StyleSpec, rnd

# 16 directions de gradient régulièrement réparties sur le cercle
_ANG = np.arange(16, dtype=np.float32) * np.float32(2 * np.pi / 16)
_GX = np.cos(_ANG).astype(np.float32)
_GY = np.sin(_ANG).astype(np.float32)

# Rotation appliquée entre deux octaves : casse l'alignement sur la grille
_ROT_C, _ROT_S = float(np.cos(0.62)), float(np.sin(0.62))


# --------------------------------------------------------------------------
# Primitives de bruit
# --------------------------------------------------------------------------

def make_perm(rng: np.random.Generator) -> np.ndarray:
    """Table de permutation (256 entrées, dupliquée à 512) : elle définit « quel » bruit on obtient."""
    p = rng.permutation(256).astype(np.int32)
    return np.concatenate([p, p])


def _fade(t: np.ndarray) -> np.ndarray:
    """Courbe 6t⁵ − 15t⁴ + 10t³ : dérivées première et seconde nulles aux bords."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin2d(x: np.ndarray, y: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Bruit de Perlin 2D, valeurs ≈ dans [-1, 1]. x et y : tableaux diffusables (broadcast).

    Optimisation : les composantes de gradient sont précalculées pour chaque entrée
    de la table (gx[i] = GX[perm[i] & 15]). Le hachage d'un coin donne alors
    directement son gradient, ce qui économise des indexations par pixel.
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

    # Hachage des coins : a -> (x, y), b -> (x+1, y) ; +1 -> ligne y+1 (table doublée : pas de modulo)
    a = perm[xi] + yi
    b = perm[xi + 1] + yi

    # Produit scalaire gradient · vecteur (coin -> point)
    fx1 = fx - 1.0
    fy1 = fy - 1.0
    n00 = gxt[a] * fx + gyt[a] * fy
    n10 = gxt[b] * fx1 + gyt[b] * fy
    a += 1
    b += 1
    n01 = gxt[a] * fx + gyt[a] * fy1
    n11 = gxt[b] * fx1 + gyt[b] * fy1

    # Interpolation lissée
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
    """Somme d'octaves de Perlin, normalisée par la somme des amplitudes.

    kind : « fbm » (nuageux, ≈ [-1,1]) ; « ridged » (crêtes fines, [0,1]) ;
    « turbulence » (|bruit|, plis arrondis, [0,1]).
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
        # Octave suivante : fréquence plus haute, coordonnées tournées et décalées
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
    """Déforme les coordonnées par du bruit, éventuellement de façon récursive.

    Itération 1 : q = (fbm(p + a), fbm(p + b)), puis p' = p + strength·q.
    Itération 2 : on recommence à partir de p'.
    Renvoie les coordonnées déformées.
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
# Aides de rendu
# --------------------------------------------------------------------------

_MIN_WORK_DIM = 640  # plancher de largeur de calcul : l'aperçu reste correct et rapide


def work_size(ctx: RenderContext, render_scale: float) -> tuple[int, int]:
    """Taille de calcul réduite, sans descendre sous _MIN_WORK_DIM de large."""
    s = float(np.clip(render_scale, 0.1, 1.0))
    lw = min(ctx.width, max(round(ctx.width * s), _MIN_WORK_DIM))
    lh = max(2, round(lw * ctx.height / ctx.width))
    return lw, lh


def upscale(field: np.ndarray, ctx: RenderContext) -> np.ndarray:
    if field.shape[:2] == (ctx.height, ctx.width):
        return field
    return resize_field(field, ctx.width, ctx.height)


def normalize(f: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    """Ramène un champ dans [0,1] par percentiles (robuste aux valeurs extrêmes).

    Les percentiles sont estimés sur un sous-échantillon : c'est bien plus rapide.
    """
    sub = f[::4, ::4]
    lo, hi = np.percentile(sub, [lo_pct, hi_pct])
    return np.clip((f - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def apply_contrast(t: np.ndarray, contrast: float) -> np.ndarray:
    """Contraste autour de 0.5 (1 = neutre), en courbe en S douce."""
    if contrast == 1.0:
        return t
    c = np.clip(0.5 + (t - 0.5) * contrast, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c) if contrast > 1.0 else c


def smooth_noise(w: int, h: int, perm: np.ndarray, *, scale: float, octaves: int = 3,
                 max_dim: int = 512) -> np.ndarray:
    """Champ de bruit basse fréquence (≈ [-1,1]) à la taille (h, w), calculé en petit.

    Utilisé pour déformer légèrement les motifs géométriques.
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
    """fBm simple colorisé par la palette."""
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
    """Domain warping : volutes organiques, fumée, marbrures fluides."""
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
    """Courbes de niveau (carte topographique) sur un champ fBm éventuellement déformé.

    fill : « bands » (aplats par niveau), « smooth » (dégradé continu), « none » (fond uni).
    line_width : épaisseur des traits en fraction de la hauteur de l'image.
    """
    perm = make_perm(ctx.rng)
    lw, lh = work_size(ctx, p["render_scale"])
    x, y = coord_grid(lw, lh)
    x, y = x * p["scale"], y * p["scale"]
    if p["warp"] > 0:
        x, y = domain_warp(x, y, perm, strength=p["warp"], iterations=1, octaves=3)
    f = upscale(fbm(x, y, perm, octaves=p["octaves"]), ctx)
    # Normalisation par le vrai min/max, sans écrêtage : un plateau écrêté tomberait
    # pile sur un niveau entier et serait entièrement peint comme un trait.
    lo, hi = float(f.min()), float(f.max())
    f = (f - lo) / max(hi - lo, 1e-6)

    levels = int(p["levels"])
    g = f * levels
    fw = pixel_width(g)
    pal = ctx.palette
    colors = pal.colors
    lum = colors @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    dark, light = colors[np.argmin(lum)], colors[np.argmax(lum)]

    # Remplissage
    if p["fill"] == "bands":
        img = _banded_levels(pal, g, levels, fw)
    elif p["fill"] == "smooth":
        img = pal.sample(f)
    else:
        img = np.broadcast_to(dark, (ctx.height, ctx.width, 3)).copy()

    # Traits : distance (en pixels) au niveau entier le plus proche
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
    """Aplats par niveau : la bande k prend la couleur k/levels de la palette."""
    return banded(g, lambda k: pal.sample(np.clip(k, 0, levels) / max(levels, 1)), fw)


def render_marble(ctx: RenderContext, p: dict) -> np.ndarray:
    """Marbre : sinusoïde perturbée par une turbulence -> veines sinueuses."""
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
    """Nuages : ciel dégradé (moitié sombre de la palette) + masses nuageuses (moitié claire)."""
    perm = make_perm(ctx.rng)
    lw, lh = work_size(ctx, p["render_scale"])
    x, y = coord_grid(lw, lh)
    # Étirement horizontal : nuages plus réalistes
    f = fbm(x * p["scale"] / p["stretch"], y * p["scale"], perm, octaves=p["octaves"], gain=0.55)
    f = normalize(upscale(f, ctx))
    lo, hi = p["coverage"] - p["softness"], p["coverage"] + p["softness"]
    dens = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    dens = dens * dens * (3.0 - 2.0 * dens)

    _, yy = coord_grid(ctx.width, ctx.height)
    sky_t = np.broadcast_to((yy + 1.0) * 0.5, (ctx.height, ctx.width))  # haut -> bas
    if not p["sky_dark_top"]:
        sky_t = 1.0 - sky_t
    sky = ctx.palette.sample(sky_t * 0.5)
    cloud = ctx.palette.sample(0.55 + 0.45 * f)
    return sky + (cloud - sky) * (dens * p["opacity"])[..., None]


# --------------------------------------------------------------------------
# Paramètres aléatoires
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
        "render_scale": 0.4,  # le plus coûteux des styles ; volutes lisses, perte invisible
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
]
