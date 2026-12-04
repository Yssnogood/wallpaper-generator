"""Motifs géométriques : low-poly, hexagones, cercles concentriques, rayures, Truchet.

Toutes les tailles sont exprimées en fraction de la hauteur de l'image : un même
jeu de paramètres donne la même composition en aperçu et à pleine résolution.
Les bords sont anticrénelés analytiquement (couverture sur un pixel), sauf pour
le low-poly, qui est dessiné en suréchantillonnage 2x puis réduit.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from utils import aa_coverage, banded, coord_grid, frac_to_coords, pixel_width

from .base import RenderContext, StyleSpec, rnd
from .noise import make_perm, smooth_noise

_SQRT3 = float(np.sqrt(3.0))


def _direction_field(x, y, aspect: float, angle_deg: float) -> np.ndarray:
    """Dégradé linéaire [0,1] selon un angle, en coordonnées normalisées : sert
    à faire varier les couleurs des motifs d'un bord à l'autre de l'image."""
    a = np.deg2rad(angle_deg)
    dx, dy = float(np.cos(a)), float(np.sin(a))
    ext = abs(dx) * aspect + abs(dy)
    return np.clip((x * dx + y * dy) / (2 * ext) + 0.5, 0.0, 1.0)


def _dark_light(palette):
    lum = palette.colors @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return palette.colors[np.argmin(lum)], palette.colors[np.argmax(lum)]


# --------------------------------------------------------------------------
# Low-poly
# --------------------------------------------------------------------------

def lowpoly(ctx: RenderContext, p: dict) -> np.ndarray:
    """Triangulation d'une grille de sommets perturbée, facettes colorées et éclairées.

    Chaque cellule de la grille est coupée en deux triangles selon une diagonale
    aléatoire. La couleur suit un dégradé directionnel bruité, et un éclairage
    plat (normales de facettes dont les sommets ont une hauteur aléatoire) donne
    l'effet « cristal ». Le dessin passe par ImageDraw (une boucle sur les
    triangles, pas sur les pixels), en suréchantillonnage 2x pour l'anticrénelage.
    """
    rng = ctx.rng
    ss = 2
    W, H = ctx.width * ss, ctx.height * ss
    ny = max(1, int(p["cells"]))
    nx = max(1, round(ny * ctx.aspect))
    cw, ch = W / nx, H / ny

    # Sommets de la grille, perturbés (les sommets du bord glissent le long du bord)
    gx, gy = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
    jx = rng.uniform(-1, 1, gx.shape) * p["jitter"]
    jy = rng.uniform(-1, 1, gy.shape) * p["jitter"]
    jx[:, [0, -1]] = 0.0
    jy[[0, -1], :] = 0.0
    vx = (gx + jx) * cw
    vy = (gy + jy) * ch
    vz = rng.uniform(0, 1, gx.shape)  # « relief » pour l'éclairage

    # Deux triangles par cellule, diagonale tirée au hasard
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    i, j = i.ravel(), j.ravel()
    a, b, c, d = (j, i), (j, i + 1), (j + 1, i), (j + 1, i + 1)
    flip = rng.random(len(i)) < 0.5

    def stack(*corners):
        return np.stack([np.stack([vx[k], vy[k], vz[k]], -1) for k in corners], axis=1)

    t1 = np.where(flip[:, None, None], stack(a, b, c), stack(a, b, d))
    t2 = np.where(flip[:, None, None], stack(b, d, c), stack(a, d, c))
    tris = np.concatenate([t1, t2])  # (T, 3, 3) : x, y, z

    # Couleur : dégradé directionnel au barycentre + variation aléatoire
    cen = tris[:, :, :2].mean(axis=1)
    cxn = (cen[:, 0] / W * 2 - 1) * ctx.aspect
    cyn = cen[:, 1] / H * 2 - 1
    t = _direction_field(cxn, cyn, ctx.aspect, p["angle"])
    t = np.clip(t + rng.uniform(-1, 1, len(t)) * p["color_jitter"], 0, 1)
    cols = ctx.palette.sample(t)

    # Éclairage plat : normale de chaque facette, lumière venant du haut à gauche
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    e1[:, :2] /= ch
    e2[:, :2] /= ch
    e1[:, 2] *= p["relief"]
    e2[:, 2] *= p["relief"]
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    n *= np.sign(n[:, 2:3]) + (n[:, 2:3] == 0)  # normales tournées vers le spectateur
    light = np.array([-0.5, -0.6, 0.62])
    light /= np.linalg.norm(light)
    lam = n @ light
    shade = 1.0 + p["shading"] * (lam - lam.mean()) * 2.0
    cols = np.clip(cols * shade[:, None], 0, 1)

    # Dessin
    img = Image.new("RGB", (W, H), tuple(int(v * 255) for v in cols.mean(axis=0)))
    draw = ImageDraw.Draw(img)
    cols8 = (cols * 255 + 0.5).astype(np.uint8)
    for tri, col in zip(tris[:, :, :2].tolist(), map(tuple, cols8.tolist())):
        pts = [tuple(v) for v in tri]
        draw.polygon(pts, fill=col, outline=col)  # contour = pas d'interstice entre facettes
    img = img.resize((ctx.width, ctx.height), Image.BOX)
    return np.asarray(img, dtype=np.float32) / 255.0


def _lowpoly_params(rng):
    return {
        "cells": int(rng.integers(5, 18)),
        "jitter": rnd(rng.uniform(0.2, 0.45)),
        "angle": rnd(rng.uniform(0, 360), 1),
        "color_jitter": rnd(rng.uniform(0.03, 0.15)),
        "relief": rnd(rng.uniform(0.3, 1.2)),
        "shading": rnd(rng.uniform(0.1, 0.4)),
    }


# --------------------------------------------------------------------------
# Hexagones
# --------------------------------------------------------------------------

def hexagons(ctx: RenderContext, p: dict) -> np.ndarray:
    """Pavage hexagonal (sommets à plat), calculé par arrondi en coordonnées cubiques.

    size : rayon d'un hexagone (fraction de la hauteur) ; gap : épaisseur des joints
    (fraction du rayon) ; color_mode : « gradient », « random » ou « rings » (anneaux
    autour du centre) ; shading : assombrissement vers les bords de chaque cellule.
    """
    x, y = ctx.grid()
    x = np.broadcast_to(x, (ctx.height, ctx.width))
    y = np.broadcast_to(y, (ctx.height, ctx.width))
    R = p["size"] * 2.0  # coordonnées normalisées : la hauteur vaut 2

    # Pixel -> coordonnées axiales fractionnaires
    q = (2.0 / 3.0) * x / R
    r = (-x / 3.0 + (_SQRT3 / 3.0) * y) / R
    # Arrondi cubique : on corrige la composante dont l'arrondi a le plus dévié
    s = -q - r
    rq, rr, rs = np.rint(q), np.rint(r), np.rint(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    rq = np.where(fix_q, -rr - rs, rq)
    rr = np.where(fix_r, -rq - rs, rr)

    # Centre de la cellule et position locale
    hcx = R * 1.5 * rq
    hcy = R * _SQRT3 * (rr + rq / 2.0)
    lx, ly = np.abs(x - hcx), np.abs(y - hcy)
    # « Norme hexagonale » : 1 sur le bord, 0 au centre
    nh = np.maximum(ly, lx * (_SQRT3 / 2.0) + ly / 2.0) / (R * _SQRT3 / 2.0)

    # Valeur de couleur de chaque cellule
    qi, ri = rq.astype(np.int64), rr.astype(np.int64)
    qmin, rmin = int(qi.min()), int(ri.min())
    table = ctx.rng.random((int(qi.max()) - qmin + 1, int(ri.max()) - rmin + 1)).astype(np.float32)
    rnd_cell = table[qi - qmin, ri - rmin]
    mode = p["color_mode"]
    if mode == "random":
        t = rnd_cell
    elif mode == "rings":
        # Distance hexagonale (en nombre de cellules) à la cellule centrale
        dist = (np.abs(rq) + np.abs(rr) + np.abs(rq + rr)) / 2.0
        t = np.mod(dist / max(p["ring_period"], 1), 1.0)
        t = 1.0 - np.abs(2.0 * t - 1.0)
        t = np.clip(t + (rnd_cell - 0.5) * p["color_jitter"], 0, 1)
    else:
        t = _direction_field(hcx, hcy, ctx.aspect, p["angle"])
        t = np.clip(t + (rnd_cell - 0.5) * 2 * p["color_jitter"], 0, 1)
    col = ctx.palette.sample(t)
    if p["shading"] > 0:
        col = col * (1.0 - p["shading"] * nh * nh)[..., None]

    # Joints anticrénelés
    if p["gap"] > 0:
        dark, light = _dark_light(ctx.palette)
        gap_col = dark if p["gap_color"] == "dark" else light
        fw = 2.0 / ctx.height / (R * _SQRT3 / 2.0)  # taille d'un pixel en unités de nh
        cover = aa_coverage(nh - (1.0 - p["gap"]), fw)[..., None]
        col = gap_col + (col - gap_col) * cover
    return col


def _hex_params(rng):
    return {
        "size": rnd(rng.uniform(0.03, 0.12)),
        "gap": rnd(rng.uniform(0.0, 0.15)) if rng.random() < 0.7 else 0.0,
        "gap_color": str(rng.choice(["dark", "light"], p=[0.7, 0.3])),
        "color_mode": str(rng.choice(["gradient", "random", "rings"], p=[0.5, 0.25, 0.25])),
        "angle": rnd(rng.uniform(0, 360), 1),
        "color_jitter": rnd(rng.uniform(0.05, 0.3)),
        "ring_period": int(rng.integers(3, 12)),
        "shading": rnd(rng.uniform(0.0, 0.3)),
    }


# --------------------------------------------------------------------------
# Cercles concentriques
# --------------------------------------------------------------------------

def concentric(ctx: RenderContext, p: dict) -> np.ndarray:
    """Anneaux autour d'un ou plusieurs centres (le plus proche l'emporte),
    éventuellement déformés par du bruit.

    rings : nombre d'anneaux par demi-hauteur ; mode : « bands » (aplats nets) ou
    « smooth » (ondulation continue) ; colors : « cycle » (couleurs de la palette
    tour à tour) ou « ramp » (parcours aller-retour de la palette).
    """
    x, y = ctx.grid()
    rng = ctx.rng
    centers = [p["center"]] + [list(rng.uniform(0.1, 0.9, 2)) for _ in range(int(p["centers"]) - 1)]
    d = None
    for fx, fy in centers:
        cx, cy = frac_to_coords(float(fx), float(fy), ctx.width, ctx.height)
        di = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        d = di if d is None else np.minimum(d, di)
    g = d * p["rings"]
    if p["distortion"] > 0:
        nz = smooth_noise(ctx.width, ctx.height, make_perm(rng), scale=p["noise_scale"], octaves=3)
        g = g + nz * p["distortion"] * 2.0
    return _ring_colors(ctx, g, p)


def _ring_colors(ctx: RenderContext, g: np.ndarray, p: dict) -> np.ndarray:
    """Colorise un champ de bandes g selon p["mode"] et p["colors"] (partagé avec les rayures)."""
    pal = ctx.palette
    n = len(pal)
    if p["mode"] == "smooth":
        t = 0.5 - 0.5 * np.cos(2 * np.pi * g / 2.0)  # une bande claire, une sombre
        return pal.sample(t)
    if p["colors"] == "cycle":
        def color_of(k):
            return pal.colors[np.mod(k, n)]
    else:
        period = max(n - 1, 1)

        def color_of(k):
            m = np.mod(k, 2 * period)
            return pal.colors[np.where(m > period, 2 * period - m, m)]
    return banded(g, color_of)


def _concentric_params(rng):
    return {
        "center": [rnd(rng.uniform(0.15, 0.85)), rnd(rng.uniform(0.15, 0.85))],
        "centers": int(rng.choice([1, 1, 2, 3])),
        "rings": rnd(rng.uniform(3, 16)),
        "distortion": rnd(rng.uniform(0, 0.8)) if rng.random() < 0.6 else 0.0,
        "noise_scale": rnd(rng.uniform(0.8, 2.5)),
        "mode": str(rng.choice(["bands", "smooth"], p=[0.75, 0.25])),
        "colors": str(rng.choice(["ramp", "cycle"])),
    }


# --------------------------------------------------------------------------
# Rayures
# --------------------------------------------------------------------------

def stripes(ctx: RenderContext, p: dict) -> np.ndarray:
    """Rayures orientées, éventuellement ondulées et déformées par du bruit."""
    x, y = ctx.grid()
    a = np.deg2rad(p["angle"])
    ca, sa = float(np.cos(a)), float(np.sin(a))
    along = x * ca + y * sa  # axe perpendiculaire aux rayures
    across = -x * sa + y * ca  # axe le long des rayures
    count = p["count"]
    g = along * count / 2.0
    if p["wave_amp"] > 0:
        g = g + p["wave_amp"] * np.sin(across * p["wave_freq"] * np.pi)
    if p["distortion"] > 0:
        nz = smooth_noise(ctx.width, ctx.height, make_perm(ctx.rng), scale=1.5, octaves=3)
        g = g + nz * p["distortion"] * 2.0
    g = np.broadcast_to(g, (ctx.height, ctx.width))
    return _ring_colors(ctx, g, p)


def _stripes_params(rng):
    return {
        "angle": rnd(rng.uniform(0, 180), 1),
        "count": rnd(rng.uniform(4, 30)),
        "wave_amp": rnd(rng.uniform(0, 1.5)) if rng.random() < 0.5 else 0.0,
        "wave_freq": rnd(rng.uniform(0.5, 4.0)),
        "distortion": rnd(rng.uniform(0, 0.8)) if rng.random() < 0.4 else 0.0,
        "mode": str(rng.choice(["bands", "smooth"], p=[0.8, 0.2])),
        "colors": str(rng.choice(["ramp", "cycle"])),
    }


# --------------------------------------------------------------------------
# Truchet
# --------------------------------------------------------------------------

def truchet(ctx: RenderContext, p: dict) -> np.ndarray:
    """Pavage de Truchet : chaque tuile reçoit une orientation aléatoire.

    variant « arcs » (tuiles de Smith : deux quarts de cercle) ou « diagonal »
    (une diagonale par tuile, style « 10 PRINT »). Pour les arcs, les régions sont
    2-colorées : chaque région contient un sommet de la grille et prend la parité
    de ce sommet. Le résultat est cohérent sur tout le pavage.
    """
    x, y = ctx.grid()
    T = p["tile"] * 2.0
    u = (x + ctx.aspect) / T
    v = (y + 1.0) / T
    tx, ty = np.floor(u), np.floor(v)
    fx, fy = u - tx, v - ty
    txi = np.broadcast_to(tx.astype(np.int64), (ctx.height, ctx.width))
    tyi = np.broadcast_to(ty.astype(np.int64), (ctx.height, ctx.width))
    orient = ctx.rng.integers(0, 2, (int(tyi.max()) + 1, int(txi.max()) + 1))
    o = orient[tyi, txi]
    fxx = np.where(o == 1, 1.0 - fx, fx)  # on ramène les deux orientations à une seule
    fy = np.broadcast_to(fy, fxx.shape)
    px_tile = 2.0 / ctx.height / T  # taille d'un pixel en unités de tuile

    pal = ctx.palette
    base = _direction_field(x, y, ctx.aspect, p["angle"])
    base = np.broadcast_to(base, fxx.shape)
    dark, light = _dark_light(pal)
    half_w = p["line_width"] / 2.0

    if p["variant"] == "arcs":
        d1 = np.sqrt(fxx * fxx + fy * fy)
        d2 = np.sqrt((1 - fxx) ** 2 + (1 - fy) ** 2)
        line_dist = np.minimum(np.abs(d1 - 0.5), np.abs(d2 - 0.5))
        if p["fill"]:
            # Parité du sommet « découpé » par les arcs de cette tuile
            pc = ((txi + tyi + o) & 1).astype(np.float32)
            inside = aa_coverage(np.minimum(d1, d2) - 0.5, px_tile)  # 1 = dans un quart de disque
            val = inside * pc + (1 - inside) * (1 - pc)
            col_a = pal.sample(base * 0.45)
            col_b = pal.sample(0.55 + base * 0.45)
            img = col_a + (col_b - col_a) * val[..., None]
        else:
            img = np.broadcast_to(dark, fxx.shape + (3,)).copy()
    else:
        line_dist = np.abs(fxx - fy) / np.sqrt(2.0)  # distance à la diagonale
        img = pal.sample(base * 0.5) if p["fill"] else np.broadcast_to(dark, fxx.shape + (3,)).copy()

    if half_w > 0:
        cover = aa_coverage(line_dist - half_w, px_tile)[..., None]
        mode = p["line_color"]
        if mode == "palette" or (mode == "auto" and not p["fill"]):
            line = pal.sample(0.3 + base * 0.7)
        elif mode == "light":
            line = light
        else:
            line = dark
        img = img + (line - img) * cover
    return img


def _truchet_params(rng):
    fill = bool(rng.random() < 0.6)
    return {
        "tile": rnd(rng.uniform(0.04, 0.15)),
        "variant": str(rng.choice(["arcs", "diagonal"], p=[0.75, 0.25])),
        "line_width": rnd(rng.uniform(0.04, 0.2)) if not fill or rng.random() < 0.5 else 0.0,
        "fill": fill,
        "line_color": "auto",
        "angle": rnd(rng.uniform(0, 360), 1),
    }


# --------------------------------------------------------------------------
# Déclaration des styles
# --------------------------------------------------------------------------

_BAND_UI = {"mode": ("choice", ["bands", "smooth"]), "colors": ("choice", ["ramp", "cycle"])}

STYLES = [
    StyleSpec(
        "geometric.lowpoly", lowpoly, _lowpoly_params,
        {"cells": 10, "jitter": 0.35, "angle": 45.0, "color_jitter": 0.08,
         "relief": 0.8, "shading": 0.25},
        "Triangulation low-poly éclairée",
        {"cells": ("int", 2, 40), "jitter": ("float", 0.0, 0.49), "angle": ("float", 0.0, 360.0),
         "color_jitter": ("float", 0.0, 0.5), "relief": ("float", 0.0, 3.0),
         "shading": ("float", 0.0, 1.0)},
    ),
    StyleSpec(
        "geometric.hexagons", hexagons, _hex_params,
        {"size": 0.06, "gap": 0.08, "gap_color": "dark", "color_mode": "gradient",
         "angle": 45.0, "color_jitter": 0.15, "ring_period": 6, "shading": 0.1},
        "Pavage d'hexagones",
        {"size": ("float", 0.01, 0.4), "gap": ("float", 0.0, 0.5),
         "gap_color": ("choice", ["dark", "light"]),
         "color_mode": ("choice", ["gradient", "random", "rings"]),
         "angle": ("float", 0.0, 360.0), "color_jitter": ("float", 0.0, 1.0),
         "ring_period": ("int", 1, 20), "shading": ("float", 0.0, 1.0)},
    ),
    StyleSpec(
        "geometric.concentric", concentric, _concentric_params,
        {"center": [0.5, 0.5], "centers": 1, "rings": 8.0, "distortion": 0.0,
         "noise_scale": 1.5, "mode": "bands", "colors": "ramp"},
        "Cercles concentriques",
        {"center": ("point",), "centers": ("int", 1, 5), "rings": ("float", 1.0, 40.0),
         "distortion": ("float", 0.0, 2.0), "noise_scale": ("float", 0.3, 5.0), **_BAND_UI},
    ),
    StyleSpec(
        "geometric.stripes", stripes, _stripes_params,
        {"angle": 30.0, "count": 12.0, "wave_amp": 0.0, "wave_freq": 2.0,
         "distortion": 0.0, "mode": "bands", "colors": "ramp"},
        "Rayures, ondulées ou déformées",
        {"angle": ("float", 0.0, 180.0), "count": ("float", 1.0, 80.0),
         "wave_amp": ("float", 0.0, 3.0), "wave_freq": ("float", 0.1, 10.0),
         "distortion": ("float", 0.0, 2.0), **_BAND_UI},
    ),
    StyleSpec(
        "geometric.truchet", truchet, _truchet_params,
        {"tile": 0.08, "variant": "arcs", "line_width": 0.1, "fill": True,
         "line_color": "auto", "angle": 45.0},
        "Pavage de Truchet (arcs ou diagonales)",
        {"tile": ("float", 0.015, 0.4), "variant": ("choice", ["arcs", "diagonal"]),
         "line_width": ("float", 0.0, 0.5), "fill": ("bool",),
         "line_color": ("choice", ["auto", "dark", "light", "palette"]),
         "angle": ("float", 0.0, 360.0)},
    ),
]
