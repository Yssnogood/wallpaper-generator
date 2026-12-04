"""Post-traitements : flou doux, vignette, grain.

Tous travaillent sur l'image float (H, W, 3) dans [0,1] et sont vectorisés.
Ordre d'application : flou -> vignette -> grain (le grain doit rester net).

Les intensités sont indépendantes de la résolution, sauf le grain : c'est un
effet au pixel par nature, donc plus visible en aperçu réduit qu'à l'export.
"""

from __future__ import annotations

import numpy as np

from PIL import Image

from utils import coord_grid, resize_field

# Valeurs par défaut (0 = effet désactivé)
DEFAULTS = {
    "blur": 0.0,  # rayon (écart-type) en millièmes de la hauteur de l'image
    "vignette": 0.0,  # assombrissement maximal dans les coins, 0..1
    "vignette_radius": 0.75,  # distance (0 = centre, 1 = coin) où la vignette commence
    "vignette_softness": 0.45,  # largeur de la transition
    "grain": 0.0,  # écart-type du bruit, en fraction de la pleine échelle (0.03 = léger)
    "grain_mono": True,  # grain monochrome (luminance) ou coloré
}


# --------------------------------------------------------------------------
# Flou
# --------------------------------------------------------------------------

def _box_rows(a: np.ndarray, r: int) -> np.ndarray:
    """Moyenne glissante de largeur 2r+1 le long de l'axe 1 (lignes) d'un tableau (H, W, C).

    Calcul par somme cumulée : le coût ne dépend pas du rayon. Sur les bords, la
    fenêtre est tronquée et la moyenne renormalisée (pas d'assombrissement).
    On travaille le long des lignes, contiguës en mémoire : c'est ~6x plus rapide
    qu'une somme cumulée verticale.
    """
    n = a.shape[1]
    r = min(r, (n - 1) // 2)
    if r <= 0:
        return a
    c = np.empty((a.shape[0], n + 1) + a.shape[2:], dtype=np.float32)
    c[:, 0] = 0.0
    np.cumsum(a, axis=1, out=c[:, 1:])
    out = np.empty_like(a, dtype=np.float32)
    # Intérieur : fenêtre complète
    mid = out[:, r : n - r]
    np.subtract(c[:, 2 * r + 1 :], c[:, : n - 2 * r], out=mid)
    mid *= np.float32(1.0 / (2 * r + 1))
    # Bords : fenêtre tronquée
    for idx in (np.arange(r), np.arange(n - r, n)):
        hi = np.minimum(idx + r + 1, n)
        lo = np.maximum(idx - r, 0)
        cnt = (hi - lo).astype(np.float32).reshape((1, -1) + (1,) * (a.ndim - 2))
        out[:, idx] = (c[:, hi] - c[:, lo]) / cnt
    return out


def _gauss_box_radii(sigma: float, n: int = 3) -> list[int]:
    """Rayons de n flous « boîte » dont l'enchaînement approche une gaussienne d'écart-type sigma.

    Deux largeurs impaires voisines (wl et wl+2) sont mélangées pour viser la
    variance exacte (méthode « boxes for Gauss », I. Kutskir).
    """
    w_ideal = np.sqrt(12.0 * sigma * sigma / n + 1.0)
    wl = int(np.floor(w_ideal))
    if wl % 2 == 0:
        wl -= 1
    wl = max(wl, 1)
    m = round((12.0 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4))
    return [(wl - 1) // 2 if i < m else (wl + 1) // 2 for i in range(n)]


def _blur_full(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Flou gaussien approché par 3 flous « boîte » (théorème central limite), pleine résolution.

    Séparable : les 3 passes horizontales, puis une seule transposition pour faire
    les 3 passes verticales le long de lignes contiguës.
    """
    radii = _gauss_box_radii(sigma_px)
    out = np.asarray(img, dtype=np.float32)
    for r in radii:
        out = _box_rows(out, r)
    out = np.ascontiguousarray(out.transpose(1, 0, 2))
    for r in radii:
        out = _box_rows(out, r)
    return np.ascontiguousarray(out.transpose(1, 0, 2))


# Variance (px², par axe) ajoutée par la réduction 2x2 puis l'agrandissement
# bilinéaire du chemin « mi-résolution » ; mesurée sur une impulsion.
_HALF_RES_VAR = 0.9


def soft_blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Flou gaussien doux d'écart-type sigma_px (en pixels de l'image)."""
    if sigma_px < 0.3:
        return img
    h, w = img.shape[:2]
    if sigma_px < 2.0 or h < 4 or w < 4:
        return _blur_full(img, sigma_px)
    # Flou large : calcul à mi-résolution (4x moins de pixels) puis agrandissement ;
    # le résultat étant lisse par nature, la différence est invisible.
    a = np.asarray(img[: h // 2 * 2, : w // 2 * 2], dtype=np.float32)
    half = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * np.float32(0.25)
    sigma_half = float(np.sqrt(max(sigma_px**2 - _HALF_RES_VAR, 0.36) / 4.0))
    return resize_field(_blur_full(half, sigma_half), w, h, resample=Image.BILINEAR)


# --------------------------------------------------------------------------
# Vignette
# --------------------------------------------------------------------------

def vignette(img: np.ndarray, strength: float = 0.3, radius: float = 0.75,
             softness: float = 0.45) -> np.ndarray:
    """Assombrit les bords. La forme suit le ratio de l'image (ellipse) ; la
    distance vaut 0 au centre et 1 dans les coins."""
    if strength <= 0:
        return img
    h, w = img.shape[:2]
    x, y = coord_grid(w, h)
    d = np.sqrt((x / (w / h)) ** 2 + y * y) / np.float32(np.sqrt(2.0))
    lo, hi = radius - softness / 2.0, radius + softness / 2.0
    m = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    m = m * m * (3.0 - 2.0 * m)
    return img * (1.0 - strength * m)[..., None]


# --------------------------------------------------------------------------
# Grain
# --------------------------------------------------------------------------

def grain(img: np.ndarray, rng: np.random.Generator, amount: float = 0.03,
          monochrome: bool = True) -> np.ndarray:
    """Grain photographique : bruit gaussien, plus marqué dans les tons moyens
    (comme un vrai film) et atténué dans les noirs et les blancs."""
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    shape = (h, w, 1) if monochrome else (h, w, 3)
    n = rng.standard_normal(shape, dtype=np.float32) * np.float32(amount)
    lum = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    weight = (0.35 + 0.65 * (1.0 - np.abs(2.0 * lum - 1.0)))[..., None]
    return img + n * weight


# --------------------------------------------------------------------------
# Chaîne complète
# --------------------------------------------------------------------------

def normalize_cfg(cfg: dict | None) -> dict:
    """Complète une configuration partielle avec les valeurs par défaut."""
    return {**DEFAULTS, **(cfg or {})}


def is_active(cfg: dict | None) -> bool:
    c = normalize_cfg(cfg)
    return c["blur"] > 0 or c["vignette"] > 0 or c["grain"] > 0


def apply_postfx(img: np.ndarray, cfg: dict | None, rng: np.random.Generator) -> np.ndarray:
    """Applique flou, vignette puis grain selon cfg ; renvoie une image dans [0,1]."""
    c = normalize_cfg(cfg)
    if not is_active(c):
        return img
    h = img.shape[0]
    out = soft_blur(img, c["blur"] * h / 1000.0)
    out = vignette(out, c["vignette"], c["vignette_radius"], c["vignette_softness"])
    out = grain(out, rng, c["grain"], c["grain_mono"])
    return np.clip(out, 0.0, 1.0)
