"""Post-processing: soft blur, vignette, grain, retro dithering.

All effects work on the float (H, W, 3) image in [0,1] and are vectorized.
Order of application: blur -> vignette -> grain -> dither (grain must stay
sharp; dithering comes last because it quantizes the final colors).

Strengths are resolution-independent, except grain: it is a per-pixel effect
by nature, so it looks stronger in a downscaled preview than in the export.
"""

from __future__ import annotations

import numpy as np

from PIL import Image

from utils import coord_grid, resize_field

# Default values (0 = effect disabled)
DEFAULTS = {
    "blur": 0.0,  # radius (standard deviation) in thousandths of the image height
    "vignette": 0.0,  # maximum darkening in the corners, 0..1
    "vignette_radius": 0.75,  # distance (0 = center, 1 = corner) where the vignette starts
    "vignette_softness": 0.45,  # width of the transition
    "grain": 0.0,  # noise standard deviation, as a fraction of full scale (0.03 = light)
    "grain_mono": True,  # monochrome (luminance) or colored grain
    "dither": "none",  # none | bayer | halftone
    "dither_levels": 4,  # Bayer: levels per channel (2 = 8 colors, very retro)
    "dither_size": 3.0,  # size of a dither "pixel" in thousandths of the height (halftone: ×3)
}
DITHER_MODES = ("none", "bayer", "halftone")


# --------------------------------------------------------------------------
# Blur
# --------------------------------------------------------------------------

def _box_rows(a: np.ndarray, r: int) -> np.ndarray:
    """Moving average of width 2r+1 along axis 1 (rows) of an (H, W, C) array.

    Computed with a cumulative sum: the cost does not depend on the radius. At the
    edges, the window is truncated and the average renormalized (no darkening).
    We work along rows, which are contiguous in memory: ~6x faster than a
    vertical cumulative sum.
    """
    n = a.shape[1]
    r = min(r, (n - 1) // 2)
    if r <= 0:
        return a
    c = np.empty((a.shape[0], n + 1) + a.shape[2:], dtype=np.float32)
    c[:, 0] = 0.0
    np.cumsum(a, axis=1, out=c[:, 1:])
    out = np.empty_like(a, dtype=np.float32)
    # Interior: full window
    mid = out[:, r : n - r]
    np.subtract(c[:, 2 * r + 1 :], c[:, : n - 2 * r], out=mid)
    mid *= np.float32(1.0 / (2 * r + 1))
    # Edges: truncated window
    for idx in (np.arange(r), np.arange(n - r, n)):
        hi = np.minimum(idx + r + 1, n)
        lo = np.maximum(idx - r, 0)
        cnt = (hi - lo).astype(np.float32).reshape((1, -1) + (1,) * (a.ndim - 2))
        out[:, idx] = (c[:, hi] - c[:, lo]) / cnt
    return out


def _gauss_box_radii(sigma: float, n: int = 3) -> list[int]:
    """Radii of n box blurs whose sequence approximates a Gaussian of std-dev sigma.

    Two neighboring odd widths (wl and wl+2) are mixed to hit the exact
    variance ("boxes for Gauss" method, I. Kutskir).
    """
    w_ideal = np.sqrt(12.0 * sigma * sigma / n + 1.0)
    wl = int(np.floor(w_ideal))
    if wl % 2 == 0:
        wl -= 1
    wl = max(wl, 1)
    m = round((12.0 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4))
    return [(wl - 1) // 2 if i < m else (wl + 1) // 2 for i in range(n)]


def _blur_full(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur approximated by 3 box blurs (central limit theorem), full resolution.

    Separable: the 3 horizontal passes first, then a single transpose so the
    3 vertical passes also run along contiguous rows.
    """
    radii = _gauss_box_radii(sigma_px)
    out = np.asarray(img, dtype=np.float32)
    for r in radii:
        out = _box_rows(out, r)
    out = np.ascontiguousarray(out.transpose(1, 0, 2))
    for r in radii:
        out = _box_rows(out, r)
    return np.ascontiguousarray(out.transpose(1, 0, 2))


# Variance (px², per axis) added by the 2x2 reduction followed by the bilinear
# upscale of the half-resolution path; measured on an impulse.
_HALF_RES_VAR = 0.9


def soft_blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Soft Gaussian blur with standard deviation sigma_px (in image pixels)."""
    if sigma_px < 0.3:
        return img
    h, w = img.shape[:2]
    if sigma_px < 2.0 or h < 4 or w < 4:
        return _blur_full(img, sigma_px)
    # Large blur: computed at half resolution (4x fewer pixels), then upscaled;
    # the result is smooth by nature, so the difference is invisible.
    a = np.asarray(img[: h // 2 * 2, : w // 2 * 2], dtype=np.float32)
    half = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * np.float32(0.25)
    sigma_half = float(np.sqrt(max(sigma_px**2 - _HALF_RES_VAR, 0.36) / 4.0))
    return resize_field(_blur_full(half, sigma_half), w, h, resample=Image.BILINEAR)


# --------------------------------------------------------------------------
# Vignette
# --------------------------------------------------------------------------

def vignette(img: np.ndarray, strength: float = 0.3, radius: float = 0.75,
             softness: float = 0.45) -> np.ndarray:
    """Darken the edges. The shape follows the image ratio (ellipse); the
    distance is 0 at the center and 1 in the corners."""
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
    """Film grain: Gaussian noise, stronger in the midtones (like real film)
    and attenuated in the blacks and whites."""
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    shape = (h, w, 1) if monochrome else (h, w, 3)
    n = rng.standard_normal(shape, dtype=np.float32) * np.float32(amount)
    lum = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    weight = (0.35 + 0.65 * (1.0 - np.abs(2.0 * lum - 1.0)))[..., None]
    return img + n * weight


# --------------------------------------------------------------------------
# Retro dithering
# --------------------------------------------------------------------------

def _bayer(n: int) -> np.ndarray:
    """n x n Bayer matrix (n power of 2), thresholds in (0, 1)."""
    m = np.zeros((1, 1), dtype=np.float32)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return ((m + 0.5) / m.size).astype(np.float32)


_BAYER8 = _bayer(8)


def bayer_dither(img: np.ndarray, levels: int = 4, block: int = 1) -> np.ndarray:
    """Ordered dithering (8x8 Bayer matrix), per channel, on "big pixels" of
    block x block: limited color count and crosshatch patterns of old screens."""
    h, w = img.shape[:2]
    levels = max(2, int(levels))
    block = max(1, int(block))
    small = img
    if block > 1:
        sw, sh = -(-w // block), -(-h // block)
        small = resize_field(img, sw, sh, resample=Image.BOX)
    sh, sw = small.shape[:2]
    thr = np.tile(_BAYER8, (-(-sh // 8), -(-sw // 8)))[:sh, :sw, None]
    q = np.floor(small * np.float32(levels - 1) + thr) / np.float32(levels - 1)
    if block > 1:
        q = np.repeat(np.repeat(q, block, axis=0), block, axis=1)[:h, :w]
    return q


def halftone(img: np.ndarray, cell: float) -> np.ndarray:
    """Halftone: on a 45° grid, one dot per cell whose area follows the darkness
    of the image; dots keep the local color (darkened), on a cream paper."""
    h, w = img.shape[:2]
    cell = max(3.0, float(cell))
    ys = np.arange(h, dtype=np.float32)[:, None] + 0.5
    xs = np.arange(w, dtype=np.float32)[None, :] + 0.5
    c, s = np.float32(np.sqrt(0.5)), np.float32(np.sqrt(0.5))
    u = (xs * c + ys * s) / cell  # rotated grid coordinates
    v = (-xs * s + ys * c) / cell
    cu, cv = np.floor(u) + 0.5, np.floor(v) + 0.5
    du, dv = u - cu, v - cv
    dist = np.sqrt(du * du + dv * dv) * cell  # distance to the cell center, in pixels
    # Color at the cell center: lookup into a downscaled image (average of the area)
    px = (cu * c - cv * s) * cell
    py = (cu * s + cv * c) * cell
    step = max(1, int(cell / 2))
    small = resize_field(img, -(-w // step), -(-h // step), resample=Image.BOX)
    iy = np.clip((py / step).astype(np.int64), 0, small.shape[0] - 1)
    ix = np.clip((px / step).astype(np.int64), 0, small.shape[1] - 1)
    col = small[iy, ix]
    lum = col @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    radius = np.sqrt(np.clip(1.0 - lum, 0.0, 1.0) / np.float32(np.pi)) * np.float32(cell * 1.08)
    cover = np.clip(radius - dist + 0.5, 0.0, 1.0)[..., None]
    paper = np.array([0.96, 0.94, 0.89], dtype=np.float32)
    ink = col * np.float32(0.8)
    return paper + (ink - paper) * cover


def dither(img: np.ndarray, mode: str, levels: int, size_px: float) -> np.ndarray:
    if mode == "none":
        return img
    if mode == "bayer":
        return bayer_dither(img, levels, max(1, round(size_px)))
    if mode == "halftone":
        return halftone(img, size_px * 3.0)
    raise ValueError(f"Dithering inconnu : {mode!r} (choix : {', '.join(DITHER_MODES)})")


# --------------------------------------------------------------------------
# Full chain
# --------------------------------------------------------------------------

def normalize_cfg(cfg: dict | None) -> dict:
    """Fill a partial configuration with the default values."""
    return {**DEFAULTS, **(cfg or {})}


def is_active(cfg: dict | None) -> bool:
    c = normalize_cfg(cfg)
    return c["blur"] > 0 or c["vignette"] > 0 or c["grain"] > 0 or c["dither"] != "none"


def apply_postfx(img: np.ndarray, cfg: dict | None, rng: np.random.Generator) -> np.ndarray:
    """Apply blur, vignette, grain, then dithering according to cfg; return an image in [0,1]."""
    c = normalize_cfg(cfg)
    if not is_active(c):
        return img
    h = img.shape[0]
    out = soft_blur(img, c["blur"] * h / 1000.0)
    out = vignette(out, c["vignette"], c["vignette_radius"], c["vignette_softness"])
    out = grain(out, rng, c["grain"], c["grain_mono"])
    out = np.clip(out, 0.0, 1.0)
    return dither(out, c["dither"], c["dither_levels"], c["dither_size"] * h / 1000.0)
