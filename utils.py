"""Shared helpers: coordinate grids, seeds, screen resolution, I/O.

Image convention across the project: ``np.ndarray`` of shape (H, W, 3),
dtype float32, sRGB values in [0, 1]. Conversion to uint8 only happens
on export (``to_uint8``).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_SIZE = (1920, 1080)
RECIPE_VERSION = 2  # 2: optional "palette_adjust", per-layer palettes, dithering


# --------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------

def coord_grid(w: int, h: int, *, centered: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized (x, y) coordinates at the center of each pixel.

    The aspect ratio is preserved: y spans [-1, 1] and x spans
    [-w/h, w/h] (when ``centered``), so shapes are never distorted.
    The arrays are "sparse": x has shape (1, W) and y has shape (H, 1).
    They broadcast to (H, W) without allocating two full grids.
    """
    aspect = w / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    if centered:
        xs = (xs * 2.0 - 1.0) * aspect
        ys = ys * 2.0 - 1.0
    else:
        xs = xs * aspect
    return xs[None, :], ys[:, None]


def frac_to_coords(fx: float, fy: float, w: int, h: int) -> tuple[float, float]:
    """Convert a position given as an image fraction ([0,1]², origin top-left)
    to the centered frame used by ``coord_grid``."""
    aspect = w / h
    return (fx * 2.0 - 1.0) * aspect, fy * 2.0 - 1.0


def pixel_width(g: np.ndarray) -> np.ndarray:
    """Change of g from one pixel to the next (≈ |∇g| in pixels), like GLSL's fwidth().

    Used for anti-aliasing: a transition spread over ``pixel_width`` is always
    about one pixel wide, whatever the resolution.
    """
    gx = np.empty_like(g)
    gy = np.empty_like(g)
    gx[:, :-1] = g[:, 1:] - g[:, :-1]
    gx[:, -1] = gx[:, -2]
    gy[:-1, :] = g[1:, :] - g[:-1, :]
    gy[-1, :] = gy[-2, :]
    return np.sqrt(gx * gx + gy * gy) + np.float32(1e-6)


def aa_coverage(signed_dist: np.ndarray, fw) -> np.ndarray:
    """Anti-aliased coverage of a shape: 1 inside (distance < 0), 0 outside,
    with a linear transition over one pixel (fw = size of a pixel)."""
    return np.clip(0.5 - signed_dist / fw, 0.0, 1.0)


def banded(g: np.ndarray, color_of, fw: np.ndarray | None = None) -> np.ndarray:
    """Color a field g as hard-edged bands (band k = [k, k+1)), anti-aliased.

    color_of(k: integer ndarray) -> (..., 3) color of each band.
    Near a boundary, the band color is blended with the next band's color over
    one pixel: crisp edges without staircase artifacts.
    """
    if fw is None:
        fw = pixel_width(g)
    k = np.floor(g)
    f = g - k
    a = np.clip((f - 1.0) / fw + 1.0, 0.0, 1.0)[..., None]
    ki = k.astype(np.int64)
    c0 = color_of(ki)
    c1 = color_of(ki + 1)
    return c0 + (c1 - c0) * a


def mirror_repeat(t: np.ndarray, n: float) -> np.ndarray:
    """Repeat a field t ∈ [0,1] n times, mirrored (0→1→0→…): no visible seam."""
    if n == 1:
        return t
    u = np.mod(t * n, 2.0)
    return 1.0 - np.abs(u - 1.0)


# --------------------------------------------------------------------------
# Reproducible randomness
# --------------------------------------------------------------------------

def make_rng(seed: int) -> np.random.Generator:
    """Deterministic numpy generator."""
    return np.random.default_rng(seed)


def child_seeds(seed: int, n: int) -> list[int]:
    """Derive n independent seeds from a master seed.

    Each subsystem (style choice, parameters, palette, rendering, post-fx)
    gets its own stream: changing one parameter does not shift the others' draws.
    """
    children = np.random.SeedSequence(seed).spawn(n)
    return [int(c.generate_state(1, dtype=np.uint32)[0]) for c in children]


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------

def parse_size(s: str) -> tuple[int, int]:
    """Parse a "WIDTHxHEIGHT" string (e.g. "2560x1440")."""
    m = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", s)
    if not m:
        raise ValueError(f"Taille invalide : {s!r} (attendu par ex. 2560x1440)")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 8 or h < 8:
        raise ValueError(f"Taille trop petite : {w}x{h}")
    return w, h


def detect_screen_size() -> tuple[int, int] | None:
    """Try to detect the primary screen resolution; return None on failure."""
    # Windows: native API, declaring the process DPI-aware to get real pixels
    if sys.platform == "win32":
        try:
            import ctypes

            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
            u32 = ctypes.windll.user32
            w, h = u32.GetSystemMetrics(0), u32.GetSystemMetrics(1)
            if w > 0 and h > 0:
                return int(w), int(h)
        except Exception:
            pass
    # Cross-platform fallback: tkinter (part of the standard library)
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        if w > 0 and h > 0:
            return int(w), int(h)
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------
# Resizing and conversion
# --------------------------------------------------------------------------

def resize_field(a: np.ndarray, w: int, h: int, *, resample=Image.BICUBIC) -> np.ndarray:
    """Resize a float field (H, W) or an image (H, W, C) with Pillow ("F" mode)."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a).resize((w, h), resample), dtype=np.float32)
    chans = [
        np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c])).resize((w, h), resample))
        for c in range(a.shape[2])
    ]
    return np.stack(chans, axis=-1).astype(np.float32)


def to_uint8(img: np.ndarray, *, dither: bool = True) -> np.ndarray:
    """Convert a float [0,1] image to uint8.

    Triangular ±1-level dithering removes visible banding in slow gradients.
    It uses a fixed seed, so it stays deterministic.
    """
    x = np.clip(img, 0.0, 1.0) * 255.0
    if dither:
        rng = np.random.default_rng(0)
        x += rng.random(x.shape, dtype=np.float32) - rng.random(x.shape, dtype=np.float32)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Saving / loading
# --------------------------------------------------------------------------

def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower() or "x"


def build_filename(recipe: dict) -> str:
    """Readable file name: style, palette, seed, size, plus a hash of the settings.

    Example: ``gradient-radial_ocean_s42_2560x1440_p3fa9c1`` (``_day`` / ``_night``
    is appended for those moods). The 6-character hash covers parameters,
    palette colors, palette variations and post-processing: it tells apart two
    images with the same seed but different settings. The full details are in
    the matching JSON.
    """
    # Lazy imports: both modules import utils
    import palettes
    import postfx

    w, h = recipe["size"]
    # Hash the effective settings (defaults filled in, neutral ones dropped): the UI,
    # which stores every setting, and the CLI, which stores only non-zero ones,
    # give the same name to the same image.
    adj = recipe.get("palette_adjust")
    fx = recipe.get("postfx")
    key = {
        "params": recipe["params"],
        "colors": recipe["palette"].get("colors"),
        "adjust": None if palettes.is_identity_adjust(adj) else palettes.normalize_adjust(adj),
        "postfx": postfx.normalize_cfg(fx) if postfx.is_active(fx) else None,
    }
    phash = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:6]
    pal = recipe["palette"]["name"]
    mood = (recipe.get("palette_adjust") or {}).get("mode", "normal")
    suffix = f"_{mood}" if mood in ("day", "night") else ""
    return f"{_slug(recipe['style'])}_{_slug(pal)}_s{recipe['seed']}_{w}x{h}_p{phash}{suffix}"


def save_output(img: np.ndarray, recipe: dict, out_dir: Path) -> Path:
    """Write the PNG image and its JSON recipe side by side. Return the PNG path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = build_filename(recipe)
    png = out_dir / f"{stem}.png"
    Image.fromarray(to_uint8(img)).save(png, compress_level=4)
    (out_dir / f"{stem}.json").write_text(
        json.dumps(recipe, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return png


def load_recipe(path: Path) -> dict:
    """Load a JSON recipe written by ``save_output``."""
    recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("seed", "size", "style", "params", "palette"):
        if key not in recipe:
            raise ValueError(f"Recette invalide : clé « {key} » manquante dans {path}")
    return recipe
