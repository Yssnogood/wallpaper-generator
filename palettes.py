"""Color palettes: OKLab/OKLCH space, harmonies, presets, extraction.

All interpolation happens in OKLab, a perceptually uniform space: gradients
stay bright and even, without the muddy gray you get when mixing sRGB values
directly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LUT_SIZE = 4096  # resolution of the precomputed color table

# --------------------------------------------------------------------------
# sRGB <-> OKLab conversions (Björn Ottosson, 2020)
# --------------------------------------------------------------------------

_M_RGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float32,
)
_M_LMS_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
)
_M_LAB_TO_LMS = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float32,
)
_M_LMS_TO_RGB = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=np.float32,
)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) sRGB [0,1] -> (..., 3) OKLab."""
    lms = srgb_to_linear(rgb) @ _M_RGB_TO_LMS.T
    return np.cbrt(lms) @ _M_LMS_TO_LAB.T


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    """(..., 3) OKLab -> (..., 3) linear sRGB, unbounded (useful for gamut tests)."""
    lms_ = np.asarray(lab, dtype=np.float32) @ _M_LAB_TO_LMS.T
    return (lms_**3) @ _M_LMS_TO_RGB.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """(..., 3) OKLab -> (..., 3) sRGB [0,1] (out-of-gamut values are clipped)."""
    return np.clip(linear_to_srgb(oklab_to_linear(lab)), 0.0, 1.0).astype(np.float32)


def oklch_to_srgb(l, c, h_deg) -> np.ndarray:
    """OKLCH -> sRGB with gamut mapping: chroma is reduced by bisection until
    the color is displayable (hue and lightness are preserved)."""
    l, c, h = np.broadcast_arrays(*(np.asarray(v, dtype=np.float32) for v in (l, c, h_deg)))
    hr = np.deg2rad(h)

    def lab_for(scale):
        cc = c * scale
        return np.stack([l, cc * np.cos(hr), cc * np.sin(hr)], axis=-1)

    def in_gamut(scale):
        rgb = oklab_to_linear(lab_for(scale))
        return np.all((rgb >= -1e-4) & (rgb <= 1 + 1e-4), axis=-1)

    lo = np.zeros_like(l)
    hi = np.ones_like(l)
    for _ in range(20):
        mid = (lo + hi) / 2
        ok = in_gamut(mid)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    scale = np.where(in_gamut(np.ones_like(l)), 1.0, lo)
    return oklab_to_srgb(lab_for(scale))


def hex_to_rgb(s: str) -> tuple[float, float, float]:
    s = s.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Couleur hexadécimale invalide : #{s}")
    return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def rgb_to_hex(rgb) -> str:
    r, g, b = (int(round(float(np.clip(v, 0, 1)) * 255)) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


# --------------------------------------------------------------------------
# Building the color table (LUT)
# --------------------------------------------------------------------------

INTERP_MODES = ("spline", "linear", "smooth")


def _build_lut(stops_lab: np.ndarray, n: int, interp: str, cyclic: bool) -> np.ndarray:
    """Interpolate the key colors (in OKLab) over n evenly spaced samples.

    - ``linear``: straight segments (small visible kinks at the keys)
    - ``smooth``: smoothstep easing between keys (pauses on each key)
    - ``spline``: Catmull-Rom, a continuous and differentiable curve, the softest
    ``cyclic`` closes the palette (last color -> first), for conic gradients.
    """
    k = len(stops_lab)
    if k == 1:
        return np.repeat(stops_lab, n, axis=0)
    segs = k if cyclic else k - 1
    u = np.linspace(0.0, 1.0, n, endpoint=not cyclic, dtype=np.float32) * segs
    i = np.minimum(np.floor(u).astype(np.int64), segs - 1)
    f = (u - i)[:, None]

    def p(idx):
        idx = idx % k if cyclic else np.clip(idx, 0, k - 1)
        return stops_lab[idx]

    p1, p2 = p(i), p(i + 1)
    if interp == "linear":
        return p1 + (p2 - p1) * f
    if interp == "smooth":
        f = f * f * (3.0 - 2.0 * f)
        return p1 + (p2 - p1) * f
    if interp == "spline":
        p0, p3 = p(i - 1), p(i + 2)
        f2, f3 = f * f, f * f * f
        return 0.5 * (
            2.0 * p1
            + (p2 - p0) * f
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
            + (3.0 * p1 - p0 - 3.0 * p2 + p3) * f3
        )
    raise ValueError(f"Interpolation inconnue : {interp!r} (choix : {', '.join(INTERP_MODES)})")


# --------------------------------------------------------------------------
# Palette class
# --------------------------------------------------------------------------

@dataclass(eq=False)
class Palette:
    """Ordered sequence of sRGB key colors, sampleable as a continuous ramp."""

    name: str
    colors: np.ndarray  # (N, 3) float32, sRGB [0,1]
    _luts: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.colors = np.asarray(self.colors, dtype=np.float32).reshape(-1, 3)
        if len(self.colors) == 0:
            raise ValueError("Une palette doit contenir au moins une couleur")

    def __len__(self) -> int:
        return len(self.colors)

    def lut(self, interp: str = "spline", cyclic: bool = False) -> np.ndarray:
        """(LUT_SIZE, 3) sRGB table, computed once per combination of options."""
        key = (interp, cyclic)
        if key not in self._luts:
            lab = srgb_to_oklab(self.colors)
            self._luts[key] = oklab_to_srgb(_build_lut(lab, LUT_SIZE, interp, cyclic))
        return self._luts[key]

    def sample(self, t: np.ndarray, *, interp: str = "spline", cyclic: bool = False) -> np.ndarray:
        """Color a scalar field t (any shape) -> (..., 3) sRGB.

        Outside cyclic mode, t is clamped to [0,1]. In cyclic mode, t is taken
        modulo 1. Going through a precomputed table makes this almost free,
        even on 4 million pixels.
        """
        lut = self.lut(interp, cyclic)
        t = np.asarray(t, dtype=np.float32)
        if cyclic:
            idx = (np.mod(t, 1.0) * LUT_SIZE).astype(np.int32) % LUT_SIZE
        else:
            idx = np.rint(np.clip(t, 0.0, 1.0) * (LUT_SIZE - 1)).astype(np.int32)
        return lut[idx]

    def reversed(self) -> "Palette":
        return Palette(self.name, self.colors[::-1].copy())

    def to_dict(self) -> dict:
        return {"name": self.name, "colors": [rgb_to_hex(c) for c in self.colors]}

    @classmethod
    def from_dict(cls, d: dict) -> "Palette":
        return cls(d["name"], [hex_to_rgb(c) for c in d["colors"]])

    @classmethod
    def from_hex(cls, name: str, hexes: list[str]) -> "Palette":
        return cls(name, [hex_to_rgb(h) for h in hexes])


# --------------------------------------------------------------------------
# Preset palettes (ordered from darkest to lightest where possible)
# --------------------------------------------------------------------------

PRESETS: dict[str, list[str]] = {
    "sunset": ["#1b0b3a", "#5b1a5e", "#b8336a", "#f26b5b", "#ffb36b", "#ffe5a3"],
    "ocean": ["#03045e", "#023e8a", "#0077b6", "#00b4d8", "#90e0ef", "#caf0f8"],
    "forest": ["#0b1f12", "#1f4d2b", "#3f7d3a", "#7fa653", "#c4d58a", "#eef0c8"],
    "neon": ["#0d0221", "#3a0ca3", "#7b2ff7", "#ff00a0", "#00f0ff", "#f9f871"],
    "pastel": ["#b8c0ff", "#c8b6ff", "#e7c6ff", "#ffd6e0", "#ffefb5", "#c1f0d1"],
    "desert": ["#3d1f14", "#7a3b1d", "#c26a32", "#e3a35c", "#f2d4a0", "#fbf0dc"],
    "aurora": ["#020b1a", "#0b3d4f", "#13806b", "#3ee59a", "#a6ff8f", "#e9ffe0"],
    "ember": ["#0a0000", "#3b0303", "#8a1508", "#d9480f", "#ff9b2e", "#ffe08a"],
    "midnight": ["#05060f", "#11143a", "#272a6b", "#4b4aa8", "#8c86e0", "#d6d3ff"],
    "mono": ["#0e0e10", "#2b2b30", "#55555c", "#8e8e96", "#c8c8ce", "#f4f4f6"],
}


def preset(name: str) -> Palette:
    """Named palette: a preset, or a palette saved by the user."""
    if name in PRESETS:
        return Palette.from_hex(name, PRESETS[name])
    user = load_user_palettes()
    if name in user:
        return Palette.from_hex(name, user[name])
    raise KeyError(f"Palette inconnue : {name!r} (choix : {', '.join(palette_names())})")


# --------------------------------------------------------------------------
# User palettes (saved by name in a JSON file, usable from the CLI and the UI)
# --------------------------------------------------------------------------

USER_PALETTES_PATH = Path(__file__).resolve().with_name("user_palettes.json")
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
_RESERVED = {"random", "custom", "image"}


def load_user_palettes(path: Path | None = None) -> dict[str, list[str]]:
    """{name: [hex, …]} read from user_palettes.json (empty if the file is missing)."""
    path = path or USER_PALETTES_PATH
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(k): [str(c) for c in v] for k, v in data.items() if isinstance(v, list) and v}


def _write_user_palettes(data: dict, path: Path | None = None) -> None:
    path = path or USER_PALETTES_PATH
    path.write_text(json.dumps(dict(sorted(data.items())), indent=2), encoding="utf-8")


def validate_palette_name(name: str) -> str:
    name = name.strip()
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"Nom de palette invalide : {name!r} "
                         "(lettres, chiffres, - et _ ; 40 caractères max)")
    if name in PRESETS or name in SCHEMES or name in _RESERVED:
        raise ValueError(f"{name!r} est un nom réservé (preset ou schéma)")
    return name


def save_user_palette(name: str, hexes: list[str], path: Path | None = None) -> str:
    """Save (or overwrite) a named palette. Return the normalized name."""
    name = validate_palette_name(name)
    colors = [rgb_to_hex(hex_to_rgb(h)) for h in hexes]  # validates and normalizes
    if not colors:
        raise ValueError("Une palette doit contenir au moins une couleur")
    data = load_user_palettes(path)
    data[name] = colors
    _write_user_palettes(data, path)
    return name


def delete_user_palette(name: str, path: Path | None = None) -> bool:
    data = load_user_palettes(path)
    if name not in data:
        return False
    del data[name]
    _write_user_palettes(data, path)
    return True


def palette_names() -> list[str]:
    """Every named palette: user palettes first, then presets."""
    user = [n for n in load_user_palettes() if n not in PRESETS]
    return user + list(PRESETS)


# --------------------------------------------------------------------------
# Variations (OKLCH): hue shift, saturation, lightness, day / night mood
# --------------------------------------------------------------------------

MOODS = ("normal", "day", "night")
ADJUST_DEFAULTS = {"hue": 0.0, "chroma": 1.0, "lightness": 0.0, "mode": "normal"}


def normalize_adjust(adj: dict | None) -> dict:
    return {**ADJUST_DEFAULTS, **(adj or {})}


def is_identity_adjust(adj: dict | None) -> bool:
    a = normalize_adjust(adj)
    return (a["hue"] % 360.0 == 0.0 and a["chroma"] == 1.0 and a["lightness"] == 0.0
            and a["mode"] == "normal")


def adjust_palette(pal: Palette, adj: dict | None) -> Palette:
    """Variation of a palette in OKLCH.

    - hue: rotation of every hue, in degrees
    - chroma: saturation factor (0 = grays, 1 = unchanged, 2 = twice as vivid)
    - lightness: added to OKLab L (−0.3 = darker, +0.3 = lighter)
    - mode: "day" squeezes lightness into a light range, "night" into a dark one,
      keeping the order of the colors: the same image, in a light and a dark version.
    The neutral setting returns the palette unchanged (old recipes stay identical).
    """
    a = normalize_adjust(adj)
    if is_identity_adjust(a):
        return pal
    if a["mode"] not in MOODS:
        raise ValueError(f"Ambiance inconnue : {a['mode']!r} (choix : {', '.join(MOODS)})")
    lab = srgb_to_oklab(pal.colors)
    l = lab[:, 0]
    c = np.hypot(lab[:, 1], lab[:, 2]) * np.float32(max(float(a["chroma"]), 0.0))
    h = np.rad2deg(np.arctan2(lab[:, 2], lab[:, 1])) + np.float32(a["hue"])
    l = np.clip(l + np.float32(a["lightness"]), 0.0, 1.0)
    if a["mode"] == "night":
        l = 0.07 + 0.5 * l**1.15
        c = c * 0.85
    elif a["mode"] == "day":
        l = 0.55 + 0.42 * l**0.85
        c = c * 0.8
    return Palette(pal.name, oklch_to_srgb(l, c, np.mod(h, 360.0)))


def reorder_palette(pal: Palette, order: str, rng: np.random.Generator | None = None) -> Palette:
    """order: "normal", "reversed" or "shuffled" (rng required)."""
    if order == "normal":
        return pal
    if order == "reversed":
        return pal.reversed()
    if order == "shuffled":
        rng = rng or np.random.default_rng()
        return Palette(pal.name, pal.colors[rng.permutation(len(pal))])
    raise ValueError(f"Ordre inconnu : {order!r} (choix : normal, reversed, shuffled)")


# --------------------------------------------------------------------------
# Generated harmonious palettes (OKLCH)
# --------------------------------------------------------------------------

# Hue offsets (in degrees) of each scheme relative to the base hue
SCHEMES: dict[str, list[float]] = {
    "complementary": [0.0, 180.0],
    "analogous": [-30.0, -15.0, 0.0, 15.0, 30.0],
    "triadic": [0.0, 120.0, 240.0],
    "split": [0.0, 150.0, 210.0],
    "tetradic": [0.0, 90.0, 180.0, 270.0],
    "monochrome": [0.0],
}


def harmonious(
    scheme: str,
    rng: np.random.Generator,
    *,
    n: int = 5,
    base_hue: float | None = None,
) -> Palette:
    """Generate a harmonious palette in OKLCH.

    Hues follow the chosen scheme (color wheel), in contiguous blocks.
    Lightness increases steadily from dark to light, which makes for readable
    gradients. Chroma decreases at the lightness extremes, as with natural
    colors.
    """
    if scheme not in SCHEMES:
        raise KeyError(f"Schéma inconnu : {scheme!r} (choix : {', '.join(SCHEMES)})")
    offsets = SCHEMES[scheme]
    base = float(rng.uniform(0, 360)) if base_hue is None else float(base_hue)
    n = max(n, len(offsets) if scheme != "analogous" else 2)

    # Spread the scheme's hues in contiguous blocks over the n colors
    blocks = np.array_split(np.arange(n), min(len(offsets), n))
    hues = np.empty(n, dtype=np.float32)
    for off, idx in zip(offsets, blocks):
        hues[idx] = base + off
    hues += rng.uniform(-6, 6, n) if scheme != "monochrome" else rng.uniform(-10, 10, n)

    l_lo, l_hi = rng.uniform(0.18, 0.32), rng.uniform(0.85, 0.95)
    lights = np.linspace(l_lo, l_hi, n) + rng.uniform(-0.02, 0.02, n)
    chroma0 = rng.uniform(0.08, 0.17)
    chromas = chroma0 * (1.0 - 0.9 * np.abs(lights - 0.62))

    rgb = oklch_to_srgb(lights, chromas, np.mod(hues, 360.0))
    return Palette(f"{scheme}-{int(base) % 360}", rgb)


# --------------------------------------------------------------------------
# Extraction from an image (k-means in OKLab)
# --------------------------------------------------------------------------

def from_image(path: Path | str, n: int = 5, *, seed: int = 0) -> Palette:
    """Extract n dominant colors from an image with k-means (k-means++ init).

    The image is downscaled to about 160 px so the computation is instant.
    Colors are sorted by lightness.
    """
    from PIL import Image

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image introuvable : {path}")
    img = Image.open(path).convert("RGB")
    img.thumbnail((160, 160))
    px = np.asarray(img, dtype=np.float32).reshape(-1, 3) / 255.0
    lab = srgb_to_oklab(px)
    rng = np.random.default_rng(seed)

    # k-means++ initialization: centers far from one another
    centers = [lab[rng.integers(len(lab))]]
    for _ in range(1, n):
        d2 = np.min(((lab[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        total = d2.sum()
        pick = rng.choice(len(lab), p=d2 / total) if total > 0 else rng.integers(len(lab))
        centers.append(lab[pick])
    c = np.array(centers, dtype=np.float32)

    # Lloyd iterations, vectorized over all pixels
    for _ in range(30):
        labels = np.argmin(((lab[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new_c = c.copy()
        for k in range(n):
            members = lab[labels == k]
            if len(members):
                new_c[k] = members.mean(axis=0)
        if np.allclose(new_c, c, atol=1e-5):
            break
        c = new_c

    c = c[np.argsort(c[:, 0])]  # sort by lightness (L)
    return Palette(f"image-{path.stem}", oklab_to_srgb(c))


# --------------------------------------------------------------------------
# Resolving a palette spec coming from the CLI
# --------------------------------------------------------------------------

def resolve_palette(spec: str, rng: np.random.Generator) -> Palette:
    """Turn a user string into a Palette.

    Accepted forms:
    - ``ocean`` (preset palette, or a palette saved in user_palettes.json)
    - ``triadic`` (harmonious scheme, random base hue)
    - ``image:photo.jpg`` or ``image:photo.jpg:7`` (extract 7 colors)
    - ``#112233,#445566,#aabbcc`` (explicit list of colors; ``+`` also works as a separator)
    - ``random`` (preset or harmonious, at random)
    """
    spec = spec.strip()
    if spec in PRESETS or spec in load_user_palettes():
        return preset(spec)
    if spec in SCHEMES:
        return harmonious(spec, rng, n=int(rng.integers(4, 7)))
    if spec.startswith("image:"):
        rest = spec[len("image:") :]
        n = 5
        head, sep, tail = rest.rpartition(":")
        if sep and tail.isdigit() and head:
            rest, n = head, int(tail)
        return from_image(rest, n, seed=int(rng.integers(2**31)))
    if spec.startswith("#") or "," in spec:
        return Palette.from_hex("custom", [h for h in re.split(r"[,+]", spec) if h.strip()])
    if spec == "random":
        if rng.random() < 0.5:
            return preset(str(rng.choice(list(PRESETS))))
        return harmonious(str(rng.choice(list(SCHEMES))), rng, n=int(rng.integers(4, 7)))
    raise ValueError(
        f"Palette inconnue : {spec!r}. Choix : {', '.join(palette_names())}, {', '.join(SCHEMES)}, "
        "image:<chemin>, #hex,#hex,…, random"
    )
