"""Palettes de couleurs : espace OKLab/OKLCH, harmonies, préréglages, extraction.

Toutes les interpolations se font en OKLab, un espace perceptuellement uniforme :
les dégradés y restent lumineux et réguliers, sans le gris boueux qu'on obtient
en mélangeant directement des valeurs sRGB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LUT_SIZE = 4096  # résolution de la table de couleurs précalculée

# --------------------------------------------------------------------------
# Conversions sRGB <-> OKLab (Björn Ottosson, 2020)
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
    """(..., 3) OKLab -> (..., 3) sRGB linéaire, non borné (utile pour tester le gamut)."""
    lms_ = np.asarray(lab, dtype=np.float32) @ _M_LAB_TO_LMS.T
    return (lms_**3) @ _M_LMS_TO_RGB.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """(..., 3) OKLab -> (..., 3) sRGB [0,1] (les valeurs hors gamut sont écrêtées)."""
    return np.clip(linear_to_srgb(oklab_to_linear(lab)), 0.0, 1.0).astype(np.float32)


def oklch_to_srgb(l, c, h_deg) -> np.ndarray:
    """OKLCH -> sRGB avec cartographie de gamut : la chroma est réduite par
    dichotomie jusqu'à ce que la couleur soit affichable (teinte et clarté conservées)."""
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
# Construction de la table de couleurs (LUT)
# --------------------------------------------------------------------------

INTERP_MODES = ("spline", "linear", "smooth")


def _build_lut(stops_lab: np.ndarray, n: int, interp: str, cyclic: bool) -> np.ndarray:
    """Interpole les couleurs-clés (en OKLab) sur n échantillons réguliers.

    - ``linear`` : segments droits (petites cassures visibles sur les clés)
    - ``smooth`` : lissage smoothstep entre les clés (pause sur chaque clé)
    - ``spline`` : Catmull-Rom, courbe continue et dérivable, la plus douce
    ``cyclic`` referme la palette (dernière couleur -> première), pour les dégradés coniques.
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
# Classe Palette
# --------------------------------------------------------------------------

@dataclass(eq=False)
class Palette:
    """Suite ordonnée de couleurs-clés sRGB, échantillonnable comme une rampe continue."""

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
        """Table (LUT_SIZE, 3) sRGB, calculée une seule fois par combinaison d'options."""
        key = (interp, cyclic)
        if key not in self._luts:
            lab = srgb_to_oklab(self.colors)
            self._luts[key] = oklab_to_srgb(_build_lut(lab, LUT_SIZE, interp, cyclic))
        return self._luts[key]

    def sample(self, t: np.ndarray, *, interp: str = "spline", cyclic: bool = False) -> np.ndarray:
        """Colorise un champ scalaire t (forme quelconque) -> (..., 3) sRGB.

        Hors mode cyclique, t est borné à [0,1]. En mode cyclique, t est pris
        modulo 1. Passer par une table précalculée rend l'opération quasi gratuite,
        même sur 4 millions de pixels.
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
# Palettes prédéfinies (ordonnées du plus sombre au plus clair dans la mesure du possible)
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
    """Palette prédéfinie par son nom."""
    if name not in PRESETS:
        raise KeyError(f"Palette inconnue : {name!r} (choix : {', '.join(PRESETS)})")
    return Palette.from_hex(name, PRESETS[name])


# --------------------------------------------------------------------------
# Palettes harmonieuses générées (OKLCH)
# --------------------------------------------------------------------------

# Décalages de teinte (en degrés) de chaque schéma par rapport à la teinte de base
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
    """Génère une palette harmonieuse en OKLCH.

    Les teintes suivent le schéma choisi (roue chromatique), par blocs contigus.
    La clarté croît régulièrement du sombre au clair, ce qui donne des dégradés
    lisibles. La chroma diminue aux extrêmes de clarté, comme pour des couleurs
    naturelles.
    """
    if scheme not in SCHEMES:
        raise KeyError(f"Schéma inconnu : {scheme!r} (choix : {', '.join(SCHEMES)})")
    offsets = SCHEMES[scheme]
    base = float(rng.uniform(0, 360)) if base_hue is None else float(base_hue)
    n = max(n, len(offsets) if scheme != "analogous" else 2)

    # Répartition des teintes du schéma en blocs contigus sur les n couleurs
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
# Extraction depuis une image (k-means en OKLab)
# --------------------------------------------------------------------------

def from_image(path: Path | str, n: int = 5, *, seed: int = 0) -> Palette:
    """Extrait n couleurs dominantes d'une image par k-means (initialisation k-means++).

    L'image est réduite à environ 160 px pour que le calcul soit instantané.
    Les couleurs sont triées par clarté.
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

    # Initialisation k-means++ : centres éloignés les uns des autres
    centers = [lab[rng.integers(len(lab))]]
    for _ in range(1, n):
        d2 = np.min(((lab[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        total = d2.sum()
        pick = rng.choice(len(lab), p=d2 / total) if total > 0 else rng.integers(len(lab))
        centers.append(lab[pick])
    c = np.array(centers, dtype=np.float32)

    # Itérations de Lloyd, vectorisées sur tous les pixels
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

    c = c[np.argsort(c[:, 0])]  # tri par clarté (L)
    return Palette(f"image-{path.stem}", oklab_to_srgb(c))


# --------------------------------------------------------------------------
# Résolution d'une spécification de palette venant de la CLI
# --------------------------------------------------------------------------

def resolve_palette(spec: str, rng: np.random.Generator) -> Palette:
    """Transforme une chaîne utilisateur en Palette.

    Formes acceptées :
    - ``ocean`` (palette prédéfinie)
    - ``triadic`` (schéma harmonieux, teinte de base aléatoire)
    - ``image:photo.jpg`` ou ``image:photo.jpg:7`` (extraction de 7 couleurs)
    - ``#112233,#445566,#aabbcc`` (liste de couleurs explicites)
    - ``random`` (prédéfinie ou harmonieuse, au hasard)
    """
    spec = spec.strip()
    if spec in PRESETS:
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
        return Palette.from_hex("custom", [h for h in spec.split(",") if h.strip()])
    if spec == "random":
        if rng.random() < 0.5:
            return preset(str(rng.choice(list(PRESETS))))
        return harmonious(str(rng.choice(list(SCHEMES))), rng, n=int(rng.integers(4, 7)))
    raise ValueError(
        f"Palette inconnue : {spec!r}. Choix : {', '.join(PRESETS)}, {', '.join(SCHEMES)}, "
        "image:<chemin>, #hex,#hex,…, random"
    )
