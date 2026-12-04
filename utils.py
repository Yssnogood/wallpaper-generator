"""Utilitaires communs : grilles de coordonnées, seeds, résolution d'écran, E/S.

Convention d'image dans tout le projet : ``np.ndarray`` de forme (H, W, 3),
dtype float32, valeurs sRGB dans [0, 1]. La conversion en uint8 n'a lieu
qu'à l'export (``to_uint8``).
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
RECIPE_VERSION = 1


# --------------------------------------------------------------------------
# Coordonnées
# --------------------------------------------------------------------------

def coord_grid(w: int, h: int, *, centered: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Retourne des coordonnées normalisées (x, y) au centre de chaque pixel.

    Le ratio d'aspect est conservé : y couvre [-1, 1] et x couvre
    [-w/h, w/h] (si ``centered``), ce qui évite toute déformation des formes.
    Les tableaux sont « creux » : x a la forme (1, W) et y la forme (H, 1).
    Ils se combinent par broadcasting en (H, W) sans allouer deux grilles pleines.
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
    """Convertit une position en fraction d'image ([0,1]², origine en haut à gauche)
    vers le repère centré de ``coord_grid``."""
    aspect = w / h
    return (fx * 2.0 - 1.0) * aspect, fy * 2.0 - 1.0


def pixel_width(g: np.ndarray) -> np.ndarray:
    """Variation de g d'un pixel au suivant (≈ |∇g| en pixels), équivalent de fwidth() en GLSL.

    Sert à anticréneler : une transition étalée sur ``pixel_width`` a toujours la
    largeur d'environ un pixel, quelle que soit la résolution.
    """
    gx = np.empty_like(g)
    gy = np.empty_like(g)
    gx[:, :-1] = g[:, 1:] - g[:, :-1]
    gx[:, -1] = gx[:, -2]
    gy[:-1, :] = g[1:, :] - g[:-1, :]
    gy[-1, :] = gy[-2, :]
    return np.sqrt(gx * gx + gy * gy) + np.float32(1e-6)


def aa_coverage(signed_dist: np.ndarray, fw) -> np.ndarray:
    """Couverture anticrénelée d'une forme : 1 à l'intérieur (distance < 0),
    0 à l'extérieur, transition linéaire sur un pixel (fw = taille d'un pixel)."""
    return np.clip(0.5 - signed_dist / fw, 0.0, 1.0)


def banded(g: np.ndarray, color_of, fw: np.ndarray | None = None) -> np.ndarray:
    """Colorise un champ g en bandes franches (bande k = [k, k+1[), anticrénelées.

    color_of(k: ndarray d'entiers) -> (..., 3) couleur de chaque bande.
    Près d'une frontière, on mélange la couleur de la bande avec celle de la
    suivante, sur une largeur d'un pixel : bords nets mais sans escalier.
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
    """Répète un champ t ∈ [0,1] n fois en miroir (0→1→0→…) : aucune couture visible."""
    if n == 1:
        return t
    u = np.mod(t * n, 2.0)
    return 1.0 - np.abs(u - 1.0)


# --------------------------------------------------------------------------
# Aléatoire reproductible
# --------------------------------------------------------------------------

def make_rng(seed: int) -> np.random.Generator:
    """Générateur numpy déterministe."""
    return np.random.default_rng(seed)


def child_seeds(seed: int, n: int) -> list[int]:
    """Dérive n seeds indépendantes d'une seed maître.

    Chaque sous-système (choix du style, paramètres, palette, rendu, post-fx)
    a son propre flux : modifier un paramètre ne décale pas les tirages des autres.
    """
    children = np.random.SeedSequence(seed).spawn(n)
    return [int(c.generate_state(1, dtype=np.uint32)[0]) for c in children]


# --------------------------------------------------------------------------
# Résolution
# --------------------------------------------------------------------------

def parse_size(s: str) -> tuple[int, int]:
    """Analyse une chaîne « LARGEURxHAUTEUR » (ex. « 2560x1440 »)."""
    m = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", s)
    if not m:
        raise ValueError(f"Taille invalide : {s!r} (attendu par ex. 2560x1440)")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 8 or h < 8:
        raise ValueError(f"Taille trop petite : {w}x{h}")
    return w, h


def detect_screen_size() -> tuple[int, int] | None:
    """Tente de détecter la résolution de l'écran principal, sinon renvoie None."""
    # Windows : API native, en se déclarant « DPI aware » pour obtenir les vrais pixels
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
    # Repli multiplateforme : tkinter (présent dans la bibliothèque standard)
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
# Redimensionnement et conversion
# --------------------------------------------------------------------------

def resize_field(a: np.ndarray, w: int, h: int, *, resample=Image.BICUBIC) -> np.ndarray:
    """Redimensionne un champ float (H, W) ou une image (H, W, C) via Pillow (mode « F »)."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a).resize((w, h), resample), dtype=np.float32)
    chans = [
        np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c])).resize((w, h), resample))
        for c in range(a.shape[2])
    ]
    return np.stack(chans, axis=-1).astype(np.float32)


def to_uint8(img: np.ndarray, *, dither: bool = True) -> np.ndarray:
    """Convertit une image float [0,1] en uint8.

    Le tramage (dither) triangulaire de ±1 niveau supprime les bandes visibles
    dans les dégradés lents. Il utilise une seed fixe, donc reste déterministe.
    """
    x = np.clip(img, 0.0, 1.0) * 255.0
    if dither:
        rng = np.random.default_rng(0)
        x += rng.random(x.shape, dtype=np.float32) - rng.random(x.shape, dtype=np.float32)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Sauvegarde / chargement
# --------------------------------------------------------------------------

def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower() or "x"


def build_filename(recipe: dict) -> str:
    """Nom de fichier lisible : style, palette, seed, taille, plus une empreinte des paramètres.

    Exemple : ``gradient-radial_ocean_s42_2560x1440_p3fa9c1``.
    L'empreinte (6 caractères) distingue deux images de même seed mais aux
    paramètres différents. Le détail complet est dans le JSON associé.
    """
    w, h = recipe["size"]
    blob = json.dumps(recipe["params"], sort_keys=True).encode()
    phash = hashlib.sha1(blob).hexdigest()[:6]
    pal = recipe["palette"]["name"]
    return f"{_slug(recipe['style'])}_{_slug(pal)}_s{recipe['seed']}_{w}x{h}_p{phash}"


def save_output(img: np.ndarray, recipe: dict, out_dir: Path) -> Path:
    """Écrit l'image PNG et sa recette JSON côte à côte. Renvoie le chemin du PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = build_filename(recipe)
    png = out_dir / f"{stem}.png"
    Image.fromarray(to_uint8(img)).save(png, compress_level=4)
    (out_dir / f"{stem}.json").write_text(
        json.dumps(recipe, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return png


def load_recipe(path: Path) -> dict:
    """Charge une recette JSON produite par ``save_output``."""
    recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("seed", "size", "style", "params", "palette"):
        if key not in recipe:
            raise ValueError(f"Recette invalide : clé « {key} » manquante dans {path}")
    return recipe
