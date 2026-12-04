"""Types communs à tous les styles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from palettes import Palette
from utils import coord_grid


@dataclass(frozen=True)
class RenderContext:
    """Tout ce dont un style a besoin pour dessiner, hors paramètres."""

    width: int
    height: int
    rng: np.random.Generator  # flux aléatoire dédié au rendu (dérivé de la seed)
    palette: Palette

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Coordonnées centrées, ratio conservé : x (1, W) et y (H, 1)."""
        return coord_grid(self.width, self.height)


# Un style : (contexte, paramètres) -> image (H, W, 3) float32 dans [0, 1]
StyleFn = Callable[[RenderContext, dict], np.ndarray]
# Tirage de paramètres aléatoires « jolis par défaut », sérialisables en JSON
ParamSampler = Callable[[np.random.Generator], dict]


@dataclass(frozen=True)
class StyleSpec:
    name: str  # « famille.variante », ex. "gradient.radial"
    render: StyleFn
    random_params: ParamSampler
    defaults: dict
    description: str = ""
    # Description des contrôles de l'interface, par paramètre :
    #   ("float", min, max) | ("int", min, max) | ("bool",) | ("choice", [options]) | ("point",)
    # « point » = position [x, y] en fraction d'image.
    ui: dict = field(default_factory=dict)

    @property
    def family(self) -> str:
        return self.name.split(".", 1)[0]


def rnd(x: float, nd: int = 4) -> float:
    """Arrondit un float numpy en float Python (JSON plus lisible)."""
    return round(float(x), nd)
