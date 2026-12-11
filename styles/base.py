"""Types shared by all styles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from palettes import Palette
from utils import coord_grid


@dataclass(frozen=True)
class RenderContext:
    """Everything a style needs to draw, apart from its parameters."""

    width: int
    height: int
    rng: np.random.Generator  # random stream dedicated to rendering (derived from the seed)
    palette: Palette  # already adjusted (variations, day/night)
    # Palette variations of the recipe: composite mode applies them to layers
    # that have their own palette.
    palette_adjust: dict | None = None

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Centered coordinates, ratio preserved: x (1, W) and y (H, 1)."""
        return coord_grid(self.width, self.height)


# A style: (context, parameters) -> (H, W, 3) float32 image in [0, 1]
StyleFn = Callable[[RenderContext, dict], np.ndarray]
# Draws random parameters that "look good by default", JSON-serializable
ParamSampler = Callable[[np.random.Generator], dict]


@dataclass(frozen=True)
class StyleSpec:
    name: str  # "family.variant", e.g. "gradient.radial"
    render: StyleFn
    random_params: ParamSampler
    defaults: dict
    description: str = ""
    # Description of the UI controls, per parameter:
    #   ("float", min, max) | ("int", min, max) | ("bool",) | ("choice", [options]) | ("point",)
    # "point" = [x, y] position as an image fraction.
    ui: dict = field(default_factory=dict)

    @property
    def family(self) -> str:
        return self.name.split(".", 1)[0]


def rnd(x: float, nd: int = 4) -> float:
    """Round a numpy float to a Python float (more readable JSON)."""
    return round(float(x), nd)
