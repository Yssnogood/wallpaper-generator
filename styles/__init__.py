"""Registre des styles.

Chaque module de style expose une liste ``STYLES`` de ``StyleSpec`` ; on les
regroupe ici, indexés par leur nom complet (« famille.variante »).
"""

from __future__ import annotations

import numpy as np

from . import composite, geometric, gradients, noise
from .base import RenderContext, StyleSpec

REGISTRY: dict[str, StyleSpec] = {
    s.name: s for mod in (gradients, noise, geometric, composite) for s in mod.STYLES
}


def list_styles(family: str | None = None) -> list[str]:
    return sorted(n for n, s in REGISTRY.items() if family is None or s.family == family)


def families() -> list[str]:
    return sorted({s.family for s in REGISTRY.values()})


def get_style(name: str) -> StyleSpec:
    if name not in REGISTRY:
        raise KeyError(f"Style inconnu : {name!r} (choix : {', '.join(list_styles())})")
    return REGISTRY[name]


def resolve_style_name(name: str, rng: np.random.Generator) -> str:
    """« random » -> n'importe quel style ; « gradient » -> une variante de la famille ;
    nom complet -> inchangé."""
    if name == "random":
        candidates = list_styles()
    elif name in families():
        candidates = list_styles(name)
    else:
        get_style(name)  # valide le nom
        return name
    return str(rng.choice(candidates))


__all__ = [
    "REGISTRY",
    "RenderContext",
    "StyleSpec",
    "families",
    "get_style",
    "list_styles",
    "resolve_style_name",
]
