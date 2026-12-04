"""Mode combiné : superposition de couches (n'importe quels styles) avec modes de fusion.

Une couche est un dict sérialisable :
    {
      "style": "geometric.hexagons",   # style de la couche
      "params": {...},                 # ses paramètres
      "blend": "multiply",             # mode de fusion (ignoré pour la 1re couche)
      "opacity": 0.6,                  # 0..1
      "mask": "none",                  # none | linear | radial | noise : où la couche apparaît
      "mask_angle": 90.0,              # orientation du masque linéaire
      "mask_invert": false,
      "reverse_palette": false,        # palette inversée pour cette couche (contraste)
      "seed": 12345                    # seed propre : ajouter/retirer une couche ne change pas les autres
    }
"""

from __future__ import annotations

import numpy as np

from palettes import Palette
from utils import coord_grid

from . import geometric, gradients, noise
from .base import RenderContext, StyleSpec, rnd

# Styles utilisables comme couches (tous sauf le mode combiné lui-même)
LAYER_STYLES: dict[str, StyleSpec] = {
    s.name: s for mod in (gradients, noise, geometric) for s in mod.STYLES
}
MASKS = ["none", "linear", "radial", "noise"]
_LAYER_RENDER_SCALE = 0.35  # résolution de calcul par défaut des couches de bruit


# --------------------------------------------------------------------------
# Modes de fusion : a = image de dessous, b = couche du dessus (sRGB [0,1])
# --------------------------------------------------------------------------

def _normal(a, b):
    return b


def _multiply(a, b):
    return a * b


def _screen(a, b):
    return 1.0 - (1.0 - a) * (1.0 - b)


def _overlay(a, b):
    return np.where(a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b))


def _soft_light(a, b):
    # Formule « pegtop » : continue, sans la cassure de la version Photoshop
    return (1.0 - 2.0 * b) * a * a + 2.0 * b * a


BLEND_MODES = {
    "normal": _normal,
    "multiply": _multiply,
    "screen": _screen,
    "overlay": _overlay,
    "soft_light": _soft_light,
}


def blend(base: np.ndarray, layer: np.ndarray, mode: str, opacity: float,
          mask: np.ndarray | None = None) -> np.ndarray:
    """Fusionne layer sur base : base + (f(base, layer) − base) · opacité · masque.

    Calcul en place sur le résultat de f : on évite plusieurs tableaux temporaires
    de la taille de l'image (gain sensible en 2560x1440).
    """
    if mode not in BLEND_MODES:
        raise ValueError(f"Mode de fusion inconnu : {mode!r} (choix : {', '.join(BLEND_MODES)})")
    mixed = BLEND_MODES[mode](base, layer)
    if mixed is layer:  # mode « normal » : ne pas modifier le tableau de l'appelant
        mixed = layer.copy()
    mixed -= base
    if mask is not None:
        mixed *= (mask * np.float32(opacity))[..., None]
    else:
        mixed *= np.float32(opacity)
    mixed += base
    return mixed


# --------------------------------------------------------------------------
# Masques
# --------------------------------------------------------------------------

def make_mask(kind: str, w: int, h: int, rng: np.random.Generator, angle: float = 90.0,
              invert: bool = False) -> np.ndarray | None:
    """Masque (H, W) dans [0,1] qui module la présence d'une couche."""
    if kind == "none":
        return None
    x, y = coord_grid(w, h)
    if kind == "linear":
        t = geometric._direction_field(x, y, w / h, angle)
        m = np.clip((t - 0.2) / 0.6, 0.0, 1.0)
    elif kind == "radial":
        d = np.sqrt(x * x + y * y) / np.float32(np.hypot(w / h, 1.0))
        m = 1.0 - np.clip((d - 0.15) / 0.75, 0.0, 1.0)
    elif kind == "noise":
        f = noise.smooth_noise(w, h, noise.make_perm(rng), scale=1.2, octaves=3)
        m = np.clip((f + 0.25) / 0.5, 0.0, 1.0)
    else:
        raise ValueError(f"Masque inconnu : {kind!r} (choix : {', '.join(MASKS)})")
    m = np.broadcast_to(m * m * (3.0 - 2.0 * m), (h, w)).astype(np.float32)
    return 1.0 - m if invert else m


# --------------------------------------------------------------------------
# Rendu
# --------------------------------------------------------------------------

def render_layer(ctx: RenderContext, layer: dict) -> np.ndarray:
    """Rend une couche seule, avec sa propre seed et éventuellement sa palette inversée."""
    spec = LAYER_STYLES[layer["style"]]
    pal = ctx.palette.reversed() if layer.get("reverse_palette") else ctx.palette
    sub = RenderContext(ctx.width, ctx.height, np.random.default_rng(int(layer["seed"])), pal)
    params = {**spec.defaults, **layer.get("params", {})}
    return np.clip(spec.render(sub, params), 0.0, 1.0).astype(np.float32)


def render_composite(ctx: RenderContext, p: dict) -> np.ndarray:
    layers = p["layers"]
    if not layers:
        raise ValueError("Le mode combiné nécessite au moins une couche")
    out = render_layer(ctx, layers[0])
    for layer in layers[1:]:
        if layer.get("opacity", 1.0) <= 0:
            continue
        img = render_layer(ctx, layer)
        mrng = np.random.default_rng(int(layer["seed"]) ^ 0x5F3759DF)
        mask = make_mask(layer.get("mask", "none"), ctx.width, ctx.height, mrng,
                         layer.get("mask_angle", 90.0), layer.get("mask_invert", False))
        out = blend(out, img, layer.get("blend", "normal"), layer.get("opacity", 1.0), mask)
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------
# Construction de couches
# --------------------------------------------------------------------------

def new_layer(style: str, rng: np.random.Generator, *, blend_mode: str = "normal",
              opacity: float = 1.0, randomize: bool = True) -> dict:
    """Crée une couche du style donné, avec des paramètres aléatoires (ou par défaut)."""
    spec = LAYER_STYLES[style]
    params = {**spec.defaults, **(spec.random_params(rng) if randomize else {})}
    if "render_scale" in params:
        # Plusieurs couches s'additionnent : le bruit est calculé un peu plus petit
        # pour tenir le budget de temps (réglable ensuite, comme tout paramètre).
        params["render_scale"] = min(params["render_scale"], _LAYER_RENDER_SCALE)
    return {
        "style": style,
        "params": params,
        "blend": blend_mode,
        "opacity": rnd(opacity),
        "mask": "none",
        "mask_angle": 90.0,
        "mask_invert": False,
        "reverse_palette": False,
        "seed": int(rng.integers(2**31)),
    }


def _pick(rng, names):
    return str(rng.choice(names))


def _family(name: str) -> list[str]:
    return sorted(n for n in LAYER_STYLES if n.split(".")[0] == name)


# Couches de fond : plutôt continues ; couches de dessus : plutôt structurées.
# noise.warp (le plus coûteux) n'est autorisé qu'en fond pour tenir le budget de temps.
_BASES = _family("gradient") + ["noise.fbm", "noise.warp", "noise.clouds", "noise.marble"]
_TOPS = _family("geometric") + ["noise.contours", "noise.fbm", "noise.marble", "gradient.radial",
                                "gradient.linear"]
_TOP_BLENDS = ["multiply", "screen", "overlay", "soft_light", "normal"]
_TOP_BLEND_P = [0.25, 0.2, 0.25, 0.2, 0.1]


def _composite_params(rng: np.random.Generator) -> dict:
    """Recette aléatoire : un fond + 1 ou 2 couches de dessus, avec au plus une couche de bruit."""
    layers = [new_layer(_pick(rng, _BASES), rng)]
    used_noise = layers[0]["style"].startswith("noise.")
    for _ in range(int(rng.choice([1, 1, 2]))):
        tops = [s for s in _TOPS if not (used_noise and s.startswith("noise."))]
        style = _pick(rng, tops)
        used_noise |= style.startswith("noise.")
        mode = str(rng.choice(_TOP_BLENDS, p=_TOP_BLEND_P))
        opacity = rng.uniform(0.35, 0.8) if mode != "normal" else rng.uniform(0.25, 0.5)
        layer = new_layer(style, rng, blend_mode=mode, opacity=opacity)
        if rng.random() < 0.4:
            layer["mask"] = str(rng.choice(MASKS[1:]))
            layer["mask_angle"] = rnd(rng.uniform(0, 360), 1)
            layer["mask_invert"] = bool(rng.random() < 0.5)
        layer["reverse_palette"] = bool(rng.random() < 0.3)
        layers.append(layer)
    return {"layers": layers}


def layers_from_spec(spec: str, rng: np.random.Generator) -> list[dict]:
    """Construit des couches depuis une chaîne de la CLI.

    Format : « style[:fusion[:opacité]] » séparés par des virgules. Le style peut
    être une famille (tirage au hasard). Exemple :
        gradient.mesh,geometric.hexagons:multiply:0.5,noise:screen:0.3
    """
    layers = []
    for i, item in enumerate(s for s in spec.split(",") if s.strip()):
        parts = [x.strip() for x in item.split(":")]
        name = parts[0]
        if name not in LAYER_STYLES:
            fam = _family(name)
            if not fam:
                raise ValueError(f"Couche : style inconnu {name!r} (choix : {', '.join(LAYER_STYLES)})")
            name = _pick(rng, fam)
        mode = parts[1] if len(parts) > 1 else ("normal" if i == 0 else "overlay")
        if mode not in BLEND_MODES:
            raise ValueError(f"Couche : mode de fusion inconnu {mode!r} (choix : {', '.join(BLEND_MODES)})")
        opacity = float(parts[2]) if len(parts) > 2 else (1.0 if i == 0 else 0.6)
        layers.append(new_layer(name, rng, blend_mode=mode, opacity=opacity))
    if not layers:
        raise ValueError("--layers est vide")
    return layers


def _default_layers() -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        new_layer("gradient.mesh", rng, randomize=False),
        new_layer("geometric.hexagons", rng, blend_mode="overlay", opacity=0.5, randomize=False),
    ]


STYLES = [
    StyleSpec(
        "composite.layers", render_composite, _composite_params,
        {"layers": _default_layers()},
        "Superposition de couches avec modes de fusion et masques",
        {"layers": ("layers",)},
    ),
]
