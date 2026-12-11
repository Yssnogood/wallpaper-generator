"""Composite mode: stacking layers (any styles) with blend modes.

A layer is a serializable dict:
    {
      "style": "geometric.hexagons",   # layer style
      "params": {...},                 # its parameters
      "blend": "multiply",             # blend mode (ignored for the first layer)
      "opacity": 0.6,                  # 0..1
      "mask": "none",                  # none | linear | radial | noise: where the layer shows
      "mask_angle": 90.0,              # orientation of the linear mask
      "mask_invert": false,
      "reverse_palette": false,        # reversed palette for this layer (contrast)
      "palette": null,                 # own palette {"name", "colors"}, null = the global one
      "seed": 12345                    # own seed: adding/removing a layer leaves the others unchanged
    }
"""

from __future__ import annotations

import numpy as np

from palettes import PRESETS, Palette, adjust_palette, preset, resolve_palette
from utils import coord_grid

from . import geometric, gradients, noise, scene
from .base import RenderContext, StyleSpec, rnd

# Styles usable as layers (all except composite mode itself)
LAYER_STYLES: dict[str, StyleSpec] = {
    s.name: s for mod in (gradients, noise, geometric, scene) for s in mod.STYLES
}
MASKS = ["none", "linear", "radial", "noise"]
_LAYER_RENDER_SCALE = 0.35  # default working resolution of noise layers


# --------------------------------------------------------------------------
# Blend modes: a = image below, b = layer on top (sRGB [0,1])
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
    # "Pegtop" formula: continuous, without the kink of the Photoshop version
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
    """Blend layer over base: base + (f(base, layer) − base) · opacity · mask.

    Computed in place on the result of f: avoids several image-sized temporary
    arrays (a noticeable gain at 2560x1440).
    """
    if mode not in BLEND_MODES:
        raise ValueError(f"Mode de fusion inconnu : {mode!r} (choix : {', '.join(BLEND_MODES)})")
    mixed = BLEND_MODES[mode](base, layer)
    if mixed is layer:  # "normal" mode: do not modify the caller's array
        mixed = layer.copy()
    mixed -= base
    if mask is not None:
        mixed *= (mask * np.float32(opacity))[..., None]
    else:
        mixed *= np.float32(opacity)
    mixed += base
    return mixed


# --------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------

def make_mask(kind: str, w: int, h: int, rng: np.random.Generator, angle: float = 90.0,
              invert: bool = False) -> np.ndarray | None:
    """(H, W) mask in [0,1] that modulates where a layer shows."""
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
# Rendering
# --------------------------------------------------------------------------

def layer_palette(ctx: RenderContext, layer: dict) -> Palette:
    """Palette of a layer: its own (with the recipe's variations applied) or the
    global one, optionally reversed."""
    if layer.get("palette"):
        pal = adjust_palette(Palette.from_dict(layer["palette"]), ctx.palette_adjust)
    else:
        pal = ctx.palette
    return pal.reversed() if layer.get("reverse_palette") else pal


def render_layer(ctx: RenderContext, layer: dict) -> np.ndarray:
    """Render a single layer, with its own seed and palette."""
    spec = LAYER_STYLES[layer["style"]]
    pal = layer_palette(ctx, layer)
    sub = RenderContext(ctx.width, ctx.height, np.random.default_rng(int(layer["seed"])), pal,
                        ctx.palette_adjust)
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
# Building layers
# --------------------------------------------------------------------------

def new_layer(style: str, rng: np.random.Generator, *, blend_mode: str = "normal",
              opacity: float = 1.0, randomize: bool = True, palette: dict | None = None) -> dict:
    """Create a layer of the given style, with random (or default) parameters."""
    spec = LAYER_STYLES[style]
    params = {**spec.defaults, **(spec.random_params(rng) if randomize else {})}
    if "render_scale" in params:
        # Several layers add up: noise is computed slightly smaller to stay within
        # the time budget (adjustable afterwards, like any parameter).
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
        "palette": palette,
        "seed": int(rng.integers(2**31)),
    }


def _pick(rng, names):
    return str(rng.choice(names))


def _family(name: str) -> list[str]:
    return sorted(n for n in LAYER_STYLES if n.split(".")[0] == name)


# Background layers: rather continuous; top layers: rather structured.
# noise.warp (the most expensive) is only allowed as background, to stay within the time budget.
_BASES = _family("gradient") + ["noise.fbm", "noise.warp", "noise.clouds", "noise.marble",
                                 "scene.landscape"]
_TOPS = _family("geometric") + ["noise.contours", "noise.fbm", "noise.marble", "noise.flow",
                                "gradient.radial", "gradient.linear"]
_TOP_BLENDS = ["multiply", "screen", "overlay", "soft_light", "normal"]
_TOP_BLEND_P = [0.25, 0.2, 0.25, 0.2, 0.1]


def _composite_params(rng: np.random.Generator) -> dict:
    """Random recipe: one background + 1 or 2 top layers, with at most one noise layer."""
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
        if rng.random() < 0.2:  # sometimes a contrasting palette of its own
            layer["palette"] = preset(_pick(rng, list(PRESETS))).to_dict()
        layers.append(layer)
    return {"layers": layers}


def _split_layer_item(item: str) -> tuple[str, str | None, str | None, str | None]:
    """"style[@palette][:blend[:opacity]]" -> (style, palette, blend, opacity).

    The palette may itself contain ":" (image:photo.jpg:6), so blend and opacity
    are recognized from the right: a known blend mode, optionally followed by a number.
    """
    if "@" not in item:
        parts = [x.strip() for x in item.split(":")]
        return parts[0], None, (parts[1] if len(parts) > 1 else None), \
            (parts[2] if len(parts) > 2 else None)
    name, rest = (x.strip() for x in item.split("@", 1))
    parts = rest.split(":")
    blend_mode = opacity = None
    if len(parts) >= 3 and parts[-2].strip() in BLEND_MODES:
        try:
            float(parts[-1])
            blend_mode, opacity = parts[-2].strip(), parts[-1].strip()
            parts = parts[:-2]
        except ValueError:
            pass
    if blend_mode is None and len(parts) >= 2 and parts[-1].strip() in BLEND_MODES:
        blend_mode = parts[-1].strip()
        parts = parts[:-1]
    return name, ":".join(parts).strip(), blend_mode, opacity


def layers_from_spec(spec: str, rng: np.random.Generator) -> list[dict]:
    """Build layers from a CLI string.

    Format: "style[@palette][:blend[:opacity]]" separated by commas. The style may
    be a family (random pick). The palette accepts everything --palette accepts;
    explicit colors are joined with "+" (the comma separates layers). Example:
        gradient.mesh,geometric.hexagons@ocean:multiply:0.5,noise@#101020+#f0c080:screen:0.3
    """
    layers = []
    for i, item in enumerate(s for s in spec.split(",") if s.strip()):
        name, pal_spec, mode, op = _split_layer_item(item)
        if name not in LAYER_STYLES:
            fam = _family(name)
            if not fam:
                raise ValueError(f"Couche : style inconnu {name!r} (choix : {', '.join(LAYER_STYLES)})")
            name = _pick(rng, fam)
        mode = mode or ("normal" if i == 0 else "overlay")
        if mode not in BLEND_MODES:
            raise ValueError(f"Couche : mode de fusion inconnu {mode!r} (choix : {', '.join(BLEND_MODES)})")
        opacity = float(op) if op else (1.0 if i == 0 else 0.6)
        pal = resolve_palette(pal_spec, rng).to_dict() if pal_spec else None
        layers.append(new_layer(name, rng, blend_mode=mode, opacity=opacity, palette=pal))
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
