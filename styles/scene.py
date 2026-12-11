"""Scenes: layered landscape (mountain or hill silhouettes in the haze).

The palette is read from dark to light: the nearest ridges take the darkest
colors, the sky and the haze the lightest ones. With the "night" mood the
same landscape becomes a nocturnal scene.
"""

from __future__ import annotations

import numpy as np

from utils import coord_grid, frac_to_coords

from .base import RenderContext, StyleSpec, rnd
from .noise import fbm, make_perm


def _ridge_profile(xs: np.ndarray, perm: np.ndarray, layer: int, *, freq: float, octaves: int,
                   kind: str) -> np.ndarray:
    """1D height profile in [0,1] along x (one fBm row per layer), stretched to
    its own min/max so that the amplitude parameter is really used."""
    yrow = np.float32(layer * 7.31 + 0.5)
    if kind == "ridged":
        # Sharp peaks (ridged) sitting on wide massifs (smooth, lower frequency)
        f = (0.55 * fbm(xs * (freq * 0.7), yrow, perm, octaves=octaves, kind="ridged")
             + 0.45 * fbm(xs * (freq * 0.45), yrow + 3.1, perm, octaves=3))
    else:
        f = fbm(xs * freq, yrow, perm, octaves=octaves, gain=0.45)
    lo, hi = float(f.min()), float(f.max())
    return (f - lo) / max(hi - lo, 1e-6)


def landscape(ctx: RenderContext, p: dict) -> np.ndarray:
    """Sky gradient, optional sun, then N ridge layers drawn back to front.

    horizon: height of the farthest ridges (fraction of the image, from the top);
    amplitude: height of the reliefs; detail: octaves of the profiles;
    kind: "mountains" (sharp ridged peaks), "hills" (rounded) or "mixed"
    (mountains far away, hills in front); haze: how much far layers fade into
    the sky color; mist: fog at the foot of each layer.
    Ridge edges are anti-aliased analytically using the slope of the profile.
    """
    w, h = ctx.width, ctx.height
    rng = ctx.rng
    perm = make_perm(rng)
    pal = ctx.palette
    x, y = coord_grid(w, h)
    rows = np.arange(h, dtype=np.float32)[:, None] + 0.5  # pixel rows (H, 1)

    # --- Sky ---
    horizon = float(np.clip(p["horizon"], 0.05, 0.95))
    yf = (y + 1.0) * 0.5  # 0 at the top, 1 at the bottom
    sky_t = np.clip(yf / max(horizon, 1e-3), 0.0, 1.0)
    top = 0.3 if p["sky_dark_top"] else 0.75
    sky = pal.sample(top + (0.97 - top) * sky_t ** 0.8)  # (H, 1, 3)
    img = np.broadcast_to(sky, (h, w, 3)).astype(np.float32)
    haze_col = pal.sample(np.float32(0.92))

    # --- Sun (or moon): disk + halo ---
    if p["sun_size"] > 0:
        sx, sy = frac_to_coords(float(p["sun_pos"][0]), float(p["sun_pos"][1]), w, h)
        d = np.sqrt((x - sx) ** 2 + (y - sy) ** 2)
        r = float(p["sun_size"]) * 2.0
        sun_col = pal.sample(np.float32(1.0))
        halo = (np.exp(-np.maximum(d - r, 0) / (r * 2.5)) * 0.45)[..., None]
        img = img + (sun_col - img) * halo
        disk = np.clip(0.5 - (d - r) * (h / 2.0), 0.0, 1.0)[..., None]  # AA over one pixel
        img = img + (sun_col - img) * disk

    # --- Ridges, from the farthest to the nearest ---
    n = max(1, int(p["layers"]))
    xs = x[0]  # (W,)
    amp_px = float(p["amplitude"]) * h
    span = (1.0 - horizon) * h  # vertical room between the horizon and the bottom
    for i in range(n):
        depth = i / max(n - 1, 1)  # 0 = far, 1 = near
        kind = p["kind"]
        if kind == "mixed":
            kind = "ridged" if depth < 0.5 else "smooth"
        elif kind == "mountains":
            kind = "ridged"
        else:
            kind = "smooth"
        freq = (0.8 + 1.4 * (1.0 - depth)) * float(p["roughness"])
        prof = _ridge_profile(xs, perm, i, freq=freq, octaves=int(p["detail"]), kind=kind)
        base = horizon * h + span * (0.08 + 0.8 * depth ** 1.2)
        ridge = base - prof * amp_px * (0.55 + 0.6 * depth)  # (W,) pixel row of the crest
        ridge = ridge.astype(np.float32)[None, :]
        # Anti-aliasing: vertical distance divided by the slope norm
        slope = np.gradient(ridge[0])[None, :]
        dist = (rows - ridge) / np.sqrt(1.0 + slope * slope)
        cover = np.clip(dist + 0.5, 0.0, 1.0)

        col = pal.sample(np.float32(0.02 + 0.45 * (1.0 - depth) ** 1.3))
        fade = float(p["haze"]) * (1.0 - depth) ** 1.5
        col = col + (haze_col - col) * fade
        if p["mist"] > 0:
            # Fog gathering at the foot of the layer: horizontal sheet starting at the
            # mean altitude of the crest (following the crest itself would draw streaks)
            below = np.clip((rows - float(ridge.mean())) / max(span * 0.35, 1.0), 0.0, 1.0)
            m = (below * float(p["mist"]) * (0.35 + 0.4 * (1.0 - depth)))[..., None]
            col = col + (haze_col - col) * m
        img = img + (col - img) * cover[..., None]
    return img


def _landscape_params(rng):
    return {
        "layers": int(rng.integers(3, 8)),
        "horizon": rnd(rng.uniform(0.35, 0.65)),
        "amplitude": rnd(rng.uniform(0.1, 0.35)),
        "roughness": rnd(rng.uniform(0.7, 1.6)),
        "detail": int(rng.integers(3, 7)),
        "kind": str(rng.choice(["mountains", "hills", "mixed"], p=[0.4, 0.3, 0.3])),
        "haze": rnd(rng.uniform(0.3, 0.9)),
        "mist": rnd(rng.uniform(0.0, 0.7)),
        "sky_dark_top": bool(rng.random() < 0.4),
        "sun_pos": [rnd(rng.uniform(0.15, 0.85)), rnd(rng.uniform(0.15, 0.4))],
        "sun_size": rnd(rng.uniform(0.04, 0.12)) if rng.random() < 0.6 else 0.0,
    }


STYLES = [
    StyleSpec(
        "scene.landscape", landscape, _landscape_params,
        {"layers": 5, "horizon": 0.5, "amplitude": 0.22, "roughness": 1.0, "detail": 5,
         "kind": "mixed", "haze": 0.6, "mist": 0.3, "sky_dark_top": False,
         "sun_pos": [0.7, 0.3], "sun_size": 0.07},
        "Paysage en couches : montagnes ou collines dans la brume",
        {"layers": ("int", 1, 12), "horizon": ("float", 0.1, 0.9),
         "amplitude": ("float", 0.0, 0.6), "roughness": ("float", 0.2, 4.0),
         "detail": ("int", 1, 8), "kind": ("choice", ["mountains", "hills", "mixed"]),
         "haze": ("float", 0.0, 1.0), "mist": ("float", 0.0, 1.0),
         "sky_dark_top": ("bool",), "sun_pos": ("point",), "sun_size": ("float", 0.0, 0.3)},
    ),
]
