"""wallgen: procedural wallpaper generator (CPU, numpy + Pillow).

Examples:
    python wallgen.py --style gradient.radial --palette ocean --seed 42 --size 2560x1440
    python wallgen.py --style random --count 20
    python wallgen.py --style scene.landscape --palette sunset --mode both
    python wallgen.py --palette ocean --hue-shift 40 --save-palette lagoon
    python wallgen.py --from-json output/xxx.json --size 3840x2160
    python wallgen.py --list
    python wallgen.py --ui
"""

from __future__ import annotations

import argparse
import copy
import json
import secrets
import sys
import time
from pathlib import Path

import numpy as np

import postfx
import styles
from palettes import (
    MOODS,
    SCHEMES,
    Palette,
    adjust_palette,
    is_identity_adjust,
    load_user_palettes,
    normalize_adjust,
    palette_names,
    reorder_palette,
    resolve_palette,
    save_user_palette,
)
from styles.composite import BLEND_MODES, layers_from_spec
from styles import RenderContext, get_style, resolve_style_name
from utils import (
    DEFAULT_SIZE,
    RECIPE_VERSION,
    child_seeds,
    detect_screen_size,
    load_recipe,
    make_rng,
    parse_size,
    save_output,
)

# Indices of the random sub-streams derived from the master seed (do not reorder:
# that would break reproducibility of recipes already saved).
_S_STYLE, _S_PARAMS, _S_PALETTE, _S_RENDER, _S_POSTFX = range(5)
_N_STREAMS = 5


# --------------------------------------------------------------------------
# Recipe: complete, serializable description of an image
# --------------------------------------------------------------------------

def parse_overrides(items: list[str]) -> dict:
    """"key=value" -> dict. The value is parsed as JSON when possible
    (numbers, booleans, lists), otherwise kept as a string."""
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--param attend clé=valeur, reçu : {item!r}")
        k, v = item.split("=", 1)
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v
    return out


def build_recipe(
    style: str,
    palette_spec: str,
    seed: int,
    size: tuple[int, int],
    overrides: dict | None = None,
    *,
    fx: dict | None = None,
    layers_spec: str | None = None,
    palette_adjust: dict | None = None,
    palette_order: str = "normal",
) -> dict:
    """Freeze every random choice (style, parameters, palette) into a recipe.

    fx: post-processing (see postfx.DEFAULTS); layers_spec: composite-mode layers
    in the CLI format ("style[@palette]:blend:opacity,…"); palette_adjust:
    variations applied at render time (see palettes.ADJUST_DEFAULTS);
    palette_order: "normal", "reversed" or "shuffled" (baked into the colors).
    """
    seeds = child_seeds(seed, _N_STREAMS)
    if layers_spec and style == "random":
        style = "composite"  # --layers implies composite mode
    name = resolve_style_name(style, make_rng(seeds[_S_STYLE]))
    spec = get_style(name)
    params_rng = make_rng(seeds[_S_PARAMS])
    params = {**copy.deepcopy(spec.defaults), **spec.random_params(params_rng)}
    if layers_spec:
        if spec.family != "composite":
            raise ValueError("--layers ne s'utilise qu'avec --style composite")
        params["layers"] = layers_from_spec(layers_spec, params_rng)
    for k, v in (overrides or {}).items():
        if k not in spec.defaults:
            print(f"  ! paramètre inconnu pour {name} : {k} (ignoré)", file=sys.stderr)
            continue
        params[k] = v
    palette = resolve_palette(palette_spec, make_rng(seeds[_S_PALETTE]))
    # Separate stream for the shuffle: the palette draw itself is unchanged
    palette = reorder_palette(palette, palette_order, np.random.default_rng([seeds[_S_PALETTE], 1]))
    recipe = {
        "version": RECIPE_VERSION,
        "seed": int(seed),
        "size": [int(size[0]), int(size[1])],
        "style": name,
        "params": params,
        "palette": palette.to_dict(),
        "postfx": {k: v for k, v in (fx or {}).items() if v not in (None, 0, 0.0)},
    }
    if not is_identity_adjust(palette_adjust):
        recipe["palette_adjust"] = normalize_adjust(palette_adjust)
    return recipe


def with_mood(recipe: dict, mood: str) -> dict:
    """Copy of a recipe with another day/night mood (same seed, same image)."""
    r = copy.deepcopy(recipe)
    adj = {**normalize_adjust(r.get("palette_adjust")), "mode": mood}
    if is_identity_adjust(adj):
        r.pop("palette_adjust", None)
    else:
        r["palette_adjust"] = adj
    return r


def render_recipe(recipe: dict) -> np.ndarray:
    """Pure function: recipe -> (H, W, 3) float32 image. Same recipe, same image."""
    w, h = recipe["size"]
    seeds = child_seeds(recipe["seed"], _N_STREAMS)
    adjust = recipe.get("palette_adjust")
    ctx = RenderContext(
        width=w,
        height=h,
        rng=make_rng(seeds[_S_RENDER]),
        palette=adjust_palette(Palette.from_dict(recipe["palette"]), adjust),
        palette_adjust=adjust,
    )
    img = get_style(recipe["style"]).render(ctx, recipe["params"])
    img = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    return postfx.apply_postfx(img, recipe.get("postfx"), make_rng(seeds[_S_POSTFX]))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _fx_from_args(args) -> dict:
    """Non-zero post-processing options passed on the command line."""
    fx = {}
    if args.grain:
        fx["grain"] = args.grain
        if args.grain_color:
            fx["grain_mono"] = False
    if args.vignette:
        fx["vignette"] = args.vignette
    if args.blur:
        fx["blur"] = args.blur
    if args.dither != "none":
        fx["dither"] = args.dither
        fx["dither_levels"] = args.dither_levels
        fx["dither_size"] = args.dither_size
    return fx


def _adjust_from_args(args) -> dict:
    """Palette variations passed on the command line (mode is handled separately)."""
    return {"hue": args.hue_shift, "chroma": args.saturation, "lightness": args.lightness}


def _resolve_size(arg: str | None) -> tuple[int, int]:
    if arg and arg != "auto":
        return parse_size(arg)
    detected = detect_screen_size()
    return detected or DEFAULT_SIZE


def _print_catalog() -> None:
    print("Styles :")
    for fam in styles.families():
        print(f"  {fam}  (famille, tire une variante au hasard)")
        for n in styles.list_styles(fam):
            print(f"    {n:<22} {styles.get_style(n).description}")
    print("  random  (n'importe quel style)")
    user = load_user_palettes()
    print("\nPalettes nommées     :", ", ".join(palette_names()))
    if user:
        print("  (dont enregistrées :", ", ".join(user) + ")")
    print("Schémas harmonieux   :", ", ".join(SCHEMES))
    print("Autres               : random, image:<chemin>[:n], #hex,#hex,…")
    print("\nModes de fusion (--layers) :", ", ".join(BLEND_MODES))
    print("Ambiances (--mode)         :", ", ".join(MOODS), "+ both")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wallgen",
        description="Générateur procédural de fonds d'écran (numpy + Pillow, CPU).",
    )
    p.add_argument("--style", default="random",
                   help="style complet (gradient.radial), famille (gradient) ou random")
    p.add_argument("--palette", default="random",
                   help="preset, schéma, image:<chemin>, #hex,#hex… ou random")
    p.add_argument("--seed", type=int, default=None,
                   help="seed maître (aléatoire si absente, toujours enregistrée)")
    p.add_argument("--size", default="auto", help="LARGEURxHAUTEUR ou auto (détection écran)")
    p.add_argument("--count", type=int, default=1, help="nombre d'images (seeds consécutives)")
    p.add_argument("--param", action="append", default=[], metavar="CLÉ=VALEUR",
                   help="force un paramètre du style (répétable), ex. --param angle=45")
    p.add_argument("--layers", metavar="SPEC",
                   help="couches du mode combiné : style[@palette][:fusion[:opacité]],… "
                        f"(fusions : {', '.join(BLEND_MODES)}), ex. "
                        "gradient.mesh,geometric.hexagons@ocean:multiply:0.5 "
                        "(couleurs explicites séparées par +)")
    pal = p.add_argument_group("variations de palette")
    pal.add_argument("--hue-shift", type=float, default=0.0, metavar="DEG",
                     help="rotation des teintes en degrés (OKLCH), ex. 40")
    pal.add_argument("--saturation", type=float, default=1.0,
                     help="facteur de saturation : 0 = gris, 1 = inchangé, 1.5 = plus vif")
    pal.add_argument("--lightness", type=float, default=0.0,
                     help="décalage de luminosité, ex. -0.1 (plus sombre) ou 0.1")
    pal.add_argument("--mode", choices=[*MOODS, "both"], default="normal",
                     help="ambiance : day (claire), night (sombre) ou both (exporte les deux)")
    pal.add_argument("--palette-order", choices=["normal", "reversed", "shuffled"],
                     default="normal", help="ordre des couleurs de la palette")
    pal.add_argument("--save-palette", metavar="NOM",
                     help="enregistre la palette obtenue (variations incluses) sous ce nom")
    fx = p.add_argument_group("post-traitement")
    fx.add_argument("--grain", type=float, default=0.0, help="grain, ex. 0.03 (léger) à 0.08")
    fx.add_argument("--vignette", type=float, default=0.0, help="vignette 0..1, ex. 0.35")
    fx.add_argument("--blur", type=float, default=0.0,
                    help="flou doux, en millièmes de la hauteur (ex. 2)")
    fx.add_argument("--grain-color", action="store_true", help="grain coloré au lieu de monochrome")
    fx.add_argument("--dither", choices=list(postfx.DITHER_MODES), default="none",
                    help="dithering rétro : bayer (matrice ordonnée) ou halftone (trame de points)")
    fx.add_argument("--dither-levels", type=int, default=4,
                    help="bayer : niveaux par canal (2 = très rétro)")
    fx.add_argument("--dither-size", type=float, default=3.0,
                    help="taille des pixels de dithering, en millièmes de la hauteur")
    p.add_argument("--from-json", type=Path, metavar="FICHIER",
                   help="régénère une image depuis sa recette JSON")
    p.add_argument("--out", type=Path, default=Path("output"), help="dossier de sortie")
    p.add_argument("--list", action="store_true", help="liste les styles et palettes")
    p.add_argument("--ui", action="store_true", help="ouvre l'interface graphique (aperçu en direct)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    if args.list:
        _print_catalog()
        return 0
    if args.ui:
        import ui  # lazy import: the CLI does not need Tkinter

        ui.main()
        return 0

    try:
        if args.from_json:
            recipe = load_recipe(args.from_json)
            if args.size != "auto":  # the same image can be regenerated at another size
                recipe["size"] = list(parse_size(args.size))
            fx = _fx_from_args(args)
            if fx:  # post-processing options given on the CLI override the JSON ones
                recipe["postfx"] = {**recipe.get("postfx", {}), **fx}
            adj = {k: v for k, v in _adjust_from_args(args).items()
                   if v != {"hue": 0.0, "chroma": 1.0, "lightness": 0.0}[k]}
            if adj:  # same for the palette variations
                recipe["palette_adjust"] = {**normalize_adjust(recipe.get("palette_adjust")), **adj}
            recipes = [recipe]
        else:
            size = _resolve_size(args.size)
            overrides = parse_overrides(args.param)
            base_seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
            fx = _fx_from_args(args)
            recipes = [
                build_recipe(args.style, args.palette, base_seed + i, size, overrides,
                             fx=fx, layers_spec=args.layers,
                             palette_adjust=_adjust_from_args(args),
                             palette_order=args.palette_order)
                for i in range(max(1, args.count))
            ]
        if args.mode == "both":
            recipes = [with_mood(r, m) for r in recipes for m in ("day", "night")]
        elif args.mode != "normal":
            recipes = [with_mood(r, args.mode) for r in recipes]
        if args.save_palette:
            r0 = recipes[0]
            adj = {**normalize_adjust(r0.get("palette_adjust")), "mode": "normal"}
            pal = adjust_palette(Palette.from_dict(r0["palette"]), adj)
            name = save_user_palette(args.save_palette, pal.to_dict()["colors"])
            print(f"Palette enregistrée : {name}  {' '.join(pal.to_dict()['colors'])}")
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2

    for i, recipe in enumerate(recipes, 1):
        t0 = time.perf_counter()
        img = render_recipe(recipe)
        t1 = time.perf_counter()
        path = save_output(img, recipe, args.out)
        t2 = time.perf_counter()
        w, h = recipe["size"]
        print(
            f"[{i}/{len(recipes)}] {recipe['style']:<18} {recipe['palette']['name']:<16} "
            f"seed={recipe['seed']:<11} {w}x{h}  rendu {t1 - t0:.2f}s  "
            f"png {t2 - t1:.2f}s  -> {path}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
