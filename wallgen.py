"""wallgen : générateur procédural de fonds d'écran (CPU, numpy + Pillow).

Exemples :
    python wallgen.py --style gradient.radial --palette ocean --seed 42 --size 2560x1440
    python wallgen.py --style random --count 20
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
from palettes import PRESETS, SCHEMES, Palette, resolve_palette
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

# Indices des sous-flux aléatoires dérivés de la seed maître (ne pas réordonner :
# ce serait casser la reproductibilité des recettes déjà enregistrées).
_S_STYLE, _S_PARAMS, _S_PALETTE, _S_RENDER, _S_POSTFX = range(5)
_N_STREAMS = 5


# --------------------------------------------------------------------------
# Recette : description complète et sérialisable d'une image
# --------------------------------------------------------------------------

def parse_overrides(items: list[str]) -> dict:
    """« clé=valeur » -> dict. La valeur est lue en JSON si possible
    (nombres, booléens, listes), sinon gardée comme chaîne."""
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
) -> dict:
    """Fixe tous les choix aléatoires (style, paramètres, palette) dans une recette.

    fx : post-traitement (voir postfx.DEFAULTS) ; layers_spec : couches du mode
    combiné au format de la CLI (« style:fusion:opacité,… »).
    """
    seeds = child_seeds(seed, _N_STREAMS)
    if layers_spec and style == "random":
        style = "composite"  # --layers implique le mode combiné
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
    return {
        "version": RECIPE_VERSION,
        "seed": int(seed),
        "size": [int(size[0]), int(size[1])],
        "style": name,
        "params": params,
        "palette": palette.to_dict(),
        "postfx": {k: v for k, v in (fx or {}).items() if v not in (None, 0, 0.0)},
    }


def render_recipe(recipe: dict) -> np.ndarray:
    """Fonction pure : recette -> image (H, W, 3) float32. Même recette, même image."""
    w, h = recipe["size"]
    seeds = child_seeds(recipe["seed"], _N_STREAMS)
    ctx = RenderContext(
        width=w,
        height=h,
        rng=make_rng(seeds[_S_RENDER]),
        palette=Palette.from_dict(recipe["palette"]),
    )
    img = get_style(recipe["style"]).render(ctx, recipe["params"])
    img = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    return postfx.apply_postfx(img, recipe.get("postfx"), make_rng(seeds[_S_POSTFX]))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _fx_from_args(args) -> dict:
    """Options de post-traitement non nulles passées en ligne de commande."""
    fx = {}
    if args.grain:
        fx["grain"] = args.grain
        if args.grain_color:
            fx["grain_mono"] = False
    if args.vignette:
        fx["vignette"] = args.vignette
    if args.blur:
        fx["blur"] = args.blur
    return fx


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
    print("\nPalettes prédéfinies :", ", ".join(PRESETS))
    print("Schémas harmonieux   :", ", ".join(SCHEMES))
    print("Autres               : random, image:<chemin>[:n], #hex,#hex,…")
    print("\nModes de fusion (--layers) :", ", ".join(BLEND_MODES))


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
                   help="couches du mode combiné : style[:fusion[:opacité]],… "
                        f"(fusions : {', '.join(BLEND_MODES)}), ex. "
                        "gradient.mesh,geometric.hexagons:multiply:0.5")
    fx = p.add_argument_group("post-traitement")
    fx.add_argument("--grain", type=float, default=0.0, help="grain, ex. 0.03 (léger) à 0.08")
    fx.add_argument("--vignette", type=float, default=0.0, help="vignette 0..1, ex. 0.35")
    fx.add_argument("--blur", type=float, default=0.0,
                    help="flou doux, en millièmes de la hauteur (ex. 2)")
    fx.add_argument("--grain-color", action="store_true", help="grain coloré au lieu de monochrome")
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
        import ui  # import tardif : la CLI n'a pas besoin de Tkinter

        ui.main()
        return 0

    try:
        if args.from_json:
            recipe = load_recipe(args.from_json)
            if args.size != "auto":  # on peut régénérer la même image à une autre taille
                recipe["size"] = list(parse_size(args.size))
            fx = _fx_from_args(args)
            if fx:  # les options de post-traitement passées en CLI remplacent celles du JSON
                recipe["postfx"] = {**recipe.get("postfx", {}), **fx}
            recipes = [recipe]
        else:
            size = _resolve_size(args.size)
            overrides = parse_overrides(args.param)
            base_seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
            fx = _fx_from_args(args)
            recipes = [
                build_recipe(args.style, args.palette, base_seed + i, size, overrides,
                             fx=fx, layers_spec=args.layers)
                for i in range(max(1, args.count))
            ]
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
