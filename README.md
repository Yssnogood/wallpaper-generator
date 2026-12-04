# wallgen

Générateur procédural de fonds d'écran, 100 % local et CPU : uniquement **numpy** et **Pillow**.
Les images sont aléatoires mais maîtrisables. Une même seed avec les mêmes paramètres donne
exactement la même image, au bit près.

## Installation

```bash
python -m pip install -r requirements.txt
```

Python 3.11 ou plus récent. On utilise `python -m pip` plutôt que `pip` : sous Windows, la commande
`pip` n'est souvent pas dans le PATH (c'est le cas avec le gestionnaire d'installation Python ou
le Microsoft Store), alors que `python -m pip` marche toujours.

## Utilisation rapide

```bash
# Une image précise
python wallgen.py --style gradient.radial --palette ocean --seed 42 --size 2560x1440

# 20 images au hasard, à la résolution de l'écran (détectée automatiquement)
python wallgen.py --style random --count 20

# Une famille de styles : une variante est tirée au hasard
python wallgen.py --style gradient --palette triadic --count 5

# Forcer des paramètres
python wallgen.py --style gradient.conic --param repeats=3 --param twist=0.5 --param mirror=true

# Régénérer une image depuis sa recette, éventuellement à une autre taille
python wallgen.py --from-json output/gradient-mesh_neon_s79_2560x1440_pb3bd3d.json --size 3840x2160

# Lister les styles et les palettes
python wallgen.py --list

# Interface graphique avec aperçu en direct
python ui.py            # ou : python wallgen.py --ui
```

## Interface graphique

`python ui.py` ouvre une fenêtre avec un aperçu en direct de l'image et un panneau de réglages :

- **Style, palette, seed** : le bouton *Image…* extrait une palette depuis une photo. *Nouvelle*
  tire une nouvelle seed. Si on coche *Garder les paramètres*, changer de seed ne change que
  le tirage aléatoire interne (positions, orientations…), pas les réglages.
- **Paramètres** : un curseur, une case à cocher ou une liste par paramètre du style, générés
  automatiquement. L'aperçu se recalcule en arrière-plan, sans figer la fenêtre.
- **Export** : *Exporter PNG* rend l'image à la taille d'export (PNG + JSON dans `output/`).
  *Copier commande CLI* place dans le presse-papiers la commande qui reproduit exactement
  l'image. *Ouvrir une recette JSON…* recharge une image déjà générée pour la retoucher.

L'aperçu est fidèle à l'export : toutes les tailles (tuiles, traits, échelles de bruit) sont
relatives à l'image, et non exprimées en pixels.

Chaque image est écrite dans `output/` (modifiable avec `--out`), accompagnée d'un `.json`
qui contient la recette complète (seed, taille, style, paramètres, couleurs de la palette).
Le nom de fichier contient le style, la palette, la seed, la taille et une empreinte des
paramètres, par exemple `gradient-radial_ocean_s42_2560x1440_p3de695.png`.

Avec `--count N`, les seeds utilisées sont `seed, seed+1, …, seed+N-1`.

## Palettes (`--palette`)

| Forme | Exemple | Effet |
|---|---|---|
| Prédéfinie | `sunset`, `ocean`, `forest`, `neon`, `pastel`, `desert`, `aurora`, `ember`, `midnight`, `mono` | Palette fixe nommée |
| Harmonieuse | `complementary`, `analogous`, `triadic`, `split`, `tetradic`, `monochrome` | Générée en OKLCH à partir d'une teinte de base aléatoire |
| Image | `image:photo.jpg` ou `image:photo.jpg:7` | Couleurs dominantes extraites par k-means |
| Explicite | `#ff6b6b,#feca57,#48dbfb` | Couleurs fournies |
| Aléatoire | `random` (défaut) | Prédéfinie ou harmonieuse |

Les dégradés sont interpolés en **OKLab**, un espace perceptuellement uniforme, avec une spline
Catmull-Rom (`interp=spline`, ou bien `linear` ou `smooth`). Les transitions restent lumineuses,
sans zone grise.

## Styles

| Style | Paramètres principaux |
|---|---|
| `gradient.linear` | `angle` (°), `repeat` (répétitions en miroir), `reverse`, `interp` |
| `gradient.radial` | `center` [x,y] ∈ [0,1], `radius`, `ratio` (ellipse), `angle`, `falloff`, `repeat`, `reverse` |
| `gradient.conic` | `center`, `offset` (°), `repeats`, `twist` (spirale), `mirror`, `reverse` |
| `gradient.mesh` | `points` (nombre de points colorés), `power` (2 = très fondu, 4+ = plus franc) |

| `noise.fbm` | `scale`, `octaves`, `lacunarity`, `gain`, `kind` (fbm / ridged / turbulence), `contrast` |
| `noise.warp` | `scale`, `octaves`, `strength`, `iterations` (1-2), `kind`, `contrast` |
| `noise.contours` | `levels`, `line_width`, `line_opacity`, `fill` (bands / smooth / none), `line_color`, `warp` |
| `noise.marble` | `veins`, `turbulence`, `angle`, `sharpness` |
| `noise.clouds` | `coverage`, `softness`, `stretch`, `opacity`, `sky_dark_top` |
| `geometric.lowpoly` | `cells`, `jitter`, `angle`, `color_jitter`, `relief`, `shading` |
| `geometric.hexagons` | `size`, `gap`, `gap_color`, `color_mode` (gradient / random / rings), `shading` |
| `geometric.concentric` | `center`, `centers`, `rings`, `distortion`, `mode` (bands / smooth), `colors` (ramp / cycle) |
| `geometric.stripes` | `angle`, `count`, `wave_amp`, `wave_freq`, `distortion`, `mode`, `colors` |
| `geometric.truchet` | `tile`, `variant` (arcs / diagonal), `line_width`, `fill`, `line_color` |

Les styles de bruit ont aussi un paramètre `render_scale` : par défaut, le bruit est calculé à
mi-résolution puis agrandi, ce qui est invisible et environ 4 fois plus rapide. Mets-le à `1.0`
pour une qualité maximale.

Le mode combiné (couches et modes de fusion) et le post-traitement (grain, vignette, flou)
arrivent à l'étape suivante.

## Architecture

```
wallgen.py        CLI : recette (tous les choix aléatoires figés) -> rendu -> PNG + JSON
palettes.py       OKLab/OKLCH, palettes prédéfinies, harmonies, extraction depuis une image
utils.py          grilles de coordonnées, seeds dérivées, taille d'écran, E/S
styles/
  base.py         RenderContext, StyleSpec
  __init__.py     registre des styles
  gradients.py    linéaire, radial, conique, mesh
  noise.py        Perlin vectorisé maison, fBm, domain warping + 5 styles
  geometric.py    low-poly, hexagones, cercles, rayures, Truchet
ui.py             interface Tkinter (aperçu en direct, curseurs générés depuis StyleSpec.ui)
```

- **Format interne** : `ndarray (H, W, 3) float32` en sRGB [0,1]. Le passage en uint8 n'a lieu
  qu'à l'export, avec un léger tramage qui supprime les bandes dans les dégradés.
- **Reproductibilité** : la seed maître est dérivée en sous-flux indépendants (choix du style,
  paramètres, palette, rendu). Forcer un paramètre ne change donc pas les autres tirages.
- **Performances** : tout est vectorisé, sans boucle par pixel. Le low-poly boucle sur les
  triangles et non sur les pixels. Temps de rendu en 2560x1440 : 0,2 à 1 s pour les dégradés
  et les motifs, 1 à 3 s pour le bruit (le domain warping est le plus coûteux). L'écriture
  du PNG prend environ 0,6 s de plus.
- **Anticrénelage** : les bords nets (bandes, joints, traits, arcs) sont adoucis
  analytiquement sur un pixel, à partir d'une distance signée ou du gradient du champ.
