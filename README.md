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
```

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

Les familles `noise`, `geometric` et `composite`, ainsi que le post-traitement et l'interface
graphique, arrivent dans les prochaines étapes.

## Architecture

```
wallgen.py        CLI : recette (tous les choix aléatoires figés) -> rendu -> PNG + JSON
palettes.py       OKLab/OKLCH, palettes prédéfinies, harmonies, extraction depuis une image
utils.py          grilles de coordonnées, seeds dérivées, taille d'écran, E/S
styles/
  base.py         RenderContext, StyleSpec
  __init__.py     registre des styles
  gradients.py    linéaire, radial, conique, mesh
```

- **Format interne** : `ndarray (H, W, 3) float32` en sRGB [0,1]. Le passage en uint8 n'a lieu
  qu'à l'export, avec un léger tramage qui supprime les bandes dans les dégradés.
- **Reproductibilité** : la seed maître est dérivée en sous-flux indépendants (choix du style,
  paramètres, palette, rendu). Forcer un paramètre ne change donc pas les autres tirages.
- **Performances** : tout est vectorisé. Une image 2560x1440 se rend en 0,1 à 0,9 s.
  L'écriture du PNG prend environ 0,6 s de plus.
