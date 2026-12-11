# wallgen

Procedural wallpaper generator, 100% local and CPU-only: just **numpy** and **Pillow**.
Images are random but controllable. The same seed with the same parameters always gives
exactly the same image, bit for bit.

## Installation

```bash
python -m pip install -r requirements.txt
```

Requires Python 3.11 or newer. Use `python -m pip` rather than `pip`: on Windows, the `pip`
command is often not on the PATH (for example with the Python install manager or the
Microsoft Store), whereas `python -m pip` always works.

## Quick start

```bash
# One specific image
python wallgen.py --style gradient.radial --palette ocean --seed 42 --size 2560x1440

# 20 random images at your screen resolution (detected automatically)
python wallgen.py --style random --count 20

# A style family: a variant is picked at random
python wallgen.py --style gradient --palette triadic --count 5

# Force some parameters
python wallgen.py --style gradient.conic --param repeats=3 --param twist=0.5 --param mirror=true

# Regenerate an image from its recipe, optionally at another size
python wallgen.py --from-json output/gradient-mesh_neon_s79_2560x1440_pb3bd3d.json --size 3840x2160

# List styles and palettes
python wallgen.py --list

# Composite mode: "style[@palette][:blend[:opacity]]" layers, with post-processing
python wallgen.py --layers "gradient.mesh,geometric.hexagons:multiply:0.5" --palette sunset --grain 0.03 --vignette 0.35
python wallgen.py --layers "scene.landscape@midnight,geometric.waves@ember:soft_light:0.5"
python wallgen.py --style composite --count 10      # random combinations

# Palette variations, and a light + dark version of the same image
python wallgen.py --style scene.landscape --palette sunset --hue-shift 30 --saturation 1.2
python wallgen.py --style geometric.voronoi --palette ocean --mode both

# Save a palette under a name, then use it like a preset
python wallgen.py --palette ocean --hue-shift 40 --save-palette lagoon
python wallgen.py --palette lagoon --count 5

# Retro dithering
python wallgen.py --style gradient.mesh --dither bayer --dither-levels 3

# Graphical interface with live preview
python ui.py            # or: python wallgen.py --ui
```

Each image is written to `output/` (change it with `--out`), together with a `.json` file
holding the full recipe (seed, size, style, parameters, palette colors, variations,
post-processing). The file name contains the style, palette, seed, size and a short hash of
those settings, for example `gradient-radial_ocean_s42_2560x1440_p3de695.png`, plus `_day` or
`_night` for those moods.

With `--count N`, the seeds used are `seed, seed+1, …, seed+N-1`.

## Graphical interface

`python ui.py` opens a window with a live preview of the image and a settings panel. The
interface labels are currently in French; the English meaning is given in parentheses below.

- **Style, palette, seed**: the *Image…* button extracts a palette from a photo. *Éditer…*
  (Edit) opens the palette editor; *Mélanger* (Shuffle) and *Inverser* (Reverse) change the
  order of the colors. *Nouvelle* (New) draws a new seed. With *Garder les paramètres* (Keep parameters) checked, changing
  the seed only changes the internal random draws (positions, orientations…), not your
  settings.
- **Parameters**: one slider, checkbox or drop-down per style parameter, generated
  automatically. The preview is re-rendered in the background without freezing the window.
  Above them, two collapsible sections: *Post-traitement* (post-processing) and *Variations
  de palette* (palette variations: hue, saturation, lightness, day/night mood).
- **Palette editor**: add, remove, reorder (↑ ↓ ✕) and pick colors (color chooser or hex
  code). Changes are applied live. *Enregistrer* (Save) stores the palette under a name in
  `user_palettes.json`; it then appears in the menus and works on the command line
  (`--palette name`). *Supprimer* (Delete) removes it.
- **Export**: *Exporter PNG* (Export PNG) renders the image at the export size (PNG + JSON in
  `output/`). *Copier commande CLI* (Copy CLI command) puts the command that exactly
  reproduces the image on the clipboard. *Exporter jour + nuit* (Export day + night) writes a
  light and a dark version of the current image. *Ouvrir une recette JSON…* (Open a JSON
  recipe) reloads an image you already generated so you can tweak it.

The preview matches the export: all sizes (tiles, strokes, noise scales) are relative to the
image rather than expressed in pixels.

## Palettes (`--palette`)

| Form | Example | Effect |
|---|---|---|
| Preset | `sunset`, `ocean`, `forest`, `neon`, `pastel`, `desert`, `aurora`, `ember`, `midnight`, `mono` | Fixed named palette |
| Saved | `lagoon` | A palette saved with `--save-palette` or the UI editor (`user_palettes.json`) |
| Harmonious | `complementary`, `analogous`, `triadic`, `split`, `tetradic`, `monochrome` | Generated in OKLCH from a random base hue |
| Image | `image:photo.jpg` or `image:photo.jpg:7` | Dominant colors extracted with k-means |
| Explicit | `#ff6b6b,#feca57,#48dbfb` (or `+` between colors) | The colors you give |
| Random | `random` (default) | Preset or harmonious |

Gradients are interpolated in **OKLab**, a perceptually uniform color space, with a
Catmull-Rom spline (`interp=spline`, or `linear` / `smooth`). Transitions stay bright, with no
gray zone in the middle.

### Variations and day/night

| CLI option | Effect |
|---|---|
| `--hue-shift 40` | Rotates every hue (degrees, OKLCH) |
| `--saturation 1.3` | Chroma factor: `0` = grays, `1` = unchanged |
| `--lightness -0.1` | Shifts lightness (OKLab L) |
| `--mode day` / `night` | Squeezes lightness into a light or a dark range, keeping the order of the colors: the same image, as a light or a dark wallpaper |
| `--mode both` | Exports both the `_day` and the `_night` version |
| `--palette-order reversed` / `shuffled` | Order of the colors (baked into the recipe) |
| `--save-palette NAME` | Saves the resulting palette (variations included, mood excluded) |

Variations are stored in the recipe (`palette_adjust` key) and applied at render time, also
to the layers of a composite that have their own palette. Gamut mapping reduces chroma until
each color is displayable, so hue and lightness are preserved.

## Styles

| Style | Main parameters |
|---|---|
| `gradient.linear` | `angle` (°), `repeat` (mirrored repeats), `reverse`, `interp` |
| `gradient.radial` | `center` [x,y] ∈ [0,1], `radius`, `ratio` (ellipse), `angle`, `falloff`, `repeat`, `reverse` |
| `gradient.conic` | `center`, `offset` (°), `repeats`, `twist` (spiral), `mirror`, `reverse` |
| `gradient.mesh` | `points` (number of colored points), `power` (2 = very soft, 4+ = more distinct) |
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
| `geometric.voronoi` | `cells`, `jitter`, `mode` (cells / stained / cracked), `edge_width`, `edge_color`, `shading` |
| `geometric.waves` | `sources`, `wavelength`, `spread`, `decay`, `mode` (smooth / bands), `levels` |
| `noise.flow` | `density` (strokes), `length`, `scale`, `curl`, `width`, `opacity`, `background`, `color_by` |
| `scene.landscape` | `layers`, `horizon`, `amplitude`, `roughness`, `kind` (mountains / hills / mixed), `haze`, `mist`, `sun_pos`, `sun_size` |

- **Voronoi** computes the exact distance to the cell borders (bisector method), so the
  lead lines of the stained glass and the cracks are anti-aliased at any size.
- **Flow field** moves all particles together through an fBm angle field (vectorized over
  particles), then draws the strokes with 2x supersampling. Its cost grows with
  density × length × width; random settings stay around 1 to 1.5 s, the slider maxima reach
  about 5 s.
- **Landscape** reads the palette from dark to light: near ridges take the dark colors, sky
  and haze the light ones. With `--mode night`, the same landscape becomes a night scene.

Noise styles also have a `render_scale` parameter: the noise is computed at a reduced
resolution and then upscaled, which is invisible on smooth noise and much faster. The default
is `0.5` (`0.4` for `noise.warp`, `0.35` for noise layers in composite mode). Set it to `1.0`
for maximum quality.

## Composite mode (`composite.layers`)

Several layers are stacked. Each layer is a full style with its own parameters and its own
seed, so adding or removing a layer does not change the others.

- **Blend modes**: `normal`, `multiply` (darkens), `screen` (lightens), `overlay` (contrast),
  `soft_light` (gentle contrast).
- **Per layer**: `opacity`, `mask` (`none`, `linear`, `radial` or `noise`: where the layer
  shows), `mask_angle`, `mask_invert`, `reverse_palette` (reversed palette, for contrast),
  and an optional `palette` of its own (otherwise the global one is used).
- **CLI**: `--layers "background,layer@palette:blend:opacity,…"`. A family name (`noise`,
  `geometric`…) picks a random variant. `@palette` accepts anything `--palette` accepts;
  separate explicit colors with `+` (the comma separates layers), for example
  `geometric.hexagons@#101020+#f0c080:multiply:0.5`. Without `--layers`, `--style composite`
  picks a background and one or two top layers (sometimes with a palette of their own).
- **UI**: a layer editor. You can change a layer's style and palette (menu or *Éditer…*),
  draw new parameters (↻), reorder (↑ ↓), delete (✕), add a layer, and expand each layer's
  parameters.

For a composition, *Copier commande CLI* saves the JSON recipe and copies the matching
`--from-json` command, which is easier to read than a line of nested parameters.

## Post-processing

| CLI option | Effect |
|---|---|
| `--blur 2` | Soft Gaussian blur. The radius is in thousandths of the image height, so it looks the same in the preview and the export |
| `--vignette 0.35` | Darkens the edges, with an elliptical shape that follows the image ratio |
| `--grain 0.03` | Film grain, stronger in the midtones. Add `--grain-color` for colored grain |
| `--dither bayer` | Ordered dithering (8x8 Bayer matrix): `--dither-levels` levels per channel (2 = 8 colors), on "big pixels" of `--dither-size` thousandths of the height |
| `--dither halftone` | Halftone print: one dot per cell on a 45° grid, sized by the darkness of the image, on cream paper (`--dither-size` sets the dot size) |

Effects are applied in that order (blur, vignette, grain, dithering). These settings are
saved in the JSON (`postfx` key). With `--from-json`, options passed on the
command line override those of the recipe. Grain is a per-pixel effect, so it looks stronger
in the downscaled preview than in the export.

## Architecture

```
wallgen.py        CLI: recipe (all random choices frozen) -> render -> PNG + JSON
palettes.py       OKLab/OKLCH, presets, saved palettes, harmonies, image extraction, variations
utils.py          coordinate grids, derived seeds, screen size, I/O
styles/
  base.py         RenderContext, StyleSpec
  __init__.py     style registry
  gradients.py    linear, radial, conic, mesh
  noise.py        hand-written vectorized Perlin, fBm, domain warping + 6 styles (incl. flow field)
  geometric.py    low-poly, hexagons, circles, stripes, Truchet, Voronoi, waves
  scene.py        layered landscape
  composite.py    layers, blend modes, masks, per-layer palettes
postfx.py         blur (3 box blurs via cumulative sums), vignette, grain, Bayer / halftone
ui.py             Tkinter UI (live preview, sliders generated from StyleSpec.ui, palette editor)
user_palettes.json  your saved palettes (created on first save, ignored by git)
```

- **Internal format**: `ndarray (H, W, 3) float32` in sRGB [0,1]. Conversion to uint8 only
  happens on export, with light dithering that removes banding in gradients.
- **Reproducibility**: the master seed is split into independent sub-streams (style choice,
  parameters, palette, rendering, post-processing). Forcing one parameter therefore does not
  change the other random draws. Recipes written by older versions still render identically
  (neutral variations leave the palette untouched).
- **Performance**: everything is vectorized, with no per-pixel loop; low-poly loops over
  triangles, not pixels. Render times at 2560x1440: 0.2 to 1.5 s for gradients and patterns
  (Voronoi is the most expensive), 1 to 2.5 s for noise and the flow field, 1 to 2 s for the
  landscape, 1 to 4 s for composite mode with post-processing. The worst case measured (domain warping + 2 layers + blur, vignette
  and grain) has a median of 3.7 to 4 s. Writing the PNG takes about 0.6 s more.
- **Blur**: Pillow cannot blur a floating-point image, so we chain 3 box blurs computed with
  cumulative sums. This approximates a Gaussian at a cost independent of the radius. Above
  2 px, the blur is computed at half resolution.
- **Anti-aliasing**: hard edges (bands, joints, strokes, arcs) are smoothed analytically over
  one pixel, from a signed distance or from the field's gradient.
