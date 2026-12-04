"""Interface locale Tkinter : aperçu en direct et curseurs de paramètres.

Lancement : ``python ui.py`` (ou ``python wallgen.py --ui``).

Fonctionnement :
- L'état courant est une recette (comme les JSON de la CLI). Chaque modification
  la met à jour et planifie un rendu d'aperçu, regroupé sur ~120 ms pour ne pas
  recalculer à chaque pixel de déplacement d'un curseur.
- Le rendu tourne dans un thread de travail : l'interface ne gèle jamais. Un seul
  rendu à la fois ; s'il arrive des modifications pendant un rendu, on relance
  avec l'état le plus récent dès qu'il se termine.
- Toutes les tailles des styles sont relatives à l'image : l'aperçu est fidèle
  à l'export pleine résolution.
"""

from __future__ import annotations

import copy
import json
import queue
import secrets
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

import postfx
import styles
import wallgen
from palettes import PRESETS, SCHEMES, Palette
from styles.composite import BLEND_MODES, LAYER_STYLES, MASKS, new_layer
from utils import DEFAULT_SIZE, build_filename, detect_screen_size, parse_size, save_output, to_uint8

PALETTE_CHOICES = ["random", *PRESETS, *SCHEMES]

# Contrôles du post-traitement et des propriétés de couche (même format que StyleSpec.ui)
FX_UI = {
    "blur": ("float", 0.0, 10.0),
    "vignette": ("float", 0.0, 1.0),
    "grain": ("float", 0.0, 0.12),
    "grain_mono": ("bool",),
}
FX_LABELS = {"blur": "flou (‰)", "vignette": "vignette", "grain": "grain", "grain_mono": "grain mono"}
LAYER_UI = {
    "blend": ("choice", list(BLEND_MODES)),
    "opacity": ("float", 0.0, 1.0),
    "mask": ("choice", MASKS),
    "mask_angle": ("float", 0.0, 360.0),
    "mask_invert": ("bool",),
    "reverse_palette": ("bool",),
}
PREVIEW_DEBOUNCE_MS = 120
OUT_DIR = Path("output")


class ScrollFrame(ttk.Frame):
    """Cadre vertical défilant (les styles ont un nombre variable de paramètres)."""

    def __init__(self, master, width: int):
        super().__init__(master)
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(win, width=e.width))
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        # Molette : uniquement quand la souris survole le panneau
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_wheel(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        while w is not None:
            if w is self:
                self.canvas.yview_scroll(int(-e.delta / 120), "units")
                return
            w = w.master


class WallgenApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("wallgen")
        # Fenêtre adaptée à l'écran (maximisée sous Windows)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1440, sw - 40)}x{min(860, sh - 80)}+10+10")
        root.minsize(800, 500)
        try:
            root.state("zoomed")
        except tk.TclError:
            pass

        export = detect_screen_size() or DEFAULT_SIZE
        self.seed = secrets.randbelow(2**31)
        self.style = "noise.warp"
        self.palette_spec = "random"
        self.recipe = wallgen.build_recipe(self.style, self.palette_spec, self.seed, export)
        self.fx = {"blur": 0.0, "vignette": 0.0, "grain": 0.0, "grain_mono": True}
        self.recipe["postfx"] = self.fx
        self._expanded_layers: set[int] = set()  # couches dont on affiche les paramètres

        # État du rendu en arrière-plan
        self._results: queue.Queue = queue.Queue()
        self._busy = False
        self._dirty = False
        self._after_id = None
        self._version = 0
        self._preview_box = (960, 540)
        self._photo = None
        self._building = False
        self._export_note = ""  # rappel du dernier export, gardé dans la barre d'état

        self._build_layout(export)
        self._rebuild_param_widgets()
        self._update_swatch()
        self.root.after(30, self._poll_results)
        self.schedule_preview()

    # ------------------------------------------------------------------
    # Construction de l'interface
    # ------------------------------------------------------------------

    def _build_layout(self, export_size):
        left = ttk.Frame(self.root, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.root, padding=8)
        right.pack(side="left", fill="both", expand=True)

        # --- Style ---
        top = ttk.Frame(left)
        top.pack(fill="x")
        ttk.Label(top, text="Style").grid(row=0, column=0, sticky="w")
        self.style_var = tk.StringVar(value=self.style)
        cb = ttk.Combobox(top, textvariable=self.style_var, values=styles.list_styles(),
                          state="readonly", width=26)
        cb.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self.on_style_change())
        self.style_desc = ttk.Label(top, text="", foreground="#666", wraplength=330)
        self.style_desc.grid(row=1, column=0, columnspan=3, sticky="w")

        # --- Palette ---
        ttk.Label(top, text="Palette").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.palette_var = tk.StringVar(value=self.palette_spec)
        pcb = ttk.Combobox(top, textvariable=self.palette_var, values=PALETTE_CHOICES, width=18)
        pcb.grid(row=2, column=1, sticky="ew", pady=(8, 0))
        pcb.bind("<<ComboboxSelected>>", lambda e: self.on_palette_change())
        pcb.bind("<Return>", lambda e: self.on_palette_change())
        ttk.Button(top, text="Image…", width=8, command=self.pick_image_palette).grid(
            row=2, column=2, padx=(4, 0), pady=(8, 0))
        self.swatch = tk.Label(top, borderwidth=0)
        self.swatch.grid(row=3, column=0, columnspan=3, sticky="ew", pady=4)
        self.palette_name = ttk.Label(top, text="", foreground="#666")
        self.palette_name.grid(row=4, column=0, columnspan=3, sticky="w")

        # --- Seed ---
        ttk.Label(top, text="Seed").grid(row=5, column=0, sticky="w", pady=(8, 0))
        self.seed_var = tk.StringVar(value=str(self.seed))
        se = ttk.Entry(top, textvariable=self.seed_var, width=14)
        se.grid(row=5, column=1, sticky="ew", pady=(8, 0))
        se.bind("<Return>", lambda e: self.on_seed_change())
        se.bind("<FocusOut>", lambda e: self.on_seed_change())
        ttk.Button(top, text="Nouvelle", width=10, command=self.new_seed).grid(
            row=5, column=2, padx=(4, 0), pady=(8, 0))
        self.keep_params = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Garder les paramètres en changeant de seed",
                        variable=self.keep_params).grid(row=6, column=0, columnspan=3, sticky="w")

        row = ttk.Frame(top)
        row.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Button(row, text="Tout au hasard", command=self.randomize_all).pack(side="left")
        ttk.Button(row, text="Défauts", command=self.reset_defaults).pack(side="left", padx=4)
        top.columnconfigure(1, weight=1)

        # --- Export (packé en bas en premier : reste visible même sur un petit écran) ---
        bottom = ttk.Frame(left)
        bottom.pack(side="bottom", fill="x")
        ttk.Separator(left).pack(side="bottom", fill="x", pady=8)
        ttk.Label(bottom, text="Taille d'export").grid(row=0, column=0, sticky="w")
        self.size_var = tk.StringVar(value=f"{export_size[0]}x{export_size[1]}")
        sz = ttk.Entry(bottom, textvariable=self.size_var, width=12)
        sz.grid(row=0, column=1, sticky="w", padx=4)
        sz.bind("<Return>", lambda e: self.on_size_change())
        sz.bind("<FocusOut>", lambda e: self.on_size_change())
        self.export_btn = ttk.Button(bottom, text="Exporter PNG", command=self.export)
        self.export_btn.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(bottom, text="Copier commande CLI", command=self.copy_cli).grid(
            row=1, column=1, sticky="ew", padx=4, pady=(6, 0))
        ttk.Button(bottom, text="Ouvrir une recette JSON…", command=self.open_json).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        # --- Paramètres du style (dynamiques, zone défilante qui prend la place restante) ---
        ttk.Separator(left).pack(fill="x", pady=8)
        ttk.Label(left, text="Paramètres", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.params_box = ScrollFrame(left, width=340)
        self.params_box.pack(fill="both", expand=True)

        # --- Aperçu ---
        self.preview = tk.Label(right, background="#1e1e1e", anchor="center")
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Configure>", self._on_preview_resize)
        self.status = ttk.Label(right, text="", anchor="w")
        self.status.pack(fill="x", pady=(6, 0))

    def _rebuild_param_widgets(self):
        """(Re)crée les contrôles : post-traitement, puis un contrôle par paramètre du
        style (d'après StyleSpec.ui), ou l'éditeur de couches pour le mode combiné."""
        self._building = True
        yview = self.params_box.canvas.yview()[0]
        box = self.params_box.inner
        for w in box.winfo_children():
            w.destroy()
        spec = styles.get_style(self.recipe["style"])
        self.style_desc.configure(text=spec.description)

        # Post-traitement (commun à tous les styles)
        fxf = ttk.LabelFrame(box, text="Post-traitement", padding=4)
        fxf.pack(fill="x", pady=(0, 6))
        self._controls(fxf, self.fx, FX_UI, labels=FX_LABELS)

        params = self.recipe["params"]
        if spec.ui.get("layers") == ("layers",):
            self._build_layers_editor(box, params["layers"])
        else:
            pf = ttk.Frame(box)
            pf.pack(fill="x")
            self._controls(pf, params, spec.ui)

        self._building = False
        self.root.after_idle(lambda: self.params_box.canvas.yview_moveto(yview))

    def _controls(self, parent, target: dict, ui_spec: dict, *, keys=None, labels=None):
        """Une ligne « nom + contrôle » par clé de target ; chaque modification
        écrit dans target puis relance l'aperçu."""
        for r, key in enumerate(keys or list(target.keys())):
            value = target[key]
            kind = ui_spec.get(key, self._infer_ui(value))
            text = (labels or {}).get(key, key)
            ttk.Label(parent, text=text).grid(row=r, column=0, sticky="nw", padx=(0, 6), pady=3)
            self._make_control(parent, r, value, kind,
                               lambda v, d=target, k=key: self._set_value(d, k, v))
        parent.columnconfigure(1, weight=1)

    @staticmethod
    def _infer_ui(value):
        if isinstance(value, bool):
            return ("bool",)
        if isinstance(value, int):
            return ("int", 0, max(10, value * 2))
        if isinstance(value, float):
            return ("float", 0.0, max(1.0, value * 2))
        return ("choice", [value])

    def _make_control(self, box, r, value, kind, on_change):
        t = kind[0]
        if t in ("float", "int"):
            lo, hi = kind[1], kind[2]
            res = 1 if t == "int" else self._nice_resolution(lo, hi)
            var = tk.DoubleVar(value=value)
            tk.Scale(box, from_=lo, to=hi, resolution=res, orient="horizontal",
                     variable=var, showvalue=True, length=200, highlightthickness=0,
                     command=lambda v, tt=t: on_change(
                         int(round(float(v))) if tt == "int" else round(float(v), 5))
                     ).grid(row=r, column=1, sticky="ew")
        elif t == "bool":
            var = tk.BooleanVar(value=bool(value))
            ttk.Checkbutton(box, variable=var, command=lambda v=var: on_change(bool(v.get()))).grid(
                row=r, column=1, sticky="w")
        elif t == "choice":
            var = tk.StringVar(value=str(value))
            cb = ttk.Combobox(box, textvariable=var, values=list(kind[1]), state="readonly", width=14)
            cb.grid(row=r, column=1, sticky="w")
            cb.bind("<<ComboboxSelected>>", lambda e, v=var: on_change(v.get()))
        elif t == "point":
            fr = ttk.Frame(box)
            fr.grid(row=r, column=1, sticky="ew")
            current = list(value)

            def set_axis(idx, v):
                current[idx] = round(v, 4)
                on_change(list(current))

            for i, axis in enumerate("xy"):
                var = tk.DoubleVar(value=value[i])
                tk.Scale(fr, from_=0.0, to=1.0, resolution=0.01, orient="horizontal", label=axis,
                         variable=var, length=200, highlightthickness=0,
                         command=lambda v, idx=i: set_axis(idx, float(v))).pack(fill="x")

    @staticmethod
    def _nice_resolution(lo, hi):
        """Pas du curseur : ~200 crans, arrondi à une puissance de 10."""
        step = (hi - lo) / 200.0
        return float(10 ** np.floor(np.log10(step))) if step > 0 else 0.01

    # ------------------------------------------------------------------
    # Éditeur de couches (mode combiné)
    # ------------------------------------------------------------------

    def _build_layers_editor(self, box, layers):
        for i, layer in enumerate(layers):
            title = f"Couche {i + 1}" + ("  (fond)" if i == 0 else "")
            lf = ttk.LabelFrame(box, text=title, padding=4)
            lf.pack(fill="x", pady=4)

            hdr = ttk.Frame(lf)
            hdr.pack(fill="x")
            sv = tk.StringVar(value=layer["style"])
            cb = ttk.Combobox(hdr, textvariable=sv, values=sorted(LAYER_STYLES), state="readonly",
                              width=20)
            cb.pack(side="left")
            cb.bind("<<ComboboxSelected>>", lambda e, i=i, v=sv: self._layer_set_style(i, v.get()))
            for txt, cmd in (("✕", self._layer_delete), ("↓", lambda i: self._layer_move(i, 1)),
                             ("↑", lambda i: self._layer_move(i, -1)), ("↻", self._layer_reroll)):
                ttk.Button(hdr, text=txt, width=3, command=lambda i=i, c=cmd: c(i)).pack(side="right")

            props = ttk.Frame(lf)
            props.pack(fill="x", pady=(4, 0))
            keys = (["reverse_palette"] if i == 0 else
                    ["blend", "opacity", "mask", "mask_angle", "mask_invert", "reverse_palette"])
            self._controls(props, layer, LAYER_UI, keys=keys,
                           labels={"reverse_palette": "palette inversée", "mask_invert": "masque inversé",
                                   "mask_angle": "angle masque", "blend": "fusion", "opacity": "opacité",
                                   "mask": "masque"})

            expanded = i in self._expanded_layers
            ttk.Button(lf, text=("▾ " if expanded else "▸ ") + "paramètres du style",
                       command=lambda i=i: self._layer_toggle(i)).pack(anchor="w", pady=(4, 0))
            if expanded:
                pf = ttk.Frame(lf, padding=(12, 0, 0, 0))
                pf.pack(fill="x")
                self._controls(pf, layer["params"], LAYER_STYLES[layer["style"]].ui)

        ttk.Button(box, text="+ Ajouter une couche", command=self._layer_add).pack(fill="x", pady=4)

    def _layers(self) -> list[dict]:
        return self.recipe["params"]["layers"]

    def _layers_changed(self):
        self._rebuild_param_widgets()
        self.schedule_preview()

    def _layer_set_style(self, i, style):
        layer = self._layers()[i]
        fresh = new_layer(style, np.random.default_rng(layer["seed"]))
        layer["style"], layer["params"] = style, fresh["params"]
        self._layers_changed()

    def _layer_reroll(self, i):
        """Nouvelle seed et nouveaux paramètres aléatoires pour cette couche."""
        layer = self._layers()[i]
        layer["seed"] = secrets.randbelow(2**31)
        fresh = new_layer(layer["style"], np.random.default_rng(layer["seed"]))
        layer["params"] = fresh["params"]
        self._layers_changed()

    def _layer_move(self, i, d):
        layers = self._layers()
        j = i + d
        if 0 <= j < len(layers):
            layers[i], layers[j] = layers[j], layers[i]
            self._expanded_layers = {j if k == i else i if k == j else k for k in self._expanded_layers}
            self._layers_changed()

    def _layer_delete(self, i):
        layers = self._layers()
        if len(layers) <= 1:
            self.status.configure(text="⚠ Il faut garder au moins une couche")
            return
        del layers[i]
        self._expanded_layers = {k - (k > i) for k in self._expanded_layers if k != i}
        self._layers_changed()

    def _layer_add(self):
        rng = np.random.default_rng(secrets.randbelow(2**31))
        style = str(rng.choice(sorted(n for n in LAYER_STYLES if n.startswith("geometric."))))
        self._layers().append(new_layer(style, rng, blend_mode="overlay", opacity=0.5))
        self._layers_changed()

    def _layer_toggle(self, i):
        self._expanded_layers ^= {i}
        self._rebuild_param_widgets()

    # ------------------------------------------------------------------
    # Réactions aux modifications
    # ------------------------------------------------------------------

    def _set_value(self, target: dict, key, value):
        if self._building:
            return
        if target.get(key) != value:
            target[key] = value
            self.schedule_preview()

    def _export_size(self):
        return tuple(self.recipe["size"])

    def _rebuild_recipe(self, *, keep_params: bool):
        old = self.recipe
        new = wallgen.build_recipe(self.style, self.palette_spec, self.seed, self._export_size())
        if keep_params and new["style"] == old["style"]:
            new["params"] = old["params"]
        new["postfx"] = self.fx
        if new["style"] != old["style"] or not keep_params:
            self._expanded_layers = set()
        self.recipe = new
        self._update_swatch()
        if not keep_params or new["style"] != old["style"]:
            self._rebuild_param_widgets()
        self.schedule_preview()

    def on_style_change(self):
        self.style = self.style_var.get()
        self._rebuild_recipe(keep_params=False)

    def on_palette_change(self):
        spec = self.palette_var.get().strip()
        try:
            new = wallgen.build_recipe(self.style, spec, self.seed, self._export_size())
        except (ValueError, KeyError, FileNotFoundError) as e:
            self.status.configure(text=f"⚠ {e}")
            return
        self.palette_spec = spec
        self.recipe["palette"] = new["palette"]  # les paramètres sont conservés
        self._update_swatch()
        self.schedule_preview()

    def pick_image_palette(self):
        path = filedialog.askopenfilename(
            title="Extraire une palette depuis une image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Tous", "*.*")])
        if path:
            self.palette_var.set(f"image:{path}:6")
            self.on_palette_change()

    def on_seed_change(self):
        try:
            seed = int(self.seed_var.get())
        except ValueError:
            self.seed_var.set(str(self.seed))
            return
        if seed != self.seed:
            self.seed = seed
            self._rebuild_recipe(keep_params=self.keep_params.get())

    def new_seed(self):
        self.seed_var.set(str(secrets.randbelow(2**31)))
        self.on_seed_change()

    def randomize_all(self):
        """Nouvelle seed, style et palette au hasard (l'état « random » est respecté)."""
        self.seed = secrets.randbelow(2**31)
        self.seed_var.set(str(self.seed))
        rng = np.random.default_rng(self.seed)
        self.style = str(rng.choice(styles.list_styles()))
        self.style_var.set(self.style)
        self.palette_spec = "random"
        self.palette_var.set("random")
        self._rebuild_recipe(keep_params=False)

    def reset_defaults(self):
        self.recipe["params"] = copy.deepcopy(styles.get_style(self.recipe["style"]).defaults)
        self._expanded_layers = set()
        self._rebuild_param_widgets()
        self.schedule_preview()

    def on_size_change(self):
        try:
            size = parse_size(self.size_var.get())
        except ValueError as e:
            self.status.configure(text=f"⚠ {e}")
            return
        if list(size) != self.recipe["size"]:
            self.recipe["size"] = list(size)
            self.schedule_preview()

    def _on_preview_resize(self, e):
        box = (max(e.width - 4, 64), max(e.height - 4, 64))
        if box != self._preview_box:
            self._preview_box = box
            self.schedule_preview()

    def _update_swatch(self):
        pal = Palette.from_dict(self.recipe["palette"])
        strip = pal.sample(np.linspace(0, 1, 330, dtype=np.float32))
        img = np.broadcast_to(strip, (18, 330, 3))
        self._swatch_photo = ImageTk.PhotoImage(Image.fromarray(to_uint8(img, dither=False)))
        self.swatch.configure(image=self._swatch_photo)
        self.palette_name.configure(text=f"{pal.name}  ·  {' '.join(self.recipe['palette']['colors'])}")

    # ------------------------------------------------------------------
    # Rendu en arrière-plan
    # ------------------------------------------------------------------

    def _preview_size(self):
        """Plus grande taille qui tient dans la zone d'aperçu, au ratio de l'export."""
        ew, eh = self.recipe["size"]
        bw, bh = self._preview_box
        s = min(bw / ew, bh / eh, 1.0)
        return max(16, int(ew * s)), max(16, int(eh * s))

    def schedule_preview(self):
        self._version += 1
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        self._after_id = self.root.after(PREVIEW_DEBOUNCE_MS, self._start_preview)

    def _start_preview(self):
        self._after_id = None
        if self._busy:
            self._dirty = True  # on relancera à la fin du rendu en cours
            return
        recipe = copy.deepcopy(self.recipe)
        recipe["size"] = list(self._preview_size())
        self._launch(self._version, recipe, kind="preview")

    def _launch(self, version, recipe, kind):
        self._busy = True
        self._dirty = False

        def work():
            t0 = time.perf_counter()
            try:
                img = wallgen.render_recipe(recipe)
                self._results.put((kind, version, recipe, img, time.perf_counter() - t0, None))
            except Exception as exc:  # affiché dans la barre d'état, sans tuer l'interface
                self._results.put((kind, version, recipe, None, 0.0, exc))

        threading.Thread(target=work, daemon=True).start()

    def _poll_results(self):
        try:
            while True:
                kind, version, recipe, img, dt, err = self._results.get_nowait()
                self._busy = False
                if err is not None:
                    self.status.configure(text=f"⚠ Erreur de rendu : {err}")
                elif kind == "preview":
                    self._show_preview(img, recipe, dt)
                else:
                    self._finish_export(img, recipe, dt)
                if self._dirty or (kind == "preview" and version != self._version):
                    self._start_preview()
        except queue.Empty:
            pass
        self.root.after(30, self._poll_results)

    def _show_preview(self, img, recipe, dt):
        self._photo = ImageTk.PhotoImage(Image.fromarray(to_uint8(img)))
        self.preview.configure(image=self._photo)
        w, h = recipe["size"]
        self.status.configure(
            text=f"{recipe['style']}  ·  {recipe['palette']['name']}  ·  seed {recipe['seed']}"
                 f"  ·  aperçu {w}x{h} en {dt:.2f}s{self._export_note}")

    # ------------------------------------------------------------------
    # Export, CLI, JSON
    # ------------------------------------------------------------------

    def export(self):
        if self._busy:
            self.root.after(100, self.export)  # on attend la fin de l'aperçu en cours
            return
        self.on_size_change()
        self.export_btn.configure(state="disabled")
        w, h = self.recipe["size"]
        self.status.configure(text=f"Export {w}x{h} en cours…")
        self._launch(self._version, copy.deepcopy(self.recipe), kind="export")

    def _finish_export(self, img, recipe, dt):
        path = save_output(img, recipe, OUT_DIR)
        self.export_btn.configure(state="normal")
        self._export_note = f"   |   dernier export : {path.name}"
        self.status.configure(text=f"✔ Exporté en {dt:.2f}s : {path.resolve()}")

    def copy_cli(self):
        """Copie la commande qui reproduit l'image courante.

        Pour le mode combiné (couches imbriquées, peu lisibles en ligne de commande),
        on enregistre la recette JSON et on copie la commande --from-json.
        """
        r = self.recipe
        if styles.get_style(r["style"]).family == "composite":
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            path = (OUT_DIR / f"{build_filename(r)}.json").resolve()
            path.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
            cmd = f'python wallgen.py --from-json "{path}"'
        else:
            parts = [
                "python wallgen.py",
                f"--style {r['style']}",
                f'--palette "{self.palette_spec}"',
                f"--seed {r['seed']}",
                f"--size {r['size'][0]}x{r['size'][1]}",
            ]
            for k, v in r["params"].items():
                val = v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))
                parts.append(f'--param "{k}={val}"')
            for k in ("grain", "vignette", "blur"):
                if self.fx.get(k):
                    parts.append(f"--{k} {self.fx[k]}")
            if self.fx.get("grain") and not self.fx.get("grain_mono", True):
                parts.append("--grain-color")
            cmd = " ".join(parts)
        self.root.clipboard_clear()
        self.root.clipboard_append(cmd)
        self.status.configure(text="Commande copiée dans le presse-papiers")

    def open_json(self):
        path = filedialog.askopenfilename(title="Ouvrir une recette", initialdir=OUT_DIR,
                                          filetypes=[("Recette JSON", "*.json")])
        if not path:
            return
        try:
            recipe = wallgen.load_recipe(Path(path))
            styles.get_style(recipe["style"])
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            self.status.configure(text=f"⚠ {e}")
            return
        self.fx = {**{"blur": 0.0, "vignette": 0.0, "grain": 0.0, "grain_mono": True},
                   **recipe.get("postfx", {})}
        recipe["postfx"] = self.fx
        self._expanded_layers = set()
        self.recipe = recipe
        self.style = recipe["style"]
        self.seed = int(recipe["seed"])
        self.palette_spec = ",".join(recipe["palette"]["colors"])
        self.style_var.set(self.style)
        self.seed_var.set(str(self.seed))
        self.palette_var.set(self.palette_spec)
        self.size_var.set(f"{recipe['size'][0]}x{recipe['size'][1]}")
        self._update_swatch()
        self._rebuild_param_widgets()
        self.schedule_preview()


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("vista")
    except tk.TclError:
        pass
    WallgenApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
