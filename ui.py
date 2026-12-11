"""Local Tkinter UI: live preview and parameter sliders.

Launch: ``python ui.py`` (or ``python wallgen.py --ui``).

How it works:
- The current state is a recipe (like the CLI's JSON files). Each change
  updates it and schedules a preview render, debounced over ~120 ms so we do
  not re-render for every pixel a slider moves.
- Rendering runs in a worker thread: the UI never freezes. One render at a
  time; if changes arrive during a render, we start again with the latest
  state as soon as it finishes.
- All style sizes are relative to the image: the preview faithfully matches
  the full-resolution export.
- The palette editor (a separate window) edits the colors live and can save
  them under a name in user_palettes.json, shared with the CLI.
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
from tkinter import colorchooser, filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

import postfx
import styles
import wallgen
from palettes import (
    ADJUST_DEFAULTS,
    MOODS,
    SCHEMES,
    Palette,
    adjust_palette,
    delete_user_palette,
    hex_to_rgb,
    is_identity_adjust,
    palette_names,
    resolve_palette,
    rgb_to_hex,
    save_user_palette,
)
from styles.composite import BLEND_MODES, LAYER_STYLES, MASKS, new_layer
from utils import DEFAULT_SIZE, build_filename, detect_screen_size, parse_size, save_output, to_uint8


def palette_choices() -> list[str]:
    """Palette menu: random, saved palettes, presets, harmonious schemes."""
    return ["random", *palette_names(), *SCHEMES]


GLOBAL_PALETTE = "(globale)"  # layer menu entry: use the recipe's palette

# Controls for post-processing and layer properties (same format as StyleSpec.ui)
FX_UI = {
    "blur": ("float", 0.0, 10.0),
    "vignette": ("float", 0.0, 1.0),
    "grain": ("float", 0.0, 0.12),
    "grain_mono": ("bool",),
    "dither": ("choice", list(postfx.DITHER_MODES)),
    "dither_levels": ("int", 2, 8),
    "dither_size": ("float", 1.0, 15.0),
}
FX_LABELS = {"blur": "flou (‰)", "vignette": "vignette", "grain": "grain", "grain_mono": "grain mono",
             "dither": "dithering", "dither_levels": "niveaux", "dither_size": "taille (‰)"}
FX_DEFAULTS = {k: postfx.DEFAULTS[k] for k in FX_UI}
ADJUST_UI = {
    "hue": ("float", -180.0, 180.0),
    "chroma": ("float", 0.0, 2.0),
    "lightness": ("float", -0.3, 0.3),
    "mode": ("choice", list(MOODS)),
}
ADJUST_LABELS = {"hue": "teinte (°)", "chroma": "saturation", "lightness": "luminosité",
                 "mode": "ambiance"}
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
    """Vertically scrolling frame (styles have a variable number of parameters)."""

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
        # Mouse wheel: only while the pointer is over the panel
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_wheel(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        while w is not None:
            if w is self:
                self.canvas.yview_scroll(int(-e.delta / 120), "units")
                return
            w = w.master


def _strip_image(colors: list[str], width: int, height: int = 18) -> Image.Image:
    pal = Palette.from_hex("strip", colors)
    strip = pal.sample(np.linspace(0, 1, width, dtype=np.float32))
    return Image.fromarray(to_uint8(np.broadcast_to(strip, (height, width, 3)), dither=False))


class PaletteEditor(tk.Toplevel):
    """Palette editing window: add, remove, reorder and pick colors.

    Every change is applied live through on_apply(name, colors). "Enregistrer"
    saves the palette under a name in user_palettes.json (then on_saved(name)),
    which makes it available in the menus and on the command line.
    """

    def __init__(self, master, *, title: str, name: str, colors: list[str], on_apply,
                 on_saved=None):
        super().__init__(master)
        self.title(title)
        self.resizable(False, False)
        self.transient(master)
        # Next to the control panel, over the preview (the controls stay visible)
        self.geometry(f"+{master.winfo_rootx() + 380}+{master.winfo_rooty() + 40}")
        self.colors = list(colors) or ["#000000", "#ffffff"]
        self.on_apply = on_apply
        self.on_saved = on_saved
        self.name_var = tk.StringVar(value=name if name not in ("custom", "") else "")

        body = ttk.Frame(self, padding=10)
        body.pack(fill="both", expand=True)
        self.strip = tk.Label(body, borderwidth=0)
        self.strip.pack(fill="x", pady=(0, 8))
        self.rows = ttk.Frame(body)
        self.rows.pack(fill="x")
        ttk.Button(body, text="+ Ajouter une couleur", command=self.add_color).pack(fill="x", pady=6)

        ttk.Separator(body).pack(fill="x", pady=4)
        save = ttk.Frame(body)
        save.pack(fill="x", pady=(4, 0))
        ttk.Label(save, text="Nom").grid(row=0, column=0, sticky="w")
        ttk.Entry(save, textvariable=self.name_var, width=20).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(save, text="Enregistrer", command=self.save).grid(row=0, column=2)
        ttk.Button(save, text="Supprimer", command=self.delete).grid(row=0, column=3, padx=(4, 0))
        save.columnconfigure(1, weight=1)
        self.msg = ttk.Label(body, text="", foreground="#666", wraplength=330)
        self.msg.pack(fill="x", pady=(6, 0))
        ttk.Button(body, text="Fermer", command=self.destroy).pack(anchor="e", pady=(6, 0))
        self._rebuild()

    def _rebuild(self):
        for w in self.rows.winfo_children():
            w.destroy()
        for i, col in enumerate(self.colors):
            tk.Button(self.rows, background=col, activebackground=col, width=4, relief="groove",
                      command=lambda i=i: self.pick(i)).grid(row=i, column=0, padx=(0, 6), pady=1)
            var = tk.StringVar(value=col)
            e = ttk.Entry(self.rows, textvariable=var, width=10)
            e.grid(row=i, column=1, pady=1)
            e.bind("<Return>", lambda ev, i=i, v=var: self.set_hex(i, v.get()))
            e.bind("<FocusOut>", lambda ev, i=i, v=var: self.set_hex(i, v.get()))
            for c, (txt, cmd) in enumerate((("↑", lambda i=i: self.move(i, -1)),
                                            ("↓", lambda i=i: self.move(i, 1)),
                                            ("✕", lambda i=i: self.remove(i))), start=2):
                ttk.Button(self.rows, text=txt, width=3, command=cmd).grid(row=i, column=c)
        self._photo = ImageTk.PhotoImage(_strip_image(self.colors, 330, 22))
        self.strip.configure(image=self._photo)

    def _changed(self):
        self._rebuild()
        self.on_apply(self.name_var.get().strip() or "custom", list(self.colors))

    def pick(self, i):
        _, hx = colorchooser.askcolor(color=self.colors[i], parent=self, title="Couleur")
        if hx:
            self.colors[i] = hx.lower()
            self._changed()

    def set_hex(self, i, text):
        if i >= len(self.colors):
            return
        try:
            hx = rgb_to_hex(hex_to_rgb(text))
        except ValueError:
            self.msg.configure(text=f"Couleur invalide : {text}")
            return
        if hx != self.colors[i]:
            self.colors[i] = hx
            self._changed()

    def move(self, i, d):
        j = i + d
        if 0 <= j < len(self.colors):
            self.colors[i], self.colors[j] = self.colors[j], self.colors[i]
            self._changed()

    def remove(self, i):
        if len(self.colors) <= 1:
            self.msg.configure(text="Une palette doit garder au moins une couleur")
            return
        del self.colors[i]
        self._changed()

    def add_color(self):
        # Midpoint between the last two colors (or a light gray), then let the user adjust it
        if len(self.colors) >= 2:
            a, b = (np.array(hex_to_rgb(c)) for c in self.colors[-2:])
            new = rgb_to_hex(b + (b - a) * 0.5)
        else:
            new = "#c0c0c0"
        self.colors.append(new)
        self._changed()

    def save(self):
        try:
            name = save_user_palette(self.name_var.get(), self.colors)
        except ValueError as e:
            self.msg.configure(text=f"⚠ {e}")
            return
        self.msg.configure(text=f"Palette « {name} » enregistrée dans user_palettes.json")
        if self.on_saved:
            self.on_saved(name, list(self.colors))

    def delete(self):
        name = self.name_var.get().strip()
        if delete_user_palette(name):
            self.msg.configure(text=f"Palette « {name} » supprimée")
            if self.on_saved:
                self.on_saved(None, list(self.colors))
        else:
            self.msg.configure(text=f"Aucune palette enregistrée nommée « {name} »")


class WallgenApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("wallgen")
        # Window sized to the screen (maximized on Windows)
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
        self.fx = dict(FX_DEFAULTS)
        self.recipe["postfx"] = self.fx
        self.adjust = dict(ADJUST_DEFAULTS)  # palette variations (hue, saturation, mood…)
        self.recipe["palette_adjust"] = self.adjust
        self._expanded_layers: set[int] = set()  # layers whose parameters are shown
        self._editor: PaletteEditor | None = None
        self._open_sections: set[str] = set()  # open sections (post-processing, variations)
        self._export_queue: list[dict] = []
        self._exported: list[Path] = []

        # Background rendering state
        self._results: queue.Queue = queue.Queue()
        self._busy = False
        self._dirty = False
        self._after_id = None
        self._version = 0
        self._preview_box = (960, 540)
        self._photo = None
        self._building = False
        self._export_note = ""  # reminder of the last export, kept in the status bar

        self._build_layout(export)
        self._rebuild_param_widgets()
        self._update_swatch()
        self.root.after(30, self._poll_results)
        self.schedule_preview()

    # ------------------------------------------------------------------
    # Building the UI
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
        pcb = ttk.Combobox(top, textvariable=self.palette_var, values=palette_choices(), width=18)
        pcb.grid(row=2, column=1, sticky="ew", pady=(8, 0))
        self.palette_cb = pcb
        pcb.bind("<<ComboboxSelected>>", lambda e: self.on_palette_change())
        pcb.bind("<Return>", lambda e: self.on_palette_change())
        ttk.Button(top, text="Image…", width=8, command=self.pick_image_palette).grid(
            row=2, column=2, padx=(4, 0), pady=(8, 0))
        self.swatch = tk.Label(top, borderwidth=0)
        self.swatch.grid(row=3, column=0, columnspan=3, sticky="ew", pady=4)
        self.palette_name = ttk.Label(top, text="", foreground="#666", wraplength=330)
        self.palette_name.grid(row=4, column=0, columnspan=3, sticky="w")
        prow = ttk.Frame(top)
        prow.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        ttk.Button(prow, text="Éditer…", command=self.edit_palette).pack(side="left")
        ttk.Button(prow, text="Mélanger", command=self.shuffle_palette).pack(side="left", padx=4)
        ttk.Button(prow, text="Inverser", command=self.reverse_palette).pack(side="left")

        # --- Seed ---
        ttk.Label(top, text="Seed").grid(row=6, column=0, sticky="w", pady=(8, 0))
        self.seed_var = tk.StringVar(value=str(self.seed))
        se = ttk.Entry(top, textvariable=self.seed_var, width=14)
        se.grid(row=6, column=1, sticky="ew", pady=(8, 0))
        se.bind("<Return>", lambda e: self.on_seed_change())
        se.bind("<FocusOut>", lambda e: self.on_seed_change())
        ttk.Button(top, text="Nouvelle", width=10, command=self.new_seed).grid(
            row=6, column=2, padx=(4, 0), pady=(8, 0))
        self.keep_params = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Garder les paramètres en changeant de seed",
                        variable=self.keep_params).grid(row=7, column=0, columnspan=3, sticky="w")

        row = ttk.Frame(top)
        row.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Button(row, text="Tout au hasard", command=self.randomize_all).pack(side="left")
        ttk.Button(row, text="Défauts", command=self.reset_defaults).pack(side="left", padx=4)
        top.columnconfigure(1, weight=1)

        # --- Export (packed at the bottom first: stays visible even on a small screen) ---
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
        self.export_both_btn = ttk.Button(bottom, text="Exporter jour + nuit",
                                          command=self.export_day_night)
        self.export_both_btn.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(bottom, text="Ouvrir une recette JSON…", command=self.open_json).grid(
            row=2, column=1, sticky="ew", padx=4, pady=(4, 0))

        # --- Style parameters (dynamic, scrolling area that takes the remaining space) ---
        ttk.Separator(left).pack(fill="x", pady=8)
        ttk.Label(left, text="Paramètres", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.params_box = ScrollFrame(left, width=340)
        self.params_box.pack(fill="both", expand=True)

        # --- Preview ---
        self.preview = tk.Label(right, background="#1e1e1e", anchor="center")
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Configure>", self._on_preview_resize)
        self.status = ttk.Label(right, text="", anchor="w")
        self.status.pack(fill="x", pady=(6, 0))

    def _rebuild_param_widgets(self):
        """(Re)build the controls: post-processing, then one control per style
        parameter (from StyleSpec.ui), or the layer editor for composite mode."""
        self._building = True
        yview = self.params_box.canvas.yview()[0]
        box = self.params_box.inner
        for w in box.winfo_children():
            w.destroy()
        spec = styles.get_style(self.recipe["style"])
        self.style_desc.configure(text=spec.description)

        # Shared sections, collapsible to leave room for the style parameters
        fx_on = postfx.is_active(self.fx)
        fxf = self._section(box, "fx", "Post-traitement" + ("  (actif)" if fx_on else ""))
        if fxf is not None:
            self._controls(fxf, self.fx, FX_UI, labels=FX_LABELS)
        adj_on = not is_identity_adjust(self.adjust)
        adf = self._section(box, "adjust", "Variations de palette" + ("  (actives)" if adj_on else ""))
        if adf is not None:
            grid = ttk.Frame(adf)
            grid.pack(fill="x")
            self._controls(grid, self.adjust, ADJUST_UI, keys=list(ADJUST_UI), labels=ADJUST_LABELS)
            ttk.Button(adf, text="Neutre", command=self.reset_adjust).pack(anchor="e", pady=(2, 0))

        ttk.Label(box, text="Paramètres du style", font=("Segoe UI", 9, "bold")).pack(
            anchor="w", pady=(6, 2))
        params = self.recipe["params"]
        if spec.ui.get("layers") == ("layers",):
            self._build_layers_editor(box, params["layers"])
        else:
            pf = ttk.Frame(box)
            pf.pack(fill="x")
            self._controls(pf, params, spec.ui)

        self._building = False
        self.root.after_idle(lambda: self.params_box.canvas.yview_moveto(yview))

    def _section(self, box, key: str, title: str):
        """Collapsible section: a toggle button, and the content frame when open (else None)."""
        is_open = key in self._open_sections
        ttk.Button(box, text=("▾ " if is_open else "▸ ") + title,
                   command=lambda: self._toggle_section(key)).pack(fill="x", pady=(0, 2))
        if not is_open:
            return None
        frame = ttk.Frame(box, padding=(8, 2, 4, 6))
        frame.pack(fill="x")
        return frame

    def _toggle_section(self, key: str):
        self._open_sections ^= {key}
        self._rebuild_param_widgets()

    def _controls(self, parent, target: dict, ui_spec: dict, *, keys=None, labels=None):
        """One "name + control" row per key of target; each change writes into
        target and then refreshes the preview."""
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
        """Slider step: ~200 notches, rounded to a power of 10."""
        step = (hi - lo) / 200.0
        return float(10 ** np.floor(np.log10(step))) if step > 0 else 0.01

    # ------------------------------------------------------------------
    # Layer editor (composite mode)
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

            prow = ttk.Frame(lf)
            prow.pack(fill="x", pady=(4, 0))
            ttk.Label(prow, text="palette").pack(side="left", padx=(0, 6))
            pv = tk.StringVar(value=(layer.get("palette") or {}).get("name", GLOBAL_PALETTE))
            pcb = ttk.Combobox(prow, textvariable=pv, values=[GLOBAL_PALETTE, *palette_choices()],
                               width=16)
            pcb.pack(side="left")
            pcb.bind("<<ComboboxSelected>>", lambda e, i=i, v=pv: self._layer_set_palette(i, v))
            pcb.bind("<Return>", lambda e, i=i, v=pv: self._layer_set_palette(i, v))
            ttk.Button(prow, text="Éditer…", width=8,
                       command=lambda i=i, v=pv: self._layer_edit_palette(i, v)).pack(side="left", padx=4)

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
        """New seed and new random parameters for this layer."""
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

    def _layer_set_palette(self, i, var):
        """Own palette for a layer (anything the main menu accepts), or the global one."""
        layer = self._layers()[i]
        spec = var.get().strip()
        if spec in ("", GLOBAL_PALETTE):
            layer["palette"] = None
            var.set(GLOBAL_PALETTE)
        else:
            try:
                layer["palette"] = resolve_palette(spec, np.random.default_rng(layer["seed"])).to_dict()
            except (ValueError, KeyError, FileNotFoundError) as e:
                self.status.configure(text=f"⚠ {e}")
                return
            var.set(layer["palette"]["name"])
        self.schedule_preview()

    def _layer_edit_palette(self, i, var):
        layer = self._layers()[i]
        current = layer.get("palette") or self.recipe["palette"]

        def apply(name, colors):
            layer["palette"] = {"name": name, "colors": colors}
            var.set(name)
            self.schedule_preview()

        self._open_editor(f"Palette de la couche {i + 1}", current, apply)

    # ------------------------------------------------------------------
    # Reacting to changes
    # ------------------------------------------------------------------

    def _set_value(self, target: dict, key, value):
        if self._building:
            return
        if target.get(key) != value:
            target[key] = value
            if target is self.adjust:
                self._update_swatch()
            self.schedule_preview()

    def _export_size(self):
        return tuple(self.recipe["size"])

    def _rebuild_recipe(self, *, keep_params: bool):
        old = self.recipe
        new = wallgen.build_recipe(self.style, self.palette_spec, self.seed, self._export_size())
        if keep_params and new["style"] == old["style"]:
            new["params"] = old["params"]
        new["postfx"] = self.fx
        new["palette_adjust"] = self.adjust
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
        self.recipe["palette"] = new["palette"]  # parameters are kept
        self._update_swatch()
        self.schedule_preview()

    # ------------------------------------------------------------------
    # Palette: editor, shuffle, reverse, variations
    # ------------------------------------------------------------------

    def _set_palette(self, name: str, colors: list[str], spec: str | None = None):
        """Replace the global palette (parameters are kept)."""
        self.recipe["palette"] = {"name": name, "colors": list(colors)}
        self.palette_spec = spec or ",".join(colors)
        self.palette_var.set(self.palette_spec)
        self._update_swatch()
        self.schedule_preview()

    def _refresh_palette_menus(self):
        self.palette_cb.configure(values=palette_choices())
        if styles.get_style(self.recipe["style"]).family == "composite":
            self._rebuild_param_widgets()

    def _open_editor(self, title, palette: dict, on_apply, on_saved=None):
        if self._editor is not None and self._editor.winfo_exists():
            self._editor.destroy()

        def saved(name, colors):
            self._refresh_palette_menus()
            if on_saved:
                on_saved(name, colors)

        self._editor = PaletteEditor(self.root, title=title, name=palette.get("name", ""),
                                     colors=palette["colors"], on_apply=on_apply, on_saved=saved)

    def edit_palette(self):
        def saved(name, colors):
            if name:  # saved under a name: select it, so the CLI command uses that name
                self._set_palette(name, colors, spec=name)

        self._open_editor("Éditeur de palette", self.recipe["palette"],
                          lambda name, colors: self._set_palette(name, colors), saved)

    def shuffle_palette(self):
        pal = self.recipe["palette"]
        cols = list(pal["colors"])
        if len(cols) > 1:
            rng = np.random.default_rng(secrets.randbelow(2**31))
            perm = rng.permutation(len(cols))
            while len(cols) > 2 and list(perm) == list(range(len(cols))):
                perm = rng.permutation(len(cols))
            self._set_palette(pal["name"], [cols[k] for k in perm])

    def reverse_palette(self):
        pal = self.recipe["palette"]
        self._set_palette(pal["name"], pal["colors"][::-1])

    def reset_adjust(self):
        self.adjust.update(ADJUST_DEFAULTS)
        self._update_swatch()
        self._rebuild_param_widgets()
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
        """New seed, random style and palette (the "random" state is honored)."""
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
        """Palette strip, with the variations applied (what the image will use)."""
        pal = adjust_palette(Palette.from_dict(self.recipe["palette"]), self.adjust)
        self._swatch_photo = ImageTk.PhotoImage(_strip_image(pal.to_dict()["colors"], 330))
        self.swatch.configure(image=self._swatch_photo)
        note = "" if is_identity_adjust(self.adjust) else "  (variations appliquées)"
        self.palette_name.configure(
            text=f"{pal.name}  ·  {' '.join(self.recipe['palette']['colors'])}{note}")

    # ------------------------------------------------------------------
    # Background rendering
    # ------------------------------------------------------------------

    def _preview_size(self):
        """Largest size that fits the preview area, at the export's aspect ratio."""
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
            self._dirty = True  # we will restart when the current render ends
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
            except Exception as exc:  # shown in the status bar without killing the UI
                self._results.put((kind, version, recipe, None, 0.0, exc))

        threading.Thread(target=work, daemon=True).start()

    def _poll_results(self):
        try:
            while True:
                kind, version, recipe, img, dt, err = self._results.get_nowait()
                self._busy = False
                if err is not None:
                    self.status.configure(text=f"⚠ Erreur de rendu : {err}")
                    if kind == "export":  # abandon the remaining exports
                        self._export_queue = []
                        self.export_btn.configure(state="normal")
                        self.export_both_btn.configure(state="normal")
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
        mood = (recipe.get("palette_adjust") or {}).get("mode", "normal")
        mood = f"  ·  {mood}" if mood != "normal" else ""
        self.status.configure(
            text=f"{recipe['style']}  ·  {recipe['palette']['name']}{mood}  ·  seed {recipe['seed']}"
                 f"  ·  aperçu {w}x{h} en {dt:.2f}s{self._export_note}")

    # ------------------------------------------------------------------
    # Export, CLI, JSON
    # ------------------------------------------------------------------

    def _snapshot(self) -> dict:
        """Copy of the current recipe, as saved: neutral variations are dropped
        (same JSON as the CLI would write)."""
        r = copy.deepcopy(self.recipe)
        if is_identity_adjust(r.get("palette_adjust")):
            r.pop("palette_adjust", None)
        return r

    def export(self):
        self.on_size_change()
        self._queue_exports([self._snapshot()])

    def export_day_night(self):
        """Two exports of the same image: light (day) and dark (night) moods."""
        self.on_size_change()
        snap = self._snapshot()
        self._queue_exports([wallgen.with_mood(snap, m) for m in ("day", "night")])

    def _queue_exports(self, recipes: list[dict]):
        if self._export_queue:
            return  # an export is already running
        self._export_queue = list(recipes)
        self._exported = []
        self.export_btn.configure(state="disabled")
        self.export_both_btn.configure(state="disabled")
        self._next_export()

    def _next_export(self):
        if self._busy:
            self.root.after(100, self._next_export)  # wait for the current preview to finish
            return
        recipe = self._export_queue[0]
        w, h = recipe["size"]
        mood = (recipe.get("palette_adjust") or {}).get("mode", "normal")
        extra = f" ({mood})" if mood != "normal" else ""
        self.status.configure(text=f"Export {w}x{h}{extra} en cours…")
        self._launch(self._version, recipe, kind="export")

    def _finish_export(self, img, recipe, dt):
        path = save_output(img, recipe, OUT_DIR)
        self._exported.append(path)
        self._export_queue.pop(0)
        if self._export_queue:
            self._next_export()
            return
        self.export_btn.configure(state="normal")
        self.export_both_btn.configure(state="normal")
        names = " + ".join(p.name for p in self._exported)
        self._export_note = f"   |   dernier export : {names}"
        self.status.configure(text=f"✔ Exporté en {dt:.2f}s : {self._exported[-1].resolve()}"
                                   + (f" (+{len(self._exported) - 1})" if len(self._exported) > 1 else ""))

    def copy_cli(self):
        """Copy the command that reproduces the current image.

        For composite mode (nested layers, hard to read on a command line), we
        save the JSON recipe and copy the --from-json command instead.
        """
        r = self._snapshot()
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
            if self.fx.get("dither", "none") != "none":
                parts.append(f"--dither {self.fx['dither']} --dither-levels {self.fx['dither_levels']}"
                             f" --dither-size {self.fx['dither_size']}")
            a = self.adjust
            for flag, key, neutral in (("--hue-shift", "hue", 0.0), ("--saturation", "chroma", 1.0),
                                       ("--lightness", "lightness", 0.0)):
                if a[key] != neutral:
                    parts.append(f"{flag} {a[key]}")
            if a["mode"] != "normal":
                parts.append(f"--mode {a['mode']}")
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
        self.fx = {**FX_DEFAULTS, **recipe.get("postfx", {})}
        recipe["postfx"] = self.fx
        self.adjust = {**ADJUST_DEFAULTS, **recipe.get("palette_adjust", {})}
        recipe["palette_adjust"] = self.adjust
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
