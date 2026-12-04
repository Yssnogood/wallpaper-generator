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

import styles
import wallgen
from palettes import PRESETS, SCHEMES, Palette
from utils import DEFAULT_SIZE, detect_screen_size, parse_size, save_output, to_uint8

PALETTE_CHOICES = ["random", *PRESETS, *SCHEMES]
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

        # État du rendu en arrière-plan
        self._results: queue.Queue = queue.Queue()
        self._busy = False
        self._dirty = False
        self._after_id = None
        self._version = 0
        self._preview_box = (960, 540)
        self._photo = None
        self._building = False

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
        """(Re)crée un contrôle par paramètre, d'après StyleSpec.ui."""
        self._building = True
        box = self.params_box.inner
        for w in box.winfo_children():
            w.destroy()
        spec = styles.get_style(self.recipe["style"])
        self.style_desc.configure(text=spec.description)
        params = self.recipe["params"]

        for r, (key, value) in enumerate(params.items()):
            kind = spec.ui.get(key, self._infer_ui(value))
            ttk.Label(box, text=key).grid(row=r, column=0, sticky="nw", padx=(0, 6), pady=3)
            self._make_control(box, r, key, value, kind)
        box.columnconfigure(1, weight=1)
        self._building = False

    @staticmethod
    def _infer_ui(value):
        if isinstance(value, bool):
            return ("bool",)
        if isinstance(value, int):
            return ("int", 0, max(10, value * 2))
        if isinstance(value, float):
            return ("float", 0.0, max(1.0, value * 2))
        return ("choice", [value])

    def _make_control(self, box, r, key, value, kind):
        t = kind[0]
        if t in ("float", "int"):
            lo, hi = kind[1], kind[2]
            res = 1 if t == "int" else self._nice_resolution(lo, hi)
            var = tk.DoubleVar(value=value)
            sc = tk.Scale(box, from_=lo, to=hi, resolution=res, orient="horizontal",
                          variable=var, showvalue=True, length=220, highlightthickness=0,
                          command=lambda v, k=key, tt=t: self.set_param(
                              k, int(round(float(v))) if tt == "int" else round(float(v), 5)))
            sc.grid(row=r, column=1, sticky="ew")
        elif t == "bool":
            var = tk.BooleanVar(value=bool(value))
            ttk.Checkbutton(box, variable=var,
                            command=lambda k=key, v=var: self.set_param(k, bool(v.get()))).grid(
                row=r, column=1, sticky="w")
        elif t == "choice":
            var = tk.StringVar(value=str(value))
            cb = ttk.Combobox(box, textvariable=var, values=list(kind[1]), state="readonly", width=14)
            cb.grid(row=r, column=1, sticky="w")
            cb.bind("<<ComboboxSelected>>", lambda e, k=key, v=var: self.set_param(k, v.get()))
        elif t == "point":
            fr = ttk.Frame(box)
            fr.grid(row=r, column=1, sticky="ew")
            for i, axis in enumerate("xy"):
                var = tk.DoubleVar(value=value[i])
                tk.Scale(fr, from_=0.0, to=1.0, resolution=0.01, orient="horizontal", label=axis,
                         variable=var, length=220, highlightthickness=0,
                         command=lambda v, k=key, idx=i: self.set_point(k, idx, float(v))).pack(fill="x")

    @staticmethod
    def _nice_resolution(lo, hi):
        """Pas du curseur : ~200 crans, arrondi à une puissance de 10."""
        step = (hi - lo) / 200.0
        return float(10 ** np.floor(np.log10(step))) if step > 0 else 0.01

    # ------------------------------------------------------------------
    # Réactions aux modifications
    # ------------------------------------------------------------------

    def set_param(self, key, value):
        if self._building:
            return
        if self.recipe["params"].get(key) != value:
            self.recipe["params"][key] = value
            self.schedule_preview()

    def set_point(self, key, idx, value):
        if self._building:
            return
        pt = list(self.recipe["params"][key])
        pt[idx] = round(value, 4)
        self.set_param(key, pt)

    def _export_size(self):
        return tuple(self.recipe["size"])

    def _rebuild_recipe(self, *, keep_params: bool):
        old = self.recipe
        new = wallgen.build_recipe(self.style, self.palette_spec, self.seed, self._export_size())
        if keep_params and new["style"] == old["style"]:
            new["params"] = old["params"]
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
                 f"  ·  aperçu {w}x{h} en {dt:.2f}s")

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
        self.status.configure(text=f"✔ Exporté en {dt:.2f}s : {path.resolve()}")

    def copy_cli(self):
        r = self.recipe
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
