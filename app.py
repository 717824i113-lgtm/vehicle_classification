"""
Vehicle Classification - Main GUI Application
Colorful, modern tkinter-based UI with animated confidence bars
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import colorsys

# ─── PATH SETUP ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

MODEL_OBJ     = None
MODEL_CLASSES = None
MODEL_IMGSIZE = 224

# ─── COLOR PALETTE ───────────────────────────────────────────────────────────
C = {
    "bg_dark":    "#0d1117",
    "bg_panel":   "#161b22",
    "bg_card":    "#1c2128",
    "accent1":    "#58a6ff",
    "accent2":    "#7ee787",
    "accent3":    "#ffa657",
    "accent4":    "#ff7b72",
    "accent5":    "#d2a8ff",
    "text_main":  "#e6edf3",
    "text_muted": "#8b949e",
    "border":     "#30363d",
    "high":       "#3fb950",
    "review":     "#d29922",
    "uncertain":  "#f85149",
    "ambulance":  "#ff4444",
}

CLASS_COLORS = {
    "car":       "#58a6ff",
    "truck":     "#ffa657",
    "bike":      "#7ee787",
    "bus":       "#d2a8ff",
    "ambulance": "#ff4444",
}

CLASS_ICONS = {
    "car":       "CAR",
    "truck":     "TRUCK",
    "bike":      "BIKE",
    "bus":       "BUS",
    "ambulance": "AMBUL.",
}

CLASS_EMOJI = {
    "car":       "🚗",
    "truck":     "🚛",
    "bike":      "🏍",
    "bus":       "🚌",
    "ambulance": "🚑",
}

DECISION_CONFIG = {
    "High Confidence Classification": {"color": "#3fb950", "icon": "[HIGH]"},
    "Ambiguous / Needs Review":       {"color": "#d29922", "icon": "[REVIEW]"},
    "Uncertain Prediction":           {"color": "#f85149", "icon": "[UNCERTAIN]"},
}


# ═══════════════════════════════════════════════════════════════════════════════
# ANIMATED PROGRESS BAR  (deferred canvas creation)
# ═══════════════════════════════════════════════════════════════════════════════
_abar_counter = 0

class AnimatedBar(tk.Canvas):
    def __init__(self, parent, width=400, height=20, color="#58a6ff", bg=C["bg_card"]):
        global _abar_counter
        _abar_counter += 1
        _w, _h = int(width), int(height)
        super().__init__(parent, name=f"abar{_abar_counter}",
                         width=_w, height=_h,
                         bg=bg, highlightthickness=0)
        self._bar_w   = _w
        self._bar_h   = _h
        self._color   = color
        self._current = 0.0
        self._target  = 0.0
        self._track   = None
        self._bar     = None
        self._lbl     = None
        self._ready   = False
        self.bind("<Map>", self._on_map, "+")

    def _on_map(self, _event=None):
        if self._ready:
            return
        self._ready = True
        self._track = self.create_rectangle(
            0, 1, self._bar_w, self._bar_h - 1,
            fill=C["border"], outline="")
        self._bar = self.create_rectangle(
            0, 1, 1, self._bar_h - 1,
            fill=self._color, outline="")
        self._lbl = self.create_text(
            self._bar_w // 2, self._bar_h // 2,
            text="0%", fill="white",
            font=("Segoe UI", 8, "bold"))
        self._draw()

    def set_value(self, pct: float, animate=True):
        self._target = max(0.0, min(1.0, pct))
        if animate:
            self._animate()
        else:
            self._current = self._target
            self._draw()

    def _animate(self):
        diff = self._target - self._current
        if abs(diff) < 0.005:
            self._current = self._target
            self._draw()
            return
        self._current += diff * 0.14
        self._draw()
        self.after(16, self._animate)

    def _draw(self):
        if not self._ready:
            return
        bw = max(2, int(self._current * self._bar_w))
        self.coords(self._bar, 0, 1, bw, self._bar_h - 1)
        self.itemconfig(self._lbl, text=f"{self._current * 100:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════════════════════
class VehicleClassifierApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Intelligent Vehicle Classifier")
        self.configure(bg=C["bg_dark"])
        self.resizable(True, True)
        self.minsize(980, 700)

        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        ww, wh = 1120, 760
        self.geometry(f"{ww}x{wh}+{(sw - ww) // 2}+{(sh - wh) // 2}")

        self._image_path  = None
        self._bars        = {}
        self._photo       = None
        self._model_ready = False

        self._build_ui()
        self._load_model_async()

    # ─── UI BUILD ────────────────────────────────────────────────────────────
    def _build_ui(self):
        # HEADER
        hdr = tk.Frame(self, bg=C["bg_panel"], height=64)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="  Intelligent Vehicle Classifier",
                 bg=C["bg_panel"], fg=C["text_main"],
                 font=("Segoe UI", 17, "bold")).pack(side="left", padx=20, pady=14)
        self._status_var = tk.StringVar(value="Loading model...")
        tk.Label(hdr, textvariable=self._status_var,
                 bg=C["bg_panel"], fg=C["accent3"],
                 font=("Segoe UI", 10)).pack(side="right", padx=20)
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")

        # BODY (left + right)
        body = tk.Frame(self, bg=C["bg_dark"])
        body.pack(fill="both", expand=True, padx=14, pady=14)

        left = tk.Frame(body, bg=C["bg_panel"], width=434)
        left.pack(side="left", fill="both", expand=False, padx=(0, 7))
        left.pack_propagate(False)
        self._build_left(left)

        right = tk.Frame(body, bg=C["bg_dark"])
        right.pack(side="left", fill="both", expand=True, padx=(7, 0))
        self._build_right(right)

        # FOOTER
        ftr = tk.Frame(self, bg=C["bg_panel"], height=36)
        ftr.pack(fill="x", side="bottom")
        ftr.pack_propagate(False)
        tk.Label(ftr,
                 text="  Vehicle Classification System  |  EfficientNet-B0  |"
                      "  Classes: Car  Truck  Bike  Bus  Ambulance",
                 bg=C["bg_panel"], fg=C["text_muted"],
                 font=("Segoe UI", 8)).pack(side="left", pady=9)

    # ── LEFT PANEL ───────────────────────────────────────────────────────────
    def _build_left(self, p):
        tk.Label(p, text="Image Input", bg=C["bg_panel"], fg=C["text_muted"],
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=16, pady=(14, 4))

        # Image preview
        self._img_canvas = tk.Canvas(p, bg=C["bg_card"], highlightthickness=1,
                                     highlightbackground=C["border"],
                                     width=390, height=300)
        self._img_canvas.pack(padx=18, pady=6)
        self._draw_placeholder()

        # Buttons
        bf = tk.Frame(p, bg=C["bg_panel"])
        bf.pack(fill="x", padx=16, pady=6)
        self._btn_open = self._btn(bf, "Open Image", C["accent1"], self._open_image)
        self._btn_open.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self._btn_classify = self._btn(bf, "Classify", C["accent2"],
                                       self._classify, state="disabled")
        self._btn_classify.pack(side="left", expand=True, fill="x", padx=(5, 0))

        self._path_var = tk.StringVar(value="No image selected")
        tk.Label(p, textvariable=self._path_var, bg=C["bg_panel"],
                 fg=C["text_muted"], font=("Segoe UI", 9),
                 wraplength=395, justify="left").pack(anchor="w", padx=16, pady=(0, 8))

        # Ambulance notice box
        note = tk.Frame(p, bg="#2d1515", pady=8)
        note.pack(fill="x", padx=16, pady=(4, 14))
        tk.Label(note, text="[AMBU] Ambulance Boost Active",
                 bg="#2d1515", fg="#ff8888",
                 font=("Segoe UI", 9, "bold")).pack()
        tk.Label(note, text="Red/white pixel heuristic enhances ambulance detection",
                 bg="#2d1515", fg="#994444",
                 font=("Segoe UI", 8)).pack()

    # ── RIGHT PANEL ──────────────────────────────────────────────────────────
    def _build_right(self, p):
        # ── Prediction card ──────────────────────────────────────────────────
        pc = tk.Frame(p, bg=C["bg_card"])
        pc.pack(fill="x", pady=(0, 8))
        tk.Label(pc, text="Prediction Result", bg=C["bg_card"],
                 fg=C["text_muted"], font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=16, pady=(12, 4))

        row = tk.Frame(pc, bg=C["bg_card"])
        row.pack(fill="x", padx=16, pady=4)

        self._pred_icon_var = tk.StringVar(value="?")
        tk.Label(row, textvariable=self._pred_icon_var, bg=C["bg_card"],
                 fg=C["accent1"], font=("Segoe UI", 28, "bold"),
                 width=3).pack(side="left")

        info = tk.Frame(row, bg=C["bg_card"])
        info.pack(side="left", padx=10)
        self._pred_var = tk.StringVar(value="---")
        tk.Label(info, textvariable=self._pred_var, bg=C["bg_card"],
                 fg=C["text_main"], font=("Segoe UI", 20, "bold")).pack(anchor="w")
        self._conf_var = tk.StringVar(value="Confidence: ---")
        tk.Label(info, textvariable=self._conf_var, bg=C["bg_card"],
                 fg=C["text_muted"], font=("Segoe UI", 10)).pack(anchor="w")

        # Decision badge
        self._decision_badge = tk.Label(pc, text="Awaiting classification...",
                                        bg=C["border"], fg=C["text_muted"],
                                        font=("Segoe UI", 10, "bold"),
                                        padx=14, pady=7, anchor="w")
        self._decision_badge.pack(fill="x", padx=16, pady=(4, 12))

        # ── Probability bars ─────────────────────────────────────────────────
        bc = tk.Frame(p, bg=C["bg_card"])
        bc.pack(fill="x", pady=(0, 8))
        tk.Label(bc, text="Class Probabilities", bg=C["bg_card"],
                 fg=C["text_muted"], font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=16, pady=(12, 6))

        self._bars_frame = tk.Frame(bc, bg=C["bg_card"])
        self._bars_frame.pack(fill="x", padx=16, pady=(0, 12))
        self._init_bars(["car", "truck", "bike", "bus", "ambulance"])

        # ── Ambulance heuristic ──────────────────────────────────────────────
        hc = tk.Frame(p, bg=C["bg_card"])
        hc.pack(fill="x", pady=(0, 8))
        tk.Label(hc, text="Ambulance Detection Heuristic", bg=C["bg_card"],
                 fg=C["text_muted"], font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=16, pady=(12, 2))
        self._heur_var = tk.StringVar(value="Boost: ---")
        tk.Label(hc, textvariable=self._heur_var, bg=C["bg_card"],
                 fg=C["accent4"], font=("Segoe UI", 10)).pack(anchor="w", padx=16)
        self._heur_bar = AnimatedBar(hc, width=int(460), height=int(18),
                                     color=C["ambulance"], bg=C["bg_card"])
        self._heur_bar.pack(anchor="w", padx=16, pady=(4, 12))

        # ── Threshold guide ──────────────────────────────────────────────────
        tc = tk.Frame(p, bg=C["bg_card"])
        tc.pack(fill="x")
        tk.Label(tc, text="Confidence Thresholds", bg=C["bg_card"],
                 fg=C["text_muted"], font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=16, pady=(12, 4))
        for pct, label, color in [
            (">= 85%",   "High Confidence Classification", C["high"]),
            ("65%-85%",  "Ambiguous / Needs Review",       C["review"]),
            ("< 65%",    "Uncertain Prediction",           C["uncertain"]),
        ]:
            r = tk.Frame(tc, bg=C["bg_card"])
            r.pack(fill="x", padx=16, pady=2)
            tk.Label(r, text=pct, bg=C["bg_card"], fg=color,
                     font=("Segoe UI", 9, "bold"), width=9, anchor="w").pack(side="left")
            tk.Label(r, text=label, bg=C["bg_card"], fg=C["text_muted"],
                     font=("Segoe UI", 9)).pack(side="left")
        tk.Frame(tc, bg=C["bg_card"], height=10).pack()

    # ── HELPERS ──────────────────────────────────────────────────────────────
    def _btn(self, parent, text, color, cmd, state="normal"):
        b = tk.Button(parent, text=text, bg=color, fg="white",
                      activebackground=color, activeforeground="white",
                      font=("Segoe UI", 10, "bold"), relief="flat",
                      cursor="hand2", padx=8, pady=10,
                      command=cmd, state=state)
        b.bind("<Enter>", lambda e, c=color: b.configure(bg=self._lighten(c, 0.15)))
        b.bind("<Leave>", lambda e, c=color: b.configure(bg=c))
        return b

    @staticmethod
    def _lighten(hex_color, f):
        h = hex_color.lstrip("#")
        r, g, b = (int(h[i:i+2], 16) / 255 for i in (0, 2, 4))
        hh, s, v = colorsys.rgb_to_hsv(r, g, b)
        v = min(1.0, v + f)
        r2, g2, b2 = colorsys.hsv_to_rgb(hh, s, v)
        return f"#{int(r2*255):02x}{int(g2*255):02x}{int(b2*255):02x}"

    def _draw_placeholder(self):
        self._img_canvas.delete("all")
        w, h = 390, 300
        self._img_canvas.create_rectangle(0, 0, w, h, fill=C["bg_card"], outline="")
        for i in range(0, w, 18):
            self._img_canvas.create_line(i, 0, min(i+9, w), 0, fill=C["border"], width=2)
            self._img_canvas.create_line(i, h-1, min(i+9, w), h-1, fill=C["border"], width=2)
        for i in range(0, h, 18):
            self._img_canvas.create_line(0, i, 0, min(i+9, h), fill=C["border"], width=2)
            self._img_canvas.create_line(w-1, i, w-1, min(i+9, h), fill=C["border"], width=2)
        self._img_canvas.create_text(w // 2, h // 2 - 16,
                                     text="[ IMAGE ]",
                                     font=("Segoe UI", 22, "bold"),
                                     fill=C["border"])
        self._img_canvas.create_text(w // 2, h // 2 + 22,
                                     text="Click 'Open Image' to select a vehicle photo",
                                     font=("Segoe UI", 10), fill=C["text_muted"])

    def _init_bars(self, classes):
        for w in self._bars_frame.winfo_children():
            w.destroy()
        self._bars.clear()
        for cls in classes:
            row = tk.Frame(self._bars_frame, bg=C["bg_card"])
            row.pack(fill="x", pady=3)
            color = CLASS_COLORS.get(cls.lower(), C["accent1"])
            lbl   = CLASS_ICONS.get(cls.lower(), cls.upper()[:6])
            tk.Label(row, text=f"{lbl}", bg=C["bg_card"], fg=color,
                     font=("Segoe UI", 9, "bold"),
                     width=8, anchor="w").pack(side="left")
            bar = AnimatedBar(row, width=int(350), height=int(20), color=color, bg=C["bg_card"])
            bar.pack(side="left", padx=(4, 0))
            self._bars[cls.lower()] = bar

    # ── MODEL LOADING ────────────────────────────────────────────────────────
    def _load_model_async(self):
        def _work():
            global MODEL_OBJ, MODEL_CLASSES, MODEL_IMGSIZE
            try:
                from predict import load_model
                MODEL_OBJ, MODEL_CLASSES, MODEL_IMGSIZE = load_model()
                self._model_ready = True
                self._status_var.set("Model ready")
                self.after(0, lambda: self._init_bars(MODEL_CLASSES))
            except FileNotFoundError as e:
                self._status_var.set("No trained model — run train.py first")
                self.after(0, lambda: messagebox.showwarning(
                    "Model Not Found",
                    f"{e}\n\nPlease run train.py to train the model first."))
            except Exception as e:
                self._status_var.set(f"Model error: {type(e).__name__}")
                print(f"Model load error: {e}")
        threading.Thread(target=_work, daemon=True).start()

    # ── IMAGE OPEN ───────────────────────────────────────────────────────────
    def _open_image(self):
        path = filedialog.askopenfilename(
            title="Select Vehicle Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff"),
                       ("All files", "*.*")])
        if not path:
            return
        self._image_path = path
        short = os.path.basename(path)
        if len(short) > 55:
            short = "..." + short[-52:]
        self._path_var.set(f"File: {short}")
        self._show_image(path)
        self._btn_classify.configure(state="normal")
        self._reset_results()

    def _show_image(self, path):
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((390, 300), Image.LANCZOS)
            self._photo = ImageTk.PhotoImage(img)
            self._img_canvas.delete("all")
            cw, ch = 390, 300
            x = (cw - img.width) // 2
            y = (ch - img.height) // 2
            self._img_canvas.create_image(x, y, anchor="nw", image=self._photo)
        except Exception as e:
            messagebox.showerror("Image Error", str(e))

    # ── CLASSIFY ─────────────────────────────────────────────────────────────
    def _classify(self):
        if not self._image_path:
            return
        if not self._model_ready:
            messagebox.showinfo("Please wait", "Model is still loading...")
            return
        self._btn_classify.configure(state="disabled", text="Classifying...")
        self._status_var.set("Running inference...")

        def _work():
            try:
                from predict import predict
                result = predict(self._image_path,
                                 model=MODEL_OBJ,
                                 classes=MODEL_CLASSES,
                                 img_size=MODEL_IMGSIZE)
                self.after(0, lambda: self._show_result(result))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.after(0, lambda: self._btn_classify.configure(
                    state="normal", text="Classify"))
                self.after(0, lambda: self._status_var.set("Classification failed"))
        threading.Thread(target=_work, daemon=True).start()

    def _show_result(self, result):
        cls   = result["predicted_class"].lower()
        conf  = result["confidence"]
        dec   = result["decision"]
        probs = {k.lower(): v for k, v in result["all_probabilities"].items()}
        boost = result["heuristic_boost"]

        icon  = CLASS_EMOJI.get(cls, "?")
        color = CLASS_COLORS.get(cls, C["accent1"])

        self._pred_icon_var.set(icon)
        self._pred_var.set(result["predicted_class"].upper())
        self._conf_var.set(f"Confidence: {result['confidence_pct']}%")

        dcfg = DECISION_CONFIG.get(dec, {"color": C["text_muted"], "icon": ""})
        self._decision_badge.configure(
            text=f"  {dcfg['icon']}  {dec}",
            bg=C["bg_panel"],
            fg=dcfg["color"])

        for cls_key, bar in self._bars.items():
            bar.set_value(probs.get(cls_key, 0.0))

        self._heur_var.set(
            f"Ambulance heuristic boost: +{boost*100:.1f}%" if boost > 0
            else "No significant red/white patterns detected")
        self._heur_bar.set_value(min(1.0, boost * 6.67))

        self._status_var.set(
            f"Classified: {result['predicted_class'].upper()}  ({result['confidence_pct']}%)")
        self._btn_classify.configure(state="normal", text="Classify")

    def _reset_results(self):
        self._pred_var.set("---")
        self._conf_var.set("Confidence: ---")
        self._pred_icon_var.set("?")
        self._decision_badge.configure(
            text="Awaiting classification...",
            bg=C["border"], fg=C["text_muted"])
        self._heur_var.set("Boost: ---")
        for bar in self._bars.values():
            bar.set_value(0.0, animate=False)
        self._heur_bar.set_value(0.0, animate=False)


# ═══════════════════════════════════════════════════════════════════════════════
def main():
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    app = VehicleClassifierApp()
    app.mainloop()


if __name__ == "__main__":
    main()
