"""Asistente de calibración intrínseca (pinhole u ojo de pez) en la interfaz.

Captura fotos del tablero con la cámara V4L2 de Linux, evita vistas repetidas,
comprueba cobertura de bordes y calcula K/D/RMS. El tablero se usa aquí solo
para intrínsecos; en la pestaña de captura se vuelve a detectar para obtener
pose extrínseca y escala en cada par A/B.
"""
from __future__ import annotations

from datetime import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2 as cv
import numpy as np

import camera_controls as cc
from board import PATTERN_PRESETS, coverage_report, detect_board, duplicate_view
from calibration import (
    DEFAULT_MIN_PHOTOS,
    FISHEYE,
    MODEL_LABELS,
    PINHOLE,
    calibrate_views,
    save_calibration,
)

# Guías de poses variadas: (nombre, rx, ry, dx, dy, escala)
GUIDES = [
    ("Frontal, centrado", 0, 0, 0, 0, 1),
    ("Borde izquierdo", 0, 0, -.55, 0, .82),
    ("Borde derecho", 0, 0, .55, 0, .82),
    ("Parte superior", 0, 0, 0, -.55, .82),
    ("Parte inferior", 0, 0, 0, .55, .82),
    ("Inclina: acerca el borde izquierdo", 0, -25, 0, 0, 1),
    ("Inclina: acerca el borde derecho", 0, 25, 0, 0, 1),
    ("Inclina: acerca el borde superior", 25, 0, 0, 0, 1),
    ("Inclina: acerca el borde inferior", -25, 0, 0, 0, 1),
    ("Inclina en diagonal (izquierda y arriba)", 22, -22, -.25, -.15, .88),
    ("Inclina en diagonal (derecha y abajo)", -22, 22, .25, .15, .88),
    ("Cerca: tablero grande, completo", -12, 15, 0, 0, 1.23),
    ("Lejos: tablero más pequeño", 14, -12, 0, 0, .62),
    ("Esquina superior izquierda, inclinado", 20, -25, -.5, -.5, .72),
    ("Esquina inferior derecha, inclinado", -20, 25, .5, .5, .72),
    ("Esquina superior derecha, inclinado", -20, 25, .5, -.5, .72),
    ("Esquina inferior izquierda, inclinado", 20, -25, -.5, .5, .72),
    ("Centrado, inclinación compuesta", 30, 20, 0, 0, .9),
    ("Centrado, otra inclinación", -30, -15, 0, 0, .9),
    ("Otra posición y distancia", 15, 30, -.28, .28, .82),
]


class CalibrationWizard:
    def build_calibration_tab(self):
        self.cal_corners: list[np.ndarray] = []
        self.cal_frames: list[np.ndarray] = []
        self.cal_solved = False
        self.cal_size_session = None
        self.cal_session = None
        self.cal_folder = None
        self.cal_flash_until = 0.0
        self._cal_last_detect = 0.0
        self.cal_model_labels = [MODEL_LABELS[k] for k in (FISHEYE, PINHOLE)]
        self.cal_model_keys = [FISHEYE, PINHOLE]
        self.cal_model_var = tk.StringVar(value=self.cal_model_labels[0])
        self.cal_pattern_var = tk.StringVar(value=PATTERN_PRESETS[0][0])
        self.cal_square_mm = tk.StringVar(value="24")
        self.cal_progress = tk.StringVar(value=f"0 / {DEFAULT_MIN_PHOTOS} fotos válidas")
        self.cal_hint = tk.StringVar()
        self.cal_coverage_var = tk.StringVar(value="Cobertura de bordes: pendiente")
        self.cal_feedback = tk.StringVar(
            value="Paso 2: conecta la cámara, bloquea ajustes en la pestaña 1 y captura el tablero en poses variadas."
        )
        self.cal_live_state = tk.StringVar(value="Sin cámara")
        self.cal_applied_label = tk.StringVar(value="Calibración actual: ninguna")
        self.guide_index = tk.IntVar(value=0)

        tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(tab, text="2. Calibración")
        self.cal_tab = tab

        ttk.Label(tab, text="Calibración intrínseca con tablero", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(
            tab,
            text=(
                "El tablero se mueve libremente frente a la cámara (mesa, pared o inclinado). "
                "Para ojo de pez usa 20–40 fotos cubriendo centro y bordes. "
                "El lado del cuadrado se mide con regla/calibre y se introduce en mm."
            ),
            wraplength=1100,
            justify="left",
        ).pack(anchor="w", pady=2)
        ttk.Label(
            tab,
            text=(
                "Modelo ojo de pez: corrige distorsión en bordes con cv2.fisheye. "
                "Modelo pinhole: solo recomendable si la distorsión es leve."
            ),
            wraplength=1100,
            justify="left",
            style="Hint.TLabel",
        ).pack(anchor="w", pady=(0, 4))

        config = ttk.LabelFrame(tab, text="Configuración del tablero y modelo", padding=6)
        config.pack(fill="x", pady=4)
        ttk.Label(config, text="Modelo:").pack(side="left")
        self.cal_model_combo = ttk.Combobox(
            config, textvariable=self.cal_model_var, values=self.cal_model_labels,
            state="readonly", width=42,
        )
        self.cal_model_combo.pack(side="left", padx=4)
        self.cal_model_combo.bind("<<ComboboxSelected>>", self.cal_model_changed)
        ttk.Label(config, text="Tablero:").pack(side="left", padx=(8, 0))
        self.cal_pattern_combo = ttk.Combobox(
            config, textvariable=self.cal_pattern_var,
            values=[p[0] for p in PATTERN_PRESETS], state="readonly", width=44,
        )
        self.cal_pattern_combo.pack(side="left", padx=4)
        self.cal_pattern_combo.bind("<<ComboboxSelected>>", self.cal_pattern_changed)
        ttk.Label(config, text="Lado cuadrado (mm):").pack(side="left", padx=(8, 0))
        ttk.Entry(config, textvariable=self.cal_square_mm, width=7).pack(side="left", padx=4)

        actions = ttk.Frame(tab)
        actions.pack(fill="x", pady=4)
        for text, cmd in (
            ("Capturar foto", self.cal_photo),
            ("Eliminar última", self.cal_undo),
            ("Calcular y aplicar", self.cal_compute),
            ("Nueva serie", self.cal_new),
            ("Guardar evidencia", self.cal_save),
            ("Abrir patrón", self.open_pattern),
        ):
            b = ttk.Button(actions, text=text, command=cmd)
            b.pack(side="left", padx=3)
            self.buttons.append(b)

        self.cal_count_bar = ttk.Progressbar(tab, maximum=max(20, DEFAULT_MIN_PHOTOS))
        self.cal_count_bar.pack(fill="x", pady=3)
        ttk.Label(tab, textvariable=self.cal_progress, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(tab, textvariable=self.cal_coverage_var, style="Hint.TLabel").pack(anchor="w")
        ttk.Label(tab, textvariable=self.cal_applied_label, style="Hint.TLabel").pack(anchor="w", pady=(0, 3))

        content = ttk.Frame(tab)
        content.pack(fill="both", expand=True, pady=4)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=2)
        content.rowconfigure(0, weight=1)
        live = ttk.LabelFrame(content, text="Vista en vivo — tablero completo, nítido y sin reflejos", padding=4)
        live.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.cal_preview = ttk.Label(live, text="Sin cámara", anchor="center")
        self.cal_preview.pack(fill="both", expand=True)
        ttk.Label(live, textvariable=self.cal_live_state, style="Hint.TLabel").pack(anchor="w", pady=(3, 0))

        right = ttk.LabelFrame(content, text="Guía de la siguiente foto", padding=6)
        right.grid(row=0, column=1, sticky="nsew")
        ttk.Label(right, textvariable=self.cal_hint, wraplength=340, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.guide_canvas = tk.Canvas(right, width=320, height=205, bg="#f4f5f7", highlightthickness=0)
        self.guide_canvas.pack(pady=4)
        nav = ttk.Frame(right)
        nav.pack(fill="x")
        ttk.Button(nav, text="Anterior", command=lambda: self.cal_guide(-1)).pack(side="left")
        ttk.Button(nav, text="Siguiente", command=lambda: self.cal_guide(1)).pack(side="left", padx=4)
        ttk.Label(
            right,
            text=(
                "Inclina el tablero 20–35° en distintas direcciones y acércalo a los bordes de la imagen. "
                "No basta con girarlo en su propio plano. Tablero rígido y mate; evita brillos."
            ),
            wraplength=330, justify="left",
        ).pack(anchor="w", pady=4)
        ttk.Label(tab, textvariable=self.cal_feedback, wraplength=1100, justify="left").pack(fill="x", pady=4)
        self.cal_update()

    # ------------------------------------------------------------------
    def cal_model(self) -> str:
        label = self.cal_model_var.get()
        try:
            return self.cal_model_keys[self.cal_model_labels.index(label)]
        except ValueError:
            return FISHEYE

    def cal_pattern(self) -> tuple[int, int]:
        label = self.cal_pattern_var.get()
        for name, pattern, _ in PATTERN_PRESETS:
            if name == label:
                return tuple(pattern)  # type: ignore[return-value]
        return tuple(PATTERN_PRESETS[0][1])  # type: ignore[return-value]

    def cal_pattern_file(self) -> Path:
        label = self.cal_pattern_var.get()
        for name, _, filename in PATTERN_PRESETS:
            if name == label:
                return Path(__file__).resolve().parent / filename
        return Path(__file__).resolve().parent / PATTERN_PRESETS[0][2]

    def cal_model_changed(self, _event=None):
        self.cal_feedback.set(
            "Modelo cambiado. Si ya habías aplicado una calibración, vuelve a calcularla."
        )

    def cal_pattern_changed(self, _event=None):
        if self.cal_corners:
            if not messagebox.askyesno(
                "Cambiar tablero",
                "Cambiar el patrón invalida las fotos de la serie actual. ¿Continuar?",
            ):
                # No hay forma sencilla de recordar el índice anterior; se deja aviso.
                return
            self.cal_reset_series(clear_app=False)
        self.cal_update()
        self.cal_feedback.set(f"Patrón activo: {self.cal_pattern_var.get()}. Las fotos deben detectar ese patrón.")

    def cal_guide(self, delta):
        self.guide_index.set((self.guide_index.get() + delta) % len(GUIDES))
        self.draw_guide()

    def draw_guide(self):
        i = self.guide_index.get()
        name, rx, ry, dx, dy, scale = GUIDES[i]
        self.cal_hint.set(f"Guía {i + 1}/{len(GUIDES)}: {name}")
        c = self.guide_canvas
        c.delete("all")
        c.create_rectangle(8, 8, 312, 197, outline="#8290a0", width=2)
        cols, rows = self.cal_pattern()
        sq_cols, sq_rows = cols + 1, rows + 1
        ax, ay = np.radians([rx, ry])
        R1m = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
        R2m = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        cx, cy = sq_cols / 2.0, sq_rows / 2.0

        def p(x, y):
            X, Y, Z = R2m @ R1m @ np.array([x - cx, y - cy, 0.0])
            f = 260 / (sq_cols / scale + Z)
            return (160 + dx * 125 + X * f, 102 + dy * 77 + Y * f)

        outer = [(-.45, -.45), (sq_cols + .45, -.45), (sq_cols + .45, sq_rows + .45), (-.45, sq_rows + .45)]
        c.create_polygon(*sum([list(p(x, y)) for x, y in outer], []), fill="white", outline="#888")
        for y in range(sq_rows):
            for x in range(sq_cols):
                c.create_polygon(
                    *sum([list(p(a, b)) for a, b in ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1))], []),
                    fill="#161616" if (x + y) % 2 == 0 else "white", outline="",
                )

    def cal_update(self):
        n = len(self.cal_corners)
        self.cal_progress.set(
            f"{n} fotos válidas · mínimo {DEFAULT_MIN_PHOTOS}; recomendado 20–30 para ojo de pez"
        )
        self.cal_count_bar["value"] = min(n, max(20, DEFAULT_MIN_PHOTOS))
        if self.cal_corners and getattr(self, "cal_size_session", None):
            cov = coverage_report(self.cal_corners, self.cal_size_session)
            bordes = cov["bordes"]
            hechos = [k for k, v in bordes.items() if v]
            self.cal_coverage_var.set(
                f"Cobertura de bordes: {cov['lados_cubiertos']}/4 "
                f"({', '.join(hechos) if hechos else 'ninguno'}) · "
                f"fotos con tablero en borde: {cov['fotos_con_borde']}"
            )
        else:
            self.cal_coverage_var.set("Cobertura de bordes: pendiente")
        self.draw_guide()

    def cal_reset_series(self, clear_app: bool = False):
        self.cal_corners = []
        self.cal_frames = []
        self.cal_solved = False
        self.cal_size_session = None
        self.cal_folder = None
        self.cal_session = None
        self.cal_live_state.set("Sin cámara")
        if clear_app and hasattr(self, "clear_calibration"):
            self.clear_calibration()
        if hasattr(self, "cal_preview"):
            self.cal_preview.configure(image="", text="Sin cámara")
            self.cal_preview.image = None
            self.guide_index.set(0)
            self.cal_update()
            self.cal_feedback.set(
                "Serie vacía. Bloquea los ajustes en la pestaña 1 y captura el tablero en poses variadas."
            )
            self.cal_applied_label.set(
                "Calibración actual: ninguna" if hasattr(self, "calibration") and getattr(self, "calibration", None) is None
                else getattr(self, "cal_label", tk.StringVar(value="")).get()
            )

    def cal_new(self):
        if self.cal_corners and not messagebox.askyesno(
            "Nueva serie", "¿Descartar las fotografías de esta serie que no hayas exportado?"
        ):
            return
        self.cal_reset_series(clear_app=True)
        self.tabs.select(self.cal_tab)

    def cal_photo(self):
        self.tabs.select(self.cal_tab)
        if self.busy or not self.capture_ready():
            return
        if self.cal_solved:
            self.cal_feedback.set("Calibración aplicada. Inicia una nueva serie para cambiarla.")
            return
        snap = cc.snapshot(self.cap)
        if self.cal_session and cc.changed(self.cal_session, snap, self.camera_report):
            self.cal_feedback.set("Los parámetros cambiaron. Vuelve a bloquear e inicia una nueva serie.")
            return
        frame = self.frame.copy()
        size = (frame.shape[1], frame.shape[0])
        pattern = self.cal_pattern()
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        corners = detect_board(gray, pattern, thorough=True)
        if corners is None:
            self.cal_feedback.set(
                "No se detectaron todas las esquinas del tablero. Debe verse completo, buena luz, "
                "sin reflejos, sin movimiento y con el patrón configurado."
            )
            return
        if self.cal_size_session and size != self.cal_size_session:
            self.cal_feedback.set("Resolución diferente. Inicia una nueva serie.")
            return
        if duplicate_view(corners, self.cal_corners, size):
            self.cal_feedback.set("Foto demasiado parecida a otra. Cambia posición, distancia o inclinación.")
            return
        if not self.cal_corners:
            self.cal_session = snap
            self.cal_size_session = size
        self.cal_frames.append(frame)
        self.cal_corners.append(corners)
        self.guide_index.set(min(self.guide_index.get() + 1, len(GUIDES) - 1))
        self.cal_update()
        n = len(self.cal_corners)
        self.cal_feedback.set(
            f"Foto {n} aceptada: {len(corners)} esquinas detectadas. "
            + ("Puedes calcular ya o añadir más fotos variadas." if n >= DEFAULT_MIN_PHOTOS
               else "Sigue la guía y captura la siguiente.")
        )
        self.cal_flash_until = time.monotonic() + 1.2
        annotated = frame.copy()
        cv.drawChessboardCorners(annotated, pattern, corners, True)
        self.image(self.cal_preview, annotated, 640, 440)
        self.cal_live_state.set(f"Foto aceptada · modelo {self.cal_model_var.get()} · patrón {pattern[0]}×{pattern[1]}")

    def cal_undo(self):
        if self.cal_solved:
            self.cal_feedback.set("Inicia una nueva serie para modificar la calibración aplicada.")
            return
        if self.cal_corners:
            self.cal_corners.pop()
            self.cal_frames.pop()
            self.guide_index.set(max(0, self.guide_index.get() - 1))
            self.cal_update()
            self.cal_feedback.set("Última foto eliminada.")

    def cal_compute(self):
        if self.busy:
            return
        if self.cap is None or not self.capture_ready():
            return
        if len(self.cal_corners) < DEFAULT_MIN_PHOTOS:
            self.cal_feedback.set(
                f"Completa al menos {DEFAULT_MIN_PHOTOS} fotos válidas antes de calcular."
            )
            return
        if self.cal_session and cc.changed(self.cal_session, cc.snapshot(self.cap), self.camera_report):
            self.cal_feedback.set("Los ajustes cambiaron desde las fotos. Vuelve a bloquear e inicia otra serie.")
            return
        try:
            mm = float(self.cal_square_mm.get().strip().replace(",", "."))
            if not np.isfinite(mm) or mm <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Calibración", "Introduce un lado de cuadrado positivo en mm.")
            return
        model = self.cal_model()
        pattern = self.cal_pattern()
        try:
            calib = calibrate_views(
                self.cal_corners,
                self.cal_size_session,
                pattern,
                mm,
                model=model,
                min_photos=DEFAULT_MIN_PHOTOS,
            )
        except Exception as e:
            messagebox.showerror("Calibración", str(e))
            return
        cov = calib.get("coverage", {})
        sides = cov.get("lados_cubiertos", 0)
        if sides < 2:
            if not messagebox.askyesno(
                "Cobertura insuficiente",
                "El tablero no aparece cerca de suficientes bordes de la imagen. "
                "Para ojo de pez conviene repetir con fotos en los bordes/esquinas. "
                f"RMS actual: {calib['rms']:.3f} px. ¿Aplicar de todos modos?",
            ):
                return
        if calib["rms"] > 1.0:
            if not messagebox.askyesno(
                "Error de reproyección elevado",
                f"RMS: {calib['rms']:.3f} px. Conviene repetir con imágenes nítidas y más variadas. ¿Aplicar de todos modos?",
            ):
                return
        session = cc.snapshot(self.cap)
        self.set_calibration(calib, session=session)
        self.cal_solved = True
        self.cal_rms = calib["rms"]
        self.cal_errors = calib["errors"]
        self.cal_mm = mm
        self.cal_applied_label.set("Calibración actual: " + self.cal_label.get())
        self.cal_feedback.set(
            f"Calibración aplicada con éxito. RMS {calib['rms']:.3f} px; peor foto: "
            f"{max(calib['errors']) if calib['errors'] else 0:.3f} px. "
            "Pasa a la pestaña 3. Captura por pares. No cambies enfoque, zoom ni resolución."
        )
        self.status.set("Calibración intrínseca aplicada. Siguiente: pestaña 3, captura de pares A/B.")
        self.tabs.select(self.capture_tab)

    def cal_save(self):
        if not self.cal_corners:
            messagebox.showinfo("Evidencia", "Primero captura fotografías.")
            return
        folder = filedialog.askdirectory(title="Dónde guardar calibración y fotografías")
        if not folder:
            return
        p = Path(folder) / ("calibracion_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        p.mkdir(parents=True)
        meta = {
            "camara": getattr(self, "camera_info", {}),
            "parametros": getattr(self, "camera_report", {}),
            "lecturas": self.cal_session,
        }
        for i, frame in enumerate(self.cal_frames, 1):
            (p / f"foto_{i:02d}.png").write_bytes(cv.imencode(".png", frame)[1].tobytes())
        (p / "camara.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.cal_solved and getattr(self, "calibration", None):
            save_calibration(p / "calibration.npz", self.calibration, meta=meta)
            metrics = {
                "modelo": self.calibration["model"],
                "patron": list(self.calibration["pattern"]),
                "lado_mm": self.calibration["square_mm"],
                "rms_px": self.calibration["rms"],
                "errores_por_foto_px": self.calibration["errors"],
                "cobertura": self.calibration.get("coverage", {}),
                "K": self.calibration["K"].tolist(),
                "D": self.calibration["D"].tolist(),
                "new_K": self.calibration["new_K"].tolist(),
                "balance": self.calibration.get("balance", 0.0),
            }
            (p / "metricas.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        self.cal_feedback.set("Evidencia guardada: " + str(p))
        self.status.set("Evidencia guardada: " + str(p))

    def open_pattern(self):
        p = self.cal_pattern_file()
        if not p.exists():
            messagebox.showwarning("Patrón", f"No se encontró el archivo de patrón: {p}")
            return
        try:
            if sys.platform.startswith("linux"):
                subprocess.Popen(["xdg-open", str(p)])
            elif sys.platform == "win32":
                os.startfile(str(p))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["open", str(p)])
        except Exception as e:
            messagebox.showinfo("Patrón", f"No se pudo abrir automáticamente {p}: {e}")

    def cal_live_update(self, frame):
        """Vista previa de calibración con overlay del tablero (throttled)."""
        now = time.monotonic()
        if now < self.cal_flash_until:
            return
        if now - self._cal_last_detect < 0.15:
            return
        self._cal_last_detect = now
        pattern = self.cal_pattern()
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        corners = detect_board(gray, pattern, thorough=False)
        annotated = frame.copy()
        if corners is not None:
            cv.drawChessboardCorners(annotated, pattern, corners, True)
            state = f"Tablero detectado ({len(corners)} esquinas) · patrón {pattern[0]}×{pattern[1]}"
        else:
            state = "Buscando tablero completo… (sin reflejos, buena luz, patrón correcto)"
        self.cal_live_state.set(state)
        self.image(self.cal_preview, annotated, 640, 440)
