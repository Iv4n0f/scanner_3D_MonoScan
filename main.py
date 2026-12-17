"""MonoScan 3D — escáner estéreo monocular con una webcam (Linux V4L2).

Flujo:
  1. Conectar cámara V4L2 y bloquear exposición/enfoque.
  2. Calibrar intrínsecos (fisheye o pinhole) con tablero de ajedrez.
  3. Capturar pares A/B con objeto y tablero quietos; el tablero debe verse
     completo en ambas fotos porque da la pose relativa y la escala.
  4. Reconstruir (SGBM + tablero) y fusionar pares en el sistema del tablero.
  5. Visualizar, diagnosticar y exportar.
"""
from __future__ import annotations

import copy
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

from embedded_viewer import EmbeddedOpen3DView

import camera_controls as cc
from board import (
    PATTERN_PRESETS,
    detect_board,
    draw_board_overlay,
    relative_pose,
    solve_board_pose,
)
from calibration import (
    MODEL_LABELS,
    calibration_summary,
    get_undistort_maps,
    load_calibration,
    save_calibration,
    undistort_image,
    validate_calibration,
)
from calibration_wizard import CalibrationWizard
from cloud_filters import (
    crop_box,
    remove_board_plane,
    remove_color_similar,
    remove_outliers,
    remove_perpendicular_planes,
    voxel_downsample as filter_voxel_downsample,
)
from reconstruction import (
    Result,
    reconstruct_pairs,
    remove_dominant_planes,
    result_to_dict,
    write_ply,
)
from session_browser import (
    CALIBRATIONS_DIR,
    SessionBrowserDialog,
    discover_calibrations,
    discover_pair_files,
)

ROOT = Path(__file__).resolve().parent
POSE_ERROR_LIMIT_PX = 4.0


class App(CalibrationWizard):
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("MonoScan 3D — Linux V4L2")
        root.geometry("1260x880")
        root.minsize(1000, 700)

        self.cap = None
        self.frame = None
        self.calibration = None
        self.cal_size = None
        self.calibration_session = None
        self.cal_source = ""
        self.maps = None
        self.busy = False
        self.jobs: queue.Queue = queue.Queue()
        self.buttons: list[ttk.Button] = []
        self.pairs: list[dict] = []
        self.pending_a: dict | None = None
        self.result = None
        self._result_full = None
        self._filter_history: list = []
        self.source = "Cámara"
        self.camera_report: dict = {}
        self.camera_info: dict = {}
        self.lock_attempted = False
        self.partial_confirmed = False
        self.ready_at = 0.0
        self.tick_count = 0
        self._cap_last_detect = 0.0
        self._cap_live_state = tk.StringVar(value="Esperando cámara…")
        self.available_cameras: list[dict] = []
        self.camera_map: dict[str, dict] = {}
        self.camera_choice = tk.StringVar(value="")
        self.dense = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Paso 1: conecta la cámara en «1. Cámara y bloqueo».")
        self.camera_label = tk.StringVar(value="Sin cámara conectada.")
        self.cal_label = tk.StringVar(value="Sin calibración: completa la pestaña «2. Calibración».")
        self.pair_status = tk.StringVar(value="Sin pares capturados.")
        self.metrics = tk.StringVar(value="")
        self.cal_applied_label = tk.StringVar(value="Calibración actual: ninguna")
        self.view_quality = tk.StringVar(value="Media (~30k pts)")
        self._view_budgets = {
            "Rápida (~15k pts)": 15000,
            "Media (~30k pts)": 30000,
            "Alta (~60k pts)": 60000,
            "Completa (sin submuestreo)": 10**9,
        }
        self._view_reset_next = True
        # Parámetros de limpieza de nube (pestaña 4)
        self.f_tol_plane = tk.StringVar(value="8")
        self.f_tol_perp = tk.StringVar(value="8")
        self.f_max_planes = tk.StringVar(value="2")
        self.f_angle = tk.StringVar(value="15")
        self.f_tol_generic = tk.StringVar(value="8")
        self.f_max_generic = tk.StringVar(value="2")
        self.f_neighbors = tk.StringVar(value="20")
        self.f_std = tk.StringVar(value="2.0")
        self.f_radius = tk.StringVar(value="0")
        self.f_min_neighbors = tk.StringVar(value="5")
        self.f_voxel = tk.StringVar(value="0")
        self.f_color_r = tk.StringVar(value="150")
        self.f_color_g = tk.StringVar(value="110")
        self.f_color_b = tk.StringVar(value="80")
        self.f_color_tol = tk.StringVar(value="60")
        self.filter_status = tk.StringVar(value="Sin filtros aplicados. Nube original disponible.")

        style = ttk.Style()
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Hint.TLabel", foreground="#555555")
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="MonoScan 3D", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            top,
            text="Una webcam · estéreo temporal · tablero de ajedrez como referencia de pose y escala · Linux V4L2",
            style="Hint.TLabel",
        ).pack(anchor="w")
        bar = ttk.Frame(top)
        bar.pack(fill="x", pady=(8, 3))
        ttk.Label(bar, text="Cámara V4L2:").pack(side="left")
        self.camera_combo = ttk.Combobox(
            bar, textvariable=self.camera_choice, state="readonly", width=54
        )
        self.camera_combo.pack(side="left", padx=4)

        def btn(parent, txt, cmd):
            b = ttk.Button(parent, text=txt, command=cmd)
            b.pack(side="left", padx=3)
            self.buttons.append(b)
            return b

        btn(bar, "Actualizar", self.refresh_cameras)
        btn(bar, "Conectar", self.connect)
        btn(bar, "Desconectar", self.disconnect)

        bar2 = ttk.Frame(top)
        bar2.pack(fill="x", pady=(2, 3))
        btn(bar2, "Usar cámara integrada del equipo", lambda: self.connect_kind("integrada"))
        btn(bar2, "Usar webcam conectada (externa)", lambda: self.connect_kind("externa"))
        btn(bar2, "Abrir sesión guardada", self.open_session_browser)
        btn(bar2, "Cargar calibración", self.load_cal)
        btn(bar2, "Quitar calibración", self.clear_calibration)
        ttk.Label(top, textvariable=self.camera_label, style="Hint.TLabel", wraplength=1180).pack(anchor="w")
        ttk.Label(top, textvariable=self.cal_label, style="Hint.TLabel", wraplength=1180).pack(anchor="w")

        ttk.Label(root, textvariable=self.status, relief="sunken", padding=6, wraplength=1200).pack(
            fill="x", side="bottom", padx=10, pady=5
        )
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=3)
        self.build_camera_tab()
        self.build_calibration_tab()
        self.build_capture_tab()
        self.build_result_tab()
        self.build_diag_tab()

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<F11>", self._toggle_app_fullscreen)
        self.refresh_cameras()
        self._tick_id = root.after(40, self.tick)
        self._poll_id = root.after(100, self.poll)

    # ------------------------------------------------------------------ utils
    def image(self, lab, im, maxw=380, maxh=420):
        if im is None:
            lab.configure(image="", text="Sin imagen")
            lab.image = None
            return
        rgb = cv.cvtColor(im, cv.COLOR_BGR2RGB) if im.ndim == 3 else cv.cvtColor(im, cv.COLOR_GRAY2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((maxw, maxh))
        photo = ImageTk.PhotoImage(pil)
        lab.configure(image=photo, text="")
        lab.image = photo

    # --------------------------------------------------------------- camera UI
    def build_camera_tab(self):
        tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(tab, text="1. Cámara y bloqueo")
        self.camera_tab = tab
        ttk.Label(tab, text="Paso 1: conectar, encuadrar y bloquear la cámara", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(
            tab,
            text=(
                "Conecta la webcam V4L2. Deja estabilizar la imagen y pulsa «Aplicar y bloquear». "
                "Si dejas los campos de Exposición/Enfoque vacíos se conservan y fijan los valores actuales. "
                "Los estados son lecturas del controlador V4L2 (coincide, sin lectura fiable, rechazado)."
            ),
            wraplength=1100, justify="left",
        ).pack(anchor="w", pady=2)
        ttk.Label(
            tab,
            text=(
                "No cambies resolución, enfoque ni zoom después de calibrar. "
                "Si cambias ajustes de cámara, la app invalida calibración y capturas."
            ),
            wraplength=1100, justify="left", style="Hint.TLabel",
        ).pack(anchor="w", pady=(0, 4))
        actions = ttk.Frame(tab)
        actions.pack(fill="x", pady=4)
        for text, cmd in (
            ("Leer valores", self.read_controls),
            ("Aplicar y bloquear", self.lock_controls),
            ("Recuperar colores (WB auto)", self.restore_colors),
            ("Ir a calibración", lambda: self.tabs.select(self.cal_tab)),
        ):
            b = ttk.Button(actions, text=text, command=cmd)
            b.pack(side="left", padx=3)
            self.buttons.append(b)
        self.lock_wb = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            tab, text="Opcional: bloquear balance de blancos (introduce una temperatura V4L2 válida)",
            variable=self.lock_wb,
        ).pack(anchor="w", pady=2)
        ttk.Label(
            tab,
            text="En V4L2 el enfoque puede ser fijo/no soportado (lectura -1); en ese caso el enfoque no se puede bloquear por software.",
            wraplength=1100, style="Hint.TLabel",
        ).pack(anchor="w")

        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=4)
        scrollarea = ttk.Frame(body)
        scrollarea.pack(side="left", fill="both", expand=True)
        sc = tk.Canvas(scrollarea, highlightthickness=0, width=620)
        sb = ttk.Scrollbar(scrollarea, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        sc.pack(side="left", fill="both", expand=True)
        table = ttk.Frame(sc)
        sc.create_window((0, 0), window=table, anchor="nw")
        table.bind("<Configure>", lambda e: sc.configure(scrollregion=sc.bbox("all")))
        table.columnconfigure(3, weight=1)
        preview = ttk.LabelFrame(body, text="Vista en vivo V4L2", padding=4)
        preview.pack(side="right", fill="both", expand=True, padx=8)
        self.settings_preview = ttk.Label(preview, text="Sin cámara", anchor="center")
        self.settings_preview.pack(fill="both", expand=True)

        self.control_inputs: dict[str, tk.StringVar] = {}
        self.control_read: dict[str, tk.StringVar] = {}
        self.control_states: dict[str, tk.StringVar] = {}
        for col, text in enumerate(("Parámetro", "Solicitar", "Leído", "Estado")):
            ttk.Label(table, text=text, font=("Segoe UI", 10, "bold")).grid(row=0, column=col, sticky="w", padx=5)
        for i, name in enumerate(cc.PROPS, 1):
            ttk.Label(table, text=name).grid(row=i, column=0, sticky="w", padx=5, pady=1)
            if name in cc.AUTO:
                ttk.Label(table, text="Opcional" if name == cc.AUTO[2] else "Manual / OFF").grid(
                    row=i, column=1, sticky="w", padx=5
                )
            else:
                v = tk.StringVar()
                self.control_inputs[name] = v
                ttk.Entry(table, textvariable=v, width=12).grid(row=i, column=1, sticky="w", padx=5)
            vr = tk.StringVar(value="—")
            self.control_read[name] = vr
            ttk.Label(table, textvariable=vr).grid(row=i, column=2, sticky="w", padx=5)
            st = tk.StringVar(value="Sin comprobar")
            self.control_states[name] = st
            ttk.Label(table, textvariable=st).grid(row=i, column=3, sticky="w", padx=5)

    def refresh_cameras(self):
        """Enumera /dev/video* con capacidad de captura V4L2 y nombres reales."""
        cams = cc.list_v4l2_cameras()
        self.available_cameras = cams
        self.camera_map = {c["label"]: c for c in cams}
        labels = [c["label"] for c in cams]
        self.camera_combo["values"] = labels
        current = self.camera_choice.get()
        if labels and current not in labels:
            # Si hay una cámara conectada, conservar su etiqueta; si no, primera disponible.
            selected = None
            if self.cap is not None and self.camera_info:
                for c in cams:
                    if c["index"] == self.camera_info.get("indice"):
                        selected = c["label"]
                        break
            self.camera_choice.set(selected or labels[0])
        elif not labels:
            self.camera_choice.set("")
            if self.cap is None:
                self.status.set(
                    "No se detectaron cámaras de captura en /dev/video*. Conecta la webcam y pulsa Actualizar."
                )
        if self.cap is None and getattr(self, "camera_label", None) is not None:
            if not self.camera_info:
                if cams:
                    kinds = ", ".join(f"{c['path']}={c['name']}" for c in cams)
                    self.camera_label.set("Cámaras V4L2 detectadas: " + kinds + " · elige una y pulsa Conectar.")
                else:
                    self.camera_label.set("Sin cámaras V4L2 detectadas.")

    def connect_kind(self, kind: str):
        """Cambia a la cámara integrada del equipo o a la webcam externa conectada."""
        if not self.available_cameras:
            self.refresh_cameras()
        candidates = [c for c in self.available_cameras if c["kind"] == kind]
        if not candidates:
            etiqueta = "integrada del equipo" if kind == "integrada" else "webcam externa conectada"
            messagebox.showwarning(
                "Cámara",
                f"No se detectó ninguna cámara {etiqueta} en /dev/video*. "
                "Conecta el dispositivo, pulsa Actualizar y elige la cámara en la lista.",
            )
            return
        self.camera_choice.set(candidates[0]["label"])
        self.connect()

    def connect(self):
        label = self.camera_choice.get()
        cam = self.camera_map.get(label)
        if cam is None:
            self.refresh_cameras()
            label = self.camera_choice.get()
            cam = self.camera_map.get(label)
        if cam is None:
            messagebox.showerror(
                "Cámara", "No hay cámara V4L2 seleccionada. Conecta la webcam y pulsa Actualizar."
            )
            return
        if (
            self.cap is not None
            or self.calibration is not None
            or self.pairs
            or self.pending_a is not None
            or getattr(self, "cal_corners", None)
        ):
            if not messagebox.askyesno(
                "Cambiar de cámara",
                f"¿Conectar {cam['label']}? Cambiar de cámara o reconectar invalida la calibración y capturas actuales "
                "(las evidencias guardadas en disco se conservan).",
            ):
                return
        idx = int(cam["index"])
        self.disconnect()
        cap = cv.VideoCapture(idx, cv.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror(
                "Cámara",
                f"No se pudo abrir {cam['path']} con V4L2. Verifica permisos "
                "(usuario en grupo video) o cierra otras aplicaciones que usen la cámara.",
            )
            self.status.set(f"No se pudo abrir {cam['path']} con V4L2.")
            return
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        fps_ok = cc.write(cap, cv.CAP_PROP_FPS, 30)
        ok, fr = cap.read()
        if not ok or fr is None:
            cap.release()
            messagebox.showerror("Cámara", "La cámara abrió pero no entregó imagen.")
            return
        self.cap = cap
        self.frame = fr
        self.ready_at = time.monotonic() + 0.8
        self.camera_info = {
            "indice": idx,
            "dispositivo": cam["path"],
            "nombre": cam["name"],
            "tipo": cam["kind"],
            "backend": cc.backend(cap),
            "resolucion_solicitada": [1280, 720],
            "resolucion_real": [fr.shape[1], fr.shape[0]],
            "fps_solicitados": 30,
            "fps_aceptado": bool(fps_ok),
            "fps_reportados": cc.read(cap, cv.CAP_PROP_FPS),
        }
        self.camera_report = {}
        self.lock_attempted = False
        self.partial_confirmed = False
        self.calibration_session = None
        self.clear_calibration()
        self.clear_session()
        self.read_controls()
        self.tabs.select(self.camera_tab)
        self.status.set(
            f"Cámara V4L2 conectada: {cam['path']} ({cam['name']}). "
            "Pulsa «Aplicar y bloquear» antes de calibrar o capturar."
        )

    def disconnect(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self.frame = None
        self.camera_report = {}
        self.camera_info = {}
        self.lock_attempted = False
        self.partial_confirmed = False
        if hasattr(self, "lock_wb"):
            self.lock_wb.set(False)
        if hasattr(self, "settings_preview"):
            self.settings_preview.configure(image="", text="Sin cámara")
            self.settings_preview.image = None
        if hasattr(self, "cal_preview"):
            self.cal_preview.configure(image="", text="Sin cámara")
            self.cal_preview.image = None
        if hasattr(self, "panels"):
            for k in ("live", "a", "b"):
                self.panels[k].configure(image="", text="Sin cámara" if k == "live" else "Sin imagen")
                self.panels[k].image = None
        if hasattr(self, "camera_label"):
            self.camera_label.set("Sin cámara conectada.")
            if hasattr(self, "control_read"):
                for name in cc.PROPS:
                    self.control_read[name].set("—")
                    self.control_states[name].set("Sin comprobar")
                for v in self.control_inputs.values():
                    v.set("")
        if hasattr(self, "cal_live_state"):
            self.cal_live_state.set("Sin cámara")

    def read_controls(self):
        if self.cap is None:
            return
        snap = cc.snapshot(self.cap)
        if self.camera_report:
            cc.refresh(self.cap, self.camera_report)
        for name, val in snap.items():
            self.control_read[name].set("—" if val is None else f"{val:g}")
            self.control_states[name].set(
                self.camera_report.get(name, {}).get("estado", "Solo lectura / compatibilidad no comprobada")
            )
        info = self.camera_info
        w, h = info["resolucion_real"]
        fps = info.get("fps_reportados")
        summary = cc.lock_summary(self.camera_report) if self.camera_report else "sin bloqueo aplicado"
        self.camera_label.set(
            f"{info['backend']} · {info['dispositivo']} · {w} × {h} reales · FPS reportados: {fps} · {summary}"
        )

    def settings_changed(self):
        if (
            self.calibration is not None
            or self.pairs
            or self.pending_a is not None
            or getattr(self, "cal_corners", None)
        ) and not messagebox.askyesno(
            "Cambiar ajustes de cámara",
            "Se eliminarán calibración y capturas actuales. Las fotos/evidencias guardadas en disco se conservan. ¿Continuar?",
        ):
            return False
        self.clear_calibration()
        self.clear_session()
        self.cal_reset_series(clear_app=False)
        return True

    def lock_controls(self):
        if self.cap is None:
            messagebox.showwarning("Cámara", "Conecta la webcam primero.")
            return
        if time.monotonic() < self.ready_at:
            messagebox.showwarning("Cámara", "Espera a que la imagen se estabilice.")
            return
        try:
            values = {
                name: float(v.get().strip().replace(",", "."))
                for name, v in self.control_inputs.items()
                if v.get().strip()
            }
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError
        except ValueError:
            messagebox.showerror("Parámetros", "Introduce números finitos o deja los campos vacíos.")
            return
        if self.lock_wb.get() and values.get("Temperatura de blanco", 0) <= 0:
            messagebox.showwarning(
                "Balance de blancos",
                "Introduce una temperatura positiva o desmarca la opción para conservar los colores actuales.",
            )
            return
        if "Temperatura de blanco" in values and not self.lock_wb.get():
            messagebox.showwarning(
                "Balance de blancos",
                "Marca el bloqueo opcional para cambiar la temperatura, o deja el campo vacío.",
            )
            return
        if not self.settings_changed():
            return
        self.camera_report = cc.apply_manual(self.cap, values, lock_wb=self.lock_wb.get())
        self.lock_attempted = True
        self.partial_confirmed = False
        self.ready_at = time.monotonic() + 0.6
        self.read_controls()
        self.tabs.select(self.camera_tab)
        self.status.set(
            "Ajustes V4L2 aplicados. Revisa los estados y pasa a «2. Calibración». "
            "Si un automatismo no se pudo verificar se pedirá confirmación al capturar."
        )

    def restore_colors(self):
        if self.cap is None:
            messagebox.showwarning("Cámara", "Conecta la webcam primero.")
            return
        if not self.settings_changed():
            return
        self.lock_wb.set(False)
        for name in ("Temperatura de blanco", "Tono", "Saturación", "Gamma", "Brillo", "Contraste"):
            self.control_inputs[name].set("")
        self.camera_report = {}
        self.lock_attempted = False
        self.partial_confirmed = False
        accepted, value = cc.restore_auto_wb(self.cap)
        self.ready_at = time.monotonic() + 2.0
        self.read_controls()
        if accepted:
            self.status.set(
                f"Balance automático solicitado (lectura V4L2: {value}). Espera unos segundos y verifica visualmente; luego bloquea y calibra."
            )
        else:
            self.status.set("El controlador V4L2 rechazó activar el balance automático.")
        self.tabs.select(self.camera_tab)

    def capture_ready(self) -> bool:
        if self.cap is None or self.frame is None or time.monotonic() < self.ready_at:
            messagebox.showwarning("Captura", "Conecta la cámara y espera a que la imagen se estabilice.")
            return False
        if not self.lock_attempted:
            messagebox.showwarning(
                "Captura", "Primero pulsa «Aplicar y bloquear» en la pestaña 1. Cámara y bloqueo."
            )
            self.tabs.select(self.camera_tab)
            return False
        if [self.frame.shape[1], self.frame.shape[0]] != self.camera_info["resolucion_real"]:
            messagebox.showwarning("Cámara", "Cambió la resolución. Reconecta y vuelve a calibrar.")
            return False
        cc.refresh(self.cap, self.camera_report)
        pending = [
            n for n in cc.AUTO[:2]
            if self.camera_report.get(n, {}).get("solicitado") is not None
            and not str(self.camera_report.get(n, {}).get("estado", "")).startswith("Coincide")
        ]
        if pending and not self.partial_confirmed:
            if not messagebox.askyesno(
                "Bloqueo parcial",
                "No se pudo verificar el modo manual de: " + ", ".join(pending)
                + ". Puedes continuar manteniendo iluminación y enfoque estables. ¿Continuar?",
            ):
                return False
            self.partial_confirmed = True
        return True

    # ------------------------------------------------------------- calibration
    def set_calibration(self, calib: dict, *, session: dict | None = None, source: str = ""):
        validate_calibration(calib)
        self.calibration = calib
        self.cal_size = tuple(int(v) for v in calib["size"])
        self.maps = get_undistort_maps(calib)
        self.calibration_session = copy.deepcopy(session) if session is not None else None
        self.cal_source = source
        self.cal_label.set("Calibración cargada: " + calibration_summary(calib))
        if hasattr(self, "cal_applied_label"):
            self.cal_applied_label.set("Calibración actual: " + calibration_summary(calib))
        self.clear_session()
        self.invalidate_result()

    def clear_calibration(self):
        self.calibration = None
        self.cal_size = None
        self.maps = None
        self.calibration_session = None
        self.cal_source = ""
        if hasattr(self, "cal_solved"):
            self.cal_solved = False
        if hasattr(self, "cal_applied_label"):
            self.cal_applied_label.set("Calibración actual: ninguna")
        self.cal_label.set("Sin calibración: completa la pestaña «2. Calibración».")
        self.clear_session()
        self.invalidate_result()

    def load_cal(self):
        p = filedialog.askopenfilename(filetypes=[("Calibración NumPy", "*.npz")])
        if not p:
            return
        self.load_cal_from_path(Path(p))

    def load_cal_from_path(self, p: Path):
        try:
            calib = load_calibration(p)
            if self.cap is not None:
                if tuple(calib["size"]) != tuple(self.camera_info["resolucion_real"]):
                    raise ValueError("La resolución de la calibración no coincide con la cámara actual.")
                if not self.lock_attempted:
                    raise ValueError("Primero conecta y bloquea la cámara antes de cargar la calibración.")
                meta = calib.get("meta")
                if meta:
                    if any(meta.get("camara", {}).get(k) != self.camera_info.get(k) for k in ("indice", "backend")):
                        raise ValueError("La cámara (índice/backend) no coincide con la serie de calibración.")
                    if meta.get("parametros") and meta.get("lecturas"):
                        drift = cc.changed(meta["lecturas"], cc.snapshot(self.cap), meta["parametros"])
                        if drift:
                            raise ValueError("Configuración actual distinta a la calibración: " + ", ".join(drift))
                    self.set_calibration(calib, session=meta.get("lecturas"), source=str(p))
                elif not messagebox.askyesno(
                    "Calibración sin metadatos",
                    "No puedo verificar que se usaron los mismos ajustes de cámara. ¿Cargar de todos modos?",
                ):
                    return
                else:
                    self.set_calibration(calib, session=None, source=str(p))
            else:
                self.set_calibration(calib, session=None, source=str(p))
            self.cal_label.set("Calibración cargada: " + calibration_summary(calib) + f" · {Path(p).name}")
            if hasattr(self, "cal_corners"):
                self.cal_feedback.set("Calibración cargada desde archivo. Puedes ir a «3. Captura por pares».")
            self.status.set("Calibración cargada. Pasa a «3. Captura por pares» o «Abrir sesión guardada».")
            self.tabs.select(getattr(self, "capture_tab", self.tabs.select()))
        except Exception as e:
            messagebox.showerror("Calibración", str(e))

    # --------------------------------------------------- carga de sesión guardada
    def open_session_browser(self):
        """Abre el restaurador con sesiones y calibraciones ordenadas por fecha/hora."""
        SessionBrowserDialog(
            self.root,
            on_open_session=self.load_session_from_path,
            on_load_calibration=self.load_cal_from_path,
            on_browse_folder=self.load_session_from_path,
        )

    def load_session_from_path(self, folder: Path):
        folder = Path(folder)
        if (
            self.calibration is not None or self.pairs
            or self.pending_a is not None or getattr(self, "cal_corners", None)
        ):
            if not messagebox.askyesno(
                "Abrir sesión guardada",
                f"Se cargará la sesión «{folder.name}» (calibración + pares) y se reconstruirá la nube. "
                "Se reemplazará la calibración/sesión actual. ¿Continuar?",
            ):
                return
        try:
            self._load_session_folder(folder)
        except Exception as e:
            messagebox.showerror("Abrir sesión guardada", str(e))
            self.status.set("No se pudo cargar la sesión: " + str(e).split("\n")[0])

    def load_session_folder(self):
        folder = filedialog.askdirectory(
            title="Selecciona una carpeta de sesión exportada (pares + calibración)"
        )
        if folder:
            self.load_session_from_path(Path(folder))

    @staticmethod
    def _discover_pairs(folder: Path):
        return discover_pair_files(Path(folder))

    def _find_session_calibration(self, folder: Path, pair_files=None) -> Path:
        # 1) Calibración dentro de la propia carpeta de sesión.
        local_candidates = [folder / "calibracion.npz", folder / "calibration.npz"]
        local_candidates += sorted(folder.glob("*.npz"))
        for p in local_candidates:
            if p.exists():
                try:
                    load_calibration(p)
                    return p
                except Exception:
                    continue
        # 2) Buscar automáticamente en calibraciones/ y sesiones/ (orden fecha/hora desc).
        target_size = None
        if pair_files:
            try:
                a = cv.imdecode(np.fromfile(str(pair_files[0][1]), dtype=np.uint8), cv.IMREAD_COLOR)
                if a is not None:
                    target_size = (a.shape[1], a.shape[0])
            except Exception:
                target_size = None
        for item in discover_calibrations():
            cal = item.get("calib") or {}
            if target_size is None or tuple(cal.get("size", ())) == target_size:
                return item["path"]
        # 3) Si no hay pares, la calibración más reciente del repo.
        cals = discover_calibrations()
        if cals:
            return cals[0]["path"]
        raise FileNotFoundError(
            "No se encontró una calibración válida en la carpeta ni en calibraciones/."
        )

    def _load_session_folder(self, folder: Path):
        pair_files = self._discover_pairs(folder)
        calib_path = self._find_session_calibration(folder, pair_files)
        calib = load_calibration(calib_path)
        self.status.set(f"Cargando sesión {folder.name}…")
        self.root.update_idletasks()

        # Respaldo: si no hay pares A/B pero hay nube guardada, cargar el PLY.
        if not pair_files:
            ply_board = folder / "nube_marco_tablero.ply"
            ply_view = folder / "nube.ply"
            ply_path = ply_board if ply_board.exists() else (ply_view if ply_view.exists() else None)
            if ply_path is None:
                raise FileNotFoundError(
                    "La carpeta no contiene pares A/B (par_XX_A.png / par_XX_B.png) ni una nube .ply."
                )
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(ply_path))
            pts = np.asarray(pcd.points, dtype=np.float32)
            if len(pts) == 0:
                raise ValueError(f"No se pudieron leer puntos de {ply_path.name}.")
            cols = np.zeros((len(pts), 3), dtype=np.uint8)
            if pcd.has_colors():
                cols = np.clip(np.asarray(pcd.colors) * 255.0, 0, 255).astype(np.uint8)
            raw_stats = {}
            metrics_path = folder / "metricas.json"
            if metrics_path.exists():
                try:
                    raw_stats = json.loads(metrics_path.read_text(encoding="utf-8"))
                    raw_stats = raw_stats.get("resultado", raw_stats)
                except Exception:
                    raw_stats = {}
            # Si el PLY está en vista (Z arriba) y hay R_vista, volver al marco tablero.
            if ply_path == ply_view and raw_stats.get("R_vista") is not None:
                M = np.asarray(raw_stats["R_vista"], dtype=np.float64)
                pts = (pts.astype(np.float64) @ M).astype(np.float32)
            stats = {
                "pares": int(raw_stats.get("pares", 0)),
                "puntos_antes_fusion": int(raw_stats.get("puntos_antes_fusion", len(pts))),
                "puntos_resultado": int(len(pts)),
                "modelo_calibracion": raw_stats.get("modelo_calibracion", calib["model"]),
                "patron_tablero": raw_stats.get("patron_tablero", list(calib["pattern"])),
                "lado_cuadrado_mm": raw_stats.get("lado_cuadrado_mm", calib["square_mm"]),
                "error_pose_medio_px": raw_stats.get("error_pose_medio_px", 0.0),
                "error_pose_max_px": raw_stats.get("error_pose_max_px", 0.0),
                "baseline_medio_mm": raw_stats.get("baseline_medio_mm", 0.0),
                "segundos": raw_stats.get("segundos", 0.0),
                "unidades": "milímetros (sistema de coordenadas del tablero)",
                "metodo": raw_stats.get("metodo", "Nube cargada desde PLY guardado"),
                "origen": f"Sesión PLY: {folder.name}",
                "pares_detalle": raw_stats.get("pares_detalle", []),
            }
            if raw_stats.get("R_vista") is not None:
                stats["R_vista"] = raw_stats["R_vista"]
            self.clear_session()
            self.set_calibration(calib, session=None, source=f"Sesión PLY: {folder.name}")
            res = Result(points=pts, colors=cols, depth=None, board_overlay=None, stats=stats, pair_stats=[])
            self._result_full = res
            self._filter_history = []
            self.result = res
            self.cal_label.set("Calibración cargada: " + calibration_summary(calib) + f" · sesión {folder.name}")
            self.display(res)
            self.status.set(f"Nube cargada desde {ply_path.name} ({len(pts):,} puntos). Lista para filtros.")
            return

        expected_size = (int(calib["size"][0]), int(calib["size"][1]))
        loaded_pairs = []
        errors = []
        for idx, path_a, path_b in pair_files:
            self.status.set(f"Cargando par {idx} ({len(loaded_pairs)+1}/{len(pair_files)})…")
            self.root.update_idletasks()
            a = cv.imdecode(np.fromfile(str(path_a), dtype=np.uint8), cv.IMREAD_COLOR)
            b = cv.imdecode(np.fromfile(str(path_b), dtype=np.uint8), cv.IMREAD_COLOR)
            if a is None or b is None:
                errors.append(f"Par {idx}: no se pudieron leer las imágenes.")
                continue
            if a.shape[:2] != b.shape[:2]:
                errors.append(f"Par {idx}: A y B tienen distinta resolución.")
                continue
            if (a.shape[1], a.shape[0]) != expected_size:
                errors.append(
                    f"Par {idx}: resolución {a.shape[1]}×{a.shape[0]} distinta de la calibración {expected_size[0]}×{expected_size[1]}."
                )
                continue
            try:
                # Calibrar primero para disponer de mapas al analizar.
                if self.calibration is None or self.cal_source != str(folder):
                    self.clear_session()
                    self.set_calibration(calib, session=None, source=str(folder))
                _ua, _ca, pose_a = self._analyze_frame(a)
                _ub, _cb, pose_b = self._analyze_frame(b)
                geom = self._pair_geometry(pose_a, pose_b)
                loaded_pairs.append({
                    "a": a, "b": b,
                    "info": {
                        "pose_error_a_px": float(pose_a["error_px"]),
                        "pose_error_b_px": float(pose_b["error_px"]),
                        "baseline_mm": geom["baseline_mm"],
                        "distancia_tablero_mm": geom["distancia_tablero_mm"],
                        "ratio_baseline": geom["ratio_baseline"],
                    },
                })
            except Exception as e:
                errors.append(f"Par {idx}: {e}")
        # Garantizar calibración cargada aunque no se haya entrado al bucle (p. ej. errores tempranos)
        if self.calibration is None or self.cal_source != str(folder):
            self.clear_session()
            self.set_calibration(calib, session=None, source=str(folder))
        if not loaded_pairs:
            raise ValueError("No se pudo validar ningún par de la carpeta.\n" + "\n".join(errors[:8]))
        self.pairs = loaded_pairs
        self.pending_a = None
        self.source = f"Sesión: {folder.name}"
        self._update_pair_status()
        # Mostrar últimas imágenes A/B en los paneles
        last = loaded_pairs[-1]
        self.image(self.panels["a"], last["a"], 500, 380)
        self.image(self.panels["b"], last["b"], 500, 380)
        self.cal_label.set(
            "Calibración cargada: " + calibration_summary(calib) + f" · sesión {folder.name}"
        )
        self.tabs.select(self.capture_tab)
        if errors:
            messagebox.showwarning(
                "Sesión cargada parcialmente",
                f"Se cargaron {len(loaded_pairs)} par(es); se omitieron {len(errors)}:\n"
                + "\n".join(errors[:8]),
            )
        self.status.set(
            f"Sesión «{folder.name}»: {len(loaded_pairs)} pares cargados desde carpeta. Reconstruyendo…"
        )
        self.root.update_idletasks()
        self.run()
        if self.calibration is not None:
            self.cal_label.set("Calibración cargada: " + calibration_summary(self.calibration) + f" · sesión {folder.name}")

    def build_capture_tab(self):
        tab = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(tab, text="3. Captura por pares")
        self.capture_tab = tab
        ttk.Label(tab, text="Paso 3: captura estéreo por pares con tablero visible", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(
            tab,
            text=(
                "Objeto y tablero deben permanecer QUIETOS. Captura A; desplaza solo la cámara lateralmente "
                "5–10 cm (aprox. 5–10 % de la distancia al objeto) y captura B. "
                "El tablero debe verse COMPLETO en ambas fotos; no puede taparlo el objeto. "
                "Cada par se añade a la sesión si el tablero se detecta y la pose es válida. "
                "Para más cobertura, captura más pares manteniendo objeto y tablero fijos: se fusionan en el marco del tablero."
            ),
            wraplength=1150, justify="left",
        ).pack(anchor="w", pady=2)
        ttk.Label(
            tab,
            text="Importante: si mueves el tablero entre pares, cada par queda en un sistema distinto; para fusionar, mantén objeto y tablero fijos.",
            wraplength=1150, justify="left", style="Hint.TLabel",
        ).pack(anchor="w", pady=(0, 3))
        ttk.Label(tab, textvariable=self.pair_status, font=("Segoe UI", 10, "bold"), wraplength=1150).pack(anchor="w", pady=2)

        panels = ttk.Frame(tab)
        panels.pack(fill="both", expand=True, pady=4)
        self.panels: dict[str, ttk.Label] = {}
        for i, (key, title) in enumerate(
            [("live", "Vista en vivo corregida (overlay tablero)"), ("a", "Última captura A"), ("b", "Última captura B")]
        ):
            fr = ttk.LabelFrame(panels, text=title, padding=4)
            fr.grid(row=0, column=i, sticky="nsew", padx=4)
            panels.columnconfigure(i, weight=1, uniform="panels")
            lab = ttk.Label(fr, text="Sin imagen", anchor="center")
            lab.pack(fill="both", expand=True)
            self.panels[key] = lab
        panels.rowconfigure(0, weight=1)
        ttk.Label(panels, textvariable=self._cap_live_state, style="Hint.TLabel").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(3, 0)
        )

        buttons = ttk.Frame(tab)
        buttons.pack(fill="x", pady=4)
        for text, cmd in (
            ("Capturar A", lambda: self.capture("a")),
            ("Capturar B", lambda: self.capture("b")),
            ("Quitar último par", self.remove_last_pair),
            ("Limpiar sesión", self.clear_session),
            ("Cargar par desde archivos", self.load_pair_files),
        ):
            b = ttk.Button(buttons, text=text, command=cmd)
            b.pack(side="left", padx=3)
            self.buttons.append(b)
        self.btn_reconstruct = ttk.Button(
            buttons, text="RECONSTRUIR TODO", command=self.run, style="Accent.TButton"
        )
        self.btn_reconstruct.pack(side="left", padx=8)
        self.buttons.append(self.btn_reconstruct)

        cols = ("par", "error_a", "error_b", "baseline", "distancia")
        self.pair_tree = ttk.Treeview(tab, columns=cols, show="headings", height=5)
        for c, title in zip(
            cols,
            ("Par", "Error pose A (px)", "Error pose B (px)", "Baseline (mm)", "Distancia tablero (mm)"),
        ):
            self.pair_tree.heading(c, text=title)
            self.pair_tree.column(c, width=180, anchor="center")
        self.pair_tree.pack(fill="x", pady=3)

    def _update_pair_status(self):
        self.pair_tree.delete(*self.pair_tree.get_children())
        for i, p in enumerate(self.pairs, 1):
            info = p.get("info", {})
            self.pair_tree.insert(
                "", "end", iid=str(i),
                values=(
                    i,
                    f"{info.get('pose_error_a_px', 0):.3f}",
                    f"{info.get('pose_error_b_px', 0):.3f}",
                    f"{info.get('baseline_mm', 0):.2f}",
                    f"{info.get('distancia_tablero_mm', 0):.1f}",
                ),
            )
        if not self.pairs:
            self.pair_status.set("Sin pares capturados.")
        elif self.pending_a is not None:
            self.pair_status.set(
                f"{len(self.pairs)} par(es) guardado(s) · A pendiente de B: desplaza la cámara lateralmente y captura B."
            )
        else:
            self.pair_status.set(f"{len(self.pairs)} par(es) listos para reconstruir/fusionar.")

    def _check_calibration_for_capture(self) -> bool:
        if self.calibration is None:
            messagebox.showwarning(
                "Calibración", "Primero completa la calibración intrínseca en la pestaña «2. Calibración» o cárgala."
            )
            self.tabs.select(self.cal_tab)
            return False
        if self.cap is not None and self.frame is not None:
            if tuple(self.cal_size) != (self.frame.shape[1], self.frame.shape[0]):
                messagebox.showwarning(
                    "Calibración",
                    "La resolución actual no coincide con la calibración. Reconecta a la resolución calibrada o recalibra.",
                )
                return False
            if self.calibration_session:
                drift = cc.changed(self.calibration_session, cc.snapshot(self.cap), self.camera_report)
                if drift:
                    messagebox.showwarning(
                        "Ajustes cambiados",
                        "Cambiaron ajustes de cámara desde la calibración: " + ", ".join(drift)
                        + ". Vuelve a bloquear y recalibrar antes de capturar.",
                    )
                    return False
        return True

    def _analyze_frame(self, frame: np.ndarray):
        if self.calibration is None:
            raise ValueError("No hay calibración cargada.")
        validate_calibration(self.calibration)
        if tuple(self.cal_size) != (frame.shape[1], frame.shape[0]):
            raise ValueError("La resolución de la imagen no coincide con la calibración.")
        if self.maps is None:
            self.maps = get_undistort_maps(self.calibration)
        u = undistort_image(frame, self.maps)
        pattern = tuple(int(v) for v in self.calibration["pattern"])
        gray = cv.cvtColor(u, cv.COLOR_BGR2GRAY)
        corners = detect_board(gray, pattern, thorough=True)
        if corners is None:
            raise ValueError(
                "Tablero no detectado: debe verse COMPLETO en la imagen, plano, nítido y sin que el objeto lo tape."
            )
        K_new = np.asarray(self.calibration["new_K"], dtype=np.float64)
        zero = np.zeros(5, dtype=np.float64)
        pose = solve_board_pose(
            corners, K_new, zero, pattern, float(self.calibration["square_mm"])
        )
        if pose["error_px"] > POSE_ERROR_LIMIT_PX:
            raise ValueError(
                f"Pose del tablero imprecisa ({pose['error_px']:.2f} px > {POSE_ERROR_LIMIT_PX:.1f} px). "
                "Repite con más nitidez, sin reflejos y con el tablero plano."
            )
        return u, corners, pose

    def _pair_geometry(self, pose_a: dict, pose_b: dict) -> dict:
        R_rel, t_rel, baseline_mm = relative_pose(pose_a, pose_b)
        distance_mm = float(np.linalg.norm(pose_a["t"]))
        if not np.isfinite(baseline_mm) or baseline_mm <= 0.1:
            raise ValueError("La pose relativa entre A y B es inválida (baseline nula).")
        ratio = baseline_mm / max(distance_mm, 1e-6)
        if ratio < 0.004:
            raise ValueError(
                "Desplazamiento lateral insuficiente entre A y B: mueve la cámara unos 5–10 % de la distancia al objeto."
            )
        if ratio > 0.9:
            raise ValueError(
                "Desplazamiento entre A y B demasiado grande: reduce la separación para conservar solapamiento."
            )
        return {
            "R_rel": R_rel,
            "t_rel": t_rel,
            "baseline_mm": float(baseline_mm),
            "distancia_tablero_mm": distance_mm,
            "ratio_baseline": float(ratio),
        }

    def capture_live_update(self, frame: np.ndarray):
        if self.cap is None:
            return
        now = time.monotonic()
        if now - self._cap_last_detect < 0.13:
            return
        self._cap_last_detect = now
        if self.calibration is None:
            self.image(self.panels["live"], frame, 500, 380)
            self._cap_live_state.set("Sin calibración: completa la pestaña 2 antes de capturar.")
            return
        try:
            validate_calibration(self.calibration)
            if tuple(self.cal_size) != (frame.shape[1], frame.shape[0]):
                self.image(self.panels["live"], frame, 500, 380)
                self._cap_live_state.set("Resolución distinta a la calibración.")
                return
            if self.maps is None:
                self.maps = get_undistort_maps(self.calibration)
            u = undistort_image(frame, self.maps)
            pattern = tuple(int(v) for v in self.calibration["pattern"])
            corners = detect_board(cv.cvtColor(u, cv.COLOR_BGR2GRAY), pattern, thorough=False)
            annotated = draw_board_overlay(
                u, corners, pattern,
                label="Tablero detectado: listo para capturar" if corners is not None
                else "Tablero NO detectado: debe verse completo y sin oclusión",
            )
            self.image(self.panels["live"], annotated, 500, 380)
            self._cap_live_state.set(
                f"Vista corregida ({MODEL_LABELS.get(self.calibration['model'], self.calibration['model'])}) · "
                + ("tablero detectado" if corners is not None else "tablero no detectado")
            )
        except Exception as e:
            self.image(self.panels["live"], frame, 500, 380)
            self._cap_live_state.set("Vista previa: " + str(e).split("\n")[0])

    def _show_capture(self, key: str, undistorted: np.ndarray, corners, label: str):
        pattern = tuple(int(v) for v in self.calibration["pattern"])
        annotated = draw_board_overlay(undistorted, corners, pattern, label=label)
        self.image(self.panels[key], annotated, 500, 380)

    def capture(self, key: str):
        if self.busy or not self.capture_ready():
            return
        if not self._check_calibration_for_capture():
            return
        try:
            frame = self.frame.copy()
            snap = cc.snapshot(self.cap)
            self.source = "Cámara"
            if key == "a":
                u, corners, pose = self._analyze_frame(frame)
                self.pending_a = {
                    "raw": frame, "annotated": draw_board_overlay(
                        u, corners, tuple(self.calibration["pattern"]),
                        label=f"A OK · error pose {pose['error_px']:.2f} px",
                    ),
                    "corners": corners, "pose": pose, "settings": snap,
                }
                self._show_capture("a", u, corners, f"A OK · pose {pose['error_px']:.2f} px")
                self.invalidate_result()
                self._update_pair_status()
                self.status.set(
                    "Captura A guardada. Sin mover objeto ni tablero, desplaza la cámara lateralmente 5–10 cm y pulsa Capturar B."
                )
                return
            if self.pending_a is None:
                messagebox.showwarning("Captura B", "Primero captura A (posición izquierda/inicial).")
                return
            drift = cc.changed(self.pending_a["settings"], snap, self.camera_report)
            if drift:
                messagebox.showwarning(
                    "Parámetros", "Cambiaron ajustes de cámara entre A y B: " + ", ".join(drift)
                    + ". Vuelve a capturar A y B."
                )
                return
            u, corners, pose_b = self._analyze_frame(frame)
            geom = self._pair_geometry(self.pending_a["pose"], pose_b)
            pair = {
                "a": self.pending_a["raw"].copy(),
                "b": frame,
                "info": {
                    "pose_error_a_px": float(self.pending_a["pose"]["error_px"]),
                    "pose_error_b_px": float(pose_b["error_px"]),
                    "baseline_mm": geom["baseline_mm"],
                    "distancia_tablero_mm": geom["distancia_tablero_mm"],
                    "ratio_baseline": geom["ratio_baseline"],
                },
            }
            self.pairs.append(pair)
            self._show_capture("b", u, corners, f"B OK · pose {pose_b['error_px']:.2f} px · baseline {geom['baseline_mm']:.2f} mm")
            self.pending_a = None
            self.invalidate_result()
            self._update_pair_status()
            self.status.set(
                f"Par {len(self.pairs)} añadido (baseline {geom['baseline_mm']:.2f} mm). "
                "Si quieres más cobertura, mantén objeto y tablero fijos y captura otro par desde otra posición; o pulsa RECONSTRUIR TODO."
            )
        except Exception as e:
            self.status.set("Captura rechazada: " + str(e))
            messagebox.showwarning("Captura", str(e))

    def load_pair_files(self):
        if not self._check_calibration_for_capture():
            return
        paths = filedialog.askopenfilenames(
            title="Selecciona dos imágenes del mismo par: A (izquierda) y B (derecha)",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp")],
        )
        if not paths:
            return
        if len(paths) != 2:
            messagebox.showwarning("Imágenes", "Selecciona exactamente dos archivos: A y B.")
            return
        ims = [cv.imdecode(np.fromfile(p, dtype=np.uint8), cv.IMREAD_COLOR) for p in paths]
        if any(im is None for im in ims):
            messagebox.showerror("Imágenes", "No se pudieron leer las imágenes.")
            return
        a, b = ims
        if a.shape != b.shape:
            messagebox.showerror("Imágenes", "A y B deben tener la misma resolución.")
            return
        if tuple(self.cal_size) != (a.shape[1], a.shape[0]):
            messagebox.showerror("Calibración", "La resolución de las imágenes no coincide con la calibración.")
            return
        try:
            ua, ca, pa = self._analyze_frame(a)
            ub, cb, pb = self._analyze_frame(b)
            geom = self._pair_geometry(pa, pb)
            self.pairs.append({
                "a": a, "b": b,
                "info": {
                    "pose_error_a_px": float(pa["error_px"]),
                    "pose_error_b_px": float(pb["error_px"]),
                    "baseline_mm": geom["baseline_mm"],
                    "distancia_tablero_mm": geom["distancia_tablero_mm"],
                    "ratio_baseline": geom["ratio_baseline"],
                },
            })
            self._show_capture("a", ua, ca, f"A archivo OK · pose {pa['error_px']:.2f} px")
            self._show_capture("b", ub, cb, f"B archivo OK · pose {pb['error_px']:.2f} px")
            self.source = "Archivos"
            self.pending_a = None
            self.invalidate_result()
            self._update_pair_status()
            self.status.set(f"Par {len(self.pairs)} cargado desde archivos y validado con el tablero.")
        except Exception as e:
            messagebox.showwarning("Par inválido", str(e))

    def remove_last_pair(self):
        if self.pending_a is not None:
            self.pending_a = None
            self.panels["a"].configure(image="", text="Sin imagen")
            self.panels["a"].image = None
            self.status.set("Captura A pendiente eliminada.")
        elif self.pairs:
            self.pairs.pop()
            self.status.set("Último par eliminado.")
        else:
            self.status.set("No hay pares que eliminar.")
            return
        self.invalidate_result()
        self._update_pair_status()

    def clear_session(self):
        self.pairs = []
        self.pending_a = None
        if hasattr(self, "panels"):
            for k in ("a", "b"):
                self.panels[k].configure(image="", text="Sin imagen")
                self.panels[k].image = None
        if hasattr(self, "pair_tree"):
            self._update_pair_status()
        self.invalidate_result()

    # ---------------------------------------------------------------- results
    def build_result_tab(self):
        wrapper = ttk.Frame(self.tabs)
        self.tabs.add(wrapper, text="4. Resultados")
        self.resulttab = wrapper
        canvas = tk.Canvas(wrapper, highlightthickness=0)
        vbar = ttk.Scrollbar(wrapper, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(canvas, padding=5)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        canvas.bind("<Button-4>", lambda _e: canvas.yview_scroll(-3, "units"))
        canvas.bind("<Button-5>", lambda _e: canvas.yview_scroll(3, "units"))
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
        self.result_canvas = canvas
        tab = inner
        ttk.Label(
            tab,
            text="Paso 4: nube fusionada de todos los pares. La vista y los archivos guardados usan Z arriba (objeto de pie).",
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")
        row1 = ttk.Frame(tab)
        row1.pack(fill="x", pady=(4, 2))
        b = ttk.Button(row1, text="Abrir en Open3D externo", command=self.open_open3d)
        b.pack(side="left", padx=3)
        self.buttons.append(b)
        b = ttk.Button(row1, text="Abrir en CloudCompare", command=self.open_cloudcompare)
        b.pack(side="left", padx=3)
        self.buttons.append(b)
        b = ttk.Button(row1, text="Guardar nube (.ply/.obj/.xyz)", command=self.save_cloud_file)
        b.pack(side="left", padx=3)
        self.buttons.append(b)
        b = ttk.Button(row1, text="Exportar resultados completos", command=self.export)
        b.pack(side="left", padx=3)
        self.buttons.append(b)
        row2 = ttk.Frame(tab)
        row2.pack(fill="x", pady=(0, 3))
        ttk.Label(row2, text="Puntos en pantalla:").pack(side="left", padx=(3, 0))
        self.view_quality_combo = ttk.Combobox(
            row2, textvariable=self.view_quality,
            values=list(self._view_budgets.keys()), state="readonly", width=17,
        )
        self.view_quality_combo.pack(side="left", padx=3)
        self.view_quality_combo.bind("<<ComboboxSelected>>", self.view_quality_changed)
        ttk.Label(
            row2,
            text="La limpieza y la vista trabajan en el marco del tablero; los archivos se guardan con Z arriba.",
            style="Hint.TLabel",
        ).pack(side="left", padx=6)

        clean = ttk.LabelFrame(tab, text="Limpieza de nube (no destructiva, reversible)", padding=4)
        clean.pack(fill="x", pady=(0, 3))

        def _entry(parent, label, var, width=4):
            ttk.Label(parent, text=label).pack(side="left", padx=(5, 0))
            ttk.Entry(parent, textvariable=var, width=width).pack(side="left", padx=2)

        r1 = ttk.Frame(clean)
        r1.pack(fill="x", pady=1)
        b = ttk.Button(r1, text="Quitar pared/piso (plano tablero)", command=self.filter_board_plane)
        b.pack(side="left", padx=2)
        self.buttons.append(b)
        _entry(r1, "Tol. mm:", self.f_tol_plane, 5)
        b = ttk.Button(r1, text="Quitar mesa/planos perpendiculares", command=self.filter_perp_planes)
        b.pack(side="left", padx=(8, 2))
        self.buttons.append(b)
        _entry(r1, "Tol. mm:", self.f_tol_perp, 5)
        _entry(r1, "Máx. planos:", self.f_max_planes, 3)
        _entry(r1, "Ángulo °:", self.f_angle, 4)

        r2 = ttk.Frame(clean)
        r2.pack(fill="x", pady=1)
        b = ttk.Button(r2, text="Quitar plano grande (RANSAC)", command=self.filter_generic_planes)
        b.pack(side="left", padx=2)
        self.buttons.append(b)
        _entry(r2, "Tol. mm:", self.f_tol_generic, 5)
        _entry(r2, "Máx. planos:", self.f_max_generic, 3)
        b = ttk.Button(r2, text="Quitar puntos dispersos", command=self.filter_outliers)
        b.pack(side="left", padx=(8, 2))
        self.buttons.append(b)
        _entry(r2, "Vecinos:", self.f_neighbors, 4)
        _entry(r2, "Desv.:", self.f_std, 4)
        _entry(r2, "Radio mm:", self.f_radius, 4)
        _entry(r2, "Mín. vec.:", self.f_min_neighbors, 3)

        r3 = ttk.Frame(clean)
        r3.pack(fill="x", pady=1)
        b = ttk.Button(r3, text="Aplicar voxel", command=self.filter_voxel)
        b.pack(side="left", padx=2)
        self.buttons.append(b)
        _entry(r3, "Voxel mm:", self.f_voxel, 5)
        b = ttk.Button(r3, text="Recorte rectangular (dibujar en visor)", command=self.start_rect_selection)
        b.pack(side="left", padx=(8, 2))
        self.buttons.append(b)
        b = ttk.Button(r3, text="Caja numérica…", command=self.filter_box_dialog)
        b.pack(side="left", padx=2)
        self.buttons.append(b)
        b = ttk.Button(r3, text="Limpieza recomendada (pared/piso + perpendiculares + outliers)", command=self.filter_recommended)
        b.pack(side="left", padx=(8, 2))
        self.buttons.append(b)
        b = ttk.Button(r3, text="Deshacer filtro", command=self.undo_filter)
        b.pack(side="left", padx=(8, 2))
        self.buttons.append(b)
        b = ttk.Button(r3, text="Restaurar original", command=self.restore_full_cloud)
        b.pack(side="left", padx=2)
        self.buttons.append(b)

        r4 = ttk.Frame(clean)
        r4.pack(fill="x", pady=1)
        b = ttk.Button(r4, text="Quitar color similar (RGB)", command=self.filter_color_similar)
        b.pack(side="left", padx=2)
        self.buttons.append(b)
        _entry(r4, "R:", self.f_color_r, 4)
        _entry(r4, "G:", self.f_color_g, 4)
        _entry(r4, "B:", self.f_color_b, 4)
        _entry(r4, "Tol.:", self.f_color_tol, 5)
        b = ttk.Button(r4, text="Elegir color…", command=self.pick_clean_color)
        b.pack(side="left", padx=6)
        self.buttons.append(b)
        ttk.Label(r4, text="(0–255; borra puntos cercanos a ese color, p. ej. mesa café)", style="Hint.TLabel").pack(side="left", padx=4)

        ttk.Label(clean, textvariable=self.filter_status, style="Hint.TLabel", wraplength=1150).pack(anchor="w", pady=(2, 0))
        ttk.Label(
            tab,
            text=(
                "Ayuda: pared/piso alineado con el tablero → «plano tablero»; mesa o pared perpendicular al tablero → «planos perpendiculares»; "
                "puntos sueltos → «outliers»; «RANSAC» quita cualquier plano grande; «voxel» reduce densidad. "
                "Abrir en Open3D/CloudCompare y Guardar nube usan la nube limpia actual; Exportar guarda nube limpia + completa + evidencias."
            ),
            style="Hint.TLabel", wraplength=1150, justify="left",
        ).pack(anchor="w")
        self.metrics_label = tk.StringVar(value="Aún no hay reconstrucción.")
        ttk.Label(tab, textvariable=self.metrics_label, wraplength=1150, justify="left").pack(anchor="w", pady=3)
        # Visor por defecto: Open3D embebido en Tkinter (render offscreen GPU).
        self.viewer3d = EmbeddedOpen3DView(
            tab, width=1000, height=470, on_rect_select=self.apply_rect_selection
        )
        self.viewer3d.frame.pack(fill="x", expand=False, pady=(2, 6))

    def build_diag_tab(self):
        tab = ttk.Frame(self.tabs, padding=5)
        self.tabs.add(tab, text="5. Diagnóstico")
        self.diag = tab
        ttk.Label(
            tab,
            text="Diagnóstico del último par procesado: overlay de tablero y mapa de profundidad (nube densa).",
            style="Hint.TLabel",
        ).pack(anchor="w")
        self.diag_overlay = ttk.Label(tab, text="Sin overlay de tablero", anchor="center")
        self.diag_overlay.pack(fill="both", expand=True, pady=3)
        self.diag_depth = ttk.Label(tab, text="Sin mapa de profundidad", anchor="center")
        self.diag_depth.pack(fill="both", expand=True, pady=3)

    def invalidate_result(self):
        self.result = None
        self._result_full = None
        self._filter_history = []
        if hasattr(self, "filter_status"):
            self.filter_status.set("Sin filtros aplicados. Nube original disponible.")
        if hasattr(self, "metrics_label"):
            self.metrics_label.set("Aún no hay reconstrucción.")
        if hasattr(self, "viewer3d"):
            self.viewer3d.clear()
        if hasattr(self, "diag_overlay"):
            self.diag_overlay.configure(image="", text="Sin overlay de tablero")
            self.diag_overlay.image = None
            self.diag_depth.configure(image="", text="Sin mapa de profundidad")
            self.diag_depth.image = None

    def run(self):
        if self.busy:
            return
        if not self.pairs:
            messagebox.showwarning("Reconstrucción", "Captura al menos un par A y B antes de reconstruir.")
            return
        if self.pending_a is not None:
            if not messagebox.askyesno(
                "Captura A sin B",
                "Hay una captura A sin su B. ¿Reconstruir solo los pares ya guardados?",
            ):
                return
        if self.calibration is None:
            messagebox.showwarning("Reconstrucción", "No hay calibración cargada.")
            return
        if self.cap is not None and self.calibration_session:
            drift = cc.changed(self.calibration_session, cc.snapshot(self.cap), self.camera_report)
            if drift:
                messagebox.showwarning(
                    "Ajustes cambiados",
                    "Los ajustes de cámara cambiaron desde la calibración: " + ", ".join(drift)
                    + ". Vuelve a bloquear y recalibrar.",
                )
                return
        self.invalidate_result()
        self.busy = True
        self.status.set("Reconstruyendo pares con tablero (SGBM, corrección de distorsión y fusión)…")
        for b in self.buttons:
            try:
                b.state(["disabled"])
            except Exception:
                pass
        pairs_copy = [{"a": p["a"].copy(), "b": p["b"].copy()} for p in self.pairs]
        calib = copy.deepcopy(self.calibration)
        dense = bool(self.dense.get())
        source = self.source

        def work():
            try:
                r = reconstruct_pairs(pairs_copy, calib, dense=dense, stride=2)
                r.stats["origen"] = source
                r.stats["calibracion"] = {
                    "modelo": calib["model"],
                    "rms_px": calib["rms"],
                    "size": list(calib["size"]),
                    "patron": list(calib["pattern"]),
                    "lado_mm": calib["square_mm"],
                    "balance": calib.get("balance", 0.0),
                }
                self.jobs.put((r, None))
            except Exception as e:
                self.jobs.put((None, str(e)))

        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        try:
            r, error = self.jobs.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            for b in self.buttons:
                try:
                    b.state(["!disabled"])
                except Exception:
                    pass
            if error:
                self.status.set("No se obtuvo reconstrucción: " + error)
                messagebox.showerror("Reconstrucción", error)
            else:
                self._result_full = r
                self._filter_history = []
                self.result = r
                self._view_reset_next = True
                self.display(r)
                if hasattr(self, "filter_status"):
                    self.filter_status.set(
                        f"Nube original: {len(r.points):,} puntos. Sin filtros aplicados."
                    )
        self._poll_id = self.root.after(100, self.poll)

    def view_quality_changed(self, _event=None):
        if self.result is not None:
            self.display(self.result)

    def _view_matrix(self, r=None):
        """Matriz 3x3 tablero -> vista por defecto (Z arriba, orientación de la imagen A)."""
        r = r if r is not None else self.result
        if r is not None and r.stats.get("R_vista") is not None:
            return np.asarray(r.stats["R_vista"], dtype=np.float64)
        # Fallback: X derecha, Y profundidad, Z = -Y_tablero.
        return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

    def _points_for_view(self, r=None):
        r = r if r is not None else self.result
        if r is None:
            return None
        M = self._view_matrix(r)
        return np.asarray(r.points, dtype=np.float64) @ M.T

    def display(self, r):
        p = r.points
        c = r.colors
        # Submuestreo SOLO para visualizar; la nube exportada conserva todos los puntos.
        budget = self._view_budgets.get(self.view_quality.get(), 30000)
        step = max(1, int(np.ceil(len(p) / max(int(budget), 1000))))
        M = self._view_matrix(r)
        full_disp = (p.astype(np.float64) @ M.T)
        disp = full_disp[::step]
        cs = c[::step]
        title = (
            f"{len(r.points):,} puntos | {r.stats.get('pares', len(r.pair_stats))} par(es) | "
            f"vista {len(disp):,} pts · Open3D embebido (Z arriba)"
        )
        reset = bool(getattr(self, "_view_reset_next", False))
        self.viewer3d.set_cloud(
            disp, cs, reset_view=reset, info=title, selection_points=full_disp
        )
        self._view_reset_next = False

        s = r.stats
        extra = ""
        if s.get("fondo_eliminado"):
            fg = s["fondo_eliminado"]
            extra = f" | Fondo eliminado: {fg.get('puntos_eliminados', 0):,} pts en {fg.get('planos_eliminados', 0)} plano(s)"
        if s.get("filtros_aplicados"):
            nombres = ", ".join(
                f"{f.get('filtro', '?')}(-{f.get('puntos_eliminados', 0):,})"
                for f in s["filtros_aplicados"]
            )
            extra += f" | Filtros aplicados: {nombres}"
        self.metrics_label.set(
            f"Pares: {s['pares']} | Puntos finales: {s['puntos_resultado']:,} "
            f"(antes de fusionar: {s['puntos_antes_fusion']:,}) | "
            f"Error pose medio: {s['error_pose_medio_px']:.3f} px "
            f"(máx: {s['error_pose_max_px']:.3f} px) | "
            f"Baseline medio: {s['baseline_medio_mm']:.2f} mm | "
            f"Modelo: {MODEL_LABELS.get(s['modelo_calibracion'], s['modelo_calibracion'])} | "
            f"Tablero: {s['patron_tablero'][0]}×{s['patron_tablero'][1]} esquinas, cuadrado {s['lado_cuadrado_mm']:.2f} mm | "
            f"Tiempo: {s['segundos']:.2f} s{extra}\n{s['metodo']}"
        )
        if r.board_overlay is not None:
            self.image(self.diag_overlay, r.board_overlay, 620, 380)
        if r.depth is not None:
            d = r.depth
            mask = np.isfinite(d)
            if np.any(mask):
                lo, hi = np.percentile(d[mask], [2, 98])
                gray = np.zeros(d.shape, np.uint8)
                gray[mask] = np.clip(255 * (d[mask] - lo) / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
                heat = cv.applyColorMap(gray, cv.COLORMAP_TURBO)
                heat[~mask] = 0
                self.image(self.diag_depth, heat, 620, 380)
            else:
                self.image(self.diag_depth, None)
                self.diag_depth.configure(text="Mapa de profundidad vacío")
        self.tabs.select(self.resulttab)
        if r.stats.get("filtros_aplicados"):
            nf = len(r.stats["filtros_aplicados"])
            self.status.set(f"Nube limpia lista: {len(r.points):,} puntos, {nf} filtro(s) aplicado(s).")
        else:
            self.status.set("Reconstrucción lista en el marco del tablero. Exporta resultados o revisa diagnóstico.")

    def _need_result(self) -> bool:
        if self.result is None or self._result_full is None:
            messagebox.showwarning("Limpieza", "Primero reconstruye la nube o abre una sesión guardada.")
            return False
        return True

    @staticmethod
    def _parse_float_var(var, name, *, positive=False, nonnegative=False):
        try:
            v = float(var.get().strip().replace(",", "."))
        except ValueError as exc:
            raise ValueError(f"{name}: introduce un número válido.") from exc
        if not math.isfinite(v):
            raise ValueError(f"{name}: valor no finito.")
        if positive and v <= 0:
            raise ValueError(f"{name}: debe ser positivo.")
        if nonnegative and v < 0:
            raise ValueError(f"{name}: debe ser >= 0.")
        return v

    @staticmethod
    def _parse_int_var(var, name, *, minimum=1):
        try:
            v = int(float(var.get().strip().replace(",", ".")))
        except ValueError as exc:
            raise ValueError(f"{name}: introduce un entero válido.") from exc
        if v < minimum:
            raise ValueError(f"{name}: debe ser >= {minimum}.")
        return v

    def _update_filter_status(self):
        if self.result is None:
            self.filter_status.set("Sin nube.")
            return
        s = self.result.stats
        filtros = s.get("filtros_aplicados", [])
        origen = len(self._result_full.points) if self._result_full is not None else len(self.result.points)
        if filtros:
            cadena = " → ".join(
                f"{f.get('filtro', 'filtro')} (-{f.get('puntos_eliminados', 0):,})" for f in filtros
            )
            self.filter_status.set(
                f"Nube actual: {len(self.result.points):,} pts (original: {origen:,}) · Filtros: {cadena} · "
                f"Deshacer disponibles: {len(self._filter_history)}"
            )
        else:
            self.filter_status.set(f"Nube original: {len(self.result.points):,} puntos. Sin filtros aplicados.")

    def _apply_filter_result(self, new_points, new_colors, infos):
        infos_list = infos if isinstance(infos, list) else [infos]
        if new_points is None or len(new_points) == 0:
            messagebox.showwarning("Limpieza", "El filtro eliminó todos los puntos; no se aplicó el cambio.")
            return False
        prev = self.result
        stats = copy.deepcopy(prev.stats)
        filtros = list(stats.get("filtros_aplicados", []))
        for inf in infos_list:
            if inf:
                filtros.append(copy.deepcopy(inf))
        stats["filtros_aplicados"] = filtros
        stats["puntos_sin_filtros"] = int(len(self._result_full.points)) if self._result_full is not None else int(len(prev.points))
        stats["puntos_resultado"] = int(len(new_points))
        # Limpiar campo legado si existía
        stats.pop("fondo_eliminado", None)
        new_result = type(prev)(
            points=np.asarray(new_points, dtype=np.float32),
            colors=np.asarray(new_colors, dtype=np.uint8),
            depth=prev.depth,
            board_overlay=prev.board_overlay,
            stats=stats,
            pair_stats=prev.pair_stats,
        )
        self._filter_history.append(prev)
        self.result = new_result
        self.display(new_result)
        self._update_filter_status()
        removed = sum(int(i.get("puntos_eliminados", 0)) for i in infos_list if i)
        self.status.set(
            f"Filtro aplicado: -{removed:,} puntos. Quedan {len(new_points):,} puntos (original {stats['puntos_sin_filtros']:,})."
        )
        return True

    def filter_board_plane(self):
        if not self._need_result():
            return
        try:
            tol = self._parse_float_var(self.f_tol_plane, "Tolerancia plano tablero", positive=True)
            pts, cols, info = remove_board_plane(self.result.points, self.result.colors, tol)
        except Exception as e:
            messagebox.showerror("Quitar pared/piso", str(e))
            return
        if info["puntos_eliminados"] == 0:
            self.status.set("No se eliminaron puntos con esa tolerancia (pared/piso ya limpio o fuera de banda).")
            return
        self._apply_filter_result(pts, cols, info)

    def filter_perp_planes(self):
        if not self._need_result():
            return
        try:
            tol = self._parse_float_var(self.f_tol_perp, "Tolerancia perpendiculares", positive=True)
            maxp = self._parse_int_var(self.f_max_planes, "Máx. planos", minimum=1)
            ang = self._parse_float_var(self.f_angle, "Ángulo", positive=True)
            if ang >= 90:
                raise ValueError("Ángulo debe ser < 90°.")
            self.status.set("Buscando planos perpendiculares al tablero (mesa/pared) con RANSAC…")
            self.root.update_idletasks()
            pts, cols, info = remove_perpendicular_planes(
                self.result.points, self.result.colors,
                tolerance_mm=tol, max_planes=maxp, angle_tol_deg=ang,
            )
        except Exception as e:
            messagebox.showerror("Quitar mesa/perpendiculares", str(e))
            return
        if info["puntos_eliminados"] == 0:
            self.status.set("No se encontraron planos perpendiculares con esos parámetros.")
            return
        self._apply_filter_result(pts, cols, info)

    def filter_generic_planes(self):
        if not self._need_result():
            return
        try:
            tol = self._parse_float_var(self.f_tol_generic, "Tolerancia RANSAC", positive=True)
            maxp = self._parse_int_var(self.f_max_generic, "Máx. planos", minimum=1)
            self.status.set("Eliminando planos dominantes (RANSAC genérico)…")
            self.root.update_idletasks()
            pts, cols, raw = remove_dominant_planes(
                self.result.points, self.result.colors,
                max_planes=maxp, distance_mm=tol,
            )
            info = {
                "filtro": "planos_dominantes",
                "tolerancia_mm": tol,
                "max_planos": maxp,
                "planos_eliminados": int(raw.get("planos_eliminados", 0)),
                "puntos_antes": int(len(self.result.points)),
                "puntos_eliminados": int(len(self.result.points) - len(pts)),
                "puntos_despues": int(len(pts)),
                "detalle": raw.get("detalle", []),
            }
        except Exception as e:
            messagebox.showerror("Quitar plano grande", str(e))
            return
        if info["puntos_eliminados"] == 0:
            self.status.set("No se encontraron planos dominantes con esos parámetros.")
            return
        self._apply_filter_result(pts, cols, info)

    def filter_outliers(self):
        if not self._need_result():
            return
        try:
            nb = self._parse_int_var(self.f_neighbors, "Vecinos", minimum=2)
            std = self._parse_float_var(self.f_std, "Desviación estándar", positive=True)
            radius = self._parse_float_var(self.f_radius, "Radio", nonnegative=True)
            minv = self._parse_int_var(self.f_min_neighbors, "Mín. vecinos", minimum=1)
            self.status.set("Eliminando puntos dispersos (outliers) con Open3D…")
            self.root.update_idletasks()
            pts, cols, info = remove_outliers(
                self.result.points, self.result.colors,
                nb_neighbors=nb, std_ratio=std, radius_mm=radius, min_neighbors=minv,
            )
        except Exception as e:
            messagebox.showerror("Quitar puntos dispersos", str(e))
            return
        if info["puntos_eliminados"] == 0:
            self.status.set("No se eliminaron puntos dispersos con esos parámetros.")
            return
        self._apply_filter_result(pts, cols, info)

    def filter_voxel(self):
        if not self._need_result():
            return
        try:
            vox = self._parse_float_var(self.f_voxel, "Voxel", positive=True)
            self.status.set("Reduciendo densidad por voxel…")
            self.root.update_idletasks()
            pts, cols, info = filter_voxel_downsample(self.result.points, self.result.colors, vox)
        except Exception as e:
            messagebox.showerror("Aplicar voxel", str(e))
            return
        if info["puntos_eliminados"] == 0:
            self.status.set("El voxel no eliminó puntos (prueba un tamaño mayor).")
            return
        self._apply_filter_result(pts, cols, info)

    def filter_color_similar(self):
        if not self._need_result():
            return
        try:
            rgb = []
            for var, name in ((self.f_color_r, "R"), (self.f_color_g, "G"), (self.f_color_b, "B")):
                v = self._parse_int_var(var, name, minimum=0)
                if v > 255:
                    raise ValueError(f"{name}: debe estar entre 0 y 255.")
                rgb.append(v)
            tol = self._parse_float_var(self.f_color_tol, "Tolerancia de color", nonnegative=True)
            if tol > 441.7:
                raise ValueError("Tolerancia de color demasiado alta (máx. ~442).")
            self.status.set(f"Quitando puntos de color similar a RGB{tuple(rgb)} (tol {tol:g})…")
            self.root.update_idletasks()
            pts, cols, info = remove_color_similar(
                self.result.points, self.result.colors,
                target_rgb=tuple(rgb), tolerance=tol,
            )
        except Exception as e:
            messagebox.showerror("Quitar color similar", str(e))
            return
        if info["puntos_eliminados"] == 0:
            self.status.set("No se eliminaron puntos con ese color/tolerancia; ajusta RGB o aumenta la tolerancia.")
            return
        self._apply_filter_result(pts, cols, info)

    def pick_clean_color(self):
        from tkinter import colorchooser
        try:
            r = int(float(self.f_color_r.get()))
            g = int(float(self.f_color_g.get()))
            b = int(float(self.f_color_b.get()))
        except ValueError:
            r, g, b = 150, 110, 80
        rgb, _hex = colorchooser.askcolor(color=f"#{max(0,min(255,r)):02x}{max(0,min(255,g)):02x}{max(0,min(255,b)):02x}",
                                          title="Elige el color a quitar")
        if rgb is not None:
            self.f_color_r.set(str(int(rgb[0])))
            self.f_color_g.set(str(int(rgb[1])))
            self.f_color_b.set(str(int(rgb[2])))
            self.status.set(f"Color objetivo actualizado a RGB({int(rgb[0])}, {int(rgb[1])}, {int(rgb[2])}). Pulsa «Quitar color similar (RGB)».")

    def filter_recommended(self):
        """F1 + F2 + F4 con los parámetros actuales, como un solo paso reversible."""
        if not self._need_result():
            return
        try:
            tol_plane = self._parse_float_var(self.f_tol_plane, "Tolerancia plano tablero", positive=True)
            tol_perp = self._parse_float_var(self.f_tol_perp, "Tolerancia perpendiculares", positive=True)
            maxp = self._parse_int_var(self.f_max_planes, "Máx. planos", minimum=1)
            ang = self._parse_float_var(self.f_angle, "Ángulo", positive=True)
            nb = self._parse_int_var(self.f_neighbors, "Vecinos", minimum=2)
            std = self._parse_float_var(self.f_std, "Desviación estándar", positive=True)
            radius = self._parse_float_var(self.f_radius, "Radio", nonnegative=True)
            minv = self._parse_int_var(self.f_min_neighbors, "Mín. vecinos", minimum=1)
            self.status.set("Aplicando limpieza recomendada (plano tablero + perpendiculares + outliers)…")
            self.root.update_idletasks()
            pts, cols = self.result.points, self.result.colors
            infos = []
            pts, cols, info1 = remove_board_plane(pts, cols, tol_plane)
            infos.append(info1)
            if len(pts):
                pts, cols, info2 = remove_perpendicular_planes(
                    pts, cols, tolerance_mm=tol_perp, max_planes=maxp, angle_tol_deg=ang
                )
                infos.append(info2)
            if len(pts):
                pts, cols, info3 = remove_outliers(
                    pts, cols, nb_neighbors=nb, std_ratio=std, radius_mm=radius, min_neighbors=minv
                )
                infos.append(info3)
        except Exception as e:
            messagebox.showerror("Limpieza recomendada", str(e))
            return
        self._apply_filter_result(pts, cols, infos)

    def start_rect_selection(self):
        if not self._need_result():
            return
        try:
            self.result_canvas.update_idletasks()
            self.result_canvas.yview_moveto(1.0)
            self.viewer3d.toggle_selection_mode(True)
            self.status.set(
                "Modo recorte rectangular activo: dibuja un rectángulo en el visor Open3D para CONSERVAR "
                "solo los puntos que caen dentro según la perspectiva actual. ESC o «Cancelar selección» para salir."
            )
        except Exception as e:
            messagebox.showerror("Recorte rectangular", str(e))

    def apply_rect_selection(self, mask):
        if self.result is None:
            return
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if len(mask) != len(self.result.points):
            messagebox.showerror("Recorte rectangular", "La selección no coincide con la nube actual.")
            return
        if not mask.any():
            self.status.set("El rectángulo no contiene puntos; no se aplicó recorte.")
            return
        if mask.all():
            self.status.set("El rectángulo contiene todos los puntos; no se aplicó recorte.")
            return
        prev = self.result
        pts = prev.points[mask]
        cols = prev.colors[mask]
        info = {
            "filtro": "caja_rectangular_vista",
            "criterio": "proyección en perspectiva de los puntos al rectángulo dibujado sobre la vista Open3D actual",
            "puntos_antes": int(len(prev.points)),
            "puntos_eliminados": int(len(prev.points) - len(pts)),
            "puntos_despues": int(len(pts)),
        }
        if self._apply_filter_result(pts, cols, info):
            self.status.set(
                f"Recorte rectangular aplicado: se conservan {len(pts):,} puntos; "
                f"se eliminaron {info['puntos_eliminados']:,}."
            )

    def filter_box_dialog(self):
        if not self._need_result():
            return
        disp = self._points_for_view(self.result)
        if len(disp) == 0:
            return
        lo = np.percentile(disp, 1, axis=0)
        hi = np.percentile(disp, 99, axis=0)
        win = tk.Toplevel(self.root)
        win.title("Recorte por caja 3D (vista X derecha, Y profundidad, Z arriba)")
        win.transient(self.root)
        vals = {}
        names = ("X min", "X max", "Y min", "Y max", "Z min", "Z max")
        defaults = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        frm = ttk.Frame(win, padding=10)
        frm.pack(fill="both", expand=True)
        for i, (name, default) in enumerate(zip(names, defaults)):
            ttk.Label(frm, text=name + " (mm):").grid(row=i, column=0, sticky="e", pady=2)
            var = tk.StringVar(value=f"{float(default):.2f}")
            ttk.Entry(frm, textvariable=var, width=12).grid(row=i, column=1, sticky="w", padx=4, pady=2)
            vals[name] = var

        def apply_crop():
            try:
                xmin = float(vals["X min"].get().replace(",", "."))
                xmax = float(vals["X max"].get().replace(",", "."))
                ymin = float(vals["Y min"].get().replace(",", "."))
                ymax = float(vals["Y max"].get().replace(",", "."))
                zmin = float(vals["Z min"].get().replace(",", "."))
                zmax = float(vals["Z max"].get().replace(",", "."))
                pts_v, cols, info = crop_box(
                    disp, self.result.colors,
                    xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax,
                )
                M = self._view_matrix(self.result)
                pts_board = (np.asarray(pts_v, dtype=np.float64) @ M).astype(np.float32)
                info["filtro"] = "caja_3d"
                info["coordenadas"] = "vista (X derecha, Y profundidad, Z arriba)"
                if self._apply_filter_result(pts_board, cols, info):
                    win.destroy()
            except Exception as e:
                messagebox.showerror("Recorte por caja", str(e), parent=win)

        ttk.Button(frm, text="Aplicar recorte", command=apply_crop).grid(row=6, column=0, pady=8)
        ttk.Button(frm, text="Cancelar", command=win.destroy).grid(row=6, column=1, sticky="w", pady=8)

    def undo_filter(self):
        if not self._filter_history:
            self.status.set("No hay filtros que deshacer.")
            return
        prev = self._filter_history.pop()
        self.result = prev
        self.display(prev)
        self._update_filter_status()
        self.status.set(f"Último filtro deshecho. Quedan {len(prev.points):,} puntos.")

    def restore_full_cloud(self):
        if self._result_full is None:
            messagebox.showwarning("Nube", "No hay nube reconstruida para restaurar.")
            return
        self.result = self._result_full
        self._filter_history = []
        self.display(self.result)
        self._update_filter_status()
        self.status.set("Nube completa restaurada (sin filtros).")

    def _write_temp_cloud(self, suffix=".ply"):
        """Guarda la nube actual en un PLY temporal (vista Z arriba) para visor externo."""
        if self.result is None:
            return None
        tmp_dir = Path(tempfile.gettempdir()) / "opencode"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path = tmp_dir / f"monoscan_view_{os.getpid()}_{int(time.time() * 1000)}{suffix}"
        write_ply(str(path), self._points_for_view(self.result), self.result.colors)
        return path

    def open_open3d(self):
        if self.result is None:
            messagebox.showwarning("Open3D", "Primero reconstruye la nube.")
            return
        path = self._write_temp_cloud(".ply")
        script = ROOT / "visor_open3d.py"
        env = os.environ.copy()
        env["MONOSCAN_TEMP_PLY"] = str(path)
        try:
            subprocess.Popen(
                [sys.executable, str(script), str(path)],
                cwd=str(ROOT), env=env,
            )
            self.status.set("Abriendo nube en Open3D… (ventana independiente)")
        except Exception as e:
            try:
                path.unlink()
            except OSError:
                pass
            messagebox.showerror(
                "Open3D",
                f"No se pudo abrir Open3D: {e}\nInstala con: .venv/bin/pip install open3d",
            )

    def _cloudcompare_command(self) -> str | None:
        for cand in (
            shutil.which("cloudcompare"),
            shutil.which("CloudCompare"),
            "/home/off/.local/bin/cloudcompare",
            "/home/off/.local/opt/cloudcompare/usr/bin/CloudCompare",
        ):
            if cand and Path(cand).exists():
                return cand
        return None

    def open_cloudcompare(self):
        if self.result is None:
            messagebox.showwarning("CloudCompare", "Primero reconstruye la nube.")
            return
        cc_bin = self._cloudcompare_command()
        if cc_bin is None:
            messagebox.showerror(
                "CloudCompare",
                "CloudCompare no está instalado. Usa «Guardar nube de puntos (.ply)» y ábrela cuando lo tengas.",
            )
            return
        path = self._write_temp_cloud(".ply")
        env = os.environ.copy()
        # Añadir rutas de la copia local extraída (también válido si cc_bin es el wrapper).
        prefix = Path("/home/off/.local/opt/cloudcompare")
        if prefix.exists():
            local_lib = prefix / "usr/lib/x86_64-linux-gnu"
            cc_lib = local_lib / "cloudcompare"
            old = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(
                [str(cc_lib), str(local_lib), str(prefix / "usr/lib")]
                + ([old] if old else [])
            )
        try:
            subprocess.Popen([cc_bin, str(path)], env=env)
            self.status.set("Abriendo nube en CloudCompare… (ventana independiente)")
        except Exception as e:
            try:
                path.unlink()
            except OSError:
                pass
            messagebox.showerror("CloudCompare", f"No se pudo abrir CloudCompare: {e}")

    def save_cloud_file(self):
        """Guarda directamente la nube de puntos actual en PLY/OBJ/XYZ/ASC."""
        if self.result is None:
            messagebox.showwarning("Guardar nube", "Primero reconstruye.")
            return
        path = filedialog.asksaveasfilename(
            title="Guardar nube de puntos",
            defaultextension=".ply",
            initialfile="nube.ply",
            filetypes=[
                ("Nube PLY binaria", "*.ply"),
                ("Nube OBJ (vértices con color)", "*.obj"),
                ("Nube XYZ/RGB texto", "*.xyz"),
                ("Nube ASC texto", "*.asc"),
            ],
        )
        if not path:
            return
        try:
            r = self.result
            pts = self._points_for_view(r)  # vista por defecto: Z arriba
            ext = Path(path).suffix.lower()
            if ext == ".ply":
                write_ply(path, pts, r.colors)
            elif ext == ".obj":
                with open(path, "w", encoding="ascii") as f:
                    f.write("# MonoScan 3D point cloud (X derecha, Y profundidad, Z arriba; RGB color)\n")
                    for p, c in zip(pts, r.colors):
                        f.write(
                            f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} "
                            f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
                        )
            elif ext in (".xyz", ".asc"):
                arr = np.column_stack((pts, r.colors.astype(np.int32)))
                np.savetxt(
                    path, arr,
                    fmt="%.4f %.4f %.4f %d %d %d",
                    header="x y z r g b (X derecha, Y profundidad, Z arriba)",
                    comments="# ",
                )
            else:
                messagebox.showerror("Guardar nube", "Formato no soportado. Usa .ply, .obj, .xyz o .asc.")
                return
            self.status.set(f"Nube guardada en vista Z arriba ({len(r.points):,} puntos): {path}")
            messagebox.showinfo(
                "Nube guardada",
                f"Nube de puntos guardada en:\n{path}\n\n"
                "Orientación guardada: Z arriba (objeto de pie), lista para abrir en "
                "CloudCompare, MeshLab, Blender u Open3D.",
            )
        except Exception as e:
            messagebox.showerror("Guardar nube", str(e))

    def export(self):
        if self.result is None:
            messagebox.showwarning("Exportar", "Primero reconstruye.")
            return
        parent = filedialog.askdirectory(title="Carpeta para guardar los resultados")
        if not parent:
            return
        p = Path(parent) / ("monoscan_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        p.mkdir(parents=True)
        r = self.result
        # Nube principal (limpia) en la vista por defecto (Z arriba),
        # copia completa sin filtros y copia en el marco original del tablero.
        write_ply(str(p / "nube.ply"), self._points_for_view(r), r.colors)
        if self._result_full is not None:
            write_ply(
                str(p / "nube_completa.ply"),
                self._points_for_view(self._result_full),
                self._result_full.colors,
            )
        write_ply(str(p / "nube_marco_tablero.ply"), r.points, r.colors)
        for i, pair in enumerate(self.pairs, 1):
            (p / f"par_{i:02d}_A.png").write_bytes(cv.imencode(".png", pair["a"])[1].tobytes())
            (p / f"par_{i:02d}_B.png").write_bytes(cv.imencode(".png", pair["b"])[1].tobytes())
        if r.depth is not None:
            np.save(p / "profundidad.npy", r.depth)
            d = r.depth
            mask = np.isfinite(d)
            if np.any(mask):
                lo, hi = np.percentile(d[mask], [2, 98])
                gray = np.zeros(d.shape, np.uint8)
                gray[mask] = np.clip(255 * (d[mask] - lo) / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
                heat = cv.applyColorMap(gray, cv.COLORMAP_TURBO)
                heat[~mask] = 0
                (p / "profundidad.png").write_bytes(cv.imencode(".png", heat)[1].tobytes())
        if r.board_overlay is not None:
            (p / "tablero_overlay.png").write_bytes(cv.imencode(".png", r.board_overlay)[1].tobytes())
        if hasattr(self, "viewer3d"):
            self.viewer3d.export_image(str(p / "vista_3d.png"))
        (p / "metricas.json").write_text(
            json.dumps(result_to_dict(r, self.calibration), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self.calibration is not None:
            save_calibration(p / "calibracion.npz", self.calibration)
        self.status.set("Guardado en " + str(p))
        messagebox.showinfo("Exportación", "Resultados guardados en:\n" + str(p))

    # ------------------------------------------------------------------ loop
    def tick(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.frame = frame
                self.tick_count += 1
                current = self.tabs.select()
                if current == str(self.camera_tab):
                    self.image(self.settings_preview, frame, 430, 340)
                elif current == str(self.cal_tab):
                    self.cal_live_update(frame)
                elif current == str(self.capture_tab):
                    self.capture_live_update(frame)
            else:
                self.disconnect()
                self.status.set("Se perdió la conexión de la cámara V4L2.")
        self._tick_id = self.root.after(45, self.tick)

    def _toggle_app_fullscreen(self, _event=None):
        try:
            current = bool(self.root.attributes("-fullscreen"))
            self.root.attributes("-fullscreen", not current)
        except Exception:
            pass

    def close(self):
        for attr in ("_tick_id", "_poll_id"):
            try:
                aid = getattr(self, attr, None)
                if aid is not None:
                    self.root.after_cancel(aid)
            except Exception:
                pass
        try:
            if hasattr(self, "viewer3d"):
                self.viewer3d.close()
        except Exception:
            pass
        self.disconnect()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
