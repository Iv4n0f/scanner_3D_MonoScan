"""Visor Open3D embebido en Tkinter (OffscreenRenderer + canvas).

Renderiza con Open3D (GPU/Vulkan) en un canvas Tkinter. Permite rotar con
arrastre, zoom con rueda/botones, pan, vista inicial, guardar PNG y una vista
a pantalla completa que reutiliza el mismo renderer (sin crear un segundo
contexto OpenGL).
"""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk
from typing import Optional

import numpy as np
from PIL import Image, ImageTk


class EmbeddedOpen3DView:
    def __init__(self, parent, *, width: int = 900, height: int = 470, allow_fullscreen: bool = True,
                 on_rect_select=None):
        import open3d as o3d
        self.o3d = o3d
        self.width = int(width)
        self.height = int(height)
        self.allow_fullscreen = allow_fullscreen
        self.frame = ttk.Frame(parent)
        self._renderer = None
        self._scene = None
        self._pcd = None
        self._has_cloud = False
        self._last_points = None
        self._last_colors = None
        self._resize_after_id = None
        self._fullscreen_win = None
        self._fullscreen_canvas = None
        self._fullscreen_img_item = None
        self._fullscreen_photo = None
        self._fullscreen_after_id = None
        self._fs_w = width
        self.on_rect_select = on_rect_select
        self._selection_points = None
        self.selection_mode = False
        self._sel_start = None
        self._sel_item = None
        self._sel_canvas = None
        self._cloud_info = ""
        self._fs_h = height
        self._material = o3d.visualization.rendering.MaterialRecord()
        self._material.shader = "defaultUnlit"
        self._material.point_size = 2.0
        self._render_w = 1280
        self._render_h = 720
        self._display_w = self.width
        self._display_h = self.height
        self._create_renderer(self._render_w, self._render_h)
        self._center = np.zeros(3, dtype=np.float64)
        self._radius = 100.0
        self._azim = 0.0
        self._elev = math.radians(14.0)
        self._dist = 500.0
        self._fov = 45.0
        self._last_image: Optional[np.ndarray] = None
        self._photo = None
        self._drag = None

        bar = ttk.Frame(self.frame)
        bar.pack(fill="x", pady=(0, 2))
        ttk.Button(bar, text="Vista inicial", command=self.reset_view).pack(side="left", padx=2)
        ttk.Button(bar, text="Zoom +", command=lambda: self.zoom(0.85)).pack(side="left", padx=2)
        ttk.Button(bar, text="Zoom −", command=lambda: self.zoom(1.18)).pack(side="left", padx=2)
        ttk.Button(bar, text="Guardar vista PNG", command=self._ask_save_snapshot).pack(side="left", padx=2)
        self.sel_button_var = tk.StringVar(value="Rectángulo (caja 3D)")
        self.sel_button = ttk.Button(bar, textvariable=self.sel_button_var, command=self.toggle_selection_mode)
        self.sel_button.pack(side="left", padx=2)
        if self.allow_fullscreen:
            ttk.Button(bar, text="Pantalla completa", command=self.open_fullscreen).pack(side="left", padx=2)
        self.info_var = tk.StringVar(value="Open3D embebido · arrastra para rotar · rueda para zoom · doble clic = vista inicial")
        ttk.Label(bar, textvariable=self.info_var, style="Hint.TLabel").pack(side="left", padx=8)

        self.canvas = tk.Canvas(
            self.frame, width=self.width, height=self.height,
            bg="#12141a", highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self._img_item = self.canvas.create_image(self.width // 2, self.height // 2, anchor="center")
        self._placeholder = self.canvas.create_text(
            self.width // 2, self.height // 2,
            text="Aún no hay nube reconstruida\n(Open3D se mostrará aquí)",
            fill="#c8cdd8", font=("Segoe UI", 12), justify="center",
        )
        self._bind_canvas_events(self.canvas)

    # ------------------------------------------------------------------ setup
    def _bind_canvas_events(self, canvas: tk.Canvas) -> None:
        canvas.bind("<ButtonPress-1>", self._on_press)
        canvas.bind("<B1-Motion>", self._on_drag)
        canvas.bind("<ButtonRelease-1>", self._on_release)
        canvas.bind("<ButtonPress-2>", self._on_press)
        canvas.bind("<B2-Motion>", self._on_drag)
        canvas.bind("<ButtonRelease-2>", self._on_release)
        canvas.bind("<ButtonPress-3>", self._on_press)
        canvas.bind("<B3-Motion>", self._on_drag)
        canvas.bind("<ButtonRelease-3>", self._on_release)
        canvas.bind("<MouseWheel>", self._on_wheel)
        canvas.bind("<Button-4>", lambda _e: self.zoom(0.88))
        canvas.bind("<Button-5>", lambda _e: self.zoom(1.14))
        canvas.bind("<Double-Button-1>", lambda _e: self.reset_view())
        canvas.bind("<Escape>", self._on_escape)

    def _on_escape(self, _event=None) -> None:
        if self.selection_mode:
            self.toggle_selection_mode(False)
        else:
            self._exit_fullscreen_if_any()

    def _create_renderer(self, width: int, height: int) -> None:
        w = max(160, int(width))
        h = max(120, int(height))
        self._render_w, self._render_h = w, h
        self._renderer = self.o3d.visualization.rendering.OffscreenRenderer(w, h)
        self._scene = self._renderer.scene
        self._scene.set_background([0.07, 0.08, 0.10, 1.0])

    def _on_canvas_configure(self, event) -> None:
        w, h = int(event.width), int(event.height)
        if w < 80 or h < 60:
            return
        self._display_w, self._display_h = w, h
        self.canvas.coords(self._img_item, w // 2, h // 2)
        if self._placeholder is not None:
            self.canvas.coords(self._placeholder, w // 2, h // 2)
        if self._has_cloud:
            if self._resize_after_id is not None:
                try:
                    self.canvas.after_cancel(self._resize_after_id)
                except Exception:
                    pass
            self._resize_after_id = self.canvas.after(60, self._rerender_after_resize)

    def _rerender_after_resize(self) -> None:
        self._resize_after_id = None
        if self._has_cloud:
            try:
                self.render()
            except Exception:
                pass

    # ------------------------------------------------------------------ cloud
    def set_cloud(self, points: np.ndarray, colors: np.ndarray, *,
                  reset_view: bool = False, info: str = "",
                  selection_points: Optional[np.ndarray] = None) -> None:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        cols = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            self.clear()
            return
        pcd = self.o3d.geometry.PointCloud()
        pcd.points = self.o3d.utility.Vector3dVector(pts)
        pcd.colors = self.o3d.utility.Vector3dVector(np.clip(cols / 255.0, 0.0, 1.0))
        self._pcd = pcd
        self._last_points = pts.copy()
        self._last_colors = cols.copy()
        self._has_cloud = True
        if selection_points is not None:
            self._selection_points = np.asarray(selection_points, dtype=np.float64).reshape(-1, 3)
        else:
            self._selection_points = self._last_points
        self._scene.clear_geometry()
        self._scene.add_geometry("monoscan_cloud", pcd, self._material)
        if self._placeholder is not None:
            self.canvas.delete(self._placeholder)
            self._placeholder = None
        bounds = pcd.get_axis_aligned_bounding_box()
        mn = np.asarray(bounds.min_bound, dtype=np.float64)
        mx = np.asarray(bounds.max_bound, dtype=np.float64)
        self._center = (mn + mx) / 2.0
        self._radius = max(float(np.linalg.norm(mx - mn)) / 2.0, 5.0)
        if reset_view or self._dist <= 0:
            self.reset_view(render=False)
        if info:
            self._cloud_info = info
        self._update_info_text()
        self.render()

    def clear(self) -> None:
        if self.selection_mode:
            self.toggle_selection_mode(False)
        self._has_cloud = False
        self._pcd = None
        self._last_points = None
        self._last_colors = None
        self._selection_points = None
        try:
            if self._scene is not None:
                self._scene.clear_geometry()
        except Exception:
            pass
        self._last_image = None
        self._photo = None
        self._fullscreen_photo = None
        self.canvas.itemconfigure(self._img_item, image="")
        if self._fullscreen_canvas is not None:
            try:
                self._fullscreen_canvas.itemconfigure(self._fullscreen_img_item, image="")
            except Exception:
                pass
        if self._placeholder is None:
            self._placeholder = self.canvas.create_text(
                self.width // 2, self.height // 2,
                text="Aún no hay nube reconstruida\n(Open3D se mostrará aquí)",
                fill="#c8cdd8", font=("Segoe UI", 12), justify="center",
            )

    # ----------------------------------------------------------------- camera
    def _fit_distance(self) -> float:
        half_fov = math.radians(self._fov / 2.0)
        return float(max(self._radius / max(math.sin(half_fov), 0.1) * 1.15, 20.0))

    def reset_view(self, render: bool = True) -> None:
        if self.selection_mode:
            return
        self._azim = 0.0
        self._elev = math.radians(14.0)
        self._dist = self._fit_distance()
        if render and self._has_cloud:
            self.render()

    def zoom(self, factor: float) -> None:
        if not self._has_cloud or self.selection_mode:
            return
        self._dist = float(np.clip(self._dist * factor, self._radius * 0.15, self._radius * 40.0))
        self.render()

    def _on_press(self, event) -> None:
        if self.selection_mode:
            self._drag = None
            self._sel_canvas = event.widget
            self._sel_start = (event.x, event.y)
            try:
                if self._sel_item is not None:
                    self._sel_canvas.delete(self._sel_item)
            except Exception:
                pass
            self._sel_item = self._sel_canvas.create_rectangle(
                event.x, event.y, event.x, event.y, outline="#ffd400", width=2, dash=(4, 2), tags="sel_rect"
            )
            return
        self._drag = (event.x, event.y, getattr(event, "num", 1))

    def _on_drag(self, event) -> None:
        if self.selection_mode and self._sel_start is not None and self._sel_canvas is not None:
            x0, y0 = self._sel_start
            try:
                self._sel_canvas.coords(self._sel_item, x0, y0, event.x, event.y)
            except Exception:
                pass
            return
        if not self._has_cloud or self._drag is None:
            return
        x0, y0, button = self._drag
        dx, dy = event.x - x0, event.y - y0
        self._drag = (event.x, event.y, button)
        if button in (2, 3):
            right = np.array([math.cos(self._azim), math.sin(self._azim), 0.0])
            up = np.array([
                -math.sin(self._elev) * math.sin(self._azim),
                math.sin(self._elev) * math.cos(self._azim),
                math.cos(self._elev),
            ])
            scale = self._dist * 0.0012
            self._center = self._center - right * dx * scale + up * dy * scale
        else:
            self._azim -= dx * 0.009
            self._elev = float(np.clip(self._elev + dy * 0.009, math.radians(-85), math.radians(85)))
        self.render()

    def _on_release(self, event) -> None:
        if self.selection_mode and self._sel_start is not None:
            x0, y0 = self._sel_start
            x1, y1 = event.x, event.y
            canvas = self._sel_canvas
            try:
                if canvas is not None and self._sel_item is not None:
                    canvas.delete(self._sel_item)
            except Exception:
                pass
            self._sel_item = None
            self._sel_start = None
            self._sel_canvas = None
            if abs(x1 - x0) >= 5 and abs(y1 - y0) >= 5:
                self._finish_selection(canvas, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            return
        self._drag = None

    def _on_wheel(self, event) -> None:
        if self.selection_mode or event.delta == 0:
            return
        self.zoom(0.88 if event.delta > 0 else 1.14)

    def _fit_photo(self, arr: np.ndarray, dw: int, dh: int):
        pil = Image.fromarray(arr)
        dw, dh = max(80, int(dw)), max(60, int(dh))
        scale = min(dw / pil.width, dh / pil.height)
        nw, nh = max(1, int(pil.width * scale)), max(1, int(pil.height * scale))
        if (nw, nh) != pil.size:
            pil = pil.resize((nw, nh), Image.Resampling.BILINEAR)
        return ImageTk.PhotoImage(pil)

    def _update_info_text(self) -> None:
        if self.selection_mode:
            self.info_var.set(
                "MODO SELECCIÓN: arrastra un rectángulo sobre la nube para CONSERVAR solo los puntos "
                "dentro del rectángulo (según la perspectiva actual). ESC o botón para cancelar."
            )
        elif self._cloud_info:
            self.info_var.set(self._cloud_info)
        else:
            self.info_var.set("Open3D embebido · arrastra para rotar · rueda para zoom · doble clic = vista inicial")

    def toggle_selection_mode(self, force: Optional[bool] = None) -> None:
        if self._last_points is None or not self._has_cloud:
            from tkinter import messagebox
            messagebox.showwarning("Recorte rectangular", "No hay nube para seleccionar.")
            return
        new_state = (not self.selection_mode) if force is None else bool(force)
        self.selection_mode = new_state
        self.sel_button_var.set("Cancelar selección" if new_state else "Rectángulo (caja 3D)")
        cursor = "crosshair" if new_state else ""
        try:
            self.canvas.config(cursor=cursor)
        except Exception:
            pass
        if self._fullscreen_canvas is not None:
            try:
                self._fullscreen_canvas.config(cursor=cursor)
            except Exception:
                pass
        self._update_info_text()

    def _project_selection_to_canvas(self, canvas) -> Optional[np.ndarray]:
        if self._selection_points is None or len(self._selection_points) == 0:
            return None
        try:
            cam = self._scene.camera
            V = np.asarray(cam.get_view_matrix(), dtype=np.float64)
            P = np.asarray(cam.get_projection_matrix(), dtype=np.float64)
        except Exception:
            return None
        pts = np.asarray(self._selection_points, dtype=np.float64)
        hom = np.column_stack((pts, np.ones((len(pts), 1))))
        clip = hom @ (P @ V).T
        w = clip[:, 3]
        valid = np.abs(w) > 1e-9
        ndc = np.zeros((len(pts), 3), dtype=np.float64)
        ndc[valid] = clip[valid, :3] / w[valid, None]
        # Coordenadas en la imagen renderizada (origen arriba-izquierda).
        rx = (ndc[:, 0] * 0.5 + 0.5) * self._render_w
        ry = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * self._render_h
        front = valid & (w > 1e-6) & (np.abs(ndc[:, 2]) <= 1.2)
        cw = max(80, int(canvas.winfo_width()))
        ch = max(60, int(canvas.winfo_height()))
        scale = min(cw / self._render_w, ch / self._render_h)
        nw, nh = self._render_w * scale, self._render_h * scale
        ox, oy = (cw - nw) / 2.0, (ch - nh) / 2.0
        return np.column_stack((ox + rx * scale, oy + ry * scale, front.astype(np.float64)))

    def _finish_selection(self, canvas, x0: float, y0: float, x1: float, y1: float) -> None:
        if canvas is None or self.on_rect_select is None:
            return
        proj = self._project_selection_to_canvas(canvas)
        if proj is None:
            return
        inside = (
            (proj[:, 2] > 0.5)
            & (proj[:, 0] >= x0) & (proj[:, 0] <= x1)
            & (proj[:, 1] >= y0) & (proj[:, 1] <= y1)
        )
        if not np.any(inside):
            self.info_var.set("Selección vacía: el rectángulo no contiene puntos visibles. Intenta de nuevo.")
            return
        self.toggle_selection_mode(False)
        self.on_rect_select(inside)

    def render(self) -> None:
        if not self._has_cloud or self._renderer is None:
            return
        ce = math.cos(self._elev)
        direction = np.array([
            math.sin(self._azim) * ce,
            -math.cos(self._azim) * ce,
            math.sin(self._elev),
        ], dtype=np.float64)
        eye = self._center + self._dist * direction
        self._renderer.setup_camera(
            float(self._fov),
            self._center.astype(np.float32),
            eye.astype(np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )
        img = self._renderer.render_to_image()
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        arr = np.ascontiguousarray(arr.astype(np.uint8))
        self._last_image = arr.copy()
        # Vista principal
        self._photo = self._fit_photo(arr, self._display_w, self._display_h)
        self.canvas.coords(self._img_item, self._display_w // 2, self._display_h // 2)
        self.canvas.itemconfigure(self._img_item, image=self._photo)
        # Vista pantalla completa (mismo renderer y misma imagen base)
        if self._fullscreen_canvas is not None:
            try:
                fw = int(self._fullscreen_canvas.winfo_width())
                fh = int(self._fullscreen_canvas.winfo_height())
                if fw < 80 or fh < 60:
                    fw, fh = self._fs_w, self._fs_h
                self._fullscreen_photo = self._fit_photo(arr, fw, fh)
                self._fullscreen_canvas.coords(self._fullscreen_img_item, fw // 2, fh // 2)
                self._fullscreen_canvas.itemconfigure(self._fullscreen_img_item, image=self._fullscreen_photo)
            except Exception:
                pass

    def export_image(self, path: str) -> bool:
        if self._last_image is None:
            return False
        Image.fromarray(self._last_image).save(path)
        return True

    def _ask_save_snapshot(self) -> None:
        from tkinter import filedialog, messagebox
        if self._last_image is None:
            messagebox.showwarning("Guardar vista", "No hay nube renderizada.")
            return
        path = filedialog.asksaveasfilename(
            title="Guardar vista Open3D", defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if path and self.export_image(path):
            messagebox.showinfo("Guardar vista", f"Vista guardada en:\n{path}")

    # ------------------------------------------------------------ fullscreen
    def _exit_fullscreen_if_any(self) -> None:
        win = self._fullscreen_win
        if win is None:
            return
        self._fullscreen_win = None
        self._fullscreen_canvas = None
        self._fullscreen_img_item = None
        self._fullscreen_photo = None
        if self._fullscreen_after_id is not None:
            try:
                win.after_cancel(self._fullscreen_after_id)
            except Exception:
                pass
            self._fullscreen_after_id = None
        try:
            win.destroy()
        except Exception:
            pass

    def _on_fs_configure(self, event) -> None:
        if event.width < 80 or event.height < 60:
            return
        self._fs_w, self._fs_h = int(event.width), int(event.height)
        if self._fullscreen_canvas is not None:
            self._fullscreen_canvas.coords(self._fullscreen_img_item, self._fs_w // 2, self._fs_h // 2)
        if self._has_cloud and self._fullscreen_win is not None:
            if self._fullscreen_after_id is not None:
                try:
                    self._fullscreen_win.after_cancel(self._fullscreen_after_id)
                except Exception:
                    pass
            self._fullscreen_after_id = self._fullscreen_win.after(60, self._rerender_fs)

    def _rerender_fs(self) -> None:
        self._fullscreen_after_id = None
        if self._has_cloud:
            try:
                self.render()
            except Exception:
                pass

    def open_fullscreen(self) -> None:
        from tkinter import messagebox
        if not self._has_cloud or self._last_points is None or len(self._last_points) == 0:
            messagebox.showwarning("Pantalla completa", "No hay nube para visualizar.")
            return
        if self._fullscreen_win is not None:
            try:
                self._fullscreen_win.lift()
                self._fullscreen_win.focus_force()
                return
            except Exception:
                self._fullscreen_win = None
        top = tk.Toplevel(self.frame)
        top.title("MonoScan 3D — Open3D pantalla completa (ESC para salir)")
        try:
            top.attributes("-fullscreen", True)
        except Exception:
            try:
                top.state("zoomed")
            except Exception:
                sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
                top.geometry(f"{sw}x{sh}+0+0")
        top.configure(bg="#07080c")
        bar = ttk.Frame(top)
        bar.pack(fill="x")
        ttk.Label(
            bar,
            text="Pantalla completa Open3D · arrastra para rotar · rueda para zoom · ESC para salir",
            style="Hint.TLabel",
        ).pack(side="left", padx=8, pady=4)
        ttk.Button(bar, text="Salir de pantalla completa", command=self._exit_fullscreen_if_any).pack(side="right", padx=6, pady=3)
        self._fs_w = max(640, top.winfo_screenwidth())
        self._fs_h = max(420, top.winfo_screenheight() - 60)
        fs_canvas = tk.Canvas(
            top, width=self._fs_w, height=self._fs_h,
            bg="#12141a", highlightthickness=0,
        )
        fs_canvas.pack(fill="both", expand=True)
        self._fullscreen_win = top
        self._fullscreen_canvas = fs_canvas
        self._fullscreen_photo = None
        self._fullscreen_img_item = fs_canvas.create_image(
            self._fs_w // 2, self._fs_h // 2, anchor="center"
        )
        self._bind_canvas_events(fs_canvas)
        fs_canvas.bind("<Configure>", self._on_fs_configure)
        if self.selection_mode:
            fs_canvas.config(cursor="crosshair")
        top.bind("<Escape>", lambda _e: self._exit_fullscreen_if_any())
        top.protocol("WM_DELETE_WINDOW", self._exit_fullscreen_if_any)
        self.render()
        try:
            top.lift()
            top.focus_force()
            fs_canvas.focus_set()
        except Exception:
            pass

    def close(self) -> None:
        self._exit_fullscreen_if_any()
        try:
            if self._resize_after_id is not None:
                self.canvas.after_cancel(self._resize_after_id)
                self._resize_after_id = None
        except Exception:
            pass
        try:
            if self._scene is not None:
                self._scene.clear_geometry()
        except Exception:
            pass
        try:
            if self._renderer is not None:
                self._renderer.release()
        except Exception:
            pass
        self._renderer = None
        self._scene = None
        self._pcd = None
        self._has_cloud = False
