"""Descubrimiento de sesiones/calibraciones guardadas y diálogo restaurador.

Escanea las carpetas del repositorio:
  - sesiones/       : carpetas de intentos/capturas con par_XX_A/B y calibración
  - calibraciones/  : carpetas de evidencia de calibración con calibration.npz
Lista sesiones y calibraciones ordenadas por fecha y hora (más reciente primero).
"""
from __future__ import annotations

import re
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from typing import Callable, Optional

from calibration import calibration_summary, load_calibration

REPO_ROOT = Path(__file__).resolve().parent
# Los datos de prueba (sesiones/calibraciones) no se versionan en el repo;
# se guardan en la carpeta hermana ../datos_prueba. También se admite una
# carpeta local sesiones/ o calibraciones/ si el usuario decide crearla.
DATA_ROOT = REPO_ROOT.parent / "datos_prueba"
SESSIONS_DIRS = [REPO_ROOT / "sesiones", DATA_ROOT / "sesiones"]
CALIBRATIONS_DIRS = [REPO_ROOT / "calibraciones", DATA_ROOT / "calibraciones"]
SESSIONS_DIR = SESSIONS_DIRS[0]
CALIBRATIONS_DIR = CALIBRATIONS_DIRS[0]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def discover_pair_files(folder: Path) -> list[tuple[int, Path, Path]]:
    groups: dict[int, dict[str, Path]] = {}
    if not folder.exists() or not folder.is_dir():
        return []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        m = re.match(r"(?i)^(?:par[_-]?)?(\d+)[_-]([AB])$", p.stem)
        if m:
            groups.setdefault(int(m.group(1)), {})[m.group(2).upper()] = p
    if not groups:
        a = b = None
        for p in folder.iterdir():
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            s = p.stem.lower()
            if s in ("captura_a", "a"):
                a = p
            elif s in ("captura_b", "b"):
                b = p
        if a is not None and b is not None:
            groups[1] = {"A": a, "B": b}
    return [
        (idx, groups[idx]["A"], groups[idx]["B"])
        for idx in sorted(groups)
        if "A" in groups[idx] and "B" in groups[idx]
    ]


def _session_timestamp(folder: Path, files: list[Path]) -> float:
    candidates = []
    for p in files:
        try:
            candidates.append(p.stat().st_mtime)
        except OSError:
            pass
    for name in ("metricas.json", "calibracion.npz", "calibration.npz"):
        p = folder / name
        if p.exists():
            try:
                candidates.append(p.stat().st_mtime)
            except OSError:
                pass
    if not candidates:
        try:
            candidates.append(folder.stat().st_mtime)
        except OSError:
            candidates.append(0.0)
    return max(candidates)


def _fmt_ts(ts: float) -> str:
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return "?"


def discover_sessions(base_dirs=None) -> list[dict]:
    """Devuelve sesiones válidas ordenadas por fecha/hora descendente.

    Busca en las carpetas configuradas (repo/sesiones y ../datos_prueba/sesiones).
    """
    if base_dirs is None:
        base_dirs = SESSIONS_DIRS
    elif isinstance(base_dirs, (str, Path)):
        base_dirs = [Path(base_dirs)]
    else:
        base_dirs = [Path(b) for b in base_dirs]
    sessions = []
    seen = set()
    for base_dir in base_dirs:
        if not base_dir.exists() or not base_dir.is_dir():
            continue
        for folder in sorted(base_dir.iterdir()):
            if not folder.is_dir():
                continue
            try:
                key = folder.resolve()
            except OSError:
                key = folder
            if key in seen:
                continue
            pairs = discover_pair_files(folder)
            ply_board = folder / "nube_marco_tablero.ply"
            ply_view = folder / "nube.ply"
            has_ply = ply_board.exists() or ply_view.exists()
            if not pairs and not has_ply:
                continue
            seen.add(key)
            calib_local = None
            for name in ("calibracion.npz", "calibration.npz"):
                if (folder / name).exists():
                    calib_local = folder / name
                    break
            files = [p for _, a, b in pairs for p in (a, b)]
            if calib_local:
                files.append(calib_local)
            if ply_board.exists():
                files.append(ply_board)
            if ply_view.exists():
                files.append(ply_view)
            ts = _session_timestamp(folder, files)
            sessions.append({
                "name": folder.name,
                "path": folder,
                "pairs": len(pairs),
                "has_ply": has_ply,
                "calibration": calib_local,
                "timestamp": ts,
                "date": _fmt_ts(ts),
            })
    sessions.sort(key=lambda s: (s["timestamp"], s["name"]), reverse=True)
    return sessions


def discover_calibrations(
    base_dirs: Optional[list[Path]] = None,
) -> list[dict]:
    """Busca calibraciones guardadas (.npz) y las ordena por fecha/hora descendente."""
    if base_dirs is None:
        base_dirs = CALIBRATIONS_DIRS + SESSIONS_DIRS
    seen = set()
    items = []
    for base in base_dirs:
        if not base.exists():
            continue
        for npz in sorted(base.rglob("*.npz")):
            try:
                rp = npz.resolve()
            except OSError:
                rp = npz
            if rp in seen:
                continue
            seen.add(rp)
            try:
                calib = load_calibration(npz)
            except Exception:
                continue
            created = str(calib.get("created", "") or "")
            ts = None
            if created:
                try:
                    ts = datetime.fromisoformat(created).timestamp()
                except Exception:
                    ts = None
            if ts is None:
                try:
                    ts = npz.stat().st_mtime
                except OSError:
                    ts = 0.0
            pattern = calib.get("pattern", (0, 0))
            size = calib.get("size", (0, 0))
            items.append({
                "name": npz.parent.name if npz.name in ("calibration.npz", "calibracion.npz") else npz.name,
                "file": npz.name,
                "path": npz,
                "timestamp": ts,
                "date": _fmt_ts(ts),
                "modelo": calib.get("model", "?"),
                "rms": float(calib.get("rms", 0.0)),
                "pattern": f"{int(pattern[0])}×{int(pattern[1])}",
                "square_mm": float(calib.get("square_mm", 0.0)),
                "size": f"{int(size[0])}×{int(size[1])}",
                "calib": calib,
            })
    items.sort(key=lambda c: (c["timestamp"], str(c["path"])), reverse=True)
    return items


class SessionBrowserDialog(tk.Toplevel):
    def __init__(
        self,
        parent,
        *,
        on_open_session: Callable[[Path], None],
        on_load_calibration: Callable[[Path], None],
        on_browse_folder: Callable[[], None],
    ):
        super().__init__(parent)
        self.title("Restaurador de sesiones y calibraciones guardadas")
        self.geometry("1100x640")
        self.minsize(900, 560)
        self.transient(parent)
        self.on_open_session = on_open_session
        self.on_load_calibration = on_load_calibration
        self.on_browse_folder = on_browse_folder
        self.sessions: list[dict] = []
        self.calibrations: list[dict] = []

        ttk.Label(
            self,
            text="Sesiones guardadas (sesiones/ o ../datos_prueba/sesiones) ordenadas por fecha y hora (más reciente primero)",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=10, pady=(8, 2))
        sess_frame = ttk.Frame(self)
        sess_frame.pack(fill="both", expand=True, padx=10, pady=2)
        cols_s = ("name", "date", "pairs", "calib", "path")
        self.sess_tree = ttk.Treeview(sess_frame, columns=cols_s, show="headings", height=7, selectmode="browse")
        for c, title, width in (
            ("name", "Sesión", 260),
            ("date", "Fecha y hora", 155),
            ("pairs", "Pares", 60),
            ("calib", "Calibración en carpeta", 130),
            ("path", "Ruta", 420),
        ):
            self.sess_tree.heading(c, text=title)
            self.sess_tree.column(c, width=width, anchor="w" if c in ("name", "path") else "center")
        sb1 = ttk.Scrollbar(sess_frame, orient="vertical", command=self.sess_tree.yview)
        self.sess_tree.configure(yscrollcommand=sb1.set)
        self.sess_tree.pack(side="left", fill="both", expand=True)
        sb1.pack(side="right", fill="y")
        self.sess_tree.bind("<Double-1>", lambda _e: self._open_selected_session())

        ttk.Label(
            self,
            text="Calibraciones guardadas (calibraciones/, sesiones/ y ../datos_prueba/) ordenadas por fecha y hora",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=10, pady=(8, 2))
        cal_frame = ttk.Frame(self)
        cal_frame.pack(fill="both", expand=True, padx=10, pady=2)
        cols_c = ("name", "date", "modelo", "rms", "pattern", "square", "size")
        self.cal_tree = ttk.Treeview(cal_frame, columns=cols_c, show="headings", height=7, selectmode="browse")
        for c, title, width in (
            ("name", "Calibración", 240),
            ("date", "Fecha y hora", 155),
            ("modelo", "Modelo", 80),
            ("rms", "RMS px", 75),
            ("pattern", "Patrón", 75),
            ("square", "Cuadrado mm", 95),
            ("size", "Resolución", 100),
        ):
            self.cal_tree.heading(c, text=title)
            self.cal_tree.column(c, width=width, anchor="center" if c != "name" else "w")
        sb2 = ttk.Scrollbar(cal_frame, orient="vertical", command=self.cal_tree.yview)
        self.cal_tree.configure(yscrollcommand=sb2.set)
        self.cal_tree.pack(side="left", fill="both", expand=True)
        sb2.pack(side="right", fill="y")
        self.cal_tree.bind("<Double-1>", lambda _e: self._load_selected_calibration())

        self.detail_var = tk.StringVar(
            value="Selecciona una sesión para reconstruirla, o una calibración para cargarla. "
            "Si la sesión no trae calibración en su carpeta, la app busca la más reciente compatible."
        )
        ttk.Label(self, textvariable=self.detail_var, style="Hint.TLabel", wraplength=1050).pack(anchor="w", padx=10, pady=3)

        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=10, pady=8)
        ttk.Button(btns, text="Abrir sesión seleccionada", command=self._open_selected_session).pack(side="left", padx=3)
        ttk.Button(btns, text="Cargar calibración seleccionada", command=self._load_selected_calibration).pack(side="left", padx=3)
        ttk.Button(btns, text="Examinar otra carpeta…", command=self._browse).pack(side="left", padx=3)
        ttk.Button(btns, text="Actualizar", command=self.refresh).pack(side="left", padx=3)
        ttk.Button(btns, text="Cerrar", command=self.destroy).pack(side="right", padx=3)

        self.refresh()

    def refresh(self):
        self.sessions = discover_sessions()
        self.calibrations = discover_calibrations()
        self.sess_tree.delete(*self.sess_tree.get_children())
        for i, s in enumerate(self.sessions):
            self.sess_tree.insert(
                "", "end", iid=f"s{i}",
                values=(
                    s["name"], s["date"], s["pairs"] or ("PLY" if s["has_ply"] else 0),
                    s["calibration"].name if s["calibration"] else "buscar automática",
                    str(s["path"]),
                ),
            )
        self.cal_tree.delete(*self.cal_tree.get_children())
        for i, c in enumerate(self.calibrations):
            self.cal_tree.insert(
                "", "end", iid=f"c{i}",
                values=(
                    c["name"], c["date"], c["modelo"], f"{c['rms']:.3f}",
                    c["pattern"], f"{c['square_mm']:.2f}", c["size"],
                ),
            )
        if not self.sessions and not self.calibrations:
            self.detail_var.set(
                "No se encontraron sesiones en 'sesiones/' ni en '../datos_prueba/sesiones', "
                "ni calibraciones guardadas. Usa «Examinar otra carpeta…» para cargar una carpeta exportada."
            )

    def _selected_session(self) -> Optional[dict]:
        sel = self.sess_tree.selection()
        if not sel:
            return None
        try:
            return self.sessions[int(sel[0][1:])]
        except (ValueError, IndexError):
            return None

    def _selected_calibration(self) -> Optional[dict]:
        sel = self.cal_tree.selection()
        if not sel:
            return None
        try:
            return self.calibrations[int(sel[0][1:])]
        except (ValueError, IndexError):
            return None

    def _open_selected_session(self):
        s = self._selected_session()
        if s is None:
            messagebox.showinfo("Sesiones", "Selecciona primero una sesión de la lista.", parent=self)
            return
        path = s["path"]
        self.destroy()
        self.on_open_session(path)

    def _load_selected_calibration(self):
        c = self._selected_calibration()
        if c is None:
            messagebox.showinfo("Calibraciones", "Selecciona primero una calibración de la lista.", parent=self)
            return
        path = c["path"]
        self.destroy()
        self.on_load_calibration(path)

    def _browse(self):
        folder = filedialog.askdirectory(
            parent=self, title="Selecciona una carpeta de sesión exportada"
        )
        if not folder:
            return
        self.destroy()
        self.on_browse_folder(Path(folder))
