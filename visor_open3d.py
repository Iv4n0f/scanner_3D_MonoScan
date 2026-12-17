"""Visor Open3D para MonoScan 3D.

Uso:
  python visor_open3d.py nube.ply

La app guarda las nubes en la vista por defecto (X derecha, Y profundidad,
Z arriba). Si se pasa un PLY antiguo en coordenadas del tablero, usar
--desde-tablero para aplicar la transformación (X, Z, -Y).
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("Uso: python visor_open3d.py nube.ply   (la app guarda la nube con Z arriba)")
        return 2
    path = args[0]
    try:
        import open3d as o3d
    except ImportError:
        print(
            "Falta open3d. Instálalo con:\n"
            "  .venv/bin/pip install open3d",
            file=sys.stderr,
        )
        return 1

    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        print(f"No se pudieron leer puntos de: {path}", file=sys.stderr)
        return 1
    if "--desde-tablero" in sys.argv[1:]:
        # Compatibilidad con un PLY antiguo en marco del tablero.
        pts = np.asarray(pcd.points)
        pts_disp = np.column_stack((pts[:, 0], pts[:, 2], -pts[:, 1]))
        pcd.points = o3d.utility.Vector3dVector(pts_disp)
    # Si se pasó un archivo temporal desde la app, ya lo cargamos en memoria.
    if os.environ.get("MONOSCAN_TEMP_PLY") == path:
        try:
            os.unlink(path)
        except OSError:
            pass

    width = int(os.environ.get("MONOSCAN_WIN_WIDTH", "1280"))
    height = int(os.environ.get("MONOSCAN_WIN_HEIGHT", "820"))
    left = int(os.environ.get("MONOSCAN_WIN_LEFT", "40"))
    top = int(os.environ.get("MONOSCAN_WIN_TOP", "40"))
    title = "MonoScan 3D — " + os.path.basename(path)
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=width, height=height, left=left, top=top)
    vis.add_geometry(pcd)
    opt = vis.get_render_option()
    opt.point_size = 2.0
    opt.background_color = np.array([0.08, 0.08, 0.10])
    opt.light_on = False
    try:
        bounds = pcd.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        vc = vis.get_view_control()
        # Archivo ya en vista por defecto: X derecha, Y profundidad, Z arriba.
        vc.set_front([0.0, 1.0, 0.0])
        vc.set_up([0.0, 0.0, 1.0])
        vc.set_lookat(center)
        vc.set_zoom(0.75)
    except Exception:
        pass
    vis.run()
    vis.destroy_window()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
