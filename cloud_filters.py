"""Filtros no destructivos para limpiar la nube de puntos.

Todos los filtros de planos trabajan en el marco del TABLERO:
  - plano del tablero: z = 0
  - normal del tablero: [0, 0, 1]
  - unidades: milímetros
Las funciones devuelven nuevas copias (points, colors, info) sin modificar la nube original.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _as_arrays(points, colors):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if len(pts) != len(cols):
        raise ValueError("points y colors deben tener la misma cantidad de elementos.")
    return pts, cols


def remove_board_plane(
    points: np.ndarray,
    colors: np.ndarray,
    tolerance_mm: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """F1: elimina pared/piso coplanar al tablero (banda |z_board| <= tol)."""
    pts, cols = _as_arrays(points, colors)
    tol = float(tolerance_mm)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("La tolerancia del plano del tablero debe ser positiva (mm).")
    mask_remove = np.abs(pts[:, 2]) <= tol
    keep = ~mask_remove
    info = {
        "filtro": "plano_tablero",
        "tolerancia_mm": tol,
        "puntos_antes": int(len(pts)),
        "puntos_eliminados": int(np.count_nonzero(mask_remove)),
        "puntos_despues": int(np.count_nonzero(keep)),
    }
    return (
        np.ascontiguousarray(pts[keep].astype(np.float32)),
        np.ascontiguousarray(cols[keep]),
        info,
    )


def remove_perpendicular_planes(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    tolerance_mm: float = 8.0,
    max_planes: int = 2,
    angle_tol_deg: float = 15.0,
    min_inlier_ratio: float = 0.025,
    iterations: int = 180,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """F2: elimina mesas/paredes con normal perpendicular al plano del tablero.

    Un plano perpendicular al tablero tiene normal n con n_z ≈ 0. Se buscan hasta
    ``max_planes`` planos dominantes con RANSAC restringido por esa orientación.
    """
    pts, cols = _as_arrays(points, colors)
    tol = float(tolerance_mm)
    max_pl = int(max_planes)
    if tol <= 0 or max_pl <= 0:
        raise ValueError("Tolerancia y máximo de planos deben ser positivos.")
    max_nz = float(np.sin(np.deg2rad(float(angle_tol_deg))))
    if not (0.0 < max_nz <= 1.0):
        raise ValueError("El ángulo debe estar entre 0 y 90 grados.")

    rng = np.random.default_rng(seed)
    keep = np.ones(len(pts), dtype=bool)
    planes: list[dict[str, Any]] = []
    removed_total = 0
    min_inliers = max(180, int(float(min_inlier_ratio) * len(pts)))

    for _ in range(max_pl):
        idx_keep = np.flatnonzero(keep)
        if len(idx_keep) < min_inliers:
            break
        cur = pts[idx_keep]
        # Buscar candidato en una submuestra para acelerar nubes grandes.
        if len(cur) > 90000:
            pool_idx = rng.choice(len(cur), size=90000, replace=False)
            pool = cur[pool_idx]
        else:
            pool = cur
        best_n = None
        best_d = 0.0
        best_count = 0
        n_pool = len(pool)
        for _it in range(int(iterations)):
            sample = pool[rng.choice(n_pool, 3, replace=False)]
            p0, p1, p2 = sample
            n = np.cross(p1 - p0, p2 - p0)
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n = n / ln
            if abs(n[2]) > max_nz:
                continue
            d = -float(n @ p0)
            count = int(np.count_nonzero(np.abs(pool @ n + d) < tol))
            if count > best_count:
                best_count = count
                best_n = n
                best_d = d
        if best_n is None or best_count < max(100, int(min_inliers * len(pool) / max(len(cur), 1))):
            break
        # Evaluar y refinar con todos los puntos actuales.
        inl_mask = np.abs(cur @ best_n + best_d) < tol
        if int(np.count_nonzero(inl_mask)) < min_inliers:
            break
        inl = cur[inl_mask]
        if len(inl) >= 3:
            centroid = inl.mean(axis=0)
            _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
            n_ref = vt[-1]
            ln = np.linalg.norm(n_ref)
            if ln > 1e-9:
                n_ref = n_ref / ln
                if abs(n_ref[2]) <= max_nz * 1.15:
                    d_ref = -float(n_ref @ centroid)
                    count_ref = int(np.count_nonzero(np.abs(cur @ n_ref + d_ref) < tol))
                    if count_ref >= max(best_count, min_inliers):
                        best_n, best_d = n_ref, d_ref
        mask_full = np.abs(pts @ best_n + best_d) < tol
        mask_remove = mask_full & keep
        removed = int(np.count_nonzero(mask_remove))
        if removed < min_inliers:
            break
        keep &= ~mask_remove
        removed_total += removed
        planes.append({
            "normal": [float(v) for v in best_n],
            "d": float(best_d),
            "puntos_eliminados": removed,
        })

    info = {
        "filtro": "planos_perpendiculares",
        "tolerancia_mm": tol,
        "max_planos": max_pl,
        "angulo_grados": float(angle_tol_deg),
        "planos_eliminados": len(planes),
        "puntos_antes": int(len(pts)),
        "puntos_eliminados": int(removed_total),
        "puntos_despues": int(np.count_nonzero(keep)),
        "detalle": planes,
    }
    return (
        np.ascontiguousarray(pts[keep].astype(np.float32)),
        np.ascontiguousarray(cols[keep]),
        info,
    )


def remove_outliers(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    radius_mm: float = 0.0,
    min_neighbors: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """F4: Statistical Outlier Removal (y Radius Outlier opcional) con Open3D."""
    pts, cols = _as_arrays(points, colors)
    if len(pts) == 0:
        return points, colors, {
            "filtro": "outliers", "puntos_antes": 0, "puntos_eliminados": 0, "puntos_despues": 0,
        }
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Se necesita open3d para quitar puntos dispersos (.venv/bin/pip install open3d).") from exc
    if int(nb_neighbors) < 2:
        raise ValueError("Vecinos debe ser >= 2.")
    if float(std_ratio) <= 0:
        raise ValueError("La desviación estándar debe ser positiva.")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    try:
        _, ind = pcd.remove_statistical_outlier(
            nb_neighbors=int(nb_neighbors), std_ratio=float(std_ratio)
        )
    except RuntimeError as exc:
        raise ValueError(f"No se pudo aplicar el filtro de outliers: {exc}") from exc
    inliers = np.zeros(len(pts), dtype=bool)
    ind_arr = np.asarray(ind, dtype=np.int64).ravel()
    if ind_arr.size:
        inliers[ind_arr] = True
    if float(radius_mm) > 0:
        idx_keep = np.flatnonzero(inliers)
        if len(idx_keep):
            sub = pcd.select_by_index(idx_keep)
            _, ind2 = sub.remove_radius_outlier(
                nb_points=max(1, int(min_neighbors)), radius=float(radius_mm)
            )
            inliers2 = np.zeros(len(idx_keep), dtype=bool)
            ind2_arr = np.asarray(ind2, dtype=np.int64).ravel()
            if ind2_arr.size:
                inliers2[ind2_arr] = True
            inliers[idx_keep[~inliers2]] = False
    removed = int(len(pts) - np.count_nonzero(inliers))
    info = {
        "filtro": "outliers",
        "vecinos": int(nb_neighbors),
        "std_ratio": float(std_ratio),
        "radio_mm": float(radius_mm),
        "min_vecinos": int(min_neighbors),
        "puntos_antes": int(len(pts)),
        "puntos_eliminados": int(removed),
        "puntos_despues": int(np.count_nonzero(inliers)),
    }
    return (
        np.ascontiguousarray(pts[inliers].astype(np.float32)),
        np.ascontiguousarray(cols[inliers]),
        info,
    )


def voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_mm: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """F5: reducción por voxel (media de puntos y colores por celda)."""
    pts, cols = _as_arrays(points, colors)
    v = float(voxel_mm)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("El tamaño de voxel debe ser positivo (mm).")
    if len(pts) == 0:
        return points, colors, {
            "filtro": "voxel", "voxel_mm": v, "puntos_antes": 0, "puntos_eliminados": 0, "puntos_despues": 0,
        }
    keys = np.floor(pts / v).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    n = int(inv.max()) + 1
    sums = np.zeros((n, 3), dtype=np.float64)
    csums = np.zeros((n, 3), dtype=np.float64)
    counts = np.bincount(inv, minlength=n).astype(np.float64)
    np.add.at(sums, inv, pts)
    np.add.at(csums, inv, cols.astype(np.float64))
    counts_safe = np.maximum(counts, 1.0)[:, None]
    out_pts = (sums / counts_safe).astype(np.float32)
    out_cols = (csums / counts_safe).clip(0, 255).astype(np.uint8)
    info = {
        "filtro": "voxel",
        "voxel_mm": v,
        "puntos_antes": int(len(pts)),
        "puntos_eliminados": int(len(pts) - len(out_pts)),
        "puntos_despues": int(len(out_pts)),
    }
    return np.ascontiguousarray(out_pts), np.ascontiguousarray(out_cols), info


def remove_color_similar(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    target_rgb: tuple[int, int, int] = (150, 110, 80),
    tolerance: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """F7: elimina puntos cuyo color RGB esté a distancia euclidiana <= tolerancia
    del color objetivo (0–255). Útil para quitar superficies de un color dominante
    (p. ej. una mesa color café) o zonas similares; reversible desde la UI."""
    pts, cols = _as_arrays(points, colors)
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("La tolerancia de color debe ser >= 0.")
    target = np.asarray(target_rgb, dtype=np.float64).reshape(3)
    if np.any(target < 0) or np.any(target > 255):
        raise ValueError("El color objetivo RGB debe estar entre 0 y 255.")
    if len(pts) == 0:
        return points, colors, {
            "filtro": "color_similar", "color_objetivo": [int(v) for v in target],
            "tolerancia": tol, "puntos_antes": 0, "puntos_eliminados": 0, "puntos_despues": 0,
        }
    diff = cols.astype(np.float64) - target.reshape(1, 3)
    dist = np.linalg.norm(diff, axis=1)
    mask_remove = dist <= tol
    keep = ~mask_remove
    info = {
        "filtro": "color_similar",
        "color_objetivo": [int(v) for v in target],
        "tolerancia": tol,
        "puntos_antes": int(len(pts)),
        "puntos_eliminados": int(np.count_nonzero(mask_remove)),
        "puntos_despues": int(np.count_nonzero(keep)),
    }
    return (
        np.ascontiguousarray(pts[keep].astype(np.float32)),
        np.ascontiguousarray(cols[keep]),
        info,
    )


def crop_box(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """F6: conserva puntos dentro de una caja 3D en las coordenadas dadas."""
    pts, cols = _as_arrays(points, colors)
    if xmin >= xmax or ymin >= ymax or zmin >= zmax:
        raise ValueError("Los límites de la caja deben cumplir min < max.")
    keep = (
        (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax)
        & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        & (pts[:, 2] >= zmin) & (pts[:, 2] <= zmax)
    )
    info = {
        "filtro": "caja_3d",
        "limites": {"x": [xmin, xmax], "y": [ymin, ymax], "z": [zmin, zmax]},
        "puntos_antes": int(len(pts)),
        "puntos_eliminados": int(len(pts) - np.count_nonzero(keep)),
        "puntos_despues": int(np.count_nonzero(keep)),
    }
    return (
        np.ascontiguousarray(pts[keep].astype(np.float32)),
        np.ascontiguousarray(cols[keep]),
        info,
    )
