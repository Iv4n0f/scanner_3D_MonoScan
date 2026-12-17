"""Reconstrucción estéreo monocular con tablero como referencia geométrica.

Flujo por par A/B:
  1. Corregir distorsión fisheye/pinhole con la calibración guardada.
  2. Detectar el tablero en A y B (imágenes pinhole corregidas).
  3. solvePnP -> pose de cada cámara respecto al tablero.
  4. Pose relativa A->B y baseline métrica (mm) desde solvePnP.
  5. Rectificar, SGBM, consistencia izquierda-derecha y reproyección 3D.
  6. Transformar la nube al sistema del tablero y excluir el tablero.
  7. Fusionar varios pares en el mismo sistema del tablero.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Optional, Sequence

import cv2 as cv
import numpy as np

from board import (
    board_object_points,
    detect_board,
    draw_board_overlay,
    make_board_mask,
    points_to_board_frame,
    rectify_corners,
    relative_pose,
    solve_board_pose,
)
from calibration import get_undistort_maps, undistort_image, validate_calibration


@dataclass
class Result:
    points: np.ndarray
    colors: np.ndarray
    depth: Optional[np.ndarray]
    board_overlay: Optional[np.ndarray]
    stats: dict
    pair_stats: list[dict] = field(default_factory=list)


def _gray(image: np.ndarray) -> np.ndarray:
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image


def _project_board_rectified(
    pose: dict,
    obj_board: np.ndarray,
    R_rect: np.ndarray,
    P_rect: np.ndarray,
) -> np.ndarray:
    """Proyecta los puntos 3D del tablero a la imagen rectificada indicada."""
    Xc = (pose["R"] @ obj_board.T) + pose["t"].reshape(3, 1)
    Xr = R_rect @ Xc
    Xh = np.vstack([Xr, np.ones((1, Xr.shape[1]))])
    uv = P_rect @ Xh
    z = np.where(np.abs(uv[2:3]) < 1e-9, 1e-9, uv[2:3])
    return (uv[:2] / z).T


def _estimate_disparity_range(
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    pose_a: dict,
    pose_b: dict,
    R1: np.ndarray,
    P1: np.ndarray,
    R2: np.ndarray,
    P2: np.ndarray,
    pattern: Sequence[int],
    square_mm: float,
) -> tuple[int, int]:
    """Rango [lo, lo+nd) de disparidad para SGBM.

    Usa coincidencias SIFT solo para acotar el rango de búsqueda; la geometría
    y la escala NO se estiman con SIFT (vienen del tablero). Si SIFT falla,
    usa la disparidad proyectada de las esquinas del tablero con un margen.
    """
    w = rect_left.shape[1]
    max_disp = max(16, int(w * 0.75))
    disparities = None
    try:
        g1, g2 = _gray(rect_left), _gray(rect_right)
        sift = cv.SIFT_create(nfeatures=1800)
        k1, d1 = sift.detectAndCompute(g1, None)
        k2, d2 = sift.detectAndCompute(g2, None)
        if d1 is not None and d2 is not None and len(k1) >= 20 and len(k2) >= 20:
            bf = cv.BFMatcher(cv.NORM_L2)
            pairs = bf.knnMatch(d1, d2, k=2)
            ms = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
            if len(ms) >= 20:
                p1 = np.float64([k1[m.queryIdx].pt for m in ms])
                p2 = np.float64([k2[m.trainIdx].pt for m in ms])
                good = np.abs(p1[:, 1] - p2[:, 1]) < 2.0
                ds = p1[good, 0] - p2[good, 0]
                ds = ds[np.isfinite(ds)]
                if len(ds) >= 15:
                    disparities = ds
    except cv.error:
        disparities = None

    if disparities is not None and len(disparities) >= 15:
        lo = int(np.floor(np.percentile(disparities, 2) - 25))
        hi = int(np.ceil(np.percentile(disparities, 98) + 25))
    else:
        obj = board_object_points(pattern, square_mm)
        uv_l = _project_board_rectified(pose_a, obj, R1, P1)
        uv_r = _project_board_rectified(pose_b, obj, R2, P2)
        d = uv_l[:, 0] - uv_r[:, 0]
        med = float(np.median(d))
        margin = max(55.0, 0.6 * abs(med))
        lo = int(np.floor(np.min(d) - margin))
        hi = int(np.ceil(np.max(d) + margin))

    lo = max(lo, -max_disp)
    hi = min(hi, max_disp)
    if hi <= lo:
        hi = lo + 32
    nd = max(16, int(np.ceil((hi - lo + 1) / 16.0)) * 16)
    if nd > max_disp:
        nd = max(16, (max_disp // 16) * 16)
        if lo + nd > max_disp:
            lo = max(-max_disp, max_disp - nd)
    return int(lo), int(nd)


def reconstruct_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    calib: dict[str, Any],
    *,
    dense: bool = True,
    stride: int = 2,
    pose_error_limit_px: float = 4.0,
    maps: Optional[tuple[np.ndarray, np.ndarray]] = None,
    pair_label: str = "",
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], dict]:
    """Reconstruye un par A/B y devuelve nube en sistema del tablero (mm)."""
    start = perf_counter()
    validate_calibration(calib)
    if image_a is None or image_b is None or image_a.shape != image_b.shape:
        raise ValueError("Las dos imágenes deben existir y tener la misma resolución.")
    h, w = image_a.shape[:2]
    if tuple(calib["size"]) != (w, h):
        raise ValueError(
            "La resolución de las imágenes no coincide con la calibración. "
            f"Calibración: {calib['size'][0]}×{calib['size'][1]}; imágenes: {w}×{h}."
        )
    pattern = tuple(int(v) for v in calib["pattern"])
    square_mm = float(calib["square_mm"])
    model = str(calib["model"])
    K_new = np.asarray(calib["new_K"], dtype=np.float64)
    zero = np.zeros(5, dtype=np.float64)

    # 1) Corregir distorsión (fisheye o pinhole) a modelo pinhole new_K.
    if maps is None:
        maps = get_undistort_maps(calib)
    a_u = undistort_image(image_a, maps)
    b_u = undistort_image(image_b, maps)
    # Máscara de píxeles válidos tras la corrección de distorsión (evita que
    # zonas negras de relleno se traten como imagen real en SGBM).
    ones = np.full((h, w), 255, dtype=np.uint8)
    u_valid_a = cv.remap(ones, maps[0], maps[1], cv.INTER_NEAREST) > 0
    u_valid_b = cv.remap(ones, maps[0], maps[1], cv.INTER_NEAREST) > 0

    # 2) Tablero visible en AMBAS imágenes corregidas.
    corners_a = detect_board(_gray(a_u), pattern, thorough=False)
    if corners_a is None:
        corners_a = detect_board(_gray(a_u), pattern, thorough=True)
    if corners_a is None:
        raise ValueError(
            "Tablero no detectado en la imagen A. Debe verse completo, plano, nítido y sin oclusión."
        )
    corners_b = detect_board(_gray(b_u), pattern, thorough=False)
    if corners_b is None:
        corners_b = detect_board(_gray(b_u), pattern, thorough=True)
    if corners_b is None:
        raise ValueError(
            "Tablero no detectado en la imagen B. Debe verse completo, plano, nítido y sin oclusión."
        )

    # 3) Pose de cada cámara respecto al tablero.
    pose_a = solve_board_pose(corners_a, K_new, zero, pattern, square_mm)
    pose_b = solve_board_pose(corners_b, K_new, zero, pattern, square_mm)
    if pose_a["error_px"] > pose_error_limit_px or pose_b["error_px"] > pose_error_limit_px:
        raise ValueError(
            "Pose del tablero imprecisa: "
            f"A={pose_a['error_px']:.2f} px, B={pose_b['error_px']:.2f} px "
            f"(límite {pose_error_limit_px:.1f} px). Repite las fotos con más nitidez/estabilidad."
        )

    # 4) Geometría del par y escala métrica desde el tablero.
    R_rel, t_rel, baseline_mm = relative_pose(pose_a, pose_b)
    board_distance_mm = float(np.linalg.norm(pose_a["t"]))
    if not np.isfinite(baseline_mm) or baseline_mm <= 0.1:
        raise ValueError("La pose relativa entre A y B es inválida (baseline nula).")
    ratio = baseline_mm / max(board_distance_mm, 1e-6)
    if ratio < 0.004:
        raise ValueError(
            "Movimiento lateral insuficiente entre A y B: desplaza más la cámara "
            "(orientación: 5–10 % de la distancia al objeto)."
        )
    if ratio > 0.9:
        raise ValueError(
            "Movimiento entre A y B demasiado grande: acerca las dos posiciones "
            "para mantener solapamiento."
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        R1, R2, P1, P2, Q, _, _ = cv.stereoRectify(
            K_new, zero, K_new, zero, (w, h), R_rel, t_rel,
            flags=cv.CALIB_ZERO_DISPARITY, alpha=1.0,
        )
    if abs(P2[0, 3]) < abs(P2[1, 3]) * 2:
        raise ValueError("El desplazamiento debe ser principalmente lateral, no vertical.")

    rect_a = cv.initUndistortRectifyMap(K_new, zero, R1, P1, (w, h), cv.CV_32FC1)
    rect_b = cv.initUndistortRectifyMap(K_new, zero, R2, P2, (w, h), cv.CV_32FC1)
    mx1, my1 = rect_a
    mx2, my2 = rect_b
    ar = cv.remap(a_u, mx1, my1, cv.INTER_LINEAR)
    br = cv.remap(b_u, mx2, my2, cv.INTER_LINEAR)
    va = (mx1 >= 1) & (mx1 < w - 2) & (my1 >= 1) & (my1 < h - 2)
    vb = (mx2 >= 1) & (mx2 < w - 2) & (my2 >= 1) & (my2 < h - 2)
    # Evitar que los bordes negros de la rectificación generen falsas coincidencias.
    ar_valid = cv.remap(np.full((h, w), 255, np.uint8), mx1, my1, cv.INTER_NEAREST) > 0
    br_valid = cv.remap(np.full((h, w), 255, np.uint8), mx2, my2, cv.INTER_NEAREST) > 0
    ua_valid_rect = cv.remap(u_valid_a.astype(np.uint8) * 255, mx1, my1, cv.INTER_NEAREST) > 0
    ub_valid_rect = cv.remap(u_valid_b.astype(np.uint8) * 255, mx2, my2, cv.INTER_NEAREST) > 0
    va &= ar_valid & ua_valid_rect
    vb &= br_valid & ub_valid_rect

    # 5) Densificación SGBM + consistencia izquierda-derecha.
    depth_map = None
    removed_by_board = 0
    if dense:
        lo, nd = _estimate_disparity_range(
            ar, br, pose_a, pose_b, R1, P1, R2, P2, pattern, square_mm
        )
        g1, g2 = _gray(ar), _gray(br)

        def sgbm(min_disp: int):
            block = 5
            P1s = 8 * 1 * block * block
            P2s = 32 * 1 * block * block
            return cv.StereoSGBM_create(
                minDisparity=int(min_disp),
                numDisparities=int(nd),
                blockSize=block,
                P1=P1s,
                P2=P2s,
                disp12MaxDiff=1,
                uniquenessRatio=12,
                speckleWindowSize=80,
                speckleRange=2,
                mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
            )

        d1 = sgbm(lo).compute(g1, g2).astype(np.float32) / 16.0
        rlo = -(lo + nd - 1)
        d2 = sgbm(rlo).compute(g2, g1).astype(np.float32) / 16.0
        yy, xx = np.indices((h, w))
        xr = np.rint(xx - d1).astype(np.int32)
        inside = (xr >= 0) & (xr < w)
        xr_clip = np.clip(xr, 0, w - 1)
        valid = (
            va & inside & vb[yy, xr_clip]
            & (d1 > lo - 1) & (d2[yy, xr_clip] > rlo - 1)
            & (np.abs(d1 + d2[yy, xr_clip]) < 1.5)
            & (d1 < lo + nd)
        )
        xyz_rect = cv.reprojectImageTo3D(d1, Q)
        z = xyz_rect[:, :, 2]
        valid &= np.isfinite(xyz_rect).all(axis=2)
        # El objeto debe estar a una profundidad comparable a la del tablero
        # (se recomienda misma mesa/distancia). Esto elimina fondo lejano,
        # paredes y falsas coincidencias de baja disparidad que expandían la nube.
        d_ref = max(board_distance_mm, 1.0)
        valid &= (z > 0.30 * d_ref) & (z < 1.45 * d_ref)

        # Excluir la zona del tablero de la nube (máscara en imagen rectificada izquierda).
        # Se proyecta el rectángulo físico exterior del tablero (una fila/columna de
        # cuadrados alrededor de las esquinas internas) y se dilata un margen para
        # cubrir el borde de papel impreso.
        cols_b, rows_b = int(pattern[0]), int(pattern[1])
        sq = float(square_mm)
        outer_board = np.array(
            [[-sq, -sq, 0.0], [cols_b * sq, -sq, 0.0],
             [cols_b * sq, rows_b * sq, 0.0], [-sq, rows_b * sq, 0.0]],
            dtype=np.float64,
        )
        uv_outer = _project_board_rectified(pose_a, outer_board, R1, P1)
        # Tamaño aproximado de un cuadrado en píxeles rectificados izquierdos.
        probe = np.array([[0.0, 0.0, 0.0], [sq, 0.0, 0.0]], dtype=np.float64)
        uv_probe = _project_board_rectified(pose_a, probe, R1, P1)
        sq_px = float(np.linalg.norm(uv_probe[1] - uv_probe[0]))
        margin_px = max(8, int(round(1.15 * max(sq_px, 8.0))))
        board_mask = make_board_mask(uv_outer, (w, h), margin_px=margin_px)
        removed_by_board = int(np.count_nonzero(valid & (board_mask > 0)))
        valid &= board_mask == 0

        if stride and int(stride) > 1:
            s = int(stride)
            valid &= (xx % s == 0) & (yy % s == 0)

        if int(np.count_nonzero(valid)) < 100:
            raise ValueError(
                "Muy pocos píxeles consistentes tras el filtrado. "
                "Revisa textura, iluminación, enfoque y que el tablero no tape al objeto."
            )

        pts_rect = xyz_rect[valid].astype(np.float64)
        # xyz_rect está en cámara izquierda rectificada -> cámara izquierda corregida.
        pts_undist = pts_rect @ R1
        p_board = points_to_board_frame(pts_undist, pose_a)
        colors = ar[valid][:, ::-1].copy()
        depth_map = np.full((h, w), np.nan, dtype=np.float32)
        depth_map[valid] = z[valid]
        method = (
            "Estéreo con tablero: pose por solvePnP, rectificación, SGBM, "
            "consistencia L-R, máscara de tablero y transformación al marco del tablero."
        )
    else:
        raise ValueError("Esta versión requiere activar la nube densa (SGBM) para reconstruir.")

    overlay = draw_board_overlay(
        a_u,
        corners_a,
        pattern,
        label=f"{pair_label + ': ' if pair_label else ''}Tablero OK (A={pose_a['error_px']:.2f}px, B={pose_b['error_px']:.2f}px)",
    )
    stats = {
        "modelo_calibracion": model,
        "patron_tablero": list(pattern),
        "lado_cuadrado_mm": square_mm,
        "pose_error_a_px": float(pose_a["error_px"]),
        "pose_error_b_px": float(pose_b["error_px"]),
        "baseline_mm": float(baseline_mm),
        "distancia_tablero_mm": board_distance_mm,
        "R_tablero_a_camara": np.asarray(pose_a["R"], dtype=float).tolist(),
        "puntos_resultado": int(len(p_board)),
        "pixeles_tablero_excluidos": int(removed_by_board),
        "rango_disparidad": [int(lo), int(lo + nd)] if dense else None,
        "segundos": round(perf_counter() - start, 3),
        "metodo": method,
        "unidades": "milímetros (sistema de coordenadas del tablero)",
    }
    return p_board.astype(np.float32), colors, depth_map, overlay, stats


def voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsampling por voxel (media de puntos/colores dentro de cada voxel)."""
    if voxel_mm is None or voxel_mm <= 0 or len(points) == 0:
        return points, colors
    keys = np.floor(points.astype(np.float64) / float(voxel_mm)).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    n = int(inv.max()) + 1
    sums = np.zeros((n, 3), dtype=np.float64)
    csums = np.zeros((n, 3), dtype=np.float64)
    counts = np.bincount(inv, minlength=n).astype(np.float64)
    np.add.at(sums, inv, points.astype(np.float64))
    np.add.at(csums, inv, colors.astype(np.float64))
    counts_safe = np.maximum(counts, 1.0)[:, None]
    return (sums / counts_safe).astype(np.float32), (csums / counts_safe).clip(0, 255).astype(np.uint8)


def remove_dominant_planes(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    max_planes: int = 2,
    distance_mm: float = 5.0,
    min_inlier_ratio: float = 0.025,
    iterations: int = 180,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Elimina planos dominantes de fondo (pared, mesa) con RANSAC.

    Se usa como acción opcional del usuario desde Resultados. No modifica la
    nube original; devuelve una copia filtrada. Puede quitar superficies planas
    del objeto si el usuario lo solicita expresamente.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if len(pts) < 100:
        return points, colors, {"planos_eliminados": 0, "puntos_eliminados": 0, "detalle": []}
    rng = np.random.default_rng(seed)
    keep = np.ones(len(pts), dtype=bool)
    planes = []
    removed_total = 0
    min_inliers = max(250, int(min_inlier_ratio * len(pts)))
    for plane_idx in range(int(max_planes)):
        cur_idx = np.flatnonzero(keep)
        if len(cur_idx) < min_inliers:
            break
        cur = pts[cur_idx]
        best_n = None
        best_d = 0.0
        best_count = 0
        n_cur = len(cur)
        for _ in range(int(iterations)):
            sample = cur[rng.choice(n_cur, 3, replace=False)]
            p0, p1, p2 = sample
            n = np.cross(p1 - p0, p2 - p0)
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n = n / ln
            d = -float(n @ p0)
            count = int(np.count_nonzero(np.abs(cur @ n + d) < distance_mm))
            if count > best_count:
                best_count = count
                best_n = n
                best_d = d
        if best_n is None or best_count < min_inliers:
            break
        # Refinar plano con los inliers usando SVD.
        inliers = cur[np.abs(cur @ best_n + best_d) < distance_mm]
        if len(inliers) >= 3:
            centroid = inliers.mean(axis=0)
            _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
            n = vt[-1]
            ln = np.linalg.norm(n)
            if ln > 1e-9:
                n = n / ln
                d = -float(n @ centroid)
                count = int(np.count_nonzero(np.abs(cur @ n + d) < distance_mm))
                if count >= min_inliers:
                    best_n, best_d = n, d
        mask = np.abs(pts @ best_n + best_d) < distance_mm
        mask &= keep
        removed = int(np.count_nonzero(mask))
        if removed < min_inliers:
            break
        keep &= ~mask
        planes.append({
            "normal": [float(v) for v in best_n],
            "d": float(best_d),
            "puntos_eliminados": removed,
        })
        removed_total += removed
    out_stats = {
        "planos_eliminados": len(planes),
        "puntos_eliminados": int(removed_total),
        "puntos_restantes": int(np.count_nonzero(keep)),
        "detalle": planes,
    }
    return (
        np.ascontiguousarray(points[keep]),
        np.ascontiguousarray(colors[keep]),
        out_stats,
    )


def reconstruct_pairs(
    pairs: Sequence[Any],
    calib: dict[str, Any],
    *,
    dense: bool = True,
    stride: int = 2,
    voxel_mm: float = 0.0,
    pose_error_limit_px: float = 4.0,
) -> Result:
    """Reconstruye y fusiona uno o varios pares A/B en el marco del tablero."""
    total_start = perf_counter()
    if not pairs:
        raise ValueError("No hay pares A/B para reconstruir.")
    validate_calibration(calib)
    maps = get_undistort_maps(calib)
    all_points: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    pair_stats: list[dict] = []
    last_depth = None
    last_overlay = None
    for i, pair in enumerate(pairs, start=1):
        if isinstance(pair, dict):
            a, b = pair["a"], pair["b"]
        else:
            a, b = pair
        pts, colors, depth, overlay, st = reconstruct_pair(
            a, b, calib,
            dense=dense, stride=stride,
            pose_error_limit_px=pose_error_limit_px,
            maps=maps, pair_label=f"Par {i}",
        )
        st["par"] = i
        pair_stats.append(st)
        all_points.append(pts)
        all_colors.append(colors)
        last_depth = depth
        last_overlay = overlay

    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)
    if voxel_mm and voxel_mm > 0:
        points, colors = voxel_downsample(points, colors, voxel_mm)

    errors = [max(s["pose_error_a_px"], s["pose_error_b_px"]) for s in pair_stats]
    baselines = [s["baseline_mm"] for s in pair_stats]
    # Matriz de vista por defecto (tablero -> vista tipo imagen):
    #   x = derecha de la cámara A, y = profundidad (forward), z = altura (-y imagen).
    # Se usa la orientación de la primera captura A para que el objeto aparezca
    # de pie tal como se veía en la escena, sin depender de cómo se ordenó el tablero.
    R_ref = pair_stats[0].get("R_tablero_a_camara") if pair_stats else None
    if R_ref is not None:
        R_ref = np.asarray(R_ref, dtype=float)
        P_view = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        R_vista = P_view @ R_ref
    else:
        R_vista = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    stats = {
        "R_vista": np.asarray(R_vista, dtype=float).tolist(),
        "vista_por_defecto": "X derecha, Y profundidad, Z arriba (orientación de la imagen A del primer par)",
        "pares": len(pair_stats),
        "puntos_antes_fusion": int(sum(len(p) for p in all_points)),
        "puntos_resultado": int(len(points)),
        "modelo_calibracion": calib["model"],
        "patron_tablero": list(calib["pattern"]),
        "lado_cuadrado_mm": float(calib["square_mm"]),
        "error_pose_medio_px": float(np.mean(errors)),
        "error_pose_max_px": float(np.max(errors)),
        "baseline_medio_mm": float(np.mean(baselines)),
        "voxel_mm": float(voxel_mm),
        "segundos": round(perf_counter() - total_start, 3),
        "unidades": "milímetros (sistema de coordenadas del tablero)",
        "pares_detalle": pair_stats,
        "metodo": (
            "Estéreo monocular secuencial. Tablero presente en A y B: solvePnP da "
            "pose relativa y escala; corrección fisheye/pinhole; SGBM + consistencia "
            "L-R; nube transformada al sistema del tablero; tablero excluido; fusión por pares."
        ),
    }
    return Result(
        points=points,
        colors=colors,
        depth=last_depth,
        board_overlay=last_overlay,
        stats=stats,
        pair_stats=pair_stats,
    )


def write_ply(path: str, points: np.ndarray, colors: np.ndarray) -> None:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    n = len(pts)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment generated by MonoScan 3D (tablero como referencia)\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    arr = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("r", "u1"), ("g", "u1"), ("b", "u1")])
    for i, k in enumerate("xyz"):
        arr[k] = pts[:, i]
    for i, k in enumerate("rgb"):
        arr[k] = cols[:, i]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())


def result_to_dict(result: Result, calib: dict[str, Any]) -> dict:
    """Resumen serializable para metricas.json."""
    return {
        "calibracion": {
            "modelo": calib["model"],
            "size": list(calib["size"]),
            "patron": list(calib["pattern"]),
            "lado_cuadrado_mm": calib["square_mm"],
            "rms_px": calib["rms"],
            "balance": calib.get("balance", 0.0),
        },
        "resultado": result.stats,
    }
