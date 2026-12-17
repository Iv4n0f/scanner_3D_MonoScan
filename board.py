"""Tablero de ajedrez: detección, pose, escala métrica y máscara.

El tablero es la referencia geométrica de cada captura. En cada par A/B:
  1. se detectan sus esquinas en ambas imágenes (ya corregidas a pinhole);
  2. solvePnP da la pose de la cámara respecto al tablero;
  3. la pose relativa A->B da la geometría del par estéreo;
  4. el tamaño real del cuadrado (mm) da la escala métrica;
  5. la nube se transforma al sistema de coordenadas del tablero.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import cv2 as cv
import numpy as np

# (etiqueta, esquinas internas (cols, rows), archivo de patrón incluido)
PATTERN_PRESETS = (
    ("10×7 cuadrados (9×6 esquinas internas) — tablero_10x7.png", (9, 6), "tablero_10x7.png"),
    ("9×6 cuadrados (8×5 esquinas internas) — tablero_9x6.png", (8, 5), "tablero_9x6.png"),
)


def board_object_points(pattern: Sequence[int], square_mm: float) -> np.ndarray:
    """Puntos 3D de las esquinas internas del tablero, en mm, z=0."""
    cols, rows = int(pattern[0]), int(pattern[1])
    if cols < 2 or rows < 2:
        raise ValueError("El patrón del tablero debe tener al menos 2×2 esquinas internas.")
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("El lado del cuadrado debe ser un número positivo en mm.")
    obj = np.zeros((cols * rows, 3), dtype=np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    return obj


def detect_board(
    gray: np.ndarray,
    pattern: Sequence[int],
    *,
    thorough: bool = False,
) -> Optional[np.ndarray]:
    """Devuelve esquinas (N,1,2) float32 o None si no se detecta el tablero completo."""
    if gray is None:
        return None
    if gray.ndim == 3:
        gray = cv.cvtColor(gray, cv.COLOR_BGR2GRAY)
    cols, rows = int(pattern[0]), int(pattern[1])
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    flags_sb = 0
    if thorough:
        flags_sb = cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY
    try:
        ok, corners = cv.findChessboardCornersSB(gray, (cols, rows), flags=flags_sb)
    except cv.error:
        ok, corners = False, None
    if ok and corners is not None and len(corners) == cols * rows:
        return corners.reshape(-1, 1, 2).astype(np.float32)

    flags = cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv.findChessboardCorners(gray, (cols, rows), flags=flags)
    if not ok or corners is None or len(corners) != cols * rows:
        return None
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    corners = cv.cornerSubPix(gray, corners.astype(np.float32), (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 1, 2).astype(np.float32)


def duplicate_view(
    corners: np.ndarray,
    previous: Iterable[np.ndarray],
    image_size: Sequence[int],
    threshold: float = 0.003,
) -> bool:
    """Detecta si una vista del tablero es casi idéntica a otra ya capturada."""
    size = np.asarray(image_size, dtype=np.float64)
    pts = corners.reshape(-1, 2) / size
    for old in previous:
        other = old.reshape(-1, 2) / size
        same = float(np.sqrt(np.mean(np.sum((pts - other) ** 2, axis=1))))
        flipped = float(np.sqrt(np.mean(np.sum((pts - other[::-1]) ** 2, axis=1))))
        if min(same, flipped) < threshold:
            return True
    return False


def coverage_report(corners_list: Sequence[np.ndarray], image_size: Sequence[int]) -> dict:
    """Resume la cobertura espacial del tablero en las fotos de calibración.

    Para ojo de pez es importante que el tablero aparezca también cerca de los
    bordes; si todas las fotos son centrales, la distorsión en los bordes queda
    mal restringida.
    """
    w, h = int(image_size[0]), int(image_size[1])
    grid = np.zeros((3, 3), dtype=int)
    borders = {"izquierda": False, "derecha": False, "superior": False, "inferior": False}
    photos_with_border = 0
    for c in corners_list:
        pts = c.reshape(-1, 2)
        xn = pts[:, 0] / max(w, 1)
        yn = pts[:, 1] / max(h, 1)
        touched = False
        for x, y in zip(xn, yn):
            gx = int(np.clip(x * 3, 0, 2))
            gy = int(np.clip(y * 3, 0, 2))
            grid[gy, gx] += 1
        if np.any(xn < 0.16):
            borders["izquierda"] = True
            touched = True
        if np.any(xn > 0.84):
            borders["derecha"] = True
            touched = True
        if np.any(yn < 0.16):
            borders["superior"] = True
            touched = True
        if np.any(yn > 0.84):
            borders["inferior"] = True
            touched = True
        if touched:
            photos_with_border += 1
    return {
        "grid": grid.tolist(),
        "bordes": borders,
        "lados_cubiertos": int(sum(borders.values())),
        "fotos_con_borde": int(photos_with_border),
    }


def solve_board_pose(
    corners: np.ndarray,
    K: np.ndarray,
    dist: Optional[np.ndarray],
    pattern: Sequence[int],
    square_mm: float,
) -> dict:
    """Pose tablero->cámara mediante solvePnP. Imágenes pinhole (sin distorsión)."""
    obj = board_object_points(pattern, square_mm)
    img = np.asarray(corners, dtype=np.float64).reshape(-1, 1, 2)
    if len(img) != len(obj):
        raise ValueError("Número de esquinas detectadas no coincide con el patrón del tablero.")
    K = np.asarray(K, dtype=np.float64)
    if dist is None:
        dist = np.zeros(5, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64).reshape(-1)
    ok, rvec, tvec = cv.solvePnP(
        obj.astype(np.float64),
        img,
        K,
        dist,
        flags=cv.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise ValueError("solvePnP no pudo estimar la pose del tablero.")
    R, _ = cv.Rodrigues(rvec)
    t = tvec.reshape(3).astype(np.float64)
    proj, _ = cv.projectPoints(obj.astype(np.float64), rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    if not (np.isfinite(R).all() and np.isfinite(t).all() and np.isfinite(err)):
        raise ValueError("Pose del tablero inválida (valores no finitos).")
    return {
        "R": R,
        "t": t,
        "rvec": rvec.reshape(3),
        "tvec": t.reshape(3),
        "error_px": err,
    }


def relative_pose(pose_a: dict, pose_b: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Transformación de la cámara A a la cámara B y baseline en mm.

    pose = (R, t) con p_cam = R * p_board + t.
    T_B_A = T_B_board * inverse(T_A_board).
    """
    Ra, ta = np.asarray(pose_a["R"], float), np.asarray(pose_a["t"], float)
    Rb, tb = np.asarray(pose_b["R"], float), np.asarray(pose_b["t"], float)
    R_rel = Rb @ Ra.T
    t_rel = tb - R_rel @ ta
    baseline_mm = float(np.linalg.norm(t_rel))
    return R_rel, t_rel, baseline_mm


def rectify_corners(
    corners: np.ndarray,
    K_new: np.ndarray,
    R_rect: np.ndarray,
    P_rect: np.ndarray,
) -> np.ndarray:
    """Lleva esquinas de una imagen pinhole corregida al espacio rectificado."""
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 1, 2)
    zero = np.zeros(5, dtype=np.float64)
    out = cv.undistortPoints(pts, np.asarray(K_new, float), zero, R=R_rect, P=P_rect)
    return out.reshape(-1, 1, 2).astype(np.float32)


def make_board_mask(
    corners_image: np.ndarray,
    image_size: Sequence[int],
    margin_px: int = 8,
) -> np.ndarray:
    """Máscara uint8 (255 dentro) del polígono del tablero, dilatada."""
    w, h = int(image_size[0]), int(image_size[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.asarray(corners_image, dtype=np.float32).reshape(-1, 2)
    if len(pts) >= 3:
        hull = cv.convexHull(pts.astype(np.float32)).reshape(-1, 2)
        cv.fillConvexPoly(mask, np.round(hull).astype(np.int32), 255)
        if margin_px > 0:
            k = int(margin_px) * 2 + 1
            kernel = cv.getStructuringElement(cv.MORPH_RECT, (k, k))
            mask = cv.dilate(mask, kernel)
    return mask


def points_to_board_frame(points_cam: np.ndarray, pose: dict) -> np.ndarray:
    """p_board = R^T (p_cam - t), usando vectores fila."""
    R = np.asarray(pose["R"], dtype=np.float64)
    t = np.asarray(pose["t"], dtype=np.float64).reshape(1, 3)
    pts = np.asarray(points_cam, dtype=np.float64)
    return (pts - t) @ R


def draw_board_overlay(
    image: np.ndarray,
    corners: Optional[np.ndarray],
    pattern: Sequence[int],
    *,
    label: str = "",
) -> np.ndarray:
    """Copia BGR con las esquinas/polígono del tablero dibujados."""
    out = image.copy()
    if corners is not None:
        cv.drawChessboardCorners(out, (int(pattern[0]), int(pattern[1])), corners, True)
        pts = corners.reshape(-1, 2)
        if len(pts) >= 3:
            hull = cv.convexHull(pts.astype(np.float32)).reshape(-1, 2)
            cv.polylines(out, [np.round(hull).astype(np.int32)], True, (0, 220, 0), 2)
        text = label or "Tablero detectado"
        color = (0, 180, 0)
    else:
        text = label or "Tablero NO detectado: debe verse completo"
        color = (0, 0, 230)
    cv.putText(out, text, (12, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(out, text, (12, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv.LINE_AA)
    return out
