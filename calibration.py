"""Calibración intrínseca (pinhole u ojo de pez) y corrección de distorsión.

- Calibración: el tablero se mueve libremente frente a la cámara; se obtienen
  K, D, RMS y cobertura. Para ojo de pez se usa cv2.fisheye.calibrate.
- Captura: se reutilizan esos intrínsecos y se corrigen las imágenes a un modelo
  pinhole (new_K, distorsión 0) antes de detectar el tablero, resolver poses,
  rectificar el par y calcular disparidad. El tablero NO se usa aquí para
  calibrar intrinsicos: se usa como referencia de pose extrínseca y escala.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2 as cv
import numpy as np

from board import board_object_points, coverage_report

FISHEYE = "fisheye"
PINHOLE = "pinhole"
MODEL_LABELS = {
    FISHEYE: "Ojo de pez (recomendado para bordes curvos)",
    PINHOLE: "Pinhole (solo si la distorsión es leve)",
}
DEFAULT_MIN_PHOTOS = 15
FISHEYE_BALANCE = 0.0  # recorta a píxeles válidos: sin bordes negros y mayor resolución útil


def detect_chessboard(gray: np.ndarray, pattern: Sequence[int], *, thorough: bool = True):
    """Alias histórico de board.detect_board."""
    from board import detect_board

    return detect_board(gray, pattern, thorough=thorough)


def duplicate(corners: np.ndarray, previous: Sequence[np.ndarray], size: Sequence[int], threshold: float = 0.003) -> bool:
    from board import duplicate_view

    return duplicate_view(corners, previous, size, threshold)


def _normalize_corners(corners: np.ndarray) -> np.ndarray:
    return np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)


def _errors_pinhole(obj_list, corners_list, rvecs, tvecs, K, D) -> list[float]:
    errors = []
    for obj, img, rvec, tvec in zip(obj_list, corners_list, rvecs, tvecs):
        pred, _ = cv.projectPoints(obj.astype(np.float64), rvec, tvec, K, D)
        diff = pred.reshape(-1, 2) - img.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))))
    return errors


def _errors_fisheye(obj_list, corners_list, rvecs, tvecs, K, D) -> list[float]:
    errors = []
    for obj, img, rvec, tvec in zip(obj_list, corners_list, rvecs, tvecs):
        pred, _ = cv.fisheye.projectPoints(
            obj.reshape(-1, 1, 3).astype(np.float64),
            np.asarray(rvec, dtype=np.float64).reshape(3, 1),
            np.asarray(tvec, dtype=np.float64).reshape(3, 1),
            K,
            D,
        )
        diff = pred.reshape(-1, 2) - img.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))))
    return errors


def calibrate_views(
    corners_list: Sequence[np.ndarray],
    image_size: Sequence[int],
    pattern: Sequence[int],
    square_mm: float,
    model: str = FISHEYE,
    *,
    min_photos: int = DEFAULT_MIN_PHOTOS,
    fisheye_balance: float = FISHEYE_BALANCE,
) -> dict[str, Any]:
    """Calcula la calibración completa a partir de esquinas detectadas."""
    model = str(model).lower()
    if model not in (FISHEYE, PINHOLE):
        raise ValueError("Modelo de calibración desconocido.")
    if len(corners_list) < int(min_photos):
        raise ValueError(f"Se necesitan al menos {min_photos} fotografías válidas y distintas.")
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("El lado del cuadrado debe ser positivo (mm).")

    w, h = int(image_size[0]), int(image_size[1])
    size = (w, h)
    cols, rows = int(pattern[0]), int(pattern[1])
    npts = cols * rows
    obj = board_object_points((cols, rows), float(square_mm))
    corners_norm = [_normalize_corners(c) for c in corners_list]
    for c in corners_norm:
        if c.shape[0] != npts:
            raise ValueError("Las esquinas detectadas no coinciden con el patrón configurado.")
    obj_list = [obj.copy() for _ in corners_norm]

    if model == PINHOLE:
        rms, K, D, rvecs, tvecs = cv.calibrateCamera(
            obj_list, corners_norm, size, None, None
        )
        K = np.asarray(K, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64).reshape(-1)
        errors = _errors_pinhole(obj_list, corners_norm, rvecs, tvecs, K, D)
        new_K, roi = cv.getOptimalNewCameraMatrix(K, D, size, 1.0, size)
        new_K = np.asarray(new_K, dtype=np.float64)
        roi = tuple(int(v) for v in np.asarray(roi).ravel())
        balance = 0.0
    else:
        # Semilla pinhole para mejorar convergencia; si falla, semilla identidad.
        try:
            _, K_seed, _, _, _ = cv.calibrateCamera(obj_list, corners_norm, size, None, None)
            if not np.isfinite(K_seed).all() or min(K_seed[0, 0], K_seed[1, 1]) <= 0:
                K_seed = None
        except cv.error:
            K_seed = None
        if K_seed is None:
            K_seed = np.array([[float(max(w, h)), 0, (w - 1) / 2.0],
                               [0, float(max(w, h)), (h - 1) / 2.0],
                               [0, 0, 1.0]], dtype=np.float64)
        K_seed = np.asarray(K_seed, dtype=np.float64).reshape(3, 3)
        D_seed = np.zeros((4, 1), dtype=np.float64)
        obj_fish = [o.reshape(-1, 1, 3).astype(np.float64) for o in obj_list]
        img_fish = [c.reshape(-1, 1, 2).astype(np.float64) for c in corners_norm]
        flags = cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv.fisheye.CALIB_FIX_SKEW
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
        rms, K, D, rvecs, tvecs = cv.fisheye.calibrate(
            obj_fish,
            img_fish,
            size,
            K_seed.copy(),
            D_seed,
            flags=flags,
            criteria=criteria,
        )
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        D = np.asarray(D, dtype=np.float64).reshape(-1)
        errors = _errors_fisheye(obj_fish, img_fish, rvecs, tvecs, K, D)
        new_K = cv.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, size, np.eye(3, dtype=np.float64), balance=float(fisheye_balance)
        )
        new_K = np.asarray(new_K, dtype=np.float64).reshape(3, 3)
        roi = (0, 0, w, h)
        balance = float(fisheye_balance)

    rms = float(rms)
    if not (np.isfinite(K).all() and np.isfinite(D).all() and np.isfinite(new_K).all()):
        raise ValueError("La calibración produjo valores no finitos.")
    if not np.isfinite(rms) or min(K[0, 0], K[1, 1]) <= 0 or min(new_K[0, 0], new_K[1, 1]) <= 0:
        raise ValueError("No se obtuvo una calibración válida.")
    if max(errors) > 5.0:
        raise ValueError(
            f"Error de reproyección demasiado alto (peor foto {max(errors):.2f} px). "
            "Repite con imágenes nítidas, tablero plano y sin reflejos."
        )

    coverage = coverage_report(corners_norm, size)
    return {
        "model": model,
        "K": K,
        "D": D,
        "new_K": new_K,
        "size": (w, h),
        "pattern": (cols, rows),
        "square_mm": float(square_mm),
        "rms": rms,
        "errors": errors,
        "coverage": coverage,
        "balance": balance,
        "roi": roi,
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def save_calibration(path: str | Path, calib: dict[str, Any], meta: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        model=np.array(str(calib["model"])),
        K=np.asarray(calib["K"], dtype=np.float64),
        D=np.asarray(calib["D"], dtype=np.float64).reshape(-1),
        new_K=np.asarray(calib["new_K"], dtype=np.float64),
        size=np.asarray(calib["size"], dtype=np.int64),
        pattern=np.asarray(calib["pattern"], dtype=np.int64),
        square_mm=np.float64(calib["square_mm"]),
        rms=np.float64(calib["rms"]),
        balance=np.float64(calib.get("balance", 0.0)),
        roi=np.asarray(calib.get("roi", (0, 0, *calib["size"])), dtype=np.int64),
        errors=np.asarray(calib.get("errors", []), dtype=np.float64),
        coverage_json=np.array(json.dumps(calib.get("coverage", {}), ensure_ascii=False)),
        created=np.array(str(calib.get("created", datetime.now().isoformat(timespec="seconds")))),
        meta_json=np.array(json.dumps(meta, ensure_ascii=False) if meta else ""),
    )


def load_calibration(path: str | Path) -> dict[str, Any]:
    with np.load(Path(path), allow_pickle=False) as c:
        if "model" not in c or "new_K" not in c:
            raise ValueError(
                "Calibración obsoleta o incompatible: vuelve a calibrar con el nuevo formato "
                "(modelo fisheye/pinhole, new_K, patrón y lado del cuadrado)."
            )
        model = str(c["model"].item()) if hasattr(c["model"], "item") else str(c["model"])
        if model not in (FISHEYE, PINHOLE):
            raise ValueError("Modelo de calibración inválido en el archivo.")
        K = np.asarray(c["K"], dtype=np.float64)
        D = np.asarray(c["D"], dtype=np.float64).reshape(-1)
        new_K = np.asarray(c["new_K"], dtype=np.float64)
        size = tuple(int(v) for v in np.asarray(c["size"]).ravel())
        pattern = tuple(int(v) for v in np.asarray(c["pattern"]).ravel())
        square_mm = float(np.asarray(c["square_mm"]).ravel()[0])
        rms = float(np.asarray(c["rms"]).ravel()[0])
        balance = float(np.asarray(c["balance"]).ravel()[0]) if "balance" in c else 0.0
        roi = tuple(int(v) for v in np.asarray(c["roi"]).ravel()) if "roi" in c else (0, 0, *size)
        errors = [float(v) for v in np.asarray(c["errors"]).ravel()] if "errors" in c else []
        coverage = json.loads(str(c["coverage_json"].item())) if "coverage_json" in c else {}
        created = str(c["created"].item()) if "created" in c else ""
        meta_raw = str(c["meta_json"].item()) if "meta_json" in c else ""
        meta = json.loads(meta_raw) if meta_raw else None
    # Si la calibración se guardó con otro balance fisheye, recalcular new_K
    # (K y D no cambian; solo el recorte/zoom de la imagen corregida).
    if model == FISHEYE and abs(balance - FISHEYE_BALANCE) > 1e-9:
        new_K = cv.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, size, np.eye(3, dtype=np.float64), balance=FISHEYE_BALANCE
        )
        new_K = np.asarray(new_K, dtype=np.float64).reshape(3, 3)
        balance = FISHEYE_BALANCE
        roi = (0, 0, size[0], size[1])
    calib = {
        "model": model,
        "K": K,
        "D": D,
        "new_K": new_K,
        "size": size,
        "pattern": pattern,
        "square_mm": square_mm,
        "rms": rms,
        "errors": errors,
        "coverage": coverage,
        "balance": balance,
        "roi": roi,
        "created": created,
        "meta": meta,
    }
    validate_calibration(calib)
    return calib


def validate_calibration(calib: Optional[dict[str, Any]]) -> None:
    if not isinstance(calib, dict):
        raise ValueError("No hay calibración cargada.")
    for key in ("model", "K", "D", "new_K", "size", "pattern", "square_mm"):
        if key not in calib:
            raise ValueError(f"Calibración incompleta: falta '{key}'.")
    if str(calib["model"]) not in (FISHEYE, PINHOLE):
        raise ValueError("Modelo de calibración inválido.")
    K = np.asarray(calib["K"], dtype=np.float64)
    D = np.asarray(calib["D"], dtype=np.float64)
    new_K = np.asarray(calib["new_K"], dtype=np.float64)
    size = tuple(int(v) for v in calib["size"])
    pattern = tuple(int(v) for v in calib["pattern"])
    if K.shape != (3, 3) or new_K.shape != (3, 3):
        raise ValueError("Matrices K/new_K inválidas.")
    if not (np.isfinite(K).all() and np.isfinite(D).all() and np.isfinite(new_K).all()):
        raise ValueError("La calibración contiene NaN/inf.")
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("Resolución de calibración inválida.")
    if len(pattern) != 2 or min(pattern) < 2:
        raise ValueError("Patrón de tablero inválido.")
    if not np.isfinite(calib["square_mm"]) or float(calib["square_mm"]) <= 0:
        raise ValueError("Lado del cuadrado inválido.")
    if min(K[0, 0], K[1, 1], new_K[0, 0], new_K[1, 1]) <= 0:
        raise ValueError("Focales inválidas.")


def get_undistort_maps(calib: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Mapas remap que convierten la imagen original a pinhole new_K, distorsión 0."""
    validate_calibration(calib)
    size = tuple(int(v) for v in calib["size"])
    K = np.asarray(calib["K"], dtype=np.float64)
    D = np.asarray(calib["D"], dtype=np.float64).reshape(-1, 1)
    new_K = np.asarray(calib["new_K"], dtype=np.float64)
    if calib["model"] == FISHEYE:
        K4 = cv.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3, dtype=np.float64), new_K, size, cv.CV_16SC2
        )
    else:
        K4 = cv.initUndistortRectifyMap(
            K, D, np.eye(3, dtype=np.float64), new_K, size, cv.CV_16SC2
        )
    return K4[0], K4[1]


def undistort_image(image: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return cv.remap(image, maps[0], maps[1], cv.INTER_LINEAR)


def calibration_summary(calib: dict[str, Any]) -> str:
    if not calib:
        return "Sin calibración."
    cov = calib.get("coverage", {}) or {}
    sides = cov.get("lados_cubiertos", 0)
    return (
        f"Modelo: {MODEL_LABELS.get(calib['model'], calib['model'])} | "
        f"{calib['size'][0]}×{calib['size'][1]} | "
        f"patrón {calib['pattern'][0]}×{calib['pattern'][1]} esquinas | "
        f"cuadrado {calib['square_mm']:.2f} mm | RMS {calib['rms']:.3f} px | "
        f"bordes cubiertos: {sides}/4"
    )
