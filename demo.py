"""Escena sintética de prueba (sin cámara) coherente con el pipeline del tablero.

Genera un par A/B pinhole de un tablero 9×6 y un objeto texturizado lateral,
con cámara B desplazada lateralmente. Se usa en tests y en `python3 demo.py`.
No es evidencia de un escaneo físico.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from board import PATTERN_PRESETS, board_object_points
from calibration import PINHOLE, get_undistort_maps
from reconstruction import reconstruct_pairs, result_to_dict, write_ply


def make_board_texture(pattern=(8, 5), px=90):
    """Tablero con un cuadrado blanco de margen alrededor (ayuda a detectar bordes)."""
    cols, rows = pattern[0] + 1, pattern[1] + 1
    img = np.full(((rows + 2) * px, (cols + 2) * px, 3), 255, np.uint8)
    for y in range(rows):
        for x in range(cols):
            if (x + y) % 2 == 0:
                img[(y + 1) * px:(y + 2) * px, (x + 1) * px:(x + 2) * px] = 0
    return img


def make_texture(w, h, seed=3):
    rng = np.random.default_rng(seed)
    tex = np.full((h, w, 3), 120, np.uint8)
    for _ in range(1600):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(2, 14))
        c = tuple(int(v) for v in rng.integers(30, 245, 3))
        cv.circle(tex, (x, y), r, c, -1, cv.LINE_AA)
    return tex


def synthetic_pair(
    *,
    width=1280,
    height=720,
    fx=800.0,
    square_mm=24.0,
    pattern=(9, 6),
    baseline_mm=40.0,
    shift_y_mm=0.0,
):
    """Devuelve (A, B, calib, meta) con tablero y objeto en planos distintos."""
    K = np.array([[fx, 0, (width - 1) / 2.0],
                  [0, fx, (height - 1) / 2.0],
                  [0, 0, 1.0]], dtype=np.float64)
    calib = {
        "model": PINHOLE,
        "K": K.copy(),
        "D": np.zeros(5, dtype=np.float64),
        "new_K": K.copy(),
        "size": (width, height),
        "pattern": tuple(pattern),
        "square_mm": float(square_mm),
        "rms": 0.0,
        "errors": [],
        "coverage": {},
        "balance": 0.0,
        "roi": (0, 0, width, height),
        "created": "synthetic",
    }
    cols, rows = pattern[0] + 1, pattern[1] + 1
    bw, bh = (cols + 2) * square_mm, (rows + 2) * square_mm
    board_tex = make_board_texture(pattern, px=120)
    object_tex = make_texture(420, 360, seed=11)
    wall_tex = make_texture(1600, 1000, seed=5)

    # Plano del tablero en z=500 mm; el tablero ocupa x∈[-270,-90], y∈[-60,60] aprox.
    board_center = (-180.0, 0.0, 500.0)
    obj_center = (80.0, 0.0, 420.0)
    obj_w, obj_h = 120.0, 100.0

    def project_plane(point_world_cam, X, Y, Z):
        # cámara A en origen; B desplazada +baseline en X del mundo
        return None

    def render(shift_x):
        img = np.full((height, width, 3), 35, np.uint8)
        for center, size_xy, tex in (
            ((0.0, 0.0, 800.0), (1600.0, 1000.0), wall_tex),
            (board_center, (bw, bh), board_tex),
            (obj_center, (obj_w, obj_h), object_tex),
        ):
            cx, cy, cz = center
            wmm, hmm = size_xy
            world = np.array([
                [cx - wmm / 2, cy - hmm / 2, cz],
                [cx + wmm / 2, cy - hmm / 2, cz],
                [cx + wmm / 2, cy + hmm / 2, cz],
                [cx - wmm / 2, cy + hmm / 2, cz],
            ], dtype=np.float64)
            cam = world - np.array([shift_x, 0.0, 0.0])
            uv = (cam @ K.T)
            uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
            th, tw = tex.shape[:2]
            src = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
            H = cv.getPerspectiveTransform(src, uv)
            warped = cv.warpPerspective(tex, H, (width, height))
            mask = cv.warpPerspective(np.full((th, tw), 255, np.uint8), H, (width, height))
            img[mask > 250] = warped[mask > 250]
        return img

    a = render(0.0)
    b = render(baseline_mm)  # cámara B a la derecha: los puntos se desplazan a la izquierda
    meta = {
        "baseline_mm": baseline_mm,
        "board_plane_z_mm": board_center[2],
        "object_center": obj_center,
        "object_size_mm": (obj_w, obj_h),
    }
    return a, b, calib, meta


if __name__ == "__main__":
    a, b, calib, meta = synthetic_pair()
    r = reconstruct_pairs([(a, b)], calib, dense=True, stride=2)
    p = Path(__file__).parent / "demo_output"
    p.mkdir(exist_ok=True)
    cv.imwrite(str(p / "a.png"), a)
    cv.imwrite(str(p / "b.png"), b)
    write_ply(str(p / "demo.ply"), r.points, r.colors)
    (p / "stats.json").write_text(json.dumps(result_to_dict(r, calib), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(r.stats, indent=2, ensure_ascii=False))
    assert len(r.points) > 1000
    # En el marco del tablero, el tablero está en z≈0 y el objeto está más cerca de la cámara (z≈-80 mm).
    z = r.points[:, 2]
    print("z mediana nube (mm):", float(np.median(z)))
    print("Puntos cerca de z=0 (tablero restante):", int(np.sum(np.abs(z) < 4.0)))
