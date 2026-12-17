"""Calibración intrínseca desde consola usando fotos de un tablero.

Por defecto: tablero de 10×7 cuadrados (9×6 esquinas internas) con cuadrados de 24 mm:
  python3 calibrate.py calib_fotos/ --cols 9 --rows 6 --square-mm 24 --model fisheye
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from board import detect_board
from calibration import FISHEYE, PINHOLE, calibrate_views, calibration_summary, save_calibration


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibración intrínseca Linux con tablero (pinhole/fisheye)")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--model", choices=[FISHEYE, PINHOLE], default=FISHEYE)
    ap.add_argument("--cols", type=int, default=9, help="esquinas internas en columnas (10×7 cuadrados -> 9)")
    ap.add_argument("--rows", type=int, default=6, help="esquinas internas en filas (10×7 cuadrados -> 6)")
    ap.add_argument("--square-mm", type=float, default=24.0)
    ap.add_argument("--out", default="calibration.npz")
    ap.add_argument("--balance", type=float, default=0.0, help="balance fisheye (0.0 recorta a píxeles válidos sin bordes negros)")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    corners_list = []
    size = None
    for f in sorted(args.folder.iterdir()):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        im = cv.imdecode(np.fromfile(str(f), dtype=np.uint8), cv.IMREAD_COLOR)
        if im is None:
            continue
        s = (im.shape[1], im.shape[0])
        if size is not None and s != size:
            print("IGNORADA (otra resolución):", f.name)
            continue
        corners = detect_board(cv.cvtColor(im, cv.COLOR_BGR2GRAY), pattern, thorough=True)
        if corners is None:
            print("SIN TABLERO:", f.name)
            continue
        size = s
        corners_list.append(corners)
        print("OK:", f.name)

    if len(corners_list) < 15:
        raise SystemExit("Se necesitan al menos 15 fotos válidas (mejor 20–30, con bordes/esquinas).")

    try:
        calib = calibrate_views(
            corners_list, size, pattern, args.square_mm,
            model=args.model, fisheye_balance=args.balance,
        )
    except Exception as e:
        raise SystemExit(f"Error de calibración: {e}")

    meta = None
    meta_file = args.folder / "camara.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    save_calibration(args.out, calib, meta=meta)
    print("Resumen:", calibration_summary(calib))
    print("RMS por foto:", [round(x, 3) for x in calib["errors"]])
    print("Archivo:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
