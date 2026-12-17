import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from board import board_object_points, coverage_report, detect_board
from calibration import (
    FISHEYE,
    PINHOLE,
    calibrate_views,
    get_undistort_maps,
    load_calibration,
    save_calibration,
    undistort_image,
)
from demo import make_board_texture


def _synthetic_corners(model, pattern=(8, 5), square_mm=20.0, size=(1280, 720), n=22):
    w, h = size
    K = np.array([[800.0, 0, (w - 1) / 2], [0, 800.0, (h - 1) / 2], [0, 0, 1.0]])
    if model == FISHEYE:
        D = np.array([-0.06, 0.015, -0.004, 0.001], dtype=np.float64)
    else:
        D = np.array([0.08, -0.04, 0.001, -0.002, 0.0], dtype=np.float64)
    obj = board_object_points(pattern, square_mm)
    rng = np.random.default_rng(123)
    corners = []
    for _ in range(n):
        rvec = np.array([rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45), rng.uniform(-0.25, 0.25)])
        tvec = np.array([rng.uniform(-120, 120), rng.uniform(-80, 80), rng.uniform(380, 620)])
        if model == FISHEYE:
            img, _ = cv.fisheye.projectPoints(
                obj.reshape(-1, 1, 3).astype(np.float64), rvec.reshape(3, 1), tvec.reshape(3, 1), K, D.reshape(4, 1)
            )
            pts = img.reshape(-1, 2)
        else:
            img, _ = cv.projectPoints(obj.astype(np.float64), rvec, tvec, K, D)
            pts = img.reshape(-1, 2)
        if pts[:, 0].min() < 5 or pts[:, 0].max() > w - 5 or pts[:, 1].min() < 5 or pts[:, 1].max() > h - 5:
            continue
        corners.append(pts.reshape(-1, 1, 2).astype(np.float32))
    return corners, K, D


class CalibrationTests(unittest.TestCase):
    def test_detect_board_generated_image(self):
        tex = make_board_texture((8, 5), px=90)
        H = cv.getPerspectiveTransform(
            np.float32([[0, 0], [tex.shape[1] - 1, 0], [tex.shape[1] - 1, tex.shape[0] - 1], [0, tex.shape[0] - 1]]),
            np.float32([[300, 150], [900, 160], [880, 600], [320, 590]]),
        )
        img = cv.warpPerspective(tex, H, (1280, 720), borderValue=(40, 40, 40))
        corners = detect_board(cv.cvtColor(img, cv.COLOR_BGR2GRAY), (8, 5), thorough=True)
        self.assertIsNotNone(corners)
        self.assertEqual(len(corners), 40)

    def test_pinhole_calibration_and_roundtrip(self):
        corners, _K, _D = _synthetic_corners(PINHOLE)
        self.assertGreaterEqual(len(corners), 15)
        calib = calibrate_views(corners, (1280, 720), (8, 5), 20.0, model=PINHOLE)
        self.assertLess(calib["rms"], 0.5)
        self.assertEqual(calib["model"], PINHOLE)
        self.assertEqual(calib["pattern"], (8, 5))
        self.assertEqual(calib["square_mm"], 20.0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cal.npz"
            save_calibration(p, calib, meta={"camara": {"indice": 0}})
            loaded = load_calibration(p)
        self.assertEqual(loaded["model"], PINHOLE)
        self.assertEqual(loaded["pattern"], (8, 5))
        self.assertAlmostEqual(loaded["square_mm"], 20.0)
        self.assertEqual(loaded["meta"]["camara"]["indice"], 0)

    def test_fisheye_calibration_and_maps(self):
        corners, _K, _D = _synthetic_corners(FISHEYE)
        self.assertGreaterEqual(len(corners), 15)
        calib = calibrate_views(corners, (1280, 720), (8, 5), 20.0, model=FISHEYE)
        self.assertLess(calib["rms"], 0.5)
        self.assertEqual(calib["model"], FISHEYE)
        self.assertEqual(calib["D"].size, 4)
        maps = get_undistort_maps(calib)
        img = np.zeros((720, 1280, 3), np.uint8)
        out = undistort_image(img, maps)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(maps[0].shape[:2], (720, 1280))
        self.assertEqual(maps[1].shape[:2], (720, 1280))

    def test_coverage_and_minimum_photos(self):
        corners, _K, _D = _synthetic_corners(PINHOLE, n=18)
        cov = coverage_report(corners, (1280, 720))
        self.assertIn("bordes", cov)
        self.assertIn("grid", cov)
        with self.assertRaises(ValueError):
            calibrate_views(corners[:5], (1280, 720), (8, 5), 20.0, model=PINHOLE)


if __name__ == "__main__":
    unittest.main()
