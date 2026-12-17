import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from board import board_object_points, relative_pose, solve_board_pose
from demo import synthetic_pair
from reconstruction import reconstruct_pairs, remove_dominant_planes, result_to_dict, write_ply


class BoardPipelineTests(unittest.TestCase):
    def test_solvepnp_and_relative_pose_metric_scale(self):
        a, b, calib, meta = synthetic_pair(baseline_mm=40.0)
        K = np.asarray(calib["new_K"], float)
        zero = np.zeros(5)
        pattern = tuple(calib["pattern"])
        sq = float(calib["square_mm"])
        # Detectar tablero en el sintético A usando la imagen directamente (pinhole)
        from board import detect_board
        ca = detect_board(cv.cvtColor(a, cv.COLOR_BGR2GRAY), pattern, thorough=True)
        cb = detect_board(cv.cvtColor(b, cv.COLOR_BGR2GRAY), pattern, thorough=True)
        self.assertIsNotNone(ca)
        self.assertIsNotNone(cb)
        pa = solve_board_pose(ca, K, zero, pattern, sq)
        pb = solve_board_pose(cb, K, zero, pattern, sq)
        self.assertLess(pa["error_px"], 0.5)
        self.assertLess(pb["error_px"], 0.5)
        R_rel, t_rel, baseline = relative_pose(pa, pb)
        self.assertAlmostEqual(baseline, 40.0, delta=1.5)
        self.assertGreater(abs(t_rel[0]), abs(t_rel[1]) * 4)

    def test_reconstruct_pair_board_removed_and_object_present(self):
        a, b, calib, meta = synthetic_pair()
        result = reconstruct_pairs([(a, b)], calib, dense=True, stride=2)
        self.assertEqual(result.stats["pares"], 1)
        self.assertGreater(len(result.points), 1000)
        self.assertLess(result.stats["pares_detalle"][0]["pose_error_a_px"], 0.5)
        self.assertIsNotNone(result.depth)
        self.assertIsNotNone(result.board_overlay)
        z = result.points[:, 2]
        # El tablero está en z=0 y se excluye; el objeto está en z≈-80 mm.
        near_board = int(np.sum(np.abs(z) < 5.0))
        near_object = int(np.sum((z > -95.0) & (z < -65.0)))
        self.assertLess(near_board, max(50, int(0.01 * len(z))))
        self.assertGreater(near_object, 5000)
        self.assertIn("pose_error_a_px", result.stats["pares_detalle"][0])

    def test_missing_board_is_rejected(self):
        a, _b, calib, _meta = synthetic_pair()
        blank = np.full_like(a, 120)
        with self.assertRaises(ValueError) as ctx:
            reconstruct_pairs([(a, blank)], calib, dense=True, stride=2)
        self.assertIn("tablero", str(ctx.exception).lower())

    def test_multi_pair_merge_same_board_frame(self):
        a1, b1, calib, _ = synthetic_pair(baseline_mm=40.0)
        a2, b2, _, _ = synthetic_pair(baseline_mm=30.0)
        r1 = reconstruct_pairs([(a1, b1)], calib, dense=True, stride=2)
        r2 = reconstruct_pairs([(a1, b1), (a2, b2)], calib, dense=True, stride=2)
        self.assertEqual(r2.stats["pares"], 2)
        self.assertGreater(len(r2.points), len(r1.points))
        z = r2.points[:, 2]
        near_object = int(np.sum((z > -95.0) & (z < -65.0)))
        self.assertGreater(near_object, 8000)

    def test_remove_dominant_plane_keeps_curved_object(self):
        rng = np.random.default_rng(4)
        xx, yy = np.meshgrid(np.linspace(-300, 300, 60), np.linspace(-200, 200, 50))
        plane = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 100.0)))
        u = rng.uniform(0, 2 * np.pi, 1500)
        v = rng.uniform(0, 2 * np.pi, 1500)
        bottle = np.column_stack((
            15 * np.cos(u),
            15 * np.sin(u),
            -100 + 60 * np.cos(v),
        ))
        pts = np.vstack([plane, bottle]).astype(np.float32)
        cols = np.full((len(pts), 3), 180, np.uint8)
        out_p, out_c, info = remove_dominant_planes(pts, cols, max_planes=1, distance_mm=5.0)
        self.assertEqual(info["planos_eliminados"], 1)
        self.assertGreater(len(out_p), 1200)
        self.assertLess(np.mean(out_p[:, 2]), -50.0)

    def test_ply_and_metrics_export(self):
        a, b, calib, _ = synthetic_pair()
        r = reconstruct_pairs([(a, b)], calib, dense=True, stride=2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nube.ply"
            write_ply(str(p), r.points, r.colors)
            self.assertTrue(p.exists())
            data = p.read_bytes()
            self.assertTrue(data.startswith(b"ply\nformat binary_little_endian"))
            self.assertIn(f"element vertex {len(r.points)}".encode(), data[:400])
        d = result_to_dict(r, calib)
        self.assertEqual(d["resultado"]["pares"], 1)
        self.assertEqual(d["calibracion"]["patron"], [9, 6])


if __name__ == "__main__":
    unittest.main()
