import tempfile
import unittest
from pathlib import Path

import numpy as np

import main
from cloud_filters import (
    crop_box,
    remove_board_plane,
    remove_color_similar,
    remove_outliers,
    remove_perpendicular_planes,
    voxel_downsample,
)


class FilterTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        # Plano de tablero/piso en z=0
        xx, yy = np.meshgrid(np.linspace(-100, 100, 45), np.linspace(-80, 80, 35))
        self.plane_board = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
        # Plano perpendicular (mesa) x=const positivo: normal [1,0,0]
        yy2, zz2 = np.meshgrid(np.linspace(-80, 80, 35), np.linspace(5, 120, 40))
        self.plane_perp = np.column_stack((np.full(yy2.size, 150.0), yy2.ravel(), zz2.ravel()))
        # Objeto curvo (cilindro/botella) centrado en x=-30,z=40
        u = rng.uniform(0, 2 * np.pi, 1200)
        v = rng.uniform(0, 1, 1200)
        self.object = np.column_stack((
            -30 + 18 * np.cos(u),
            -10 + 18 * np.sin(u) + v * 10,
            40 + v * 100,
        ))

    def _all(self):
        pts = np.vstack([self.plane_board, self.plane_perp, self.object]).astype(np.float32)
        cols = np.full((len(pts), 3), 180, np.uint8)
        return pts, cols

    def test_remove_board_plane_keeps_object_and_perp(self):
        pts, cols = self._all()
        out_pts, out_cols, info = remove_board_plane(pts, cols, tolerance_mm=8.0)
        self.assertEqual(info["filtro"], "plano_tablero")
        self.assertGreater(info["puntos_eliminados"], len(self.plane_board) - 5)
        self.assertLess(len(out_pts), len(pts))
        # Quedan objetos (z=40..140) y el plano perpendicular x=150,z>=5
        self.assertTrue(np.any(np.abs(out_pts[:, 0] - 150.0) < 1e-3))
        self.assertGreater(len(out_pts), 2000)

    def test_remove_perpendicular_plane_and_keeps_board_plane(self):
        # Quitar primero el plano del tablero para que domine el perpendicular
        pts, cols = self._all()
        pts, cols, _ = remove_board_plane(pts, cols, tolerance_mm=8.0)
        out_pts, out_cols, info = remove_perpendicular_planes(
            pts, cols, tolerance_mm=8.0, max_planes=1, angle_tol_deg=15.0, iterations=120
        )
        self.assertEqual(info["filtro"], "planos_perpendiculares")
        self.assertGreaterEqual(info["planos_eliminados"], 1)
        self.assertGreater(info["puntos_eliminados"], 1000)
        self.assertGreater(len(out_pts), 1000)
        # El plano perpendicular x=150 debe haberse eliminado casi por completo
        self.assertLess(np.sum(np.abs(out_pts[:, 0] - 150.0) < 2.0), 20)

    def test_perpendicular_filter_does_not_remove_parallel_plane_only(self):
        pts = self.plane_board.astype(np.float32)
        cols = np.full((len(pts), 3), 100, np.uint8)
        out_pts, _out_cols, info = remove_perpendicular_planes(
            pts, cols, tolerance_mm=8.0, max_planes=1, iterations=80
        )
        self.assertEqual(info["planos_eliminados"], 0)
        self.assertEqual(len(out_pts), len(pts))

    def test_voxel_and_box_crop(self):
        pts, cols = self._all()
        vp, vc, info = voxel_downsample(pts, cols, 10.0)
        self.assertLess(len(vp), len(pts))
        self.assertEqual(info["filtro"], "voxel")
        box_pts, box_cols, binfo = crop_box(
            pts, cols, xmin=-60, xmax=10, ymin=-40, ymax=40, zmin=20, zmax=120
        )
        self.assertEqual(binfo["filtro"], "caja_3d")
        self.assertGreater(len(box_pts), 500)
        self.assertTrue(np.all(box_pts[:, 0] >= -60) and np.all(box_pts[:, 0] <= 10))

    def test_statistical_outliers(self):
        rng = np.random.default_rng(2)
        cluster = rng.normal(0, 1.0, (600, 3)).astype(np.float32)
        noise = rng.uniform(-100, 100, (30, 3)).astype(np.float32)
        pts = np.vstack([cluster, noise])
        cols = np.full((len(pts), 3), 200, np.uint8)
        out_pts, out_cols, info = remove_outliers(
            pts, cols, nb_neighbors=20, std_ratio=2.0
        )
        self.assertEqual(info["filtro"], "outliers")
        self.assertGreater(info["puntos_eliminados"], 15)
        self.assertGreater(len(out_pts), 500)
        self.assertLess(len(out_pts), len(pts))

    def test_color_similar_removes_brown_keeps_blue(self):
        rng = np.random.default_rng(3)
        brown = np.column_stack((rng.normal(0, 1, 500), rng.normal(0, 1, 500), rng.normal(0, 1, 500))).astype(np.float32)
        blue = rng.normal(0, 1, (400, 3)).astype(np.float32)
        pts = np.vstack([brown, blue])
        cols = np.vstack([
            np.tile(np.array([150, 110, 80], dtype=np.uint8), (500, 1)),
            np.tile(np.array([30, 60, 170], dtype=np.uint8), (400, 1)),
        ])
        out_pts, out_cols, info = remove_color_similar(
            pts, cols, target_rgb=(150, 110, 80), tolerance=60.0
        )
        self.assertEqual(info["filtro"], "color_similar")
        self.assertGreaterEqual(info["puntos_eliminados"], 495)
        self.assertLessEqual(len(out_pts), 405)
        # Los puntos azules conservan su color
        self.assertTrue(np.all(out_cols[:, 2] >= out_cols[:, 0]))

    def test_session_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for name in ("par_01_A.png", "par_01_B.png", "par_02_A.png", "par_02_B.png", "par_03_A.png"):
                (p / name).write_bytes(b"x")
            pairs = main.App._discover_pairs(p)
            self.assertEqual(len(pairs), 2)
            self.assertEqual([x[0] for x in pairs], [1, 2])
            self.assertEqual(pairs[0][1].name, "par_01_A.png")


if __name__ == "__main__":
    unittest.main()
