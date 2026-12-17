import unittest
import cv2 as cv
import camera_controls as cc


class FakeV4L2Camera:
    def __init__(self):
        self.values = {p: 10.0 for p in cc.PROPS.values()}
        self.values[cv.CAP_PROP_AUTO_EXPOSURE] = 3.0  # APERTURE_PRIORITY
        self.values[cv.CAP_PROP_AUTOFOCUS] = 1.0
        self.values[cv.CAP_PROP_AUTO_WB] = 1.0
        self.values[cv.CAP_PROP_EXPOSURE] = 156.0
        self.values[cv.CAP_PROP_FOCUS] = 25.0
        self.values[cv.CAP_PROP_WB_TEMPERATURE] = 4600.0
        self.rejected = {cv.CAP_PROP_GAIN}
        self.writes = []

    def getBackendName(self):
        return "V4L2"

    def get(self, p):
        return self.values[p]

    def set(self, p, v):
        self.writes.append((p, v))
        if p in self.rejected:
            return False
        self.values[p] = float(v)
        return True


class FakeFixedFocusCamera(FakeV4L2Camera):
    def __init__(self):
        super().__init__()
        self.values[cv.CAP_PROP_AUTOFOCUS] = -1.0
        self.values[cv.CAP_PROP_FOCUS] = -1.0
        self.values[cv.CAP_PROP_AUTO_EXPOSURE] = 1.0


class CameraControlTests(unittest.TestCase):
    def test_locks_v4l2_exposure_and_focus(self):
        cam = FakeV4L2Camera()
        report = cc.apply_manual(cam, {"Brillo": 128, "Ganancia": 10})
        self.assertEqual(report["Exposición automática"]["solicitado"], cc.V4L2_EXPOSURE_MANUAL)
        self.assertTrue(report["Exposición automática"]["estado"].startswith("Coincide"))
        self.assertTrue(report["Enfoque automático"]["estado"].startswith("Coincide"))
        self.assertTrue(report["Exposición"]["estado"].startswith("Coincide"))
        self.assertTrue(report["Enfoque"]["estado"].startswith("Coincide"))
        self.assertEqual(report["Exposición"]["leido"], 156.0)
        self.assertEqual(report["Enfoque"]["leido"], 25.0)
        self.assertEqual(report["Brillo"]["leido"], 128.0)
        self.assertEqual(report["Ganancia"]["estado"], "Rechazado / no compatible")

    def test_no_color_writes_by_default(self):
        cam = FakeV4L2Camera()
        report = cc.apply_manual(cam)
        props_written = {p for p, _v in cam.writes}
        allowed = {cc.PROPS[n] for n in (cc.AUTO[0], cc.AUTO[1], "Exposición", "Enfoque")}
        self.assertTrue(props_written <= allowed)
        self.assertEqual(report["Balance blanco automático"]["estado"], "Sin cambios / no solicitado")
        self.assertEqual(report["Tono"]["solicitado"], None)

    def test_fixed_focus_camera(self):
        cam = FakeFixedFocusCamera()
        report = cc.apply_manual(cam)
        self.assertIn("enfoque fijo", report["Enfoque automático"]["estado"])
        self.assertNotIn(cv.CAP_PROP_AUTOFOCUS, [p for p, _v in cam.writes])
        self.assertEqual(report["Exposición automática"]["solicitado"], 1.0)

    def test_optional_wb_lock(self):
        cam = FakeV4L2Camera()
        report = cc.apply_manual(cam, {"Temperatura de blanco": 5000}, lock_wb=True)
        self.assertIn((cv.CAP_PROP_AUTO_WB, 0.0), cam.writes)
        self.assertIn((cv.CAP_PROP_WB_TEMPERATURE, 5000.0), cam.writes)
        self.assertTrue(report["Balance blanco automático"]["estado"].startswith("Coincide"))

    def test_changed_detects_focus_drift(self):
        cam = FakeV4L2Camera()
        report = cc.apply_manual(cam)
        before = cc.snapshot(cam)
        cam.values[cv.CAP_PROP_FOCUS] = 31.0
        self.assertIn("Enfoque", cc.changed(before, cc.snapshot(cam), report))

    def test_restore_auto_wb(self):
        cam = FakeV4L2Camera()
        cam.values[cv.CAP_PROP_AUTO_WB] = 0.0
        self.assertEqual(cc.restore_auto_wb(cam), (True, 1.0))
        cam.rejected.add(cv.CAP_PROP_AUTO_WB)
        cam.values[cv.CAP_PROP_AUTO_WB] = 0.0
        self.assertEqual(cc.restore_auto_wb(cam), (False, 0.0))

    def test_camera_kind_labels(self):
        self.assertEqual(cc._camera_kind("Integrated Camera: Integrated C"), "integrada")
        self.assertEqual(cc._camera_kind("USB 2.0 Webcam"), "externa")
        self.assertEqual(cc._camera_kind("Generic HD Camera"), "externa")


if __name__ == "__main__":
    unittest.main()
