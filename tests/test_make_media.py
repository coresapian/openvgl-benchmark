"""README media must draw every point, lossless master first.

Skipped, not failed, where numpy or Pillow is unavailable. Run from
the repository root:

    python3 -m unittest discover -s tests -v
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image  # noqa: F401
except ImportError:
    np = None

if np is not None:
    spec = importlib.util.spec_from_file_location(
        "make_media",
        Path(__file__).resolve().parent.parent / "scripts" / "make_media.py")
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)


def _write_ply(path, n):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data = np.zeros(n, dtype=dt)
    data["x"] = np.arange(n)
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {n}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\n"
                 "property uchar blue\nend_header\n").encode())
        data.tofile(f)
    return data


@unittest.skipUnless(np is not None, "numpy/Pillow not installed here")
class MakeMediaTests(unittest.TestCase):
    def test_load_returns_every_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            _write_ply(path, 123456)
            pts, rgb = mm.load(path)
            self.assertEqual(len(pts), 123456)
            self.assertEqual(len(rgb), 123456)

    def test_load_refuses_a_truncated_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            data = _write_ply(path, 2000)
            blob = path.read_bytes()
            path.write_bytes(blob[:len(blob) - len(data.tobytes()) + 100])
            with self.assertRaises(ValueError):
                mm.load(path)

    def test_render_panel_draws_every_point(self):
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(50000, 3))
        rgb = rng.integers(0, 256, size=(50000, 3), dtype=np.uint8)
        centre, radius = mm.panel_geometry(pts)
        for az, el in [(0, 90), (37, 20), (180, 20)]:
            img, drawn = mm.render_panel(pts, rgb, az, el, 1280, 1066,
                                         centre, radius)
            self.assertEqual(drawn, len(pts))
            self.assertEqual(img.shape, (1066, 1280, 3))
        img, drawn = mm.render_panel(pts, rgb, 0, 90, 1280, 980,
                                     centre, radius, fit=True)
        self.assertEqual(drawn, len(pts))
        self.assertEqual(img.shape, (980, 1280, 3))

    def test_chart_is_native_size_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory-chart.png"
            mm.make_chart(path, (15629, 11757), (16.6, 11.6))
            with Image.open(path) as img:
                self.assertEqual(img.format, "PNG")
                self.assertEqual(img.size, (2560, 972))

    def test_no_subsample_or_lossy_master_in_source(self):
        src = (Path(__file__).resolve().parent.parent / "scripts"
               / "make_media.py").read_text()
        for banned in ("70000", "rng.choice", "duration=110",
                       'turntable.gif"'):
            self.assertNotIn(banned, src)
        self.assertIn("ffv1", src)
        self.assertIn("turntable.distribution.gif", src)
        self.assertIn("check_ply_body_size", src)
        self.assertGreaterEqual(mm.FPS, 30)
        self.assertEqual(mm.WIDTH, 2560)


if __name__ == "__main__":
    unittest.main()
