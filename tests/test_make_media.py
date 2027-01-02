"""README media must draw every point, lossless master first.

Skipped, not failed, where numpy or Pillow is unavailable. Run from
the repository root:

    python3 -m unittest discover -s tests -v
"""
import hashlib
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


def _write_ply(path, n, points=None, colors=None, header_lines=None):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data = np.zeros(n, dtype=dt)
    if points is None:
        data["x"] = np.arange(n)
    else:
        data["x"], data["y"], data["z"] = np.asarray(points).T
    if colors is not None:
        data["r"], data["g"], data["b"] = np.asarray(colors).T
    if header_lines is None:
        header_lines = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
    with open(path, "wb") as f:
        f.write(("\n".join(header_lines) + "\n").encode())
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

    def test_load_values_colors_and_float32(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            _write_ply(path, 2,
                       points=[[1.5, -2.5, 3.25], [0, 0, 0]],
                       colors=[[255, 0, 0], [0, 128, 255]])
            pts, rgb = mm.load(path)
            self.assertEqual(pts.dtype, np.float32)
            np.testing.assert_array_equal(
                pts, np.array([[1.5, -2.5, 3.25], [0, 0, 0]],
                              dtype=np.float32))
            np.testing.assert_array_equal(
                rgb, np.array([[255, 0, 0], [0, 128, 255]],
                              dtype=np.uint8))

    def test_load_refuses_a_truncated_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            data = _write_ply(path, 2000)
            blob = path.read_bytes()
            path.write_bytes(blob[:len(blob) - len(data.tobytes()) + 100])
            with self.assertRaises(ValueError):
                mm.load(path)

    def test_load_refuses_non_finite_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            _write_ply(path, 2, points=[[0, 0, 0], [np.nan, 0, 0]])
            with self.assertRaises(ValueError):
                mm.load(path)

    def test_load_refuses_property_mismatch(self):
        base = ["ply", "format binary_little_endian 1.0",
                "element vertex 1", "property float x",
                "property float y", "property float z",
                "property uchar red", "property uchar green",
                "property uchar blue", "end_header"]
        variants = []
        swapped = list(base)
        swapped[3], swapped[4] = swapped[4], swapped[3]
        variants.append(swapped)
        renamed = list(base)
        renamed[6] = "property uchar r"
        variants.append(renamed)
        retyped = list(base)
        retyped[3] = "property double x"
        variants.append(retyped)
        wrong_format = list(base)
        wrong_format[1] = "format ascii 1.0"
        variants.append(wrong_format)
        extra = list(base)
        extra.insert(9, "property uchar alpha")
        variants.append(extra)
        with tempfile.TemporaryDirectory() as tmp:
            for i, lines in enumerate(variants):
                path = Path(tmp) / f"scene{i}.ply"
                _write_ply(path, 1, header_lines=lines)
                with self.assertRaises(ValueError, msg=str(lines)):
                    mm.load(path)

    def test_render_panel_draws_every_point(self):
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(50000, 3))
        rgb = rng.integers(0, 256, size=(50000, 3), dtype=np.uint8)
        center, radius = mm.panel_geometry(pts)
        for az, el in [(0, 90), (37, 20), (180, 20)]:
            img, drawn = mm.render_panel(pts, rgb, az, el, 1280, 1066,
                                         center, radius)
            self.assertEqual(drawn, len(pts))
            self.assertEqual(img.shape, (1066, 1280, 3))
        img, drawn = mm.render_panel(pts, rgb, 0, 90, 1280, 980,
                                     center, radius, fit=True)
        self.assertEqual(drawn, len(pts))
        self.assertEqual(img.shape, (980, 1280, 3))

    def test_orientation_positive_y_is_up(self):
        pts = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]],
                       dtype=np.float32)
        rgb = np.array([[255, 0, 0], [0, 0, 255], [0, 255, 0],
                        [255, 255, 0]], dtype=np.uint8)
        img, drawn = mm.render_panel(pts, rgb, 0, 0, 101, 101,
                                     np.zeros(3, dtype=np.float32), 1.0)
        self.assertEqual(drawn, 4)
        red_rows = np.argwhere((img == [255, 0, 0]).all(axis=2))[:, 0]
        blue_rows = np.argwhere((img == [0, 0, 255]).all(axis=2))[:, 0]
        self.assertLess(red_rows[0], 50)
        self.assertGreater(blue_rows[0], 50)

    def test_near_point_wins_overlapping_pixel(self):
        # Elevation 20: points on the depth axis project to the same
        # center pixel; the one toward the viewer (largest depth) wins.
        el = np.deg2rad(20)
        near = [0, np.sin(el), np.cos(el)]
        far = [0, -np.sin(el), -np.cos(el)]
        pts = np.array([far, near], dtype=np.float32)
        rgb = np.array([[0, 0, 255], [255, 0, 0]], dtype=np.uint8)
        img, drawn = mm.render_panel(pts, rgb, 0, 20, 100, 100,
                                     np.zeros(3, dtype=np.float32), 1.0)
        self.assertEqual(drawn, 2)
        np.testing.assert_array_equal(img[50, 50], [255, 0, 0])
        # Top view: depth is +y, so the highest point wins.
        pts = np.array([[0, -1, 0], [0, 1, 0]], dtype=np.float32)
        img, drawn = mm.render_panel(pts, rgb, 0, 90, 100, 100,
                                     np.zeros(3, dtype=np.float32), 1.0)
        self.assertEqual(drawn, 2)
        np.testing.assert_array_equal(img[50, 50], [255, 0, 0])

    def test_label_band_adds_height_without_occluding(self):
        img = np.full((980, 1280, 3), 255, dtype=np.uint8)
        img[0, 0] = [255, 0, 0]
        labeled = mm.label(img, "Model - all 1 points, top view")
        self.assertEqual(labeled.shape, (980 + 56, 1280, 3))
        self.assertEqual(mm.LABEL_BAND, 56)
        self.assertEqual(mm.HERO_HEIGHT, 1036)
        self.assertEqual(mm.TURNTABLE_HEIGHT, 1122)
        np.testing.assert_array_equal(
            labeled[mm.LABEL_BAND, 0], [255, 0, 0])
        np.testing.assert_array_equal(labeled[0, 0], [255, 255, 255])

    def test_degenerate_geometry_raises(self):
        with self.assertRaises(ValueError):
            mm.panel_geometry(np.empty((0, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            mm.panel_geometry(
                np.array([[0, 0, np.inf]], dtype=np.float32))
        with self.assertRaises(ValueError):
            mm.panel_geometry(np.zeros((3, 3), dtype=np.float32))
        # Fit with a zero projected extent raises.
        pts = np.array([[0, 0, 1], [0, 0, -1]], dtype=np.float32)
        rgb = np.zeros((2, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            mm.render_panel(pts, rgb, 0, 90, 100, 100,
                            np.zeros(3, dtype=np.float32), 1.0,
                            fit=True)
        # Shape validation.
        with self.assertRaises(ValueError):
            mm.render_panel(pts, np.zeros((3, 3), dtype=np.uint8),
                            0, 0, 100, 100,
                            np.zeros(3, dtype=np.float32), 1.0)
        with self.assertRaises(ValueError):
            mm.render_panel(np.empty((0, 3), dtype=np.float32),
                            np.empty((0, 3), dtype=np.uint8),
                            0, 0, 100, 100,
                            np.zeros(3, dtype=np.float32), 1.0)
        with self.assertRaises(ValueError):
            mm.render_panel(pts, rgb, 0, 0, 100, 100,
                            np.zeros(3, dtype=np.float32), 0.0)

    def test_chart_is_native_size_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory-chart.png"
            mm.make_chart(path, (15629, 11757), (16.61, 29.288),
                          (15.511, 11.619))
            with Image.open(path) as img:
                self.assertEqual(img.format, "PNG")
                self.assertEqual(img.size, (2560, 972))

    def test_chart_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory-chart.png"
            for memory, seconds in [
                    ((15629,), (16.61, 29.288)),
                    ((15629, 11757, 1), (16.61, 29.288)),
                    ((15629, np.nan), (16.61, 29.288)),
                    ((-1, 11757), (16.61, 29.288)),
                    ((18501, 11757), (16.61, 29.288)),
                    ((15629, 11757), (16.61,)),
                    ((15629, 11757), (16.61, np.inf)),
                    ((15629, 11757), (-0.1, 29.288)),
                    ((15629, 11757), (16.61, 35.1))]:
                with self.assertRaises(ValueError,
                                       msg=f"{memory} {seconds}"):
                    mm.make_chart(path, memory, seconds)

    def test_chart_values_from_summaries_and_logs(self):
        seconds, inference = mm.chart_seconds(
            {"load_seconds": 1.099,
             "model_load_and_inference_seconds": 16.61},
            {"model_load_seconds": 17.669, "inference_seconds": 11.619})
        self.assertAlmostEqual(seconds[0], 16.61)
        self.assertAlmostEqual(seconds[1], 29.288)
        self.assertAlmostEqual(inference[0], 15.511)
        self.assertAlmostEqual(inference[1], 11.619)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "openvgl-vram.csv"
            log.write_text("timestamp,used_mib\n"
                           "2027-01-02T00:00:00,100\n"
                           "2027-01-02T00:00:01,15629\n"
                           "2027-01-02T00:00:02,12000\n")
            self.assertEqual(mm.read_vram_peak(log), 15629)

    def test_distribution_gif_constants(self):
        self.assertEqual(mm.FPS, 30)
        self.assertEqual(mm.FRAMES, 360)
        self.assertEqual(mm.DIST_FPS, 25)
        self.assertEqual(mm.DIST_FRAMES, 300)
        self.assertEqual(mm.DIST_WIDTH, 1280)
        self.assertEqual(mm.DIST_HEIGHT, 561)

    def test_file_record_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blob.bin"
            blob = b"every point, lossless master first\n" * 100
            path.write_bytes(blob)
            record = mm.file_record(path, role="master")
            self.assertEqual(record["role"], "master")
            self.assertEqual(record["bytes"], len(blob))
            self.assertEqual(record["sha256"],
                             hashlib.sha256(blob).hexdigest())

    def test_banner_entry_records_tracked_artwork(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "readme-banner.png"
            self.assertIsNone(mm.banner_entry(missing))
            Image.new("RGB", (2560, 800), (9, 7, 4)).save(missing)
            entry = mm.banner_entry(missing)
            self.assertEqual(entry["role"], "master")
            self.assertTrue(entry["lossless"])
            self.assertEqual(entry["codec"], "png")
            self.assertEqual((entry["width"], entry["height"]),
                             (2560, 800))
            self.assertEqual(entry["tracked_path"],
                             "assets/readme-banner.png")
            self.assertTrue(entry["committed"])
            self.assertEqual(entry["bytes"], missing.stat().st_size)
            self.assertEqual(
                entry["sha256"],
                hashlib.sha256(missing.read_bytes()).hexdigest())

    def test_no_subsample_or_lossy_master_in_source(self):
        src = (Path(__file__).resolve().parent.parent / "scripts"
               / "make_media.py").read_text()
        for banned in ("70000", "rng.choice", "duration=110",
                       'turntable.gif"', "labelled", "colours",
                       "assert drawn"):
            self.assertNotIn(banned, src)
        self.assertIn("ffv1", src)
        self.assertIn("turntable.distribution.gif", src)
        self.assertIn("check_ply_body_size", src)
        self.assertGreaterEqual(mm.FPS, 30)
        self.assertEqual(mm.WIDTH, 2560)


class TrackedAssetsManifestTests(unittest.TestCase):
    """Committed media must match the manifest, byte for byte."""

    def test_committed_outputs_match_manifest(self):
        import json
        root = Path(__file__).resolve().parent.parent
        manifest = json.loads(
            (root / "assets/media.manifest.json").read_text())
        committed = {name: rec for name, rec in manifest["outputs"].items()
                     if rec.get("committed")}
        self.assertGreaterEqual(len(committed), 5)
        for name, rec in committed.items():
            path = root / rec["tracked_path"]
            self.assertTrue(path.is_file(), f"{name} missing at {path}")
            self.assertEqual(path.stat().st_size, rec["bytes"], name)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, rec["sha256"], name)
            if rec["codec"] == "png":
                with Image.open(path) as img:
                    self.assertEqual(img.size, (rec["width"], rec["height"]),
                                     name)
        master = manifest["outputs"]["turntable.master.mkv"]
        self.assertFalse(master["committed"])
        self.assertEqual(master["codec"], "ffv1")
        self.assertTrue(master["lossless"])


if __name__ == "__main__":
    unittest.main()
