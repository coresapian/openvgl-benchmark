"""Tests that need the real heavy dependencies: torch and numpy.

These are skipped, not failed, on machines without the dependencies.
They exist so the weights_only behaviour is proven against a real
torch.load, not only a stub, and the umeyama guards and the PLY
full-load path are proven against real numpy. Run them in the
benchmark environment:

    python3 -m unittest discover -s tests -v
"""
import hashlib
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchlib

try:
    import torch
except ImportError:
    torch = None

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(torch is not None, "torch is not installed here")
class RealTorchTests(unittest.TestCase):
    def test_real_state_dict_round_trips_through_safe_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            torch.save({"w": torch.tensor([1.0, 2.0])}, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded = benchlib.load_checkpoint_safely(path, digest)
            self.assertTrue(torch.equal(loaded["w"], torch.tensor([1.0, 2.0])))

    def test_real_weights_only_rejects_a_pickle_payload(self):
        marker = Path(tempfile.mkdtemp()) / "pwned"

        class Evil:
            def __reduce__(self):
                import os

                return (os.system, (f"touch {marker}",))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evil.pt"
            torch.save(Evil(), path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            # The hash matches, so only weights_only can save us, and
            # with a real torch it does: the load raises and the
            # payload never runs.
            with self.assertRaises(Exception):
                benchlib.load_checkpoint_safely(path, digest)
            self.assertFalse(marker.exists())


@unittest.skipUnless(np is not None, "numpy is not installed here")
class CompareGuardTests(unittest.TestCase):
    def _import_compare(self):
        try:
            import compare
        except ImportError:
            self.skipTest("scipy is not installed here")
        return compare

    def test_umeyama_rejects_identical_points(self):
        compare = self._import_compare()
        pts = np.zeros((4, 3))
        with self.assertRaises(ValueError):
            compare.umeyama(pts, pts)

    def test_umeyama_rejects_nan(self):
        compare = self._import_compare()
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan, 1.0, 0.0]])
        with self.assertRaises(ValueError):
            compare.umeyama(pts, pts)

    def test_umeyama_accepts_a_real_alignment(self):
        compare = self._import_compare()
        src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        scale, _, _ = compare.umeyama(src, src * 2.0)
        self.assertAlmostEqual(scale, 2.0, places=6)

    def _write_ply(self, path, n):
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        ).encode()
        rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                 ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"] = np.arange(n, dtype=np.float32)
        path.write_bytes(header + rec.tobytes())

    def test_ply_load_exact_none_returns_every_point(self):
        compare = self._import_compare()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            n = 5000
            self._write_ply(path, n)
            pts = compare.load_ply_points(path, None, None)
            self.assertEqual(len(pts), n)
            self.assertEqual(pts[0, 0], 0.0)
            self.assertEqual(pts[-1, 0], float(n - 1))

    def test_ply_load_with_explicit_max_points_samples(self):
        # Sampling is the explicit diagnostic path only; the exact
        # default above loads every point.
        compare = self._import_compare()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            self._write_ply(path, 5000)
            pts = compare.load_ply_points(path, 100, np.random.default_rng(0))
            self.assertEqual(len(pts), 100)

    def test_make_media_load_uses_the_bounded_reader(self):
        # numpy is guaranteed by the class skip; Pillow is the only
        # other make_media dependency. Check it first, then import
        # make_media unguarded so an ImportError inside make_media
        # itself fails the test instead of being masked as a skip.
        try:
            import PIL.Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is not installed here")
        import make_media
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            n = 2000
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {n}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "end_header\n"
            ).encode()
            rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("r", "u1"), ("g", "u1"), ("b", "u1")])
            rec["x"] = np.arange(n, dtype=np.float32)
            path.write_bytes(header + rec.tobytes())
            pts, rgb = make_media.load(path)
            self.assertEqual(len(pts), n)
            self.assertEqual(rgb.shape, (n, 3))

    def test_zero_vertex_ply_is_a_clean_refusal(self):
        compare = self._import_compare()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.ply"
            path.write_bytes(
                b"ply\nformat binary_little_endian 1.0\n"
                b"element vertex 0\nproperty float x\nend_header\n"
            )
            with self.assertRaises(ValueError):
                compare.load_ply_points(path, 100, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
