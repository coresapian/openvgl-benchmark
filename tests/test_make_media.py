import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "make_media", Path(__file__).resolve().parent.parent / "scripts" / "make_media.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)


def test_load_returns_every_point(tmp_path):
    n = 123456
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data = np.zeros(n, dtype=dt)
    data["x"] = np.arange(n)
    p = tmp_path / "scene.ply"
    with open(p, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\n"
                 "property uchar blue\nend_header\n").encode())
        data.tofile(f)
    pts, rgb = mm.load(p)
    assert len(pts) == n and len(rgb) == n


def test_render_panel_draws_every_point():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(50000, 3))
    rgb = rng.integers(0, 256, size=(50000, 3), dtype=np.uint8)
    centre, radius = mm.panel_geometry(pts)
    for az, el in [(0, 90), (37, 20), (180, 20)]:
        img, drawn = mm.render_panel(pts, rgb, az, el, 1280, 1066,
                                     centre, radius)
        assert drawn == len(pts)
        assert img.shape == (1066, 1280, 3)


def test_no_subsample_or_lossy_master_in_source():
    src = (Path(__file__).resolve().parent.parent / "scripts"
           / "make_media.py").read_text()
    for banned in ("70000", "rng.choice", "duration=110", "turntable.gif\""):
        assert banned not in src, banned
    assert "ffv1" in src and "turntable.distribution.gif" in src
    assert mm.FPS >= 30 and mm.WIDTH == 2560
