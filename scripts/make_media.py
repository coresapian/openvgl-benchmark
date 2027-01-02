#!/usr/bin/env python3
"""Render README media from the benchmark PLY outputs at full quality.

Every point in each PLY is drawn. There is no subsample, stride, cap, or
percentile crop anywhere in this script: source count equals drawn count,
asserted per render and recorded in the manifest.

Outputs (in $BENCH_DIR/media, default beside this repository):
  hero.png                    2560 px wide lossless PNG, both models, top view
  turntable.master.mkv        2560x1066, 30 fps, FFV1 mathematically lossless
  turntable.distribution.gif  labelled lossy distribution copy for the README
  memory-chart.png            2560 px wide lossless PNG
  media.manifest.json         counts, settings, master/distribution roles
Run where the benchmark outputs live; set BENCH_DIR to the run folder.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(os.environ.get("BENCH_DIR", Path(__file__).resolve().parent.parent))
OUT = BASE / "media"
WIDTH = 2560
TURNTABLE_HEIGHT = 1066
FPS = 30
FRAMES = 360  # one degree per frame, one full turn in 12 s

MODELS = [
    ("OpenVGL", BASE / "outputs/openvgl/scene.ply"),
    ("VGGT-Omega", BASE / "outputs/vggt-omega/scene.ply"),
]


def load(path):
    """Load every vertex of a binary XYZ+RGB PLY. No subsampling.

    The bounded reader from benchlib still applies: header size and
    vertex count are capped and the body must be exactly the size the
    header promises before any point is read.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchlib import check_ply_body_size, read_ply_header

    with open(path, "rb") as f:
        count, header_bytes = read_ply_header(f)
    check_ply_body_size(path, count, header_bytes)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data = np.memmap(path, dtype=dt, mode="r", offset=header_bytes,
                     shape=(count,))
    pts = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    rgb = np.stack([data["r"], data["g"], data["b"]], axis=1).astype(np.uint8)
    finite = np.isfinite(pts).all(axis=1)
    if not finite.all():
        raise ValueError(f"non-finite points in {path}: {(~finite).sum()}")
    return pts, rgb


def file_record(path, **fields):
    """Manifest entry with the file size and SHA-256 of what was written."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return {**fields, "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def render_panel(pts, rgb, azimuth_deg, elevation_deg, width, height,
                 centre, radius, fit=False):
    """Orthographic depth-buffered splat of every point, one pixel each.

    Returns (image uint8 HxWx3, drawn_count). Painter order by depth so the
    nearest point wins each pixel; no point is dropped before rasterizing.
    """
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    p = pts - centre
    # rotate about Y (azimuth), then about X (elevation)
    ca, sa = np.cos(az), np.sin(az)
    x = ca * p[:, 0] + sa * p[:, 2]
    z = -sa * p[:, 0] + ca * p[:, 2]
    y = p[:, 1]
    ce, se = np.cos(el), np.sin(el)
    y2 = ce * y - se * z
    depth = se * y + ce * z
    scale = 0.48 * min(width, height) / radius
    if fit:
        # Still image only: fill the panel from the projected extents.
        # Every point still lands inside; the turntable keeps the fixed
        # sphere scale above so its framing never pulses between frames.
        scale = min(0.48 * width / np.abs(x).max(),
                    0.48 * height / np.abs(y2).max())
    u = np.rint(width / 2 + x * scale).astype(np.int64)
    v = np.rint(height / 2 + y2 * scale).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    drawn = int(inside.sum())
    order = np.argsort(depth[inside], kind="stable")  # far first
    idx = (v[inside] * width + u[inside])[order]
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    img.reshape(-1, 3)[idx] = rgb[inside][order]
    return img, drawn


def panel_geometry(pts):
    centre = np.median(pts, axis=0)
    radius = float(np.linalg.norm(pts - centre, axis=1).max())
    return centre, radius



def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label(img, text):
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    font = _font(28)
    box = d.textbbox((0, 0), text, font=font)
    d.rectangle([0, 0, box[2] + 16, box[3] + 16], fill=(255, 255, 255))
    d.text((8, 8), text, fill=(0, 0, 0), font=font)
    return np.asarray(pil)

def make_chart(path, memory_mib, seconds):
    """2560x972 lossless PNG bar chart, drawn directly with Pillow.

    memory_mib and seconds are (OpenVGL, VGGT-Omega) pairs. No
    matplotlib: the recorded environment pairs a matplotlib that
    predates NumPy 2 with NumPy 2, and its layout code crashes.
    """
    width, height = WIDTH, 972
    img = Image.new("RGB", (width, height), (247, 238, 220))
    d = ImageDraw.Draw(img)
    title_f, label_f, value_f = _font(40), _font(34), _font(38)
    panels = [
        ("Peak card memory, 54 frames (lower is better)",
         "Whole-card peak memory (MiB)", memory_mib, 18500, "{:,.0f}",
         (16380, "card limit 16,380 MiB")),
        ("Inference time, 54 frames (lower is better)",
         "Seconds", seconds, 19.5, "{:,.1f}", None),
    ]
    # Brand bible v1.1 Paper tokens: Deep Rust and Muted on
    # Warm Paper. Value labels are Warm Paper (8.15:1 and
    # 5.93:1); the limit line is Signal, signal only.
    colours = [(123, 46, 5), (117, 84, 51)]
    names = ["OpenVGL", "VGGT-Omega"]
    for i, (title, ylabel, values, ymax, fmt, limit) in enumerate(panels):
        x0 = 90 + i * (width // 2)
        x1 = x0 + width // 2 - 180
        top, bottom = 150, height - 150
        d.text(((x0 + x1) // 2, 55), title, fill=(57, 34, 15),
               font=title_f, anchor="ma")
        d.text((x0, 105), ylabel, fill=(117, 84, 51), font=label_f)
        d.line([x0, bottom, x1, bottom], fill=(57, 34, 15), width=3)
        d.line([x0, top, x0, bottom], fill=(57, 34, 15), width=3)
        if limit is not None:
            ly = bottom - (bottom - top) * limit[0] / ymax
            for x in range(x0, x1, 28):
                d.line([x, ly, min(x + 16, x1), ly], fill=(201, 75, 50),
                       width=3)
            d.text((x0 + 8, ly - 48), limit[1], fill=(201, 75, 50),
                   font=label_f)
        slot = (x1 - x0) // 2
        for j, (name, value) in enumerate(zip(names, values)):
            bx0 = x0 + j * slot + slot // 4
            bx1 = x0 + (j + 1) * slot - slot // 4
            by = bottom - (bottom - top) * value / ymax
            d.rectangle([bx0, by, bx1, bottom], fill=colours[j])
            d.text(((bx0 + bx1) // 2, by + 16), fmt.format(value),
                   fill=(247, 238, 220), font=value_f, anchor="ma")
            d.text(((bx0 + bx1) // 2, bottom + 18), name,
                   fill=(57, 34, 15), font=label_f, anchor="ma")
    img.save(path)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    clouds = []
    for name, path in MODELS:
        pts, rgb = load(path)
        centre, radius = panel_geometry(pts)
        clouds.append((name, pts, rgb, centre, radius))
        print(f"{name}: {len(pts)} points, all drawn")

    manifest = {"representation": "point cloud", "models": {}, "outputs": {}}
    for name, pts, rgb, centre, radius in clouds:
        manifest["models"][name] = {"source_points": int(len(pts)),
                                    "drawn_points": int(len(pts))}

    # Hero: top view (elevation 90), 2560 px wide lossless PNG.
    panels = []
    for name, pts, rgb, centre, radius in clouds:
        img, drawn = render_panel(pts, rgb, 0, 90, WIDTH // 2, 980,
                                  centre, radius, fit=True)
        assert drawn == len(pts), (name, drawn, len(pts))
        panels.append(label(img, f"{name} - all {len(pts):,} points, top view"))
    Image.fromarray(np.hstack(panels)).save(OUT / "hero.png")
    manifest["outputs"]["hero.png"] = file_record(
        OUT / "hero.png", role="master", lossless=True, codec="png",
        width=WIDTH, height=980)
    print("hero done")

    # Turntable master: FFV1 lossless, 30 fps, every point every frame.
    master = OUT / "turntable.master.mkv"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{TURNTABLE_HEIGHT}", "-r", str(FPS), "-i", "-",
         "-c:v", "ffv1", "-level", "3", "-pix_fmt", "gbrp",
         "-slices", "24", "-slicecrc", "1", str(master)],
        stdin=subprocess.PIPE)
    for k in range(FRAMES):
        panels = []
        for name, pts, rgb, centre, radius in clouds:
            img, drawn = render_panel(pts, rgb, k, 20, WIDTH // 2,
                                      TURNTABLE_HEIGHT, centre, radius)
            assert drawn == len(pts), (name, k, drawn, len(pts))
            panels.append(label(img, f"{name} - all {len(pts):,} points"))
        proc.stdin.write(np.hstack(panels).tobytes())
        if k % 30 == 0:
            print("frame", k)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("FFV1 master encode failed")
    manifest["outputs"]["turntable.master.mkv"] = file_record(
        master, role="master", lossless=True, codec="ffv1",
        width=WIDTH, height=TURNTABLE_HEIGHT, fps=FPS, frames=FRAMES)

    # Labelled lossy distribution copy for the README (GIF palette).
    dist = OUT / "turntable.distribution.gif"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(master), "-vf",
         f"fps={FPS},scale=1280:-1:flags=lanczos,split[a][b];"
         "[a]palettegen=max_colors=256[p];[b][p]paletteuse=dither=none",
         str(dist)], check=True)
    manifest["outputs"]["turntable.distribution.gif"] = file_record(
        dist, role="distribution", lossless=False, codec="gif",
        width=1280, height=round(TURNTABLE_HEIGHT / 2), fps=FPS,
        frames=FRAMES,
        settings="scale=1280 lanczos, palettegen max_colors=256, "
                 "paletteuse dither=none, from turntable.master.mkv",
        note="README copy only; judge from turntable.master.mkv")

    # Memory and speed chart from the recorded summaries, 2560 px wide.
    ov = json.loads((BASE / "outputs/openvgl/summary.json").read_text())
    vg = json.loads((BASE / "outputs/vggt-omega/summary.json").read_text())
    # Whole-card peaks from the 1 s sampler in the benchmark log.
    make_chart(OUT / "memory-chart.png", (15629, 11757),
               (ov["model_load_and_inference_seconds"],
                vg["inference_seconds"]))
    manifest["outputs"]["memory-chart.png"] = file_record(
        OUT / "memory-chart.png", role="master", lossless=True,
        codec="png", width=WIDTH, height=972)
    (OUT / "media.manifest.json").write_text(json.dumps(manifest, indent=2))
    print("media done", json.dumps(manifest["models"]))


if __name__ == "__main__":
    main()
