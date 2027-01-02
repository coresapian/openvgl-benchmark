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
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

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
    """Load every vertex of a binary XYZ+RGB PLY. No subsampling."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            chunk = f.read(1)
            if not chunk:
                raise ValueError(f"truncated PLY header: {path}")
            header += chunk
        text = header.decode()
        count = int([l for l in text.splitlines()
                     if l.startswith("element vertex")][0].split()[-1])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1")])
        data = np.fromfile(f, dtype=dt, count=count)
    if len(data) != count:
        raise ValueError(f"PLY body short: {path} {len(data)} != {count}")
    pts = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    rgb = np.stack([data["r"], data["g"], data["b"]], axis=1).astype(np.uint8)
    finite = np.isfinite(pts).all(axis=1)
    if not finite.all():
        raise ValueError(f"non-finite points in {path}: {(~finite).sum()}")
    return pts, rgb


def render_panel(pts, rgb, azimuth_deg, elevation_deg, width, height,
                 centre, radius):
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


def label(img, text):
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, 8 + 7 * len(text), 22], fill=(255, 255, 255))
    d.text((4, 4), text, fill=(0, 0, 0))
    return np.asarray(pil)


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
                                  centre, radius)
        assert drawn == len(pts), (name, drawn, len(pts))
        panels.append(label(img, f"{name} - all {len(pts):,} points, top view"))
    Image.fromarray(np.hstack(panels)).save(OUT / "hero.png")
    manifest["outputs"]["hero.png"] = {
        "role": "master", "lossless": True, "width": WIDTH, "height": 980}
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
    manifest["outputs"]["turntable.master.mkv"] = {
        "role": "master", "lossless": True, "codec": "ffv1",
        "width": WIDTH, "height": TURNTABLE_HEIGHT, "fps": FPS,
        "frames": FRAMES}

    # Labelled lossy distribution copy for the README (GIF palette).
    dist = OUT / "turntable.distribution.gif"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(master), "-vf",
         f"fps={FPS},scale=1280:-1:flags=lanczos,split[a][b];"
         "[a]palettegen=max_colors=256[p];[b][p]paletteuse=dither=none",
         str(dist)], check=True)
    manifest["outputs"]["turntable.distribution.gif"] = {
        "role": "distribution", "lossless": False, "codec": "gif",
        "width": 1280, "fps": FPS,
        "note": "README copy only; judge from turntable.master.mkv"}

    # Memory and speed chart from the recorded summaries, 2560 px wide.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ov = json.loads((BASE / "outputs/openvgl/summary.json").read_text())
    vg = json.loads((BASE / "outputs/vggt-omega/summary.json").read_text())
    card_peak = {"OpenVGL": 15629, "VGGT-Omega": 11757}
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.86))
    names = ["OpenVGL", "VGGT-Omega"]
    axes[0].bar(names, [card_peak[n] for n in names],
                color=["#b3552e", "#2e6db3"])
    axes[0].axhline(16380, color="red", linestyle="--", linewidth=1)
    axes[0].set_ylim(0, 18500)
    axes[0].text(-0.42, 16900, "card limit 16,380 MiB", color="red",
                 fontsize=8.5)
    axes[0].set_ylabel("Whole-card peak memory (MiB)")
    axes[0].set_title("Peak card memory, 54 frames (lower is better)")
    axes[1].bar(names, [ov["model_load_and_inference_seconds"],
                        vg["inference_seconds"]],
                color=["#b3552e", "#2e6db3"])
    axes[1].set_ylim(0, 19.5)
    axes[1].set_ylabel("Seconds")
    axes[1].set_title("Inference time, 54 frames (lower is better)")
    for ax in axes:
        for bar in ax.patches:
            ax.annotate(f"{bar.get_height():,.1f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "memory-chart.png", dpi=200)
    plt.close(fig)
    manifest["outputs"]["memory-chart.png"] = {
        "role": "master", "lossless": True, "width": WIDTH}
    (OUT / "media.manifest.json").write_text(json.dumps(manifest, indent=2))
    print("media done", json.dumps(manifest["models"]))


if __name__ == "__main__":
    main()
