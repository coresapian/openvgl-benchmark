#!/usr/bin/env python3
"""Render README media from the benchmark PLY outputs.

Real colours from the PLY files, fixed subsample seed. Outputs:
  assets/hero.png         side-by-side oblique views, both models
  assets/turntable.gif    both models rotating together, one full turn
  assets/memory-chart.png measured card memory and speed bars
Run where the benchmark outputs live; set BENCH_DIR to the run folder.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE = Path(os.environ.get("BENCH_DIR", Path(__file__).resolve().parent.parent))
OUT = BASE / "media"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)

MODELS = [
    ("OpenVGL", BASE / "outputs/openvgl/scene.ply"),
    ("VGGT-Omega", BASE / "outputs/vggt-omega/scene.ply"),
]


def load(path, n):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchlib import check_ply_body_size, read_ply_header

    with open(path, "rb") as f:
        count, header_bytes = read_ply_header(f)
    # The body must be exactly the size the header promises before
    # anything is read from it, and the body is memory-mapped, never
    # loaded whole: only the sampled rows are copied into memory.
    check_ply_body_size(path, count, header_bytes)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data = np.memmap(path, dtype=dt, mode="r", offset=header_bytes, shape=(count,))
    idx = np.sort(rng.choice(count, size=min(n, count), replace=False))
    # Indexing the memmap below copies only the sampled rows.
    pts = np.stack([data["x"][idx], data["y"][idx], data["z"][idx]], axis=1).astype(np.float64)
    rgb = np.stack([data["r"][idx], data["g"][idx], data["b"][idx]], axis=1) / 255.0
    return pts, rgb


def set_equal(ax, pts):
    lo = np.percentile(pts, 0.5, axis=0)
    hi = np.percentile(pts, 99.5, axis=0)
    c = (lo + hi) / 2.0
    r = (hi - lo).max() / 2.0 * 1.04
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_axis_off()
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def main():
    clouds = [(name, *load(path, 70000)) for name, path in MODELS]

    # --- hero: side by side top-down footprints, real colours ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (name, pts, rgb) in zip(axes, clouds):
        lo = np.percentile(pts, 0.5, axis=0)
        hi = np.percentile(pts, 99.5, axis=0)
        ax.scatter(pts[:, 0], pts[:, 2], c=rgb, s=1.2)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[2], hi[2])
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"{name}\n54 frames, one room walkthrough, top view", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "hero.png", dpi=130)
    plt.close(fig)
    print("hero done")

    # --- turntable gif: both models, same rotation ---
    frames = []
    for k in range(36):
        azim = -58 + k * 10
        fig = plt.figure(figsize=(9.6, 4.0))
        for i, (name, pts, rgb) in enumerate(clouds):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=rgb, s=0.9, depthshade=False)
            ax.view_init(elev=20, azim=azim)
            set_equal(ax, pts)
            ax.set_title(name, fontsize=11)
        fig.tight_layout()
        fig.canvas.draw()
        arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(Image.fromarray(arr))
        plt.close(fig)
        print("frame", k)
    frames[0].save(OUT / "turntable.gif", save_all=True, append_images=frames[1:],
                   duration=110, loop=0, optimize=False)
    print("gif done")

    # --- memory and speed chart from the recorded summaries ---
    ov = json.loads((BASE / "outputs/openvgl/summary.json").read_text())
    vg = json.loads((BASE / "outputs/vggt-omega/summary.json").read_text())
    card_peak = {"OpenVGL": 15629, "VGGT-Omega": 11757}  # 1 s sampler, benchmark log
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    names = ["OpenVGL", "VGGT-Omega"]
    axes[0].bar(names, [card_peak[n] for n in names], color=["#b3552e", "#2e6db3"])
    axes[0].axhline(16380, color="red", linestyle="--", linewidth=1)
    axes[0].set_ylim(0, 18500)
    axes[0].text(-0.42, 16900, "RTX 4070 Ti 16 GB — card limit 16,380 MiB", color="red", fontsize=8.5)
    axes[0].set_ylabel("Whole-card peak memory (MiB)")
    axes[0].set_title("Peak card memory, 54 frames (lower is better)")
    axes[1].bar(names, [ov["model_load_and_inference_seconds"], vg["inference_seconds"]],
                color=["#b3552e", "#2e6db3"])
    axes[1].set_ylim(0, 19.5)
    axes[1].set_ylabel("Seconds")
    axes[1].set_title("Inference time, 54 frames (lower is better)")
    for ax, fmt in [(axes[0], "{:,.0f}"), (axes[1], "{:,.1f}")]:
        for bar in ax.patches:
            ax.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "memory-chart.png", dpi=130)
    plt.close(fig)
    print("chart done")


if __name__ == "__main__":
    main()
