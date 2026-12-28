"""Run OpenVGL inference on one scene and save prediction + PLY + timing.

Uses the upstream OpenVGL code (cloned under ../upstream on the run host)
without modifying it. Saves:
  <out>/prediction.npz   depth, intrinsics, camera_to_world, confidence
  <out>/scene.ply        colored point cloud, upstream default filtering
  <out>/summary.json     timings, shapes, point count, depth stats
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

UPSTREAM = Path(__file__).resolve().parent.parent / "upstream"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import (  # noqa: E402
    OPENVGL_UPSTREAM_COMMIT,
    check_range,
    clean_upstream_caches,
    verify_openvgl_weights,
    verify_upstream_pin,
)

# The upstream code is executed, so it is verified before any of it is
# imported: pinned commit, clean tree, pinned weight hashes. Bytecode
# caches are deleted first (a crafted cache can shadow its source),
# and this process writes no new ones.
sys.dont_write_bytecode = True
clean_upstream_caches(UPSTREAM)
verify_upstream_pin(UPSTREAM)
sys.path.insert(0, str(UPSTREAM))

from infer import load_images, reconstruct  # noqa: E402
from openvgl.pointcloud import save_ply  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--long-side", type=int, default=518)
    ap.add_argument("--confidence", type=float, default=0.5)
    args = ap.parse_args()
    check_range("long-side", args.long_side, 64, 4096)
    check_range("confidence", args.confidence, 0.0, 1.0)
    weight_hashes = verify_openvgl_weights(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    images = load_images(args.images, args.long_side)
    t_load = time.time() - t0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    prediction = reconstruct(images, args.weights, torch.device("cuda"))
    t_infer = time.time() - t1
    peak_alloc = (
        torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
    )

    np.savez_compressed(args.out / "prediction.npz", **prediction)
    count = save_ply(
        args.out / "scene.ply",
        images,
        **prediction,
        threshold=args.confidence,
        filter_edges=False,
    )
    depth = prediction["depth"]
    summary = {
        "model": "OpenVGL",
        "upstream_commit": OPENVGL_UPSTREAM_COMMIT,
        "weights": args.weights.name,
        "weights_sha256": weight_hashes,
        "n_images": int(images.shape[0]),
        "image_shape_hwc": list(images.shape[1:]),
        "long_side": args.long_side,
        "load_seconds": round(t_load, 3),
        "model_load_and_inference_seconds": round(t_infer, 3),
        "torch_peak_memory_allocated_mib": round(peak_alloc, 1),
        "ply_points_confidence_filtered": int(count),
        "confidence_threshold": args.confidence,
        "depth_median": float(np.median(depth)),
        "depth_p05": float(np.percentile(depth, 5)),
        "depth_p95": float(np.percentile(depth, 95)),
        "camera_centers": prediction["camera_to_world"][:, :3, 3].tolist(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
