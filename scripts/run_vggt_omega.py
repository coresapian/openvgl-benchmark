"""Run VGGT-Omega alone on one scene, mirroring a previously validated
VGGT-Omega pipeline stage exactly (same checkpoint, same 512
resolution, same preprocessing), and save prediction + PLY + timing.

Saves:
  <out>/scene.npz     depth, conf, extrinsics, intrinsics, world_points
  <out>/scene.ply     world points with depth_conf >= --conf-threshold
  <out>/summary.json  timings, shapes, point count, depth stats
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import (  # noqa: E402
    VGGT_FILENAME,
    VGGT_REPO,
    VGGT_REVISION,
    VGGT_SHA256,
    check_range,
    load_checkpoint_safely,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf-threshold", type=float, default=1.0)
    args = ap.parse_args()
    check_range("conf-threshold", args.conf_threshold, 0.0, 1000.0)
    args.out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    paths = [str(p) for p in sorted(args.images.glob("frame_*.jpg"))]
    if len(paths) < 2:
        raise ValueError(f"need at least 2 frame_*.jpg images, found {len(paths)}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = VGGTOmega().to("cuda").eval()
    # Pinned revision, offline by default: the checkpoint must already
    # be in the local Hugging Face cache unless HF_HUB_OFFLINE=0 is set
    # explicitly for a first download. The downloaded file is verified
    # against the pinned SHA-256 and loaded with weights_only=True, so
    # a compromised checkpoint cannot execute pickle code.
    ckpt = hf_hub_download(
        VGGT_REPO,
        VGGT_FILENAME,
        revision=VGGT_REVISION,
        local_files_only=os.environ.get("HF_HUB_OFFLINE", "1") != "0",
    )
    model.load_state_dict(load_checkpoint_safely(ckpt, VGGT_SHA256))
    t_load = time.time() - t0

    images = load_and_preprocess_images(paths, image_resolution=512).to("cuda")
    t1 = time.time()
    with torch.inference_mode():
        pred = model(images)
    t_infer = time.time() - t1
    peak_alloc = (
        torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
    )

    extr, intr = encoding_to_camera(pred["pose_enc"], pred["images"].shape[-2:])
    extr, intr = extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    conf = pred["depth_conf"][0].float().cpu().numpy().reshape(depth.shape)
    colors = images.permute(0, 2, 3, 1).float().cpu().numpy()
    del model, pred, images
    torch.cuda.empty_cache()

    S, H, W = depth.shape
    u = np.tile(np.arange(W, dtype=np.float32)[None, :], (H, 1))
    v = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    world = []
    centers = []
    for s in range(S):
        K, D = intr[s], depth[s]
        X = (u - K[0, 2]) / K[0, 0] * D
        Y = (v - K[1, 2]) / K[1, 1] * D
        E = np.eye(4, dtype=np.float32)
        E[:3] = extr[s]
        Ci = np.linalg.inv(E)
        centers.append(Ci[:3, 3])
        world.append(np.stack([X, Y, D], -1) @ Ci[:3, :3].T + Ci[:3, 3])
    world = np.stack(world).astype(np.float32)

    np.savez_compressed(
        args.out / "scene.npz",
        depth=depth.astype(np.float32),
        conf=conf.astype(np.float32),
        extrinsics=extr.astype(np.float32),
        intrinsics=intr.astype(np.float32),
        world_points=world,
        colors=colors.astype(np.float32),
        proc_hw=np.array([H, W]),
        scale_status=np.array(["uncalibrated"]),
    )

    mask = conf >= args.conf_threshold
    pts = world[mask]
    cols = (np.clip(colors, 0, 1) * 255).astype(np.uint8)[mask]
    with open(args.out / "scene.ply", "wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "end_header\n"
            ).encode()
        )
        rec = np.empty(
            len(pts),
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")],
        )
        rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        rec["r"], rec["g"], rec["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
        f.write(rec.tobytes())

    summary = {
        "model": "VGGT-Omega",
        "checkpoint": f"{VGGT_REPO} {VGGT_FILENAME}",
        "checkpoint_revision": VGGT_REVISION,
        "checkpoint_sha256": VGGT_SHA256,
        "n_images": int(S),
        "image_shape_hwc": [int(H), int(W), 3],
        "image_resolution": 512,
        "model_load_seconds": round(t_load, 3),
        "inference_seconds": round(t_infer, 3),
        "torch_peak_memory_allocated_mib": round(peak_alloc, 1),
        "ply_points_confidence_filtered": int(len(pts)),
        "confidence_threshold": args.conf_threshold,
        "depth_median": float(np.median(depth)),
        "depth_p05": float(np.percentile(depth, 5)),
        "depth_p95": float(np.percentile(depth, 95)),
        "camera_centers": np.stack(centers).tolist(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
