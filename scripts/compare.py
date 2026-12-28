"""Compare OpenVGL and VGGT-Omega outputs on identical inputs.

No ground truth exists for this scene, so this measures agreement and
completeness, not accuracy:
  - camera trajectory shape: Sim(3) alignment residual on camera centers
  - point cloud agreement: after Sim(3) alignment on camera centers,
    nearest-neighbour distances between subsampled clouds, both ways
  - per-model depth and extent statistics from each summary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import check_ply_body_size, check_range, read_ply_header  # noqa: E402

PLY_DTYPE = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
             ("r", "u1"), ("g", "u1"), ("b", "u1")]


def umeyama(src, dst):
    """Sim(3) mapping src -> dst. Returns scale, R, t."""
    n = src.shape[0]
    if n < 2:
        raise ValueError(f"umeyama needs at least 2 points, got {n}")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("umeyama inputs must be finite (no NaN or infinity)")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (xs**2).sum() / n
    if not np.isfinite(var) or var <= 0:
        raise ValueError(
            "umeyama source points are degenerate (zero or non-finite "
            "variance); no scale can be computed"
        )
    scale = float((D * np.diag(S)).sum() / var)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"umeyama produced a non-finite or non-positive scale: {scale}")
    t = mu_d - scale * R @ mu_s
    return scale, R, t


def apply(p, scale, R, t):
    return scale * (p @ R.T) + t


def load_ply_points(path, max_points, rng):
    # Bounded header and capped vertex count first, then the body is
    # memory-mapped, never loaded whole: when the cloud is larger
    # than max_points, only the subsample is copied into memory, so
    # allocation stays proportional to max_points, not to the file.
    with open(path, "rb") as f:
        n, header_bytes = read_ply_header(f)
    check_ply_body_size(path, n, header_bytes)
    data = np.memmap(path, dtype=PLY_DTYPE, mode="r", offset=header_bytes, shape=(n,))
    if n > max_points:
        idx = np.sort(rng.choice(n, max_points, replace=False))
        data = data[idx]
    pts = np.stack([data["x"], data["y"], data["z"]], -1).astype(np.float64)
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openvgl", type=Path, required=True)
    ap.add_argument("--vggt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-points", type=int, default=200_000)
    args = ap.parse_args()
    check_range("max-points", args.max_points, 1, 10_000_000)
    rng = np.random.default_rng(0)

    ov_sum = json.loads((args.openvgl / "summary.json").read_text())
    vg_sum = json.loads((args.vggt / "summary.json").read_text())
    ov_c = np.array(ov_sum["camera_centers"], dtype=np.float64)
    vg_c = np.array(vg_sum["camera_centers"], dtype=np.float64)
    if ov_c.shape != vg_c.shape:
        raise ValueError(
            f"camera center shapes differ: {ov_c.shape} vs {vg_c.shape}"
        )

    scale, R, t = umeyama(ov_c, vg_c)
    aligned_c = apply(ov_c, scale, R, t)
    center_resid = np.linalg.norm(aligned_c - vg_c, axis=1)

    ov_pts = load_ply_points(args.openvgl / "scene.ply", args.max_points, rng)
    vg_pts = load_ply_points(args.vggt / "scene.ply", args.max_points, rng)
    ov_aligned = apply(ov_pts, scale, R, t)

    d_ov_to_vg, _ = cKDTree(vg_pts).query(ov_aligned)
    d_vg_to_ov, _ = cKDTree(ov_aligned).query(vg_pts)

    def stats(d):
        return {
            "median": float(np.median(d)),
            "mean": float(np.mean(d)),
            "p90": float(np.percentile(d, 90)),
        }

    result = {
        "scene": "room-54 (54 real keyframes, 1920x1080, brown house walkthrough)",
        "ground_truth": "none; agreement and completeness only, not accuracy",
        "sim3_alignment_on_camera_centers": {
            "scale_openvgl_to_vggt": scale,
            "center_residual_median_vggt_units": float(np.median(center_resid)),
            "center_residual_max_vggt_units": float(center_resid.max()),
        },
        "point_cloud_agreement_vggt_units": {
            "openvgl_to_vggt": stats(d_ov_to_vg),
            "vggt_to_openvgl": stats(d_vg_to_ov),
            "openvgl_points_sampled": int(len(ov_aligned)),
            "vggt_points_sampled": int(len(vg_pts)),
        },
        "openvgl": ov_sum,
        "vggt_omega": vg_sum,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
