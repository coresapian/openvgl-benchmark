"""Compare OpenVGL and VGGT-Omega outputs on identical inputs.

No ground truth exists for this scene, so this measures agreement and
completeness, not accuracy:
  - camera trajectory shape: Sim(3) alignment residual on camera centers
  - point cloud agreement: after Sim(3) alignment on camera centers,
    exact nearest-neighbour distances between the full clouds, both
    ways. Sampling happens only when --max-points is given explicitly,
    as a labelled diagnostic whose distances are an upper bound on the
    exact distances (a sampled reference can only move the nearest
    neighbour farther away, never closer).
  - per-model depth and extent statistics from each summary.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import check_ply_body_size, read_ply_header  # noqa: E402

PLY_DTYPE = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
             ("r", "u1"), ("g", "u1"), ("b", "u1")]

QUERY_CHUNK = 1_000_000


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


def ply_vertex_count(path):
    """Source vertex count from the bounded PLY reader, body checked."""
    with open(path, "rb") as f:
        n, header_bytes = read_ply_header(f)
    check_ply_body_size(path, n, header_bytes)
    return n


def load_ply_points(path, max_points, rng):
    # Bounded header and capped vertex count first, then the body is
    # memory-mapped, never loaded whole. max_points=None (the default
    # in main) loads every point: the comparison is exact. A finite
    # max_points is an explicit sampled diagnostic, and only then is
    # a sample copied into memory.
    if max_points is not None and max_points < 1:
        raise ValueError(f"max_points must be positive or None, got {max_points}")
    with open(path, "rb") as f:
        n, header_bytes = read_ply_header(f)
    check_ply_body_size(path, n, header_bytes)
    data = np.memmap(path, dtype=PLY_DTYPE, mode="r", offset=header_bytes, shape=(n,))
    if max_points is not None and n > max_points:
        if rng is None:
            raise ValueError("sampling requires a random number generator")
        idx = np.sort(rng.choice(n, max_points, replace=False))
        data = data[idx]
    pts = np.stack([data["x"], data["y"], data["z"]], -1).astype(np.float64)
    return pts


def nearest_distances(reference, query, chunk=QUERY_CHUNK):
    """Exact nearest-neighbour distance for every query point.

    Queries run in chunks so the temporary arrays inside the tree
    query stay bounded no matter how large the full clouds are; the
    result itself is one float64 per query point, which the exact
    median and percentile need.
    """
    tree = cKDTree(reference)
    distances = np.empty(len(query), dtype=np.float64)
    for start in range(0, len(query), chunk):
        stop = min(start + chunk, len(query))
        distances[start:stop], _ = tree.query(query[start:stop], workers=-1)
    return distances


def camera_path(centers):
    """Path quantities for one camera trajectory, in its own units."""
    segments = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    return {
        "n_centers": int(len(centers)),
        "first_to_last_distance": float(
            np.linalg.norm(centers[-1] - centers[0])),
        "path_length": float(segments.sum()),
        "bbox_diagonal": float(
            np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))),
    }


def whole_card_peak(csv_path):
    """Sampled whole-card peak from a sampler CSV, or None if absent.

    The sampler in run_benchmark.sh writes timestamp,used_mib rows
    with a 1-second sleep between samples, so the peak is a sampled
    peak: a spike shorter than the sampler period can be missed.
    """
    if not csv_path.is_file():
        return None
    peak = None
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                used = float(row["used_mib"])
            except (KeyError, TypeError, ValueError):
                continue
            peak = used if peak is None else max(peak, used)
    if peak is None:
        return None
    return {
        "sampled_peak_mib": peak,
        "sampler_period_seconds": 1,
        "note": (
            "whole-card memory sampled every 1 second beside the run; "
            "the sampled peak can miss spikes shorter than the "
            "sampler period"
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openvgl", type=Path, required=True)
    ap.add_argument("--vggt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--max-points", type=int, default=None,
        help="sampled diagnostic only: query at most this many points "
             "per cloud. Default is exact, every point both ways.")
    ap.add_argument("--seed", type=int, default=0,
                    help="sampling seed, recorded when --max-points is given")
    args = ap.parse_args()
    if args.max_points is not None and args.max_points < 1:
        ap.error("--max-points must be a positive integer")
    sampled = args.max_points is not None
    rng = np.random.default_rng(args.seed) if sampled else None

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

    ov_source = ply_vertex_count(args.openvgl / "scene.ply")
    vg_source = ply_vertex_count(args.vggt / "scene.ply")
    ov_pts = load_ply_points(args.openvgl / "scene.ply", args.max_points, rng)
    vg_pts = load_ply_points(args.vggt / "scene.ply", args.max_points, rng)
    # Align in place, in chunks, so the exact path never holds two
    # full copies of the OpenVGL cloud at once.
    for start in range(0, len(ov_pts), QUERY_CHUNK):
        stop = min(start + QUERY_CHUNK, len(ov_pts))
        ov_pts[start:stop] = apply(ov_pts[start:stop], scale, R, t)
    ov_aligned = ov_pts

    d_ov_to_vg = nearest_distances(vg_pts, ov_aligned)
    d_vg_to_ov = nearest_distances(ov_aligned, vg_pts)

    def stats(d):
        return {
            "median": float(np.median(d)),
            "mean": float(np.mean(d)),
            "p90": float(np.percentile(d, 90)),
        }

    agreement = {
        "method": "sampled-reference upper bound" if sampled else "exact",
        "openvgl_source_points": int(ov_source),
        "vggt_source_points": int(vg_source),
        "openvgl_queried_points": int(len(ov_aligned)),
        "vggt_queried_points": int(len(vg_pts)),
        "openvgl_to_vggt": stats(d_ov_to_vg),
        "vggt_to_openvgl": stats(d_vg_to_ov),
    }
    if sampled:
        agreement["seed"] = args.seed
        agreement["max_points"] = args.max_points

    result = {
        "scene": "room-54 (54 real keyframes, 1920x1080, room walkthrough)",
        "ground_truth": "none; agreement and completeness only, not accuracy",
        "sim3_alignment_on_camera_centers": {
            "scale_openvgl_to_vggt": scale,
            "center_residual_median_vggt_units": float(np.median(center_resid)),
            "center_residual_max_vggt_units": float(center_resid.max()),
        },
        "camera_path_vggt_units": camera_path(vg_c),
        "point_cloud_agreement_vggt_units": agreement,
        "openvgl": ov_sum,
        "vggt_omega": vg_sum,
    }
    whole_card = {}
    for key, out_dir, csv_name in (
        ("openvgl", args.openvgl, "openvgl-vram.csv"),
        ("vggt_omega", args.vggt, "vggt-vram.csv"),
    ):
        # Sampler CSVs sit in logs/ beside outputs/: ../logs from the
        # output directory's parent.
        peak = whole_card_peak(out_dir.parent.parent / "logs" / csv_name)
        if peak is not None:
            whole_card[key] = peak
    if whole_card:
        result["whole_card"] = whole_card
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
