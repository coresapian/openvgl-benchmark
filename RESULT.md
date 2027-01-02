# Result — OpenVGL vs VGGT-Omega, 54-frame room scene, 2026-12-17

Card: NVIDIA GeForce RTX 4060 Ti, 16 GB VRAM, 16,380 MiB total reported.
Scene: 54 real keyframes, 1920x1080, one room walkthrough,
the identical keyframes used by an earlier VGGT-Omega run of
2026-12-13. Both runs ran solo on the card, one model at a time.
Whole benchmark wall time: 77 seconds.

## Fit verdict

**OpenVGL fits and runs on the 16 GB card at 54 frames, but it is
tight.** Whole-card sampled peak (1-second sampler; sub-period
spikes can be missed) 15,629 MiB leaves 751 MiB of headroom.
VGGT-Omega on the same frames sampled-peaks at 11,757 MiB. Any future run of OpenVGL on this card should be budgeted at
15,629 MiB and run solo; do not pair it with a second job.

## Measured numbers

| | OpenVGL | VGGT-Omega |
| --- | --- | --- |
| Exit code | 0 | 0 |
| Input resolution | 294x518 (long side 518) | 512 preprocessing |
| Model load | included below | 17.67 s |
| Load + inference | 16.61 s load-and-infer, 1.10 s image load | 29.29 s (17.67 s load + 11.62 s inference) |
| Inference only | 15.51 s (16.61 - 1.10) | 11.62 s |
| PyTorch peak allocated | 11,972 MiB | 10,263 MiB |
| Whole-card peak (1 s sampler) | **15,629 MiB** | **11,757 MiB** |
| PLY points after confidence filter | 1,571,055 (threshold 0.5, upstream default) | 14,266,368 (depth_conf >= 1.0) |
| Depth median (own units, not metric) | 1.009 | 0.332 |

Point counts are not directly comparable: the two confidence scores
live on different scales, so each cloud uses its own model's standard
threshold. OpenVGL's 0.5 threshold is far more selective in practice.

## Agreement (no ground truth exists for this scene)

Sim(3) alignment fitted on the 54 camera centers of each model:

- Scale, OpenVGL to VGGT-Omega units: 0.3354 (both models are
  up-to-scale; neither is metric on this scene)
- Camera center residual after alignment: median 0.0227, max 0.0895
  VGGT-Omega units, against a first-to-last camera distance of
  1.96 units, a total path length of 3.00 units, and a bounding-box
  diagonal of 2.24 units.
  The two camera trajectories have closely matching shape.

Point cloud nearest-neighbor distances after the same alignment,
measured exactly over every point in both clouds (1,571,055 and
14,266,368 points queried both ways; earlier sampled figures were
upper bounds and are superseded):

- OpenVGL points to VGGT-Omega cloud: median 0.0032, mean 0.0064,
  90th percentile 0.0166. Nearly every OpenVGL point lies close to a
  VGGT-Omega point.
- VGGT-Omega points to OpenVGL cloud: median 0.0148, mean 0.1392,
  90th percentile 0.5988. The VGGT-Omega cloud contains a substantial
  set of points with no OpenVGL counterpart. Without ground truth
  this reads as either extra completeness or extra outlier points in
  the VGGT-Omega cloud; this test cannot separate the two.

Preview renders (`results/preview-openvgl.png`,
`results/preview-vggt-omega.png`, 2560x1036 lossless PNG masters,
every point rasterized in real colors, manifest entries in
`assets/media.manifest.json`) show coherent walkthrough geometry
from both models, no fragmentation or explosion. The comparison is
conditional on each model's own confidence threshold, which is far
more selective for OpenVGL in practice.

## Provenance

- Upstream code: github.com/alansong1322/OpenVGL at commit 8e2b5b8,
  cloned locally, unmodified.
- Weights: open-vgl/OpenVGL revision v1.0.2. SHA-256 verified against the repo's own SHA256SUMS:
  openvgl.safetensors b53f238abf3488a46cdb6af2e496ee69bac07215caa05155eaebf01185187bbd,
  confidence.safetensors f2a5e5913445405de8436b12272776f3d132fd949f4e2389654cc36c059c5c4e.
- VGGT-Omega checkpoint: facebook/VGGT-Omega vggt_omega_1b_512.pt from
  a local cache, the same checkpoint and code path as the
  2026-12-13 VGGT-Omega run.
- Environment: conda environment, PyTorch 2.6.0+cu124.
- Full outputs (PLY, NPZ, sampler CSVs, logs) stay local with the
  run data and are not committed.

## Not measured

- Accuracy against ground truth (none exists for this scene).
- Frame-count ceiling: 54 frames fit at 15,629 MiB; the count at which
  OpenVGL runs out of memory on this card is untested.
- Metric scale: neither output is metric without an external scale
  source, same as every earlier VGGT-Omega run here.
