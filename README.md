# OpenVGL vs VGGT-Omega — 16 GB Benchmark

**Does OpenVGL, the December 2026 feed-forward geometry model from Cornell and Carnegie Mellon University, actually fit and run on a single 16 GB consumer graphics card — and how does it compare with VGGT-Omega on the same photographs?**

Measured answer: yes, it fits at 54 frames, with 751 MiB to spare. It uses more memory and runs slower than VGGT-Omega on identical input, and the two reconstructions agree closely on camera trajectory and surface shape. Full numbers below.


![OpenVGL and VGGT-Omega point clouds of the same room, real colors](assets/hero.png)

*The same 54 photographs, rebuilt by each model. Real point colors from each model's own output file.*

![Rotating view of both point clouds](assets/turntable.gif)

## Key results

One scene, 54 real keyframes at 1920x1080 from a single room walkthrough. Both models ran alone on the card, back to back, on identical input files. Whole-card memory was sampled once per second for the full run.

| Measure | OpenVGL | VGGT-Omega |
| --- | --- | --- |
| Completed the run | Yes | Yes |
| Whole-card peak memory | **15,629 MiB** of 16,380 MiB | **11,757 MiB** |
| PyTorch peak allocated memory | 11,972 MiB | 10,263 MiB |
| Inference time | 16.6 s (load and inference) | 11.6 s (plus 17.7 s model load) |
| Points kept after confidence filtering | 1,571,055 at threshold 0.5 | 14,266,368 at threshold 1.0 |
| Camera trajectory agreement | Median position difference 0.0227 units after alignment | Shared measure; path length about 1.9 units |

![Measured memory and speed](assets/memory-chart.png)

Point counts are **not** a head-to-head score: the two confidence scores live on different scales, each cloud uses its own model's standard threshold, and OpenVGL's 0.5 threshold is far more selective in practice. The full record, including the agreement method and every caveat, is in [RESULT.md](RESULT.md) and [results/comparison.json](results/comparison.json).

## What this benchmark measures

- **Fit.** Peak whole-card memory against the physical limit of the card, measured by an outside sampler rather than reported by the model itself.
- **Speed.** Wall-clock load and inference time on identical frames.
- **Agreement.** How closely the two reconstructions match each other: camera trajectory shape after alignment on camera centers, and point-to-point distances between the two clouds in both directions.

## What it does not measure

- **Accuracy.** No ground truth exists for this scene, so nothing here says which model is right. Agreement is not accuracy: two models can agree and both be wrong in the same way.
- **Metric scale.** Neither output is in real-world units without an external scale source.
- **The frame ceiling.** 54 frames fit. The frame count at which OpenVGL runs out of memory on this card is untested.

The one open finding: nearly every OpenVGL point sits close to a VGGT-Omega point (median distance 0.0079 units), but a substantial set of VGGT-Omega points has no OpenVGL counterpart (ninetieth percentile distance 0.5940 units in that direction). Those points are either real surface OpenVGL missed, or wrong points floating in empty space. Without ground truth, this test cannot separate the two. The preview renders below show coherent walkthrough geometry from both models.

![OpenVGL preview renders](results/preview-openvgl.png)
![VGGT-Omega preview renders](results/preview-vggt-omega.png)

## Method in brief

1. Identical input: the same 54 keyframes used for an earlier VGGT-Omega run, staged locally and verified by reading them back.
2. Weights verified before any run: SHA-256 of both OpenVGL files checked against the release's own SHA256SUMS file, revision v1.0.2.
3. Solo runs, one model at a time, with a 1-second whole-card memory sampler running beside each.
4. Comparison on the outputs only: similarity alignment fitted on the 54 camera centers of each model, then nearest-neighbor distances between the clouds in both directions on 200,000 sampled points per cloud.

## Repository layout

| Path | Contents |
| --- | --- |
| `scripts/run_openvgl.py` | OpenVGL inference wrapper. Upstream code unmodified. Saves prediction, point cloud, and a summary file. |
| `scripts/run_vggt_omega.py` | VGGT-Omega alone, mirroring a previously validated pipeline stage exactly: same checkpoint, 512 preprocessing, same code path. |
| `scripts/compare.py` | Alignment and agreement metrics between the two output folders. |
| `scripts/run_benchmark.sh` | The full run: samplers, both models, comparison. |
| `scripts/make_media.py` | Renders the images in `assets/` from the recorded output files. |
| `RESULT.md` | The complete measured record of the first run, 2026-12-17. |
| `results/` | Agreement numbers and preview renders from that run. |
| `assets/` | README images, all rendered from the recorded outputs. |

## Reproduce

Clone the upstream OpenVGL code into `upstream/` as a git checkout at the pinned commit recorded in `scripts/benchlib.py` (the harness refuses any other commit, a dirty tree, ignored extras, index flags that hide edits, symlinks, extra directories, or leftover bytecode caches (caches are deleted before the check, never exempted from it, and runs write none); a copy without git metadata is refused outright, there is no marker or manifest proof), download the v1.0.2 weights into `weights/` (both pinned files are required and their SHA-256 hashes are checked on every run and recorded in the summary), and place the 54 keyframes in `inputs/room-54/`. The VGGT-Omega checkpoint is pinned by revision and SHA-256, is loaded with pickle code execution disabled, and is read from the local Hugging Face cache by default: set `HF_HUB_OFFLINE=0` once, explicitly, for a first download. Install dependencies with hash verification: `pip install --require-hashes -r requirements.lock` then `pip install --no-deps -r requirements-vcs.txt` for the VGGT-Omega package (every dependency, opencv included, already comes from the hashed lock; the lock targets CPython 3.12 on x86_64 manylinux, the run platform, and says so in its header), which is pinned by commit there because pip cannot hash-check version-control installs. The lock pins the PyPI PyTorch wheel; installing the CUDA build from the PyTorch index instead is a separate step outside the lock. Weights and scene data stay local and are never committed to this repository.

```bash
bash scripts/run_benchmark.sh
```

The recorded run used a conda environment with PyTorch 2.6.0+cu124 and the VGGT-Omega package installed. OpenVGL's own requirements (torch 2.5 or later, safetensors, numpy, Pillow, einops) are a subset of it.

## Sources

- OpenVGL paper: *Multi-view Pre-training Enables Efficient Visual Geometry Learning*, arXiv:2612.27228
- OpenVGL project page: https://open-vgl.github.io/
- OpenVGL code: https://github.com/alansong1322/OpenVGL at commit 8e2b5b8
- OpenVGL weights: https://huggingface.co/open-vgl/OpenVGL revision v1.0.2
- VGGT-Omega checkpoint: facebook/VGGT-Omega, file vggt_omega_1b_512.pt

## License

The benchmark harness and documents in this repository are original work in this repository, licensed under the MIT + NO CLAUDE License (MITNC-1.0); see the LICENSE file. OpenVGL's code is MIT and its model weights are CC BY-NC 4.0, noncommercial use only. VGGT-Omega keeps its own license. No weights or scene data are distributed here.

## Documentation

- [Documentation rules](./docs/DOCUMENTATION_RULES.md)
- [Agent handbook](./AGENTS.md)
- [Changelog](./CHANGELOG.md)
