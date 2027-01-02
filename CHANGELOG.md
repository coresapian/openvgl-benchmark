# Changelog

All notable changes to this project are documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

- README media regenerated at full quality from the recorded outputs (2027-01-02): every point drawn (1,571,055 OpenVGL and 14,266,368 VGGT-Omega, drawn equals source in the hero, both previews, and every turntable frame), 2560 px lossless PNG masters, 2560x1122 30 fps FFV1 mathematically lossless turntable master generated beside the labeled 1280x561 25 fps GIF distribution copy, and counts, roles, settings, sizes, and SHA-256 hashes refreshed in assets/media.manifest.json. Media regeneration now records the tracked README banner in the manifest instead of dropping it.

- README identity and chart colours to brand bible v1.1: Screen banner with the double-triangle mark and lockup, badges on Abyss, and the memory/speed chart regenerated losslessly at 2560x972 in Paper tokens (Deep Rust and Muted on Warm Paper, Signal limit line) with the same data and geometry.


### Fixed

- Check-work sweep: exact full-cloud agreement metrics replace the 200,000-point sampled upper bounds (OpenVGL to VGGT-Omega median 0.0032, reverse median 0.0148, 90th percentile 0.5988); graphics card corrected to NVIDIA GeForce RTX 4060 Ti; speed compared like for like (load + inference 16.6 s against 29.3 s, inference only 15.5 s against 11.6 s); sampled-peak labeling on whole-card memory; camera path quantities named correctly (first-to-last 1.96, path length 3.00). Media regenerated with correct vertical orientation, labels in a band above each panel so no point is painted over, previews regenerated every-point in real colors at 2560x1036 with manifest entries, GIF distribution copy at exactly 25 fps, measured manifest with source hashes and tool versions, atomic outputs, and a manifest-versus-tracked-assets test. AGENTS.md test information corrected; documentation rules gained a measurement-media carve-out.

### Changed

- README media regenerated at full quality from the surviving recorded outputs: every point drawn (1,571,055 OpenVGL and 14,266,368 VGGT-Omega, no 70,000-point subsample), hero and memory chart are 2560 px lossless PNG masters, the turntable is a 2560x1066 30 fps FFV1 mathematically lossless master with the README GIF kept only as a labeled lossy distribution copy (1280 px, 30 fps, palette), and counts, roles, settings, sizes, and SHA-256 hashes are recorded in assets/media.manifest.json. The bounded PLY reader guards apply to the full load, and the media tests run under the documented unittest command.

- README landing-page pass: centered hero, verdict and short-version sections, truthful badges, section navigation, and an explicit status section; all measured content and caveats kept.

- Audit round 4: the upstream proof loses its bytecode-cache exemption (caches are deleted before verification and runs write none) and gains assume-unchanged and skip-worktree flag checks, a symlink walk, and an extra-directory check for folders git status cannot see; opencv-python is pinned into the hashed lock, the version-control step is documented and tested as --no-deps, and the lock states its platform; a zero-vertex PLY is refused cleanly; the sampler test now proves the sampler stops writing after a signal.

- Audit round 3: the shell trap on INT and TERM now exits the run instead of continuing to the next stage, with a signal test; the hashed install is split so requirements.lock holds only hashable entries and vggt-omega lives in requirements-vcs.txt at its pinned commit; the non-git upstream proof path is dropped entirely (git checkout only, bytecode caches excepted); make_media memory-maps its PLY input and its module-level work moved into main().

- Audit round 2: remove the self-attested upstream marker (git proof now includes ignored files; a non-git tree must match the committed tree manifest), require both OpenVGL weight files and record their hashes in the summary, pin the vggt-omega package by commit with a hashed requirements.lock (numpy pinned below 2 to satisfy it), lower the PLY vertex cap and memory-map the subsample, check the media PLY body size, trap and wait for the shell sampler, ignore media/, and guard umeyama against degenerate and non-finite inputs. Real-torch and shell end-to-end tests added.

- Security: pin and hash-verify the VGGT-Omega checkpoint and load it with weights_only, verify the OpenVGL upstream commit and weight hashes before execution, bound PLY reading, quote shell variables and propagate failures, pin dependencies, and add a test suite.
