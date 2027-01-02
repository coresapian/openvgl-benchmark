# openvgl-benchmark agent handbook

## Project overview for agents

Languages: Python, Shell. Dependencies are pinned in
`requirements.txt`, with a hashed lock in `requirements.lock` and a
version-control pin in `requirements-vcs.txt`.

## Build, test, and verification commands

- No build step and no linter are configured.
- Test suite (standard library unittest; heavy-dependency tests skip
  when torch, numpy, scipy, or Pillow is absent):

```bash
python3 -m unittest discover -s tests -v
```

- `scripts/make_media.py` also needs the system `ffmpeg` and
  `ffprobe` tools with the FFV1 encoder; it checks for them before
  rendering.

## Repository structure

- `assets/` README media masters, the labeled distribution copy, and
  `media.manifest.json`
- `docs/` documentation rules
- `results/` recorded agreement numbers and preview renders
- `scripts/` benchmark, comparison, and media generation scripts
- `tests/` unittest suite
- `README.md`, `RESULT.md`, `CHANGELOG.md`, `LICENSE`
- `requirements.txt`, `requirements.lock`, `requirements-vcs.txt`

## Code style and conventions

- Follow the conventions established in the existing source files.
- Media: every point rasterized, lossless masters first, lossy files
  only as labeled distribution copies beside a manifest entry.

## Boundaries and prohibitions

- MUST comply with [the documentation rules](./docs/DOCUMENTATION_RULES.md).
- MUST NOT commit secrets, credentials, weights, or scene data.
- MUST NOT disable tests or bypass configured checks to make a change pass.

## Authoritative documentation references

- [Documentation rules](./docs/DOCUMENTATION_RULES.md)
- [Repository README](./README.md)
- [Full result record](./RESULT.md)
- [Changelog](./CHANGELOG.md)
- [License](./LICENSE)
