"""Generate upstream-manifest.sha256 from a git-verified checkout.

Run this only when the upstream pin changes:

    python3 scripts/make_upstream_manifest.py /path/to/upstream

It first proves the checkout is the pinned commit with a completely
clean status (ignored files included), then writes the SHA-256 of
every file in the tree, in sha256sum format, to
``upstream-manifest.sha256`` beside the upstream folder. That manifest
is what lets a non-git copy of the same tree be verified later; it is
committed in this repository, outside the upstream tree itself.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import (  # noqa: E402
    OPENVGL_UPSTREAM_COMMIT,
    upstream_tree_hashes,
    verify_upstream_pin,
)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_upstream_manifest.py <upstream-dir>")
    upstream = Path(sys.argv[1])
    if not (upstream / ".git").exists():
        raise SystemExit("the source tree must be a git checkout")
    verify_upstream_pin(upstream)
    hashes = upstream_tree_hashes(upstream)
    out = upstream.parent / "upstream-manifest.sha256"
    out.write_text(
        "".join(f"{digest}  {rel}\n" for rel, digest in sorted(hashes.items()))
    )
    print(f"wrote {out} with {len(hashes)} files at {OPENVGL_UPSTREAM_COMMIT}")


if __name__ == "__main__":
    main()
