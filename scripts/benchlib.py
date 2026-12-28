"""Shared safety helpers for the benchmark scripts.

Everything here uses only the standard library, so the test suite can
import it on any machine. The helpers fail closed: a checkpoint whose
hash does not match, an upstream checkout that is not at the pinned
commit, or a PLY file whose header or vertex count is out of bounds
raises instead of being processed.
"""
import hashlib
import subprocess
from pathlib import Path

# VGGT-Omega checkpoint, pinned on Hugging Face.
VGGT_REPO = "facebook/VGGT-Omega"
VGGT_REVISION = "1041e80fc0e911235d3426b0a3d9a81075111a53"
VGGT_FILENAME = "vggt_omega_1b_512.pt"
VGGT_SHA256 = "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"

# OpenVGL upstream code and weights, pinned.
OPENVGL_UPSTREAM_COMMIT = "8e2b5b8049940c482740ba8027966773527de513"
OPENVGL_WEIGHT_SHA256 = {
    "openvgl.safetensors": "b53f238abf3488a46cdb6af2e496ee69bac07215caa05155eaebf01185187bbd",
    "confidence.safetensors": "f2a5e5913445405de8436b12272776f3d132fd949f4e2389654cc36c059c5c4e",
}

# PLY bounds: a header is a few hundred bytes in every file this
# harness writes or reads. The largest recorded cloud is 14,266,368
# vertices, so the cap sits just above the real range at 20 million:
# a crafted file cannot make a reader allocate gigabytes before any
# subsampling happens, and readers memory-map and subsample first.
MAX_PLY_HEADER_BYTES = 65536
MAX_PLY_VERTICES = 20_000_000
PLY_RECORD_BYTES = 15  # 3 float32 coordinates + 3 unsigned byte colours


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path, expected):
    actual = sha256_of(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {Path(path).name}: got {actual}, "
            f"expected {expected}; refusing to use the file"
        )
    return Path(path)


def load_checkpoint_safely(path, expected_sha256):
    """Load a PyTorch checkpoint with pickle code execution disabled.

    The hash is verified first, so a replaced or corrupted file is
    rejected before it is parsed at all. ``weights_only=True`` then
    makes torch.load refuse arbitrary pickle payloads even for a file
    whose hash matches.
    """
    verify_sha256(path, expected_sha256)

    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def verify_openvgl_weights(weights_dir):
    """Require BOTH pinned OpenVGL weight files, hash-verified.

    Returns a mapping of file name to the SHA-256 that was verified,
    so the caller can record the hashes in its summary. A directory
    holding only one of the two files is refused: the model needs
    both, and a partial set is exactly what a replaced file hides in.
    """
    weights_dir = Path(weights_dir)
    verified = {}
    for name, expected in OPENVGL_WEIGHT_SHA256.items():
        candidate = weights_dir / name
        if not candidate.is_file():
            raise ValueError(
                f"required OpenVGL weight file missing: {name}; "
                "both pinned files must be present and verified"
            )
        verify_sha256(candidate, expected)
        verified[name] = expected
    return verified


def upstream_tree_hashes(upstream_dir):
    """SHA-256 of every file in a tree, keyed by relative path."""
    upstream_dir = Path(upstream_dir)
    hashes = {}
    for path in sorted(upstream_dir.rglob("*")):
        if path.is_file() and ".git" not in path.relative_to(upstream_dir).parts:
            hashes[path.relative_to(upstream_dir).as_posix()] = sha256_of(path)
    return hashes


def verify_upstream_pin(upstream_dir, expected_commit=OPENVGL_UPSTREAM_COMMIT,
                        manifest_path=None):
    """Fail closed unless the sibling upstream tree is verified.

    Two proofs are accepted, and nothing else:

    - A git checkout whose HEAD is the pinned commit and whose
      status, ignored files included, is completely clean. An ignored
      file counts: a stray shared library or module inside the tree
      can shadow an import, so a tree with ignored extras is not the
      pinned tree.
    - A tree with no git metadata whose every file matches the
      tree manifest committed in this repository
      (``upstream-manifest.sha256``, in sha256sum format, generated
      from a git-verified checkout by
      ``scripts/make_upstream_manifest.py``). The manifest lives
      outside the upstream tree, so editing the tree cannot edit its
      own proof. Extra, missing, or changed files all fail.

    A self-attested marker inside the tree is not a proof and is
    never consulted.
    """
    upstream_dir = Path(upstream_dir)
    if not upstream_dir.is_dir():
        raise ValueError(f"upstream directory missing: {upstream_dir.name}")
    if (upstream_dir / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(upstream_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if head != expected_commit:
            raise ValueError(
                f"upstream commit {head} does not match the pinned "
                f"commit {expected_commit}; refusing to execute it"
            )
        status = subprocess.run(
            ["git", "-C", str(upstream_dir), "status",
             "--porcelain", "--ignored"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if status:
            raise ValueError(
                "upstream working tree is not clean (ignored files "
                "included); refusing to execute modified upstream code"
            )
        return head
    if manifest_path is None:
        manifest_path = upstream_dir.parent / "upstream-manifest.sha256"
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise ValueError(
            "upstream checkout has no git metadata and no tree "
            "manifest is committed in this repository; refusing to "
            "execute unverified upstream code"
        )
    expected = {}
    for line in manifest_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        expected[rel.strip()] = digest.strip()
    actual = upstream_tree_hashes(upstream_dir)
    if actual != expected:
        changed = sorted(
            rel for rel in set(actual) | set(expected)
            if actual.get(rel) != expected.get(rel)
        )
        raise ValueError(
            "upstream tree does not match the committed manifest; "
            f"first differences: {changed[:5]}; refusing to execute it"
        )
    return expected_commit


def read_ply_header(handle):
    """Read a PLY header one byte at a time with a hard size cap.

    Returns the vertex count and the header length in bytes. Raises
    on an oversized header, a missing end marker, a missing or
    negative vertex count, or a count above the cap.
    """
    header = b""
    while not header.endswith(b"end_header\n"):
        byte = handle.read(1)
        if not byte:
            raise ValueError("PLY file ended before end_header")
        header += byte
        if len(header) > MAX_PLY_HEADER_BYTES:
            raise ValueError(
                f"PLY header exceeds {MAX_PLY_HEADER_BYTES} bytes; "
                "refusing to read further"
            )
    lines = header.decode("ascii", errors="strict").splitlines()
    counts = [line for line in lines if line.startswith("element vertex")]
    if len(counts) != 1:
        raise ValueError("PLY header must carry exactly one element vertex line")
    count = int(counts[0].split()[-1])
    if count < 0 or count > MAX_PLY_VERTICES:
        raise ValueError(
            f"PLY vertex count {count} is outside 0..{MAX_PLY_VERTICES}"
        )
    return count, len(header)


def check_ply_body_size(path, count, header_bytes):
    """Require the file to be exactly header + count records.

    Catches truncated and padded bodies before any reader touches
    the data. Returns the expected total size in bytes.
    """
    expected = header_bytes + count * PLY_RECORD_BYTES
    actual = Path(path).stat().st_size
    if actual != expected:
        raise ValueError(
            f"PLY body size mismatch for {Path(path).name}: file is "
            f"{actual} bytes, header promises {expected}"
        )
    return expected


def check_range(name, value, low, high):
    if not (low <= value <= high):
        raise ValueError(f"{name} {value} is outside {low}..{high}")
    return value
