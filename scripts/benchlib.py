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
# harness writes or reads, and no recorded run exceeds 15 million
# vertices. The caps stop a crafted file from making a reader allocate
# or scan without limit.
MAX_PLY_HEADER_BYTES = 65536
MAX_PLY_VERTICES = 100_000_000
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
    """Check every pinned OpenVGL weight file that is present."""
    weights_dir = Path(weights_dir)
    checked = []
    for name, expected in OPENVGL_WEIGHT_SHA256.items():
        candidate = weights_dir / name
        if candidate.is_file():
            verify_sha256(candidate, expected)
            checked.append(name)
    if not checked:
        raise ValueError(
            f"no pinned OpenVGL weight files found in {weights_dir.name}; "
            "refusing to run with unverified weights"
        )
    return checked


def verify_upstream_pin(upstream_dir, expected_commit=OPENVGL_UPSTREAM_COMMIT):
    """Fail closed unless the sibling upstream checkout is the pinned
    commit with a clean working tree.

    A checkout without git metadata can prove its commit with an
    UPSTREAM_COMMIT file holding the full commit hash. Anything else
    is unverified and is refused, because this harness executes the
    upstream code.
    """
    upstream_dir = Path(upstream_dir)
    if not upstream_dir.is_dir():
        raise ValueError(f"upstream directory missing: {upstream_dir.name}")
    git_dir = upstream_dir / ".git"
    if git_dir.exists():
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
            ["git", "-C", str(upstream_dir), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if status:
            raise ValueError(
                "upstream working tree is not clean; refusing to "
                "execute modified upstream code"
            )
        return head
    marker = upstream_dir / "UPSTREAM_COMMIT"
    if marker.is_file() and marker.read_text().strip() == expected_commit:
        return expected_commit
    raise ValueError(
        "upstream checkout has no git metadata and no UPSTREAM_COMMIT "
        "marker matching the pinned commit; refusing to execute it"
    )


def read_ply_header(handle):
    """Read a PLY header one byte at a time with a hard size cap.

    Returns the vertex count. Raises on an oversized header, a
    missing end marker, a missing or negative vertex count, or a
    count above the cap.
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
    return count


def check_range(name, value, low, high):
    if not (low <= value <= high):
        raise ValueError(f"{name} {value} is outside {low}..{high}")
    return value
