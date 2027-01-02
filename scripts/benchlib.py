"""Shared safety helpers for the benchmark scripts.

Everything here uses only the standard library, so the test suite can
import it on any machine. The helpers fail closed: a checkpoint whose
hash does not match, an upstream checkout that is not at the pinned
commit, or a PLY file whose header or vertex count is out of bounds
raises instead of being processed.
"""
import hashlib
import os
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
# a crafted file cannot make a reader allocate gigabytes. Readers
# memory-map the body after this bounded header check. The media
# reader loads every vertex, and the comparison is exact over the
# full clouds by default; sampling happens only as an explicit
# diagnostic when --max-points is given.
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


def clean_upstream_caches(upstream_dir):
    """Delete every Python bytecode cache inside the upstream tree.

    A crafted .pyc whose header matches its source file's mtime and
    size is executed by the interpreter in preference to compiling
    the source, so caches are never exempted from the proof below:
    they are deleted before verification, and the benchmark runs
    with bytecode writing disabled so a run creates none. A
    __pycache__ symlink is unlinked itself, never followed.
    Returns the number of cache entries removed.
    """
    import shutil

    upstream_dir = Path(upstream_dir)
    removed = 0
    for root, dirs, files in os.walk(upstream_dir, followlinks=False):
        root = Path(root)
        if ".git" in root.relative_to(upstream_dir).parts:
            dirs[:] = []
            continue
        for name in list(dirs):
            candidate = root / name
            if name == "__pycache__":
                if candidate.is_symlink():
                    candidate.unlink()
                else:
                    shutil.rmtree(candidate)
                dirs.remove(name)
                removed += 1
        for name in files:
            if name.endswith((".pyc", ".pyo")):
                (root / name).unlink()
                removed += 1
    return removed


def _git(upstream_dir, *args):
    return subprocess.run(
        ["git", "-C", str(upstream_dir), *args],
        capture_output=True, text=True, check=True,
    ).stdout


def verify_upstream_pin(upstream_dir, expected_commit=OPENVGL_UPSTREAM_COMMIT):
    """Fail closed unless the sibling upstream tree is exactly the
    pinned commit, proven against every way git can be told to look
    the other way:

    - HEAD is the pinned commit.
    - No index flags hide edits: any assume-unchanged (lowercase
      flag in git ls-files -v) or skip-worktree entry fails.
    - git status, ignored files included, is completely clean,
      bytecode caches included. Callers delete caches first with
      clean_upstream_caches; a cache that survives to this check
      fails it, it is never waved through.
    - No symlinks anywhere in the tree: a symlinked directory can
      redirect an import outside the proven tree.
    - No extra directories: git status cannot see an empty
      directory, and an empty folder can still act as a namespace
      package, so every directory on disk must be a directory of
      the pinned commit.

    There is deliberately no non-git proof path. A manifest or
    marker stored as a plain file can be written by whoever tampered
    with the tree, so it proves nothing; a tree without git metadata
    is refused, full stop.
    """
    upstream_dir = Path(upstream_dir)
    if not upstream_dir.is_dir():
        raise ValueError(f"upstream directory missing: {upstream_dir.name}")
    if not (upstream_dir / ".git").exists():
        raise ValueError(
            "upstream checkout has no git metadata; only a git "
            "checkout at the pinned commit is accepted, refusing to "
            "execute unverified upstream code"
        )
    head = _git(upstream_dir, "rev-parse", "HEAD").strip()
    if head != expected_commit:
        raise ValueError(
            f"upstream commit {head} does not match the pinned "
            f"commit {expected_commit}; refusing to execute it"
        )
    flagged = [
        line for line in _git(upstream_dir, "ls-files", "-v").splitlines()
        if line and (line[0].islower() or line[0] == "S")
    ]
    if flagged:
        raise ValueError(
            "upstream index carries assume-unchanged or skip-worktree "
            f"flags that can hide edits: {flagged[:5]}; refusing to "
            "execute upstream code"
        )
    status = _git(upstream_dir, "status", "--porcelain", "--ignored")
    offenders = [line for line in status.splitlines() if line.strip()]
    if offenders:
        raise ValueError(
            "upstream working tree is not clean (ignored files "
            f"included): {offenders[:5]}; refusing to execute "
            "modified upstream code"
        )
    links = []
    disk_dirs = set()
    for root, dirs, files in os.walk(upstream_dir, followlinks=False):
        root = Path(root)
        rel_root = root.relative_to(upstream_dir)
        if ".git" in rel_root.parts:
            dirs[:] = []
            continue
        if rel_root.parts:
            disk_dirs.add(rel_root.as_posix())
        for name in dirs + files:
            if (root / name).is_symlink():
                links.append((rel_root / name).as_posix())
    if links:
        raise ValueError(
            f"upstream tree contains symlinks: {links[:5]}; refusing "
            "to execute upstream code through them"
        )
    tree_dirs = set(
        _git(upstream_dir, "ls-tree", "-r", "-d", "--name-only", "HEAD").split()
    )
    extra_dirs = sorted(disk_dirs - tree_dirs)
    if extra_dirs:
        raise ValueError(
            "upstream tree contains directories that are not in the "
            f"pinned commit: {extra_dirs[:5]}; refusing to execute "
            "upstream code"
        )
    return head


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
    if count == 0:
        raise ValueError("PLY file declares zero vertices; refusing it")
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
