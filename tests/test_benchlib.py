"""Tests for the benchmark safety helpers and script guards.

Standard library only. Run from the repository root:

    python3 -m unittest discover -s tests -v
"""
import hashlib
import io
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchlib


class Sha256Tests(unittest.TestCase):
    def test_matching_hash_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.bin"
            path.write_bytes(b"hello")
            expected = hashlib.sha256(b"hello").hexdigest()
            self.assertEqual(benchlib.verify_sha256(path, expected), path)

    def test_mismatched_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.bin"
            path.write_bytes(b"hello")
            with self.assertRaises(ValueError):
                benchlib.verify_sha256(path, "0" * 64)


class MaliciousPickleTests(unittest.TestCase):
    """A crafted pickle checkpoint must never be executed or loaded."""

    def _write_evil_checkpoint(self, tmp):
        marker = Path(tmp) / "pwned"

        class Evil:
            def __reduce__(self):
                import os

                return (os.system, (f"touch {marker}",))

        path = Path(tmp) / "evil.pt"
        path.write_bytes(pickle.dumps(Evil()))
        return path, marker

    def test_hash_mismatch_rejects_evil_pickle_before_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, marker = self._write_evil_checkpoint(tmp)
            with self.assertRaises(ValueError):
                benchlib.load_checkpoint_safely(path, benchlib.VGGT_SHA256)
            self.assertFalse(marker.exists())

    def test_weights_only_is_passed_to_torch_load(self):
        calls = {}

        fake_torch = types.ModuleType("torch")

        def fake_load(path, map_location=None, weights_only=False):
            calls["weights_only"] = weights_only
            if not weights_only:
                raise AssertionError("torch.load called without weights_only")
            return {"ok": True}

        fake_torch.load = fake_load
        previous = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "ckpt.pt"
                path.write_bytes(b"payload")
                expected = hashlib.sha256(b"payload").hexdigest()
                result = benchlib.load_checkpoint_safely(path, expected)
        finally:
            if previous is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = previous
        self.assertEqual(result, {"ok": True})
        self.assertIs(calls["weights_only"], True)


class PlyHeaderTests(unittest.TestCase):
    def _header(self, count):
        return (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {count}\n"
            "property float x\nend_header\n"
        ).encode()

    def test_normal_header(self):
        count, header_bytes = benchlib.read_ply_header(io.BytesIO(self._header(12)))
        self.assertEqual(count, 12)
        self.assertEqual(header_bytes, len(self._header(12)))

    def test_oversized_header_rejected(self):
        blob = b"ply\n" + b"x" * (benchlib.MAX_PLY_HEADER_BYTES + 1)
        with self.assertRaises(ValueError):
            benchlib.read_ply_header(io.BytesIO(blob))

    def test_excessive_vertex_count_rejected(self):
        blob = self._header(benchlib.MAX_PLY_VERTICES + 1)
        with self.assertRaises(ValueError):
            benchlib.read_ply_header(io.BytesIO(blob))

    def test_unterminated_header_rejected(self):
        with self.assertRaises(ValueError):
            benchlib.read_ply_header(io.BytesIO(b"ply\nformat ascii 1.0\n"))


class UpstreamPinTests(unittest.TestCase):
    def test_missing_upstream_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                benchlib.verify_upstream_pin(Path(tmp) / "nope")

    def test_unmarked_checkout_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                benchlib.verify_upstream_pin(Path(tmp))

    def test_self_attested_marker_is_not_a_proof(self):
        # A marker file inside the tree proves nothing: a tampered
        # tree can carry one. Without git metadata and without the
        # committed manifest, verification must fail.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "UPSTREAM_COMMIT").write_text(
                benchlib.OPENVGL_UPSTREAM_COMMIT + "\n"
            )
            with self.assertRaises(ValueError):
                benchlib.verify_upstream_pin(Path(tmp))

    def _manifest_for(self, tree, manifest):
        hashes = benchlib.upstream_tree_hashes(tree)
        manifest.write_text(
            "".join(f"{d}  {rel}\n" for rel, d in sorted(hashes.items()))
        )

    def test_manifest_matching_tree_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "upstream"
            tree.mkdir()
            (tree / "infer.py").write_text("x = 1\n")
            (tree / "pkg").mkdir()
            (tree / "pkg" / "m.py").write_text("y = 2\n")
            manifest = Path(tmp) / "upstream-manifest.sha256"
            self._manifest_for(tree, manifest)
            self.assertEqual(
                benchlib.verify_upstream_pin(tree, manifest_path=manifest),
                benchlib.OPENVGL_UPSTREAM_COMMIT,
            )

    def test_manifest_tampered_tree_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "upstream"
            tree.mkdir()
            (tree / "infer.py").write_text("x = 1\n")
            manifest = Path(tmp) / "upstream-manifest.sha256"
            self._manifest_for(tree, manifest)
            (tree / "infer.py").write_text("x = 'tampered'\n")
            with self.assertRaises(ValueError):
                benchlib.verify_upstream_pin(tree, manifest_path=manifest)

    def test_manifest_extra_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "upstream"
            tree.mkdir()
            (tree / "infer.py").write_text("x = 1\n")
            manifest = Path(tmp) / "upstream-manifest.sha256"
            self._manifest_for(tree, manifest)
            (tree / "evil.py").write_text("import os\n")
            with self.assertRaises(ValueError):
                benchlib.verify_upstream_pin(tree, manifest_path=manifest)

    def test_git_checkout_with_ignored_extra_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "upstream"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / ".gitignore").write_text("*.so\n")
            (repo / "a.py").write_text("x = 1\n")
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.email=t@t",
                 "-c", "user.name=t", "add", "-A"], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.email=t@t",
                 "-c", "user.name=t", "commit", "-q", "-m", "x"], check=True)
            head = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True).stdout.strip()
            # Clean at the expected commit passes.
            self.assertEqual(
                benchlib.verify_upstream_pin(repo, expected_commit=head), head)
            # An ignored shared library inside the tree fails it.
            (repo / "shadow.so").write_bytes(b"\x7fELF")
            with self.assertRaises(ValueError):
                benchlib.verify_upstream_pin(repo, expected_commit=head)

    def test_git_checkout_at_wrong_commit_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            subprocess.run(
                ["git", "-C", tmp, "-c", "user.email=t@t", "-c", "user.name=t",
                 "commit", "-q", "--allow-empty", "-m", "x"],
                check=True,
            )
            with self.assertRaises(ValueError):
                benchlib.verify_upstream_pin(Path(tmp))


class OpenVGLWeightsTests(unittest.TestCase):
    def _weights_dir(self, tmp, names):
        folder = Path(tmp) / "weights"
        folder.mkdir()
        for name in names:
            (folder / name).write_bytes(b"placeholder")
        return folder

    def test_both_files_required(self):
        # Patch the pinned hashes to the placeholder contents so the
        # only failure mode left is a missing file.
        import hashlib as _hl
        digest = _hl.sha256(b"placeholder").hexdigest()
        original = dict(benchlib.OPENVGL_WEIGHT_SHA256)
        benchlib.OPENVGL_WEIGHT_SHA256.update(
            {name: digest for name in original})
        try:
            with tempfile.TemporaryDirectory() as tmp:
                one = self._weights_dir(tmp, ["openvgl.safetensors"])
                with self.assertRaises(ValueError):
                    benchlib.verify_openvgl_weights(one)
            with tempfile.TemporaryDirectory() as tmp:
                both = self._weights_dir(
                    tmp, ["openvgl.safetensors", "confidence.safetensors"])
                verified = benchlib.verify_openvgl_weights(both)
                self.assertEqual(set(verified), set(original))
                self.assertTrue(all(v == digest for v in verified.values()))
        finally:
            benchlib.OPENVGL_WEIGHT_SHA256.update(original)


class RangeTests(unittest.TestCase):
    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            benchlib.check_range("confidence", 1.5, 0.0, 1.0)

    def test_in_range_passes(self):
        self.assertEqual(benchlib.check_range("confidence", 0.5, 0.0, 1.0), 0.5)


class ScriptGuardTests(unittest.TestCase):
    """The scripts themselves carry the guards the audit asked for."""

    root = Path(__file__).resolve().parent.parent

    def _read(self, relative):
        return (self.root / relative).read_text()

    def test_no_bare_torch_load_anywhere(self):
        for script in (self.root / "scripts").glob("*.py"):
            text = script.read_text()
            self.assertNotIn("torch.load(ckpt", text, script.name)
            if "torch.load(" in text:
                self.assertIn("weights_only=True", text, script.name)

    def test_vggt_script_pins_revision_and_hash(self):
        text = self._read("scripts/run_vggt_omega.py")
        self.assertIn("revision=VGGT_REVISION", text)
        self.assertIn("load_checkpoint_safely", text)

    def test_shell_script_quotes_and_propagates_failures(self):
        text = self._read("scripts/run_benchmark.sh")
        self.assertIn('"$BASE/outputs/openvgl"', text)
        self.assertIn("exit 1", text)

    def test_no_assert_validation_in_scripts(self):
        for name in ("run_vggt_omega.py", "run_openvgl.py", "compare.py"):
            text = self._read(f"scripts/{name}")
            self.assertNotIn("assert ", text, name)

    def test_summary_writes_no_absolute_weights_path(self):
        text = self._read("scripts/run_openvgl.py")
        self.assertNotIn('"weights": str(args.weights)', text)


if __name__ == "__main__":
    unittest.main()
