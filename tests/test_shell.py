"""End-to-end tests for scripts/run_benchmark.sh.

Standard library only. The benchmark script is copied into a folder
whose path contains spaces, with a stub python and a stub nvidia-smi,
and run for real under bash. Run from the repository root:

    python3 -m unittest discover -s tests -v
"""
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STUB_PYTHON = """#!/bin/bash
# Succeeds for every stage except the one named in STUB_FAIL.
for a in "$@"; do
  case "$a" in
    *"$STUB_FAIL") exit 3 ;;
  esac
done
exit 0
"""

STUB_SMI = """#!/bin/bash
echo "stub-gpu, 0, 16384"
echo 0
exit 0
"""

SLOW_PYTHON = """#!/bin/bash
sleep 60
"""


def _write_executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class BenchmarkShellTests(unittest.TestCase):
    def _run_benchmark(self, fail_stage):
        tmp = tempfile.mkdtemp(prefix="bench mark ")
        self.addCleanup(shutil.rmtree, tmp, True)
        base = Path(tmp) / "bench mark"
        (base / "scripts").mkdir(parents=True)
        shutil.copy(ROOT / "scripts" / "run_benchmark.sh", base / "scripts")
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        stub_py = bin_dir / "stub-python"
        _write_executable(stub_py, STUB_PYTHON)
        _write_executable(bin_dir / "nvidia-smi", STUB_SMI)
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["PYTHON"] = str(stub_py)
        env["STUB_FAIL"] = fail_stage
        result = subprocess.run(
            ["bash", str(base / "scripts" / "run_benchmark.sh")],
            capture_output=True, text=True, env=env, timeout=120,
        )
        log = (base / "logs" / "benchmark.log").read_text()
        return result, log, base

    def test_failing_stage_fails_the_run(self):
        result, log, _ = self._run_benchmark("run_vggt_omega.py")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("vggt exit=3", log)
        self.assertIn("compare=0", log)

    def test_all_stages_passing_succeeds_from_a_spaced_path(self):
        result, log, base = self._run_benchmark("no-such-stage")
        self.assertEqual(result.returncode, 0, log)
        self.assertIn("openvgl exit=0", log)
        self.assertTrue((base / "outputs" / "openvgl").is_dir())
        self.assertTrue((base / "outputs" / "vggt-omega").is_dir())

    def test_term_signal_ends_the_run(self):
        # A signal must end the run, not just reap the sampler and
        # carry on: after SIGTERM the script exits 143 promptly and
        # no later stage ever starts.
        tmp = tempfile.mkdtemp(prefix="bench sig ")
        self.addCleanup(shutil.rmtree, tmp, True)
        base = Path(tmp) / "bench sig"
        (base / "scripts").mkdir(parents=True)
        shutil.copy(ROOT / "scripts" / "run_benchmark.sh", base / "scripts")
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        slow_py = bin_dir / "slow-python"
        _write_executable(slow_py, SLOW_PYTHON)
        _write_executable(bin_dir / "nvidia-smi", STUB_SMI)
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["PYTHON"] = str(slow_py)
        proc = subprocess.Popen(
            ["bash", str(base / "scripts" / "run_benchmark.sh")],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        log = base / "logs" / "benchmark.log"
        deadline = time.time() + 30
        while time.time() < deadline:
            if log.exists() and "--- OpenVGL ---" in log.read_text():
                break
            time.sleep(0.2)
        # Like a terminal: the signal goes to the whole group.
        os.killpg(proc.pid, signal.SIGTERM)
        returncode = proc.wait(timeout=30)
        text = log.read_text()
        self.assertEqual(returncode, 143)
        self.assertNotIn("--- VGGT-Omega ---", text)
        self.assertNotIn("BENCHMARK END", text)

    def test_sampler_is_reaped(self):
        # After a successful run no sampler process from this script
        # may survive: the log's END line is written only after the
        # EXIT trap has waited for the sampler.
        _, log, _ = self._run_benchmark("no-such-stage")
        self.assertIn("BENCHMARK END", log)

    def test_sampler_stops_writing_after_the_run_is_signalled(self):
        # Direct evidence, not a log line: while the run is alive its
        # sampler appends to the video memory CSV every 2 seconds;
        # after the run is signalled and exits, the file must stop
        # growing, which can only happen if the sampler is dead.
        tmp = tempfile.mkdtemp(prefix="bench reap ")
        self.addCleanup(shutil.rmtree, tmp, True)
        base = Path(tmp) / "bench reap"
        (base / "scripts").mkdir(parents=True)
        shutil.copy(ROOT / "scripts" / "run_benchmark.sh", base / "scripts")
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        slow_py = bin_dir / "slow-python"
        _write_executable(slow_py, SLOW_PYTHON)
        _write_executable(bin_dir / "nvidia-smi", STUB_SMI)
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["PYTHON"] = str(slow_py)
        proc = subprocess.Popen(
            ["bash", str(base / "scripts" / "run_benchmark.sh")],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        csv = base / "logs" / "openvgl-vram.csv"
        deadline = time.time() + 30
        while time.time() < deadline:
            if csv.exists() and len(csv.read_text().splitlines()) >= 3:
                break
            time.sleep(0.3)
        self.assertTrue(csv.exists(), "sampler never wrote its CSV")
        os.killpg(proc.pid, signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=30), 143)
        lines_at_exit = len(csv.read_text().splitlines())
        time.sleep(5)
        self.assertEqual(len(csv.read_text().splitlines()), lines_at_exit)


if __name__ == "__main__":
    unittest.main()
