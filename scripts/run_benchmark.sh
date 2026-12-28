#!/bin/bash
# OpenVGL vs VGGT-Omega benchmark on one 16 GB graphics card.
# Runs both models solo, back to back, on identical input, with a
# 1-second whole-card memory sampler beside each run.
#
# Layout expected under the benchmark folder (this repo's parent):
#   upstream/            OpenVGL code, cloned, unmodified
#   weights/             openvgl.safetensors + confidence.safetensors
#   inputs/room-54/      the 54 keyframes (frame_*.jpg)
#   outputs/             created by the run
#
# Set PYTHON to the interpreter of an environment that carries
# PyTorch, the VGGT-Omega package, safetensors, numpy, Pillow, einops.
# Hugging Face access is offline by default: the VGGT-Omega checkpoint
# must already be in the local cache. Set HF_HUB_OFFLINE=0 once,
# explicitly, for a first download.
set -u
BASE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
SCENE="$BASE/inputs/room-54"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
# No bytecode caches are written anywhere in a run: a cache inside
# the upstream tree would fail its cleanliness proof on the next run,
# and a crafted one can shadow its source file.
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$BASE/outputs/openvgl" "$BASE/outputs/vggt-omega" "$BASE/logs"
LOG="$BASE/logs/benchmark.log"
exec >>"$LOG" 2>&1
echo "=== BENCHMARK START $(date -Iseconds) ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

sample() { # $1 = csv path
  echo "timestamp,used_mib" > "$1"
  while true; do
    echo "$(date +%s),$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" >> "$1"
    sleep 1
  done
}

peak() { awk -F, 'NR>1 && $2>m {m=$2} END {print m+0}' "$1"; }

# The sampler is a background child: it is always killed AND waited
# for, so it can never be left running or left as a zombie. A signal
# also ends the run: the trap reaps the sampler and then exits with
# the signal's conventional code, instead of carrying on to the next
# stage as a bare trap handler would.
SAMPLER=""
stop_sampler() {
  if [ -n "$SAMPLER" ]; then
    kill "$SAMPLER" 2>/dev/null
    wait "$SAMPLER" 2>/dev/null
    SAMPLER=""
  fi
}
trap stop_sampler EXIT
trap 'stop_sampler; exit 130' INT
trap 'stop_sampler; exit 143' TERM

echo "--- OpenVGL ---"
sample "$BASE/logs/openvgl-vram.csv" & SAMPLER=$!
"$PY" "$BASE/scripts/run_openvgl.py" "$SCENE" --weights "$BASE/weights" --out "$BASE/outputs/openvgl"
RC_OV=$?
stop_sampler
echo "openvgl exit=$RC_OV peak_card_mib=$(peak "$BASE/logs/openvgl-vram.csv")"

echo "--- VGGT-Omega ---"
sample "$BASE/logs/vggt-vram.csv" & SAMPLER=$!
"$PY" "$BASE/scripts/run_vggt_omega.py" "$SCENE" --out "$BASE/outputs/vggt-omega"
RC_VG=$?
stop_sampler
echo "vggt exit=$RC_VG peak_card_mib=$(peak "$BASE/logs/vggt-vram.csv")"

echo "--- compare (CPU) ---"
"$PY" "$BASE/scripts/compare.py" --openvgl "$BASE/outputs/openvgl" --vggt "$BASE/outputs/vggt-omega" --out "$BASE/outputs/comparison.json"
RC_CMP=$?

echo "=== BENCHMARK END $(date -Iseconds) openvgl=$RC_OV vggt=$RC_VG compare=$RC_CMP ==="
# A failed stage fails the whole run: the exit code is never masked.
if [ "$RC_OV" -ne 0 ] || [ "$RC_VG" -ne 0 ] || [ "$RC_CMP" -ne 0 ]; then
  exit 1
fi
