#!/usr/bin/env bash
# Fetch official mistralai/NemoChonk-Nano-95B-A7B-Preview weights into the git-ignored
# weights/hf directory and optionally repack into weights/repacked.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_DIR="${1:-$REPO_ROOT/weights/hf}"
REPACK_DIR="${2:-$REPO_ROOT/weights/repacked}"

mkdir -p "$HF_DIR"
echo "[fetch_weights] Downloading mistralai/NemoChonk-Nano-95B-A7B-Preview -> $HF_DIR"
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$HF_DIR"

if [[ "${REPACK:-1}" == "1" ]]; then
    echo "[fetch_weights] Repacking -> $REPACK_DIR"
    python3 "$REPO_ROOT/tools/repack.py" --src "$HF_DIR" --out "$REPACK_DIR"
fi
