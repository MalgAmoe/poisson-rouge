#!/usr/bin/env bash
# Fetch official mistralai/NemoChonk-Nano-95B-A7B-Preview weights into the git-ignored
# weights/hf directory. Convert them with `make repack-fp4-trunk` or `make repack-native` afterwards.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_DIR="${1:-$REPO_ROOT/weights/hf}"

mkdir -p "$HF_DIR"
echo "[fetch_weights] Downloading mistralai/NemoChonk-Nano-95B-A7B-Preview -> $HF_DIR"
uvx --from huggingface_hub hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$HF_DIR"
