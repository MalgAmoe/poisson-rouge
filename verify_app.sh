#!/bin/sh
# Poisson Rouge — Single-Command App & Engine Verification Gate (AudioDigger-style)
set -eu
cd "$(dirname "$0")"

OUT_DIR="${PR_INSPECT_DIR:-/tmp/pr_inspect_ui}"

echo "=== 1. Build native app + engine + inspector + vision test (0 warnings) ==="
make app build/inspect_ui build/test_app_tools build/test_app_e2e build/test_vision

echo "=== 2. C11 Tool, Parser, Notes, Seatbelt, Vision-Tool & Browser-Gate Unit Tests ==="
./build/test_app_tools
make test-app-context

echo "=== 3. Native NDJSON Server Suite ==="
make test-server

echo "=== 4. Live AF_UNIX Engine + Tekken E2E (>8KB tokenize + multi-turn + history) ==="
make test-app-e2e

echo "=== 5. Headless Offscreen Metal UI Scenarios (PNG + JSON + Geometry Assertions) ==="
./build/inspect_ui "$OUT_DIR" all 2 || {
    rc=$?
    if [ "$rc" -eq 77 ]; then
        echo "[verify_app] Metal unavailable in sandbox (exit 77); skipped GPU snapshots"
        exit 0
    fi
    exit "$rc"
}

echo "=== 6. Native Pixtral Vision Metal vs Python Numerical Parity (+ 30-layer real weights) ==="
python3 tools/test_vision_parity.py build/test_vision

echo "=== ALL VERIFICATION CHECKS PASSED (snapshots in $OUT_DIR) ==="
