# Poisson Rouge

## Project Goal

1. **Run a 95B model natively on a 32 GiB Apple M5 Mac**: Run `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active, ~55 GiB text-only) up to **128K context (`131,072` tokens)** on a 32 GiB laptop without locking up macOS—by exploiting both the **model** (native MXFP4 latent experts, pre-mixer shortcut MoE prefetching, tiny $O(1)$ GDP states, 1-KV-head SparseMQA, disk-offloadable embeddings, surgical FP4-F16 trunk) and **macOS / Metal 4** (Mach VM zero-copy slabs, `MTLIOCommandQueue`, Clock-LFU caching, prefill ring isolation, M5 Neural Accelerators `mpp::tensor_ops::matmul2d`, and `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` shrinking).
2. **Low-level memory & I/O experimentation lab**: Keep the engine as a small, readable **C11 + ARC Objective-C + Metal 4.0** codebase tailored to this chip and model, where every precision and kernel choice is measured against exact full-vocabulary NLL/KL and real-weight benchmarks.
3. **Native stateful NDJSON daemon**: Expose a minimal local AF_UNIX socket (`--serve-sock`) and stdio (`--serve-stdio`) NDJSON protocol with delta-only `append`, native Tekken `think`/`content`/`tool` token tagging, explicit `.prckpt` checkpoint/restore branching, `subscribe` event fan-out (for CoT sidecar observers & live telemetry), and non-blocking `cancel`—keeping the engine hot in RAM while harnesses/UIs iterate freely.

## Documentation & Results

- [SPEC.md](SPEC.md) — Current-state architecture specification (hardware baseline, exact model geometry, 4-tier memory & binary formats, Metal 4.0 pipeline, and 128K performance baseline).
- [docs/APP_AND_UI_DESIGN.md](docs/APP_AND_UI_DESIGN.md) — Native RAD-style desktop workbench & agent harness design notes.
- [docs/DECISIONS.md](docs/DECISIONS.md) — Measured architecture decisions, tradeoffs, and reproduction fingerprints.
- [docs/LOG.md](docs/LOG.md) — Full chronological M0–M9 experiment & benchmark journal.
- [docs/HARNESS_AND_MEMORY_IDEAS.md](docs/HARNESS_AND_MEMORY_IDEAS.md) — Native harness, observability, and layered working-memory design notes.
- [docs/params.json](docs/params.json) & [docs/tensor_manifest.json](docs/tensor_manifest.json) — Upstream config and full 60,861-tensor manifest fetched via HTTP Range requests.

## Quick Build & Run (macOS 26+, Apple Silicon)

```bash
make                     # Build M1 harness, M2 kernel suite, M3 44-block engine, and C11 tokenizer
make check               # Full gate: zero-warning build, 15 kernel suites, BF16 + MXFP8 44-block
                         #   smoke/feature parity, and Python + tokenizer self-tests

# Download official NemoChonk-Nano weights (~59 GiB) & repack into git-ignored weights/
make fetch-weights
make repack              # Lossless BF16 trunk (7.85 GiB) + native MXFP4 experts (44.625 GiB)
make repack-mxfp8        # Optional: Mixed BF16/MXFP8 trunk (4.77 GiB)
make repack-fp4-trunk    # Daily driver: Surgical FP4-F16 trunk (2.85 GiB, +48 cached chunks, 128K ready)
make repack-mtp          # Optional native MTP sidecars (80 MiB trunk + 1.6 GiB experts -> +22-49% decode speedup)
make repack-vision       # Optional native Pixtral vision encoder (on-demand ~400 MiB, 0 MiB when idle)

# Native macOS RAD-style Workbench App (Vault Editor, Backlinks, Sessions, Wake/Sleep Nano, Trace & KV X-Ray)
make app                 # Build native C11 + ObjC ARC + Metal desktop app (build/poisson_rouge_app)
./build/poisson_rouge_app
./verify_app.sh          # Full 6-gate app & engine verification (unit tests, server, live E2E, Retina UI, vision parity)

# Exact full-vocabulary NLL/KL + fresh-process speed & C11/tool-call gate
uv run --no-project --with numpy --with mistral-common python3 tools/eval_precision.py \
    --model-dir weights/repacked --chunks 44 --save-ref-dir /tmp/pr_ref_bf16
uv run --no-project --with numpy --with mistral-common python3 tools/eval_precision.py \
    --model-dir weights/repacked-fp4-trunk --chunks 48 --ref-dir /tmp/pr_ref_bf16

# Standalone zero-Python C11 inference with warm-start expert profile
./build/poisson_rouge --model-dir weights/repacked-fp4-trunk --tekken weights/hf/tekken.json \
    --profile weights/cache_profile.bin --chunks 48 --max-seq 131072 \
    --prompt "Explain Mach VM zero-copy buffers."

# Start persistent native NDJSON Unix-socket daemon (32K default working window; hybrid ngram-4 + MTP-1 active automatically)
./build/poisson_rouge --model-dir weights/repacked-fp4-trunk --tekken weights/hf/tekken.json \
    --profile weights/cache_profile.bin --checkpoint-dir weights/checkpoints \
    --chunks 48 --max-chunks 56 --max-seq 32768 --spec-draft 4 --mtp-depth 1 \
    --serve-sock /tmp/poisson-rouge.sock

# Interactive multi-turn chat over the running daemon (or add --spawn to run standalone without a separate daemon)
python3 tools/pr_client.py --chat
```
