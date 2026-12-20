# Poisson Rouge

## Project Goal

1. **Run a 95B model natively on a 32 GiB Apple M5 Mac**: Run `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active, ~55 GiB text-only) up to **128K context (`131,072` tokens)** on a 32 GiB laptop without locking up macOS—by exploiting both the **model** (native MXFP4 latent experts, pre-mixer shortcut MoE prefetching, tiny $O(1)$ GDP states, 1-KV-head SparseMQA, disk-offloadable embeddings, surgical FP4-F16 trunk) and **macOS / Metal 4** (Mach VM zero-copy slabs, `MTLIOCommandQueue`, Clock-LFU caching, prefill ring isolation, M5 Neural Accelerators `mpp::tensor_ops::matmul2d`, and `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` shrinking).
2. **Low-level memory & I/O experimentation lab**: Keep the engine as a small, readable **C11 + ARC Objective-C + Metal 4.0** codebase tailored to this chip and model, where every precision and kernel choice is measured against exact full-vocabulary NLL/KL and real-weight benchmarks.
3. **OpenAI-compatible agent bridge**: Expose `/v1/chat/completions` (streaming `[THINK]` + `[TOOL_CALLS]` + `.prstate` v3 on-disk prefix cache) for **Mistral Vibe**, **Pi**, and other OpenAI-compatible clients.

## Documentation & Results

- [docs/DECISIONS.md](docs/DECISIONS.md) — Measured architecture decisions (Path A vs B, surgical FP4-F16 trunk & UE8M0 tradeoff, parked sub-4-bit expert factorial, 128K prefill/decode kernels, FP16 KV + `.prstate` v3, elastic cache, reproduction fingerprints).
- [SPEC.md](SPEC.md) — Hardware baseline, verified M0 model geometry, 4-tier memory design, experiment matrix (E1–E6), and measured M1–M7 benchmark logs.
- [docs/params.json](docs/params.json) & [docs/tensor_manifest.json](docs/tensor_manifest.json) — Upstream config and full 60,861-tensor manifest fetched via HTTP Range requests.

## Quick Build & Run (macOS 26+, Apple Silicon)

```bash
make                     # Build M1 harness, M2 kernel suite, M3 44-block engine, and C11 tokenizer
make check               # Full gate: zero-warning build, 15 kernel suites (normal + PR_LEGACY_PREFILL=1),
                         #   BF16 + MXFP8 44-block smoke/feature parity, Python & tokenizer self-tests

# Download official NemoChonk-Nano weights (~59 GiB) & repack into git-ignored weights/
make fetch-weights
make repack              # Lossless BF16 trunk (7.85 GiB) + native MXFP4 experts (44.625 GiB)
make repack-mxfp8        # Optional: Mixed BF16/MXFP8 trunk (4.77 GiB)
make repack-fp4-trunk    # Daily driver: Surgical FP4-F16 trunk (2.85 GiB, +48 cached chunks, 128K ready)

# Exact full-vocabulary NLL/KL + fresh-process speed & C11/tool-call gate
uv run --no-project --with numpy --with mistral-common python3 tools/eval_precision.py \
    --model-dir weights/repacked --chunks 44 --save-ref-dir /tmp/pr_ref_bf16
uv run --no-project --with numpy --with mistral-common python3 tools/eval_precision.py \
    --model-dir weights/repacked-fp4-trunk --chunks 48 --ref-dir /tmp/pr_ref_bf16

# Standalone zero-Python C11 inference with warm-start expert profile
./build/poisson_rouge --model-dir weights/repacked-fp4-trunk --tekken weights/hf/tekken.json \
    --profile weights/cache_profile.bin --chunks 48 --max-seq 131072 \
    --prompt "Explain Mach VM zero-copy buffers."

# Start OpenAI /v1/chat/completions server (defaults: --chunks 48 --max-chunks 56 --max-seq 131072 --spec-draft 4)
uv run --no-project --with mistral-common python3 tools/vibe_bridge.py \
    --model-dir weights/repacked-fp4-trunk \
    --profile weights/cache_profile.bin \
    --prefix-cache-dir weights/prefix_cache
```
