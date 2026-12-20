# Poisson Rouge

## Project Goal

1. **Run a 95B model natively on a 32 GiB Apple M5 Mac**: Run `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active, ~55 GiB text-only) on this 32 GiB laptop without destroying accuracy or locking up macOS—by exploiting every quirk of both the **model** (native MXFP4 latent experts, pre-mixer shortcut MoE prefetching, tiny $O(1)$ GDP states, 1-KV-head SparseMQA, disk-offloadable embeddings, official MXFP8 trunk) and **macOS / Metal 4** (Mach VM zero-copy slabs, placement sparse buffers, `MTLIOCommandQueue`, Clock-LFU caching, prefill ring isolation, and `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` shrinking).
2. **Low-level memory & I/O experimentation lab**: Keep the engine as a small, readable **C11 + single `-fobjc-arc` `.m` driver + Metal 4.0** codebase tailored specifically to this chip and model, where every design decision is measured rather than guessed.
3. **Real-world agentic proof**: Wire the finished engine into **Mistral Vibe** (via a thin OpenAI `/v1/chat/completions` + `mistral-common` shim) as a real coding-agent stress test, not just toy prompts.

## Documentation & Results

- [docs/DECISIONS.md](docs/DECISIONS.md) — Concise ADR summary of key measured architecture decisions (Path A vs B, MXFP8, M5 MPP `matmul2d`, FP16 KV, `.prstate` v2, elastic cache).
- [SPEC.md](SPEC.md) — Hardware baseline, verified M0 model geometry, 4-tier memory design, experiment matrix (E1–E6), and measured M1–M5 benchmark results.
- [docs/params.json](docs/params.json) & [docs/tensor_manifest.json](docs/tensor_manifest.json) — Upstream config and full 60,861-tensor manifest fetched via HTTP Range requests.

## Quick Build & Run (macOS 26+, Apple Silicon)

```bash
make                     # Build M1 harness, M2 kernel suite, M3 44-block engine, and C11 tokenizer
make test-kernels        # Run FP64 parity & M5 microbenchmarks for all 15 kernel suites (20 shaders)
make test-tokenizer      # Run native C11 n4-v6 tekken.json tokenizer round-trip test
make test-python         # Run repack.py (BF16+MXFP8) & vibe_bridge.py streaming parser self-tests
make smoke-44            # End-to-end 44-block smoke test + prefill isolation + warm-start profile test

# Run M1 memory & NVMe I/O experiments (E1–E5) on a synthetic experts file
./build/bench_io_cache create build/synth_experts.bin 2048
./build/bench_io_cache all build/synth_experts.bin

# Download official NemoChonk-Nano weights (~59 GiB) & repack into git-ignored weights/
make fetch-weights
make repack              # Lossless BF16 trunk (~7.95 GiB) + MXFP4 experts (44.625 GiB)
make repack-mxfp8        # Optional: Official MXFP8 trunk (~4.8 GiB) for +1,000 more cached experts

# Standalone zero-Python C11 inference with warm-start expert profile
./build/poisson_rouge --model-dir weights/repacked --tekken weights/hf/tekken.json \
    --profile weights/cache_profile.bin --chunks 44 --prompt "Explain Mach VM zero-copy buffers."

# Inspect top-10 logits & greedy output (M3.5 parity check)
uv run --with mistral-common python3 tools/verify_parity.py --model-dir weights/repacked --tekken weights/hf/tekken.json

# Start OpenAI /v1/chat/completions server (with streaming [THINK] + [TOOL_CALLS] + on-disk prefix cache) for Mistral Vibe (M4)
uv run --no-project --with mistral-common python3 tools/vibe_bridge.py \
    --model-dir weights/repacked-mxfp8 --tekken weights/hf/tekken.json \
    --profile weights/cache_profile.bin --prefix-cache-dir weights/prefix_cache \
    --chunks 44 --max-chunks 56 --max-seq 65536 --port 8080
```
