# Poisson Rouge — Architecture Decisions

Concise record of why the engine is shaped the way it is, backed by direct measurements on **Apple M5 (32 GiB Unified Memory, macOS 26.2)** running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`**.

---

## 1. Host Language: C11 + Single `-fobjc-arc` `.m` Driver + Metal 4.0
- **Choice**: Keep host logic in plain C11 (`src/*.c`), isolate Apple Metal 4 / `MTLIOCommandQueue` / `libdispatch` inside two thin ARC Objective-C files (`src/metal_backend.m`, `src/metal_kernels.m`), and share exact struct layouts with MSL via [include/shared_types.h](include/shared_types.h).
- **Why**: Zero FFI binding lag on macOS 26.2 Metal 4 APIs (`MTL4CommandQueue`, `MetalPerformancePrimitives`), direct `<mach/mach_vm.h>` access, ARC solely on async GPU/IO lifetimes, and sub-second `xcrun clang` builds with zero dependencies.

## 2. Dynamic Expert Cache: Path A (Mach VM Slabs) Default; Path B (Placement Sparse) Retained for Experiments
- **Choice**: Default inference uses **Path A** (`vm_allocate` + `newBufferWithBytesNoCopy` 255 MiB chunks + 57 KiB `gpuAddress` lookup table). **Path B** (`MTLHeapTypePlacement` 44.6 GiB virtual sparse buffer) remains in [src/cache.c](src/cache.c) and [bench/bench_io_cache.c](bench/bench_io_cache.c).
- **Why**: Measured head-to-head on M5, Path A is **30–40% faster** (`0` GPU sparse-tile remap overhead), supports **~20 µs CPU `memcpy` hot-slot salvage** on memory-pressure shrink, and reaches **87.0% real cache hit rate** (`11.32 tok/s`) with only 24.6% of experts (`3,520 / 14,336`) resident in `10.96 GiB`. Path B is kept for future `256K–1M` demand-paged KV experiments.

## 3. Trunk Format: Mixed BF16 / Local RTN MXFP8 (`~4.8 GiB`) over Pure BF16 (`7.85 GiB`)
- **Choice**: Repack heavy 2D trunk projections to local RTN OCP MXFP8 (`FP8 E4M3FN` + `UE8M0` block-32 scale) via `make repack-mxfp8`, while keeping `output.weight` (`lm_head`), norms/conv1d, GDP `w_decay`/`w_beta`, DSA indexer `wk`/`weights_proj`, MoE router `gate`, and disk-offloaded `tok_embeddings.bin` (`6 KiB` `pread`) in BF16/FP32 (matching upstream unquantized exclusions).
- **Why**: Saves **`~3.0 GiB`** of pinned RAM (~960 extra cached experts) while keeping precision-sensitive routing/gating/head weights in BF16 (`output.weight` stays BF16; the `2.01×` MXFP8 `lm_head` figure in `test_kernels` is an isolated kernel microbenchmark, not active on the packed BF16 head). Preserves **10/10 exact top-10 rank match** (`#1 ' Paris' = 18.1613` vs `18.2879`) and **32/32 identical greedy tokens** on real 95.2B weights.

## 4. Prefill Compute: M5 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d` BF16×BF16→FP32)
- **Choice**: Use Metal 4 `mpp::tensor_ops::matmul2d` (`64×64×32` for trunk, `32×64×32` for grouped MXFP4 experts) with `bfloat` tiles and FP32 accumulation, paired with `atomic<float>` packed `W1`/`W2` waves and a `2×48`-slot (`306 MiB`) Tier-3 prefill ring with double-half pre-mixer NVMe prefetch.
- **Why**:
  - `bfloat` preserves full FP32 exponent range (`2^-126..2^+127`) so UE8M0 block scales never overflow/underflow, while matching FP8/MXFP4 mantissa precision losslessly.
  - Hits **`6.20 TFLOPS`** (`2.41×` faster than `simdgroup_float8x8`), driving real 95.2B prefill from `12 tok/s` (`B=1`) → **`199.3 tok/s`** (`B=1536`, `7.71 s`) and **`281.9 tok/s`** (`B=4096`, `14.53 s`) with `0.0019` real logit diff.
  - Rejected `simdgroup_half8x8`: measured only `0.6%` faster while shifting real logits by `0.06`.

## 5. SparseMQA KV Cache & Prefix State: 16-Bit FP16 (`10 KiB/tok`) + `.prstate` v2
- **Choice**: Store all 8 SparseMQA layers' `kv_k_idx`, `kv_k`, `kv_v` as IEEE FP16 (`half4`) in Shared unified memory, and persist content-addressed prefix states (GDP `30.2 MiB` FP32 + FP16 KV) to disk as `.prstate` v2 (`--prefix-cache-dir`), auto-pruning obsolete-version files on startup.
- **Why**: Halves KV RAM and disk cache (`64K` context = **`640 MiB`**, `128K` = **`1.25 GiB`**), speeds up 8K DSA indexer **`3.57×`** (`0.061 ms`) and SparseMQA decode **`1.53×`** (`0.146 ms`), keeps real 95B logit drift to **`0.0001`**, and restores a 7,819-token prefix from NVMe in **`30–79 ms`**.

## 6. Multitasking Politeness: Elastic Tier-2 Cache + `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`
- **Choice**: Start at Balanced (`44` chunks = `10.96 GiB`, `~16 GiB` total process footprint, `OS pressure = 1`), gently auto-grow up to `--max-chunks 56` when OS pressure is Normal with `>= 2.5 GiB` headroom below `recommendedMaxWorkingSetSize`, and hard-release coldest chunks immediately on `WARN`/`CRITICAL`.
- **Why**: Gives near-Dedicated speed when the laptop is idle without ever pushing macOS into SSD swap (which would starve both other apps and expert streaming).

## 7. Agent Bridge Boundary: Thin Python `vibe_bridge.py` (`mistral-common`) + `SIGUSR1` Cancel
- **Choice**: Keep the OpenAI `/v1/chat/completions` + SSE bridge in [tools/vibe_bridge.py](tools/vibe_bridge.py) over a persistent `--serve-stdio` child (`4096` default `max_tokens`, `SIGUSR1` abort in `94 ms`, `"developer"` role & 9-char `tool_call_id` normalization), while keeping a standalone zero-Python C11 `tekken.json` CLI in [src/tokenizer.c](src/tokenizer.c).
- **Why**: Python overhead is `< 0.5%` at `11 tok/s`, and `mistral-common` guarantees exact Mistral v15 `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]` framing across Mistral Vibe, Pi, and other OpenAI-compatible agents without duplicating fast-moving chat-template rules in C.

## 8. Speculative Decoding on a 512-Expert MoE: Micro-Batch FP32 Kernels + 4–5-Gram Drafting + Startup Mach VM Guard
- **Choice**: Pair prompt-lookup n-gram drafting (`--spec-draft 4`, requiring `4–5`-gram matches) with exact-FP32 register-tiled micro-batch kernels (`bf16_microbatch`, `fp8_e4m3_microbatch`, `mxfp4_expert_w1/w2_microbatch` for `tok_count <= 8`), a fused single-CB small-batch MoE pass that admits misses into Tier 2 (`pr_cache_admit_and_load_batch`) while overlapping Shared Expert with NVMe I/O, independent per-ring-half `MTLSharedEvent`s (`prefill_io_event[2]`), per-step GDP/conv state capture for O(1) rollback, a 256-entry constant FP8 E4M3 LUT (`+3.6%`), and a startup Mach VM admission guard (`pr_vm_available_bytes()`).
- **Why**:
  - A naive dense-style port (`32`-row BF16 MPP tiles + 3-gram drafting) regressed on 95.2B MoE (`~370 ms` per `B=5` verify step, `0.83×` at `T=0.7`, greedy drift from BF16 activation truncation).
  - Switching `tok_count <= 8` experts to exact-FP32 register-tiled micro-batch kernels + single-CB overlap cut `B=5` verify **`2.2×`** (`~370 ms → ~171 ms`), restored **400/400 exact greedy token parity**, and delivered real 95.2B speedups across every workload: **`1.58×`** (`10.25 → 16.18 tok/s`, `86.9%` acceptance) on a 400-token Makefile edit, **`1.08×`** on novel prose, and **`1.09×`** at `T=0.7`.
