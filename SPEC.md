# Poisson Rouge — v0.1 Research & Architecture Spec

An experimental **C11 + Metal 4** inference and memory-management engine built specifically to run **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano, 95.2B total / 6.7B active) on a **32 GiB Apple M5 Mac** while keeping the machine usable for everyday multitasking.

This document defines **what we know, what is still unknown, and the concrete experiments** that will decide the final architecture before we lock into full kernel implementation.

---

## 1. Verified Hardware & SDK Baseline (Measured on This Machine)

Probed directly on the target laptop (macOS 26.2, Xcode SDK 26.2):

| Property | Measured Value | Design Implication |
| --- | --- | --- |
| **Chip / RAM** | Apple M5, **32.00 GiB** unified memory (153.6 GB/s) | Total process footprint must stay polite under OS pressure |
| **`recommendedMaxWorkingSetSize`** | **24.96 GiB** (`26,800,603,136` B) | Hard ceiling for dedicated profile; target ~15–22 GiB balanced |
| **`maxBufferLength` (regular)** | **18.72 GiB** (`20,100,448,256` B) | Regular `MTLBuffer`s cannot span the full ~45 GB expert file |
| **Metal 4 Placement Sparse Buffer** | **48 GiB virtual OK (`allocatedSize = 0`)** | One virtual sparse buffer *can* cover all 14,336 experts with 0 initial RAM |
| **Supported `MTLSparsePageSize`** | **16 KiB**, **64 KiB**, **256 KiB** | **16 KiB alignment matches both Mach VM pages and Metal 4 sparse tiles** |
| **Metal Families** | Metal 3 + **Metal 4 (`macos 26.0+`)** | `MTLHeapTypePlacement`, `MTL4CommandQueue`, `MTL4UpdateSparseBufferMappingOperation`, `MTLIOCommandQueue`, `MTLIOScratchBufferAllocator`, `MTLResidencySet`, `MTLTensor` all present |
| **`MTLTensor` Data Types (SDK 26.2)** | FP32, FP16, BF16, INT8/U8, INT16/U16, INT32/U32 | No native FP4/E8M0 `MTLTensor` plane in SDK 26.2 (that is macOS 27 / MSL 4.1); MXFP4 + E8M0 block dequantization runs in `.metal` kernels |
| **Free SSD Space** | **453 GiB** available | Plenty of room for raw HF checkpoint + repacked binaries + synthetic benchmarks |
| **Toolchain** | `xcrun clang` (Apple Clang 17.0.0) + `xcrun -sdk macosx metal` (32023.864) | **Must use `xcrun clang`**, not Homebrew Clang 22 on `PATH`, for `.m` / ARC / SDK 26.2 headers. Offline `.metallib` builds (`-std=metal4.0`) work out of the box. |

---

## 2. Target Model: `NemoChonk-Nano-95B-A7B-Preview` (M0 Verified Ground Truth)

Verified directly from upstream [docs/params.json](docs/params.json) and all 4 safetensors shard headers ([docs/tensor_manifest.json](docs/tensor_manifest.json), 60,861 tensors total, fetched via HTTP Range requests without downloading weights):

### Exact Geometry (`params.json`)
- **Core dimensions**: `dim = 3072`, `n_layers = 72`, `hidden_dim = 12288`, `vocab_size = 262144` (`tied_embeddings = false`, `unemb_logits_in_fp32 = true`), `max_position_embeddings = 1048576` (1M), `norm_eps = 1e-5`.
- **Hybrid 72-sublayer pattern**:
  `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
  - **32 × Gated DeltaProduct (`M`)**: `n_qk_heads = 24`, `qk_head_dim = 128`, `n_v_heads = 24`, `v_head_dim = 64`, `conv_kernel_size = 4`, `num_householder = 3`, `output_gate = "mamba2"`, `decay = softplus`. **Constant $O(1)$ recurrent state**.
  - **8 × SparseMQA (`*`)**: NoPE MQA (`n_heads = 16`, `n_kv_heads = 1`, `head_dim = 256`) + DSA Lightning Indexer (`n_heads = 4`, `head_dim = 128`, `topk = 2048`, `fp8_indexer = true`, `fp8_kv_cache = true`).
  - **4 × Dense MLP (`-`)**: `ffn_type = "squared_relu"`, `squared_relu_tanh_clamp_scale = 16.0` (2-matrix `w1`/`w2`).
  - **28 × Latent Shortcut MoE (`E`)**: `num_experts = 512`, `num_experts_per_tok = 10`, `expert_latent_dim = 768` (`expert_latent_rms_norm = true`), `expert_hidden_dim = 4096`, `num_shared_experts = 1`, `routed_scale = 3.16`, `renorm_strategy = "NORMALIZED_SIGMOID"`, `use_load_balancing_bias = true` (`router_bias_space = "score"`), `shortcut_moe_pos1 = true`.
- **3-Stream WideResidual**: `num_residuals = 3`, `wide_embedding = false`, `retention.init = 0.999`, `retention.max_forget = 0.1`.
  - **Exact Shortcut-MoE Prefetch**: Routed experts read **pre-mixer** streams (`shortcut_moe_reader`, `shortcut_moe_pre_norm`) while the shared expert reads post-mixer streams—so router logits and async SSD reads for layer $L$'s top-10 experts can launch *before* layer $L$'s GDP/SparseMQA mixer runs.

### Exact Checkpoint Size Breakdown (`58.938 GiB` / `63.284 GB` total)

| Component | Exact Size | Tensors | Notes |
| --- | --- | --- | --- |
| **Routed Experts (`U8` MXFP4)** | **44.625 GiB** (`47,915,728,896` B) | 57,344 | 28 MoE layers × 512 experts × 4 tensors |
| **Text Trunk (BF16 + F32 `qscale`)** | **9.454 GiB** (`10.151` GB) | 1,160 | Breakdown below |
| **Vision Tower + Patch Merger** | **3.110 GiB** (`3.340` GB) | 276 | Stripped in v0.1 |
| **MTP Head (depth 3)** | **1.749 GiB** (`1.878` GB) | 2,081 | Stripped in v0.1 |

#### Single Routed Expert Layout (Exact — Zero Padding!)
Every one of the **14,336** routed experts consists of exactly 4 `U8` tensors (2-matrix ReLU² MLP in 768-dim latent space, `expert_hidden_dim = 4096`, MXFP4 block size 32):
- `w1.weight` (`U8 [4096, 384]`): `1,572,864` B (`1.500 MiB` = 96 × 16 KiB)
- `w1.weight_scale` (`U8 [4096, 24]`): `98,304` B (`0.09375 MiB` = 6 × 16 KiB)
- `w2.weight` (`U8 [768, 2048]`): `1,572,864` B (`1.500 MiB` = 96 × 16 KiB)
- `w2.weight_scale` (`U8 [768, 128]`): `98,304` B (`0.09375 MiB` = 6 × 16 KiB)
- **Total per expert = `3,342,336` bytes (`3.1875 MiB`) = EXACTLY `204 × 16 KiB` = EXACTLY `51 × 64 KiB`!**
  - **Zero wasted padding** for both Mach VM (`16 KiB` pages) and Metal 4 placement sparse buffers (`MTLSparsePageSize16` or `MTLSparsePageSize64`)!
  - **Per-token active experts**: `28 × 10 = 280` experts = **`892.5 MiB`** touched per token.

#### Text Trunk Submodule Breakdown (`9.454 GiB` raw BF16 + `qscale_weight`)
- `layers.*.attention` (32 GDP + 8 SparseMQA): **`4.132 GiB`** (`4,231.51 MiB`)
- `tok_embeddings.weight` (`BF16 [262144, 3072]`): **`1.500 GiB`** (`1,536 MiB`) — **offload candidate**: decode reads only 1 row (`6 KiB`) per token! Keeping this on SSD (`pread` 6 KiB) frees **1.50 GiB** of wired GPU RAM (~480 extra experts) for free.
- `output.weight` (`lm_head`, `BF16 [262144, 3072]`): **`1.500 GiB`** (`1,536 MiB`)
- `layers.*.shared_experts`: **`1.395 GiB`** (`1,428 MiB`)
- `layers.*.ffn` (4 dense MLPs): **`0.598 GiB`** (`612 MiB`)
- `layers.*.routed_expert_down_proj` + `up_proj`: **`0.246 GiB`** (`252 MiB`)
- `layers.*.gate` (routers): **`0.082 GiB`** (`84 MiB`)
- Norms / WideResidual connections / router biases: **`<1 MiB`**

### Weight Strategy (Official Weights vs. Further Compression)
- **Routed experts (`44.625 GiB`)**: Already natively **MXFP4** (4.25 bpw) in the official checkpoint—no re-quantization needed.
- **Trunk options**:
  1. **Official BF16 trunk (`9.45 GiB`, or `7.95 GiB` with `tok_embeddings` on disk)**: Zero quantization noise for M2 parity against `llama.cpp`; leaves **~14–16 GiB** for the expert cache (~4,500–5,100 experts) inside the 24.96 GiB working set. Note: `qscale_weight` (`0.144 GiB` F32) defines the FP8 E4M3 quantization grid ($\max|W/\text{scale}| = 448$), **not** a dequantization multiplier—never multiply BF16 weights by `qscale_weight`.
  2. **Official MXFP8 trunk (`~5.5 GiB`, or `~4.0 GiB` with `tok_embeddings` on disk)**: `params.json` specifies `"qformat_weight": "fp8_e4m3", "use_ue8m0_for_qscales": true, "block_size_in": 32`. Packing the `qscale_weight`-annotated trunk layers to their intended FP8 E4M3 format cuts trunk RAM nearly in half with negligible accuracy loss, buying ~1,200+ extra cached experts (**E6**).

---

## 3. Four-Tier Memory Architecture

| Tier | Role | Target Size (32 GiB M5) | Lifecycle & Strategy |
| --- | --- | --- | --- |
| **Tier 1: Pinned Trunk** | Embeddings, `lm_head`, 32 GDP, 4 Dense, 8 SparseMQA, 28 shared experts, latent projections, router biases | ~8.5 GB (official) / ~5.0 GB (quantized) | Loaded once into `MTLStorageModePrivate` heap + permanent `MTLResidencySet`. Never evicted. |
| **Tier 2: Dynamic Expert Cache** | 14,336 routed MXFP4 experts (~45 GB on disk) competing for RAM | 8–16 GiB (dynamic, 256 MiB chunks) | Flat 57 KiB `expert_to_slot[14336]` table, aging LFU/Clock-LFU eviction, swappable **Path A vs. Path B** backend, shrinks on macOS memory pressure. |
| **Tier 3: Ephemeral Scratch & Prefill Ring** | Activations + double-buffered prompt-prefill expert streaming | ~128–256 MiB | Single `MTLHeap` with manual byte-offset aliasing. Keeps ~45 GB prefill scans from evicting warm decode experts. |
| **Tier 4: Recurrent & KV State** | 32 GDP recurrent states + 8 SparseMQA KV + 4-head indexer | ~0.3–0.6 GiB (≤128K ctx) | Fixed Private buffers for GDP; pinned KV up to 128K; optional placement-sparse + SSD spill for 256K–1M context. |

---

## 4. Core Engineering Stack

- **Host Core (`src/*.c`)**: Plain **C11** — flat structs, explicit memory, zero C++ strict-aliasing or template complexity. Direct access to `<mach/mach_vm.h>`, `<sys/mman.h>`, `<os/lock.h>`, and `pread`/`F_NOCACHE`.
- **Hardware Driver (`src/metal_backend.m`)**: Single Objective-C file compiled with **`-fobjc-arc`** behind a flat C ABI (`include/metal_backend.h`). Owns Metal 4 device/queues, `MTLHeapTypePlacement`, `MTL4UpdateSparseBufferMappingOperation`, `MTLIOCommandQueue`, `MTLResidencySet`, and `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`. ARC eliminates async completion-block lifetime bugs while keeping the C core 100% manual.
- **Shared Types (`include/shared_types.h`)**: Plain C11 structs included directly by `.c`, `.m`, and `.metal` shaders—zero manual struct mirroring.
- **Compute Kernels (`shaders/*.metal`)**: MSL (`-std=metal4.0`).
- **Offline Tools & Test Harness (`tools/*.py`)**:
  - `inspect_hf.py` / `repack.py`: Fetch/verify `params.json` + tensor index, strip vision/MTP, pack `trunk.bin` + contiguous aligned `experts.bin`.
  - `verify_parity.py`: Layer-by-layer logit comparison against `llama.cpp`.
  - `vibe_bridge.py`: Thin OpenAI `/v1/chat/completions` + `mistral-common` shim so we can stress-test the C engine directly with **Mistral Vibe** (`uv run vibe -p ...`).

---

## 5. Experiment Matrix (What We Will Test Before Locking Design)

Rather than guessing on alignment, I/O path, or Path A vs. Path B, **M1** builds a standalone benchmark harness (with synthetic 45 GB expert storage + Zipfian / real routing traces) to measure each question directly on this M5:

### E1 — Storage Alignment & NVMe I/O Path
- **Question**: What alignment stride (`16 KiB` vs `64 KiB` vs `256 KiB`) and I/O mechanism (`4–8 × pread + F_NOCACHE` vs `MTLIOCommandQueue` with `MTLIOPriorityNormal`/`Low` + bounded `MTLIOScratchBufferAllocator`) gives the best sustained random-read throughput and lowest p99 latency on M5 NVMe for 280 × ~3.2 MB reads/token?
- **Metrics**: Effective GB/s, p50/p95/p99 read latency, CPU utilization, OS page-cache pollution (`vmmap -summary` / `fs_usage`), and foreground app responsiveness.

### E2 — Tier 2 Expert Cache Backend: Path A vs. Path B
Both sit behind `include/metal_backend.h` and run the exact same trace:
- **Path A — Mach VM Zero-Copy Slabs (`MTLStorageModeShared`)**:
  - C11 allocates 16 KiB–aligned 256 MiB slabs via `vm_allocate` / `mmap(MAP_NOCACHE)` and wraps them via `newBufferWithBytesNoCopy`.
  - Shaders index experts via a 57 KiB `gpuAddress` table.
  - Enables CPU-side tricks: `F_NOCACHE pread` direct into slab memory, `mach_vm_remap` page aliasing, and ~20 µs CPU `memcpy` hot-slot salvage during shrink.
- **Path B — Metal 4 Placement Sparse Buffer (`MTLStorageModePrivate`)**:
  - Single ~48 GiB virtual `MTLBuffer` (`MTLSparsePageSize16` / `64` / `256`) backed by modular 256 MiB `MTLHeapTypePlacement` heaps.
  - Cache misses map physical tiles via `MTL4CommandQueue updateBufferMappings:heap:operations:count:` and load via `MTLIOCommandQueue` direct-to-Private DMA.
  - Shaders address `(layer, expert_id)` linearly with zero indirection table.
- **Metrics**: Tile-remap / slot-acquire overhead (µs/layer), shader read bandwidth (linear sparse vs `gpuAddress` gather), true memory accounting in `vmmap -summary` (`DIRTY` vs `owned unmapped (graphics)`), and ASan/TSan cleanliness.

### E3 — Eviction Policy, Warm-Start & Prefill Isolation
- **Question**: On a 10–16 GiB cache budget (~22–36% of experts), how much hit-rate lift do we get from **Clock-LFU (aging `freq >>= 1`)** or **TinyLFU** vs. **LRU** on real NemoChonk routing traces?
- **Prefill check**: Verify that routing multi-token prefill scans through a dedicated 128–256 MiB ring buffer leaves the decode cache hit rate completely unaffected immediately after prefill.

### E4 — macOS Multitasking Politeness (`MEMORYPRESSURE`)
- **Question**: Under simulated memory pressure (`memory_pressure` / heavy browser load), how does **Hard Chunk/Heap Release** (`drain → MTLPurgeableStateEmpty → nil`) compare against **Lazy Volatile** (`MTLPurgeableStateVolatile` + content-loss detection)?
- **Metrics**: Time to drop from 16 GiB → 2 GiB on `WARN`/`CRITICAL`, zero OS swap activity, recovery time on `NORMAL`, and anti-oscillation stability.

### E5 — Shortcut-MoE Compute / I/O Overlap
- **Question**: When dispatching real M5 GPU work (synthetic GDP + shared-expert compute ~1 ms/layer) concurrently with async SSD expert fetches via `MTLSharedEvent`, what fraction of SSD latency is actually hidden on M5 unified memory without GPU/I/O contention?

### E6 — Precision & Compression Tradeoffs (Post-Parity)
- **Question**: Once official weights match `llama.cpp` parity, how much real-world tok/s (via higher cache hit rate) do we gain from:
  1. Compressing the pinned trunk (~8.5 GB → ~5.0 GB, +~1,100 cached experts)
  2. Dropping cold or all routed experts from MXFP4 (4.25 bpw) to 2–3 bpw?
- **Quality gate**: Validate tool calling and multi-turn coding accuracy via headless **Mistral Vibe** (`vibe -p ...`).

---

## 6. Proposed Repository Layout & Phased Plan

```text
poisson-rouge/
├── README.md               # Quick build, repack, eval, and bridge launch commands
├── SPEC.md                 # Living research spec & M0–M7 experiment log
├── Makefile                # xcrun clang (Apple Clang) + xcrun metal + make check + ASan/TSan
├── docs/
│   ├── DECISIONS.md        # Measured architecture decisions & reproduction fingerprints
│   ├── params.json         # Upstream NemoChonk-Nano config
│   └── tensor_manifest.json# Full 60,861-tensor safetensors manifest
├── include/
│   ├── shared_types.h      # Plain C11 structs shared across .c, .m, and .metal
│   ├── model_format.h      # On-disk trunk.bin / tok_embeddings.bin / experts.bin ABI
│   ├── metal_backend.h     # Swappable Tier 2 ABI (Path A + Path B), MTLIO, pressure hooks
│   ├── metal_kernels.h     # Batched GPU compute encoder & pipeline declarations
│   ├── vm_slab.h / cache.h / tokenizer.h / model.h
├── src/
│   ├── metal_backend.m     # Objective-C (-fobjc-arc) Metal 4 / MTLIO / libdispatch driver
│   ├── metal_kernels.m     # Objective-C (-fobjc-arc) compute pipelines & command batching
│   ├── vm_slab.c           # Path A: Mach VM allocation, MAP_NOCACHE, F_NOCACHE pread
│   ├── cache.c             # Clock-LFU state machine, slab/tile scheduler, prefill ring
│   ├── tokenizer.c         # Native C11 n4-v6 Tekken tokenizer (ICU regex + BPE)
│   ├── model.c             # 44-block execution graph, WideResidual, .prstate v3, sampling
│   └── main.c              # CLI + --serve-stdio + --verify-features entrypoints
├── shaders/
│   ├── bench_kernels.metal     # M1 I/O & sparse-cache verification kernels
│   └── nemochonk_kernels.metal # Production Metal 4.0 kernels (BF16/MXFP8/FP4/MXFP4/MPP/WY-GDP/Radix)
├── bench/
│   ├── bench_io_cache.c    # M1 harness for Experiments E1–E6
│   ├── test_kernels.c      # 15-suite FP64 parity + M5 microbenchmarks + 128K radix A/B gate
│   └── test_tokenizer.c    # C11 Tekken round-trip verification
└── tools/
    ├── fetch_weights.sh    # Official HF checkpoint downloader
    ├── inspect_hf.py       # Fetch params.json + safetensors index (no 60 GB download)
    ├── repack.py           # Build BF16 / MXFP8 / surgical FP4-F16 trunk.bin + experts.bin
    ├── make_synth_model.py # Tiny 44-block synthetic model generator for smoke tests
    ├── eval_precision.py   # Exact full-vocab FP64 NLL/KL + fresh-process speed + C11/tool gate
    ├── verify_parity.py    # Single-prompt top-10 logit & greedy inspector
    └── vibe_bridge.py      # OpenAI /v1/chat/completions + mistral-common shim (128K default)
```

### Milestones
1. **M0 — Model Geometry Audit (DONE)**:
   Fetched [docs/params.json](docs/params.json) and all 4 safetensors headers ([docs/tensor_manifest.json](docs/tensor_manifest.json), 60,861 tensors) via HTTP Range requests. Verified exact single-expert size (`3,342,336` B = `204 × 16 KiB` = `51 × 64 KiB`, zero padding), `44.625 GiB` total routed experts, and `9.454 GiB` raw text trunk (`1.500 GiB` offloadable `tok_embeddings`).
2. **M1 — Memory & I/O Lab (DONE — Empirical Results Below)**:
   Built `include/shared_types.h`, `include/metal_backend.h`, `src/metal_backend.m`, `src/vm_slab.c`, `src/cache.c`, `shaders/bench_kernels.metal`, and `bench/bench_io_cache.c` (zero warnings on Apple Clang 17 + Metal 4.0). Ran Experiments E1–E5 on this Apple M5.
3. **M2 — Repacker, Core Kernels & Numerical Parity**:
   Build `repack.py` (official MXFP4 experts + lossless trunk first) and implement/verify each kernel in isolation against `llama.cpp`: MXFP4 matvec/matmul, Gated DeltaProduct ($P=3$), SparseMQA + top-2,048 indexer, 3-stream WideResidual, and Latent Shortcut MoE.
4. **M3 — Full Inference Loop + Shortcut Prefetch**:
   Wire the 72-sublayer loop, pre-mixer shortcut router → async NVMe prefetch overlap, prefill ring isolation, and `min_p` sampling.
5. **M4 — Vibe Integration & Compression Experiments (E6)**:
   Connect `tools/vibe_bridge.py` (`mistral-common` + `/v1/chat/completions`) to **Mistral Vibe** for real agentic stress tests, then experiment with trunk quantization and adaptive precision.

---

## 7. M1 Measured Results (Apple M5, 32 GiB, macOS 26.2)

Benchmark file: 2,048 real non-sparse synthetic experts (`6.375 GiB`, `3,342,336` B/expert, head+tail sentinels verified on GPU with `err = 0`).

### E1 — NVMe Random-Read Bandwidth (`10 experts × 60 batches = 2.01 GB`)

| I/O Path | Throughput | p50 | p95 | p99 | Scratch Peak | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| `MTLIO Normal (Shared)` | **7.54 GB/s** | **4.56 ms** | 5.17 ms | 6.59 ms | **0.0 MiB** | 0 |
| `F_NOCACHE pread (8 thr)` | 6.94 GB/s | 4.81 ms | **4.87 ms** | **4.92 ms** | 0.0 MiB | 0 |
| `F_NOCACHE pread (4 thr)` | 6.93 GB/s | 4.81 ms | 4.91 ms | 5.09 ms | 0.0 MiB | 0 |
| `MTLIO Normal (Private)` | 6.58 GB/s | 4.79 ms | 7.81 ms | 9.56 ms | 31.9 MiB | 0 |
| `F_NOCACHE pread (1 thr)` | 5.66 GB/s | 5.80 ms | 6.74 ms | 8.47 ms | 0.0 MiB | 0 |
| `MTLIO Low (Private)` | 4.71 GB/s | 7.10 ms | 11.70 ms | 13.10 ms | 31.9 MiB | 0 |

**Takeaway**: `MTLIO Normal (Shared)` is the fastest NVMe path (**7.54 GB/s**, **0 MiB** staging scratch); `F_NOCACHE pread (4–8T)` has the tightest p99 tail (`4.92 ms`); `MTLIO (Private)` pays a 31.9 MiB internal staging copy.

### E2 — Path A (Mach VM Shared) vs. Path B (Metal 4 `44.625 GiB` Placement Sparse)
*(4 chunks = 320 slots = 1.02 GiB, 60 layers × 10 experts, full 31.9 MiB GPU sweep + sentinel check)*

| Variant | Wall | I/O | Sparse Remap | GPU Sweep | Hit Rate | Δ `phys_footprint` | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Path B (Metal 4 Sparse 16K)** | **217.0 ms** | 159.0 ms | **0.62 ms** (~10 µs/lyr) | **43.2 ms (46.4 GB/s)** | 40.8% | 1,084 MiB | 0 |
| **Path A (Mach VM + MTLIO)** | **226.5 ms** | **119.2 ms** | 0.00 ms | 67.9 ms (29.5 GB/s) | 40.8% | 1,021 MiB | 0 |
| Path A (Mach VM + pread 4T) | 269.8 ms | 124.4 ms | 0.00 ms | 87.7 ms (22.9 GB/s) | 40.8% | 957 MiB | 0 |
| Path B (Metal 4 Sparse 64K) | 395.9 ms | 310.2 ms | 0.57 ms | 66.3 ms (30.2 GB/s) | 40.8% | 751 MiB | 0 |

**Takeaway**: Both Path A and Path B (16K) are neck-and-neck (`226.5 ms` vs `217.0 ms`) with `0` errors. Path B's **16 KiB** sparse tiles dramatically beat 64 KiB on M5, and Private linear addressing gives ~1.6× faster GPU sweep throughput than Shared `gpuAddress`, while Path A's Shared `MTLIO` wins raw I/O (`119 ms` vs `159 ms`).

### E3 — Eviction Policy & Prefill Isolation (39% Capacity = 800 / 2,048 Experts)
- Zipf $\alpha = 0.85$: LRU `69.81%` → **Clock-LFU `74.31%`** (+4.50 pp, -15% misses)
- Zipf $\alpha = 1.05$: LRU `79.93%` → **Clock-LFU `82.62%`** (+2.69 pp, -13% misses)
- Zipf $\alpha = 1.25$: LRU `87.22%` → **Clock-LFU `88.60%`** (+1.38 pp, -11% misses)
- **Prefill Ring Isolation**: `0` decode slots evicted across all runs.

### E4 — Memory-Pressure Reclamation (`phys_footprint` in MiB, 8 Chunks = 2.04 GiB)

| Mode | Warm (8 ch) | `WARN` (6 ch) | `CRITICAL` (1 ch) | Regrow (4 ch) |
| --- | --- | --- | --- | --- |
| **Path A + Hard Release** | 2,104 MiB | **1,594 MiB (2.4 ms)** | **318 MiB (5.5 ms)** | 318 MiB (0.1 ms) |
| **Path A + Lazy Volatile** | 2,104 MiB | **1,594 MiB (2.2 ms)** | **319 MiB (5.0 ms)** | 1,084 MiB (15.5 ms) |
| Path B + Hard Release | 2,146 MiB | 2,114 MiB (11.8 ms) | 1,349 MiB (241.1 ms) | 1,349 MiB (0.1 ms) |
| Path B + Lazy Volatile | 2,147 MiB | 2,115 MiB (3.8 ms) | 1,350 MiB (284.7 ms) | 2,115 MiB (0.0 ms) |

**Takeaway**: **Huge differentiator for laptop multitasking.** Path A releases ~1.8 GiB deterministically in **5.0–5.5 ms** (`vm_deallocate` or `MADV_FREE_REUSABLE`), whereas Path B's Private `MTLHeapTypePlacement` takes ~241 ms to unmap+release and retains ~1 GiB in Metal driver pools.

### E5 — Shortcut-MoE Compute / NVMe Overlap (Disjoint Cold Offsets)
- Calibrated synthetic GDP + Shared mixer: **`1.19 ms/layer`**
- **Sequential (`Mixer → 3-expert NVMe`)**: **`2.47 ms/layer`** (`69.1 ms` / 28-layer token)
- **Overlapped (`NVMe || Mixer` via `MTLSharedEvent`)**: **`1.31 ms/layer`** (`36.8 ms` / 28-layer token) — **saved `1.16 ms/layer` (97.5% overlap efficiency, 46.8% speedup)**!

### Architectural Decision Unlocked by M1
- **Default Tier 2 Backend → Path A (`Mach VM Shared` + `MTLIO Normal` + `Clock-LFU` + `Hard Release` / `MADV_FREE_REUSABLE`)**: Fastest NVMe (`7.54 GB/s`, `0 MiB` scratch), deterministic `5 ms` memory reclamation for multitasking, and simple `gpuAddress` dispatch.
- **Keep Path B (`Metal 4 Placement Sparse 16K`) behind `metal_backend.h`**: Proved working end-to-end at `44.625 GiB` virtual size with ~10 µs/layer remapping and faster Private GPU reads—ideal for **dedicated-mode** runs and **Tier 4 long-context (256K–1M) SparseMQA KV paging**.

---

## 8. M2 Step 1 — Core Metal 4 Kernel Parity & M5 Microbenchmarks

All 8 core NemoChonk-Nano Metal 4 kernels (`shaders/nemochonk_kernels.metal`) passed exact C11 FP64 parity (`make test-kernels`, zero warnings on Apple Clang 17 + Metal 4.0):

| Kernel (Exact NemoChonk-Nano Dimensions) | Max Abs Err vs FP64 | M5 GPU Time | Notes |
| --- | --- | --- | --- |
| **MXFP4 Latent MoE (`w1` + clamped $\text{ReLU}^2$ + `w2` reduce, 10 exp = 33.4 MB)** | `6.87e-07` | **0.593 ms** | `56.4 GB/s` vectorized `uchar4`; `16.6 ms` across all 28 MoE layers |
| **MoE Router Top-10 (`512 → 10`, `NORMALIZED_SIGMOID` × `3.16`)** | `2.22e-08` | **0.227 ms** | Exact top-10 ID match |
| **Gated DeltaProduct $P=3$ Step (`24` heads × `128 × 64` + Mamba2 gated RMSNorm)** | `4.58e-07` | **0.079 ms** | `2.5 ms` across all 32 GDP layers; total 32-layer state = `27.1 MiB` |
| **DSA Lightning Indexer (`4 × 128`, 8K context)** | `3.74e-07` | **0.189 ms** | `1.5 ms` across all 8 attention layers |
| **SparseMQA Decode (`16Q / 1KV`, `dim=256`, `top_k=2048`)** | `4.38e-08` | **1.128 ms** | `9.0 ms` across all 8 attention layers |
| **3-Stream WideResidual Read + Fused RMSNorm (`dim=3072`)** | `3.65e-07` | **0.007 ms** | `0.5 ms` across 72 sublayers |
| **3-Stream WideResidual Write (`max_forget=0.1`, `dim=3072`)** | `8.05e-08` | **0.003 ms** | `0.2 ms` across 72 sublayers |

**Key structural discovery from M0 manifest audit**:
The 72-sublayer `hybrid_layer_pattern` maps onto **44 distinct `layers.<idx>` blocks** in the checkpoint: every MoE (`E`) is fused into its preceding mixer's `layers.<idx>` block (28 paired `Mixer + Shortcut MoE`, 12 standalone `GDP`, 4 standalone `Dense`), with `shortcut_moe_reader` and `shortcut_moe_pre_norm` reading directly from the pre-mixer 3-stream WideResidual.

---

## 9. M3 — Complete 44-Block Forward Pass, Native Tokenizer, MXFP8 Trunk & Prefill Isolation (Verified on M5)

Wired all **20 Metal 4.0 kernels** (`shaders/nemochonk_kernels.metal`, 15 FP64-verified kernel suites) + batched GPU command encoding (`PrCmdBatch` with `MTLSharedEvent` waits) + `PrExpertCache` (Path A Mach VM + `MTLIO` + Tier 3 prefill isolation ring + warm-start `cache_profile.bin`) + disk-offloaded `tok_embeddings.bin` (`6 KiB` `pread`) + native C11 `n4-v6` Tekken tokenizer (`src/tokenizer.c`, `NSRegularExpression` ICU pre-tokenizer) + `min_p` sampler (`src/model.c`, `src/main.c`).

- **Native C11 `tekken.json` tokenizer**: Loads the official 32 MB, 262,144-token `weights/hf/tekken.json` in `~61 ms`; verified **100% token-for-token exact match** against `mistral-common` across English, digits, C/MSL code, French accents, emoji, and CJK.
- **Local Mixed BF16/MXFP8 Trunk (`fp8_e4m3_matvec` + `repack.py --trunk-dtype mxfp8`)**: Branchless FP8 E4M3FN + UE8M0 block-32 matvec passes FP64 parity (`max_abs=4.42e-07`). In isolated kernel microbenchmarks on `[262144 × 3072]`, MXFP8 hits **`126.3 GB/s`** (`6.58 ms`) vs. **`121.8 GB/s`** (`13.23 ms`) for BF16 (`2.01×`). In the packed 95.2B trunk (`repack.py --trunk-dtype mxfp8`), `output.weight` (`lm_head`) and precision-sensitive small projections (`w_decay`, `w_beta`, indexer `wk`/`weights_proj`, router `gate`, norms/conv1d) stay in BF16 matching upstream exclusions, while heavy 2D projections use local RTN MXFP8 (`src/model.c` dispatches BF16 vs MXFP8 per tensor).
- **Fused Command-Buffer Pipeline (`src/model.c`)**: Keeps one `MTLCommandBuffer` open across `CB2(L) + standalone blocks + CB1(L+1)`, cutting each token from `72` command buffers / `56` CPU waits down to **`29` command buffers / `29` CPU waits**. Measured on the synthetic 44-block engine (warm cache):
  - **BF16 trunk**: `95.1 ms/tok` → **`85.0 ms/tok` (`81.4 ms` warm = `12.3 tok/s`)**; 4-tok prefill `355.0 ms` → **`328.3 ms`**.
  - **MXFP8 trunk**: **`60.4 ms/tok` (`56.0 ms` warm = `17.9 tok/s`, `-43%` trunk size)**; 4-tok prefill **`222.2 ms`**; identical greedy token sequence & `0.000e+00` prefill parity.
- **Prefill Ring Isolation (`pr_model_prefill`)**: Streams prompt-phase expert misses through the double-buffered 20-slot Tier 3 ring buffer and skips intermediate 262K-row `lm_head` passes. Verified **`0.000e+00` max logit diff** vs 1-by-1 decode and **`0` Tier-2 evictions** on the 44-block model.
- **Warm-Start Cache Profile (`--profile`)**: Persists `lifetime_hits[14336]` (`PPRF` v1) and preloads the hottest experts on startup; verified **100.0% 1st-token cache hit rate** (`280/280`) on cold restart.
- **Mistral Vibe Streaming Bridge (`tools/vibe_bridge.py`)**: Incremental marker-boundary-safe SSE parser emitting `delta.reasoning_content` for `[THINK]...[/THINK]`, `delta.content`, and `delta.tool_calls` for both classic JSON and Tekken v15 `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` payloads.

---

## 10. M3.5 — Real-Weight 95.2B Verification on Apple M5 (32 GiB, macOS 26.2)

Repacked all `60,861` official `mistralai/NemoChonk-Nano-95B-A7B-Preview` tensors in `43 s` (`trunk.bin`: `7.845 GiB` BF16 or `4.774 GiB` MXFP8 in `27 s`; `tok_embeddings.bin`: `1.500 GiB`; `experts.bin`: `44.625 GiB` = `14,336` native MXFP4 experts).

### Top-10 Next-Token Logit Parity (`"The capital of France is"`, Greedy)
- **BF16 trunk (`7.85 GiB`)**: `#1 ' Paris' (18.2879)`, `#2 ' **' (16.4910)`, `#3 ' the' (15.0764)`, `#4 ' a'`, `#5 ' located'`, `#6 ' also'`, `#7 ' one'`, `#8 ' called'`, `#9 ' in'`, `#10 ' situated'`.
- **MXFP8 trunk (`4.77 GiB`)**: **10/10 exact rank match** (`#1 ' Paris' = 18.1613`, `#2 ' **' = 16.3019`, `#3 ' the' = 14.9023`) and **32/32 word-for-word identical greedy tokens**.

### Measured Real 95B Throughput & Multitasking Footprint (Base M5, 32 GiB)

| Profile | Trunk | Cache Chunks | Preloaded Experts | Real Cache Hit | Avg Decode | `phys_footprint` | OS Pressure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cold BF16 | BF16 (`7.85 GiB`) | 44 (`10.96 GiB`) | 0 (cold) | 71.3% | `136.1 ms/tok` (`7.35 tok/s`) | ~18.8 GiB | `1` (Normal) |
| Cold MXFP8 | MXFP8 (`4.77 GiB`) | 56 (`13.95 GiB`) | 0 (cold) | 71.1% | `118.0 ms/tok` (`8.47 tok/s`) | ~18.7 GiB | `1` (Normal) |
| **Balanced MXFP8 (Warm)** | **MXFP8 (`4.77 GiB`)** | **44 (`10.96 GiB`)** | **3,520 (`24.6%`)** | **87.0%** | **`88.4 ms/tok` (`11.32 tok/s`)** | **`16.01 GiB`** | **`1` (Normal)** |
| **Dedicated MXFP8 (Warm)** | **MXFP8 (`4.77 GiB`)** | **56 (`13.95 GiB`)** | **4,480 (`31.3%`)** | ~88–90% | **`84.6 ms/tok` (`11.82 tok/s`)** | **`18.78 GiB`** | `2` (Warn) |

**Key M3.5 Takeaway**: With only **24.6%** of the 14,336 routed experts resident in RAM (`3,520` experts via warm-start Clock-LFU), real NemoChonk-Nano routing achieves an **`87.0%` cache hit rate** and **`11.32 tok/s`** while using just **`16.01 GiB`** total RAM (`16 GiB` free for macOS, `OS pressure = 1`).

---

## 11. M4 (`exp/fast-prefill`) — Fast Batched Prefill, Generalized Prefix Cache & Live Multi-Turn Mistral Vibe Proof

Stress-testing with **Mistral Vibe** (full system prompt + 8 tools + repo context = `7,846` tokens) exposed token-by-token prefill (`~12 tok/s` = ~11 min cold) as the primary latency bottleneck. Three generalizable architectural levers were implemented and measured on real 95.2B MXFP8 weights (Balanced profile: `44` chunks = `10.96 GiB` cache, `3,520` preloaded experts, `OS pressure = 1`):

### Prefill Acceleration Progression (Real 95.2B MXFP8 on Base M5 32 GiB)

| Stage | Optimization | Measured Prefill Rate | 7,846-Tok Prompt | Parity vs. `B=1` |
| --- | --- | --- | --- | --- |
| Baseline (`B=1`) | Token-by-token isolated ring | `~12 tok/s` | ~650 s (~11 min) | reference |
| Batched v1 (`0d3f2b5`) | Grouped-expert sweep (`B=1024`), scalar `4×8` GEMM | `47.9 tok/s` | ~164 s | `0.0000` (`18.1613`) |
| **Lever 3** | M5 **`32×32×32` `simdgroup_matrix<float,8,8>`** GEMMs (BF16, MXFP8, grouped MXFP4) | **`119.4 tok/s`** (`B=1024`) | ~66 s | `0.000005` (`18.1613`) |
| **Lever 1** | Single-pass full-prompt sweep (`B_outer` up to `6,144`, fixed 16 MiB tiled `moe_hid`) | **`144.3–151.2 tok/s`** (`B=4096–6144`) | **`58.5 s`** (`7,819` tok) | `0.000005` (`18.1613`) |
| **Lever 2** | Content-addressed RAM + on-disk `.prstate` Prefix State Cache (GDP `30.2 MiB` + SparseMQA KV `20 KiB/tok`) + auto `[INST]` & `>=1024`-tok boundary checkpoints | **Disk restore: `30–79 ms`** (`183 MiB`); **RAM restore: `~0.2 ms`** | **`2.73–3.02 s` TTFT** (`240×` faster!) | **`5.96e-08`** (bit-exact FP32 state) |

*(Note: tested `simdgroup_half8x8 -> float32` accumulation on `B=4096`; only `0.6%` faster (`26.92 s` vs `27.09 s`) while shifting logits by `0.06`, so exact `simdgroup_float8x8` was retained.)*

### Live End-to-End Multi-Turn Mistral Vibe Agent Sessions (Real 95.2B MXFP8, Balanced 44 Chunks)

1. **Cold Session — `read_file("Makefile")`** (`7,846` → `9,632` tokens):
   - Turn 1 cold prefill: `7,819` tokens prefilled in **`58.54 s`** (`133.6 tok/s`, first `6,144` tok at **`144.3 tok/s`**) → saved `183 MiB` `.prstate` to disk in **`62.8 ms`** → `TTFT = 59.90 s` → generated `51` tokens (reasoning + exact `file_system.read_file({"filePath": "Makefile"})` tool call) at `9.16 tok/s` (`75.9%` cache hit).
   - Turn 2 (`9,632` tokens = Turn 1 + 120-line `Makefile`): reused `7,846/9,632` tokens from RAM, prefilled `1,786` new `Makefile` tokens in **`16.54 s`** (`108.0 tok/s`), saved `218 MiB` post-file `.prstate` in **`68.8 ms`**.
2. **Fresh Process Restart — `read_file("Makefile")`** (full 2-turn completion in **`35 s` total**):
   - Startup indexed both `.prstate` files from `weights/prefix_cache/`.
   - Turn 1 (`7,846` tok): restored `7,819` tokens from disk in **`30.0 ms`** → **`TTFT = 2.73 s`** → called `read_file("Makefile")`.
   - Turn 2 (`9,632` tok): reused `7,846` tokens from RAM → prefilled `1,786` `Makefile` tokens in **`16.68 s` (`107.1 tok/s`)** → generated `71` tokens at **`9.51 tok/s` (`78.4%` hit)** with exact 2-sentence answer (`xcrun clang`, `-std=c11`, Objective-C ARC, `-std=metal4.0`).
3. **Brand-New Session (Different Prompt) — `read_file("README.md")`** (full 2-turn completion in **`39 s` total**):
   - Turn 1 (`7,844` tok): restored `7,819` shared tokens from disk in **`78.8 ms`** → **`TTFT = 3.02 s`** → generated `58` tokens at **`11.21 tok/s` (`81.5%` hit)** invoking `read_file("README.md")`.
   - Turn 2 (`8,852` tok): reused `7,844` tokens from RAM → prefilled `1,008` `README.md` tokens in **`10.80 s` (`93.3 tok/s`)** → generated `173` tokens at **`9.67 tok/s`** listing the exact 3 goals of Poisson Rouge.

---

## 12. M5 Tandem Acceleration (`exp/tandem-m5`) — Metal 4 Neural Accelerators, FP16 64K–128K KV, Deep NVMe Overlap & Elastic RAM

Unlocked Apple M5's dedicated per-core **GPU Neural Accelerators** (`MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d`), halved KV cache & `.prstate` size with **16-bit FP16 KV storage**, eliminated ~13,500 per-expert GPU barriers via native Metal `atomic<float>` packed waves, doubled pre-mixer async NVMe prefetch to `96` experts (`306 MiB`), and added elastic Tier-2 RAM growth + `SIGUSR1` cancel-on-disconnect:

- **Apple M5 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d`)**:
  - Microbenchmark (`[12288 × 3072] × [256 × 3072]^T`, MXFP8): `simdgroup_float8x8` **`2.57 TFLOPS` (`7.52 ms`)** → **`mpp::tensor_ops::matmul2d` `64×64×32` BF16×BF16→FP32: `6.20 TFLOPS` (`3.12 ms`, `2.41×` faster!)**.
  - Wired into `bf16_matmul_batch`, `fp8_e4m3_matmul_batch` (`64×64×32`, `PR_PREFILL_SUB_MAX = 256`), and grouped `mxfp4_expert_w1/w2_batch` (`32×64×32`, 6 KiB TG RAM).
  - Real 95.2B MXFP8 parity: `#1 ' Paris' = 18.1594` (vs `18.1613`, `0.0019` diff), **10/10 exact rank match**, **16/16 identical greedy tokens**.
- **16-Bit FP16 SparseMQA KV Cache + `.prstate` v2**:
  - Cuts KV RAM and disk cache size in half: **`10 KiB/tok`** across all 8 SparseMQA layers (**`64K` context = `640 MiB`**, **`128K` context = `1.25 GiB`**).
  - Vectorized `half4` reads sped up 8K DSA Indexer **`3.57×`** (`0.218 ms → 0.061 ms`) and SparseMQA Decode **`1.53×`** (`0.224 ms → 0.146 ms`); real 95.2B single-turn logit diff = `0.0001` (`18.1612` vs `18.1613`).
  - **Note on KV precision & parity**: Local FP16 SparseMQA KV/indexer storage (`half4`) is an engineering approximation of the upstream FP8 KV path (checked against single-turn BF16/FP32 logits, not bit-equivalent across arbitrary long sequences).
- **True GPU + NVMe Tandem Prefill**:
  - Packed concurrent MoE `W1` → single barrier → concurrent `atomic<float>` `W2` (`4,096`-row `moe_hid` waves), `16×`-fewer-barriers `gdp_recurrent_batch_r3_bf16` (`128 → 8` barriers/tok), and `2 × 48 = 96`-slot (`306 MiB`) Tier-3 ring with **double-half pre-mixer prefetch** (streams `96` missing experts in parallel with the mixer + resident experts).
- **Measured Real 95.2B MXFP8 Prefill (with `65,536`-Token FP16 KV Cache, 44 Initial / 56 Elastic Chunks)**:
  - **`B = 1536` (typical file read)**: **`7.71 s` (`199.3 tok/s`)** — **`16.6×`** faster than `B=1`, **`~2×`** faster than `exp/fast-prefill` (`~15 s`).
  - **`B = 4096`**: **`14.53 s` (`281.9 tok/s`)** — **`23.5×`** faster than `B=1`, **`1.86×`** faster than `exp/fast-prefill` (`27.09 s`).
- **UX Polish (`--max-chunks` + `SIGUSR1` cancel)**:
  - Elastic Tier-2 cache auto-grows `+1` chunk (up to `56` = `13.95 GiB`) when `OS pressure == 1` with `>= 2.5 GiB` headroom below `recommendedMaxWorkingSetSize`, and shrinks immediately on `MEMORYPRESSURE_WARN`/`CRITICAL`.
  - Disconnecting an SSE client (e.g. pressing `Esc` in Mistral Vibe) triggers `SIGUSR1` in `vibe_bridge.py`, aborting 95B decode in **`94.2 ms`** (`< 1` token).

---

## 13. M6 (`exp/lunelette-ideas`) — First-Principles Speculative Decoding, Micro-Batch MXFP4 Kernels, FP8 LUT & Mach VM Guard

Adapted three concepts from the dense 3B predecessor (`Lunelette`) to the physics of a 95.2B 512-expert SSD-streaming MoE on 32 GiB M5, validated head-to-head on real 95.2B MXFP8 weights (frozen `3,520`-expert warm profile, `44` chunks):

- **Startup Mach VM Admission Guard (`pr_vm_available_bytes`)**: Queries Mach `(free + inactive) * page_size` before allocating Tier-2 slabs and auto-clamps initial `--chunks` (leaving a `3 GiB` OS reserve) when the laptop is already loaded, letting elastic growth expand back later.
- **256-Entry Constant FP8 E4M3 LUT (`kFp8E4M3[256]`)**: Replaced bit-unpacking in `fp8_e4m3_matvec`, `fp8_e4m3_matmul_batch`, and `fp8_e4m3_microbatch` (`+3.6%` faster on M5: `6.14` vs `5.93 TFLOPS`).
- **Prompt-Lookup Speculative Decoding (`--spec-draft 4`, `0` = off)**:
  - **First-principles finding**: Reusing `32×64` BF16 MPP tiles for `B=5` verification wasted `97%` of tile rows on `1–5`-token experts (`res_moe = 100–120 ms`, `~371 ms` per verify step = `4.0×` single-token cost), introduced BF16 truncation drift at greedy ties, and 3-gram drafting fired prematurely during `[THINK]` (`18.8%` acceptance → `0.83×` slowdown at `T=0.7`).
  - **Fix**: Added exact-FP32 register-tiled micro-batch kernels (`bf16_microbatch`, `fp8_e4m3_microbatch`, `mxfp4_expert_w1/w2_microbatch` auto-dispatched for `tok_count <= 8`, also accelerating sparse tail experts in regular prefill), fused small-batch MoE + Shared Expert + `MTLSharedEvent` NVMe wait into **one** command buffer, added per-step GDP/conv rollback (`pr_model_rollback_verify`), and tightened drafting to `4–5`-gram minimum.
  - **Measured Real 95.2B MXFP8 Head-to-Head (`--spec-draft 0` vs `--spec-draft 4`, identical `3,520`-expert warm start)**:
    - `B=5` verify latency: **`~371 ms` → `~171 ms` (`2.17×` faster**, peak burst **`29.2 tok/s`**).
    - **400-token Makefile edit (`T=0.0`)**: `10.25 tok/s` (`38.94 s`) → **`16.18 tok/s` (`24.66 s`, `1.58×` speedup, `206/237 = 86.9%` acceptance, `400/400` exact greedy token match!)**.
    - **140-token Makefile edit (`T=0.0`, mostly `[THINK]`)**: `10.91 tok/s` → **`12.93 tok/s` (`1.19×`, `63.5%` acceptance, `140/140` exact match)**.
    - **120-token Makefile edit (`T=0.7`, stochastic residual rejection)**: `11.94 tok/s` → **`12.97 tok/s` (`1.09×`, `60.5%` acceptance)**.
    - **120-token novel prose (`T=0.0`)**: `9.52 tok/s` → **`10.28 tok/s` (`1.08×`, `28/28 = 100%` acceptance)**.

---

## 14. M7 — Surgical FP4-F16 Trunk (`2.85 GiB`) & 128K Prefill / Decode Acceleration (Measured on 95.2B)

### Surgical Trunk Compression (vs Official BF16, Frozen `long_ids = 4577cbf6d963e852`, `tools/eval_precision.py`)
Direct BF16→4-bit quantization (exact IEEE ties-to-even rounding) tested by tensor family while leaving all 14,336 routed experts in native MXFP4:

| Trunk Variant | Size | Chunks | Short Top-1 | Long Top-1 (`pos 2400..2459`) | Long `avg_KL` | Long `max_KL` | `dPPL` | Fresh Code Gen | Tool / C11 SPSC |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| Official BF16 ref (`repacked`) | `7.85 GiB` | 44 | ref | ref | `0.0000` | `0.0000` | `+0.00%` | `9.61 tok/s` | PASS |
| Mixed MXFP8 (`repacked-mxfp8`) | `4.77 GiB` | 44 | `7/7` | `60/60` | `0.0035` | `0.0370` | `+0.96%` | — | PASS |
| Surgical `ffn,gdp` UE8M0 MSE (`de∈{-4..+2}`) | `2.77 GiB` | 48 | `7/7` | `58/60 (96.7%)` | `0.0273` | `0.2823` | `+1.61%` | `11.98 tok/s` | PASS |
| **Surgical `ffn,gdp` FP4-F16 + MXFP8 head (`repacked-fp4-trunk`)** | **`2.85 GiB`** | **48** | **`7/7`** | **`60/60 (100.0%)`** | **`0.0148`** | **`0.0918`** | **`+2.26%`** | **`16.35 tok/s` (`1.70×`)** | **PASS** |
| Surgical `ffn,gdp,mqa` FP4-F16 *(rejected)* | `2.76 GiB` | 48 | `7/7` | — | — | `0.2520` | `+5.17%` | — | — |

- **Tradeoff**: `fp4_f16` (`4.50 bpw`) is selected as daily default for `1.89×` lower avg KL, `3.24×` lower max KL, `60/60` Top-1, and faster fresh decode at `+80 MiB`; UE8M0 (`4.25 bpw`) had slightly lower dPPL and `-80 MiB`.
- **Sub-4-bit routed expert pilot (parked on `exp/sub4bit-experts-pilot` at `a24226a`)**: 2×3 factorial on `{L0, L13}` showed `W2` dominates MoE quantization error (`Q3+Q3`: `0.0188 KL`, `Q2+Q3`: `0.0207`, `Q2+Q2`: `0.0498`, `Q2+MXFP4`: `+0.0086` inc KL / `+1.20%` inc dPPL, `Q3+MXFP4`: `+0.0027` inc KL / `+0.21%` inc dPPL). Daily engine keeps 100% native MXFP4 experts.

### 128K Prefill & Single-Token Decode Kernel Acceleration (Real 95.2B, Near-Lossless Within Tolerance)
All five optimizations keep legacy fallbacks behind `PR_LEGACY_PREFILL=1` (`0`/unset = fast path):

| Kernel / Stage | Mechanism | Measured Speedup | Parity / Accuracy Gate |
| --- | --- | --- | --- |
| `sparse_mqa_batch_shared_kv` | Shared FP16 KV tile across 16 Q heads (`16.06 KiB` TG) | **`4.57×`** (`6.03s → 1.32s` at 24K–30K) | `max_abs ≤ 4.58e-08` vs FP64 |
| `dsa_indexer_score_batch_mpp` | Native FP16 `half×half→float` MPP `64×64×32` (`21.00 KiB` TG) | **`10.8×`** (`4.10s → 0.38s` at 24K–30K) | **`2048/2048` (100%)** Top-K overlap |
| `dsa_topk_select_batch_radix` | 4-pass 8-bit radix histogram + single-pass compaction (`1.05 KiB` TG) | **`6.1–6.5×`** (`1.15s → 0.19s`, `144 GB/s`) | `bad = 0` (`N=1..32K` + ties) |
| `dsa_topk_select` (`B=1` decode) | Single-token 4-pass radix (`dsa_topk_select_legacy` fallback) | **`4.84×`** at 128K (`1.628 → 0.336 ms`) | `bad = 0` (`N=1..128K` + 128K ties) |
| Shared-expert NVMe overlap | Interleave `shared_w1/w2` inside `Step D` NVMe waits | **`-85–94%`** NVMe `io_wait` | Identical math |
| Chunkwise WY-DeltaProduct GDP | Pure-FP32 `C=16, M=48`, log-decay cumsum (`12 KiB` scan TG) | **`2.17×`** (`2.78s → 1.28s` at 24K–30K) | `st_diff ≤ 2.09e-07`, `out_diff ≤ 3.34e-06` |

- **32K Prefill (`PR_PROFILE=1`)**: **`143.16 s (228.9 tok/s) → 88.35 s (370.9 tok/s)`** (`1.62×`, `-54.8 s`); uninstrumented 6K chunk: **`396.6 tok/s`** (`15.49 s`).
- **Full Uninstrumented 128K Validation (`127,953` tokens, `--max-seq 131072 --chunks 48`)**:
  - Total prefill: **`371.19 s` (`344.7 tok/s` sustained)** (`0 → 64K`: `378.1 tok/s`; `116K → 123K`: `333.4 tok/s`).
  - **128K Needle-in-a-Haystack Retrieval**: exact PASS (`7492813`).
  - **Footprint & Politeness**: `phys_footprint = 15.5–16.6 GiB`, **`OS pressure = 1` (Normal)** throughout (host swap delta `+1.17 GiB`).
  - **128K `.prstate` v3 (`1.25 GiB`)**: save `242.3 ms`, fresh-process restore **`207.5 ms`**, warm 128K follow-up TTFT **`1,065.2 ms`** with exact greedy match.
  - **95.2B Kernel Parity vs pre-change baseline (`pos 2400..2459`)**: **`60/60` (100.0%) Top-1**, `dPPL = -0.01%`, `avg_KL = 0.000679`, `max_KL = 0.0106` (near-lossless within tolerance).
