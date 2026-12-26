# Poisson Rouge — Architecture Specification

A custom **C11 + ARC Objective-C + Metal 4.0** inference engine built specifically to run **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (95.2B total / 6.7B active) up to **128K context (`131,072` tokens)** natively on a **32 GiB Apple M5 Mac** while staying polite to macOS multitasking.

- Design rationales & reproduction fingerprints: [docs/DECISIONS.md](docs/DECISIONS.md)
- Chronological M0–M9 experiment & benchmark journal: [docs/LOG.md](docs/LOG.md)

---

## 1. Hardware & SDK Baseline

Target machine: **Apple M5, 32.00 GiB Unified Memory (`153.6 GB/s`), macOS 26.2, Xcode SDK 26.2**.

| Property | Measured Value | Architectural Consequence |
| --- | --- | --- |
| **`recommendedMaxWorkingSetSize`** | `24.96 GiB` | Daily budget targets `15.5–16.6 GiB` (`OS pressure = 1`) |
| **`maxBufferLength` (regular)** | `18.72 GiB` | Tier 2 uses independent `255 MiB` chunks (never one giant buffer) |
| **VM & Sparse Page Size** | `16 KiB` | Matches exact single-expert size (`3,342,336 B = 204 × 16 KiB`, zero padding) |
| **Metal 4.0 Features Used** | `mpp::tensor_ops::matmul2d`, `MTLIOCommandQueue`, `MTLSharedEvent`, `MTLHeapTypePlacement` | M5 Neural Accelerators for prefill GEMMs/indexer; zero-scratch `MTLIO` (`7.54 GB/s`) |
| **Toolchain** | `xcrun clang` (`-std=c11` / `-fobjc-arc`) + `xcrun -sdk macosx metal -std=metal4.0` | Offline `.metallib`, zero third-party C/C++ dependencies |

---

## 2. Target Model Geometry (`NemoChonk-Nano-95B-A7B-Preview`)

Verified from upstream [docs/params.json](docs/params.json) and [docs/tensor_manifest.json](docs/tensor_manifest.json) (`60,861` tensors; `3.110 GiB` vision tower stripped; `1.749 GiB` 1-layer MTP head optionally repacked via `make repack-mtp`):

- **Core**: `dim = 3072`, `vocab_size = 262144` (untied), `hidden_dim = 12288`, `norm_eps = 1e-5`, `max_position_embeddings = 1048576`.
- **44 Checkpoint Blocks (72 Sublayers)**: `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
  - **32 × Gated DeltaProduct (`M`)**: `24` heads, `qk_dim = 128`, `v_dim = 64`, `conv_k = 4`, `P = 3` Householder updates, Mamba2 gated RMSNorm, softplus decay. Fixed **$O(1)$ state = `30.2 MiB` FP32** across all 32 layers (`24.0 MiB` recurrent + `6.2 MiB` conv1d).
  - **8 × SparseMQA (`*`)**: `16` Q heads / `1` KV head (`head_dim = 256`, NoPE) + DSA Lightning Indexer (`4` heads × `128`, `top_k = 2048`). Stored in **FP16 (`10 KiB/tok` across all 8 layers → `1.25 GiB` at `128K`)**.
  - **4 × Dense MLP (`-`)**: 2-matrix clamped $\text{ReLU}^2$ (`clamp_scale = 16.0`).
  - **28 × Latent Shortcut MoE (`E`)**: `512` experts/layer, `top_k = 10` (`NORMALIZED_SIGMOID` × `3.16` + score biases), `latent_dim = 768` (`RMSNorm`), `expert_hidden_dim = 4096`, `1` shared expert.
- **3-Stream WideResidual**: `num_streams = 3`, `max_forget = 0.1`. Routed experts read **pre-mixer** streams while shared experts read **post-mixer** streams, allowing layer $L$'s async NVMe expert reads to overlap completely with layer $L$'s GDP/SparseMQA mixer + shared expert.
- **Single Routed Expert (Native MXFP4, Zero Padding)**: `w1` (`1.500 MiB`) + `w1_scale` (`96 KiB`) + `w2` (`1.500 MiB`) + `w2_scale` (`96 KiB`) = **`3,342,336 B` (`3.1875 MiB` = `204 × 16 KiB`)**. All `14,336` experts = **`44.625 GiB`** (`892.5 MiB` active/token).

---

## 3. Four-Tier Memory Architecture & On-Disk Formats

| Tier | Contents | Daily-Driver Size (`128K`, `chunks=48`) | Strategy |
| --- | --- | --- | --- |
| **Tier 1: Pinned Trunk** | `trunk.bin` (surgical FP4-F16 `ffn,gdp` + MXFP8 `lm_head` + BF16/MXFP8 SparseMQA/indexer/routers/norms) | **`2.85 GiB`** (`4.77 GiB` MXFP8 / `7.85 GiB` BF16) | Single Mach VM zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy`), never evicted |
| **Tier 2: Dynamic Expert Cache** | Hot subset of `14,336` native MXFP4 experts (`44.625 GiB` on SSD) | **`11.95 GiB`** (`48` × `255 MiB` = `3,840` slots, elastic up to `56`) | Path A (`vm_allocate` + `MTLIOCommandQueue` + Clock-LFU `freq >>= 1` + `57 KiB` `gpuAddress` table); shrinks in `5 ms` on `MEMORYPRESSURE` |
| **Tier 3: Scratch & Prefill Ring** | Ephemeral activations + `2×48`-slot double-buffered prefill ring (`306 MiB`) + `28.1 MiB` WY-GDP scratch | **`~0.45 GiB`** | Isolates large prompt scans from Tier 2 (`0` decode evictions); independent `MTLSharedEvent` per ring half |
| **Tier 4: Recurrent & KV State** | 32 GDP FP32 states (`30.2 MiB`) + 8 SparseMQA FP16 KV caches (`10 KiB/tok`) | **`1.28 GiB`** at `128K` | Persisted on demand to content-addressed `.prstate` v3 files (`trunk_fingerprint`-validated) |

### On-Disk Binary Formats (`include/model_format.h`)
1. **`trunk.bin`**: `PrTrunkHeader` (`152 B`) + sorted `PrTensorEntry[n_tensors]` (`120 B` each) + 64B-aligned payloads (`BF16`, `FP8_E4M3` + `UE8M0`, `FP4_E2M1` + `UE8M0`, or `FP4_E2M1_F16` + `FP16`).
2. **`tok_embeddings.bin`**: `PrEmbedHeader` (padded to `16 KiB`) + `BF16 [262144, 3072]` (`1.500 GiB`). Stays on SSD; decode reads `6 KiB` via `pread`.
3. **`experts.bin`**: Raw flat contiguous file (`44.625 GiB`, zero header/padding). Offset = `(moe_layer * 512 + expert_id) * 3,342,336`.
4. **`cache_profile.bin` (`PPRF` v1)**: Persists `lifetime_hits[14336]` to preload hottest experts on startup.
5. **`.prstate` v3 (`--prefix-cache-dir`)**: Content-addressed prefix snapshot (token hashes + `trunk_fingerprint` + GDP/conv states + FP16 KV); stale files auto-pruned on startup.

---

## 4. Execution Pipeline (`src/model.c`, `shaders/nemochonk_kernels.metal`)

### Single-Token Decode (`B = 1`)
- **29-CB Fused Pipeline**: Keeps one `MTLCommandBuffer` open across `CB2(L) + standalone blocks + CB1(L+1)`. Each paired MoE block runs pre-mixer router + latent down-proj → CPU reads top-10 IDs & launches async `MTLIO` misses → GPU runs GDP/SparseMQA mixer + shared expert concurrently → `MTLSharedEvent` wait only on misses → native MXFP4 `w1`/`w2` → `up_proj` + WideResidual write.
- **128K Decode Top-K**: Single-token 4-pass 8-bit radix histogram (`dsa_topk_select`, `1.05 KiB` TG RAM, `N ≤ 2048` identity early exit) runs in `0.336 ms` at `128K` (`4.84×` faster than binary search).

### Hybrid Speculative Decoding (`--spec-draft 4 --mtp-depth 1`, `B <= 5`)
- Tries free `4–5`-gram prompt-lookup drafting first (up to 4 tokens), and falls back to NemoChonk-Nano's native 1-layer MTP drafter (`mtp_trunk.bin` `80 MiB` MXFP8 + `mtp_experts.bin` `1.6 GiB` native MXFP4 with a 2-chunk `510 MiB` pressure-aware `PrExpertCache`, default `--mtp-depth 1` to minimize 512-expert verify fan-out) on novel tokens. Verifies all `B` tokens in a fused single-CB pass using exact-FP32 register-tiled micro-batch kernels (`bf16_microbatch`, `fp8_e4m3_microbatch`, `fp4_e2m1_microbatch`, `mxfp4_expert_w1/w2_microbatch`), small-batch `B < 16` indexer/SparseMQA/GDP kernels, direct Tier-2 miss admission (`pr_cache_admit_and_load_batch`), and O(1) GDP/conv rollback (`pr_model_rollback_verify`).

### Batched 128K Prefill (`B_outer <= 6144`, `S_sub <= 256`)
- **Trunk & Grouped MoE GEMMs**: Metal 4 `mpp::tensor_ops::matmul2d` (`64×64×32` BF16/FP8/FP4 trunk, `32×64×32` grouped MXFP4 experts) with packed `atomic<float>` `W2` waves and `2×48`-slot double-buffered prefill ring.
- **Shared-Expert NVMe Overlap**: Interleaves `shared_w1/w2` sub-chunks inside `Step D` before waiting on refilled ring halves (`-85–94%` NVMe `io_wait`).
- **Chunkwise Parallel WY-DeltaProduct GDP**: 3-stage pure-FP32 `C=16, M=48` WY scan with log-decay cumsum (`12 KiB` scan TG RAM, `st_diff ≤ 2.09e-07`).
- **Long-Context SparseMQA**: `dsa_indexer_score_batch_mpp` (FP16 `half×half→float` MPP `64×64×32`), `dsa_topk_select_batch_radix` (4-pass 8-bit radix), and `sparse_mqa_batch_shared_kv` (shared FP16 KV tile across all 16 Q heads, `16.06 KiB` TG RAM).

### Memory Politeness & Native NDJSON Engine Server
- **Startup Mach VM Admission Guard** (`pr_vm_available_bytes`) clamps initial `--chunks` to preserve `>= 3 GiB` OS headroom; **elastic growth** expands `+1` chunk when `OS pressure == 1`; `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` hard-releases coldest chunks in `5 ms` on `WARN`/`CRITICAL`.
- **[src/server.c](src/server.c) & [tools/pr_client.py](tools/pr_client.py)**: Native stateful NDJSON protocol over `--serve-sock <path>` (`AF_UNIX` daemon, default `--max-seq 32768`) and `--serve-stdio`: delta-only `append`, native Tekken `think`/`content`/`tool` token classification with split-UTF-8 buffering, native `think_budget` + automatic post-turn `gc_think` KV eviction, explicit `.prckpt` `checkpoint`/`restore` + `.prkv` `kv_save`/`kv_mount`/`kv_evict`, `subscribe` event fan-out, and non-blocking `poll()` `cancel`.

---

## 5. Current Measured Baseline (95.2B on 32 GiB M5, `repacked-fp4-trunk`, `chunks=48`)

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Pinned Trunk / Total Footprint (128K)** | **`2.85 GiB`** / **`15.5–16.6 GiB`** | `OS pressure = 1` (Normal) throughout 128K run |
| **Prefill Throughput (6K / 32K / 128K)** | **`396.6` / `370.9` / `344.7 tok/s`** | `127,953` tokens in `371.19 s`; 128K needle retrieval PASS |
| **128K `.prstate` v3 (`1.25 GiB`)** | Save `242 ms` / Restore **`207.5 ms`** | Warm 128K follow-up TTFT = **`1.07 s`** (exact greedy match) |
| **Fresh Decode Throughput (`hybrid ng4+mtp1`)** | **`16.5–20.3 tok/s`** (`1.22–1.49×` vs `13.6 tok/s` off) | `20.3 tok/s` fresh C11 (`1.49×`), `19.6 tok/s` edit (`1.44×`), `16.5 tok/s` `T=0.7` prose (`1.22×`), `17.5 tok/s` `T=1.0` chat (`1.26×`); exact greedy parity |
| **Quality vs Official BF16 (`eval_precision.py`)** | **`7/7` short & `60/60` long Top-1** | `avg_KL = 0.0148`, `max_KL = 0.0918`, `dPPL = +2.26%`, JSON tool + compiled C11 SPSC PASS (near-lossless within tolerance) |

---

## 6. Repository Layout

```text
poisson-rouge/
├── README.md               # Quick build, repack, eval, and bridge launch commands
├── SPEC.md                 # This current-state architecture specification
├── Makefile                # xcrun clang + xcrun metal + make check + repack targets
├── docs/
│   ├── DECISIONS.md        # Architecture decisions, tradeoffs & reproduction fingerprints
│   ├── LOG.md              # Full chronological M0–M7 experiment & benchmark journal
│   ├── params.json         # Upstream NemoChonk-Nano config
│   └── tensor_manifest.json# Full 60,861-tensor safetensors manifest
├── include/
│   ├── shared_types.h      # Plain C11 structs shared across .c, .m, and .metal
│   ├── model_format.h      # On-disk trunk.bin / tok_embeddings.bin / experts.bin ABI
│   ├── metal_backend.h     # Swappable Tier 2 ABI (Path A + Path B), MTLIO, pressure hooks
│   ├── metal_kernels.h     # Batched GPU compute encoder & pipeline declarations
│   └── vm_slab.h / cache.h / tokenizer.h / model.h / server.h
├── src/
│   ├── metal_backend.m     # Objective-C (-fobjc-arc) Metal 4 / MTLIO / libdispatch driver
│   ├── metal_kernels.m     # Objective-C (-fobjc-arc) compute pipelines & command batching
│   ├── vm_slab.c           # Path A: Mach VM allocation, MAP_NOCACHE, F_NOCACHE pread
│   ├── cache.c             # Clock-LFU state machine, slab/tile scheduler, prefill ring
│   ├── tokenizer.c         # Native C11 n4-v6 Tekken tokenizer (ICU regex + BPE)
│   ├── model.c             # 44-block execution graph, WideResidual, .prstate/.prckpt, sampling
│   ├── server.c            # Native stateful NDJSON server (--serve-sock AF_UNIX & --serve-stdio)
│   └── main.c              # CLI + server + --verify-features entrypoints
├── shaders/
│   ├── bench_kernels.metal     # M1 I/O & sparse-cache verification kernels
│   └── nemochonk_kernels.metal # Production Metal 4.0 kernels
├── bench/
│   ├── bench_io_cache.c    # M1 harness for Experiments E1–E6
│   ├── test_kernels.c      # 15-suite FP64 parity + M5 microbenchmarks
│   └── test_tokenizer.c    # C11 Tekken round-trip verification
└── tools/
    ├── fetch_weights.sh    # Official HF checkpoint downloader
    ├── inspect_hf.py       # Fetch params.json + safetensors index (no 60 GB download)
    ├── repack.py           # Build BF16 / MXFP8 / surgical FP4-F16 trunk.bin + experts.bin
    ├── make_synth_model.py # Tiny 44-block synthetic model generator for smoke tests
    ├── eval_precision.py   # Exact full-vocab FP64 NLL/KL + fresh-process speed + C11/tool gate
    ├── verify_parity.py    # Single-prompt top-10 logit & greedy inspector
    └── pr_client.py        # Zero-dependency NDJSON AF_UNIX/stdio client & server test suite
```
