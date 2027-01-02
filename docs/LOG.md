# Poisson Rouge — M0–M20 Experiment & Benchmark Log

Chronological research journal recording every experiment, hardware probe, and milestone benchmark run on **Apple M5 (32 GiB Unified Memory, 153.6 GB/s, macOS 26.2)** against **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (95.2B total / 6.7B active).

For the current architecture specification, see [SPEC.md](../SPEC.md). For concise architecture rationales and reproduction fingerprints, see [docs/DECISIONS.md](DECISIONS.md).

---

## Experiment Matrix (E1–E6)

- **E1 — Storage Alignment & NVMe I/O Path**: Compare `16/64/256 KiB` alignment and `F_NOCACHE pread` (1–8 threads) vs `MTLIOCommandQueue` (`Normal`/`Low`, Shared vs Private) on 280 × `3.1875 MiB` random expert reads.
- **E2 — Tier 2 Expert Cache Backend (Path A vs Path B)**: Compare Path A (Mach VM zero-copy `255 MiB` `MTLStorageModeShared` chunks + `gpuAddress` table) vs Path B (Metal 4 `44.625 GiB` `MTLHeapTypePlacement` virtual sparse buffer + `MTL4UpdateSparseBufferMappingOperation`).
- **E3 — Eviction Policy & Prefill Isolation**: Measure Clock-LFU (`freq >>= 1`) vs LRU on Zipfian routing traces and verify 0 decode evictions during prefill ring streaming.
- **E4 — macOS Multitasking Politeness (`MEMORYPRESSURE`)**: Compare Hard Release (`drain → vm_deallocate / MTLPurgeableStateEmpty → nil`) vs Lazy Volatile (`MADV_FREE_REUSABLE` / `MTLPurgeableStateVolatile`) under `WARN`/`CRITICAL`.
- **E5 — Shortcut-MoE Compute / I/O Overlap**: Measure `MTLSharedEvent` async NVMe hiding behind ~1 ms/layer mixer + shared-expert compute.
- **E6 — Precision & Compression Tradeoffs (Post-Parity)**: Measure full-vocabulary NLL/KL, tool-call JSON validity, compiled C11 tests, and real throughput for trunk and routed-expert compression.

The program that ran E1–E5 was removed once the choices were made (it is in git before 2027-01-01). Its two regression checks are now in `make test-cache-stress`.

---

## M0 — Model Geometry Audit

Fetched [docs/params.json](params.json) and all 4 safetensors shard headers (`60,861` tensors total; `python3 tools/inspect_hf.py` writes them to `docs/tensor_manifest.json`, which is not in git) via HTTP Range requests without downloading the 59 GiB checkpoint.

- Verified exact single routed expert size: **`3,342,336` B (`3.1875 MiB`) = `204 × 16 KiB` = `51 × 64 KiB`** (zero padding!).
- Verified total text checkpoint: `44.625 GiB` routed MXFP4 experts (`14,336` experts) + `9.454 GiB` raw BF16 trunk (`1.500 GiB` offloadable `tok_embeddings.weight`); stripped `3.110 GiB` vision tower and `1.749 GiB` MTP head.
- Discovered that the 72-sublayer `hybrid_layer_pattern` packs onto **44 `layers.<idx>` blocks** (28 paired `Mixer + Shortcut MoE`, 12 standalone `GDP`, 4 standalone `Dense`).

---

## M1 — Memory & I/O Lab (Apple M5, 32 GiB, macOS 26.2)

Benchmark file: 2,048 non-sparse synthetic experts (`6.375 GiB`, `3,342,336` B/expert, head+tail sentinels verified on GPU with `err = 0`).

### E1 — NVMe Random-Read Bandwidth (`10 experts × 60 batches = 2.01 GB`)

| I/O Path | Throughput | p50 | p95 | p99 | Scratch Peak | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| `MTLIO Normal (Shared)` | **7.54 GB/s** | **4.56 ms** | 5.17 ms | 6.59 ms | **0.0 MiB** | 0 |
| `F_NOCACHE pread (8 thr)` | 6.94 GB/s | 4.81 ms | **4.87 ms** | **4.92 ms** | 0.0 MiB | 0 |
| `F_NOCACHE pread (4 thr)` | 6.93 GB/s | 4.81 ms | 4.91 ms | 5.09 ms | 0.0 MiB | 0 |
| `MTLIO Normal (Private)` | 6.58 GB/s | 4.79 ms | 7.81 ms | 9.56 ms | 31.9 MiB | 0 |
| `F_NOCACHE pread (1 thr)` | 5.66 GB/s | 5.80 ms | 6.74 ms | 8.47 ms | 0.0 MiB | 0 |
| `MTLIO Low (Private)` | 4.71 GB/s | 7.10 ms | 11.70 ms | 13.10 ms | 31.9 MiB | 0 |

### E2 — Path A (Mach VM Shared) vs Path B (Metal 4 `44.625 GiB` Placement Sparse)
*(4 chunks = 320 slots = 1.02 GiB, 60 layers × 10 experts, full 31.9 MiB GPU sweep + sentinel check)*

| Variant | Wall | I/O | Sparse Remap | GPU Sweep | Hit Rate | Δ `phys_footprint` | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Path B (Metal 4 Sparse 16K)** | **217.0 ms** | 159.0 ms | **0.62 ms** (~10 µs/lyr) | **43.2 ms (46.4 GB/s)** | 40.8% | 1,084 MiB | 0 |
| **Path A (Mach VM + MTLIO)** | **226.5 ms** | **119.2 ms** | 0.00 ms | 67.9 ms (29.5 GB/s) | 40.8% | 1,021 MiB | 0 |
| Path A (Mach VM + pread 4T) | 269.8 ms | 124.4 ms | 0.00 ms | 87.7 ms (22.9 GB/s) | 40.8% | 957 MiB | 0 |
| Path B (Metal 4 Sparse 64K) | 395.9 ms | 310.2 ms | 0.57 ms | 66.3 ms (30.2 GB/s) | 40.8% | 751 MiB | 0 |

### E3 — Eviction Policy & Prefill Isolation (39% Capacity = 800 / 2,048 Experts)
- Zipf $\alpha = 0.85$: LRU `69.81%` → **Clock-LFU `74.31%`** (+4.50 pp, -15% misses)
- Zipf $\alpha = 1.05$: LRU `79.93%` → **Clock-LFU `82.62%`** (+2.69 pp, -13% misses)
- Zipf $\alpha = 1.25$: LRU `87.22%` → **Clock-LFU `88.60%`** (+1.38 pp, -11% misses)
- Real-I/O prefill ring isolation (ASan-verified): `0` Tier-2 decode slots evicted.

### E4 — Memory-Pressure Reclamation (`phys_footprint` in MiB, 8 Chunks = 2.04 GiB)

| Mode | Warm (8 ch) | `WARN` (6 ch) | `CRITICAL` (1 ch) | Regrow (4 ch) |
| --- | --- | --- | --- | --- |
| **Path A + Hard Release** | 2,104 MiB | **1,594 MiB (2.4 ms)** | **318 MiB (5.5 ms)** | 318 MiB (0.1 ms) |
| **Path A + Lazy Volatile** | 2,104 MiB | **1,594 MiB (2.2 ms)** | **319 MiB (5.0 ms)** | 1,084 MiB (15.5 ms) |
| Path B + Hard Release | 2,146 MiB | 2,114 MiB (11.8 ms) | 1,349 MiB (241.1 ms) | 1,349 MiB (0.1 ms) |
| Path B + Lazy Volatile | 2,147 MiB | 2,115 MiB (3.8 ms) | 1,350 MiB (284.7 ms) | 2,115 MiB (0.0 ms) |

### E5 — Shortcut-MoE Compute / NVMe Overlap (Disjoint Cold Offsets)
- Calibrated synthetic GDP + Shared mixer: **`1.19 ms/layer`**
- **Sequential (`Mixer → 3-expert NVMe`)**: **`2.47 ms/layer`** (`69.1 ms` / 28-layer token)
- **Overlapped (`NVMe || Mixer` via `MTLSharedEvent`)**: **`1.31 ms/layer`** (`36.8 ms` / 28-layer token) — **97.5% overlap efficiency, 46.8% speedup**.

---

## M2 — Core Metal 4 Kernel Parity & M5 Microbenchmarks

All core NemoChonk-Nano Metal 4 kernels (`shaders/nemochonk_kernels.metal`) verified against exact C11 FP64 references (`make test-kernels`):

| Kernel (Exact NemoChonk-Nano Dimensions) | Max Abs Err vs FP64 | M5 GPU Time | Notes |
| --- | --- | --- | --- |
| **MXFP4 Latent MoE (`w1` + clamped $\text{ReLU}^2$ + `w2` reduce, 10 exp = 33.4 MB)** | `6.87e-07` | **0.593 ms** | `56.4 GB/s` vectorized `uchar4`; `16.6 ms` across 28 MoE layers |
| **MoE Router Top-10 (`512 → 10`, `NORMALIZED_SIGMOID` × `3.16`)** | `2.22e-08` | **0.227 ms** | Exact top-10 ID match |
| **Gated DeltaProduct $P=3$ Step (`24` heads × `128 × 64` + Mamba2 gated RMSNorm)** | `4.58e-07` | **0.079 ms** | `2.5 ms` across 32 GDP layers; total 32-layer state = `27.1 MiB` |
| **DSA Lightning Indexer (`4 × 128`, 8K context, FP16 KV)** | `2.11e-08` | **0.061 ms** | `3.57×` faster after FP16 KV switch |
| **SparseMQA Decode (`16Q / 1KV`, `dim=256`, `top_k=2048`, FP16 KV)** | `8.21e-09` | **0.146 ms** | `1.53×` faster after FP16 KV switch |
| **3-Stream WideResidual Read + Fused RMSNorm (`dim=3072`)** | `3.65e-07` | **0.007 ms** | `0.5 ms` across 72 sublayers |
| **3-Stream WideResidual Write (`max_forget=0.1`, `dim=3072`)** | `8.05e-08` | **0.003 ms** | `0.2 ms` across 72 sublayers |

---

## M3 & M3.5 — Full 44-Block Engine, Native Tekken Tokenizer & First Real-Weight 95.2B Proof

- **Native C11 `tekken.json` tokenizer (`src/tokenizer.c`)**: Loads 262,144-token `tekken.json` in `~61 ms`; 100% token-for-token match against `mistral-common` across English, code, accents, emoji, and CJK.
- **Fused 29-CB Decode Loop**: Fused `CB2(L) + standalone blocks + CB1(L+1)`, reducing per-token command buffers from `72` to `29`.
- **Top-10 Next-Token Logit Parity (`"The capital of France is"`, Greedy)**:
  - **BF16 trunk (`7.85 GiB`)**: `#1 ' Paris' (18.2879)`, `#2 ' **' (16.4910)`, `#3 ' the' (15.0764)`.
  - **MXFP8 trunk (`4.77 GiB`)**: **10/10 exact rank match** (`#1 ' Paris' = 18.1613`, `#2 ' **' = 16.3019`, `#3 ' the' = 14.9023`) and **32/32 identical greedy tokens**.
- **Initial Real 95.2B Single-Token Throughput (Pre-FP4 Trunk, Pre-Spec)**:

| Profile | Trunk | Cache Chunks | Preloaded Experts | Real Cache Hit | Avg Decode | `phys_footprint` | OS Pressure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cold BF16 | BF16 (`7.85 GiB`) | 44 (`10.96 GiB`) | 0 (cold) | 71.3% | `136.1 ms/tok` (`7.35 tok/s`) | ~18.8 GiB | `1` |
| Cold MXFP8 | MXFP8 (`4.77 GiB`) | 56 (`13.95 GiB`) | 0 (cold) | 71.1% | `118.0 ms/tok` (`8.47 tok/s`) | ~18.7 GiB | `1` |
| Balanced MXFP8 (Warm) | MXFP8 (`4.77 GiB`) | 44 (`10.96 GiB`) | 3,520 (`24.6%`) | **87.0%** | **`88.4 ms/tok` (`11.32 tok/s`)** | **`16.01 GiB`** | **`1`** |
| Dedicated MXFP8 (Warm) | MXFP8 (`4.77 GiB`) | 56 (`13.95 GiB`) | 4,480 (`31.3%`) | ~88–90% | `84.6 ms/tok` (`11.82 tok/s`) | `18.78 GiB` | `2` |

---

## M4 — Batched Prefill, `.prstate` Prefix Cache & Live Multi-Turn Mistral Vibe Proof

| Stage | Optimization | Measured Prefill Rate | 7,846-Tok Prompt | Parity vs `B=1` |
| --- | --- | --- | --- | --- |
| Baseline (`B=1`) | Token-by-token isolated ring | `~12 tok/s` | ~650 s | reference |
| Batched v1 | Grouped-expert sweep (`B=1024`), scalar `4×8` GEMM | `47.9 tok/s` | ~164 s | `0.0000` |
| `simdgroup_float8x8` | M5 `32×32×32` `simdgroup_matrix<float,8,8>` GEMMs | `119.4 tok/s` (`B=1024`) | ~66 s | `0.000005` |
| Single-pass outer chunk | `B_outer` up to `6,144`, fixed `16 MiB` tiled `moe_hid` | `144.3–151.2 tok/s` | `58.5 s` | `0.000005` |
| `.prstate` Prefix Cache | Content-addressed RAM + NVMe state cache | Disk restore `30–79 ms` | **`2.73–3.02 s` TTFT** | `5.96e-08` |

*(Rejected `simdgroup_half8x8`: only `0.6%` faster while shifting real logits by `0.06`.)*

Verified live multi-turn Mistral Vibe sessions (`read_file("Makefile")` and `read_file("README.md")`, `7,846 → 9,632` tokens): warm prefix restore dropped Turn-1 TTFT from `59.9 s` to `2.73–3.02 s` with exact tool calls and answers.

---

## M5 — Tandem M5 Acceleration (Metal 4 MPP Neural Accelerators, FP16 KV, Elastic Cache & `SIGUSR1`)

- **M5 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d` `64×64×32` BF16×BF16→FP32)**: `2.57 → 6.20 TFLOPS` (`2.41×` over `simdgroup_float8x8`), real 95.2B logit diff `0.0019` (`10/10` rank match, `16/16` greedy match).
- **16-Bit FP16 SparseMQA KV Cache (`10 KiB/tok`)**: `64K = 640 MiB`, `128K = 1.25 GiB`; real 95.2B single-turn logit diff `0.0001`.
- **Packed `atomic<float>` MoE Waves + `2×48`-Slot (`306 MiB`) Double-Half Prefill Ring**:
  - `B = 1536` (typical file read): **`7.71 s` (`199.3 tok/s`)**.
  - `B = 4096`: **`14.53 s` (`281.9 tok/s`)**.
- **`SIGUSR1` Cancel-on-Disconnect**: Aborts 95.2B decode in **`94.2 ms`** (`< 1` token).
- **Hardening Pass (`05b1de6`, `e23f925`, `8d12899`)**: Fixed independent per-ring-half `MTLSharedEvent`s (eliminating concurrent-queue cumulative wait race), threadgroup shader barriers, incremental split-UTF-8 streaming, real-I/O ASan E3/E6 tests, exact Tier-2 admission rollback, and `.prstate` v3 `trunk_fingerprint` auto-pruning.

---

## M6 — Speculative Decoding (4–5-Gram Micro-Batch FP32 Kernels), FP8 LUT & Mach VM Guard

- **Startup Mach VM Admission Guard (`pr_vm_available_bytes`)**: Auto-clamps initial `--chunks` leaving `>= 3 GiB` OS headroom; elastic growth expands back when RAM frees up.
- **256-Entry Constant FP8 E4M3 LUT**: `+3.6%` (`5.93 → 6.14 TFLOPS`).
- **Prompt-Lookup Speculative Decoding (`--spec-draft 4`)**:
  - Replaced `32×64` BF16 MPP tiles on `tok_count <= 8` with exact-FP32 register-tiled micro-batch kernels + fused single-CB verify (admitting misses into Tier 2) + O(1) GDP/conv rollback.
  - `B=5` verify latency: `~371 ms → ~171 ms` (`2.17×`, peak burst `29.2 tok/s`).
  - **400-token Makefile edit (`T=0.0`)**: `10.25 → 16.18 tok/s` (**`1.58×`**, `86.9%` acceptance, `400/400` exact greedy match).
  - **140-token Makefile edit (`T=0.0`, mostly `[THINK]`)**: `10.91 → 12.93 tok/s` (`1.19×`, `140/140` exact match).
  - **120-token Makefile edit (`T=0.7`)**: `11.94 → 12.97 tok/s` (`1.09×`).
  - **120-token novel prose (`T=0.0`)**: `9.52 → 10.28 tok/s` (`1.08×`).

---

## M7 — Surgical FP4-F16 Trunk (`2.85 GiB`), Parked Sub-4-Bit Expert Factorial & 128K Prefill/Decode Acceleration

### Surgical Trunk Compression (vs Official BF16, Frozen `long_ids = 4577cbf6d963e852`)

| Trunk Variant | Size | Chunks | Short Top-1 | Long Top-1 (`pos 2400..2459`) | Long `avg_KL` | Long `max_KL` | `dPPL` | Fresh Code Gen | Tool / C11 SPSC |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| Official BF16 ref (`repacked`) | `7.85 GiB` | 44 | ref | ref | `0.0000` | `0.0000` | `+0.00%` | `9.61 tok/s` | PASS |
| Mixed MXFP8 (`repacked-mxfp8`) | `4.77 GiB` | 44 | `7/7` | `60/60` | `0.0035` | `0.0370` | `+0.96%` | — | PASS |
| Surgical `ffn,gdp` UE8M0 MSE (`de∈{-4..+2}`) | `2.77 GiB` | 48 | `7/7` | `58/60 (96.7%)` | `0.0273` | `0.2823` | `+1.61%` | `11.98 tok/s` | PASS |
| **Surgical `ffn,gdp` FP4-F16 + MXFP8 head (`repacked-fp4-trunk`)** | **`2.85 GiB`** | **48** | **`7/7`** | **`60/60 (100.0%)`** | **`0.0148`** | **`0.0918`** | **`+2.26%`** | **`16.35 tok/s` (`1.70×`)** | **PASS** |
| Surgical `ffn,gdp,mqa` FP4-F16 *(rejected)* | `2.76 GiB` | 48 | `7/7` | — | — | `0.2520` | `+5.17%` | — | — |

### Parked Sub-4-Bit Routed Expert Pilot (`exp/sub4bit-experts-pilot` @ `a24226a`)
2×3 factorial on `{L0, L13}` (`repacked-mxfp8-head`, `chunks=44`) proved `W2` dominates MoE quantization sensitivity:
- `A (Q3+Q3)`: `0.0188 KL`; `B (Q2+Q3)`: `0.0207 KL`; `C (Q2+Q2)`: `0.0498 KL`
- `D (Q2+MXFP4)`: `0.0095` total / `+0.0086` incremental KL / `+1.20%` inc dPPL on 2 layers
- `E (Q3+MXFP4)`: `0.0059` total / `+0.0027` incremental KL / `+0.21%` inc dPPL on 2 layers
- **Decision**: Parked; daily engine keeps all 14,336 routed experts in 100% native MXFP4.

### 128K Prefill & Single-Token Decode Kernel Acceleration (Real 95.2B, Near-Lossless Within Tolerance)

| Kernel / Stage | Mechanism | Measured Speedup | Parity / Accuracy Gate |
| --- | --- | --- | --- |
| `sparse_mqa_batch_shared_kv` | Shared FP16 KV tile across 16 Q heads (`16.06 KiB` TG) | **`4.57×`** (`6.03s → 1.32s` at 24K–30K) | `max_abs ≤ 4.58e-08` vs FP64 |
| `dsa_indexer_score_batch_mpp` | Native FP16 `half×half→float` MPP `64×64×32` (`21.00 KiB` TG) | **`10.8×`** (`4.10s → 0.38s` at 24K–30K) | **`2048/2048` (100%)** Top-K overlap |
| `dsa_topk_select_batch_radix` | 4-pass 8-bit radix histogram + single-pass compaction (`1.05 KiB` TG) | **`6.1–6.5×`** (`1.15s → 0.19s`, `144 GB/s`) | `bad = 0` (`N=1..32K` + ties) |
| `dsa_topk_select` (`B=1` decode) | Single-token 4-pass radix (`1.05 KiB` TG) | **`4.84×`** at 128K (`1.628 → 0.336 ms`) | `bad = 0` (`N=1..128K` + 128K ties) |
| Shared-expert NVMe overlap | Interleave `shared_w1/w2` inside `Step D` NVMe waits | **`-85–94%`** NVMe `io_wait` | Identical math |
| Chunkwise WY-DeltaProduct GDP | Pure-FP32 `C=16, M=48`, log-decay cumsum (`12 KiB` scan TG) | **`2.17×`** (`2.78s → 1.28s` at 24K–30K) | `st_diff ≤ 2.09e-07`, `out_diff ≤ 3.34e-06` |

- **32K Prefill (`PR_PROFILE=1`)**: **`143.16 s (228.9 tok/s) → 88.35 s (370.9 tok/s)`** (`1.62×`, `-54.8 s`); uninstrumented 6K chunk: **`396.6 tok/s`** (`15.49 s`).
- **Full Uninstrumented 128K Validation (`127,953` tokens, `--max-seq 131072 --chunks 48`)**:
  - Total prefill: **`371.19 s` (`344.7 tok/s` sustained)** (`0 → 64K`: `378.1 tok/s`; `116K → 123K`: `333.4 tok/s`).
  - **128K Needle-in-a-Haystack Retrieval**: exact PASS (`7492813`).
  - **Footprint & Politeness**: `phys_footprint = 15.5–16.6 GiB`, **`OS pressure = 1` (Normal)** throughout (host swap delta `+1.17 GiB`).
  - **128K `.prstate` v3 (`1.25 GiB`)**: save `242.3 ms`, fresh-process restore **`207.5 ms`**, warm 128K follow-up TTFT **`1,065.2 ms`** with exact greedy match.
  - **95.2B Kernel Parity vs pre-change baseline (`pos 2400..2459`)**: **`60/60` (100.0%) Top-1**, `dPPL = -0.01%`, `avg_KL = 0.000679`, `max_KL = 0.0106`.

---

## M8 — Native Stateful NDJSON Daemon & NoPE SparseMQA Working-Memory Experiments (Real 95.2B)

Replaced the OpenAI `/v1/chat/completions` bridge (`vibe_bridge.py`) with a single native stateful NDJSON server ([src/server.c](../src/server.c), `--serve-sock` `AF_UNIX` daemon + `--serve-stdio`) and added zero-shader-change NoPE SparseMQA KV primitives (`kv_evict`, `kv_save`, `kv_mount`, `.prkv` format = `10 KiB/tok`).

### Live Daemon & Code-Gen Baseline (`repacked-fp4-trunk`, `--chunks 48 --max-seq 32768 --spec-draft 4`)
- **Startup / IPC / Reconnect**: cold daemon ready in **`0.53 s`**, `AF_UNIX` NDJSON RTT **`18.6 µs`**, hot client reconnect **`0.53 ms`** (zero reload, live state preserved), mid-gen `poll()` cancel **`53.9 ms`** (exact subscriber fan-out match).
- **`.prckpt` Checkpoint**: save **`3.3 ms`** (`31.3 MiB` at `pos=16`), restore **`21.3 ms`**, **`16/16`** exact greedy replay match.
- **C11 Code Gen (`725` toks, `reason=eos`)**: **`15.17 tok/s`** (`spec 135/231 = 58.4%`, `phys = 17.47 GiB`, `OS pressure = 1`), native Tekken `34`/`35` `[THINK]`/`[CONTENT]` split, compiled with `xcrun clang -std=c11 -Wall -Wextra` with zero warnings and exact output.

### M8a — Zero-Prefill SparseMQA KV Eviction / Compaction (`kv_evict`)
Context: `4,722` tokens (`> 2048` DSA Top-K active) = `Span0` (`0..1068`, `EARLY_CODE`/`EARLY_PORT`) + `Span1` (`1068..3968`, `2,900` tokens of bulky code/noise + `MIDDLE_CODE`) + `Span2` (`3968..4722`, `LATE_CODE`/`LATE_TIMEOUT_MS`).

| Condition | KV Slots | Cost | `EARLY` Recall | `MIDDLE` (Evicted) | `LATE` Recall | Continuation Top-1 (`'Summary:'`) |
| --- | ---: | --- | --- | --- | --- | --- |
| Baseline (full) | `4,722` | — | **EXACT** | **EXACT** | **EXACT** | `' The'` (`16.1816`) |
| **`kv_evict(1068..3968)`** | **`1,822` (`-61.4%`)** | **`0.168 ms`, `0` prefill** | **EXACT** | **`NOT_FOUND` (cleanly erased)** | **EXACT** | **`' The'` (`16.2011`, `Δ=+0.02`)** |

- **Takeaway**: Because SparseMQA is 100% NoPE, physically compacting out dead middle spans (`[THINK]` traces, stale tool dumps) reclaims KV capacity in sub-millisecond time with zero re-prefill, zero corruption of earlier/later recall, and clean erasure of evicted facts (proving long-range exact recall lives in SparseMQA, not GDP).

### M8b — Mountable Pre-Encoded NoPE KV "Cartridges" (`kv_save` / `kv_mount`, `.prkv`)
Pre-encoded two real repo-code files independently from a shared `L0` base (`pos=43`): `file_a.prkv` (`1,550t`, `15.1 MiB`, prefill `5.34 s`, save `3.0 ms`) and `file_b.prkv` (`1,691t`, `16.5 MiB`, prefill `5.75 s`, save `2.8 ms`). Mounted directly into SparseMQA FP16 KV without running 95B prefill or traversing GDP:

| Condition | Total Pos | Load Cost vs. Prefill | Retrieval / Comprehension Result |
| --- | ---: | --- | --- |
| **M8b-0 Negative control (`L0` only)** | `43` | — | Correctly refused / did not hallucinate |
| **M8b-1 Oracle full prefill (`L0 + A + B`)** | `3,284` | `11,227.5 ms` | **4/4 EXACT** |
| **M8b-2 Single mounted cartridge (`A`)** | `1,593` | **`8.19 ms`** (**`652×` faster**) | **2/2 EXACT** (`VERMILION-3917-HERON`, `4096`) |
| **M8b-3a Dual mount (`<= 2048`, direct)** | `1,627` | `~9 ms` | **4/4 EXACT** across both independently encoded files |
| **M8b-3b Dual mount (`> 2048`, direct)** | `3,284` | **`16.76 ms`** (**`670×` faster**) | **4/4 EXACT** (DSA Top-2048 actively searching both cartridges!) |
| **M8b-3c Dual mount (`> 2048`, with `[THINK]`)** | `3,284` | `16.76 ms` | **2/4** (File B exact; generic `[THINK]` talked itself into `alpha_spec.c` missing because GDP never saw a mounted-file manifest) |
| **M8b-4 Mid-conversation mount after GDP drift** | `109 → 1,659` | **`10.54 ms`** | **2/2 EXACT** even after unrelated Turn 1 drifted all 32 GDP layers! |
| **M8b-5 Hot-swap (`kv_evict(A)` + `kv_mount(B)`)** | `43 → 1,734` | **`5.65 ms`** total | **2/2 EXACT** on File B; cleanly forgot evicted File A |
| **M8b-6 Real C code comprehension (`src/vm_slab.c`)** | `1,593` | **`~8 ms`** | **EXACT** (`vm_allocate(..., VM_FLAGS_ANYWHERE)`, `MADV_FREE_REUSABLE`/`MADV_FREE_REUSE`, `F_NOCACHE` in exact function names!) |

- **Key Finding & Practical Rule**: Mountable NoPE KV cartridges work dramatically well on real 95.2B weights (~650× faster context loading, full C code comprehension, survives mid-conversation GDP drift, instant hot-swap). When mounting multiple cartridges past `2,048` tokens with `[THINK]` enabled, include a tiny 1-line manifest in the prompt (e.g., `"Mounted files: alpha_spec.c, beta_spec.c"`) so GDP knows which cartridges exist and `[THINK]` queries them instead of assuming they are absent.

### M8c / M8d / M8e — Bare-BOS Scaling (`9.2K >> 2048`), Manifest Fix & `[THINK]` Budget + GC (Real 95.2B)

| Experiment | Setup | Measured Result |
| --- | --- | --- |
| **M8e — System-Prompt-Independent Cartridges (Bare `<s>`)** | Encoded `alpha_spec.c` (`1,550t`) from bare BOS `[1]` (zero system prompt), mounted in **`15.20 ms`** under an unrelated reviewer system prompt | **4/4 EXACT** (`VERMILION-3917-HERON`, `4096`, exact `vm_allocate(mach_task_self(), &addr, (vm_size_t)aligned, VM_FLAGS_ANYWHERE);`, `F_NOCACHE`) |
| **M8c-1 — 1-Line Manifest Fix on M8b-3c** | Dual bare-BOS mount (`3,293t > 2048`, `16.61 ms`) + `"Mounted files: alpha_spec.c, beta_spec.c."` + `[THINK]` enabled | **4/4 EXACT** (completely fixed M8b-3c's `2/4` miss!) |
| **M8c-2 — 4-File Cross-Repo Synthesis (`9,268t = 4.5× top_k`)** | Mounted 4 bare-BOS repo files (`Makefile` `1,950t`, `include/model.h` `1,945t`, `src/vm_slab.c` `2,265t`, `src/server.c` `3,056t`) in **`26.27 ms`** vs **`28,163 ms`** prefill (**`1,072×` faster**) + `[THINK]` enabled | **4/4 EXACT** (`xcrun clang` + `-std=c11`, `pr_model_kv_mount_slice`, `vm_allocate`, `PR_MAX_CLIENTS = 8`) |
| **M8d — Live `[THINK]` Budget (`128t`) + Post-Turn `[THINK]` GC** | Turn 1 capped at `128` think tokens (`cancel` + append `[/THINK]` + resume), evicted `131` `[THINK]` KV slots in **`0.404 ms`** (`363 → 232`, `0` re-prefill), then ran Turn 2 follow-up edit (`think_budget=96`) | Turn 1 **`32.46 s`** (`321t` vs `47.7 s`/`725t` uncapped = **`1.47×` faster**), `clang -Wall -Wextra` **0 warnings**; Turn 2 **`23.61 s`**, **0 warnings**, exact `Fib(0..14)` + `Total primes: 6` |

- **Architectural Payoff**: A `.prkv` repo cache encoded from bare `<s>` is **system-prompt-independent** (never needs re-indexing when prompts change), scales past `9K+` tokens (`4.5×` DSA `top_k`) at **`>1,000×` prefill speedup** when paired with a 1-line manifest, and pairs cleanly with live `[THINK]` budgeting + sub-millisecond post-turn `[THINK]` KV GC.

---

## M9 — Native 1-Layer MTP Speculative Decoding (`mtp_trunk.bin` + `mtp_experts.bin`, Real 95.2B)

Wired NemoChonk-Nano's official 1-layer Multi-Token Prediction (MTP) head (`mtp_layers.0`: NoPE SparseMQA + 512-expert Shortcut Latent MoE, plain residual) into the engine as optional sidecars (`make repack-mtp` → `mtp_trunk.bin` `80 MiB` MXFP8 + `mtp_experts.bin` `1.6 GiB` native MXFP4) with **zero new Metal shaders** and **zero `cache.c` changes**. Dedicated 2-chunk (`510 MiB` = `160/512` hot MTP experts) `PrExpertCache` hooked into `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` + 1-layer FP16 `mtp_kv` (`40 MiB` at `32K`).

### Fusion Formula Empirical Verification (Real 95.2B, Depth=1)
Tested all 4 combinations of pre-/post-`final_norm` main hidden state `h` and `[e, h]` vs `[h, e]` concatenation into `mtp_linear [3072, 6144]`:
- **`[RMSNorm(embed(tok), mtp_norm_e), RMSNorm(h_post_norm, mtp_norm_h)]`** → **`69.2%` acceptance** (exact formula; all other 3 variants yielded `0.0%–4.8%`).
- Recursive depth chaining (`d >= 1`): passing raw `mtp_x_buf` vs post-`mtp_norm` `x_norm_buf` produced identical acceptance (`52.0%` vs `51.7%` at depth=2; `41.6%` vs `43.3%` at depth=3).

### Depth Sweep on 512-Expert MoE (`repacked-fp4-trunk`, `--chunks 48 --max-seq 32768`)
- **Fresh C11 code (`T=0.0`, `180t`, all `180/180` exact greedy parity)**: `baseline 13.93 tok/s (1.00×)` → **`MTP depth=1: 17.39 tok/s (1.25×, acc=70.5%)`**, `depth=2: 17.27 tok/s (1.24×, 52.0%)`, `depth=3: 14.38 tok/s (1.03×, 41.6%)`.
- **Fresh prose (`T=0.7`, `150t`)**: `baseline 13.91 tok/s (1.00×)` → **`MTP depth=1: 16.46 tok/s (1.18×, acc=56.8%)`**, `depth=2: 16.04 tok/s (1.15×, 46.4%)`, `depth=3: 11.77 tok/s (0.85×, 24.8%)`.
- **Why `depth=1` wins on a 512-expert MoE**: Each extra draft token expands `B` in `pr_model_verify_batch`, fanning out linearly across unique routed experts (~17 at `B=2`, ~25 at `B=3`, ~33 at `B=4`) and SSD misses, plus `~11 ms` per MTP draft step. `B=2` (`depth=1`) captures the bulk of the speedup with minimal MoE fan-out.

### Final 4-Workload A/B Benchmark (`hybrid ng4+mtp1` = Free 4–5-Gram First, Else MTP Depth=1)

| Workload | Baseline (`off`) | `ngram-4` only | `MTP depth=1` only | **`hybrid ng4+mtp1` (Default)** | Exact Parity |
| --- | --- | --- | --- | --- | --- |
| **`fresh_c11` (`T=0.0`, `180t`)** | `13.63 tok/s` (`1.00×`) | `18.52 tok/s` (`1.36×`, `81.2%`) | `18.46 tok/s` (`1.35×`, `72.8%`) | **`20.30 tok/s` (`1.49×`, `72.6%`)** | **`180/180`** |
| **`make_edit` (`T=0.0`, `200t`)** | `13.63 tok/s` (`1.00×`) | `17.60 tok/s` (`1.29×`, `44.2%`) | `18.79 tok/s` (`1.38×`, `78.4%`) | **`19.61 tok/s` (`1.44×`, `66.4%`)** | **`200/200`** |
| **`prose` (`T=0.7`, `150t`)** | `13.50 tok/s` (`1.00×`) | `15.36 tok/s` (`1.14×`, `50.0%`) | `16.38 tok/s` (`1.21×`, `56.4%`) | **`16.49 tok/s` (`1.22×`, `53.2%`)** | Lossless rejection |
| **`chat` (`T=1.0, min_p=0.005`, `150t`)** | `13.86 tok/s` (`1.00×`) | `17.00 tok/s` (`1.23×`, `50.0%`) | `15.75 tok/s` (`1.14×`, `44.5%`) | **`17.48 tok/s` (`1.26×`, `51.8%`)** | Lossless rejection |

- **Result**: `hybrid ng4+mtp1` (`--spec-draft 4 --mtp-depth 1`, default whenever `mtp_trunk.bin` + `mtp_experts.bin` are present) wins **4 out of 4 workloads** with zero regressions, hitting **`19.6–20.3 tok/s` (`1.44–1.49×`)** on coding/editing and **`16.5–17.5 tok/s` (`1.22–1.26×`)** on prose and `T=1.0` chat with **`380/380` exact greedy parity**.

### M9.1 — Multi-Turn `T=1.0` Chat Regression Diagnosis & `verify_batch` Cache/CB Fixes
Live `--chat --spawn` (`T=1.0`, `gc_think=True`, `--max-chunks 56`) exposed a real multi-turn regression where `mtp_depth=1` dropped from `17.53 / 15.59 tok/s` (`mtp=0`) down to `16.56 / 13.80 tok/s` (`hit%` crashed `85.7% → 76.7%`). Fixed 5 root causes:
1. **Clock-LFU starvation in `pr_cache_pin_if_resident`**: Added `touch_lfu` so speculative verify hits update `freq` + `last_tick` instead of decaying hot preloaded experts to `freq=0`.
2. **Draft-only Tier-2 cache pollution**: `verify_batch` now admits only token-0 (`cur_tok`, guaranteed committed) misses into Tier 2 (`prefill_io_event[0]`) and streams draft-only (`t >= 1`) misses through Tier-3 ring half 1 (`prefill_io_event[1]`, `0` Tier-2 evictions).
3. **29-CB Fusion + Elastic Growth for `verify_batch`**: Fused `embed + standalone + CB2(L) + CB1(L+1) + lm_head` into 29 CBs (eliminating 30 GPU-CPU sync stalls per `B=2..5` step) and hooked `maybe_grow_tier2_cache()` into `pr_model_verify_batch`.
4. **Turn-boundary `mtp_pos` reset + `--mtp-depth 0` skip**: Reset `m->mtp_pos = 0` on prompt prefill / `kv_evict` so Turn 2+ doesn't attend to stale evicted `[THINK]` KV; skip loading `590 MiB` MTP sidecars when `--mtp-depth 0`.
5. **Adaptive MTP backoff (`src/server.c`)**: If a 16-step MTP window drops below `58%` acceptance (high-entropy `T=1.0` stretches), pause MTP for 24 tokens so free `ngram-4` + `B=1` runs at full speed.
- **Measured Recovery (2-turn `T=1.0` `--chat --spawn`)**: Turn 1 `16.56 → 17.05–18.82 tok/s` (`hit 79.2% → 83.5%`), Turn 2 `13.80 → 17.26 tok/s` (`+25%`, `hit 76.7% → 81.6%`, matching `mtp=0` `81.6%` and beating `mtp=0`'s `16.85 tok/s`); fresh C11 `hyb` `17.54 tok/s` vs `15.81` (`ng4`) / `14.34` (`base`).

### M10 — Memories as Text Instead of `.prkv` (Real 95.2B)
Pinned files and `.prkv` were removed after this ([docs/DECISIONS.md](DECISIONS.md), section 11).

Each question needs one fact that is only in the memory. `T=0`, effort `low`, `--max-seq 32768`, one run per question, new chat every time.

| How Nano gets the fact | 4 memories × 3 sizes (1, 21, 61 lines) | 8 memories of 7–8 lines |
| --- | --- | --- |
| Not at all | `0/4` | |
| Text in the chat | `12/12` | |
| `.prkv`, loaded for Nano | `4/12` | |
| `.prkv`, Nano calls `load_memory` | `1/12` (loaded in `9`) | |
| Text, loaded for Nano | | `8/8` |
| Text, Nano calls `load_memory` | | `8/8` |
| Text, loaded, then compaction before the question | | `8/8` |

### M11 — First Message, Memory List and Compaction During a Task (Real 95.2B)

**The system prompt holds only stable text; git, notes and the memory list go in with the first message.** Time to answer a first message:

| First message | Before | After |
| --- | --- | --- |
| "Hi", something changed since the last chat (cache 16–32 chunks) | `10.8–11.2 s` | `4.3–5.4 s` |
| "Hi", nothing changed (cache 16–32 chunks) | `2.2–2.6 s` | `4.4 s` |
| Normal length, nothing changed | `3.4–4.6 s` | `4.5–4.8 s` |

Slower when nothing changed, because the list is now read with every first message. Nano finds a memory that was added during the chat: `5/8` before, `8/8` after.

**Compaction during a task keeps the running message and the newest tool result.** Task: read 12 files, write the 12 codes to one file. `--max-seq 16384`, two runs per version, so a small sample.

| | Runs that finished | Time | Tool calls |
| --- | --- | --- | --- |
| Before | `1/2` | `248 s`; the failed run `1,069 s` | `14`; `48` (the limit) |
| After | `2/2` | `350 s`, `334 s` | `21`, `21` |

In the failed run Nano read the same files again and again and never wrote the result. The old code removed earlier tool results in the middle of the task to make room; that step is gone.

### M12 — Folder Search Shows the Best Passages First (Real 95.2B)

The old `grep` over a folder took the first 10 matching lines of each file and showed 35 in file order, so a later answer never appeared. Now matches are grouped into passages (a Markdown section, a function), ranked, and the best are shown whole.

Without the model, 14 searches Nano had made, with 18 places that hold an answer: `10/18` shown before, `15/18` after; average result `2.7 KB` before, `4.4 KB` after.

With Nano: 20 Markdown files (`152 KB`), 12 questions, new chat each, `T=0`, effort `low`, `--max-seq 65536`, one run per version.

| | Before | After |
| --- | --- | --- |
| Right answers | `12/12` | `12/12` |
| Median time | `70 s` | `55 s` |
| 11 questions without "list all machines" | `757 s` | `712 s` |
| "List all machines" | `1,033 s` | `1,024 s` |
| Tool calls | `95` | `95` |

The time difference is small enough to be chance. "List all machines" used the limit of 48 tool calls both times. After the change `12,170` of the `18,870` tokens Nano wrote were thinking, so writing, not searching, takes most of the time.

### M13 — Same Result Whatever Is in RAM (Real 95.2B)

When several tokens were processed together, the experts were added up as they finished: first those in RAM, then those from the SSD. Another order means another rounding, so the same text gave different numbers depending on the cache. Each expert now writes to its own slot and `moe_sum_experts` adds the slots in the router's order.

`1,000` tokens of Redis `t_zset.c` read, then `150` scored three at a time:

| | Before | After |
| --- | --- | --- |
| Mean NLL, `48` chunks (each run) | `0.6799`, `0.6887`, `0.6887` | `0.6781`, `0.6781`, `0.6781` |
| Mean NLL, `40` chunks | `0.6795` | `0.6781` |
| All logits with `48` and `40` chunks | different | identical bytes |
| Scoring, `48` chunks (each run) | `41.2`, `39.7`, `40.6 ms/token` | `51.3`, `45.2`, `39.3 ms/token` |
| Scoring, `40` chunks | `42.4 ms/token` | `43.3 ms/token` |
| Reading | `5.0–5.7 s` | `5.1–5.9 s` |

The times after the change vary too much to rule out a small slowdown. Reading takes up to `189 MB` more for the slots (`30 KB` per token, at most `6,144` tokens at once), freed afterwards. `make test-server` checks the same thing on the small synthetic model.

### M14 — The Cache Remembers Experts It Evicted (Real 95.2B)

Clock-LFU forgot an expert's use count when it evicted it, so a returning expert started at `1` and was soon evicted again. The count now survives eviction and halves every `96` writing steps (one step writes one token, or a few when drafting).

The first two rows are two questions about a folder of notes, asked one after the other with the normal settings (`48–56` chunks, drafting on), one run per rule. Both rules wrote the same answers. The last two rows are `300` tokens of Redis `t_zset.c` fed one at a time, without drafting, after reading `1,000`:

| | Clock-LFU | Recent uses remembered |
| --- | --- | --- |
| Question 1, `901` tokens | `14.1 tok/s`, `64%` in RAM | `15.4 tok/s`, `78%` in RAM |
| Question 2, `632` tokens | `12.6 tok/s`, `58%` in RAM | `13.9 tok/s`, `68%` in RAM |
| Redis, run 1 | `65.2 ms/token`, `83.3%` in RAM | `66.0 ms/token`, `87.3%` in RAM |
| Redis, run 2 | `63.1 ms/token`, `85.2%` in RAM | `63.2 ms/token`, `87.4%` in RAM |

About `10%` faster when answering with tools, no gain on one continuous text where most experts were already in RAM. Logits over `150` scored tokens are byte-identical to M13. `make test-cache-stress` checks that evicted experts are remembered and that old uses fade.

When memory pressure moved a slot while the same expert was being loaded, two copies stayed. Both now shared one use count, so the unused copy was kept as long as the expert was popular: `116` of `320` slots after `make test-cache-stress`. An unused copy is now evicted first (`0` left).

Replaying the expert use of 11 recorded questions showed nothing more to gain from the rule itself. Experts missing per writing step:

| Rule | Missing |
| --- | --- |
| Clock-LFU | `124.7` |
| Recent uses remembered | `85.8` |
| ... and start counts taken from the saved profile | `85.6` |
| ... and uses while reading counted too | `84.9` |
| Perfect knowledge of the future | `35.9` |

### M15 — Fewer Guesses at the Start of a Repeated Passage (Real 95.2B)

Guesses copied from earlier text always came four at a time. In `42` of `145` such steps none was right, but after a step where all were right, the next averaged `3.3` of `4`. Now the engine guesses `1`, then `2`, then `4` tokens as long as all are right.

Two questions about a folder of notes, `T=0`, `1,532` tokens, the same text in every run:

| | Always 4, run 1 | Always 4, run 2 | 1, 2, 4 |
| --- | --- | --- | --- |
| Question 1 | `14.8 tok/s` | `15.4 tok/s` | `16.0 tok/s` |
| Question 2 | `14.0 tok/s` | `14.6 tok/s` | `15.2 tok/s` |
| Steps with copied guesses | `145`, `29.6 s` | `145`, `26.7 s` | `183`, `24.3 s` |

About `4–8%` faster, with one run of the new rule. The same engine varied by `4%` between runs. Before this change a step took `74 ms` without a guess, `101 ms` with one and `204 ms` with four; the MTP guess itself takes about `11 ms` more.

### M16 — The Stops Between CPU and GPU Cost Little (Real 95.2B, Not Kept)

The GPU stops `28` times per step so the CPU can look up the experts. It was idle for about `7%` of the writing time. Skipping the stop when all ten experts are in RAM cannot help: none of `195` single-token steps had all its experts in RAM.

Tried instead: sending each layer's mixer, which doesn't depend on the chosen experts, together with the router, so the GPU works while the CPU looks up. Switched on and off at every other step of the same run (`911` steps), the text stayed the same and a step took `1.7%` less time, no more than the measurement error. Not kept.

### M17 — Fixed Texts for the Quality Check (Real 95.2B)

`tools/eval_precision.py` scored our own source files, which change with every commit. It now scores the last `120` tokens of five answers written by Mistral's own servers (`tools/eval_answers.json`, token counts match theirs), plus the seven short prompts, the tool call and the compiled C code. One run takes about `90 s`.

| Answer | Mean NLL |
| --- | --- |
| C code | `0.45351` |
| Prose | `0.36015` |
| Maths | `0.15119` |
| French | `0.14790` |
| Long (from token `2,400`) | `0.82663` |

A second run of the same engine gave byte-identical logits everywhere. Its speed differed by `4%`, so this checks quality, not small speed gains.

### M18 — Skipping Zeros and Rare Neurons Is Not Worth It (Real 95.2B, Not Kept)

An expert has two halves of `1.6 MiB`. The first decides which of its `4,096` neurons fire, the second is only needed for those that do. The stored weights themselves can't be made smaller: only `10.7%` of them are zero, and perfect compression would save about `3%`.

Recorded for `2,393` tokens of the answers in `tools/eval_answers.json`: `15%` of the neurons fire per use. Two ideas built on that:

- **Leave the second half's weights of rarely used neurons on the SSD.** Three answers chose the rare neurons, the other two tested the choice (`3,050` experts, `135,508` uses). There is no unused group:

| Neurons kept in RAM | Uses that still need one of the others |
| --- | --- |
| `50%` | `99.4%` |
| `75%` | `97.8%` |
| `95%` | `92.0%` |

- **Skip the zeros in the calculation.** Ten experts take `0.39–0.83 ms` on the GPU in `make test-kernels`, at best about `11 ms` per token for all `28` layers. Skipping `85%` of the second half could save at most `3–5 ms` of a step of about `74 ms`, so `4–6%`. That is before the cost of gathering scattered neurons, and the experts file (`44.6 GiB`) would have to be rewritten in another order. Not built.

### M19 — Nano Keeps Its Thinking While a Task Runs (Real 95.2B)

In a real cleanup task Nano took `66` steps and `8` compactions without editing a file. `28` of its `66` thoughts were cut off at our limit of `512` tokens, often in the middle of the plan, and every thought was removed from the context before the next step. Mistral's own format keeps the thinking, and High and Max never had room to work.

- Thinking before a tool call now stays until the reply is done and is then removed with the tool results.
- The limit on thinking is `8,192` tokens per step, at most half of the free context. It only catches a Nano that repeats itself; the effort level decides the rest.
- The limit of `2,560` tokens per step is gone: a step may use all the room there is.

Same small task before and after (`4` duplicate files, `9` links, a manifest and checksums to update), one run each: both did everything right in `10` steps. Before: done after `185 s`, `1,070` tokens of thinking. After: all edits done and verified, stopped at the `200 s` limit during a last check, `1,058` tokens of thinking. No thought came near `512` tokens and nothing was compacted, so this shows that nothing broke, not that long tasks go better.

### M20 — Compaction Keeps the Latest Steps (Real 95.2B)

In the same failed cleanup task ([M19](#m19--nano-keeps-its-thinking-while-a-task-runs-real-952b)) every compaction went from about `52,000` to `5,000` tokens. The summaries said "update those references" without naming one change, so Nano read everything again, eight times.

- **Latest steps stay:** up to `20%` of the context, token for token, with thinking and results.
- **Summary:** up to `4,096` tokens instead of `1,024`, a quarter of it for thinking instead of `128` tokens. It asks for every remaining change with file, old and new value.
- **Notice before a compaction:** decided with the size of the new results, without numbers, and always followed by one step to save something if there is room. It no longer comes back after the compaction.
- **Bug fixed:** the end marker `</s>` between Nano's tool calls and the results was only written after a compaction. Mistral's format has it in every step.
- **Bug fixed later:** the app crashed at a second compaction in the same task. Steps kept by the first one shared their memory with newer steps. The tests had only compacted once with steps to keep.

One real run with a small context (`20,480`), reading four reports and then changing `8` links: compacted once in the middle. The summary listed the changes still to do with line numbers and both paths. Nano went on at the exact line where it was, read nothing twice, and saved its findings when told. It had not started the edits when the run was stopped at `330 s`.

### M21 — Where One Step's Time Goes, and Two Fixes (Real 95.2B)

GPU timestamps around every stage, in a temporary copy of the engine. The most common step (two tokens, `56` chunks), in ms:

| Part | Before | After |
| --- | --- | --- |
| Fixed weights | `22.9` | `22.2` |
| Experts | `23.0` | `21.2` |
| GPU waits for the SSD | `11.9` | `10.5` |
| GPU waits for the CPU to prepare the next part | `11.1` | `8.6` |
| Output layer | `6.5` | `6.6` |
| Choosing the experts | `5.8` | `1.0` |
| Work sent, GPU not started | `3.6` | `3.8` |
| Everything else | `3.6` | `4.2` |

- **Jobs side by side.** The code sent all experts of a layer without barriers so they could run together, but the encoder was in Metal's default mode, which runs jobs one after another. Every dependency already had its barrier, so only the mode had to change.
- **Choosing the experts.** One GPU thread searched `512` scores ten times while `255` waited: about `0.2 ms` per layer, not the `2 us` in its comment. Now every thread counts how many scores are ahead of its own.

Switched on and off between steps of one run (`655` steps): two-token steps `83.7 → 74.8 ms`, one-token steps `68.3 → 61.3 ms`. Old and new engine, same three questions, identical text: writing `15.9 → 17.4 tok/s`, reading about `8%` faster.

**More RAM for experts is not worth it.** Before the fixes: `40` chunks `15.5 tok/s`, `56` chunks `15.8` and `16.1`, `70` chunks `16.2`. The last `3.5 GB` bring `1–2%`, less than two equal runs differ.

Still open: the first half of the experts reads memory at `61 GB/s` when several tokens run together, the second half at `91`, and a single token at about `117`.

### M22 — 4-Bit Weights, Four Rows at a Time (Real 95.2B)

The kernels for several tokens (both halves of an expert, and the 4-bit fixed weights) read one row per SIMD group and checked the token count inside the loop. Now they share one version that reads four rows and is compiled once per token count. `7` and `8` tokens run as two groups.

`448` experts, `16` per layer as in a real step, every expert used by this many tokens, in ms:

| Tokens | First half | Second half |
| --- | --- | --- |
| 1 | `10.2 → 6.0` | `6.4 → 5.8` |
| 2 | `12.1 → 7.5` | `9.0 → 6.0` |
| 4 | `17.0 → 11.4` | `14.2 → 8.3` |

A loop up to the compiled token count is not unrolled: `30%` slower from three tokens on. The loop has a fixed bound and skips unused tokens instead.

Switched between steps of one run (`847` steps): two-token steps `74.9 → 70.0 ms`. One-token steps use other kernels and did not change.

**Rounding.** Up to `5` tokens, the most a writing step uses, an expert's results are the same bit for bit. For `6` to `8`, used while reading, the last digit can differ, and sometimes another tenth expert is chosen. Both versions are equally close to the FP64 results. Scores of the fixed answers, compared with [M17](#m17--fixed-texts-for-the-quality-check-real-952b), go both ways:

| Answer | Mean NLL | Change in perplexity |
| --- | --- | --- |
| C code | `0.45306` | `-0.05%` |
| Prose | `0.36157` | `+0.14%` |
| Maths | `0.15362` | `+0.24%` |
| French | `0.14575` | `-0.22%` |
| Long (from token `2,400`) | `0.83077` | `+0.41%` |

## M23 — Compared with Mistral's Own Code; a Longer Memory for the MTP Head Is Not Worth It

Read Mistral's vLLM code for this model (`vllm/models/mistral/mistral_large5/nvidia/` in `Mistral5-NemoChonk-Preview`, commit `16916ca`) next to the engine. On paper only: same formulas, constants and layer order in the text model, and the same MXFP8 scales on the six tensors checked. Vision and the tokenizer were not compared.

One difference: Mistral's MTP head sees every token, prompt included. Ours starts empty each turn and remembers only the tokens it drafted from. Right guesses at depth 1, without n-gram drafts:

| Text | Now | Whole answer | Whole chat |
| --- | ---: | ---: | ---: |
| C answer (46-token prompt, 450 tokens) | `75.1%` | `77.9%` | `76.5%` |
| Prose answer (30-token prompt, 450 tokens) | `49.2%` | `48.2%` | `48.7%` |
| Explaining code (1,824-token prompt, 400 tokens) | `47.8%` | `48.3%` | `52.1%` |
| All | `56.8%` | `57.3%` | `58.4%` |

At the same 828 places the whole chat gave 24 more right guesses (47 gained, 23 lost). That is about `1%` more tokens per step, `3%` in the best case, before the cost of remembering. Not built.

## M24 — The Model as Published, Next to the Compressed One (Real 95.2B)

`make repack-native` against `make repack-fp4-trunk`, same engine and same three questions (code, a Makefile, French), `170` tokens each, greedy, drafting on, one run each:

| Version | Chunks | Writing | Reading | Experts missing per token | Engine memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compressed | `48` | `16.7 tok/s` | `249–310 tok/s` | `64.7` | `17.0 GB` |
| As published | `28` | `10.3 tok/s` | `212–270 tok/s` | `109.5` | `17.0 GB` |
| As published | `36` | `10.4 tok/s` | `221–270 tok/s` | `90.3` | `19.0 GB` |

macOS reported normal memory pressure and swapped nothing out. `8` more chunks don't help: reading the 16-bit core takes the time. Quality was not measured again (M7: the compressed core has `2.3%` higher perplexity).

## M25 — Ways to Answer Questions About a Folder Faster (Real 95.2B)

Tests only, nothing was built except the new search.

20 Markdown files (152 KB), 12 fact questions, each asked once per version. The same setup can differ by about 12% between runs.

| Test | Right | Typical question | Note |
| --- | --- | --- | --- |
| Librarian: ask each saved page separately | 10/12 | 40 s | |
| One big page with all files, thinking limited to 200 tokens, short answers | 11/12 | 14 s | 40,000 tokens, read once in 109 s, 443 MB |
| Nano with its tools, old search | 12/12 | 70 s | "list all machines" took 17 minutes |
| Nano with its tools, new search (in the app since `081bb2d`) | 12/12 | 55 s | same number of lookups |

Without "list all machines", run on the same day:

| Test | Right | Typical question | Total |
| --- | --- | --- | --- |
| Today's app | 11/11 | 52 s | 686 s |
| At most 128 thinking tokens after a tool result instead of 512 | 11/11 | 48 s | 610 s |
| The app searches with the words of the question and attaches the best passages | 11/11 | 29 s | 578 s |

With passages attached, 7 questions needed no lookup and took 177 s instead of 335 s. When the answer was not in the files, Nano searched longer than before (176 s instead of 112 s).

Search by meaning, without Nano: 30 questions worded differently from the text on purpose, 260 passages from the same files. Right passage in the first 5: words `6`, the model built into macOS `3`, bge-small `16`, words and bge-small together `16`. Dropped.

## M26 — Does Nano Use `file_map` Without Being Told To? (Real 95.2B)

Two questions about this repository's own code, one run each, temperature 0, read-only. Until now the instructions said to call `file_map` first on every large file.

| Version | "Where is compaction decided in `pr_ipc.c`?" | "What are the main parts of `pr_app.c`?" |
| --- | --- | --- |
| Old map, told to use it first | 102 s, 6 calls | 182 s, 12 calls |
| New map, told to use it first | 154 s, 7 calls | 69 s, 1 call |
| New map, not told | 73 s, 5 calls, map not used | 58 s, 1 call: the map |

All three found the same two places for the first question. The order was removed.

The map was then tried on 69 files of about 60 types, old and new version side by side. What came out empty or wrong before: HTML, Java and C# (`{` on its own line hid the whole class), C++ with `public:`, Fortran, reStructuredText, patches, notebooks, BibTeX, subtitles, and JSON with 60,861 entries. Still weak: batch files, Vue, Haskell, SVG and logs. About 19,000 real files under ASan: no errors left, one found (a read before the start of the line table, now tested). 13.6 MB of JSON: 69 ms.

**Zoom** (`inside`, and the last line of each part). Two questions, one run each, temperature 0. Nano used `inside` by itself in the second one, twice, one inside the other, and took the longest function (465 lines) from the line ranges. It then read that function whole anyway: 143 s, 8 calls. In the first it didn't use it (239 s, 8 calls; the question named a function that doesn't exist). No version without zoom was run, so nothing is known about time saved.
