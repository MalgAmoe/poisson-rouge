# Poisson Rouge — Architecture Decisions

Concise record of why the engine is shaped the way it is, backed by direct measurements on **Apple M5 (32 GiB Unified Memory, macOS 26.2)** running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`**.

---

## 1. Host Language: C11 + Single `-fobjc-arc` `.m` Driver + Metal 4.0
- **Choice**: Keep host logic in plain C11 (`src/*.c`), isolate Apple Metal 4 / `MTLIOCommandQueue` / `libdispatch` inside three ARC Objective-C files (`src/metal_backend.m`, `src/metal_kernels.m`, `src/vision.m`), and share exact struct layouts with MSL via [include/shared_types.h](../include/shared_types.h).
- **Why**: Zero FFI binding lag on macOS 26.2 Metal 4 APIs (`MTL4CommandQueue`, `MetalPerformancePrimitives`), direct `<mach/mach_vm.h>` access, ARC solely on async GPU/IO lifetimes, and sub-second `xcrun clang` builds with zero dependencies.

## 2. Dynamic Expert Cache: Path A (Mach VM Slabs) + Fewest Recent Uses Out First + Hard Release + MTLIO
- **Choice**: Use **Path A** (`vm_allocate` + `newBufferWithBytesNoCopy` 255 MiB chunks + 57 KiB `gpuAddress` lookup table) evicting **the expert with the fewest recent uses** (a use counts half after `96` writing steps, and the count is remembered after eviction), **hard chunk release** (`MTLPurgeableStateEmpty` + `vm_deallocate`) with hot-slot salvage on `WARN`, and async **`MTLIOCommandQueue`** reads. The earlier experimental variants (Path B placement sparse buffers, `PrPreadPool`, lazy volatile shrink, and LRU) were retired after M1 benchmarking (historical comparison numbers remain in [docs/LOG.md](LOG.md)).
- **Why**: Measured head-to-head on M5, Path A is **30–40% faster** (`0` GPU sparse-tile remap overhead), supports **~20 µs CPU `memcpy` hot-slot salvage** on memory-pressure shrink, immediately returns physical footprint to macOS under pressure via hard release, and reaches **87.0% real cache hit rate** (`11.32 tok/s`) with only 24.6% of experts (`3,520 / 14,336`) resident in `10.96 GiB`.

## 3. Trunk Format: Mixed BF16 / Local RTN MXFP8 (`~4.8 GiB`) over Pure BF16 (`7.85 GiB`)
- **Replaced by [§9](#9-surgical-fp4-f16-trunk-285-gib--parked-sub-4-bit-experts)**: the trunk in use is `2.85 GiB`, with the largest projections in 4-bit and `lm_head` in MXFP8. Which parts stay in BF16 still holds.
- **Choice**: Repack heavy 2D trunk projections to local RTN OCP MXFP8 (`FP8 E4M3FN` + `UE8M0` block-32 scale) (`make repack-mxfp8`, since removed), while keeping `output.weight` (`lm_head`), norms/conv1d, GDP `w_decay`/`w_beta`, DSA indexer `wk`/`weights_proj`, MoE router `gate`, and disk-offloaded `tok_embeddings.bin` (`6 KiB` `pread`) in BF16/FP32 (matching upstream unquantized exclusions).
- **Why**: Saves **`~3.0 GiB`** of pinned RAM (~960 extra cached experts) while keeping precision-sensitive routing/gating/head weights in BF16 (`output.weight` stays BF16; the `2.01×` MXFP8 `lm_head` figure in `test_kernels` is an isolated kernel microbenchmark, not active on the packed BF16 head). Preserves **10/10 exact top-10 rank match** (`#1 ' Paris' = 18.1613` vs `18.2879`) and **32/32 identical greedy tokens** on real 95.2B weights.

## 4. Prefill Compute: M5 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d` BF16×BF16→FP32)
- **Choice**: Use Metal 4 `mpp::tensor_ops::matmul2d` (`64×64×32` for trunk, `32×64×32` for grouped MXFP4 experts) with `bfloat` tiles and FP32 accumulation, paired with packed `W1`/`W2` waves (each expert writes its own slot, then `moe_sum_experts` adds them in the router's order) and a `2×48`-slot (`306 MiB`) Tier-3 prefill ring with double-half pre-mixer NVMe prefetch.
- **Why**:
  - `bfloat` preserves full FP32 exponent range (`2^-126..2^+127`) so UE8M0 block scales never overflow/underflow, while matching FP8/MXFP4 mantissa precision losslessly.
  - Hits **`6.20 TFLOPS`** (`2.41×` faster than `simdgroup_float8x8`), driving real 95.2B prefill from `12 tok/s` (`B=1`) → **`199.3 tok/s`** (`B=1536`, `7.71 s`) and **`281.9 tok/s`** (`B=4096`, `14.53 s`) with `0.0019` real logit diff.
  - Rejected `simdgroup_half8x8`: measured only `0.6%` faster while shifting real logits by `0.06`.

## 5. SparseMQA KV Cache & Prefix State: 16-Bit FP16 (`10 KiB/tok`) + `.prstate` v3
- **Choice**: Store all 8 SparseMQA layers' `kv_k_idx`, `kv_k`, `kv_v` as IEEE FP16 (`half4`) in Shared unified memory, and persist content-addressed prefix states (GDP `30.2 MiB` FP32 + FP16 KV) to disk as `.prstate` v3 (`--prefix-cache-dir`), embedding a `trunk_fingerprint` (header + tensor directory hash) to auto-prune stale caches after repacking.
- **Why**: Halves KV RAM and disk cache (`64K` context = **`640 MiB`**, `128K` = **`1.25 GiB`**), speeds up 8K DSA indexer **`3.57×`** (`0.061 ms`) and SparseMQA decode **`1.53×`** (`0.146 ms`), keeps real 95B logit drift to **`0.0001`**, and restores a full `128K` (`1.25 GiB`) prefix from NVMe in **`207.5 ms`** (`30–79 ms` at `8K`).

## 6. Multitasking Politeness: Elastic Tier-2 Cache + `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`
- **Choice**: With the `2.85 GiB` surgical FP4-F16 trunk, start at **`48` chunks** (`11.95 GiB` = `3,840` experts, `~15.5–16.6 GiB` total footprint even at `128K` context, `OS pressure = 1`), gently auto-grow up to `--max-chunks 56` when OS pressure is Normal with `>= 2.5 GiB` headroom below `recommendedMaxWorkingSetSize`, and hard-release coldest chunks immediately on `WARN`/`CRITICAL`.
- **Why**: Gives near-Dedicated speed when the laptop is idle while keeping `128K` context comfortably inside `32 GiB` without starving macOS.

## 7. Engine Interface Boundary: Native Stateful NDJSON (`AF_UNIX` Socket + `stdio`)
- **Choice**: Skip OpenAI `/v1/chat/completions` completely (dropped `tools/vibe_bridge.py`) and expose one native stateful NDJSON protocol in [src/server.c](../src/server.c) over `--serve-sock <path>` (`AF_UNIX` daemon, default `--max-seq 32768`) and `--serve-stdio`, paired with the zero-dependency Python client in [tools/pr_client.py](../tools/pr_client.py) and native C11 `tekken.json` tokenization in [src/tokenizer.c](../src/tokenizer.c).
- **Why**: Stateless OpenAI HTTP APIs force full-history re-tokenization, hide `.prstate`/`.prckpt` branching, require lossy Mistral v15 schema translation, and couple harness iteration to 95B model reloads. A persistent `AF_UNIX` daemon keeps the 95B trunk, Tier-2 expert cache, and live state warm across `<1 ms` harness/UI restarts, delivers native Tekken `think`/`content`/`tool` token classification + `prefill_progress` + live telemetry, supports `subscribe` fan-out for external CoT sidecar observers, and handles `cancel` cleanly via non-blocking `poll()` without signal hacks.

## 8. Speculative Decoding on a 512-Expert MoE: Micro-Batch FP32 Kernels + 4–5-Gram Drafting + Startup Mach VM Guard
- **Choice**: Pair prompt-lookup n-gram drafting (`--spec-draft 4`, requiring `4–5`-gram matches, growing `1 → 2 → 4` while all guesses are right) with exact-FP32 register-tiled micro-batch kernels (`bf16_microbatch`, `fp8_e4m3_microbatch`, `mxfp4_expert_w1/w2_microbatch` for `tok_count <= 8`), a fused single-CB small-batch MoE pass that admits misses into Tier 2 (`pr_cache_admit_and_load_batch`) while overlapping Shared Expert with NVMe I/O, independent per-ring-half `MTLSharedEvent`s (`prefill_io_event[2]`), per-step GDP/conv state capture for O(1) rollback, a 256-entry constant FP8 E4M3 LUT (`+3.6%`), and a startup Mach VM admission guard (`pr_vm_available_bytes()`).
- **Why**:
  - A naive dense-style port (`32`-row BF16 MPP tiles + 3-gram drafting) regressed on 95.2B MoE (`~370 ms` per `B=5` verify step, `0.83×` at `T=0.7`, greedy drift from BF16 activation truncation).
  - Switching `tok_count <= 8` experts to exact-FP32 register-tiled micro-batch kernels + single-CB overlap cut `B=5` verify **`2.2×`** (`~370 ms → ~171 ms`), restored **400/400 exact greedy token parity**, and delivered real 95.2B speedups across every workload: **`1.58×`** (`10.25 → 16.18 tok/s`, `86.9%` acceptance) on a 400-token Makefile edit, **`1.08×`** on novel prose, and **`1.09×`** at `T=0.7`.

## 9. Surgical FP4-F16 Trunk (`2.85 GiB`) & Parked Sub-4-Bit Experts
- **Choice**: Keep all 14,336 routed experts in **100% native MXFP4** (`44.625 GiB`), and surgically quantize only `ffn` (shared + dense MLPs) + `gdp` projections directly from BF16 to **4-bit E2M1 with FP16 block-32 scales** (`fp4_f16`, 4.50 bpw, exact IEEE ties-to-even rounding) plus `output.weight` (`lm_head`) to MXFP8, while keeping SparseMQA (`wq/wk/wv/wo`), DSA indexer, routers, `w_decay`/`w_beta`, and norms in BF16/MXFP8 (`make repack-fp4-trunk`).
- **Why**:
  - Cuts pinned trunk from `4.77 GiB → 2.85 GiB` (`-1.92 GiB`, funding both the `1.25 GiB` 128K FP16 KV cache and `+4` extra Tier-2 chunks at `48` chunks), boosting fresh decode to **`12.3–16.4 tok/s`** (`1.70×` vs BF16 `9.61 tok/s`) with **`7/7` short Top-1, `60/60 (100.0%)` long-context Top-1, `avg_KL = 0.0148`, `max_KL = 0.0918`, `dPPL = +2.26%`**, and passing JSON tool-call + compiled/executed C11 SPSC functional gates.
  - **FP16-scale vs UE8M0 tradeoff (controlled vs official BF16)**: `fp4_f16` (`2.85 GiB`) beat bounded-MSE UE8M0 (`2.77 GiB`, `de ∈ {-4..+2}`, since removed) on ranking fidelity (`avg_KL 0.0144 vs 0.0273`, `max_KL 0.0872 vs 0.2823`, `60/60 vs 58/60` Top-1) and fresh speed for `+80 MiB`; UE8M0 was slightly lower on dPPL (`+1.61% vs +2.08%`) and `-80 MiB`. Including SparseMQA jumped dPPL to `+5.17%` / `max_KL 0.252`, so SparseMQA stays protected.
  - **Why sub-4-bit routed experts were parked** (preserved on branch `exp/sub4bit-experts-pilot` at `a24226a`): A controlled 2×3 factorial on `{L0, L13}` proved `W2` dominates sensitivity (`Q3+Q3`: `0.0188 KL`, `Q2+Q3`: `0.0207`, `Q2+Q2`: `0.0498`, `Q2+MXFP4`: `+0.0086` incremental KL / `+1.20%` dPPL on just 2 layers). Keeping native MXFP4 experts protects quality without the cache-geometry complexity.

## 10. 128K Prefill & Decode Kernel Suite (Near-Lossless Within Tolerance)
- **Choice**: Five targeted Metal 4.0 kernels for large batches (`B >= 16`) and single-token decode (with dedicated small-batch `B < 16` kernels for speculative verification):
  1. `sparse_mqa_batch_shared_kv`: Exact FP32 Q × FP16 KV (`16.06 KiB` TG, `max_abs ≤ 4.58e-08`), cutting MQA attention at `24K–30K` **`4.57×`** (`6.03s → 1.32s`).
  2. `dsa_indexer_score_batch_mpp`: Native FP16 `half × half → float` MPP `64×64×32` (`21.00 KiB` TG, **`2048/2048` 100% Top-K overlap**), cutting indexer scoring **`10.8×`** (`4.10s → 0.38s`).
  3. `dsa_topk_select_batch_radix` + single-token `dsa_topk_select`: 4-pass 8-bit radix histogram + fixed-order compaction (a count pass gives every position its place, so prompts over 2,048 tokens repeat bit for bit) (`1.05 KiB` TG, exact `N ≤ 2048` identity early exit), speeding up batch Top-K **`6.1–6.5×`** and single-token 128K decode Top-K **`4.84×`** (`1.628 ms → 0.336 ms`, `-10.3 ms/tok` across 8 layers).
  4. Shared-expert NVMe overlap inside `Step D` (`pf->shared_out`), cutting NVMe `io_wait` by **85–94%**.
  5. Pure-FP32 chunkwise parallel WY-DeltaProduct GDP (`C=16, M=48`, log-decay cumsum, `12 KiB` scan TG), cutting GDP recurrence **`2.17×`** (`2.78s → 1.28s`, `st_diff ≤ 2.09e-07`).
- **Why**: Together they cut `32K` prefill **`1.62×`** (`143.16s → 88.35s`, `370.9 tok/s`), sustain **`344.7 tok/s`** across a full uninstrumented **`128K` (`127,953`-token)** prompt (`371.19 s`, `128K` needle retrieval PASS, `15.5–16.6 GiB` footprint, `OS pressure = 1`), and match pre-change outputs near-losslessly within tolerance (`60/60` Top-1, `dPPL = -0.01%`, `avg_KL = 0.000679`, `max_KL = 0.0106`).
- **Reproduction Fingerprints**:
  - Repack daily trunk: `make repack-fp4-trunk` (`weights/repacked-fp4-trunk/trunk.bin`, `2.85 GiB`, `trunk_sha16 = 303dc08b2ad971cf`).
  - Frozen eval doc hash (`long_prefix=2400, long_score=60`): `long_ids_sha16 = 4577cbf6d963e852`.

## 11. NoPE SparseMQA Eviction (`kv_evict`), and Why `.prkv` Was Removed
- **Choice**: Expose zero-shader-change NoPE SparseMQA KV compaction (`pr_model_kv_evict_range`) through [src/server.c](../src/server.c). The app uses it for old tool outputs, finished `[THINK]` traces and unloaded memories.
- **Why**: Direct controlled experiments on real 95.2B weights ([docs/LOG.md](LOG.md#m8--native-stateful-ndjson-daemon--nope-sparsemqa-working-memory-experiments-real-952b)):
  - **M8a (`kv_evict`)**: Physically deleting `2,900` middle KV slots (`61.4%` of a `4,722`-token context) takes **`0.168 ms`** with zero re-prefill, preserves `100%` recall of earlier and later facts (`'Summary:'` Top-1 logit `16.1816 → 16.2011`), and cleanly erases the evicted middle fact (`NOT_FOUND`).
  - **M8d (`[THINK]` budget+GC)**: Live `[THINK]` budgeting (`128t`) + `0.404 ms` post-turn `[THINK]` `kv_evict` GC cut C11 turn time **`1.47×`** (`47.7s → 32.5s`) while preserving zero-warning Turn-1 and Turn-2 follow-up edits.
  - **Changed later**: thinking before a tool call stays until the reply is done, and the effort level decides how long Nano thinks ([M19](LOG.md#m19--nano-keeps-its-thinking-while-a-task-runs-real-952b)). M8d only tested single replies without tools.
- **Removed: `.prkv` (`kv_save` / `kv_mount`) and pinned files.** A slice encoded once could be added to a context in milliseconds, but it reaches only the 8 lookup layers: the 32 recurrent layers never read it.
  - It worked for whole code files named in the prompt (`4/4` exact on M8c, up to `9,268t`). It mostly failed for short memories (`5/24`, against `12/12` as text, [M10](LOG.md#m10--memories-as-text-instead-of-prkv-real-952b)).
  - Memories now go in as text. Pinned files were the only other use: not worth a second way into the context, with its own saving, mounting and undo steps, when Nano can read the file.
  - To start chats on something large without reading it again, save the full state (`.prckpt`, all 40 layers) after reading it.

## 12. Native MTP Speculative Decoding: Hybrid `ngram-4 + MTP depth=1` Default
- **Choice**: Pack NemoChonk-Nano's official 1-layer MTP head into optional sidecars (`make repack-mtp` → `mtp_trunk.bin` `80 MiB` MXFP8 + `mtp_experts.bin` `1.6 GiB` native MXFP4) backed by a dedicated 2-chunk (`510 MiB` = `160/512` hot experts) pressure-aware `PrExpertCache`, and default to **hybrid `ngram-4 + MTP depth=1`** (`--spec-draft 4 --mtp-depth 1`): try zero-cost 4–5-gram prompt-lookup drafting first, and fall back to 1-step MTP drafting (`[RMSNorm(e), RMSNorm(h_post_norm)] → mtp_linear → mtp_layers.0 → lm_head`) on every non-matching token.
- **Why**:
  - **Why `depth=1` beats `depth=2` and `depth=3` on a 512-expert MoE**: On dense models, verifying `B=4` costs nearly the same as `B=2`. On a 512-expert top-10 MoE streaming from SSD, each extra draft token fans out linearly across unique routed experts (~17 at `B=2`, ~25 at `B=3`, ~33 at `B=4`) and adds `~11 ms` of MTP draft compute. On `T=0.7` prose, `depth=3` regressed to `0.85×` (`11.77 tok/s`), whereas `depth=1` accelerated to `1.18–1.21×` (`16.38–16.46 tok/s`).
  - **Why hybrid `ng4+mtp1` beats both alone**: Across all 4 real 95.2B workloads ([docs/LOG.md](LOG.md#m9--native-1-layer-mtp-speculative-decoding-mtp_trunkbin--mtp_expertsbin-real-952b)), `hybrid ng4+mtp1` won 4/4 with zero regressions and `380/380` exact greedy parity: **`20.30 tok/s` (`1.49×`)** on fresh C11 code, **`19.61 tok/s` (`1.44×`)** on Makefile editing, **`16.49 tok/s` (`1.22×`)** on `T=0.7` prose, and **`17.48 tok/s` (`1.26×`)** on `T=1.0` chat. Free n-gram drafts handle repetitive stretches at zero draft cost while MTP depth=1 accelerates novel tokens (`53–78%` acceptance).

## 13. Native On-Demand Pixtral Vision (`src/vision.m`, `shaders/vision_kernels.metal`)
- **Choice**: Repack NemoChonk-Nano's Pixtral vision tower into an optional `vision.bin` (`make repack-vision`), run the 24-layer ViT + patch merger + projector natively in Metal (`append_image` NDJSON op), and load/unload weights strictly on demand (`0 MiB` resident when idle).
- **Why**: Keeping a ~400 MiB+ vision tower pinned permanently steals Tier-2 expert cache chunks on a 32 GiB Mac during text-only work. On-demand loading matches the Python reference to `max_abs_err = 1.47e-07` (`cos_sim = 1.00000000`) while keeping text decode budget untouched.

## 14. Native Metal RAD-Style Workbench & Agent Harness Laws (`app/`)
- **Choice**: Build a zero-dependency C11 + ARC Objective-C + Metal + CoreText desktop workbench (`build/poisson_rouge_app`) centered on an offline-first Markdown Vault & Editor with on-demand **Wake / Sleep Nano** (`0 MiB` AI footprint when writing offline), decoupled from `poisson_rouge --serve-sock`.
- **Why** (proven empirically on real 95.2B sessions and inspired by `raddbg` + `antirez/ds4`):
  - **Low RAM preserves decode speed**: An Electron UI eats `1–1.5 GiB` (4–6 Tier-2 expert chunks); native Metal + CoreText uses ~40–60 MiB and gives instant startup, dockable X-ray panels (`Trace`, `Telemetry`, `KV & Context`), and deterministic headless Retina UI testing (`tools/inspect_ui.c`).
  - **Pure vaults on disk**: Vaults stay plain files (`.md`, PDFs, images, code); app metadata (vault registry, session JSONs, `.prckpt` snapshots) lives in `~/Library/Application Support/poisson-rouge/`.
  - **Composable, model-friendly tools (zero engine jargon)**: Never expose `"cartridge"` / `"KV memory"` jargon to the model. Give a small composable core (`list_dir`, universal `file_map`, smart POSIX regex `grep` with Match Density Map, `read_file` up to one full result + byte-offset mid-line `more()`, `[upto]` `edit_file` with concurrent-edit `mtime` guard + post-edit context, macOS Seatbelt-sandboxed `run_python`, `view_image`, and `read_tool_output(id)` spill artifacts).
  - **Hybrid 32-GDP + 8-SparseMQA persistence & safe compaction**: Cache `[SYSTEM_PROMPT + TOOLS]` as full-state `.prckpt` snapshots (restores both GDP and SparseMQA in ~20–45 ms). Auto-compact (`80%` / `84%` / overflow) with `.prckpt` rollback safety, `[TOOL_CALLS]` stop guard, verbatim recent tail, preserved visible chat history, and a pre-compaction transcript spill retrievable via `read_tool_output(id)`.
