# Native Harness, Observability & Layered Working Memory — Ideas & Options

Working notes on simplifying Poisson Rouge's interface (moving away from OpenAI `/v1/chat/completions`), improving inference speed and observability, and exploring NemoChonk-Nano-specific working-memory hacks.

---

## 1. Motivation: Why Skip OpenAI `/v1/chat/completions`

OpenAI's Chat Completions API was designed as a stateless text-chat boundary for remote cloud models. Using it as Poisson Rouge's primary interface creates friction against every goal we actually care about:

- **Faster product iteration:** No schema translation, no `mistral-common` workarounds (`developer` role mapping, 9-char `tool_call_id` hashing, brittle string parsing of `[THINK]`/`[TOOL_CALLS]` across SSE chunks), and no maintenance burden for external clients we don't prioritize.
- **Faster inference:** Stateless APIs resend and re-tokenize full histories every turn, hide `.prstate` checkpointing/branching, and block native decode-loop features (delta-only appends, token-level steering, custom/MTP speculative drafting).
- **Deep agent observability:** We want to understand what the agent is doing in real time—e.g., tapping the raw `[THINK]` stream and offloading it to a tiny local sidecar model for a live high-level overview, alongside engine telemetry (`tok/s`, cache hits, memory pressure, optional token entropy).
- **Flexible multimodal harness:** We want a harness that can run varied workflows and render rich outputs (images, diffs, tool artifacts, branch timelines, live CoT summaries) instead of being boxed into plain text chat bubbles.

*(Reference point: `antirez/ds4` / DwarfStar splits `ds4-cli` + `ds4-agent` directly on top of the C engine—bypassing HTTP completely—while keeping `ds4_server.c` strictly as an optional external-client adapter.)*

---

## 2. What Exists Today in Poisson Rouge

- **C11 + Metal 4 engine** ([include/model.h](../include/model.h), [src/model.c](../src/model.c)):
  - Stateful live GDP (`30.2 MiB` FP32) + SparseMQA FP16 KV (`10 KiB/tok`)
  - `.prstate` v3 content-addressed prefix snapshots (`~208 ms` restore at 128K; `~30 ms` at 16K)
  - Speculative verify + exact O(1) rollback (`pr_model_verify_batch`, `pr_model_rollback_verify`)
  - Native C11 Tekken tokenizer ([src/tokenizer.c](../src/tokenizer.c))
  - Basic line-oriented `--serve-stdio` (`GEN`, `TOP`, `SCORE`, `STATUS`, `RESET`, `QUIT`) and one-shot CLI ([src/main.c](../src/main.c))
- **OpenAI shim** ([tools/vibe_bridge.py](../tools/vibe_bridge.py)):
  - ~750-line Python HTTP/SSE wrapper over `--serve-stdio` using `mistral-common`, plus `SIGUSR1` cancel. Completely outside the C engine, so removing or replacing it does not touch core inference code.
- **Model architecture leverage** ([SPEC.md](../SPEC.md), [shaders/nemochonk_kernels.metal](../shaders/nemochonk_kernels.metal)):
  - **32 × Gated DeltaProduct (`M`):** fixed `30.2 MiB` decaying recurrent state (handles sequential order & local working memory).
  - **8 × SparseMQA (`*`):** **100% NoPE (no positional encoding)** + 4-head DSA Lightning Indexer selecting `top_k = 2048` slots purely by dot-product content match (`dsa_indexer_score` + `sparse_mqa_decode`).
  - **Stripped upstream components (future levers):** `1.749 GiB` MTP head (faster speculative drafting) and `3.110 GiB` vision tower (native image inputs).

---

## 3. Target Architecture: Lean Native Daemon + Event-Driven Harness

### Layer 1 — Native Engine Protocol (NDJSON over stdio or Unix domain socket)
Replace `--serve-stdio` + `vibe_bridge.py` with a small stateful JSONL protocol directly in `poisson_rouge`:

- **Commands in:**
  - `append` — append only delta tokens/text onto live state (zero full-history re-tokenization)
  - `generate` — stream tokens with native stop token IDs, sampling controls, and optional per-token stats (e.g., entropy / top-k)
  - `checkpoint` / `restore` — explicit named `.prstate` handles for instant branching and rollback
  - `cancel` — clean request-ID abort (replaces `SIGUSR1`)
  - `status` / `reset`
- **Events out:**
  - `prefill_progress` (chunk progress during long prefills)
  - `delta` tagged directly by **native Tekken special token IDs** (`think`, `content`, `tool_call`)
  - `telemetry` (`tok/s`, `spec_accept`, Tier-2 `cache_hit`, `phys_footprint`, `os_pressure`)

### Layer 2 — Flexible Harness + Local Web UI + Sidecar Observer
- **Local browser UI** (Python or TypeScript harness over WebSocket/SSE): fast iteration for inline images, diffs, tool outputs, collapsible raw CoT, and a visual checkpoint/branch tree.
- **Async CoT sidecar observer:** subscribes to `think` + `tool_call` events and runs a tiny local model (0.5B–3B, ~1–2 GiB RAM) to produce a live high-level status/overview without blocking the 95B decode loop.
  - On 32 GiB M5, Poisson Rouge at `chunks=48` uses `15.5–16.6 GiB` (leaving ~8–9 GiB headroom below the `24.96 GiB` working-set recommendation), so a small sidecar fits comfortably—especially if run in short bursts or on CPU/ANE so it doesn't compete for GPU memory bandwidth.

---

## 4. Context Window Sizing (`--max-seq` vs. Active Window)

Because 32/40 mixers are O(1) GDP and SparseMQA attends to at most `top_k = 2048` tokens, **raw `tok/s` barely changes with window size** (`128K → 16K` only saves ~3–5 ms/tok, ~5–7%). The real gains from a shorter window are **RAM headroom, checkpoint speed, and harness flexibility**:

| `--max-seq` | KV (`10 KiB/tok`) + DSA Scratch (`1 KiB/tok`) | Saved vs. 128K | `.prstate` Size (full) |
| --- | --- | --- | --- |
| `128K` | `1.38 GiB` | — | `~1.28 GiB` (~208 ms restore) |
| **`32K` (sweet spot)** | **`352 MiB`** | **`~1.03 GiB` (+4 chunks or sidecar)** | **`~350 MiB`** |
| `16K` | `176 MiB` | `~1.20 GiB` | `~190 MiB` (~30 ms restore) |
| `8K` | `88 MiB` | `~1.29 GiB` (only `264 MiB` below 32K) | `~110 MiB` |

**Takeaway:** Default to `--max-seq 32768` (or `16384`) for daily agent work, and keep *active* working context short (`8K–24K`) via checkpoints and summaries—while keeping `128K` available on demand.

---

## 5. Semi-Dynamic / Layered Working Memory Ideas (Engine Hacks)

Ranked from **100% mathematically exact** to **experimental**:

### Idea 1 — Layered `.prstate` Tree: Base / Working / Scratch *(100% exact)*
- **L0 (Pinned Base, ~60 MiB):** system prompt + tool schema + repo map.
- **L1 (Working Memory, ~150–300 MiB):** distilled task plan & confirmed facts (forked from L0).
- **L2 (Ephemeral Scratch):** messy tool logs, verbose `[THINK]`, trial-and-error exploration.
- When a subtask finishes, **discard L2**, restore L1 in ~20–30 ms, and append only the clean summary + artifact pointers. Neither GDP nor KV carries dead weight.

### Idea 2 — Zero-Prefill SparseMQA Slot Compaction / GC *(VERIFIED on real 95.2B — M8a PASS!)*
Because `dsa_indexer_score` and `sparse_mqa_decode` have **no RoPE / positional index**, KV slots are permutation-invariant:
- Implemented as `pr_model_kv_evict_range` / `{"op":"kv_evict","start":S,"end":E}` (zero shader changes!).
- **Measured on real 95.2B weights (`4,722t` context):** evicting `2,900` middle slots (`61.4%` of KV) took **`0.168 ms`** with zero re-prefill, kept 100% exact recall of earlier and later facts (`'Summary:'` Top-1 logit `16.18 → 16.20`), and cleanly erased the evicted middle fact (`NOT_FOUND`).
- Optional next step: add `slot_bias[max_seq]` in `dsa_indexer_score` for non-destructive pinning/dimming past `2,048` tokens.

### Idea 3 — Live Decode-Loop Steering *(100% exact)*
- Enforce `[THINK]` budgets (inject `[/THINK]` when thinking exceeds a step budget—validated live during our C11 code-gen test where the model spent ~550–720 tokens inside `[THINK]` even when told to keep thinking brief).
- Pause mid-generation to run a quick lookup/tool, append the result, and continue seamlessly.

### Idea 4 — Mountable Pre-Encoded NoPE KV "Cartridges" *(VERIFIED on real 95.2B — M8b PASS!)*
- Implemented as `pr_model_kv_save_slice` / `pr_model_kv_mount_slice` (`kv_save` / `kv_mount`, `.prkv` = `10 KiB/tok`).
- **Measured on real 95.2B weights:**
  - Single file (`1,550t`, `15.1 MiB`): mounted in **`8.19 ms`** vs `5,337 ms` prefill (**`652×` faster**), 100% exact needle recall AND exact real C code comprehension (`vm_allocate`, `MADV_FREE_REUSABLE`, `F_NOCACHE` + exact function names from `src/vm_slab.c`!).
  - Mid-conversation mount after Turn 1 GDP drift: **still 100% exact** (`10.54 ms`)!
  - Hot-swap (evict File A + mount File B): **`5.65 ms`**, exact on B, cleanly forgot A.
  - Dual mount past `2,048` tokens (`3,284t`, `16.76 ms` = **`670×` faster**): **4/4 exact** on direct answer; **subtlety caught:** with `[THINK]` enabled past `2,048` tokens, generic `[THINK]` assumed `alpha_spec.c` wasn't provided because GDP never saw a mounted-file manifest. **Fix for harness:** append a tiny 1-line manifest (e.g. `"Mounted files: alpha_spec.c, beta_spec.c"`) whenever mounting cartridges.

---

## 6. Sequencing Options: Cleanup First vs. Experiment First

### Option A — Simplify & Clean Up the Interface First *(recommended if you want a usable daily driver quickly)*
1. Drop `tools/vibe_bridge.py` (or archive it) and remove OpenAI assumptions from docs/defaults.
2. Check/extend [src/tokenizer.c](../src/tokenizer.c) so Mistral v15 special tokens (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]`, `[AVAILABLE_TOOLS]`) work cleanly without `mistral-common`.
3. Replace `--serve-stdio` in [src/main.c](../src/main.c) with the minimal stateful NDJSON protocol (`append`, `generate`, `checkpoint`, `restore`, `cancel`, `prefill_progress`, `telemetry`) and default `--max-seq 32768`.
4. Build a minimal local web harness + async tiny CoT sidecar using **Idea 1 (Layered `.prstate` tree)**.
5. Layer in **Idea 2** and test **Idea 4** once the clean harness is running.

### Option B — Run the Memory-Hack Experiments First *(recommended if you want to know whether to bake `block_id` / KV mounting into the protocol v1)*
1. Keep the current codebase untouched for 1–2 small experiments on real weights:
   - **Exp M8a:** Implement `slot_bias` masking/compaction in `dsa_indexer_score` (Idea 2) and measure quality/recall after muting old `[THINK]`/noise blocks vs. baseline.
   - **Exp M8b:** Test mounting a pre-encoded NoPE KV file slice (Idea 4) on a needle-in-a-haystack prompt to see if SparseMQA retrieves accurately without GDP traversal.
2. Record results in [docs/LOG.md](LOG.md) and [docs/DECISIONS.md](DECISIONS.md).
3. Then do the interface cleanup (Option A) with exact knowledge of which memory primitives belong in the native NDJSON protocol.

---

## 7. Open Decisions to Revisit

- [ ] **Order of work:** Option A (clean interface + harness first) vs. Option B (test Idea 2 / Idea 4 first)?
- [ ] **Drop `mistral-common` completely?** Extend [src/tokenizer.c](../src/tokenizer.c) to handle full Mistral v15 tool/system framing in C so there is zero Python dependency in the inference path.
- [ ] **Harness stack:** Python (FastAPI/stdlib + thin HTML/JS) vs. TypeScript/Bun/Node for the local web UI & event bus?
- [ ] **CoT sidecar runtime:** Small local model via MLX / llama.cpp / CoreML, and which size (`0.5B–3B`) fits best without perturbing M5 decode latency?
- [x] **MTP head (`1.749 GiB`, faster speculative decode):** Done in M9 + M9.1 (`make repack-mtp`, hybrid `ngram-4 + MTP depth=1`, `16–21 tok/s`).
- [ ] **Vision tower (`3.110 GiB` BF16 / `~1.6 GiB` MXFP8, native image input):** Load on demand, encode image, unmap immediately (`0 GiB` steady-state RAM); encoded images can also be saved as `.prkv` cartridges.

---

## 8. Knowledge Map + Invisible `.prkv` Cartridges (Working-Memory Architecture)

A clean harness pattern that avoids fighting the model's training while keeping the `1,000×` `.prkv` speed advantage:

1. **Keep cartridges invisible to the model (no custom KV tools)**:
   - NemoChonk-Nano was never trained to call `kv_mount` or `kv_evict` (asking it to manage or introspect its own hidden state/KV triggers RLHF quirks).
   - Instead, expose only normal, familiar tools (`read_file`, `open_doc`, `grep`, `edit_file`) — and serve `read_file` / `open_doc` underneath via `kv_mount(<cached>.prkv)` in **`~5–15 ms`** (encoding and caching lazily on first read or mtime change).
2. **Pinned "Knowledge Map" (~200–600 tokens)**:
   - Give the session a compact table of contents of accessible files, docs, and large-file sections (e.g. `src/model.c [p1: load/structs | p2: decode | p3: prefill/verify | p4: MTP]`).
   - The 95B model navigates the map deliberately and pulls exact coherent sections on demand—avoiding both 100K-token prefill/attention dilution and blind 500-token embedding RAG chunks.
3. **Chunked large-file cartridges (`10 KiB/tok`, arbitrary `[start..end)` slices)**:
   - Prefill a large file **once** from bare `<s>` (`[1]`), then `kv_save` logical chunks/sections. Later chunks retain KV context from top-of-file types/structs while remaining independently mountable in milliseconds.
4. **Virtual-memory LRU paging on the active working window**:
   - Maintain a target working set of **`~2K–15K` mounted tokens** (optimal sharpness for DSA `top_k = 2048`), alongside a 1-line `Currently loaded: ...` manifest and automatic `gc_think` (`kv_evict` on `[THINK]` spans, which we also verified NemoChonk-Nano ignores across turns anyway).
   - When the working window fills up, silently `kv_evict` the least-recently-used cartridge in `< 0.5 ms`; its `.prkv` stays on SSD for `~5 ms` re-mount if needed again later.
5. **Open verification before wiring a tool loop**:
   - Verify mid-tool-loop `kv_mount` paired with a short `[TOOL_RESULTS]Loaded <file> into context.[/TOOL_RESULTS]` manifest on real 95.2B weights (extending M8c/M8e's turn-start cartridge proof).

---

## 9. Deterministic-First "Librarian" Loop & Concrete App Flows

### 4-Beat Loop (Zero Contention with the 95B Model)
1. **Pre-flight (`< 5 ms` deterministic, 95B idle)**: Match explicit filenames + `rg`/BM25 over the Knowledge Map + `git status`/LRU → pre-mount 1–4 `.prkv` cartridges (`~15 ms`), evict stale slices (`< 1 ms`), pick `think_budget`. If pre-mount misses a file, the 95B model simply calls `read_file()` (`~5 ms` mount).
2. **Main Turn (`18–21 tok/s`, 95B on GPU)**: Runs on clean, normal context (manifest + mounted cartridges + recent turns + standard tools); `gc_think` evicts `[THINK]` in `< 0.5 ms`.
3. **Tool Gap (while shell/compiler/tests run, 95B idle)**: Deterministic log filter keeps `error:`/`FAIL`/tracebacks + head/tail verbatim (never let a small model lossily summarize compiler errors and drop line numbers!).
4. **Idle Between Turns (while user reads/types, 95B idle)**: Update Knowledge Map entries for changed files (deterministic symbol/header extraction for code; optional tiny ANE/CoreML model later *only* for unstructured prose summaries / semantic note routing).

### Trust Boundary for an Optional Tiny ANE (`0.5B–1.5B`) Sidecar
- **Golden rule**: Never let a tiny model hide or mutate ground truth; run it *only* during natural 95B-idle windows (pre-flight, tool wait, between turns) so it never competes for M5's `153.6 GB/s` unified memory bus.
- **Safe jobs**: 1-line prose summaries, `think_budget` hints, semantic candidate ranking (constrained to valid map IDs, with 95B fallback).
- **Keep deterministic**: exact code search, exact compiler/test error filtering, file/cartridge cache validity (`mtime`/`sha256`).

### 3 App Flows Sharing the Exact Same Skeleton
- **Flow A — Local Repo Companion (Coding & Debugging)**: Needs **zero ANE sidecar** — deterministic Python Librarian + lazy per-file/chunked `.prkv` cache + standard tools (`read_file`, `grep`, `edit_file`, `run_cmd`).
- **Flow B — Private Notes / Research Workbench (Markdown, Specs, PDFs)**: Starts with BM25 over headings + `.prkv` cartridges; optional ANE sidecar adds value later for semantic routing and 1-line summaries of unstructured prose.
- **Flow C — On-Demand Screen / Browser Companion**: Pairs the same loop with the on-demand Vision tower (`~1.6 GiB` MXFP8, unmapped right after encoding → `0 GiB` steady-state RAM).
