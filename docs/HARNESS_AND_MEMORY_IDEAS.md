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

### Idea 2 — Zero-Prefill SparseMQA Slot Masking, Pinning & Compaction *(near-lossless, tiny Metal change)*
Because `dsa_indexer_score` and `sparse_mqa_decode` have **no RoPE / positional index**, KV slots are permutation-invariant:
- Tag appended spans with a `block_id` (`system`, `think`, `tool`, `file:...`) and pass a small `slot_bias[max_seq]` buffer into `dsa_indexer_score`.
- **Mute / GC dead blocks** (finished `[THINK]`, stale tool outputs): mask (`score = -inf`) or physically compact/overwrite slots with zero re-prefill so a 32K KV pool can run much longer sessions.
- **Pin critical blocks** (goal, active diff) so they are guaranteed in top-2048.
- **Focus / dim layers dynamically** in 0 ms as the agent switches subtasks.
- *Caveat:* the 32 GDP layers cannot surgically "un-read" a muted span already folded into their recurrent matrices, though GDP's learned decay naturally fades older tokens while SparseMQA handles exact recall.

### Idea 3 — Live Decode-Loop Steering *(100% exact)*
- Enforce `[THINK]` budgets or let the CoT sidecar inject `[/THINK]` / a steering hint if the 95B model starts looping.
- Pause mid-generation to run a quick lookup/tool, append the result, and continue seamlessly.

### Idea 4 — Mountable Pre-Encoded NoPE KV "Cartridges" *(experimental)*
- Pre-encode individual repo files/docs starting from L0 Base `.prstate`, saving *only* their SparseMQA KV slices (`10 KiB/tok` → 4K-token file = `40 MiB` on disk).
- Dynamically mount/unmount file KV slices directly into SparseMQA's lookup pool (`~5 ms` SSD read instead of `~10 s` 95B prefill).
- *Caveat / test needed:* the 32 GDP layers never walked through the mounted file, and the mounted KV keys came from an L0 GDP trajectory rather than the live turn's GDP state. Needs a direct needle-in-a-haystack + NLL retrieval benchmark on real weights before relying on it.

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
- [ ] **Future model features to keep room for:** MTP head (`1.749 GiB`, faster speculative decode) and vision tower (`3.110 GiB`, native image input).
