# Poisson Rouge — Architecture Specification

Current-state architecture for the **C11 + ARC Objective-C + Metal 4.0** 95.2B inference engine and native macOS **RAD-style Markdown Vault & Research Workbench**, built specifically for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** on a **32 GiB Apple M5 Mac**.

- Design rationales, empirical harness laws & reproduction fingerprints: [docs/DECISIONS.md](docs/DECISIONS.md)
- Experiments & benchmark journal: [docs/LOG.md](docs/LOG.md)

---

## 1. Hardware & SDK Baseline

Target machine: **Apple M5, 32.00 GiB Unified Memory (`153.6 GB/s`), macOS 26.2, Xcode SDK 26.2**.

| Property | Measured Value | Architectural Consequence |
| --- | --- | --- |
| **`recommendedMaxWorkingSetSize`** | `24.96 GiB` | Daily budget targets `15.5–16.6 GiB` (`OS pressure = 1`) |
| **`maxBufferLength` (regular)** | `18.72 GiB` | Tier 2 uses independent `255 MiB` chunks (never one giant buffer) |
| **VM & Sparse Page Size** | `16 KiB` | Matches exact single-expert size (`3,342,336 B = 204 × 16 KiB`, zero padding) |
| **Metal 4.0 Features Used** | `mpp::tensor_ops::matmul2d`, `MTLIOCommandQueue`, `MTLSharedEvent` | M5 Neural Accelerators for prefill GEMMs/indexer; zero-scratch `MTLIO` (`7.54 GB/s`) |
| **Toolchain** | `xcrun clang` (`-std=c11` / `-fobjc-arc`) + `xcrun --toolchain Metal metal -std=metal4.0` | Offline `.metallib`, zero third-party C/C++ dependencies |

---

## 2. Target Model Geometry (`NemoChonk-Nano-95B-A7B-Preview`)

Verified from upstream [docs/params.json](docs/params.json) (`60,861` tensors; optional `1.749 GiB` 1-layer MTP head via `make repack-mtp`; optional Pixtral vision encoder repacked via `make repack-vision` and loaded strictly on-demand, `0 MiB` when idle):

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
| **Tier 1: Pinned Trunk** | `trunk.bin` (surgical FP4-F16 `ffn,gdp` + MXFP8 `lm_head` + BF16/MXFP8 SparseMQA/indexer/routers/norms) | **`2.85 GiB`** (`7.85 GiB` as published) | Single Mach VM zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy`), never evicted |
| **Tier 2: Dynamic Expert Cache** | Hot subset of `14,336` native MXFP4 experts (`44.625 GiB` on SSD) | **`11.95 GiB`** (`48` × `255 MiB` = `3,840` slots, elastic up to `56`) | Path A (`vm_allocate` + `MTLIOCommandQueue` + fewest recent uses evicted first, uses halve every `96` writing steps and are remembered after eviction + `57 KiB` `gpuAddress` table); shrinks in `5 ms` on `MEMORYPRESSURE` |
| **Tier 3: Scratch & Prefill Ring** | Ephemeral activations + `2×48`-slot double-buffered prefill ring (`306 MiB`) + `28.1 MiB` WY-GDP scratch | **`~0.45 GiB`** | Isolates large prompt scans from Tier 2 (`0` decode evictions); independent `MTLSharedEvent` per ring half |
| **Tier 4: Recurrent & KV State** | 32 GDP FP32 states (`30.2 MiB`) + 8 SparseMQA FP16 KV caches (`10 KiB/tok`) | **`1.28 GiB`** at `128K` | Persisted on demand to content-addressed `.prstate` v3 files (`trunk_fingerprint`-validated) |

### On-Disk Binary Formats (`include/model_format.h`)
1. **`trunk.bin`**: `PrTrunkHeader` (`152 B`) + sorted `PrTensorEntry[n_tensors]` (`120 B` each) + 64B-aligned payloads (`BF16`, `FP8_E4M3` + `UE8M0`, or `FP4_E2M1_F16` + `FP16`; `req_mat` refuses anything else). Two versions: compressed (`make repack-fp4-trunk`, the daily one) and as published (`make repack-native`).
2. **`tok_embeddings.bin`**: `PrEmbedHeader` (padded to `16 KiB`) + `BF16 [262144, 3072]` (`1.500 GiB`). Stays on SSD; decode reads `6 KiB` via `pread`.
3. **`experts.bin`**: Raw flat contiguous file (`44.625 GiB`, zero header/padding). Offset = `(moe_layer * 512 + expert_id) * 3,342,336`.
4. **`cache_profile.bin` (`PPRF` v1)**: Persists `lifetime_hits[14336]` to preload hottest experts on startup.
5. **`.prstate` v3 (`--prefix-cache-dir`)**: Content-addressed prefix snapshot (token hashes + `trunk_fingerprint` + GDP/conv states + FP16 KV); stale files auto-pruned on startup.

---

## 4. Execution Pipeline (`src/model.c`, `shaders/nemochonk_kernels.metal`)

### Single-Token Decode (`B = 1`)
- **Jobs Side by Side**: GPU jobs in a batch run concurrently (`new_encoder` in `src/metal_kernels.m`). A job that needs an earlier result must come after `pr_batch_barrier`.
- **29-CB Fused Pipeline**: Keeps one `MTLCommandBuffer` open across `CB2(L) + standalone blocks + CB1(L+1)`. Each paired MoE block runs pre-mixer router + latent down-proj → CPU reads top-10 IDs & launches async `MTLIO` misses → GPU runs GDP/SparseMQA mixer + shared expert concurrently → `MTLSharedEvent` wait only on misses → native MXFP4 `w1`/`w2` → `up_proj` + WideResidual write.
- **128K Decode Top-K**: Single-token 4-pass 8-bit radix histogram (`dsa_topk_select`, `1.05 KiB` TG RAM, `N ≤ 2048` identity early exit) runs in `~0.35 ms` at `128K` and writes positions in a fixed order, so long prompts repeat bit for bit.

### Hybrid Speculative Decoding (`--spec-draft 4 --mtp-depth 1`, `B <= 5`)
- Tries free `4–5`-gram prompt-lookup drafting first (`1`, then `2`, then `4` tokens as long as all were right), and falls back to NemoChonk-Nano's native 1-layer MTP drafter (`mtp_trunk.bin` `80 MiB` MXFP8 + `mtp_experts.bin` `1.6 GiB` native MXFP4 with a 2-chunk `510 MiB` pressure-aware `PrExpertCache`, default `--mtp-depth 1` to minimize 512-expert verify fan-out) on novel tokens. Verifies all `B` tokens in a fused single-CB pass using exact-FP32 register-tiled micro-batch kernels (`bf16_microbatch`, `fp8_e4m3_microbatch`, `fp4_e2m1_microbatch`, `mxfp4_expert_w1/w2_microbatch`), small-batch `B < 16` indexer/SparseMQA/GDP kernels, direct Tier-2 miss admission (`pr_cache_admit_and_load_batch`), and O(1) GDP/conv rollback (`pr_model_rollback_verify`).

### Batched 128K Prefill (`B_outer <= 6144`, `S_sub <= 256`)
- **Trunk & Grouped MoE GEMMs**: Metal 4 `mpp::tensor_ops::matmul2d` (`64×64×32` BF16/FP8/FP4 trunk, `32×64×32` grouped MXFP4 experts) with packed `W2` waves, one output slot per token and expert, added up in the router's order (`moe_sum_experts`) so results don't depend on which experts are in RAM, and `2×48`-slot double-buffered prefill ring.
- **Shared-Expert NVMe Overlap**: Interleaves `shared_w1/w2` sub-chunks inside `Step D` before waiting on refilled ring halves (`-85–94%` NVMe `io_wait`).
- **Chunkwise Parallel WY-DeltaProduct GDP**: 3-stage pure-FP32 `C=16, M=48` WY scan with log-decay cumsum (`12 KiB` scan TG RAM, `st_diff ≤ 2.09e-07`).
- **Long-Context SparseMQA**: `dsa_indexer_score_batch_mpp` (FP16 `half×half→float` MPP `64×64×32`), `dsa_topk_select_batch_radix` (4-pass 8-bit radix), and `sparse_mqa_batch_shared_kv` (shared FP16 KV tile across all 16 Q heads, `16.06 KiB` TG RAM).

### Native On-Demand Pixtral Vision (`src/vision.m`, `shaders/vision_kernels.metal`)
- Optional `vision.bin` (`make repack-vision`) encodes PNG/JPEG/PDF pages via Metal 4 Pixtral ViT (24-layer + patch merger + multimodal projector, numerical parity `max_abs_err = 1.47e-07`, `cos_sim = 1.00000000` vs Python reference) and feeds embeddings directly into `append_image`. Loaded on demand and released when idle (`0 MiB` resident cost during text-only work).

### Memory Politeness & Native NDJSON Engine Server
- **Startup Mach VM Admission Guard** (`pr_vm_available_bytes`) clamps initial `--chunks` to preserve `>= 3 GiB` OS headroom; **elastic growth** expands `+1` chunk when `OS pressure == 1`; `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` hard-releases coldest chunks in `5 ms` on `WARN`/`CRITICAL`.
- **[src/server.c](src/server.c) & [tools/pr_client.py](tools/pr_client.py)**: Native stateful NDJSON protocol over `--serve-sock <path>` (`AF_UNIX` daemon, default `--max-seq 32768`) and `--serve-stdio`: delta-only `append`, `tokenize`, `append_image`, native Tekken `think`/`content`/`tool` token classification with split-UTF-8 buffering, native `think_budget`, an end to thinking that repeats the same passage three times (`pr_tok_repeat_period`), automatic `gc_think` KV eviction when a reply ends (thinking before a tool call stays; the app removes it together with the tool results), explicit `.prckpt` `checkpoint`/`restore`, `kv_evict`, `subscribe` event fan-out, and non-blocking `poll()` `cancel`.

---

## 5. Native macOS RAD-Style Workbench (`app/`)

Zero-dependency **C11 + ARC Objective-C + Metal + CoreText** desktop application (`build/poisson_rouge_app`, ~40–60 MiB RAM while Nano is asleep):

- **RAD-Style Immediate-Mode UI (`pr_ui.c`, `pr_platform_mac.m`, `shaders/ui_rect.metal`)**: Oceanic Midnight Blue + Poisson Rouge coral-red theme (`#EB5E43`), RAD-style `frames_requested` settle redraws (instant UI response at 0% idle CPU), dockable/splittable/collapsible panel tree with drag-and-drop tab docking, universal text selection + `Cmd+C`, macOS Option/Cmd cursor navigation, auto-growing scrollable composer, hover **Quick-Peek** preview overlays, unified drag-and-drop (including macOS Finder drops), and a shared fuzzy picker unifying `Cmd+K` Command Palette, `Cmd+P` Quick Open, and **Move to...** folder autocomplete.
- **Shortcuts**: `Cmd+N` new note, `Cmd+O` open folder, `Cmd+P` quick open, `Cmd+E` edit/split/preview, `Cmd+Z` / `Cmd+Shift+Z` undo and redo in the open note (also Nano's edits to it), `Cmd+F` find in file, `Cmd+Shift+F` search the vault, `Cmd+K` command palette, `Cmd+L` chat box, `Cmd+B` / `Cmd+I` left/right sidebar, `Cmd+1..5` file, chat, files, sessions and trace tabs, `Cmd+Option+Left` / `Cmd+Option+Right` back and forward between opened files, `Cmd+Shift+Enter` one panel fills the window, `Esc` cancel or close. All except `Cmd+Z` and `Esc` are in one table (`COMMANDS` in `pr_app.c`), which also fills the `Cmd+K` menu.
- **Kept between starts**: macOS keeps the window's size and position. `config.json` keeps the panels (`layout`) and the open file of each vault (`open_file`); a damaged layout gives the default one.
- **Offline-First Markdown Vault & Editor (`pr_vault.c`, `pr_editor.c`, `pr_app.c`)**:
  - Multi-vault registry, notes, and `.prckpt` caches stored in `~/Library/Application Support/poisson-rouge/` (`$PR_APP_DATA_DIR` for tests); vaults stay 100% pure plain files on disk.
  - Collapsible vault file tree with `+` menu, right-click / two-finger context menu (Rename, Move to, Reveal in Finder, safe macOS Trash), drag-to-move onto folders, and automatic live refresh on Nano tool mutations + macOS `FSEventStream` / window-focus events.
  - Native Edit / Split / Preview Markdown editor (`Cmd+E`) with clickable checkboxes, clean inline `[[Wiki Links]]` + `#L42-L60` line-range highlight/jump, clickable HTTP/local Markdown links (browser open + hover URL preview / right-click copy), auto-save + immediate flush before sending a prompt, and `mtime` live reload when Nano edits a file.
  - The top bar says what Nano is doing, worked out from the state on every frame (`pr_ipc_activity_locked`). Errors and warnings never go there: they get their own card for 8 seconds (`pr_ipc_notice`).
  - Extensible RAD-style `PrViewRule` table (`Source`, `Image`/PDF with zoom + page nav + "Attach to Chat", `Table` for CSV/TSV with a `Source` toggle, `Hex`, and `Diff`).
- **Sessions, Wake/Sleep Nano & X-Ray Visibility (`pr_sessions.c`, `pr_ipc.c`)**:
  - **Wake / Sleep Nano**: Launch and unload the 95.2B daemon on demand (`0 MiB` when writing offline) with a persistent `32K / 64K / 128K` context selector (default `64K`).
  - **Quick Ask** (ephemeral) & **Persistent Project Threads** (JSON history + per-thread `.prckpt` snapshots, fork/delete, loaded into the engine with the next message).
  - **Log**: each thread has a text file (`logs/<id>.txt` in app data) that grows while Nano works: messages, thinking, tool calls with their full results, compactions, errors. Nothing is restored from it; it is what is left after a crash in the middle of a reply. Opened with `Log` in the thread list or from `Cmd+K`. Quick Ask has none.
  - Dedicated dockable **Trace** (per-step thinking, tool calls, vision tokens), **Telemetry** (decode `tok/s`, Tier-2 cache `hit%`, MTP spec, OS pressure), and **KV & Context** (live token window bar, `Dump`, `Compact`, `Reset`, `GC: ON/OFF`) panels, tucked into an on-demand **X-Ray** drawer by default.
- **Companion Tools & Context Hygiene (`pr_tools.c`, `pr_ipc.c`)**:
  - Workspace-scoped core: `list_dir`, `file_map` (any text file: headings of notes and web pages (`MAP_STARTS` lists the file types with their own beginnings), everything else by layout instead of by language: lines with indented lines below them, `key:`, with the first sentence of their comment; sample lines where there is little structure; each part with its first and last line; `inside` opens the part with a given line and maps what is in it; goes on with `start_line` if it doesn't fit, and thins out evenly when it would take many results), bounded `grep` (single-file POSIX `<regex.h>` Match Density Map + folder search with a `glob` filter (names, paths, `**`, `{a,b}`, `!`; the same with `rg` and with macOS `grep`) that ranks passages by the searched words in them, rarer words first, and shows the best ones whole; the search box uses the same order (`folder_search`)), `read_file` (also the text of PDF and Word files, which macOS makes: PDFKit, `textutil`) up to one full result, which names the file and line to go on with (`more` only goes on inside a line too long for one result), `[upto]` `edit_file` (with sub-second `mtime` concurrent-edit guard + post-edit line-shift context), `write_file`, foreground/background `bash`, macOS Seatbelt-sandboxed `run_python`, native `view_image`, workspace memories (`save_memory` also adds to one, `edit_memory` corrects a passage, `delete_memory` moves one to the Trash, `load_memory`, `unload_memory`, `list_memories`; loaded ones are in the chat as normal text, `32 KB` together), and `read_tool_output(id)` to read or search (`pattern`) a saved output.
  - A chat starts in Mistral's order: system prompt, tools, effort setting, first message (`rebuild_base_context`). The effort is written again only when the user changes it (`push_message_start`). The first three hold only what stays the same between chats, so their saved engine state (`base_state.*.prckpt`, named after the exact tokens) is reused. The git commit and note list go in with the first message, the list of saved memories with the first message and again after it changed (`push_workspace_info`). All of it is sent again after a compaction or when a chat is reopened.
  - Going in circles (`note_round`): after three steps in a row with the same calls and the same results Nano is told so, after the fourth the reply ends. `bash_status` and calls that take 5 seconds or more don't count: they may be waiting for something.
  - Automatic & manual `/compact` (`80%` / `84%` / overflow trigger) with `.prckpt` rollback safety, `[TOOL_CALLS]` stop guard, verbatim recent tail, the user's own earlier messages word for word, loaded memories added again as text, visible inline `COMPACTED HANDOFF` card (never wipes chat UI), and pre-compaction transcript spill retrievable via `read_tool_output(id)`. During a task it runs when a tool result would fill the context: from `70%` Nano is told once to save what it still needs, and gets a step to do so if there is room. The message it is working on stays word for word, and so do its latest steps with their thinking and results (up to `20%` of the context), added after the summary exactly as they were (`append_tool_results`). The summary lists each remaining change with file, old and new value. Several results of one step each go in whole as long as they stay below the point of compaction; the others are left out with a note. A result that still doesn't fit is replaced by a note telling Nano to read a smaller part. Tool results stay for the next message and are removed after that reply, or right away above `70%`. A reply ends after `300` steps and says so.
  - **Messages while Nano works**: they wait above the text box, where they can be taken back. All of them go in as one message after the results of the running tool calls (`append_tool_results`), and the chat shows it between the two parts of the reply. Compactions during the task keep it word for word at its place, and the clean-up of tool results leaves it in. If Nano finishes first it is the next message; after Stop or an error it goes back to the text box (`app_send_waiting`).
- **Headless 6-Gate Verification (`verify_app.sh`, `tools/inspect_ui.c`)**: Builds with 0 warnings, runs C11 unit & concurrency tests (`bench/test_app_tools.c`), NDJSON server suite, live Metal AF_UNIX E2E (`bench/test_app_e2e.c`), headless offscreen Metal Retina UI scenarios with geometry assertions, and Pixtral vision parity (`tools/test_vision_parity.py`).

---

## 6. Current Measured Baseline (95.2B on 32 GiB M5, `repacked-fp4-trunk`, `chunks=48`)

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Pinned Trunk / Total Footprint (128K)** | **`2.85 GiB`** / **`15.5–16.6 GiB`** | `OS pressure = 1` (Normal) throughout 128K run. Without the MTP head; with it `17.0 GiB` at `64K` ([M24](docs/LOG.md#m24--the-model-as-published-next-to-the-compressed-one-real-952b)) |
| **Prefill Throughput (6K / 32K / 128K)** | **`396.6` / `370.9` / `344.7 tok/s`** | `127,953` tokens in `371.19 s`; 128K needle retrieval PASS |
| **128K `.prstate` v3 (`1.25 GiB`)** | Save `242 ms` / Restore **`207.5 ms`** | Warm 128K follow-up TTFT = **`1.07 s`** (exact greedy match) |
| **Fresh Decode Throughput (`hybrid ng4+mtp1`)** | **`16.5–20.3 tok/s`** (`1.22–1.49×` vs `13.6 tok/s` off) | `20.3 tok/s` fresh C11 (`1.49×`), `19.6 tok/s` edit (`1.44×`), `16.5 tok/s` `T=0.7` prose (`1.22×`), `17.5 tok/s` `T=1.0` chat (`1.26×`); exact greedy parity. Measured before the faster kernels of M21 and M22; on the questions of M24 `14.5–19.2 tok/s` |
| **Quality vs Official BF16 (`eval_precision.py`)** | **`7/7` short & `60/60` long Top-1** | `avg_KL = 0.0148`, `max_KL = 0.0918`, `dPPL = +2.26%`, JSON tool + compiled C11 SPSC PASS (near-lossless within tolerance); the long text was our own source code, since replaced by fixed Mistral answers (`tools/eval_answers.json`) |

---

## 7. Repository Layout

```text
poisson-rouge/
├── AGENTS.md               # Core engineering invariants & test commands for coding agents
├── README.md               # What it is, how to build and run it
├── SPEC.md                 # Current-state architecture (engine + native workbench)
├── Makefile                # xcrun clang + xcrun metal + app/check/repack targets
├── verify_app.sh           # 6-gate app + engine + Retina UI + vision verification
├── app/                    # Native macOS RAD-style Workbench (C11 + ObjC ARC + Metal)
│   ├── pr_fs.c                     # Shared atomic file write/copy & optimistic mtime-stamp checks
│   ├── pr_app_main.c / pr_app.c    # Workbench panels, modals, shortcuts, universal viewer
│   ├── pr_ui.c / pr_platform_mac.m # Immediate-mode widgets, dock tree, Metal/CoreText/AppKit
│   ├── pr_editor.c / pr_vault.c    # Markdown Edit/Split/Preview, multi-vault & [[wiki-links]]
│   ├── pr_sessions.c / pr_ipc.c    # Persistent threads, Quick Ask, NDJSON IPC, auto-compaction
│   └── pr_tools.c                  # Workspace tools, Seatbelt sandbox, memories
├── include/ & src/         # 95.2B Metal 4 engine (vm_slab, cache, tokenizer, model, vision, server)
├── shaders/                # nemochonk_kernels.metal, vision_kernels.metal, ui_rect.metal
├── bench/                  # Engine kernel/cache/tokenizer/vision tests + test_app_tools.c + test_app_context.c + test_app_e2e.c
├── tools/                  # fetch_weights.sh, repack.py, inspect_hf.py, make_synth_model.py, eval_precision.py + eval_answers.json, inspect_ui.c, test_vision_parity.py, pr_client.py
└── docs/
    ├── DECISIONS.md        # Architecture decisions, tradeoffs & empirical harness laws
    ├── LOG.md              # Experiments & benchmark journal
    ├── params.json         # Upstream NemoChonk-Nano config
    └── tensor_manifest.json # Names and shapes of all its tensors: not in git, made by tools/inspect_hf.py
```

---

## 8. Engineering Invariants

All seven engineering invariants (file safety, atomic persistence, checked saves/restores, single-writer conversation locking, quit preservation, clean-rejection vs. damaged-state recovery, and strict boundary validation) and verification commands are maintained in [AGENTS.md](AGENTS.md).

Where the code keeps them:

1. **Changed files:** `pr_fs_write_atomic` (`app/pr_fs.h`) takes the `PrFileStamp` from the last read. `pr_tools_clear_read_stamps` forgets the reads on chat reset and thread load.
2. **Partial data:** `pr_fs_write_atomic` and `pr_fs_copy_file_atomic` check `fwrite`, `fclose`, `chmod` and `rename`, and keep permissions. The engine checks `fclose` before renaming `.prckpt` and `.prstate` files.
3. **Failed saves and restores:** vault switch, rename, prompt send and daemon restart are cancelled, or `ctx_lost` marks the context as lost.
4. **One thread:** `ipc->mu` guards `turns[]`, `pos`, `sock_fd` and the loaded memories in `ipc->tools`. The context state is `ctx_ready` and `ctx_ckpt`. The UI checks `agent_busy`, and `turn_finished_flag` for state transitions. `pr_ipc_disconnect` wakes `ipc_reader_main` with `shutdown(SHUT_RDWR)` and closes `sock_fd` after `pthread_join`.
5. **Quitting:** `applicationWillTerminate:` calls `pr_app_destroy`, which is safe to call twice.
6. **Errors:** context untouched: `context_overflow`, missing `vision.bin`, invalid path. Context lost: partial checkpoint load, `prefill_failed`, `prefill_image_failed`, `flush_pending_failed`, `generate` with `reason:"error"`, async Metal IO error.
7. **Outside input:** `experts.bin` and `.prckpt` are checked at load (`--allow-missing-experts` is for synthetic tests only). `rpc_tokenize` failures are handled. Images and PDF pages get their EXIF/PDF rotation applied with full-canvas scaling.
