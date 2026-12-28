# Poisson Rouge — Native App, UI & Agent Harness Design Notes

*Status: Implemented on `app/rad-ui` as a zero-dependency native C11 + ARC Objective-C + Metal + CoreText RAD-style Markdown Vault & Research Workbench (`make app`, `./build/poisson_rouge_app`, `./verify_app.sh`). Original design notes & empirical laws preserved below.*

---

## 1. North Star: Ryan Fleury's RAD Debugger (`raddbg`) Style

Rather than building another frosted-glass Electron chat wrapper that hides everything behind chat bubbles, the target desktop app should feel like a **native engineering instrument** inspired by **RAD Debugger (`raddbg`)**:

- **Native, immediate-mode, 60–120 Hz, low-RAM**: On a 32 GiB Apple Silicon Mac running a 95.2B MoE model, an Electron UI eats **1–1.5 GiB of RAM** — directly stealing 4–6 Tier-2 expert cache chunks (`255 MiB` each) from decode speed. A native C/ObjC + Metal UI targets **~30–60 MiB RAM**, instant startup, crisp dense typography, dark high-contrast palette, zero animation fluff, and a keyboard-first command palette.
- **Decoupled daemon architecture**: The UI connects to `poisson_rouge --serve-sock` over AF_UNIX NDJSON (`subscribe`, `cancel`, `status`, `history`, `tokenize`, `append`, `generate`, `checkpoint`, `restore`, `kv_evict`). Closing/restarting the UI never reloads the 95.2B weights; pressing `Esc` cancels generation immediately without freezing the UI.
- **Total X-ray visibility**: Never hide what the engine, KV cache, memory, or tools are doing. Every token span, cache hit rate, tool call, and checkpoint is inspectable live.

---

## 2. Core Dockable Panels (RAD-Style Layout)

1. **Main Thread / Conversation & Tool Inspector**
   - Crisp streaming response with toggleable dimmed `[THINK]` blocks.
   - Inline expandable tool calls (e.g., `run_python` source code + kernel-sandboxed stdout/stderr, `read_file` slices, `grep` hits, `save_note` diffs).
   - Clickable `file:line` citations jumping straight to the file viewer.
   - Live effort toggle (`low` / `high` / `max`), instant `Esc` cancel, and branch/rewind from any turn.

2. **Live KV & Context Map Strip**
   - Visual horizontal bar of the `32,768`-token window showing exact live spans:
     `[SYS]` | `[Loaded Notes]` | `[Turn 1]` | `[Active Tool Outputs]` | `[Active THINK]`.
   - Shows `gc_think` and turn-end `tool_gc` compacting blocks in real time (`<5 ms`).
   - One-click or command-palette `/compact`, save/restore `.prckpt` session snapshot, and prefix-cache hit indicator.

3. **Engine Telemetry Panel**
   - Live Tier-2 expert cache occupancy (`48/56` chunks, GiB) + elastic growth state.
   - Rolling sparklines for decode `tok/s`, Tier-2 cache `hit%`, MTP speculative acceptance (`spec=accepted/proposed`), and batched prefill `tok/s`.
   - macOS memory pressure (`OS pressure`) and physical footprint (`phys_mib`) so the user can see multitasking headroom at a glance.

4. **Workspace & Persistent Memory Inspector**
   - Scoped read-only (or mode-switched) folder tree + lightweight source/markdown viewer.
   - Persistent folder notes viewer (`notes/*.md`, e.g., `overview.md`, `deals-and-risks.md`, `folder-audit.md`) and `.prckpt` session/prefix cache list.

---

## 3. Empirical Harness Laws (Proven on 95.2B NemoChonk-Nano)

Every principle below was directly tested and proven on a raw, unfiltered 1,130-file messy research corpus (`/Users/malg/Desktop/european-compute-markets`) on `exp/goldfish-librarian`:

### A. Tools: Few Generic, Composable Tools Beat a Dozen Narrow Tools
- **Do not pre-filter or pre-clean the user's folder behind the model's back.** Given raw tools, Nano navigates messy folders, identifies mirrors, catches broken links, and verifies duplicates on its own.
- **Provide a small, familiar core**:
  - Quick browsing: `list_dir`, `grep`, `read_file` (with on-demand PDF/HTML/XLSX decoding).
  - Composable analysis: **`run_python`** inside a strict **macOS kernel sandbox (`sandbox-exec`)** — read-only on the scoped folder, zero network, blocks reads elsewhere under `$HOME`, writable only inside a per-folder scratch dir.
  - *Observed impact*: Replaced 46–64 manual `list_dir`/`diff_files`/`read_file` calls with **9 calls**; hashed all 1,130 files in `427 ms`, found 8 hidden renamed duplicates outside the mirror, audited Markdown links, and wrote its own stdlib ZIP/XML `.xlsx` parser on the fly.
- **Validation from `antirez/ds4` (`ds4-agent`)**: Converged independently on a minimal 4-tool generic core (`bash`, `read_file`, `write_file`, `edit`) directly driving a native C engine without an OpenAI HTTP middleware layer.

### B. Memory API: Hide Engine Jargon Completely
- **Never expose `"cartridge"`, `"KV memory"`, or `"mount_cartridge"` to the model.** In live runs, Nano ignored bespoke `mount_cartridge`/`load_cartridge` tools (`0` calls) and became confused by `"already in your KV memory"` wording.
- **Expose plain, familiar memory verbs**: `save_note(name, title, content)`, `list_notes()`, `read_note(name)` — backed by readable Markdown files (`notes/*.md`) so both the user and the model can inspect/edit them.
- **Two distinct persistence scopes**:
  - **Folder memory** (shared across runs on the same folder): Markdown notes + compact 1-line index in `[SYSTEM_PROMPT]` when memory grows large.
  - **Session state** (per conversation thread): Resumable `.prckpt` snapshots.

### C. Hybrid 40-GDN + 8-SparseMQA Persistence Law
- NemoChonk-Nano has **40 Gated DeltaNet (GDN) recurrent layers** + **8 SparseMQA attention layers**.
- Bare-BOS `.prkv` `kv_mount` populates **only the 8 SparseMQA layers** (~3–10 ms): great for targeted random-access retrieval when explicitly queried, but leaves the 40 GDN recurrent layers blind to mounted blocks inside `[SYSTEM_PROMPT]` (producing *"loaded below blank"* hesitation).
- **Solution**: Cache `[SYSTEM_PROMPT + LOADED NOTES + TOOLS]` (and periodic prefix-ladder checkpoints every ~8–10K tokens, inspired by `ds4`'s `--kv-disk-dir` with our existing `trunk_fingerprint` weight check) as **`.prckpt` full-state snapshots**. Restoring `.prckpt` takes **~20–45 ms** and restores **both all 40 GDN states and all 8 SparseMQA KV layers** with 100% bit-exact parity.

### D. Context Hygiene & Prefill Efficiency
- **Single batched prefill for parallel tool calls**: Nano naturally fires 4–15 tool calls in parallel. Tokenizing via server `{"op": "tokenize"}` and submitting all `[TOOL_RESULTS]` in **one** `append(ids=...)` call runs at **`350–409 tok/s`** instead of sweeping 95.2B weights once per tool call.
- **Never silently `kv_evict` earlier tool outputs mid-turn**: Erasing files while the model is mid-research causes immediate goldfish amnesia and re-read loops. Instead:
  - Pace wide parallel batches on **clean line boundaries** (reporting the exact next `start_line` if capped).
  - Inject a soft context-budget notice (`>= 20K / 32K`) and reserve `~6K` headroom (`26.5K` hard ceiling) so `save_note` JSON and final answers never truncate at `max_seq`.
- **Turn-end `tool_gc` with a 1-line receipt**: Evicting raw intermediate tool calls/outputs after a turn finishes frees `~15K–35K` tokens in `~1–5 ms` (`kv_evict`). Pass a 1-line ~20-token receipt into the next turn (`verified tool calls executed: 8x run_python, 1x save_note`) so the model never doubts whether its own previous turn's tools actually ran.
- **Prefix stability**: Never inject shifting timestamps or counters into earlier turns or `[SYSTEM_PROMPT]`, preserving prefix-cache hit rates across turns.
- **Explicit `/compact`**: Complementary to turn-end `tool_gc` for summarizing very long multi-turn dialogues into a fresh state (keeping `[THINK]` isolated from compacted summaries).

---

## 4. Open Decisions (Deferred Until Ready to Build)

1. **Native UI Stack on macOS**:
   - *Option A — Custom C/ObjC + Metal immediate-mode UI* (closest to `raddbg` spirit: zero external UI deps, full control over rendering/text/layout, highest initial effort).
   - *Option B — Dear ImGui (docking branch) + Metal + AppKit/SDL3* (fastest path to real dockable RAD-style panels, sparklines, tables, command palette, ~40 MiB RAM, proven C/C++ immediate-mode ergonomics).
   - *Option C — Native AppKit/SwiftUI shell + Metal views* (native macOS text selection/IME/accessibility for free, less RAD-debugger aesthetic).
2. **Engine / Server Additions Needed for the UI**:
   - Promote `{"op": "tokenize"}` from `exp/goldfish-librarian` to `main`.
   - Prefix-hashed disk checkpoint cache (`--ckpt-cache-dir` + LRU MiB cap, guarded by `trunk_fingerprint`).
   - Structured KV span metadata (optional lightweight client-side tracking vs. server-reported span tags) for the Live KV Map strip.
   - Mode/permission model: strict read-only research mode (`sandbox-exec`) vs. explicit workspace-write coding mode with user approval / diff preview.
