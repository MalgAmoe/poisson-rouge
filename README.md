<p align="center">
  <img src="assets/logo.png" alt="Poisson Rouge" width="220">
</p>

# Poisson Rouge

A zero-dependency **C11 + ARC Objective-C + Metal 4.0** local 95B inference engine and native macOS **RAD-Debugger-style Markdown Vault & Research Workbench** built for a **32 GiB Apple M5 Mac**.

## What It Is

1. **95.2B Local Engine on 32 GiB Unified Memory**: Runs `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active) up to **128K context (`131,072` tokens)** without locking up macOS—combining native MXFP4 latent experts, surgical FP4-F16 trunk (`2.85 GiB`), Mach VM zero-copy slabs, `MTLIOCommandQueue` Clock-LFU expert caching, M5 Neural Accelerators (`mpp::tensor_ops::matmul2d`), hybrid `ngram-4 + MTP-1` speculation, on-demand Pixtral vision (`0 MiB` when idle), and `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` shrinking.
2. **Offline-First Markdown Vault & Research Workbench (`poisson_rouge_app`)**: Native immediate-mode Metal + CoreText desktop app (~40–60 MiB RAM when Nano is asleep, 0% idle CPU) with an Obsidian-style multi-vault file tree (collapsible folders, right-click menu, drag-to-move & Finder drops, live macOS `FSEventStream` auto-refresh), Markdown editor (Edit/Split/Preview, inline `[[Wiki Links]]` + line ranges, hover Quick-Peek, clickable HTTP/local links), extensible `PrViewRule` file inspector (Source/Images/PDFs/CSV/Hex/Git Diff), shared fuzzy picker (`Cmd+K`/`Cmd+P`/Move-to), persistent project threads + ephemeral Quick Ask, on-demand **Wake / Sleep Nano** (32K/64K/128K context selector, default 64K, `.prkv` pinned files), dockable **Trace** & **KV X-Ray** panels, and local agent tools (`file_map`, smart `grep`, byte-offset `read_file`/`more()`, `[upto]` `edit_file`, kernel-sandboxed `run_python`, `view_image`, and dynamic workspace memory). Note: in default Read-Write mode, `bash` runs unsandboxed as your user; toggle **Read-Only** mode for Seatbelt kernel-sandboxed shell execution.
3. **Native Stateful NDJSON Daemon**: Exposes `--serve-sock` (`AF_UNIX`) and `--serve-stdio` with delta-only `append`, `tokenize`, `append_image`, native Tekken `think`/`content`/`tool` tagging, `.prckpt` checkpoint/restore, `.prkv` KV compaction/mounting, `subscribe` event fan-out, and non-blocking `cancel`.

## Documentation

- [SPEC.md](SPEC.md) — Current-state architecture (engine memory/pipeline, native workbench, tools, and repo layout).
- [docs/DECISIONS.md](docs/DECISIONS.md) — Measured architecture decisions, tradeoffs, and empirical harness laws.
- [docs/LOG.md](docs/LOG.md) — Historical M0–M9 engine experiment & benchmark journal.

## Quick Build & Run (macOS 26+, Apple Silicon)

```bash
# Build engine, native macOS workbench app, and test suites
make                     # Build M1/M2/M3 engine binaries & Metal 4 shaders
make app                 # Build native macOS workbench (build/poisson_rouge_app)

# Verify everything
./verify_app.sh          # 6-gate app & engine verification (unit, server, live E2E, 25 Retina UI scenarios, vision parity)
make check               # Full engine kernel, BF16/MXFP8 smoke, server, and tokenizer gate

# Download & repack NemoChonk-Nano weights into git-ignored weights/
make fetch-weights
make repack-fp4-trunk    # Daily driver: Surgical FP4-F16 trunk (2.85 GiB, +48 cached chunks, 128K ready)
make repack-mtp          # Optional native MTP sidecars (+22–49% decode speedup)
make repack-vision       # Optional native Pixtral vision encoder (on-demand, 0 MiB when idle)

# Launch the native desktop workbench (works offline; click "Wake Nano" when you want 95B AI)
./build/poisson_rouge_app
```

### Workbench Shortcuts
- `Cmd+N` New Markdown Note · `Cmd+P` Quick Open · `Cmd+E` Edit / Split / Preview · `Cmd+F` Find in File · `Cmd+Shift+F` Vault Search
- `Cmd+L` Focus Chat Composer · `Cmd+K` Command Palette · `Cmd+B` / `Cmd+I` Toggle Sidebars · `Cmd+1..5` Jump Tabs · `Esc` Cancel / Close

### CLI & Daemon Usage

```bash
# Start persistent native NDJSON Unix-socket daemon directly (32K default working window)
./build/poisson_rouge --model-dir weights/repacked-fp4-trunk --tekken weights/hf/tekken.json \
    --profile weights/cache_profile.bin --checkpoint-dir weights/checkpoints \
    --chunks 48 --max-chunks 56 --max-seq 32768 --spec-draft 4 --mtp-depth 1 \
    --serve-sock /tmp/poisson-rouge.sock

# Optional CLI chat over the running daemon
python3 tools/pr_client.py --chat
```
