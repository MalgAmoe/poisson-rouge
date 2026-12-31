# Poisson Rouge — Engineering Rules

See [SPEC.md](SPEC.md) for architecture and layout. Build with zero warnings (`-Wall -Wextra`) and zero third-party C/C++ dependencies.

If a change renames or removes something mentioned here, update this file in the same commit. The rule itself only changes if the user agrees.

## Seven Invariants

1. **Never overwrite a file that changed since it was read.** Use `pr_fs_write_atomic` (`app/pr_fs.h`) with an expected `PrFileStamp`. Require a fresh read/load stamp in the current chat before modifying existing files or memories (`pr_tools_clear_read_stamps` on chat reset and thread load).
2. **Never save partial data as if it were complete.** Use `pr_fs_write_atomic` / `pr_fs_copy_file_atomic` (temp file, checked `fwrite`/`fclose`/`chmod`/`rename`, preserving permissions). Check `fclose(f) != 0` before `rename` on engine `.prckpt`/`.prkv`/`.prstate` files. Never clamp oversized files and write them back.
3. **Never ignore a failed save or restore.** Check every save, copy, checkpoint, and restore; cancel destructive transitions (vault switch, rename, prompt send, daemon restart) or mark the context as lost (`ctx_lost`) and surface the error.
4. **Only one thread may change conversation state at a time.** Hold `ipc->mu` around `turns[]`, `pos`, `sock_fd`, and `ipc->tools` mount state. Only the `ctx_` functions in `app/pr_ipc.c` may change the context state (`ctx_ready`, `ctx_ckpt`), and only the worker thread may send the engine commands that change its context. Block UI resets, workspace switches, sleeps, and mount changes while `agent_busy` (and `turn_finished_flag` for state transitions). In `pr_ipc_disconnect`, wake `ipc_reader_main` with `shutdown(SHUT_RDWR)` and close `sock_fd` only after `pthread_join`.
5. **Quitting mid-reply drops the running turn, never user edits.** `applicationWillTerminate:` calls idempotent `pr_app_destroy`, flushing dirty editor buffers or saving a `.conflict` copy on disk conflict.
6. **Separate "rejected cleanly" from "damaged state" on errors.** Failures before state mutation (`context_overflow`, missing `vision.bin`, invalid path) leave live KV intact and show the original error. Failures mid-mutation (partial checkpoint load, `prefill_failed`, `prefill_image_failed`, `flush_pending_failed`, `generate` `reason:"error"`, async Metal IO error) reset/invalidate damaged state immediately and mark the context as lost (`ctx_lost`).
7. **Validate and normalize strictly at boundaries.** Reject incomplete/corrupt `experts.bin` and `.prckpt` at load time (`--allow-missing-experts` is for synthetic tests only). Sanitize invalid UTF-8 to U+FFFD (`\xEF\xBF\xBD`), apply EXIF/PDF rotation with full-canvas scaling, and never ignore `rpc_tokenize` failures.

## Keep It Clean

- When a new approach replaces an old one, delete the old one in the same piece of work. Git keeps the history; put measured results in [docs/LOG.md](docs/LOG.md).
- No code in `app/` or `src/` that only a benchmark uses. Small test helpers are fine if they call the same code the engine or app runs.
- Don't add fields, options or constants before something reads them.
- A feature isn't done until the user can reach it. Otherwise remove it.

## Verification

- Build: `make app build/inspect_ui build/test_app_tools build/test_app_e2e` (must compile with 0 warnings)
- App unit & concurrency tests: `make test-app-tools` (plus `make test-app-tools-asan test-app-tools-tsan` when touching `app/` or threading)
- What the engine holds at each reply (crash, Stop, failed save, chat switch, compaction): `make test-app-context`
- Expert cache under memory pressure: `make test-cache-stress` when touching `src/cache.c` or `src/vm_slab.c` (writes a 1.3 GB temporary file)
- UI scenarios: `make inspect-ui`
- Engine suites: `make test-kernels test-tokenizer test-python test-server test-app-e2e test-vision smoke-44` (`test-vision` requires `numpy` in the Python environment if testing real vision weights; synthetic parity runs in pure Python)
- Always add a regression test for every bug fix, and report what was run vs. only read.
