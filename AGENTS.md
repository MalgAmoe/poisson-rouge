# Poisson Rouge — Engineering Rules

See [SPEC.md](SPEC.md) for architecture and layout. Build with zero warnings (`-Wall -Wextra`) and zero third-party C/C++ dependencies.

## Seven Invariants

1. **Never overwrite a file that changed since it was read.** Use `pr_fs_write_atomic` (`app/pr_fs.h`) with an expected `PrFileStamp`. Require a fresh read/load stamp in the current chat before modifying existing files or memories (`pr_tools_clear_read_stamps` on chat reset and thread load).
2. **Never save partial data as if it were complete.** Use `pr_fs_write_atomic` / `pr_fs_copy_file_atomic` (temp file, checked `fwrite`/`fclose`/`chmod`/`rename`, preserving permissions). Check `fclose(f) != 0` before `rename` on engine `.prckpt`/`.prkv`/`.prstate` files. Never clamp oversized files and write them back.
3. **Never ignore a failed save or restore.** Check every save, copy, checkpoint, and restore; cancel destructive transitions (vault switch, rename, prompt send, daemon restart) or mark `kv_needs_sync = true` and surface the error.
4. **Only one thread may change conversation state at a time.** Hold `ipc->mu` around `turns[]`, `pos`, `sock_fd`, and `ipc->tools` mount state. Block UI resets, workspace switches, sleeps, and mount changes while `agent_busy` (and `turn_finished_flag` for state transitions). In `pr_ipc_disconnect`, wake `ipc_reader_main` with `shutdown(SHUT_RDWR)` and close `sock_fd` only after `pthread_join`.
5. **Quitting mid-reply drops the running turn, never user edits.** `applicationWillTerminate:` calls idempotent `pr_app_destroy`, flushing dirty editor buffers or saving a `.conflict` copy on disk conflict.
6. **Separate "rejected cleanly" from "damaged state" on errors.** Failures before state mutation (`context_overflow`, missing `vision.bin`, invalid path) leave live KV intact and show the original error. Failures mid-mutation (partial checkpoint load, `prefill_failed`, `prefill_image_failed`, `flush_pending_failed`, `generate` `reason:"error"`, async Metal IO error) reset/invalidate damaged state immediately and mark `kv_needs_sync = true`.
7. **Validate and normalize strictly at boundaries.** Reject incomplete/corrupt `experts.bin` and `.prckpt` at load time (`--allow-missing-experts` is for synthetic tests only). Sanitize invalid UTF-8 to U+FFFD (`\xEF\xBF\xBD`), apply EXIF/PDF rotation with full-canvas scaling, and never ignore `rpc_tokenize` failures.

## Verification

- Build: `make app build/inspect_ui build/test_app_tools build/test_app_e2e` (must compile with 0 warnings)
- App unit & concurrency tests: `make test-app-tools` (plus ASan/UBSan and TSan when touching `app/` or threading)
- UI scenarios: `make inspect-ui`
- Engine suites: `make test-kernels test-tokenizer test-python test-server test-app-e2e test-vision smoke-44` (`test-vision` requires `numpy` in the Python environment if testing real vision weights; synthetic parity runs in pure Python)
- Always add a regression test for every bug fix, and report what was run vs. only read.
