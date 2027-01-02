# Poisson Rouge — Engineering Rules

See [SPEC.md](SPEC.md) for architecture and layout. Build with zero warnings (`-Wall -Wextra`) and zero third-party C/C++ dependencies.

If a change renames or removes something mentioned here or in SPEC.md, update that file in the same commit. The rule itself only changes if the user agrees.

## Seven Invariants

[SPEC.md §8](SPEC.md#8-engineering-invariants) names the functions that keep them.

1. **Never overwrite a file that changed since it was read.** Existing files and memories can only be changed after being read in the current chat.
2. **Never save partial data as if it were complete.** Write to a temporary file, check every step, then rename. Never cut a file that is too big and write it back.
3. **Never ignore a failed save or restore.** Stop the action that depends on it, or mark the context as lost, and show the error.
4. **Only one thread may change conversation state at a time.**
   - Shared chat state is only touched while holding `ipc->mu`.
   - Only the `ctx_` functions change the context state, and only the worker thread sends the engine commands that change its context.
   - Resets, workspace switches, sleeps and loading or unloading memories are blocked while Nano is busy.
   - The socket is closed only after the reader thread has ended.
5. **Quitting mid-reply drops the running turn, never user edits.** Unsaved edits are saved, or kept as a `.conflict` copy if the file changed on disk.
6. **After an error, the context is either untouched or lost.** If nothing changed yet, keep the context and show the original error. If it failed halfway, reset the damaged state immediately and mark the context as lost.
7. **Check everything that comes in from outside.** Reject incomplete or corrupt files when loading them, replace invalid UTF-8 with U+FFFD, and never ignore a tokenizer failure.

## Keep It Clean

- When a new approach replaces an old one, delete the old one in the same piece of work. Git keeps the history; put measured results in [docs/LOG.md](docs/LOG.md).
- No code in `app/` or `src/` that only a benchmark uses. Small test helpers are fine if they call the same code the engine or app runs.
- Don't add fields, options or constants before something reads them.
- A limit needs a real reason, written next to it. Never cut, drop or leave something out without telling Nano or the user.
- A feature isn't done until the user can reach it. Otherwise remove it.

## Verification

Every bug fix has a regression test.

- Build: `make app build/inspect_ui build/test_app_tools build/test_app_e2e`
- App unit and concurrency tests: `make test-app-tools test-app-tools-asan test-app-tools-tsan`
- What the engine holds at each reply (crash, Stop, failed save, chat switch, compaction): `make test-app-context`
- Expert cache under memory pressure: `make test-cache-stress` (writes a 1.3 GB temporary file)
- UI scenarios: `make inspect-ui`
- Engine suites: `make test-kernels test-tokenizer test-python test-server test-app-e2e test-vision smoke-44 smoke-44-compressed` (`smoke-44-compressed` needs `uv`, `test-vision` needs `numpy` to test real vision weights)
