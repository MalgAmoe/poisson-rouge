#!/usr/bin/env python3
"""Minimal zero-dependency NDJSON client for Poisson Rouge (--serve-sock / --serve-stdio).

Supports both:
  - Connecting to a persistent AF_UNIX daemon (`PoissonRougeClient.connect(sock_path)`)
    so harnesses, web UIs, and CoT sidecars can restart in <1 ms without reloading the model.
  - Spawning a child process over stdio (`PoissonRougeClient.spawn(...)`) for scripts/evals.

Also includes a `--test-server` end-to-end suite verifying stateful append, generate parity,
named `.prckpt` checkpoint/restore, subscriber broadcast (CoT observer pattern), mid-run
cancel, hot client reconnect, and IPC latency measurement.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable


EXPERT_BYTES = 3342336  # PR_EXPERT_BYTES in include/shared_types.h


class PoissonRougeError(RuntimeError):
    pass


class PoissonRougeClient:
    """Thin NDJSON client over either an AF_UNIX socket or a stdio subprocess."""

    def __init__(
        self,
        rfile: Any,
        wfile: Any,
        sock: socket.socket | None = None,
        proc: subprocess.Popen[str] | None = None,
    ) -> None:
        self._rfile = rfile
        self._wfile = wfile
        self._sock = sock
        self._proc = proc
        self.ready = self.read_event()
        if self.ready.get("ev") != "ready":
            raise PoissonRougeError(f"Expected ready event, got: {self.ready!r}")

    @classmethod
    def connect(cls, sock_path: str | Path, timeout: float = 10.0) -> PoissonRougeClient:
        deadline = time.monotonic() + timeout
        last_err: OSError | None = None
        while True:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(str(sock_path))
                rfile = s.makefile("r", encoding="utf-8", newline="\n")
                wfile = s.makefile("w", encoding="utf-8", newline="\n")
                return cls(rfile, wfile, sock=s)
            except OSError as exc:
                s.close()
                last_err = exc
                if time.monotonic() >= deadline:
                    raise PoissonRougeError(f"Could not connect to {sock_path}: {last_err}") from exc
                time.sleep(0.02)

    @classmethod
    def spawn(
        cls,
        binary: str | Path,
        model_dir: str | Path,
        *,
        metallib: str | Path | None = None,
        tekken: str | Path | None = None,
        chunks: int = 4,
        max_chunks: int | None = None,
        max_seq: int = 4096,
        spec_draft: int = 4,
        mtp_depth: int | None = None,
        profile: str | Path | None = None,
        prefix_cache_dir: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        allow_missing_experts: bool = False,
        stderr: Any = None,
    ) -> PoissonRougeClient:
        cmd = [
            str(binary),
            "--model-dir", str(model_dir),
            "--chunks", str(chunks),
            "--max-seq", str(max_seq),
            "--spec-draft", str(spec_draft),
            "--serve-stdio",
        ]
        if allow_missing_experts:
            cmd.append("--allow-missing-experts")
        if mtp_depth is not None:
            cmd.extend(["--mtp-depth", str(mtp_depth)])
        if metallib is not None:
            cmd.extend(["--metallib", str(metallib)])
        if tekken is not None:
            cmd.extend(["--tekken", str(tekken)])
        if max_chunks is not None:
            cmd.extend(["--max-chunks", str(max_chunks)])
        if profile is not None:
            cmd.extend(["--profile", str(profile)])
        if prefix_cache_dir is not None:
            cmd.extend(["--prefix-cache-dir", str(prefix_cache_dir)])
        if checkpoint_dir is not None:
            cmd.extend(["--checkpoint-dir", str(checkpoint_dir)])

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr if stderr is not None else sys.stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        return cls(proc.stdout, proc.stdin, proc=proc)

    def send(self, obj: dict[str, Any]) -> None:
        self._wfile.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self._wfile.flush()

    def read_event(self) -> dict[str, Any]:
        line = self._rfile.readline()
        if not line:
            raise PoissonRougeError("Connection closed by poisson_rouge server")
        return json.loads(line)

    def request(self, obj: dict[str, Any]) -> dict[str, Any]:
        self.send(obj)
        while True:
            ev = self.read_event()
            if ev.get("ev") == "err":
                raise PoissonRougeError(ev.get("msg", "unknown_error"))
            if ev.get("ev") != "prefill_progress":
                return ev

    def status(self) -> dict[str, Any]:
        return self.request({"op": "status"})

    def history(self) -> dict[str, Any]:
        return self.request({"op": "history"})

    def reset(self) -> dict[str, Any]:
        return self.request({"op": "reset"})

    def subscribe(self) -> dict[str, Any]:
        return self.request({"op": "subscribe"})

    def cancel(self) -> None:
        self.send({"op": "cancel"})

    def append(
        self,
        *,
        ids: list[int] | None = None,
        text: str | None = None,
        user: str | None = None,
        system: str | None = None,
        effort: str | None = None,
        bos: bool = False,
        reset: bool = False,
    ) -> dict[str, Any]:
        cmd: dict[str, Any] = {"op": "append"}
        if ids is not None:
            cmd["ids"] = ids
        elif user is not None:
            cmd["user"] = user
            if system is not None:
                cmd["system"] = system
            if effort is not None:
                cmd["effort"] = effort
        elif text is not None:
            cmd["text"] = text
            cmd["bos"] = bos
        if reset:
            cmd["reset"] = True
        return self.request(cmd)

    def generate_stream(
        self,
        *,
        max_tokens: int = 128,
        temp: float = 1.0,
        min_p: float = 0.005,
        eos_id: int | None = None,
        stop_ids: list[int] | None = None,
        spec_draft: int | None = None,
        mtp_depth: int | None = None,
        think_budget: int | None = None,
        gc_think: bool = False,
        seed: int | None = None,
        ids: list[int] | None = None,
        reset: bool = False,
        smart_prefix: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        cmd: dict[str, Any] = {
            "op": "generate",
            "max_tokens": max_tokens,
            "temp": temp,
            "min_p": min_p,
        }
        if eos_id is not None:
            cmd["eos_id"] = eos_id
        if stop_ids is not None:
            cmd["stop_ids"] = stop_ids
        if spec_draft is not None:
            cmd["spec_draft"] = spec_draft
        if mtp_depth is not None:
            cmd["mtp_depth"] = mtp_depth
        if think_budget is not None:
            cmd["think_budget"] = think_budget
        if gc_think:
            cmd["gc_think"] = True
        if seed is not None:
            cmd["seed"] = seed
        if ids is not None:
            cmd["ids"] = ids
        if reset:
            cmd["reset"] = True
        if smart_prefix is not None:
            cmd["smart_prefix"] = smart_prefix
        self.send(cmd)
        while True:
            ev = self.read_event()
            if ev.get("ev") == "err":
                raise PoissonRougeError(ev.get("msg", "unknown_error"))
            yield ev
            if ev.get("ev") == "done":
                return

    def checkpoint(self, *, name: str | None = None, path: str | Path | None = None) -> dict[str, Any]:
        cmd: dict[str, Any] = {"op": "checkpoint"}
        if path is not None:
            cmd["path"] = str(path)
        elif name is not None:
            cmd["name"] = name
        return self.request(cmd)

    def restore(self, *, name: str | None = None, path: str | Path | None = None) -> dict[str, Any]:
        cmd: dict[str, Any] = {"op": "restore"}
        if path is not None:
            cmd["path"] = str(path)
        elif name is not None:
            cmd["name"] = name
        return self.request(cmd)

    def kv_evict(self, start: int, end: int) -> dict[str, Any]:
        return self.request({"op": "kv_evict", "start": start, "end": end})

    def top(self, *, k: int = 10, ids: list[int] | None = None) -> list[dict[str, Any]]:
        cmd: dict[str, Any] = {"op": "top", "k": k}
        if ids is not None:
            cmd["ids"] = ids
        ev = self.request(cmd)
        return ev["items"]

    def score(self, ids: list[int], prefix_len: int, out_path: str | Path) -> dict[str, Any]:
        return self.request(
            {"op": "score", "ids": ids, "prefix_len": prefix_len, "out_path": str(out_path)}
        )

    def shutdown(self) -> None:
        try:
            self.request({"op": "shutdown"})
        except PoissonRougeError:
            pass

    def close(self, *, quit_server: bool = False) -> None:
        try:
            if quit_server or self._proc is not None:
                try:
                    self.send({"op": "quit"})
                except Exception:
                    pass
        finally:
            for f in (self._wfile, self._rfile):
                try:
                    f.close()
                except Exception:
                    pass
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=5)
                except Exception:
                    self._proc.terminate()
                    self._proc.wait(timeout=5)


def token_ids(events: Iterable[dict[str, Any]]) -> list[int]:
    """Ids of generated tokens. A tok event without an id carries the leftover bytes of a
    character that was cut off, not a token."""
    return [ev["id"] for ev in events if ev["ev"] == "tok" and "id" in ev]


def run_server_test(
    binary: Path,
    model_dir: Path,
    metallib: Path,
    tekken: Path | None,
) -> int:
    """End-to-end test of --serve-sock (and --serve-stdio) on a synthetic or real model."""
    with tempfile.TemporaryDirectory(prefix="pr_srv_test_") as td:
        tdir = Path(td)
        sock_path = tdir / "pr.sock"
        ckpt_dir = tdir / "ckpts"
        err_log = tdir / "server.log"

        # 0. Verify incomplete synthetic experts.bin is REJECTED without --allow-missing-experts
        chk_proc = subprocess.run(
            [
                str(binary),
                "--model-dir", str(model_dir),
                "--metallib", str(metallib),
                "--chunks", "1",
                "--max-seq", "256",
                "--tokens", "1",
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert chk_proc.returncode != 0 and "incomplete experts.bin" in chk_proc.stderr, (
            f"Expected startup rejection of partial experts.bin, got rc={chk_proc.returncode} stderr={chk_proc.stderr!r}"
        )

        # 0b. A matrix in a format the engine cannot read is REJECTED, not read as something else
        bad_dir = tdir / "bad_format"
        bad_dir.mkdir()
        for f in model_dir.iterdir():
            if f.name != "trunk.bin":
                (bad_dir / f.name).symlink_to(f.resolve())
        shutil.copyfile(model_dir / "trunk.bin", bad_dir / "trunk.bin")
        with (bad_dir / "trunk.bin").open("r+b") as f:
            name = b"layers.0.attention.wq.weight\0"
            at = f.read(1 << 20).index(name)
            f.seek(at + 80)  # PrTensorEntry.dtype
            f.write(struct.pack("<I", 5))
        chk_proc = subprocess.run(
            [str(binary), "--model-dir", str(bad_dir), "--metallib", str(metallib), "--chunks", "1", "--max-seq", "256",
             "--tokens", "1", "--allow-missing-experts"],
            capture_output=True, text=True, timeout=30.0,
        )
        assert chk_proc.returncode != 0 and "unsupported format" in chk_proc.stderr, chk_proc.stderr
        shutil.rmtree(bad_dir)

        cmd = [
            str(binary),
            "--model-dir", str(model_dir),
            "--metallib", str(metallib),
            "--chunks", "1",
            "--max-seq", "256",
            "--allow-missing-experts",
            "--checkpoint-dir", str(ckpt_dir),
            "--serve-sock", str(sock_path),
        ]
        if tekken and tekken.exists():
            cmd.extend(["--tekken", str(tekken)])

        with err_log.open("w", encoding="utf-8") as ef:
            daemon = subprocess.Popen(cmd, stderr=ef)

        try:
            # 1. Connect + IPC RTT microbenchmark (100 status round-trips)
            c1 = PoissonRougeClient.connect(sock_path, timeout=15.0)
            assert c1.ready["proto"] == 1
            vocab = int(c1.ready["vocab"])

            t0 = time.perf_counter()
            for _ in range(100):
                st = c1.status()
                assert st["ev"] == "status"
            ipc_us = (time.perf_counter() - t0) * 1e6 / 100.0

            # 2. Stateful append + contiguous greedy generation vs split continuation parity
            prompt = [1, 7 % vocab, 42 % vocab, 99 % vocab]
            r_app = c1.append(ids=prompt, reset=True)
            assert r_app["added"] == len(prompt) and r_app["pos"] == len(prompt)

            # Save checkpoint "base" right after prompt
            ck = c1.checkpoint(name="base")
            assert ck["pos"] == len(prompt)

            # Guessing ahead must not change the text
            plain = token_ids(c1.generate_stream(max_tokens=48, temp=0.0, spec_draft=0))
            c1.restore(name="base")
            events = list(c1.generate_stream(max_tokens=48, temp=0.0, spec_draft=4))
            guessed = token_ids(events)
            assert guessed == plain, f"Drafting changed the text: {guessed} != {plain}"
            assert events[-1]["spec_accepted"] > 0, "No guess was accepted, so nothing was checked"
            c1.restore(name="base")

            # Reference: generate 4 greedy tokens in one go
            ref_toks = token_ids(c1.generate_stream(max_tokens=4, temp=0.0, spec_draft=0))
            assert len(ref_toks) == 4, ref_toks

            # Restore "base" and verify split generate(2) + generate(2) == ref_toks bit-for-bit!
            rs = c1.restore(name="base")
            assert rs["pos"] == len(prompt)
            part1 = token_ids(c1.generate_stream(max_tokens=2, temp=0.0, spec_draft=0))
            part2 = token_ids(c1.generate_stream(max_tokens=2, temp=0.0, spec_draft=0))
            assert part1 + part2 == ref_toks, f"Split parity mismatch: {part1 + part2} != {ref_toks}"

            # 3. Hot client reconnect (simulates restarting harness/UI without reloading model)
            t_rc0 = time.perf_counter()
            c1.close()
            c2 = PoissonRougeClient.connect(sock_path)
            reconnect_ms = (time.perf_counter() - t_rc0) * 1000.0
            assert c2.ready["pos"] == len(prompt) + 4, c2.ready

            # 4. Subscriber broadcast (CoT sidecar observer pattern) + live mid-run cancel!
            obs = PoissonRougeClient.connect(sock_path)
            assert obs.subscribe()["op"] == "subscribe"

            c2.restore(name="base")
            obs_restore = obs.read_event()
            assert obs_restore["ev"] == "ok" and obs_restore["op"] == "restore"

            gen_events: list[dict[str, Any]] = []
            cancel_sent = False
            for ev in c2.generate_stream(max_tokens=24, temp=0.0, spec_draft=0):
                gen_events.append(ev)
                if ev["ev"] == "tok" and not cancel_sent and len(gen_events) >= 2:
                    c2.cancel()
                    cancel_sent = True
            done_ev = gen_events[-1]
            assert done_ev["ev"] == "done" and done_ev["reason"] == "cancelled", done_ev
            assert done_ev["generated"] < 24, done_ev

            # Verify subscriber received the same tok + done events
            obs_events: list[dict[str, Any]] = []
            while True:
                oe = obs.read_event()
                obs_events.append(oe)
                if oe["ev"] == "done":
                    break
            assert token_ids(obs_events) == token_ids(gen_events)
            assert obs_events[-1]["reason"] == "cancelled"

            # 5. Top-K + Score parity check on socket
            c2.restore(name="base")
            top_items = c2.top(k=5)
            assert len(top_items) == 5 and top_items[0]["id"] == ref_toks[0]

            score_bin = tdir / "score.f32"
            sc = c2.score(prompt, len(prompt), score_bin)
            assert sc["n_vecs"] == 1 and sc["vocab"] == vocab and score_bin.stat().st_size == vocab * 4

            # Same text, other experts in RAM: every number must stay the same (reading and writing)
            text = [(i * 37 + 5) % vocab for i in range(60)]
            other = [(i * 101 + 3000) % vocab for i in range(60)]
            loads = []
            for run in range(4):
                before = c2.status()
                c2.score(text, 30, tdir / f"same{run}.f32")
                loads.append(c2.status()["misses"] - before["misses"])
                c2.score(other[run * 5:], 30, score_bin)
            assert len(set(loads)) > 1, f"the cache held the same experts every time: {loads}"
            same = [(tdir / f"same{run}.f32").read_bytes() for run in range(4)]
            assert all(x == same[0] for x in same), "scores depend on which experts are in RAM"

            # 5b. KV slice evict
            c2.restore(name="base")
            ke = c2.kv_evict(1, 3)
            assert ke["evicted"] == 2 and ke["pos"] == len(prompt) - 2
            hist = c2.history()
            assert hist["ev"] == "history" and hist["pos"] == len(prompt) - 2 and hist["tokens"] == len(prompt) - 2

            # 5c. Truncated checkpoint restore fails cleanly and resets engine state (no mixed state)
            base_ckpt = ckpt_dir / "base.prckpt"
            bad_ckpt = ckpt_dir / "truncated.prckpt"
            raw_ckpt = base_ckpt.read_bytes()
            # Keep valid header + partial GDP payload so pr_model_checkpoint_load fails mid-read
            bad_ckpt.write_bytes(raw_ckpt[: min(len(raw_ckpt) // 2, 1024 * 1024)])
            try:
                c2.restore(name="truncated")
                raise AssertionError("Expected truncated checkpoint restore to fail")
            except PoissonRougeError:
                pass
            st_after_bad = c2.status()
            assert st_after_bad["pos"] == 0, f"Expected clean reset pos=0 after failed restore, got {st_after_bad}"
            # Restoring good checkpoint still works cleanly afterwards
            c2.restore(name="base")
            assert c2.status()["pos"] == len(prompt)
            assert c2.top(k=5) == top_items, "Output changed after a failed restore"

            # 5d. A reply cut off inside a character: the leftover bytes must not look like a token
            if tekken and tekken.exists():
                cut_off = 0
                for _ in range(300):
                    c2.restore(name="base")
                    evs = list(c2.generate_stream(max_tokens=1, temp=1.0, min_p=0.0))
                    cut_off += sum(1 for ev in evs if ev["ev"] == "tok" and "id" not in ev)
                    assert len(token_ids(evs)) == evs[-1]["generated"], evs
                assert cut_off > 0, "No reply ended inside a character, so this check tested nothing"

                # The history text and the top list stay valid UTF-8 too. Ids 1000..1255 are single bytes.
                c2.append(ids=[1000 + b for b in b"\xc3\xa9\xf0\x9fA\xf0"], reset=True)
                text = c2.history()["text"]
                assert text == "\u00e9\ufffd\ufffdA\ufffd", repr(text)
                broken = 0
                for tid in range(1100, 1140):
                    broken += sum("\ufffd" in it["s"] for it in c2.top(k=64, ids=[tid]))
                assert broken > 0, "No top item was part of a character, so this check tested nothing"

            # 5e. Different small seeds must give different first tokens
            firsts = set()
            for seed in range(1, 21):
                c2.restore(name="base")
                firsts.update(token_ids(c2.generate_stream(max_tokens=1, temp=1.0, min_p=0.0, seed=seed)))
            assert len(firsts) > 10, f"20 seeds gave only {len(firsts)} different first tokens"

            # 6. Native C11 tokenizer append (only when tekken vocab fits synthetic/real model)
            if tekken and tekken.exists() and vocab >= 262144:
                c2.append(user="Hello!", reset=True)
                assert c2.status()["pos"] > 2

            obs.close()
            c2.shutdown()
            c2.close()
            daemon.wait(timeout=5)
            assert not sock_path.exists(), "Daemon did not unlink socket on shutdown"

            # 7. Quick --serve-stdio smoke test using the exact same client
            c_io = PoissonRougeClient.spawn(
                binary, model_dir, metallib=metallib, chunks=1, max_seq=256,
                allow_missing_experts=True,
                stderr=subprocess.DEVNULL,
            )
            io_toks = token_ids(c_io.generate_stream(ids=prompt, max_tokens=4, temp=0.0, spec_draft=0))
            assert io_toks == ref_toks, f"stdio vs sock mismatch: {io_toks} != {ref_toks}"
            c_io.close()

            # 8. Same model with every expert moved one place: the output must change, otherwise
            # none of these checks would notice the engine loading the wrong expert.
            moved_dir = tdir / "moved_experts"
            moved_dir.mkdir()
            for src in model_dir.iterdir():
                if src.name != "experts.bin":
                    (moved_dir / src.name).symlink_to(src.resolve())
            raw_experts = (model_dir / "experts.bin").read_bytes()
            (moved_dir / "experts.bin").write_bytes(raw_experts[EXPERT_BYTES:] + raw_experts[:EXPERT_BYTES])
            long_prompt = [(i * 37 + 11) % vocab for i in range(100)]
            tops = []
            for mdir in (model_dir, model_dir, moved_dir):
                c_io = PoissonRougeClient.spawn(
                    binary, mdir, metallib=metallib, chunks=1, max_seq=256,
                    allow_missing_experts=True, stderr=subprocess.DEVNULL,
                )
                c_io.append(ids=long_prompt, reset=True)
                tops.append(c_io.top(k=5))
                c_io.close()
            assert tops[0] == tops[1], f"Same model gave different output: {tops[0]} != {tops[1]}"
            assert tops[0] != tops[2], f"Wrong experts did not change the output: {tops[0]}"

            # 9. Stop during a long append: the reply must say that part of it is missing.
            # A short append is read in one piece, so nothing is missing.
            c_io = PoissonRougeClient.spawn(
                binary, model_dir, metallib=metallib, chunks=1, max_seq=16384,
                allow_missing_experts=True, stderr=subprocess.DEVNULL,
            )
            for n_ids, missing in ((12288, True), (100, False)):
                c_io.reset()
                append = {"op": "append", "ids": [(i * 37 + 11) % vocab for i in range(n_ids)]}
                # Sent together, so the engine finds the cancel in the same read as the end of the append
                c_io._wfile.write(json.dumps(append) + '\n{"op":"cancel"}\n')
                c_io._wfile.flush()
                ev = c_io.read_event()
                while not (ev["ev"] == "ok" and ev["op"] == "append"):
                    ev = c_io.read_event()
                assert ev["cancelled"] == missing and (ev["added"] < n_ids) == missing, ev
            c_io.close()

            print(
                f"[PASS] native NDJSON server (AF_UNIX + stdio): "
                f"ipc_rtt={ipc_us:.1f} us | hot_reconnect={reconnect_ms:.2f} ms | "
                f"checkpoint/split-gen parity OK | subscriber+cancel OK"
            )
            return 0
        finally:
            if daemon.poll() is None:
                daemon.terminate()
                daemon.wait(timeout=5)


def run_chat(
    client: PoissonRougeClient,
    *,
    system: str | None = None,
    effort: str | None = "low",
    temp: float = 1.0,
    min_p: float = 0.005,
    max_tokens: int = 2048,
    think_budget: int | None = 256,
    gc_think: bool = True,
    show_think: bool = True,
) -> int:
    """Interactive multi-turn terminal chat over the native NDJSON protocol."""
    try:
        import readline  # noqa: F401
    except ImportError:
        pass

    if not client.ready.get("has_tokenizer"):
        print("[chat] Server has no --tekken tokenizer loaded; restart daemon with --tekken weights/hf/tekken.json", file=sys.stderr)
        return 1

    dim = "\033[2m"
    cyan = "\033[36m"
    reset_c = "\033[0m"
    first_turn_sys = system
    pending_effort = effort

    def print_help() -> None:
        print(
            "Commands: /help  /status  /context  /reset  /effort <low|high|max|off>  "
            "/budget <N|off>  /gc <on|off>  /temp <T>  /max <N>  /think  /save <name>  /restore <name>  /quit"
        )

    st0 = client.status()
    print(
        f"Connected to Poisson Rouge (pos={st0['pos']}/{st0['max_seq']} | "
        f"effort={effort or 'default'} | temp={temp} | "
        f"budget={think_budget if think_budget is not None else 'off'} | "
        f"gc_think={'on' if gc_think else 'off'}). Type /help for commands."
    )

    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            continue

        if not line:
            continue

        if line.startswith("/"):
            parts = line.split(None, 1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/quit", "/exit", "/q"):
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/status":
                st = client.status()
                print(
                    f"[status] pos={st['pos']}/{st['max_seq']} | phys={st['phys_mib']:.0f} MiB "
                    f"| pressure={st['pressure']} | cache_hits={st['hits']} misses={st['misses']}"
                )
            elif cmd in ("/context", "/ctx"):
                h = client.history()
                print(f"{dim}--- Live KV Context (pos={h['pos']}, tokens={h['tokens']}, pending={h['pending']}) ---{reset_c}")
                print(h.get("text", ""))
                print(f"{dim}--- End Live KV Context ---{reset_c}")
            elif cmd == "/reset":
                client.reset()
                first_turn_sys = system
                pending_effort = effort
                print("[reset] cleared conversation state (pos=0)")
            elif cmd == "/effort":
                if not arg:
                    print(f"[effort] reasoning_effort={effort or 'default'}")
                elif arg.lower() in ("low", "high", "max"):
                    effort = arg.lower()
                    pending_effort = effort
                    print(f"[effort] reasoning_effort={effort}")
                elif arg.lower() in ("off", "none", "default"):
                    effort = None
                    pending_effort = None
                    print("[effort] reasoning_effort=default (omitted)")
                else:
                    print("[effort] expected low, high, max, or off")
            elif cmd == "/budget":
                if not arg:
                    print(f"[budget] think_budget={think_budget if think_budget is not None else 'off'}")
                elif arg.lower() in ("off", "none", "unlimited"):
                    think_budget = None
                    print("[budget] think_budget=off (unlimited)")
                else:
                    try:
                        think_budget = max(0, int(arg))
                        print(f"[budget] think_budget={think_budget}")
                    except ValueError:
                        print("[budget] expected integer N or 'off'")
            elif cmd == "/gc":
                if arg.lower() in ("on", "true", "1"):
                    gc_think = True
                elif arg.lower() in ("off", "false", "0"):
                    gc_think = False
                else:
                    gc_think = not gc_think
                print(f"[gc] gc_think={'on' if gc_think else 'off'}")
            elif cmd == "/think":
                show_think = not show_think
                print(f"[think] display={'on' if show_think else 'hidden'}")
            elif cmd == "/temp":
                try:
                    temp = float(arg)
                    print(f"[temp] temperature={temp}")
                except ValueError:
                    print(f"[temp] current={temp} (usage: /temp 0.7)")
            elif cmd == "/max":
                try:
                    max_tokens = max(1, int(arg))
                    print(f"[max] max_tokens={max_tokens}")
                except ValueError:
                    print(f"[max] current={max_tokens} (usage: /max 2048)")
            elif cmd == "/save":
                if not arg:
                    print("[save] usage: /save <name>")
                else:
                    try:
                        r = client.checkpoint(name=arg)
                        print(f"[save] '{arg}' at pos={r['pos']} ({r['ms']:.1f} ms)")
                    except PoissonRougeError as exc:
                        print(f"[err] {exc}")
            elif cmd == "/restore":
                if not arg:
                    print("[restore] usage: /restore <name>")
                else:
                    try:
                        r = client.restore(name=arg)
                        print(f"[restore] '{arg}' -> pos={r['pos']} ({r['ms']:.1f} ms)")
                    except PoissonRougeError as exc:
                        print(f"[err] {exc}")
            else:
                print(f"Unknown command: {cmd} (type /help)")
            continue

        try:
            app = client.append(user=line, system=first_turn_sys, effort=pending_effort)
            first_turn_sys = None
            pending_effort = None
        except PoissonRougeError as exc:
            print(f"[err] {exc}")
            continue

        in_cls = "content"
        printed_think_hdr = False
        done_ev: dict[str, Any] = {}
        try:
            for ev in client.generate_stream(
                max_tokens=max_tokens,
                temp=temp,
                min_p=min_p,
                think_budget=think_budget,
                gc_think=gc_think,
            ):
                if ev["ev"] == "tok":
                    cls = ev.get("cls", "content")
                    if ev.get("special"):
                        if cls == "think" and ev.get("id") == client.ready.get("think_open"):
                            if show_think:
                                sys.stdout.write(f"{dim}[think] ")
                                sys.stdout.flush()
                                printed_think_hdr = True
                            in_cls = "think"
                        elif ev.get("id") == client.ready.get("think_close"):
                            if show_think and printed_think_hdr:
                                sys.stdout.write(f"{reset_c}\n")
                                sys.stdout.flush()
                            in_cls = "content"
                        elif cls == "tool":
                            sys.stdout.write(f"\n{cyan}[tool] ")
                            sys.stdout.flush()
                            in_cls = "tool"
                        continue
                    piece = ev.get("s", "")
                    if not piece:
                        continue
                    if cls == "think":
                        if show_think:
                            sys.stdout.write(piece)
                            sys.stdout.flush()
                    elif cls == "tool":
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                    else:
                        if in_cls != "content":
                            sys.stdout.write(reset_c)
                            in_cls = "content"
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                elif ev["ev"] == "done":
                    done_ev = ev
        except KeyboardInterrupt:
            client.cancel()
            sys.stdout.write(f"{reset_c}\n[cancelling...]")
            sys.stdout.flush()
            while True:
                ev = client.read_event()
                if ev.get("ev") == "done":
                    done_ev = ev
                    break
        except PoissonRougeError as exc:
            print(f"{reset_c}\n[err] {exc}")
            continue

        sys.stdout.write(reset_c + "\n")
        if done_ev:
            gc_s = f" | gc=-{done_ev['think_gc_evicted']}t" if done_ev.get("think_gc_evicted") else ""
            sp = done_ev.get("spec_proposed", 0)
            sa = done_ev.get("spec_accepted", 0)
            spec_s = f" | spec={sa}/{sp}" if sp else ""
            h = done_ev.get("hits", 0)
            m_tot = h + done_ev.get("misses", 0)
            hit_s = f" | hit={100.0 * h / m_tot:.0f}%" if m_tot else ""
            print(
                f"{dim}[{done_ev.get('reason')} | {done_ev.get('generated', 0)}t "
                f"@ {done_ev.get('tok_s', 0.0):.1f} tok/s | prefill {app['ms']:.0f}ms"
                f"{spec_s}{hit_s} | pos={done_ev.get('pos', 0)}{gc_s} | {done_ev.get('phys_mib', 0):.0f} MiB]{reset_c}"
            )

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Poisson Rouge native NDJSON client, chat REPL & server test")
    ap.add_argument("--chat", action="store_true", help="Start interactive multi-turn chat REPL")
    ap.add_argument("--spawn", action="store_true", help="With --chat, spawn local poisson_rouge over stdio")
    ap.add_argument("--test-server", action="store_true", help="Run end-to-end AF_UNIX + stdio server test")
    ap.add_argument("--binary", type=Path, default=Path("build/poisson_rouge"))
    ap.add_argument("--model-dir", type=Path, default=Path("weights/repacked-fp4-trunk"))
    ap.add_argument("--metallib", type=Path, default=Path("build/nemochonk_kernels.metallib"))
    ap.add_argument("--tekken", type=Path, default=Path("weights/hf/tekken.json"))
    ap.add_argument("--profile", type=Path, default=Path("weights/cache_profile.bin"))
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("weights/checkpoints"))
    ap.add_argument("--chunks", type=int, default=48)
    ap.add_argument("--max-chunks", type=int, default=56)
    ap.add_argument("--max-seq", type=int, default=32768)
    ap.add_argument("--spec-draft", type=int, default=4)
    ap.add_argument("--mtp-depth", type=int, default=1)
    ap.add_argument("--sock", type=Path, default=None, help="AF_UNIX daemon socket path (default: /tmp/poisson-rouge.sock for --chat)")
    ap.add_argument("--system", default=None, help="Optional initial system prompt for --chat")
    ap.add_argument("--effort", choices=("low", "high", "max", "off"), default="low",
                    help="Native [MODEL_SETTINGS] reasoning_effort for --chat (default: low)")
    ap.add_argument("--temp", type=float, default=1.0, help="Sampling temperature for --chat (0=greedy)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Max tokens per turn for --chat")
    ap.add_argument("--think-budget", type=int, default=256, help="Think token cap for --chat (-1=unlimited)")
    ap.add_argument("--no-gc-think", action="store_true", help="Disable automatic post-turn [THINK] KV eviction in --chat")
    args = ap.parse_args()

    if args.test_server:
        return run_server_test(args.binary, args.model_dir, args.metallib, args.tekken)

    if args.chat:
        budget = None if args.think_budget < 0 else args.think_budget
        chat_effort = None if args.effort == "off" else args.effort
        if args.spawn:
            c = PoissonRougeClient.spawn(
                args.binary,
                args.model_dir,
                metallib=args.metallib,
                tekken=args.tekken,
                chunks=args.chunks,
                max_chunks=args.max_chunks,
                max_seq=args.max_seq,
                spec_draft=args.spec_draft,
                mtp_depth=args.mtp_depth,
                profile=args.profile,
                checkpoint_dir=args.checkpoint_dir,
            )
            try:
                return run_chat(
                    c, system=args.system, effort=chat_effort, temp=args.temp, max_tokens=args.max_tokens,
                    think_budget=budget, gc_think=not args.no_gc_think,
                )
            finally:
                c.close(quit_server=True)
        else:
            sock_p = args.sock or Path("/tmp/poisson-rouge.sock")
            if not sock_p.exists():
                print(
                    f"Daemon socket {sock_p} not found.\n"
                    f"Start the daemon in another terminal:\n"
                    f"  ./build/poisson_rouge --model-dir weights/repacked-fp4-trunk --tekken weights/hf/tekken.json \\\n"
                    f"      --profile weights/cache_profile.bin --checkpoint-dir weights/checkpoints \\\n"
                    f"      --chunks 48 --max-chunks 56 --max-seq 32768 --spec-draft 4 \\\n"
                    f"      --serve-sock {sock_p}\n"
                    f"Or pass `--spawn` to launch an ephemeral engine directly:\n"
                    f"  python3 tools/pr_client.py --chat --spawn",
                    file=sys.stderr,
                )
                return 1
            c = PoissonRougeClient.connect(sock_p)
            try:
                return run_chat(
                    c, system=args.system, effort=chat_effort, temp=args.temp, max_tokens=args.max_tokens,
                    think_budget=budget, gc_think=not args.no_gc_think,
                )
            finally:
                c.close()

    if args.sock is not None:
        c = PoissonRougeClient.connect(args.sock)
        print(json.dumps(c.status(), indent=2))
        c.close()
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
