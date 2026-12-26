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
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any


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
        profile: str | Path | None = None,
        prefix_cache_dir: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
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

    def kv_save(self, start: int, end: int, path: str | Path) -> dict[str, Any]:
        return self.request({"op": "kv_save", "start": start, "end": end, "path": str(path)})

    def kv_mount(self, path: str | Path) -> dict[str, Any]:
        return self.request({"op": "kv_mount", "path": str(path)})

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

        cmd = [
            str(binary),
            "--model-dir", str(model_dir),
            "--metallib", str(metallib),
            "--chunks", "1",
            "--max-seq", "256",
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

            # Reference: generate 4 greedy tokens in one go
            ref_toks = [
                ev["id"]
                for ev in c1.generate_stream(max_tokens=4, temp=0.0, spec_draft=0)
                if ev["ev"] == "tok"
            ]
            assert len(ref_toks) == 4, ref_toks

            # Restore "base" and verify split generate(2) + generate(2) == ref_toks bit-for-bit!
            rs = c1.restore(name="base")
            assert rs["pos"] == len(prompt)
            part1 = [
                ev["id"]
                for ev in c1.generate_stream(max_tokens=2, temp=0.0, spec_draft=0)
                if ev["ev"] == "tok"
            ]
            part2 = [
                ev["id"]
                for ev in c1.generate_stream(max_tokens=2, temp=0.0, spec_draft=0)
                if ev["ev"] == "tok"
            ]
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
            assert [e["id"] for e in obs_events if e["ev"] == "tok"] == [
                e["id"] for e in gen_events if e["ev"] == "tok"
            ]
            assert obs_events[-1]["reason"] == "cancelled"

            # 5. Top-K + Score parity check on socket
            c2.restore(name="base")
            top_items = c2.top(k=5)
            assert len(top_items) == 5 and top_items[0]["id"] == ref_toks[0]

            score_bin = tdir / "score.f32"
            sc = c2.score(prompt, len(prompt), score_bin)
            assert sc["n_vecs"] == 1 and sc["vocab"] == vocab and score_bin.stat().st_size == vocab * 4

            # 5b. NoPE KV slice save / evict / mount round-trip
            c2.restore(name="base")
            kv_file = tdir / "slice.prkv"
            ks = c2.kv_save(1, 3, kv_file)
            assert ks["tokens"] == 2 and kv_file.exists()
            ke = c2.kv_evict(1, 3)
            assert ke["evicted"] == 2 and ke["pos"] == len(prompt) - 2
            km = c2.kv_mount(kv_file)
            assert km["mounted"] == 2 and km["pos"] == len(prompt)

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
                stderr=subprocess.DEVNULL,
            )
            io_toks = [
                ev["id"]
                for ev in c_io.generate_stream(ids=prompt, max_tokens=4, temp=0.0, spec_draft=0)
                if ev["ev"] == "tok"
            ]
            assert io_toks == ref_toks, f"stdio vs sock mismatch: {io_toks} != {ref_toks}"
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Poisson Rouge native NDJSON client & server test")
    ap.add_argument("--test-server", action="store_true", help="Run end-to-end AF_UNIX + stdio server test")
    ap.add_argument("--binary", type=Path, default=Path("build/poisson_rouge"))
    ap.add_argument("--model-dir", type=Path, default=Path("build/synth_model"))
    ap.add_argument("--metallib", type=Path, default=Path("build/nemochonk_kernels.metallib"))
    ap.add_argument("--tekken", type=Path, default=None)
    ap.add_argument("--sock", type=Path, default=None, help="Query status on a running AF_UNIX daemon")
    args = ap.parse_args()

    if args.test_server:
        return run_server_test(args.binary, args.model_dir, args.metallib, args.tekken)

    if args.sock is not None:
        c = PoissonRougeClient.connect(args.sock)
        print(json.dumps(c.status(), indent=2))
        c.close()
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
