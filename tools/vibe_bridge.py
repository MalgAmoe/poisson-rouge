#!/usr/bin/env python3
"""OpenAI-compatible /v1/chat/completions bridge for Poisson Rouge + Mistral Vibe.

Keeps `./build/poisson_rouge --serve-stdio` warm in RAM and handles:
  - Exact Mistral n4-v6 Tekken tokenization + tool-call framing via `mistral-common`
  - Streaming SSE (`stream: true`) and non-streaming (`stream: false`) chat completions
  - Works out of the box with Mistral Vibe's built-in `llamacpp` provider (`127.0.0.1:8080/v1`)

Run with uv (installs mistral-common in an ephemeral env):
  uv run --with mistral-common python3 tools/vibe_bridge.py \
      --model-dir weights/repacked --tekken weights/hf/tekken.json --chunks 44
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

try:
    from mistral_common.protocol.instruct.messages import (
        AssistantMessage,
        SystemMessage,
        ToolMessage,
        UserMessage,
    )
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
except ImportError:
    MistralTokenizer = None  # type: ignore[assignment,misc]
    SpecialTokenPolicy = None  # type: ignore[assignment,misc]


class EngineClient:
    """Thread-safe wrapper around persistent `poisson_rouge --serve-stdio` process."""

    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        metallib: Path,
        chunks: int,
        max_chunks: int,
        max_seq: int,
        spec_draft: int = 4,
        profile: Path | None = None,
        prefix_cache_dir: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        cmd = [
            str(binary),
            "--model-dir",
            str(model_dir),
            "--metallib",
            str(metallib),
            "--chunks",
            str(chunks),
            "--max-chunks",
            str(max(chunks, max_chunks)),
            "--max-seq",
            str(max_seq),
            "--spec-draft",
            str(spec_draft),
            "--serve-stdio",
        ]
        if profile is not None:
            cmd.extend(["--profile", str(profile)])
        if prefix_cache_dir is not None:
            cmd.extend(["--prefix-cache-dir", str(prefix_cache_dir)])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        # Wait for READY line
        for line in self.proc.stdout:
            line = line.strip()
            if line.startswith("READY "):
                print(f"[vibe_bridge] Engine {line}", file=sys.stderr)
                return
            if line:
                print(f"[engine] {line}", file=sys.stderr)
        raise RuntimeError("poisson_rouge exited before READY")

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        min_p: float,
        eos_id: int,
    ):
        with self._lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            csv_ids = ",".join(str(i) for i in prompt_ids)
            self.proc.stdin.write(f"GEN {csv_ids} {max_tokens} {temperature:.4f} {min_p:.5f} {eos_id}\n")
            self.proc.stdin.flush()
            done_seen = False
            try:
                for line in self.proc.stdout:
                    line = line.strip()
                    if line.startswith("TOK "):
                        tid = int(line[4:])
                        if tid != eos_id:
                            yield tid
                    elif line.startswith("DONE "):
                        print(f"[vibe_bridge] {line}", file=sys.stderr, flush=True)
                        done_seen = True
                        break
                    elif line.startswith("ERR "):
                        done_seen = True
                        raise RuntimeError(f"Engine error: {line}")
            finally:
                # Always interrupt & drain up to DONE so the stdio pipe never desyncs across turns
                if not done_seen:
                    self.cancel()
                    for line in self.proc.stdout:
                        line = line.strip()
                        if line.startswith("DONE ") or line.startswith("ERR "):
                            break

    def cancel(self) -> None:
        if self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGUSR1)
            except OSError:
                pass

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()


def _normalize_tool_call_id(raw_id: str | None, mapping: dict[str, str]) -> str:
    """Mistral Tekken v15 strictly requires 9-char alphanumeric tool_call_ids."""
    if raw_id and len(raw_id) == 9 and raw_id.isalnum():
        return raw_id
    key = raw_id or "call_0"
    if key not in mapping:
        import hashlib

        mapping[key] = hashlib.sha256(key.encode("utf-8")).hexdigest()[:9]
    return mapping[key]


def encode_openai_messages(tokenizer, body: dict) -> list[int]:
    msgs = []
    id_map: dict[str, str] = {}
    for m in body.get("messages", []):
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if role in ("system", "developer"):
            msgs.append(SystemMessage(content=content or ""))
        elif role == "assistant":
            tc_list = None
            if m.get("tool_calls"):
                tc_list = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    tc_list.append(
                        ToolCall(
                            id=_normalize_tool_call_id(tc.get("id"), id_map),
                            function=FunctionCall(
                                name=fn.get("name", ""),
                                arguments=fn.get("arguments", "{}"),
                            ),
                        )
                    )
            msgs.append(AssistantMessage(content=content, tool_calls=tc_list))
        elif role == "tool":
            msgs.append(
                ToolMessage(
                    content=content or "",
                    tool_call_id=_normalize_tool_call_id(m.get("tool_call_id"), id_map),
                    name=m.get("name", "tool"),
                )
            )
        else:
            msgs.append(UserMessage(content=content or ""))

    tools = None
    if body.get("tools"):
        tools = []
        for t in body["tools"]:
            fn = t.get("function", {})
            tools.append(
                Tool(
                    function=Function(
                        name=fn.get("name", ""),
                        description=fn.get("description", ""),
                        parameters=fn.get("parameters", {"type": "object", "properties": {}}),
                    )
                )
            )
    req = ChatCompletionRequest(messages=msgs, tools=tools)
    return tokenizer.encode_chat_completion(req).tokens


def decode_keep_special(tokenizer, token_ids: list[int]) -> str:
    """Decode token IDs while preserving [THINK]/[/THINK]/[TOOL_CALLS]/[CALL_ID]/[ARGS] markers."""
    if not token_ids:
        return ""
    if SpecialTokenPolicy is not None:
        try:
            return tokenizer.decode(token_ids, special_token_policy=SpecialTokenPolicy.KEEP)
        except TypeError:
            pass
    return tokenizer.decode(token_ids)


class IncrementalTokenDecoder:
    """Prefix-safe streaming token decoder that holds back incomplete split UTF-8 sequences.

    When a multi-byte UTF-8 character (e.g. a 4-byte emoji) spans multiple BPE tokens,
    prefix decoding temporarily appends U+FFFD ('\\ufffd') until the final byte token arrives.
    Holding back trailing U+FFFD characters until subsequent bytes resolve (or flush() on EOS)
    prevents emitting stray replacement characters or dropping the resolved character.
    """

    def __init__(self, tokenizer) -> None:
        self._tok = tokenizer
        self._ids: list[int] = []
        self._emitted = ""
        self._last_full = ""

    def step(self, tid: int) -> str:
        self._ids.append(tid)
        full = decode_keep_special(self._tok, self._ids)
        self._last_full = full
        stable = full.rstrip("\ufffd")
        if len(stable) <= len(self._emitted):
            return ""
        piece = stable[len(self._emitted) :]
        self._emitted = stable
        return piece

    def flush(self) -> str:
        if len(self._last_full) <= len(self._emitted):
            return ""
        piece = self._last_full[len(self._emitted) :]
        self._emitted = self._last_full
        return piece


def parse_tool_calls_payload(raw_after_first_marker: str) -> list[dict]:
    """Parse tool calls from either:
      1. Classic JSON format: `[{"name": "...", "arguments": {...}, "id": "..."}]`
      2. Tekken v15 format:   `name[CALL_ID]id[ARGS]{"k":"v"}[TOOL_CALLS]name2[ARGS]{...}`
    """
    raw = raw_after_first_marker.strip()
    if not raw:
        return []

    calls: list[dict] = []
    # Format 1: JSON array or object
    if raw.startswith("[") or raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if isinstance(parsed, list):
                for i, item in enumerate(parsed):
                    if isinstance(item, dict) and "name" in item:
                        args = item.get("arguments", {})
                        args_str = args if isinstance(args, str) else json.dumps(args)
                        calls.append(
                            {
                                "id": item.get("id", uuid.uuid4().hex[:9]),
                                "type": "function",
                                "function": {"name": item["name"], "arguments": args_str},
                                "index": i,
                            }
                        )
                if calls:
                    return calls
        except json.JSONDecodeError:
            pass

    # Format 2: Tekken v15 `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{json}` repeated
    segments = [seg.strip() for seg in raw.split("[TOOL_CALLS]") if seg.strip()]
    for i, seg in enumerate(segments):
        if "[ARGS]" not in seg:
            continue
        head, args_part = seg.split("[ARGS]", 1)
        call_id = uuid.uuid4().hex[:9]
        if "[CALL_ID]" in head:
            name_part, cid_part = head.split("[CALL_ID]", 1)
            name = name_part.strip()
            if cid_part.strip():
                call_id = cid_part.strip()
        else:
            name = head.strip()
        args_str = args_part.strip()
        if not name:
            continue
        # Validate/normalize JSON arguments if parseable
        try:
            args_str = json.dumps(json.loads(args_str))
        except json.JSONDecodeError:
            pass
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
                "index": i,
            }
        )
    return calls


class IncrementalMistralParser:
    """Streaming parser splitting `[THINK]...[/THINK]` (`reasoning_content`), normal `content`,
    and `[TOOL_CALLS]...` (`tool_calls`) even when markers are split across token boundaries."""

    _MARKERS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]")

    def __init__(self) -> None:
        self.state = "content"  # "content" | "think" | "tool_calls"
        self._buf = ""
        self._tool_buf = ""

    def _safe_prefix_len(self, s: str) -> int:
        """Bytes at the end of `s` that could be the start of a split marker."""
        max_keep = 0
        for m in self._MARKERS:
            limit = min(len(s), len(m) - 1)
            for k in range(limit, 0, -1):
                if s.endswith(m[:k]):
                    if k > max_keep:
                        max_keep = k
                    break
        return max_keep

    def feed(self, piece: str) -> list[dict]:
        if not piece:
            return []
        if self.state == "tool_calls":
            self._tool_buf += piece
            return []

        self._buf += piece
        deltas: list[dict] = []

        while self._buf:
            if self.state == "tool_calls":
                self._tool_buf += self._buf
                self._buf = ""
                break

            # Find earliest complete marker in buffer
            best_idx = -1
            best_marker = ""
            for m in self._MARKERS:
                idx = self._buf.find(m)
                if idx >= 0 and (best_idx < 0 or idx < best_idx):
                    best_idx = idx
                    best_marker = m

            if best_idx >= 0:
                if best_idx > 0:
                    chunk = self._buf[:best_idx]
                    key = "reasoning_content" if self.state == "think" else "content"
                    deltas.append({key: chunk})
                self._buf = self._buf[best_idx + len(best_marker) :]
                if best_marker == "[THINK]":
                    self.state = "think"
                elif best_marker == "[/THINK]":
                    self.state = "content"
                elif best_marker == "[TOOL_CALLS]":
                    self.state = "tool_calls"
                continue

            # No complete marker yet: emit everything except any trailing partial marker prefix
            keep = self._safe_prefix_len(self._buf)
            emit_len = len(self._buf) - keep
            if emit_len > 0:
                chunk = self._buf[:emit_len]
                self._buf = self._buf[emit_len:]
                key = "reasoning_content" if self.state == "think" else "content"
                deltas.append({key: chunk})
            break

        return deltas

    def finish(self) -> tuple[list[dict], list[dict], str]:
        """Flush trailing buffer and parse accumulated tool calls.
        Returns: (trailing_deltas, tool_calls, finish_reason)."""
        deltas: list[dict] = []
        if self._buf:
            if self.state == "tool_calls":
                self._tool_buf += self._buf
            else:
                key = "reasoning_content" if self.state == "think" else "content"
                deltas.append({key: self._buf})
            self._buf = ""

        tool_calls = parse_tool_calls_payload(self._tool_buf) if self.state == "tool_calls" else []
        if self.state == "tool_calls" and not tool_calls and self._tool_buf.strip():
            # Unparseable tool call payload: fall back to emitting raw content so nothing is lost
            deltas.append({"content": "[TOOL_CALLS]" + self._tool_buf})
            return deltas, [], "stop"

        finish_reason = "tool_calls" if tool_calls else "stop"
        return deltas, tool_calls, finish_reason


def parse_mistral_output(full_text: str) -> tuple[str, str, list[dict]]:
    """Non-streaming parse into (reasoning_content, content, tool_calls)."""
    p = IncrementalMistralParser()
    deltas = p.feed(full_text)
    tail, tool_calls, _ = p.finish()
    deltas.extend(tail)
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas).strip()
    content = "".join(d.get("content", "") for d in deltas).strip()
    return reasoning, content, tool_calls


def make_handler(engine: EngineClient, tokenizer, model_name: str, eos_id: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[http] {fmt % args}\n")

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _emit_sse(self, obj: dict) -> None:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "owned_by": "poisson-rouge"}],
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt_ids = encode_openai_messages(tokenizer, body)
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
            temperature = float(body.get("temperature", 1.0))
            min_p = float(body.get("min_p", 0.005))
            stream = bool(body.get("stream", False))
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            t_req0 = time.monotonic()
            print(
                f"[vibe_bridge] REQ prompt_tokens={len(prompt_ids)} max_tokens={max_tokens} "
                f"stream={stream} tools={len(body.get('tools') or [])}",
                file=sys.stderr,
                flush=True,
            )

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                parser = IncrementalMistralParser()
                dec = IncrementalTokenDecoder(tokenizer)
                gen_ids: list[int] = []
                sent_role = False

                def send_delta(delta_obj: dict) -> None:
                    nonlocal sent_role
                    if not sent_role:
                        delta_obj = {"role": "assistant", **delta_obj}
                        sent_role = True
                    self._emit_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                        }
                    )

                try:
                    for tid in engine.generate_stream(prompt_ids, max_tokens, temperature, min_p, eos_id):
                        if not gen_ids:
                            print(
                                f"[vibe_bridge] TTFT={time.monotonic() - t_req0:.2f}s (prompt={len(prompt_ids)} tok)",
                                file=sys.stderr,
                                flush=True,
                            )
                        gen_ids.append(tid)
                        piece = dec.step(tid)
                        if piece:
                            for d in parser.feed(piece):
                                send_delta(d)

                    rem_piece = dec.flush()
                    if rem_piece:
                        for d in parser.feed(rem_piece):
                            send_delta(d)

                    tail_deltas, tool_calls, finish_reason = parser.finish()
                    if finish_reason == "stop" and len(gen_ids) >= max_tokens:
                        finish_reason = "length"
                    for d in tail_deltas:
                        send_delta(d)
                    for tc in tool_calls:
                        send_delta({"tool_calls": [tc]})

                    self._emit_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                    )
                    self._emit_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": len(gen_ids),
                                "total_tokens": len(prompt_ids) + len(gen_ids),
                            },
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    print("[vibe_bridge] Client disconnected; generation cancelled cleanly", file=sys.stderr, flush=True)
            else:
                gen_ids = [
                    tid
                    for tid in engine.generate_stream(prompt_ids, max_tokens, temperature, min_p, eos_id)
                    if tid != eos_id
                ]
                full_text = decode_keep_special(tokenizer, gen_ids)
                reasoning, text, tool_calls = parse_mistral_output(full_text)
                msg_obj: dict = {"role": "assistant", "content": text if text else None}
                if reasoning:
                    msg_obj["reasoning_content"] = reasoning
                finish_reason = "stop"
                if tool_calls:
                    msg_obj["tool_calls"] = [
                        {k: v for k, v in tc.items() if k != "index"} for tc in tool_calls
                    ]
                    finish_reason = "tool_calls"
                elif len(gen_ids) >= max_tokens:
                    finish_reason = "length"
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(gen_ids),
                            "total_tokens": len(prompt_ids) + len(gen_ids),
                        },
                    },
                )

    return Handler


def run_self_test() -> int:
    """Verify streaming + non-streaming [THINK], content, JSON & v15 [TOOL_CALLS] parsing."""
    # 1. Plain text
    r, c, tcs = parse_mistral_output("Hello world!")
    assert r == "" and c == "Hello world!" and tcs == []

    # 2. Streaming [THINK]...[/THINK] + answer with 2-char chunk boundaries splitting markers!
    sample = "[THINK]Let me compute 2+2=4.[/THINK]The answer is 4."
    p = IncrementalMistralParser()
    deltas: list[dict] = []
    for i in range(0, len(sample), 2):
        deltas.extend(p.feed(sample[i : i + 2]))
    tail, tcs2, fr2 = p.finish()
    deltas.extend(tail)
    got_r = "".join(d.get("reasoning_content", "") for d in deltas)
    got_c = "".join(d.get("content", "") for d in deltas)
    assert got_r == "Let me compute 2+2=4.", got_r
    assert got_c == "The answer is 4.", got_c
    assert tcs2 == [] and fr2 == "stop"

    # 3. Classic JSON tool calls
    j_sample = '[THINK]Need ls.[/THINK][TOOL_CALLS][{"name":"bash","arguments":{"command":"ls -la"},"id":"c1"}]'
    r3, c3, tcs3 = parse_mistral_output(j_sample)
    assert r3 == "Need ls." and c3 == "" and len(tcs3) == 1
    assert tcs3[0]["id"] == "c1" and tcs3[0]["function"]["name"] == "bash"
    assert json.loads(tcs3[0]["function"]["arguments"]) == {"command": "ls -la"}

    # 4. Tekken v15 multi-call [TOOL_CALLS]name[CALL_ID]id[ARGS]{json} streamed 3 chars at a time!
    v15_sample = (
        '[THINK]Check repo.[/THINK]Running tools.'
        '[TOOL_CALLS]bash[CALL_ID]abc123456[ARGS]{"cmd": "pwd"}'
        '[TOOL_CALLS]read_file[ARGS]{"path": "src/model.c"}'
    )
    p4 = IncrementalMistralParser()
    d4: list[dict] = []
    for i in range(0, len(v15_sample), 3):
        d4.extend(p4.feed(v15_sample[i : i + 3]))
    tail4, tcs4, fr4 = p4.finish()
    d4.extend(tail4)
    assert "".join(d.get("reasoning_content", "") for d in d4) == "Check repo."
    assert "".join(d.get("content", "") for d in d4) == "Running tools."
    assert fr4 == "tool_calls" and len(tcs4) == 2
    assert tcs4[0]["id"] == "abc123456" and tcs4[0]["function"]["name"] == "bash"
    assert json.loads(tcs4[0]["function"]["arguments"]) == {"cmd": "pwd"}
    assert tcs4[1]["index"] == 1 and tcs4[1]["function"]["name"] == "read_file"
    assert json.loads(tcs4[1]["function"]["arguments"]) == {"path": "src/model.c"}

    # 5. Split multi-byte UTF-8 (4-byte emoji '🐟' split across 3 BPE byte tokens!)
    class _FakeSplitUtf8Tokenizer:
        _chunks = [b"ascii ", b"\xf0", b"\x9f\x90", b"\x9f", b" ASCII"]

        def decode(self, ids: list[int], **_kwargs) -> str:
            return b"".join(self._chunks[i] for i in ids).decode("utf-8", errors="replace")

    dec = IncrementalTokenDecoder(_FakeSplitUtf8Tokenizer())
    streamed = "".join(dec.step(i) for i in range(5)) + dec.flush()
    assert streamed == "ascii 🐟 ASCII", repr(streamed)

    print("[PASS] vibe_bridge.py self-test: streaming [THINK] + content + split UTF-8 + JSON & v15 multi-[TOOL_CALLS] OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI /v1/chat/completions bridge for Poisson Rouge + Mistral Vibe")
    ap.add_argument("--model-dir", type=Path, default=Path("weights/repacked"))
    ap.add_argument("--tekken", type=Path, default=Path("weights/hf/tekken.json"))
    ap.add_argument("--binary", type=Path, default=Path("build/poisson_rouge"))
    ap.add_argument("--metallib", type=Path, default=Path("build/nemochonk_kernels.metallib"))
    ap.add_argument("--profile", type=Path, default=None, help="Optional warm-start expert profile file")
    ap.add_argument(
        "--prefix-cache-dir",
        type=Path,
        default=None,
        help="Optional persistent on-disk prefix state cache directory (.prstate)",
    )
    ap.add_argument("--chunks", type=int, default=48, help="Initial Tier 2 cache chunks (255 MiB each; 48 ~= 12 GiB)")
    ap.add_argument("--max-chunks", type=int, default=56, help="Elastic Tier 2 cache cap (grows when OS pressure=Normal)")
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--spec-draft", type=int, default=4, help="Prompt-lookup speculative draft tokens (0=off, default: 4)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-name", default="nemochonk-nano")
    ap.add_argument("--self-test", action="store_true", help="Run streaming parser unit tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if MistralTokenizer is None:
        print(
            "mistral-common is required for tokenization. Run via:\n"
            "  uv run --with mistral-common python3 tools/vibe_bridge.py ...",
            file=sys.stderr,
        )
        return 1

    tokenizer = MistralTokenizer.from_file(str(args.tekken))
    eos_id = tokenizer.instruct_tokenizer.tokenizer.eos_id
    engine = EngineClient(
        args.binary,
        args.model_dir,
        args.metallib,
        args.chunks,
        args.max_chunks,
        args.max_seq,
        args.spec_draft,
        args.profile,
        args.prefix_cache_dir,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, tokenizer, args.model_name, eos_id))
    print(
        f"[vibe_bridge] Listening on http://{args.host}:{args.port}/v1 (model='{args.model_name}', eos={eos_id})\n"
        f"[vibe_bridge] In ~/.vibe/config.toml:\n"
        f'  active_model = "poisson-rouge"\n'
        f"  [[models]]\n"
        f'  name = "{args.model_name}"\n'
        f'  provider = "llamacpp"\n'
        f'  alias = "poisson-rouge"',
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
