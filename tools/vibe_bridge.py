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
from pathlib import Path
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
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
except ImportError:
    MistralTokenizer = None  # type: ignore[assignment,misc]


class EngineClient:
    """Thread-safe wrapper around persistent `poisson_rouge --serve-stdio` process."""

    def __init__(self, binary: Path, model_dir: Path, metallib: Path, chunks: int, max_seq: int) -> None:
        self._lock = threading.Lock()
        cmd = [
            str(binary),
            "--model-dir",
            str(model_dir),
            "--metallib",
            str(metallib),
            "--chunks",
            str(chunks),
            "--max-seq",
            str(max_seq),
            "--serve-stdio",
        ]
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
            for line in self.proc.stdout:
                line = line.strip()
                if line.startswith("TOK "):
                    yield int(line[4:])
                elif line.startswith("DONE "):
                    print(f"[vibe_bridge] {line}", file=sys.stderr)
                    break
                elif line.startswith("ERR "):
                    raise RuntimeError(f"Engine error: {line}")

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()


def encode_openai_messages(tokenizer, body: dict) -> list[int]:
    msgs = []
    for m in body.get("messages", []):
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if role == "system":
            msgs.append(SystemMessage(content=content or ""))
        elif role == "assistant":
            tc_list = None
            if m.get("tool_calls"):
                tc_list = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    tc_list.append(
                        ToolCall(
                            id=tc.get("id", "call_0"),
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
                    tool_call_id=m.get("tool_call_id", "call_0"),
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


def parse_mistral_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Parse Mistral `[TOOL_CALLS]` blocks into OpenAI tool_calls objects."""
    marker = "[TOOL_CALLS]"
    idx = text.find(marker)
    if idx < 0:
        return text, []
    prefix = text[:idx].strip()
    raw = text[idx + len(marker) :].strip()
    calls: list[dict] = []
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
                            "id": item.get("id", f"call_{uuid.uuid4().hex[:9]}"),
                            "type": "function",
                            "function": {"name": item["name"], "arguments": args_str},
                            "index": i,
                        }
                    )
    except json.JSONDecodeError:
        return text, []
    return prefix, calls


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
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
            temperature = float(body.get("temperature", 1.0))
            min_p = float(body.get("min_p", 0.005))
            stream = bool(body.get("stream", False))
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                prev_text = ""
                gen_ids: list[int] = []
                for tid in engine.generate_stream(prompt_ids, max_tokens, temperature, min_p, eos_id):
                    if tid == eos_id:
                        break
                    gen_ids.append(tid)
                    full_text = tokenizer.decode(gen_ids)
                    delta = full_text[len(prev_text) :]
                    prev_text = full_text
                    if delta:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                final = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            else:
                gen_ids = [
                    tid
                    for tid in engine.generate_stream(prompt_ids, max_tokens, temperature, min_p, eos_id)
                    if tid != eos_id
                ]
                full_text = tokenizer.decode(gen_ids)
                text, tool_calls = parse_mistral_tool_calls(full_text)
                msg_obj: dict = {"role": "assistant", "content": text if text else None}
                finish_reason = "stop"
                if tool_calls:
                    msg_obj["tool_calls"] = [
                        {k: v for k, v in tc.items() if k != "index"} for tc in tool_calls
                    ]
                    finish_reason = "tool_calls"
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


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI /v1/chat/completions bridge for Poisson Rouge + Mistral Vibe")
    ap.add_argument("--model-dir", type=Path, default=Path("weights/repacked"))
    ap.add_argument("--tekken", type=Path, default=Path("weights/hf/tekken.json"))
    ap.add_argument("--binary", type=Path, default=Path("build/poisson_rouge"))
    ap.add_argument("--metallib", type=Path, default=Path("build/nemochonk_kernels.metallib"))
    ap.add_argument("--chunks", type=int, default=44, help="Tier 2 cache chunks (255 MiB each; 44 ~= 11 GiB)")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-name", default="nemochonk-nano")
    args = ap.parse_args()

    if MistralTokenizer is None:
        print(
            "mistral-common is required for tokenization. Run via:\n"
            "  uv run --with mistral-common python3 tools/vibe_bridge.py ...",
            file=sys.stderr,
        )
        return 1

    tokenizer = MistralTokenizer.from_file(str(args.tekken))
    eos_id = tokenizer.instruct_tokenizer.tokenizer.eos_id
    engine = EngineClient(args.binary, args.model_dir, args.metallib, args.chunks, args.max_seq)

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
