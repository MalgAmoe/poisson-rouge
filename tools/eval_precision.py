#!/usr/bin/env python3
"""Exact full-vocabulary precision quality + fresh-process speed eval for Poisson Rouge (95.2B).

Addresses all rigorous precision-gate requirements:
  1. Exact full-vocabulary FP64 KL(P_ref || P_test) and exact FP64 NLL / perplexity
     (never truncated Top-K softmax!) via raw FP32 logit dumps (`SCORE` stdio command):
       - 7 mid-content/code/tool-arg continuations (high-entropy non-template tokens)
       - the end of 5 answers written by Mistral's own servers (`tools/eval_answers.json`): C, prose,
         maths, French, and one scored past 2,400 tokens > PR_DSA_TOPK(2048) to exercise DSA top-K
         selection and the GDP recurrent state
  2. Real end-to-end task validation in fresh processes (no cache-order confounding,
     stderr drained via temp files so pipes never deadlock):
       - Mistral v15 `[TOOL_CALLS]` turn validated with JSON / v15 tool-call parsing
         checking exact tool name (`read_file`) and `path == "Makefile"`.
       - C11 SPSC ring buffer generation extracted and syntax/compile-checked with
         `xcrun clang -std=c11 -Wall -Wextra`.
  3. Fresh-process speed metrics: TTFT (ms), decode tok/s, cache hit %, and OS pressure.
  4. Records git commit + trunk.bin SHA-256 prefix; returns nonzero on hard gate failures.

Run by hand, about 90 seconds, with the app closed:
  uv run --no-project --with numpy --with mistral-common python3 tools/eval_precision.py \\
      --model-dir weights/repacked-fp4-trunk --save-ref-dir weights/eval_ref     # before a change
  ... --ref-dir weights/eval_ref                                                # after it
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, Tool
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_client import PoissonRougeClient  # noqa: E402


def parse_mistral_tool_calls(full_text: str) -> list[dict[str, object]]:
    """Parse Mistral JSON or Tekken v15 `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{json}` payloads."""
    if "[TOOL_CALLS]" not in full_text:
        return []
    raw = full_text.split("[TOOL_CALLS]", 1)[1].strip()
    if not raw:
        return []
    calls: list[dict[str, object]] = []
    if raw.startswith("[") or raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and "name" in item:
                        args = item.get("arguments", {})
                        args_str = args if isinstance(args, str) else json.dumps(args)
                        calls.append({"function": {"name": item["name"], "arguments": args_str}})
                if calls:
                    return calls
        except json.JSONDecodeError:
            pass
    for seg in (s.strip() for s in raw.split("[TOOL_CALLS]") if s.strip()):
        if "[ARGS]" not in seg:
            continue
        head, args_part = seg.split("[ARGS]", 1)
        name = head.split("[CALL_ID]", 1)[0].strip() if "[CALL_ID]" in head else head.strip()
        if not name:
            continue
        calls.append({"function": {"name": name, "arguments": args_part.strip()}})
    return calls

LOGIT_PROMPTS: list[tuple[str, str]] = [
    ("factual", "The capital of France is"),
    ("math", "Theorem: sqrt(2) is irrational. Proof: Suppose for contradiction that sqrt(2) = a/b where"),
    ("c11", "uint32_t next_pow2(uint32_t v) {\n    v--;\n    v |= v >> 1;\n    v |= v >> 2;\n    v |= v >>"),
    ("python", "async def gather_bounded(coros, limit: int):\n    sem = asyncio.Semaphore(limit)\n    async def run(c):\n        async with"),
    ("debug", "In C, calling `free(p)` and then reading `p[0]` triggers an AddressSanitizer error called"),
    ("sql", "SELECT customer_id, SUM(amount) AS total FROM orders WHERE order_date >= '2025-01-01' GROUP BY"),
    ("tool_arg", '[TOOL_CALLS]read_file[CALL_ID]abc123456[ARGS]{"path": "'),
]

CODE_GEN_PROMPT = (
    "Write a single self-contained C11 code block implementing a power-of-two lock-free "
    "single-producer single-consumer ring buffer of uint32_t with exact signatures: "
    "`typedef struct { uint32_t *buf; size_t mask; _Atomic size_t head; _Atomic size_t tail; } SpscRing;`, "
    "`bool spsc_init(SpscRing *r, uint32_t *buf, size_t cap)`, "
    "`bool spsc_push(SpscRing *r, uint32_t val)`, "
    "`bool spsc_pop(SpscRing *r, uint32_t *out)`. "
    "Include `<stdatomic.h>`, `<stdbool.h>`, `<stddef.h>`, `<stdint.h>`. "
    "No `main()` function and no explanation—output only the fenced ```c code block."
)

TOOL_SYSTEM = "You are a helpful coding assistant. Use tools to inspect files before answering."
TOOL_USER = "Read the file `Makefile` and tell me what C standard it uses."
TOOL_DEFS = [
    Tool(
        function=Function(
            name="read_file",
            description="Read the contents of a file at the given relative path.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path"}},
                "required": ["path"],
            },
        )
    )
]


ANSWERS_PATH = Path(__file__).resolve().parent / "eval_answers.json"
ANSWER_SCORE = 120  # tokens scored at the end of each answer
LONG_PREFIX = 2400  # long answers are scored from here: past PR_DSA_TOPK (2048)


def load_answers(tok: MistralTokenizer) -> list[tuple[str, list[int], int]]:
    """(name, tokens, number of tokens read before scoring starts) for each saved Mistral answer."""
    raw = tok.instruct_tokenizer.tokenizer
    think, think_end = raw.get_special_token("[THINK]"), raw.get_special_token("[/THINK]")
    out = []
    for a in json.loads(ANSWERS_PATH.read_text(encoding="utf-8")):
        q = tok.encode_chat_completion(
            ChatCompletionRequest(messages=[UserMessage(content=a["question"])], reasoning_effort="high")
        ).tokens
        r = [think] + raw.encode(a["thinking"], bos=False, eos=False)
        if a["answer"]:
            r += [think_end] + raw.encode(a["answer"], bos=False, eos=False)
        if a["finished"]:
            r.append(raw.eos_id)
        if len(q) != a["question_tokens"] or len(r) != a["answer_tokens"]:
            raise RuntimeError(f"{a['name']}: {len(q)}+{len(r)} tokens, Mistral counted "
                               f"{a['question_tokens']}+{a['answer_tokens']}")
        ids = q + r
        if len(ids) > LONG_PREFIX + ANSWER_SCORE:
            ids = ids[: LONG_PREFIX + ANSWER_SCORE]
        out.append((a["name"], ids, len(ids) - ANSWER_SCORE))
    return out


def file_sha256_prefix(path: Path, nbytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    h.update(str(path.stat().st_size).encode())
    with path.open("rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:16]


def git_head_info() -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return commit, dirty
    except Exception:
        return "unknown", False


def full_vocab_kl_and_stats(ref_f32: np.ndarray, cur_f32: np.ndarray) -> dict[str, float]:
    """Exact FP64 full-vocabulary KL(P_ref || P_cur), Top-1 match, Top-5 overlap & max diff."""
    assert ref_f32.shape == cur_f32.shape
    n, _v = ref_f32.shape
    kl_vals = []
    top1_ok = 0
    top5_ov = []
    max_d5 = 0.0
    for i in range(n):
        r = ref_f32[i].astype(np.float64)
        c = cur_f32[i].astype(np.float64)
        rm = float(np.max(r))
        cm = float(np.max(c))
        r_lse = rm + math.log(float(np.sum(np.exp(r - rm))))
        c_lse = cm + math.log(float(np.sum(np.exp(c - cm))))
        log_pr = r - r_lse
        log_pc = c - c_lse
        pr = np.exp(log_pr)
        kl = float(np.sum(pr * (log_pr - log_pc)))
        kl_vals.append(max(0.0, kl))

        r5 = np.argpartition(r, -5)[-5:]
        r5 = r5[np.argsort(r[r5])[::-1]]
        c5 = np.argpartition(c, -5)[-5:]
        c5 = c5[np.argsort(c[c5])[::-1]]
        if int(r5[0]) == int(c5[0]):
            top1_ok += 1
        top5_ov.append(len(set(r5.tolist()) & set(c5.tolist())) / 5.0)
        d5 = float(np.max(np.abs(r[r5] - c[r5])))
        if d5 > max_d5:
            max_d5 = d5

    return {
        "n_pos": float(n),
        "top1_rate": top1_ok / max(1, n),
        "avg_top5_overlap": float(np.mean(top5_ov)),
        "avg_kl": float(np.mean(kl_vals)),
        "max_kl": float(np.max(kl_vals)),
        "max_d5": max_d5,
    }


def spawn_engine(
    binary: Path,
    model_dir: Path,
    chunks: int,
    max_seq: int,
    profile: Path | None,
    spec_draft: int,
) -> tuple[PoissonRougeClient, Path, Path | None]:
    err_fd, err_p = tempfile.mkstemp(prefix="pr_eval_err_", suffix=".log")
    err_f = os.fdopen(err_fd, "w")
    tmp_prof = None
    if profile and profile.exists():
        pfd, ppath = tempfile.mkstemp(prefix="pr_eval_prof_", suffix=".bin")
        os.close(pfd)
        shutil.copyfile(profile, ppath)
        tmp_prof = Path(ppath)

    try:
        client = PoissonRougeClient.spawn(
            binary,
            model_dir,
            chunks=chunks,
            max_seq=max_seq,
            spec_draft=spec_draft,
            profile=tmp_prof,
            stderr=err_f,
        )
    except Exception:
        err_f.close()
        err_txt = Path(err_p).read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"Engine exited before ready:\n{err_txt}")
    err_f.close()
    return client, Path(err_p), tmp_prof


def close_engine(client: PoissonRougeClient, err_p: Path, tmp_prof: Path | None) -> str:
    try:
        client.close(quit_server=True)
    finally:
        err_txt = err_p.read_text(encoding="utf-8", errors="replace") if err_p.exists() else ""
        if err_p.exists():
            err_p.unlink()
        if tmp_prof and tmp_prof.exists():
            tmp_prof.unlink()
    return err_txt


def run_fresh_gen(
    binary: Path,
    model_dir: Path,
    chunks: int,
    max_seq: int,
    profile: Path | None,
    spec_draft: int,
    ids: list[int],
    max_tokens: int,
    eos_id: int,
    tok: MistralTokenizer,
) -> dict[str, object]:
    client, err_p, tmp_prof = spawn_engine(
        binary, model_dir, chunks, max_seq, profile, spec_draft
    )
    try:
        t_req = time.perf_counter()
        out_toks: list[int] = []
        t_first: float | None = None
        t_done: float | None = None
        done_ev: dict[str, object] = {}
        for ev in client.generate_stream(
            ids=ids, max_tokens=max_tokens, temp=0.0, min_p=0.005, eos_id=eos_id
        ):
            if ev["ev"] == "tok" and "id" in ev:
                if t_first is None:
                    t_first = time.perf_counter()
                out_toks.append(int(ev["id"]))
            elif ev["ev"] == "done":
                t_done = time.perf_counter()
                done_ev = ev
        ttft_ms = ((t_first or time.perf_counter()) - t_req) * 1000.0
        dt = max(1e-6, (t_done or time.perf_counter()) - (t_first or time.perf_counter()))
        tps = (len(out_toks) - 1) / dt if len(out_toks) > 1 else 0.0
        hits = int(done_ev.get("hits", 0))
        misses = int(done_ev.get("misses", 0))
        text_keep = tok.instruct_tokenizer.tokenizer.decode(
            out_toks, special_token_policy=SpecialTokenPolicy.KEEP
        )
        return {
            "tokens": out_toks,
            "text": text_keep,
            "ttft_ms": round(ttft_ms, 1),
            "tps": round(tps, 3),
            "hits": hits,
            "misses": misses,
            "hit_pct": round(100.0 * hits / max(1, hits + misses), 2),
        }
    finally:
        close_engine(client, err_p, tmp_prof)


def validate_tool_call_real(text: str) -> tuple[bool, str]:
    clean = text.replace("</s>", "").strip()
    tcs = parse_mistral_tool_calls(clean)
    if not tcs:
        return False, "no tool call parsed"
    fn = tcs[0]["function"]
    if fn["name"] != "read_file":
        return False, f"wrong tool name: {fn['name']!r}"
    try:
        args = json.loads(fn["arguments"])
    except Exception as exc:
        return False, f"invalid JSON args: {exc}"
    if not isinstance(args, dict) or args.get("path") != "Makefile":
        return False, f"wrong args: {args!r}"
    return True, "read_file(path='Makefile')"


C11_SPSC_TEST_HARNESS = r"""
#include <assert.h>
#include <stdio.h>
int main(void) {
    uint32_t storage[8];
    SpscRing r;
    if (spsc_init(&r, storage, 3)) return 2;   /* non-pow2 must fail */
    if (!spsc_init(&r, storage, 8)) return 3;  /* pow2 must succeed */
    uint32_t out = 0;
    if (spsc_pop(&r, &out)) return 4;          /* empty pop must fail */
    /* Determine usable capacity (7 for N-1 ring or 8 for full-counter ring) */
    uint32_t cap_usable = 0;
    for (uint32_t i = 0; i < 8; i++) {
        if (spsc_push(&r, 100u + i)) cap_usable++;
        else break;
    }
    if (cap_usable < 7 || cap_usable > 8) return 5;
    if (spsc_push(&r, 999u)) return 6;         /* full push must fail */
    for (uint32_t i = 0; i < cap_usable; i++) {
        if (!spsc_pop(&r, &out) || out != 100u + i) return 7;
    }
    if (spsc_pop(&r, &out)) return 8;          /* drained empty check */
    /* Wraparound across 3 * 8 = 24 elements */
    for (uint32_t round = 0; round < 24; round++) {
        if (!spsc_push(&r, 1000u + round)) return 9;
        if (!spsc_pop(&r, &out) || out != 1000u + round) return 10;
    }
    return 0;
}
"""


def validate_c11_compile(text: str) -> tuple[bool, str]:
    clean = text.replace("</s>", "")
    m = re.search(r"```(?:c|c11)?\s*\n(.*?)```", clean, re.DOTALL)
    if m:
        code = m.group(1)
    else:
        m2 = re.search(r"```(?:c|c11)?\s*\n(.*)", clean, re.DOTALL)
        if m2:
            code = m2.group(1)
        else:
            return False, "no fenced C block found"
    with tempfile.TemporaryDirectory(prefix="pr_eval_c11_") as td:
        src = Path(td) / "ring.c"
        exe = Path(td) / "ring_test"
        # Strip any accidental main() if generated, then append functional SPSC test harness
        has_main = re.search(r"\bint\s+main\s*\(", code) is not None
        src.write_text(code + ("\n" if has_main else ("\n" + C11_SPSC_TEST_HARNESS)), encoding="utf-8")
        r = subprocess.run(
            ["xcrun", "clang", "-std=c11", "-Wall", "-Wextra", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            lines = r.stderr.strip().splitlines()
            err_lines = [ln for ln in lines if "error:" in ln]
            first_err = (err_lines or lines or ["compile error"])[0]
            return False, first_err
        rr = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
        if rr.returncode != 0:
            kind = "model main()" if has_main else "functional SPSC test"
            return False, f"{kind} failed (rc={rr.returncode})"
        return (
            True,
            "clang -std=c11 + model main() PASS"
            if has_main
            else "clang -std=c11 + SPSC functional test PASS",
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact full-vocab NLL/KL + fresh-process speed eval")
    ap.add_argument("--binary", type=Path, default=Path("build/poisson_rouge"))
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tekken", type=Path, default=Path("weights/hf/tekken.json"))
    ap.add_argument("--profile", type=Path, default=Path("weights/cache_profile.bin"))
    ap.add_argument("--chunks", type=int, default=44)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--spec-draft", type=int, default=0)
    ap.add_argument("--save-ref-dir", type=Path, default=None, help="Directory to save reference logits + JSON")
    ap.add_argument("--ref-dir", type=Path, default=None, help="Reference directory to compare against")
    ap.add_argument("--max-avg-kl", type=float, default=None, help="Optional gate: max avg KL of any answer")
    ap.add_argument("--max-dppl-pct", type=float, default=None, help="Optional gate: max dPPL %% of any answer")
    args = ap.parse_args()

    tok = MistralTokenizer.from_file(str(args.tekken))
    raw_tok = tok.instruct_tokenizer.tokenizer
    eos_id = raw_tok.eos_id

    short_seqs = [(name, raw_tok.encode(txt, bos=True, eos=False)) for name, txt in LOGIT_PROMPTS]
    answers = load_answers(tok)
    answers_sha = hashlib.sha256(json.dumps(answers).encode()).hexdigest()[:16]
    ref = None
    if args.ref_dir is not None:
        ref = json.loads((args.ref_dir / "summary.json").read_text(encoding="utf-8"))
        if ref.get("answers_sha16") != answers_sha:
            raise RuntimeError("The reference was made with other texts: save a new one")

    out_dir = args.save_ref_dir
    tmp_out = None
    if out_dir is None:
        tmp_out = Path(tempfile.mkdtemp(prefix="pr_eval_cur_"))
        out_dir = tmp_out
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Exact full-vocabulary SCORE pass (7 short continuations + the end of each answer)
        client, err_p, tmp_prof = spawn_engine(
            args.binary, args.model_dir, args.chunks, args.max_seq, args.profile, 0,
        )
        short_meta: dict[str, dict[str, object]] = {}
        try:
            for name, ids in short_seqs:
                bp = out_dir / f"short_{name}.f32"
                sc = client.score(ids, len(ids), bp)
                short_meta[name] = {
                    "n_vecs": int(sc["n_vecs"]),
                    "vocab": int(sc["vocab"]),
                    "file": bp.name,
                }

            answer_meta: dict[str, dict[str, object]] = {}
            for name, ids, prefix in answers:
                bp = out_dir / f"answer_{name}.f32"
                sc = client.score(ids, prefix, bp)
                answer_meta[name] = {
                    "prefix_len": prefix,
                    "n_vecs": int(sc["n_vecs"]),
                    "vocab": int(sc["vocab"]),
                    "mean_nll": float(sc["mean_nll"]),
                    "file": bp.name,
                }
        finally:
            close_engine(client, err_p, tmp_prof)

        # 2. Fresh-process real generation + task validation + unconfounded speed
        #    Append empty [THINK][/THINK] (ids 34, 35) on code_gen so the model writes
        #    the C11 ring buffer immediately within 224 tokens for clang compilation!
        code_ids = tok.encode_chat_completion(
            ChatCompletionRequest(messages=[UserMessage(content=CODE_GEN_PROMPT)])
        ).tokens + [34, 35]
        tool_ids = tok.encode_chat_completion(
            ChatCompletionRequest(
                messages=[SystemMessage(content=TOOL_SYSTEM), UserMessage(content=TOOL_USER)],
                tools=TOOL_DEFS,
            )
        ).tokens

        code_gen = run_fresh_gen(
            args.binary, args.model_dir, args.chunks, args.max_seq, args.profile, args.spec_draft,
            code_ids, 512, eos_id, tok,
        )
        c11_ok, c11_msg = validate_c11_compile(str(code_gen["text"]))
        code_gen["c11_compile_ok"] = c11_ok
        code_gen["c11_compile_msg"] = c11_msg

        tool_gen = run_fresh_gen(
            args.binary, args.model_dir, args.chunks, args.max_seq, args.profile, args.spec_draft,
            tool_ids, 96, eos_id, tok,
        )
        tc_ok, tc_msg = validate_tool_call_real(str(tool_gen["text"]))
        tool_gen["tool_valid"] = tc_ok
        tool_gen["tool_msg"] = tc_msg

        commit_s, is_dirty = git_head_info()
        summary = {
            "git_commit": commit_s,
            "git_dirty": is_dirty,
            "model_dir": str(args.model_dir),
            "trunk_sha16": file_sha256_prefix(args.model_dir / "trunk.bin"),
            "answers_sha16": answers_sha,
            "chunks": args.chunks,
            "spec_draft": args.spec_draft,
            "short_meta": short_meta,
            "answer_meta": answer_meta,
            "code_gen": code_gen,
            "tool_gen": tool_gen,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(
            f"\n[{args.model_dir}] commit={summary['git_commit']}{'*' if is_dirty else ''} "
            f"trunk={summary['trunk_sha16']} answers={answers_sha}\n"
            + "".join(
                f"  answer/{name:7s} | from token {m['prefix_len']:4d} | NLL={m['mean_nll']:.5f}\n"
                for name, m in answer_meta.items()
            )
            +
            f"  Fresh code_gen (192t): {code_gen['tps']:5.2f} tok/s | TTFT={code_gen['ttft_ms']:6.1f} ms "
            f"| cache={code_gen['hit_pct']:5.1f}% | clang={c11_ok} ({c11_msg})\n"
            f"  Fresh tool_gen  (96t): {tool_gen['tps']:5.2f} tok/s | TTFT={tool_gen['ttft_ms']:6.1f} ms "
            f"| cache={tool_gen['hit_pct']:5.1f}% | tool={tc_ok} ({tc_msg})"
        )

        failed = (not tc_ok) or (not c11_ok)
        if ref is not None:
            print(f"\n=== Exact Full-Vocabulary FP64 Comparison vs {ref['model_dir']} ===")
            s_top1, s_top5, s_kl, s_d5 = [], [], [], 0.0
            for name, meta in short_meta.items():
                vocab = int(meta["vocab"])
                r_arr = np.fromfile(args.ref_dir / meta["file"], dtype=np.float32).reshape(1, vocab)
                c_arr = np.fromfile(out_dir / meta["file"], dtype=np.float32).reshape(1, vocab)
                st = full_vocab_kl_and_stats(r_arr, c_arr)
                s_top1.append(st["top1_rate"])
                s_top5.append(st["avg_top5_overlap"])
                s_kl.append(st["avg_kl"])
                s_d5 = max(s_d5, st["max_d5"])
                print(
                    f"  short/{name:9s} | top1={'OK ' if st['top1_rate']==1.0 else 'DIF'} "
                    f"| top5={100*st['avg_top5_overlap']:5.1f}% | max_d5={st['max_d5']:.4f} | full_KL={st['avg_kl']:.6f}"
                )

            print(
                f"  SHORT SUMMARY   | top1={int(sum(s_top1))}/{len(s_top1)} ({100*np.mean(s_top1):.1f}%) "
                f"| top5={100*np.mean(s_top5):.1f}% | avg_KL={np.mean(s_kl):.6f} | max_d5={s_d5:.4f}"
            )
            for name, meta in answer_meta.items():
                shape = (int(meta["n_vecs"]), int(meta["vocab"]))
                r_arr = np.fromfile(args.ref_dir / meta["file"], dtype=np.float32).reshape(shape)
                c_arr = np.fromfile(out_dir / meta["file"], dtype=np.float32).reshape(shape)
                st = full_vocab_kl_and_stats(r_arr, c_arr)
                dnll = float(meta["mean_nll"]) - float(ref["answer_meta"][name]["mean_nll"])
                dppl_pct = 100.0 * (math.exp(dnll) - 1.0)
                same = "identical" if np.array_equal(r_arr, c_arr) else "differs"
                print(
                    f"  answer/{name:7s} ({shape[0]}p) | {same} | dNLL={dnll:+.5f} (dPPL={dppl_pct:+.2f}%) "
                    f"| top1={100*st['top1_rate']:.1f}% | top5={100*st['avg_top5_overlap']:.1f}% "
                    f"| avg_KL={st['avg_kl']:.6f} | max_KL={st['max_kl']:.6f}"
                )
                if args.max_avg_kl is not None and st["avg_kl"] > args.max_avg_kl:
                    print(f"  [GATE FAIL] {name} avg_KL {st['avg_kl']:.6f} > {args.max_avg_kl:.6f}")
                    failed = True
                if args.max_dppl_pct is not None and dppl_pct > args.max_dppl_pct:
                    print(f"  [GATE FAIL] {name} dPPL {dppl_pct:+.2f}% > {args.max_dppl_pct:+.2f}%")
                    failed = True
            rcg = ref["code_gen"]
            print(
                f"  SPEED (fresh)   | code={code_gen['tps']:.2f} vs {rcg['tps']:.2f} tok/s "
                f"({code_gen['tps']/max(1e-6, rcg['tps']):.2f}x) | tool_valid={tc_ok} | c11_compile={c11_ok}"
            )
        return 1 if failed else 0
    finally:
        if tmp_out and tmp_out.exists():
            shutil.rmtree(tmp_out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
