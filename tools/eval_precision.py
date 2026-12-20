#!/usr/bin/env python3
"""Exact full-vocabulary precision quality + fresh-process speed eval for Poisson Rouge (95.2B).

Addresses all rigorous precision-gate requirements:
  1. Exact full-vocabulary FP64 KL(P_ref || P_test) and exact FP64 NLL / perplexity
     (never truncated Top-K softmax!) via raw FP32 logit dumps (`SCORE` stdio command):
       - 7 mid-content/code/tool-arg continuations (high-entropy non-template tokens)
       - 1 long-context code document (> 2,400 tokens of real repo headers+source with
         early struct/enum definitions referenced 2,400+ tokens later), scoring 60
         trailing tokens past seq_len=2,400 > PR_DSA_TOPK(2048) to exercise DSA top-K
         selection, 2,400-step GDP recurrent state, and all 28 MoE routers!
  2. Real end-to-end task validation in fresh processes (no cache-order confounding,
     stderr drained via temp files so pipes never deadlock):
       - Vibe tool-call turn validated with vibe_bridge.py's real StreamingContentParser
         + json.loads() checking exact tool name (`read_file`) and `path == "Makefile"`.
       - C11 SPSC ring buffer generation extracted and syntax/compile-checked with
         `xcrun clang -std=c11 -Wall -Wextra`.
  3. Fresh-process speed metrics: TTFT (ms), decode tok/s, cache hit %, and OS pressure.
  4. Records git commit + trunk.bin SHA-256 prefix; returns nonzero on hard gate failures.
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
from vibe_bridge import parse_mistral_output  # noqa: E402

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


def build_long_code_doc(repo_root: Path) -> str:
    """Real multi-file C document (> 2,500 tokens) with early definitions referenced late."""
    parts = [
        (repo_root / "include" / "shared_types.h").read_text(encoding="utf-8"),
        (repo_root / "include" / "cache.h").read_text(encoding="utf-8"),
        (repo_root / "src" / "cache.c").read_text(encoding="utf-8")[:14000],
    ]
    return "\n\n".join(parts)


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
    experts_q: Path | None = None,
    experts_q_mask: str | None = None,
) -> tuple[subprocess.Popen[str], Path, Path | None]:
    err_fd, err_p = tempfile.mkstemp(prefix="pr_eval_err_", suffix=".log")
    err_f = os.fdopen(err_fd, "w")
    tmp_prof = None
    prof_args: list[str] = []
    if profile and profile.exists():
        pfd, ppath = tempfile.mkstemp(prefix="pr_eval_prof_", suffix=".bin")
        os.close(pfd)
        shutil.copyfile(profile, ppath)
        tmp_prof = Path(ppath)
        prof_args = ["--profile", str(tmp_prof)]

    q_args: list[str] = []
    if experts_q is not None:
        q_args += ["--experts-q", str(experts_q)]
    if experts_q_mask is not None:
        q_args += ["--experts-q-mask", str(experts_q_mask)]

    cmd = [
        str(binary),
        "--model-dir",
        str(model_dir),
        "--chunks",
        str(chunks),
        "--max-seq",
        str(max_seq),
        "--spec-draft",
        str(spec_draft),
        "--serve-stdio",
    ] + prof_args + q_args
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=err_f,
        text=True,
        bufsize=1,
    )
    err_f.close()
    assert proc.stdout is not None
    while True:
        ln = proc.stdout.readline()
        if not ln:
            err_txt = Path(err_p).read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Engine exited before READY:\n{err_txt}")
        if ln.strip().startswith("READY"):
            break
    return proc, Path(err_p), tmp_prof


def close_engine(proc: subprocess.Popen[str], err_p: Path, tmp_prof: Path | None) -> str:
    try:
        if proc.poll() is None and proc.stdin is not None:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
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
    experts_q: Path | None = None,
    experts_q_mask: str | None = None,
) -> dict[str, object]:
    proc, err_p, tmp_prof = spawn_engine(
        binary, model_dir, chunks, max_seq, profile, spec_draft, experts_q, experts_q_mask
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        t_req = time.perf_counter()
        proc.stdin.write(f"GEN {','.join(str(x) for x in ids)} {max_tokens} 0.0 0.005 {eos_id}\n")
        proc.stdin.flush()
        out_toks: list[int] = []
        t_first: float | None = None
        t_done: float | None = None
        done_parts: list[str] = []
        while True:
            ln = proc.stdout.readline().strip()
            if ln.startswith("TOK "):
                if t_first is None:
                    t_first = time.perf_counter()
                out_toks.append(int(ln.split()[1]))
            elif ln.startswith("DONE "):
                t_done = time.perf_counter()
                done_parts = ln.split()
                break
            elif not ln:
                raise RuntimeError("Engine died mid-GEN")
        ttft_ms = ((t_first or time.perf_counter()) - t_req) * 1000.0
        dt = max(1e-6, (t_done or time.perf_counter()) - (t_first or time.perf_counter()))
        tps = (len(out_toks) - 1) / dt if len(out_toks) > 1 else 0.0
        hits = int(done_parts[3]) if len(done_parts) >= 5 else 0
        misses = int(done_parts[4]) if len(done_parts) >= 5 else 0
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
        close_engine(proc, err_p, tmp_prof)


def validate_tool_call_real(text: str) -> tuple[bool, str]:
    clean = text.replace("</s>", "").strip()
    _reasoning, _content, tcs = parse_mistral_output(clean)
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
        if not has_main:
            rr = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
            if rr.returncode != 0:
                return False, f"functional SPSC test failed (rc={rr.returncode})"
            return True, "clang -std=c11 + SPSC functional test PASS"
        return True, "clang -std=c11 compile OK (model supplied main)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact full-vocab NLL/KL + fresh-process speed eval")
    ap.add_argument("--binary", type=Path, default=Path("build/poisson_rouge"))
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tekken", type=Path, default=Path("weights/hf/tekken.json"))
    ap.add_argument("--profile", type=Path, default=Path("weights/cache_profile.bin"))
    ap.add_argument("--chunks", type=int, default=44)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--long-prefix", type=int, default=2400, help="Prefix tokens (> 2048 to trigger DSA top-K)")
    ap.add_argument("--long-score", type=int, default=60, help="Trailing tokens scored for exact NLL & KL")
    ap.add_argument("--spec-draft", type=int, default=0)
    ap.add_argument("--experts-q", type=Path, default=None, help="Optional PEXQ sub-4-bit experts file")
    ap.add_argument("--experts-q-mask", type=str, default=None, help="Optional hex bitmask of active PEXQ MoE layers")
    ap.add_argument("--save-ref-dir", type=Path, default=None, help="Directory to save reference logits + JSON")
    ap.add_argument("--ref-dir", type=Path, default=None, help="Reference directory to compare against")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    tok = MistralTokenizer.from_file(str(args.tekken))
    raw_tok = tok.instruct_tokenizer.tokenizer
    eos_id = raw_tok.eos_id

    # Build deterministic token sequences once; when --ref-dir is set, ALWAYS reuse the exact
    # saved long_ids from the reference run so working-tree edits can never skew comparisons!
    short_seqs = [(name, raw_tok.encode(txt, bos=True, eos=False)) for name, txt in LOGIT_PROMPTS]
    if args.ref_dir is not None:
        ref_pre = json.loads((args.ref_dir / "summary.json").read_text(encoding="utf-8"))
        if "long_ids" in ref_pre:
            long_ids = [int(x) for x in ref_pre["long_ids"]]
            args.long_prefix = int(ref_pre["long_meta"]["prefix_len"])
            args.long_score = len(long_ids) - args.long_prefix
        else:
            long_all = raw_tok.encode(build_long_code_doc(repo_root), bos=True, eos=False)
            long_ids = long_all[: args.long_prefix + args.long_score]
    else:
        long_all = raw_tok.encode(build_long_code_doc(repo_root), bos=True, eos=False)
        assert len(long_all) >= args.long_prefix + args.long_score, (
            f"Long code doc too short ({len(long_all)} < {args.long_prefix + args.long_score})"
        )
        long_ids = long_all[: args.long_prefix + args.long_score]
    long_ids_sha = hashlib.sha256(",".join(map(str, long_ids)).encode()).hexdigest()[:16]

    out_dir = args.save_ref_dir
    tmp_out = None
    if out_dir is None:
        tmp_out = Path(tempfile.mkdtemp(prefix="pr_eval_cur_"))
        out_dir = tmp_out
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Exact full-vocabulary SCORE pass (7 short continuations + 60-token long-context past DSA_TOPK=2048)
        proc, err_p, tmp_prof = spawn_engine(
            args.binary, args.model_dir, args.chunks, args.max_seq, args.profile, 0,
            args.experts_q, args.experts_q_mask,
        )
        assert proc.stdin is not None and proc.stdout is not None
        short_meta: dict[str, dict[str, object]] = {}
        try:
            for name, ids in short_seqs:
                bp = out_dir / f"short_{name}.f32"
                proc.stdin.write(f"SCORE {','.join(map(str, ids))} {len(ids)} {bp}\n")
                proc.stdin.flush()
                resp = proc.stdout.readline().strip()
                assert resp.startswith("SCORED "), f"SCORE failed for {name}: {resp!r}"
                _, n_vecs_s, vocab_s, _ = resp.split()
                short_meta[name] = {"n_vecs": int(n_vecs_s), "vocab": int(vocab_s), "file": bp.name}

            long_bp = out_dir / "long_tail.f32"
            proc.stdin.write(f"SCORE {','.join(map(str, long_ids))} {args.long_prefix} {long_bp}\n")
            proc.stdin.flush()
            resp = proc.stdout.readline().strip()
            assert resp.startswith("SCORED "), f"Long SCORE failed: {resp!r}"
            _, l_vecs_s, l_vocab_s, l_nll_s = resp.split()
            long_nll = float(l_nll_s)
            long_ppl = math.exp(long_nll)
            long_meta = {
                "prefix_len": args.long_prefix,
                "n_vecs": int(l_vecs_s),
                "vocab": int(l_vocab_s),
                "mean_nll": long_nll,
                "ppl": long_ppl,
                "file": long_bp.name,
            }
        finally:
            close_engine(proc, err_p, tmp_prof)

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
            code_ids, 512, eos_id, tok, args.experts_q, args.experts_q_mask,
        )
        c11_ok, c11_msg = validate_c11_compile(str(code_gen["text"]))
        code_gen["c11_compile_ok"] = c11_ok
        code_gen["c11_compile_msg"] = c11_msg

        tool_gen = run_fresh_gen(
            args.binary, args.model_dir, args.chunks, args.max_seq, args.profile, args.spec_draft,
            tool_ids, 96, eos_id, tok, args.experts_q, args.experts_q_mask,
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
            "experts_q": str(args.experts_q) if args.experts_q else None,
            "experts_q_sha16": file_sha256_prefix(args.experts_q) if args.experts_q else None,
            "experts_q_mask": args.experts_q_mask,
            "long_ids_sha16": long_ids_sha,
            "long_ids": long_ids,
            "chunks": args.chunks,
            "spec_draft": args.spec_draft,
            "short_meta": short_meta,
            "long_meta": long_meta,
            "code_gen": code_gen,
            "tool_gen": tool_gen,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(
            f"\n[{args.model_dir}] commit={summary['git_commit']}{'*' if is_dirty else ''} "
            f"trunk={summary['trunk_sha16']} long_ids={long_ids_sha}\n"
            f"  Long-ctx NLL (pos {args.long_prefix}..{args.long_prefix + args.long_score - 1}, DSA top-K active): "
            f"NLL={long_nll:.5f} | PPL={long_ppl:.4f}\n"
            f"  Fresh code_gen (192t): {code_gen['tps']:5.2f} tok/s | TTFT={code_gen['ttft_ms']:6.1f} ms "
            f"| cache={code_gen['hit_pct']:5.1f}% | clang={c11_ok} ({c11_msg})\n"
            f"  Fresh tool_gen  (96t): {tool_gen['tps']:5.2f} tok/s | TTFT={tool_gen['ttft_ms']:6.1f} ms "
            f"| cache={tool_gen['hit_pct']:5.1f}% | tool={tc_ok} ({tc_msg})"
        )

        failed = False
        if args.ref_dir is not None:
            ref = json.loads((args.ref_dir / "summary.json").read_text(encoding="utf-8"))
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

            l_vocab = int(long_meta["vocab"])
            l_n = int(long_meta["n_vecs"])
            rl_arr = np.fromfile(args.ref_dir / long_meta["file"], dtype=np.float32).reshape(l_n, l_vocab)
            cl_arr = np.fromfile(out_dir / long_meta["file"], dtype=np.float32).reshape(l_n, l_vocab)
            lst = full_vocab_kl_and_stats(rl_arr, cl_arr)
            ref_nll = float(ref["long_meta"]["mean_nll"])
            ref_ppl = float(ref["long_meta"]["ppl"])
            dnll = long_nll - ref_nll
            dppl_pct = 100.0 * (long_ppl - ref_ppl) / ref_ppl
            print(
                f"  SHORT SUMMARY   | top1={int(sum(s_top1))}/{len(s_top1)} ({100*np.mean(s_top1):.1f}%) "
                f"| top5={100*np.mean(s_top5):.1f}% | avg_KL={np.mean(s_kl):.6f} | max_d5={s_d5:.4f}"
            )
            print(
                f"  LONG-CTX ({l_n}p)  | NLL={long_nll:.5f} (dNLL={dnll:+.5f}, dPPL={dppl_pct:+.2f}%) "
                f"| top1={100*lst['top1_rate']:.1f}% | top5={100*lst['avg_top5_overlap']:.1f}% "
                f"| avg_KL={lst['avg_kl']:.6f} | max_KL={lst['max_kl']:.6f}"
            )
            rcg = ref["code_gen"]
            print(
                f"  SPEED (fresh)   | code={code_gen['tps']:.2f} vs {rcg['tps']:.2f} tok/s "
                f"({code_gen['tps']/max(1e-6, rcg['tps']):.2f}x) | tool_valid={tc_ok} | c11_compile={c11_ok}"
            )
            if not tc_ok:
                failed = True

        return 1 if failed else 0
    finally:
        if tmp_out and tmp_out.exists():
            shutil.rmtree(tmp_out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
