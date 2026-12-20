#!/usr/bin/env python3
"""Single-prompt top-K logit & greedy generation inspector for Poisson Rouge.

Runs `poisson_rouge --serve-stdio` to print:
  1. Top-10 next-token IDs + logits for a prompt (decodable via tekken.json / mistral-common)
  2. Greedy generation (temp=0) for quick manual inspection

For exact full-vocabulary NLL/KL regression checks against a saved reference, use
`tools/eval_precision.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect top-K logits and greedy generation from Poisson Rouge")
    ap.add_argument("--model-dir", type=Path, default=Path("weights/repacked"))
    ap.add_argument("--tekken", type=Path, default=Path("weights/hf/tekken.json"))
    ap.add_argument("--binary", type=Path, default=Path("build/poisson_rouge"))
    ap.add_argument("--metallib", type=Path, default=Path("build/nemochonk_kernels.metallib"))
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-ids", default="", help="Override tokenizer with raw CSV token IDs")
    ap.add_argument("--tokens", type=int, default=16)
    args = ap.parse_args()

    tokenizer = None
    if not args.prompt_ids:
        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

            tokenizer = MistralTokenizer.from_file(str(args.tekken))
            prompt_ids = tokenizer.instruct_tokenizer.tokenizer.encode(args.prompt, bos=True, eos=False)
            eos_id = tokenizer.instruct_tokenizer.tokenizer.eos_id
        except ImportError:
            print("Install/run with `uv run --with mistral-common` or pass --prompt-ids 1,2,3", file=sys.stderr)
            return 1
    else:
        prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
        eos_id = 2

    print(f"Prompt IDs ({len(prompt_ids)}): {prompt_ids}")

    proc = subprocess.Popen(
        [
            str(args.binary),
            "--model-dir", str(args.model_dir),
            "--metallib", str(args.metallib),
            "--chunks", str(args.chunks),
            "--serve-stdio",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    for line in proc.stdout:
        if line.startswith("READY "):
            print(line.strip())
            break

    csv = ",".join(str(i) for i in prompt_ids)
    proc.stdin.write(f"TOP {csv} 10\n")
    proc.stdin.flush()
    top_line = proc.stdout.readline().strip()
    print("\nTop-10 Next-Token Logits:")
    if top_line.startswith("TOPK "):
        for pair in top_line[5:].split():
            tid_s, val_s = pair.split(":")
            tid = int(tid_s)
            tok_str = repr(tokenizer.decode([tid])) if tokenizer else ""
            print(f"  id={tid:7d}  logit={float(val_s):10.4f}  {tok_str}")
    else:
        print(f"  {top_line}")

    proc.stdin.write(f"GEN {csv} {args.tokens} 0.0 0.0 {eos_id}\n")
    proc.stdin.flush()
    gen_ids: list[int] = []
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("TOK "):
            tid = int(line[4:])
            gen_ids.append(tid)
            if tokenizer:
                print(tokenizer.decode([tid]), end="", flush=True)
            else:
                print(f"{tid} ", end="", flush=True)
        elif line.startswith("DONE "):
            print(f"\n\n[{line}]")
            break

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
