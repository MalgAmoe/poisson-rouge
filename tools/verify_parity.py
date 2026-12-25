#!/usr/bin/env python3
"""Single-prompt top-K logit & greedy generation inspector for Poisson Rouge.

Runs `poisson_rouge --serve-stdio` (via the native NDJSON protocol) to print:
  1. Top-10 next-token IDs + logits for a prompt
  2. Greedy generation (temp=0) for quick manual inspection

For exact full-vocabulary NLL/KL regression checks against a saved reference, use
`tools/eval_precision.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_client import PoissonRougeClient  # noqa: E402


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

    tekken_path = args.tekken if (not args.prompt_ids and args.tekken.exists()) else None
    client = PoissonRougeClient.spawn(
        args.binary,
        args.model_dir,
        metallib=args.metallib,
        tekken=tekken_path,
        chunks=args.chunks,
    )
    try:
        print(f"READY: {client.ready}")
        if args.prompt_ids:
            prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
            client.append(ids=prompt_ids, reset=True)
        else:
            r = client.append(text=args.prompt, bos=True, reset=True)
            print(f"Appended prompt ({r['added']} tokens)")

        print("\nTop-10 Next-Token Logits:")
        for item in client.top(k=10):
            s = repr(item["s"]) if "s" in item else ""
            print(f"  id={int(item['id']):7d}  logit={float(item['logit']):10.4f}  {s}")

        print("\nGreedy generation:")
        for ev in client.generate_stream(max_tokens=args.tokens, temp=0.0, min_p=0.0):
            if ev["ev"] == "tok":
                if "s" in ev:
                    print(ev["s"], end="", flush=True)
                else:
                    print(f"{ev['id']} ", end="", flush=True)
            elif ev["ev"] == "done":
                print(
                    f"\n\n[done reason={ev['reason']} generated={ev['generated']} "
                    f"tok_s={ev['tok_s']:.2f} hits={ev['hits']} misses={ev['misses']}]"
                )
    finally:
        client.close(quit_server=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
