#!/usr/bin/env python3
"""Inspect mistralai/NemoChonk-Nano-95B-A7B-Preview without downloading weights.

Fetches:
  1. HF model API metadata (file list)
  2. params.json (exact model config)
  3. Safetensors JSON headers via HTTP Range requests (first ~100 KB per shard)

Computes exact byte breakdowns for:
  - Vision tower (Pixtral)
  - MTP head
  - Text trunk (by submodule & dtype)
  - Routed MoE experts (exact per-expert byte size, shapes, dtypes)
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import struct
import sys
import urllib.request

REPO_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
API_URL = f"https://huggingface.co/api/models/{REPO_ID}"
RAW_BASE = f"https://huggingface.co/{REPO_ID}/resolve/main"

DTYPE_BYTES: dict[str, float] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def http_get(url: str, headers: dict[str, str] | None = None) -> bytes:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "poisson-rouge/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def fetch_safetensors_header(filename: str) -> dict[str, dict[str, object]]:
    url = f"{RAW_BASE}/{filename}"
    prefix = http_get(url, {"User-Agent": "poisson-rouge/0.1", "Range": "bytes=0-7"})
    (header_len,) = struct.unpack("<Q", prefix)
    raw = http_get(
        url,
        {
            "User-Agent": "poisson-rouge/0.1",
            "Range": f"bytes=8-{8 + header_len - 1}",
        },
    )
    header = json.loads(raw.decode("utf-8"))
    header.pop("__metadata__", None)
    return header


def classify_tensor(name: str) -> str:
    if name.startswith(("vision_encoder.", "vision_language_adapter.", "mm_projector.", "vision.")):
        return "vision"
    if "mtp" in name.lower():
        return "mtp"
    if ".experts." in name or "routed_experts" in name or "moe.experts" in name:
        return "routed_experts"
    return "trunk"


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching file list for {REPO_ID}...")
    meta = json.loads(http_get(API_URL).decode("utf-8"))
    files = sorted(s["rfilename"] for s in meta.get("siblings", []))
    print(f"Found {len(files)} files in repo.")
    for f in files:
        if not f.endswith(".safetensors"):
            print(f"  {f}")

    # Fetch params.json (or config.json)
    for cfg_name in ("params.json", "config.json"):
        if cfg_name in files:
            print(f"\nFetching {cfg_name}...")
            cfg_bytes = http_get(f"{RAW_BASE}/{cfg_name}")
            (out_dir / cfg_name).write_bytes(cfg_bytes)
            cfg = json.loads(cfg_bytes.decode("utf-8"))
            print(json.dumps(cfg, indent=2)[:4000])

    shards = [f for f in files if f.endswith(".safetensors")]
    print(f"\nReading headers of {len(shards)} safetensors shards via HTTP Range...")

    all_tensors: dict[str, dict[str, object]] = {}
    for shard in shards:
        hdr = fetch_safetensors_header(shard)
        for k, v in hdr.items():
            all_tensors[k] = {**v, "shard": shard}
        print(f"  {shard}: {len(hdr)} tensors")

    cat_bytes: dict[str, int] = defaultdict(int)
    cat_dtype_bytes: dict[tuple[str, str], int] = defaultdict(int)
    cat_counts: dict[str, int] = defaultdict(int)
    sample_names: dict[str, list[tuple[str, str, list[int], int]]] = defaultdict(list)

    # Also track trunk breakdown by top-level component and per-layer expert stats
    trunk_groups: dict[str, int] = defaultdict(int)
    expert_tensors_by_layer: dict[str, list[tuple[str, str, list[int], int]]] = defaultdict(list)

    for name, info in sorted(all_tensors.items()):
        dtype = str(info["dtype"])
        shape = list(info["shape"])  # type: ignore[arg-type]
        offsets = list(info["data_offsets"])  # type: ignore[arg-type]
        nbytes = int(offsets[1]) - int(offsets[0])
        cat = classify_tensor(name)
        cat_bytes[cat] += nbytes
        cat_dtype_bytes[(cat, dtype)] += nbytes
        cat_counts[cat] += 1
        if len(sample_names[cat]) < 12:
            sample_names[cat].append((name, dtype, shape, nbytes))

        if cat == "trunk":
            parts = name.split(".")
            if parts[0] == "layers" and len(parts) >= 3:
                grp = "layers.*." + parts[2]
            else:
                grp = ".".join(parts[:2])
            trunk_groups[grp] += nbytes
        elif cat == "routed_experts":
            parts = name.split(".")
            layer_key = ".".join(parts[:2]) if parts[0] == "layers" else parts[0]
            expert_tensors_by_layer[layer_key].append((name, dtype, shape, nbytes))

    total_bytes = sum(cat_bytes.values())
    print("\n=== TOTAL CHECKPOINT BREAKDOWN ===")
    for cat in ("trunk", "routed_experts", "vision", "mtp"):
        b = cat_bytes.get(cat, 0)
        print(f"  {cat:16s}: {b / (1024**3):7.3f} GiB ({b / 1e9:7.3f} GB)  [{cat_counts.get(cat, 0)} tensors]")
    print(f"  {'TOTAL':16s}: {total_bytes / (1024**3):7.3f} GiB ({total_bytes / 1e9:7.3f} GB)  [{len(all_tensors)} tensors]")

    print("\n=== BY CATEGORY & DTYPE ===")
    for (cat, dtype), b in sorted(cat_dtype_bytes.items()):
        print(f"  {cat:16s} {dtype:10s}: {b / (1024**3):7.3f} GiB ({b / 1e9:7.3f} GB)")

    print("\n=== TRUNK SUBMODULE BREAKDOWN ===")
    for grp, b in sorted(trunk_groups.items(), key=lambda x: -x[1]):
        print(f"  {grp:36s}: {b / (1024**2):8.2f} MiB ({b / (1024**3):6.3f} GiB)")

    print("\n=== SAMPLE TENSORS PER CATEGORY ===")
    for cat in ("trunk", "routed_experts", "vision", "mtp"):
        if sample_names[cat]:
            print(f"  [{cat}]")
            for name, dtype, shape, nbytes in sample_names[cat]:
                print(f"    {name:65s} {dtype:8s} {str(shape):24s} {nbytes / (1024**2):7.2f} MiB")

    if expert_tensors_by_layer:
        print(f"\n=== ROUTED EXPERTS ({len(expert_tensors_by_layer)} MoE layers) ===")
        first_layer = sorted(expert_tensors_by_layer.keys())[0]
        layer_bytes = sum(t[3] for t in expert_tensors_by_layer[first_layer])
        print(f"  First MoE layer ({first_layer}): {len(expert_tensors_by_layer[first_layer])} tensors, {layer_bytes / (1024**3):.4f} GiB")
        for name, dtype, shape, nbytes in expert_tensors_by_layer[first_layer][:10]:
            print(f"    {name:65s} {dtype:8s} {str(shape):24s} {nbytes / (1024**2):7.2f} MiB")

    # Save full tensor manifest for offline reference
    manifest_path = out_dir / "tensor_manifest.json"
    manifest_path.write_text(json.dumps(all_tensors, indent=2), encoding="utf-8")
    print(f"\nSaved full tensor manifest ({len(all_tensors)} tensors) to {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
