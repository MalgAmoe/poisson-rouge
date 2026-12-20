#!/usr/bin/env python3
"""Streaming offline repacker for mistralai/NemoChonk-Nano-95B-A7B-Preview.

Converts official Hugging Face safetensors shards (~58.9 GiB) into Poisson Rouge v1 files:
  1. trunk.bin          — PrTrunkHeader + PrTensorEntry[] + 64B-aligned payloads (~7.95 GiB BF16)
  2. tok_embeddings.bin — PrEmbedHeader (16 KiB padded) + BF16 [262144, 3072] (1.500 GiB)
  3. experts.bin        — Contiguous 14,336 x 3,342,336 B (44.625 GiB, 0 padding, MXFP4 native)

Properties:
  - Streams directly from safetensors shards using low RAM (~32 MiB working buffer).
  - Strips Pixtral vision encoder + patch_merger and depth-3 MTP head.
  - Respects the qscale_weight trap: BF16 trunk weights are ALREADY in real units;
    qscale_weight is NEVER multiplied into BF16 weights.
  - Run with `--self-test` to verify exact binary layout round-trip without 60 GB weights.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

# Must match include/shared_types.h and include/model_format.h exactly!
PR_TRUNK_MAGIC = 0x4B545250  # "PRTK"
PR_EMBED_MAGIC = 0x4D455250  # "PREM"
PR_FORMAT_VERSION = 1
PR_TRUNK_NAME_MAX = 80
PR_PAGE_16K = 16384

PR_EXPERT_W1_BYTES = 1572864
PR_EXPERT_W1_SCALE_BYTES = 98304
PR_EXPERT_W2_BYTES = 1572864
PR_EXPERT_W2_SCALE_BYTES = 98304
PR_EXPERT_BYTES = 3342336

PR_EXPERT_OFFSETS = {
    "w1.weight": (0, PR_EXPERT_W1_BYTES),
    "w1.weight_scale": (PR_EXPERT_W1_BYTES, PR_EXPERT_W1_SCALE_BYTES),
    "w2.weight": (PR_EXPERT_W1_BYTES + PR_EXPERT_W1_SCALE_BYTES, PR_EXPERT_W2_BYTES),
    "w2.weight_scale": (
        PR_EXPERT_W1_BYTES + PR_EXPERT_W1_SCALE_BYTES + PR_EXPERT_W2_BYTES,
        PR_EXPERT_W2_SCALE_BYTES,
    ),
}

DTYPE_MAP = {
    "F32": 0,
    "BF16": 1,
    "F16": 2,
    "U8": 3,
    "F8_E4M3": 4,
}

# Struct formats matching C11 layout in include/model_format.h
# PrTrunkHeader (152 bytes): 14 x uint32 + 2 x uint64 + 80s
TRUNK_HEADER_FMT = "<14I2Q80s"
assert struct.calcsize(TRUNK_HEADER_FMT) == 152

# PrTensorEntry (120 bytes): 80s + 6 x uint32 + 2 x uint64
TENSOR_ENTRY_FMT = "<80s6I2Q"
assert struct.calcsize(TENSOR_ENTRY_FMT) == 120

# PrEmbedHeader (32 bytes): 6 x uint32 + 1 x uint64
EMBED_HEADER_FMT = "<6IQ"
assert struct.calcsize(EMBED_HEADER_FMT) == 32


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def parse_moe_layer_map(hybrid_pattern: str) -> tuple[dict[int, int], int]:
    """Map checkpoint `layers.<ckpt_idx>` -> moe_idx (0..27) and total block count (44).

    In NemoChonk's Megatron naming, each 'E' in hybrid_layer_pattern fuses into the
    immediately preceding mixer ('*' or 'M') under that mixer's sublayer index!
    """
    moe_map: dict[int, int] = {}
    moe_ord = 0
    blocks = 0
    i = 0
    n = len(hybrid_pattern)
    while i < n:
        ch = hybrid_pattern[i]
        if ch in ("M", "*") and i + 1 < n and hybrid_pattern[i + 1] == "E":
            moe_map[i] = moe_ord
            moe_ord += 1
            blocks += 1
            i += 2
        else:
            blocks += 1
            i += 1
    return moe_map, blocks


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, object]], int]:
    with path.open("rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        hdr.pop("__metadata__", None)
        return hdr, 8 + hdr_len


def should_skip_tensor(name: str, keep_qscale: bool) -> bool:
    if name.startswith(
        (
            "vision_encoder.",
            "vision_language_adapter.",
            "mm_projector.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "mtp_layers.",
        )
    ):
        return True
    if not keep_qscale and name.endswith(".qscale_weight"):
        return True
    return False


def parse_expert_key(name: str) -> tuple[int, int, str] | None:
    """Parse `layers.<L>.experts.<E>.<subkey>` -> (L, E, subkey), or None."""
    parts = name.split(".")
    if len(parts) == 6 and parts[0] == "layers" and parts[2] == "experts":
        layer_idx = int(parts[1])
        expert_id = int(parts[3])
        subkey = f"{parts[4]}.{parts[5]}"
        if subkey in PR_EXPERT_OFFSETS:
            return layer_idx, expert_id, subkey
    return None


def copy_range(src_fd: int, src_off: int, dst_fd: int, dst_off: int, nbytes: int) -> None:
    chunk = 8 * 1024 * 1024  # 8 MiB streaming copy buffer
    done = 0
    while done < nbytes:
        sz = min(chunk, nbytes - done)
        buf = os.pread(src_fd, sz, src_off + done)
        if len(buf) != sz:
            raise OSError(f"Short read at offset {src_off + done}: got {len(buf)}, expected {sz}")
        written = 0
        while written < sz:
            n = os.pwrite(dst_fd, buf[written:], dst_off + done + written)
            written += n
        done += sz


def repack_checkpoint(
    src_dir: Path,
    out_dir: Path,
    *,
    keep_qscale: bool = False,
    expert_stride: int = PR_EXPERT_BYTES,
) -> dict[str, int]:
    params_path = src_dir / "params.json"
    if not params_path.exists():
        raise FileNotFoundError(f"Missing {params_path}")
    params = json.loads(params_path.read_text(encoding="utf-8"))

    pattern = params["hybrid_layer_pattern"]
    moe_map, n_blocks = parse_moe_layer_map(pattern)
    num_experts = int(params["moe"]["num_experts"])
    top_k = int(params["moe"]["num_experts_per_tok"])
    latent_dim = int(params["moe"]["expert_latent_dim"])
    expert_hidden = int(params["moe"]["expert_hidden_dim"])
    dim = int(params["dim"])
    vocab_size = int(params["vocab_size"])

    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {src_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    trunk_path = out_dir / "trunk.bin"
    embed_path = out_dir / "tok_embeddings.bin"
    experts_path = out_dir / "experts.bin"

    # Pass 1: Read headers of all shards to build trunk directory & locate embeddings/experts
    trunk_plan: list[tuple[str, str, list[int], Path, int, int]] = []
    embed_plan: tuple[str, list[int], Path, int, int] | None = None
    expert_plan: list[tuple[int, int, str, Path, int, int]] = []

    skipped = 0
    for shard in shards:
        hdr, data_base = read_safetensors_header(shard)
        for name, info in sorted(hdr.items()):
            if should_skip_tensor(name, keep_qscale=keep_qscale):
                skipped += 1
                continue
            dtype = str(info["dtype"])
            shape = [int(x) for x in info["shape"]]  # type: ignore[union-attr]
            off0, off1 = info["data_offsets"]  # type: ignore[misc]
            nbytes = int(off1) - int(off0)
            abs_off = data_base + int(off0)

            if name == "tok_embeddings.weight":
                embed_plan = (dtype, shape, shard, abs_off, nbytes)
                continue

            exp = parse_expert_key(name)
            if exp is not None:
                layer_idx, expert_id, subkey = exp
                if layer_idx not in moe_map:
                    raise ValueError(f"Unexpected MoE layer index {layer_idx} in key '{name}'")
                expert_plan.append((moe_map[layer_idx], expert_id, subkey, shard, abs_off, nbytes))
                continue

            if len(name.encode("utf-8")) >= PR_TRUNK_NAME_MAX:
                raise ValueError(f"Tensor name exceeds {PR_TRUNK_NAME_MAX - 1} bytes: {name}")
            trunk_plan.append((name, dtype, shape, shard, abs_off, nbytes))

    trunk_plan.sort(key=lambda x: x[0])

    # Pass 2: Write trunk.bin
    n_trunk = len(trunk_plan)
    dir_end = struct.calcsize(TRUNK_HEADER_FMT) + n_trunk * struct.calcsize(TENSOR_ENTRY_FMT)
    payload_offset = align_up(dir_end, PR_PAGE_16K)

    entries_bytes = bytearray()
    cur_rel_off = 0
    write_jobs: list[tuple[Path, int, int, int]] = []
    for name, dtype, shape, shard, abs_off, nbytes in trunk_plan:
        cur_rel_off = align_up(cur_rel_off, 64)
        padded_shape = (shape + [0, 0, 0, 0])[:4]
        entries_bytes += struct.pack(
            TENSOR_ENTRY_FMT,
            name.encode("utf-8"),
            DTYPE_MAP[dtype],
            len(shape),
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            cur_rel_off,
            nbytes,
        )
        write_jobs.append((shard, abs_off, payload_offset + cur_rel_off, nbytes))
        cur_rel_off += nbytes

    total_payload = align_up(cur_rel_off, 64)
    trunk_hdr = struct.pack(
        TRUNK_HEADER_FMT,
        PR_TRUNK_MAGIC,
        PR_FORMAT_VERSION,
        n_trunk,
        dim,
        vocab_size,
        len(pattern),
        n_blocks,
        len(moe_map),
        num_experts,
        top_k,
        latent_dim,
        expert_hidden,
        expert_stride,
        0,  # official BF16
        payload_offset,
        total_payload,
        pattern.encode("utf-8"),
    )

    open_shards: dict[Path, int] = {}
    try:
        for s in shards:
            open_shards[s] = os.open(s, os.O_RDONLY)

        tfd = os.open(trunk_path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
        try:
            os.pwrite(tfd, trunk_hdr, 0)
            os.pwrite(tfd, bytes(entries_bytes), len(trunk_hdr))
            os.ftruncate(tfd, payload_offset + total_payload)
            for shard, src_off, dst_off, nbytes in write_jobs:
                copy_range(open_shards[shard], src_off, tfd, dst_off, nbytes)
        finally:
            os.close(tfd)

        # Pass 3: Write tok_embeddings.bin (if present)
        embed_bytes = 0
        if embed_plan is not None:
            dtype, shape, shard, abs_off, nbytes = embed_plan
            row_bytes = shape[1] * (2 if dtype in ("BF16", "F16") else 4)
            ehdr = struct.pack(
                EMBED_HEADER_FMT,
                PR_EMBED_MAGIC,
                PR_FORMAT_VERSION,
                DTYPE_MAP[dtype],
                shape[0],
                shape[1],
                row_bytes,
                PR_PAGE_16K,
            )
            efd = os.open(embed_path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
            try:
                os.pwrite(efd, ehdr, 0)
                os.ftruncate(efd, PR_PAGE_16K + nbytes)
                copy_range(open_shards[shard], abs_off, efd, PR_PAGE_16K, nbytes)
            finally:
                os.close(efd)
            embed_bytes = nbytes

        # Pass 4: Write experts.bin (contiguous zero-padding slots)
        experts_written = 0
        if expert_plan:
            max_slot = max(moe_idx * num_experts + eid for moe_idx, eid, *_ in expert_plan)
            efd = os.open(experts_path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
            try:
                os.ftruncate(efd, (max_slot + 1) * expert_stride)
                for moe_idx, eid, subkey, shard, abs_off, nbytes in expert_plan:
                    sub_off, expected_sz = PR_EXPERT_OFFSETS[subkey]
                    if nbytes != expected_sz:
                        raise ValueError(
                            f"Expert ({moe_idx},{eid}) {subkey} size {nbytes} != expected {expected_sz}"
                        )
                    dst_off = (moe_idx * num_experts + eid) * expert_stride + sub_off
                    copy_range(open_shards[shard], abs_off, efd, dst_off, nbytes)
                    experts_written += 1
            finally:
                os.close(efd)
    finally:
        for fd in open_shards.values():
            os.close(fd)

    return {
        "trunk_tensors": n_trunk,
        "trunk_payload_bytes": total_payload,
        "embed_bytes": embed_bytes,
        "expert_subtensors": experts_written,
        "skipped_tensors": skipped,
    }


def run_self_test() -> int:
    """Create a tiny synthetic HF shard, repack it, and verify exact binary round-trip."""
    params_src = Path(__file__).resolve().parent.parent / "docs" / "params.json"
    params = json.loads(params_src.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="pr_repack_test_") as tmp:
        src = Path(tmp) / "hf"
        out = Path(tmp) / "out"
        src.mkdir()
        (src / "params.json").write_text(json.dumps(params), encoding="utf-8")

        # Synthetic tensors: 1 trunk tensor, 1 qscale (must be skipped), 1 vision (skipped),
        # 1 mtp (skipped), mini tok_embeddings, and 1 complete routed expert (layer 5, expert 0).
        tensors: dict[str, tuple[str, list[int], bytes]] = {
            "norm.weight": ("BF16", [3072], bytes([0x3C, 0x3F] * 3072)),
            "layers.1.ffn.ffn.w1.qscale_weight": ("F32", [4], b"\x00\x00\x80\x3f" * 4),
            "vision_encoder.ln_pre.weight": ("BF16", [16], b"\x11\x22" * 16),
            "mtp_layers.0.norm.weight": ("BF16", [16], b"\x33\x44" * 16),
            "tok_embeddings.weight": ("BF16", [8, 3072], bytes((i & 0xFF) for i in range(8 * 3072 * 2))),
            "layers.5.experts.0.w1.weight": ("U8", [4096, 384], b"\xA1" * PR_EXPERT_W1_BYTES),
            "layers.5.experts.0.w1.weight_scale": ("U8", [4096, 24], b"\x7B" * PR_EXPERT_W1_SCALE_BYTES),
            "layers.5.experts.0.w2.weight": ("U8", [768, 2048], b"\xB2" * PR_EXPERT_W2_BYTES),
            "layers.5.experts.0.w2.weight_scale": ("U8", [768, 128], b"\x7C" * PR_EXPERT_W2_SCALE_BYTES),
        }

        hdr: dict[str, dict[str, object]] = {}
        blob = bytearray()
        for k, (dt, sh, data) in tensors.items():
            o0 = len(blob)
            blob += data
            hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [o0, len(blob)]}
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        with (src / "consolidated-00001-of-00001.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.write(blob)

        stats = repack_checkpoint(src, out)
        assert stats["trunk_tensors"] == 1, stats
        assert stats["skipped_tensors"] == 3, stats
        assert stats["expert_subtensors"] == 4, stats

        # Verify trunk.bin binary layout
        tbytes = (out / "trunk.bin").read_bytes()
        unpacked = struct.unpack_from(TRUNK_HEADER_FMT, tbytes, 0)
        assert unpacked[0] == PR_TRUNK_MAGIC
        assert unpacked[2] == 1  # n_tensors
        assert unpacked[6] == 44  # n_blocks
        assert unpacked[7] == 28  # n_moe_layers
        payload_off = unpacked[14]
        assert payload_off % PR_PAGE_16K == 0
        e_name, e_dt, e_ndim, s0, _, _, _, rel_off, nbytes = struct.unpack_from(
            TENSOR_ENTRY_FMT, tbytes, struct.calcsize(TRUNK_HEADER_FMT)
        )
        assert e_name.rstrip(b"\x00") == b"norm.weight"
        assert e_dt == DTYPE_MAP["BF16"] and e_ndim == 1 and s0 == 3072
        assert tbytes[payload_off + rel_off : payload_off + rel_off + nbytes] == tensors["norm.weight"][2]

        # Verify tok_embeddings.bin row read
        ebytes = (out / "tok_embeddings.bin").read_bytes()
        emagic, _, _, ev, ed, erow, eoff = struct.unpack_from(EMBED_HEADER_FMT, ebytes, 0)
        assert emagic == PR_EMBED_MAGIC and ev == 8 and ed == 3072 and erow == 6144 and eoff == PR_PAGE_16K
        assert ebytes[eoff + 5 * erow : eoff + 6 * erow] == tensors["tok_embeddings.weight"][2][5 * erow : 6 * erow]

        # Verify experts.bin exact slot 0 layout (0 padding!)
        xbytes = (out / "experts.bin").read_bytes()
        assert len(xbytes) == PR_EXPERT_BYTES
        assert xbytes[0:PR_EXPERT_W1_BYTES] == b"\xA1" * PR_EXPERT_W1_BYTES
        off_s1 = PR_EXPERT_W1_BYTES
        assert xbytes[off_s1 : off_s1 + PR_EXPERT_W1_SCALE_BYTES] == b"\x7B" * PR_EXPERT_W1_SCALE_BYTES
        off_w2 = off_s1 + PR_EXPERT_W1_SCALE_BYTES
        assert xbytes[off_w2 : off_w2 + PR_EXPERT_W2_BYTES] == b"\xB2" * PR_EXPERT_W2_BYTES
        off_s2 = off_w2 + PR_EXPERT_W2_BYTES
        assert xbytes[off_s2 : off_s2 + PR_EXPERT_W2_SCALE_BYTES] == b"\x7C" * PR_EXPERT_W2_SCALE_BYTES

        print("[PASS] repack.py self-test: PrTrunkHeader (152B), PrTensorEntry (120B), PrEmbedHeader (32B), experts.bin (3,342,336B exact)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Repack NemoChonk-Nano HF safetensors for Poisson Rouge")
    ap.add_argument("--src", type=Path, help="Directory with params.json and consolidated-*.safetensors")
    ap.add_argument("--out", type=Path, help="Output directory for trunk.bin, tok_embeddings.bin, experts.bin")
    ap.add_argument("--keep-qscale", action="store_true", help="Keep F32 qscale_weight sidecars in trunk.bin")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic round-trip self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.src or not args.out:
        ap.error("--src and --out are required unless --self-test is set")

    stats = repack_checkpoint(args.src, args.out, keep_qscale=args.keep_qscale)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
