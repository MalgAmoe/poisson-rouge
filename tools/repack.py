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
            "mtp_",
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


def quantize_bf16_to_mxfp8(raw_bf16: bytes, rows: int, cols: int) -> bytes:
    """Quantize a 2D BF16 matrix [rows, cols] (cols % 32 == 0) to OCP MXFP8:
      [0 .. rows*cols)             : U8 FP8 E4M3FN weights
      [rows*cols .. +rows*cols/32) : U8 UE8M0 block-32 scales (2^(e - 127))
    Uses fast vectorized NumPy when available, with an exact pure-Python fallback.
    """
    import math

    assert cols % 32 == 0, f"MXFP8 requires cols % 32 == 0, got {cols}"
    n_blocks_row = cols // 32

    try:
        import numpy as np  # type: ignore

        u16 = np.frombuffer(raw_bf16, dtype="<u2").reshape(rows, n_blocks_row, 32)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        max_abs = np.max(np.abs(f32), axis=2)  # [rows, n_blocks_row]

        # UE8M0 power-of-two scale: ceil(log2(max_abs / 448.0)) + 127
        nz = max_abs > 0.0
        e_u8 = np.full(max_abs.shape, 127, dtype=np.uint8)
        if np.any(nz):
            e_unb = np.ceil(np.log2(max_abs[nz] / 448.0)).astype(np.int32)
            e_u8[nz] = np.clip(e_unb + 127, 1, 254).astype(np.uint8)

        # inv_sc = 2^(127 - e_u8) = ((254 - e_u8) << 23) as float32
        inv_sc = ((254 - e_u8.astype(np.uint32)) << 23).view(np.float32)
        scaled = f32 * inv_sc[:, :, None]

        # Vectorized FP8 E4M3FN encoding matching scalar f32_to_fp8
        sign = np.where(scaled < 0.0, np.uint8(0x80), np.uint8(0))
        av = np.abs(scaled)

        out = np.zeros(av.shape, dtype=np.uint8)
        # Subnormal region: av < 1/64
        sub_mask = (av >= (1.0 / 1024.0)) & (av < (1.0 / 64.0))
        if np.any(sub_mask):
            m_sub = np.minimum(np.rint(av[sub_mask] * 512.0).astype(np.int32), 7)
            out[sub_mask] = m_sub.astype(np.uint8)

        # Normal region: 1/64 <= av < 448.0
        norm_mask = (av >= (1.0 / 64.0)) & (av < 448.0)
        if np.any(norm_mask):
            mant, exp = np.frexp(av[norm_mask])
            e_unb = exp.astype(np.int32) - 1
            frac = mant * 2.0 - 1.0
            m3 = np.rint(frac * 8.0).astype(np.int32)
            carry = m3 == 8
            m3 = np.where(carry, 0, m3)
            e_unb = np.where(carry, e_unb + 1, e_unb)
            e4 = e_unb + 7
            # Clamp max normal (e4==15, m3==7 -> 0x7E)
            hi = (e4 > 15) | ((e4 == 15) & (m3 >= 7))
            code = np.where(hi, 0x7E, (e4 << 3) | m3)
            out[norm_mask] = code.astype(np.uint8)

        # Saturated region: av >= 448.0
        out[av >= 448.0] = 0x7E
        out |= sign
        return out.tobytes() + e_u8.tobytes()
    except ImportError:
        pass

    def f32_to_fp8(v: float) -> int:
        sign = 0x80 if v < 0.0 else 0
        av = -v if v < 0.0 else v
        if av == 0.0:
            return sign
        if av >= 448.0:
            return sign | 0x7E
        if av < (1.0 / 512.0) * 0.5:
            return sign
        if av < (1.0 / 64.0):
            m = int(round(av * 512.0))
            return sign | min(m, 7)
        mant, exp = math.frexp(av)  # av = mant * 2^exp, mant in [0.5, 1.0)
        e_unb = exp - 1
        frac = mant * 2.0 - 1.0
        m3 = int(round(frac * 8.0))
        if m3 == 8:
            m3 = 0
            e_unb += 1
        e4 = e_unb + 7
        if e4 <= 0:
            m = int(round(av * 512.0))
            return sign | min(m, 7)
        if e4 >= 15:
            if m3 >= 7:
                return sign | 0x7E
            return sign | (15 << 3) | m3
        return sign | (e4 << 3) | m3

    # Pure-Python fallback
    w_out = bytearray(rows * cols)
    s_out = bytearray(rows * n_blocks_row)
    u16_view = memoryview(raw_bf16).cast("H")

    for r in range(rows):
        row_u16 = r * cols
        for b in range(n_blocks_row):
            base = row_u16 + b * 32
            blk = [struct.unpack("<f", struct.pack("<I", u16_view[base + j] << 16))[0] for j in range(32)]
            max_abs = max(abs(x) for x in blk)
            if max_abs == 0.0:
                s_out[r * n_blocks_row + b] = 127
                continue
            e_unb = math.ceil(math.log2(max_abs / 448.0))
            e_u8 = max(1, min(254, e_unb + 127))
            inv_sc = math.ldexp(1.0, 127 - e_u8)
            s_out[r * n_blocks_row + b] = e_u8
            for j in range(32):
                w_out[base + j] = f32_to_fp8(blk[j] * inv_sc)

    return bytes(w_out) + bytes(s_out)


def is_mxfp8_candidate(name: str, dtype: str, shape: list[int]) -> bool:
    """Heavy 2D trunk weight matrices safe for local RTN MXFP8 quantization.

    Preserves BF16 for upstream-unquantized / precision-sensitive tensors:
    lm_head (output.weight), embeddings, 1D norms/conv1d, GDP decay/beta gates,
    DSA indexer wk/weights_proj, and MoE router gates.
    """
    if dtype != "BF16" or len(shape) != 2 or shape[1] % 32 != 0:
        return False
    if name in ("output.weight", "tok_embeddings.weight"):
        return False
    if "conv1d" in name or "norm" in name:
        return False
    if name.endswith(
        (
            ".w_decay.weight",
            ".w_beta.weight",
            ".indexer.wk.weight",
            ".indexer.weights_proj.weight",
            ".gate.weight",
        )
    ):
        return False
    return name.endswith(".weight")


def repack_checkpoint(
    src_dir: Path,
    out_dir: Path,
    *,
    keep_qscale: bool = False,
    trunk_dtype: str = "bf16",
    trunk_only: bool = False,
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
    use_mxfp8 = (trunk_dtype == "mxfp8")
    n_trunk = len(trunk_plan)
    dir_end = struct.calcsize(TRUNK_HEADER_FMT) + n_trunk * struct.calcsize(TENSOR_ENTRY_FMT)
    payload_offset = align_up(dir_end, PR_PAGE_16K)

    entries_bytes = bytearray()
    cur_rel_off = 0
    write_jobs: list[tuple[Path, int, int, int, bool, list[int]]] = []
    for name, dtype, shape, shard, abs_off, nbytes in trunk_plan:
        cur_rel_off = align_up(cur_rel_off, 64)
        padded_shape = (shape + [0, 0, 0, 0])[:4]
        quant_this = use_mxfp8 and is_mxfp8_candidate(name, dtype, shape)
        out_dtype_code = DTYPE_MAP["F8_E4M3"] if quant_this else DTYPE_MAP[dtype]
        out_nbytes = (shape[0] * shape[1] + shape[0] * (shape[1] // 32)) if quant_this else nbytes
        entries_bytes += struct.pack(
            TENSOR_ENTRY_FMT,
            name.encode("utf-8"),
            out_dtype_code,
            len(shape),
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            cur_rel_off,
            out_nbytes,
        )
        write_jobs.append((shard, abs_off, payload_offset + cur_rel_off, nbytes, quant_this, shape))
        cur_rel_off += out_nbytes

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
        1 if use_mxfp8 else 0,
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
            for shard, src_off, dst_off, nbytes, quant_this, shape in write_jobs:
                if quant_this:
                    raw_bf16 = os.pread(open_shards[shard], nbytes, src_off)
                    qbytes = quantize_bf16_to_mxfp8(raw_bf16, shape[0], shape[1])
                    os.pwrite(tfd, qbytes, dst_off)
                else:
                    copy_range(open_shards[shard], src_off, tfd, dst_off, nbytes)
        finally:
            os.close(tfd)

        # Pass 3: Write tok_embeddings.bin (if present and not trunk_only)
        embed_bytes = 0
        if not trunk_only and embed_plan is not None:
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
        if not trunk_only and expert_plan:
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

        # Also verify full --trunk-dtype mxfp8 repack pipeline end-to-end
        bf16_sample = b"".join(
            struct.pack("<H", (struct.unpack("<I", struct.pack("<f", ((i % 17) - 8) * 0.25))[0] >> 16) & 0xFFFF)
            for i in range(4 * 64)
        )
        tensors["layers.1.ffn.ffn.w1.weight"] = ("BF16", [4, 64], bf16_sample)
        hdr2: dict[str, dict[str, object]] = {}
        blob2 = bytearray()
        for k, (dt, sh, data) in tensors.items():
            o0 = len(blob2)
            blob2 += data
            hdr2[k] = {"dtype": dt, "shape": sh, "data_offsets": [o0, len(blob2)]}
        hdr2_bytes = json.dumps(hdr2).encode("utf-8")
        with (src / "consolidated-00001-of-00001.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(hdr2_bytes)))
            f.write(hdr2_bytes)
            f.write(blob2)

        out_fp8 = Path(tmp) / "out_fp8"
        stats_fp8 = repack_checkpoint(src, out_fp8, trunk_dtype="mxfp8")
        assert stats_fp8["trunk_tensors"] == 2, stats_fp8
        t8 = (out_fp8 / "trunk.bin").read_bytes()
        u8_hdr = struct.unpack_from(TRUNK_HEADER_FMT, t8, 0)
        assert u8_hdr[13] == 1  # trunk_quant_mode == 1 (MXFP8)
        # First sorted entry is layers.1.ffn.ffn.w1.weight -> FP8_E4M3 (4), 4*64 + 4*2 = 264 bytes
        e0 = struct.unpack_from(TENSOR_ENTRY_FMT, t8, struct.calcsize(TRUNK_HEADER_FMT))
        assert e0[0].rstrip(b"\x00") == b"layers.1.ffn.ffn.w1.weight"
        assert e0[1] == DTYPE_MAP["F8_E4M3"] and e0[8] == 4 * 64 + 4 * 2

        # Verify skip rules (all mtp_*) and upstream-aligned MXFP8 exclusion rules
        assert should_skip_tensor("mtp_linear.weight", False)
        assert should_skip_tensor("mtp_norm.weight", False)
        assert not is_mxfp8_candidate("output.weight", "BF16", [262144, 3072])
        assert not is_mxfp8_candidate("layers.0.attention.w_decay.weight", "BF16", [24, 3072])
        assert not is_mxfp8_candidate("layers.0.attention.w_beta.weight", "BF16", [72, 3072])
        assert not is_mxfp8_candidate("layers.3.attention.indexer.wk.weight", "BF16", [128, 3072])
        assert not is_mxfp8_candidate("layers.3.attention.indexer.weights_proj.weight", "BF16", [4, 3072])
        assert not is_mxfp8_candidate("layers.1.gate.weight", "BF16", [512, 3072])
        assert is_mxfp8_candidate("layers.0.attention.wo_gate.weight", "BF16", [1536, 3072])
        assert is_mxfp8_candidate("layers.1.ffn.ffn.w1.weight", "BF16", [4096, 3072])

        print("[PASS] repack.py self-test: PrTrunkHeader (152B), PrTensorEntry (120B), PrEmbedHeader (32B), experts.bin (3,342,336B exact), BF16 + MXFP8 policy OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Repack NemoChonk-Nano HF safetensors for Poisson Rouge")
    ap.add_argument("--src", type=Path, help="Directory with params.json and consolidated-*.safetensors")
    ap.add_argument("--out", type=Path, help="Output directory for trunk.bin, tok_embeddings.bin, experts.bin")
    ap.add_argument("--trunk-dtype", choices=("bf16", "mxfp8"), default="bf16",
                    help="Trunk 2D matrix precision: bf16 (~7.95 GiB lossless) or mxfp8 (~4.8 GiB)")
    ap.add_argument("--trunk-only", action="store_true",
                    help="Write only trunk.bin (skip tok_embeddings.bin and experts.bin)")
    ap.add_argument("--keep-qscale", action="store_true", help="Keep F32 qscale_weight sidecars in trunk.bin")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic round-trip self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.src or not args.out:
        ap.error("--src and --out are required unless --self-test is set")

    stats = repack_checkpoint(
        args.src, args.out, keep_qscale=args.keep_qscale, trunk_dtype=args.trunk_dtype,
        trunk_only=args.trunk_only,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
