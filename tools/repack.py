#!/usr/bin/env python3
"""Streaming offline repacker for mistralai/NemoChonk-Nano-95B-A7B-Preview.

Converts official Hugging Face safetensors shards (~58.9 GiB) into Poisson Rouge v1 files:
  1. trunk.bin          — PrTrunkHeader + PrTensorEntry[] + 64B-aligned payloads
                          --format native:     exactly as published (7.85 GiB, BF16)
                          --format compressed: the daily one (2.85 GiB, see compressed_dtype)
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
from collections.abc import Iterator
from contextlib import contextmanager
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
    "F4_E2M1_F16": 6,  # 5 was a second 4-bit format, no longer supported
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


def should_skip_tensor(name: str) -> bool:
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
    return name.endswith(".qscale_weight")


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


def parse_mtp_expert_key(name: str) -> tuple[int, str] | None:
    """Parse `mtp_layers.0.experts.<E>.<subkey>` -> (E, subkey), or None."""
    parts = name.split(".")
    if len(parts) == 6 and parts[0] == "mtp_layers" and parts[1] == "0" and parts[2] == "experts":
        expert_id = int(parts[3])
        subkey = f"{parts[4]}.{parts[5]}"
        if subkey in PR_EXPERT_OFFSETS:
            return expert_id, subkey
    return None


def write_all(fd: int, data: bytes, off: int) -> None:
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, off)
        view = view[n:]
        off += n


@contextmanager
def write_header_last(path: Path, header: bytes) -> Iterator[int]:
    """Empty `path`, let the caller write everything after its header, then write the header (and tensor list).

    The engine refuses a file without its header, so an interrupted run can't pass for a complete one.
    No temporary copy: the weights take about 55 GB and can be made again from the download.
    """
    fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
    try:
        yield fd
        os.fsync(fd)
        write_all(fd, header[4:], 4)
        write_all(fd, header[:4], 0)  # the magic number makes it valid
    finally:
        os.close(fd)


def copy_range(src_fd: int, src_off: int, dst_fd: int, dst_off: int, nbytes: int) -> None:
    chunk = 8 * 1024 * 1024  # 8 MiB streaming copy buffer
    done = 0
    while done < nbytes:
        sz = min(chunk, nbytes - done)
        buf = os.pread(src_fd, sz, src_off + done)
        if len(buf) != sz:
            raise OSError(f"Short read at offset {src_off + done}: got {len(buf)}, expected {sz}")
        write_all(dst_fd, buf, dst_off + done)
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


def _e2m1_ties_even_py(val: float) -> int:
    """Exact IEEE round-to-nearest-ties-to-even quantization to 4-bit OCP E2M1 nibble.
    Magnitudes [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
      - even->odd midpoints (0.25, 1.25, 2.50, 5.00) stay at even via strict `>`
      - odd->even midpoints (0.75, 1.75, 3.50)       round to even via `>=`
    """
    sign = 8 if val < 0.0 else 0
    av = -val if val < 0.0 else val
    mag = (
        (1 if av > 0.25 else 0)
        + (1 if av >= 0.75 else 0)
        + (1 if av > 1.25 else 0)
        + (1 if av >= 1.75 else 0)
        + (1 if av > 2.50 else 0)
        + (1 if av >= 3.50 else 0)
        + (1 if av > 5.00 else 0)
    )
    return sign | mag


def quantize_bf16_to_fp4(raw_bf16: bytes, rows: int, cols: int) -> bytes:
    """Direct BF16 -> 4-bit E2M1 with one FP16 scale per 32 weights (4.50 bits per weight).

    The scale with the least squared error, with exact ties-to-even rounding.
    """
    assert cols % 32 == 0, f"FP4 requires cols % 32 == 0, got {cols}"
    n_blocks_row = cols // 32

    try:
        import numpy as np  # type: ignore

        e2m1_lut = np.array(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=np.float32,
        )

        def q_nib_np(scaled: np.ndarray) -> np.ndarray:
            av = np.abs(scaled)
            mag = (
                (av > 0.25).astype(np.uint8)
                + (av >= 0.75).astype(np.uint8)
                + (av > 1.25).astype(np.uint8)
                + (av >= 1.75).astype(np.uint8)
                + (av > 2.50).astype(np.uint8)
                + (av >= 3.50).astype(np.uint8)
                + (av > 5.00).astype(np.uint8)
            )
            sign = np.where(scaled < 0.0, np.uint8(8), np.uint8(0))
            return sign | mag

        w_chunks: list[bytes] = []
        s_chunks: list[bytes] = []
        row_step = 4096
        row_bytes_in = cols * 2
        for r0 in range(0, rows, row_step):
            rn = min(row_step, rows - r0)
            u16 = np.frombuffer(
                raw_bf16, dtype="<u2", count=rn * cols, offset=r0 * row_bytes_in
            ).reshape(rn * n_blocks_row, 32)
            x = (u16.astype(np.uint32) << 16).view(np.float32)
            mx = np.max(np.abs(x), axis=1)
            nz = mx > 0.0

            s = np.where(nz, mx / 6.0, 1.0).astype(np.float32)[:, None]
            for _ in range(4):
                q = e2m1_lut[q_nib_np(x / s)]
                denom = np.sum(q * q, axis=1, keepdims=True)
                s = np.where(denom > 1e-12, np.sum(x * q, axis=1, keepdims=True) / denom, 1.0)
            s_f16 = np.where(nz[:, None], np.clip(s, 6e-8, 65504.0), 0.0).astype("<f2")
            s_use = np.where(s_f16.astype(np.float32) > 1e-12, s_f16.astype(np.float32), 1.0)
            nib = q_nib_np(x / s_use)
            packed = nib[:, 0::2] | (nib[:, 1::2] << np.uint8(4))
            w_chunks.append(np.ascontiguousarray(packed).tobytes())
            s_chunks.append(np.ascontiguousarray(s_f16).tobytes())

        return b"".join(w_chunks) + b"".join(s_chunks)
    except ImportError:
        pass

    # Pure-Python fallback (exact bit-for-bit ties-to-even parity for --self-test without numpy)
    e2m1_py = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    w_out = bytearray(rows * (cols // 2))
    s_out = bytearray(rows * n_blocks_row * 2)
    u16_view = memoryview(raw_bf16).cast("H")
    for r in range(rows):
        row_u16 = r * cols
        for b in range(n_blocks_row):
            base = row_u16 + b * 32
            blk = [struct.unpack("<f", struct.pack("<I", u16_view[base + j] << 16))[0] for j in range(32)]
            max_abs = max(abs(v) for v in blk)
            if max_abs == 0.0:
                nibs = [0] * 32
                s16_b = struct.pack("<e", 0.0)
            else:
                s = max_abs / 6.0
                for _ in range(4):
                    qs = [e2m1_py[_e2m1_ties_even_py(v / s)] for v in blk]
                    den = sum(q * q for q in qs)
                    s = (sum(v * q for v, q in zip(blk, qs)) / den) if den > 1e-12 else 1.0
                s16_b = struct.pack("<e", max(6e-8, min(65504.0, s)))
                s16 = struct.unpack("<e", s16_b)[0]
                inv_s = 1.0 / s16 if s16 > 1e-12 else 1.0
                nibs = [_e2m1_ties_even_py(v * inv_s) for v in blk]
            so = (r * n_blocks_row + b) * 2
            s_out[so : so + 2] = s16_b
            w_base = r * (cols // 2) + b * 16
            for j in range(16):
                w_out[w_base + j] = nibs[2 * j] | (nibs[2 * j + 1] << 4)
    return bytes(w_out) + bytes(s_out)


def compressed_dtype(name: str, dtype: str, shape: list[int], pattern: str) -> str:
    """The format of a tensor in the compressed trunk.

    4-bit: the projections of the GDP layers and the shared and dense MLPs, which take the most memory.
    8-bit: the output layer, the attention layers and the other big matrices. Attention lost too much in 4-bit.
    As published: everything small or sensitive (norms, conv1d, GDP decay/beta, DSA indexer wk/weights_proj,
    the router gates).
    """
    if dtype != "BF16" or len(shape) != 2 or shape[1] % 32 != 0:
        return dtype
    if "conv1d" in name or "norm" in name or name == "tok_embeddings.weight":
        return dtype
    if name.endswith((".w_decay.weight", ".w_beta.weight", ".indexer.wk.weight", ".indexer.weights_proj.weight",
                      ".gate.weight")) or not name.endswith(".weight"):
        return dtype
    if ".shared_experts.w" in name or ".ffn.ffn.w" in name:
        return "F4_E2M1_F16"
    if name.startswith("layers.") and pattern[int(name.split(".")[1])] == "M" and name.endswith(
        (".attention.wq.weight", ".attention.wk.weight", ".attention.wv.weight", ".attention.wo.weight")
    ):
        return "F4_E2M1_F16"
    return "F8_E4M3"


def encode_tensor(raw_bf16: bytes, shape: list[int], out_dtype: str) -> bytes:
    if out_dtype == "F4_E2M1_F16":
        return quantize_bf16_to_fp4(raw_bf16, shape[0], shape[1])
    return quantize_bf16_to_mxfp8(raw_bf16, shape[0], shape[1])


def encoded_bytes(shape: list[int], out_dtype: str) -> int:
    blocks = shape[0] * (shape[1] // 32)
    return blocks * (16 + 2) if out_dtype == "F4_E2M1_F16" else blocks * (32 + 1)


def repack_checkpoint(
    src_dir: Path,
    out_dir: Path,
    *,
    compressed: bool,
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
            if should_skip_tensor(name):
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
    write_jobs: list[tuple[Path, int, int, int, str | None, list[int]]] = []  # a dtype: convert to it
    for name, dtype, shape, shard, abs_off, nbytes in trunk_plan:
        cur_rel_off = align_up(cur_rel_off, 64)
        padded_shape = (shape + [0, 0, 0, 0])[:4]
        out_dtype = compressed_dtype(name, dtype, shape, pattern) if compressed else dtype
        out_nbytes = nbytes if out_dtype == dtype else encoded_bytes(shape, out_dtype)
        entries_bytes += struct.pack(
            TENSOR_ENTRY_FMT,
            name.encode("utf-8"),
            DTYPE_MAP[out_dtype],
            len(shape),
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            cur_rel_off,
            out_nbytes,
        )
        write_jobs.append((shard, abs_off, payload_offset + cur_rel_off, nbytes, None if out_dtype == dtype else out_dtype, shape))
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
        PR_EXPERT_BYTES,
        1 if compressed else 0,
        payload_offset,
        total_payload,
        pattern.encode("utf-8"),
    )

    open_shards: dict[Path, int] = {}
    try:
        for s in shards:
            open_shards[s] = os.open(s, os.O_RDONLY)

        with write_header_last(trunk_path, trunk_hdr + entries_bytes) as tfd:
            os.ftruncate(tfd, payload_offset + total_payload)
            for shard, src_off, dst_off, nbytes, out_dtype, shape in write_jobs:
                if out_dtype:
                    raw_bf16 = os.pread(open_shards[shard], nbytes, src_off)
                    if len(raw_bf16) != nbytes:
                        raise OSError(f"Short read at offset {src_off}: got {len(raw_bf16)}, expected {nbytes}")
                    write_all(tfd, encode_tensor(raw_bf16, shape, out_dtype), dst_off)
                else:
                    copy_range(open_shards[shard], src_off, tfd, dst_off, nbytes)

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
                    write_all(efd, ehdr, 0)
                    os.ftruncate(efd, PR_PAGE_16K + nbytes)
                    copy_range(open_shards[shard], abs_off, efd, PR_PAGE_16K, nbytes)
                    os.fsync(efd)
                finally:
                    os.close(efd)
                embed_bytes = nbytes

            # Pass 4: Write experts.bin (contiguous zero-padding slots)
            experts_written = 0
            if expert_plan:
                max_slot = max(moe_idx * num_experts + eid for moe_idx, eid, *_ in expert_plan)
                efd = os.open(experts_path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
                try:
                    os.ftruncate(efd, (max_slot + 1) * PR_EXPERT_BYTES)
                    for moe_idx, eid, subkey, shard, abs_off, nbytes in expert_plan:
                        sub_off, expected_sz = PR_EXPERT_OFFSETS[subkey]
                        if nbytes != expected_sz:
                            raise ValueError(
                                f"Expert ({moe_idx},{eid}) {subkey} size {nbytes} != expected {expected_sz}"
                            )
                        dst_off = (moe_idx * num_experts + eid) * PR_EXPERT_BYTES + sub_off
                        copy_range(open_shards[shard], abs_off, efd, dst_off, nbytes)
                        experts_written += 1
                    os.fsync(efd)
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


def is_mtp_mxfp8_candidate(name: str, dtype: str, shape: list[int]) -> bool:
    if dtype != "BF16" or len(shape) != 2 or shape[1] % 32 != 0:
        return False
    # Keep router gate and DSA indexer keys/weights in BF16 (matching main trunk policy)
    if name.endswith((".gate.weight", ".indexer.wk.weight", ".indexer.weights_proj.weight")):
        return False
    return True


def repack_mtp(src_dir: Path, out_dir: Path) -> dict[str, int]:
    """Pack NemoChonk's 1-layer depth-3 MTP head into optional sidecar files:
      - mtp_trunk.bin   (PrTrunkHeader + PrTensorEntry[] + 64B-aligned payloads, ~80 MiB MXFP8).
                        It only guesses tokens that the model then checks, so 8-bit never changes the text
      - mtp_experts.bin (512 native MXFP4 experts x 3,342,336 B = 1.594 GiB, zero padding)
    """
    params = json.loads((src_dir / "params.json").read_text(encoding="utf-8"))
    dim = int(params["dim"])
    vocab_size = int(params["vocab_size"])
    moe = params["moe"]
    num_experts = int(moe["num_experts"])
    top_k = int(moe["num_experts_per_tok"])
    latent_dim = int(moe["expert_latent_dim"])
    expert_hidden = int(moe["expert_hidden_dim"])
    expert_stride = PR_EXPERT_BYTES

    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {src_dir}")

    trunk_plan: list[tuple[str, str, list[int], Path, int, int]] = []
    expert_plan: list[tuple[int, str, Path, int, int]] = []

    for shard in shards:
        hdr, data_base = read_safetensors_header(shard)
        for name, info in hdr.items():
            if not name.startswith("mtp_") or name.endswith(".qscale_weight"):
                continue
            s_off, e_off = info["data_offsets"]  # type: ignore[misc]
            nbytes = int(e_off) - int(s_off)
            abs_off = data_base + int(s_off)
            dtype = str(info["dtype"])
            shape = [int(x) for x in info["shape"]]  # type: ignore[union-attr]

            exp = parse_mtp_expert_key(name)
            if exp is not None:
                eid, subkey = exp
                expert_plan.append((eid, subkey, shard, abs_off, nbytes))
                continue
            trunk_plan.append((name, dtype, shape, shard, abs_off, nbytes))

    trunk_plan.sort(key=lambda t: t[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    mtp_trunk_path = out_dir / "mtp_trunk.bin"
    mtp_experts_path = out_dir / "mtp_experts.bin"

    n_trunk = len(trunk_plan)
    table_bytes = struct.calcsize(TRUNK_HEADER_FMT) + n_trunk * struct.calcsize(TENSOR_ENTRY_FMT)
    payload_offset = align_up(table_bytes, PR_PAGE_16K)

    cur_rel = 0
    entries_bytes = bytearray()
    write_jobs: list[tuple[Path, int, int, int, str | None, list[int]]] = []
    for name, dtype, shape, shard, abs_off, nbytes in trunk_plan:
        cur_rel = align_up(cur_rel, 64)
        enc_name = name.encode("utf-8")
        if len(enc_name) >= PR_TRUNK_NAME_MAX:
            raise ValueError(f"MTP tensor name exceeds {PR_TRUNK_NAME_MAX - 1} bytes: {name}")
        padded_shape = (shape + [0, 0, 0, 0])[:4]
        out_dtype = "F8_E4M3" if is_mtp_mxfp8_candidate(name, dtype, shape) else dtype
        out_nbytes = nbytes if out_dtype == dtype else encoded_bytes(shape, out_dtype)
        entries_bytes += struct.pack(
            TENSOR_ENTRY_FMT,
            enc_name,
            DTYPE_MAP[out_dtype],
            len(shape),
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            cur_rel,
            out_nbytes,
        )
        write_jobs.append((shard, abs_off, payload_offset + cur_rel, nbytes, None if out_dtype == dtype else out_dtype, shape))
        cur_rel += out_nbytes

    total_payload = align_up(cur_rel, PR_PAGE_16K)
    trunk_hdr = struct.pack(
        TRUNK_HEADER_FMT,
        PR_TRUNK_MAGIC,
        PR_FORMAT_VERSION,
        n_trunk,
        dim,
        vocab_size,
        1,
        1,
        1,
        num_experts,
        top_k,
        latent_dim,
        expert_hidden,
        expert_stride,
        1,
        payload_offset,
        total_payload,
        b"*E",
    )

    open_shards: dict[Path, int] = {}
    try:
        for s in shards:
            open_shards[s] = os.open(s, os.O_RDONLY)

        with write_header_last(mtp_trunk_path, trunk_hdr + entries_bytes) as tfd:
            os.ftruncate(tfd, payload_offset + total_payload)
            for shard, src_off, dst_off, nbytes, out_dtype, shape in write_jobs:
                if out_dtype:
                    raw_bf16 = os.pread(open_shards[shard], nbytes, src_off)
                    if len(raw_bf16) != nbytes:
                        raise OSError(f"Short read at offset {src_off}: got {len(raw_bf16)}, expected {nbytes}")
                    write_all(tfd, encode_tensor(raw_bf16, shape, out_dtype), dst_off)
                else:
                    copy_range(open_shards[shard], src_off, tfd, dst_off, nbytes)

            experts_written = 0
            if expert_plan:
                max_slot = max(eid for eid, *_ in expert_plan)
                efd = os.open(mtp_experts_path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
                try:
                    os.ftruncate(efd, (max_slot + 1) * expert_stride)
                    for eid, subkey, shard, abs_off, nbytes in expert_plan:
                        sub_off, expected_sz = PR_EXPERT_OFFSETS[subkey]
                        if nbytes != expected_sz:
                            raise ValueError(f"MTP expert {eid} {subkey} size {nbytes} != {expected_sz}")
                        copy_range(open_shards[shard], abs_off, efd, eid * expert_stride + sub_off, nbytes)
                        experts_written += 1
                    os.fsync(efd)
                finally:
                    os.close(efd)
    finally:
        for fd in open_shards.values():
            os.close(fd)

    return {
        "mtp_trunk_tensors": n_trunk,
        "mtp_trunk_payload_bytes": total_payload,
        "mtp_expert_subtensors": experts_written,
    }


VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


def repack_vision(src_dir: Path, out_dir: Path) -> dict[str, int]:
    """Pack Pixtral vision encoder + patch_merger + projector into vision.bin (lossless BF16).

    Reuses the exact PRTK container (PrTrunkHeader + PrTensorEntry[] + 64B-aligned payloads)
    so the engine can stream layer-by-layer on demand with ~130 MiB peak RAM and 0 MiB
    steady-state RAM during text decode.
    """
    params = json.loads((src_dir / "params.json").read_text(encoding="utf-8"))
    vcfg = params.get("vision_encoder")
    if not isinstance(vcfg, dict):
        raise ValueError("params.json does not contain a vision_encoder section")

    v_dim = int(vcfg["hidden_size"])
    lm_dim = int(params["dim"])
    v_layers = int(vcfg["num_hidden_layers"])
    v_heads = int(vcfg["num_attention_heads"])
    patch_size = int(vcfg["patch_size"])
    merge_size = int(vcfg["spatial_merge_size"])
    v_inter = int(vcfg["intermediate_size"])
    max_img = int(vcfg.get("max_image_size", vcfg.get("image_size", 1540)))

    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {src_dir}")

    plan: list[tuple[str, str, list[int], Path, int, int]] = []
    for shard in shards:
        hdr, data_base = read_safetensors_header(shard)
        for name, info in hdr.items():
            if not name.startswith(VISION_PREFIXES) or name.endswith(".qscale_weight"):
                continue
            s_off, e_off = info["data_offsets"]  # type: ignore[misc]
            nbytes = int(e_off) - int(s_off)
            abs_off = data_base + int(s_off)
            dtype = str(info["dtype"])
            shape = [int(x) for x in info["shape"]]  # type: ignore[union-attr]
            plan.append((name, dtype, shape, shard, abs_off, nbytes))

    if not plan:
        raise ValueError(f"No vision tensors found in {src_dir}")
    plan.sort(key=lambda t: t[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    vision_path = out_dir / "vision.bin"

    n_tensors = len(plan)
    table_bytes = struct.calcsize(TRUNK_HEADER_FMT) + n_tensors * struct.calcsize(TENSOR_ENTRY_FMT)
    payload_offset = align_up(table_bytes, PR_PAGE_16K)

    cur_rel = 0
    entries_bytes = bytearray()
    write_jobs: list[tuple[Path, int, int, int]] = []
    for name, dtype, shape, shard, abs_off, nbytes in plan:
        cur_rel = align_up(cur_rel, 64)
        enc_name = name.encode("utf-8")
        if len(enc_name) >= PR_TRUNK_NAME_MAX:
            raise ValueError(f"Vision tensor name exceeds {PR_TRUNK_NAME_MAX - 1} bytes: {name}")
        padded_shape = (shape + [0, 0, 0, 0])[:4]
        entries_bytes += struct.pack(
            TENSOR_ENTRY_FMT,
            enc_name,
            DTYPE_MAP[dtype],
            len(shape),
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            cur_rel,
            nbytes,
        )
        write_jobs.append((shard, abs_off, payload_offset + cur_rel, nbytes))
        cur_rel += nbytes

    total_payload = align_up(cur_rel, PR_PAGE_16K)
    vision_hdr = struct.pack(
        TRUNK_HEADER_FMT,
        PR_TRUNK_MAGIC,
        PR_FORMAT_VERSION,
        n_tensors,
        v_dim,
        lm_dim,
        v_layers,
        v_layers,
        0,
        v_heads,
        patch_size,
        merge_size,
        v_inter,
        max_img,
        0,
        payload_offset,
        total_payload,
        b"pixtral-v1",
    )

    open_shards: dict[Path, int] = {}
    try:
        for s in shards:
            open_shards[s] = os.open(s, os.O_RDONLY)
        with write_header_last(vision_path, vision_hdr + entries_bytes) as vfd:
            os.ftruncate(vfd, payload_offset + total_payload)
            for shard, src_off, dst_off, nbytes in write_jobs:
                copy_range(open_shards[shard], src_off, vfd, dst_off, nbytes)
    finally:
        for fd in open_shards.values():
            os.close(fd)

    return {
        "vision_tensors": n_tensors,
        "vision_payload_bytes": total_payload,
        "vision_layers": v_layers,
        "vision_dim": v_dim,
        "lm_dim": lm_dim,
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

        stats = repack_checkpoint(src, out, compressed=False)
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

        # The same with a few big matrices, in both formats
        bf16_sample = b"".join(
            struct.pack("<H", (struct.unpack("<I", struct.pack("<f", ((i % 17) - 8) * 0.25))[0] >> 16) & 0xFFFF)
            for i in range(4 * 64)
        )
        sample_names = ["layers.0.attention.wo_gate.weight", "layers.0.attention.wq.weight", "layers.1.ffn.ffn.w1.weight",
                        "layers.5.gate.weight"]
        for k in sample_names:
            tensors[k] = ("BF16", [4, 64], bf16_sample)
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

        q4 = quantize_bf16_to_fp4(bf16_sample, 4, 64)
        q8 = quantize_bf16_to_mxfp8(bf16_sample, 4, 64)
        assert len(q4) == 4 * 32 + 4 * 2 * 2 and len(q8) == 4 * 64 + 4 * 2
        for compressed, expected in (
            (False, [("BF16", bf16_sample)] * 4),
            (True, [("F8_E4M3", q8), ("F4_E2M1_F16", q4), ("F4_E2M1_F16", q4), ("BF16", bf16_sample)]),
        ):
            out_dir = Path(tmp) / f"out_{compressed}"
            assert repack_checkpoint(src, out_dir, compressed=compressed)["trunk_tensors"] == 5
            tb = (out_dir / "trunk.bin").read_bytes()
            th = struct.unpack_from(TRUNK_HEADER_FMT, tb, 0)
            assert th[13] == int(compressed)
            for n, (dt, data) in enumerate(expected):
                e = struct.unpack_from(TENSOR_ENTRY_FMT, tb, struct.calcsize(TRUNK_HEADER_FMT) + n * struct.calcsize(TENSOR_ENTRY_FMT))
                assert e[0].rstrip(b"\x00") == sample_names[n].encode() and e[1] == DTYPE_MAP[dt], e
                assert tb[th[14] + e[7] : th[14] + e[7] + e[8]] == data, sample_names[n]

        assert should_skip_tensor("mtp_linear.weight")
        assert should_skip_tensor("mtp_norm.weight")
        pattern = params["hybrid_layer_pattern"]
        assert pattern[0] == "M" and pattern[5] == "*"
        for name, shape, dt in (
            ("output.weight", [262144, 3072], "F8_E4M3"),
            ("layers.5.attention.wq.weight", [4096, 3072], "F8_E4M3"),
            ("layers.5.attention.indexer.wq_b.weight", [512, 3072], "F8_E4M3"),
            ("layers.5.attention.indexer.wk.weight", [128, 3072], "BF16"),
            ("layers.5.attention.indexer.weights_proj.weight", [4, 3072], "BF16"),
            ("layers.0.attention.w_decay.weight", [24, 3072], "BF16"),
            ("layers.0.attention.w_beta.weight", [72, 3072], "BF16"),
        ):
            assert compressed_dtype(name, "BF16", shape, pattern) == dt, name

        # Verify exact ties-to-even E2M1 midpoint rounding at all 7 midpoints (matches IEEE + NumPy)
        expected_mid = [(0.25, 0), (0.75, 2), (1.25, 2), (1.75, 4), (2.50, 4), (3.50, 6), (5.00, 6)]
        for v, exp_mag in expected_mid:
            assert _e2m1_ties_even_py(v) == exp_mag, (v, _e2m1_ties_even_py(v), exp_mag)
            assert _e2m1_ties_even_py(-v) == (8 | exp_mag), (-v, _e2m1_ties_even_py(-v))

        # Verify optional MTP sidecar repacking (mtp_trunk.bin MXFP8 + mtp_experts.bin native MXFP4)
        mtp_tensors: dict[str, tuple[str, list[int], bytes]] = {
            "mtp_norm_h.weight": ("BF16", [16], b"\x33\x44" * 16),
            "mtp_linear.weight": ("BF16", [4, 64], bf16_sample),
            "mtp_layers.0.gate.weight": ("BF16", [4, 64], bf16_sample),
            "mtp_layers.0.experts.0.w1.weight": ("U8", [4096, 384], b"\xC1" * PR_EXPERT_W1_BYTES),
            "mtp_layers.0.experts.0.w1.weight_scale": ("U8", [4096, 24], b"\x7D" * PR_EXPERT_W1_SCALE_BYTES),
            "mtp_layers.0.experts.0.w2.weight": ("U8", [768, 2048], b"\xD2" * PR_EXPERT_W2_BYTES),
            "mtp_layers.0.experts.0.w2.weight_scale": ("U8", [768, 128], b"\x7E" * PR_EXPERT_W2_SCALE_BYTES),
        }
        src_mtp = Path(tmp) / "hf_mtp"
        out_mtp = Path(tmp) / "out_mtp"
        src_mtp.mkdir()
        (src_mtp / "params.json").write_text(json.dumps(params), encoding="utf-8")
        mhdr_d: dict[str, dict[str, object]] = {}
        mblob = bytearray()
        for k, (dt, sh, data) in mtp_tensors.items():
            o0 = len(mblob)
            mblob += data
            mhdr_d[k] = {"dtype": dt, "shape": sh, "data_offsets": [o0, len(mblob)]}
        mhdr_b = json.dumps(mhdr_d).encode("utf-8")
        with (src_mtp / "consolidated-00001-of-00001.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(mhdr_b)))
            f.write(mhdr_b)
            f.write(mblob)
        mstats = repack_mtp(src_mtp, out_mtp)
        assert mstats["mtp_trunk_tensors"] == 3 and mstats["mtp_expert_subtensors"] == 4, mstats
        mt_bytes = (out_mtp / "mtp_trunk.bin").read_bytes()
        me_bytes = (out_mtp / "mtp_experts.bin").read_bytes()
        assert len(me_bytes) == PR_EXPERT_BYTES and me_bytes[:PR_EXPERT_W1_BYTES] == b"\xC1" * PR_EXPERT_W1_BYTES
        # Sorted entries: mtp_layers.0.gate.weight (BF16), mtp_linear.weight (F8_E4M3), mtp_norm_h.weight (BF16)
        hdr_sz = struct.calcsize(TRUNK_HEADER_FMT)
        ent_sz = struct.calcsize(TENSOR_ENTRY_FMT)
        me0 = struct.unpack_from(TENSOR_ENTRY_FMT, mt_bytes, hdr_sz)
        me1 = struct.unpack_from(TENSOR_ENTRY_FMT, mt_bytes, hdr_sz + ent_sz)
        assert me0[0].rstrip(b"\x00") == b"mtp_layers.0.gate.weight" and me0[1] == DTYPE_MAP["BF16"]
        assert me1[0].rstrip(b"\x00") == b"mtp_linear.weight" and me1[1] == DTYPE_MAP["F8_E4M3"]

        # Verify optional Pixtral vision.bin repacking
        vparams = dict(params)
        vparams["vision_encoder"] = {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "max_image_size": 1540,
        }
        src_vis = Path(tmp) / "hf_vis"
        out_vis = Path(tmp) / "out_vis"
        src_vis.mkdir()
        (src_vis / "params.json").write_text(json.dumps(vparams), encoding="utf-8")
        vis_tensors = {
            "vision_encoder.ln_pre.weight": ("BF16", [16], b"\x80\x3f" * 16),
            "pre_mm_projector_norm.weight": ("BF16", [16], b"\x80\x3f" * 16),
            "patch_merger.merging_layer.weight": ("BF16", [16, 64], b"\x00\x3f" * 1024),
            "vision_language_adapter.w_in.weight": ("BF16", [32, 16], b"\x00\x3f" * 512),
        }
        vhdr_d: dict[str, dict[str, object]] = {}
        vblob = bytearray()
        for k, (dt, sh, data) in vis_tensors.items():
            o0 = len(vblob)
            vblob += data
            vhdr_d[k] = {"dtype": dt, "shape": sh, "data_offsets": [o0, len(vblob)]}
        vhdr_b = json.dumps(vhdr_d).encode("utf-8")
        with (src_vis / "consolidated-00001-of-00001.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(vhdr_b)))
            f.write(vhdr_b)
            f.write(vblob)
        vstats = repack_vision(src_vis, out_vis)
        assert vstats["vision_tensors"] == 4 and vstats["vision_dim"] == 16, vstats
        vb = (out_vis / "vision.bin").read_bytes()
        vh_u = struct.unpack_from(TRUNK_HEADER_FMT, vb, 0)
        assert vh_u[0] == PR_TRUNK_MAGIC and vh_u[2] == 4 and vh_u[3] == 16 and vh_u[9] == 14 and vh_u[10] == 2

        # Interrupted at any write, over files from an earlier run: the engine must not take them for complete
        write = globals()["write_all"]
        for convert, name in (
            (lambda: repack_checkpoint(src, out, compressed=True), "trunk.bin"),
            (lambda: repack_mtp(src_mtp, out_mtp), "mtp_trunk.bin"),
            (lambda: repack_vision(src_vis, out_vis), "vision.bin"),
        ):
            convert()
            path = (out_vis if name == "vision.bin" else out_mtp if name == "mtp_trunk.bin" else out) / name
            complete = path.read_bytes()
            stop_at = 0
            while True:
                left = stop_at

                def stopping_write(fd: int, data: bytes, off: int) -> None:
                    nonlocal left
                    if left == 0:
                        raise KeyboardInterrupt
                    left -= 1
                    write(fd, data, off)

                globals()["write_all"] = stopping_write
                try:
                    convert()
                    break
                except KeyboardInterrupt:
                    assert path.read_bytes()[:4] in (b"", bytes(4)), f"{name} looks complete after {stop_at} writes"
                finally:
                    globals()["write_all"] = write
                stop_at += 1
            assert stop_at >= 5 and path.read_bytes() == complete, (name, stop_at)

        print("[PASS] repack.py self-test: PrTrunkHeader (152B), PrTensorEntry (120B), PrEmbedHeader (32B), experts.bin + MTP + vision.bin sidecars OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Repack NemoChonk-Nano HF safetensors for Poisson Rouge")
    ap.add_argument("--src", type=Path, help="Directory with params.json and consolidated-*.safetensors")
    ap.add_argument("--out", type=Path, help="Output directory for trunk.bin, tok_embeddings.bin, experts.bin")
    ap.add_argument("--format", choices=("native", "compressed"),
                    help="Trunk: native (7.85 GiB, as published) or compressed (2.85 GiB)")
    ap.add_argument("--mtp-only", action="store_true",
                    help="Pack only optional MTP sidecars (mtp_trunk.bin + mtp_experts.bin)")
    ap.add_argument("--vision-only", action="store_true",
                    help="Pack only optional Pixtral vision sidecar (vision.bin, lossless BF16)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic round-trip self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.src or not args.out:
        ap.error("--src and --out are required unless --self-test is set")

    if args.mtp_only:
        stats = repack_mtp(args.src, args.out)
        print(json.dumps(stats, indent=2))
        return 0

    if args.vision_only:
        stats = repack_vision(args.src, args.out)
        print(json.dumps(stats, indent=2))
        return 0

    if not args.format:
        ap.error("--format native or --format compressed is required")
    stats = repack_checkpoint(args.src, args.out, compressed=args.format == "compressed")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
