#!/usr/bin/env python3
"""Generate a compact, 100% schema-valid 44-block synthetic NemoChonk-Nano model.

Uses exact NemoChonk-Nano dimensions (dim=3072, 44 blocks, 32 GDP, 8 SparseMQA,
4 Dense MLPs, 28 Shortcut MoEs) while aliasing identical-shape layer payloads inside
trunk.bin so the entire synthetic model is ~400 MiB on disk and generates in <1s!
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import struct
import sys

# Reuse exact binary format constants from tools/repack.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import repack as rp


def bf16_bytes(val: float, count: int) -> bytes:
    u = struct.unpack("<I", struct.pack("<f", val))[0]
    h = (u >> 16) & 0xFFFF
    return struct.pack("<H", h) * count


def f32_bytes(val: float, count: int) -> bytes:
    return struct.pack("<f", val) * count


def make_bf16_pattern(n: int, scale: float, seed: int) -> bytes:
    """Fast deterministic small-magnitude BF16 pattern (no overflow across 44 blocks).

    The tile length is prime so matrix rows differ. A length that divides the row width
    makes every token embedding and every logit the same.
    """
    rng = random.Random(seed)
    tile = 65537
    f32 = struct.pack(f"<{tile}f", *(rng.uniform(-scale, scale) for _ in range(tile)))
    tile_b = bytearray(tile * 2)
    tile_b[0::2] = f32[2::4]
    tile_b[1::2] = f32[3::4]
    reps = (n + tile - 1) // tile
    return bytes(tile_b * reps)[: n * 2]


def main() -> int:
    pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_mxfp8 = "--mxfp8" in sys.argv[1:]
    out_dir = Path(pos_args[0]) if len(pos_args) > 0 else Path("build/synth_model")
    vocab_size = int(pos_args[1]) if len(pos_args) > 1 else 8192
    num_disk_experts = int(pos_args[2]) if len(pos_args) > 2 else 64

    params = json.loads((Path(__file__).resolve().parent.parent / "docs" / "params.json").read_text())
    pat = params["hybrid_layer_pattern"]
    moe_map, n_blocks = rp.parse_moe_layer_map(pat)
    D = 3072

    out_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicated payload pool keyed by (tag, dtype, shape) so 44 blocks reuse ~350 MiB total!
    payload = bytearray()
    pool: dict[str, tuple[int, int]] = {}

    def alloc_blob(tag: str, data: bytes) -> tuple[int, int]:
        if tag in pool:
            return pool[tag]
        off = rp.align_up(len(payload), 64)
        if off > len(payload):
            payload.extend(b"\x00" * (off - len(payload)))
        payload.extend(data)
        pool[tag] = (off, len(data))
        return off, len(data)

    entries: list[tuple[str, int, list[int], int, int]] = []

    def add_tensor(name: str, dtype: str, shape: list[int], tag: str, data_fn) -> None:
        if use_mxfp8 and rp.is_mxfp8_candidate(name, dtype, shape):
            fp8_tag = f"{tag}_mxfp8"
            if fp8_tag not in pool:
                raw_bf16 = data_fn()
                off, sz = alloc_blob(fp8_tag, rp.quantize_bf16_to_mxfp8(raw_bf16, shape[0], shape[1]))
            else:
                off, sz = pool[fp8_tag]
            entries.append((name, rp.DTYPE_MAP["F8_E4M3"], shape, off, sz))
            return
        if tag not in pool:
            off, sz = alloc_blob(tag, data_fn())
        else:
            off, sz = pool[tag]
        entries.append((name, rp.DTYPE_MAP[dtype], shape, off, sz))

    # Global tensors
    add_tensor("wide_residual_readout.read_logit", "BF16", [3], "read_logit", lambda: bf16_bytes(0.0, 3))
    add_tensor("norm.weight", "BF16", [D], "ones_3072", lambda: bf16_bytes(1.0, D))
    add_tensor("output.weight", "BF16", [vocab_size, D], f"lm_head_{vocab_size}",
               lambda: make_bf16_pattern(vocab_size * D, 0.01, 101))

    # Walk the 44 blocks matching exact tensor_manifest.json keys
    i = 0
    while i < len(pat):
        ch = pat[i]
        L = i
        has_moe = ch in ("M", "*") and i + 1 < len(pat) and pat[i + 1] == "E"

        if ch == "M":
            add_tensor(f"layers.{L}.attention_connection.reader.read_logit", "BF16", [3], "read_logit", lambda: bf16_bytes(0.0, 3))
            add_tensor(f"layers.{L}.attention_norm.weight", "BF16", [D], "ones_3072", lambda: bf16_bytes(1.0, D))
            add_tensor(f"layers.{L}.attention_connection.writer.discount.retention_logit", "BF16", [3], "ret_logit", lambda: bf16_bytes(3.0, 3))
            add_tensor(f"layers.{L}.attention_connection.writer.write_logit", "BF16", [3], "wrt_logit", lambda: bf16_bytes(0.05, 3))
            add_tensor(f"layers.{L}.attention.wq.weight", "BF16", [3072, D], "m_3072_3072", lambda: make_bf16_pattern(3072 * D, 0.01, 1))
            add_tensor(f"layers.{L}.attention.wk.weight", "BF16", [9216, D], "m_9216_3072", lambda: make_bf16_pattern(9216 * D, 0.01, 2))
            add_tensor(f"layers.{L}.attention.wv.weight", "BF16", [4608, D], "m_4608_3072", lambda: make_bf16_pattern(4608 * D, 0.01, 3))
            add_tensor(f"layers.{L}.attention.wo.weight", "BF16", [D, 1536], "m_3072_1536", lambda: make_bf16_pattern(D * 1536, 0.01, 4))
            add_tensor(f"layers.{L}.attention.wo_gate.weight", "BF16", [1536, D], "m_1536_3072", lambda: make_bf16_pattern(1536 * D, 0.01, 5))
            add_tensor(f"layers.{L}.attention.w_beta.weight", "BF16", [72, D], "m_72_3072", lambda: make_bf16_pattern(72 * D, 0.01, 6))
            add_tensor(f"layers.{L}.attention.w_decay.weight", "BF16", [24, D], "m_24_3072", lambda: make_bf16_pattern(24 * D, 0.01, 7))
            add_tensor(f"layers.{L}.attention.q_conv1d.weight", "BF16", [3072, 4], "c_3072", lambda: make_bf16_pattern(3072 * 4, 0.25, 8))
            add_tensor(f"layers.{L}.attention.k_conv1d.weight", "BF16", [9216, 4], "c_9216", lambda: make_bf16_pattern(9216 * 4, 0.25, 9))
            add_tensor(f"layers.{L}.attention.v_conv1d.weight", "BF16", [4608, 4], "c_4608", lambda: make_bf16_pattern(4608 * 4, 0.25, 10))
            add_tensor(f"layers.{L}.attention.decay.A_log", "BF16", [24], "alog_24", lambda: bf16_bytes(-1.0, 24))
            add_tensor(f"layers.{L}.attention.decay.dt_bias", "BF16", [24], "dt_24", lambda: bf16_bytes(0.0, 24))
            add_tensor(f"layers.{L}.attention.o_norm.weight", "BF16", [1536], "ones_1536", lambda: bf16_bytes(1.0, 1536))
        elif ch == "*":
            add_tensor(f"layers.{L}.attention_connection.reader.read_logit", "BF16", [3], "read_logit", lambda: bf16_bytes(0.0, 3))
            add_tensor(f"layers.{L}.attention_norm.weight", "BF16", [D], "ones_3072", lambda: bf16_bytes(1.0, D))
            add_tensor(f"layers.{L}.attention_connection.writer.discount.retention_logit", "BF16", [3], "ret_logit", lambda: bf16_bytes(3.0, 3))
            add_tensor(f"layers.{L}.attention_connection.writer.write_logit", "BF16", [3], "wrt_logit", lambda: bf16_bytes(0.05, 3))
            add_tensor(f"layers.{L}.attention.wq.weight", "BF16", [4096, D], "m_4096_3072", lambda: make_bf16_pattern(4096 * D, 0.01, 11))
            add_tensor(f"layers.{L}.attention.wk.weight", "BF16", [256, D], "m_256_3072", lambda: make_bf16_pattern(256 * D, 0.01, 12))
            add_tensor(f"layers.{L}.attention.wv.weight", "BF16", [256, D], "m_256_3072_v", lambda: make_bf16_pattern(256 * D, 0.01, 13))
            add_tensor(f"layers.{L}.attention.wo.weight", "BF16", [D, 4096], "m_3072_4096", lambda: make_bf16_pattern(D * 4096, 0.01, 14))
            add_tensor(f"layers.{L}.attention.indexer.q_input_norm.weight", "BF16", [D], "ones_3072", lambda: bf16_bytes(1.0, D))
            add_tensor(f"layers.{L}.attention.indexer.q_input_norm.bias", "BF16", [D], "zeros_3072", lambda: bf16_bytes(0.0, D))
            add_tensor(f"layers.{L}.attention.indexer.wq_b.weight", "BF16", [512, D], "m_512_3072", lambda: make_bf16_pattern(512 * D, 0.01, 15))
            add_tensor(f"layers.{L}.attention.indexer.wk.weight", "BF16", [128, D], "m_128_3072", lambda: make_bf16_pattern(128 * D, 0.01, 16))
            add_tensor(f"layers.{L}.attention.indexer.k_norm.weight", "BF16", [128], "ones_128", lambda: bf16_bytes(1.0, 128))
            add_tensor(f"layers.{L}.attention.indexer.k_norm.bias", "BF16", [128], "zeros_128", lambda: bf16_bytes(0.0, 128))
            add_tensor(f"layers.{L}.attention.indexer.weights_proj.weight", "BF16", [4, D], "m_4_3072", lambda: make_bf16_pattern(4 * D, 0.05, 17))
        elif ch == "-":
            add_tensor(f"layers.{L}.ffn_connection.reader.read_logit", "BF16", [3], "read_logit", lambda: bf16_bytes(0.0, 3))
            add_tensor(f"layers.{L}.ffn_norm.weight", "BF16", [D], "ones_3072", lambda: bf16_bytes(1.0, D))
            add_tensor(f"layers.{L}.ffn_connection.writer.discount.retention_logit", "BF16", [3], "ret_logit", lambda: bf16_bytes(3.0, 3))
            add_tensor(f"layers.{L}.ffn_connection.writer.write_logit", "BF16", [3], "wrt_logit", lambda: bf16_bytes(0.05, 3))
            add_tensor(f"layers.{L}.ffn.ffn.w1.weight", "BF16", [12288, D], "m_12288_3072", lambda: make_bf16_pattern(12288 * D, 0.008, 18))
            add_tensor(f"layers.{L}.ffn.ffn.w2.weight", "BF16", [D, 12288], "m_3072_12288", lambda: make_bf16_pattern(D * 12288, 0.008, 19))

        if has_moe:
            add_tensor(f"layers.{L}.shortcut_moe_reader.read_logit", "BF16", [3], "read_logit", lambda: bf16_bytes(0.0, 3))
            add_tensor(f"layers.{L}.shortcut_moe_pre_norm.weight", "BF16", [D], "ones_3072", lambda: bf16_bytes(1.0, D))
            add_tensor(f"layers.{L}.gate.weight", "BF16", [512, D], "m_512_3072_gate", lambda: make_bf16_pattern(512 * D, 0.02, 20))
            add_tensor(f"layers.{L}.router_biases", "F32", [512], "rbias_512", lambda: f32_bytes(0.0, 512))
            add_tensor(f"layers.{L}.routed_expert_down_proj.weight", "BF16", [768, D], "m_768_3072", lambda: make_bf16_pattern(768 * D, 0.01, 21))
            add_tensor(f"layers.{L}.routed_expert_norm.weight", "BF16", [768], "ones_768", lambda: bf16_bytes(1.0, 768))
            add_tensor(f"layers.{L}.routed_expert_up_proj.weight", "BF16", [D, 768], "m_3072_768", lambda: make_bf16_pattern(D * 768, 0.01, 22))
            add_tensor(f"layers.{L}.ffn_connection.reader.read_logit", "BF16", [3], "read_logit", lambda: bf16_bytes(0.0, 3))
            add_tensor(f"layers.{L}.ffn_norm.weight", "BF16", [D], "ones_3072", lambda: bf16_bytes(1.0, D))
            add_tensor(f"layers.{L}.ffn_connection.writer.discount.retention_logit", "BF16", [3], "ret_logit", lambda: bf16_bytes(3.0, 3))
            add_tensor(f"layers.{L}.ffn_connection.writer.write_logit", "BF16", [3], "wrt_logit", lambda: bf16_bytes(0.05, 3))
            add_tensor(f"layers.{L}.shared_experts.w1.weight", "BF16", [4096, D], "m_4096_3072_sh", lambda: make_bf16_pattern(4096 * D, 0.01, 23))
            add_tensor(f"layers.{L}.shared_experts.w2.weight", "BF16", [D, 4096], "m_3072_4096_sh", lambda: make_bf16_pattern(D * 4096, 0.01, 24))
            i += 2
        else:
            i += 1

    entries.sort(key=lambda x: x[0])
    dir_end = struct.calcsize(rp.TRUNK_HEADER_FMT) + len(entries) * struct.calcsize(rp.TENSOR_ENTRY_FMT)
    payload_offset = rp.align_up(dir_end, rp.PR_PAGE_16K)
    total_payload = rp.align_up(len(payload), 64)

    hdr = struct.pack(
        rp.TRUNK_HEADER_FMT,
        rp.PR_TRUNK_MAGIC, rp.PR_FORMAT_VERSION, len(entries),
        D, vocab_size, len(pat), n_blocks, len(moe_map),
        512, 10, 768, 4096, rp.PR_EXPERT_BYTES, 1 if use_mxfp8 else 0,
        payload_offset, total_payload, pat.encode("utf-8"),
    )
    eb = bytearray()
    for name, dt, sh, off, sz in entries:
        psh = (sh + [0, 0, 0, 0])[:4]
        eb += struct.pack(rp.TENSOR_ENTRY_FMT, name.encode("utf-8"), dt, len(sh),
                          psh[0], psh[1], psh[2], psh[3], off, sz)

    trunk_path = out_dir / "trunk.bin"
    with trunk_path.open("wb") as f:
        f.write(hdr)
        f.write(eb)
        f.seek(payload_offset)
        f.write(payload)
        f.truncate(payload_offset + total_payload)

    # tok_embeddings.bin
    embed_path = out_dir / "tok_embeddings.bin"
    row_bytes = D * 2
    ehdr = struct.pack(rp.EMBED_HEADER_FMT, rp.PR_EMBED_MAGIC, rp.PR_FORMAT_VERSION,
                       rp.DTYPE_MAP["BF16"], vocab_size, D, row_bytes, rp.PR_PAGE_16K)
    with embed_path.open("wb") as f:
        f.write(ehdr)
        f.seek(rp.PR_PAGE_16K)
        f.write(make_bf16_pattern(vocab_size * D, 0.05, 77))

    # experts.bin: valid MXFP4 experts with small 2^-10 scales. Every expert has different
    # codes, so loading the wrong one changes the output.
    experts_path = out_dir / "experts.bin"
    s1_b = bytes([117]) * rp.PR_EXPERT_W1_SCALE_BYTES
    s2_b = bytes([117]) * rp.PR_EXPERT_W2_SCALE_BYTES
    with experts_path.open("wb") as f:
        for e in range(num_disk_experts):
            rng = random.Random(e)
            expert = rng.randbytes(rp.PR_EXPERT_W1_BYTES) + s1_b + rng.randbytes(rp.PR_EXPERT_W2_BYTES) + s2_b
            assert len(expert) == rp.PR_EXPERT_BYTES
            f.write(expert)

    print(
        f"Created synthetic 44-block NemoChonk model in {out_dir}:\n"
        f"  trunk.bin          : {(payload_offset + total_payload) / (1024**2):.1f} MiB ({len(entries)} tensors, 44 blocks)\n"
        f"  tok_embeddings.bin : {(rp.PR_PAGE_16K + vocab_size * row_bytes) / (1024**2):.1f} MiB (vocab={vocab_size})\n"
        f"  experts.bin        : {(num_disk_experts * rp.PR_EXPERT_BYTES) / (1024**2):.1f} MiB ({num_disk_experts} MXFP4 experts)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
