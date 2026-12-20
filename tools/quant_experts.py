#!/usr/bin/env python3
"""Offline sub-4-bit Lloyd-Max quantizer for NemoChonk-Nano routed experts (`experts.bin` -> `experts_q.bin`).

Converts native OCP MXFP4 (4.25 bpw, 3.1875 MiB/expert) directly into one of three
exact 16 KiB-aligned, zero-padding bit-planar FP16-scale formats (PEXQ v1):
  - Format A (`Q3+Q3`, 3.5 bpw): 2,752,512 B (2.625 MiB = 168x16K),  96 slots/chunk (252 MiB), 36.75 GiB full
  - Format B (`Q2+Q3`, 3.0 bpw): 2,359,296 B (2.250 MiB = 144x16K), 112 slots/chunk (252 MiB), 31.50 GiB full
  - Format C (`Q2+Q2`, 2.5 bpw): 1,966,080 B (1.875 MiB = 120x16K), 136 slots/chunk (255 MiB), 26.25 GiB full

Bit-planar packing matches `shaders/nemochonk_kernels.metal:unpack16_q_row` bit-for-bit:
  - Q2: [rows, nb, 2] <u4 (u0=bits[0..15], u1=bits[16..31]) + [rows, nb] <f2 FP16 scales
  - Q3: [rows, nb, 3] <u4 (u0=lo2[0..15], u1=lo2[16..31], u2=hi1[0..31]) + [rows, nb] <f2 FP16 scales

Supports partial-layer pilots (e.g. `--layers 0,1,13,14,26,27`) AND full 28-layer repacks (`--layers all`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

# Exact constants matching include/shared_types.h & include/model_format.h
PR_EXPERTS_Q_MAGIC = 0x51584550  # "PEXQ"
PR_FORMAT_VERSION = 1
PR_PAGE_16K = 16384
PR_NUM_MOE_LAYERS = 28
PR_EXPERTS_PER_LAYER = 512

PR_EXPERT_W1_BYTES = 1572864
PR_EXPERT_W1_SCALE_BYTES = 98304
PR_EXPERT_W2_BYTES = 1572864
PR_EXPERT_W2_SCALE_BYTES = 98304
PR_EXPERT_BYTES = 3342336

PR_EXP_MAT_MXFP4 = 0
PR_EXP_MAT_Q3 = 1
PR_EXP_MAT_Q2 = 2
PR_EXP_MXFP4_MAT_BYTES = PR_EXPERT_W2_BYTES + PR_EXPERT_W2_SCALE_BYTES  # 1,671,168 B (102 x 16K)
PR_EXP_Q3_MAT_BYTES = 1376256
PR_EXP_Q2_MAT_BYTES = 983040

# Exact OCP MXFP4 E2M1 LUT & unit-Gaussian Lloyd-Max codebooks matching nemochonk_kernels.metal
E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
K_Q3 = np.array([-2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152], dtype=np.float32)
K_Q2 = np.array([-1.510, -0.453, 0.453, 1.510], dtype=np.float32)
MIDS_Q3 = 0.5 * (K_Q3[:-1] + K_Q3[1:])
MIDS_Q2 = 0.5 * (K_Q2[:-1] + K_Q2[1:])

# Precomputed UE8M0 -> float32 LUT (0 -> 0.0f, 1..254 -> 2^(e - 127), 255 -> NaN/unused)
UE8M0_LUT = np.zeros(256, dtype=np.float32)
UE8M0_LUT[1:255] = np.ldexp(np.ones(254, dtype=np.float32), np.arange(1, 255, dtype=np.int32) - 127)

# Bit-shift vectors for vectorized bit-planar packing
SHIFTS_2B = (2 * np.arange(16, dtype=np.uint32))[None, None, :]
SHIFTS_1B = np.arange(32, dtype=np.uint32)[None, None, :]

FORMATS: dict[str, tuple[int, int, int, int]] = {
    # name -> (w1_fmt, w2_fmt, expert_bytes, slots_per_chunk)
    "A": (PR_EXP_MAT_Q3, PR_EXP_MAT_Q3, 2 * PR_EXP_Q3_MAT_BYTES, 96),
    "B": (PR_EXP_MAT_Q2, PR_EXP_MAT_Q3, PR_EXP_Q2_MAT_BYTES + PR_EXP_Q3_MAT_BYTES, 112),
    "C": (PR_EXP_MAT_Q2, PR_EXP_MAT_Q2, 2 * PR_EXP_Q2_MAT_BYTES, 136),
    "D": (PR_EXP_MAT_Q2, PR_EXP_MAT_MXFP4, PR_EXP_Q2_MAT_BYTES + PR_EXP_MXFP4_MAT_BYTES, 100),
    "E": (PR_EXP_MAT_Q3, PR_EXP_MAT_MXFP4, PR_EXP_Q3_MAT_BYTES + PR_EXP_MXFP4_MAT_BYTES, 88),
}


def dequant_mxfp4_matrix(w_bytes: np.ndarray, s_bytes: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Dequantize native MXFP4 [rows, cols/2] u8 + [rows, cols/32] UE8M0 -> float32 [rows, nb, 32]."""
    nb = cols // 32
    w_u8 = w_bytes.reshape(rows, nb, 16)
    lo = E2M1_LUT[w_u8 & 0x0F]
    hi = E2M1_LUT[w_u8 >> 4]
    w = np.empty((rows, nb, 32), dtype=np.float32)
    w[:, :, 0::2] = lo
    w[:, :, 1::2] = hi
    sc = UE8M0_LUT[s_bytes.reshape(rows, nb)][:, :, None]
    w *= sc
    return w


def quantize_pack_matrix(
    w_blk: np.ndarray, mat_fmt: int, iters: int = 4
) -> tuple[bytes, float, float]:
    """Alternating least-squares Lloyd-Max quantization (Q3 or Q2) + bit-planar packing.

    Returns (packed_bytes, signal_energy, error_energy) for exact SNR tracking.
    """
    rows, nb, _ = w_blk.shape
    is_q2 = mat_fmt == PR_EXP_MAT_Q2
    cb = K_Q2 if is_q2 else K_Q3
    mids = MIDS_Q2 if is_q2 else MIDS_Q3

    # Initialize scale from block RMS (= exact Gaussian sigma for unit-variance Lloyd-Max centroids)
    sig_e = float(np.sum(w_blk.astype(np.float64) ** 2))
    rms = np.sqrt(np.mean(w_blk * w_blk, axis=2))
    nonzero = rms > 0.0
    s = np.where(nonzero, rms, np.float32(1.0))

    # Alternating least-squares refinement (4 passes)
    q = np.zeros((rows, nb, 32), dtype=np.uint8)
    for _ in range(iters):
        inv_s = np.where(nonzero, 1.0 / np.maximum(s, np.float32(1e-12)), np.float32(0.0))
        wn = w_blk * inv_s[:, :, None]
        if is_q2:
            q = (
                (wn >= mids[0]).astype(np.uint8)
                + (wn >= mids[1]).astype(np.uint8)
                + (wn >= mids[2]).astype(np.uint8)
            )
        else:
            # Vectorized threshold count in 0..7 (much faster than searchsorted on 3D arrays!)
            q = (
                (wn >= mids[0]).astype(np.uint8)
                + (wn >= mids[1]).astype(np.uint8)
                + (wn >= mids[2]).astype(np.uint8)
                + (wn >= mids[3]).astype(np.uint8)
                + (wn >= mids[4]).astype(np.uint8)
                + (wn >= mids[5]).astype(np.uint8)
                + (wn >= mids[6]).astype(np.uint8)
            )
        c = cb[q]
        num = np.sum(w_blk * c, axis=2)
        den = np.sum(c * c, axis=2)
        s = np.where(nonzero & (den > 0.0), np.maximum(num / np.maximum(den, np.float32(1e-12)), np.float32(0.0)), np.float32(0.0))

    # Round scales to exact stored FP16, then perform one final optimal code assignment against s_f16!
    s_f16 = s.astype(np.float16)
    s_rt = s_f16.astype(np.float32)
    nz_rt = s_rt > 0.0
    inv_s = np.where(nz_rt, 1.0 / np.maximum(s_rt, np.float32(1e-12)), np.float32(0.0))
    wn = w_blk * inv_s[:, :, None]
    if is_q2:
        q = (
            (wn >= mids[0]).astype(np.uint8)
            + (wn >= mids[1]).astype(np.uint8)
            + (wn >= mids[2]).astype(np.uint8)
        )
    else:
        q = (
            (wn >= mids[0]).astype(np.uint8)
            + (wn >= mids[1]).astype(np.uint8)
            + (wn >= mids[2]).astype(np.uint8)
            + (wn >= mids[3]).astype(np.uint8)
            + (wn >= mids[4]).astype(np.uint8)
            + (wn >= mids[5]).astype(np.uint8)
            + (wn >= mids[6]).astype(np.uint8)
        )

    recon = cb[q] * s_rt[:, :, None]
    err_e = float(np.sum((w_blk.astype(np.float64) - recon.astype(np.float64)) ** 2))

    # Bit-planar packing matching shaders/nemochonk_kernels.metal:unpack16_q_row
    q32 = q.astype(np.uint32)
    u0 = np.bitwise_or.reduce((q32[:, :, :16] & np.uint32(3)) << SHIFTS_2B, axis=2)
    u1 = np.bitwise_or.reduce((q32[:, :, 16:] & np.uint32(3)) << SHIFTS_2B, axis=2)
    if is_q2:
        words = np.stack((u0, u1), axis=2).astype("<u4")
    else:
        u2 = np.bitwise_or.reduce(((q32 >> np.uint32(2)) & np.uint32(1)) << SHIFTS_1B, axis=2)
        words = np.stack((u0, u1, u2), axis=2).astype("<u4")

    out = words.tobytes() + s_f16.astype("<f2").tobytes()
    expected = PR_EXP_Q2_MAT_BYTES if is_q2 else PR_EXP_Q3_MAT_BYTES
    assert len(out) == expected, f"Expected {expected} bytes, got {len(out)}"
    return out, sig_e, err_e


def unpack_verify_matrix(blob: bytes, rows: int, cols: int, mat_fmt: int) -> np.ndarray:
    """Reference unpack matching Metal's unpack16_q_row bit-for-bit (used by --self-test)."""
    nb = cols // 32
    is_q2 = mat_fmt == PR_EXP_MAT_Q2
    w_per_blk = 2 if is_q2 else 3
    w_bytes = rows * nb * w_per_blk * 4
    words = np.frombuffer(blob[:w_bytes], dtype="<u4").reshape(rows, nb, w_per_blk)
    scales = np.frombuffer(blob[w_bytes:], dtype="<f2").reshape(rows, nb).astype(np.float32)
    cb = K_Q2 if is_q2 else K_Q3

    out = np.empty((rows, nb, 32), dtype=np.float32)
    for half in range(2):
        lo = words[:, :, half]
        hi = (words[:, :, 2] >> np.uint32(half * 16)) if not is_q2 else None
        for i in range(16):
            idx = (lo >> np.uint32(2 * i)) & np.uint32(3)
            if hi is not None:
                idx = idx | (((hi >> np.uint32(i)) & np.uint32(1)) << np.uint32(2))
            out[:, :, half * 16 + i] = scales * cb[idx]
    return out


def pack_header(w1_fmt: int, w2_fmt: int, expert_bytes: int, slots_per_chunk: int, layers: list[int]) -> bytes:
    layer_mask = 0
    layer_to_slot = [-1] * PR_NUM_MOE_LAYERS
    for slot_idx, lid in enumerate(sorted(layers)):
        assert 0 <= lid < PR_NUM_MOE_LAYERS
        layer_mask |= 1 << lid
        layer_to_slot[lid] = slot_idx
    hdr = struct.pack(
        "<8I28bI",
        PR_EXPERTS_Q_MAGIC,
        PR_FORMAT_VERSION,
        w1_fmt,
        w2_fmt,
        expert_bytes,
        slots_per_chunk,
        layer_mask,
        len(layers),
        *layer_to_slot,
        0,
    )
    assert len(hdr) == 64
    return hdr + b"\x00" * (PR_PAGE_16K - len(hdr))


def quantize_one_expert(raw_expert: bytes, w1_fmt: int, w2_fmt: int) -> tuple[bytes, float, float, float, float]:
    buf = np.frombuffer(raw_expert, dtype=np.uint8)
    off = 0
    w1_u8 = buf[off : off + PR_EXPERT_W1_BYTES]
    off += PR_EXPERT_W1_BYTES
    w1_sc = buf[off : off + PR_EXPERT_W1_SCALE_BYTES]
    off += PR_EXPERT_W1_SCALE_BYTES
    w2_off = off

    w1 = dequant_mxfp4_matrix(w1_u8, w1_sc, 4096, 768)
    q1, s1, e1 = quantize_pack_matrix(w1, w1_fmt)

    if w2_fmt == PR_EXP_MAT_MXFP4:
        # Preserve native MXFP4 W2 + UE8M0 scales verbatim (zero re-quantization error!)
        q2 = raw_expert[w2_off : w2_off + PR_EXP_MXFP4_MAT_BYTES]
        assert len(q2) == PR_EXP_MXFP4_MAT_BYTES
        s2, e2 = 1.0, 0.0
    else:
        w2_u8 = buf[w2_off : w2_off + PR_EXPERT_W2_BYTES]
        w2_sc = buf[w2_off + PR_EXPERT_W2_BYTES : w2_off + PR_EXP_MXFP4_MAT_BYTES]
        w2 = dequant_mxfp4_matrix(w2_u8, w2_sc, 768, 4096)
        q2, s2, e2 = quantize_pack_matrix(w2, w2_fmt)
    return q1 + q2, s1, e1, s2, e2


def self_test() -> None:
    rng = np.random.default_rng(42)
    # Test Q3 & Q2 pack/unpack bit-exactness on full W1/W2 dimensions (or scaled check + exact byte sizes)
    w1_ref = rng.standard_normal((4096, 24, 32)).astype(np.float32) * 0.04
    w1_ref[0, 0, :] = 0.0  # zero block edge case
    for fmt, name in ((PR_EXP_MAT_Q3, "Q3"), (PR_EXP_MAT_Q2, "Q2")):
        blob, sig_e, err_e = quantize_pack_matrix(w1_ref, fmt)
        snr = 10.0 * math.log10(sig_e / max(err_e, 1e-30))
        rt = unpack_verify_matrix(blob, 4096, 768, fmt)
        # Reconstruct error from unpacked buffer must match quantizer's internal error bit-for-bit!
        err_rt = float(np.sum((w1_ref.astype(np.float64) - rt.astype(np.float64)) ** 2))
        assert abs(err_rt - err_e) / max(err_e, 1e-12) < 1e-6, f"{name} mismatch: {err_rt} vs {err_e}"
        assert np.all(rt[0, 0, :] == 0.0), f"{name} zero block failed"
        assert (fmt == PR_EXP_MAT_Q3 and snr > 13.5) or (fmt == PR_EXP_MAT_Q2 and snr > 8.5), f"{name} SNR too low: {snr}"

    hdr = pack_header(PR_EXP_MAT_Q2, PR_EXP_MAT_Q3, FORMATS["B"][2], FORMATS["B"][3], [0, 1, 13, 14, 26, 27])
    assert len(hdr) == PR_PAGE_16K
    fields = struct.unpack("<8I28bI", hdr[:64])
    assert fields[0] == PR_EXPERTS_Q_MAGIC and fields[6] == 0x0C006003 and fields[7] == 6
    assert fields[8 + 0] == 0 and fields[8 + 13] == 2 and fields[8 + 27] == 5 and fields[8 + 2] == -1
    print("[PASS] quant_experts.py self-test: PEXQ header (64B/16K), Q3 & Q2 bit-planar pack/unpack parity OK")


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantize NemoChonk MXFP4 experts.bin -> sub-4-bit PEXQ file")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--input", type=Path, help="Path to native MXFP4 experts.bin")
    ap.add_argument("--output", type=Path, help="Output PEXQ file path")
    ap.add_argument("--format", choices=["A", "B", "C", "D", "E"], default="A",
                    help="A=Q3+Q3, B=Q2+Q3, C=Q2+Q2, D=Q2+MXFP4, E=Q3+MXFP4")
    ap.add_argument("--layers", type=str, default="0,1,13,14,26,27", help="Comma-separated MoE layer IDs or 'all'")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is set")

    if args.layers.strip().lower() == "all":
        layers = list(range(PR_NUM_MOE_LAYERS))
    else:
        layers = sorted({int(x.strip()) for x in args.layers.split(",") if x.strip()})
    w1_fmt, w2_fmt, exp_bytes, slots_per_chunk = FORMATS[args.format]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(args.output.suffix + ".tmp")

    total_exp = len(layers) * PR_EXPERTS_PER_LAYER
    t0 = time.perf_counter()
    fmt_name = {PR_EXP_MAT_MXFP4: "MXFP4", PR_EXP_MAT_Q3: "Q3", PR_EXP_MAT_Q2: "Q2"}
    print(
        f"[quant_experts] Format {args.format} (w1={fmt_name[w1_fmt]}, w2={fmt_name[w2_fmt]}) "
        f"| {len(layers)} layers ({total_exp} experts, {exp_bytes / (1024*1024):.3f} MiB/exp, {slots_per_chunk}/chunk) "
        f"| out={total_exp * exp_bytes / (1024**3):.2f} GiB | workers={args.workers}",
        flush=True,
    )

    tot_s1 = tot_e1 = tot_s2 = tot_e2 = 0.0
    done = 0
    batch_size = 32  # keep peak RAM bounded (~250 MiB across workers)

    with args.input.open("rb") as fin, tmp_out.open("wb") as fout:
        fout.write(pack_header(w1_fmt, w2_fmt, exp_bytes, slots_per_chunk, layers))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for li, lid in enumerate(layers):
                l_s1 = l_e1 = l_s2 = l_e2 = 0.0
                for e0 in range(0, PR_EXPERTS_PER_LAYER, batch_size):
                    n_b = min(batch_size, PR_EXPERTS_PER_LAYER - e0)
                    fin.seek((lid * PR_EXPERTS_PER_LAYER + e0) * PR_EXPERT_BYTES)
                    raw_chunk = fin.read(n_b * PR_EXPERT_BYTES)
                    assert len(raw_chunk) == n_b * PR_EXPERT_BYTES
                    slices = [raw_chunk[i * PR_EXPERT_BYTES : (i + 1) * PR_EXPERT_BYTES] for i in range(n_b)]
                    futs = [pool.submit(quantize_one_expert, sl, w1_fmt, w2_fmt) for sl in slices]
                    for fut in futs:
                        qbytes, s1, e1, s2, e2 = fut.result()
                        fout.write(qbytes)
                        l_s1 += s1
                        l_e1 += e1
                        l_s2 += s2
                        l_e2 += e2
                    done += n_b
                tot_s1 += l_s1
                tot_e1 += l_e1
                tot_s2 += l_s2
                tot_e2 += l_e2
                el = time.perf_counter() - t0
                snr1 = 10.0 * math.log10(l_s1 / max(l_e1, 1e-30))
                snr2 = 10.0 * math.log10(l_s2 / max(l_e2, 1e-30))
                eta = el * (total_exp - done) / max(1, done)
                print(
                    f"  layer {lid:2d} ({li+1:2d}/{len(layers):2d}) | W1 SNR={snr1:5.2f} dB, W2 SNR={snr2:5.2f} dB "
                    f"| {done}/{total_exp} ({el:5.1f}s, ETA {eta:5.1f}s)",
                    flush=True,
                )

    tmp_out.replace(args.output)
    el = time.perf_counter() - t0
    g_snr1 = 10.0 * math.log10(tot_s1 / max(tot_e1, 1e-30))
    g_snr2 = 10.0 * math.log10(tot_s2 / max(tot_e2, 1e-30))
    print(
        f"[quant_experts] DONE -> {args.output} ({args.output.stat().st_size / (1024**3):.2f} GiB) "
        f"in {el:.1f}s | overall W1={g_snr1:.2f} dB, W2={g_snr2:.2f} dB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
