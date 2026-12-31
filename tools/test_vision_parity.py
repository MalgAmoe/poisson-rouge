#!/usr/bin/env python3
"""Exact numerical parity test for native Metal Pixtral vision encoder (src/vision.m).

1. Generates a deterministic 2-layer synthetic vision.bin (v_dim=64, lm_dim=96,
   n_heads=2, head_dim=32, inter_dim=128, patch_size=14, merge_size=2) and a
   deterministic 56x56 RGB image (4x4 patches -> 2x2 merged tokens).
2. Runs an independent pure-Python reference implementation of the exact Pixtral
   + Mistral3PatchMerger (channel-outer F.unfold) + GELU-tanh adapter forward pass.
3. Invokes `build/test_vision rgb` on Metal GPU and asserts max abs error < 1e-4
   and cosine similarity > 0.999999.
4. If weights/repacked-fp4-trunk/vision.bin and a test PNG exist, also runs a
   real 30-layer 1.6B Pixtral forward pass to verify finite outputs & latency.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

TRUNK_HEADER_FMT = "<14I2Q80s"
TENSOR_ENTRY_FMT = "<80s6I2Q"
PR_TRUNK_MAGIC = 0x4B545250
PR_PAGE_16K = 16384


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return (u >> 16) & 0xFFFF


def bf16_u16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b << 16))[0]


def make_bf16_tensor(rows: int, cols: int, seed: int, scale: float) -> tuple[list[list[float]], bytes]:
    """Deterministic pseudo-random BF16 matrix returned both as exact BF16-rounded floats and bytes."""
    mat: list[list[float]] = []
    raw = bytearray()
    s = seed & 0xFFFFFFFF
    for r in range(rows):
        row: list[float] = []
        for c in range(cols):
            s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
            v = (((s >> 8) & 0xFFFF) / 32768.0 - 1.0) * scale
            b = f32_to_bf16_u16(v)
            raw += struct.pack("<H", b)
            row.append(bf16_u16_to_f32(b))
        mat.append(row)
    return mat, bytes(raw)


def make_bf16_vec(n: int, seed: int) -> tuple[list[float], bytes]:
    m, b = make_bf16_tensor(1, n, seed, 0.3)
    vec = [1.0 + v for v in m[0]]
    # Re-round through BF16
    raw = bytearray()
    out = []
    for v in vec:
        u = f32_to_bf16_u16(v)
        raw += struct.pack("<H", u)
        out.append(bf16_u16_to_f32(u))
    return out, bytes(raw)


def matmul_t(A: list[list[float]], W: list[list[float]]) -> list[list[float]]:
    """A[M, K] @ W[N, K]^T -> C[M, N]."""
    N = len(W)
    out: list[list[float]] = []
    for row in A:
        crow = [0.0] * N
        for n in range(N):
            wn = W[n]
            acc = 0.0
            for k in range(len(row)):
                acc += row[k] * wn[k]
            crow[n] = acc
        out.append(crow)
    return out


def rmsnorm(X: list[list[float]], w: list[float], eps: float = 1e-5) -> list[list[float]]:
    D = len(w)
    out = []
    for row in X:
        ms = sum(v * v for v in row) / D
        inv = 1.0 / math.sqrt(ms + eps)
        out.append([row[d] * inv * w[d] for d in range(D)])
    return out


def apply_rope_2d(Q: list[list[float]], K: list[list[float]], h_p: int, w_p: int, n_heads: int, head_dim: int, theta: float = 10000.0):
    half_d = head_dim // 2
    quarter = half_d // 2
    freqs = [1.0 / (theta ** (2.0 * k / head_dim)) for k in range(half_d)]
    for pos in range(h_p * w_p):
        r = pos // w_p
        c = pos % w_p
        for h in range(n_heads):
            base = h * head_dim
            for j in range(half_d):
                if j < quarter:
                    ang = r * freqs[2 * j]
                else:
                    ang = c * freqs[2 * (j - quarter) + 1]
                cs, sn = math.cos(ang), math.sin(ang)
                i0, i1 = base + 2 * j, base + 2 * j + 1
                q0, q1 = Q[pos][i0], Q[pos][i1]
                Q[pos][i0] = q0 * cs - q1 * sn
                Q[pos][i1] = q0 * sn + q1 * cs
                k0, k1 = K[pos][i0], K[pos][i1]
                K[pos][i0] = k0 * cs - k1 * sn
                K[pos][i1] = k0 * sn + k1 * cs


def mha(Q: list[list[float]], K: list[list[float]], V: list[list[float]], n_heads: int, head_dim: int) -> list[list[float]]:
    N = len(Q)
    D = n_heads * head_dim
    scale = 1.0 / math.sqrt(head_dim)
    out = [[0.0] * D for _ in range(N)]
    for h in range(n_heads):
        off = h * head_dim
        for qi in range(N):
            scores = []
            for ki in range(N):
                s = sum(Q[qi][off + d] * K[ki][off + d] for d in range(head_dim)) * scale
                scores.append(s)
            mx = max(scores)
            ex = [math.exp(s - mx) for s in scores]
            inv = 1.0 / sum(ex)
            for d in range(head_dim):
                out[qi][off + d] = sum(ex[ki] * inv * V[ki][off + d] for ki in range(N))
    return out


def main() -> int:
    test_bin = sys.argv[1] if len(sys.argv) > 1 else "./build/test_vision"
    v_dim, lm_dim, n_layers, n_heads, patch_size, merge_size, inter_dim = 64, 96, 2, 2, 14, 2, 128
    head_dim = v_dim // n_heads
    img_w, img_h = 56, 56
    h_p, w_p = img_h // patch_size, img_w // patch_size
    patch_elems = 3 * patch_size * patch_size

    # Build deterministic weights
    weights: dict[str, tuple[list[int], object, bytes]] = {}
    seed = 42
    def add_mat(name: str, rows: int, cols: int, scale: float, shape: list[int] | None = None):
        nonlocal seed
        seed += 17
        m, b = make_bf16_tensor(rows, cols, seed, scale)
        weights[name] = (shape or [rows, cols], m, b)

    def add_vec(name: str, n: int):
        nonlocal seed
        seed += 13
        v, b = make_bf16_vec(n, seed)
        weights[name] = ([n], v, b)

    add_mat("vision_encoder.patch_conv.weight", v_dim, patch_elems, 0.05, [v_dim, 3, patch_size, patch_size])
    add_vec("vision_encoder.ln_pre.weight", v_dim)
    for L in range(n_layers):
        p = f"vision_encoder.transformer.layers.{L}"
        add_vec(f"{p}.attention_norm.weight", v_dim)
        add_mat(f"{p}.attention.wq.weight", v_dim, v_dim, 0.1)
        add_mat(f"{p}.attention.wk.weight", v_dim, v_dim, 0.1)
        add_mat(f"{p}.attention.wv.weight", v_dim, v_dim, 0.1)
        add_mat(f"{p}.attention.wo.weight", v_dim, v_dim, 0.1)
        add_vec(f"{p}.ffn_norm.weight", v_dim)
        add_mat(f"{p}.feed_forward.w1.weight", inter_dim, v_dim, 0.1)
        add_mat(f"{p}.feed_forward.w2.weight", v_dim, inter_dim, 0.1)
        add_mat(f"{p}.feed_forward.w3.weight", inter_dim, v_dim, 0.1)
    add_vec("pre_mm_projector_norm.weight", v_dim)
    add_mat("patch_merger.merging_layer.weight", v_dim, v_dim * merge_size * merge_size, 0.05)
    add_mat("vision_language_adapter.w_in.weight", lm_dim, v_dim, 0.1)
    add_mat("vision_language_adapter.w_out.weight", lm_dim, lm_dim, 0.1)

    # Deterministic 56x56 RGB test pattern
    rgb = bytearray(img_w * img_h * 3)
    for y in range(img_h):
        for x in range(img_w):
            i = (y * img_w + x) * 3
            rgb[i + 0] = (x * 5 + y * 3) & 0xFF
            rgb[i + 1] = (x * 2 + y * 7 + 40) & 0xFF
            rgb[i + 2] = (x * 9 + y * 1 + 90) & 0xFF

    # Pure-Python reference forward pass
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]
    patches: list[list[float]] = []
    for pr in range(h_p):
        for pc in range(w_p):
            vec = []
            for ch in range(3):
                for dy in range(patch_size):
                    y = pr * patch_size + dy
                    for dx in range(patch_size):
                        x = pc * patch_size + dx
                        px = rgb[(y * img_w + x) * 3 + ch] / 255.0
                        vec.append((px - mean[ch]) / std[ch])
            patches.append(vec)

    X = matmul_t(patches, weights["vision_encoder.patch_conv.weight"][1])  # type: ignore[arg-type]
    X = rmsnorm(X, weights["vision_encoder.ln_pre.weight"][1])  # type: ignore[arg-type]

    for L in range(n_layers):
        p = f"vision_encoder.transformer.layers.{L}"
        hn = rmsnorm(X, weights[f"{p}.attention_norm.weight"][1])  # type: ignore[arg-type]
        Q = matmul_t(hn, weights[f"{p}.attention.wq.weight"][1])  # type: ignore[arg-type]
        K = matmul_t(hn, weights[f"{p}.attention.wk.weight"][1])  # type: ignore[arg-type]
        V = matmul_t(hn, weights[f"{p}.attention.wv.weight"][1])  # type: ignore[arg-type]
        apply_rope_2d(Q, K, h_p, w_p, n_heads, head_dim)
        A = mha(Q, K, V, n_heads, head_dim)
        O = matmul_t(A, weights[f"{p}.attention.wo.weight"][1])  # type: ignore[arg-type]
        X = [[X[i][d] + O[i][d] for d in range(v_dim)] for i in range(len(X))]

        fn = rmsnorm(X, weights[f"{p}.ffn_norm.weight"][1])  # type: ignore[arg-type]
        G = matmul_t(fn, weights[f"{p}.feed_forward.w1.weight"][1])  # type: ignore[arg-type]
        U = matmul_t(fn, weights[f"{p}.feed_forward.w3.weight"][1])  # type: ignore[arg-type]
        H = [[(G[i][j] / (1.0 + math.exp(-G[i][j]))) * U[i][j] for j in range(inter_dim)] for i in range(len(X))]
        F = matmul_t(H, weights[f"{p}.feed_forward.w2.weight"][1])  # type: ignore[arg-type]
        X = [[X[i][d] + F[i][d] for d in range(v_dim)] for i in range(len(X))]

    X = rmsnorm(X, weights["pre_mm_projector_norm.weight"][1])  # type: ignore[arg-type]
    # Exact channel-outer F.unfold
    h_m, w_m = h_p // merge_size, w_p // merge_size
    unfolded: list[list[float]] = []
    for mr in range(h_m):
        for mc in range(w_m):
            row = []
            for d in range(v_dim):
                for dr in range(merge_size):
                    for dc in range(merge_size):
                        row.append(X[(mr * merge_size + dr) * w_p + (mc * merge_size + dc)][d])
            unfolded.append(row)

    X = matmul_t(unfolded, weights["patch_merger.merging_layer.weight"][1])  # type: ignore[arg-type]
    X = matmul_t(X, weights["vision_language_adapter.w_in.weight"][1])  # type: ignore[arg-type]
    for i in range(len(X)):
        for j in range(lm_dim):
            v = X[i][j]
            X[i][j] = 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
    ref = matmul_t(X, weights["vision_language_adapter.w_out.weight"][1])  # type: ignore[arg-type]
    ref_flat = [v for row in ref for v in row]

    # Pack synthetic vision.bin and run Metal test binary
    with tempfile.TemporaryDirectory(prefix="pr_vis_test_") as tmp:
        vbin = Path(tmp) / "vision.bin"
        rgb_path = Path(tmp) / "img.rgb"
        out_path = Path(tmp) / "out.f32"
        rgb_path.write_bytes(bytes(rgb))

        names = sorted(weights.keys())
        table_sz = struct.calcsize(TRUNK_HEADER_FMT) + len(names) * struct.calcsize(TENSOR_ENTRY_FMT)
        payload_off = align_up(table_sz, PR_PAGE_16K)
        entries_b = bytearray()
        payload_b = bytearray()
        for nm in names:
            while len(payload_b) % 64 != 0:
                payload_b.append(0)
            rel = len(payload_b)
            sh, _, raw = weights[nm]
            psh = (sh + [0, 0, 0, 0])[:4]
            entries_b += struct.pack(TENSOR_ENTRY_FMT, nm.encode(), 1, len(sh), psh[0], psh[1], psh[2], psh[3], rel, len(raw))
            payload_b += raw
        total_payload = align_up(len(payload_b), PR_PAGE_16K)
        payload_b += b"\x00" * (total_payload - len(payload_b))
        hdr = struct.pack(
            TRUNK_HEADER_FMT, PR_TRUNK_MAGIC, 1, len(names), v_dim, lm_dim, n_layers, n_layers, 0,
            n_heads, patch_size, merge_size, inter_dim, 1540, 0, payload_off, total_payload, b"pixtral-v1"
        )
        with vbin.open("wb") as f:
            f.write(hdr)
            f.write(entries_b)
            f.write(b"\x00" * (payload_off - len(hdr) - len(entries_b)))
            f.write(payload_b)

        subprocess.run([test_bin, "rgb", str(vbin), str(rgb_path), str(img_w), str(img_h), str(out_path)], check=True)
        got_bytes = out_path.read_bytes()
        got_flat = list(struct.unpack(f"<{len(ref_flat)}f", got_bytes))

    max_err = max(abs(a - b) for a, b in zip(ref_flat, got_flat))
    dot = sum(a * b for a, b in zip(ref_flat, got_flat))
    na = math.sqrt(sum(a * a for a in ref_flat))
    nb = math.sqrt(sum(b * b for b in got_flat))
    cos = dot / (na * nb + 1e-12)
    print(f"[PASS] Pixtral Metal vs Python parity: max_abs_err={max_err:.2e}, cos_sim={cos:.8f}")
    assert max_err < 1e-4, f"max_abs_err too large: {max_err}"
    assert cos > 0.999999, f"cosine similarity too low: {cos}"

    # Optional real 30-layer 1.6B vision.bin smoke test if weights + PNG exist
    real_vbin = Path("weights/repacked-fp4-trunk/vision.bin")
    test_png = Path("/tmp/pr_inspect_ui/welcome.png")
    if real_vbin.exists() and test_png.exists():
        subprocess.run([test_bin, "image", str(real_vbin), str(test_png), "1", "560"], check=True)

    # Full engine + server append_image -> pr_model_prefill_with_images -> generate E2E test
    engine_bin = Path("build/poisson_rouge")
    metallib = Path("build/nemochonk_kernels.metallib")
    if engine_bin.exists() and metallib.exists() and test_png.exists():
        import json
        with tempfile.TemporaryDirectory(prefix="pr_vis_e2e_") as tmp_m:
            subprocess.run(
                ["python3", "tools/make_synth_model.py", tmp_m, "8192", "96"],
                check=True, stdout=subprocess.DEVNULL,
            )
            # Write tiny 1-layer synthetic vision.bin with lm_dim=3072 matching engine dim
            sv_dim, slm_dim, sn_l, sn_h, sp_sz, sm_sz, si_dim = 64, 3072, 1, 2, 14, 2, 128
            sp_el = 3 * sp_sz * sp_sz
            sw: dict[str, tuple[list[int], bytes]] = {}
            def sadd(nm: str, r: int, c: int, sc: float, sh: list[int] | None = None):
                _, raw = make_bf16_tensor(r, c, 100 + len(sw), sc)
                sw[nm] = (sh or [r, c], raw)
            def svec(nm: str, n: int):
                _, raw = make_bf16_vec(n, 200 + len(sw))
                sw[nm] = ([n], raw)
            sadd("vision_encoder.patch_conv.weight", sv_dim, sp_el, 0.05, [sv_dim, 3, sp_sz, sp_sz])
            svec("vision_encoder.ln_pre.weight", sv_dim)
            p = "vision_encoder.transformer.layers.0"
            svec(f"{p}.attention_norm.weight", sv_dim)
            for k in ("wq", "wk", "wv", "wo"):
                sadd(f"{p}.attention.{k}.weight", sv_dim, sv_dim, 0.05)
            svec(f"{p}.ffn_norm.weight", sv_dim)
            sadd(f"{p}.feed_forward.w1.weight", si_dim, sv_dim, 0.05)
            sadd(f"{p}.feed_forward.w2.weight", sv_dim, si_dim, 0.05)
            sadd(f"{p}.feed_forward.w3.weight", si_dim, sv_dim, 0.05)
            svec("pre_mm_projector_norm.weight", sv_dim)
            sadd("patch_merger.merging_layer.weight", sv_dim, sv_dim * sm_sz * sm_sz, 0.05)
            sadd("vision_language_adapter.w_in.weight", slm_dim, sv_dim, 0.05)
            sadd("vision_language_adapter.w_out.weight", slm_dim, slm_dim, 0.02)

            snames = sorted(sw.keys())
            stbl = struct.calcsize(TRUNK_HEADER_FMT) + len(snames) * struct.calcsize(TENSOR_ENTRY_FMT)
            spoff = align_up(stbl, PR_PAGE_16K)
            sent, spay = bytearray(), bytearray()
            for nm in snames:
                while len(spay) % 64 != 0:
                    spay.append(0)
                rel = len(spay)
                sh, raw = sw[nm]
                psh = (sh + [0, 0, 0, 0])[:4]
                sent += struct.pack(TENSOR_ENTRY_FMT, nm.encode(), 1, len(sh), psh[0], psh[1], psh[2], psh[3], rel, len(raw))
                spay += raw
            stotal = align_up(len(spay), PR_PAGE_16K)
            spay += b"\x00" * (stotal - len(spay))
            shdr = struct.pack(
                TRUNK_HEADER_FMT, PR_TRUNK_MAGIC, 1, len(snames), sv_dim, slm_dim, sn_l, sn_l, 0,
                sn_h, sp_sz, sm_sz, si_dim, 1540, 0, spoff, stotal, b"pixtral-v1"
            )
            with (Path(tmp_m) / "vision.bin").open("wb") as f:
                f.write(shdr)
                f.write(sent)
                f.write(b"\x00" * (spoff - len(shdr) - len(sent)))
                f.write(spay)

            proc = subprocess.Popen(
                [str(engine_bin), "--model-dir", tmp_m, "--metallib", str(metallib),
                 "--max-seq", "512", "--chunks", "1", "--allow-missing-experts", "--serve-stdio"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            assert proc.stdin is not None and proc.stdout is not None
            def send_recv(obj: dict[str, object], expect_ev: str) -> dict[str, object]:
                proc.stdin.write(json.dumps(obj) + "\n")
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        err_txt = proc.stderr.read() if proc.stderr else ""
                        raise RuntimeError(f"EOF waiting for {expect_ev}; stderr={err_txt}")
                    ev = json.loads(line)
                    if ev.get("ev") == "err":
                        raise RuntimeError(f"server error: {ev}")
                    if ev.get("ev") == expect_ev:
                        return ev

            ready_ev = json.loads(proc.stdout.readline())
            assert ready_ev.get("ev") == "ready" and ready_ev.get("has_vision") is True, ready_ev
            send_recv({"op": "append", "ids": [1, 3]}, "ok")
            img_ev = send_recv({"op": "append_image", "path": str(test_png), "page": 1, "max_dim": 112}, "ok")
            send_recv({"op": "append", "ids": [4]}, "ok")
            done_ev = send_recv({"op": "generate", "max_tokens": 4, "temp": 0.0}, "done")

            # Verify EXIF Orientation=6 (stored 112x56 landscape -> upright 56x112 portrait)
            tiff_path = Path(tmp_m) / "orient6.tif"
            rw, rh = 112, 56
            pix = bytearray(rw * rh * 3)
            # Mark top-left of stored landscape (which becomes top-right of upright portrait) red
            for y in range(rh):
                for x in range(rw):
                    o = (y * rw + x) * 3
                    pix[o] = 255 if x < rw // 2 else 0
                    pix[o + 1] = 255 if y < rh // 2 else 0
                    pix[o + 2] = 64
            # Minimal valid little-endian baseline RGB TIFF with Orientation tag (274) = 6
            ifd_off = 8
            n_entries = 10
            bps_off = ifd_off + 2 + n_entries * 12 + 4
            strip_off = bps_off + 6
            entries = [
                (256, 4, 1, rw),         # ImageWidth
                (257, 4, 1, rh),         # ImageLength
                (258, 3, 3, bps_off),    # BitsPerSample = [8,8,8]
                (259, 3, 1, 1),          # Compression = None
                (262, 3, 1, 2),          # PhotometricInterpretation = RGB
                (273, 4, 1, strip_off),  # StripOffsets
                (274, 3, 1, 6),          # Orientation = 6 (90 CW -> portrait)
                (277, 3, 1, 3),          # SamplesPerPixel = 3
                (278, 4, 1, rh),         # RowsPerStrip
                (279, 4, 1, len(pix)),   # StripByteCounts
            ]
            tif = bytearray(struct.pack("<2sHI", b"II", 42, ifd_off))
            tif += struct.pack("<H", n_entries)
            for tag, typ, cnt, val in entries:
                tif += struct.pack("<HHII", tag, typ, cnt, val)
            tif += struct.pack("<I", 0)
            tif += struct.pack("<HHH", 8, 8, 8)
            tif += pix
            tiff_path.write_bytes(tif)

            send_recv({"op": "append", "ids": [1, 3], "reset": True}, "ok")
            rot_img_ev = send_recv({"op": "append_image", "path": str(tiff_path), "page": 1, "max_dim": 112}, "ok")
            assert rot_img_ev["img_w"] == 56 and rot_img_ev["img_h"] == 112, (
                f"Expected portrait 56x112 for EXIF orient=6, got {rot_img_ev}"
            )

            # Verify rotated small PDF (/MediaBox [0 0 200 100] + /Rotate 90) fills 100% of canvas (no white letterbox!)
            pdf_path = Path(tmp_m) / "rot90.pdf"
            stream = b"0.1 0.2 0.3 rg 0 0 200 100 re f\n"
            objs = [
                b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
                b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
                b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Rotate 90 /Contents 4 0 R >>\nendobj\n",
                f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream\nendobj\n",
            ]
            pdf_b = bytearray(b"%PDF-1.4\n")
            offs = [0]
            for ob in objs:
                offs.append(len(pdf_b))
                pdf_b += ob
            xref_pos = len(pdf_b)
            pdf_b += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
            for of in offs[1:]:
                pdf_b += f"{of:010d} 00000 n \n".encode()
            pdf_b += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
            pdf_path.write_bytes(pdf_b)

            # Decode at max_dim=896 (> 200x100) and verify all 4 corners + center are filled dark (not white margins!)
            dec_raw = Path(tmp_m) / "rot90_896.rgb"
            dec_res = subprocess.run([test_bin, "decode", str(pdf_path), "1", "896", str(dec_raw)],
                                     check=True, capture_output=True, text=True)
            # Parse "[vision decode] ... -> WxH"
            dims_part = dec_res.stdout.strip().split("->")[-1].strip()
            dw, dh = (int(x) for x in dims_part.split("x"))
            assert dw < dh and dh >= 392, f"Expected ~2x upscaled portrait PDF (~224x420), got {dw}x{dh}"
            rgb_bytes = dec_raw.read_bytes()
            assert len(rgb_bytes) == dw * dh * 3
            for px, py in ((2, 2), (dw - 3, 2), (2, dh - 3), (dw - 3, dh - 3), (dw // 2, dh // 2)):
                off = (py * dw + px) * 3
                r, g, b = rgb_bytes[off], rgb_bytes[off + 1], rgb_bytes[off + 2]
                assert r < 80 and g < 100 and b < 130, (
                    f"PDF page did not fill canvas at ({px},{py}) in {dw}x{dh}: RGB=({r},{g},{b})"
                )

            send_recv({"op": "append", "ids": [1, 3], "reset": True}, "ok")
            rot_pdf_ev = send_recv({"op": "append_image", "path": str(pdf_path), "page": 1, "max_dim": 112}, "ok")
            assert rot_pdf_ev["img_w"] < rot_pdf_ev["img_h"], (
                f"Expected portrait (w < h) for PDF /Rotate 90, got {rot_pdf_ev}"
            )

            send_recv({"op": "quit"}, "ok")
            proc.wait(timeout=10)
            assert img_ev["op"] == "append_image" and img_ev["added"] > 0 and img_ev["n_merged"] > 0, img_ev
            assert img_ev["pos"] == 2 + img_ev["added"], img_ev
            assert done_ev["generated"] == 4, done_ev
            print(f"[PASS] Engine + Server append_image E2E: has_vision=True, added={img_ev['added']} img toks "
                  f"({img_ev['img_w']}x{img_ev['img_h']}), EXIF orient=6 ({rot_img_ev['img_w']}x{rot_img_ev['img_h']}), "
                  f"PDF /Rotate 90 ({rot_pdf_ev['img_w']}x{rot_pdf_ev['img_h']}), generated={done_ev['generated']} toks OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
