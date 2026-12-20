#include "../include/shared_types.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

/*
 * Poisson Rouge — Core NemoChonk-Nano-95B-A7B-Preview Metal 4.0 Kernels
 *
 * 1. mxfp4_latent_moe_w1        : 10 active experts [768 -> 4096], OCP MXFP4 + tanh-clamped ReLU^2
 * 2. mxfp4_latent_moe_w2_reduce : 10 active experts [4096 -> 768], OCP MXFP4 + weighted sum across top-10
 * 3. moe_router_topk_sigmoid    : 512-expert sigmoid + bias top-10 + NORMALIZED_SIGMOID * routed_scale
 * 4. gdp_recurrent_step_r3      : Gated DeltaProduct P=3 Householder step (24 heads, 128x64 state) + Mamba2 gated RMSNorm
 * 5. dsa_indexer_score          : 4-head x 128-dim Lightning Indexer scores over KV history
 * 6. sparse_mqa_decode          : 16 Q-head / 1 KV-head (dim=256) NoPE attention over selected top-K indices
 * 7. wide_residual_read_norm    : 3-stream WideResidual reader + fused RMSNorm
 * 8. wide_residual_write        : 3-stream WideResidual writer with bounded retention (max_forget=0.1)
 */

/* OCP MXFP4 E2M1 nibble lookup table (index 0..15 -> float) */
constant float kE2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/* Convert 8-bit UE8M0 scale byte to float power-of-two: 2^(e - 127) */
static inline float ue8m0_to_float(uchar e) {
    if (e == 0u) return 0.0f;
    return as_type<float>(uint(e) << 23u);
}

/* Clamped squared ReLU: (scale * tanh(relu(x) / scale))^2 */
static inline float clamped_squared_relu(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    float c = scale * tanh(x / scale);
    return c * c;
}

/* Unpack 4 packed MXFP4 bytes (8 E2M1 weights) and dot against two float4 activations */
static inline float dot8_mxfp4(uchar4 pk, float4 x0, float4 x1) {
    float4 w0 = float4(kE2M1[pk.x & 0x0Fu], kE2M1[pk.x >> 4u],
                       kE2M1[pk.y & 0x0Fu], kE2M1[pk.y >> 4u]);
    float4 w1 = float4(kE2M1[pk.z & 0x0Fu], kE2M1[pk.z >> 4u],
                       kE2M1[pk.w & 0x0Fu], kE2M1[pk.w >> 4u]);
    return dot(w0, x0) + dot(w1, x1);
}

/* Unpack 8 packed MXFP4 bytes (16 E2M1 weights) and dot against four float4 activations */
static inline float dot16_mxfp4(uchar4 p0, uchar4 p1, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot8_mxfp4(p0, x0, x1) + dot8_mxfp4(p1, x2, x3);
}

/* ============================================================================
 * 1. MXFP4 Latent Shortcut MoE — W1 Projection + Clamped ReLU^2 (2 rows/SIMD, 2 lanes/block)
 *    Grid: (ceil(hidden_dim / 8), num_experts, 1), TG: (128, 1, 1) -> 8 rows per TG
 *    2 lanes cover 1 block (32 weights = 16 bytes -> 8 bytes/lane = 256B coalesced/SIMD).
 *    Zero threadgroup memory / barriers; x_latent (3 KiB) stays hot in M5 L1 cache.
 * ============================================================================ */
kernel void mxfp4_latent_moe_w1(
    const device float4          *x_latent4  [[buffer(0)]],
    constant     PrLatentMoeArgs &args       [[buffer(1)]],
    device       float           *hidden_out [[buffer(2)]],
    uint2                         tg_id      [[threadgroup_position_in_grid]],
    uint                          simd_id    [[simdgroup_index_in_threadgroup]],
    uint                          lane       [[thread_index_in_simdgroup]]
) {
    const uint e    = tg_id.y;
    const uint row0 = tg_id.x * 8u + simd_id * 2u;
    if (e >= args.num_experts || row0 >= args.hidden_dim) return;
    const uint row1 = min(row0 + 1u, args.hidden_dim - 1u);

    const uint64_t base = args.gpu_addrs[e];
    const uint k_bytes  = args.latent_dim / 2u;    /* 384 bytes/row */
    const uint n_blocks = args.latent_dim / 32u;   /* 24 blocks/row */

    const device uchar4 *w0_row = reinterpret_cast<const device uchar4 *>(
        base + PR_EXPERT_OFF_W1 + (uint64_t)row0 * k_bytes);
    const device uchar  *s0_row = reinterpret_cast<const device uchar *>(
        base + PR_EXPERT_OFF_W1_SCALE + (uint64_t)row0 * n_blocks);
    const device uchar4 *w1_row = reinterpret_cast<const device uchar4 *>(
        base + PR_EXPERT_OFF_W1 + (uint64_t)row1 * k_bytes);
    const device uchar  *s1_row = reinterpret_cast<const device uchar *>(
        base + PR_EXPERT_OFF_W1_SCALE + (uint64_t)row1 * n_blocks);

    const uint blk_in_wave = lane >> 1u; /* 0..15 */
    const uint half_in_blk = lane & 1u;  /* 0..1  */

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint blk = blk_in_wave; blk < n_blocks; blk += 16u) {
        uint   xi4 = blk * 8u + half_in_blk * 4u;
        float4 x0  = x_latent4[xi4];
        float4 x1  = x_latent4[xi4 + 1u];
        float4 x2  = x_latent4[xi4 + 2u];
        float4 x3  = x_latent4[xi4 + 3u];

        uint   wi  = blk * 4u + half_in_blk * 2u;
        float  sc0 = ue8m0_to_float(s0_row[blk]);
        float  sc1 = ue8m0_to_float(s1_row[blk]);
        acc0 += sc0 * dot16_mxfp4(w0_row[wi], w0_row[wi + 1u], x0, x1, x2, x3);
        acc1 += sc1 * dot16_mxfp4(w1_row[wi], w1_row[wi + 1u], x0, x1, x2, x3);
    }

    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    if (lane == 0u) {
        hidden_out[e * args.hidden_dim + row0] = clamped_squared_relu(sum0, args.clamp_scale);
        if (row0 + 1u < args.hidden_dim) {
            hidden_out[e * args.hidden_dim + row1] = clamped_squared_relu(sum1, args.clamp_scale);
        }
    }
}

/* ============================================================================
 * 2. MXFP4 Latent Shortcut MoE — W2 Projection + Weighted Reduce (2 rows/SIMD, 2 lanes/block)
 *    Grid: (ceil(latent_dim / 8), 1, 1), TG: (128, 1, 1) -> 8 output dims per TG
 *    Reuses h_e4 across 2 consecutive weight rows with 256B coalesced weight reads per SIMD.
 * ============================================================================ */
kernel void mxfp4_latent_moe_w2_reduce(
    const device float4          *hidden_in4 [[buffer(0)]],
    constant     PrLatentMoeArgs &args       [[buffer(1)]],
    device       float           *latent_out [[buffer(2)]],
    uint                          tg_id      [[threadgroup_position_in_grid]],
    uint                          simd_id    [[simdgroup_index_in_threadgroup]],
    uint                          lane       [[thread_index_in_simdgroup]]
) {
    const uint row0 = tg_id * 8u + simd_id * 2u;
    if (row0 >= args.latent_dim) return;
    const uint row1 = min(row0 + 1u, args.latent_dim - 1u);

    const uint k_bytes     = args.hidden_dim / 2u;  /* 2048 bytes/row */
    const uint n_blocks    = args.hidden_dim / 32u; /* 128 blocks/row */
    const uint blk_in_wave = lane >> 1u;            /* 0..15 */
    const uint half_in_blk = lane & 1u;             /* 0..1  */

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint e = 0u; e < args.num_experts; e++) {
        const uint64_t base = args.gpu_addrs[e];
        const device uchar4 *w0_row = reinterpret_cast<const device uchar4 *>(
            base + PR_EXPERT_OFF_W2 + (uint64_t)row0 * k_bytes);
        const device uchar  *s0_row = reinterpret_cast<const device uchar *>(
            base + PR_EXPERT_OFF_W2_SCALE + (uint64_t)row0 * n_blocks);
        const device uchar4 *w1_row = reinterpret_cast<const device uchar4 *>(
            base + PR_EXPERT_OFF_W2 + (uint64_t)row1 * k_bytes);
        const device uchar  *s1_row = reinterpret_cast<const device uchar *>(
            base + PR_EXPERT_OFF_W2_SCALE + (uint64_t)row1 * n_blocks);
        const device float4 *h_e4 = hidden_in4 + (uint64_t)e * (args.hidden_dim >> 2u);

        float rw = args.router_weights[e];
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint blk = blk_in_wave; blk < n_blocks; blk += 16u) {
            uint   hi4 = blk * 8u + half_in_blk * 4u;
            float4 h0  = h_e4[hi4];
            float4 h1  = h_e4[hi4 + 1u];
            float4 h2  = h_e4[hi4 + 2u];
            float4 h3  = h_e4[hi4 + 3u];

            uint   wi  = blk * 4u + half_in_blk * 2u;
            float  sc0 = ue8m0_to_float(s0_row[blk]);
            float  sc1 = ue8m0_to_float(s1_row[blk]);
            acc0 += sc0 * dot16_mxfp4(w0_row[wi], w0_row[wi + 1u], h0, h1, h2, h3);
            acc1 += sc1 * dot16_mxfp4(w1_row[wi], w1_row[wi + 1u], h0, h1, h2, h3);
        }
        total0 += rw * acc0;
        total1 += rw * acc1;
    }

    float out0 = simd_sum(total0);
    float out1 = simd_sum(total1);
    if (lane == 0u) {
        latent_out[row0] = out0;
        if (row0 + 1u < args.latent_dim) latent_out[row1] = out1;
    }
}

/* ============================================================================
 * 3. MoE Router Top-K (NORMALIZED_SIGMOID + router_biases + routed_scale)
 *    Grid: (1, 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
kernel void moe_router_topk_sigmoid(
    const device float        *logits      [[buffer(0)]],
    const device float        *biases      [[buffer(1)]],
    constant     PrRouterArgs &args        [[buffer(2)]],
    device       uint32_t     *out_ids     [[buffer(3)]],
    device       float        *out_weights [[buffer(4)]],
    uint                       tid         [[thread_position_in_threadgroup]]
) {
    threadgroup float s_sig[PR_EXPERTS_PER_LAYER];
    threadgroup float s_sel[PR_EXPERTS_PER_LAYER];

    for (uint i = tid; i < args.num_experts; i += 256u) {
        float sig = 1.0f / (1.0f + exp(-logits[i]));
        s_sig[i] = sig;
        s_sel[i] = sig + biases[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Single-thread exact deterministic top-K over 512 elements (~2 us on M5) */
    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < args.top_k; k++) {
            float best_val = -1e30f;
            uint  best_idx = 0u;
            for (uint i = 0u; i < args.num_experts; i++) {
                float v = s_sel[i];
                if (v > best_val) {
                    best_val = v;
                    best_idx = i;
                }
            }
            s_sel[best_idx] = -1e30f;
            out_ids[k] = best_idx;
            float w = s_sig[best_idx];
            out_weights[k] = w;
            w_sum += w;
        }
        float inv_sum = (w_sum > 0.0f) ? (args.routed_scale / w_sum) : 0.0f;
        for (uint k = 0u; k < args.top_k; k++) {
            out_weights[k] *= inv_sum;
        }
    }
}

/* ============================================================================
 * 4. Gated DeltaProduct (GDP, P=3 Householder steps) Recurrent Decode Step
 *    Grid: (n_heads=24, 1, 1), TG: (128, 1, 1) -> 1 threadgroup per head!
 *    Each thread `t` in [0..127] owns row `t` of state S[head, 128, 64] (64 floats in registers/device)!
 *    Layout:
 *      state: [24, 128, 64] (fp32, read-write in place)
 *      q:     [24, 128]     (post-conv1d + SiLU + L2-norm)
 *      k:     [3, 24, 128]  (3 Householder keys per head, post-conv1d + SiLU + L2-norm)
 *      v:     [3, 24, 64]   (3 Householder values per head, post-conv1d + SiLU)
 *      beta:  [3, 24]       (sigmoid step sizes)
 *      decay: [24]          (g = exp(-exp(A_log) * softplus(w_decay_x + dt_bias)))
 *      gate:  [24, 64]      (wo_gate output for Mamba2 gated RMSNorm)
 *      onorm: [24, 64]      (o_norm weight)
 *      out:   [24, 64]      (fp32 output ready for wo projection)
 * ============================================================================ */
kernel void gdp_recurrent_step_r3(
    device       float         *state [[buffer(0)]],
    const device float         *q     [[buffer(1)]],
    const device float         *k     [[buffer(2)]],
    const device float         *v     [[buffer(3)]],
    const device float         *beta  [[buffer(4)]],
    const device float         *decay [[buffer(5)]],
    const device float         *gate  [[buffer(6)]],
    const device float         *onorm [[buffer(7)]],
    constant     PrGdpStepArgs &args  [[buffer(8)]],
    device       float         *out   [[buffer(9)]],
    uint                        head  [[threadgroup_position_in_grid]],
    uint                        tid   [[thread_position_in_threadgroup]]
) {
    if (head >= args.n_heads) return;

    const uint Dk = args.qk_dim; /* 128 */
    const uint Dv = args.v_dim;  /* 64  */
    device float *S_h = state + (uint64_t)head * Dk * Dv;

    /* Cache row `tid` (64 floats) in thread-local array if tid < Dk */
    float s_row[64];
    float g = decay[head];

    /* Step 0: Apply scalar decay S = g * S */
    if (tid < Dk) {
        device float *row_ptr = S_h + (uint64_t)tid * Dv;
        for (uint j = 0u; j < Dv; j++) {
            s_row[j] = row_ptr[j] * g;
        }
    }

    threadgroup float sk[128];
    threadgroup float pred[64];
    threadgroup float red_buf[128];

    /* Steps 1..P: Generalized Householder updates (HEAD-BEFORE-HOUSEHOLDER axis order:
     *   k: [H, P, Dk], v: [H, P, Dv], beta: [H, P] matching modeling_nemochonk.py!).
     *   pred[j] = sum_i S[i, j] * k[h, p, i]
     *   S[i, j] += beta[h, p] * k[h, p, i] * (v[h, p, j] - pred[j]) */
    for (uint p = 0u; p < args.num_p; p++) {
        const device float *k_p = k + ((uint64_t)head * args.num_p + p) * Dk;
        const device float *v_p = v + ((uint64_t)head * args.num_p + p) * Dv;
        float b_p = beta[head * args.num_p + p];

        if (tid < Dk) sk[tid] = k_p[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Compute pred[j] = sum_i s_row[i,j] * sk[i] for each j in 0..63 */
        float ki = (tid < Dk) ? sk[tid] : 0.0f;
        for (uint j = 0u; j < Dv; j++) {
            float prod = (tid < Dk) ? (s_row[j] * ki) : 0.0f;
            /* 128-thread reduction via 4 SIMD-groups */
            float ssum = simd_sum(prod);
            if ((tid & 31u) == 0u) red_buf[tid >> 5u] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                pred[j] = red_buf[0] + red_buf[1] + red_buf[2] + red_buf[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < Dk) {
            float bk = b_p * ki;
            for (uint j = 0u; j < Dv; j++) {
                s_row[j] += bk * (v_p[j] - pred[j]);
            }
        }
    }

    /* Write updated state back to device memory & compute o[j] = sum_i S[i,j] * q[i] */
    const device float *q_h = q + (uint64_t)head * Dk;
    if (tid < Dk) {
        sk[tid] = q_h[tid];
        device float *row_ptr = S_h + (uint64_t)tid * Dv;
        for (uint j = 0u; j < Dv; j++) {
            row_ptr[j] = s_row[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qi = (tid < Dk) ? sk[tid] : 0.0f;
    for (uint j = 0u; j < Dv; j++) {
        float prod = (tid < Dk) ? (s_row[j] * qi) : 0.0f;
        float ssum = simd_sum(prod);
        if ((tid & 31u) == 0u) red_buf[tid >> 5u] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            pred[j] = red_buf[0] + red_buf[1] + red_buf[2] + red_buf[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Mamba2-style gated group-RMSNorm per head (norm_before_gate = False):
     *   u = o * silu(gate); out = rmsnorm(u) * o_norm */
    if (tid < Dv) {
        uint off = head * Dv + tid;
        float g_in = gate[off];
        float silu_g = g_in / (1.0f + exp(-g_in));
        float u_val = pred[tid] * silu_g;
        float ssum = simd_sum(u_val * u_val);
        if ((tid & 31u) == 0u) red_buf[tid >> 5u] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean_sq = (red_buf[0] + red_buf[1]) / float(Dv);
        float inv_rms = rsqrt(mean_sq + args.norm_eps);
        out[off] = (u_val * inv_rms) * onorm[off];
    }
}

/* ============================================================================
 * 5. DSA Lightning Indexer Scoring (4 heads x 128 dim over KV history)
 *    score[t] = sum_{h=0..3} w[h] * ReLU(dot(q_idx[h], k_idx[t]))
 *    Grid: (ceil(seq_len / 4), 1, 1), TG: (128, 1, 1) -> 4 SIMD-groups (4 tokens) per TG
 * ============================================================================ */
kernel void dsa_indexer_score(
    const device float4           *q_idx4   [[buffer(0)]], /* [4, 32] float4      */
    const device float            *w_idx    [[buffer(1)]], /* [4]                 */
    const device half4            *k_cache4 [[buffer(2)]], /* [seq_len, 32] half4 */
    constant     PrDsaIndexerArgs &args     [[buffer(3)]],
    device       float            *scores   [[buffer(4)]], /* [seq_len]           */
    uint                           tg_id    [[threadgroup_position_in_grid]],
    uint                           simd_id  [[simdgroup_index_in_threadgroup]],
    uint                           lane     [[thread_index_in_simdgroup]]
) {
    const uint tok = tg_id * 4u + simd_id;
    if (tok >= args.seq_len) return;

    const uint d4 = args.idx_dim >> 2u; /* 32 */
    const device half4 *k_t4 = k_cache4 + (uint64_t)tok * d4;
    const float w_scale = rsqrt(float(args.idx_heads * args.idx_dim)); /* (4*128)^-0.5 */
    float4 kv = (lane < d4) ? float4(k_t4[lane]) : float4(0.0f);

    float total = 0.0f;
    for (uint h = 0u; h < args.idx_heads; h++) {
        const device float4 *q_h4 = q_idx4 + (uint64_t)h * d4;
        float acc = (lane < d4) ? dot(q_h4[lane], kv) : 0.0f;
        float dot_v = simd_sum(acc);
        if (dot_v > 0.0f) total += (w_idx[h] * w_scale) * dot_v;
    }
    if (lane == 0u) {
        scores[tok] = total;
    }
}

/* ============================================================================
 * 6. SparseMQA Decode Attention (16 Q heads, 1 KV head, dim=256, NoPE, FP16 KV) — Barrier-Free Split-SIMD!
 *    Grid: (q_heads=16, 1, 1), TG: (256, 1, 1) -> 8 SIMD-groups per Q head!
 *    Each SIMD-group handles 1/8th of the selected KV tokens with ZERO barriers inside the loop
 *    (each lane holds 8 floats = 2 float4s of Q and V accumulator; dot product is 1 simd_sum!).
 *    Only ONE final online-softmax merge across the 8 SIMD-groups at the end!
 * ============================================================================ */
kernel void sparse_mqa_decode(
    const device float4          *q4        [[buffer(0)]], /* [16, 64] float4    */
    const device half4           *k_cache4  [[buffer(1)]], /* [seq_len,64] half4 */
    const device half4           *v_cache4  [[buffer(2)]], /* [seq_len,64] half4 */
    const device uint32_t        *sel_idx   [[buffer(3)]], /* [n_selected]       */
    constant     PrSparseMqaArgs &args      [[buffer(4)]],
    device       float4          *out4      [[buffer(5)]], /* [16, 64] float4    */
    uint                          head      [[threadgroup_position_in_grid]],
    uint                          simd_id   [[simdgroup_index_in_threadgroup]],
    uint                          lane      [[thread_index_in_simdgroup]]
) {
    if (head >= args.q_heads) return;

    const device float4 *qh = q4 + (uint64_t)head * 64u;
    float4 q0 = qh[lane * 2u];
    float4 q1 = qh[lane * 2u + 1u];

    float  m_val = -1e30f;
    float  l_val = 0.0f;
    float4 o0    = float4(0.0f);
    float4 o1    = float4(0.0f);

    /* Each of the 8 SIMD-groups independently streams over strided KV tokens — ZERO barriers! */
    for (uint i = simd_id; i < args.n_selected; i += 8u) {
        uint64_t kv_base = (uint64_t)sel_idx[i] * 64u;
        float4 k0 = float4(k_cache4[kv_base + lane * 2u]);
        float4 k1 = float4(k_cache4[kv_base + lane * 2u + 1u]);
        float dot_val = simd_sum(dot(q0, k0) + dot(q1, k1)) * args.inv_sqrt_d;

        float new_m = max(m_val, dot_val);
        float alpha = exp(m_val - new_m);
        float p     = exp(dot_val - new_m);
        l_val = l_val * alpha + p;
        o0    = o0 * alpha + p * float4(v_cache4[kv_base + lane * 2u]);
        o1    = o1 * alpha + p * float4(v_cache4[kv_base + lane * 2u + 1u]);
        m_val = new_m;
    }

    /* ONE merge across the 8 SIMD-groups via tiny threadgroup memory */
    threadgroup float  sm[8];
    threadgroup float  sl[8];
    threadgroup float4 so0[8 * 32];
    threadgroup float4 so1[8 * 32];

    if (lane == 0u) {
        sm[simd_id] = m_val;
        sl[simd_id] = l_val;
    }
    so0[simd_id * 32u + lane] = o0;
    so1[simd_id * 32u + lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float g_m = sm[0];
        for (uint s = 1u; s < 8u; s++) g_m = max(g_m, sm[s]);

        float  g_l  = 0.0f;
        float4 g_o0 = float4(0.0f);
        float4 g_o1 = float4(0.0f);
        for (uint s = 0u; s < 8u; s++) {
            if (sl[s] > 0.0f) {
                float w = exp(sm[s] - g_m);
                g_l  += sl[s] * w;
                g_o0 += so0[s * 32u + lane] * w;
                g_o1 += so1[s * 32u + lane] * w;
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device float4 *oh = out4 + (uint64_t)head * 64u;
        oh[lane * 2u]      = g_o0 * inv_l;
        oh[lane * 2u + 1u] = g_o1 * inv_l;
    }
}

/* ============================================================================
 * 7. 3-Stream WideResidual Read + Fused RMSNorm
 *    Grid: (1, 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
kernel void wide_residual_read_norm(
    const device float         *streams    [[buffer(0)]], /* [3, dim] */
    const device float         *read_logit [[buffer(1)]], /* [3]      */
    const device float         *norm_w     [[buffer(2)]], /* [dim]    */
    constant     PrWideResArgs &args       [[buffer(3)]],
    device       float         *out        [[buffer(4)]], /* [dim]    */
    uint                        tid        [[thread_position_in_threadgroup]]
) {
    /* Sigmoid per-stream weights (matches WideResidualReader in modeling_nemochonk.py!) */
    float w0 = 1.0f / (1.0f + exp(-read_logit[0]));
    float w1 = 1.0f / (1.0f + exp(-read_logit[1]));
    float w2 = 1.0f / (1.0f + exp(-read_logit[2]));

    float sq_sum = 0.0f;
    for (uint d = tid; d < args.dim; d += 256u) {
        float v = w0 * streams[d] + w1 * streams[args.dim + d] + w2 * streams[2u * args.dim + d];
        out[d] = v;
        sq_sum += v * v;
    }

    threadgroup float red[8];
    float ssum = simd_sum(sq_sum);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv_rms = rsqrt(total_sq / float(args.dim) + args.norm_eps);

    for (uint d = tid; d < args.dim; d += 256u) {
        out[d] = out[d] * inv_rms * norm_w[d];
    }
}

/* ============================================================================
 * 8. 3-Stream WideResidual Write with Bounded Retention (max_forget=0.1)
 *    retention[s] = 1.0 - max_forget * sigmoid(-retention_logit[s])
 *    streams[s, d] = retention[s] * streams[s, d] + write_w[s] * sublayer_out[d]
 *    Grid: (ceil(dim / 256), 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
kernel void wide_residual_write(
    device       float         *streams         [[buffer(0)]], /* [3, dim] */
    const device float         *sublayer_out    [[buffer(1)]], /* [dim]    */
    const device float         *retention_logit [[buffer(2)]], /* [3]      */
    const device float         *write_logit     [[buffer(3)]], /* [3]      */
    constant     PrWideResArgs &args            [[buffer(4)]],
    uint                        gid             [[thread_position_in_grid]]
) {
    if (gid >= args.dim) return;
    float x = sublayer_out[gid];
    for (uint s = 0u; s < args.num_streams; s++) {
        float forget = args.max_forget / (1.0f + exp(retention_logit[s]));
        float ret = 1.0f - forget;
        float ww = 2.0f / (1.0f + exp(-write_logit[s]));
        uint idx = s * args.dim + gid;
        streams[idx] = ret * streams[idx] + ww * x;
    }
}

/* ============================================================================
 * 9. Trunk BF16 Matvec (Branch-free 1 row/SIMD + 4x K-unroll, 1 KiB/iter per SIMD-group)
 *    Grid: (ceil(M / 4), 1, 1), TG: (128, 1, 1) -> 4 rows per TG
 *    Max memory-level parallelism with zero branch divergence inside the inner loop.
 * ============================================================================ */
kernel void bf16_matvec(
    const device bfloat4          *W    [[buffer(0)]], /* [M, K/4] bfloat4 */
    const device float4           *x    [[buffer(1)]], /* [K/4] float4     */
    constant     PrBf16MatvecArgs &args [[buffer(2)]],
    device       float            *out  [[buffer(3)]], /* [M] float        */
    uint                           tg_id   [[threadgroup_position_in_grid]],
    uint                           simd_id [[simdgroup_index_in_threadgroup]],
    uint                           lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= args.M) return;

    const uint k4 = args.K >> 2u;
    const device bfloat4 *w_row = W + (uint64_t)row * k4;

    float4 acc = float4(0.0f);
    uint i = lane;
    for (; i + 96u < k4; i += 128u) {
        acc += float4(w_row[i])        * x[i];
        acc += float4(w_row[i + 32u])  * x[i + 32u];
        acc += float4(w_row[i + 64u])  * x[i + 64u];
        acc += float4(w_row[i + 96u])  * x[i + 96u];
    }
    for (; i < k4; i += 32u) {
        acc += float4(w_row[i]) * x[i];
    }

    float sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (lane == 0u) {
        if (args.mode == PR_MATVEC_ACCUM) {
            out[row] += sum;
        } else if (args.mode == PR_MATVEC_CLAMPED_RELU2) {
            out[row] = clamped_squared_relu(sum, args.clamp_scale);
        } else {
            out[row] = sum;
        }
    }
}

/* ============================================================================
 * 10. GDP Causal Depthwise Conv1D (k=4) + SiLU + Optional Per-Head L2-Norm
 *     Grid: (channels / head_dim, 1, 1), TG: (head_dim, 1, 1) -> 1 TG per head!
 *     conv_state: [3, channels] fp32 rolling history (t-3, t-2, t-1), updated in-place
 *     conv_w:     [channels, 4] bfloat (kernel taps w[0..3] for t-3, t-2, t-1, t)
 *     x_in:       [channels] fp32 raw projection at time t
 *     out:        [channels] fp32 post-conv + SiLU (+ L2-norm if apply_l2norm == 1)
 * ============================================================================ */
kernel void gdp_conv1d_silu_l2norm(
    device       float             *conv_state [[buffer(0)]],
    const device bfloat            *conv_w     [[buffer(1)]],
    const device float             *x_in       [[buffer(2)]],
    constant     PrGdpConvNormArgs &args       [[buffer(3)]],
    device       float             *out        [[buffer(4)]],
    uint                            head       [[threadgroup_position_in_grid]],
    uint                            tid        [[thread_position_in_threadgroup]]
) {
    const uint ch = head * args.head_dim + tid;
    if (ch >= args.channels || tid >= args.head_dim) return;

    const uint C = args.channels;
    float s0 = conv_state[0u * C + ch]; /* t-3 */
    float s1 = conv_state[1u * C + ch]; /* t-2 */
    float s2 = conv_state[2u * C + ch]; /* t-1 */
    float xt = x_in[ch];                /* t   */

    /* Shift rolling history buffer */
    conv_state[0u * C + ch] = s1;
    conv_state[1u * C + ch] = s2;
    conv_state[2u * C + ch] = xt;

    const device bfloat *w = conv_w + (uint64_t)ch * 4u;
    float c_val = float(w[0]) * s0 + float(w[1]) * s1 + float(w[2]) * s2 + float(w[3]) * xt;
    float act   = c_val / (1.0f + exp(-c_val)); /* SiLU */

    if (args.apply_l2norm == 0u) {
        out[ch] = act;
        return;
    }

    threadgroup float red[4]; /* head_dim <= 128 => <= 4 SIMD-groups */
    float sq = act * act;
    float ssum = simd_sum(sq);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (args.head_dim + 31u) >> 5u;
    float total_sq = 0.0f;
    for (uint i = 0u; i < n_sg; i++) total_sq += red[i];
    /* apply_l2norm == 2 (GDP q) also applies Dk^-0.5 scaling! */
    float scale = (args.apply_l2norm == 2u) ? rsqrt(float(args.head_dim)) : 1.0f;
    out[ch] = act * rsqrt(total_sq + args.eps) * scale;
}

/* ============================================================================
 * 11. GDP Beta (sigmoid) & Decay (exp(-exp(A_log) * softplus(raw + dt_bias)))
 *     Grid: (1, 1, 1), TG: (128, 1, 1)
 * ============================================================================ */
kernel void gdp_gate_decay(
    const device float              *beta_raw  [[buffer(0)]], /* [P * H = 72] */
    const device float              *decay_raw [[buffer(1)]], /* [H = 24]     */
    const device bfloat             *A_log     [[buffer(2)]], /* [H = 24]     */
    const device bfloat             *dt_bias   [[buffer(3)]], /* [H = 24]     */
    constant     PrGdpGateDecayArgs &args      [[buffer(4)]],
    device       float              *beta_out  [[buffer(5)]],
    device       float              *decay_out [[buffer(6)]],
    uint                             tid       [[thread_position_in_threadgroup]]
) {
    uint total_beta = args.n_heads * args.num_p;
    if (tid < total_beta) {
        beta_out[tid] = 1.0f / (1.0f + exp(-beta_raw[tid]));
    }
    if (tid < args.n_heads) {
        float x = decay_raw[tid] + float(dt_bias[tid]);
        /* Numerically stable softplus(x) = log(1 + exp(x)) */
        float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
        float A  = exp(float(A_log[tid]));
        decay_out[tid] = exp(-A * sp);
    }
}

/* ============================================================================
 * 12. Standalone RMSNorm (routed_expert_norm [768], final norm [3072])
 *     Grid: (1, 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
kernel void rmsnorm_1d(
    const device float      *x      [[buffer(0)]],
    const device bfloat     *weight [[buffer(1)]],
    constant     PrNormArgs &args   [[buffer(2)]],
    device       float      *out    [[buffer(3)]],
    uint                     tid    [[thread_position_in_threadgroup]]
) {
    float sq = 0.0f;
    for (uint i = tid; i < args.dim; i += 256u) {
        float v = x[i];
        sq += v * v;
    }
    threadgroup float red[8];
    float ssum = simd_sum(sq);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv_rms = rsqrt(total_sq / float(args.dim) + args.eps);
    for (uint i = tid; i < args.dim; i += 256u) {
        out[i] = x[i] * inv_rms * float(weight[i]);
    }
}

/* ============================================================================
 * 13. LayerNorm with Bias (DSA indexer q_input_norm [3072] & k_norm [128])
 *     Grid: (1, 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
kernel void layernorm_bias(
    const device float      *x      [[buffer(0)]],
    const device bfloat     *weight [[buffer(1)]],
    const device bfloat     *bias   [[buffer(2)]],
    constant     PrNormArgs &args   [[buffer(3)]],
    device       float      *out    [[buffer(4)]],
    uint                     tid    [[thread_position_in_threadgroup]]
) {
    float sum = 0.0f;
    for (uint i = tid; i < args.dim; i += 256u) sum += x[i];
    threadgroup float red[8];
    float ssum = simd_sum(sum);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(args.dim);

    float var = 0.0f;
    for (uint i = tid; i < args.dim; i += 256u) {
        float d = x[i] - mean;
        var += d * d;
    }
    float vsum = simd_sum(var);
    if ((tid & 31u) == 0u) red[tid >> 5u] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(args.dim) + args.eps);

    for (uint i = tid; i < args.dim; i += 256u) {
        out[i] = (x[i] - mean) * inv_std * float(weight[i]) + float(bias[i]);
    }
}

/* ============================================================================
 * 14. Exact GPU Top-K Selection (DSA Lightning Indexer top-2048)
 *     32-step monotonic binary search on IEEE-754 order-preserving uint32 keys,
 *     followed by 2-pass exact compaction (> thresh, then == thresh up to top_k).
 *     Zero host round-trip, O(1) shared memory, handles any seq_len up to 1M!
 *     Grid: (1, 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
static inline uint float_to_sortable_u32(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void dsa_topk_select(
    const device float      *scores  [[buffer(0)]],
    constant     PrTopkArgs &args    [[buffer(1)]],
    device       uint32_t   *sel_idx [[buffer(2)]],
    uint                     tid     [[thread_position_in_threadgroup]]
) {
    const uint N = args.seq_len;
    const uint K = min(args.top_k, N);
    if (N <= args.top_k) {
        for (uint i = tid; i < N; i += 256u) sel_idx[i] = i;
        return;
    }

    threadgroup uint red[8];
    threadgroup atomic_uint out_pos;

    uint lo = 0u;
    uint hi = 0xFFFFFFFFu;
    for (uint bit = 0u; bit < 32u; bit++) {
        uint mid = lo + ((hi - lo) >> 1u) + 1u;
        if (bit == 31u && lo == hi) mid = lo;
        uint cnt = 0u;
        for (uint i = tid; i < N; i += 256u) {
            if (float_to_sortable_u32(scores[i]) >= mid) cnt++;
        }
        uint sc = simd_sum(cnt);
        if ((tid & 31u) == 0u) red[tid >> 5u] = sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
        if (total >= K) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
        if (lo == hi) break;
    }

    if (tid == 0u) {
        atomic_store_explicit(&out_pos, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thresh = lo;
    /* Pass 1: emit all strictly greater than threshold */
    for (uint i = tid; i < N; i += 256u) {
        if (float_to_sortable_u32(scores[i]) > thresh) {
            uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
            if (pos < K) sel_idx[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Pass 2: fill remaining slots with ties equal to threshold */
    for (uint i = tid; i < N; i += 256u) {
        if (float_to_sortable_u32(scores[i]) == thresh) {
            uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
            if (pos < K) sel_idx[pos] = i;
        }
    }
}

/* ============================================================================
 * 15. Initialize 3-Stream WideResidual from BF16 Token Embedding Row
 *     Broadcasts embed_row to ALL num_streams (matches modeling_nemochonk.py:846!).
 *     Grid: (ceil(dim / 256), 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
kernel void embed_bf16_to_streams(
    const device bfloat        *embed_row [[buffer(0)]], /* [dim]    */
    constant     PrWideResArgs &args      [[buffer(1)]],
    device       float         *streams   [[buffer(2)]], /* [3, dim] */
    uint                        gid       [[thread_position_in_grid]]
) {
    if (gid >= args.dim) return;
    float v = float(embed_row[gid]);
    for (uint s = 0u; s < args.num_streams; s++) {
        streams[s * args.dim + gid] = v;
    }
}

/* ============================================================================
 * 16. 3-Stream WideResidual Read + Fused RMSNorm (BF16 weights direct from trunk.bin)
 * ============================================================================ */
kernel void wide_residual_read_norm_bf16(
    const device float         *streams    [[buffer(0)]],
    const device bfloat        *read_logit [[buffer(1)]],
    const device bfloat        *norm_w     [[buffer(2)]],
    constant     PrWideResArgs &args       [[buffer(3)]],
    device       float         *out        [[buffer(4)]],
    uint                        tid        [[thread_position_in_threadgroup]]
) {
    float w0 = 1.0f / (1.0f + exp(-float(read_logit[0])));
    float w1 = 1.0f / (1.0f + exp(-float(read_logit[1])));
    float w2 = 1.0f / (1.0f + exp(-float(read_logit[2])));

    float sq_sum = 0.0f;
    for (uint d = tid; d < args.dim; d += 256u) {
        float v = w0 * streams[d] + w1 * streams[args.dim + d] + w2 * streams[2u * args.dim + d];
        out[d] = v;
        sq_sum += v * v;
    }

    threadgroup float red[8];
    float ssum = simd_sum(sq_sum);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv_rms = rsqrt(total_sq / float(args.dim) + args.norm_eps);

    for (uint d = tid; d < args.dim; d += 256u) {
        out[d] = out[d] * inv_rms * float(norm_w[d]);
    }
}

/* ============================================================================
 * 17. 3-Stream WideResidual Write (BF16 retention_logit & write_logit from trunk.bin)
 * ============================================================================ */
kernel void wide_residual_write_bf16(
    device       float         *streams         [[buffer(0)]],
    const device float         *sublayer_out    [[buffer(1)]],
    const device bfloat        *retention_logit [[buffer(2)]],
    const device bfloat        *write_logit     [[buffer(3)]],
    constant     PrWideResArgs &args            [[buffer(4)]],
    uint                        gid             [[thread_position_in_grid]]
) {
    if (gid >= args.dim) return;
    float x = sublayer_out[gid];
    for (uint s = 0u; s < args.num_streams; s++) {
        float forget = args.max_forget / (1.0f + exp(float(retention_logit[s])));
        float ret = 1.0f - forget;
        float ww  = 2.0f / (1.0f + exp(-float(write_logit[s])));
        uint idx  = s * args.dim + gid;
        streams[idx] = ret * streams[idx] + ww * x;
    }
}

/* ============================================================================
 * 18. GDP P=3 Step with BF16 o_norm direct from trunk.bin (Head-before-Householder + gate-before-norm)
 * ============================================================================ */
kernel void gdp_recurrent_step_r3_bf16(
    device       float         *state [[buffer(0)]],
    const device float         *q     [[buffer(1)]],
    const device float         *k     [[buffer(2)]],
    const device float         *v     [[buffer(3)]],
    const device float         *beta  [[buffer(4)]],
    const device float         *decay [[buffer(5)]],
    const device float         *gate  [[buffer(6)]],
    const device bfloat        *onorm [[buffer(7)]],
    constant     PrGdpStepArgs &args  [[buffer(8)]],
    device       float         *out   [[buffer(9)]],
    uint                        head  [[threadgroup_position_in_grid]],
    uint                        tid   [[thread_position_in_threadgroup]]
) {
    if (head >= args.n_heads) return;

    const uint Dk = args.qk_dim;
    const uint Dv = args.v_dim;
    device float *S_h = state + (uint64_t)head * Dk * Dv;

    float s_row[64];
    float g = decay[head];

    if (tid < Dk) {
        device float *row_ptr = S_h + (uint64_t)tid * Dv;
        for (uint j = 0u; j < Dv; j++) s_row[j] = row_ptr[j] * g;
    }

    threadgroup float sk[128];
    threadgroup float pred[64];
    threadgroup float red_buf[128];

    for (uint p = 0u; p < args.num_p; p++) {
        const device float *k_p = k + ((uint64_t)head * args.num_p + p) * Dk;
        const device float *v_p = v + ((uint64_t)head * args.num_p + p) * Dv;
        float b_p = beta[head * args.num_p + p];

        if (tid < Dk) sk[tid] = k_p[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ki = (tid < Dk) ? sk[tid] : 0.0f;
        for (uint j = 0u; j < Dv; j++) {
            float prod = (tid < Dk) ? (s_row[j] * ki) : 0.0f;
            float ssum = simd_sum(prod);
            if ((tid & 31u) == 0u) red_buf[tid >> 5u] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) pred[j] = red_buf[0] + red_buf[1] + red_buf[2] + red_buf[3];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < Dk) {
            float bk = b_p * ki;
            for (uint j = 0u; j < Dv; j++) s_row[j] += bk * (v_p[j] - pred[j]);
        }
    }

    const device float *q_h = q + (uint64_t)head * Dk;
    if (tid < Dk) {
        sk[tid] = q_h[tid];
        device float *row_ptr = S_h + (uint64_t)tid * Dv;
        for (uint j = 0u; j < Dv; j++) row_ptr[j] = s_row[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qi = (tid < Dk) ? sk[tid] : 0.0f;
    for (uint j = 0u; j < Dv; j++) {
        float prod = (tid < Dk) ? (s_row[j] * qi) : 0.0f;
        float ssum = simd_sum(prod);
        if ((tid & 31u) == 0u) red_buf[tid >> 5u] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) pred[j] = red_buf[0] + red_buf[1] + red_buf[2] + red_buf[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < Dv) {
        uint off = head * Dv + tid;
        float g_in = gate[off];
        float silu_g = g_in / (1.0f + exp(-g_in));
        float u_val = pred[tid] * silu_g;
        float ssum = simd_sum(u_val * u_val);
        if ((tid & 31u) == 0u) red_buf[tid >> 5u] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((red_buf[0] + red_buf[1]) / float(Dv) + args.norm_eps);
        out[off] = (u_val * inv_rms) * float(onorm[off]);
    }
}

/* ============================================================================
 * 19. Append Token's Indexer Key + MQA K/V into SparseMQA Caches at Slot `pos`
 *     Grid: (1, 1, 1), TG: (256, 1, 1)
 * ============================================================================ */
kernel void kv_cache_append(
    const device float          *k_idx_in    [[buffer(0)]], /* [128] */
    const device float          *k_in        [[buffer(1)]], /* [256] */
    const device float          *v_in        [[buffer(2)]], /* [256] */
    constant     PrKvAppendArgs &args        [[buffer(3)]],
    device       half           *k_idx_cache [[buffer(4)]], /* [max_seq, 128] FP16 */
    device       half           *k_cache     [[buffer(5)]], /* [max_seq, 256] FP16 */
    device       half           *v_cache     [[buffer(6)]], /* [max_seq, 256] FP16 */
    uint                         tid         [[thread_position_in_threadgroup]]
) {
    if (tid < args.idx_dim) {
        k_idx_cache[(uint64_t)args.pos * args.idx_dim + tid] = half(k_idx_in[tid]);
    }
    if (tid < args.kv_dim) {
        uint64_t off = (uint64_t)args.pos * args.kv_dim + tid;
        k_cache[off] = half(k_in[tid]);
        v_cache[off] = half(v_in[tid]);
    }
}

/* ============================================================================
 * 20. Official MXFP8 (OCP FP8 E4M3FN + UE8M0 block-32 scale) Trunk Matvec
 *     Payload layout at W_base:
 *       [0 .. M*K)            : U8 FP8 E4M3FN weights [M, K]
 *       [M*K .. M*K + M*K/32) : U8 UE8M0 block scales [M, K/32]
 *     Grid: (ceil(M / 4), 1, 1), TG: (128, 1, 1) -> 4 SIMD-groups (4 rows) per TG
 *     4 lanes cover 1 block (32 weights = 8 weights/lane = 2 x uchar4);
 *     32 lanes cover 8 blocks (256 weights = 256B coalesced) per iteration!
 * ============================================================================ */
/* 256-entry constant-cache FP8 E4M3FN lookup table (inspired by Lunelette; 3.6% faster on M5!) */
constant float kFp8E4M3[256] = {
    0x0p+0f, 0x1p-9f, 0x1p-8f, 0x1.8p-8f, 0x1p-7f, 0x1.4p-7f, 0x1.8p-7f, 0x1.cp-7f,
    0x1p-6f, 0x1.2p-6f, 0x1.4p-6f, 0x1.6p-6f, 0x1.8p-6f, 0x1.ap-6f, 0x1.cp-6f, 0x1.ep-6f,
    0x1p-5f, 0x1.2p-5f, 0x1.4p-5f, 0x1.6p-5f, 0x1.8p-5f, 0x1.ap-5f, 0x1.cp-5f, 0x1.ep-5f,
    0x1p-4f, 0x1.2p-4f, 0x1.4p-4f, 0x1.6p-4f, 0x1.8p-4f, 0x1.ap-4f, 0x1.cp-4f, 0x1.ep-4f,
    0x1p-3f, 0x1.2p-3f, 0x1.4p-3f, 0x1.6p-3f, 0x1.8p-3f, 0x1.ap-3f, 0x1.cp-3f, 0x1.ep-3f,
    0x1p-2f, 0x1.2p-2f, 0x1.4p-2f, 0x1.6p-2f, 0x1.8p-2f, 0x1.ap-2f, 0x1.cp-2f, 0x1.ep-2f,
    0x1p-1f, 0x1.2p-1f, 0x1.4p-1f, 0x1.6p-1f, 0x1.8p-1f, 0x1.ap-1f, 0x1.cp-1f, 0x1.ep-1f,
    0x1p+0f, 0x1.2p+0f, 0x1.4p+0f, 0x1.6p+0f, 0x1.8p+0f, 0x1.ap+0f, 0x1.cp+0f, 0x1.ep+0f,
    0x1p+1f, 0x1.2p+1f, 0x1.4p+1f, 0x1.6p+1f, 0x1.8p+1f, 0x1.ap+1f, 0x1.cp+1f, 0x1.ep+1f,
    0x1p+2f, 0x1.2p+2f, 0x1.4p+2f, 0x1.6p+2f, 0x1.8p+2f, 0x1.ap+2f, 0x1.cp+2f, 0x1.ep+2f,
    0x1p+3f, 0x1.2p+3f, 0x1.4p+3f, 0x1.6p+3f, 0x1.8p+3f, 0x1.ap+3f, 0x1.cp+3f, 0x1.ep+3f,
    0x1p+4f, 0x1.2p+4f, 0x1.4p+4f, 0x1.6p+4f, 0x1.8p+4f, 0x1.ap+4f, 0x1.cp+4f, 0x1.ep+4f,
    0x1p+5f, 0x1.2p+5f, 0x1.4p+5f, 0x1.6p+5f, 0x1.8p+5f, 0x1.ap+5f, 0x1.cp+5f, 0x1.ep+5f,
    0x1p+6f, 0x1.2p+6f, 0x1.4p+6f, 0x1.6p+6f, 0x1.8p+6f, 0x1.ap+6f, 0x1.cp+6f, 0x1.ep+6f,
    0x1p+7f, 0x1.2p+7f, 0x1.4p+7f, 0x1.6p+7f, 0x1.8p+7f, 0x1.ap+7f, 0x1.cp+7f, 0x1.ep+7f,
    0x1p+8f, 0x1.2p+8f, 0x1.4p+8f, 0x1.6p+8f, 0x1.8p+8f, 0x1.ap+8f, 0x1.cp+8f, 0.0f,
    -0x0p+0f, -0x1p-9f, -0x1p-8f, -0x1.8p-8f, -0x1p-7f, -0x1.4p-7f, -0x1.8p-7f, -0x1.cp-7f,
    -0x1p-6f, -0x1.2p-6f, -0x1.4p-6f, -0x1.6p-6f, -0x1.8p-6f, -0x1.ap-6f, -0x1.cp-6f, -0x1.ep-6f,
    -0x1p-5f, -0x1.2p-5f, -0x1.4p-5f, -0x1.6p-5f, -0x1.8p-5f, -0x1.ap-5f, -0x1.cp-5f, -0x1.ep-5f,
    -0x1p-4f, -0x1.2p-4f, -0x1.4p-4f, -0x1.6p-4f, -0x1.8p-4f, -0x1.ap-4f, -0x1.cp-4f, -0x1.ep-4f,
    -0x1p-3f, -0x1.2p-3f, -0x1.4p-3f, -0x1.6p-3f, -0x1.8p-3f, -0x1.ap-3f, -0x1.cp-3f, -0x1.ep-3f,
    -0x1p-2f, -0x1.2p-2f, -0x1.4p-2f, -0x1.6p-2f, -0x1.8p-2f, -0x1.ap-2f, -0x1.cp-2f, -0x1.ep-2f,
    -0x1p-1f, -0x1.2p-1f, -0x1.4p-1f, -0x1.6p-1f, -0x1.8p-1f, -0x1.ap-1f, -0x1.cp-1f, -0x1.ep-1f,
    -0x1p+0f, -0x1.2p+0f, -0x1.4p+0f, -0x1.6p+0f, -0x1.8p+0f, -0x1.ap+0f, -0x1.cp+0f, -0x1.ep+0f,
    -0x1p+1f, -0x1.2p+1f, -0x1.4p+1f, -0x1.6p+1f, -0x1.8p+1f, -0x1.ap+1f, -0x1.cp+1f, -0x1.ep+1f,
    -0x1p+2f, -0x1.2p+2f, -0x1.4p+2f, -0x1.6p+2f, -0x1.8p+2f, -0x1.ap+2f, -0x1.cp+2f, -0x1.ep+2f,
    -0x1p+3f, -0x1.2p+3f, -0x1.4p+3f, -0x1.6p+3f, -0x1.8p+3f, -0x1.ap+3f, -0x1.cp+3f, -0x1.ep+3f,
    -0x1p+4f, -0x1.2p+4f, -0x1.4p+4f, -0x1.6p+4f, -0x1.8p+4f, -0x1.ap+4f, -0x1.cp+4f, -0x1.ep+4f,
    -0x1p+5f, -0x1.2p+5f, -0x1.4p+5f, -0x1.6p+5f, -0x1.8p+5f, -0x1.ap+5f, -0x1.cp+5f, -0x1.ep+5f,
    -0x1p+6f, -0x1.2p+6f, -0x1.4p+6f, -0x1.6p+6f, -0x1.8p+6f, -0x1.ap+6f, -0x1.cp+6f, -0x1.ep+6f,
    -0x1p+7f, -0x1.2p+7f, -0x1.4p+7f, -0x1.6p+7f, -0x1.8p+7f, -0x1.ap+7f, -0x1.cp+7f, -0x1.ep+7f,
    -0x1p+8f, -0x1.2p+8f, -0x1.4p+8f, -0x1.6p+8f, -0x1.8p+8f, -0x1.ap+8f, -0x1.cp+8f, 0.0f,
};

static inline float fp8_e4m3_to_float(uchar b) {
    return kFp8E4M3[b];
}

kernel void fp8_e4m3_matvec(
    const device uchar            *W_base [[buffer(0)]], /* [M*K] weights + [M*K/32] scales */
    const device float4           *x4     [[buffer(1)]], /* [K/4] float4                    */
    constant     PrBf16MatvecArgs &args   [[buffer(2)]],
    device       float            *out    [[buffer(3)]], /* [M] float                       */
    uint                           tg_id   [[threadgroup_position_in_grid]],
    uint                           simd_id [[simdgroup_index_in_threadgroup]],
    uint                           lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= args.M) return;

    const uint K = args.K;
    const uint n_blocks = K >> 5u; /* K / 32 */
    const device uchar4 *w_row4 = reinterpret_cast<const device uchar4 *>(
        W_base + (uint64_t)row * K);
    const device uchar  *s_row  = W_base + (uint64_t)args.M * K + (uint64_t)row * n_blocks;

    const uint blk_in_wave = lane >> 2u; /* 0..7 */
    const uint q_in_blk    = lane & 3u;  /* 0..3 (8 weights = 2 x uchar4 per lane) */

    float acc = 0.0f;
    for (uint blk = blk_in_wave; blk < n_blocks; blk += 8u) {
        uint   w4i = blk * 8u + q_in_blk * 2u;
        uchar4 p0  = w_row4[w4i];
        uchar4 p1  = w_row4[w4i + 1u];
        float  sc  = ue8m0_to_float(s_row[blk]);

        float4 wf0 = float4(fp8_e4m3_to_float(p0.x), fp8_e4m3_to_float(p0.y),
                            fp8_e4m3_to_float(p0.z), fp8_e4m3_to_float(p0.w));
        float4 wf1 = float4(fp8_e4m3_to_float(p1.x), fp8_e4m3_to_float(p1.y),
                            fp8_e4m3_to_float(p1.z), fp8_e4m3_to_float(p1.w));
        acc += sc * (dot(wf0, x4[w4i]) + dot(wf1, x4[w4i + 1u]));
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (args.mode == PR_MATVEC_ACCUM) {
            out[row] += sum;
        } else if (args.mode == PR_MATVEC_CLAMPED_RELU2) {
            out[row] = clamped_squared_relu(sum, args.clamp_scale);
        } else {
            out[row] = sum;
        }
    }
}

/* ============================================================================
 * ============================================================================
 * BATCHED PREFILL KERNELS (B tokens per dispatch — M5 high-throughput prefill)
 * ============================================================================
 * ============================================================================ */

/* 21. Batched Embed BF16 -> 3-Stream WideResidual: Grid (ceil(dim/256), B, 1) */
kernel void embed_bf16_to_streams_batch(
    const device bfloat        *embed_rows [[buffer(0)]], /* [B, dim] */
    constant     PrWideResArgs &args       [[buffer(1)]],
    device       float         *streams    [[buffer(2)]], /* [B, 3, dim] */
    uint2                       tg_id      [[threadgroup_position_in_grid]],
    uint                        tid        [[thread_index_in_threadgroup]]
) {
    const uint d = tg_id.x * 256u + tid;
    const uint t = tg_id.y;
    if (d >= args.dim) return;
    float v = float(embed_rows[(uint64_t)t * args.dim + d]);
    device float *st = streams + (uint64_t)t * args.num_streams * args.dim;
    for (uint s = 0u; s < args.num_streams; s++) {
        st[s * args.dim + d] = v;
    }
}

/* 22. Batched 3-Stream WideResidual Read + Fused RMSNorm: Grid (1, B, 1), TG (256, 1, 1) */
kernel void wide_residual_read_norm_bf16_batch(
    const device float         *streams    [[buffer(0)]], /* [B, 3, dim] */
    const device bfloat        *read_logit [[buffer(1)]], /* [3] */
    const device bfloat        *norm_w     [[buffer(2)]], /* [dim] */
    constant     PrWideResArgs &args       [[buffer(3)]],
    device       float         *out        [[buffer(4)]], /* [B, dim] */
    uint2                       tg_id      [[threadgroup_position_in_grid]],
    uint                        tid        [[thread_index_in_threadgroup]]
) {
    const uint t = tg_id.y;
    const device float *st = streams + (uint64_t)t * args.num_streams * args.dim;
    device float       *yo = out     + (uint64_t)t * args.dim;

    float w0 = 1.0f / (1.0f + exp(-float(read_logit[0])));
    float w1 = 1.0f / (1.0f + exp(-float(read_logit[1])));
    float w2 = 1.0f / (1.0f + exp(-float(read_logit[2])));

    float sq_sum = 0.0f;
    for (uint d = tid; d < args.dim; d += 256u) {
        float x = w0 * st[d] + w1 * st[args.dim + d] + w2 * st[2u * args.dim + d];
        yo[d] = x;
        sq_sum += x * x;
    }
    threadgroup float red[8];
    float ssum = simd_sum(sq_sum);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv_rms = rsqrt(total_sq / float(args.dim) + args.norm_eps);
    for (uint d = tid; d < args.dim; d += 256u) {
        yo[d] = yo[d] * inv_rms * float(norm_w[d]);
    }
}

/* 23. Batched 3-Stream WideResidual Write: Grid (ceil(dim/256), B, 1), TG (256, 1, 1) */
kernel void wide_residual_write_bf16_batch(
    device       float         *streams         [[buffer(0)]], /* [B, 3, dim] */
    const device float         *sublayer_out    [[buffer(1)]], /* [B, dim] */
    const device bfloat        *retention_logit [[buffer(2)]], /* [3] */
    const device bfloat        *write_logit     [[buffer(3)]], /* [3] */
    constant     PrWideResArgs &args            [[buffer(4)]],
    uint2                       tg_id           [[threadgroup_position_in_grid]],
    uint                        tid             [[thread_index_in_threadgroup]]
) {
    const uint d = tg_id.x * 256u + tid;
    const uint t = tg_id.y;
    if (d >= args.dim) return;
    float x = sublayer_out[(uint64_t)t * args.dim + d];
    device float *st = streams + (uint64_t)t * args.num_streams * args.dim;
    for (uint s = 0u; s < args.num_streams; s++) {
        float forget = args.max_forget / (1.0f + exp(float(retention_logit[s])));
        float ret = 1.0f - forget;
        float ww  = 2.0f / (1.0f + exp(-float(write_logit[s])));
        uint idx  = s * args.dim + d;
        st[idx] = ret * st[idx] + ww * x;
    }
}

/* 24. Batched BF16 Trunk Matmul — Apple M5 GPU Neural Accelerators (mpp::tensor_ops::matmul2d 64x64x32)!
 *     BF16 weights x BF16 activations -> FP32 accumulate on dedicated M5 matrix hardware (~6.2 TFLOPS)!
 *     Grid: (ceil(M / 64), ceil(B / 64), 1), TG: (128, 1, 1) */
kernel void bf16_matmul_batch(
    const device bfloat4           *W4    [[buffer(0)]], /* [M, K/4] */
    const device float4            *X4    [[buffer(1)]], /* [B, K/4] */
    constant     PrMatmulBatchArgs &args  [[buffer(2)]],
    device       float             *out   [[buffer(3)]], /* [B, M]   */
    uint2                           tg_id [[threadgroup_position_in_grid]],
    uint                            tid   [[thread_index_in_threadgroup]]
) {
    const uint row_base = tg_id.x * 64u;
    const uint tok_base = tg_id.y * 64u;
    if (row_base >= args.M || tok_base >= args.B) return;

    const uint K4 = args.K >> 2u;
    const uint n_blocks = args.K >> 5u;

    threadgroup bfloat sW[64 * 32]; /* [64 rows, 32 K] */
    threadgroup bfloat sX[64 * 32]; /* [64 toks, 32 K] */

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(sX, extents<int32_t, 32, 64>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(sW, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint load_r = tid >> 1u; /* 0..63 */
    const uint load_h = tid & 1u;  /* 0..1 -> 16 elements = 4 x vec4 */

    for (uint blk = 0u; blk < n_blocks; blk++) {
        uint k4 = blk * 8u + load_h * 4u;
        uint k0 = load_h * 16u;

        uint gr = row_base + load_r;
        threadgroup bfloat *wd = sW + load_r * 32u + k0;
        if (gr < args.M) {
            const device bfloat4 *wr = W4 + (uint64_t)gr * K4 + k4;
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {
                bfloat4 w = wr[q];
                wd[q * 4u + 0u] = w.x; wd[q * 4u + 1u] = w.y;
                wd[q * 4u + 2u] = w.z; wd[q * 4u + 3u] = w.w;
            }
        } else {
            for (uint j = 0u; j < 16u; j++) wd[j] = bfloat(0.0f);
        }

        uint gt = tok_base + load_r;
        threadgroup bfloat *xd = sX + load_r * 32u + k0;
        if (gt < args.B) {
            const device float4 *xr = X4 + (uint64_t)gt * K4 + k4;
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {
                float4 x = xr[q];
                xd[q * 4u + 0u] = bfloat(x.x); xd[q * 4u + 1u] = bfloat(x.y);
                xd[q * 4u + 2u] = bfloat(x.z); xd[q * 4u + 3u] = bfloat(x.w);
            }
        } else {
            for (uint j = 0u; j < 16u; j++) xd[j] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gr = row_base + (uint)idx[0];
            uint gt = tok_base + (uint)idx[1];
            if (gr < args.M && gt < args.B) {
                float val = cT[i];
                uint64_t oidx = (uint64_t)gt * args.M + gr;
                if (args.mode == PR_MATVEC_ACCUM) {
                    out[oidx] += val;
                } else if (args.mode == PR_MATVEC_CLAMPED_RELU2) {
                    out[oidx] = clamped_squared_relu(val, args.clamp_scale);
                } else {
                    out[oidx] = val;
                }
            }
        }
    }
}

/* 25. Batched MXFP8 E4M3 Matmul — Apple M5 GPU Neural Accelerators (mpp::tensor_ops::matmul2d 64x64x32)!
 *     BK=32 matches 1 exact UE8M0 scale block; BF16 represents FP8 E4M3 + UE8M0 100% losslessly
 *     and runs on M5's dedicated per-core matrix accelerators at ~6.2 TFLOPS (2.4x faster than sg32)!
 *     Grid: (ceil(M / 64), ceil(B / 64), 1), TG: (128, 1, 1) */
kernel void fp8_e4m3_matmul_batch(
    const device uchar             *W_base [[buffer(0)]], /* [M*K] weights + [M*K/32] scales */
    const device float4            *X4     [[buffer(1)]], /* [B, K/4] */
    constant     PrMatmulBatchArgs &args   [[buffer(2)]],
    device       float             *out    [[buffer(3)]], /* [B, M]   */
    uint2                           tg_id  [[threadgroup_position_in_grid]],
    uint                            tid    [[thread_index_in_threadgroup]]
) {
    const uint row_base = tg_id.x * 64u;
    const uint tok_base = tg_id.y * 64u;
    if (row_base >= args.M || tok_base >= args.B) return;

    const uint K  = args.K;
    const uint K4 = K >> 2u;
    const uint n_blocks = K >> 5u;

    threadgroup bfloat sW[64 * 32];
    threadgroup bfloat sX[64 * 32];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(sX, extents<int32_t, 32, 64>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(sW, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint load_r = tid >> 1u; /* 0..63 */
    const uint load_h = tid & 1u;  /* 0..1  */
    const device uchar *S_base = W_base + (uint64_t)args.M * K;

    for (uint blk = 0u; blk < n_blocks; blk++) {
        uint k4 = blk * 8u + load_h * 4u;
        uint k0 = load_h * 16u;

        uint gr = row_base + load_r;
        threadgroup bfloat *wd = sW + load_r * 32u + k0;
        if (gr < args.M) {
            const device uchar4 *w_row4 = reinterpret_cast<const device uchar4 *>(
                W_base + (uint64_t)gr * K);
            float sc = ue8m0_to_float(S_base[(uint64_t)gr * n_blocks + blk]);
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {
                uchar4 p = w_row4[k4 + q];
                wd[q * 4u + 0u] = bfloat(sc * fp8_e4m3_to_float(p.x));
                wd[q * 4u + 1u] = bfloat(sc * fp8_e4m3_to_float(p.y));
                wd[q * 4u + 2u] = bfloat(sc * fp8_e4m3_to_float(p.z));
                wd[q * 4u + 3u] = bfloat(sc * fp8_e4m3_to_float(p.w));
            }
        } else {
            for (uint j = 0u; j < 16u; j++) wd[j] = bfloat(0.0f);
        }

        uint gt = tok_base + load_r;
        threadgroup bfloat *xd = sX + load_r * 32u + k0;
        if (gt < args.B) {
            const device float4 *xr = X4 + (uint64_t)gt * K4 + k4;
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {
                float4 x = xr[q];
                xd[q * 4u + 0u] = bfloat(x.x); xd[q * 4u + 1u] = bfloat(x.y);
                xd[q * 4u + 2u] = bfloat(x.z); xd[q * 4u + 3u] = bfloat(x.w);
            }
        } else {
            for (uint j = 0u; j < 16u; j++) xd[j] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gr = row_base + (uint)idx[0];
            uint gt = tok_base + (uint)idx[1];
            if (gr < args.M && gt < args.B) {
                float val = cT[i];
                uint64_t oidx = (uint64_t)gt * args.M + gr;
                if (args.mode == PR_MATVEC_ACCUM) {
                    out[oidx] += val;
                } else if (args.mode == PR_MATVEC_CLAMPED_RELU2) {
                    out[oidx] = clamped_squared_relu(val, args.clamp_scale);
                } else {
                    out[oidx] = val;
                }
            }
        }
    }
}

/* 26. Batched RMSNorm 1D (BF16 weight): Grid (1, B, 1), TG (256, 1, 1) */
kernel void rmsnorm_1d_bf16_batch(
    const device float      *x      [[buffer(0)]], /* [B, dim] */
    const device bfloat     *weight [[buffer(1)]], /* [dim]    */
    constant     PrNormArgs &args   [[buffer(2)]],
    device       float      *out    [[buffer(3)]], /* [B, dim] */
    uint2                    tg_id  [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]]
) {
    const uint t = tg_id.y;
    const device float *xt = x   + (uint64_t)t * args.dim;
    device       float *yt = out + (uint64_t)t * args.dim;
    float sq = 0.0f;
    for (uint d = tid; d < args.dim; d += 256u) { float v = xt[d]; sq += v * v; }
    threadgroup float red[8];
    float ss = simd_sum(sq);
    if ((tid & 31u) == 0u) red[tid >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv = rsqrt(tot / float(args.dim) + args.eps);
    for (uint d = tid; d < args.dim; d += 256u) { yt[d] = xt[d] * inv * float(weight[d]); }
}

/* 27. Batched LayerNorm with Bias (BF16 weight & bias): Grid (1, B, 1), TG (256, 1, 1) */
kernel void layernorm_bias_bf16_batch(
    const device float      *x      [[buffer(0)]], /* [B, dim] */
    const device bfloat     *weight [[buffer(1)]],
    const device bfloat     *bias   [[buffer(2)]],
    constant     PrNormArgs &args   [[buffer(3)]],
    device       float      *out    [[buffer(4)]], /* [B, dim] */
    uint2                    tg_id  [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]]
) {
    const uint t = tg_id.y;
    const device float *xt = x   + (uint64_t)t * args.dim;
    device       float *yt = out + (uint64_t)t * args.dim;
    float sum = 0.0f;
    for (uint d = tid; d < args.dim; d += 256u) sum += xt[d];
    threadgroup float red[8];
    float s1 = simd_sum(sum);
    if ((tid & 31u) == 0u) red[tid >> 5u] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(args.dim);
    float var = 0.0f;
    for (uint d = tid; d < args.dim; d += 256u) { float df = xt[d] - mean; var += df * df; }
    float s2 = simd_sum(var);
    if ((tid & 31u) == 0u) red[tid >> 5u] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(args.dim) + args.eps);
    for (uint d = tid; d < args.dim; d += 256u) {
        yt[d] = (xt[d] - mean) * inv_std * float(weight[d]) + float(bias[d]);
    }
}

/* 28. Batched MoE Router Top-K: Grid (1, B, 1), TG (256, 1, 1) */
kernel void moe_router_topk_sigmoid_batch(
    const device float        *logits      [[buffer(0)]], /* [B, 512] */
    const device float        *biases      [[buffer(1)]], /* [512]    */
    constant     PrRouterArgs &args        [[buffer(2)]],
    device       uint32_t     *out_ids     [[buffer(3)]], /* [B, 10]  */
    device       float        *out_weights [[buffer(4)]], /* [B, 10]  */
    uint2                      tg_id       [[threadgroup_position_in_grid]],
    uint                       tid         [[thread_index_in_threadgroup]]
) {
    const uint t = tg_id.y;
    const device float    *lt = logits      + (uint64_t)t * args.num_experts;
    device       uint32_t *it = out_ids     + (uint64_t)t * args.top_k;
    device       float    *wt = out_weights + (uint64_t)t * args.top_k;

    threadgroup float s_sig[PR_EXPERTS_PER_LAYER];
    threadgroup float s_sel[PR_EXPERTS_PER_LAYER];
    for (uint i = tid; i < args.num_experts; i += 256u) {
        float sig = 1.0f / (1.0f + exp(-lt[i]));
        s_sig[i] = sig;
        s_sel[i] = sig + biases[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < args.top_k; k++) {
            float best_val = -1e30f;
            uint  best_idx = 0u;
            for (uint i = 0u; i < args.num_experts; i++) {
                float v = s_sel[i];
                if (v > best_val) { best_val = v; best_idx = i; }
            }
            s_sel[best_idx] = -1e30f;
            it[k] = best_idx;
            float w = s_sig[best_idx];
            wt[k] = w;
            w_sum += w;
        }
        float inv_sum = (w_sum > 0.0f) ? (args.routed_scale / w_sum) : 0.0f;
        for (uint k = 0u; k < args.top_k; k++) wt[k] *= inv_sum;
    }
}

/* 29. Batched GDP Causal Conv1D (k=4) + SiLU + Optional Per-Head L2-Norm
 *     Keeps 3-tap history in registers across all B tokens! Grid (n_heads, 1, 1), TG (head_dim, 1, 1) */
kernel void gdp_conv_norm_batch(
    device       float              *conv_state [[buffer(0)]], /* [3, channels] */
    const device bfloat             *conv_w     [[buffer(1)]], /* [channels, 4] */
    const device float              *x_in       [[buffer(2)]], /* [B, channels] */
    constant     PrGdpConvBatchArgs &args       [[buffer(3)]],
    device       float              *out        [[buffer(4)]], /* [B, channels] */
    uint                             head_id    [[threadgroup_position_in_grid]],
    uint                             tid        [[thread_position_in_threadgroup]]
) {
    const uint ch = head_id * args.head_dim + tid;
    if (ch >= args.channels) return;
    const uint C = args.channels;

    float h0 = conv_state[0u * C + ch];
    float h1 = conv_state[1u * C + ch];
    float h2 = conv_state[2u * C + ch];
    const device bfloat *w = conv_w + (uint64_t)ch * 4u;
    float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);

    threadgroup float red[4];
    for (uint t = 0u; t < args.B; t++) {
        float x3 = x_in[(uint64_t)t * C + ch];
        float v  = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x3;
        h0 = h1; h1 = h2; h2 = x3;
        float act = v / (1.0f + exp(-v));

        if (args.apply_l2norm != 0u) {
            float ss = simd_sum(act * act);
            if ((tid & 31u) == 0u) red[tid >> 5u] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_simds = (args.head_dim + 31u) >> 5u;
            float tot = 0.0f;
            for (uint s = 0u; s < n_simds; s++) tot += red[s];
            act *= rsqrt(tot + args.eps);
            if (args.apply_l2norm == 2u) act *= rsqrt(float(args.head_dim));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out[(uint64_t)t * C + ch] = act;
    }

    conv_state[0u * C + ch] = h0;
    conv_state[1u * C + ch] = h1;
    conv_state[2u * C + ch] = h2;
}

/* 30. Batched GDP Beta & Softplus Decay Prep: Grid (n_heads, B, 1), TG (1, 1, 1) */
kernel void gdp_gate_decay_batch(
    const device float              *beta_raw  [[buffer(0)]], /* [B, H * P] */
    const device float              *decay_raw [[buffer(1)]], /* [B, H]     */
    const device bfloat             *A_log     [[buffer(2)]], /* [H]        */
    const device bfloat             *dt_bias   [[buffer(3)]], /* [H]        */
    constant     PrGdpGateDecayArgs &args      [[buffer(4)]],
    device       float              *beta_out  [[buffer(5)]], /* [B, H * P] */
    device       float              *decay_out [[buffer(6)]], /* [B, H]     */
    uint2                            gid       [[threadgroup_position_in_grid]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    if (h >= args.n_heads) return;

    uint64_t bbase = (uint64_t)t * args.n_heads * args.num_p + h * args.num_p;
    for (uint p = 0u; p < args.num_p; p++) {
        float x = beta_raw[bbase + p];
        beta_out[bbase + p] = 1.0f / (1.0f + exp(-x));
    }
    uint64_t didx = (uint64_t)t * args.n_heads + h;
    float d_in = decay_raw[didx] + float(dt_bias[h]);
    float sp = (d_in > 20.0f) ? d_in : log(1.0f + exp(d_in));
    decay_out[didx] = exp(-exp(float(A_log[h])) * sp);
}

/* 31. Batched GDP P=3 Recurrent Update (128x64 state held in float4 registers across all B tokens!)
 *     4x fewer barriers via simd_sum(float4), reads/writes 768 KiB state ONCE per batch!
 *     Grid: (n_heads=24, 1, 1), TG: (128, 1, 1) */
kernel void gdp_recurrent_batch_r3_bf16(
    device       float          *state [[buffer(0)]], /* [24, 128, 64]    */
    const device float          *q     [[buffer(1)]], /* [B, 24, 128]     */
    const device float          *k     [[buffer(2)]], /* [B, 24, 3, 128]  */
    const device float          *v     [[buffer(3)]], /* [B, 24, 3, 64]   */
    const device float          *beta  [[buffer(4)]], /* [B, 24, 3]       */
    const device float          *decay [[buffer(5)]], /* [B, 24]          */
    const device float          *gate  [[buffer(6)]], /* [B, 24, 64]      */
    const device bfloat         *onorm [[buffer(7)]], /* [24, 64]         */
    constant     PrGdpBatchArgs &args  [[buffer(8)]],
    device       float          *out   [[buffer(9)]], /* [B, 24, 64]      */
    uint                         head  [[threadgroup_position_in_grid]],
    uint                         tid   [[thread_position_in_threadgroup]]
) {
    if (head >= args.n_heads) return;

    const uint Dk = args.qk_dim; /* 128 */
    const uint Dv = args.v_dim;  /* 64  */
    const uint Dv4 = Dv >> 2u;   /* 16  */
    device float4 *S_h4 = reinterpret_cast<device float4 *>(state + (uint64_t)head * Dk * Dv);

    float4 s_row4[16];
    device float4 *my_row4 = S_h4 + (uint64_t)tid * Dv4;
    for (uint j4 = 0u; j4 < Dv4; j4++) s_row4[j4] = my_row4[j4];

    threadgroup float4 pred4[16];
    threadgroup float4 red4[4][16];
    threadgroup float  norm_red[4];

    const uint q_stride = args.n_heads * Dk;
    const uint k_stride = args.n_heads * args.num_p * Dk;
    const uint v_stride = args.n_heads * args.num_p * Dv;
    const uint b_stride = args.n_heads * args.num_p;
    const uint o_stride = args.n_heads * Dv;
    const uint simd_id  = tid >> 5u;
    const uint lane     = tid & 31u;

    for (uint t = 0u; t < args.B; t++) {
        float g = decay[(uint64_t)t * args.n_heads + head];
        for (uint j4 = 0u; j4 < Dv4; j4++) s_row4[j4] *= g;

        for (uint p = 0u; p < args.num_p; p++) {
            const device float  *k_p  = k + (uint64_t)t * k_stride + ((uint64_t)head * args.num_p + p) * Dk;
            const device float4 *v_p4 = reinterpret_cast<const device float4 *>(
                v + (uint64_t)t * v_stride + ((uint64_t)head * args.num_p + p) * Dv);
            float b_p = beta[(uint64_t)t * b_stride + head * args.num_p + p];

            float ki = k_p[tid];
            for (uint j4 = 0u; j4 < Dv4; j4++) {
                float4 ss = simd_sum(s_row4[j4] * ki);
                if (lane == 0u) red4[simd_id][j4] = ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < Dv4) {
                pred4[tid] = red4[0][tid] + red4[1][tid] + red4[2][tid] + red4[3][tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float bk = b_p * ki;
            for (uint j4 = 0u; j4 < Dv4; j4++) {
                s_row4[j4] += bk * (v_p4[j4] - pred4[j4]);
            }
        }

        const device float *q_h = q + (uint64_t)t * q_stride + (uint64_t)head * Dk;
        float qi = q_h[tid];
        for (uint j4 = 0u; j4 < Dv4; j4++) {
            float4 ss = simd_sum(s_row4[j4] * qi);
            if (lane == 0u) red4[simd_id][j4] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Dv4) {
            pred4[tid] = red4[0][tid] + red4[1][tid] + red4[2][tid] + red4[3][tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Uniform-control-flow Mamba2 gated RMSNorm (all 128 threads hit barrier!) */
        float u_val = 0.0f;
        uint off = head * Dv + tid;
        if (tid < Dv) {
            float g_in = gate[(uint64_t)t * o_stride + off];
            float silu_g = g_in / (1.0f + exp(-g_in));
            const threadgroup float *pred_f = reinterpret_cast<const threadgroup float *>(pred4);
            u_val = pred_f[tid] * silu_g;
        }
        float sq_sum = simd_sum(u_val * u_val);
        if (lane == 0u) norm_red[simd_id] = sq_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Dv) {
            float inv_rms = rsqrt((norm_red[0] + norm_red[1]) / float(Dv) + args.norm_eps);
            out[(uint64_t)t * o_stride + off] = (u_val * inv_rms) * float(onorm[off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j4 = 0u; j4 < Dv4; j4++) my_row4[j4] = s_row4[j4];
}

/* 32. Batched KV Cache Append (FP16 storage = 10 KiB/tok across all 8 layers!): Grid (1, B, 1), TG (256, 1, 1) */
kernel void kv_cache_append_batch(
    const device float         *k_idx_in    [[buffer(0)]], /* [B, 128] */
    const device float         *k_in        [[buffer(1)]], /* [B, 256] */
    const device float         *v_in        [[buffer(2)]], /* [B, 256] */
    constant     PrKvBatchArgs &args        [[buffer(3)]],
    device       half          *k_idx_cache [[buffer(4)]], /* [max_seq, 128] FP16 */
    device       half          *k_cache     [[buffer(5)]], /* [max_seq, 256] FP16 */
    device       half          *v_cache     [[buffer(6)]], /* [max_seq, 256] FP16 */
    uint2                       tg_id       [[threadgroup_position_in_grid]],
    uint                        tid         [[thread_index_in_threadgroup]]
) {
    const uint t = tg_id.y;
    const uint pos = args.start_pos + t;
    if (tid < args.idx_dim) {
        k_idx_cache[(uint64_t)pos * args.idx_dim + tid] = half(k_idx_in[(uint64_t)t * args.idx_dim + tid]);
    }
    if (tid < args.kv_dim) {
        uint64_t dst = (uint64_t)pos * args.kv_dim + tid;
        uint64_t src = (uint64_t)t * args.kv_dim + tid;
        k_cache[dst] = half(k_in[src]);
        v_cache[dst] = half(v_in[src]);
    }
}

/* 33. Batched Causal DSA Lightning Indexer Scoring (FP16 K cache, vectorized half4): Grid (ceil((start_pos+B)/4), B, 1), TG (128, 1, 1) */
kernel void dsa_indexer_score_batch(
    const device float4         *q_idx4   [[buffer(0)]], /* [B, 4, 32] float4    */
    const device float          *w_idx    [[buffer(1)]], /* [B, 4]               */
    const device half4          *k_cache4 [[buffer(2)]], /* [max_seq, 32] half4  */
    constant     PrDsaBatchArgs &args     [[buffer(3)]],
    device       float          *scores   [[buffer(4)]], /* [B, max_seq]         */
    uint2                        tg_id    [[threadgroup_position_in_grid]],
    uint                         simd_id  [[simdgroup_index_in_threadgroup]],
    uint                         lane     [[thread_index_in_simdgroup]]
) {
    const uint t = tg_id.y;
    const uint key_tok = tg_id.x * 4u + simd_id;
    const uint seq_len = args.start_pos + t + 1u;
    if (key_tok >= seq_len) return;

    const uint d4 = args.idx_dim >> 2u; /* 32 */
    const device float4 *q_t4 = q_idx4   + (uint64_t)t * args.idx_heads * d4;
    const device float  *w_t  = w_idx    + (uint64_t)t * args.idx_heads;
    const device half4  *k_t4 = k_cache4 + (uint64_t)key_tok * d4;
    const float w_scale = rsqrt(float(args.idx_heads * args.idx_dim));
    float4 kv = (lane < d4) ? float4(k_t4[lane]) : float4(0.0f);

    float total = 0.0f;
    for (uint h = 0u; h < args.idx_heads; h++) {
        const device float4 *q_h4 = q_t4 + (uint64_t)h * d4;
        float acc = (lane < d4) ? dot(q_h4[lane], kv) : 0.0f;
        float dot_v = simd_sum(acc);
        if (dot_v > 0.0f) total += (w_t[h] * w_scale) * dot_v;
    }
    if (lane == 0u) {
        scores[(uint64_t)t * args.max_seq + key_tok] = total;
    }
}

/* 34. Batched Exact GPU Top-K Selection: Grid (B, 1, 1), TG (256, 1, 1) */
kernel void dsa_topk_select_batch(
    const device float          *scores  [[buffer(0)]], /* [B, max_seq] */
    constant     PrDsaBatchArgs &args    [[buffer(1)]],
    device       uint32_t       *sel_idx [[buffer(2)]], /* [B, top_k]   */
    uint                         tg_id   [[threadgroup_position_in_grid]],
    uint                         tid     [[thread_position_in_threadgroup]]
) {
    const uint t = tg_id;
    const uint N = args.start_pos + t + 1u;
    const uint K = min(args.top_k, N);
    const device float *sc = scores  + (uint64_t)t * args.max_seq;
    device       uint32_t *si = sel_idx + (uint64_t)t * args.top_k;

    if (N <= args.top_k) {
        for (uint i = tid; i < N; i += 256u) si[i] = i;
        return;
    }

    threadgroup uint red[8];
    threadgroup atomic_uint out_pos;
    uint lo = 0u, hi = 0xFFFFFFFFu;
    for (uint bit = 0u; bit < 32u; bit++) {
        uint mid = lo + ((hi - lo) >> 1u) + 1u;
        if (bit == 31u && lo == hi) mid = lo;
        uint cnt = 0u;
        for (uint i = tid; i < N; i += 256u) {
            if (float_to_sortable_u32(sc[i]) >= mid) cnt++;
        }
        uint s_c = simd_sum(cnt);
        if ((tid & 31u) == 0u) red[tid >> 5u] = s_c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
        if (total >= K) lo = mid; else hi = mid - 1u;
        if (lo == hi) break;
    }
    if (tid == 0u) atomic_store_explicit(&out_pos, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint thresh = lo;
    for (uint i = tid; i < N; i += 256u) {
        if (float_to_sortable_u32(sc[i]) > thresh) {
            uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
            if (pos < K) si[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < N; i += 256u) {
        if (float_to_sortable_u32(sc[i]) == thresh) {
            uint pos = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
            if (pos < K) si[pos] = i;
        }
    }
}

/* 35. Batched Causal SparseMQA Attention (FP16 KV cache): Grid (16, B, 1), TG (256, 1, 1) */
kernel void sparse_mqa_batch(
    const device float4               *q4       [[buffer(0)]], /* [B, 16, 64] float4 */
    const device half4                *k_cache4 [[buffer(1)]], /* [max_seq, 64] half4 */
    const device half4                *v_cache4 [[buffer(2)]], /* [max_seq, 64] half4 */
    const device uint32_t             *sel_idx  [[buffer(3)]], /* [B, top_k] */
    constant     PrSparseMqaBatchArgs &args     [[buffer(4)]],
    device       float4               *out4     [[buffer(5)]], /* [B, 16, 64] float4 */
    uint2                              tg_id    [[threadgroup_position_in_grid]],
    uint                               simd_id  [[simdgroup_index_in_threadgroup]],
    uint                               lane     [[thread_index_in_simdgroup]]
) {
    const uint head = tg_id.x;
    const uint t    = tg_id.y;
    if (head >= args.q_heads) return;

    const uint n_sel = min(args.start_pos + t + 1u, args.top_k);
    const device float4   *qh = q4 + ((uint64_t)t * args.q_heads + head) * 64u;
    const device uint32_t *si = sel_idx + (uint64_t)t * args.top_k;
    float4 q0 = qh[lane * 2u];
    float4 q1 = qh[lane * 2u + 1u];

    float m_val = -1e30f, l_val = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint i = simd_id; i < n_sel; i += 8u) {
        uint64_t kv_base = (uint64_t)si[i] * 64u;
        float4 k0 = float4(k_cache4[kv_base + lane * 2u]);
        float4 k1 = float4(k_cache4[kv_base + lane * 2u + 1u]);
        float dot_val = simd_sum(dot(q0, k0) + dot(q1, k1)) * args.inv_sqrt_d;
        float new_m = max(m_val, dot_val);
        float alpha = exp(m_val - new_m);
        float p     = exp(dot_val - new_m);
        l_val = l_val * alpha + p;
        o0    = o0 * alpha + p * float4(v_cache4[kv_base + lane * 2u]);
        o1    = o1 * alpha + p * float4(v_cache4[kv_base + lane * 2u + 1u]);
        m_val = new_m;
    }

    threadgroup float  sm[8], sl[8];
    threadgroup float4 so0[8 * 32], so1[8 * 32];
    if (lane == 0u) { sm[simd_id] = m_val; sl[simd_id] = l_val; }
    so0[simd_id * 32u + lane] = o0;
    so1[simd_id * 32u + lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float g_m = sm[0];
        for (uint s = 1u; s < 8u; s++) g_m = max(g_m, sm[s]);
        float g_l = 0.0f;
        float4 g_o0 = float4(0.0f), g_o1 = float4(0.0f);
        for (uint s = 0u; s < 8u; s++) {
            if (sl[s] > 0.0f) {
                float w = exp(sm[s] - g_m);
                g_l  += sl[s] * w;
                g_o0 += so0[s * 32u + lane] * w;
                g_o1 += so1[s * 32u + lane] * w;
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device float4 *oh = out4 + ((uint64_t)t * args.q_heads + head) * 64u;
        oh[lane * 2u]      = g_o0 * inv_l;
        oh[lane * 2u + 1u] = g_o1 * inv_l;
    }
}

/* 36. Grouped-Token Single-Expert MXFP4 W1 GEMM — M5 Neural Accelerators (mpp::tensor_ops 32x64x32)!
 *     BK=32 matches 1 exact MXFP4 UE8M0 scale block (100% lossless in bfloat!) using only 6 KiB TG RAM!
 *     Grid: (ceil(hidden_dim / 64), ceil(tok_count / 32), 1), TG: (128, 1, 1) */
kernel void mxfp4_expert_w1_batch(
    const device float4           *latent_in4   [[buffer(0)]], /* [B_outer, 768/4] */
    const device uint32_t         *task_tok_ids [[buffer(1)]], /* [N_tasks]        */
    constant     PrGroupedMoeArgs &args         [[buffer(2)]],
    device       float            *moe_hid      [[buffer(3)]], /* [tok_count, 4096]*/
    uint2                          tg_id        [[threadgroup_position_in_grid]],
    uint                           tid          [[thread_index_in_threadgroup]]
) {
    const uint row_base = tg_id.x * 64u;
    const uint k_base   = tg_id.y * 32u;
    if (row_base >= args.hidden_dim || k_base >= args.tok_count) return;

    const uint L4       = args.latent_dim >> 2u;   /* 192 */
    const uint k_bytes  = args.latent_dim >> 1u;   /* 384 */
    const uint n_blocks = args.latent_dim >> 5u;   /* 24  */

    threadgroup bfloat sW[64 * 32]; /* [64 rows, 32 K] = 4 KiB */
    threadgroup bfloat sX[32 * 32]; /* [32 toks, 32 K] = 2 KiB */

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sX, extents<int32_t, 32, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(sW, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint load_wr = tid >> 1u; /* 0..63 */
    const uint load_wh = tid & 1u;  /* 0..1 -> 16 weights = 2 x uchar4 */
    const uint load_xr = tid >> 2u; /* 0..31 */
    const uint load_xq = tid & 3u;  /* 0..3 -> 8 floats = 2 x float4   */

    const uint gt_idx  = k_base + load_xr;
    const bool valid_t = (gt_idx < args.tok_count);
    const uint tok_id  = valid_t ? task_tok_ids[args.tok_offset + gt_idx] : 0u;

    for (uint blk = 0u; blk < n_blocks; blk++) {
        uint gr = row_base + load_wr;
        threadgroup bfloat *wd = sW + load_wr * 32u + load_wh * 16u;
        if (gr < args.hidden_dim) {
            const device uchar4 *w_row = reinterpret_cast<const device uchar4 *>(
                args.expert_gpu_addr + PR_EXPERT_OFF_W1 + (uint64_t)gr * k_bytes);
            const device uchar  *s_row = reinterpret_cast<const device uchar *>(
                args.expert_gpu_addr + PR_EXPERT_OFF_W1_SCALE + (uint64_t)gr * n_blocks);
            float  sc = ue8m0_to_float(s_row[blk]);
            uchar4 p0 = w_row[blk * 4u + load_wh * 2u + 0u];
            uchar4 p1 = w_row[blk * 4u + load_wh * 2u + 1u];
            wd[0]  = bfloat(sc * kE2M1[p0.x & 0xFu]); wd[1]  = bfloat(sc * kE2M1[p0.x >> 4u]);
            wd[2]  = bfloat(sc * kE2M1[p0.y & 0xFu]); wd[3]  = bfloat(sc * kE2M1[p0.y >> 4u]);
            wd[4]  = bfloat(sc * kE2M1[p0.z & 0xFu]); wd[5]  = bfloat(sc * kE2M1[p0.z >> 4u]);
            wd[6]  = bfloat(sc * kE2M1[p0.w & 0xFu]); wd[7]  = bfloat(sc * kE2M1[p0.w >> 4u]);
            wd[8]  = bfloat(sc * kE2M1[p1.x & 0xFu]); wd[9]  = bfloat(sc * kE2M1[p1.x >> 4u]);
            wd[10] = bfloat(sc * kE2M1[p1.y & 0xFu]); wd[11] = bfloat(sc * kE2M1[p1.y >> 4u]);
            wd[12] = bfloat(sc * kE2M1[p1.z & 0xFu]); wd[13] = bfloat(sc * kE2M1[p1.z >> 4u]);
            wd[14] = bfloat(sc * kE2M1[p1.w & 0xFu]); wd[15] = bfloat(sc * kE2M1[p1.w >> 4u]);
        } else {
            for (uint j = 0u; j < 16u; j++) wd[j] = bfloat(0.0f);
        }

        threadgroup bfloat *xd = sX + load_xr * 32u + load_xq * 8u;
        if (valid_t) {
            const device float4 *xr = latent_in4 + (uint64_t)tok_id * L4 + blk * 8u + load_xq * 2u;
            float4 x0 = xr[0], x1 = xr[1];
            xd[0] = bfloat(x0.x); xd[1] = bfloat(x0.y); xd[2] = bfloat(x0.z); xd[3] = bfloat(x0.w);
            xd[4] = bfloat(x1.x); xd[5] = bfloat(x1.y); xd[6] = bfloat(x1.z); xd[7] = bfloat(x1.w);
        } else {
            for (uint j = 0u; j < 8u; j++) xd[j] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gr = row_base + (uint)idx[0];
            uint gt = k_base   + (uint)idx[1];
            if (gr < args.hidden_dim && gt < args.tok_count) {
                moe_hid[(uint64_t)gt * args.hidden_dim + gr] =
                    clamped_squared_relu(cT[i], args.clamp_scale);
            }
        }
    }
}

/* 37. Grouped-Token Single-Expert MXFP4 W2 GEMM — M5 Neural Accelerators (mpp::tensor_ops 32x64x32)!
 *     Uses native Metal 3/4 hardware atomic<float> add so dozens of experts execute CONCURRENTLY!
 *     Grid: (ceil(latent_dim / 64), ceil(tok_count / 32), 1), TG: (128, 1, 1) */
kernel void mxfp4_expert_w2_batch_accum(
    const device float4           *moe_hid4     [[buffer(0)]], /* [tok_count, 4096/4] */
    const device uint32_t         *task_tok_ids [[buffer(1)]],
    const device float            *task_weights [[buffer(2)]],
    constant     PrGroupedMoeArgs &args         [[buffer(3)]],
    device       atomic<float>    *latent_out   [[buffer(4)]], /* [B_outer, 768]      */
    uint2                          tg_id        [[threadgroup_position_in_grid]],
    uint                           tid          [[thread_index_in_threadgroup]]
) {
    const uint row_base = tg_id.x * 64u;
    const uint k_base   = tg_id.y * 32u;
    if (row_base >= args.latent_dim || k_base >= args.tok_count) return;

    const uint H4       = args.hidden_dim >> 2u;   /* 1024 */
    const uint k_bytes  = args.hidden_dim >> 1u;   /* 2048 */
    const uint n_blocks = args.hidden_dim >> 5u;   /* 128  */

    threadgroup bfloat sW[64 * 32];
    threadgroup bfloat sX[32 * 32];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sX, extents<int32_t, 32, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(sW, extents<int32_t, 32, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint load_wr = tid >> 1u;
    const uint load_wh = tid & 1u;
    const uint load_xr = tid >> 2u;
    const uint load_xq = tid & 3u;

    const uint gt_idx  = k_base + load_xr;
    const bool valid_t = (gt_idx < args.tok_count);

    for (uint blk = 0u; blk < n_blocks; blk++) {
        uint gr = row_base + load_wr;
        threadgroup bfloat *wd = sW + load_wr * 32u + load_wh * 16u;
        if (gr < args.latent_dim) {
            const device uchar4 *w_row = reinterpret_cast<const device uchar4 *>(
                args.expert_gpu_addr + PR_EXPERT_OFF_W2 + (uint64_t)gr * k_bytes);
            const device uchar  *s_row = reinterpret_cast<const device uchar *>(
                args.expert_gpu_addr + PR_EXPERT_OFF_W2_SCALE + (uint64_t)gr * n_blocks);
            float  sc = ue8m0_to_float(s_row[blk]);
            uchar4 p0 = w_row[blk * 4u + load_wh * 2u + 0u];
            uchar4 p1 = w_row[blk * 4u + load_wh * 2u + 1u];
            wd[0]  = bfloat(sc * kE2M1[p0.x & 0xFu]); wd[1]  = bfloat(sc * kE2M1[p0.x >> 4u]);
            wd[2]  = bfloat(sc * kE2M1[p0.y & 0xFu]); wd[3]  = bfloat(sc * kE2M1[p0.y >> 4u]);
            wd[4]  = bfloat(sc * kE2M1[p0.z & 0xFu]); wd[5]  = bfloat(sc * kE2M1[p0.z >> 4u]);
            wd[6]  = bfloat(sc * kE2M1[p0.w & 0xFu]); wd[7]  = bfloat(sc * kE2M1[p0.w >> 4u]);
            wd[8]  = bfloat(sc * kE2M1[p1.x & 0xFu]); wd[9]  = bfloat(sc * kE2M1[p1.x >> 4u]);
            wd[10] = bfloat(sc * kE2M1[p1.y & 0xFu]); wd[11] = bfloat(sc * kE2M1[p1.y >> 4u]);
            wd[12] = bfloat(sc * kE2M1[p1.z & 0xFu]); wd[13] = bfloat(sc * kE2M1[p1.z >> 4u]);
            wd[14] = bfloat(sc * kE2M1[p1.w & 0xFu]); wd[15] = bfloat(sc * kE2M1[p1.w >> 4u]);
        } else {
            for (uint j = 0u; j < 16u; j++) wd[j] = bfloat(0.0f);
        }

        threadgroup bfloat *xd = sX + load_xr * 32u + load_xq * 8u;
        if (valid_t) {
            const device float4 *hr = moe_hid4 + (uint64_t)gt_idx * H4 + blk * 8u + load_xq * 2u;
            float4 h0 = hr[0], h1 = hr[1];
            xd[0] = bfloat(h0.x); xd[1] = bfloat(h0.y); xd[2] = bfloat(h0.z); xd[3] = bfloat(h0.w);
            xd[4] = bfloat(h1.x); xd[5] = bfloat(h1.y); xd[6] = bfloat(h1.z); xd[7] = bfloat(h1.w);
        } else {
            for (uint j = 0u; j < 8u; j++) xd[j] = bfloat(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint gr = row_base + (uint)idx[0];
            uint gt = k_base   + (uint)idx[1];
            if (gr < args.latent_dim && gt < args.tok_count) {
                uint  tidx = task_tok_ids[args.tok_offset + gt];
                float rw   = task_weights[args.tok_offset + gt];
                atomic_fetch_add_explicit(&latent_out[(uint64_t)tidx * args.latent_dim + gr],
                                          rw * cT[i], memory_order_relaxed);
            }
        }
    }
}

/* 38. Zero-fill a float buffer on GPU (used to clear latent_out before grouped MoE accumulation) */
kernel void zero_f32_buf(
    device float *buf [[buffer(0)]],
    constant uint &n  [[buffer(1)]],
    uint gid          [[thread_position_in_grid]]
) {
    if (gid < n) buf[gid] = 0.0f;
}

/* ============================================================================
 * 39-42. Speculative Verify Micro-Batch Kernels (1 <= B <= 8, inspired by Lunelette!)
 *   - Register-tiled GEMV reads trunk & lm_head weights ONCE across all B tokens!
 *   - GDP conv/recurrent verify kernels snapshot per-step states for exact O(1) rollback!
 * ============================================================================ */

static inline void write_micro_out(device float *out, uint t, uint M, uint row,
                                   float sum, constant PrMatmulBatchArgs &args) {
    uint64_t oidx = (uint64_t)t * M + row;
    if (args.mode == PR_MATVEC_ACCUM) {
        out[oidx] += sum;
    } else if (args.mode == PR_MATVEC_CLAMPED_RELU2) {
        out[oidx] = clamped_squared_relu(sum, args.clamp_scale);
    } else {
        out[oidx] = sum;
    }
}

/* 39. Micro-Batch BF16 GEMV (1 <= B <= 8): Grid (ceil(M / 4), 1, 1), TG (128, 1, 1) */
kernel void bf16_microbatch(
    const device bfloat4           *W4      [[buffer(0)]],
    const device float4            *X4      [[buffer(1)]],
    constant     PrMatmulBatchArgs &args    [[buffer(2)]],
    device       float             *out     [[buffer(3)]],
    uint                            tg_id   [[threadgroup_position_in_grid]],
    uint                            simd_id [[simdgroup_index_in_threadgroup]],
    uint                            lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= args.M) return;

    const uint K4 = args.K >> 2u;
    const uint B  = args.B;
    const device bfloat4 *w_row = W4 + (uint64_t)row * K4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint c = lane; c < K4; c += 32u) {
        float4 wf = float4(w_row[c]);
        a0 += dot(wf, X4[c]);
        if (B > 1u) a1 += dot(wf, X4[(uint64_t)1u * K4 + c]);
        if (B > 2u) a2 += dot(wf, X4[(uint64_t)2u * K4 + c]);
        if (B > 3u) a3 += dot(wf, X4[(uint64_t)3u * K4 + c]);
        if (B > 4u) a4 += dot(wf, X4[(uint64_t)4u * K4 + c]);
        if (B > 5u) a5 += dot(wf, X4[(uint64_t)5u * K4 + c]);
        if (B > 6u) a6 += dot(wf, X4[(uint64_t)6u * K4 + c]);
        if (B > 7u) a7 += dot(wf, X4[(uint64_t)7u * K4 + c]);
    }
    float s0 = simd_sum(a0); if (lane == 0u) write_micro_out(out, 0u, args.M, row, s0, args);
    if (B > 1u) { float s = simd_sum(a1); if (lane == 0u) write_micro_out(out, 1u, args.M, row, s, args); }
    if (B > 2u) { float s = simd_sum(a2); if (lane == 0u) write_micro_out(out, 2u, args.M, row, s, args); }
    if (B > 3u) { float s = simd_sum(a3); if (lane == 0u) write_micro_out(out, 3u, args.M, row, s, args); }
    if (B > 4u) { float s = simd_sum(a4); if (lane == 0u) write_micro_out(out, 4u, args.M, row, s, args); }
    if (B > 5u) { float s = simd_sum(a5); if (lane == 0u) write_micro_out(out, 5u, args.M, row, s, args); }
    if (B > 6u) { float s = simd_sum(a6); if (lane == 0u) write_micro_out(out, 6u, args.M, row, s, args); }
    if (B > 7u) { float s = simd_sum(a7); if (lane == 0u) write_micro_out(out, 7u, args.M, row, s, args); }
}

/* 40. Micro-Batch MXFP8 E4M3 GEMV (1 <= B <= 8): Grid (ceil(M / 4), 1, 1), TG (128, 1, 1) */
kernel void fp8_e4m3_microbatch(
    const device uchar             *W_base  [[buffer(0)]],
    const device float4            *X4      [[buffer(1)]],
    constant     PrMatmulBatchArgs &args    [[buffer(2)]],
    device       float             *out     [[buffer(3)]],
    uint                            tg_id   [[threadgroup_position_in_grid]],
    uint                            simd_id [[simdgroup_index_in_threadgroup]],
    uint                            lane    [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= args.M) return;

    const uint K        = args.K;
    const uint K4       = K >> 2u;
    const uint n_blocks = K >> 5u;
    const uint B        = args.B;
    const device uchar4 *w_row4 = reinterpret_cast<const device uchar4 *>(W_base + (uint64_t)row * K);
    const device uchar  *s_row  = W_base + (uint64_t)args.M * K + (uint64_t)row * n_blocks;

    const uint blk_in_wave = lane >> 2u;
    const uint q_in_blk    = lane & 3u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint blk = blk_in_wave; blk < n_blocks; blk += 8u) {
        uint   w4i = blk * 8u + q_in_blk * 2u;
        uchar4 p0  = w_row4[w4i];
        uchar4 p1  = w_row4[w4i + 1u];
        float  sc  = ue8m0_to_float(s_row[blk]);
        float4 wf0 = sc * float4(kFp8E4M3[p0.x], kFp8E4M3[p0.y], kFp8E4M3[p0.z], kFp8E4M3[p0.w]);
        float4 wf1 = sc * float4(kFp8E4M3[p1.x], kFp8E4M3[p1.y], kFp8E4M3[p1.z], kFp8E4M3[p1.w]);

        a0 += dot(wf0, X4[w4i]) + dot(wf1, X4[w4i + 1u]);
        if (B > 1u) a1 += dot(wf0, X4[(uint64_t)1u * K4 + w4i]) + dot(wf1, X4[(uint64_t)1u * K4 + w4i + 1u]);
        if (B > 2u) a2 += dot(wf0, X4[(uint64_t)2u * K4 + w4i]) + dot(wf1, X4[(uint64_t)2u * K4 + w4i + 1u]);
        if (B > 3u) a3 += dot(wf0, X4[(uint64_t)3u * K4 + w4i]) + dot(wf1, X4[(uint64_t)3u * K4 + w4i + 1u]);
        if (B > 4u) a4 += dot(wf0, X4[(uint64_t)4u * K4 + w4i]) + dot(wf1, X4[(uint64_t)4u * K4 + w4i + 1u]);
        if (B > 5u) a5 += dot(wf0, X4[(uint64_t)5u * K4 + w4i]) + dot(wf1, X4[(uint64_t)5u * K4 + w4i + 1u]);
        if (B > 6u) a6 += dot(wf0, X4[(uint64_t)6u * K4 + w4i]) + dot(wf1, X4[(uint64_t)6u * K4 + w4i + 1u]);
        if (B > 7u) a7 += dot(wf0, X4[(uint64_t)7u * K4 + w4i]) + dot(wf1, X4[(uint64_t)7u * K4 + w4i + 1u]);
    }
    float s0 = simd_sum(a0); if (lane == 0u) write_micro_out(out, 0u, args.M, row, s0, args);
    if (B > 1u) { float s = simd_sum(a1); if (lane == 0u) write_micro_out(out, 1u, args.M, row, s, args); }
    if (B > 2u) { float s = simd_sum(a2); if (lane == 0u) write_micro_out(out, 2u, args.M, row, s, args); }
    if (B > 3u) { float s = simd_sum(a3); if (lane == 0u) write_micro_out(out, 3u, args.M, row, s, args); }
    if (B > 4u) { float s = simd_sum(a4); if (lane == 0u) write_micro_out(out, 4u, args.M, row, s, args); }
    if (B > 5u) { float s = simd_sum(a5); if (lane == 0u) write_micro_out(out, 5u, args.M, row, s, args); }
    if (B > 6u) { float s = simd_sum(a6); if (lane == 0u) write_micro_out(out, 6u, args.M, row, s, args); }
    if (B > 7u) { float s = simd_sum(a7); if (lane == 0u) write_micro_out(out, 7u, args.M, row, s, args); }
}

/* 41. Speculative Verify GDP Conv1D (saves per-step conv_state into state_hist[t, 3, C]!) */
kernel void gdp_conv_norm_verify(
    device       float              *conv_state [[buffer(0)]], /* [3, C]       */
    const device bfloat             *conv_w     [[buffer(1)]], /* [C, 4]       */
    const device float              *x_in       [[buffer(2)]], /* [B, C]       */
    constant     PrGdpConvBatchArgs &args       [[buffer(3)]],
    device       float              *out        [[buffer(4)]], /* [B, C]       */
    device       float              *state_hist [[buffer(5)]], /* [B, 3, C]    */
    uint                             head_id    [[threadgroup_position_in_grid]],
    uint                             tid        [[thread_position_in_threadgroup]]
) {
    const uint ch = head_id * args.head_dim + tid;
    if (ch >= args.channels) return;
    const uint C = args.channels;

    float h0 = conv_state[0u * C + ch];
    float h1 = conv_state[1u * C + ch];
    float h2 = conv_state[2u * C + ch];
    const device bfloat *w = conv_w + (uint64_t)ch * 4u;
    float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);

    threadgroup float red[4];
    for (uint t = 0u; t < args.B; t++) {
        float x3 = x_in[(uint64_t)t * C + ch];
        float v  = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x3;
        h0 = h1; h1 = h2; h2 = x3;
        float act = v / (1.0f + exp(-v));

        device float *sh = state_hist + (uint64_t)t * 3u * C;
        sh[0u * C + ch] = h0;
        sh[1u * C + ch] = h1;
        sh[2u * C + ch] = h2;

        if (args.apply_l2norm != 0u) {
            float ss = simd_sum(act * act);
            if ((tid & 31u) == 0u) red[tid >> 5u] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_simds = (args.head_dim + 31u) >> 5u;
            float tot = 0.0f;
            for (uint s = 0u; s < n_simds; s++) tot += red[s];
            act *= rsqrt(tot + args.eps);
            if (args.apply_l2norm == 2u) act *= rsqrt(float(args.head_dim));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out[(uint64_t)t * C + ch] = act;
    }

    conv_state[0u * C + ch] = h0;
    conv_state[1u * C + ch] = h1;
    conv_state[2u * C + ch] = h2;
}

/* 42. Speculative Verify GDP P=3 (saves per-step state into state_hist[t, 24, 128, 64]!) */
kernel void gdp_recurrent_verify_r3_bf16(
    device       float          *state      [[buffer(0)]], /* [24, 128, 64]    */
    const device float          *q          [[buffer(1)]],
    const device float          *k          [[buffer(2)]],
    const device float          *v          [[buffer(3)]],
    const device float          *beta       [[buffer(4)]],
    const device float          *decay      [[buffer(5)]],
    const device float          *gate       [[buffer(6)]],
    const device bfloat         *onorm      [[buffer(7)]],
    constant     PrGdpBatchArgs &args       [[buffer(8)]],
    device       float          *out        [[buffer(9)]],
    device       float          *state_hist [[buffer(10)]], /* [B, 24, 128, 64] */
    uint                         head       [[threadgroup_position_in_grid]],
    uint                         tid        [[thread_position_in_threadgroup]]
) {
    if (head >= args.n_heads) return;

    const uint Dk  = args.qk_dim;
    const uint Dv  = args.v_dim;
    const uint Dv4 = Dv >> 2u;
    const uint64_t layer_elems4 = (uint64_t)args.n_heads * Dk * Dv4;
    device float4 *S_h4 = reinterpret_cast<device float4 *>(state + (uint64_t)head * Dk * Dv);

    float4 s_row4[16];
    device float4 *my_row4 = S_h4 + (uint64_t)tid * Dv4;
    for (uint j4 = 0u; j4 < Dv4; j4++) s_row4[j4] = my_row4[j4];

    threadgroup float4 pred4[16];
    threadgroup float4 red4[4][16];
    threadgroup float  norm_red[4];

    const uint q_stride = args.n_heads * Dk;
    const uint k_stride = args.n_heads * args.num_p * Dk;
    const uint v_stride = args.n_heads * args.num_p * Dv;
    const uint b_stride = args.n_heads * args.num_p;
    const uint o_stride = args.n_heads * Dv;
    const uint simd_id  = tid >> 5u;
    const uint lane     = tid & 31u;

    for (uint t = 0u; t < args.B; t++) {
        float g = decay[(uint64_t)t * args.n_heads + head];
        for (uint j4 = 0u; j4 < Dv4; j4++) s_row4[j4] *= g;

        for (uint p = 0u; p < args.num_p; p++) {
            const device float  *k_p  = k + (uint64_t)t * k_stride + ((uint64_t)head * args.num_p + p) * Dk;
            const device float4 *v_p4 = reinterpret_cast<const device float4 *>(
                v + (uint64_t)t * v_stride + ((uint64_t)head * args.num_p + p) * Dv);
            float b_p = beta[(uint64_t)t * b_stride + head * args.num_p + p];

            float ki = k_p[tid];
            for (uint j4 = 0u; j4 < Dv4; j4++) {
                float4 ss = simd_sum(s_row4[j4] * ki);
                if (lane == 0u) red4[simd_id][j4] = ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < Dv4) {
                pred4[tid] = red4[0][tid] + red4[1][tid] + red4[2][tid] + red4[3][tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float bk = b_p * ki;
            for (uint j4 = 0u; j4 < Dv4; j4++) {
                s_row4[j4] += bk * (v_p4[j4] - pred4[j4]);
            }
        }

        /* Save post-token GDP state for exact O(1) rollback on speculative mismatch! */
        device float4 *hist_row4 = reinterpret_cast<device float4 *>(state_hist) +
                                   (uint64_t)t * layer_elems4 +
                                   ((uint64_t)head * Dk + tid) * Dv4;
        for (uint j4 = 0u; j4 < Dv4; j4++) hist_row4[j4] = s_row4[j4];

        const device float *q_h = q + (uint64_t)t * q_stride + (uint64_t)head * Dk;
        float qi = q_h[tid];
        for (uint j4 = 0u; j4 < Dv4; j4++) {
            float4 ss = simd_sum(s_row4[j4] * qi);
            if (lane == 0u) red4[simd_id][j4] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Dv4) {
            pred4[tid] = red4[0][tid] + red4[1][tid] + red4[2][tid] + red4[3][tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u_val = 0.0f;
        uint off = head * Dv + tid;
        if (tid < Dv) {
            float g_in = gate[(uint64_t)t * o_stride + off];
            float silu_g = g_in / (1.0f + exp(-g_in));
            const threadgroup float *pred_f = reinterpret_cast<const threadgroup float *>(pred4);
            u_val = pred_f[tid] * silu_g;
        }
        float sq_sum = simd_sum(u_val * u_val);
        if (lane == 0u) norm_red[simd_id] = sq_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Dv) {
            float inv_rms = rsqrt((norm_red[0] + norm_red[1]) / float(Dv) + args.norm_eps);
            out[(uint64_t)t * o_stride + off] = (u_val * inv_rms) * float(onorm[off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j4 = 0u; j4 < Dv4; j4++) my_row4[j4] = s_row4[j4];
}

/* 43. Grouped-Token Single-Expert MXFP4 W1 Micro-Batch (1 <= tok_count <= 8):
 *     Exact FP32 register-tiled GEMV — reads each 4-bit weight ONCE across 1..8 tokens!
 *     Eliminates 32-row MPP padding waste AND bfloat activation truncation during verify/sparse prefill.
 *     Grid: (ceil(hidden_dim / 4), 1, 1), TG: (128, 1, 1) */
kernel void mxfp4_expert_w1_microbatch(
    const device float4           *latent_in4   [[buffer(0)]], /* [B_outer, 768/4] */
    const device uint32_t         *task_tok_ids [[buffer(1)]], /* [N_tasks]        */
    constant     PrGroupedMoeArgs &args         [[buffer(2)]],
    device       float            *moe_hid      [[buffer(3)]], /* [tok_count, 4096]*/
    uint                           tg_id        [[threadgroup_position_in_grid]],
    uint                           simd_id      [[simdgroup_index_in_threadgroup]],
    uint                           lane         [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= args.hidden_dim) return;

    const uint T        = args.tok_count;
    const uint L4       = args.latent_dim >> 2u;   /* 192 */
    const uint k_bytes  = args.latent_dim >> 1u;   /* 384 */
    const uint n_blocks = args.latent_dim >> 5u;   /* 24  */

    const device uchar4 *w_row = reinterpret_cast<const device uchar4 *>(
        args.expert_gpu_addr + PR_EXPERT_OFF_W1 + (uint64_t)row * k_bytes);
    const device uchar  *s_row = reinterpret_cast<const device uchar *>(
        args.expert_gpu_addr + PR_EXPERT_OFF_W1_SCALE + (uint64_t)row * n_blocks);

    uint t0 = task_tok_ids[args.tok_offset + 0u];
    uint t1 = (T > 1u) ? task_tok_ids[args.tok_offset + 1u] : 0u;
    uint t2 = (T > 2u) ? task_tok_ids[args.tok_offset + 2u] : 0u;
    uint t3 = (T > 3u) ? task_tok_ids[args.tok_offset + 3u] : 0u;
    uint t4 = (T > 4u) ? task_tok_ids[args.tok_offset + 4u] : 0u;
    uint t5 = (T > 5u) ? task_tok_ids[args.tok_offset + 5u] : 0u;
    uint t6 = (T > 6u) ? task_tok_ids[args.tok_offset + 6u] : 0u;
    uint t7 = (T > 7u) ? task_tok_ids[args.tok_offset + 7u] : 0u;

    const uint blk_in_wave = lane >> 1u; /* 0..15 */
    const uint half_in_blk = lane & 1u;  /* 0..1  */

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint blk = blk_in_wave; blk < n_blocks; blk += 16u) {
        uint   wi = blk * 4u + half_in_blk * 2u;
        float  sc = ue8m0_to_float(s_row[blk]);
        uchar4 p0 = w_row[wi];
        uchar4 p1 = w_row[wi + 1u];

        float4 w0 = sc * float4(kE2M1[p0.x & 0xFu], kE2M1[p0.x >> 4u], kE2M1[p0.y & 0xFu], kE2M1[p0.y >> 4u]);
        float4 w1 = sc * float4(kE2M1[p0.z & 0xFu], kE2M1[p0.z >> 4u], kE2M1[p0.w & 0xFu], kE2M1[p0.w >> 4u]);
        float4 w2 = sc * float4(kE2M1[p1.x & 0xFu], kE2M1[p1.x >> 4u], kE2M1[p1.y & 0xFu], kE2M1[p1.y >> 4u]);
        float4 w3 = sc * float4(kE2M1[p1.z & 0xFu], kE2M1[p1.z >> 4u], kE2M1[p1.w & 0xFu], kE2M1[p1.w >> 4u]);

        uint xi4 = blk * 8u + half_in_blk * 4u;
        {
            const device float4 *xr = latent_in4 + (uint64_t)t0 * L4 + xi4;
            a0 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]);
        }
        if (T > 1u) { const device float4 *xr = latent_in4 + (uint64_t)t1 * L4 + xi4; a1 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]); }
        if (T > 2u) { const device float4 *xr = latent_in4 + (uint64_t)t2 * L4 + xi4; a2 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]); }
        if (T > 3u) { const device float4 *xr = latent_in4 + (uint64_t)t3 * L4 + xi4; a3 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]); }
        if (T > 4u) { const device float4 *xr = latent_in4 + (uint64_t)t4 * L4 + xi4; a4 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]); }
        if (T > 5u) { const device float4 *xr = latent_in4 + (uint64_t)t5 * L4 + xi4; a5 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]); }
        if (T > 6u) { const device float4 *xr = latent_in4 + (uint64_t)t6 * L4 + xi4; a6 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]); }
        if (T > 7u) { const device float4 *xr = latent_in4 + (uint64_t)t7 * L4 + xi4; a7 += dot(w0, xr[0]) + dot(w1, xr[1]) + dot(w2, xr[2]) + dot(w3, xr[3]); }
    }

    float s0 = simd_sum(a0); if (lane == 0u) moe_hid[(uint64_t)0u * args.hidden_dim + row] = clamped_squared_relu(s0, args.clamp_scale);
    if (T > 1u) { float s = simd_sum(a1); if (lane == 0u) moe_hid[(uint64_t)1u * args.hidden_dim + row] = clamped_squared_relu(s, args.clamp_scale); }
    if (T > 2u) { float s = simd_sum(a2); if (lane == 0u) moe_hid[(uint64_t)2u * args.hidden_dim + row] = clamped_squared_relu(s, args.clamp_scale); }
    if (T > 3u) { float s = simd_sum(a3); if (lane == 0u) moe_hid[(uint64_t)3u * args.hidden_dim + row] = clamped_squared_relu(s, args.clamp_scale); }
    if (T > 4u) { float s = simd_sum(a4); if (lane == 0u) moe_hid[(uint64_t)4u * args.hidden_dim + row] = clamped_squared_relu(s, args.clamp_scale); }
    if (T > 5u) { float s = simd_sum(a5); if (lane == 0u) moe_hid[(uint64_t)5u * args.hidden_dim + row] = clamped_squared_relu(s, args.clamp_scale); }
    if (T > 6u) { float s = simd_sum(a6); if (lane == 0u) moe_hid[(uint64_t)6u * args.hidden_dim + row] = clamped_squared_relu(s, args.clamp_scale); }
    if (T > 7u) { float s = simd_sum(a7); if (lane == 0u) moe_hid[(uint64_t)7u * args.hidden_dim + row] = clamped_squared_relu(s, args.clamp_scale); }
}

/* 44. Grouped-Token Single-Expert MXFP4 W2 Micro-Batch + Atomic Accum (1 <= tok_count <= 8):
 *     Exact FP32 register-tiled GEMV — reads each 4-bit weight ONCE across 1..8 tokens!
 *     Grid: (ceil(latent_dim / 4), 1, 1), TG: (128, 1, 1) */
kernel void mxfp4_expert_w2_microbatch_accum(
    const device float4           *moe_hid4     [[buffer(0)]], /* [tok_count, 4096/4] */
    const device uint32_t         *task_tok_ids [[buffer(1)]],
    const device float            *task_weights [[buffer(2)]],
    constant     PrGroupedMoeArgs &args         [[buffer(3)]],
    device       atomic<float>    *latent_out   [[buffer(4)]], /* [B_outer, 768]      */
    uint                           tg_id        [[threadgroup_position_in_grid]],
    uint                           simd_id      [[simdgroup_index_in_threadgroup]],
    uint                           lane         [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= args.latent_dim) return;

    const uint T        = args.tok_count;
    const uint H4       = args.hidden_dim >> 2u;   /* 1024 */
    const uint k_bytes  = args.hidden_dim >> 1u;   /* 2048 */
    const uint n_blocks = args.hidden_dim >> 5u;   /* 128  */

    const device uchar4 *w_row = reinterpret_cast<const device uchar4 *>(
        args.expert_gpu_addr + PR_EXPERT_OFF_W2 + (uint64_t)row * k_bytes);
    const device uchar  *s_row = reinterpret_cast<const device uchar *>(
        args.expert_gpu_addr + PR_EXPERT_OFF_W2_SCALE + (uint64_t)row * n_blocks);

    const uint blk_in_wave = lane >> 1u; /* 0..15 */
    const uint half_in_blk = lane & 1u;  /* 0..1  */

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint blk = blk_in_wave; blk < n_blocks; blk += 16u) {
        uint   wi = blk * 4u + half_in_blk * 2u;
        float  sc = ue8m0_to_float(s_row[blk]);
        uchar4 p0 = w_row[wi];
        uchar4 p1 = w_row[wi + 1u];

        float4 w0 = sc * float4(kE2M1[p0.x & 0xFu], kE2M1[p0.x >> 4u], kE2M1[p0.y & 0xFu], kE2M1[p0.y >> 4u]);
        float4 w1 = sc * float4(kE2M1[p0.z & 0xFu], kE2M1[p0.z >> 4u], kE2M1[p0.w & 0xFu], kE2M1[p0.w >> 4u]);
        float4 w2 = sc * float4(kE2M1[p1.x & 0xFu], kE2M1[p1.x >> 4u], kE2M1[p1.y & 0xFu], kE2M1[p1.y >> 4u]);
        float4 w3 = sc * float4(kE2M1[p1.z & 0xFu], kE2M1[p1.z >> 4u], kE2M1[p1.w & 0xFu], kE2M1[p1.w >> 4u]);

        uint hi4 = blk * 8u + half_in_blk * 4u;
        {
            const device float4 *hr = moe_hid4 + hi4;
            a0 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]);
        }
        if (T > 1u) { const device float4 *hr = moe_hid4 + (uint64_t)1u * H4 + hi4; a1 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]); }
        if (T > 2u) { const device float4 *hr = moe_hid4 + (uint64_t)2u * H4 + hi4; a2 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]); }
        if (T > 3u) { const device float4 *hr = moe_hid4 + (uint64_t)3u * H4 + hi4; a3 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]); }
        if (T > 4u) { const device float4 *hr = moe_hid4 + (uint64_t)4u * H4 + hi4; a4 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]); }
        if (T > 5u) { const device float4 *hr = moe_hid4 + (uint64_t)5u * H4 + hi4; a5 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]); }
        if (T > 6u) { const device float4 *hr = moe_hid4 + (uint64_t)6u * H4 + hi4; a6 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]); }
        if (T > 7u) { const device float4 *hr = moe_hid4 + (uint64_t)7u * H4 + hi4; a7 += dot(w0, hr[0]) + dot(w1, hr[1]) + dot(w2, hr[2]) + dot(w3, hr[3]); }
    }

    float s0 = simd_sum(a0);
    if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 0u] * args.latent_dim + row], task_weights[args.tok_offset + 0u] * s0, memory_order_relaxed);
    if (T > 1u) { float s = simd_sum(a1); if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 1u] * args.latent_dim + row], task_weights[args.tok_offset + 1u] * s, memory_order_relaxed); }
    if (T > 2u) { float s = simd_sum(a2); if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 2u] * args.latent_dim + row], task_weights[args.tok_offset + 2u] * s, memory_order_relaxed); }
    if (T > 3u) { float s = simd_sum(a3); if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 3u] * args.latent_dim + row], task_weights[args.tok_offset + 3u] * s, memory_order_relaxed); }
    if (T > 4u) { float s = simd_sum(a4); if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 4u] * args.latent_dim + row], task_weights[args.tok_offset + 4u] * s, memory_order_relaxed); }
    if (T > 5u) { float s = simd_sum(a5); if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 5u] * args.latent_dim + row], task_weights[args.tok_offset + 5u] * s, memory_order_relaxed); }
    if (T > 6u) { float s = simd_sum(a6); if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 6u] * args.latent_dim + row], task_weights[args.tok_offset + 6u] * s, memory_order_relaxed); }
    if (T > 7u) { float s = simd_sum(a7); if (lane == 0u) atomic_fetch_add_explicit(&latent_out[(uint64_t)task_tok_ids[args.tok_offset + 7u] * args.latent_dim + row], task_weights[args.tok_offset + 7u] * s, memory_order_relaxed); }
}
