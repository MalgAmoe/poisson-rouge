#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

/* ---------- 1. Fast Tiled Simdgroup FP32 x BF16^T GEMM ----------
 * Computes C[M, N] = (add_residual ? C[M, N] : 0) + A[M, K] @ W[N, K]^T
 * where A is FP32 [M, K], W is BF16 [N, K], C is FP32 [M, N].
 * Threadgroup: 128 threads (4 simdgroups), output tile: 32 x 32.
 * Supports arbitrary M, N, K with exact bounds checks.
 */
struct VisGemmParams {
    uint M;
    uint N;
    uint K;
    uint add_residual;
    uint w_offset_elems; /* element offset into weight staging buffer (in ushort) */
};

kernel void vis_bf16_gemm(
    device const float  *A [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device float        *C [[buffer(2)]],
    constant VisGemmParams &p [[buffer(3)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    const uint sg_m = (sg_id >> 1u) * 16u; /* 0 or 16 */
    const uint sg_n = (sg_id &  1u) * 16u; /* 0 or 16 */

    threadgroup float sA[32][32];
    threadgroup float sB[32][32];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const ushort *Wb = W + p.w_offset_elems;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 128 threads load 32x32 = 1024 elements -> 8 elements per thread */
        for (uint e = 0u; e < 8u; e++) {
            uint idx = tid + e * 128u;
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gk = k0 + c;
            sA[r][c] = (gm < p.M && gk < p.K) ? A[gm * p.K + gk] : 0.0f;

            /* Load B transposed: sB[k][n] = W[n0 + n, k0 + k] */
            uint gn = n0 + c;
            uint gkb = k0 + r;
            sB[r][c] = (gn < p.N && gkb < p.K) ? bf16_to_f32(Wb[gn * p.K + gkb]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][ks], 32);
            simdgroup_load(a1, &sA[sg_m + 8u][ks], 32);
            simdgroup_load(b0, &sB[ks][sg_n + 0u], 32);
            simdgroup_load(b1, &sB[ks][sg_n + 8u], 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sA[sg_m + 0u][sg_n + 0u], 32);
    simdgroup_store(acc01, &sA[sg_m + 0u][sg_n + 8u], 32);
    simdgroup_store(acc10, &sA[sg_m + 8u][sg_n + 0u], 32);
    simdgroup_store(acc11, &sA[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = 0u; e < 8u; e++) {
        uint idx = tid + e * 128u;
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float v = sA[r][c];
            uint out_idx = gm * p.N + gn;
            C[out_idx] = p.add_residual ? (C[out_idx] + v) : v;
        }
    }
}

/* ---------- 2. RMSNorm (FP32 input/output, BF16 weight, eps=1e-5) ---------- */
struct VisRmsParams {
    uint  N;
    uint  D;
    float eps;
    uint  w_offset_elems;
};

kernel void vis_rmsnorm(
    device const float  *X [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device float        *Y [[buffer(2)]],
    constant VisRmsParams &p [[buffer(3)]],
    uint row   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (row >= p.N) return;
    device const float  *xr = X + row * p.D;
    device float        *yr = Y + row * p.D;
    device const ushort *wb = W + p.w_offset_elems;

    float sum_sq = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = xr[d];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    if (tid == 0u) {
        for (uint s = 0u; s < 8u; s++) tot += sg_sums[s];
        sg_sums[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < p.D; d += 256u) {
        yr[d] = xr[d] * inv_rms * bf16_to_f32(wb[d]);
    }
}

/* ---------- 3. Pixtral 2D Rotary Position Embeddings (Interleaved Complex Pairs) ----------
 * Exact Mistral / vLLM precompute_freqs_cis_2d:
 *   freqs[k] = 1 / theta^(2*k / head_dim), k = 0..head_dim/2 - 1
 *   pair j in [0, head_dim/4):         angle = row * freqs[2*j]
 *   pair j in [head_dim/4, head_dim/2): angle = col * freqs[2*(j - head_dim/4) + 1]
 */
struct VisRopeParams {
    uint  h_p;
    uint  w_p;
    uint  n_heads;
    uint  head_dim;
    float theta;
};

kernel void vis_rope_2d(
    device float *Q [[buffer(0)]],
    device float *K [[buffer(1)]],
    constant VisRopeParams &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint pair_idx = gid.x;               /* 0 .. head_dim/2 - 1 */
    uint head     = gid.y;               /* 0 .. n_heads - 1 */
    uint pos      = gid.z;               /* 0 .. h_p * w_p - 1 */
    uint half_d   = p.head_dim >> 1u;
    uint N        = p.h_p * p.w_p;
    if (pair_idx >= half_d || head >= p.n_heads || pos >= N) return;

    uint row = pos / p.w_p;
    uint col = pos % p.w_p;
    uint quarter = half_d >> 1u;

    uint freq_k;
    float coord;
    if (pair_idx < quarter) {
        freq_k = pair_idx * 2u;
        coord  = float(row);
    } else {
        freq_k = (pair_idx - quarter) * 2u + 1u;
        coord  = float(col);
    }
    float freq = 1.0f / pow(p.theta, float(2u * freq_k) / float(p.head_dim));
    float angle = coord * freq;
    float c = cos(angle);
    float s = sin(angle);

    uint base = (pos * p.n_heads + head) * p.head_dim + pair_idx * 2u;

    float q0 = Q[base];
    float q1 = Q[base + 1u];
    Q[base]      = q0 * c - q1 * s;
    Q[base + 1u] = q0 * s + q1 * c;

    float k0 = K[base];
    float k1 = K[base + 1u];
    K[base]      = k0 * c - k1 * s;
    K[base + 1u] = k0 * s + k1 * c;
}

/* ---------- 4. Exact Online-Softmax Bidirectional Multi-Head Attention ----------
 * 1 threadgroup (128 threads, 1 thread per head_dim element) per (q_pos, head).
 * Supports head_dim == 128 (or any head_dim <= 128). O(N) memory, exact FP32 math.
 */
struct VisAttnParams {
    uint  N;
    uint  n_heads;
    uint  head_dim;
    float scale;
};

kernel void vis_mha(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device float       *O [[buffer(3)]],
    constant VisAttnParams &p [[buffer(4)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint q_pos = tgid.x;
    uint head  = tgid.y;
    if (q_pos >= p.N || head >= p.n_heads) return;

    uint D = p.n_heads * p.head_dim;
    uint h_off = head * p.head_dim;
    float q_val = (tid < p.head_dim) ? Q[q_pos * D + h_off + tid] : 0.0f;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    threadgroup float sg_dot[4];

    for (uint k_pos = 0u; k_pos < p.N; k_pos++) {
        uint kv_idx = k_pos * D + h_off + tid;
        float k_val = (tid < p.head_dim) ? K[kv_idx] : 0.0f;
        float prod  = simd_sum(q_val * k_val);
        if (lane == 0u) sg_dot[sg_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = (sg_dot[0] + sg_dot[1] + sg_dot[2] + sg_dot[3]) * p.scale;
        float new_m = max(m_max, dot);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_m);
        float beta  = exp(dot - new_m);

        float v_val = (tid < p.head_dim) ? V[kv_idx] : 0.0f;
        acc   = acc * alpha + beta * v_val;
        l_sum = l_sum * alpha + beta;
        m_max = new_m;
    }

    if (tid < p.head_dim) {
        O[q_pos * D + h_off + tid] = acc / l_sum;
    }
}

/* ---------- 5. SwiGLU Activation: gate = silu(gate) * up ---------- */
kernel void vis_swiglu(
    device float       *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    constant uint      &count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = gate[gid];
    float silu = g / (1.0f + exp(-g));
    gate[gid] = silu * up[gid];
}

/* ---------- 6. Exact Mistral3 PatchMerger F.unfold Layout ----------
 * Reorders x[h_p, w_p, D] -> dst[h_m * w_m, D * s * s] with channel-outer layout:
 *   dst[m, d * (s*s) + dr * s + dc] = x[(mr*s + dr) * w_p + (mc*s + dc), d]
 */
struct VisMergeParams {
    uint h_p;
    uint w_p;
    uint D;
    uint s;
};

kernel void vis_patch_unfold(
    device const float *src [[buffer(0)]],
    device float       *dst [[buffer(1)]],
    constant VisMergeParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint out_col = gid.x; /* 0 .. D*s*s - 1 */
    uint m       = gid.y; /* 0 .. (h_p/s)*(w_p/s) - 1 */
    uint s2      = p.s * p.s;
    uint h_m     = p.h_p / p.s;
    uint w_m     = p.w_p / p.s;
    if (out_col >= p.D * s2 || m >= h_m * w_m) return;

    uint d   = out_col / s2;
    uint rem = out_col % s2;
    uint dr  = rem / p.s;
    uint dc  = rem % p.s;

    uint mr = m / w_m;
    uint mc = m % w_m;
    uint r  = mr * p.s + dr;
    uint c  = mc * p.s + dc;

    dst[m * (p.D * s2) + out_col] = src[(r * p.w_p + c) * p.D + d];
}

/* ---------- 7. GELU Tanh Approximate (projector_gelu_tanh_approximate=true) ---------- */
kernel void vis_gelu_tanh(
    device float  *x     [[buffer(0)]],
    constant uint &count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    inner = clamp(inner, -15.0f, 15.0f);
    x[gid] = 0.5f * v * (1.0f + tanh(inner));
}
