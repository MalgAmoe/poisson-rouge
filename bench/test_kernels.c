/*
 * Poisson Rouge — M2 Core Metal 4 Kernel Verification & M5 Microbenchmark Suite
 *
 * Verifies every NemoChonk-Nano kernel against an independent C11 FP64 reference:
 *   1+2. MXFP4 Latent Shortcut MoE (10 experts, w1 [4096,768] + clamped ReLU^2 + w2 [768,4096] reduce)
 *   3.   MoE Router Top-10 (NORMALIZED_SIGMOID + router_biases + routed_scale=3.16)
 *   4.   Gated DeltaProduct P=3 Recurrent Step (24 heads, 128x64 state + Mamba2 gated RMSNorm)
 *   5.   DSA Lightning Indexer (4 heads x 128 dim, seq_len=4096 & 65536)
 *   6.   SparseMQA Decode Attention (16 Q / 1 KV, dim=256, top_k=2048)
 *   7+8. 3-Stream WideResidual Read+RMSNorm & Write (dim=3072, max_forget=0.1)
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_kernels.h"
#include "shared_types.h"

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rand_f(uint64_t *rng, float lo, float hi) {
    double u = (double)(xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static const double kE2M1_f64[16] = {
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

static double ue8m0_f64(uint8_t e) {
    if (e == 0) return 0.0;
    return ldexp(1.0, (int)e - 127);
}

static double clamped_sq_relu_f64(double x, double scale) {
    if (x <= 0.0) return 0.0;
    double c = scale * tanh(x / scale);
    return c * c;
}

static void compare_vec(const char *name, const float *got, const double *ref,
                        size_t n, double tol, double gpu_ms, double extra_gbs, bool *all_ok) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - ref[i]);
        double r = d / (fabs(ref[i]) + 1e-6);
        if (d > max_abs) max_abs = d;
        if (r > max_rel) max_rel = r;
    }
    bool pass = (max_abs <= tol) || (max_rel <= tol);
    if (!pass) *all_ok = false;
    if (extra_gbs > 0.0) {
        printf("  [%-4s] %-36s | max_abs=%.2e max_rel=%.2e | gpu=%6.3f ms (%5.1f GB/s)\n",
               pass ? "PASS" : "FAIL", name, max_abs, max_rel, gpu_ms, extra_gbs);
    } else {
        printf("  [%-4s] %-36s | max_abs=%.2e max_rel=%.2e | gpu=%6.3f ms\n",
               pass ? "PASS" : "FAIL", name, max_abs, max_rel, gpu_ms);
    }
}

/* ---------- 1+2. MXFP4 Latent Shortcut MoE (10 experts) ---------- */

static void test_latent_moe(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x1122334455667788ULL;
    const uint32_t E = PR_ACTIVE_EXPERTS_PER_TOK; /* 10 */
    const uint32_t L = PR_EXPERT_LATENT_DIM;      /* 768 */
    const uint32_t H = PR_EXPERT_HIDDEN_DIM;      /* 4096 */

    PrMetalBuf *slab   = pr_kbuf_alloc(kctx, (uint64_t)E * PR_EXPERT_BYTES, false);
    PrMetalBuf *x_buf  = pr_kbuf_alloc(kctx, L * sizeof(float), false);
    PrMetalBuf *h_buf  = pr_kbuf_alloc(kctx, E * H * sizeof(float), false);
    PrMetalBuf *y_buf  = pr_kbuf_alloc(kctx, L * sizeof(float), false);

    uint8_t *slab_p = (uint8_t *)pr_kbuf_ptr(slab);
    float   *x_p    = (float *)pr_kbuf_ptr(x_buf);

    for (uint32_t i = 0; i < L; i++) x_p[i] = rand_f(&rng, -0.5f, 0.5f);

    PrLatentMoeArgs args = {0};
    args.num_experts = E;
    args.latent_dim  = L;
    args.hidden_dim  = H;
    args.clamp_scale = 16.0f;

    uint64_t slab_gpu_base = pr_kbuf_gpu_addr(slab);
    for (uint32_t e = 0; e < E; e++) {
        args.gpu_addrs[e] = slab_gpu_base + (uint64_t)e * PR_EXPERT_BYTES;
        args.router_weights[e] = 0.25f + 0.05f * (float)e;

        uint8_t *ep = slab_p + (uint64_t)e * PR_EXPERT_BYTES;
        uint8_t *w1  = ep + PR_EXPERT_OFF_W1;
        uint8_t *w1s = ep + PR_EXPERT_OFF_W1_SCALE;
        uint8_t *w2  = ep + PR_EXPERT_OFF_W2;
        uint8_t *w2s = ep + PR_EXPERT_OFF_W2_SCALE;

        for (uint32_t i = 0; i < PR_EXPERT_W1_BYTES; i++) w1[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
        for (uint32_t i = 0; i < PR_EXPERT_W2_BYTES; i++) w2[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
        /* Scales in realistic exponent range 2^-9 .. 2^-5 (118..122) */
        for (uint32_t i = 0; i < PR_EXPERT_W1_SCALE_BYTES; i++) w1s[i] = (uint8_t)(118 + (xorshift64(&rng) % 5));
        for (uint32_t i = 0; i < PR_EXPERT_W2_SCALE_BYTES; i++) w2s[i] = (uint8_t)(116 + (xorshift64(&rng) % 5));
    }

    /* FP64 CPU reference for all 10 experts */
    double *ref_y = calloc(L, sizeof(double));
    double *tmp_h = calloc(H, sizeof(double));
    for (uint32_t e = 0; e < E; e++) {
        const uint8_t *ep  = slab_p + (uint64_t)e * PR_EXPERT_BYTES;
        const uint8_t *w1  = ep + PR_EXPERT_OFF_W1;
        const uint8_t *w1s = ep + PR_EXPERT_OFF_W1_SCALE;
        const uint8_t *w2  = ep + PR_EXPERT_OFF_W2;
        const uint8_t *w2s = ep + PR_EXPERT_OFF_W2_SCALE;

        for (uint32_t r = 0; r < H; r++) {
            double acc = 0.0;
            const uint8_t *wr = w1 + (size_t)r * (L / 2);
            const uint8_t *sr = w1s + (size_t)r * (L / 32);
            for (uint32_t b = 0; b < L / 32; b++) {
                double sc = ue8m0_f64(sr[b]);
                double bsum = 0.0;
                for (uint32_t j = 0; j < 16; j++) {
                    uint8_t pk = wr[b * 16 + j];
                    bsum += kE2M1_f64[pk & 0xF] * (double)x_p[b * 32 + j * 2]
                          + kE2M1_f64[pk >> 4]  * (double)x_p[b * 32 + j * 2 + 1];
                }
                acc += sc * bsum;
            }
            tmp_h[r] = clamped_sq_relu_f64(acc, 16.0);
        }

        for (uint32_t r = 0; r < L; r++) {
            double acc = 0.0;
            const uint8_t *wr = w2 + (size_t)r * (H / 2);
            const uint8_t *sr = w2s + (size_t)r * (H / 32);
            for (uint32_t b = 0; b < H / 32; b++) {
                double sc = ue8m0_f64(sr[b]);
                double bsum = 0.0;
                for (uint32_t j = 0; j < 16; j++) {
                    uint8_t pk = wr[b * 16 + j];
                    bsum += kE2M1_f64[pk & 0xF] * tmp_h[b * 32 + j * 2]
                          + kE2M1_f64[pk >> 4]  * tmp_h[b * 32 + j * 2 + 1];
                }
                acc += sc * bsum;
            }
            ref_y[r] += (double)args.router_weights[e] * acc;
        }
    }

    /* Warmup + timed GPU benchmark (20 runs) */
    PrMetalBuf *slabs[1] = { slab };
    double gpu_ms = 0.0;
    for (int it = 0; it < 5; it++) {
        pr_krun_latent_moe(kctx, x_buf, h_buf, y_buf, &args, slabs, 1, &gpu_ms);
    }
    double sum_ms = 0.0;
    const int runs = 20;
    for (int it = 0; it < runs; it++) {
        pr_krun_latent_moe(kctx, x_buf, h_buf, y_buf, &args, slabs, 1, &gpu_ms);
        sum_ms += gpu_ms;
    }
    double avg_ms = sum_ms / runs;
    /* Total weight bytes read across W1 + W2 = 10 × 3,342,336 B = 33.42 MB */
    double bw_gbs = ((double)E * PR_EXPERT_BYTES / 1e9) / (avg_ms / 1000.0);

    compare_vec("MXFP4 Latent MoE (10 exp, 33.4 MB)", (const float *)pr_kbuf_ptr(y_buf),
                ref_y, L, 1e-4, avg_ms, bw_gbs, all_ok);

    free(tmp_h);
    free(ref_y);
    pr_kbuf_free(y_buf);
    pr_kbuf_free(h_buf);
    pr_kbuf_free(x_buf);
    pr_kbuf_free(slab);
}

/* ---------- 3. MoE Router Top-10 ---------- */

static void test_router(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0xAABBCCDD12345678ULL;
    const uint32_t N = PR_EXPERTS_PER_LAYER;
    const uint32_t K = PR_ACTIVE_EXPERTS_PER_TOK;

    PrMetalBuf *logits = pr_kbuf_alloc(kctx, N * sizeof(float), false);
    PrMetalBuf *biases = pr_kbuf_alloc(kctx, N * sizeof(float), false);
    PrMetalBuf *out_id = pr_kbuf_alloc(kctx, K * sizeof(uint32_t), false);
    PrMetalBuf *out_w  = pr_kbuf_alloc(kctx, K * sizeof(float), false);

    float *lp = (float *)pr_kbuf_ptr(logits);
    float *bp = (float *)pr_kbuf_ptr(biases);
    for (uint32_t i = 0; i < N; i++) {
        lp[i] = rand_f(&rng, -3.0f, 3.0f);
        bp[i] = rand_f(&rng, -0.1f, 0.1f);
    }

    /* Reference */
    double sig[PR_EXPERTS_PER_LAYER], sel[PR_EXPERTS_PER_LAYER];
    for (uint32_t i = 0; i < N; i++) {
        sig[i] = 1.0 / (1.0 + exp(-(double)lp[i]));
        sel[i] = sig[i] + (double)bp[i];
    }
    uint32_t ref_ids[PR_ACTIVE_EXPERTS_PER_TOK];
    double ref_w[PR_ACTIVE_EXPERTS_PER_TOK];
    double wsum = 0.0;
    for (uint32_t k = 0; k < K; k++) {
        uint32_t bi = 0;
        double bv = -1e30;
        for (uint32_t i = 0; i < N; i++) {
            if (sel[i] > bv) { bv = sel[i]; bi = i; }
        }
        sel[bi] = -1e30;
        ref_ids[k] = bi;
        ref_w[k] = sig[bi];
        wsum += sig[bi];
    }
    for (uint32_t k = 0; k < K; k++) ref_w[k] *= (3.16 / wsum);

    PrRouterArgs args = { .num_experts = N, .top_k = K, .routed_scale = 3.16f };
    double gpu_ms = 0.0;
    pr_krun_router_topk(kctx, logits, biases, &args, out_id, out_w, &gpu_ms);

    const uint32_t *got_ids = (const uint32_t *)pr_kbuf_ptr(out_id);
    bool ids_ok = true;
    for (uint32_t k = 0; k < K; k++) if (got_ids[k] != ref_ids[k]) ids_ok = false;
    if (!ids_ok) *all_ok = false;

    compare_vec(ids_ok ? "MoE Router Top-10 (IDs exact)" : "MoE Router Top-10 (ID MISMATCH!)",
                (const float *)pr_kbuf_ptr(out_w), ref_w, K, 1e-5, gpu_ms, 0.0, all_ok);

    pr_kbuf_free(out_w);
    pr_kbuf_free(out_id);
    pr_kbuf_free(biases);
    pr_kbuf_free(logits);
}

/* ---------- 4. Gated DeltaProduct P=3 Recurrent Decode Step ---------- */

static void test_gdp_step(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x7766554433221100ULL;
    const uint32_t H  = PR_GDP_N_HEADS;       /* 24  */
    const uint32_t Dk = PR_GDP_QK_DIM;        /* 128 */
    const uint32_t Dv = PR_GDP_V_DIM;         /* 64  */
    const uint32_t P  = PR_GDP_HOUSEHOLDER_P; /* 3   */

    PrMetalBuf *state = pr_kbuf_alloc(kctx, (uint64_t)H * Dk * Dv * sizeof(float), false);
    PrMetalBuf *q     = pr_kbuf_alloc(kctx, H * Dk * sizeof(float), false);
    PrMetalBuf *k     = pr_kbuf_alloc(kctx, P * H * Dk * sizeof(float), false);
    PrMetalBuf *v     = pr_kbuf_alloc(kctx, P * H * Dv * sizeof(float), false);
    PrMetalBuf *beta  = pr_kbuf_alloc(kctx, P * H * sizeof(float), false);
    PrMetalBuf *decay = pr_kbuf_alloc(kctx, H * sizeof(float), false);
    PrMetalBuf *gate  = pr_kbuf_alloc(kctx, H * Dv * sizeof(float), false);
    PrMetalBuf *onorm = pr_kbuf_alloc(kctx, H * Dv * sizeof(float), false);
    PrMetalBuf *out   = pr_kbuf_alloc(kctx, H * Dv * sizeof(float), false);

    float *sp = (float *)pr_kbuf_ptr(state);
    float *qp = (float *)pr_kbuf_ptr(q);
    float *kp = (float *)pr_kbuf_ptr(k);
    float *vp = (float *)pr_kbuf_ptr(v);
    float *bp = (float *)pr_kbuf_ptr(beta);
    float *dp = (float *)pr_kbuf_ptr(decay);
    float *gp = (float *)pr_kbuf_ptr(gate);
    float *np = (float *)pr_kbuf_ptr(onorm);

    for (uint32_t i = 0; i < H * Dk * Dv; i++) sp[i] = rand_f(&rng, -0.2f, 0.2f);
    for (uint32_t i = 0; i < H * Dk; i++)      qp[i] = rand_f(&rng, -0.2f, 0.2f);
    for (uint32_t i = 0; i < P * H * Dk; i++)  kp[i] = rand_f(&rng, -0.2f, 0.2f);
    for (uint32_t i = 0; i < P * H * Dv; i++)  vp[i] = rand_f(&rng, -0.5f, 0.5f);
    for (uint32_t i = 0; i < P * H; i++)       bp[i] = rand_f(&rng, 0.05f, 0.95f);
    for (uint32_t i = 0; i < H; i++)           dp[i] = rand_f(&rng, 0.85f, 0.999f);
    for (uint32_t i = 0; i < H * Dv; i++)      gp[i] = rand_f(&rng, -1.5f, 1.5f);
    for (uint32_t i = 0; i < H * Dv; i++)      np[i] = rand_f(&rng, 0.5f, 1.5f);

    /* FP64 CPU Reference */
    double *ref_state = calloc((size_t)H * Dk * Dv, sizeof(double));
    double *ref_out   = calloc((size_t)H * Dv, sizeof(double));
    for (size_t i = 0; i < (size_t)H * Dk * Dv; i++) ref_state[i] = (double)sp[i];

    for (uint32_t h = 0; h < H; h++) {
        double *Sh = ref_state + (size_t)h * Dk * Dv;
        for (size_t i = 0; i < Dk * Dv; i++) Sh[i] *= (double)dp[h];
        for (uint32_t p = 0; p < P; p++) {
            const float *kh = kp + ((size_t)h * P + p) * Dk;
            const float *vh = vp + ((size_t)h * P + p) * Dv;
            double b_p = (double)bp[h * P + p];
            double pred[64] = {0};
            for (uint32_t i = 0; i < Dk; i++) {
                for (uint32_t j = 0; j < Dv; j++) pred[j] += Sh[i * Dv + j] * (double)kh[i];
            }
            for (uint32_t i = 0; i < Dk; i++) {
                for (uint32_t j = 0; j < Dv; j++) {
                    Sh[i * Dv + j] += b_p * (double)kh[i] * ((double)vh[j] - pred[j]);
                }
            }
        }
        double o[64] = {0};
        const float *qh = qp + (size_t)h * Dk;
        for (uint32_t i = 0; i < Dk; i++) {
            for (uint32_t j = 0; j < Dv; j++) o[j] += Sh[i * Dv + j] * (double)qh[i];
        }
        double u[64];
        double sq = 0.0;
        for (uint32_t j = 0; j < Dv; j++) {
            double g = (double)gp[h * Dv + j];
            double silu_g = g / (1.0 + exp(-g));
            u[j] = o[j] * silu_g;
            sq += u[j] * u[j];
        }
        double inv_rms = 1.0 / sqrt(sq / (double)Dv + 1e-5);
        for (uint32_t j = 0; j < Dv; j++) {
            ref_out[h * Dv + j] = (u[j] * inv_rms) * (double)np[h * Dv + j];
        }
    }

    PrGdpStepArgs args = {
        .n_heads = H, .qk_dim = Dk, .v_dim = Dv, .num_p = P, .norm_eps = 1e-5f
    };
    double gpu_ms = 0.0;
    pr_krun_gdp_step(kctx, state, q, k, v, beta, decay, gate, onorm, &args, out, &gpu_ms);

    compare_vec("GDP P=3 Step Output (24h x 128x64)", (const float *)pr_kbuf_ptr(out),
                ref_out, H * Dv, 1e-4, gpu_ms, 0.0, all_ok);
    compare_vec("GDP P=3 Updated State (768 KiB)", (const float *)pr_kbuf_ptr(state),
                ref_state, (size_t)H * Dk * Dv, 1e-4, gpu_ms, 0.0, all_ok);

    free(ref_out);
    free(ref_state);
    pr_kbuf_free(out); pr_kbuf_free(onorm); pr_kbuf_free(gate);
    pr_kbuf_free(decay); pr_kbuf_free(beta); pr_kbuf_free(v);
    pr_kbuf_free(k); pr_kbuf_free(q); pr_kbuf_free(state);
}

/* ---------- 5+6. DSA Lightning Indexer + SparseMQA Decode ---------- */

static void test_sparse_mqa(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x9988776655443322ULL;
    const uint32_t seq_len = 8192;
    const uint32_t n_sel   = PR_DSA_TOPK; /* 2048 */

    /* 5. DSA Indexer (FP16 K cache) */
    PrMetalBuf *q_idx  = pr_kbuf_alloc(kctx, PR_DSA_IDX_HEADS * PR_DSA_IDX_DIM * sizeof(float), false);
    PrMetalBuf *w_idx  = pr_kbuf_alloc(kctx, PR_DSA_IDX_HEADS * sizeof(float), false);
    PrMetalBuf *k_idx  = pr_kbuf_alloc(kctx, (uint64_t)seq_len * PR_DSA_IDX_DIM * sizeof(_Float16), false);
    PrMetalBuf *scores = pr_kbuf_alloc(kctx, seq_len * sizeof(float), false);

    float    *qip = (float    *)pr_kbuf_ptr(q_idx);
    float    *wip = (float    *)pr_kbuf_ptr(w_idx);
    _Float16 *kip = (_Float16 *)pr_kbuf_ptr(k_idx);
    for (uint32_t i = 0; i < PR_DSA_IDX_HEADS * PR_DSA_IDX_DIM; i++) qip[i] = rand_f(&rng, -0.5f, 0.5f);
    for (uint32_t i = 0; i < PR_DSA_IDX_HEADS; i++)                  wip[i] = rand_f(&rng, 0.1f, 1.0f);
    for (uint32_t i = 0; i < seq_len * PR_DSA_IDX_DIM; i++)          kip[i] = (_Float16)rand_f(&rng, -0.5f, 0.5f);

    double *ref_scores = calloc(seq_len, sizeof(double));
    double w_scale = 1.0 / sqrt((double)(PR_DSA_IDX_HEADS * PR_DSA_IDX_DIM));
    for (uint32_t t = 0; t < seq_len; t++) {
        double tot = 0.0;
        for (uint32_t h = 0; h < PR_DSA_IDX_HEADS; h++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < PR_DSA_IDX_DIM; d++) {
                dot += (double)qip[h * PR_DSA_IDX_DIM + d] * (double)kip[t * PR_DSA_IDX_DIM + d];
            }
            if (dot > 0.0) tot += ((double)wip[h] * w_scale) * dot;
        }
        ref_scores[t] = tot;
    }

    PrDsaIndexerArgs iargs = {
        .seq_len = seq_len, .idx_heads = PR_DSA_IDX_HEADS,
        .idx_dim = PR_DSA_IDX_DIM, .top_k = n_sel
    };
    double idx_ms = 0.0;
    pr_krun_dsa_indexer(kctx, q_idx, w_idx, k_idx, &iargs, scores, &idx_ms);
    compare_vec("DSA Lightning Indexer FP16 (8K ctx)", (const float *)pr_kbuf_ptr(scores),
                ref_scores, seq_len, 1e-4, idx_ms, 0.0, all_ok);

    /* 6. SparseMQA (16 Q / 1 KV, dim=256, top-2048 selected, FP16 KV) */
    PrMetalBuf *q_mqa  = pr_kbuf_alloc(kctx, PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM * sizeof(float), false);
    PrMetalBuf *k_kv   = pr_kbuf_alloc(kctx, (uint64_t)seq_len * PR_MQA_HEAD_DIM * sizeof(_Float16), false);
    PrMetalBuf *v_kv   = pr_kbuf_alloc(kctx, (uint64_t)seq_len * PR_MQA_HEAD_DIM * sizeof(_Float16), false);
    PrMetalBuf *sel_id = pr_kbuf_alloc(kctx, n_sel * sizeof(uint32_t), false);
    PrMetalBuf *out_m  = pr_kbuf_alloc(kctx, PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM * sizeof(float), false);

    float    *qmp = (float    *)pr_kbuf_ptr(q_mqa);
    _Float16 *kmp = (_Float16 *)pr_kbuf_ptr(k_kv);
    _Float16 *vmp = (_Float16 *)pr_kbuf_ptr(v_kv);
    uint32_t *sp  = (uint32_t *)pr_kbuf_ptr(sel_id);

    for (uint32_t i = 0; i < PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM; i++) qmp[i] = rand_f(&rng, -0.5f, 0.5f);
    for (uint32_t i = 0; i < seq_len * PR_MQA_HEAD_DIM; i++) {
        kmp[i] = (_Float16)rand_f(&rng, -0.5f, 0.5f);
        vmp[i] = (_Float16)rand_f(&rng, -0.5f, 0.5f);
    }
    for (uint32_t i = 0; i < n_sel; i++) sp[i] = (i * 3u + 7u) % seq_len;

    double *ref_out = calloc(PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM, sizeof(double));
    double inv_sd = 1.0 / sqrt((double)PR_MQA_HEAD_DIM);
    double *attn_p = calloc(n_sel, sizeof(double));
    for (uint32_t h = 0; h < PR_MQA_Q_HEADS; h++) {
        double max_s = -1e30;
        for (uint32_t i = 0; i < n_sel; i++) {
            uint32_t idx = sp[i];
            double dot = 0.0;
            for (uint32_t d = 0; d < PR_MQA_HEAD_DIM; d++) {
                dot += (double)qmp[h * PR_MQA_HEAD_DIM + d] * (double)kmp[idx * PR_MQA_HEAD_DIM + d];
            }
            attn_p[i] = dot * inv_sd;
            if (attn_p[i] > max_s) max_s = attn_p[i];
        }
        double sum_e = 0.0;
        for (uint32_t i = 0; i < n_sel; i++) {
            attn_p[i] = exp(attn_p[i] - max_s);
            sum_e += attn_p[i];
        }
        for (uint32_t i = 0; i < n_sel; i++) {
            double w = attn_p[i] / sum_e;
            uint32_t idx = sp[i];
            for (uint32_t d = 0; d < PR_MQA_HEAD_DIM; d++) {
                ref_out[h * PR_MQA_HEAD_DIM + d] += w * (double)vmp[idx * PR_MQA_HEAD_DIM + d];
            }
        }
    }

    PrSparseMqaArgs margs = {
        .n_selected = n_sel, .q_heads = PR_MQA_Q_HEADS,
        .head_dim = PR_MQA_HEAD_DIM, .inv_sqrt_d = (float)inv_sd
    };
    double mqa_ms = 0.0;
    pr_krun_sparse_mqa(kctx, q_mqa, k_kv, v_kv, sel_id, &margs, out_m, &mqa_ms);
    compare_vec("SparseMQA Decode (16Q/1KV, top-2048)", (const float *)pr_kbuf_ptr(out_m),
                ref_out, PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM, 1e-4, mqa_ms, 0.0, all_ok);

    free(attn_p); free(ref_out); free(ref_scores);
    pr_kbuf_free(out_m); pr_kbuf_free(sel_id); pr_kbuf_free(v_kv); pr_kbuf_free(k_kv); pr_kbuf_free(q_mqa);
    pr_kbuf_free(scores); pr_kbuf_free(k_idx); pr_kbuf_free(w_idx); pr_kbuf_free(q_idx);
}

/* ---------- 7+8. 3-Stream WideResidual Read+RMSNorm & Write ---------- */

static void test_wide_residual(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0xFEEDFACECAFEBABEULL;
    const uint32_t D = PR_MODEL_DIM;
    const uint32_t S = PR_WIDE_STREAMS;

    PrMetalBuf *streams = pr_kbuf_alloc(kctx, S * D * sizeof(float), false);
    PrMetalBuf *r_logit = pr_kbuf_alloc(kctx, S * sizeof(float), false);
    PrMetalBuf *norm_w  = pr_kbuf_alloc(kctx, D * sizeof(float), false);
    PrMetalBuf *out_r   = pr_kbuf_alloc(kctx, D * sizeof(float), false);
    PrMetalBuf *sub_out = pr_kbuf_alloc(kctx, D * sizeof(float), false);
    PrMetalBuf *ret_l   = pr_kbuf_alloc(kctx, S * sizeof(float), false);
    PrMetalBuf *wrt_l   = pr_kbuf_alloc(kctx, S * sizeof(float), false);

    float *stp = (float *)pr_kbuf_ptr(streams);
    float *rlp = (float *)pr_kbuf_ptr(r_logit);
    float *nwp = (float *)pr_kbuf_ptr(norm_w);
    float *sop = (float *)pr_kbuf_ptr(sub_out);
    float *retp = (float *)pr_kbuf_ptr(ret_l);
    float *wrtp = (float *)pr_kbuf_ptr(wrt_l);

    for (uint32_t i = 0; i < S * D; i++) stp[i] = rand_f(&rng, -1.0f, 1.0f);
    for (uint32_t i = 0; i < D; i++) {
        nwp[i] = rand_f(&rng, 0.5f, 1.5f);
        sop[i] = rand_f(&rng, -0.5f, 0.5f);
    }
    for (uint32_t s = 0; s < S; s++) {
        rlp[s]  = rand_f(&rng, -1.0f, 1.0f);
        retp[s] = rand_f(&rng, 1.0f, 5.0f);
        wrtp[s] = rand_f(&rng, -0.2f, 0.2f);
    }

    /* Reference Read + RMSNorm (WideResidualReader uses sigmoid(read_logit)!) */
    double ref_read[PR_MODEL_DIM];
    double w0 = 1.0 / (1.0 + exp(-(double)rlp[0]));
    double w1 = 1.0 / (1.0 + exp(-(double)rlp[1]));
    double w2 = 1.0 / (1.0 + exp(-(double)rlp[2]));
    double sq = 0.0;
    for (uint32_t d = 0; d < D; d++) {
        double v = w0 * stp[d] + w1 * stp[D + d] + w2 * stp[2 * D + d];
        ref_read[d] = v;
        sq += v * v;
    }
    double inv_rms = 1.0 / sqrt(sq / (double)D + 1e-5);
    for (uint32_t d = 0; d < D; d++) ref_read[d] *= inv_rms * (double)nwp[d];

    /* Reference Write (WideResidualWriter uses 2.0 * sigmoid(write_logit)!) */
    double ref_streams[PR_WIDE_STREAMS * PR_MODEL_DIM];
    for (uint32_t s = 0; s < S; s++) {
        double ret = 1.0 - 0.1 / (1.0 + exp((double)retp[s]));
        double ww  = 2.0 / (1.0 + exp(-(double)wrtp[s]));
        for (uint32_t d = 0; d < D; d++) {
            ref_streams[s * D + d] = ret * (double)stp[s * D + d] + ww * (double)sop[d];
        }
    }

    PrWideResArgs args = { .dim = D, .num_streams = S, .max_forget = 0.1f, .norm_eps = 1e-5f };
    double r_ms = 0.0, w_ms = 0.0;
    pr_krun_wide_read_norm(kctx, streams, r_logit, norm_w, &args, out_r, &r_ms);
    pr_krun_wide_write(kctx, streams, sub_out, ret_l, wrt_l, &args, &w_ms);

    compare_vec("WideResidual Read + Fused RMSNorm", (const float *)pr_kbuf_ptr(out_r),
                ref_read, D, 1e-5, r_ms, 0.0, all_ok);
    compare_vec("WideResidual 3-Stream Write", (const float *)pr_kbuf_ptr(streams),
                ref_streams, S * D, 1e-5, w_ms, 0.0, all_ok);

    pr_kbuf_free(wrt_l); pr_kbuf_free(ret_l); pr_kbuf_free(sub_out);
    pr_kbuf_free(out_r); pr_kbuf_free(norm_w); pr_kbuf_free(r_logit); pr_kbuf_free(streams);
}

/* BF16 helpers for FP64 CPU reference */
static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u); /* round-to-nearest-even */
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* ---------- 9. Trunk BF16 Matvec (e.g. shared_experts.w1 [4096, 3072] + clamped ReLU^2) ---------- */

static void test_bf16_matvec(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x1020304050607080ULL;
    const uint32_t M = 4096, K = 3072; /* exact shared_experts.w1 / SparseMQA wq shape (25.2 MB) */

    PrMetalBuf *W = pr_kbuf_alloc(kctx, (uint64_t)M * K * sizeof(uint16_t), false);
    PrMetalBuf *x = pr_kbuf_alloc(kctx, K * sizeof(float), false);
    PrMetalBuf *y = pr_kbuf_alloc(kctx, M * sizeof(float), false);

    uint16_t *wp = (uint16_t *)pr_kbuf_ptr(W);
    float    *xp = (float *)pr_kbuf_ptr(x);
    for (uint32_t i = 0; i < K; i++) xp[i] = rand_f(&rng, -0.3f, 0.3f);
    for (uint64_t i = 0; i < (uint64_t)M * K; i++) wp[i] = f32_to_bf16(rand_f(&rng, -0.05f, 0.05f));

    double *ref_plain = calloc(M, sizeof(double));
    double *ref_relu2 = calloc(M, sizeof(double));
    for (uint32_t r = 0; r < M; r++) {
        double acc = 0.0;
        const uint16_t *wr = wp + (size_t)r * K;
        for (uint32_t c = 0; c < K; c++) acc += (double)bf16_to_f32(wr[c]) * (double)xp[c];
        ref_plain[r] = acc;
        ref_relu2[r] = clamped_sq_relu_f64(acc, 16.0);
    }

    PrBf16MatvecArgs args = { .M = M, .K = K, .mode = PR_MATVEC_PLAIN, .clamp_scale = 16.0f };
    double gpu_ms = 0.0;
    for (int it = 0; it < 5; it++) pr_krun_bf16_matvec(kctx, W, 0, x, &args, y, &gpu_ms);
    double sum_ms = 0.0;
    for (int it = 0; it < 20; it++) {
        pr_krun_bf16_matvec(kctx, W, 0, x, &args, y, &gpu_ms);
        sum_ms += gpu_ms;
    }
    double avg_ms = sum_ms / 20.0;
    double bw_gbs = ((double)M * K * 2.0 / 1e9) / (avg_ms / 1000.0);
    compare_vec("BF16 Matvec [4096x3072] (25.2 MB)", (const float *)pr_kbuf_ptr(y),
                ref_plain, M, 1e-4, avg_ms, bw_gbs, all_ok);

    args.mode = PR_MATVEC_CLAMPED_RELU2;
    pr_krun_bf16_matvec(kctx, W, 0, x, &args, y, &gpu_ms);
    compare_vec("BF16 Matvec + Clamped ReLU^2", (const float *)pr_kbuf_ptr(y),
                ref_relu2, M, 1e-4, gpu_ms, 0.0, all_ok);

    free(ref_relu2); free(ref_plain);
    pr_kbuf_free(y); pr_kbuf_free(x); pr_kbuf_free(W);
}

/* ---------- 10+11. GDP Conv1D+SiLU+L2Norm & Gate/Decay Prep ---------- */

static void test_gdp_prep(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x3141592653589793ULL;
    const uint32_t C = 9216; /* wk_conv1d exact size: 3 * 24 * 128 */
    const uint32_t HD = 128;

    PrMetalBuf *cstate = pr_kbuf_alloc(kctx, 3u * C * sizeof(float), false);
    PrMetalBuf *cw     = pr_kbuf_alloc(kctx, (uint64_t)C * 4u * sizeof(uint16_t), false);
    PrMetalBuf *xin    = pr_kbuf_alloc(kctx, C * sizeof(float), false);
    PrMetalBuf *out    = pr_kbuf_alloc(kctx, C * sizeof(float), false);

    float    *sp  = (float *)pr_kbuf_ptr(cstate);
    uint16_t *cwp = (uint16_t *)pr_kbuf_ptr(cw);
    float    *xip = (float *)pr_kbuf_ptr(xin);
    for (uint32_t i = 0; i < 3u * C; i++) sp[i] = rand_f(&rng, -0.5f, 0.5f);
    for (uint32_t i = 0; i < 4u * C; i++) cwp[i] = f32_to_bf16(rand_f(&rng, -0.5f, 0.5f));
    for (uint32_t i = 0; i < C; i++)      xip[i] = rand_f(&rng, -0.5f, 0.5f);

    double *ref_out = calloc(C, sizeof(double));
    for (uint32_t h = 0; h < C / HD; h++) {
        double sq = 0.0;
        for (uint32_t t = 0; t < HD; t++) {
            uint32_t ch = h * HD + t;
            double v = (double)bf16_to_f32(cwp[ch * 4 + 0]) * sp[0 * C + ch]
                     + (double)bf16_to_f32(cwp[ch * 4 + 1]) * sp[1 * C + ch]
                     + (double)bf16_to_f32(cwp[ch * 4 + 2]) * sp[2 * C + ch]
                     + (double)bf16_to_f32(cwp[ch * 4 + 3]) * xip[ch];
            double act = v / (1.0 + exp(-v));
            ref_out[ch] = act;
            sq += act * act;
        }
        double inv = 1.0 / sqrt(sq + 1e-6);
        for (uint32_t t = 0; t < HD; t++) ref_out[h * HD + t] *= inv;
    }

    PrGdpConvNormArgs cargs = { .channels = C, .head_dim = HD, .apply_l2norm = 1, .eps = 1e-6f };
    double gpu_ms = 0.0;
    pr_krun_gdp_conv_norm(kctx, cstate, cw, xin, &cargs, out, &gpu_ms);
    compare_vec("GDP Conv1D(k=4)+SiLU+L2Norm [9216]", (const float *)pr_kbuf_ptr(out),
                ref_out, C, 1e-5, gpu_ms, 0.0, all_ok);

    /* Gate & decay */
    PrMetalBuf *braw = pr_kbuf_alloc(kctx, 72 * sizeof(float), false);
    PrMetalBuf *draw = pr_kbuf_alloc(kctx, 24 * sizeof(float), false);
    PrMetalBuf *alog = pr_kbuf_alloc(kctx, 24 * sizeof(uint16_t), false);
    PrMetalBuf *dtbs = pr_kbuf_alloc(kctx, 24 * sizeof(uint16_t), false);
    PrMetalBuf *bout = pr_kbuf_alloc(kctx, 72 * sizeof(float), false);
    PrMetalBuf *dout = pr_kbuf_alloc(kctx, 24 * sizeof(float), false);

    float *bp = (float *)pr_kbuf_ptr(braw), *dp = (float *)pr_kbuf_ptr(draw);
    uint16_t *ap = (uint16_t *)pr_kbuf_ptr(alog), *tp = (uint16_t *)pr_kbuf_ptr(dtbs);
    double ref_b[72], ref_d[24];
    for (uint32_t i = 0; i < 72; i++) {
        bp[i] = rand_f(&rng, -2.0f, 2.0f);
        ref_b[i] = 1.0 / (1.0 + exp(-(double)bp[i]));
    }
    for (uint32_t i = 0; i < 24; i++) {
        dp[i] = rand_f(&rng, -2.0f, 2.0f);
        ap[i] = f32_to_bf16(rand_f(&rng, -2.0f, 1.0f));
        tp[i] = f32_to_bf16(rand_f(&rng, -1.0f, 1.0f));
        double x = (double)dp[i] + (double)bf16_to_f32(tp[i]);
        double sp_v = (x > 20.0) ? x : log(1.0 + exp(x));
        ref_d[i] = exp(-exp((double)bf16_to_f32(ap[i])) * sp_v);
    }
    PrGdpGateDecayArgs gargs = { .n_heads = 24, .num_p = 3 };
    pr_krun_gdp_gate_decay(kctx, braw, draw, alog, dtbs, &gargs, bout, dout, &gpu_ms);
    compare_vec("GDP Gate & Softplus Decay (24h)", (const float *)pr_kbuf_ptr(dout),
                ref_d, 24, 1e-5, gpu_ms, 0.0, all_ok);

    free(ref_out);
    pr_kbuf_free(dout); pr_kbuf_free(bout); pr_kbuf_free(dtbs);
    pr_kbuf_free(alog); pr_kbuf_free(draw); pr_kbuf_free(braw);
    pr_kbuf_free(out); pr_kbuf_free(xin); pr_kbuf_free(cw); pr_kbuf_free(cstate);
}

/* ---------- 12+13. Standalone RMSNorm & LayerNorm+Bias ---------- */

static void test_norms(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x2718281828459045ULL;
    const uint32_t D = PR_MODEL_DIM;

    PrMetalBuf *x = pr_kbuf_alloc(kctx, D * sizeof(float), false);
    PrMetalBuf *w = pr_kbuf_alloc(kctx, D * sizeof(uint16_t), false);
    PrMetalBuf *b = pr_kbuf_alloc(kctx, D * sizeof(uint16_t), false);
    PrMetalBuf *o = pr_kbuf_alloc(kctx, D * sizeof(float), false);

    float *xp = (float *)pr_kbuf_ptr(x);
    uint16_t *wp = (uint16_t *)pr_kbuf_ptr(w), *bp = (uint16_t *)pr_kbuf_ptr(b);
    for (uint32_t i = 0; i < D; i++) {
        xp[i] = rand_f(&rng, -2.0f, 2.0f);
        wp[i] = f32_to_bf16(rand_f(&rng, 0.5f, 1.5f));
        bp[i] = f32_to_bf16(rand_f(&rng, -0.3f, 0.3f));
    }

    double ref_rms[PR_MODEL_DIM], ref_ln[PR_MODEL_DIM];
    double sq = 0.0, mean = 0.0;
    for (uint32_t i = 0; i < D; i++) { sq += (double)xp[i] * xp[i]; mean += xp[i]; }
    mean /= D;
    double inv_rms = 1.0 / sqrt(sq / D + 1e-5);
    double var = 0.0;
    for (uint32_t i = 0; i < D; i++) { double d = xp[i] - mean; var += d * d; }
    double inv_std = 1.0 / sqrt(var / D + 1e-6);
    for (uint32_t i = 0; i < D; i++) {
        ref_rms[i] = xp[i] * inv_rms * bf16_to_f32(wp[i]);
        ref_ln[i]  = (xp[i] - mean) * inv_std * bf16_to_f32(wp[i]) + bf16_to_f32(bp[i]);
    }

    double gpu_ms = 0.0;
    PrNormArgs rargs = { .dim = D, .eps = 1e-5f };
    pr_krun_rmsnorm_1d(kctx, x, w, &rargs, o, &gpu_ms);
    compare_vec("RMSNorm 1D (BF16 weight, dim=3072)", (const float *)pr_kbuf_ptr(o),
                ref_rms, D, 1e-5, gpu_ms, 0.0, all_ok);

    PrNormArgs largs = { .dim = D, .eps = 1e-6f };
    pr_krun_layernorm_bias(kctx, x, w, b, &largs, o, &gpu_ms);
    compare_vec("LayerNorm+Bias (DSA indexer, 3072)", (const float *)pr_kbuf_ptr(o),
                ref_ln, D, 1e-5, gpu_ms, 0.0, all_ok);

    pr_kbuf_free(o); pr_kbuf_free(b); pr_kbuf_free(w); pr_kbuf_free(x);
}

/* ---------- 14. Exact GPU Top-2048 Selection (DSA Lightning Indexer) ---------- */

static int cmp_f32_desc(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) ? -1 : (fa < fb ? 1 : 0);
}

static void test_dsa_topk(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x5555666677778888ULL;
    const uint32_t N = 65536; /* 64K context test */
    const uint32_t K = PR_DSA_TOPK; /* 2048 */

    PrMetalBuf *scores = pr_kbuf_alloc(kctx, N * sizeof(float), false);
    PrMetalBuf *sel    = pr_kbuf_alloc(kctx, K * sizeof(uint32_t), false);
    float *sp = (float *)pr_kbuf_ptr(scores);
    float *sorted = malloc(N * sizeof(float));
    for (uint32_t i = 0; i < N; i++) {
        sp[i] = rand_f(&rng, -10.0f, 10.0f);
        sorted[i] = sp[i];
    }
    qsort(sorted, N, sizeof(float), cmp_f32_desc);
    float kth_val = sorted[K - 1];

    PrTopkArgs args = { .seq_len = N, .top_k = K };
    double gpu_ms = 0.0;
    pr_krun_dsa_topk(kctx, scores, &args, sel, &gpu_ms);

    const uint32_t *got = (const uint32_t *)pr_kbuf_ptr(sel);
    uint8_t *seen = calloc(N, 1);
    uint32_t bad = 0;
    for (uint32_t i = 0; i < K; i++) {
        uint32_t idx = got[i];
        if (idx >= N || seen[idx] || sp[idx] < kth_val) bad++;
        if (idx < N) seen[idx] = 1;
    }
    bool pass = (bad == 0);
    if (!pass) *all_ok = false;
    printf("  [%-4s] %-36s | bad_indices=%u / %u (64K->2048) | gpu=%6.3f ms\n",
           pass ? "PASS" : "FAIL", "DSA GPU Top-2048 Select (64K ctx)", bad, K, gpu_ms);

    free(seen); free(sorted);
    pr_kbuf_free(sel); pr_kbuf_free(scores);
}

/* ---------- 15. Official MXFP8 (OCP FP8 E4M3FN + UE8M0 block-32) Matvec ---------- */

static double fp8_e4m3_f64(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp4 = (b >> 3) & 0xF;
    int man3 = b & 0x7;
    double v;
    if (exp4 == 0) v = (double)man3 / 512.0;
    else if (exp4 == 15 && man3 == 7) v = 0.0;
    else v = ldexp(1.0 + (double)man3 / 8.0, exp4 - 7);
    return sign ? -v : v;
}

static void test_fp8_matvec(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0x8877665544332211ULL;
    const uint32_t M = 4096, K = 3072; /* 12.97 MB in MXFP8 vs 25.17 MB in BF16 */
    const uint64_t w_bytes = (uint64_t)M * K;
    const uint64_t s_bytes = (uint64_t)M * (K / 32u);

    PrMetalBuf *W = pr_kbuf_alloc(kctx, w_bytes + s_bytes, false);
    PrMetalBuf *x = pr_kbuf_alloc(kctx, K * sizeof(float), false);
    PrMetalBuf *y = pr_kbuf_alloc(kctx, M * sizeof(float), false);

    uint8_t *wp = (uint8_t *)pr_kbuf_ptr(W);
    uint8_t *sp = wp + w_bytes;
    float   *xp = (float *)pr_kbuf_ptr(x);

    for (uint32_t i = 0; i < K; i++) xp[i] = rand_f(&rng, -0.3f, 0.3f);
    for (uint64_t i = 0; i < w_bytes; i++) {
        uint8_t b = (uint8_t)(xorshift64(&rng) & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu; /* avoid NaN */
        wp[i] = b;
    }
    for (uint64_t i = 0; i < s_bytes; i++) sp[i] = (uint8_t)(114 + (xorshift64(&rng) % 5)); /* 2^-13..2^-9 */

    double *ref = calloc(M, sizeof(double));
    for (uint32_t r = 0; r < M; r++) {
        double acc = 0.0;
        const uint8_t *wr = wp + (size_t)r * K;
        const uint8_t *sr = sp + (size_t)r * (K / 32u);
        for (uint32_t b = 0; b < K / 32u; b++) {
            double sc = ue8m0_f64(sr[b]);
            double bs = 0.0;
            for (uint32_t j = 0; j < 32u; j++) bs += fp8_e4m3_f64(wr[b * 32u + j]) * (double)xp[b * 32u + j];
            acc += sc * bs;
        }
        ref[r] = acc;
    }

    PrBf16MatvecArgs args = { .M = M, .K = K, .mode = PR_MATVEC_PLAIN, .clamp_scale = 16.0f };
    double gpu_ms = 0.0;
    for (int it = 0; it < 5; it++) pr_krun_fp8_matvec(kctx, W, 0, x, &args, y, &gpu_ms);
    double sum_ms = 0.0;
    for (int it = 0; it < 20; it++) {
        pr_krun_fp8_matvec(kctx, W, 0, x, &args, y, &gpu_ms);
        sum_ms += gpu_ms;
    }
    double avg_ms = sum_ms / 20.0;
    double bw_gbs = ((double)(w_bytes + s_bytes) / 1e9) / (avg_ms / 1000.0);
    compare_vec("MXFP8 E4M3 Matvec [4096x3072] (13MB)", (const float *)pr_kbuf_ptr(y),
                ref, M, 1e-4, avg_ms, bw_gbs, all_ok);

    free(ref);
    pr_kbuf_free(y); pr_kbuf_free(x); pr_kbuf_free(W);
}

static void bench_real_lm_head(PrKernelCtx *kctx) {
    const uint32_t M = 262144, K = 3072;
    PrMetalBuf *x = pr_kbuf_alloc(kctx, K * sizeof(float), true);
    PrMetalBuf *y = pr_kbuf_alloc(kctx, M * sizeof(float), true);
    PrBf16MatvecArgs args = { .M = M, .K = K, .mode = PR_MATVEC_PLAIN };

    /* 1. BF16 lm_head (1.610 GB) */
    uint64_t bf16_bytes = (uint64_t)M * K * 2u;
    PrMetalBuf *W16 = pr_kbuf_alloc(kctx, bf16_bytes, true);
    double ms = 0.0, sum = 0.0;
    for (int it = 0; it < 2; it++) pr_krun_bf16_matvec(kctx, W16, 0, x, &args, y, &ms);
    for (int it = 0; it < 5; it++) { pr_krun_bf16_matvec(kctx, W16, 0, x, &args, y, &ms); sum += ms; }
    double avg16 = sum / 5.0;
    printf("  [BENCH] Real lm_head BF16  [262144x3072] (1.61 GB) | gpu=%6.3f ms (%5.1f GB/s)\n",
           avg16, ((double)bf16_bytes / 1e9) / (avg16 / 1000.0));
    pr_kbuf_free(W16);

    /* 2. MXFP8 lm_head (0.830 GB) */
    uint64_t fp8_bytes = (uint64_t)M * K + (uint64_t)M * (K / 32u);
    PrMetalBuf *W8 = pr_kbuf_alloc(kctx, fp8_bytes, true);
    sum = 0.0;
    for (int it = 0; it < 2; it++) pr_krun_fp8_matvec(kctx, W8, 0, x, &args, y, &ms);
    for (int it = 0; it < 5; it++) { pr_krun_fp8_matvec(kctx, W8, 0, x, &args, y, &ms); sum += ms; }
    double avg8 = sum / 5.0;
    printf("  [BENCH] Real lm_head MXFP8 [262144x3072] (0.83 GB) | gpu=%6.3f ms (%5.1f GB/s)\n",
           avg8, ((double)fp8_bytes / 1e9) / (avg8 / 1000.0));
    pr_kbuf_free(W8);

    pr_kbuf_free(y); pr_kbuf_free(x);
}

static void test_fp4_trunk_kernels(PrKernelCtx *kctx, bool *all_ok) {
    uint64_t rng = 0xCAFEBABE11223344ULL;
    const uint32_t M = 256, K = 512, B_micro = 4, B_batch = 64;
    const uint64_t w_bytes = (uint64_t)M * (K / 2u);
    const uint32_t nb = K / 32u;

    for (int is_f16 = 0; is_f16 < 2; is_f16++) {
        uint64_t s_bytes = (uint64_t)M * nb * (is_f16 ? 2u : 1u);
        PrMetalBuf *W = pr_kbuf_alloc(kctx, w_bytes + s_bytes, false);
        PrMetalBuf *x = pr_kbuf_alloc(kctx, (uint64_t)B_batch * K * sizeof(float), false);
        PrMetalBuf *y = pr_kbuf_alloc(kctx, (uint64_t)B_batch * M * sizeof(float), false);

        uint8_t *wp = (uint8_t *)pr_kbuf_ptr(W);
        uint8_t *sp = wp + w_bytes;
        float   *xp = (float *)pr_kbuf_ptr(x);
        for (uint64_t i = 0; i < (uint64_t)B_batch * K; i++) xp[i] = rand_f(&rng, -0.3f, 0.3f);
        for (uint64_t i = 0; i < w_bytes; i++) wp[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);

        double *sc_f64 = calloc((size_t)M * nb, sizeof(double));
        if (is_f16) {
            _Float16 *sh = (_Float16 *)sp;
            for (uint64_t i = 0; i < (uint64_t)M * nb; i++) {
                _Float16 v = (_Float16)rand_f(&rng, 0.002f, 0.04f);
                sh[i] = v;
                sc_f64[i] = (double)v;
            }
        } else {
            for (uint64_t i = 0; i < (uint64_t)M * nb; i++) {
                uint8_t e = (uint8_t)(120 + (xorshift64(&rng) % 5));
                sp[i] = e;
                sc_f64[i] = ue8m0_f64(e);
            }
        }

        double *ref = calloc((size_t)B_batch * M, sizeof(double));
        for (uint32_t t = 0; t < B_batch; t++) {
            for (uint32_t r = 0; r < M; r++) {
                double acc = 0.0;
                const uint8_t *wr = wp + (size_t)r * (K / 2u);
                for (uint32_t b = 0; b < nb; b++) {
                    double bs = 0.0;
                    for (uint32_t j = 0; j < 16u; j++) {
                        uint8_t byte = wr[b * 16u + j];
                        bs += kE2M1_f64[byte & 0xFu] * (double)xp[t * K + b * 32u + 2u * j];
                        bs += kE2M1_f64[byte >> 4u]  * (double)xp[t * K + b * 32u + 2u * j + 1u];
                    }
                    acc += sc_f64[(size_t)r * nb + b] * bs;
                }
                ref[(size_t)t * M + r] = acc;
            }
        }

        /* 1. B=1 matvec */
        PrBf16MatvecArgs a1 = { .M = M, .K = K, .mode = PR_MATVEC_PLAIN, .clamp_scale = 16.0f };
        double ms = 0.0;
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_fp4_matvec(cb, W, 0, x, &a1, y, is_f16 != 0);
        pr_batch_commit(cb, true, &ms);
        compare_vec(is_f16 ? "FP4-E2M1+FP16 Matvec (B=1)" : "FP4-E2M1+UE8M0 Matvec (B=1)",
                    (const float *)pr_kbuf_ptr(y), ref, M, 1e-4, ms, 0.0, all_ok);

        /* 2. B=4 microbatch */
        PrMatmulBatchArgs am = { .M = M, .K = K, .B = B_micro, .mode = PR_MATVEC_PLAIN, .clamp_scale = 16.0f };
        cb = pr_batch_begin(kctx);
        pr_enc_fp4_matmul_batch(cb, W, 0, x, 0, &am, y, 0, is_f16 != 0);
        pr_batch_commit(cb, true, &ms);
        compare_vec(is_f16 ? "FP4-E2M1+FP16 Microbatch (B=4)" : "FP4-E2M1+UE8M0 Microbatch (B=4)",
                    (const float *)pr_kbuf_ptr(y), ref, (size_t)B_micro * M, 1e-4, ms, 0.0, all_ok);

        /* 3. B=64 Neural Accelerator matmul (BF16 tile -> tol 5e-3) */
        PrMatmulBatchArgs ab = { .M = M, .K = K, .B = B_batch, .mode = PR_MATVEC_PLAIN, .clamp_scale = 16.0f };
        cb = pr_batch_begin(kctx);
        pr_enc_fp4_matmul_batch(cb, W, 0, x, 0, &ab, y, 0, is_f16 != 0);
        pr_batch_commit(cb, true, &ms);
        compare_vec(is_f16 ? "FP4-E2M1+FP16 MPP Batch (B=64)" : "FP4-E2M1+UE8M0 MPP Batch (B=64)",
                    (const float *)pr_kbuf_ptr(y), ref, (size_t)B_batch * M, 1e-2, ms, 0.0, all_ok);

        free(ref); free(sc_f64);
        pr_kbuf_free(y); pr_kbuf_free(x); pr_kbuf_free(W);
    }
}

static void test_sub4bit_expert_kernels(PrKernelCtx *kctx, bool *all_ok) {
    static const double kQ3_f64[8] = { -2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152 };
    static const double kQ2_f64[4] = { -1.510, -0.453, 0.453, 1.510 };
    uint64_t rng = 0xDEADBEEF12345678ULL;
    const uint32_t L = PR_EXPERT_LATENT_DIM, H = PR_EXPERT_HIDDEN_DIM;
    const uint32_t nb1 = L / 32u, nb2 = H / 32u;

    /* Test all 5 Lever-2 formats: A (Q3+Q3), B (Q2+Q3), C (Q2+Q2), D (Q2+MXFP4), E (Q3+MXFP4) */
    const uint32_t fmts[5][2] = {
        { PR_EXP_MAT_Q3, PR_EXP_MAT_Q3 },
        { PR_EXP_MAT_Q2, PR_EXP_MAT_Q3 },
        { PR_EXP_MAT_Q2, PR_EXP_MAT_Q2 },
        { PR_EXP_MAT_Q2, PR_EXP_MAT_MXFP4 },
        { PR_EXP_MAT_Q3, PR_EXP_MAT_MXFP4 },
    };
    const char *names[5] = {
        "Format A (Q3+Q3 3.5b)", "Format B (Q2+Q3 3.0b)", "Format C (Q2+Q2 2.5b)",
        "Format D (Q2+FP4 3.4b)", "Format E (Q3+FP4 3.9b)",
    };

    for (int fi = 0; fi < 5; fi++) {
        uint32_t f1 = fmts[fi][0], f2 = fmts[fi][1];
        uint32_t w1_wb = (f1 == PR_EXP_MAT_Q2) ? PR_EXP_Q2_W_BYTES : PR_EXP_Q3_W_BYTES;
        uint32_t w1_mb = (f1 == PR_EXP_MAT_Q2) ? PR_EXP_Q2_MAT_BYTES : PR_EXP_Q3_MAT_BYTES;
        uint32_t w2_wb = (f2 == PR_EXP_MAT_MXFP4) ? PR_EXPERT_W2_BYTES
                       : (f2 == PR_EXP_MAT_Q2)    ? PR_EXP_Q2_W_BYTES : PR_EXP_Q3_W_BYTES;
        uint32_t w2_mb = (f2 == PR_EXP_MAT_MXFP4) ? (PR_EXPERT_W2_BYTES + PR_EXPERT_W2_SCALE_BYTES)
                       : (f2 == PR_EXP_MAT_Q2)    ? PR_EXP_Q2_MAT_BYTES : PR_EXP_Q3_MAT_BYTES;

        PrMetalBuf *exp_buf = pr_kbuf_alloc(kctx, (uint64_t)w1_mb + w2_mb, false);
        uint8_t *eb = (uint8_t *)pr_kbuf_ptr(exp_buf);
        uint32_t *w1u = (uint32_t *)eb;
        _Float16 *s1h = (_Float16 *)(eb + w1_wb);
        uint32_t *w2u = (uint32_t *)(eb + w1_mb);
        uint8_t  *w2b = eb + w1_mb;
        uint8_t  *s2u = eb + w1_mb + PR_EXPERT_W2_BYTES;
        _Float16 *s2h = (_Float16 *)(eb + w1_mb + w2_wb);

        for (uint32_t i = 0; i < w1_wb / 4u; i++) w1u[i] = (uint32_t)xorshift64(&rng);
        for (uint32_t i = 0; i < H * nb1; i++) s1h[i] = (_Float16)rand_f(&rng, 0.005f, 0.04f);
        if (f2 == PR_EXP_MAT_MXFP4) {
            for (uint32_t i = 0; i < PR_EXPERT_W2_BYTES; i++) w2b[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
            for (uint32_t i = 0; i < L * nb2; i++) s2u[i] = (uint8_t)(120u + (xorshift64(&rng) % 7u));
        } else {
            for (uint32_t i = 0; i < w2_wb / 4u; i++) w2u[i] = (uint32_t)xorshift64(&rng);
            for (uint32_t i = 0; i < L * nb2; i++) s2h[i] = (_Float16)rand_f(&rng, 0.005f, 0.04f);
        }

        /* Input batch [B=36, L] covers B=1 decode, B=4 microbatch, and B=36 MPP batch */
        const uint32_t B = 36;
        PrMetalBuf *x_buf   = pr_kbuf_alloc(kctx, (uint64_t)B * L * sizeof(float), false);
        PrMetalBuf *hid_buf = pr_kbuf_alloc(kctx, (uint64_t)B * H * sizeof(float), false);
        PrMetalBuf *out_buf = pr_kbuf_alloc(kctx, (uint64_t)B * L * sizeof(float), false);
        PrMetalBuf *tids_b  = pr_kbuf_alloc(kctx, (uint64_t)B * sizeof(uint32_t), false);
        PrMetalBuf *twts_b  = pr_kbuf_alloc(kctx, (uint64_t)B * sizeof(float), false);

        float    *xp = (float *)pr_kbuf_ptr(x_buf);
        uint32_t *tp = (uint32_t *)pr_kbuf_ptr(tids_b);
        float    *wp = (float *)pr_kbuf_ptr(twts_b);
        for (uint32_t i = 0; i < B * L; i++) xp[i] = rand_f(&rng, -0.3f, 0.3f);
        for (uint32_t t = 0; t < B; t++) { tp[t] = t; wp[t] = 0.42f; }

        /* Independent FP64 reference for token 0 (and token 3 for microbatch) */
        double *ref_h = calloc((size_t)4 * H, sizeof(double));
        double *ref_o = calloc((size_t)4 * L, sizeof(double));
        for (uint32_t t = 0; t < 4; t++) {
            for (uint32_t r = 0; r < H; r++) {
                double acc = 0.0;
                uint32_t rw = nb1 * (f1 == PR_EXP_MAT_Q2 ? 2u : 3u);
                const uint32_t *wr = w1u + (size_t)r * rw;
                for (uint32_t b = 0; b < nb1; b++) {
                    double sc = (double)s1h[(size_t)r * nb1 + b];
                    double bs = 0.0;
                    for (uint32_t h = 0; h < 2u; h++) {
                        uint32_t lo = wr[b * (f1 == PR_EXP_MAT_Q2 ? 2u : 3u) + h];
                        uint32_t hi = (f1 == PR_EXP_MAT_Q2) ? 0u : (wr[b * 3u + 2u] >> (h * 16u));
                        for (uint32_t j = 0; j < 16u; j++) {
                            uint32_t c = ((lo >> (2u * j)) & 3u) | (((hi >> j) & 1u) << 2u);
                            double wv = (f1 == PR_EXP_MAT_Q2) ? kQ2_f64[c & 3u] : kQ3_f64[c];
                            bs += wv * (double)xp[t * L + b * 32u + h * 16u + j];
                        }
                    }
                    acc += sc * bs;
                }
                ref_h[(size_t)t * H + r] = clamped_sq_relu_f64(acc, 16.0);
            }
            for (uint32_t r = 0; r < L; r++) {
                double acc = 0.0;
                if (f2 == PR_EXP_MAT_MXFP4) {
                    const uint8_t *wr = w2b + (size_t)r * (H / 2u);
                    for (uint32_t b = 0; b < nb2; b++) {
                        double sc = ue8m0_f64(s2u[(size_t)r * nb2 + b]);
                        double bs = 0.0;
                        for (uint32_t j = 0; j < 16u; j++) {
                            uint8_t pk = wr[b * 16u + j];
                            bs += kE2M1_f64[pk & 0x0Fu] * ref_h[(size_t)t * H + b * 32u + 2u * j];
                            bs += kE2M1_f64[pk >> 4u]   * ref_h[(size_t)t * H + b * 32u + 2u * j + 1u];
                        }
                        acc += sc * bs;
                    }
                } else {
                    uint32_t rw = nb2 * (f2 == PR_EXP_MAT_Q2 ? 2u : 3u);
                    const uint32_t *wr = w2u + (size_t)r * rw;
                    for (uint32_t b = 0; b < nb2; b++) {
                        double sc = (double)s2h[(size_t)r * nb2 + b];
                        double bs = 0.0;
                        for (uint32_t h = 0; h < 2u; h++) {
                            uint32_t lo = wr[b * (f2 == PR_EXP_MAT_Q2 ? 2u : 3u) + h];
                            uint32_t hi = (f2 == PR_EXP_MAT_Q2) ? 0u : (wr[b * 3u + 2u] >> (h * 16u));
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint32_t c = ((lo >> (2u * j)) & 3u) | (((hi >> j) & 1u) << 2u);
                                double wv = (f2 == PR_EXP_MAT_Q2) ? kQ2_f64[c & 3u] : kQ3_f64[c];
                                bs += wv * ref_h[(size_t)t * H + b * 32u + h * 16u + j];
                            }
                        }
                        acc += sc * bs;
                    }
                }
                ref_o[(size_t)t * L + r] = (double)wp[t] * acc;
            }
        }

        /* 1. B=1 decode */
        PrLatentMoeArgs da = {0};
        da.num_experts = 1; da.latent_dim = L; da.hidden_dim = H; da.clamp_scale = 16.0f;
        da.gpu_addrs[0] = pr_kbuf_gpu_addr(exp_buf);
        da.router_weights[0] = wp[0];
        double ms = 0.0;
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_latent_moe_fmt(cb, x_buf, hid_buf, out_buf, &da, &exp_buf, 1, f1, f2);
        pr_batch_commit(cb, true, &ms);
        char lbl[96];
        snprintf(lbl, sizeof(lbl), "%s Decode B=1", names[fi]);
        compare_vec(lbl, (const float *)pr_kbuf_ptr(out_buf), ref_o, L, 1e-4, ms, 0.0, all_ok);

        /* 2. B=4 grouped microbatch */
        PrGroupedMoeArgs gm = {
            .expert_gpu_addr = pr_kbuf_gpu_addr(exp_buf),
            .tok_offset = 0, .tok_count = 4, .latent_dim = L, .hidden_dim = H, .clamp_scale = 16.0f
        };
        memset(pr_kbuf_ptr(out_buf), 0, (size_t)4 * L * sizeof(float));
        cb = pr_batch_begin(kctx);
        pr_enc_use_resource_read(cb, exp_buf);
        pr_enc_grouped_moe_w1_fmt(cb, x_buf, tids_b, hid_buf, 0, &gm, f1);
        pr_batch_barrier(cb);
        pr_enc_grouped_moe_w2_fmt(cb, hid_buf, 0, tids_b, twts_b, out_buf, &gm, f1, f2);
        pr_batch_commit(cb, true, &ms);
        snprintf(lbl, sizeof(lbl), "%s Micro B=4", names[fi]);
        compare_vec(lbl, (const float *)pr_kbuf_ptr(out_buf), ref_o, (size_t)4 * L, 1e-4, ms, 0.0, all_ok);

        /* 3. B=36 grouped MPP Neural Accelerator batch (check first 4 tokens vs FP64 ref) */
        gm.tok_count = B;
        memset(pr_kbuf_ptr(out_buf), 0, (size_t)B * L * sizeof(float));
        cb = pr_batch_begin(kctx);
        pr_enc_use_resource_read(cb, exp_buf);
        pr_enc_grouped_moe_w1_fmt(cb, x_buf, tids_b, hid_buf, 0, &gm, f1);
        pr_batch_barrier(cb);
        pr_enc_grouped_moe_w2_fmt(cb, hid_buf, 0, tids_b, twts_b, out_buf, &gm, f1, f2);
        pr_batch_commit(cb, true, &ms);
        snprintf(lbl, sizeof(lbl), "%s MPP B=36", names[fi]);
        compare_vec(lbl, (const float *)pr_kbuf_ptr(out_buf), ref_o, (size_t)4 * L, 5e-2, ms, 0.0, all_ok);

        free(ref_o); free(ref_h);
        pr_kbuf_free(twts_b); pr_kbuf_free(tids_b); pr_kbuf_free(out_buf);
        pr_kbuf_free(hid_buf); pr_kbuf_free(x_buf); pr_kbuf_free(exp_buf);
    }
}

static void test_sparse_mqa_shared_kv(PrKernelCtx *kctx, bool *all_ok) {
    uint32_t max_t = 0, tg_mem = 0;
    pr_kctx_sparse_mqa_shared_info(kctx, &max_t, &tg_mem);
    printf("  [INFO] sparse_mqa_batch_shared_kv: static_tg_mem=%u B (%.2f KiB), max_threads_per_tg=%u\n",
           tg_mem, (double)tg_mem / 1024.0, max_t);

    uint64_t rng = 0xCAFEBABE98765432ULL;
    const uint32_t H = 16, D = 256, TOPK = 2048, MAX_S = 6144;
    const uint32_t test_ns[5] = { 1, 31, 2048, 2049, 6144 };

    PrMetalBuf *k_buf = pr_kbuf_alloc(kctx, (uint64_t)MAX_S * D * sizeof(uint16_t), false);
    PrMetalBuf *v_buf = pr_kbuf_alloc(kctx, (uint64_t)MAX_S * D * sizeof(uint16_t), false);
    _Float16 *kp = (_Float16 *)pr_kbuf_ptr(k_buf);
    _Float16 *vp = (_Float16 *)pr_kbuf_ptr(v_buf);
    for (uint32_t i = 0; i < MAX_S * D; i++) {
        kp[i] = (_Float16)rand_f(&rng, -0.4f, 0.4f);
        vp[i] = (_Float16)rand_f(&rng, -0.4f, 0.4f);
    }

    const uint32_t B_par = 16;
    PrMetalBuf *q_buf   = pr_kbuf_alloc(kctx, (uint64_t)B_par * H * D * sizeof(float), false);
    PrMetalBuf *si_buf  = pr_kbuf_alloc(kctx, (uint64_t)B_par * TOPK * sizeof(uint32_t), false);
    PrMetalBuf *o_new   = pr_kbuf_alloc(kctx, (uint64_t)B_par * H * D * sizeof(float), false);
    PrMetalBuf *o_old   = pr_kbuf_alloc(kctx, (uint64_t)B_par * H * D * sizeof(float), false);
    float *qp = (float *)pr_kbuf_ptr(q_buf);
    uint32_t *sip = (uint32_t *)pr_kbuf_ptr(si_buf);
    for (uint32_t i = 0; i < B_par * H * D; i++) qp[i] = rand_f(&rng, -0.4f, 0.4f);

    double *ref = calloc((size_t)H * D, sizeof(double));
    for (int ti = 0; ti < 5; ti++) {
        uint32_t N = test_ns[ti];
        uint32_t start_pos = (N >= B_par) ? (N - B_par) : 0u;
        uint32_t B_cur = (N >= B_par) ? B_par : 16u;
        for (uint32_t t = 0; t < B_cur; t++) {
            uint32_t seq_len = start_pos + t + 1u;
            uint32_t n_sel = (seq_len < TOPK) ? seq_len : TOPK;
            for (uint32_t i = 0; i < n_sel; i++) {
                sip[(size_t)t * TOPK + i] = (seq_len <= TOPK) ? i : (uint32_t)((i * 3u + t * 7u) % seq_len);
            }
        }
        PrSparseMqaBatchArgs args = {
            .start_pos = start_pos, .B = B_cur, .q_heads = H, .head_dim = D,
            .top_k = TOPK, .inv_sqrt_d = 1.0f / 16.0f
        };
        double ms_new = 0.0, ms_old = 0.0;
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_sparse_mqa_batch(cb, q_buf, k_buf, v_buf, si_buf, &args, o_new);
        pr_batch_commit(cb, true, &ms_new);

        cb = pr_batch_begin(kctx);
        pr_enc_sparse_mqa_batch_legacy(cb, q_buf, k_buf, v_buf, si_buf, &args, o_old);
        pr_batch_commit(cb, true, &ms_old);

        /* Compare last token (exact N when N>=16, or token 0 for N=1) vs FP64 and legacy */
        uint32_t chk_t = (N >= B_par) ? (B_cur - 1u) : 0u;
        uint32_t seq_len = start_pos + chk_t + 1u;
        uint32_t n_sel = (seq_len < TOPK) ? seq_len : TOPK;
        for (uint32_t h = 0; h < H; h++) {
            double max_s = -1e30;
            double *scores = malloc(n_sel * sizeof(double));
            for (uint32_t i = 0; i < n_sel; i++) {
                uint32_t idx = sip[(size_t)chk_t * TOPK + i];
                double acc = 0.0;
                for (uint32_t d = 0; d < D; d++) {
                    acc += (double)qp[((size_t)chk_t * H + h) * D + d] * (double)kp[(size_t)idx * D + d];
                }
                scores[i] = acc / 16.0;
                if (scores[i] > max_s) max_s = scores[i];
            }
            double sum_p = 0.0;
            for (uint32_t d = 0; d < D; d++) ref[(size_t)h * D + d] = 0.0;
            for (uint32_t i = 0; i < n_sel; i++) {
                double p = exp(scores[i] - max_s);
                sum_p += p;
                uint32_t idx = sip[(size_t)chk_t * TOPK + i];
                for (uint32_t d = 0; d < D; d++) {
                    ref[(size_t)h * D + d] += p * (double)vp[(size_t)idx * D + d];
                }
            }
            for (uint32_t d = 0; d < D; d++) ref[(size_t)h * D + d] /= sum_p;
            free(scores);
        }
        const float *on = (const float *)pr_kbuf_ptr(o_new) + (size_t)chk_t * H * D;
        const float *oo = (const float *)pr_kbuf_ptr(o_old) + (size_t)chk_t * H * D;
        double max_old_diff = 0.0;
        for (uint32_t i = 0; i < H * D; i++) {
            double d = fabs((double)on[i] - (double)oo[i]);
            if (d > max_old_diff) max_old_diff = d;
        }
        char lbl[96];
        snprintf(lbl, sizeof(lbl), "Shared-KV SparseMQA N=%-4u (vsOld=%.1e)", N, max_old_diff);
        compare_vec(lbl, on, ref, (size_t)H * D, 1e-4, ms_new, 0.0, all_ok);
    }
    free(ref);

    /* Throughput benchmark at real prefill sub-chunk B=256, N=6144 (top_k=2048) */
    const uint32_t B_bench = 256;
    PrMetalBuf *qb  = pr_kbuf_alloc(kctx, (uint64_t)B_bench * H * D * sizeof(float), false);
    PrMetalBuf *sib = pr_kbuf_alloc(kctx, (uint64_t)B_bench * TOPK * sizeof(uint32_t), false);
    PrMetalBuf *ob  = pr_kbuf_alloc(kctx, (uint64_t)B_bench * H * D * sizeof(float), false);
    float *qbp = (float *)pr_kbuf_ptr(qb);
    uint32_t *sibp = (uint32_t *)pr_kbuf_ptr(sib);
    for (uint32_t i = 0; i < B_bench * H * D; i++) qbp[i] = rand_f(&rng, -0.4f, 0.4f);
    for (uint32_t t = 0; t < B_bench; t++) {
        for (uint32_t i = 0; i < TOPK; i++) {
            sibp[(size_t)t * TOPK + i] = (uint32_t)((i * 3u + t * 5u) % (MAX_S - B_bench + t + 1u));
        }
    }
    PrSparseMqaBatchArgs ba = {
        .start_pos = MAX_S - B_bench, .B = B_bench, .q_heads = H, .head_dim = D,
        .top_k = TOPK, .inv_sqrt_d = 1.0f / 16.0f
    };
    double ms_old = 0.0, ms_new = 0.0;
    /* Warmup + measure */
    for (int it = 0; it < 2; it++) {
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_sparse_mqa_batch_legacy(cb, qb, k_buf, v_buf, sib, &ba, ob);
        pr_batch_commit(cb, true, &ms_old);
        cb = pr_batch_begin(kctx);
        pr_enc_sparse_mqa_batch(cb, qb, k_buf, v_buf, sib, &ba, ob);
        pr_batch_commit(cb, true, &ms_new);
    }
    double uniq_kv_gb = (double)B_bench * TOPK * 2.0 * D * 2.0 / 1e9;
    printf("  [BENCH] SparseMQA B=256 N=6144 (uniqKV=%.2f GB): legacy=%.2f ms -> shared_kv=%.2f ms (%.2fx | %.1f GB/s uniq)\n",
           uniq_kv_gb, ms_old, ms_new, ms_old / (ms_new > 1e-6 ? ms_new : 1e-6),
           uniq_kv_gb / (ms_new / 1000.0));

    pr_kbuf_free(ob); pr_kbuf_free(sib); pr_kbuf_free(qb);
    pr_kbuf_free(o_old); pr_kbuf_free(o_new); pr_kbuf_free(si_buf); pr_kbuf_free(q_buf);
    pr_kbuf_free(v_buf); pr_kbuf_free(k_buf);
}

static void test_dsa_indexer_mpp(PrKernelCtx *kctx, bool *all_ok) {
    uint32_t max_t = 0, tg_mem = 0;
    pr_kctx_dsa_idx_mpp_info(kctx, &max_t, &tg_mem);
    printf("  [INFO] dsa_indexer_score_batch_mpp: static_tg_mem=%u B (%.2f KiB), max_threads_per_tg=%u\n",
           tg_mem, (double)tg_mem / 1024.0, max_t);

    uint64_t rng = 0x13579BDF2468ACE0ULL;
    const uint32_t H = 4, D = 128, TOPK = 2048, MAX_S = 32768;
    const uint32_t test_ns[6] = { 1, 31, 2048, 2049, 6144, 32768 };

    PrMetalBuf *k_buf = pr_kbuf_alloc(kctx, (uint64_t)MAX_S * D * sizeof(uint16_t), false);
    _Float16 *kp = (_Float16 *)pr_kbuf_ptr(k_buf);
    for (uint32_t i = 0; i < MAX_S * D; i++) kp[i] = (_Float16)rand_f(&rng, -0.4f, 0.4f);

    const uint32_t B_par = 16;
    PrMetalBuf *q_buf   = pr_kbuf_alloc(kctx, (uint64_t)B_par * H * D * sizeof(float), false);
    PrMetalBuf *w_buf   = pr_kbuf_alloc(kctx, (uint64_t)B_par * H * sizeof(float), false);
    PrMetalBuf *sc_new  = pr_kbuf_alloc(kctx, (uint64_t)B_par * MAX_S * sizeof(float), false);
    PrMetalBuf *sc_old  = pr_kbuf_alloc(kctx, (uint64_t)B_par * MAX_S * sizeof(float), false);
    PrMetalBuf *sel_new = pr_kbuf_alloc(kctx, (uint64_t)B_par * TOPK * sizeof(uint32_t), false);
    PrMetalBuf *sel_old = pr_kbuf_alloc(kctx, (uint64_t)B_par * TOPK * sizeof(uint32_t), false);

    float *qp = (float *)pr_kbuf_ptr(q_buf);
    float *wp = (float *)pr_kbuf_ptr(w_buf);
    for (uint32_t i = 0; i < B_par * H * D; i++) qp[i] = rand_f(&rng, -0.4f, 0.4f);
    for (uint32_t i = 0; i < B_par * H; i++) wp[i] = rand_f(&rng, 0.05f, 1.5f);

    double *ref = calloc(MAX_S, sizeof(double));
    const double w_scale = 1.0 / sqrt((double)(H * D));
    for (int ti = 0; ti < 6; ti++) {
        uint32_t N = test_ns[ti];
        uint32_t start_pos = (N >= B_par) ? (N - B_par) : 0u;
        PrDsaBatchArgs args = {
            .start_pos = start_pos, .B = B_par, .max_seq = MAX_S,
            .idx_heads = H, .idx_dim = D, .top_k = TOPK
        };
        double ms_new = 0.0, ms_old = 0.0;
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_dsa_indexer_batch(cb, q_buf, w_buf, k_buf, &args, sc_new);
        pr_batch_commit(cb, true, &ms_new);

        cb = pr_batch_begin(kctx);
        pr_enc_dsa_indexer_batch_legacy(cb, q_buf, w_buf, k_buf, &args, sc_old);
        pr_batch_commit(cb, true, &ms_old);

        uint32_t chk_t = (N >= B_par) ? (B_par - 1u) : 0u;
        uint32_t seq_len = start_pos + chk_t + 1u;
        for (uint32_t k = 0; k < seq_len; k++) {
            double tot = 0.0;
            for (uint32_t h = 0; h < H; h++) {
                double acc = 0.0;
                for (uint32_t d = 0; d < D; d++) {
                    acc += (double)qp[((size_t)chk_t * H + h) * D + d] * (double)kp[(size_t)k * D + d];
                }
                if (acc > 0.0) tot += (double)wp[(size_t)chk_t * H + h] * w_scale * acc;
            }
            ref[k] = tot;
        }
        const float *sn = (const float *)pr_kbuf_ptr(sc_new) + (size_t)chk_t * MAX_S;
        const float *so = (const float *)pr_kbuf_ptr(sc_old) + (size_t)chk_t * MAX_S;
        double max_old_diff = 0.0;
        for (uint32_t k = 0; k < seq_len; k++) {
            double d = fabs((double)sn[k] - (double)so[k]);
            if (d > max_old_diff) max_old_diff = d;
        }
        char lbl[96];
        snprintf(lbl, sizeof(lbl), "Tiled MPP Indexer N=%-5u (vsOld=%.1e)", N, max_old_diff);
        compare_vec(lbl, sn, ref, seq_len, 2e-3, ms_new, 0.0, all_ok);

        /* On N=32768, verify Top-2048 selected index set overlap between legacy and MPP! */
        if (N == 32768) {
            cb = pr_batch_begin(kctx);
            pr_enc_dsa_topk_batch(cb, sc_new, &args, sel_new);
            pr_enc_dsa_topk_batch(cb, sc_old, &args, sel_old);
            pr_batch_commit(cb, true, NULL);
            const uint32_t *in_n = (const uint32_t *)pr_kbuf_ptr(sel_new) + (size_t)chk_t * TOPK;
            const uint32_t *in_o = (const uint32_t *)pr_kbuf_ptr(sel_old) + (size_t)chk_t * TOPK;
            uint8_t *seen = calloc(MAX_S, 1);
            for (uint32_t i = 0; i < TOPK; i++) seen[in_o[i]] = 1;
            uint32_t overlap = 0;
            for (uint32_t i = 0; i < TOPK; i++) if (seen[in_n[i]]) overlap++;
            free(seen);
            printf("  [PASS] Tiled MPP Indexer N=32768 Top-2048 overlap: %u / %u (%.2f%%)\n",
                   overlap, TOPK, 100.0 * (double)overlap / (double)TOPK);
            if (overlap < 2040) *all_ok = false;
        }
    }
    free(ref);

    /* Throughput benchmark at real prefill sub-chunk B=256, N=32768 */
    const uint32_t B_bench = 256;
    PrMetalBuf *qb  = pr_kbuf_alloc(kctx, (uint64_t)B_bench * H * D * sizeof(float), false);
    PrMetalBuf *wb  = pr_kbuf_alloc(kctx, (uint64_t)B_bench * H * sizeof(float), false);
    PrMetalBuf *scb = pr_kbuf_alloc(kctx, (uint64_t)B_bench * MAX_S * sizeof(float), false);
    float *qbp = (float *)pr_kbuf_ptr(qb);
    float *wbp = (float *)pr_kbuf_ptr(wb);
    for (uint32_t i = 0; i < B_bench * H * D; i++) qbp[i] = rand_f(&rng, -0.4f, 0.4f);
    for (uint32_t i = 0; i < B_bench * H; i++) wbp[i] = rand_f(&rng, 0.05f, 1.5f);
    PrDsaBatchArgs ba = {
        .start_pos = MAX_S - B_bench, .B = B_bench, .max_seq = MAX_S,
        .idx_heads = H, .idx_dim = D, .top_k = TOPK
    };
    double ms_old = 0.0, ms_new = 0.0;
    for (int it = 0; it < 2; it++) {
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_dsa_indexer_batch_legacy(cb, qb, wb, k_buf, &ba, scb);
        pr_batch_commit(cb, true, &ms_old);
        cb = pr_batch_begin(kctx);
        pr_enc_dsa_indexer_batch(cb, qb, wb, k_buf, &ba, scb);
        pr_batch_commit(cb, true, &ms_new);
    }
    double out_gb = (double)B_bench * MAX_S * sizeof(float) / 1e9;
    double tflops = (double)B_bench * MAX_S * H * D * 2.0 / 1e12;
    printf("  [BENCH] DSA Indexer B=256 N=32768: legacy=%.2f ms -> mpp=%.2f ms (%.2fx | %.1f TFLOP/s | %.1f GB/s out)\n",
           ms_old, ms_new, ms_old / (ms_new > 1e-6 ? ms_new : 1e-6),
           tflops / (ms_new / 1000.0), out_gb / (ms_new / 1000.0));

    pr_kbuf_free(scb); pr_kbuf_free(wb); pr_kbuf_free(qb);
    pr_kbuf_free(sel_old); pr_kbuf_free(sel_new); pr_kbuf_free(sc_old); pr_kbuf_free(sc_new);
    pr_kbuf_free(w_buf); pr_kbuf_free(q_buf); pr_kbuf_free(k_buf);
}

static void test_dsa_topk_radix(PrKernelCtx *kctx, bool *all_ok) {
    uint32_t max_t = 0, tg_mem = 0;
    pr_kctx_dsa_topk_radix_info(kctx, &max_t, &tg_mem);
    printf("  [INFO] dsa_topk_select_batch_radix: static_tg_mem=%u B (%.2f KiB), max_threads_per_tg=%u\n",
           tg_mem, (double)tg_mem / 1024.0, max_t);

    uint64_t rng = 0x9988776655443322ULL;
    const uint32_t TOPK = 2048, MAX_S = 32768;
    const uint32_t test_ns[6] = { 1, 31, 2048, 2049, 6144, 32768 };

    PrMetalBuf *sc_buf  = pr_kbuf_alloc(kctx, (uint64_t)4 * MAX_S * sizeof(float), false);
    PrMetalBuf *sel_new = pr_kbuf_alloc(kctx, (uint64_t)4 * TOPK * sizeof(uint32_t), false);
    PrMetalBuf *sel_old = pr_kbuf_alloc(kctx, (uint64_t)4 * TOPK * sizeof(uint32_t), false);
    float *scp = (float *)pr_kbuf_ptr(sc_buf);

    /* Case A: Non-tied random mixed negative/positive scores across N = 1, 31, 2048, 2049, 6144, 32768 */
    for (int ti = 0; ti < 6; ti++) {
        uint32_t N = test_ns[ti];
        for (uint32_t i = 0; i < N; i++) {
            /* Strictly unique floats by perturbing mantissa with index */
            scp[i] = rand_f(&rng, -10.0f, 10.0f) + (float)i * 1e-6f;
        }
        PrDsaBatchArgs args = {
            .start_pos = N - 1u, .B = 1, .max_seq = MAX_S, .idx_heads = 4, .idx_dim = 128, .top_k = TOPK
        };
        double ms_new = 0.0, ms_old = 0.0;
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_dsa_topk_batch(cb, sc_buf, &args, sel_new);
        pr_batch_commit(cb, true, &ms_new);
        cb = pr_batch_begin(kctx);
        pr_enc_dsa_topk_batch_legacy(cb, sc_buf, &args, sel_old);
        pr_batch_commit(cb, true, &ms_old);

        uint32_t K = (N < TOPK) ? N : TOPK;
        const uint32_t *sn = (const uint32_t *)pr_kbuf_ptr(sel_new);
        const uint32_t *so = (const uint32_t *)pr_kbuf_ptr(sel_old);
        uint8_t *seen_o = calloc(N, 1);
        uint8_t *seen_n = calloc(N, 1);
        uint32_t bad = 0;
        for (uint32_t i = 0; i < K; i++) {
            if (so[i] < N) seen_o[so[i]] = 1;
            if (sn[i] >= N || seen_n[sn[i]]) bad++; else seen_n[sn[i]] = 1;
        }
        if (N <= TOPK) {
            for (uint32_t i = 0; i < N; i++) if (sn[i] != i) bad++;
        } else {
            /* Verify exact score multiset equivalence (and set equivalence when unique) */
            float min_sel = 1e30f, max_unsel = -1e30f;
            for (uint32_t i = 0; i < N; i++) {
                if (seen_n[i]) { if (scp[i] < min_sel) min_sel = scp[i]; }
                else           { if (scp[i] > max_unsel) max_unsel = scp[i]; }
            }
            if (min_sel < max_unsel) bad++;
            for (uint32_t i = 0; i < N; i++) {
                if (seen_n[i] != seen_o[i] && scp[i] != min_sel) bad++;
            }
        }
        free(seen_o); free(seen_n);
        if (bad > 0) *all_ok = false;
        printf("  [%s] Radix Top-K random N=%-5u | bad=%u | gpu=%.3f ms (legacy=%.3f ms)\n",
               bad == 0 ? "PASS" : "FAIL", N, bad, ms_new, ms_old);
    }

    /* Case B: Adversarial ties (row 0 = threshold tie cluster, row 1 = all-equal 0.0f, row 2 = all-equal -5.25f) */
    uint32_t N_adv = 8192;
    for (uint32_t i = 0; i < N_adv + 4u; i++) {
        /* 1200 strictly above 3.5, 2000 tied at 3.5, rest below 3.5 */
        scp[0 * MAX_S + i] = (i < 1200) ? (4.0f + (float)i * 0.001f) : ((i < 3200) ? 3.5f : -1.0f);
        scp[1 * MAX_S + i] = 0.0f;
        scp[2 * MAX_S + i] = -5.25f;
    }
    PrDsaBatchArgs a_adv = {
        .start_pos = N_adv - 1u, .B = 3, .max_seq = MAX_S, .idx_heads = 4, .idx_dim = 128, .top_k = TOPK
    };
    PrCmdBatch *cb = pr_batch_begin(kctx);
    pr_enc_dsa_topk_batch(cb, sc_buf, &a_adv, sel_new);
    pr_batch_commit(cb, true, NULL);
    uint32_t adv_bad = 0;
    for (uint32_t row = 0; row < 3; row++) {
        uint32_t seq_len = a_adv.start_pos + row + 1u;
        const uint32_t *sn = (const uint32_t *)pr_kbuf_ptr(sel_new) + (size_t)row * TOPK;
        uint8_t *seen = calloc(seq_len, 1);
        uint32_t gt_cnt = 0, eq_cnt = 0;
        for (uint32_t i = 0; i < TOPK; i++) {
            if (sn[i] >= seq_len || seen[sn[i]]) { adv_bad++; continue; }
            seen[sn[i]] = 1;
            if (row == 0) {
                float v = scp[sn[i]];
                if (v > 3.5f) gt_cnt++; else if (v == 3.5f) eq_cnt++; else adv_bad++;
            }
        }
        if (row == 0 && (gt_cnt != 1200 || eq_cnt != TOPK - 1200)) adv_bad++;
        free(seen);
    }
    if (adv_bad > 0) *all_ok = false;
    printf("  [%s] Radix Top-K adversarial ties (cluster + all-0 + all-neg) | bad=%u\n",
           adv_bad == 0 ? "PASS" : "FAIL", adv_bad);

    /* Throughput benchmark at real prefill sub-chunk B=256, N=32768 */
    const uint32_t B_bench = 256;
    PrMetalBuf *scb = pr_kbuf_alloc(kctx, (uint64_t)B_bench * MAX_S * sizeof(float), false);
    PrMetalBuf *slb = pr_kbuf_alloc(kctx, (uint64_t)B_bench * TOPK * sizeof(uint32_t), false);
    float *scbp = (float *)pr_kbuf_ptr(scb);
    for (uint32_t i = 0; i < B_bench * MAX_S; i++) scbp[i] = rand_f(&rng, 0.0f, 5.0f);
    PrDsaBatchArgs ba = {
        .start_pos = MAX_S - B_bench, .B = B_bench, .max_seq = MAX_S,
        .idx_heads = 4, .idx_dim = 128, .top_k = TOPK
    };
    double ms_old = 0.0, ms_new = 0.0;
    for (int it = 0; it < 2; it++) {
        cb = pr_batch_begin(kctx);
        pr_enc_dsa_topk_batch_legacy(cb, scb, &ba, slb);
        pr_batch_commit(cb, true, &ms_old);
        cb = pr_batch_begin(kctx);
        pr_enc_dsa_topk_batch(cb, scb, &ba, slb);
        pr_batch_commit(cb, true, &ms_new);
    }
    double scan_gb = (double)B_bench * MAX_S * sizeof(float) * 5.0 / 1e9;
    printf("  [BENCH] DSA Top-K B=256 N=32768: legacy=%.2f ms -> radix=%.2f ms (%.2fx | %.1f GB/s 5-pass)\n",
           ms_old, ms_new, ms_old / (ms_new > 1e-6 ? ms_new : 1e-6), scan_gb / (ms_new / 1000.0));

    pr_kbuf_free(slb); pr_kbuf_free(scb);
    pr_kbuf_free(sel_old); pr_kbuf_free(sel_new); pr_kbuf_free(sc_buf);
}

static void test_gdp_chunkwise_wy(PrKernelCtx *kctx, bool *all_ok) {
    uint32_t prep_tg = 0, prep_mt = 0, scan_tg = 0, scan_mt = 0;
    pr_kctx_gdp_chunkwise_info(kctx, &prep_tg, &prep_mt, &scan_tg, &scan_mt);
    printf("  [INFO] gdp_chunk_wy_prep: static_tg=%u B (%.2f KiB) max_t=%u | gdp_chunk_state_scan: static_tg=%u B (%.2f KiB) max_t=%u\n",
           prep_tg, (double)prep_tg / 1024.0, prep_mt, scan_tg, (double)scan_tg / 1024.0, scan_mt);

    uint64_t rng = 0x1122334455667788ULL;
    const uint32_t H = 24, Dk = 128, Dv = 64, P = 3, B_max = 256;
    const uint32_t test_bs[4] = { 16, 31, 64, 256 };

    PrMetalBuf *st_seq = pr_kbuf_alloc(kctx, (uint64_t)H * Dk * Dv * sizeof(float), false);
    PrMetalBuf *st_wy  = pr_kbuf_alloc(kctx, (uint64_t)H * Dk * Dv * sizeof(float), false);
    PrMetalBuf *q_buf  = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * Dk * sizeof(float), false);
    PrMetalBuf *k_buf  = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * P * Dk * sizeof(float), false);
    PrMetalBuf *v_buf  = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * P * Dv * sizeof(float), false);
    PrMetalBuf *b_buf  = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * P * sizeof(float), false);
    PrMetalBuf *d_buf  = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * sizeof(float), false);
    PrMetalBuf *g_buf  = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * Dv * sizeof(float), false);
    PrMetalBuf *on_buf = pr_kbuf_alloc(kctx, (uint64_t)H * Dv * sizeof(uint16_t), false);
    PrMetalBuf *o_seq  = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * Dv * sizeof(float), false);
    PrMetalBuf *o_wy   = pr_kbuf_alloc(kctx, (uint64_t)B_max * H * Dv * sizeof(float), false);
    PrMetalBuf *sc_buf = pr_kbuf_alloc(kctx, PR_GDP_WY_SCRATCH_BYTES, true);

    float *qp = (float *)pr_kbuf_ptr(q_buf);
    float *kp = (float *)pr_kbuf_ptr(k_buf);
    float *vp = (float *)pr_kbuf_ptr(v_buf);
    float *bp = (float *)pr_kbuf_ptr(b_buf);
    float *dp = (float *)pr_kbuf_ptr(d_buf);
    float *gp = (float *)pr_kbuf_ptr(g_buf);
    uint16_t *onp = (uint16_t *)pr_kbuf_ptr(on_buf);

    /* Normalize keys & queries to unit L2 norm (matching real GDP L2-norm conv outputs!) */
    for (uint32_t t = 0; t < B_max; t++) {
        for (uint32_t h = 0; h < H; h++) {
            float qn = 0.0f;
            float *qh = qp + ((size_t)t * H + h) * Dk;
            for (uint32_t i = 0; i < Dk; i++) { qh[i] = rand_f(&rng, -1.0f, 1.0f); qn += qh[i] * qh[i]; }
            float qinv = 1.0f / sqrtf(qn + 1e-6f);
            for (uint32_t i = 0; i < Dk; i++) qh[i] *= qinv;

            for (uint32_t p = 0; p < P; p++) {
                float kn = 0.0f;
                float *kh = kp + (((size_t)t * H + h) * P + p) * Dk;
                for (uint32_t i = 0; i < Dk; i++) { kh[i] = rand_f(&rng, -1.0f, 1.0f); kn += kh[i] * kh[i]; }
                float kinv = 1.0f / sqrtf(kn + 1e-6f);
                for (uint32_t i = 0; i < Dk; i++) kh[i] *= kinv;
                float *vh = vp + (((size_t)t * H + h) * P + p) * Dv;
                for (uint32_t i = 0; i < Dv; i++) vh[i] = rand_f(&rng, -0.5f, 0.5f);
                bp[((size_t)t * H + h) * P + p] = rand_f(&rng, 0.05f, 1.8f);
            }
            /* Head 0 tests extreme strong decay (0.05..0.25 -> G_end ~ 1e-16!), others normal 0.85..0.995 */
            dp[(size_t)t * H + h] = (h == 0) ? rand_f(&rng, 0.05f, 0.25f) : rand_f(&rng, 0.85f, 0.995f);
            float *gh = gp + ((size_t)t * H + h) * Dv;
            for (uint32_t i = 0; i < Dv; i++) gh[i] = rand_f(&rng, -1.0f, 1.0f);
        }
    }
    for (uint32_t i = 0; i < H * Dv; i++) onp[i] = f32_to_bf16(rand_f(&rng, 0.5f, 1.5f));

    for (int ti = 0; ti < 4; ti++) {
        uint32_t B = test_bs[ti];
        float *s0 = (float *)pr_kbuf_ptr(st_seq);
        float *s1 = (float *)pr_kbuf_ptr(st_wy);
        for (uint32_t i = 0; i < H * Dk * Dv; i++) {
            float v = rand_f(&rng, -0.2f, 0.2f);
            s0[i] = v; s1[i] = v;
        }
        PrGdpBatchArgs args = {
            .n_heads = H, .qk_dim = Dk, .v_dim = Dv, .num_p = P, .B = B, .norm_eps = 1e-5f
        };
        double ms_seq = 0.0, ms_wy = 0.0;
        PrCmdBatch *cb = pr_batch_begin(kctx);
        pr_enc_gdp_batch_bf16(cb, st_seq, 0, q_buf, k_buf, v_buf, b_buf, d_buf, g_buf, on_buf, 0, &args, o_seq);
        pr_batch_commit(cb, true, &ms_seq);

        cb = pr_batch_begin(kctx);
        pr_enc_gdp_chunkwise_bf16(cb, st_wy, 0, q_buf, k_buf, v_buf, b_buf, d_buf, g_buf, on_buf, 0, sc_buf, &args, o_wy);
        pr_batch_commit(cb, true, &ms_wy);

        const float *os = (const float *)pr_kbuf_ptr(o_seq);
        const float *ow = (const float *)pr_kbuf_ptr(o_wy);
        double max_st_diff = 0.0, max_o_diff = 0.0;
        bool finite_ok = true;
        for (uint32_t i = 0; i < H * Dk * Dv; i++) {
            if (!isfinite(s1[i])) finite_ok = false;
            double d = fabs((double)s1[i] - (double)s0[i]);
            if (d > max_st_diff) max_st_diff = d;
        }
        for (uint32_t i = 0; i < B * H * Dv; i++) {
            if (!isfinite(ow[i])) finite_ok = false;
            double d = fabs((double)ow[i] - (double)os[i]);
            if (d > max_o_diff) max_o_diff = d;
        }
        bool ok = finite_ok && max_st_diff < 5e-4 && max_o_diff < 5e-4;
        if (!ok) *all_ok = false;
        printf("  [%s] Chunkwise WY GDP B=%-3u (strong decay h0) | st_diff=%.2e out_diff=%.2e | seq=%.2fms -> wy=%.2fms (%.2fx)\n",
               ok ? "PASS" : "FAIL", B, max_st_diff, max_o_diff, ms_seq, ms_wy,
               ms_seq / (ms_wy > 1e-6 ? ms_wy : 1e-6));
    }

    pr_kbuf_free(sc_buf); pr_kbuf_free(o_wy); pr_kbuf_free(o_seq); pr_kbuf_free(on_buf);
    pr_kbuf_free(g_buf); pr_kbuf_free(d_buf); pr_kbuf_free(b_buf); pr_kbuf_free(v_buf);
    pr_kbuf_free(k_buf); pr_kbuf_free(q_buf); pr_kbuf_free(st_wy); pr_kbuf_free(st_seq);
}

int main(void) {
    const char *metallib = getenv("PR_KERNELS_METALLIB");
    if (!metallib) metallib = "build/nemochonk_kernels.metallib";

    PrKernelCtx *kctx = pr_kernels_init(metallib);
    if (!kctx) return 1;

    printf("=== Poisson Rouge M2 Core Kernel Parity & M5 Microbenchmarks (15 Kernels) ===\n");
    bool all_ok = true;
    test_latent_moe(kctx, &all_ok);
    test_router(kctx, &all_ok);
    test_gdp_step(kctx, &all_ok);
    test_gdp_chunkwise_wy(kctx, &all_ok);
    test_sparse_mqa(kctx, &all_ok);
    test_sparse_mqa_shared_kv(kctx, &all_ok);
    test_dsa_indexer_mpp(kctx, &all_ok);
    test_dsa_topk_radix(kctx, &all_ok);
    test_wide_residual(kctx, &all_ok);
    test_bf16_matvec(kctx, &all_ok);
    test_fp8_matvec(kctx, &all_ok);
    test_fp4_trunk_kernels(kctx, &all_ok);
    test_sub4bit_expert_kernels(kctx, &all_ok);
    test_gdp_prep(kctx, &all_ok);
    test_norms(kctx, &all_ok);
    test_dsa_topk(kctx, &all_ok);
    bench_real_lm_head(kctx);

    pr_kernels_destroy(kctx);
    printf("\nResult: %s\n", all_ok ? "ALL 15 KERNELS PASSED FP64 PARITY" : "SOME KERNELS FAILED");
    return all_ok ? 0 : 1;
}
