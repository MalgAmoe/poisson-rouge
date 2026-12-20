#ifndef POISSON_ROUGE_METAL_KERNELS_H
#define POISSON_ROUGE_METAL_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "metal_backend.h"
#include "shared_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PrKernelCtx PrKernelCtx;
typedef struct PrCmdBatch  PrCmdBatch;

/* Standalone init (used by test_kernels) or shared-device init (used by model.c + PrExpertCache) */
PrKernelCtx *pr_kernels_init(const char *metallib_path);
PrKernelCtx *pr_kernels_init_with_ctx(PrMetalCtx *mctx, const char *metallib_path);
void         pr_kernels_destroy(PrKernelCtx *kctx);

/* Shared buffer helpers for kernel tests & inference */
PrMetalBuf *pr_kbuf_alloc(PrKernelCtx *kctx, uint64_t bytes, bool is_private);
void       *pr_kbuf_ptr(const PrMetalBuf *buf);
uint64_t    pr_kbuf_gpu_addr(const PrMetalBuf *buf);
void        pr_kbuf_free(PrMetalBuf *buf);

/* 1+2. Fused Latent Shortcut MoE: w1 (MXFP4 + clamped ReLU^2) -> w2 (MXFP4 + top-10 weighted sum) */
bool pr_krun_latent_moe(
    PrKernelCtx           *kctx,
    PrMetalBuf            *x_latent,
    PrMetalBuf            *hidden_scratch, /* [num_experts, 4096] float */
    PrMetalBuf            *latent_out,     /* [768] float */
    const PrLatentMoeArgs *args,
    PrMetalBuf *const     *resident_slabs,
    size_t                 slab_count,
    double                *out_gpu_ms
);

/* 3. MoE Router Top-K (NORMALIZED_SIGMOID + biases + routed_scale) */
bool pr_krun_router_topk(
    PrKernelCtx        *kctx,
    PrMetalBuf         *logits,
    PrMetalBuf         *biases,
    const PrRouterArgs *args,
    PrMetalBuf         *out_ids,
    PrMetalBuf         *out_weights,
    double             *out_gpu_ms
);

/* 4. Gated DeltaProduct P=3 Recurrent Decode Step */
bool pr_krun_gdp_step(
    PrKernelCtx         *kctx,
    PrMetalBuf          *state,
    PrMetalBuf          *q,
    PrMetalBuf          *k,
    PrMetalBuf          *v,
    PrMetalBuf          *beta,
    PrMetalBuf          *decay,
    PrMetalBuf          *gate,
    PrMetalBuf          *onorm,
    const PrGdpStepArgs *args,
    PrMetalBuf          *out,
    double              *out_gpu_ms
);

/* 5. DSA Lightning Indexer Scoring */
bool pr_krun_dsa_indexer(
    PrKernelCtx            *kctx,
    PrMetalBuf             *q_idx,
    PrMetalBuf             *w_idx,
    PrMetalBuf             *k_cache,
    const PrDsaIndexerArgs *args,
    PrMetalBuf             *scores_out,
    double                 *out_gpu_ms
);

/* 6. SparseMQA Decode Attention (16 Q / 1 KV, dim=256) */
bool pr_krun_sparse_mqa(
    PrKernelCtx           *kctx,
    PrMetalBuf            *q,
    PrMetalBuf            *k_cache,
    PrMetalBuf            *v_cache,
    PrMetalBuf            *sel_idx,
    const PrSparseMqaArgs *args,
    PrMetalBuf            *out,
    double                *out_gpu_ms
);

/* 7. 3-Stream WideResidual Read + Fused RMSNorm */
bool pr_krun_wide_read_norm(
    PrKernelCtx         *kctx,
    PrMetalBuf          *streams,
    PrMetalBuf          *read_logit,
    PrMetalBuf          *norm_w,
    const PrWideResArgs *args,
    PrMetalBuf          *out,
    double              *out_gpu_ms
);

/* 8. 3-Stream WideResidual Write */
bool pr_krun_wide_write(
    PrKernelCtx         *kctx,
    PrMetalBuf          *streams,
    PrMetalBuf          *sublayer_out,
    PrMetalBuf          *retention_logit,
    PrMetalBuf          *write_logit,
    const PrWideResArgs *args,
    double              *out_gpu_ms
);

/* 9. Trunk BF16 Matvec */
bool pr_krun_bf16_matvec(
    PrKernelCtx            *kctx,
    PrMetalBuf             *W_bf16,
    uint64_t                W_offset,
    PrMetalBuf             *x,
    const PrBf16MatvecArgs *args,
    PrMetalBuf             *out,
    double                 *out_gpu_ms
);

/* 10. GDP Causal Conv1D (k=4) + SiLU + Optional Per-Head L2-Norm */
bool pr_krun_gdp_conv_norm(
    PrKernelCtx             *kctx,
    PrMetalBuf              *conv_state,
    PrMetalBuf              *conv_w,
    PrMetalBuf              *x_in,
    const PrGdpConvNormArgs *args,
    PrMetalBuf              *out,
    double                  *out_gpu_ms
);

/* 11. GDP Beta & Decay Prep */
bool pr_krun_gdp_gate_decay(
    PrKernelCtx              *kctx,
    PrMetalBuf               *beta_raw,
    PrMetalBuf               *decay_raw,
    PrMetalBuf               *A_log,
    PrMetalBuf               *dt_bias,
    const PrGdpGateDecayArgs *args,
    PrMetalBuf               *beta_out,
    PrMetalBuf               *decay_out,
    double                   *out_gpu_ms
);

/* 12. Standalone RMSNorm (BF16 weight) */
bool pr_krun_rmsnorm_1d(
    PrKernelCtx      *kctx,
    PrMetalBuf       *x,
    PrMetalBuf       *weight_bf16,
    const PrNormArgs *args,
    PrMetalBuf       *out,
    double           *out_gpu_ms
);

/* 13. LayerNorm with Bias (BF16 weight & bias) */
bool pr_krun_layernorm_bias(
    PrKernelCtx      *kctx,
    PrMetalBuf       *x,
    PrMetalBuf       *weight_bf16,
    PrMetalBuf       *bias_bf16,
    const PrNormArgs *args,
    PrMetalBuf       *out,
    double           *out_gpu_ms
);

/* 14. Exact GPU Top-K Selection (DSA Lightning Indexer top-2048) */
bool pr_krun_dsa_topk(
    PrKernelCtx      *kctx,
    PrMetalBuf       *scores,
    const PrTopkArgs *args,
    PrMetalBuf       *sel_idx,
    double           *out_gpu_ms
);

/* 15. Official MXFP8 (FP8 E4M3 + UE8M0 block-32) Trunk Matvec */
bool pr_krun_fp8_matvec(
    PrKernelCtx            *kctx,
    PrMetalBuf             *W_mxfp8,
    uint64_t                W_offset,
    PrMetalBuf             *x,
    const PrBf16MatvecArgs *args,
    PrMetalBuf             *out,
    double                 *out_gpu_ms
);

/* ============================================================================
 * Batched GPU Command Buffer API (used by src/model.c for the 44-block loop)
 * Encodes multiple kernels with GPU-side memoryBarrierWithScope and optional
 * MTLSharedEvent wait (for Shortcut-MoE async NVMe overlap!) into ONE submit.
 * ============================================================================ */
PrCmdBatch *pr_batch_begin(PrKernelCtx *kctx);
void        pr_batch_barrier(PrCmdBatch *b);
/* End current compute encoder, encode GPU wait on MTLSharedEvent, reopen encoder! */
void        pr_batch_wait_event(PrCmdBatch *b, PrMetalEvent *ev, uint64_t wait_val);
bool        pr_batch_commit(PrCmdBatch *b, bool wait_cpu, double *out_gpu_ms);

void pr_enc_embed_streams(PrCmdBatch *b, PrMetalBuf *embed_bf16, const PrWideResArgs *args, PrMetalBuf *streams);
void pr_enc_wide_read_norm_bf16(PrCmdBatch *b, PrMetalBuf *streams, PrMetalBuf *trunk, uint64_t rlogit_off,
                                uint64_t norm_off, const PrWideResArgs *args, PrMetalBuf *out);
void pr_enc_wide_write_bf16(PrCmdBatch *b, PrMetalBuf *streams, PrMetalBuf *sub_out, PrMetalBuf *trunk,
                            uint64_t ret_off, uint64_t write_off, const PrWideResArgs *args);
void pr_enc_bf16_matvec(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off, PrMetalBuf *x,
                        const PrBf16MatvecArgs *args, PrMetalBuf *out);
void pr_enc_fp8_matvec(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off, PrMetalBuf *x,
                       const PrBf16MatvecArgs *args, PrMetalBuf *out);
void pr_enc_rmsnorm_bf16(PrCmdBatch *b, PrMetalBuf *x, PrMetalBuf *trunk, uint64_t w_off,
                         const PrNormArgs *args, PrMetalBuf *out);
void pr_enc_layernorm_bf16(PrCmdBatch *b, PrMetalBuf *x, PrMetalBuf *trunk, uint64_t w_off,
                           uint64_t b_off, const PrNormArgs *args, PrMetalBuf *out);
void pr_enc_router_topk(PrCmdBatch *b, PrMetalBuf *logits, PrMetalBuf *trunk, uint64_t bias_off,
                        const PrRouterArgs *args, PrMetalBuf *out_ids, PrMetalBuf *out_weights);
void pr_enc_gdp_conv_norm(PrCmdBatch *b, PrMetalBuf *conv_state, uint64_t state_off,
                          PrMetalBuf *trunk, uint64_t w_off, PrMetalBuf *x_in,
                          const PrGdpConvNormArgs *args, PrMetalBuf *out);
void pr_enc_gdp_gate_decay(PrCmdBatch *b, PrMetalBuf *beta_raw, PrMetalBuf *decay_raw,
                           PrMetalBuf *trunk, uint64_t alog_off, uint64_t dt_off,
                           const PrGdpGateDecayArgs *args, PrMetalBuf *beta_out, PrMetalBuf *decay_out);
void pr_enc_gdp_step_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                          PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                          PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                          PrMetalBuf *trunk, uint64_t onorm_off,
                          const PrGdpStepArgs *args, PrMetalBuf *out);
void pr_enc_kv_append(PrCmdBatch *b, PrMetalBuf *k_idx, PrMetalBuf *k, PrMetalBuf *v,
                      const PrKvAppendArgs *args, PrMetalBuf *k_idx_cache,
                      PrMetalBuf *k_cache, PrMetalBuf *v_cache);
void pr_enc_dsa_indexer(PrCmdBatch *b, PrMetalBuf *q_idx, PrMetalBuf *w_idx, PrMetalBuf *k_idx_cache,
                        const PrDsaIndexerArgs *args, PrMetalBuf *scores);
void pr_enc_dsa_topk(PrCmdBatch *b, PrMetalBuf *scores, const PrTopkArgs *args, PrMetalBuf *sel_idx);
void pr_enc_sparse_mqa(PrCmdBatch *b, PrMetalBuf *q, PrMetalBuf *k_cache, PrMetalBuf *v_cache,
                       PrMetalBuf *sel_idx, const PrSparseMqaArgs *args, PrMetalBuf *out);
void pr_enc_latent_moe(PrCmdBatch *b, PrMetalBuf *x_latent, PrMetalBuf *hidden_scratch,
                       PrMetalBuf *latent_out, const PrLatentMoeArgs *args,
                       PrMetalBuf *const *resident_slabs, size_t slab_count);

/* ---------- Batched Prefill Encoders (B tokens per dispatch) ---------- */
void pr_enc_use_resource_read(PrCmdBatch *b, PrMetalBuf *buf);
void pr_enc_zero_f32(PrCmdBatch *b, PrMetalBuf *buf, uint64_t buf_off, uint32_t count);

void pr_enc_embed_streams_batch(PrCmdBatch *b, PrMetalBuf *embed_rows, uint32_t B,
                                const PrWideResArgs *args, PrMetalBuf *streams, uint64_t streams_off);
void pr_enc_wide_read_norm_bf16_batch(PrCmdBatch *b, PrMetalBuf *streams, uint64_t streams_off,
                                      PrMetalBuf *trunk, uint64_t rlogit_off, uint64_t norm_off,
                                      uint32_t B, const PrWideResArgs *args, PrMetalBuf *out, uint64_t out_off);
void pr_enc_wide_write_bf16_batch(PrCmdBatch *b, PrMetalBuf *streams, uint64_t streams_off,
                                  PrMetalBuf *sub_out, uint64_t sub_off, PrMetalBuf *trunk,
                                  uint64_t ret_off, uint64_t write_off, uint32_t B, const PrWideResArgs *args);
void pr_enc_bf16_matmul_batch(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off,
                              PrMetalBuf *x, uint64_t x_off, const PrMatmulBatchArgs *args,
                              PrMetalBuf *out, uint64_t out_off);
void pr_enc_fp8_matmul_batch(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off,
                             PrMetalBuf *x, uint64_t x_off, const PrMatmulBatchArgs *args,
                             PrMetalBuf *out, uint64_t out_off);
void pr_enc_rmsnorm_bf16_batch(PrCmdBatch *b, PrMetalBuf *x, uint64_t x_off, PrMetalBuf *trunk,
                               uint64_t w_off, uint32_t B, const PrNormArgs *args,
                               PrMetalBuf *out, uint64_t out_off);
void pr_enc_layernorm_bf16_batch(PrCmdBatch *b, PrMetalBuf *x, uint64_t x_off, PrMetalBuf *trunk,
                                 uint64_t w_off, uint64_t b_off, uint32_t B, const PrNormArgs *args,
                                 PrMetalBuf *out, uint64_t out_off);
void pr_enc_router_topk_batch(PrCmdBatch *b, PrMetalBuf *logits, uint64_t logits_off,
                              PrMetalBuf *trunk, uint64_t bias_off, uint32_t B,
                              const PrRouterArgs *args, PrMetalBuf *out_ids, uint64_t ids_off,
                              PrMetalBuf *out_weights, uint64_t w_off);
void pr_enc_gdp_conv_norm_batch(PrCmdBatch *b, PrMetalBuf *conv_state, uint64_t state_off,
                                PrMetalBuf *trunk, uint64_t w_off, PrMetalBuf *x_in,
                                const PrGdpConvBatchArgs *args, PrMetalBuf *out);
void pr_enc_gdp_conv_norm_verify(PrCmdBatch *b, PrMetalBuf *conv_state, uint64_t state_off,
                                 PrMetalBuf *trunk, uint64_t w_off, PrMetalBuf *x_in,
                                 const PrGdpConvBatchArgs *args, PrMetalBuf *out,
                                 PrMetalBuf *state_hist, uint64_t hist_off);
void pr_enc_gdp_gate_decay_batch(PrCmdBatch *b, PrMetalBuf *beta_raw, PrMetalBuf *decay_raw,
                                 PrMetalBuf *trunk, uint64_t alog_off, uint64_t dt_off,
                                 uint32_t B, const PrGdpGateDecayArgs *args,
                                 PrMetalBuf *beta_out, PrMetalBuf *decay_out);
#define PR_GDP_WY_SCRATCH_BYTES 29495296u /* 28.13 MiB scratch for S <= 256 chunkwise WY GDP */

void pr_enc_gdp_batch_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                           PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                           PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                           PrMetalBuf *trunk, uint64_t onorm_off,
                           const PrGdpBatchArgs *args, PrMetalBuf *out);
void pr_enc_gdp_chunkwise_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                               PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                               PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                               PrMetalBuf *trunk, uint64_t onorm_off,
                               PrMetalBuf *wy_scratch, const PrGdpBatchArgs *args, PrMetalBuf *out);
void pr_kctx_gdp_chunkwise_info(PrKernelCtx *k, uint32_t *out_prep_tg_mem, uint32_t *out_prep_max_t,
                                uint32_t *out_scan_tg_mem, uint32_t *out_scan_max_t);
void pr_enc_gdp_verify_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                            PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                            PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                            PrMetalBuf *trunk, uint64_t onorm_off,
                            const PrGdpBatchArgs *args, PrMetalBuf *out,
                            PrMetalBuf *state_hist, uint64_t hist_off);
void pr_enc_kv_append_batch(PrCmdBatch *b, PrMetalBuf *k_idx, PrMetalBuf *k, PrMetalBuf *v,
                            const PrKvBatchArgs *args, PrMetalBuf *k_idx_cache,
                            PrMetalBuf *k_cache, PrMetalBuf *v_cache);
void pr_enc_dsa_indexer_batch(PrCmdBatch *b, PrMetalBuf *q_idx, PrMetalBuf *w_idx,
                              PrMetalBuf *k_idx_cache, const PrDsaBatchArgs *args, PrMetalBuf *scores);
void pr_enc_dsa_indexer_batch_legacy(PrCmdBatch *b, PrMetalBuf *q_idx, PrMetalBuf *w_idx,
                                     PrMetalBuf *k_idx_cache, const PrDsaBatchArgs *args, PrMetalBuf *scores);
void pr_kctx_dsa_idx_mpp_info(PrKernelCtx *k, uint32_t *out_max_threads_per_tg,
                              uint32_t *out_static_tg_mem_bytes);
void pr_enc_dsa_topk_batch(PrCmdBatch *b, PrMetalBuf *scores, const PrDsaBatchArgs *args, PrMetalBuf *sel_idx);
void pr_enc_dsa_topk_batch_legacy(PrCmdBatch *b, PrMetalBuf *scores, const PrDsaBatchArgs *args, PrMetalBuf *sel_idx);
void pr_kctx_dsa_topk_radix_info(PrKernelCtx *k, uint32_t *out_max_threads_per_tg,
                                 uint32_t *out_static_tg_mem_bytes);
void pr_enc_sparse_mqa_batch(PrCmdBatch *b, PrMetalBuf *q, PrMetalBuf *k_cache, PrMetalBuf *v_cache,
                             PrMetalBuf *sel_idx, const PrSparseMqaBatchArgs *args, PrMetalBuf *out);
void pr_enc_sparse_mqa_batch_legacy(PrCmdBatch *b, PrMetalBuf *q, PrMetalBuf *k_cache, PrMetalBuf *v_cache,
                                    PrMetalBuf *sel_idx, const PrSparseMqaBatchArgs *args, PrMetalBuf *out);
void pr_kctx_sparse_mqa_shared_info(PrKernelCtx *k, uint32_t *out_max_threads_per_tg,
                                    uint32_t *out_static_tg_mem_bytes);
void pr_enc_grouped_moe_w1(PrCmdBatch *b, PrMetalBuf *latent_in, PrMetalBuf *task_tok_ids,
                           PrMetalBuf *moe_hid, uint64_t moe_hid_off, const PrGroupedMoeArgs *args);
void pr_enc_grouped_moe_w2(PrCmdBatch *b, PrMetalBuf *moe_hid, uint64_t moe_hid_off,
                           PrMetalBuf *task_tok_ids, PrMetalBuf *task_weights,
                           PrMetalBuf *latent_out, const PrGroupedMoeArgs *args);

/* 4-Bit E2M1 Trunk Encoders (f16_scale=false -> UE8M0 MXFP4 4.25 bpw, true -> FP16 4.50 bpw) */
void pr_enc_fp4_matvec(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off, PrMetalBuf *x,
                       const PrBf16MatvecArgs *args, PrMetalBuf *out, bool f16_scale);
void pr_enc_fp4_matmul_batch(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off,
                             PrMetalBuf *x, uint64_t x_off, const PrMatmulBatchArgs *args,
                             PrMetalBuf *out, uint64_t out_off, bool f16_scale);

/* Sub-4-bit Lloyd-Max FP16-scale Expert Encoders (w1_fmt / w2_fmt: PR_EXP_MAT_MXFP4/Q3/Q2) */
void pr_enc_latent_moe_fmt(PrCmdBatch *b, PrMetalBuf *x_latent, PrMetalBuf *hidden_scratch,
                           PrMetalBuf *latent_out, const PrLatentMoeArgs *args,
                           PrMetalBuf *const *resident_slabs, size_t slab_count,
                           uint32_t w1_fmt, uint32_t w2_fmt);
void pr_enc_grouped_moe_w1_fmt(PrCmdBatch *b, PrMetalBuf *latent_in, PrMetalBuf *task_tok_ids,
                               PrMetalBuf *moe_hid, uint64_t moe_hid_off,
                               const PrGroupedMoeArgs *args, uint32_t w1_fmt);
void pr_enc_grouped_moe_w2_fmt(PrCmdBatch *b, PrMetalBuf *moe_hid, uint64_t moe_hid_off,
                               PrMetalBuf *task_tok_ids, PrMetalBuf *task_weights,
                               PrMetalBuf *latent_out, const PrGroupedMoeArgs *args,
                               uint32_t w1_fmt, uint32_t w2_fmt);

#ifdef __cplusplus
}
#endif

#endif /* POISSON_ROUGE_METAL_KERNELS_H */
