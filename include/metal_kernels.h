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

PrKernelCtx *pr_kernels_init(const char *metallib_path);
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

#ifdef __cplusplus
}
#endif

#endif /* POISSON_ROUGE_METAL_KERNELS_H */
