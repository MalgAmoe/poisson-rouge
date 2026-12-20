/*
 * Objective-C (-fobjc-arc) compute pipeline runner & batched encoder
 * for all 19 NemoChonk-Nano Metal 4.0 kernels.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

#include "metal_backend_internal.h"
#include "metal_kernels.h"

struct PrKernelCtx {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLLibrary>              lib;
    id<MTLComputePipelineState> pso_moe_w1;
    id<MTLComputePipelineState> pso_moe_w2;
    id<MTLComputePipelineState> pso_router;
    id<MTLComputePipelineState> pso_gdp;
    id<MTLComputePipelineState> pso_gdp_bf16;
    id<MTLComputePipelineState> pso_dsa_idx;
    id<MTLComputePipelineState> pso_sparse_mqa;
    id<MTLComputePipelineState> pso_wide_read;
    id<MTLComputePipelineState> pso_wide_write;
    id<MTLComputePipelineState> pso_wide_read_bf16;
    id<MTLComputePipelineState> pso_wide_write_bf16;
    id<MTLComputePipelineState> pso_bf16_mv;
    id<MTLComputePipelineState> pso_gdp_conv;
    id<MTLComputePipelineState> pso_gdp_gate;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_layernorm;
    id<MTLComputePipelineState> pso_dsa_topk;
    id<MTLComputePipelineState> pso_embed_streams;
    id<MTLComputePipelineState> pso_kv_append;
    id<MTLComputePipelineState> pso_fp8_mv;
    /* Batched prefill pipelines */
    id<MTLComputePipelineState> pso_embed_batch;
    id<MTLComputePipelineState> pso_wide_read_batch;
    id<MTLComputePipelineState> pso_wide_write_batch;
    id<MTLComputePipelineState> pso_bf16_mm_batch;
    id<MTLComputePipelineState> pso_fp8_mm_batch;
    id<MTLComputePipelineState> pso_rmsnorm_batch;
    id<MTLComputePipelineState> pso_layernorm_batch;
    id<MTLComputePipelineState> pso_router_batch;
    id<MTLComputePipelineState> pso_gdp_conv_batch;
    id<MTLComputePipelineState> pso_gdp_gate_batch;
    id<MTLComputePipelineState> pso_gdp_batch;
    id<MTLComputePipelineState> pso_gdp_wy_prep;
    id<MTLComputePipelineState> pso_gdp_wy_scan;
    id<MTLComputePipelineState> pso_gdp_wy_norm;
    id<MTLComputePipelineState> pso_kv_append_batch;
    id<MTLComputePipelineState> pso_dsa_idx_batch;
    id<MTLComputePipelineState> pso_dsa_idx_mpp;
    id<MTLComputePipelineState> pso_dsa_topk_batch;
    id<MTLComputePipelineState> pso_dsa_topk_radix;
    id<MTLComputePipelineState> pso_sparse_mqa_batch;
    id<MTLComputePipelineState> pso_sparse_mqa_shared;
    id<MTLComputePipelineState> pso_moe_w1_batch;
    id<MTLComputePipelineState> pso_moe_w2_batch;
    id<MTLComputePipelineState> pso_zero_f32;
    /* Speculative verify micro-batch pipelines (1 <= B <= 8) */
    id<MTLComputePipelineState> pso_bf16_micro;
    id<MTLComputePipelineState> pso_fp8_micro;
    id<MTLComputePipelineState> pso_moe_w1_micro;
    id<MTLComputePipelineState> pso_moe_w2_micro;
    id<MTLComputePipelineState> pso_gdp_conv_verify;
    id<MTLComputePipelineState> pso_gdp_verify;
    /* 4-bit E2M1 trunk pipelines (UE8M0 vs FP16 scales via function_constant(1)) */
    id<MTLComputePipelineState> pso_fp4_mv;
    id<MTLComputePipelineState> pso_fp4_mv_f16;
    id<MTLComputePipelineState> pso_fp4_micro;
    id<MTLComputePipelineState> pso_fp4_micro_f16;
    id<MTLComputePipelineState> pso_fp4_mm_batch;
    id<MTLComputePipelineState> pso_fp4_mm_batch_f16;
    /* Sub-4-bit Lloyd-Max expert pipelines (Q3 3.5 bpw & Q2 2.5 bpw via function_constant(2)) */
    id<MTLComputePipelineState> pso_q3_moe_w1;
    id<MTLComputePipelineState> pso_q3_moe_w2;
    id<MTLComputePipelineState> pso_q3_moe_w1_micro;
    id<MTLComputePipelineState> pso_q3_moe_w2_micro;
    id<MTLComputePipelineState> pso_q3_moe_w1_batch;
    id<MTLComputePipelineState> pso_q3_moe_w2_batch;
    id<MTLComputePipelineState> pso_q2_moe_w1;
    id<MTLComputePipelineState> pso_q2_moe_w2;
    id<MTLComputePipelineState> pso_q2_moe_w1_micro;
    id<MTLComputePipelineState> pso_q2_moe_w2_micro;
    id<MTLComputePipelineState> pso_q2_moe_w1_batch;
    id<MTLComputePipelineState> pso_q2_moe_w2_batch;
    bool                        use_legacy_prefill;
    PrMetalCtx                 *owned_mctx; /* non-NULL only when created via pr_kernels_init() */
};

struct PrCmdBatch {
    PrKernelCtx                 *k;
    id<MTLCommandBuffer>         cb;
    id<MTLComputeCommandEncoder> enc;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[metal_kernels] missing function '%s'\n", name.UTF8String);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[metal_kernels] failed compiling '%s': %s\n",
                name.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_bool_const(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                       NSString *name, NSUInteger idx, bool val) {
    MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
    [fc setConstantValue:&val type:MTLDataTypeBool atIndex:idx];
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) {
        fprintf(stderr, "[metal_kernels] missing specialized '%s' (%d): %s\n",
                name.UTF8String, (int)val, err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[metal_kernels] failed compiling '%s' (%d): %s\n",
                name.UTF8String, (int)val, err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static PrKernelCtx *init_internal(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const char *metallib_path, PrMetalCtx *owned_mctx) {
    @autoreleasepool {
        if (!dev || !q) return NULL;
        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            fprintf(stderr, "[metal_kernels] failed loading '%s': %s\n",
                    metallib_path, err ? err.localizedDescription.UTF8String : "unknown");
            return NULL;
        }

        PrKernelCtx *k = calloc(1, sizeof(PrKernelCtx));
        if (!k) return NULL;
        k->device     = dev;
        k->queue      = q;
        k->lib        = lib;
        k->owned_mctx = owned_mctx;

        k->pso_moe_w1          = make_pso(dev, lib, @"mxfp4_latent_moe_w1");
        k->pso_moe_w2          = make_pso(dev, lib, @"mxfp4_latent_moe_w2_reduce");
        k->pso_router          = make_pso(dev, lib, @"moe_router_topk_sigmoid");
        k->pso_gdp             = make_pso(dev, lib, @"gdp_recurrent_step_r3");
        k->pso_gdp_bf16        = make_pso(dev, lib, @"gdp_recurrent_step_r3_bf16");
        k->pso_dsa_idx         = make_pso(dev, lib, @"dsa_indexer_score");
        k->pso_sparse_mqa      = make_pso(dev, lib, @"sparse_mqa_decode");
        k->pso_wide_read       = make_pso(dev, lib, @"wide_residual_read_norm");
        k->pso_wide_write      = make_pso(dev, lib, @"wide_residual_write");
        k->pso_wide_read_bf16  = make_pso(dev, lib, @"wide_residual_read_norm_bf16");
        k->pso_wide_write_bf16 = make_pso(dev, lib, @"wide_residual_write_bf16");
        k->pso_bf16_mv         = make_pso(dev, lib, @"bf16_matvec");
        k->pso_gdp_conv        = make_pso(dev, lib, @"gdp_conv1d_silu_l2norm");
        k->pso_gdp_gate        = make_pso(dev, lib, @"gdp_gate_decay");
        k->pso_rmsnorm         = make_pso(dev, lib, @"rmsnorm_1d");
        k->pso_layernorm       = make_pso(dev, lib, @"layernorm_bias");
        k->pso_dsa_topk        = make_pso(dev, lib, @"dsa_topk_select");
        k->pso_embed_streams   = make_pso(dev, lib, @"embed_bf16_to_streams");
        k->pso_kv_append       = make_pso(dev, lib, @"kv_cache_append");
        k->pso_fp8_mv          = make_pso(dev, lib, @"fp8_e4m3_matvec");
        k->pso_embed_batch     = make_pso(dev, lib, @"embed_bf16_to_streams_batch");
        k->pso_wide_read_batch = make_pso(dev, lib, @"wide_residual_read_norm_bf16_batch");
        k->pso_wide_write_batch= make_pso(dev, lib, @"wide_residual_write_bf16_batch");
        k->pso_bf16_mm_batch   = make_pso(dev, lib, @"bf16_matmul_batch");
        k->pso_fp8_mm_batch    = make_pso(dev, lib, @"fp8_e4m3_matmul_batch");
        k->pso_rmsnorm_batch   = make_pso(dev, lib, @"rmsnorm_1d_bf16_batch");
        k->pso_layernorm_batch = make_pso(dev, lib, @"layernorm_bias_bf16_batch");
        k->pso_router_batch    = make_pso(dev, lib, @"moe_router_topk_sigmoid_batch");
        k->pso_gdp_conv_batch  = make_pso_bool_const(dev, lib, @"gdp_conv_norm_batch", 0, false);
        k->pso_gdp_gate_batch  = make_pso(dev, lib, @"gdp_gate_decay_batch");
        k->pso_gdp_batch       = make_pso_bool_const(dev, lib, @"gdp_recurrent_batch_r3_bf16", 0, false);
        k->pso_gdp_wy_prep     = make_pso(dev, lib, @"gdp_chunk_wy_prep");
        k->pso_gdp_wy_scan     = make_pso(dev, lib, @"gdp_chunk_state_scan");
        k->pso_gdp_wy_norm     = make_pso(dev, lib, @"gdp_gated_rmsnorm_batch");
        k->pso_kv_append_batch = make_pso(dev, lib, @"kv_cache_append_batch");
        k->pso_dsa_idx_batch   = make_pso(dev, lib, @"dsa_indexer_score_batch");
        k->pso_dsa_idx_mpp     = make_pso(dev, lib, @"dsa_indexer_score_batch_mpp");
        k->pso_dsa_topk_batch  = make_pso(dev, lib, @"dsa_topk_select_batch");
        k->pso_dsa_topk_radix  = make_pso(dev, lib, @"dsa_topk_select_batch_radix");
        k->pso_sparse_mqa_batch = make_pso(dev, lib, @"sparse_mqa_batch");
        k->pso_sparse_mqa_shared= make_pso(dev, lib, @"sparse_mqa_batch_shared_kv");
        k->pso_moe_w1_batch    = make_pso(dev, lib, @"mxfp4_expert_w1_batch");
        k->pso_moe_w2_batch    = make_pso(dev, lib, @"mxfp4_expert_w2_batch_accum");
        k->pso_zero_f32        = make_pso(dev, lib, @"zero_f32_buf");
        k->pso_bf16_micro      = make_pso(dev, lib, @"bf16_microbatch");
        k->pso_fp8_micro       = make_pso(dev, lib, @"fp8_e4m3_microbatch");
        k->pso_moe_w1_micro    = make_pso(dev, lib, @"mxfp4_expert_w1_microbatch");
        k->pso_moe_w2_micro    = make_pso(dev, lib, @"mxfp4_expert_w2_microbatch_accum");
        k->pso_gdp_conv_verify = make_pso_bool_const(dev, lib, @"gdp_conv_norm_batch", 0, true);
        k->pso_gdp_verify      = make_pso_bool_const(dev, lib, @"gdp_recurrent_batch_r3_bf16", 0, true);
        k->pso_fp4_mv          = make_pso_bool_const(dev, lib, @"fp4_e2m1_matvec", 1, false);
        k->pso_fp4_mv_f16      = make_pso_bool_const(dev, lib, @"fp4_e2m1_matvec", 1, true);
        k->pso_fp4_micro       = make_pso_bool_const(dev, lib, @"fp4_e2m1_microbatch", 1, false);
        k->pso_fp4_micro_f16   = make_pso_bool_const(dev, lib, @"fp4_e2m1_microbatch", 1, true);
        k->pso_fp4_mm_batch    = make_pso_bool_const(dev, lib, @"fp4_e2m1_matmul_batch", 1, false);
        k->pso_fp4_mm_batch_f16= make_pso_bool_const(dev, lib, @"fp4_e2m1_matmul_batch", 1, true);
        k->pso_q3_moe_w1       = make_pso_bool_const(dev, lib, @"q_latent_moe_w1", 2, false);
        k->pso_q3_moe_w2       = make_pso_bool_const(dev, lib, @"q_latent_moe_w2_reduce", 2, false);
        k->pso_q3_moe_w1_micro = make_pso_bool_const(dev, lib, @"q_expert_w1_microbatch", 2, false);
        k->pso_q3_moe_w2_micro = make_pso_bool_const(dev, lib, @"q_expert_w2_microbatch_accum", 2, false);
        k->pso_q3_moe_w1_batch = make_pso_bool_const(dev, lib, @"q_expert_w1_batch", 2, false);
        k->pso_q3_moe_w2_batch = make_pso_bool_const(dev, lib, @"q_expert_w2_batch_accum", 2, false);
        k->pso_q2_moe_w1       = make_pso_bool_const(dev, lib, @"q_latent_moe_w1", 2, true);
        k->pso_q2_moe_w2       = make_pso_bool_const(dev, lib, @"q_latent_moe_w2_reduce", 2, true);
        k->pso_q2_moe_w1_micro = make_pso_bool_const(dev, lib, @"q_expert_w1_microbatch", 2, true);
        k->pso_q2_moe_w2_micro = make_pso_bool_const(dev, lib, @"q_expert_w2_microbatch_accum", 2, true);
        k->pso_q2_moe_w1_batch = make_pso_bool_const(dev, lib, @"q_expert_w1_batch", 2, true);
        k->pso_q2_moe_w2_batch = make_pso_bool_const(dev, lib, @"q_expert_w2_batch_accum", 2, true);
        k->use_legacy_prefill  = (getenv("PR_LEGACY_PREFILL") != NULL);

        if (!k->pso_moe_w1 || !k->pso_moe_w2 || !k->pso_router || !k->pso_gdp ||
            !k->pso_gdp_bf16 || !k->pso_dsa_idx || !k->pso_sparse_mqa || !k->pso_wide_read ||
            !k->pso_wide_write || !k->pso_wide_read_bf16 || !k->pso_wide_write_bf16 ||
            !k->pso_bf16_mv || !k->pso_gdp_conv || !k->pso_gdp_gate || !k->pso_rmsnorm ||
            !k->pso_layernorm || !k->pso_dsa_topk || !k->pso_embed_streams || !k->pso_kv_append ||
            !k->pso_fp8_mv || !k->pso_embed_batch || !k->pso_wide_read_batch ||
            !k->pso_wide_write_batch || !k->pso_bf16_mm_batch || !k->pso_fp8_mm_batch ||
            !k->pso_rmsnorm_batch || !k->pso_layernorm_batch || !k->pso_router_batch ||
            !k->pso_gdp_conv_batch || !k->pso_gdp_gate_batch || !k->pso_gdp_batch ||
            !k->pso_gdp_wy_prep || !k->pso_gdp_wy_scan || !k->pso_gdp_wy_norm ||
            !k->pso_kv_append_batch || !k->pso_dsa_idx_batch || !k->pso_dsa_idx_mpp || !k->pso_dsa_topk_batch || !k->pso_dsa_topk_radix ||
            !k->pso_sparse_mqa_batch || !k->pso_sparse_mqa_shared || !k->pso_moe_w1_batch || !k->pso_moe_w2_batch ||
            !k->pso_zero_f32 || !k->pso_bf16_micro || !k->pso_fp8_micro ||
            !k->pso_moe_w1_micro || !k->pso_moe_w2_micro ||
            !k->pso_gdp_conv_verify || !k->pso_gdp_verify ||
            !k->pso_fp4_mv || !k->pso_fp4_mv_f16 || !k->pso_fp4_micro || !k->pso_fp4_micro_f16 ||
            !k->pso_fp4_mm_batch || !k->pso_fp4_mm_batch_f16 ||
            !k->pso_q3_moe_w1 || !k->pso_q3_moe_w2 || !k->pso_q3_moe_w1_micro || !k->pso_q3_moe_w2_micro ||
            !k->pso_q3_moe_w1_batch || !k->pso_q3_moe_w2_batch ||
            !k->pso_q2_moe_w1 || !k->pso_q2_moe_w2 || !k->pso_q2_moe_w1_micro || !k->pso_q2_moe_w2_micro ||
            !k->pso_q2_moe_w1_batch || !k->pso_q2_moe_w2_batch) {
            pr_kernels_destroy(k);
            return NULL;
        }
        return k;
    }
}

PrKernelCtx *pr_kernels_init_with_ctx(PrMetalCtx *mctx, const char *metallib_path) {
    if (!mctx || !metallib_path) return NULL;
    return init_internal(pr_metal_ctx_device(mctx), pr_metal_ctx_compute_queue(mctx),
                         metallib_path, NULL);
}

PrKernelCtx *pr_kernels_init(const char *metallib_path) {
    PrMetalCtx *mctx = pr_metal_init(NULL);
    if (!mctx) return NULL;
    PrKernelCtx *k = init_internal(pr_metal_ctx_device(mctx), pr_metal_ctx_compute_queue(mctx),
                                   metallib_path, mctx);
    if (!k) pr_metal_destroy(mctx);
    return k;
}

void pr_kernels_destroy(PrKernelCtx *k) {
    if (!k) return;
    PrMetalCtx *owned = k->owned_mctx;
    @autoreleasepool {
        k->pso_moe_w1 = nil;          k->pso_moe_w2 = nil;
        k->pso_router = nil;          k->pso_gdp = nil;
        k->pso_gdp_bf16 = nil;        k->pso_dsa_idx = nil;
        k->pso_sparse_mqa = nil;      k->pso_wide_read = nil;
        k->pso_wide_write = nil;      k->pso_wide_read_bf16 = nil;
        k->pso_wide_write_bf16 = nil; k->pso_bf16_mv = nil;
        k->pso_gdp_conv = nil;        k->pso_gdp_gate = nil;
        k->pso_rmsnorm = nil;         k->pso_layernorm = nil;
        k->pso_dsa_topk = nil;        k->pso_embed_streams = nil;
        k->pso_kv_append = nil;       k->pso_fp8_mv = nil;
        k->pso_embed_batch = nil;     k->pso_wide_read_batch = nil;
        k->pso_wide_write_batch = nil;k->pso_bf16_mm_batch = nil;
        k->pso_fp8_mm_batch = nil;    k->pso_rmsnorm_batch = nil;
        k->pso_layernorm_batch = nil; k->pso_router_batch = nil;
        k->pso_gdp_conv_batch = nil;  k->pso_gdp_gate_batch = nil;
        k->pso_gdp_batch = nil;       k->pso_gdp_wy_prep = nil;
        k->pso_gdp_wy_scan = nil;     k->pso_gdp_wy_norm = nil;
        k->pso_kv_append_batch = nil;
        k->pso_dsa_idx_batch = nil;   k->pso_dsa_idx_mpp = nil;   k->pso_dsa_topk_batch = nil; k->pso_dsa_topk_radix = nil;
        k->pso_sparse_mqa_batch = nil;k->pso_sparse_mqa_shared = nil;
        k->pso_moe_w1_batch = nil;
        k->pso_moe_w2_batch = nil;    k->pso_zero_f32 = nil;
        k->pso_bf16_micro = nil;      k->pso_fp8_micro = nil;
        k->pso_moe_w1_micro = nil;    k->pso_moe_w2_micro = nil;
        k->pso_gdp_conv_verify = nil; k->pso_gdp_verify = nil;
        k->pso_fp4_mv = nil;          k->pso_fp4_mv_f16 = nil;
        k->pso_fp4_micro = nil;       k->pso_fp4_micro_f16 = nil;
        k->pso_fp4_mm_batch = nil;    k->pso_fp4_mm_batch_f16 = nil;
        k->pso_q3_moe_w1 = nil;       k->pso_q3_moe_w2 = nil;
        k->pso_q3_moe_w1_micro = nil; k->pso_q3_moe_w2_micro = nil;
        k->pso_q3_moe_w1_batch = nil; k->pso_q3_moe_w2_batch = nil;
        k->pso_q2_moe_w1 = nil;       k->pso_q2_moe_w2 = nil;
        k->pso_q2_moe_w1_micro = nil; k->pso_q2_moe_w2_micro = nil;
        k->pso_q2_moe_w1_batch = nil; k->pso_q2_moe_w2_batch = nil;
        k->lib = nil;
        k->queue = nil;
        k->device = nil;
    }
    free(k);
    if (owned) pr_metal_destroy(owned);
}

PrMetalBuf *pr_kbuf_alloc(PrKernelCtx *k, uint64_t bytes, bool is_private) {
    if (!k || !k->owned_mctx) return NULL;
    return pr_metal_alloc_buffer(k->owned_mctx, bytes, is_private);
}

void *pr_kbuf_ptr(const PrMetalBuf *buf) {
    return pr_metal_buf_contents(buf);
}

uint64_t pr_kbuf_gpu_addr(const PrMetalBuf *buf) {
    return pr_metal_buf_gpu_addr(buf);
}

void pr_kbuf_free(PrMetalBuf *buf) {
    pr_metal_buf_destroy(buf);
}

static bool commit_and_time(id<MTLCommandBuffer> cb, double *out_gpu_ms) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "[metal_kernels] GPU error: %s\n",
                cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
        return false;
    }
    if (out_gpu_ms) {
        *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    return true;
}

/* ---------- Standalone Single-Kernel Runners (used by test_kernels.c) ---------- */

bool pr_krun_latent_moe(PrKernelCtx *k, PrMetalBuf *x_latent, PrMetalBuf *hidden_scratch,
                        PrMetalBuf *latent_out, const PrLatentMoeArgs *args,
                        PrMetalBuf *const *resident_slabs, size_t slab_count, double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_latent_moe(b, x_latent, hidden_scratch, latent_out, args, resident_slabs, slab_count);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_router_topk(PrKernelCtx *k, PrMetalBuf *logits, PrMetalBuf *biases,
                         const PrRouterArgs *args, PrMetalBuf *out_ids, PrMetalBuf *out_weights,
                         double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_router_topk(b, logits, biases, 0, args, out_ids, out_weights);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_gdp_step(PrKernelCtx *k, PrMetalBuf *state, PrMetalBuf *q, PrMetalBuf *kk,
                      PrMetalBuf *v, PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                      PrMetalBuf *onorm, const PrGdpStepArgs *args, PrMetalBuf *out,
                      double *out_gpu_ms) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_gdp];
        [enc setBuffer:pr_metal_buf_objc(state) offset:0 atIndex:0];
        [enc setBuffer:pr_metal_buf_objc(q)     offset:0 atIndex:1];
        [enc setBuffer:pr_metal_buf_objc(kk)    offset:0 atIndex:2];
        [enc setBuffer:pr_metal_buf_objc(v)     offset:0 atIndex:3];
        [enc setBuffer:pr_metal_buf_objc(beta)  offset:0 atIndex:4];
        [enc setBuffer:pr_metal_buf_objc(decay) offset:0 atIndex:5];
        [enc setBuffer:pr_metal_buf_objc(gate)  offset:0 atIndex:6];
        [enc setBuffer:pr_metal_buf_objc(onorm) offset:0 atIndex:7];
        [enc setBytes:args length:sizeof(*args) atIndex:8];
        [enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(args->n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_dsa_indexer(PrKernelCtx *k, PrMetalBuf *q_idx, PrMetalBuf *w_idx, PrMetalBuf *k_cache,
                         const PrDsaIndexerArgs *args, PrMetalBuf *scores_out, double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_dsa_indexer(b, q_idx, w_idx, k_cache, args, scores_out);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_sparse_mqa(PrKernelCtx *k, PrMetalBuf *q, PrMetalBuf *k_cache, PrMetalBuf *v_cache,
                        PrMetalBuf *sel_idx, const PrSparseMqaArgs *args, PrMetalBuf *out,
                        double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_sparse_mqa(b, q, k_cache, v_cache, sel_idx, args, out);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_wide_read_norm(PrKernelCtx *k, PrMetalBuf *streams, PrMetalBuf *read_logit,
                            PrMetalBuf *norm_w, const PrWideResArgs *args, PrMetalBuf *out,
                            double *out_gpu_ms) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_wide_read];
        [enc setBuffer:pr_metal_buf_objc(streams)    offset:0 atIndex:0];
        [enc setBuffer:pr_metal_buf_objc(read_logit) offset:0 atIndex:1];
        [enc setBuffer:pr_metal_buf_objc(norm_w)     offset:0 atIndex:2];
        [enc setBytes:args length:sizeof(*args) atIndex:3];
        [enc setBuffer:pr_metal_buf_objc(out)        offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_wide_write(PrKernelCtx *k, PrMetalBuf *streams, PrMetalBuf *sublayer_out,
                        PrMetalBuf *retention_logit, PrMetalBuf *write_logit,
                        const PrWideResArgs *args, double *out_gpu_ms) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_wide_write];
        [enc setBuffer:pr_metal_buf_objc(streams)         offset:0 atIndex:0];
        [enc setBuffer:pr_metal_buf_objc(sublayer_out)    offset:0 atIndex:1];
        [enc setBuffer:pr_metal_buf_objc(retention_logit) offset:0 atIndex:2];
        [enc setBuffer:pr_metal_buf_objc(write_logit)     offset:0 atIndex:3];
        [enc setBytes:args length:sizeof(*args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((args->dim + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_bf16_matvec(PrKernelCtx *k, PrMetalBuf *W_bf16, uint64_t W_offset, PrMetalBuf *x,
                         const PrBf16MatvecArgs *args, PrMetalBuf *out, double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_bf16_matvec(b, W_bf16, W_offset, x, args, out);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_gdp_conv_norm(PrKernelCtx *k, PrMetalBuf *conv_state, PrMetalBuf *conv_w,
                           PrMetalBuf *x_in, const PrGdpConvNormArgs *args, PrMetalBuf *out,
                           double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_gdp_conv_norm(b, conv_state, 0, conv_w, 0, x_in, args, out);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_gdp_gate_decay(PrKernelCtx *k, PrMetalBuf *beta_raw, PrMetalBuf *decay_raw,
                            PrMetalBuf *A_log, PrMetalBuf *dt_bias, const PrGdpGateDecayArgs *args,
                            PrMetalBuf *beta_out, PrMetalBuf *decay_out, double *out_gpu_ms) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_gdp_gate];
        [enc setBuffer:pr_metal_buf_objc(beta_raw)  offset:0 atIndex:0];
        [enc setBuffer:pr_metal_buf_objc(decay_raw) offset:0 atIndex:1];
        [enc setBuffer:pr_metal_buf_objc(A_log)     offset:0 atIndex:2];
        [enc setBuffer:pr_metal_buf_objc(dt_bias)   offset:0 atIndex:3];
        [enc setBytes:args length:sizeof(*args) atIndex:4];
        [enc setBuffer:pr_metal_buf_objc(beta_out)  offset:0 atIndex:5];
        [enc setBuffer:pr_metal_buf_objc(decay_out) offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_rmsnorm_1d(PrKernelCtx *k, PrMetalBuf *x, PrMetalBuf *weight_bf16,
                        const PrNormArgs *args, PrMetalBuf *out, double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_rmsnorm_bf16(b, x, weight_bf16, 0, args, out);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_layernorm_bias(PrKernelCtx *k, PrMetalBuf *x, PrMetalBuf *weight_bf16,
                            PrMetalBuf *bias_bf16, const PrNormArgs *args, PrMetalBuf *out,
                            double *out_gpu_ms) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_layernorm];
        [enc setBuffer:pr_metal_buf_objc(x)           offset:0 atIndex:0];
        [enc setBuffer:pr_metal_buf_objc(weight_bf16) offset:0 atIndex:1];
        [enc setBuffer:pr_metal_buf_objc(bias_bf16)   offset:0 atIndex:2];
        [enc setBytes:args length:sizeof(*args) atIndex:3];
        [enc setBuffer:pr_metal_buf_objc(out)         offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_dsa_topk(PrKernelCtx *k, PrMetalBuf *scores, const PrTopkArgs *args,
                      PrMetalBuf *sel_idx, double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_dsa_topk(b, scores, args, sel_idx);
    return pr_batch_commit(b, true, out_gpu_ms);
}

bool pr_krun_fp8_matvec(PrKernelCtx *k, PrMetalBuf *W_mxfp8, uint64_t W_offset, PrMetalBuf *x,
                        const PrBf16MatvecArgs *args, PrMetalBuf *out, double *out_gpu_ms) {
    PrCmdBatch *b = pr_batch_begin(k);
    if (!b) return false;
    pr_enc_fp8_matvec(b, W_mxfp8, W_offset, x, args, out);
    return pr_batch_commit(b, true, out_gpu_ms);
}

/* ---------- Batched Command Buffer API (for 44-Block Model Forward) ---------- */

PrCmdBatch *pr_batch_begin(PrKernelCtx *k) {
    if (!k) return NULL;
    PrCmdBatch *b = calloc(1, sizeof(PrCmdBatch));
    if (!b) return NULL;
    b->k = k;
    @autoreleasepool {
        b->cb = [k->queue commandBuffer];
        b->enc = [b->cb computeCommandEncoder];
    }
    if (!b->cb || !b->enc) {
        free(b);
        return NULL;
    }
    return b;
}

void pr_batch_barrier(PrCmdBatch *b) {
    if (!b || !b->enc) return;
    [b->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void pr_batch_wait_event(PrCmdBatch *b, PrMetalEvent *ev, uint64_t wait_val) {
    if (!b || !ev) return;
    id<MTLSharedEvent> sev = pr_metal_event_objc(ev);
    if (!sev) return;
    @autoreleasepool {
        if (b->enc) {
            [b->enc endEncoding];
            b->enc = nil;
        }
        [b->cb encodeWaitForEvent:sev value:wait_val];
        b->enc = [b->cb computeCommandEncoder];
    }
}

bool pr_batch_commit(PrCmdBatch *b, bool wait_cpu, double *out_gpu_ms) {
    if (!b) return false;
    bool ok = true;
    @autoreleasepool {
        if (b->enc) {
            [b->enc endEncoding];
            b->enc = nil;
        }
        if (wait_cpu) {
            ok = commit_and_time(b->cb, out_gpu_ms);
        } else {
            [b->cb commit];
        }
        b->cb = nil;
    }
    free(b);
    return ok;
}

void pr_enc_embed_streams(PrCmdBatch *b, PrMetalBuf *embed_bf16, const PrWideResArgs *args, PrMetalBuf *streams) {
    [b->enc setComputePipelineState:b->k->pso_embed_streams];
    [b->enc setBuffer:pr_metal_buf_objc(embed_bf16) offset:0 atIndex:0];
    [b->enc setBytes:args length:sizeof(*args) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(streams) offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->dim + 255) / 256, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_wide_read_norm_bf16(PrCmdBatch *b, PrMetalBuf *streams, PrMetalBuf *trunk, uint64_t rlogit_off,
                                uint64_t norm_off, const PrWideResArgs *args, PrMetalBuf *out) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_wide_read_bf16];
    [b->enc setBuffer:pr_metal_buf_objc(streams) offset:0 atIndex:0];
    [b->enc setBuffer:tb offset:(NSUInteger)rlogit_off atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)norm_off atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out) offset:0 atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_wide_write_bf16(PrCmdBatch *b, PrMetalBuf *streams, PrMetalBuf *sub_out, PrMetalBuf *trunk,
                            uint64_t ret_off, uint64_t write_off, const PrWideResArgs *args) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_wide_write_bf16];
    [b->enc setBuffer:pr_metal_buf_objc(streams) offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(sub_out) offset:0 atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)ret_off atIndex:2];
    [b->enc setBuffer:tb offset:(NSUInteger)write_off atIndex:3];
    [b->enc setBytes:args length:sizeof(*args) atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->dim + 255) / 256, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_bf16_matvec(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off, PrMetalBuf *x,
                        const PrBf16MatvecArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_bf16_mv];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:0 atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 3) / 4, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_fp8_matvec(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off, PrMetalBuf *x,
                       const PrBf16MatvecArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_fp8_mv];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:0 atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 3) / 4, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_rmsnorm_bf16(PrCmdBatch *b, PrMetalBuf *x, PrMetalBuf *trunk, uint64_t w_off,
                         const PrNormArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_rmsnorm];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)w_off atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_layernorm_bf16(PrCmdBatch *b, PrMetalBuf *x, PrMetalBuf *trunk, uint64_t w_off,
                           uint64_t b_off, const PrNormArgs *args, PrMetalBuf *out) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_layernorm];
    [b->enc setBuffer:pr_metal_buf_objc(x) offset:0 atIndex:0];
    [b->enc setBuffer:tb offset:(NSUInteger)w_off atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)b_off atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out) offset:0 atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_router_topk(PrCmdBatch *b, PrMetalBuf *logits, PrMetalBuf *trunk, uint64_t bias_off,
                        const PrRouterArgs *args, PrMetalBuf *out_ids, PrMetalBuf *out_weights) {
    [b->enc setComputePipelineState:b->k->pso_router];
    [b->enc setBuffer:pr_metal_buf_objc(logits)      offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(trunk)       offset:(NSUInteger)bias_off atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out_ids)     offset:0 atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out_weights) offset:0 atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_gdp_conv_norm(PrCmdBatch *b, PrMetalBuf *conv_state, uint64_t state_off,
                          PrMetalBuf *trunk, uint64_t w_off, PrMetalBuf *x_in,
                          const PrGdpConvNormArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_gdp_conv];
    [b->enc setBuffer:pr_metal_buf_objc(conv_state) offset:(NSUInteger)state_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(trunk)      offset:(NSUInteger)w_off atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(x_in)       offset:0 atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out)        offset:0 atIndex:4];
    uint32_t n_heads = args->channels / args->head_dim;
    [b->enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(args->head_dim, 1, 1)];
}

void pr_enc_gdp_gate_decay(PrCmdBatch *b, PrMetalBuf *beta_raw, PrMetalBuf *decay_raw,
                           PrMetalBuf *trunk, uint64_t alog_off, uint64_t dt_off,
                           const PrGdpGateDecayArgs *args, PrMetalBuf *beta_out, PrMetalBuf *decay_out) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_gdp_gate];
    [b->enc setBuffer:pr_metal_buf_objc(beta_raw)  offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(decay_raw) offset:0 atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)alog_off atIndex:2];
    [b->enc setBuffer:tb offset:(NSUInteger)dt_off   atIndex:3];
    [b->enc setBytes:args length:sizeof(*args) atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(beta_out)  offset:0 atIndex:5];
    [b->enc setBuffer:pr_metal_buf_objc(decay_out) offset:0 atIndex:6];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_gdp_step_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                          PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                          PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                          PrMetalBuf *trunk, uint64_t onorm_off,
                          const PrGdpStepArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_gdp_bf16];
    [b->enc setBuffer:pr_metal_buf_objc(state) offset:(NSUInteger)state_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(q)     offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(k)     offset:0 atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(v)     offset:0 atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(beta)  offset:0 atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(decay) offset:0 atIndex:5];
    [b->enc setBuffer:pr_metal_buf_objc(gate)  offset:0 atIndex:6];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)onorm_off atIndex:7];
    [b->enc setBytes:args length:sizeof(*args) atIndex:8];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:9];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->n_heads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_kv_append(PrCmdBatch *b, PrMetalBuf *k_idx, PrMetalBuf *k, PrMetalBuf *v,
                      const PrKvAppendArgs *args, PrMetalBuf *k_idx_cache,
                      PrMetalBuf *k_cache, PrMetalBuf *v_cache) {
    [b->enc setComputePipelineState:b->k->pso_kv_append];
    [b->enc setBuffer:pr_metal_buf_objc(k_idx)       offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(k)           offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(v)           offset:0 atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(k_idx_cache) offset:0 atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(k_cache)     offset:0 atIndex:5];
    [b->enc setBuffer:pr_metal_buf_objc(v_cache)     offset:0 atIndex:6];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_dsa_indexer(PrCmdBatch *b, PrMetalBuf *q_idx, PrMetalBuf *w_idx, PrMetalBuf *k_idx_cache,
                        const PrDsaIndexerArgs *args, PrMetalBuf *scores) {
    [b->enc setComputePipelineState:b->k->pso_dsa_idx];
    [b->enc setBuffer:pr_metal_buf_objc(q_idx)       offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(w_idx)       offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(k_idx_cache) offset:0 atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(scores)      offset:0 atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->seq_len + 3) / 4, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_dsa_topk(PrCmdBatch *b, PrMetalBuf *scores, const PrTopkArgs *args, PrMetalBuf *sel_idx) {
    [b->enc setComputePipelineState:b->k->pso_dsa_topk];
    [b->enc setBuffer:pr_metal_buf_objc(scores)  offset:0 atIndex:0];
    [b->enc setBytes:args length:sizeof(*args) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(sel_idx) offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_sparse_mqa(PrCmdBatch *b, PrMetalBuf *q, PrMetalBuf *k_cache, PrMetalBuf *v_cache,
                       PrMetalBuf *sel_idx, const PrSparseMqaArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_sparse_mqa];
    [b->enc setBuffer:pr_metal_buf_objc(q)       offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(k_cache) offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(v_cache) offset:0 atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(sel_idx) offset:0 atIndex:3];
    [b->enc setBytes:args length:sizeof(*args) atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(out)     offset:0 atIndex:5];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->q_heads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(args->head_dim, 1, 1)];
}

void pr_enc_latent_moe(PrCmdBatch *b, PrMetalBuf *x_latent, PrMetalBuf *hidden_scratch,
                       PrMetalBuf *latent_out, const PrLatentMoeArgs *args,
                       PrMetalBuf *const *resident_slabs, size_t slab_count) {
    for (size_t i = 0; i < slab_count; i++) {
        id<MTLBuffer> sb = pr_metal_buf_objc(resident_slabs[i]);
        if (sb) [b->enc useResource:sb usage:MTLResourceUsageRead];
    }

    [b->enc setComputePipelineState:b->k->pso_moe_w1];
    [b->enc setBuffer:pr_metal_buf_objc(x_latent)       offset:0 atIndex:0];
    [b->enc setBytes:args length:sizeof(*args) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(hidden_scratch) offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->hidden_dim + 7) / 8, args->num_experts, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [b->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    PrLatentMoeArgs a2 = *args;
    for (uint32_t e = 0; e < a2.num_experts; e++) a2.gpu_addrs[e] += PR_EXPERT_OFF_W2;
    [b->enc setComputePipelineState:b->k->pso_moe_w2];
    [b->enc setBuffer:pr_metal_buf_objc(hidden_scratch) offset:0 atIndex:0];
    [b->enc setBytes:&a2 length:sizeof(a2) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(latent_out)     offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->latent_dim + 7) / 8, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

/* ---------- Batched Prefill Encoders ---------- */

void pr_enc_use_resource_read(PrCmdBatch *b, PrMetalBuf *buf) {
    id<MTLBuffer> mb = pr_metal_buf_objc(buf);
    if (mb) [b->enc useResource:mb usage:MTLResourceUsageRead];
}

void pr_enc_zero_f32(PrCmdBatch *b, PrMetalBuf *buf, uint64_t buf_off, uint32_t count) {
    [b->enc setComputePipelineState:b->k->pso_zero_f32];
    [b->enc setBuffer:pr_metal_buf_objc(buf) offset:(NSUInteger)buf_off atIndex:0];
    [b->enc setBytes:&count length:sizeof(count) atIndex:1];
    [b->enc dispatchThreadgroups:MTLSizeMake((count + 255) / 256, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_embed_streams_batch(PrCmdBatch *b, PrMetalBuf *embed_rows, uint32_t B,
                                const PrWideResArgs *args, PrMetalBuf *streams, uint64_t streams_off) {
    [b->enc setComputePipelineState:b->k->pso_embed_batch];
    [b->enc setBuffer:pr_metal_buf_objc(embed_rows) offset:0 atIndex:0];
    [b->enc setBytes:args length:sizeof(*args) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(streams) offset:(NSUInteger)streams_off atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->dim + 255) / 256, B, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_wide_read_norm_bf16_batch(PrCmdBatch *b, PrMetalBuf *streams, uint64_t streams_off,
                                      PrMetalBuf *trunk, uint64_t rlogit_off, uint64_t norm_off,
                                      uint32_t B, const PrWideResArgs *args, PrMetalBuf *out, uint64_t out_off) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_wide_read_batch];
    [b->enc setBuffer:pr_metal_buf_objc(streams) offset:(NSUInteger)streams_off atIndex:0];
    [b->enc setBuffer:tb offset:(NSUInteger)rlogit_off atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)norm_off   atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out) offset:(NSUInteger)out_off atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_wide_write_bf16_batch(PrCmdBatch *b, PrMetalBuf *streams, uint64_t streams_off,
                                  PrMetalBuf *sub_out, uint64_t sub_off, PrMetalBuf *trunk,
                                  uint64_t ret_off, uint64_t write_off, uint32_t B, const PrWideResArgs *args) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_wide_write_batch];
    [b->enc setBuffer:pr_metal_buf_objc(streams) offset:(NSUInteger)streams_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(sub_out) offset:(NSUInteger)sub_off atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)ret_off   atIndex:2];
    [b->enc setBuffer:tb offset:(NSUInteger)write_off atIndex:3];
    [b->enc setBytes:args length:sizeof(*args) atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->dim + 255) / 256, B, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_bf16_matmul_batch(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off,
                              PrMetalBuf *x, uint64_t x_off, const PrMatmulBatchArgs *args,
                              PrMetalBuf *out, uint64_t out_off) {
    if (args->B <= 8u) {
        [b->enc setComputePipelineState:b->k->pso_bf16_micro];
        [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off   atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(x)     offset:(NSUInteger)x_off   atIndex:1];
        [b->enc setBytes:args length:sizeof(*args) atIndex:2];
        [b->enc setBuffer:pr_metal_buf_objc(out)   offset:(NSUInteger)out_off atIndex:3];
        [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 3u) / 4u, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [b->enc setComputePipelineState:b->k->pso_bf16_mm_batch];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off   atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:(NSUInteger)x_off   atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:(NSUInteger)out_off atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 63u) / 64u, (args->B + 63u) / 64u, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_fp8_matmul_batch(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off,
                             PrMetalBuf *x, uint64_t x_off, const PrMatmulBatchArgs *args,
                             PrMetalBuf *out, uint64_t out_off) {
    if (args->B <= 8u) {
        [b->enc setComputePipelineState:b->k->pso_fp8_micro];
        [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off   atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(x)     offset:(NSUInteger)x_off   atIndex:1];
        [b->enc setBytes:args length:sizeof(*args) atIndex:2];
        [b->enc setBuffer:pr_metal_buf_objc(out)   offset:(NSUInteger)out_off atIndex:3];
        [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 3u) / 4u, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [b->enc setComputePipelineState:b->k->pso_fp8_mm_batch];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off   atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:(NSUInteger)x_off   atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:(NSUInteger)out_off atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 63u) / 64u, (args->B + 63u) / 64u, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_rmsnorm_bf16_batch(PrCmdBatch *b, PrMetalBuf *x, uint64_t x_off, PrMetalBuf *trunk,
                               uint64_t w_off, uint32_t B, const PrNormArgs *args,
                               PrMetalBuf *out, uint64_t out_off) {
    [b->enc setComputePipelineState:b->k->pso_rmsnorm_batch];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:(NSUInteger)x_off   atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)w_off   atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:(NSUInteger)out_off atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_layernorm_bf16_batch(PrCmdBatch *b, PrMetalBuf *x, uint64_t x_off, PrMetalBuf *trunk,
                                 uint64_t w_off, uint64_t b_off, uint32_t B, const PrNormArgs *args,
                                 PrMetalBuf *out, uint64_t out_off) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_layernorm_batch];
    [b->enc setBuffer:pr_metal_buf_objc(x) offset:(NSUInteger)x_off atIndex:0];
    [b->enc setBuffer:tb offset:(NSUInteger)w_off atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)b_off atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out) offset:(NSUInteger)out_off atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_router_topk_batch(PrCmdBatch *b, PrMetalBuf *logits, uint64_t logits_off,
                              PrMetalBuf *trunk, uint64_t bias_off, uint32_t B,
                              const PrRouterArgs *args, PrMetalBuf *out_ids, uint64_t ids_off,
                              PrMetalBuf *out_weights, uint64_t w_off) {
    [b->enc setComputePipelineState:b->k->pso_router_batch];
    [b->enc setBuffer:pr_metal_buf_objc(logits)      offset:(NSUInteger)logits_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(trunk)       offset:(NSUInteger)bias_off   atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out_ids)     offset:(NSUInteger)ids_off    atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out_weights) offset:(NSUInteger)w_off      atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_gdp_conv_norm_batch(PrCmdBatch *b, PrMetalBuf *conv_state, uint64_t state_off,
                                PrMetalBuf *trunk, uint64_t w_off, PrMetalBuf *x_in,
                                const PrGdpConvBatchArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_gdp_conv_batch];
    [b->enc setBuffer:pr_metal_buf_objc(conv_state) offset:(NSUInteger)state_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(trunk)      offset:(NSUInteger)w_off     atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(x_in)       offset:0 atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out)        offset:0 atIndex:4];
    uint32_t n_heads = args->channels / args->head_dim;
    [b->enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(args->head_dim, 1, 1)];
}

void pr_enc_gdp_conv_norm_verify(PrCmdBatch *b, PrMetalBuf *conv_state, uint64_t state_off,
                                 PrMetalBuf *trunk, uint64_t w_off, PrMetalBuf *x_in,
                                 const PrGdpConvBatchArgs *args, PrMetalBuf *out,
                                 PrMetalBuf *state_hist, uint64_t hist_off) {
    [b->enc setComputePipelineState:b->k->pso_gdp_conv_verify];
    [b->enc setBuffer:pr_metal_buf_objc(conv_state) offset:(NSUInteger)state_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(trunk)      offset:(NSUInteger)w_off     atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(x_in)       offset:0 atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out)        offset:0 atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(state_hist) offset:(NSUInteger)hist_off  atIndex:5];
    uint32_t n_heads = args->channels / args->head_dim;
    [b->enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(args->head_dim, 1, 1)];
}

void pr_enc_gdp_gate_decay_batch(PrCmdBatch *b, PrMetalBuf *beta_raw, PrMetalBuf *decay_raw,
                                 PrMetalBuf *trunk, uint64_t alog_off, uint64_t dt_off,
                                 uint32_t B, const PrGdpGateDecayArgs *args,
                                 PrMetalBuf *beta_out, PrMetalBuf *decay_out) {
    id<MTLBuffer> tb = pr_metal_buf_objc(trunk);
    [b->enc setComputePipelineState:b->k->pso_gdp_gate_batch];
    [b->enc setBuffer:pr_metal_buf_objc(beta_raw)  offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(decay_raw) offset:0 atIndex:1];
    [b->enc setBuffer:tb offset:(NSUInteger)alog_off atIndex:2];
    [b->enc setBuffer:tb offset:(NSUInteger)dt_off   atIndex:3];
    [b->enc setBytes:args length:sizeof(*args) atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(beta_out)  offset:0 atIndex:5];
    [b->enc setBuffer:pr_metal_buf_objc(decay_out) offset:0 atIndex:6];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->n_heads, B, 1)
           threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

void pr_enc_gdp_batch_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                           PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                           PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                           PrMetalBuf *trunk, uint64_t onorm_off,
                           const PrGdpBatchArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_gdp_batch];
    [b->enc setBuffer:pr_metal_buf_objc(state) offset:(NSUInteger)state_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(q)     offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(k)     offset:0 atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(v)     offset:0 atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(beta)  offset:0 atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(decay) offset:0 atIndex:5];
    [b->enc setBuffer:pr_metal_buf_objc(gate)  offset:0 atIndex:6];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)onorm_off atIndex:7];
    [b->enc setBytes:args length:sizeof(*args) atIndex:8];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:9];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->n_heads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(args->qk_dim, 1, 1)];
}

void pr_enc_gdp_chunkwise_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                               PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                               PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                               PrMetalBuf *trunk, uint64_t onorm_off,
                               PrMetalBuf *wy_scratch, const PrGdpBatchArgs *args, PrMetalBuf *out) {
    if (b->k->use_legacy_prefill || !wy_scratch || args->B < 16u || args->B > 256u ||
        args->qk_dim != 128u || args->v_dim != 64u || args->num_p != 3u) {
        pr_enc_gdp_batch_bf16(b, state, state_off, q, k, v, beta, decay, gate, trunk, onorm_off, args, out);
        return;
    }
    uint32_t n_chunks = (args->B + 15u) / 16u;
    id<MTLBuffer> sc = pr_metal_buf_objc(wy_scratch);

    /* 1. Parallel WY prep across all n_chunks x n_heads */
    [b->enc setComputePipelineState:b->k->pso_gdp_wy_prep];
    [b->enc setBuffer:pr_metal_buf_objc(q)     offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(k)     offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(v)     offset:0 atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(beta)  offset:0 atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(decay) offset:0 atIndex:4];
    [b->enc setBytes:args length:sizeof(*args) atIndex:5];
    [b->enc setBuffer:sc                       offset:0 atIndex:6];
    [b->enc dispatchThreadgroups:MTLSizeMake(n_chunks, args->n_heads, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [b->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    /* 2. Chunkwise state scan (4 col-tiles x n_heads = 96 TGs, S stays in 8 simdgroup_float8x8 regs/SIMD!) */
    [b->enc setComputePipelineState:b->k->pso_gdp_wy_scan];
    [b->enc setBuffer:pr_metal_buf_objc(state) offset:(NSUInteger)state_off atIndex:0];
    [b->enc setBuffer:sc                       offset:0 atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake(4, args->n_heads, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [b->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    /* 3. Parallel Mamba2 gated RMSNorm across all B x n_heads */
    [b->enc setComputePipelineState:b->k->pso_gdp_wy_norm];
    [b->enc setBuffer:sc                       offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(gate)  offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)onorm_off atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->B, args->n_heads, 1)
           threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void pr_kctx_gdp_chunkwise_info(PrKernelCtx *k, uint32_t *out_prep_tg_mem, uint32_t *out_prep_max_t,
                                uint32_t *out_scan_tg_mem, uint32_t *out_scan_max_t) {
    if (!k) return;
    if (k->pso_gdp_wy_prep) {
        if (out_prep_tg_mem) *out_prep_tg_mem = (uint32_t)k->pso_gdp_wy_prep.staticThreadgroupMemoryLength;
        if (out_prep_max_t)  *out_prep_max_t  = (uint32_t)k->pso_gdp_wy_prep.maxTotalThreadsPerThreadgroup;
    }
    if (k->pso_gdp_wy_scan) {
        if (out_scan_tg_mem) *out_scan_tg_mem = (uint32_t)k->pso_gdp_wy_scan.staticThreadgroupMemoryLength;
        if (out_scan_max_t)  *out_scan_max_t  = (uint32_t)k->pso_gdp_wy_scan.maxTotalThreadsPerThreadgroup;
    }
}

void pr_enc_gdp_verify_bf16(PrCmdBatch *b, PrMetalBuf *state, uint64_t state_off,
                            PrMetalBuf *q, PrMetalBuf *k, PrMetalBuf *v,
                            PrMetalBuf *beta, PrMetalBuf *decay, PrMetalBuf *gate,
                            PrMetalBuf *trunk, uint64_t onorm_off,
                            const PrGdpBatchArgs *args, PrMetalBuf *out,
                            PrMetalBuf *state_hist, uint64_t hist_off) {
    [b->enc setComputePipelineState:b->k->pso_gdp_verify];
    [b->enc setBuffer:pr_metal_buf_objc(state)      offset:(NSUInteger)state_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(q)          offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(k)          offset:0 atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(v)          offset:0 atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(beta)       offset:0 atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(decay)      offset:0 atIndex:5];
    [b->enc setBuffer:pr_metal_buf_objc(gate)       offset:0 atIndex:6];
    [b->enc setBuffer:pr_metal_buf_objc(trunk)      offset:(NSUInteger)onorm_off atIndex:7];
    [b->enc setBytes:args length:sizeof(*args) atIndex:8];
    [b->enc setBuffer:pr_metal_buf_objc(out)        offset:0 atIndex:9];
    [b->enc setBuffer:pr_metal_buf_objc(state_hist) offset:(NSUInteger)hist_off  atIndex:10];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->n_heads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(args->qk_dim, 1, 1)];
}

void pr_enc_kv_append_batch(PrCmdBatch *b, PrMetalBuf *k_idx, PrMetalBuf *k, PrMetalBuf *v,
                            const PrKvBatchArgs *args, PrMetalBuf *k_idx_cache,
                            PrMetalBuf *k_cache, PrMetalBuf *v_cache) {
    [b->enc setComputePipelineState:b->k->pso_kv_append_batch];
    [b->enc setBuffer:pr_metal_buf_objc(k_idx)       offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(k)           offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(v)           offset:0 atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(k_idx_cache) offset:0 atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(k_cache)     offset:0 atIndex:5];
    [b->enc setBuffer:pr_metal_buf_objc(v_cache)     offset:0 atIndex:6];
    [b->enc dispatchThreadgroups:MTLSizeMake(1, args->B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_dsa_indexer_batch_legacy(PrCmdBatch *b, PrMetalBuf *q_idx, PrMetalBuf *w_idx,
                                     PrMetalBuf *k_idx_cache, const PrDsaBatchArgs *args, PrMetalBuf *scores) {
    [b->enc setComputePipelineState:b->k->pso_dsa_idx_batch];
    [b->enc setBuffer:pr_metal_buf_objc(q_idx)       offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(w_idx)       offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(k_idx_cache) offset:0 atIndex:2];
    [b->enc setBytes:args length:sizeof(*args) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(scores)      offset:0 atIndex:4];
    uint32_t max_len = args->start_pos + args->B;
    [b->enc dispatchThreadgroups:MTLSizeMake((max_len + 3u) / 4u, args->B, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_dsa_indexer_batch(PrCmdBatch *b, PrMetalBuf *q_idx, PrMetalBuf *w_idx,
                              PrMetalBuf *k_idx_cache, const PrDsaBatchArgs *args, PrMetalBuf *scores) {
    if (!b->k->use_legacy_prefill && args->B >= 16u && args->idx_heads == 4u && args->idx_dim == 128u) {
        uint32_t max_len = args->start_pos + args->B;
        [b->enc setComputePipelineState:b->k->pso_dsa_idx_mpp];
        [b->enc setBuffer:pr_metal_buf_objc(q_idx)       offset:0 atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(w_idx)       offset:0 atIndex:1];
        [b->enc setBuffer:pr_metal_buf_objc(k_idx_cache) offset:0 atIndex:2];
        [b->enc setBytes:args length:sizeof(*args) atIndex:3];
        [b->enc setBuffer:pr_metal_buf_objc(scores)      offset:0 atIndex:4];
        [b->enc dispatchThreadgroups:MTLSizeMake((max_len + 63u) / 64u, (args->B + 63u) / 64u, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    pr_enc_dsa_indexer_batch_legacy(b, q_idx, w_idx, k_idx_cache, args, scores);
}

void pr_kctx_dsa_idx_mpp_info(PrKernelCtx *k, uint32_t *out_max_threads_per_tg,
                              uint32_t *out_static_tg_mem_bytes) {
    if (!k || !k->pso_dsa_idx_mpp) return;
    if (out_max_threads_per_tg) *out_max_threads_per_tg = (uint32_t)k->pso_dsa_idx_mpp.maxTotalThreadsPerThreadgroup;
    if (out_static_tg_mem_bytes) *out_static_tg_mem_bytes = (uint32_t)k->pso_dsa_idx_mpp.staticThreadgroupMemoryLength;
}

void pr_enc_dsa_topk_batch_legacy(PrCmdBatch *b, PrMetalBuf *scores, const PrDsaBatchArgs *args, PrMetalBuf *sel_idx) {
    [b->enc setComputePipelineState:b->k->pso_dsa_topk_batch];
    [b->enc setBuffer:pr_metal_buf_objc(scores)  offset:0 atIndex:0];
    [b->enc setBytes:args length:sizeof(*args) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(sel_idx) offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_enc_dsa_topk_batch(PrCmdBatch *b, PrMetalBuf *scores, const PrDsaBatchArgs *args, PrMetalBuf *sel_idx) {
    if (b->k->use_legacy_prefill) {
        pr_enc_dsa_topk_batch_legacy(b, scores, args, sel_idx);
        return;
    }
    [b->enc setComputePipelineState:b->k->pso_dsa_topk_radix];
    [b->enc setBuffer:pr_metal_buf_objc(scores)  offset:0 atIndex:0];
    [b->enc setBytes:args length:sizeof(*args) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(sel_idx) offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void pr_kctx_dsa_topk_radix_info(PrKernelCtx *k, uint32_t *out_max_threads_per_tg,
                                 uint32_t *out_static_tg_mem_bytes) {
    if (!k || !k->pso_dsa_topk_radix) return;
    if (out_max_threads_per_tg) *out_max_threads_per_tg = (uint32_t)k->pso_dsa_topk_radix.maxTotalThreadsPerThreadgroup;
    if (out_static_tg_mem_bytes) *out_static_tg_mem_bytes = (uint32_t)k->pso_dsa_topk_radix.staticThreadgroupMemoryLength;
}

void pr_enc_sparse_mqa_batch_legacy(PrCmdBatch *b, PrMetalBuf *q, PrMetalBuf *k_cache, PrMetalBuf *v_cache,
                                    PrMetalBuf *sel_idx, const PrSparseMqaBatchArgs *args, PrMetalBuf *out) {
    [b->enc setComputePipelineState:b->k->pso_sparse_mqa_batch];
    [b->enc setBuffer:pr_metal_buf_objc(q)       offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(k_cache) offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(v_cache) offset:0 atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(sel_idx) offset:0 atIndex:3];
    [b->enc setBytes:args length:sizeof(*args) atIndex:4];
    [b->enc setBuffer:pr_metal_buf_objc(out)     offset:0 atIndex:5];
    [b->enc dispatchThreadgroups:MTLSizeMake(args->q_heads, args->B, 1)
           threadsPerThreadgroup:MTLSizeMake(args->head_dim, 1, 1)];
}

void pr_enc_sparse_mqa_batch(PrCmdBatch *b, PrMetalBuf *q, PrMetalBuf *k_cache, PrMetalBuf *v_cache,
                             PrMetalBuf *sel_idx, const PrSparseMqaBatchArgs *args, PrMetalBuf *out) {
    if (!b->k->use_legacy_prefill && args->B >= 16u && args->q_heads == 16u && args->head_dim == 256u) {
        [b->enc setComputePipelineState:b->k->pso_sparse_mqa_shared];
        [b->enc setBuffer:pr_metal_buf_objc(q)       offset:0 atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(k_cache) offset:0 atIndex:1];
        [b->enc setBuffer:pr_metal_buf_objc(v_cache) offset:0 atIndex:2];
        [b->enc setBuffer:pr_metal_buf_objc(sel_idx) offset:0 atIndex:3];
        [b->enc setBytes:args length:sizeof(*args) atIndex:4];
        [b->enc setBuffer:pr_metal_buf_objc(out)     offset:0 atIndex:5];
        [b->enc dispatchThreadgroups:MTLSizeMake(args->B, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    pr_enc_sparse_mqa_batch_legacy(b, q, k_cache, v_cache, sel_idx, args, out);
}

void pr_kctx_sparse_mqa_shared_info(PrKernelCtx *k, uint32_t *out_max_threads_per_tg,
                                    uint32_t *out_static_tg_mem_bytes) {
    if (!k || !k->pso_sparse_mqa_shared) return;
    if (out_max_threads_per_tg) *out_max_threads_per_tg = (uint32_t)k->pso_sparse_mqa_shared.maxTotalThreadsPerThreadgroup;
    if (out_static_tg_mem_bytes) *out_static_tg_mem_bytes = (uint32_t)k->pso_sparse_mqa_shared.staticThreadgroupMemoryLength;
}

void pr_enc_grouped_moe_w1(PrCmdBatch *b, PrMetalBuf *latent_in, PrMetalBuf *task_tok_ids,
                           PrMetalBuf *moe_hid, uint64_t moe_hid_off, const PrGroupedMoeArgs *args) {
    if (args->tok_count <= 8u) {
        [b->enc setComputePipelineState:b->k->pso_moe_w1_micro];
        [b->enc setBuffer:pr_metal_buf_objc(latent_in)    offset:0 atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
        [b->enc setBytes:args length:sizeof(*args) atIndex:2];
        [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:3];
        [b->enc dispatchThreadgroups:MTLSizeMake((args->hidden_dim + 3u) / 4u, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    uint32_t ty = (args->tok_count + 31u) / 32u;
    [b->enc setComputePipelineState:b->k->pso_moe_w1_batch];
    [b->enc setBuffer:pr_metal_buf_objc(latent_in)    offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->hidden_dim + 63u) / 64u, ty, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_grouped_moe_w2(PrCmdBatch *b, PrMetalBuf *moe_hid, uint64_t moe_hid_off,
                           PrMetalBuf *task_tok_ids, PrMetalBuf *task_weights,
                           PrMetalBuf *latent_out, const PrGroupedMoeArgs *args) {
    PrGroupedMoeArgs a2 = *args;
    a2.expert_gpu_addr += PR_EXPERT_OFF_W2;
    if (a2.tok_count <= 8u) {
        [b->enc setComputePipelineState:b->k->pso_moe_w2_micro];
        [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
        [b->enc setBuffer:pr_metal_buf_objc(task_weights) offset:0 atIndex:2];
        [b->enc setBytes:&a2 length:sizeof(a2) atIndex:3];
        [b->enc setBuffer:pr_metal_buf_objc(latent_out)   offset:0 atIndex:4];
        [b->enc dispatchThreadgroups:MTLSizeMake((a2.latent_dim + 3u) / 4u, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    uint32_t ty = (a2.tok_count + 31u) / 32u;
    [b->enc setComputePipelineState:b->k->pso_moe_w2_batch];
    [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(task_weights) offset:0 atIndex:2];
    [b->enc setBytes:&a2 length:sizeof(a2) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(latent_out)   offset:0 atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake((a2.latent_dim + 63u) / 64u, ty, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_fp4_matvec(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off, PrMetalBuf *x,
                       const PrBf16MatvecArgs *args, PrMetalBuf *out, bool f16_scale) {
    [b->enc setComputePipelineState:(f16_scale ? b->k->pso_fp4_mv_f16 : b->k->pso_fp4_mv)];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:0 atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:0 atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 7u) / 8u, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_fp4_matmul_batch(PrCmdBatch *b, PrMetalBuf *trunk, uint64_t W_off,
                             PrMetalBuf *x, uint64_t x_off, const PrMatmulBatchArgs *args,
                             PrMetalBuf *out, uint64_t out_off, bool f16_scale) {
    if (args->B <= 8u) {
        [b->enc setComputePipelineState:(f16_scale ? b->k->pso_fp4_micro_f16 : b->k->pso_fp4_micro)];
        [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off   atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(x)     offset:(NSUInteger)x_off   atIndex:1];
        [b->enc setBytes:args length:sizeof(*args) atIndex:2];
        [b->enc setBuffer:pr_metal_buf_objc(out)   offset:(NSUInteger)out_off atIndex:3];
        [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 3u) / 4u, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [b->enc setComputePipelineState:(f16_scale ? b->k->pso_fp4_mm_batch_f16 : b->k->pso_fp4_mm_batch)];
    [b->enc setBuffer:pr_metal_buf_objc(trunk) offset:(NSUInteger)W_off   atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(x)     offset:(NSUInteger)x_off   atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(out)   offset:(NSUInteger)out_off atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->M + 63u) / 64u, (args->B + 63u) / 64u, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline uint32_t expert_w1_mat_bytes(uint32_t w1_fmt) {
    if (w1_fmt == PR_EXP_MAT_Q3) return PR_EXP_Q3_MAT_BYTES;
    if (w1_fmt == PR_EXP_MAT_Q2) return PR_EXP_Q2_MAT_BYTES;
    return PR_EXPERT_OFF_W2;
}

void pr_enc_latent_moe_fmt(PrCmdBatch *b, PrMetalBuf *x_latent, PrMetalBuf *hidden_scratch,
                           PrMetalBuf *latent_out, const PrLatentMoeArgs *args,
                           PrMetalBuf *const *resident_slabs, size_t slab_count,
                           uint32_t w1_fmt, uint32_t w2_fmt) {
    if (w1_fmt == PR_EXP_MAT_MXFP4 && w2_fmt == PR_EXP_MAT_MXFP4) {
        pr_enc_latent_moe(b, x_latent, hidden_scratch, latent_out, args, resident_slabs, slab_count);
        return;
    }
    for (size_t i = 0; i < slab_count; i++) {
        if (resident_slabs[i]) {
            [b->enc useResource:pr_metal_buf_objc(resident_slabs[i]) usage:MTLResourceUsageRead];
        }
    }
    id<MTLComputePipelineState> pso1 =
        (w1_fmt == PR_EXP_MAT_Q2) ? b->k->pso_q2_moe_w1 :
        (w1_fmt == PR_EXP_MAT_Q3) ? b->k->pso_q3_moe_w1 : b->k->pso_moe_w1;
    [b->enc setComputePipelineState:pso1];
    [b->enc setBuffer:pr_metal_buf_objc(x_latent) offset:0 atIndex:0];
    [b->enc setBytes:args length:sizeof(*args) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(hidden_scratch) offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->hidden_dim + 7u) / 8u, args->num_experts, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [b->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    PrLatentMoeArgs a2 = *args;
    {
        uint32_t w2_off = expert_w1_mat_bytes(w1_fmt);
        for (uint32_t e = 0; e < a2.num_experts; e++) a2.gpu_addrs[e] += w2_off;
    }
    id<MTLComputePipelineState> pso2 =
        (w2_fmt == PR_EXP_MAT_Q2) ? b->k->pso_q2_moe_w2 :
        (w2_fmt == PR_EXP_MAT_Q3) ? b->k->pso_q3_moe_w2 : b->k->pso_moe_w2;
    [b->enc setComputePipelineState:pso2];
    [b->enc setBuffer:pr_metal_buf_objc(hidden_scratch) offset:0 atIndex:0];
    [b->enc setBytes:&a2 length:sizeof(a2) atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(latent_out) offset:0 atIndex:2];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->latent_dim + 7u) / 8u, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_grouped_moe_w1_fmt(PrCmdBatch *b, PrMetalBuf *latent_in, PrMetalBuf *task_tok_ids,
                               PrMetalBuf *moe_hid, uint64_t moe_hid_off,
                               const PrGroupedMoeArgs *args, uint32_t w1_fmt) {
    if (w1_fmt == PR_EXP_MAT_MXFP4) {
        pr_enc_grouped_moe_w1(b, latent_in, task_tok_ids, moe_hid, moe_hid_off, args);
        return;
    }
    if (args->tok_count <= 8u) {
        [b->enc setComputePipelineState:(w1_fmt == PR_EXP_MAT_Q2 ? b->k->pso_q2_moe_w1_micro : b->k->pso_q3_moe_w1_micro)];
        [b->enc setBuffer:pr_metal_buf_objc(latent_in)    offset:0 atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
        [b->enc setBytes:args length:sizeof(*args) atIndex:2];
        [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:3];
        [b->enc dispatchThreadgroups:MTLSizeMake((args->hidden_dim + 3u) / 4u, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    uint32_t ty = (args->tok_count + 31u) / 32u;
    [b->enc setComputePipelineState:(w1_fmt == PR_EXP_MAT_Q2 ? b->k->pso_q2_moe_w1_batch : b->k->pso_q3_moe_w1_batch)];
    [b->enc setBuffer:pr_metal_buf_objc(latent_in)    offset:0 atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
    [b->enc setBytes:args length:sizeof(*args) atIndex:2];
    [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:3];
    [b->enc dispatchThreadgroups:MTLSizeMake((args->hidden_dim + 63u) / 64u, ty, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void pr_enc_grouped_moe_w2_fmt(PrCmdBatch *b, PrMetalBuf *moe_hid, uint64_t moe_hid_off,
                               PrMetalBuf *task_tok_ids, PrMetalBuf *task_weights,
                               PrMetalBuf *latent_out, const PrGroupedMoeArgs *args,
                               uint32_t w1_fmt, uint32_t w2_fmt) {
    PrGroupedMoeArgs a2 = *args;
    a2.expert_gpu_addr += expert_w1_mat_bytes(w1_fmt);
    if (a2.tok_count <= 8u) {
        id<MTLComputePipelineState> pso =
            (w2_fmt == PR_EXP_MAT_Q2) ? b->k->pso_q2_moe_w2_micro :
            (w2_fmt == PR_EXP_MAT_Q3) ? b->k->pso_q3_moe_w2_micro : b->k->pso_moe_w2_micro;
        [b->enc setComputePipelineState:pso];
        [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:0];
        [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
        [b->enc setBuffer:pr_metal_buf_objc(task_weights) offset:0 atIndex:2];
        [b->enc setBytes:&a2 length:sizeof(a2) atIndex:3];
        [b->enc setBuffer:pr_metal_buf_objc(latent_out)   offset:0 atIndex:4];
        [b->enc dispatchThreadgroups:MTLSizeMake((a2.latent_dim + 3u) / 4u, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    uint32_t ty = (a2.tok_count + 31u) / 32u;
    id<MTLComputePipelineState> pso =
        (w2_fmt == PR_EXP_MAT_Q2) ? b->k->pso_q2_moe_w2_batch :
        (w2_fmt == PR_EXP_MAT_Q3) ? b->k->pso_q3_moe_w2_batch : b->k->pso_moe_w2_batch;
    [b->enc setComputePipelineState:pso];
    [b->enc setBuffer:pr_metal_buf_objc(moe_hid)      offset:(NSUInteger)moe_hid_off atIndex:0];
    [b->enc setBuffer:pr_metal_buf_objc(task_tok_ids) offset:0 atIndex:1];
    [b->enc setBuffer:pr_metal_buf_objc(task_weights) offset:0 atIndex:2];
    [b->enc setBytes:&a2 length:sizeof(a2) atIndex:3];
    [b->enc setBuffer:pr_metal_buf_objc(latent_out)   offset:0 atIndex:4];
    [b->enc dispatchThreadgroups:MTLSizeMake((a2.latent_dim + 63u) / 64u, ty, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
