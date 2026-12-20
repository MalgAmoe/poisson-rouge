/*
 * Objective-C (-fobjc-arc) compute pipeline runner for NemoChonk-Nano Metal 4 kernels.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

#include "metal_kernels.h"

struct PrMetalBuf {
    id<MTLBuffer> buf;
};

struct PrKernelCtx {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLLibrary>              lib;
    id<MTLComputePipelineState> pso_moe_w1;
    id<MTLComputePipelineState> pso_moe_w2;
    id<MTLComputePipelineState> pso_router;
    id<MTLComputePipelineState> pso_gdp;
    id<MTLComputePipelineState> pso_dsa_idx;
    id<MTLComputePipelineState> pso_sparse_mqa;
    id<MTLComputePipelineState> pso_wide_read;
    id<MTLComputePipelineState> pso_wide_write;
    id<MTLComputePipelineState> pso_bf16_mv;
    id<MTLComputePipelineState> pso_gdp_conv;
    id<MTLComputePipelineState> pso_gdp_gate;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_layernorm;
    id<MTLComputePipelineState> pso_dsa_topk;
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

PrKernelCtx *pr_kernels_init(const char *metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;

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
        k->device = dev;
        k->queue  = [dev newCommandQueue];
        k->lib    = lib;

        k->pso_moe_w1     = make_pso(dev, lib, @"mxfp4_latent_moe_w1");
        k->pso_moe_w2     = make_pso(dev, lib, @"mxfp4_latent_moe_w2_reduce");
        k->pso_router     = make_pso(dev, lib, @"moe_router_topk_sigmoid");
        k->pso_gdp        = make_pso(dev, lib, @"gdp_recurrent_step_r3");
        k->pso_dsa_idx    = make_pso(dev, lib, @"dsa_indexer_score");
        k->pso_sparse_mqa = make_pso(dev, lib, @"sparse_mqa_decode");
        k->pso_wide_read  = make_pso(dev, lib, @"wide_residual_read_norm");
        k->pso_wide_write = make_pso(dev, lib, @"wide_residual_write");
        k->pso_bf16_mv    = make_pso(dev, lib, @"bf16_matvec");
        k->pso_gdp_conv   = make_pso(dev, lib, @"gdp_conv1d_silu_l2norm");
        k->pso_gdp_gate   = make_pso(dev, lib, @"gdp_gate_decay");
        k->pso_rmsnorm    = make_pso(dev, lib, @"rmsnorm_1d");
        k->pso_layernorm  = make_pso(dev, lib, @"layernorm_bias");
        k->pso_dsa_topk   = make_pso(dev, lib, @"dsa_topk_select");

        if (!k->pso_moe_w1 || !k->pso_moe_w2 || !k->pso_router || !k->pso_gdp ||
            !k->pso_dsa_idx || !k->pso_sparse_mqa || !k->pso_wide_read || !k->pso_wide_write ||
            !k->pso_bf16_mv || !k->pso_gdp_conv || !k->pso_gdp_gate || !k->pso_rmsnorm ||
            !k->pso_layernorm || !k->pso_dsa_topk) {
            pr_kernels_destroy(k);
            return NULL;
        }
        return k;
    }
}

void pr_kernels_destroy(PrKernelCtx *k) {
    if (!k) return;
    @autoreleasepool {
        k->pso_moe_w1 = nil;
        k->pso_moe_w2 = nil;
        k->pso_router = nil;
        k->pso_gdp = nil;
        k->pso_dsa_idx = nil;
        k->pso_sparse_mqa = nil;
        k->pso_wide_read = nil;
        k->pso_wide_write = nil;
        k->pso_bf16_mv = nil;
        k->pso_gdp_conv = nil;
        k->pso_gdp_gate = nil;
        k->pso_rmsnorm = nil;
        k->pso_layernorm = nil;
        k->pso_dsa_topk = nil;
        k->lib = nil;
        k->queue = nil;
        k->device = nil;
    }
    free(k);
}

PrMetalBuf *pr_kbuf_alloc(PrKernelCtx *k, uint64_t bytes, bool is_private) {
    if (!k || bytes == 0) return NULL;
    @autoreleasepool {
        MTLResourceOptions opts = is_private ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        id<MTLBuffer> b = [k->device newBufferWithLength:(NSUInteger)bytes options:opts];
        if (!b) return NULL;
        PrMetalBuf *out = calloc(1, sizeof(PrMetalBuf));
        out->buf = b;
        return out;
    }
}

void *pr_kbuf_ptr(const PrMetalBuf *buf) {
    return (buf && buf->buf) ? buf->buf.contents : NULL;
}

uint64_t pr_kbuf_gpu_addr(const PrMetalBuf *buf) {
    return (buf && buf->buf) ? (uint64_t)buf->buf.gpuAddress : 0ULL;
}

void pr_kbuf_free(PrMetalBuf *buf) {
    if (!buf) return;
    @autoreleasepool { buf->buf = nil; }
    free(buf);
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

bool pr_krun_latent_moe(
    PrKernelCtx           *k,
    PrMetalBuf            *x_latent,
    PrMetalBuf            *hidden_scratch,
    PrMetalBuf            *latent_out,
    const PrLatentMoeArgs *args,
    PrMetalBuf *const     *resident_slabs,
    size_t                 slab_count,
    double                *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (size_t i = 0; i < slab_count; i++) {
            if (resident_slabs[i] && resident_slabs[i]->buf) {
                [enc useResource:resident_slabs[i]->buf usage:MTLResourceUsageRead];
            }
        }

        /* Pass 1: W1 + clamped ReLU^2 */
        [enc setComputePipelineState:k->pso_moe_w1];
        [enc setBuffer:x_latent->buf offset:0 atIndex:0];
        [enc setBytes:args length:sizeof(*args) atIndex:1];
        [enc setBuffer:hidden_scratch->buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((args->hidden_dim + 3) / 4, args->num_experts, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        /* Barrier between W1 write and W2 read */
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        /* Pass 2: W2 + weighted reduce across top-10 experts */
        [enc setComputePipelineState:k->pso_moe_w2];
        [enc setBuffer:hidden_scratch->buf offset:0 atIndex:0];
        [enc setBytes:args length:sizeof(*args) atIndex:1];
        [enc setBuffer:latent_out->buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((args->latent_dim + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_router_topk(
    PrKernelCtx        *k,
    PrMetalBuf         *logits,
    PrMetalBuf         *biases,
    const PrRouterArgs *args,
    PrMetalBuf         *out_ids,
    PrMetalBuf         *out_weights,
    double             *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_router];
        [enc setBuffer:logits->buf offset:0 atIndex:0];
        [enc setBuffer:biases->buf offset:0 atIndex:1];
        [enc setBytes:args length:sizeof(*args) atIndex:2];
        [enc setBuffer:out_ids->buf offset:0 atIndex:3];
        [enc setBuffer:out_weights->buf offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_gdp_step(
    PrKernelCtx         *k,
    PrMetalBuf          *state,
    PrMetalBuf          *q,
    PrMetalBuf          *kk,
    PrMetalBuf          *v,
    PrMetalBuf          *beta,
    PrMetalBuf          *decay,
    PrMetalBuf          *gate,
    PrMetalBuf          *onorm,
    const PrGdpStepArgs *args,
    PrMetalBuf          *out,
    double              *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_gdp];
        [enc setBuffer:state->buf offset:0 atIndex:0];
        [enc setBuffer:q->buf offset:0 atIndex:1];
        [enc setBuffer:kk->buf offset:0 atIndex:2];
        [enc setBuffer:v->buf offset:0 atIndex:3];
        [enc setBuffer:beta->buf offset:0 atIndex:4];
        [enc setBuffer:decay->buf offset:0 atIndex:5];
        [enc setBuffer:gate->buf offset:0 atIndex:6];
        [enc setBuffer:onorm->buf offset:0 atIndex:7];
        [enc setBytes:args length:sizeof(*args) atIndex:8];
        [enc setBuffer:out->buf offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(args->n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_dsa_indexer(
    PrKernelCtx            *k,
    PrMetalBuf             *q_idx,
    PrMetalBuf             *w_idx,
    PrMetalBuf             *k_cache,
    const PrDsaIndexerArgs *args,
    PrMetalBuf             *scores_out,
    double                 *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_dsa_idx];
        [enc setBuffer:q_idx->buf offset:0 atIndex:0];
        [enc setBuffer:w_idx->buf offset:0 atIndex:1];
        [enc setBuffer:k_cache->buf offset:0 atIndex:2];
        [enc setBytes:args length:sizeof(*args) atIndex:3];
        [enc setBuffer:scores_out->buf offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((args->seq_len + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_sparse_mqa(
    PrKernelCtx           *k,
    PrMetalBuf            *q,
    PrMetalBuf            *k_cache,
    PrMetalBuf            *v_cache,
    PrMetalBuf            *sel_idx,
    const PrSparseMqaArgs *args,
    PrMetalBuf            *out,
    double                *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_sparse_mqa];
        [enc setBuffer:q->buf offset:0 atIndex:0];
        [enc setBuffer:k_cache->buf offset:0 atIndex:1];
        [enc setBuffer:v_cache->buf offset:0 atIndex:2];
        [enc setBuffer:sel_idx->buf offset:0 atIndex:3];
        [enc setBytes:args length:sizeof(*args) atIndex:4];
        [enc setBuffer:out->buf offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(args->q_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(args->head_dim, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_wide_read_norm(
    PrKernelCtx         *k,
    PrMetalBuf          *streams,
    PrMetalBuf          *read_logit,
    PrMetalBuf          *norm_w,
    const PrWideResArgs *args,
    PrMetalBuf          *out,
    double              *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_wide_read];
        [enc setBuffer:streams->buf offset:0 atIndex:0];
        [enc setBuffer:read_logit->buf offset:0 atIndex:1];
        [enc setBuffer:norm_w->buf offset:0 atIndex:2];
        [enc setBytes:args length:sizeof(*args) atIndex:3];
        [enc setBuffer:out->buf offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_wide_write(
    PrKernelCtx         *k,
    PrMetalBuf          *streams,
    PrMetalBuf          *sublayer_out,
    PrMetalBuf          *retention_logit,
    PrMetalBuf          *write_logit,
    const PrWideResArgs *args,
    double              *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_wide_write];
        [enc setBuffer:streams->buf offset:0 atIndex:0];
        [enc setBuffer:sublayer_out->buf offset:0 atIndex:1];
        [enc setBuffer:retention_logit->buf offset:0 atIndex:2];
        [enc setBuffer:write_logit->buf offset:0 atIndex:3];
        [enc setBytes:args length:sizeof(*args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((args->dim + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_bf16_matvec(
    PrKernelCtx            *k,
    PrMetalBuf             *W_bf16,
    uint64_t                W_offset,
    PrMetalBuf             *x,
    const PrBf16MatvecArgs *args,
    PrMetalBuf             *out,
    double                 *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_bf16_mv];
        [enc setBuffer:W_bf16->buf offset:(NSUInteger)W_offset atIndex:0];
        [enc setBuffer:x->buf offset:0 atIndex:1];
        [enc setBytes:args length:sizeof(*args) atIndex:2];
        [enc setBuffer:out->buf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((args->M + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_gdp_conv_norm(
    PrKernelCtx             *k,
    PrMetalBuf              *conv_state,
    PrMetalBuf              *conv_w,
    PrMetalBuf              *x_in,
    const PrGdpConvNormArgs *args,
    PrMetalBuf              *out,
    double                  *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_gdp_conv];
        [enc setBuffer:conv_state->buf offset:0 atIndex:0];
        [enc setBuffer:conv_w->buf offset:0 atIndex:1];
        [enc setBuffer:x_in->buf offset:0 atIndex:2];
        [enc setBytes:args length:sizeof(*args) atIndex:3];
        [enc setBuffer:out->buf offset:0 atIndex:4];
        uint32_t n_heads = args->channels / args->head_dim;
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(args->head_dim, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_gdp_gate_decay(
    PrKernelCtx              *k,
    PrMetalBuf               *beta_raw,
    PrMetalBuf               *decay_raw,
    PrMetalBuf               *A_log,
    PrMetalBuf               *dt_bias,
    const PrGdpGateDecayArgs *args,
    PrMetalBuf               *beta_out,
    PrMetalBuf               *decay_out,
    double                   *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_gdp_gate];
        [enc setBuffer:beta_raw->buf offset:0 atIndex:0];
        [enc setBuffer:decay_raw->buf offset:0 atIndex:1];
        [enc setBuffer:A_log->buf offset:0 atIndex:2];
        [enc setBuffer:dt_bias->buf offset:0 atIndex:3];
        [enc setBytes:args length:sizeof(*args) atIndex:4];
        [enc setBuffer:beta_out->buf offset:0 atIndex:5];
        [enc setBuffer:decay_out->buf offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_rmsnorm_1d(
    PrKernelCtx      *k,
    PrMetalBuf       *x,
    PrMetalBuf       *weight_bf16,
    const PrNormArgs *args,
    PrMetalBuf       *out,
    double           *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_rmsnorm];
        [enc setBuffer:x->buf offset:0 atIndex:0];
        [enc setBuffer:weight_bf16->buf offset:0 atIndex:1];
        [enc setBytes:args length:sizeof(*args) atIndex:2];
        [enc setBuffer:out->buf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_layernorm_bias(
    PrKernelCtx      *k,
    PrMetalBuf       *x,
    PrMetalBuf       *weight_bf16,
    PrMetalBuf       *bias_bf16,
    const PrNormArgs *args,
    PrMetalBuf       *out,
    double           *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_layernorm];
        [enc setBuffer:x->buf offset:0 atIndex:0];
        [enc setBuffer:weight_bf16->buf offset:0 atIndex:1];
        [enc setBuffer:bias_bf16->buf offset:0 atIndex:2];
        [enc setBytes:args length:sizeof(*args) atIndex:3];
        [enc setBuffer:out->buf offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}

bool pr_krun_dsa_topk(
    PrKernelCtx      *k,
    PrMetalBuf       *scores,
    const PrTopkArgs *args,
    PrMetalBuf       *sel_idx,
    double           *out_gpu_ms
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [k->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:k->pso_dsa_topk];
        [enc setBuffer:scores->buf offset:0 atIndex:0];
        [enc setBytes:args length:sizeof(*args) atIndex:1];
        [enc setBuffer:sel_idx->buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return commit_and_time(cb, out_gpu_ms);
    }
}
