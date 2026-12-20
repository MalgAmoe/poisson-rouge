#include "../include/shared_types.h"

/*
 * M1 Benchmark Kernels (Metal 4.0)
 *   - bench_read_experts_path_a: reads 10 experts via gpuAddress pointer table (Path A)
 *   - bench_read_experts_path_b: reads 10 experts linearly from 44.625 GiB placement sparse buffer (Path B)
 *   - bench_synthetic_mixer:     configurable ~0.5-1.5 ms GPU compute workload for E5 overlap
 */

kernel void bench_read_experts_path_a(
    constant PrPathADispatchArgs &args    [[buffer(0)]],
    device   PrVerifyResult      *results [[buffer(1)]],
    uint                          tg_id   [[threadgroup_position_in_grid]],
    uint                          tid     [[thread_position_in_threadgroup]],
    uint                          tg_size [[threads_per_threadgroup]]
) {
    if (tg_id >= args.num_experts) return;

    const device uint32_t *expert_words =
        reinterpret_cast<const device uint32_t *>(args.gpu_addrs[tg_id]);
    uint32_t total_words = args.expert_bytes / 4u;
    uint32_t stride = max(args.stride_words, 1u);

    uint32_t local_acc = 0u;
    for (uint32_t w = tid * stride; w < total_words; w += tg_size * stride) {
        local_acc ^= expert_words[w];
    }

    threadgroup uint32_t shared_acc[256];
    shared_acc[tid] = local_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = tg_size / 2u; s > 0u; s >>= 1u) {
        if (tid < s) shared_acc[tid] ^= shared_acc[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const device PrSynthHeader *head =
            reinterpret_cast<const device PrSynthHeader *>(args.gpu_addrs[tg_id]);
        const device PrSynthHeader *tail =
            reinterpret_cast<const device PrSynthHeader *>(
                args.gpu_addrs[tg_id] + (uint64_t)(args.expert_bytes - sizeof(PrSynthHeader)));

        PrVerifyResult r;
        r.magic_ok = (head->magic == PR_SYNTH_MAGIC) ? 1u : 0u;
        r.id_ok    = (head->expert_id == args.expert_ids[tg_id]) ? 1u : 0u;
        r.tail_ok  = (tail->magic == PR_SYNTH_MAGIC && tail->expert_id == args.expert_ids[tg_id]) ? 1u : 0u;
        r.accum    = shared_acc[0];
        results[tg_id] = r;
    }
}

kernel void bench_read_experts_path_b(
    const device uint8_t         *sparse_buf [[buffer(0)]],
    constant PrPathBDispatchArgs &args       [[buffer(1)]],
    device   PrVerifyResult      *results    [[buffer(2)]],
    uint                          tg_id      [[threadgroup_position_in_grid]],
    uint                          tid        [[thread_position_in_threadgroup]],
    uint                          tg_size    [[threads_per_threadgroup]]
) {
    if (tg_id >= args.num_experts) return;

    uint64_t base_off = (uint64_t)args.expert_ids[tg_id] * (uint64_t)args.expert_stride_bytes;
    const device uint8_t  *base_ptr = sparse_buf + base_off;
    const device uint32_t *expert_words = reinterpret_cast<const device uint32_t *>(base_ptr);

    uint32_t total_words = PR_EXPERT_BYTES / 4u;
    uint32_t stride = max(args.stride_words, 1u);

    uint32_t local_acc = 0u;
    for (uint32_t w = tid * stride; w < total_words; w += tg_size * stride) {
        local_acc ^= expert_words[w];
    }

    threadgroup uint32_t shared_acc[256];
    shared_acc[tid] = local_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = tg_size / 2u; s > 0u; s >>= 1u) {
        if (tid < s) shared_acc[tid] ^= shared_acc[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const device PrSynthHeader *head = reinterpret_cast<const device PrSynthHeader *>(base_ptr);
        const device PrSynthHeader *tail =
            reinterpret_cast<const device PrSynthHeader *>(
                base_ptr + (uint64_t)(PR_EXPERT_BYTES - sizeof(PrSynthHeader)));

        PrVerifyResult r;
        r.magic_ok = (head->magic == PR_SYNTH_MAGIC) ? 1u : 0u;
        r.id_ok    = (head->expert_id == args.expert_ids[tg_id]) ? 1u : 0u;
        r.tail_ok  = (tail->magic == PR_SYNTH_MAGIC && tail->expert_id == args.expert_ids[tg_id]) ? 1u : 0u;
        r.accum    = shared_acc[0];
        results[tg_id] = r;
    }
}

kernel void bench_synthetic_mixer(
    device float          *buf  [[buffer(0)]],
    constant PrMixerArgs  &args [[buffer(1)]],
    uint                   gid  [[thread_position_in_grid]]
) {
    if (gid >= args.num_elements) return;
    float x = buf[gid] + 0.001f * float(gid & 255u);
    float y = 1.0001f;
    for (uint32_t i = 0; i < args.inner_iters; i++) {
        x = fma(x, 0.99991f, y * 0.00013f);
        y = fma(y, 0.99997f, x * 0.00007f);
    }
    buf[gid] = x + y;
}
