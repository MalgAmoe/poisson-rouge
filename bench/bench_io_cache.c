/*
 * Poisson Rouge — M1 Memory & I/O Benchmark Harness (Experiments E1–E5)
 *
 * Subcommands:
 *   create <path> [num_experts]   Create synthetic experts.bin (real NVMe blocks + head/tail sentinels)
 *   e1     <path>                 NVMe I/O: F_NOCACHE pread (1/4/8 threads) vs MTLIOCommandQueue
 *   e2     <path>                 Path A (Mach VM Shared slabs) vs Path B (Metal 4 Placement Sparse 16K/64K)
 *   e3     [num_tokens]           Eviction: LRU vs Clock-LFU (Zipfian) + Prefill Ring Isolation check
 *   e4     <path>                 Memory pressure shrink/regrow: Hard Release vs Lazy Volatile + phys_footprint
 *   e5     <path>                 Shortcut-MoE overlap: Sequential vs Overlapped (MTLIO || GPU mixer)
 *   all    <path>                 Run E1 through E5 in sequence
 */

#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cache.h"
#include "metal_backend.h"
#include "shared_types.h"
#include "vm_slab.h"

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) / 1e6;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static uint32_t file_expert_count(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    uint64_t n = (uint64_t)st.st_size / PR_EXPERT_BYTES;
    if (n > PR_TOTAL_EXPERTS) n = PR_TOTAL_EXPERTS;
    return (uint32_t)n;
}

/* ---------- Synthetic experts.bin generator ---------- */

static int cmd_create(const char *path, uint32_t num_experts) {
    if (num_experts == 0 || num_experts > PR_TOTAL_EXPERTS) {
        num_experts = 2048; /* 6.375 GiB default — fast to create, real NVMe */
    }
    double gib = ((double)num_experts * (double)PR_EXPERT_BYTES) / (1024.0 * 1024.0 * 1024.0);
    printf("[create] Writing %u experts (%.3f GiB, %u B each) to %s...\n",
           num_experts, gib, PR_EXPERT_BYTES, path);

    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        fprintf(stderr, "[create] open failed: %s\n", strerror(errno));
        return 1;
    }
    fcntl(fd, F_NOCACHE, 1);

    uint8_t *buf = malloc(PR_EXPERT_BYTES);
    if (!buf) {
        close(fd);
        return 1;
    }
    /* Fill body with non-zero pattern so APFS allocates real SSD blocks (no sparse zero holes) */
    for (uint32_t i = 0; i < PR_EXPERT_BYTES; i += 4) {
        uint32_t v = 0xA55A0000u ^ (i * 2654435761u);
        memcpy(buf + i, &v, 4);
    }

    double t0 = now_ms();
    for (uint32_t eid = 0; eid < num_experts; eid++) {
        PrSynthHeader hdr = {
            .magic        = PR_SYNTH_MAGIC,
            .expert_id    = eid,
            .layer_id     = eid / PR_EXPERTS_PER_LAYER,
            .checksum_xor = PR_SYNTH_MAGIC ^ eid,
        };
        memcpy(buf, &hdr, sizeof(hdr));
        memcpy(buf + PR_EXPERT_BYTES - sizeof(hdr), &hdr, sizeof(hdr));

        size_t rem = PR_EXPERT_BYTES;
        uint8_t *p = buf;
        while (rem > 0) {
            ssize_t n = write(fd, p, rem);
            if (n < 0) {
                if (errno == EINTR) continue;
                fprintf(stderr, "[create] write error: %s\n", strerror(errno));
                free(buf);
                close(fd);
                return 1;
            }
            p += (size_t)n;
            rem -= (size_t)n;
        }
        if ((eid + 1) % 256 == 0 || eid + 1 == num_experts) {
            double dt = (now_ms() - t0) / 1000.0;
            double gb = ((double)(eid + 1) * PR_EXPERT_BYTES) / 1e9;
            printf("\r[create] %u / %u experts (%.2f GB in %.2fs, %.2f GB/s)",
                   eid + 1, num_experts, gb, dt, gb / (dt > 0 ? dt : 1e-6));
            fflush(stdout);
        }
    }
    printf("\n");
    fsync(fd);
    free(buf);
    close(fd);
    return 0;
}

/* ---------- Experiment E1: NVMe I/O Path & Alignment ---------- */

static void run_e1_pread(const char *path, uint32_t num_experts, uint32_t threads, uint32_t batches) {
    PrPreadPool *pool = pr_pread_pool_open(path, threads, true);
    if (!pool) return;

    PrVmSlab dst;
    pr_vm_slab_alloc(&dst, PR_ACTIVE_EXPERTS_PER_TOK * PR_EXPERT_BYTES, PR_VM_ALLOC_VM_ALLOCATE);

    uint64_t rng = 0x123456789ABCDEF0ULL ^ threads;
    double *lats = calloc(batches, sizeof(double));
    uint64_t verify_err = 0;

    double t_all0 = now_ms();
    for (uint32_t b = 0; b < batches; b++) {
        PrPreadReq reqs[PR_ACTIVE_EXPERTS_PER_TOK];
        uint32_t eids[PR_ACTIVE_EXPERTS_PER_TOK];
        for (uint32_t i = 0; i < PR_ACTIVE_EXPERTS_PER_TOK; i++) {
            uint32_t eid = (uint32_t)(xorshift64(&rng) % num_experts);
            eids[i] = eid;
            reqs[i].dst = (uint8_t *)dst.ptr + (uint64_t)i * PR_EXPERT_BYTES;
            reqs[i].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
            reqs[i].size = PR_EXPERT_BYTES;
        }
        double t0 = now_ms();
        bool ok = pr_pread_pool_exec(pool, reqs, PR_ACTIVE_EXPERTS_PER_TOK);
        lats[b] = now_ms() - t0;
        if (!ok) { verify_err++; continue; }
        for (uint32_t i = 0; i < PR_ACTIVE_EXPERTS_PER_TOK; i++) {
            const PrSynthHeader *h = (const PrSynthHeader *)reqs[i].dst;
            if (h->magic != PR_SYNTH_MAGIC || h->expert_id != eids[i]) verify_err++;
        }
    }
    double total_ms = now_ms() - t_all0;
    qsort(lats, batches, sizeof(double), cmp_double);
    double total_gb = ((double)batches * PR_ACTIVE_EXPERTS_PER_TOK * PR_EXPERT_BYTES) / 1e9;

    printf("  F_NOCACHE pread (%u thr) : %5.2f GB/s | p50=%5.2f ms  p95=%5.2f ms  p99=%5.2f ms | err=%llu\n",
           threads, total_gb / (total_ms / 1000.0),
           lats[batches / 2], lats[(size_t)(batches * 0.95)], lats[(size_t)(batches * 0.99)],
           (unsigned long long)verify_err);

    free(lats);
    pr_vm_slab_free(&dst);
    pr_pread_pool_close(pool);
}

static void run_e1_mtlio(PrMetalCtx *mctx, const char *path, uint32_t num_experts,
                         PrIOPriority prio, const char *prio_name,
                         bool dst_private, uint64_t scratch_cap, uint32_t batches) {
    PrMetalIO *io = pr_metal_io_open(mctx, path, prio, true, scratch_cap);
    if (!io) return;

    PrMetalBuf *dst = pr_metal_alloc_buffer(mctx, PR_ACTIVE_EXPERTS_PER_TOK * PR_EXPERT_BYTES, dst_private);
    uint64_t rng = 0x123456789ABCDEF0ULL ^ (uint64_t)prio ^ (dst_private ? 0x99 : 0);
    double *lats = calloc(batches, sizeof(double));
    uint64_t verify_err = 0;

    double t_all0 = now_ms();
    for (uint32_t b = 0; b < batches; b++) {
        PrIOReadReq reqs[PR_ACTIVE_EXPERTS_PER_TOK];
        uint32_t eids[PR_ACTIVE_EXPERTS_PER_TOK];
        for (uint32_t i = 0; i < PR_ACTIVE_EXPERTS_PER_TOK; i++) {
            uint32_t eid = (uint32_t)(xorshift64(&rng) % num_experts);
            eids[i] = eid;
            reqs[i].dst_buf = dst;
            reqs[i].dst_offset = (uint64_t)i * PR_EXPERT_BYTES;
            reqs[i].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
            reqs[i].size = PR_EXPERT_BYTES;
        }
        double t0 = now_ms();
        bool ok = pr_metal_io_load_batch(io, reqs, PR_ACTIVE_EXPERTS_PER_TOK, NULL, 0, NULL, 0, true);
        lats[b] = now_ms() - t0;
        if (!ok) { verify_err++; continue; }
        if (!dst_private) {
            uint8_t *base = (uint8_t *)pr_metal_buf_contents(dst);
            for (uint32_t i = 0; i < PR_ACTIVE_EXPERTS_PER_TOK; i++) {
                const PrSynthHeader *h = (const PrSynthHeader *)(base + (uint64_t)i * PR_EXPERT_BYTES);
                if (h->magic != PR_SYNTH_MAGIC || h->expert_id != eids[i]) verify_err++;
            }
        }
    }
    double total_ms = now_ms() - t_all0;
    qsort(lats, batches, sizeof(double), cmp_double);
    double total_gb = ((double)batches * PR_ACTIVE_EXPERTS_PER_TOK * PR_EXPERT_BYTES) / 1e9;
    PrIOScratchStats ss;
    pr_metal_io_get_scratch_stats(io, &ss);

    printf("  MTLIO %-6s (%-7s)  : %5.2f GB/s | p50=%5.2f ms  p95=%5.2f ms  p99=%5.2f ms | scratch_peak=%.1f MiB | err=%llu\n",
           prio_name, dst_private ? "Private" : "Shared",
           total_gb / (total_ms / 1000.0),
           lats[batches / 2], lats[(size_t)(batches * 0.95)], lats[(size_t)(batches * 0.99)],
           (double)ss.scratch_peak_bytes / (1024.0 * 1024.0),
           (unsigned long long)verify_err);

    free(lats);
    pr_metal_buf_destroy(dst);
    pr_metal_io_close(io);
}

static void run_e1(PrMetalCtx *mctx, const char *path) {
    uint32_t n = file_expert_count(path);
    if (n < 64) { fprintf(stderr, "[e1] invalid experts file '%s'\n", path); return; }
    uint32_t batches = 60; /* 60 layers × 10 experts × 3.1875 MiB = 1.91 GiB read per row */
    printf("\n=== E1: NVMe I/O Benchmark (10 experts/batch × %u batches = %.2f GB random reads, %u-expert file) ===\n",
           batches, (double)batches * 10 * PR_EXPERT_BYTES / 1e9, n);
    run_e1_pread(path, n, 1, batches);
    run_e1_pread(path, n, 4, batches);
    run_e1_pread(path, n, 8, batches);
    run_e1_mtlio(mctx, path, n, PR_IO_PRIO_NORMAL, "Normal", false, 64ULL << 20, batches);
    run_e1_mtlio(mctx, path, n, PR_IO_PRIO_NORMAL, "Normal", true,  64ULL << 20, batches);
    run_e1_mtlio(mctx, path, n, PR_IO_PRIO_LOW,    "Low",    true,  64ULL << 20, batches);
}

/* ---------- Experiment E2: Path A vs Path B End-to-End (IO + Remap + GPU Verify) ---------- */

static void run_e2_variant(PrMetalCtx *mctx, const char *path, uint32_t file_n,
                           const char *label, PrCacheBackendKind backend,
                           PrSparsePageSize page_size, bool use_mtlio_a) {
    PrProcMemStats mem_before, mem_after;
    pr_proc_mem_stats(&mem_before);

    PrCacheConfig cfg = {
        .backend              = backend,
        .evict_policy         = PR_EVICT_CLOCK_LFU,
        .shrink_mode          = PR_SHRINK_HARD_RELEASE,
        .sparse_page_size     = page_size,
        .initial_chunks       = 4, /* 4 × 255 MiB = 1.02 GiB (320 expert slots) */
        .max_chunks           = 4,
        .min_chunks           = 1,
        .age_interval_tokens  = 256,
        .use_mtlio_for_path_a = use_mtlio_a,
        .pread_threads        = 4,
        .io_scratch_cap_bytes = 64ULL << 20,
        .io_priority          = PR_IO_PRIO_NORMAL,
        .experts_path         = path,
    };
    PrExpertCache *cache = pr_cache_create(mctx, &cfg);
    if (!cache) {
        printf("  %-34s : FAILED to create cache\n", label);
        return;
    }

    /* Warmup + test across 60 layers (600 expert accesses over working set of 400 -> forces evictions/remaps!) */
    uint32_t ws = (file_n < 500) ? file_n : 500;
    uint64_t rng = 0xCAFEBABE12345678ULL;
    double gpu_ms_total = 0.0;
    uint64_t gpu_err = 0;
    uint32_t iters = 60;

    double t_all0 = now_ms();
    for (uint32_t it = 0; it < iters; it++) {
        uint32_t eids[PR_ACTIVE_EXPERTS_PER_TOK];
        /* Pick 10 distinct experts in [0, ws) */
        for (uint32_t i = 0; i < PR_ACTIVE_EXPERTS_PER_TOK; i++) {
            uint32_t cand;
            bool dup;
            do {
                cand = (uint32_t)(xorshift64(&rng) % ws);
                dup = false;
                for (uint32_t j = 0; j < i; j++) if (eids[j] == cand) { dup = true; break; }
            } while (dup);
            eids[i] = cand;
        }

        PrLayerAcquire acq;
        if (!pr_cache_acquire_layer(cache, eids, PR_ACTIVE_EXPERTS_PER_TOK, false, &acq)) {
            fprintf(stderr, "[e2] acquire failed on %s iter %u\n", label, it);
            break;
        }

        PrVerifyResult res[PR_ACTIVE_EXPERTS_PER_TOK];
        double gpu_ms = 0.0;
        bool ok = false;
        if (backend == PR_BACKEND_PATH_A) {
            PrPathADispatchArgs args = {0};
            args.num_experts = acq.count;
            args.expert_bytes = PR_EXPERT_BYTES;
            args.stride_words = 1; /* Full bandwidth sweep of all 31.875 MiB! */
            for (uint32_t i = 0; i < acq.count; i++) {
                args.gpu_addrs[i] = acq.gpu_addrs[i];
                args.expert_ids[i] = acq.expert_ids[i];
            }
            ok = pr_metal_dispatch_verify_path_a(mctx, &args, acq.chunks, acq.unique_chunk_count,
                                                 NULL, 0, res, &gpu_ms);
        } else {
            PrPathBDispatchArgs args = {0};
            args.num_experts = acq.count;
            args.expert_stride_bytes = PR_EXPERT_BYTES;
            args.stride_words = 1; /* Full bandwidth sweep of all 31.875 MiB! */
            for (uint32_t i = 0; i < acq.count; i++) {
                args.expert_ids[i] = acq.expert_ids[i];
            }
            ok = pr_metal_dispatch_verify_path_b(mctx, pr_cache_sparse_buffer(cache), &args,
                                                 acq.heaps, acq.unique_heap_count,
                                                 NULL, 0, res, &gpu_ms);
        }
        gpu_ms_total += gpu_ms;
        if (!ok) {
            gpu_err++;
        } else {
            for (uint32_t i = 0; i < acq.count; i++) {
                if (!res[i].magic_ok || !res[i].id_ok || !res[i].tail_ok) gpu_err++;
            }
        }
        pr_cache_release_layer(cache, &acq);
    }
    double total_ms = now_ms() - t_all0;
    pr_proc_mem_stats(&mem_after);

    PrCacheStats st;
    pr_cache_get_stats(cache, &st);
    double gpu_bw_gbs = ((double)iters * 10.0 * PR_EXPERT_BYTES / 1e9) / (gpu_ms_total / 1000.0);
    double delta_phys_mib = (double)((int64_t)mem_after.phys_footprint - (int64_t)mem_before.phys_footprint) / (1024.0 * 1024.0);

    printf("  %-34s | wall=%6.1fms | io=%5.1fms | remap=%5.2fms | gpu=%5.1fms (%5.1f GB/s) | hit=%.1f%% | dPhys=%6.0f MiB | err=%llu\n",
           label, total_ms, st.io_ms_total, st.sparse_remap_ms_total,
           gpu_ms_total, gpu_bw_gbs,
           100.0 * (double)st.hits / (double)(st.total_lookups ? st.total_lookups : 1),
           delta_phys_mib, (unsigned long long)gpu_err);

    pr_cache_destroy(cache);
}

static void run_e2(PrMetalCtx *mctx, const char *path) {
    uint32_t n = file_expert_count(path);
    if (n < 64) { fprintf(stderr, "[e2] invalid experts file '%s'\n", path); return; }
    printf("\n=== E2: Path A (Mach VM Shared) vs Path B (Metal 4 44.625 GiB Placement Sparse) ===\n");
    printf("  (4 chunks = 320 slots = 1.02 GiB, 60 layers × 10 experts, full 31.9 MiB GPU sweep + sentinel check)\n");
    run_e2_variant(mctx, path, n, "Path A (Mach VM + pread 4T)",     PR_BACKEND_PATH_A, PR_SPARSE_16K, false);
    run_e2_variant(mctx, path, n, "Path A (Mach VM + MTLIO)",        PR_BACKEND_PATH_A, PR_SPARSE_16K, true);
    run_e2_variant(mctx, path, n, "Path B (Metal4 Sparse 16K)",      PR_BACKEND_PATH_B, PR_SPARSE_16K, true);
    run_e2_variant(mctx, path, n, "Path B (Metal4 Sparse 64K)",      PR_BACKEND_PATH_B, PR_SPARSE_64K, true);
}

/* ---------- Experiment E3: Eviction Policy (LRU vs Clock-LFU) + Prefill Isolation ---------- */

static void build_zipf_cdf(double *cdf, uint32_t n, double alpha) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        sum += 1.0 / pow((double)(i + 1), alpha);
        cdf[i] = sum;
    }
    for (uint32_t i = 0; i < n; i++) cdf[i] /= sum;
}

static uint32_t sample_zipf(const double *cdf, uint32_t n, uint64_t *rng) {
    double u = (double)(xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0);
    uint32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (cdf[mid] < u) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static void run_e3_policy(PrMetalCtx *mctx, const char *label, PrEvictPolicy policy,
                          double alpha, uint32_t chunks, uint32_t tokens) {
    /* Metadata-only run (experts_path = NULL -> zero disk I/O, tests exact hit rate) */
    PrCacheConfig cfg = {
        .backend             = PR_BACKEND_PATH_A,
        .evict_policy        = policy,
        .shrink_mode         = PR_SHRINK_HARD_RELEASE,
        .initial_chunks      = chunks,
        .max_chunks          = chunks,
        .min_chunks          = 1,
        .age_interval_tokens = 256,
        .experts_path        = NULL,
    };
    /* Note: for fast pure-policy simulation without allocating 17 GiB, we scale chunks to 10 (800 slots)
     * across 4 layers (2048 experts -> 39% capacity, matching 5300/14336 = 37% on full 32 GiB Mac!). */
    PrExpertCache *cache = pr_cache_create(mctx, &cfg);
    if (!cache) return;

    double cdf[PR_EXPERTS_PER_LAYER];
    build_zipf_cdf(cdf, PR_EXPERTS_PER_LAYER, alpha);
    uint64_t rng = 0xDEADBEEF42424242ULL;
    const uint32_t sim_layers = 4; /* 4 × 512 = 2048 experts, 10 chunks = 800 slots = 39.1% capacity */

    /* Warmup 100 tokens */
    for (uint32_t t = 0; t < 100; t++) {
        for (uint32_t l = 0; l < sim_layers; l++) {
            uint32_t eids[PR_ACTIVE_EXPERTS_PER_TOK];
            for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
                uint32_t cand;
                bool dup;
                do {
                    cand = l * PR_EXPERTS_PER_LAYER + sample_zipf(cdf, PR_EXPERTS_PER_LAYER, &rng);
                    dup = false;
                    for (uint32_t j = 0; j < k; j++) if (eids[j] == cand) { dup = true; break; }
                } while (dup);
                eids[k] = cand;
            }
            PrLayerAcquire acq;
            pr_cache_acquire_layer(cache, eids, PR_ACTIVE_EXPERTS_PER_TOK, false, &acq);
            pr_cache_release_layer(cache, &acq);
        }
        pr_cache_on_token_done(cache);
    }

    pr_cache_reset_stats(cache);
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t l = 0; l < sim_layers; l++) {
            uint32_t eids[PR_ACTIVE_EXPERTS_PER_TOK];
            for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
                uint32_t cand;
                bool dup;
                do {
                    cand = l * PR_EXPERTS_PER_LAYER + sample_zipf(cdf, PR_EXPERTS_PER_LAYER, &rng);
                    dup = false;
                    for (uint32_t j = 0; j < k; j++) if (eids[j] == cand) { dup = true; break; }
                } while (dup);
                eids[k] = cand;
            }
            PrLayerAcquire acq;
            pr_cache_acquire_layer(cache, eids, PR_ACTIVE_EXPERTS_PER_TOK, false, &acq);
            pr_cache_release_layer(cache, &acq);
        }
        pr_cache_on_token_done(cache);
    }
    PrCacheStats st;
    pr_cache_get_stats(cache, &st);

    /* Simulate a 64-expert prefill scan through the isolated prefill ring (verifies 0 Tier-2 evictions) */
    uint32_t prefill_ids[64];
    for (uint32_t i = 0; i < 64; i++) prefill_ids[i] = i;
    uint32_t res_before = pr_cache_resident_experts(cache);
    pr_cache_stream_prefill_batch(cache, prefill_ids, 64);
    uint32_t res_after = pr_cache_resident_experts(cache);

    printf("  %-18s (Zipf a=%.2f, 39%% cap) | hit=%5.2f%% | evictions=%6llu | prefill_evicted=%u\n",
           label, alpha,
           100.0 * (double)st.hits / (double)st.total_lookups,
           (unsigned long long)st.evictions,
           (res_before > res_after) ? (res_before - res_after) : 0u);

    pr_cache_destroy(cache);
}

static int run_e3(PrMetalCtx *mctx, const char *path) {
    printf("\n=== E3: Eviction Policy (LRU vs Clock-LFU Aging) + Real-I/O Prefill Ring Isolation ===\n");
    printf("  (Scaled 39%% cache capacity = 800/2048 experts, matching ~17 GiB / 44.6 GiB on M5)\n");
    double alphas[] = {0.85, 1.05, 1.25};
    for (int i = 0; i < 3; i++) {
        run_e3_policy(mctx, "LRU",       PR_EVICT_LRU,       alphas[i], 10, 400);
        run_e3_policy(mctx, "Clock-LFU", PR_EVICT_CLOCK_LFU, alphas[i], 10, 400);
    }
    if (!path) return 0;

    /* Real-I/O 64-expert prefill ring isolation regression test (exercises >20 batch size with MTLIO!) */
    uint32_t n = file_expert_count(path);
    if (n < 80) return 0;
    PrCacheConfig cfg = {
        .backend              = PR_BACKEND_PATH_A,
        .evict_policy         = PR_EVICT_CLOCK_LFU,
        .shrink_mode          = PR_SHRINK_HARD_RELEASE,
        .initial_chunks       = 1,
        .max_chunks           = 1,
        .min_chunks           = 1,
        .io_priority          = PR_IO_PRIO_NORMAL,
        .use_mtlio_for_path_a = true,
        .experts_path         = path,
    };
    PrExpertCache *cache = pr_cache_create(mctx, &cfg);
    if (!cache) return 1;

    /* Warm Tier 2 with 10 experts */
    uint32_t warm_ids[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    PrLayerAcquire acq;
    bool ok = pr_cache_acquire_layer(cache, warm_ids, 10, false, &acq);
    if (ok) pr_cache_release_layer(cache, &acq);

    uint32_t prefill_ids[64];
    for (uint32_t i = 0; i < 64; i++) prefill_ids[i] = 16u + i;
    uint32_t res_before = pr_cache_resident_experts(cache);
    PrCacheStats st0, st1;
    pr_cache_get_stats(cache, &st0);
    ok = ok && pr_cache_stream_prefill_batch(cache, prefill_ids, 64);
    uint32_t res_after = pr_cache_resident_experts(cache);
    pr_cache_get_stats(cache, &st1);
    pr_cache_destroy(cache);

    uint64_t ev = st1.evictions - st0.evictions;
    bool pass = ok && (res_after == res_before) && (ev == 0);
    printf("  [%s] Real-I/O 64-expert prefill stream | resident=%u->%u | Tier-2 evictions=%llu\n",
           pass ? "PASS" : "FAIL", res_before, res_after, (unsigned long long)ev);
    return pass ? 0 : 1;
}

/* ---------- Experiment E4: Memory Pressure Reclamation (Hard Release vs Volatile) ---------- */

static void run_e4_variant(PrMetalCtx *mctx, const char *path, uint32_t file_n,
                           const char *label, PrCacheBackendKind backend, PrShrinkMode mode) {
    PrProcMemStats m0, m_warm, m_warn, m_crit, m_regrow;
    pr_proc_mem_stats(&m0);

    PrCacheConfig cfg = {
        .backend              = backend,
        .evict_policy         = PR_EVICT_CLOCK_LFU,
        .shrink_mode          = mode,
        .sparse_page_size     = PR_SPARSE_64K,
        .initial_chunks       = 8, /* 8 × 255 MiB = 2.04 GiB */
        .max_chunks           = 8,
        .min_chunks           = 1,
        .use_mtlio_for_path_a = false,
        .pread_threads        = 4,
        .io_scratch_cap_bytes = 64ULL << 20,
        .io_priority          = PR_IO_PRIO_NORMAL,
        .experts_path         = path,
    };
    PrExpertCache *cache = pr_cache_create(mctx, &cfg);
    if (!cache) return;

    /* Populate all 8 chunks (640 experts) so physical pages are actually dirtied/backed! */
    uint32_t to_fill = (file_n < 640) ? file_n : 640;
    for (uint32_t e = 0; e + 10 <= to_fill; e += 10) {
        uint32_t eids[10];
        for (uint32_t k = 0; k < 10; k++) eids[k] = e + k;
        PrLayerAcquire acq;
        pr_cache_acquire_layer(cache, eids, 10, false, &acq);
        pr_cache_release_layer(cache, &acq);
    }
    /* Touch first 40 experts extra times so they become "hot" for Path A salvage */
    for (int rep = 0; rep < 5; rep++) {
        for (uint32_t e = 0; e < 40; e += 10) {
            uint32_t eids[10];
            for (uint32_t k = 0; k < 10; k++) eids[k] = e + k;
            PrLayerAcquire acq;
            pr_cache_acquire_layer(cache, eids, 10, false, &acq);
            pr_cache_release_layer(cache, &acq);
        }
    }
    pr_proc_mem_stats(&m_warm);

    double t_w0 = now_ms();
    pr_cache_handle_pressure(cache, PR_PRESSURE_WARN);
    double warn_ms = now_ms() - t_w0;
    uint32_t chunks_warn = pr_cache_live_chunks(cache);
    pr_proc_mem_stats(&m_warn);

    double t_c0 = now_ms();
    pr_cache_handle_pressure(cache, PR_PRESSURE_CRITICAL);
    double crit_ms = now_ms() - t_c0;
    uint32_t chunks_crit = pr_cache_live_chunks(cache);
    pr_proc_mem_stats(&m_crit);

    double t_g0 = now_ms();
    while (pr_cache_live_chunks(cache) < 4) {
        if (!pr_cache_try_grow_chunk(cache)) break;
    }
    double regrow_ms = now_ms() - t_g0;
    pr_proc_mem_stats(&m_regrow);

    PrCacheStats st;
    pr_cache_get_stats(cache, &st);
    double mib = 1024.0 * 1024.0;
    printf("  %-34s | base=%.0f warm=%.0f warn(%uch)=%.0f(%.1fms) crit(%uch)=%.0f(%.1fms) regrow(4ch)=%.0f(%.1fms) | salvage=%llu\n",
           label,
           m0.phys_footprint / mib,
           m_warm.phys_footprint / mib,
           chunks_warn, m_warn.phys_footprint / mib, warn_ms,
           chunks_crit, m_crit.phys_footprint / mib, crit_ms,
           m_regrow.phys_footprint / mib, regrow_ms,
           (unsigned long long)st.salvaged_slots);

    pr_cache_destroy(cache);
}

static void run_e4(PrMetalCtx *mctx, const char *path) {
    uint32_t n = file_expert_count(path);
    if (n < 64) { fprintf(stderr, "[e4] invalid experts file '%s'\n", path); return; }
    printf("\n=== E4: Memory-Pressure Reclamation (phys_footprint in MiB, 8 chunks = 2.04 GiB -> WARN -> CRITICAL -> Regrow) ===\n");
    run_e4_variant(mctx, path, n, "Path A + Hard Release",  PR_BACKEND_PATH_A, PR_SHRINK_HARD_RELEASE);
    run_e4_variant(mctx, path, n, "Path A + Lazy Volatile", PR_BACKEND_PATH_A, PR_SHRINK_VOLATILE);
    run_e4_variant(mctx, path, n, "Path B + Hard Release",  PR_BACKEND_PATH_B, PR_SHRINK_HARD_RELEASE);
    run_e4_variant(mctx, path, n, "Path B + Lazy Volatile", PR_BACKEND_PATH_B, PR_SHRINK_VOLATILE);
}

/* ---------- Experiment E5: Shortcut-MoE Overlap (MTLIO || GPU Mixer Compute) ---------- */

static void run_e5(PrMetalCtx *mctx, const char *path) {
    uint32_t n = file_expert_count(path);
    if (n < 64) { fprintf(stderr, "[e5] invalid experts file '%s'\n", path); return; }

    printf("\n=== E5: Shortcut-MoE Compute/IO Overlap (3 missing experts = 9.56 MiB NVMe || ~1.2 ms GPU mixer) ===\n");

    PrMetalBuf *mixer_buf = pr_metal_alloc_buffer(mctx, 262144 * sizeof(float), true);
    /* Calibrate mixer kernel to ~1.2 ms on M5 */
    uint32_t inner_iters = 200;
    double mixer_ms = 0.0;
    for (int tries = 0; tries < 6; tries++) {
        pr_metal_dispatch_mixer_async(mctx, mixer_buf, 262144, inner_iters, NULL, 0, true, &mixer_ms);
        if (mixer_ms > 0.05 && (mixer_ms < 0.9 || mixer_ms > 1.6)) {
            inner_iters = (uint32_t)((double)inner_iters * (1.2 / mixer_ms));
            if (inner_iters < 10) inner_iters = 10;
        } else {
            break;
        }
    }
    printf("  Calibrated synthetic GDP+Shared mixer: %.2f ms (inner_iters=%u)\n", mixer_ms, inner_iters);

    PrMetalIO *io = pr_metal_io_open(mctx, path, PR_IO_PRIO_NORMAL, true, 64ULL << 20);
    PrMetalBuf *dst = pr_metal_alloc_buffer(mctx, 3 * PR_EXPERT_BYTES, true);
    PrMetalEvent *ev_io = pr_metal_event_create(mctx);
    PrMetalEvent *ev_gpu = pr_metal_event_create(mctx);

    const int iters = 56; /* 2 full tokens × 28 MoE layers */
    uint64_t rng = 0x55AA1234567890ULL;

    /* 1. Sequential: GPU mixer THEN NVMe read (disjoint random offsets from Overlapped) */
    double t_seq0 = now_ms();
    for (int it = 0; it < iters; it++) {
        pr_metal_dispatch_mixer_async(mctx, mixer_buf, 262144, inner_iters, NULL, 0, true, NULL);
        PrIOReadReq reqs[3];
        for (int k = 0; k < 3; k++) {
            uint32_t eid = (uint32_t)(xorshift64(&rng) % (n / 2));
            reqs[k].dst_buf = dst;
            reqs[k].dst_offset = (uint64_t)k * PR_EXPERT_BYTES;
            reqs[k].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
            reqs[k].size = PR_EXPERT_BYTES;
        }
        pr_metal_io_load_batch(io, reqs, 3, NULL, 0, NULL, 0, true);
    }
    double seq_ms = (now_ms() - t_seq0) / iters;

    /* 2. Overlapped: enqueue async NVMe read FIRST (pre-mixer shortcut router), THEN run GPU mixer concurrently!
     * Uses the upper half of the file [n/2, n) so SSD/controller cache from Sequential cannot skew results. */
    double t_ov0 = now_ms();
    for (int it = 0; it < iters; it++) {
        PrIOReadReq reqs[3];
        for (int k = 0; k < 3; k++) {
            uint32_t eid = (n / 2) + (uint32_t)(xorshift64(&rng) % (n / 2));
            reqs[k].dst_buf = dst;
            reqs[k].dst_offset = (uint64_t)k * PR_EXPERT_BYTES;
            reqs[k].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
            reqs[k].size = PR_EXPERT_BYTES;
        }
        uint64_t v_io = pr_metal_event_next_value(ev_io);
        uint64_t v_gpu = pr_metal_event_next_value(ev_gpu);
        pr_metal_io_load_batch(io, reqs, 3, NULL, 0, ev_io, v_io, false);
        pr_metal_dispatch_mixer_async(mctx, mixer_buf, 262144, inner_iters, ev_gpu, v_gpu, false, NULL);
        pr_metal_event_wait_cpu(ev_io, v_io, 5000);
        pr_metal_event_wait_cpu(ev_gpu, v_gpu, 5000);
    }
    double ov_ms = (now_ms() - t_ov0) / iters;

    printf("  Sequential (Mixer -> NVMe) : %.2f ms/layer (%.1f ms/28-layer token)\n", seq_ms, seq_ms * 28.0);
    printf("  Overlapped (NVMe || Mixer) : %.2f ms/layer (%.1f ms/28-layer token) | saved=%.2f ms/layer (%.1f%% speedup)\n",
           ov_ms, ov_ms * 28.0, seq_ms - ov_ms, 100.0 * (seq_ms - ov_ms) / seq_ms);

    pr_metal_event_destroy(ev_gpu);
    pr_metal_event_destroy(ev_io);
    pr_metal_buf_destroy(dst);
    pr_metal_io_close(io);
    pr_metal_buf_destroy(mixer_buf);
}

/* ---------- Experiment E6: Concurrent MTLIO Per-Ring-Half Event Race Regression Test ---------- */

static int run_e6_mtlio_race(PrMetalCtx *mctx, const char *path) {
    uint32_t n = file_expert_count(path);
    if (n < 97) {
        fprintf(stderr, "E6 requires at least 97 experts in %s (got %u)\n", path, n);
        return 1;
    }
    printf("\n=== E6: Concurrent MTLIO Ring-Half Event Race Regression (48-exp half0 vs 1-exp half1) ===\n");
    PrCacheConfig cfg = {
        .backend              = PR_BACKEND_PATH_A,
        .evict_policy         = PR_EVICT_CLOCK_LFU,
        .shrink_mode          = PR_SHRINK_HARD_RELEASE,
        .initial_chunks       = 1,
        .max_chunks           = 1,
        .min_chunks           = 1,
        .io_priority          = PR_IO_PRIO_NORMAL,
        .use_mtlio_for_path_a = true,
        .experts_path         = path,
    };
    PrExpertCache *cache = pr_cache_create(mctx, &cfg);
    if (!cache) return 1;

    uint64_t total_errs = 0;
    const int iters = 8;
    for (int it = 0; it < iters; it++) {
        /* Alternate disjoint 48-expert sets in half 0 so any stale buffer immediately fails sentinel check! */
        uint32_t base0 = (it & 1) ? 48u : 0u;
        uint32_t eids0[PR_PREFILL_RING_HALF];
        for (uint32_t k = 0; k < PR_PREFILL_RING_HALF; k++) eids0[k] = base0 + k;
        uint32_t eid1 = 96u;

        uint64_t addrs0[PR_PREFILL_RING_HALF], addrs1[1];
        uint64_t sig0 = 0, sig1 = 0;
        PrMetalBuf *ring_buf = NULL;

        /* Enqueue large 153 MiB read on half 0, then tiny 3.2 MiB read on half 1 on the concurrent queue */
        if (!pr_cache_load_prefill_ring_batch(cache, eids0, PR_PREFILL_RING_HALF, 0u, true, addrs0, &ring_buf, &sig0) ||
            !pr_cache_load_prefill_ring_batch(cache, &eid1, 1u, 1u, true, addrs1, &ring_buf, &sig1)) {
            pr_cache_destroy(cache);
            return 1;
        }

        /* GPU verifies the LAST 10 experts of half 0 (bytes 121..153 MiB) waiting ONLY on prefill_io_event[0]! */
        PrPathADispatchArgs a0 = {0};
        a0.num_experts = PR_ACTIVE_EXPERTS_PER_TOK;
        a0.expert_bytes = PR_EXPERT_BYTES;
        a0.stride_words = 4096;
        for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
            uint32_t idx = PR_PREFILL_RING_HALF - PR_ACTIVE_EXPERTS_PER_TOK + k;
            a0.gpu_addrs[k] = addrs0[idx];
            a0.expert_ids[k] = eids0[idx];
        }
        PrVerifyResult res0[PR_ACTIVE_EXPERTS_PER_TOK];
        if (!pr_metal_dispatch_verify_path_a(mctx, &a0, &ring_buf, 1,
                                             pr_cache_prefill_io_event(cache, 0u), sig0, res0, NULL)) {
            pr_cache_destroy(cache);
            return 1;
        }
        for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
            if (!res0[k].magic_ok || !res0[k].id_ok || !res0[k].tail_ok) total_errs++;
        }

        /* Also verify half 1 waiting on prefill_io_event[1] */
        PrPathADispatchArgs a1 = {0};
        a1.num_experts = 1;
        a1.expert_bytes = PR_EXPERT_BYTES;
        a1.stride_words = 4096;
        a1.gpu_addrs[0] = addrs1[0];
        a1.expert_ids[0] = eid1;
        PrVerifyResult res1[1];
        if (!pr_metal_dispatch_verify_path_a(mctx, &a1, &ring_buf, 1,
                                             pr_cache_prefill_io_event(cache, 1u), sig1, res1, NULL)) {
            pr_cache_destroy(cache);
            return 1;
        }
        if (!res1[0].magic_ok || !res1[0].id_ok || !res1[0].tail_ok) total_errs++;
    }

    pr_cache_destroy(cache);
    printf("  [%s] %d asymmetric concurrent iterations (48x3.2MiB vs 1x3.2MiB) | sentinel_errors=%llu\n",
           total_errs == 0 ? "PASS" : "FAIL", iters, (unsigned long long)total_errs);

    /* Also verify forced-saturation pr_cache_admit_and_load_batch exact rollback:
     *   Fill all 80 slots of a 1-chunk cache, pin 79 of them (leaving slot 79 = eid 79 as the sole
     *   unpinned victim), then request admission of [eid 0 (already resident!), eid 80, eid 81].
     *   Admission must fail cleanly AND preserve BOTH eid 0 (pre-existing) AND eid 79 (displaced victim)! */
    PrExpertCache *rc = pr_cache_create(mctx, &cfg);
    if (!rc) return 1;
    for (uint32_t b = 0; b < PR_SLOTS_PER_CHUNK; b += 10u) {
        uint32_t ids[10];
        for (uint32_t k = 0; k < 10u; k++) ids[k] = b + k;
        PrLayerAcquire acq;
        if (!pr_cache_acquire_layer(rc, ids, 10u, false, &acq)) { pr_cache_destroy(rc); return 1; }
        pr_cache_release_layer(rc, &acq);
    }
    int32_t pinned[PR_SLOTS_PER_CHUNK];
    for (uint32_t i = 0; i < PR_SLOTS_PER_CHUNK - 1u; i++) {
        if (!pr_cache_pin_if_resident(rc, i, false, NULL, NULL, &pinned[i])) {
            pr_cache_destroy(rc);
            return 1;
        }
    }
    /* Unpin eid 0 so its pin_count drops to 0 on rollback if erroneously treated as new,
     * while pinning eid 1..78 + keeping eid 79 as the ONLY unpinned victim? Wait: pin 1..78 + pin 0?
     * Even sharper: leave eid 0 unpinned (1 of 2 unpinned slots, along with eid 79), pin 1..78 (78 pinned),
     * then request [0, 80, 81, 82]:
     *   - eid 0 hits pre-existing resident slot (pin_count 0->1!)
     *   - eid 80 displaces eid 79 (pin_count 0->1!)
     *   - eid 81 fails pick_victim_locked (all 80 slots pinned!) -> triggers rollback!
     * Rollback MUST preserve eid 0 (pin_count returns to 0, NOT evicted!) AND restore eid 79! */
    pr_cache_unpin_packed(rc, pinned[0]);
    uint32_t req_ids[4] = {0u, 80u, 81u, 82u};
    uint64_t out_addrs[4];
    PrMetalBuf *out_bufs[4];
    int32_t out_pk[4] = {-1, -1, -1, -1};
    bool admit_ok = pr_cache_admit_and_load_batch(rc, req_ids, 4u, false, out_addrs, out_bufs, out_pk, NULL);
    int32_t pk0 = -1, pk79 = -1, pk80 = -1;
    bool has0  = pr_cache_pin_if_resident(rc, 0u,  false, NULL, NULL, &pk0);
    bool has79 = pr_cache_pin_if_resident(rc, 79u, false, NULL, NULL, &pk79);
    bool has80 = pr_cache_pin_if_resident(rc, 80u, false, NULL, NULL, &pk80);
    if (has0)  pr_cache_unpin_packed(rc, pk0);
    if (has79) pr_cache_unpin_packed(rc, pk79);
    if (has80) pr_cache_unpin_packed(rc, pk80);
    for (uint32_t i = 1; i < PR_SLOTS_PER_CHUNK - 1u; i++) pr_cache_unpin_packed(rc, pinned[i]);
    pr_cache_destroy(rc);

    bool rb_pass = (!admit_ok && has0 && has79 && !has80);
    printf("  [%s] Forced-saturation admission rollback | admit_ok=%d pre_resident(0)=%d victim(79)=%d new(80)=%d\n",
           rb_pass ? "PASS" : "FAIL", (int)admit_ok, (int)has0, (int)has79, (int)has80);
    return (total_errs == 0 && rb_pass) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  %s create <experts.bin> [num_experts=2048]\n"
                "  %s e1     <experts.bin>\n"
                "  %s e2     <experts.bin>\n"
                "  %s e3\n"
                "  %s e4     <experts.bin>\n"
                "  %s e5     <experts.bin>\n"
                "  %s e6     <experts.bin>\n"
                "  %s all    <experts.bin>\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "create") == 0) {
        if (argc < 3) { fprintf(stderr, "Missing path\n"); return 1; }
        uint32_t n = (argc >= 4) ? (uint32_t)strtoul(argv[3], NULL, 10) : 2048;
        return cmd_create(argv[2], n);
    }

    const char *metallib = getenv("PR_METALLIB");
    if (!metallib) metallib = "build/bench_kernels.metallib";

    PrMetalCtx *mctx = pr_metal_init(metallib);
    if (!mctx) return 1;

    PrDeviceInfo info;
    pr_metal_get_device_info(mctx, &info);
    printf("Poisson Rouge M1 Harness | Device: %s | WorkingSet: %.2f GiB | Metal4: %s | OS Pressure: %d\n",
           info.device_name,
           (double)info.recommended_max_working_set / (1024.0 * 1024.0 * 1024.0),
           info.supports_metal4 ? "YES" : "NO",
           (int)pr_os_pressure_level());

    if (strcmp(cmd, "e3") == 0) {
        int rc = run_e3(mctx, (argc >= 3) ? argv[2] : NULL);
        pr_metal_destroy(mctx);
        return rc;
    } else if (argc < 3) {
        fprintf(stderr, "Command '%s' requires <experts.bin> path\n", cmd);
        pr_metal_destroy(mctx);
        return 1;
    } else if (strcmp(cmd, "e1") == 0) {
        run_e1(mctx, argv[2]);
    } else if (strcmp(cmd, "e2") == 0) {
        run_e2(mctx, argv[2]);
    } else if (strcmp(cmd, "e4") == 0) {
        run_e4(mctx, argv[2]);
    } else if (strcmp(cmd, "e5") == 0) {
        run_e5(mctx, argv[2]);
    } else if (strcmp(cmd, "e6") == 0) {
        int rc = run_e6_mtlio_race(mctx, argv[2]);
        pr_metal_destroy(mctx);
        return rc;
    } else if (strcmp(cmd, "all") == 0) {
        run_e1(mctx, argv[2]);
        run_e2(mctx, argv[2]);
        int rc3 = run_e3(mctx, argv[2]);
        run_e4(mctx, argv[2]);
        run_e5(mctx, argv[2]);
        int rc6 = run_e6_mtlio_race(mctx, argv[2]);
        pr_metal_destroy(mctx);
        return (rc3 != 0 || rc6 != 0) ? 1 : 0;
    } else {
        fprintf(stderr, "Unknown command: %s\n", cmd);
        pr_metal_destroy(mctx);
        return 1;
    }

    pr_metal_destroy(mctx);
    return 0;
}
