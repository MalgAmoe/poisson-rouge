#ifndef POISSON_ROUGE_CACHE_H
#define POISSON_ROUGE_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "metal_backend.h"
#include "shared_types.h"
#include "vm_slab.h"

typedef enum {
    PR_BACKEND_PATH_A = 0, /* Mach VM zero-copy Shared slabs + gpuAddress table */
    PR_BACKEND_PATH_B = 1, /* Metal 4 Placement Sparse Private buffer + heaps   */
} PrCacheBackendKind;

typedef enum {
    PR_EVICT_LRU       = 0,
    PR_EVICT_CLOCK_LFU = 1,
} PrEvictPolicy;

typedef enum {
    PR_SHRINK_HARD_RELEASE = 0, /* Drain & destroy MTLBuffer/MTLHeap */
    PR_SHRINK_VOLATILE     = 1, /* Keep handle, flip MTLPurgeableStateVolatile */
} PrShrinkMode;

typedef struct {
    PrCacheBackendKind backend;
    PrEvictPolicy      evict_policy;
    PrShrinkMode       shrink_mode;
    PrSparsePageSize   sparse_page_size; /* Path B only (16K or 64K) */
    uint32_t           initial_chunks;   /* Each chunk = 80 slots = 255 MiB */
    uint32_t           max_chunks;
    uint32_t           min_chunks;
    uint32_t           age_interval_tokens; /* Clock-LFU freq >>= 1 interval */
    bool               use_mtlio_for_path_a; /* false => F_NOCACHE pread pool */
    uint32_t           pread_threads;
    uint64_t           io_scratch_cap_bytes;
    PrIOPriority       io_priority;
    const char        *experts_path;
    uint32_t           expert_bytes;    /* 0 -> default PR_EXPERT_BYTES (3,342,336) */
    uint32_t           slots_per_chunk; /* 0 -> default PR_SLOTS_PER_CHUNK (80)     */
    uint64_t           file_base_offset;/* 0 for raw experts.bin; 64 for pilot sidecar */
} PrCacheConfig;

typedef struct {
    uint64_t total_lookups;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t salvaged_slots;
    uint64_t volatile_reclaimed_chunks;
    uint64_t io_bytes_read;
    double   io_ms_total;
    double   sparse_remap_ms_total;
} PrCacheStats;

typedef struct PrExpertCache PrExpertCache;

PrExpertCache *pr_cache_create(PrMetalCtx *mctx, const PrCacheConfig *cfg);
void           pr_cache_destroy(PrExpertCache *cache);

/*
 * Acquire up to PR_ACTIVE_EXPERTS_PER_TOK experts for one MoE layer.
 * Loads any misses via configured I/O backend (and maps sparse tiles in Path B).
 * Pins all acquired slots until pr_cache_release_layer() is called.
 *
 * If out_gpu_addrs != NULL (Path A), fills gpuAddress per expert.
 * If out_resident_chunks != NULL (Path A), writes distinct resident chunk buffers.
 * If out_resident_heaps != NULL (Path B), writes distinct resident placement heaps.
 */
typedef struct {
    uint32_t     count;
    uint32_t     expert_ids[PR_ACTIVE_EXPERTS_PER_TOK];
    int32_t      packed_slots[PR_ACTIVE_EXPERTS_PER_TOK]; /* (chunk << 16) | slot */
    uint64_t     gpu_addrs[PR_ACTIVE_EXPERTS_PER_TOK];
    PrMetalBuf  *chunks[PR_ACTIVE_EXPERTS_PER_TOK];
    size_t       unique_chunk_count;
    PrMetalHeap *heaps[PR_ACTIVE_EXPERTS_PER_TOK];
    size_t       unique_heap_count;
    uint32_t     miss_count;
    uint64_t     io_signal_val; /* For Path B / MTLIO event wait */
} PrLayerAcquire;

bool pr_cache_acquire_layer(
    PrExpertCache  *cache,
    const uint32_t *expert_ids,
    uint32_t        count,
    bool            async_io, /* If true and using MTLIO, returns without waiting on CPU */
    PrLayerAcquire *out
);

void pr_cache_release_layer(PrExpertCache *cache, const PrLayerAcquire *acq);

/* Advance token counter (triggers Clock-LFU periodic aging) */
void pr_cache_on_token_done(PrExpertCache *cache);

/* Prefill isolation: stream a batch of experts through the dedicated ring buffer
 * WITHOUT touching or evicting Tier 2 decode cache slots. */
bool pr_cache_stream_prefill_batch(
    PrExpertCache  *cache,
    const uint32_t *expert_ids,
    uint32_t        count
);

/* Acquire up to PR_ACTIVE_EXPERTS_PER_TOK experts into the Tier 3 prefill ring buffer
 * without evicting any warm Tier 2 decode slots (used by pr_model_prefill!). */
bool pr_cache_acquire_prefill_layer(
    PrExpertCache  *cache,
    const uint32_t *expert_ids,
    uint32_t        count,
    bool            async_io,
    PrLayerAcquire *out
);

#define PR_PREFILL_RING_HALF 48u

/* Grouped-expert batched prefill helpers:
 *   - `pr_cache_pin_if_resident` pins an already-hot Tier 2 expert with 0 SSD I/O.
 *   - `pr_cache_load_prefill_ring_batch` streams up to PR_PREFILL_RING_HALF (48) missing experts
 *     into ring_half (0 or 1) of the dedicated 96-slot Tier 3 ring via async MTLIO (0 Tier 2 evictions!). */
bool pr_cache_pin_if_resident(
    PrExpertCache *cache,
    uint32_t       expert_id,
    uint64_t      *out_gpu_addr,
    PrMetalBuf   **out_chunk_buf,
    int32_t       *out_packed
);
void pr_cache_unpin_packed(PrExpertCache *cache, int32_t packed);
bool pr_cache_load_prefill_ring_batch(
    PrExpertCache  *cache,
    const uint32_t *expert_ids,
    uint32_t        count,
    uint32_t        ring_half,
    bool            async_io,
    uint64_t       *out_gpu_addrs,
    PrMetalBuf    **out_ring_buf,
    uint64_t       *out_sig_val
);
/* Admit up to PR_PREFILL_RING_HALF missing experts into Tier 2 (Path A) and stream them
 * directly into their pinned Tier 2 slots via prefill_io_event[0] (used by speculative verify
 * so cold speculative decoding populates Tier 2 instead of bypassing it via Tier 3). */
bool pr_cache_admit_and_load_batch(
    PrExpertCache  *cache,
    const uint32_t *expert_ids,
    uint32_t        count,
    bool            async_io,
    uint64_t       *out_gpu_addrs,
    PrMetalBuf    **out_chunk_bufs,
    int32_t        *out_packed,
    uint64_t       *out_sig_val
);

/* Warm-start frequency profile persistence (saves/loads 14,336 cumulative expert hit counts
 * and preloads the hottest experts into live Tier 2 cache slots via MTLIO at startup!) */
bool     pr_cache_save_profile(const PrExpertCache *cache, const char *path);
uint32_t pr_cache_load_and_preload(PrExpertCache *cache, const char *path, uint32_t max_preload);

/* Pressure & dynamic sizing controls (also invoked by OS pressure callback) */
void     pr_cache_handle_pressure(PrExpertCache *cache, PrPressureLevel level);
bool     pr_cache_try_grow_chunk(PrExpertCache *cache);
uint32_t pr_cache_live_chunks(const PrExpertCache *cache);
uint32_t pr_cache_resident_experts(const PrExpertCache *cache);

/* Accessors for Path B sparse buffer & shared events */
PrMetalBuf   *pr_cache_sparse_buffer(const PrExpertCache *cache);
PrMetalEvent *pr_cache_io_event(const PrExpertCache *cache);
PrMetalEvent *pr_cache_prefill_io_event(const PrExpertCache *cache, uint32_t ring_half);
void          pr_cache_get_stats(const PrExpertCache *cache, PrCacheStats *out);
void          pr_cache_reset_stats(PrExpertCache *cache);

#endif /* POISSON_ROUGE_CACHE_H */
