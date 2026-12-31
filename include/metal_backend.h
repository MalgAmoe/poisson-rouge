#ifndef POISSON_ROUGE_METAL_BACKEND_H
#define POISSON_ROUGE_METAL_BACKEND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "shared_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PrMetalCtx   PrMetalCtx;
typedef struct PrMetalBuf   PrMetalBuf;
typedef struct PrMetalHeap  PrMetalHeap;
typedef struct PrMetalIO    PrMetalIO;
typedef struct PrMetalEvent PrMetalEvent;

typedef enum {
    PR_IO_PRIO_HIGH   = 0,
    PR_IO_PRIO_NORMAL = 1,
    PR_IO_PRIO_LOW    = 2,
} PrIOPriority;

typedef enum {
    PR_PURGE_NONVOLATILE = 0,
    PR_PURGE_VOLATILE    = 1,
    PR_PURGE_EMPTY       = 2,
} PrPurgeState;

typedef enum {
    PR_SPARSE_16K  = 16384,
    PR_SPARSE_64K  = 65536,
    PR_SPARSE_256K = 262144,
} PrSparsePageSize;

typedef enum {
    PR_PRESSURE_NORMAL   = 1,
    PR_PRESSURE_WARN     = 2,
    PR_PRESSURE_CRITICAL = 4,
} PrPressureLevel;

typedef struct {
    char     device_name[128];
    uint64_t recommended_max_working_set;
    uint64_t max_buffer_length;
    bool     has_unified_memory;
    bool     supports_metal4;
} PrDeviceInfo;

typedef struct {
    uint64_t scratch_alloc_count;
    uint64_t scratch_current_bytes;
    uint64_t scratch_peak_bytes;
} PrIOScratchStats;

typedef struct {
    uint64_t phys_footprint;
    uint64_t internal_bytes;
    uint64_t compressed_bytes;
    uint64_t external_bytes;
} PrProcMemStats;

typedef void (*PrPressureCallback)(PrPressureLevel level, void *user_ctx);

/* Context lifecycle */
PrMetalCtx *pr_metal_init(const char *metallib_path);
void        pr_metal_destroy(PrMetalCtx *ctx);
void        pr_metal_get_device_info(const PrMetalCtx *ctx, PrDeviceInfo *out);

/* Process memory & OS pressure inspection */
bool            pr_proc_mem_stats(PrProcMemStats *out);
PrPressureLevel pr_os_pressure_level(void);
bool            pr_metal_pressure_start(PrMetalCtx *ctx, PrPressureCallback cb, void *user_ctx);
void            pr_metal_pressure_stop(PrMetalCtx *ctx);

/* Path A: zero-copy wrap of a 16 KiB-aligned CPU/Mach-VM allocation */
PrMetalBuf *pr_metal_wrap_nocopy_buffer(PrMetalCtx *ctx, void *ptr, uint64_t length);
/* Standard shared or private buffer */
PrMetalBuf *pr_metal_alloc_buffer(PrMetalCtx *ctx, uint64_t length, bool is_private);
uint64_t    pr_metal_buf_gpu_addr(const PrMetalBuf *buf);
void       *pr_metal_buf_contents(const PrMetalBuf *buf);
uint64_t    pr_metal_buf_allocated_size(const PrMetalBuf *buf);
/* Returns previous purgeable state (0=NonVolatile, 1=Volatile, 2=Empty) */
PrPurgeState pr_metal_buf_set_purgeable(PrMetalBuf *buf, PrPurgeState state);
void         pr_metal_buf_destroy(PrMetalBuf *buf);

/* Path B: Metal 4 Placement Sparse Buffer & Backing Placement Heaps */
PrMetalBuf  *pr_metal_create_sparse_buffer(PrMetalCtx *ctx, uint64_t virtual_length, PrSparsePageSize page_size);
PrMetalHeap *pr_metal_create_placement_heap(PrMetalCtx *ctx, uint64_t length, PrSparsePageSize page_size);
PrPurgeState pr_metal_heap_set_purgeable(PrMetalHeap *heap, PrPurgeState state);
void         pr_metal_heap_destroy(PrMetalHeap *heap);

typedef struct {
    bool     map;           /* true = map tiles from heap, false = unmap */
    uint64_t buf_tile_off;  /* tile index in sparse buffer */
    uint64_t tile_count;    /* number of tiles */
    uint64_t heap_tile_off; /* tile index in placement heap (ignored when map == false) */
} PrSparseMapOp;

/* Execute sparse tile map/unmap operations on MTL4CommandQueue.
 * If wait_event != NULL, waits for wait_val before mapping.
 * If signal_event != NULL, signals signal_val after mapping.
 * If wait_cpu == true, blocks until mapping finishes (via internal shared event). */
bool pr_metal_sparse_update(
    PrMetalCtx          *ctx,
    PrMetalBuf          *sparse_buf,
    PrMetalHeap         *heap, /* may be NULL if all ops are unmaps */
    const PrSparseMapOp *ops,
    size_t               op_count,
    PrMetalEvent        *wait_event,
    uint64_t             wait_val,
    PrMetalEvent        *signal_event,
    uint64_t             signal_val,
    bool                 wait_cpu
);

/* Shared events for cross-queue (MTL4 <-> MTLIO <-> Compute) synchronization */
PrMetalEvent *pr_metal_event_create(PrMetalCtx *ctx);
void          pr_metal_event_destroy(PrMetalEvent *ev);
uint64_t      pr_metal_event_next_value(PrMetalEvent *ev);
bool          pr_metal_event_wait_cpu(PrMetalEvent *ev, uint64_t value, uint64_t timeout_ms);

/* Async NVMe I/O via MTLIOCommandQueue + bounded custom scratch allocator */
PrMetalIO *pr_metal_io_open(
    PrMetalCtx  *ctx,
    const char  *filepath,
    PrIOPriority prio,
    bool         concurrent,
    uint64_t     scratch_cap_bytes /* 0 = Metal default allocator */
);
void pr_metal_io_close(PrMetalIO *io);
void pr_metal_io_get_scratch_stats(const PrMetalIO *io, PrIOScratchStats *out);

typedef struct {
    PrMetalBuf *dst_buf;
    uint64_t    dst_offset;
    uint64_t    file_offset;
    uint64_t    size;
} PrIOReadReq;

/* Submit a batch of async NVMe reads on MTLIOCommandQueue.
 * Returns true if enqueued (and succeeded when wait_cpu == true). */
bool pr_metal_io_load_batch(
    PrMetalIO         *io,
    const PrIOReadReq *reqs,
    size_t             req_count,
    PrMetalEvent      *wait_event,
    uint64_t           wait_val,
    PrMetalEvent      *signal_event,
    uint64_t           signal_val,
    bool               wait_cpu
);

/* Check and consume any errors reported by completed async MTLIOCommandBuffers.
 * Returns true if one or more async I/O batches failed since the last check. */
bool pr_metal_io_consume_errors(PrMetalIO *io);

/* GPU Verification & Overlap Benchmarks */
bool pr_metal_dispatch_verify_path_a(
    PrMetalCtx                 *ctx,
    const PrPathADispatchArgs  *args,
    PrMetalBuf *const          *resident_chunks,
    size_t                      chunk_count,
    PrMetalEvent               *wait_event,
    uint64_t                    wait_val,
    PrVerifyResult             *out_results, /* array of args->num_experts */
    double                     *out_gpu_ms
);

bool pr_metal_dispatch_verify_path_b(
    PrMetalCtx                 *ctx,
    PrMetalBuf                 *sparse_buf,
    const PrPathBDispatchArgs  *args,
    PrMetalHeap *const         *resident_heaps,
    size_t                      heap_count,
    PrMetalEvent               *wait_event,
    uint64_t                    wait_val,
    PrVerifyResult             *out_results,
    double                     *out_gpu_ms
);

/* Submit synthetic mixer compute asynchronously (for E5 overlap) */
bool pr_metal_dispatch_mixer_async(
    PrMetalCtx   *ctx,
    PrMetalBuf   *scratch_buf,
    uint32_t      num_elements,
    uint32_t      inner_iters,
    PrMetalEvent *signal_event,
    uint64_t      signal_val,
    bool          wait_cpu,
    double       *out_gpu_ms
);

/* Exact ICU Unicode regex splitting helper (Foundation NSRegularExpression) for tekken.json */
typedef struct {
    size_t start;
    size_t len;
} PrByteRange;

bool pr_regex_find_ranges(
    const char   *pattern_utf8,
    const char   *text_utf8,
    size_t        text_len,
    PrByteRange **out_ranges,
    size_t       *out_count
);

#ifdef __cplusplus
}
#endif

#endif /* POISSON_ROUGE_METAL_BACKEND_H */
