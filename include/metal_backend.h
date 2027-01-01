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
typedef struct PrMetalIO    PrMetalIO;
typedef struct PrMetalEvent PrMetalEvent;

typedef enum {
    PR_PRESSURE_NORMAL   = 1,
    PR_PRESSURE_WARN     = 2,
    PR_PRESSURE_CRITICAL = 4,
} PrPressureLevel;

typedef struct {
    uint64_t phys_footprint;
} PrProcMemStats;

typedef void (*PrPressureCallback)(PrPressureLevel level, void *user_ctx);

/* Context lifecycle */
PrMetalCtx *pr_metal_init(void);
void        pr_metal_destroy(PrMetalCtx *ctx);
uint64_t    pr_metal_max_working_set(const PrMetalCtx *ctx); /* recommendedMaxWorkingSetSize */

/* Process memory & OS pressure inspection */
bool            pr_proc_mem_stats(PrProcMemStats *out);
PrPressureLevel pr_os_pressure_level(void);
bool            pr_metal_pressure_start(PrMetalCtx *ctx, PrPressureCallback cb, void *user_ctx);
void            pr_metal_pressure_stop(PrMetalCtx *ctx);

/* Zero-copy wrap of a 16 KiB-aligned CPU/Mach-VM allocation */
PrMetalBuf *pr_metal_wrap_nocopy_buffer(PrMetalCtx *ctx, void *ptr, uint64_t length);
/* Standard shared or private buffer */
PrMetalBuf *pr_metal_alloc_buffer(PrMetalCtx *ctx, uint64_t length, bool is_private);
uint64_t    pr_metal_buf_gpu_addr(const PrMetalBuf *buf);
void       *pr_metal_buf_contents(const PrMetalBuf *buf);
uint64_t    pr_metal_buf_allocated_size(const PrMetalBuf *buf);
/* Discard contents immediately (MTLPurgeableStateEmpty) before destroying a released chunk */
void        pr_metal_buf_discard(PrMetalBuf *buf);
void        pr_metal_buf_destroy(PrMetalBuf *buf);

/* Shared events for cross-queue (MTLIO <-> Compute) synchronization */
PrMetalEvent *pr_metal_event_create(PrMetalCtx *ctx);
void          pr_metal_event_destroy(PrMetalEvent *ev);
uint64_t      pr_metal_event_next_value(PrMetalEvent *ev);
bool          pr_metal_event_wait_cpu(PrMetalEvent *ev, uint64_t value, uint64_t timeout_ms); /* for tests: the engine waits on the GPU */

/* Async NVMe I/O via MTLIOCommandQueue + bounded custom scratch allocator */
PrMetalIO *pr_metal_io_open(
    PrMetalCtx  *ctx,
    const char  *filepath,
    uint64_t     scratch_cap_bytes /* 0 = Metal default allocator */
);
void pr_metal_io_close(PrMetalIO *io);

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
    PrMetalEvent      *signal_event,
    uint64_t           signal_val,
    bool               wait_cpu
);

/* Check and consume any errors reported by completed async MTLIOCommandBuffers.
 * Returns true if one or more async I/O batches failed since the last check. */
bool pr_metal_io_consume_errors(PrMetalIO *io);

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
