/*
 * Single Objective-C (-fobjc-arc) hardware driver for Poisson Rouge.
 * Exposes a flat C11 ABI (include/metal_backend.h) for:
 *   - Metal 4 Placement Sparse Buffers (MTLHeapTypePlacement + MTL4CommandQueue)
 *   - Zero-copy Mach VM buffer wrapping (Path A)
 *   - MTLIOCommandQueue + custom bounded MTLIOScratchBufferAllocator
 *   - Cross-queue MTLSharedEvent synchronization
 *   - DISPATCH_SOURCE_TYPE_MEMORYPRESSURE + kern.memorystatus_vm_pressure_level
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#include <os/lock.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "metal_backend.h"
#include "metal_backend_internal.h"

/* ---------- Custom Bounded MTLIOScratchBufferAllocator ---------- */

@interface PrScratchBuf : NSObject <MTLIOScratchBuffer> {
    id<MTLBuffer> _buf;
    _Atomic uint64_t *_cur_bytes;
    uint64_t _len;
}
@property (readonly) id<MTLBuffer> buffer;
- (instancetype)initWithBuffer:(id<MTLBuffer>)buf
                      curBytes:(_Atomic uint64_t *)curBytes
                        length:(uint64_t)len;
@end

@implementation PrScratchBuf
@synthesize buffer = _buf;

- (instancetype)initWithBuffer:(id<MTLBuffer>)buf
                      curBytes:(_Atomic uint64_t *)curBytes
                        length:(uint64_t)len {
    self = [super init];
    if (self) {
        _buf = buf;
        _cur_bytes = curBytes;
        _len = len;
    }
    return self;
}

- (void)dealloc {
    if (_cur_bytes) {
        atomic_fetch_sub_explicit(_cur_bytes, _len, memory_order_relaxed);
    }
}
@end

@interface PrScratchAllocator : NSObject <MTLIOScratchBufferAllocator> {
    id<MTLDevice>     _dev;
    uint64_t          _cap_bytes;
    _Atomic uint64_t  _alloc_count;
    _Atomic uint64_t  _cur_bytes;
    _Atomic uint64_t  _peak_bytes;
}
- (instancetype)initWithDevice:(id<MTLDevice>)dev capBytes:(uint64_t)cap;
- (void)readStats:(PrIOScratchStats *)out;
@end

@implementation PrScratchAllocator
- (instancetype)initWithDevice:(id<MTLDevice>)dev capBytes:(uint64_t)cap {
    self = [super init];
    if (self) {
        _dev = dev;
        _cap_bytes = cap;
        atomic_init(&_alloc_count, 0);
        atomic_init(&_cur_bytes, 0);
        atomic_init(&_peak_bytes, 0);
    }
    return self;
}

- (nullable id<MTLIOScratchBuffer>)newScratchBufferWithMinimumSize:(NSUInteger)minimumSize {
    uint64_t aligned = ((uint64_t)minimumSize + 16383ULL) & ~16383ULL;
    if (aligned == 0) aligned = 16384;

    uint64_t cur = atomic_load_explicit(&_cur_bytes, memory_order_relaxed);
    if (_cap_bytes > 0 && cur + aligned > _cap_bytes) {
        return nil; /* Tell Metal to back-pressure rather than exceed cap */
    }
    id<MTLBuffer> buf = [_dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    if (!buf) return nil;

    atomic_fetch_add_explicit(&_alloc_count, 1, memory_order_relaxed);
    uint64_t after = atomic_fetch_add_explicit(&_cur_bytes, aligned, memory_order_relaxed) + aligned;
    uint64_t peak = atomic_load_explicit(&_peak_bytes, memory_order_relaxed);
    while (after > peak &&
           !atomic_compare_exchange_weak_explicit(&_peak_bytes, &peak, after,
                                                   memory_order_relaxed, memory_order_relaxed)) {
    }
    return [[PrScratchBuf alloc] initWithBuffer:buf curBytes:&_cur_bytes length:aligned];
}

- (void)readStats:(PrIOScratchStats *)out {
    out->scratch_alloc_count   = atomic_load_explicit(&_alloc_count, memory_order_relaxed);
    out->scratch_current_bytes = atomic_load_explicit(&_cur_bytes, memory_order_relaxed);
    out->scratch_peak_bytes    = atomic_load_explicit(&_peak_bytes, memory_order_relaxed);
}
@end

/* ---------- Opaque Wrapper Structs ---------- */

struct PrMetalCtx {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         compute_queue;
    id<MTL4CommandQueue>        mtl4_queue;
    id<MTLLibrary>              library;
    id<MTLComputePipelineState> pso_verify_a;
    id<MTLComputePipelineState> pso_verify_b;
    id<MTLComputePipelineState> pso_mixer;
    id<MTLBuffer>               result_buf; /* tiny shared buffer for PrVerifyResult[10] */
    id<MTLSharedEvent>          internal_sync_ev;
    _Atomic uint64_t            internal_sync_val;
    dispatch_queue_t            pressure_q;
    dispatch_source_t           pressure_src;
    dispatch_semaphore_t        pressure_cancel_sem;
};

struct PrMetalBuf {
    id<MTLBuffer> buf;
};

struct PrMetalHeap {
    id<MTLHeap> heap;
};

struct PrMetalEvent {
    id<MTLSharedEvent> ev;
    _Atomic uint64_t   counter;
};

#define PR_IO_INFLIGHT_RING 8u

struct PrMetalIO {
    id<MTLIOCommandQueue>  queue;
    id<MTLIOFileHandle>    handle;
    PrScratchAllocator    *scratch_alloc;
    os_unfair_lock         lock;
    _Atomic uint64_t       async_errors;
    id<MTLIOCommandBuffer> inflight[PR_IO_INFLIGHT_RING];
    uint32_t               inflight_head;
};

static MTLSparsePageSize to_mtl_sparse_page(PrSparsePageSize ps) {
    switch (ps) {
        case PR_SPARSE_16K:  return MTLSparsePageSize16;
        case PR_SPARSE_64K:  return MTLSparsePageSize64;
        case PR_SPARSE_256K: return MTLSparsePageSize256;
    }
    return MTLSparsePageSize16;
}

static MTLPurgeableState to_mtl_purge(PrPurgeState s) {
    switch (s) {
        case PR_PURGE_NONVOLATILE: return MTLPurgeableStateNonVolatile;
        case PR_PURGE_VOLATILE:    return MTLPurgeableStateVolatile;
        case PR_PURGE_EMPTY:       return MTLPurgeableStateEmpty;
    }
    return MTLPurgeableStateNonVolatile;
}

static PrPurgeState from_mtl_purge(MTLPurgeableState s) {
    switch (s) {
        case MTLPurgeableStateVolatile: return PR_PURGE_VOLATILE;
        case MTLPurgeableStateEmpty:    return PR_PURGE_EMPTY;
        default:                        return PR_PURGE_NONVOLATILE;
    }
}

/* ---------- Context Init / Teardown ---------- */

PrMetalCtx *pr_metal_init(const char *metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[metal_backend] MTLCreateSystemDefaultDevice() returned nil\n");
            return NULL;
        }
        PrMetalCtx *ctx = calloc(1, sizeof(PrMetalCtx));
        if (!ctx) return NULL;

        ctx->device = dev;
        ctx->compute_queue = [dev newCommandQueue];
        if (!ctx->compute_queue) {
            fprintf(stderr, "[metal_backend] failed to create MTLCommandQueue\n");
            free(ctx);
            return NULL;
        }

        if (@available(macOS 26.0, *)) {
            if ([dev supportsFamily:MTLGPUFamilyMetal4]) {
                ctx->mtl4_queue = [dev newMTL4CommandQueue];
                if (!ctx->mtl4_queue) {
                    fprintf(stderr, "[metal_backend] warning: newMTL4CommandQueue returned nil\n");
                }
            }
        }

        ctx->internal_sync_ev = [dev newSharedEvent];
        atomic_init(&ctx->internal_sync_val, 0);
        ctx->result_buf = [dev newBufferWithLength:sizeof(PrVerifyResult) * PR_ACTIVE_EXPERTS_PER_TOK
                                           options:MTLResourceStorageModeShared];

        if (metallib_path && metallib_path[0] != '\0') {
            NSError *err = nil;
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
            ctx->library = [dev newLibraryWithURL:url error:&err];
            if (!ctx->library) {
                fprintf(stderr, "[metal_backend] failed to load metallib '%s': %s\n",
                        metallib_path, err ? err.localizedDescription.UTF8String : "unknown");
            } else {
                id<MTLFunction> fn_a = [ctx->library newFunctionWithName:@"bench_read_experts_path_a"];
                id<MTLFunction> fn_b = [ctx->library newFunctionWithName:@"bench_read_experts_path_b"];
                id<MTLFunction> fn_m = [ctx->library newFunctionWithName:@"bench_synthetic_mixer"];
                if (fn_a) ctx->pso_verify_a = [dev newComputePipelineStateWithFunction:fn_a error:&err];
                if (fn_b) ctx->pso_verify_b = [dev newComputePipelineStateWithFunction:fn_b error:&err];
                if (fn_m) ctx->pso_mixer    = [dev newComputePipelineStateWithFunction:fn_m error:&err];
                if (!ctx->pso_verify_a || !ctx->pso_verify_b || !ctx->pso_mixer) {
                    fprintf(stderr, "[metal_backend] pipeline compile error: %s\n",
                            err ? err.localizedDescription.UTF8String : "missing kernel");
                }
            }
        }
        return ctx;
    }
}

void pr_metal_destroy(PrMetalCtx *ctx) {
    if (!ctx) return;
    pr_metal_pressure_stop(ctx);
    @autoreleasepool {
        ctx->internal_sync_ev = nil;
        ctx->result_buf       = nil;
        ctx->pso_verify_a     = nil;
        ctx->pso_verify_b     = nil;
        ctx->pso_mixer        = nil;
        ctx->library          = nil;
        ctx->mtl4_queue       = nil;
        ctx->compute_queue    = nil;
        ctx->device           = nil;
    }
    free(ctx);
}

void pr_metal_get_device_info(const PrMetalCtx *ctx, PrDeviceInfo *out) {
    if (!ctx || !out) return;
    memset(out, 0, sizeof(*out));
    @autoreleasepool {
        const char *name = ctx->device.name.UTF8String;
        if (name) {
            strncpy(out->device_name, name, sizeof(out->device_name) - 1);
        }
        out->recommended_max_working_set = (uint64_t)ctx->device.recommendedMaxWorkingSetSize;
        out->max_buffer_length           = (uint64_t)ctx->device.maxBufferLength;
        out->has_unified_memory          = ctx->device.hasUnifiedMemory ? true : false;
        out->supports_metal4             = [ctx->device supportsFamily:MTLGPUFamilyMetal4] ? true : false;
    }
}

/* ---------- Process Memory & OS Pressure ---------- */

bool pr_proc_mem_stats(PrProcMemStats *out) {
    if (!out) return false;
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count);
    if (kr != KERN_SUCCESS) return false;
    out->phys_footprint   = (uint64_t)info.phys_footprint;
    out->internal_bytes   = (uint64_t)info.internal;
    out->compressed_bytes = (uint64_t)info.compressed;
    out->external_bytes   = (uint64_t)info.external;
    return true;
}

PrPressureLevel pr_os_pressure_level(void) {
    int level = 1;
    size_t len = sizeof(level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, NULL, 0) != 0) {
        return PR_PRESSURE_NORMAL;
    }
    if (level >= 4) return PR_PRESSURE_CRITICAL;
    if (level >= 2) return PR_PRESSURE_WARN;
    return PR_PRESSURE_NORMAL;
}

bool pr_metal_pressure_start(PrMetalCtx *ctx, PrPressureCallback cb, void *user_ctx) {
    if (!ctx || !cb) return false;
    pr_metal_pressure_stop(ctx);

    ctx->pressure_q = dispatch_queue_create("poisson-rouge.mempressure", DISPATCH_QUEUE_SERIAL);
    ctx->pressure_src = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL |
        DISPATCH_MEMORYPRESSURE_WARN |
        DISPATCH_MEMORYPRESSURE_CRITICAL,
        ctx->pressure_q);
    if (!ctx->pressure_src) return false;

    dispatch_source_t src = ctx->pressure_src;
    dispatch_semaphore_t cancel_sem = dispatch_semaphore_create(0);
    ctx->pressure_cancel_sem = cancel_sem;
    dispatch_source_set_cancel_handler(src, ^{
        dispatch_semaphore_signal(cancel_sem);
    });
    dispatch_source_set_event_handler(src, ^{
        unsigned long flags = dispatch_source_get_data(src);
        PrPressureLevel lvl = PR_PRESSURE_NORMAL;
        if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) {
            lvl = PR_PRESSURE_CRITICAL;
        } else if (flags & DISPATCH_MEMORYPRESSURE_WARN) {
            lvl = PR_PRESSURE_WARN;
        }
        cb(lvl, user_ctx);
    });
    dispatch_resume(src);
    return true;
}

void pr_metal_pressure_stop(PrMetalCtx *ctx) {
    if (!ctx) return;
    if (ctx->pressure_src) {
        dispatch_source_cancel(ctx->pressure_src);
        if (ctx->pressure_cancel_sem) {
            dispatch_semaphore_wait(ctx->pressure_cancel_sem, DISPATCH_TIME_FOREVER);
        }
        ctx->pressure_src = nil;
    }
    ctx->pressure_cancel_sem = nil;
    ctx->pressure_q = nil;
}

/* ---------- Buffers (Path A + Standard) ---------- */

PrMetalBuf *pr_metal_wrap_nocopy_buffer(PrMetalCtx *ctx, void *ptr, uint64_t length) {
    if (!ctx || !ptr || length == 0) return NULL;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithBytesNoCopy:ptr
                                                         length:(NSUInteger)length
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!b) return NULL;
        PrMetalBuf *out = calloc(1, sizeof(PrMetalBuf));
        if (!out) return NULL;
        out->buf = b;
        return out;
    }
}

PrMetalBuf *pr_metal_alloc_buffer(PrMetalCtx *ctx, uint64_t length, bool is_private) {
    if (!ctx || length == 0) return NULL;
    @autoreleasepool {
        MTLResourceOptions opts = is_private ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        id<MTLBuffer> b = [ctx->device newBufferWithLength:(NSUInteger)length options:opts];
        if (!b) return NULL;
        PrMetalBuf *out = calloc(1, sizeof(PrMetalBuf));
        if (!out) return NULL;
        out->buf = b;
        return out;
    }
}

uint64_t pr_metal_buf_gpu_addr(const PrMetalBuf *buf) {
    return (buf && buf->buf) ? (uint64_t)buf->buf.gpuAddress : 0ULL;
}

void *pr_metal_buf_contents(const PrMetalBuf *buf) {
    return (buf && buf->buf) ? buf->buf.contents : NULL;
}

uint64_t pr_metal_buf_allocated_size(const PrMetalBuf *buf) {
    return (buf && buf->buf) ? (uint64_t)buf->buf.allocatedSize : 0ULL;
}

PrPurgeState pr_metal_buf_set_purgeable(PrMetalBuf *buf, PrPurgeState state) {
    if (!buf || !buf->buf) return PR_PURGE_EMPTY;
    return from_mtl_purge([buf->buf setPurgeableState:to_mtl_purge(state)]);
}

void pr_metal_buf_destroy(PrMetalBuf *buf) {
    if (!buf) return;
    @autoreleasepool {
        buf->buf = nil;
    }
    free(buf);
}

/* ---------- Path B: Metal 4 Placement Sparse Buffer & Heaps ---------- */

PrMetalBuf *pr_metal_create_sparse_buffer(PrMetalCtx *ctx, uint64_t virtual_length, PrSparsePageSize page_size) {
    if (!ctx || virtual_length == 0) return NULL;
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            id<MTLBuffer> b = [ctx->device newBufferWithLength:(NSUInteger)virtual_length
                                                       options:MTLResourceStorageModePrivate
                                       placementSparsePageSize:to_mtl_sparse_page(page_size)];
            if (!b) return NULL;
            PrMetalBuf *out = calloc(1, sizeof(PrMetalBuf));
            if (!out) return NULL;
            out->buf = b;
            return out;
        }
        return NULL;
    }
}

PrMetalHeap *pr_metal_create_placement_heap(PrMetalCtx *ctx, uint64_t length, PrSparsePageSize page_size) {
    if (!ctx || length == 0) return NULL;
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            MTLHeapDescriptor *desc = [MTLHeapDescriptor new];
            desc.type = MTLHeapTypePlacement;
            desc.storageMode = MTLStorageModePrivate;
            desc.size = (NSUInteger)length;
            desc.maxCompatiblePlacementSparsePageSize = to_mtl_sparse_page(page_size);
            id<MTLHeap> h = [ctx->device newHeapWithDescriptor:desc];
            if (!h) return NULL;
            PrMetalHeap *out = calloc(1, sizeof(PrMetalHeap));
            if (!out) return NULL;
            out->heap = h;
            return out;
        }
        return NULL;
    }
}

PrPurgeState pr_metal_heap_set_purgeable(PrMetalHeap *heap, PrPurgeState state) {
    if (!heap || !heap->heap) return PR_PURGE_EMPTY;
    return from_mtl_purge([heap->heap setPurgeableState:to_mtl_purge(state)]);
}

void pr_metal_heap_destroy(PrMetalHeap *heap) {
    if (!heap) return;
    @autoreleasepool {
        heap->heap = nil;
    }
    free(heap);
}

bool pr_metal_sparse_update(
    PrMetalCtx          *ctx,
    PrMetalBuf          *sparse_buf,
    PrMetalHeap         *heap,
    const PrSparseMapOp *ops,
    size_t               op_count,
    PrMetalEvent        *wait_event,
    uint64_t             wait_val,
    PrMetalEvent        *signal_event,
    uint64_t             signal_val,
    bool                 wait_cpu
) {
    if (!ctx || !ctx->mtl4_queue || !sparse_buf || !sparse_buf->buf || !ops || op_count == 0) {
        return false;
    }
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            MTL4UpdateSparseBufferMappingOperation stack_ops[64];
            MTL4UpdateSparseBufferMappingOperation *mtl_ops = stack_ops;
            if (op_count > 64) {
                mtl_ops = calloc(op_count, sizeof(MTL4UpdateSparseBufferMappingOperation));
                if (!mtl_ops) return false;
            }
            for (size_t i = 0; i < op_count; i++) {
                mtl_ops[i].mode = ops[i].map
                    ? MTLSparseTextureMappingModeMap
                    : MTLSparseTextureMappingModeUnmap;
                mtl_ops[i].bufferRange = NSMakeRange((NSUInteger)ops[i].buf_tile_off,
                                                     (NSUInteger)ops[i].tile_count);
                mtl_ops[i].heapOffset = (NSUInteger)ops[i].heap_tile_off;
            }

            if (wait_event && wait_event->ev) {
                [ctx->mtl4_queue waitForEvent:wait_event->ev value:wait_val];
            }
            [ctx->mtl4_queue updateBufferMappings:sparse_buf->buf
                                             heap:(heap ? heap->heap : nil)
                                       operations:mtl_ops
                                            count:(NSUInteger)op_count];
            if (signal_event && signal_event->ev) {
                [ctx->mtl4_queue signalEvent:signal_event->ev value:signal_val];
            }

            uint64_t cpu_val = 0;
            if (wait_cpu) {
                cpu_val = atomic_fetch_add_explicit(&ctx->internal_sync_val, 1, memory_order_relaxed) + 1;
                [ctx->mtl4_queue signalEvent:ctx->internal_sync_ev value:cpu_val];
            }

            if (mtl_ops != stack_ops) free(mtl_ops);

            if (wait_cpu) {
                [ctx->internal_sync_ev waitUntilSignaledValue:cpu_val timeoutMS:5000];
            }
            return true;
        }
        return false;
    }
}

/* ---------- Shared Events ---------- */

PrMetalEvent *pr_metal_event_create(PrMetalCtx *ctx) {
    if (!ctx) return NULL;
    @autoreleasepool {
        id<MTLSharedEvent> ev = [ctx->device newSharedEvent];
        if (!ev) return NULL;
        PrMetalEvent *out = calloc(1, sizeof(PrMetalEvent));
        if (!out) return NULL;
        out->ev = ev;
        atomic_init(&out->counter, 0);
        return out;
    }
}

void pr_metal_event_destroy(PrMetalEvent *ev) {
    if (!ev) return;
    @autoreleasepool {
        ev->ev = nil;
    }
    free(ev);
}

uint64_t pr_metal_event_next_value(PrMetalEvent *ev) {
    if (!ev) return 0;
    return atomic_fetch_add_explicit(&ev->counter, 1, memory_order_relaxed) + 1;
}

bool pr_metal_event_wait_cpu(PrMetalEvent *ev, uint64_t value, uint64_t timeout_ms) {
    if (!ev || !ev->ev) return false;
    return [ev->ev waitUntilSignaledValue:value timeoutMS:timeout_ms] ? true : false;
}

/* ---------- MTLIOCommandQueue ---------- */

PrMetalIO *pr_metal_io_open(
    PrMetalCtx  *ctx,
    const char  *filepath,
    PrIOPriority prio,
    bool         concurrent,
    uint64_t     scratch_cap_bytes
) {
    if (!ctx || !filepath) return NULL;
    @autoreleasepool {
        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:filepath]];
        id<MTLIOFileHandle> fh = [ctx->device newIOFileHandleWithURL:url error:&err];
        if (!fh) {
            fprintf(stderr, "[metal_backend] newIOFileHandleWithURL('%s') failed: %s\n",
                    filepath, err ? err.localizedDescription.UTF8String : "unknown");
            return NULL;
        }

        MTLIOCommandQueueDescriptor *desc = [MTLIOCommandQueueDescriptor new];
        desc.type = concurrent ? MTLIOCommandQueueTypeConcurrent : MTLIOCommandQueueTypeSerial;
        switch (prio) {
            case PR_IO_PRIO_HIGH:   desc.priority = MTLIOPriorityHigh;   break;
            case PR_IO_PRIO_NORMAL: desc.priority = MTLIOPriorityNormal; break;
            case PR_IO_PRIO_LOW:    desc.priority = MTLIOPriorityLow;    break;
        }
        PrScratchAllocator *alloc = nil;
        if (scratch_cap_bytes > 0) {
            alloc = [[PrScratchAllocator alloc] initWithDevice:ctx->device capBytes:scratch_cap_bytes];
            desc.scratchBufferAllocator = alloc;
        }

        id<MTLIOCommandQueue> q = [ctx->device newIOCommandQueueWithDescriptor:desc error:&err];
        if (!q) {
            fprintf(stderr, "[metal_backend] newIOCommandQueue failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return NULL;
        }

        PrMetalIO *io = calloc(1, sizeof(PrMetalIO));
        if (!io) return NULL;
        io->queue = q;
        io->handle = fh;
        io->scratch_alloc = alloc;
        io->lock = OS_UNFAIR_LOCK_INIT;
        atomic_init(&io->async_errors, 0);
        return io;
    }
}

void pr_metal_io_close(PrMetalIO *io) {
    if (!io) return;
    @autoreleasepool {
        id<MTLIOCommandBuffer> pending[PR_IO_INFLIGHT_RING];
        os_unfair_lock_lock(&io->lock);
        for (uint32_t i = 0; i < PR_IO_INFLIGHT_RING; i++) {
            pending[i] = io->inflight[i];
            io->inflight[i] = nil;
        }
        os_unfair_lock_unlock(&io->lock);
        for (uint32_t i = 0; i < PR_IO_INFLIGHT_RING; i++) {
            if (pending[i]) {
                [pending[i] waitUntilCompleted];
                pending[i] = nil;
            }
        }
        io->queue = nil;
        io->handle = nil;
        io->scratch_alloc = nil;
    }
    free(io);
}

void pr_metal_io_get_scratch_stats(const PrMetalIO *io, PrIOScratchStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (io && io->scratch_alloc) {
        [io->scratch_alloc readStats:out];
    }
}

bool pr_metal_io_load_batch(
    PrMetalIO         *io,
    const PrIOReadReq *reqs,
    size_t             req_count,
    PrMetalEvent      *wait_event,
    uint64_t           wait_val,
    PrMetalEvent      *signal_event,
    uint64_t           signal_val,
    bool               wait_cpu
) {
    if (!io || !io->queue || !io->handle || !reqs || req_count == 0) return false;
    @autoreleasepool {
        id<MTLIOCommandBuffer> cb = [io->queue commandBuffer];
        if (!cb) return false;

        if (wait_event && wait_event->ev) {
            [cb waitForEvent:wait_event->ev value:wait_val];
        }
        for (size_t i = 0; i < req_count; i++) {
            if (!reqs[i].dst_buf || !reqs[i].dst_buf->buf) return false;
            [cb loadBuffer:reqs[i].dst_buf->buf
                    offset:(NSUInteger)reqs[i].dst_offset
                      size:(NSUInteger)reqs[i].size
              sourceHandle:io->handle
        sourceHandleOffset:(NSUInteger)reqs[i].file_offset];
        }
        if (signal_event && signal_event->ev) {
            [cb signalEvent:signal_event->ev value:signal_val];
        }
        if (wait_cpu) {
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLIOStatusComplete) {
                fprintf(stderr, "[metal_backend] MTLIOCommandBuffer failed status=%ld err=%s\n",
                        (long)cb.status,
                        cb.error ? cb.error.localizedDescription.UTF8String : "none");
                return false;
            }
            return true;
        }

        /* Track async MTLIOCommandBuffer so disk errors are always detected and reported */
        id<MTLIOCommandBuffer> evicted = nil;
        os_unfair_lock_lock(&io->lock);
        uint32_t slot = io->inflight_head++ % PR_IO_INFLIGHT_RING;
        evicted = io->inflight[slot];
        io->inflight[slot] = cb;
        os_unfair_lock_unlock(&io->lock);

        if (evicted) {
            if (evicted.status == MTLIOStatusPending) {
                [evicted waitUntilCompleted];
            }
            if (evicted.status != MTLIOStatusComplete) {
                fprintf(stderr, "[metal_backend] async MTLIOCommandBuffer failed status=%ld err=%s\n",
                        (long)evicted.status,
                        evicted.error ? evicted.error.localizedDescription.UTF8String : "none");
                atomic_fetch_add_explicit(&io->async_errors, 1, memory_order_relaxed);
            }
            evicted = nil;
        }

        [cb commit];
        return true;
    }
}

bool pr_metal_io_consume_errors(PrMetalIO *io) {
    if (!io) return false;
    bool had_err = false;
    @autoreleasepool {
        os_unfair_lock_lock(&io->lock);
        for (uint32_t i = 0; i < PR_IO_INFLIGHT_RING; i++) {
            id<MTLIOCommandBuffer> cb = io->inflight[i];
            if (!cb) continue;
            MTLIOStatus st = cb.status;
            if (st == MTLIOStatusPending) continue;
            if (st != MTLIOStatusComplete) {
                fprintf(stderr, "[metal_backend] async MTLIOCommandBuffer failed status=%ld err=%s\n",
                        (long)st,
                        cb.error ? cb.error.localizedDescription.UTF8String : "none");
                had_err = true;
            }
            io->inflight[i] = nil;
        }
        os_unfair_lock_unlock(&io->lock);
    }
    if (atomic_exchange_explicit(&io->async_errors, 0, memory_order_acq_rel) > 0) {
        had_err = true;
    }
    return had_err;
}

/* ---------- GPU Verification & Overlap Kernels ---------- */

bool pr_metal_dispatch_verify_path_a(
    PrMetalCtx                 *ctx,
    const PrPathADispatchArgs  *args,
    PrMetalBuf *const          *resident_chunks,
    size_t                      chunk_count,
    PrMetalEvent               *wait_event,
    uint64_t                    wait_val,
    PrVerifyResult             *out_results,
    double                     *out_gpu_ms
) {
    if (!ctx || !ctx->pso_verify_a || !args || args->num_experts == 0) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->compute_queue commandBuffer];
        if (!cb) return false;
        if (wait_event && wait_event->ev) {
            [cb encodeWaitForEvent:wait_event->ev value:wait_val];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_verify_a];
        [enc setBytes:args length:sizeof(*args) atIndex:0];
        [enc setBuffer:ctx->result_buf offset:0 atIndex:1];
        for (size_t i = 0; i < chunk_count; i++) {
            if (resident_chunks[i] && resident_chunks[i]->buf) {
                [enc useResource:resident_chunks[i]->buf usage:MTLResourceUsageRead];
            }
        }
        MTLSize tg = MTLSizeMake(256, 1, 1);
        MTLSize grid = MTLSizeMake(args->num_experts, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[metal_backend] Path A verify GPU error: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return false;
        }
        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        if (out_results) {
            memcpy(out_results, ctx->result_buf.contents,
                   sizeof(PrVerifyResult) * args->num_experts);
        }
        return true;
    }
}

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
) {
    if (!ctx || !ctx->pso_verify_b || !sparse_buf || !sparse_buf->buf || !args || args->num_experts == 0) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->compute_queue commandBuffer];
        if (!cb) return false;
        if (wait_event && wait_event->ev) {
            [cb encodeWaitForEvent:wait_event->ev value:wait_val];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_verify_b];
        [enc setBuffer:sparse_buf->buf offset:0 atIndex:0];
        [enc setBytes:args length:sizeof(*args) atIndex:1];
        [enc setBuffer:ctx->result_buf offset:0 atIndex:2];
        for (size_t i = 0; i < heap_count; i++) {
            if (resident_heaps[i] && resident_heaps[i]->heap) {
                [enc useHeap:resident_heaps[i]->heap];
            }
        }
        MTLSize tg = MTLSizeMake(256, 1, 1);
        MTLSize grid = MTLSizeMake(args->num_experts, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[metal_backend] Path B verify GPU error: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return false;
        }
        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        if (out_results) {
            memcpy(out_results, ctx->result_buf.contents,
                   sizeof(PrVerifyResult) * args->num_experts);
        }
        return true;
    }
}

bool pr_metal_dispatch_mixer_async(
    PrMetalCtx   *ctx,
    PrMetalBuf   *scratch_buf,
    uint32_t      num_elements,
    uint32_t      inner_iters,
    PrMetalEvent *signal_event,
    uint64_t      signal_val,
    bool          wait_cpu,
    double       *out_gpu_ms
) {
    if (!ctx || !ctx->pso_mixer || !scratch_buf || !scratch_buf->buf) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->compute_queue commandBuffer];
        if (!cb) return false;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_mixer];
        [enc setBuffer:scratch_buf->buf offset:0 atIndex:0];
        PrMixerArgs ma = { .num_elements = num_elements, .inner_iters = inner_iters };
        [enc setBytes:&ma length:sizeof(ma) atIndex:1];
        uint32_t tgs = (num_elements + 255) / 256;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        if (signal_event && signal_event->ev) {
            [cb encodeSignalEvent:signal_event->ev value:signal_val];
        }
        [cb commit];
        if (wait_cpu) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
            if (out_gpu_ms) {
                *out_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
        }
        return true;
    }
}

/* ---------- Internal Obj-C accessors for metal_kernels.m ---------- */

id<MTLDevice> pr_metal_ctx_device(PrMetalCtx *ctx) {
    return ctx ? ctx->device : nil;
}

id<MTLCommandQueue> pr_metal_ctx_compute_queue(PrMetalCtx *ctx) {
    return ctx ? ctx->compute_queue : nil;
}

id<MTLBuffer> pr_metal_buf_objc(const PrMetalBuf *buf) {
    return buf ? buf->buf : nil;
}

id<MTLSharedEvent> pr_metal_event_objc(const PrMetalEvent *ev) {
    return ev ? ev->ev : nil;
}

/* ---------- ICU Regex Splitter for tekken.json Pre-Tokenization ---------- */

bool pr_regex_find_ranges(
    const char   *pattern_utf8,
    const char   *text_utf8,
    size_t        text_len,
    PrByteRange **out_ranges,
    size_t       *out_count
) {
    if (!pattern_utf8 || !text_utf8 || !out_ranges || !out_count) return false;
    *out_ranges = NULL;
    *out_count = 0;
    if (text_len == 0) return true;

    @autoreleasepool {
        NSString *pat = [NSString stringWithUTF8String:pattern_utf8];
        NSString *str = [[NSString alloc] initWithBytes:text_utf8
                                                 length:text_len
                                               encoding:NSUTF8StringEncoding];
        if (!pat || !str) return false;

        NSError *err = nil;
        NSRegularExpression *re = [NSRegularExpression regularExpressionWithPattern:pat
                                                                            options:0
                                                                              error:&err];
        if (!re) {
            fprintf(stderr, "[regex] compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }

        /* Build UTF-16 code-unit -> UTF-8 byte offset lookup table for exact O(1) mapping */
        NSUInteger u16_len = str.length;
        size_t *u16_to_u8 = malloc((u16_len + 1) * sizeof(size_t));
        if (!u16_to_u8) return false;
        size_t b_off = 0;
        NSUInteger u_off = 0;
        while (b_off < text_len && u_off < u16_len) {
            unsigned char c = (unsigned char)text_utf8[b_off];
            size_t clen = 1;
            NSUInteger ustep = 1;
            if ((c & 0x80u) == 0u) {
                clen = 1; ustep = 1;
            } else if ((c & 0xE0u) == 0xC0u) {
                clen = 2; ustep = 1;
            } else if ((c & 0xF0u) == 0xE0u) {
                clen = 3; ustep = 1;
            } else {
                clen = 4; ustep = 2; /* Surrogate pair in UTF-16 */
            }
            if (b_off + clen > text_len) clen = text_len - b_off;
            u16_to_u8[u_off] = b_off;
            if (ustep == 2 && u_off + 1 < u16_len) {
                u16_to_u8[u_off + 1] = b_off;
            }
            b_off += clen;
            u_off += ustep;
        }
        u16_to_u8[u16_len] = text_len;

        NSArray<NSTextCheckingResult *> *matches =
            [re matchesInString:str options:0 range:NSMakeRange(0, u16_len)];
        size_t cnt = matches.count;
        PrByteRange *ranges = calloc(cnt ? cnt : 1, sizeof(PrByteRange));
        if (!ranges) { free(u16_to_u8); return false; }

        for (size_t i = 0; i < cnt; i++) {
            NSRange r = matches[i].range;
            size_t s = u16_to_u8[r.location];
            size_t e = u16_to_u8[r.location + r.length];
            ranges[i].start = s;
            ranges[i].len   = e - s;
        }
        free(u16_to_u8);
        *out_ranges = ranges;
        *out_count  = cnt;
        return true;
    }
}
