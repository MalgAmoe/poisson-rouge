/*
 * Single Objective-C (-fobjc-arc) hardware driver for Poisson Rouge.
 * Exposes a flat C11 ABI (include/metal_backend.h) for:
 *   - Zero-copy Mach VM buffer wrapping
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
    _Atomic uint64_t  _cur_bytes;
}
- (instancetype)initWithDevice:(id<MTLDevice>)dev capBytes:(uint64_t)cap;
@end

@implementation PrScratchAllocator
- (instancetype)initWithDevice:(id<MTLDevice>)dev capBytes:(uint64_t)cap {
    self = [super init];
    if (self) {
        _dev = dev;
        _cap_bytes = cap;
        atomic_init(&_cur_bytes, 0);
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

    atomic_fetch_add_explicit(&_cur_bytes, aligned, memory_order_relaxed);
    return [[PrScratchBuf alloc] initWithBuffer:buf curBytes:&_cur_bytes length:aligned];
}

@end

/* ---------- Opaque Wrapper Structs ---------- */

struct PrMetalCtx {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         compute_queue;
    dispatch_queue_t            pressure_q;
    dispatch_source_t           pressure_src;
    dispatch_semaphore_t        pressure_cancel_sem;
};

struct PrMetalBuf {
    id<MTLBuffer> buf;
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

/* ---------- Context Init / Teardown ---------- */

PrMetalCtx *pr_metal_init(void) {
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

        return ctx;
    }
}

void pr_metal_destroy(PrMetalCtx *ctx) {
    if (!ctx) return;
    pr_metal_pressure_stop(ctx);
    @autoreleasepool {
        ctx->compute_queue    = nil;
        ctx->device           = nil;
    }
    free(ctx);
}

uint64_t pr_metal_max_working_set(const PrMetalCtx *ctx) {
    return ctx ? (uint64_t)ctx->device.recommendedMaxWorkingSetSize : 0;
}

/* ---------- Process Memory & OS Pressure ---------- */

bool pr_proc_mem_stats(PrProcMemStats *out) {
    if (!out) return false;
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count);
    if (kr != KERN_SUCCESS) return false;
    out->phys_footprint = (uint64_t)info.phys_footprint;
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

/* ---------- Buffers ---------- */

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

void pr_metal_buf_discard(PrMetalBuf *buf) {
    if (buf && buf->buf) [buf->buf setPurgeableState:MTLPurgeableStateEmpty];
}

void pr_metal_buf_destroy(PrMetalBuf *buf) {
    if (!buf) return;
    @autoreleasepool {
        buf->buf = nil;
    }
    free(buf);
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
        desc.type = MTLIOCommandQueueTypeConcurrent;
        desc.priority = MTLIOPriorityNormal;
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

bool pr_metal_io_load_batch(
    PrMetalIO         *io,
    const PrIOReadReq *reqs,
    size_t             req_count,
    PrMetalEvent      *signal_event,
    uint64_t           signal_val,
    bool               wait_cpu
) {
    if (!io || !io->queue || !io->handle || !reqs || req_count == 0) return false;
    @autoreleasepool {
        id<MTLIOCommandBuffer> cb = [io->queue commandBuffer];
        if (!cb) return false;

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
