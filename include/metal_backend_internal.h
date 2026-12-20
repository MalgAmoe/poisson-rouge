#ifndef POISSON_ROUGE_METAL_BACKEND_INTERNAL_H
#define POISSON_ROUGE_METAL_BACKEND_INTERNAL_H

/* Private Objective-C header shared only between src/metal_backend.m and src/metal_kernels.m */
#import <Metal/Metal.h>
#include "metal_backend.h"

id<MTLDevice>       pr_metal_ctx_device(PrMetalCtx *ctx);
id<MTLCommandQueue> pr_metal_ctx_compute_queue(PrMetalCtx *ctx);
id<MTLBuffer>       pr_metal_buf_objc(const PrMetalBuf *buf);
id<MTLSharedEvent>  pr_metal_event_objc(const PrMetalEvent *ev);
id<MTLHeap>         pr_metal_heap_objc(const PrMetalHeap *heap);

#endif /* POISSON_ROUGE_METAL_BACKEND_INTERNAL_H */
