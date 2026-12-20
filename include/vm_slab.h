#ifndef POISSON_ROUGE_VM_SLAB_H
#define POISSON_ROUGE_VM_SLAB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    PR_VM_ALLOC_VM_ALLOCATE = 0, /* mach vm_allocate (16 KiB aligned) */
    PR_VM_ALLOC_MMAP_ANON   = 1, /* mmap MAP_ANON | MAP_PRIVATE */
} PrVmAllocKind;

typedef struct {
    void         *ptr;
    uint64_t      length;
    PrVmAllocKind kind;
} PrVmSlab;

bool pr_vm_slab_alloc(PrVmSlab *slab, uint64_t length, PrVmAllocKind kind);
void pr_vm_slab_free(PrVmSlab *slab);
/* Advise kernel pages are cold/reusable (MADV_FREE_REUSABLE) */
bool pr_vm_slab_mark_reusable(PrVmSlab *slab);
bool pr_vm_slab_mark_reuse(PrVmSlab *slab);

/* Query Mach VM available bytes: (free_count + inactive_count) * page_size.
 * Note: Mach free_count already includes speculative pages on macOS. */
bool pr_vm_available_bytes(uint64_t *out_bytes);

/* Multi-threaded F_NOCACHE pread pool for E1 and Path A */
typedef struct PrPreadPool PrPreadPool;

typedef struct {
    void    *dst;
    uint64_t file_offset;
    uint64_t size;
} PrPreadReq;

PrPreadPool *pr_pread_pool_open(const char *filepath, uint32_t num_threads, bool nocache);
void         pr_pread_pool_close(PrPreadPool *pool);
bool         pr_pread_pool_exec(PrPreadPool *pool, const PrPreadReq *reqs, size_t req_count);

#endif /* POISSON_ROUGE_VM_SLAB_H */
