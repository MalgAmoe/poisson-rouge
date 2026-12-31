#ifndef POISSON_ROUGE_VM_SLAB_H
#define POISSON_ROUGE_VM_SLAB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    void    *ptr;
    uint64_t length;
} PrVmSlab;

bool pr_vm_slab_alloc(PrVmSlab *slab, uint64_t length);
void pr_vm_slab_free(PrVmSlab *slab);

/* Query Mach VM available bytes: (free_count + inactive_count) * page_size.
 * Note: Mach free_count already includes speculative pages on macOS. */
bool pr_vm_available_bytes(uint64_t *out_bytes);

#endif /* POISSON_ROUGE_VM_SLAB_H */
