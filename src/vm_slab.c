#include "vm_slab.h"

#include <mach/mach.h>
#include <mach/vm_map.h>
#include <stdio.h>
#include <string.h>

bool pr_vm_slab_alloc(PrVmSlab *slab, uint64_t length) {
    if (!slab || length == 0) return false;
    memset(slab, 0, sizeof(*slab));
    /* Round up to 16 KiB Apple Silicon page boundary */
    uint64_t aligned = (length + 16383ULL) & ~16383ULL;
    vm_address_t addr = 0;
    kern_return_t kr = vm_allocate(mach_task_self(), &addr, (vm_size_t)aligned, VM_FLAGS_ANYWHERE);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "[vm_slab] vm_allocate(%llu) failed: %d\n",
                (unsigned long long)aligned, kr);
        return false;
    }
    slab->ptr = (void *)addr;
    slab->length = aligned;
    return true;
}

void pr_vm_slab_free(PrVmSlab *slab) {
    if (!slab || !slab->ptr) return;
    vm_deallocate(mach_task_self(), (vm_address_t)slab->ptr, (vm_size_t)slab->length);
    slab->ptr = NULL;
    slab->length = 0;
}

bool pr_vm_available_bytes(uint64_t *out_bytes) {
    if (!out_bytes) return false;
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    if (host_page_size(host, &page_size) != KERN_SUCCESS || page_size == 0) {
        return false;
    }
    vm_statistics64_data_t vmstat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vmstat, &count) != KERN_SUCCESS) {
        return false;
    }
    uint64_t pages = (uint64_t)vmstat.free_count + (uint64_t)vmstat.inactive_count;
    if (pages > UINT64_MAX / (uint64_t)page_size) return false;
    *out_bytes = pages * (uint64_t)page_size;
    return true;
}
