#include "vm_slab.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/vm_map.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

bool pr_vm_slab_alloc(PrVmSlab *slab, uint64_t length, PrVmAllocKind kind) {
    if (!slab || length == 0) return false;
    memset(slab, 0, sizeof(*slab));
    /* Round up to 16 KiB Apple Silicon page boundary */
    uint64_t aligned = (length + 16383ULL) & ~16383ULL;

    if (kind == PR_VM_ALLOC_VM_ALLOCATE) {
        vm_address_t addr = 0;
        kern_return_t kr = vm_allocate(mach_task_self(), &addr, (vm_size_t)aligned, VM_FLAGS_ANYWHERE);
        if (kr != KERN_SUCCESS) {
            fprintf(stderr, "[vm_slab] vm_allocate(%llu) failed: %d\n",
                    (unsigned long long)aligned, kr);
            return false;
        }
        slab->ptr = (void *)addr;
    } else {
        void *p = mmap(NULL, (size_t)aligned, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            fprintf(stderr, "[vm_slab] mmap(%llu) failed: %s\n",
                    (unsigned long long)aligned, strerror(errno));
            return false;
        }
        slab->ptr = p;
    }
    slab->length = aligned;
    slab->kind = kind;
    return true;
}

void pr_vm_slab_free(PrVmSlab *slab) {
    if (!slab || !slab->ptr) return;
    if (slab->kind == PR_VM_ALLOC_VM_ALLOCATE) {
        vm_deallocate(mach_task_self(), (vm_address_t)slab->ptr, (vm_size_t)slab->length);
    } else {
        munmap(slab->ptr, (size_t)slab->length);
    }
    slab->ptr = NULL;
    slab->length = 0;
}

bool pr_vm_slab_mark_reusable(PrVmSlab *slab) {
    if (!slab || !slab->ptr) return false;
    return madvise(slab->ptr, (size_t)slab->length, MADV_FREE_REUSABLE) == 0;
}

bool pr_vm_slab_mark_reuse(PrVmSlab *slab) {
    if (!slab || !slab->ptr) return false;
    return madvise(slab->ptr, (size_t)slab->length, MADV_FREE_REUSE) == 0;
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

/* ---------- Threaded F_NOCACHE pread Pool ---------- */

struct PrPreadPool {
    int               fd;
    uint32_t          num_threads;
    pthread_t        *threads;
    pthread_mutex_t   mu;
    pthread_cond_t    cv_work;
    pthread_cond_t    cv_done;

    const PrPreadReq *reqs;
    size_t            req_count;
    _Atomic size_t    next_idx;
    _Atomic bool      had_error;
    uint64_t          generation;
    uint32_t          active_workers;
    bool              shutdown;
};

static bool pread_all(int fd, void *dst, size_t size, off_t offset) {
    uint8_t *p = (uint8_t *)dst;
    size_t rem = size;
    off_t off = offset;
    while (rem > 0) {
        ssize_t n = pread(fd, p, rem, off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += (size_t)n;
        rem -= (size_t)n;
        off += n;
    }
    return true;
}

static void *pread_worker(void *arg) {
    PrPreadPool *pool = (PrPreadPool *)arg;
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (!pool->shutdown && pool->generation == seen_gen) {
            pthread_cond_wait(&pool->cv_work, &pool->mu);
        }
        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->mu);
            break;
        }
        seen_gen = pool->generation;
        const PrPreadReq *reqs = pool->reqs;
        size_t count = pool->req_count;
        pthread_mutex_unlock(&pool->mu);

        for (;;) {
            size_t i = atomic_fetch_add_explicit(&pool->next_idx, 1, memory_order_relaxed);
            if (i >= count) break;
            if (!pread_all(pool->fd, reqs[i].dst, (size_t)reqs[i].size, (off_t)reqs[i].file_offset)) {
                atomic_store_explicit(&pool->had_error, true, memory_order_relaxed);
            }
        }

        pthread_mutex_lock(&pool->mu);
        pool->active_workers--;
        if (pool->active_workers == 0) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mu);
    }
    return NULL;
}

PrPreadPool *pr_pread_pool_open(const char *filepath, uint32_t num_threads, bool nocache) {
    if (!filepath || num_threads == 0) return NULL;
    int fd = open(filepath, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[vm_slab] open('%s') failed: %s\n", filepath, strerror(errno));
        return NULL;
    }
    if (nocache) {
        if (fcntl(fd, F_NOCACHE, 1) != 0) {
            fprintf(stderr, "[vm_slab] warning: fcntl(F_NOCACHE) failed: %s\n", strerror(errno));
        }
        /* Disable OS read-ahead for random expert reads */
        fcntl(fd, F_RDAHEAD, 0);
    }

    PrPreadPool *pool = calloc(1, sizeof(PrPreadPool));
    if (!pool) {
        close(fd);
        return NULL;
    }
    pool->fd = fd;
    pool->num_threads = num_threads;
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv_work, NULL);
    pthread_cond_init(&pool->cv_done, NULL);
    atomic_init(&pool->next_idx, 0);
    atomic_init(&pool->had_error, false);

    if (num_threads > 1) {
        pool->threads = calloc(num_threads, sizeof(pthread_t));
        if (!pool->threads) {
            pr_pread_pool_close(pool);
            return NULL;
        }
        for (uint32_t i = 0; i < num_threads; i++) {
            if (pthread_create(&pool->threads[i], NULL, pread_worker, pool) != 0) {
                pool->num_threads = i;
                pr_pread_pool_close(pool);
                return NULL;
            }
        }
    }
    return pool;
}

void pr_pread_pool_close(PrPreadPool *pool) {
    if (!pool) return;
    if (pool->threads) {
        pthread_mutex_lock(&pool->mu);
        pool->shutdown = true;
        pthread_cond_broadcast(&pool->cv_work);
        pthread_mutex_unlock(&pool->mu);
        for (uint32_t i = 0; i < pool->num_threads; i++) {
            pthread_join(pool->threads[i], NULL);
        }
        free(pool->threads);
    }
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_work);
    pthread_mutex_destroy(&pool->mu);
    if (pool->fd >= 0) close(pool->fd);
    free(pool);
}

bool pr_pread_pool_exec(PrPreadPool *pool, const PrPreadReq *reqs, size_t req_count) {
    if (!pool || !reqs || req_count == 0) return false;

    if (pool->num_threads == 1 || req_count == 1) {
        for (size_t i = 0; i < req_count; i++) {
            if (!pread_all(pool->fd, reqs[i].dst, (size_t)reqs[i].size, (off_t)reqs[i].file_offset)) {
                return false;
            }
        }
        return true;
    }

    pthread_mutex_lock(&pool->mu);
    pool->reqs = reqs;
    pool->req_count = req_count;
    atomic_store_explicit(&pool->next_idx, 0, memory_order_relaxed);
    atomic_store_explicit(&pool->had_error, false, memory_order_relaxed);
    pool->active_workers = pool->num_threads;
    pool->generation++;
    pthread_cond_broadcast(&pool->cv_work);
    while (pool->active_workers > 0) {
        pthread_cond_wait(&pool->cv_done, &pool->mu);
    }
    pthread_mutex_unlock(&pool->mu);

    return !atomic_load_explicit(&pool->had_error, memory_order_relaxed);
}
