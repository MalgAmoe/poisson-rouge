/* Loads experts on one thread while another shrinks and grows the cache, and checks that
 * every slot returned by pr_cache_acquire_layer holds the expert that was asked for. */
#include "cache.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define CHUNKS      4u
#define EXPERTS     400u /* more than CHUNKS * PR_SLOTS_PER_CHUNK, so slots get reused */
#define HOT_EXPERTS 260u
#define PER_LAYER   10u
#define WORDS       (PR_EXPERT_BYTES / sizeof(uint32_t))
#define PAGE_WORDS  1024u

static PrExpertCache *g_cache;
static atomic_bool g_stop;

static void *pressure_main(void *arg) {
    (void)arg;
    while (!atomic_load(&g_stop)) {
        usleep(100000);
        pr_cache_handle_pressure(g_cache, PR_PRESSURE_WARN);
        usleep(50000);
        pr_cache_try_grow_chunk(g_cache);
    }
    return NULL;
}

/* Expert e is filled with the word e + 1 */
static bool write_experts(const char *path) {
    FILE *f = fopen(path, "wb");
    uint32_t *buf = malloc(PR_EXPERT_BYTES);
    bool ok = f && buf;
    for (uint32_t e = 0; ok && e < EXPERTS; e++) {
        for (size_t w = 0; w < WORDS; w++) buf[w] = e + 1;
        ok = fwrite(buf, PR_EXPERT_BYTES, 1, f) == 1;
    }
    free(buf);
    if (f && fclose(f) != 0) ok = false;
    return ok;
}

static bool expert_is_right(const PrLayerAcquire *acq, uint32_t i, uint32_t expert) {
    for (size_t k = 0; k < acq->unique_chunk_count; k++) {
        uint64_t base = pr_metal_buf_gpu_addr(acq->chunks[k]);
        uint64_t addr = acq->gpu_addrs[i];
        if (addr < base || addr >= base + (uint64_t)PR_SLOTS_PER_CHUNK * PR_EXPERT_BYTES) continue;
        const uint32_t *p = (const uint32_t *)((const char *)pr_metal_buf_contents(acq->chunks[k]) + (addr - base));
        for (size_t w = 0; w < WORDS; w += PAGE_WORDS) {
            if (p[w] != expert + 1) return false;
        }
        return true;
    }
    return false;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s <kernels.metallib> <temp experts file> <seconds>\n", argv[0]);
        return 2;
    }
    const char *path = argv[2];
    int seconds = atoi(argv[3]);
    if (!write_experts(path)) {
        perror(path);
        remove(path);
        return 1;
    }

    PrMetalCtx *mctx = pr_metal_init(argv[1]);
    PrCacheConfig cfg = {
        .initial_chunks = CHUNKS, .max_chunks = CHUNKS, .min_chunks = 1,
        .age_interval_tokens = 128, .io_scratch_cap_bytes = 64u << 20, .experts_path = path,
    };
    g_cache = mctx ? pr_cache_create(mctx, &cfg) : NULL;
    pthread_t thread;
    if (!g_cache || pthread_create(&thread, NULL, pressure_main, NULL) != 0) {
        fprintf(stderr, "[FAIL] cache stress: setup failed\n");
        remove(path);
        return 1;
    }

    unsigned seed = 1;
    uint64_t checked = 0, wrong = 0, failed = 0;
    time_t end = time(NULL) + seconds;
    while (time(NULL) < end) {
        uint32_t ids[PER_LAYER];
        uint32_t n = 0;
        while (n < PER_LAYER) {
            uint32_t range = (rand_r(&seed) % 4) ? HOT_EXPERTS : EXPERTS;
            uint32_t id = (uint32_t)rand_r(&seed) % range;
            bool dup = false;
            for (uint32_t i = 0; i < n; i++) dup |= ids[i] == id;
            if (!dup) ids[n++] = id;
        }
        PrLayerAcquire acq;
        if (!pr_cache_acquire_layer(g_cache, ids, PER_LAYER, false, &acq)) {
            failed++;
            continue;
        }
        for (uint32_t i = 0; i < PER_LAYER; i++) {
            checked++;
            if (!expert_is_right(&acq, i, ids[i])) wrong++;
        }
        pr_cache_release_layer(g_cache, &acq);
    }
    atomic_store(&g_stop, true);
    pthread_join(thread, NULL);

    PrCacheStats st;
    pr_cache_get_stats(g_cache, &st);
    pr_cache_destroy(g_cache);
    pr_metal_destroy(mctx);
    remove(path);

    /* Without salvaged slots the run never reached the code it is meant to test */
    bool ok = checked > 0 && wrong == 0 && failed == 0 && st.salvaged_slots > 0;
    printf("[%s] cache stress: %llu experts checked, %llu wrong, %llu failed loads, %llu slots salvaged\n",
           ok ? "PASS" : "FAIL", (unsigned long long)checked, (unsigned long long)wrong,
           (unsigned long long)failed, (unsigned long long)st.salvaged_slots);
    return ok ? 0 : 1;
}
