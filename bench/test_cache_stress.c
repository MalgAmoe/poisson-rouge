/* Checks which experts the cache keeps, then loads experts on one thread while another shrinks and grows the cache, and checks that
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

static bool holds_expert(const PrMetalBuf *buf, uint64_t addr, uint32_t expert) {
    const uint32_t *p = (const uint32_t *)((const char *)pr_metal_buf_contents(buf) + (addr - pr_metal_buf_gpu_addr(buf)));
    for (size_t w = 0; w < WORDS; w += PAGE_WORDS) {
        if (p[w] != expert + 1) return false;
    }
    return true;
}

static bool expert_is_right(const PrLayerAcquire *acq, uint32_t i, uint32_t expert) {
    for (size_t k = 0; k < acq->unique_chunk_count; k++) {
        uint64_t base = pr_metal_buf_gpu_addr(acq->chunks[k]);
        uint64_t addr = acq->gpu_addrs[i];
        if (addr < base || addr >= base + (uint64_t)PR_SLOTS_PER_CHUNK * PR_EXPERT_BYTES) continue;
        return holds_expert(acq->chunks[k], addr, expert);
    }
    return false;
}

static bool use(PrExpertCache *c, uint32_t expert, uint32_t times) {
    bool ok = true;
    for (uint32_t i = 0; i < times; i++) {
        PrLayerAcquire acq;
        ok &= pr_cache_acquire_layer(c, &expert, 1, false, &acq);
        if (ok) pr_cache_release_layer(c, &acq);
    }
    return ok;
}

static bool is_cached(PrExpertCache *c, uint32_t expert) {
    int32_t packed;
    if (!pr_cache_pin_if_resident(c, expert, false, NULL, NULL, &packed)) return false;
    pr_cache_unpin_packed(c, packed);
    return true;
}

/* One chunk, no file: only the choice of what to evict */
static bool keeps_the_right_experts(PrMetalCtx *mctx) {
    enum { SLOTS = PR_SLOTS_PER_CHUNK, X = 1000, NEW = 2000 };
    PrCacheConfig cfg = { .initial_chunks = 1, .max_chunks = 1, .min_chunks = 1 };

    /* X is evicted after 5 uses. Back for 4 more it has 9, and the others have 8. */
    PrExpertCache *c = pr_cache_create(mctx, &cfg);
    if (!c) return false;
    bool ok = use(c, X, 5);
    for (uint32_t e = 0; e < SLOTS - 1; e++) ok &= use(c, e, 8);
    ok &= use(c, NEW, 8);
    ok &= use(c, NEW + 1, 8);
    bool evicted = !is_cached(c, X);
    ok &= use(c, X, 4);
    ok &= use(c, NEW + 2, 8);
    bool remembered = is_cached(c, X);
    pr_cache_destroy(c);

    /* 10 uses long ago are worth less than 2 recent ones */
    c = pr_cache_create(mctx, &cfg);
    if (!c) return false;
    ok &= use(c, X, 10);
    for (int t = 0; t < 400; t++) pr_cache_on_token_done(c);
    for (uint32_t e = 0; e < SLOTS - 1; e++) ok &= use(c, e, 2);
    ok &= use(c, NEW, 1);
    bool faded = !is_cached(c, X);
    pr_cache_destroy(c);

    ok = ok && evicted && remembered && faded;
    printf("[%s] cache choice: evicted %d, remembered after eviction %d, old uses fade %d\n",
           ok ? "PASS" : "FAIL", evicted, remembered, faded);
    return ok;
}

/* A slot moved while the same expert was being loaded leaves a second copy. It must not stay. */
static bool fills_every_slot(PrExpertCache *c) {
    while (pr_cache_live_chunks(c) < CHUNKS) if (!pr_cache_try_grow_chunk(c)) return false;
    for (int t = 0; t < 4000; t++) pr_cache_on_token_done(c); /* earlier uses no longer count */
    for (uint32_t e = 0; e < CHUNKS * PR_SLOTS_PER_CHUNK; e++) if (!use(c, e, 1)) return false;
    uint32_t missing = 0;
    for (uint32_t e = 0; e < CHUNKS * PR_SLOTS_PER_CHUNK; e++) missing += !is_cached(c, e);
    printf("[%s] cache slots: %u experts do not fit beside useless copies\n", missing ? "FAIL" : "PASS", missing);
    return missing == 0;
}

/* Each half of the prompt-reading ring has its own event. With a shared one, a small read into one half announced the
 * big read into the other as finished. The ring must also leave the cached experts alone. */
static bool ring_halves_are_separate(PrMetalCtx *mctx, const char *path) {
    PrCacheConfig cfg = { .initial_chunks = 1, .max_chunks = 1, .min_chunks = 1, .experts_path = path };
    PrExpertCache *c = pr_cache_create(mctx, &cfg);
    if (!c) return false;
    bool ok = true;
    for (uint32_t e = 300; e < 310; e++) ok &= use(c, e, 1);

    uint32_t wrong = 0;
    for (uint32_t round = 0; ok && round < 24; round++) {
        uint32_t big[PR_PREFILL_RING_HALF], small = 2 * PR_PREFILL_RING_HALF;
        for (uint32_t i = 0; i < PR_PREFILL_RING_HALF; i++) big[i] = (round & 1) * PR_PREFILL_RING_HALF + i;
        uint64_t big_addrs[PR_PREFILL_RING_HALF], small_addr, big_done, small_done;
        PrMetalBuf *ring;
        ok = pr_cache_load_prefill_ring_batch(c, big, PR_PREFILL_RING_HALF, 0, true, big_addrs, &ring, &big_done) &&
             pr_cache_load_prefill_ring_batch(c, &small, 1, 1, true, &small_addr, &ring, &small_done) &&
             pr_metal_event_wait_cpu(pr_cache_prefill_io_event(c, 0), big_done, 5000);
        /* From the last one: it arrives last */
        for (uint32_t i = PR_PREFILL_RING_HALF; ok && i-- > 0;) wrong += !holds_expert(ring, big_addrs[i], big[i]);
        ok = ok && pr_metal_event_wait_cpu(pr_cache_prefill_io_event(c, 1), small_done, 5000);
        if (ok) wrong += !holds_expert(ring, small_addr, small);
    }

    uint32_t lost = 0;
    for (uint32_t e = 300; e < 310; e++) lost += !is_cached(c, e);
    PrCacheStats st;
    pr_cache_get_stats(c, &st);
    pr_cache_destroy(c);
    ok = ok && wrong == 0 && lost == 0 && st.evictions == 0;
    printf("[%s] prompt ring: %u wrong experts, %u cached experts lost\n", ok ? "PASS" : "FAIL", wrong, lost);
    return ok;
}

/* With room for one new expert and two asked for, nothing may change: expert 0 was already cached,
 * and expert 79 was pushed out for the first new one. */
static bool failed_admission_changes_nothing(PrMetalCtx *mctx, const char *path) {
    enum { LAST = PR_SLOTS_PER_CHUNK - 1 };
    PrCacheConfig cfg = { .initial_chunks = 1, .max_chunks = 1, .min_chunks = 1, .experts_path = path };
    PrExpertCache *c = pr_cache_create(mctx, &cfg);
    if (!c) return false;
    bool ok = true;
    for (uint32_t e = 0; e <= LAST; e++) ok &= use(c, e, 1);
    int32_t pinned[LAST];
    for (uint32_t e = 1; e < LAST; e++) ok = ok && pr_cache_pin_if_resident(c, e, false, NULL, NULL, &pinned[e]);

    bool admitted = true, kept = false;
    if (ok) {
        uint32_t ids[3] = { 0, LAST + 1, LAST + 2 };
        uint64_t addrs[3];
        PrMetalBuf *bufs[3];
        int32_t packed[3];
        admitted = pr_cache_admit_and_load_batch(c, ids, 3, false, addrs, bufs, packed, NULL);
        kept = is_cached(c, 0) && is_cached(c, LAST) && !is_cached(c, LAST + 1);
    }
    pr_cache_destroy(c);
    ok = ok && !admitted && kept;
    printf("[%s] failed admission: refused %d, cache unchanged %d\n", ok ? "PASS" : "FAIL", !admitted, kept);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <temp experts file> <seconds>\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    int seconds = atoi(argv[2]);
    PrMetalCtx *mctx = pr_metal_init();
    if (!mctx || !keeps_the_right_experts(mctx)) {
        pr_metal_destroy(mctx);
        return 1;
    }
    if (!write_experts(path)) {
        perror(path);
        remove(path);
        return 1;
    }
    bool loads_ok = ring_halves_are_separate(mctx, path);
    loads_ok &= failed_admission_changes_nothing(mctx, path);

    PrCacheConfig cfg = {
        .initial_chunks = CHUNKS, .max_chunks = CHUNKS, .min_chunks = 1,
        .io_scratch_cap_bytes = 64u << 20, .experts_path = path,
    };
    g_cache = pr_cache_create(mctx, &cfg);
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
    bool all_slots = fills_every_slot(g_cache);
    pr_cache_destroy(g_cache);
    pr_metal_destroy(mctx);
    remove(path);

    /* Without salvaged slots the run never reached the code it is meant to test */
    bool ok = loads_ok && checked > 0 && wrong == 0 && failed == 0 && st.salvaged_slots > 0 && all_slots;
    printf("[%s] cache stress: %llu experts checked, %llu wrong, %llu failed loads, %llu slots salvaged\n",
           ok ? "PASS" : "FAIL", (unsigned long long)checked, (unsigned long long)wrong,
           (unsigned long long)failed, (unsigned long long)st.salvaged_slots);
    return ok ? 0 : 1;
}
