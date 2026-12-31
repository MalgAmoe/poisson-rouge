#include "cache.h"

#include <mach/mach_time.h>
#include <os/lock.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) / 1e6;
}

static inline int32_t pack_slot(uint32_t chunk_id, uint32_t slot_idx) {
    return (int32_t)((chunk_id << 16) | (slot_idx & 0xFFFFu));
}

static inline uint32_t unpack_chunk(int32_t packed) {
    return (uint32_t)packed >> 16;
}

static inline uint32_t unpack_slot(int32_t packed) {
    return (uint32_t)packed & 0xFFFFu;
}

typedef enum {
    SLOT_EMPTY    = 0,
    SLOT_LOADING  = 1,
    SLOT_RESIDENT = 2,
    SLOT_DEAD     = 3,
} SlotState;

typedef struct {
    int32_t  expert_id;
    uint8_t  state;
    uint8_t  freq;      /* Saturating 8-bit aging LFU counter */
    uint16_t pin_count;
    uint64_t last_tick;
} SlotMeta;

typedef struct {
    uint32_t     chunk_id;
    bool         allocated;
    bool         draining;
    bool         is_volatile; /* Used in PR_SHRINK_VOLATILE mode */
    uint32_t     live_slots;
    uint32_t     pinned_refs;

    /* Path A backing */
    PrVmSlab     vm_slab;
    PrMetalBuf  *metal_buf;
    uint64_t     gpu_base;

    /* Path B backing */
    PrMetalHeap *heap;

    SlotMeta     slots[PR_SLOTS_PER_CHUNK];
} SlabChunk;

struct PrExpertCache {
    PrMetalCtx    *mctx;
    PrCacheConfig  cfg;
    os_unfair_lock lock;

    /* Path B single virtual placement sparse buffer covering all 14,336 experts */
    PrMetalBuf    *sparse_buf;
    uint64_t       tiles_per_expert;

    /* I/O backends */
    PrMetalIO     *metal_io;
    PrPreadPool   *pread_pool;
    PrMetalEvent  *io_event;
    PrMetalEvent  *prefill_io_event[2]; /* Independent per-ring-half events (avoids concurrent cumulative-wait race) */
    PrMetalEvent  *map_event;

    /* Dedicated prefill isolation ring (Tier 3, 2 × 10 experts = ~64 MiB) */
    PrVmSlab       prefill_slab;
    PrMetalBuf    *prefill_buf;
    uint32_t       prefill_ring_slots;
    uint32_t       prefill_ring_phase;

    SlabChunk      chunks[PR_MAX_CHUNKS];
    int32_t        expert_to_slot[PR_TOTAL_EXPERTS]; /* 57 KiB flat table */
    uint32_t       lifetime_hits[PR_TOTAL_EXPERTS];  /* Warm-start frequency table (57 KiB) */

    uint32_t       live_chunks;
    uint32_t       target_chunks;
    uint32_t       clock_chunk;
    uint32_t       clock_slot;
    uint64_t       tick;
    uint64_t       token_count;

    PrCacheStats   stats;
};

static bool alloc_chunk_locked(PrExpertCache *c, uint32_t cid) {
    SlabChunk *ch = &c->chunks[cid];
    if (ch->allocated) return true;
    memset(ch, 0, sizeof(*ch));
    ch->chunk_id = cid;
    for (uint32_t i = 0; i < PR_SLOTS_PER_CHUNK; i++) {
        ch->slots[i].expert_id = -1;
        ch->slots[i].state = SLOT_EMPTY;
    }

    if (c->cfg.backend == PR_BACKEND_PATH_A) {
        if (!pr_vm_slab_alloc(&ch->vm_slab, PR_CHUNK_BYTES, PR_VM_ALLOC_VM_ALLOCATE)) {
            return false;
        }
        ch->metal_buf = pr_metal_wrap_nocopy_buffer(c->mctx, ch->vm_slab.ptr, ch->vm_slab.length);
        if (!ch->metal_buf) {
            pr_vm_slab_free(&ch->vm_slab);
            return false;
        }
        ch->gpu_base = pr_metal_buf_gpu_addr(ch->metal_buf);
    } else {
        ch->heap = pr_metal_create_placement_heap(c->mctx, PR_CHUNK_BYTES, c->cfg.sparse_page_size);
        if (!ch->heap) {
            return false;
        }
    }

    ch->allocated = true;
    ch->draining = false;
    ch->is_volatile = false;
    c->live_chunks++;
    return true;
}

static void unmap_chunk_slots_path_b(PrExpertCache *c, SlabChunk *ch) {
    if (c->cfg.backend != PR_BACKEND_PATH_B || !c->sparse_buf) return;
    PrSparseMapOp ops[PR_SLOTS_PER_CHUNK];
    size_t op_count = 0;
    for (uint32_t i = 0; i < PR_SLOTS_PER_CHUNK; i++) {
        int32_t eid = ch->slots[i].expert_id;
        if (eid >= 0) {
            ops[op_count].map = false;
            ops[op_count].buf_tile_off = (uint64_t)eid * c->tiles_per_expert;
            ops[op_count].tile_count = c->tiles_per_expert;
            ops[op_count].heap_tile_off = 0;
            op_count++;
        }
    }
    if (op_count > 0) {
        double t0 = now_ms();
        pr_metal_sparse_update(c->mctx, c->sparse_buf, NULL, ops, op_count,
                               NULL, 0, NULL, 0, true);
        c->stats.sparse_remap_ms_total += (now_ms() - t0);
    }
}

/* Must be called with lock NOT held if freeing Metal objects; detaches under lock first */
static void finalize_chunk_release(PrExpertCache *c, uint32_t cid) {
    PrMetalBuf  *victim_buf = NULL;
    PrMetalHeap *victim_heap = NULL;
    PrVmSlab     victim_vm = {0};
    bool         need_unmap = false;
    PrSparseMapOp unmap_ops[PR_SLOTS_PER_CHUNK];
    size_t       unmap_count = 0;

    os_unfair_lock_lock(&c->lock);
    SlabChunk *ch = &c->chunks[cid];
    if (!ch->allocated || !ch->draining || ch->pinned_refs != 0) {
        os_unfair_lock_unlock(&c->lock);
        return;
    }

    for (uint32_t i = 0; i < PR_SLOTS_PER_CHUNK; i++) {
        int32_t eid = ch->slots[i].expert_id;
        if (eid >= 0) {
            if (c->expert_to_slot[eid] == pack_slot(cid, i)) {
                c->expert_to_slot[eid] = -1;
            }
            if (c->cfg.backend == PR_BACKEND_PATH_B) {
                unmap_ops[unmap_count].map = false;
                unmap_ops[unmap_count].buf_tile_off = (uint64_t)eid * c->tiles_per_expert;
                unmap_ops[unmap_count].tile_count = c->tiles_per_expert;
                unmap_ops[unmap_count].heap_tile_off = 0;
                unmap_count++;
                need_unmap = true;
            }
        }
        ch->slots[i].expert_id = -1;
        ch->slots[i].state = SLOT_DEAD;
        ch->slots[i].freq = 0;
    }
    ch->live_slots = 0;

    if (c->cfg.shrink_mode == PR_SHRINK_VOLATILE) {
        ch->is_volatile = true;
        ch->draining = false;
        PrMetalBuf  *b = ch->metal_buf;
        PrMetalHeap *h = ch->heap;
        PrVmSlab     v = ch->vm_slab;
        os_unfair_lock_unlock(&c->lock);

        if (need_unmap && unmap_count > 0) {
            pr_metal_sparse_update(c->mctx, c->sparse_buf, NULL, unmap_ops, unmap_count,
                                   NULL, 0, NULL, 0, true);
        }
        if (b) pr_metal_buf_set_purgeable(b, PR_PURGE_VOLATILE);
        if (h) pr_metal_heap_set_purgeable(h, PR_PURGE_VOLATILE);
        if (v.ptr) pr_vm_slab_mark_reusable(&v);
        return;
    }

    /* PR_SHRINK_HARD_RELEASE */
    victim_buf = ch->metal_buf;
    victim_heap = ch->heap;
    victim_vm = ch->vm_slab;
    ch->metal_buf = NULL;
    ch->heap = NULL;
    ch->vm_slab.ptr = NULL;
    ch->vm_slab.length = 0;
    ch->gpu_base = 0;
    ch->allocated = false;
    ch->draining = false;
    ch->is_volatile = false;
    os_unfair_lock_unlock(&c->lock);

    if (need_unmap && unmap_count > 0) {
        pr_metal_sparse_update(c->mctx, c->sparse_buf, NULL, unmap_ops, unmap_count,
                               NULL, 0, NULL, 0, true);
    }
    if (victim_buf) {
        pr_metal_buf_set_purgeable(victim_buf, PR_PURGE_EMPTY);
        pr_metal_buf_destroy(victim_buf);
    }
    if (victim_heap) {
        pr_metal_heap_set_purgeable(victim_heap, PR_PURGE_EMPTY);
        pr_metal_heap_destroy(victim_heap);
    }
    if (victim_vm.ptr) {
        pr_vm_slab_free(&victim_vm);
    }
}

PrExpertCache *pr_cache_create(PrMetalCtx *mctx, const PrCacheConfig *cfg) {
    if (!mctx || !cfg) return NULL;
    PrExpertCache *c = calloc(1, sizeof(PrExpertCache));
    if (!c) return NULL;

    c->mctx = mctx;
    c->cfg = *cfg;
    c->lock = OS_UNFAIR_LOCK_INIT;
    if (c->cfg.max_chunks == 0 || c->cfg.max_chunks > PR_MAX_CHUNKS) {
        c->cfg.max_chunks = PR_MAX_CHUNKS;
    }
    if (c->cfg.initial_chunks > c->cfg.max_chunks) {
        c->cfg.initial_chunks = c->cfg.max_chunks;
    }
    if (c->cfg.min_chunks == 0) c->cfg.min_chunks = 1;
    if (c->cfg.age_interval_tokens == 0) c->cfg.age_interval_tokens = 256;
    if (c->cfg.sparse_page_size == 0) c->cfg.sparse_page_size = PR_SPARSE_64K;
    if (c->cfg.pread_threads == 0) c->cfg.pread_threads = 4;

    c->tiles_per_expert = PR_EXPERT_BYTES / (uint64_t)c->cfg.sparse_page_size;
    for (uint32_t i = 0; i < PR_TOTAL_EXPERTS; i++) {
        c->expert_to_slot[i] = -1;
    }

    if (c->cfg.backend == PR_BACKEND_PATH_B) {
        uint64_t total_virtual = (uint64_t)PR_TOTAL_EXPERTS * (uint64_t)PR_EXPERT_BYTES;
        c->sparse_buf = pr_metal_create_sparse_buffer(mctx, total_virtual, c->cfg.sparse_page_size);
        if (!c->sparse_buf) {
            fprintf(stderr, "[cache] failed to create 44.625 GiB placement sparse buffer\n");
            pr_cache_destroy(c);
            return NULL;
        }
    }

    c->io_event            = pr_metal_event_create(mctx);
    c->prefill_io_event[0] = pr_metal_event_create(mctx);
    c->prefill_io_event[1] = pr_metal_event_create(mctx);
    c->map_event           = pr_metal_event_create(mctx);

    if (c->cfg.experts_path && c->cfg.experts_path[0] != '\0') {
        if (c->cfg.backend == PR_BACKEND_PATH_B || c->cfg.use_mtlio_for_path_a) {
            c->metal_io = pr_metal_io_open(mctx, c->cfg.experts_path,
                                           c->cfg.io_priority, true,
                                           c->cfg.io_scratch_cap_bytes);
            if (!c->metal_io) {
                pr_cache_destroy(c);
                return NULL;
            }
        }
        if (c->cfg.backend == PR_BACKEND_PATH_A && !c->cfg.use_mtlio_for_path_a) {
            c->pread_pool = pr_pread_pool_open(c->cfg.experts_path, c->cfg.pread_threads, true);
            if (!c->pread_pool) {
                pr_cache_destroy(c);
                return NULL;
            }
        }
    }

    /* Dedicated Tier 3 prefill isolation ring (2 x PR_PREFILL_RING_HALF = 96 slots = 306 MiB) */
    c->prefill_ring_slots = 2u * PR_PREFILL_RING_HALF;
    uint64_t prefill_bytes = (uint64_t)c->prefill_ring_slots * PR_EXPERT_BYTES;
    if (c->cfg.backend == PR_BACKEND_PATH_A) {
        if (pr_vm_slab_alloc(&c->prefill_slab, prefill_bytes, PR_VM_ALLOC_VM_ALLOCATE)) {
            c->prefill_buf = pr_metal_wrap_nocopy_buffer(mctx, c->prefill_slab.ptr, c->prefill_slab.length);
        }
    } else {
        c->prefill_buf = pr_metal_alloc_buffer(mctx, prefill_bytes, true);
    }

    c->target_chunks = c->cfg.initial_chunks;
    for (uint32_t i = 0; i < c->cfg.initial_chunks; i++) {
        if (!alloc_chunk_locked(c, i)) {
            fprintf(stderr, "[cache] failed allocating initial chunk %u\n", i);
            pr_cache_destroy(c);
            return NULL;
        }
    }
    return c;
}

void pr_cache_destroy(PrExpertCache *c) {
    if (!c) return;
    for (uint32_t i = 0; i < PR_MAX_CHUNKS; i++) {
        SlabChunk *ch = &c->chunks[i];
        if (ch->allocated) {
            if (c->cfg.backend == PR_BACKEND_PATH_B) {
                unmap_chunk_slots_path_b(c, ch);
            }
            if (ch->metal_buf) pr_metal_buf_destroy(ch->metal_buf);
            if (ch->heap) pr_metal_heap_destroy(ch->heap);
            if (ch->vm_slab.ptr) pr_vm_slab_free(&ch->vm_slab);
        }
    }
    if (c->prefill_buf) pr_metal_buf_destroy(c->prefill_buf);
    if (c->prefill_slab.ptr) pr_vm_slab_free(&c->prefill_slab);
    if (c->metal_io) pr_metal_io_close(c->metal_io);
    if (c->pread_pool) pr_pread_pool_close(c->pread_pool);
    if (c->io_event) pr_metal_event_destroy(c->io_event);
    if (c->prefill_io_event[0]) pr_metal_event_destroy(c->prefill_io_event[0]);
    if (c->prefill_io_event[1]) pr_metal_event_destroy(c->prefill_io_event[1]);
    if (c->map_event) pr_metal_event_destroy(c->map_event);
    if (c->sparse_buf) pr_metal_buf_destroy(c->sparse_buf);
    free(c);
}

/* Pick an unpinned victim slot from surviving non-draining chunks. Must hold lock. */
static bool pick_victim_locked(PrExpertCache *c, uint32_t *out_cid, uint32_t *out_sid) {
    bool found = false;
    uint32_t best_cid = 0, best_sid = 0;
    uint8_t  best_freq = 255;
    uint64_t best_tick = UINT64_MAX;

    /* First pass: prefer any SLOT_EMPTY across live chunks starting from clock hand */
    for (uint32_t step = 0; step < PR_MAX_CHUNKS; step++) {
        uint32_t cid = (c->clock_chunk + step) % PR_MAX_CHUNKS;
        SlabChunk *ch = &c->chunks[cid];
        if (!ch->allocated || ch->draining || ch->is_volatile) continue;
        if (ch->live_slots < PR_SLOTS_PER_CHUNK) {
            for (uint32_t s = 0; s < PR_SLOTS_PER_CHUNK; s++) {
                uint32_t sid = (c->clock_slot + s) % PR_SLOTS_PER_CHUNK;
                if (ch->slots[sid].state == SLOT_EMPTY && ch->slots[sid].pin_count == 0) {
                    *out_cid = cid;
                    *out_sid = sid;
                    c->clock_chunk = cid;
                    c->clock_slot = (sid + 1) % PR_SLOTS_PER_CHUNK;
                    return true;
                }
            }
        }
    }

    /* Second pass: sample / scan for lowest (freq, last_tick) for Clock-LFU or lowest last_tick for LRU */
    for (uint32_t cid = 0; cid < PR_MAX_CHUNKS; cid++) {
        SlabChunk *ch = &c->chunks[cid];
        if (!ch->allocated || ch->draining || ch->is_volatile) continue;
        for (uint32_t sid = 0; sid < PR_SLOTS_PER_CHUNK; sid++) {
            SlotMeta *sm = &ch->slots[sid];
            if (sm->pin_count > 0 || sm->state != SLOT_RESIDENT) continue;
            bool better = false;
            if (!found) {
                better = true;
            } else if (c->cfg.evict_policy == PR_EVICT_LRU) {
                better = (sm->last_tick < best_tick);
            } else {
                better = (sm->freq < best_freq) ||
                         (sm->freq == best_freq && sm->last_tick < best_tick);
            }
            if (better) {
                found = true;
                best_cid = cid;
                best_sid = sid;
                best_freq = sm->freq;
                best_tick = sm->last_tick;
            }
        }
    }

    if (found) {
        *out_cid = best_cid;
        *out_sid = best_sid;
    }
    return found;
}

typedef struct {
    uint32_t expert_id;
    int32_t  evicted_expert_id;
    uint32_t cid;
    uint32_t sid;
} MissPlan;

bool pr_cache_acquire_layer(
    PrExpertCache  *c,
    const uint32_t *expert_ids,
    uint32_t        count,
    bool            async_io,
    PrLayerAcquire *out
) {
    if (!c || !expert_ids || !out || count == 0 || count > PR_ACTIVE_EXPERTS_PER_TOK) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->count = count;

    MissPlan misses[PR_ACTIVE_EXPERTS_PER_TOK];
    uint32_t miss_n = 0;

    os_unfair_lock_lock(&c->lock);
    c->tick++;

    for (uint32_t i = 0; i < count; i++) {
        uint32_t eid = expert_ids[i];
        if (eid >= PR_TOTAL_EXPERTS) {
            os_unfair_lock_unlock(&c->lock);
            return false;
        }
        out->expert_ids[i] = eid;
        c->stats.total_lookups++;
        if (c->lifetime_hits[eid] < UINT32_MAX) c->lifetime_hits[eid]++;

        int32_t packed = c->expert_to_slot[eid];
        bool hit = false;
        if (packed >= 0) {
            uint32_t cid = unpack_chunk(packed);
            uint32_t sid = unpack_slot(packed);
            SlabChunk *ch = &c->chunks[cid];
            if (ch->allocated && !ch->draining && !ch->is_volatile &&
                ch->slots[sid].expert_id == (int32_t)eid &&
                ch->slots[sid].state == SLOT_RESIDENT) {
                SlotMeta *sm = &ch->slots[sid];
                sm->pin_count++;
                ch->pinned_refs++;
                if (sm->freq < 255) sm->freq++;
                sm->last_tick = c->tick;
                out->packed_slots[i] = packed;
                if (c->cfg.backend == PR_BACKEND_PATH_A) {
                    out->gpu_addrs[i] = ch->gpu_base + (uint64_t)sid * PR_EXPERT_BYTES;
                }
                c->stats.hits++;
                hit = true;
            }
        }

        if (!hit) {
            uint32_t vcid = 0, vsid = 0;
            if (!pick_victim_locked(c, &vcid, &vsid)) {
                /* Roll back already pinned slots */
                for (uint32_t j = 0; j < i; j++) {
                    uint32_t rcid = unpack_chunk(out->packed_slots[j]);
                    uint32_t rsid = unpack_slot(out->packed_slots[j]);
                    c->chunks[rcid].slots[rsid].pin_count--;
                    c->chunks[rcid].pinned_refs--;
                }
                os_unfair_lock_unlock(&c->lock);
                fprintf(stderr, "[cache] out of unpinned slots!\n");
                return false;
            }
            SlabChunk *ch = &c->chunks[vcid];
            SlotMeta *sm = &ch->slots[vsid];
            int32_t old_eid = sm->expert_id;
            if (old_eid >= 0) {
                if (c->expert_to_slot[old_eid] == pack_slot(vcid, vsid)) {
                    c->expert_to_slot[old_eid] = -1;
                }
                c->stats.evictions++;
            } else {
                ch->live_slots++;
            }
            sm->expert_id = (int32_t)eid;
            sm->state = SLOT_LOADING;
            sm->freq = 1;
            sm->pin_count = 1;
            sm->last_tick = c->tick;
            ch->pinned_refs++;
            c->expert_to_slot[eid] = pack_slot(vcid, vsid);

            out->packed_slots[i] = pack_slot(vcid, vsid);
            if (c->cfg.backend == PR_BACKEND_PATH_A) {
                out->gpu_addrs[i] = ch->gpu_base + (uint64_t)vsid * PR_EXPERT_BYTES;
            }
            misses[miss_n].expert_id = eid;
            misses[miss_n].evicted_expert_id = old_eid;
            misses[miss_n].cid = vcid;
            misses[miss_n].sid = vsid;
            miss_n++;
            c->stats.misses++;
        }
    }

    /* Collect unique resident buffers (Path A) or placement heaps (Path B) */
    for (uint32_t i = 0; i < count; i++) {
        uint32_t cid = unpack_chunk(out->packed_slots[i]);
        SlabChunk *ch = &c->chunks[cid];
        if (c->cfg.backend == PR_BACKEND_PATH_A) {
            bool dup = false;
            for (size_t k = 0; k < out->unique_chunk_count; k++) {
                if (out->chunks[k] == ch->metal_buf) { dup = true; break; }
            }
            if (!dup) out->chunks[out->unique_chunk_count++] = ch->metal_buf;
        } else {
            bool dup = false;
            for (size_t k = 0; k < out->unique_heap_count; k++) {
                if (out->heaps[k] == ch->heap) { dup = true; break; }
            }
            if (!dup) out->heaps[out->unique_heap_count++] = ch->heap;
        }
    }
    os_unfair_lock_unlock(&c->lock);

    out->miss_count = miss_n;
    if (miss_n == 0) {
        return true;
    }

    /* Path B: update Metal 4 placement sparse tile mappings (unmap evicted, map new) */
    uint64_t map_sig_val = 0;
    if (c->cfg.backend == PR_BACKEND_PATH_B) {
        double t_map0 = now_ms();
        /* Unmap any evicted expert ranges first */
        PrSparseMapOp unmap_ops[PR_ACTIVE_EXPERTS_PER_TOK];
        size_t unmap_n = 0;
        for (uint32_t m = 0; m < miss_n; m++) {
            if (misses[m].evicted_expert_id >= 0) {
                unmap_ops[unmap_n].map = false;
                unmap_ops[unmap_n].buf_tile_off = (uint64_t)misses[m].evicted_expert_id * c->tiles_per_expert;
                unmap_ops[unmap_n].tile_count = c->tiles_per_expert;
                unmap_ops[unmap_n].heap_tile_off = 0;
                unmap_n++;
            }
        }
        bool map_ok = true;
        if (unmap_n > 0) {
            map_ok = pr_metal_sparse_update(c->mctx, c->sparse_buf, NULL, unmap_ops, unmap_n,
                                            NULL, 0, NULL, 0, false);
        }

        /* Group map ops by backing heap (each MTL4 updateBufferMappings takes one heap) */
        map_sig_val = pr_metal_event_next_value(c->map_event);
        bool done_miss[PR_ACTIVE_EXPERTS_PER_TOK] = {false};
        uint32_t remaining = miss_n;
        for (uint32_t m = 0; map_ok && m < miss_n; m++) {
            if (done_miss[m]) continue;
            uint32_t cid = misses[m].cid;
            PrSparseMapOp map_ops[PR_ACTIVE_EXPERTS_PER_TOK];
            size_t map_n = 0;
            for (uint32_t k = m; k < miss_n; k++) {
                if (!done_miss[k] && misses[k].cid == cid) {
                    map_ops[map_n].map = true;
                    map_ops[map_n].buf_tile_off = (uint64_t)misses[k].expert_id * c->tiles_per_expert;
                    map_ops[map_n].tile_count = c->tiles_per_expert;
                    map_ops[map_n].heap_tile_off = (uint64_t)misses[k].sid * c->tiles_per_expert;
                    map_n++;
                    done_miss[k] = true;
                    remaining--;
                }
            }
            bool is_last = (remaining == 0);
            if (!pr_metal_sparse_update(c->mctx, c->sparse_buf, c->chunks[cid].heap,
                                        map_ops, map_n,
                                        NULL, 0,
                                        is_last ? c->map_event : NULL,
                                        is_last ? map_sig_val : 0,
                                        false)) {
                map_ok = false;
            }
        }
        c->stats.sparse_remap_ms_total += (now_ms() - t_map0);
        if (!map_ok) {
            os_unfair_lock_lock(&c->lock);
            for (uint32_t m = 0; m < miss_n; m++) {
                SlabChunk *ch = &c->chunks[misses[m].cid];
                SlotMeta *sm = &ch->slots[misses[m].sid];
                if (c->expert_to_slot[misses[m].expert_id] == pack_slot(misses[m].cid, misses[m].sid)) {
                    c->expert_to_slot[misses[m].expert_id] = -1;
                }
                sm->expert_id = -1;
                sm->state = SLOT_EMPTY;
                sm->pin_count = 0;
                if (ch->live_slots > 0) ch->live_slots--;
                if (ch->pinned_refs > 0) ch->pinned_refs--;
            }
            os_unfair_lock_unlock(&c->lock);
            return false;
        }
    }

    /* Perform NVMe reads if an experts file is attached */
    if (c->metal_io || c->pread_pool) {
        double t_io0 = now_ms();
        bool io_ok = false;

        if (c->metal_io) {
            PrIOReadReq reqs[PR_ACTIVE_EXPERTS_PER_TOK];
            for (uint32_t m = 0; m < miss_n; m++) {
                if (c->cfg.backend == PR_BACKEND_PATH_A) {
                    reqs[m].dst_buf = c->chunks[misses[m].cid].metal_buf;
                    reqs[m].dst_offset = (uint64_t)misses[m].sid * PR_EXPERT_BYTES;
                } else {
                    reqs[m].dst_buf = c->sparse_buf;
                    reqs[m].dst_offset = (uint64_t)misses[m].expert_id * PR_EXPERT_BYTES;
                }
                reqs[m].file_offset = (uint64_t)misses[m].expert_id * PR_EXPERT_BYTES;
                reqs[m].size = PR_EXPERT_BYTES;
            }
            uint64_t sig_val = pr_metal_event_next_value(c->io_event);
            out->io_signal_val = sig_val;
            io_ok = pr_metal_io_load_batch(
                c->metal_io, reqs, miss_n,
                (map_sig_val > 0) ? c->map_event : NULL, map_sig_val,
                c->io_event, sig_val,
                !async_io
            );
        } else if (c->pread_pool) {
            PrPreadReq reqs[PR_ACTIVE_EXPERTS_PER_TOK];
            for (uint32_t m = 0; m < miss_n; m++) {
                uint8_t *base = (uint8_t *)c->chunks[misses[m].cid].vm_slab.ptr;
                reqs[m].dst = base + (uint64_t)misses[m].sid * PR_EXPERT_BYTES;
                reqs[m].file_offset = (uint64_t)misses[m].expert_id * PR_EXPERT_BYTES;
                reqs[m].size = PR_EXPERT_BYTES;
            }
            io_ok = pr_pread_pool_exec(c->pread_pool, reqs, miss_n);
        }

        if (!async_io) {
            c->stats.io_ms_total += (now_ms() - t_io0);
        }
        c->stats.io_bytes_read += (uint64_t)miss_n * PR_EXPERT_BYTES;

        if (!io_ok) {
            /* Clean up failed miss slots */
            os_unfair_lock_lock(&c->lock);
            for (uint32_t m = 0; m < miss_n; m++) {
                SlabChunk *ch = &c->chunks[misses[m].cid];
                SlotMeta *sm = &ch->slots[misses[m].sid];
                if (c->expert_to_slot[misses[m].expert_id] == pack_slot(misses[m].cid, misses[m].sid)) {
                    c->expert_to_slot[misses[m].expert_id] = -1;
                }
                sm->expert_id = -1;
                sm->state = SLOT_EMPTY;
                sm->pin_count = 0;
                ch->live_slots--;
                ch->pinned_refs--;
            }
            os_unfair_lock_unlock(&c->lock);
            return false;
        }
    }

    /* Mark newly loaded slots resident */
    os_unfair_lock_lock(&c->lock);
    for (uint32_t m = 0; m < miss_n; m++) {
        c->chunks[misses[m].cid].slots[misses[m].sid].state = SLOT_RESIDENT;
    }
    os_unfair_lock_unlock(&c->lock);
    return true;
}

void pr_cache_release_layer(PrExpertCache *c, const PrLayerAcquire *acq) {
    if (!c || !acq) return;
    uint32_t to_finalize[PR_ACTIVE_EXPERTS_PER_TOK];
    uint32_t fin_n = 0;

    os_unfair_lock_lock(&c->lock);
    for (uint32_t i = 0; i < acq->count; i++) {
        if (acq->packed_slots[i] < 0) continue; /* Tier 3 prefill ring slot */
        uint32_t cid = unpack_chunk(acq->packed_slots[i]);
        uint32_t sid = unpack_slot(acq->packed_slots[i]);
        SlabChunk *ch = &c->chunks[cid];
        if (ch->slots[sid].pin_count > 0) ch->slots[sid].pin_count--;
        if (ch->pinned_refs > 0) ch->pinned_refs--;
        if (ch->draining && ch->pinned_refs == 0) {
            bool dup = false;
            for (uint32_t k = 0; k < fin_n; k++) {
                if (to_finalize[k] == cid) { dup = true; break; }
            }
            if (!dup) to_finalize[fin_n++] = cid;
        }
    }
    os_unfair_lock_unlock(&c->lock);

    for (uint32_t k = 0; k < fin_n; k++) {
        finalize_chunk_release(c, to_finalize[k]);
    }
}

void pr_cache_on_token_done(PrExpertCache *c) {
    if (!c) return;
    os_unfair_lock_lock(&c->lock);
    c->token_count++;
    if (c->cfg.evict_policy == PR_EVICT_CLOCK_LFU &&
        (c->token_count % c->cfg.age_interval_tokens) == 0) {
        for (uint32_t cid = 0; cid < PR_MAX_CHUNKS; cid++) {
            SlabChunk *ch = &c->chunks[cid];
            if (!ch->allocated || ch->is_volatile) continue;
            for (uint32_t s = 0; s < PR_SLOTS_PER_CHUNK; s++) {
                ch->slots[s].freq >>= 1;
            }
        }
    }
    os_unfair_lock_unlock(&c->lock);
}

bool pr_cache_stream_prefill_batch(
    PrExpertCache  *c,
    const uint32_t *expert_ids,
    uint32_t        count
) {
    if (!c || !expert_ids || count == 0 || !c->prefill_buf) return false;
    uint32_t step = c->prefill_ring_slots;
    if (step == 0 || step > PR_PREFILL_RING_HALF) step = PR_PREFILL_RING_HALF;

    for (uint32_t off = 0; off < count; off += step) {
        uint32_t batch = (count - off < step) ? (count - off) : step;
        if (c->metal_io) {
            PrIOReadReq reqs[PR_PREFILL_RING_HALF];
            for (uint32_t i = 0; i < batch; i++) {
                reqs[i].dst_buf = c->prefill_buf;
                reqs[i].dst_offset = (uint64_t)i * PR_EXPERT_BYTES;
                reqs[i].file_offset = (uint64_t)expert_ids[off + i] * PR_EXPERT_BYTES;
                reqs[i].size = PR_EXPERT_BYTES;
            }
            if (!pr_metal_io_load_batch(c->metal_io, reqs, batch, NULL, 0, NULL, 0, true)) {
                return false;
            }
        } else if (c->pread_pool && c->prefill_slab.ptr) {
            PrPreadReq reqs[PR_PREFILL_RING_HALF];
            uint8_t *base = (uint8_t *)c->prefill_slab.ptr;
            for (uint32_t i = 0; i < batch; i++) {
                reqs[i].dst = base + (uint64_t)i * PR_EXPERT_BYTES;
                reqs[i].file_offset = (uint64_t)expert_ids[off + i] * PR_EXPERT_BYTES;
                reqs[i].size = PR_EXPERT_BYTES;
            }
            if (!pr_pread_pool_exec(c->pread_pool, reqs, batch)) {
                return false;
            }
        }
    }
    return true;
}

bool pr_cache_acquire_prefill_layer(
    PrExpertCache  *c,
    const uint32_t *expert_ids,
    uint32_t        count,
    bool            async_io,
    PrLayerAcquire *out
) {
    if (!c || !expert_ids || !out || count == 0 || count > PR_ACTIVE_EXPERTS_PER_TOK || !c->prefill_buf) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->count = count;

    uint64_t ring_gpu = pr_metal_buf_gpu_addr(c->prefill_buf);
    PrIOReadReq reqs[PR_ACTIVE_EXPERTS_PER_TOK];
    PrPreadReq  preqs[PR_ACTIVE_EXPERTS_PER_TOK];
    uint32_t miss_n = 0;

    /* Check if any requested expert is ALREADY resident in Tier 2 (free hit without evicting!);
     * route only misses into the double-buffered Tier 3 prefill ring so Tier 2 decode experts stay untouched! */
    os_unfair_lock_lock(&c->lock);
    uint32_t ring_base = (c->prefill_ring_phase & 1u) * PR_ACTIVE_EXPERTS_PER_TOK;
    c->prefill_ring_phase ^= 1u;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t eid = expert_ids[i];
        out->expert_ids[i] = eid;
        out->packed_slots[i] = -1; /* -1 marks Tier 3 ring slot (not pinned in Tier 2) */
        if (eid < PR_TOTAL_EXPERTS && c->lifetime_hits[eid] < UINT32_MAX) c->lifetime_hits[eid]++;

        int32_t packed = (eid < PR_TOTAL_EXPERTS) ? c->expert_to_slot[eid] : -1;
        bool hit = false;
        if (packed >= 0 && c->cfg.backend == PR_BACKEND_PATH_A) {
            uint32_t cid = unpack_chunk(packed);
            uint32_t sid = unpack_slot(packed);
            SlabChunk *ch = &c->chunks[cid];
            if (ch->allocated && !ch->draining && !ch->is_volatile &&
                ch->slots[sid].expert_id == (int32_t)eid &&
                ch->slots[sid].state == SLOT_RESIDENT) {
                ch->slots[sid].pin_count++;
                ch->pinned_refs++;
                out->packed_slots[i] = packed;
                out->gpu_addrs[i] = ch->gpu_base + (uint64_t)sid * PR_EXPERT_BYTES;
                bool dup = false;
                for (size_t k = 0; k < out->unique_chunk_count; k++) {
                    if (out->chunks[k] == ch->metal_buf) { dup = true; break; }
                }
                if (!dup) out->chunks[out->unique_chunk_count++] = ch->metal_buf;
                c->stats.hits++;
                hit = true;
            }
        }
        if (!hit) {
            uint32_t rslot = ring_base + miss_n;
            out->gpu_addrs[i] = ring_gpu + (uint64_t)rslot * PR_EXPERT_BYTES;
            reqs[miss_n].dst_buf = c->prefill_buf;
            reqs[miss_n].dst_offset = (uint64_t)rslot * PR_EXPERT_BYTES;
            reqs[miss_n].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
            reqs[miss_n].size = PR_EXPERT_BYTES;
            if (c->prefill_slab.ptr) {
                preqs[miss_n].dst = (uint8_t *)c->prefill_slab.ptr + (uint64_t)rslot * PR_EXPERT_BYTES;
                preqs[miss_n].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
                preqs[miss_n].size = PR_EXPERT_BYTES;
            }
            miss_n++;
            c->stats.misses++;
        }
        c->stats.total_lookups++;
    }
    os_unfair_lock_unlock(&c->lock);

    out->miss_count = miss_n;
    if (miss_n == 0) return true;

    /* Ensure prefill_buf is in resident chunks list */
    bool dup = false;
    for (size_t k = 0; k < out->unique_chunk_count; k++) {
        if (out->chunks[k] == c->prefill_buf) { dup = true; break; }
    }
    if (!dup && out->unique_chunk_count < PR_ACTIVE_EXPERTS_PER_TOK) {
        out->chunks[out->unique_chunk_count++] = c->prefill_buf;
    }

    if (c->metal_io) {
        uint64_t sig = pr_metal_event_next_value(c->io_event);
        out->io_signal_val = sig;
        if (!pr_metal_io_load_batch(c->metal_io, reqs, miss_n, NULL, 0, c->io_event, sig, !async_io)) {
            pr_cache_release_layer(c, out);
            return false;
        }
    } else if (c->pread_pool) {
        if (!pr_pread_pool_exec(c->pread_pool, preqs, miss_n)) {
            pr_cache_release_layer(c, out);
            return false;
        }
    }
    c->stats.io_bytes_read += (uint64_t)miss_n * PR_EXPERT_BYTES;
    return true;
}

bool pr_cache_pin_if_resident(PrExpertCache *c, uint32_t expert_id, bool touch_lfu,
                              uint64_t *out_gpu_addr, PrMetalBuf **out_chunk_buf,
                              int32_t *out_packed) {
    if (!c || expert_id >= PR_TOTAL_EXPERTS || c->cfg.backend != PR_BACKEND_PATH_A) return false;
    os_unfair_lock_lock(&c->lock);
    if (c->lifetime_hits[expert_id] < UINT32_MAX) c->lifetime_hits[expert_id]++;
    c->stats.total_lookups++;
    int32_t packed = c->expert_to_slot[expert_id];
    if (packed >= 0) {
        uint32_t cid = unpack_chunk(packed);
        uint32_t sid = unpack_slot(packed);
        SlabChunk *ch = &c->chunks[cid];
        if (ch->allocated && !ch->draining && !ch->is_volatile &&
            ch->slots[sid].expert_id == (int32_t)expert_id &&
            ch->slots[sid].state == SLOT_RESIDENT) {
            if (touch_lfu) {
                if (ch->slots[sid].freq < 255u) ch->slots[sid].freq++;
                ch->slots[sid].last_tick = ++c->tick;
            }
            ch->slots[sid].pin_count++;
            ch->pinned_refs++;
            if (out_gpu_addr)  *out_gpu_addr  = ch->gpu_base + (uint64_t)sid * PR_EXPERT_BYTES;
            if (out_chunk_buf) *out_chunk_buf = ch->metal_buf;
            if (out_packed)    *out_packed    = packed;
            c->stats.hits++;
            os_unfair_lock_unlock(&c->lock);
            return true;
        }
    }
    c->stats.misses++;
    os_unfair_lock_unlock(&c->lock);
    return false;
}

void pr_cache_unpin_packed(PrExpertCache *c, int32_t packed) {
    if (!c || packed < 0) return;
    bool need_fin = false;
    uint32_t cid = unpack_chunk(packed);
    uint32_t sid = unpack_slot(packed);
    os_unfair_lock_lock(&c->lock);
    SlabChunk *ch = &c->chunks[cid];
    if (ch->slots[sid].pin_count > 0) ch->slots[sid].pin_count--;
    if (ch->pinned_refs > 0) ch->pinned_refs--;
    if (ch->draining && ch->pinned_refs == 0) need_fin = true;
    os_unfair_lock_unlock(&c->lock);
    if (need_fin) finalize_chunk_release(c, cid);
}

bool pr_cache_load_prefill_ring_batch(PrExpertCache *c, const uint32_t *expert_ids,
                                      uint32_t count, uint32_t ring_half, bool async_io,
                                      uint64_t *out_gpu_addrs, PrMetalBuf **out_ring_buf,
                                      uint64_t *out_sig_val) {
    if (!c || !expert_ids || count == 0 || count > PR_PREFILL_RING_HALF || !c->prefill_buf) {
        return false;
    }
    uint32_t ring_base = (ring_half & 1u) * PR_PREFILL_RING_HALF;
    uint64_t ring_gpu  = pr_metal_buf_gpu_addr(c->prefill_buf);
    if (out_ring_buf) *out_ring_buf = c->prefill_buf;
    if (out_sig_val)  *out_sig_val  = 0;

    PrIOReadReq reqs[PR_PREFILL_RING_HALF];
    PrPreadReq  preqs[PR_PREFILL_RING_HALF];
    for (uint32_t i = 0; i < count; i++) {
        uint32_t rslot = ring_base + i;
        if (out_gpu_addrs) out_gpu_addrs[i] = ring_gpu + (uint64_t)rslot * PR_EXPERT_BYTES;
        reqs[i].dst_buf     = c->prefill_buf;
        reqs[i].dst_offset  = (uint64_t)rslot * PR_EXPERT_BYTES;
        reqs[i].file_offset = (uint64_t)expert_ids[i] * PR_EXPERT_BYTES;
        reqs[i].size        = PR_EXPERT_BYTES;
        if (c->prefill_slab.ptr) {
            preqs[i].dst         = (uint8_t *)c->prefill_slab.ptr + (uint64_t)rslot * PR_EXPERT_BYTES;
            preqs[i].file_offset = (uint64_t)expert_ids[i] * PR_EXPERT_BYTES;
            preqs[i].size        = PR_EXPERT_BYTES;
        }
    }

    if (c->metal_io) {
        PrMetalEvent *ev = c->prefill_io_event[ring_half & 1u];
        uint64_t sig = pr_metal_event_next_value(ev);
        if (out_sig_val) *out_sig_val = sig;
        if (!pr_metal_io_load_batch(c->metal_io, reqs, count, NULL, 0, ev, sig, !async_io)) {
            return false;
        }
    } else if (c->pread_pool) {
        if (!pr_pread_pool_exec(c->pread_pool, preqs, count)) return false;
    }
    c->stats.io_bytes_read += (uint64_t)count * PR_EXPERT_BYTES;
    return true;
}

bool pr_cache_admit_and_load_batch(PrExpertCache *c, const uint32_t *expert_ids, uint32_t count,
                                   bool async_io, uint64_t *out_gpu_addrs,
                                   PrMetalBuf **out_chunk_bufs, int32_t *out_packed,
                                   uint64_t *out_sig_val) {
    if (!c || !expert_ids || count == 0 || count > PR_PREFILL_RING_HALF ||
        c->cfg.backend != PR_BACKEND_PATH_A || !out_packed) {
        return false;
    }
    if (out_sig_val) *out_sig_val = 0;

    PrIOReadReq reqs[PR_PREFILL_RING_HALF];
    PrPreadReq  preqs[PR_PREFILL_RING_HALF];
    typedef struct {
        bool     was_new;     /* true: newly admitted slot; false: pinned pre-existing resident hit */
        bool     had_victim;  /* true: displaced a previously resident victim (restorable if no DMA ran) */
        SlotMeta prev_meta;
        int32_t  new_eid;
    } AdmitUndo;
    AdmitUndo undo[PR_PREFILL_RING_HALF];
    bool dma_started = false;

    os_unfair_lock_lock(&c->lock);
    uint32_t admitted = 0;
    uint32_t io_n = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t eid = expert_ids[i];
        if (eid >= PR_TOTAL_EXPERTS) goto fail_rollback;
        /* Handle pre-existing or duplicate global IDs: pin without modifying metadata */
        int32_t existing = c->expert_to_slot[eid];
        if (existing >= 0) {
            uint32_t ecid = unpack_chunk(existing);
            uint32_t esid = unpack_slot(existing);
            SlabChunk *ech = &c->chunks[ecid];
            if (ech->allocated && !ech->draining && !ech->is_volatile &&
                ech->slots[esid].expert_id == (int32_t)eid &&
                ech->slots[esid].state == SLOT_RESIDENT) {
                ech->slots[esid].pin_count++;
                ech->pinned_refs++;
                out_packed[i] = existing;
                if (out_gpu_addrs)  out_gpu_addrs[i]  = ech->gpu_base + (uint64_t)esid * PR_EXPERT_BYTES;
                if (out_chunk_bufs) out_chunk_bufs[i] = ech->metal_buf;
                undo[i] = (AdmitUndo){ .was_new = false, .had_victim = false, .new_eid = (int32_t)eid };
                admitted++;
                continue;
            }
        }
        uint32_t vcid = 0, vsid = 0;
        if (!pick_victim_locked(c, &vcid, &vsid)) goto fail_rollback;

        SlabChunk *ch = &c->chunks[vcid];
        SlotMeta  *s  = &ch->slots[vsid];
        bool had_victim = (s->state == SLOT_RESIDENT && s->expert_id >= 0);
        undo[i] = (AdmitUndo){
            .was_new    = true,
            .had_victim = had_victim,
            .prev_meta  = *s,
            .new_eid    = (int32_t)eid,
        };
        if (had_victim) {
            if (c->expert_to_slot[s->expert_id] == pack_slot(vcid, vsid)) {
                c->expert_to_slot[s->expert_id] = -1;
            }
            c->stats.evictions++;
        } else {
            ch->live_slots++;
        }

        s->expert_id = (int32_t)eid;
        s->state     = SLOT_RESIDENT;
        s->freq      = 1;
        s->pin_count = 1;
        s->last_tick = ++c->tick;
        ch->pinned_refs++;
        int32_t pk = pack_slot(vcid, vsid);
        c->expert_to_slot[eid] = pk;

        out_packed[i] = pk;
        if (out_gpu_addrs)  out_gpu_addrs[i]  = ch->gpu_base + (uint64_t)vsid * PR_EXPERT_BYTES;
        if (out_chunk_bufs) out_chunk_bufs[i] = ch->metal_buf;

        reqs[io_n].dst_buf     = ch->metal_buf;
        reqs[io_n].dst_offset  = (uint64_t)vsid * PR_EXPERT_BYTES;
        reqs[io_n].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
        reqs[io_n].size        = PR_EXPERT_BYTES;
        if (ch->vm_slab.ptr) {
            preqs[io_n].dst         = (uint8_t *)ch->vm_slab.ptr + (uint64_t)vsid * PR_EXPERT_BYTES;
            preqs[io_n].file_offset = (uint64_t)eid * PR_EXPERT_BYTES;
            preqs[io_n].size        = PR_EXPERT_BYTES;
        }
        io_n++;
        admitted++;
    }
    os_unfair_lock_unlock(&c->lock);

    bool io_ok = true;
    if (io_n > 0) {
        dma_started = true;
        if (c->metal_io) {
            PrMetalEvent *ev = c->prefill_io_event[0];
            uint64_t sig = pr_metal_event_next_value(ev);
            if (out_sig_val) *out_sig_val = sig;
            io_ok = pr_metal_io_load_batch(c->metal_io, reqs, io_n, NULL, 0, ev, sig, !async_io);
        } else if (c->pread_pool) {
            io_ok = pr_pread_pool_exec(c->pread_pool, preqs, io_n);
        }
    }
    if (!io_ok) {
        os_unfair_lock_lock(&c->lock);
        goto fail_rollback;
    }
    c->stats.io_bytes_read += (uint64_t)io_n * PR_EXPERT_BYTES;
    return true;

fail_rollback:
    /* Reverse-order exact undo:
     *   - Pre-existing resident hits: only release our pin (never clear or evict!).
     *   - Newly admitted slots before DMA started: restore displaced victim metadata & mapping intact.
     *   - Newly admitted slots after DMA failed: clear slot to SLOT_EMPTY (bytes may be partially written). */
    for (uint32_t j = admitted; j-- > 0;) {
        int32_t pk = out_packed[j];
        out_packed[j] = -1;
        if (pk < 0) continue;
        uint32_t cid = unpack_chunk(pk);
        uint32_t sid = unpack_slot(pk);
        SlabChunk *ch = &c->chunks[cid];
        SlotMeta  *s  = &ch->slots[sid];
        if (s->pin_count > 0) s->pin_count--;
        if (ch->pinned_refs > 0) ch->pinned_refs--;

        if (!undo[j].was_new) {
            continue;
        }
        if (undo[j].new_eid >= 0 && c->expert_to_slot[undo[j].new_eid] == pk) {
            c->expert_to_slot[undo[j].new_eid] = -1;
        }
        if (!dma_started && undo[j].had_victim) {
            *s = undo[j].prev_meta;
            s->pin_count = 0;
            if (s->expert_id >= 0) c->expert_to_slot[s->expert_id] = pk;
            if (c->stats.evictions > 0) c->stats.evictions--;
        } else {
            s->expert_id = -1;
            s->state     = SLOT_EMPTY;
            s->freq      = 0;
            if (ch->live_slots > 0) ch->live_slots--;
        }
    }
    os_unfair_lock_unlock(&c->lock);
    return false;
}

#define PR_PROFILE_MAGIC 0x46525050u /* "PPRF" */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t total_experts;
    uint32_t _pad;
} PrProfileHeader;

typedef struct {
    uint32_t eid;
    uint32_t count;
} PrFreqPair;

static int cmp_freq_desc(const void *a, const void *b) {
    uint32_t ca = ((const PrFreqPair *)a)->count;
    uint32_t cb = ((const PrFreqPair *)b)->count;
    return (ca > cb) ? -1 : (ca < cb ? 1 : 0);
}

bool pr_cache_save_profile(const PrExpertCache *c, const char *path) {
    if (!c || !path || !path[0]) return false;
    char tmp_path[1040];
    int n_wr = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    if (n_wr <= 0 || (size_t)n_wr >= sizeof(tmp_path)) return false;
    FILE *f = fopen(tmp_path, "wb");
    if (!f) return false;
    PrProfileHeader hdr = {
        .magic = PR_PROFILE_MAGIC, .version = 1, .total_experts = PR_TOTAL_EXPERTS
    };
    bool ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
              (fwrite(c->lifetime_hits, sizeof(uint32_t), PR_TOTAL_EXPERTS, f) == PR_TOTAL_EXPERTS);
    if (fclose(f) != 0) ok = false;
    if (!ok) { remove(tmp_path); return false; }
    if (rename(tmp_path, path) != 0) { remove(tmp_path); return false; }
    return true;
}

uint32_t pr_cache_load_and_preload(PrExpertCache *c, const char *path, uint32_t max_preload) {
    if (!c || !path) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    PrProfileHeader hdr;
    uint32_t counts[PR_TOTAL_EXPERTS];
    bool ok = (fread(&hdr, sizeof(hdr), 1, f) == 1) &&
              hdr.magic == PR_PROFILE_MAGIC && hdr.total_experts == PR_TOTAL_EXPERTS &&
              (fread(counts, sizeof(uint32_t), PR_TOTAL_EXPERTS, f) == PR_TOTAL_EXPERTS);
    fclose(f);
    if (!ok) return 0;

    PrFreqPair *pairs = malloc(PR_TOTAL_EXPERTS * sizeof(PrFreqPair));
    uint32_t non_zero = 0;
    for (uint32_t i = 0; i < PR_TOTAL_EXPERTS; i++) {
        c->lifetime_hits[i] = counts[i];
        if (counts[i] > 0) {
            pairs[non_zero].eid = i;
            pairs[non_zero].count = counts[i];
            non_zero++;
        }
    }
    qsort(pairs, non_zero, sizeof(PrFreqPair), cmp_freq_desc);

    uint32_t cap_slots = c->live_chunks * PR_SLOTS_PER_CHUNK;
    uint32_t to_load = non_zero;
    if (to_load > cap_slots) to_load = cap_slots;
    if (max_preload > 0 && to_load > max_preload) to_load = max_preload;

    uint32_t loaded = 0;
    for (uint32_t off = 0; off < to_load; off += PR_ACTIVE_EXPERTS_PER_TOK) {
        uint32_t batch = (to_load - off < PR_ACTIVE_EXPERTS_PER_TOK) ? (to_load - off) : PR_ACTIVE_EXPERTS_PER_TOK;
        uint32_t ids[PR_ACTIVE_EXPERTS_PER_TOK];
        for (uint32_t k = 0; k < batch; k++) ids[k] = pairs[off + k].eid;
        PrLayerAcquire acq;
        if (pr_cache_acquire_layer(c, ids, batch, false, &acq)) {
            pr_cache_release_layer(c, &acq);
            loaded += batch;
        }
    }
    /* Restore exact loaded lifetime counts and reset run stats so preload does not skew hit-rate */
    os_unfair_lock_lock(&c->lock);
    memcpy(c->lifetime_hits, counts, sizeof(counts));
    memset(&c->stats, 0, sizeof(c->stats));
    os_unfair_lock_unlock(&c->lock);
    free(pairs);
    return loaded;
}

/* Optional Path A hot-slot salvage: copy top hot slots out of draining chunk before release */
static void salvage_hot_slots_path_a(PrExpertCache *c, uint32_t drain_cid) {
    if (c->cfg.backend != PR_BACKEND_PATH_A) return;
    SlabChunk *src_ch = &c->chunks[drain_cid];
    if (!src_ch->vm_slab.ptr) return;

    for (uint32_t s = 0; s < PR_SLOTS_PER_CHUNK; s++) {
        os_unfair_lock_lock(&c->lock);
        SlotMeta *sm = &src_ch->slots[s];
        if (sm->state != SLOT_RESIDENT || sm->pin_count > 0 || sm->freq < 4 || sm->expert_id < 0) {
            os_unfair_lock_unlock(&c->lock);
            continue;
        }
        uint32_t dst_cid = 0, dst_sid = 0;
        if (!pick_victim_locked(c, &dst_cid, &dst_sid)) {
            os_unfair_lock_unlock(&c->lock);
            break;
        }
        SlabChunk *dst_ch = &c->chunks[dst_cid];
        SlotMeta *dm = &dst_ch->slots[dst_sid];
        if (dm->state == SLOT_RESIDENT && dm->freq >= sm->freq) {
            os_unfair_lock_unlock(&c->lock);
            continue; /* Surviving chunk is already hotter */
        }

        /* Unmap old destination expert and mark SLOT_LOADING BEFORE unlocking for memcpy
         * so concurrent lookups can NEVER read half-overwritten weights! */
        int32_t eid = sm->expert_id;
        uint8_t freq = sm->freq;
        uint64_t last_tick = sm->last_tick;
        int32_t old_dst_eid = dm->expert_id;
        if (old_dst_eid >= 0 && c->expert_to_slot[old_dst_eid] == pack_slot(dst_cid, dst_sid)) {
            c->expert_to_slot[old_dst_eid] = -1;
        } else if (old_dst_eid < 0) {
            dst_ch->live_slots++;
        }
        dm->expert_id = -1;
        dm->state = SLOT_LOADING;
        sm->pin_count++;
        src_ch->pinned_refs++;
        dm->pin_count++;
        dst_ch->pinned_refs++;
        void *src_ptr = (uint8_t *)src_ch->vm_slab.ptr + (uint64_t)s * PR_EXPERT_BYTES;
        void *dst_ptr = (uint8_t *)dst_ch->vm_slab.ptr + (uint64_t)dst_sid * PR_EXPERT_BYTES;
        os_unfair_lock_unlock(&c->lock);

        memcpy(dst_ptr, src_ptr, PR_EXPERT_BYTES);

        os_unfair_lock_lock(&c->lock);
        dm->expert_id = eid;
        dm->state = SLOT_RESIDENT;
        dm->freq = freq;
        dm->last_tick = last_tick;
        dm->pin_count--;
        dst_ch->pinned_refs--;

        c->expert_to_slot[eid] = pack_slot(dst_cid, dst_sid);
        sm->expert_id = -1;
        sm->state = SLOT_EMPTY;
        sm->pin_count--;
        src_ch->pinned_refs--;
        if (src_ch->live_slots > 0) src_ch->live_slots--;
        c->stats.salvaged_slots++;
        os_unfair_lock_unlock(&c->lock);
    }
}

void pr_cache_handle_pressure(PrExpertCache *c, PrPressureLevel level) {
    if (!c) return;
    uint32_t victims[PR_MAX_CHUNKS];
    uint32_t victim_n = 0;

    os_unfair_lock_lock(&c->lock);
    if (level == PR_PRESSURE_CRITICAL) {
        c->target_chunks = c->cfg.min_chunks;
    } else if (level == PR_PRESSURE_WARN) {
        uint32_t next = (c->live_chunks * 3) / 4;
        if (next == c->live_chunks && next > c->cfg.min_chunks) next--;
        c->target_chunks = (next < c->cfg.min_chunks) ? c->cfg.min_chunks : next;
    } else {
        os_unfair_lock_unlock(&c->lock);
        return;
    }

    while (c->live_chunks > c->target_chunks) {
        /* Pick coldest non-draining allocated chunk */
        int best_cid = -1;
        uint64_t best_heat = UINT64_MAX;
        for (uint32_t cid = 0; cid < PR_MAX_CHUNKS; cid++) {
            SlabChunk *ch = &c->chunks[cid];
            if (!ch->allocated || ch->draining || ch->is_volatile) continue;
            uint64_t heat = 0;
            for (uint32_t s = 0; s < PR_SLOTS_PER_CHUNK; s++) {
                if (ch->slots[s].state == SLOT_RESIDENT) heat += ch->slots[s].freq;
            }
            if (ch->pinned_refs > 0) heat += 100000; /* Bias toward immediately releasable */
            if (heat < best_heat) {
                best_heat = heat;
                best_cid = (int)cid;
            }
        }
        if (best_cid < 0) break;
        SlabChunk *ch = &c->chunks[best_cid];
        ch->draining = true;
        c->live_chunks--;
        victims[victim_n++] = (uint32_t)best_cid;
    }
    os_unfair_lock_unlock(&c->lock);

    for (uint32_t i = 0; i < victim_n; i++) {
        if (level == PR_PRESSURE_WARN && c->cfg.backend == PR_BACKEND_PATH_A) {
            salvage_hot_slots_path_a(c, victims[i]);
        }
        finalize_chunk_release(c, victims[i]);
    }
}

bool pr_cache_try_grow_chunk(PrExpertCache *c) {
    if (!c) return false;
    os_unfair_lock_lock(&c->lock);
    if (c->live_chunks >= c->cfg.max_chunks) {
        os_unfair_lock_unlock(&c->lock);
        return false;
    }

    /* First check if a volatile chunk can be revived */
    for (uint32_t cid = 0; cid < PR_MAX_CHUNKS; cid++) {
        SlabChunk *ch = &c->chunks[cid];
        if (ch->allocated && ch->is_volatile && !ch->draining) {
            PrMetalBuf  *b = ch->metal_buf;
            PrMetalHeap *h = ch->heap;
            PrVmSlab     v = ch->vm_slab;
            os_unfair_lock_unlock(&c->lock);

            PrPurgeState prev = PR_PURGE_NONVOLATILE;
            if (b) prev = pr_metal_buf_set_purgeable(b, PR_PURGE_NONVOLATILE);
            if (h) prev = pr_metal_heap_set_purgeable(h, PR_PURGE_NONVOLATILE);
            if (v.ptr) pr_vm_slab_mark_reuse(&v);

            os_unfair_lock_lock(&c->lock);
            if (prev == PR_PURGE_EMPTY) {
                c->stats.volatile_reclaimed_chunks++;
            }
            for (uint32_t s = 0; s < PR_SLOTS_PER_CHUNK; s++) {
                ch->slots[s].expert_id = -1;
                ch->slots[s].state = SLOT_EMPTY;
                ch->slots[s].freq = 0;
            }
            ch->live_slots = 0;
            ch->is_volatile = false;
            c->live_chunks++;
            c->target_chunks = c->live_chunks;
            os_unfair_lock_unlock(&c->lock);
            return true;
        }
    }

    /* Otherwise allocate a fresh chunk */
    for (uint32_t cid = 0; cid < PR_MAX_CHUNKS; cid++) {
        if (!c->chunks[cid].allocated) {
            bool ok = alloc_chunk_locked(c, cid);
            if (ok) c->target_chunks = c->live_chunks;
            os_unfair_lock_unlock(&c->lock);
            return ok;
        }
    }
    os_unfair_lock_unlock(&c->lock);
    return false;
}

uint32_t pr_cache_live_chunks(const PrExpertCache *c) {
    return c ? c->live_chunks : 0;
}

uint32_t pr_cache_resident_experts(const PrExpertCache *c) {
    if (!c) return 0;
    uint32_t total = 0;
    for (uint32_t cid = 0; cid < PR_MAX_CHUNKS; cid++) {
        if (c->chunks[cid].allocated && !c->chunks[cid].draining && !c->chunks[cid].is_volatile) {
            total += c->chunks[cid].live_slots;
        }
    }
    return total;
}

PrMetalBuf *pr_cache_sparse_buffer(const PrExpertCache *c) {
    return c ? c->sparse_buf : NULL;
}

PrMetalEvent *pr_cache_io_event(const PrExpertCache *c) {
    return c ? c->io_event : NULL;
}

PrMetalEvent *pr_cache_prefill_io_event(const PrExpertCache *c, uint32_t ring_half) {
    return c ? c->prefill_io_event[ring_half & 1u] : NULL;
}

bool pr_cache_consume_io_error(PrExpertCache *c) {
    if (!c || !c->metal_io) return false;
    if (!pr_metal_io_consume_errors(c->metal_io)) return false;

    /* An async disk read failed: unmap all cached experts and clear unpinned slots
     * so corrupted/zeroed weights can never stay resident as valid. */
    os_unfair_lock_lock(&c->lock);
    for (uint32_t e = 0; e < PR_TOTAL_EXPERTS; e++) {
        c->expert_to_slot[e] = -1;
    }
    for (uint32_t cid = 0; cid < PR_MAX_CHUNKS; cid++) {
        SlabChunk *ch = &c->chunks[cid];
        if (!ch->allocated) continue;
        for (uint32_t s = 0; s < PR_SLOTS_PER_CHUNK; s++) {
            SlotMeta *sm = &ch->slots[s];
            if (sm->state != SLOT_EMPTY && sm->pin_count == 0) {
                sm->expert_id = -1;
                sm->state = SLOT_EMPTY;
                sm->freq = 0;
                if (ch->live_slots > 0) ch->live_slots--;
            }
        }
    }
    os_unfair_lock_unlock(&c->lock);
    return true;
}

void pr_cache_get_stats(const PrExpertCache *c, PrCacheStats *out) {
    if (!c || !out) return;
    *out = c->stats;
}

void pr_cache_reset_stats(PrExpertCache *c) {
    if (!c) return;
    memset(&c->stats, 0, sizeof(c->stats));
}
