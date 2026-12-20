/*
 * Poisson Rouge — 44-Block NemoChonk-Nano-95B-A7B-Preview Inference Engine (M3)
 *
 * Ties together:
 *   - Tier 1: Pinned BF16 trunk (trunk.bin loaded zero-copy into one Metal buffer)
 *             + disk-offloaded tok_embeddings.bin (6 KiB pread per token, saves 1.50 GiB RAM)
 *   - Tier 2: Dynamic Clock-LFU expert cache (Path A Mach VM + MTLIO + MEMORYPRESSURE hook)
 *   - Tier 3: Scratch activation buffers
 *   - Tier 4: 32 GDP recurrent + conv1d states (~30 MiB) + 8 SparseMQA KV caches
 *   - Exact pre-mixer Shortcut-MoE overlap via MTLSharedEvent
 */

#include "model.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "metal_backend.h"
#include "metal_kernels.h"
#include "shared_types.h"
#include "vm_slab.h"

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) / 1e6;
}

static bool pread_exact(int fd, void *dst, size_t nbytes, off_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t rem = nbytes;
    while (rem > 0) {
        /* macOS pread() returns EINVAL if count > INT32_MAX (2 GiB); chunk at 64 MiB */
        size_t chunk = (rem > (64u << 20)) ? (64u << 20) : rem;
        ssize_t n = pread(fd, p, chunk, off);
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

/* Pre-resolved byte offset + dtype (BF16 or MXFP8 E4M3) for 2D trunk weight matrices */
typedef struct {
    uint64_t off;
    uint32_t dtype;
} PrMatRef;

static inline void enc_trunk_matvec(PrCmdBatch *b, PrMetalBuf *trunk, PrMatRef ref,
                                    PrMetalBuf *x, const PrBf16MatvecArgs *args, PrMetalBuf *out) {
    if (ref.dtype == PR_DTYPE_FP8_E4M3) {
        pr_enc_fp8_matvec(b, trunk, ref.off, x, args, out);
    } else {
        pr_enc_bf16_matvec(b, trunk, ref.off, x, args, out);
    }
}

/* Pre-resolved byte offsets into trunk_buf for each block type */
typedef struct {
    uint64_t read_logit, norm, ret_logit, write_logit;
    PrMatRef wq, wk, wv, wo, wo_gate, w_beta, w_decay;
    uint64_t q_conv, k_conv, v_conv;
    uint64_t A_log, dt_bias, o_norm;
} GdpOffsets;

typedef struct {
    uint64_t read_logit, norm, ret_logit, write_logit;
    PrMatRef wq, wk, wv, wo;
    uint64_t idx_q_norm_w, idx_q_norm_b;
    PrMatRef idx_wq_b, idx_wk;
    uint64_t idx_k_norm_w, idx_k_norm_b;
    PrMatRef idx_w_proj;
} SparseMqaOffsets;

typedef struct {
    uint64_t read_logit, norm, ret_logit, write_logit;
    PrMatRef w1, w2;
} DenseOffsets;

typedef struct {
    uint64_t sc_read_logit, sc_pre_norm;
    PrMatRef gate;
    uint64_t router_biases;
    PrMatRef down_proj;
    uint64_t routed_norm;
    PrMatRef up_proj;
    uint64_t ffn_read_logit, ffn_norm, ffn_ret_logit, ffn_write_logit;
    PrMatRef shared_w1, shared_w2;
} MoeOffsets;

typedef struct {
    PrBlockDesc      desc;
    GdpOffsets       gdp;
    SparseMqaOffsets mqa;
    DenseOffsets     dense;
    MoeOffsets       moe;
} BlockWeights;

struct PrModel {
    PrMetalCtx    *mctx;
    PrKernelCtx   *kctx;
    PrExpertCache *cache;
    PrTrunkHeader  hdr;
    PrEmbedHeader  embed_hdr;
    int            embed_fd;

    /* Tier 1: Pinned Trunk (single contiguous zero-copy Mach VM Metal buffer) */
    PrVmSlab       trunk_slab;
    PrMetalBuf    *trunk_buf;
    uint64_t       off_final_read_logit;
    uint64_t       off_final_norm;
    PrMatRef       mat_lm_head;
    BlockWeights   blocks[PR_NUM_BLOCKS];
    uint32_t       n_blocks;
    uint32_t       preloaded_experts;

    /* Tier 3: Ephemeral GPU activation buffers (reused across all 44 blocks) */
    PrMetalBuf    *embed_row_buf;   /* [dim] BF16 (6 KiB) */
    PrMetalBuf    *streams_buf;     /* [3, dim] FP32 */
    PrMetalBuf    *x_norm_buf;      /* [dim] FP32 */
    PrMetalBuf    *sub_out_buf;     /* [dim] FP32 */
    PrMetalBuf    *ffn_hid_buf;     /* [12288] FP32 (shared/dense intermediate) */

    /* Shortcut-MoE scratch */
    PrMetalBuf    *sc_norm_buf;     /* [dim] FP32 */
    PrMetalBuf    *router_logits;   /* [512] FP32 */
    PrMetalBuf    *router_ids;      /* [10] U32 (Shared: CPU reads top-10 IDs) */
    PrMetalBuf    *router_weights;  /* [10] FP32 (Shared) */
    PrMetalBuf    *latent_in_buf;   /* [768] FP32 */
    PrMetalBuf    *latent_norm_buf; /* [768] FP32 */
    PrMetalBuf    *moe_hid_buf;     /* [10, 4096] FP32 */
    PrMetalBuf    *latent_out_buf;  /* [768] FP32 */

    /* GDP scratch */
    PrMetalBuf    *gdp_q_raw, *gdp_k_raw, *gdp_v_raw;
    PrMetalBuf    *gdp_q, *gdp_k, *gdp_v;
    PrMetalBuf    *gdp_beta_raw, *gdp_decay_raw, *gdp_beta, *gdp_decay;
    PrMetalBuf    *gdp_gate, *gdp_o;

    /* SparseMQA + DSA Indexer scratch */
    PrMetalBuf    *mqa_q, *mqa_k, *mqa_v, *mqa_o;
    PrMetalBuf    *idx_qn, *idx_q, *idx_k_raw, *idx_k, *idx_w;
    PrMetalBuf    *dsa_scores, *dsa_sel_idx;

    /* Final logits (Shared so CPU sampler reads directly) */
    PrMetalBuf    *logits_buf;      /* [vocab_size] FP32 */

    /* Tier 4: Recurrent & KV states */
    PrMetalBuf    *gdp_states;      /* [32, 24, 128, 64] FP32 = 24.0 MiB */
    PrMetalBuf    *gdp_q_conv_st;   /* [32, 3, 3072] FP32 */
    PrMetalBuf    *gdp_k_conv_st;   /* [32, 3, 9216] FP32 */
    PrMetalBuf    *gdp_v_conv_st;   /* [32, 3, 4608] FP32 */

    uint32_t       max_seq_len;
    uint32_t       pos;
    PrMetalBuf    *kv_k_idx[8];     /* [max_seq, 128] FP32 per SparseMQA layer */
    PrMetalBuf    *kv_k[8];         /* [max_seq, 256] FP32 */
    PrMetalBuf    *kv_v[8];         /* [max_seq, 256] FP32 */
    uint32_t       n_mqa_layers;
    uint32_t       n_gdp_layers;
    uint32_t       available_experts_cap; /* For tiny synthetic tests */
};

/* Binary search sorted PrTensorEntry directory */
static const PrTensorEntry *find_tensor(const PrTensorEntry *entries, uint32_t n, const char *name) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(entries[mid].name, name);
        if (cmp == 0) return &entries[mid];
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static bool req_off(const PrTensorEntry *entries, uint32_t n, const char *name, uint64_t *out_off) {
    const PrTensorEntry *e = find_tensor(entries, n, name);
    if (!e) {
        fprintf(stderr, "[model] missing required tensor '%s' in trunk.bin\n", name);
        return false;
    }
    *out_off = e->offset;
    return true;
}

static bool req_layer_off(const PrTensorEntry *entries, uint32_t n, uint32_t layer,
                          const char *suffix, uint64_t *out_off) {
    char key[PR_TRUNK_NAME_MAX];
    snprintf(key, sizeof(key), "layers.%u.%s", layer, suffix);
    return req_off(entries, n, key, out_off);
}

static bool req_mat(const PrTensorEntry *entries, uint32_t n, const char *name, PrMatRef *out_ref) {
    const PrTensorEntry *e = find_tensor(entries, n, name);
    if (!e) {
        fprintf(stderr, "[model] missing required matrix '%s' in trunk.bin\n", name);
        return false;
    }
    out_ref->off = e->offset;
    out_ref->dtype = e->dtype;
    return true;
}

static bool req_layer_mat(const PrTensorEntry *entries, uint32_t n, uint32_t layer,
                          const char *suffix, PrMatRef *out_ref) {
    char key[PR_TRUNK_NAME_MAX];
    snprintf(key, sizeof(key), "layers.%u.%s", layer, suffix);
    return req_mat(entries, n, key, out_ref);
}

static void pressure_cb(PrPressureLevel level, void *user_ctx) {
    PrModel *m = (PrModel *)user_ctx;
    if (m && m->cache) {
        pr_cache_handle_pressure(m->cache, level);
    }
}

static bool parse_blocks_from_pattern(const char *pat, BlockWeights *blocks, uint32_t *out_n,
                                      uint32_t *out_gdp, uint32_t *out_mqa) {
    size_t len = strlen(pat);
    uint32_t nb = 0;
    int8_t gdp_ord = 0, mqa_ord = 0, moe_ord = 0, dense_ord = 0;
    size_t i = 0;
    while (i < len) {
        if (nb >= PR_NUM_BLOCKS) return false;
        PrBlockDesc *d = &blocks[nb].desc;
        d->ckpt_layer_idx = (uint16_t)i;
        d->gdp_idx = -1; d->mqa_idx = -1; d->moe_idx = -1; d->dense_idx = -1;

        char ch = pat[i];
        if (ch == 'M' && i + 1 < len && pat[i + 1] == 'E') {
            d->kind = PR_BLOCK_GDP_MOE;
            d->gdp_idx = gdp_ord++;
            d->moe_idx = moe_ord++;
            i += 2;
        } else if (ch == '*' && i + 1 < len && pat[i + 1] == 'E') {
            d->kind = PR_BLOCK_SPARSE_MQA_MOE;
            d->mqa_idx = mqa_ord++;
            d->moe_idx = moe_ord++;
            i += 2;
        } else if (ch == 'M') {
            d->kind = PR_BLOCK_GDP_ONLY;
            d->gdp_idx = gdp_ord++;
            i += 1;
        } else if (ch == '-') {
            d->kind = PR_BLOCK_DENSE_ONLY;
            d->dense_idx = dense_ord++;
            i += 1;
        } else {
            fprintf(stderr, "[model] unexpected char '%c' at pattern index %zu\n", ch, i);
            return false;
        }
        nb++;
    }
    *out_n = nb;
    *out_gdp = (uint32_t)gdp_ord;
    *out_mqa = (uint32_t)mqa_ord;
    return true;
}

static bool resolve_all_offsets(PrModel *m, const PrTensorEntry *entries, uint32_t n) {
    if (!req_off(entries, n, "wide_residual_readout.read_logit", &m->off_final_read_logit)) return false;
    if (!req_off(entries, n, "norm.weight", &m->off_final_norm)) return false;
    if (!req_mat(entries, n, "output.weight", &m->mat_lm_head)) return false;

    for (uint32_t b = 0; b < m->n_blocks; b++) {
        BlockWeights *bw = &m->blocks[b];
        uint32_t L = bw->desc.ckpt_layer_idx;
        PrBlockKind k = (PrBlockKind)bw->desc.kind;

        if (k == PR_BLOCK_GDP_ONLY || k == PR_BLOCK_GDP_MOE) {
            GdpOffsets *g = &bw->gdp;
            if (!req_layer_off(entries, n, L, "attention_connection.reader.read_logit", &g->read_logit)) return false;
            if (!req_layer_off(entries, n, L, "attention_norm.weight", &g->norm)) return false;
            if (!req_layer_off(entries, n, L, "attention_connection.writer.discount.retention_logit", &g->ret_logit)) return false;
            if (!req_layer_off(entries, n, L, "attention_connection.writer.write_logit", &g->write_logit)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wq.weight", &g->wq)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wk.weight", &g->wk)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wv.weight", &g->wv)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wo.weight", &g->wo)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wo_gate.weight", &g->wo_gate)) return false;
            if (!req_layer_mat(entries, n, L, "attention.w_beta.weight", &g->w_beta)) return false;
            if (!req_layer_mat(entries, n, L, "attention.w_decay.weight", &g->w_decay)) return false;
            if (!req_layer_off(entries, n, L, "attention.q_conv1d.weight", &g->q_conv)) return false;
            if (!req_layer_off(entries, n, L, "attention.k_conv1d.weight", &g->k_conv)) return false;
            if (!req_layer_off(entries, n, L, "attention.v_conv1d.weight", &g->v_conv)) return false;
            if (!req_layer_off(entries, n, L, "attention.decay.A_log", &g->A_log)) return false;
            if (!req_layer_off(entries, n, L, "attention.decay.dt_bias", &g->dt_bias)) return false;
            if (!req_layer_off(entries, n, L, "attention.o_norm.weight", &g->o_norm)) return false;
        }
        if (k == PR_BLOCK_SPARSE_MQA_MOE) {
            SparseMqaOffsets *s = &bw->mqa;
            if (!req_layer_off(entries, n, L, "attention_connection.reader.read_logit", &s->read_logit)) return false;
            if (!req_layer_off(entries, n, L, "attention_norm.weight", &s->norm)) return false;
            if (!req_layer_off(entries, n, L, "attention_connection.writer.discount.retention_logit", &s->ret_logit)) return false;
            if (!req_layer_off(entries, n, L, "attention_connection.writer.write_logit", &s->write_logit)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wq.weight", &s->wq)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wk.weight", &s->wk)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wv.weight", &s->wv)) return false;
            if (!req_layer_mat(entries, n, L, "attention.wo.weight", &s->wo)) return false;
            if (!req_layer_off(entries, n, L, "attention.indexer.q_input_norm.weight", &s->idx_q_norm_w)) return false;
            if (!req_layer_off(entries, n, L, "attention.indexer.q_input_norm.bias", &s->idx_q_norm_b)) return false;
            if (!req_layer_mat(entries, n, L, "attention.indexer.wq_b.weight", &s->idx_wq_b)) return false;
            if (!req_layer_mat(entries, n, L, "attention.indexer.wk.weight", &s->idx_wk)) return false;
            if (!req_layer_off(entries, n, L, "attention.indexer.k_norm.weight", &s->idx_k_norm_w)) return false;
            if (!req_layer_off(entries, n, L, "attention.indexer.k_norm.bias", &s->idx_k_norm_b)) return false;
            if (!req_layer_mat(entries, n, L, "attention.indexer.weights_proj.weight", &s->idx_w_proj)) return false;
        }
        if (k == PR_BLOCK_DENSE_ONLY) {
            DenseOffsets *d = &bw->dense;
            if (!req_layer_off(entries, n, L, "ffn_connection.reader.read_logit", &d->read_logit)) return false;
            if (!req_layer_off(entries, n, L, "ffn_norm.weight", &d->norm)) return false;
            if (!req_layer_off(entries, n, L, "ffn_connection.writer.discount.retention_logit", &d->ret_logit)) return false;
            if (!req_layer_off(entries, n, L, "ffn_connection.writer.write_logit", &d->write_logit)) return false;
            if (!req_layer_mat(entries, n, L, "ffn.ffn.w1.weight", &d->w1)) return false;
            if (!req_layer_mat(entries, n, L, "ffn.ffn.w2.weight", &d->w2)) return false;
        }
        if (k == PR_BLOCK_GDP_MOE || k == PR_BLOCK_SPARSE_MQA_MOE) {
            MoeOffsets *e = &bw->moe;
            if (!req_layer_off(entries, n, L, "shortcut_moe_reader.read_logit", &e->sc_read_logit)) return false;
            if (!req_layer_off(entries, n, L, "shortcut_moe_pre_norm.weight", &e->sc_pre_norm)) return false;
            if (!req_layer_mat(entries, n, L, "gate.weight", &e->gate)) return false;
            if (!req_layer_off(entries, n, L, "router_biases", &e->router_biases)) return false;
            if (!req_layer_mat(entries, n, L, "routed_expert_down_proj.weight", &e->down_proj)) return false;
            if (!req_layer_off(entries, n, L, "routed_expert_norm.weight", &e->routed_norm)) return false;
            if (!req_layer_mat(entries, n, L, "routed_expert_up_proj.weight", &e->up_proj)) return false;
            if (!req_layer_off(entries, n, L, "ffn_connection.reader.read_logit", &e->ffn_read_logit)) return false;
            if (!req_layer_off(entries, n, L, "ffn_norm.weight", &e->ffn_norm)) return false;
            if (!req_layer_off(entries, n, L, "ffn_connection.writer.discount.retention_logit", &e->ffn_ret_logit)) return false;
            if (!req_layer_off(entries, n, L, "ffn_connection.writer.write_logit", &e->ffn_write_logit)) return false;
            if (!req_layer_mat(entries, n, L, "shared_experts.w1.weight", &e->shared_w1)) return false;
            if (!req_layer_mat(entries, n, L, "shared_experts.w2.weight", &e->shared_w2)) return false;
        }
    }
    return true;
}

PrModel *pr_model_load(const PrModelConfig *cfg) {
    if (!cfg || !cfg->model_dir || !cfg->metallib_path) return NULL;
    PrModel *m = calloc(1, sizeof(PrModel));
    if (!m) return NULL;
    m->embed_fd = -1;
    m->max_seq_len = cfg->max_seq_len ? cfg->max_seq_len : 4096;

    m->mctx = pr_metal_init(NULL);
    if (!m->mctx) { pr_model_destroy(m); return NULL; }
    m->kctx = pr_kernels_init_with_ctx(m->mctx, cfg->metallib_path);
    if (!m->kctx) { pr_model_destroy(m); return NULL; }

    /* 1. Open and load trunk.bin into one contiguous zero-copy Mach VM Metal buffer */
    char trunk_path[512], embed_path[512], experts_path[512];
    snprintf(trunk_path,   sizeof(trunk_path),   "%s/trunk.bin", cfg->model_dir);
    snprintf(embed_path,   sizeof(embed_path),   "%s/tok_embeddings.bin", cfg->model_dir);
    snprintf(experts_path, sizeof(experts_path), "%s/experts.bin", cfg->model_dir);

    int tfd = open(trunk_path, O_RDONLY);
    if (tfd < 0) {
        fprintf(stderr, "[model] open('%s') failed: %s\n", trunk_path, strerror(errno));
        pr_model_destroy(m);
        return NULL;
    }
    if (!pread_exact(tfd, &m->hdr, sizeof(m->hdr), 0) ||
        m->hdr.magic != PR_TRUNK_MAGIC || m->hdr.version != PR_FORMAT_VERSION) {
        fprintf(stderr, "[model] invalid trunk.bin header\n");
        close(tfd);
        pr_model_destroy(m);
        return NULL;
    }

    PrTensorEntry *entries = calloc(m->hdr.n_tensors, sizeof(PrTensorEntry));
    if (!entries || !pread_exact(tfd, entries, (size_t)m->hdr.n_tensors * sizeof(PrTensorEntry), sizeof(m->hdr))) {
        free(entries);
        close(tfd);
        pr_model_destroy(m);
        return NULL;
    }

    if (!parse_blocks_from_pattern(m->hdr.hybrid_pattern, m->blocks, &m->n_blocks,
                                   &m->n_gdp_layers, &m->n_mqa_layers) ||
        !resolve_all_offsets(m, entries, m->hdr.n_tensors)) {
        free(entries);
        close(tfd);
        pr_model_destroy(m);
        return NULL;
    }
    free(entries);

    if (!pr_vm_slab_alloc(&m->trunk_slab, m->hdr.payload_bytes, PR_VM_ALLOC_VM_ALLOCATE)) {
        close(tfd);
        pr_model_destroy(m);
        return NULL;
    }
    if (!pread_exact(tfd, m->trunk_slab.ptr, (size_t)m->hdr.payload_bytes, (off_t)m->hdr.payload_offset)) {
        fprintf(stderr, "[model] failed reading trunk payload (%llu bytes)\n",
                (unsigned long long)m->hdr.payload_bytes);
        close(tfd);
        pr_model_destroy(m);
        return NULL;
    }
    close(tfd);

    m->trunk_buf = pr_metal_wrap_nocopy_buffer(m->mctx, m->trunk_slab.ptr, m->trunk_slab.length);
    if (!m->trunk_buf) { pr_model_destroy(m); return NULL; }

    /* 2. Open disk-offloaded tok_embeddings.bin (only 6 KiB read per token!) */
    m->embed_fd = open(embed_path, O_RDONLY);
    if (m->embed_fd < 0 || !pread_exact(m->embed_fd, &m->embed_hdr, sizeof(m->embed_hdr), 0) ||
        m->embed_hdr.magic != PR_EMBED_MAGIC) {
        fprintf(stderr, "[model] invalid tok_embeddings.bin\n");
        pr_model_destroy(m);
        return NULL;
    }

    /* 3. Attach Tier 2 Dynamic Expert Cache to experts.bin */
    off_t exp_size = 0;
    {
        int efd = open(experts_path, O_RDONLY);
        if (efd >= 0) {
            exp_size = lseek(efd, 0, SEEK_END);
            close(efd);
        }
    }
    m->available_experts_cap = (uint32_t)(exp_size / PR_EXPERT_BYTES);
    if (m->available_experts_cap == 0 && !cfg->allow_missing_experts) {
        fprintf(stderr, "[model] missing or empty experts.bin at '%s'\n", experts_path);
        pr_model_destroy(m);
        return NULL;
    }

    PrCacheConfig ccfg = {
        .backend              = cfg->cache_backend,
        .evict_policy         = PR_EVICT_CLOCK_LFU,
        .shrink_mode          = cfg->shrink_mode,
        .sparse_page_size     = PR_SPARSE_16K,
        .initial_chunks       = cfg->cache_chunks ? cfg->cache_chunks : 4,
        .max_chunks           = cfg->cache_max_chunks ? cfg->cache_max_chunks : (cfg->cache_chunks ? cfg->cache_chunks : 4),
        .min_chunks           = cfg->cache_min_chunks ? cfg->cache_min_chunks : 1,
        .age_interval_tokens  = 256,
        .use_mtlio_for_path_a = true,
        .pread_threads        = 4,
        .io_scratch_cap_bytes = 64ULL << 20,
        .io_priority          = PR_IO_PRIO_NORMAL,
        .experts_path         = (exp_size > 0) ? experts_path : NULL,
    };
    m->cache = pr_cache_create(m->mctx, &ccfg);
    if (!m->cache) { pr_model_destroy(m); return NULL; }
    if (cfg->enable_pressure_hook) {
        pr_metal_pressure_start(m->mctx, pressure_cb, m);
    }
    if (cfg->profile_path && cfg->profile_path[0] != '\0') {
        m->preloaded_experts = pr_cache_load_and_preload(m->cache, cfg->profile_path, 0);
    }

    /* 4. Allocate Tier 3 scratch buffers & Tier 4 GDP/SparseMQA states */
    const uint32_t D = m->hdr.dim;
    m->embed_row_buf   = pr_metal_alloc_buffer(m->mctx, D * sizeof(uint16_t), false);
    m->streams_buf     = pr_metal_alloc_buffer(m->mctx, PR_WIDE_STREAMS * D * sizeof(float), true);
    m->x_norm_buf      = pr_metal_alloc_buffer(m->mctx, D * sizeof(float), true);
    m->sub_out_buf     = pr_metal_alloc_buffer(m->mctx, D * sizeof(float), true);
    m->ffn_hid_buf     = pr_metal_alloc_buffer(m->mctx, PR_DENSE_FFN_DIM * sizeof(float), true);

    m->sc_norm_buf     = pr_metal_alloc_buffer(m->mctx, D * sizeof(float), true);
    m->router_logits   = pr_metal_alloc_buffer(m->mctx, PR_EXPERTS_PER_LAYER * sizeof(float), true);
    m->router_ids      = pr_metal_alloc_buffer(m->mctx, PR_ACTIVE_EXPERTS_PER_TOK * sizeof(uint32_t), false);
    m->router_weights  = pr_metal_alloc_buffer(m->mctx, PR_ACTIVE_EXPERTS_PER_TOK * sizeof(float), false);
    m->latent_in_buf   = pr_metal_alloc_buffer(m->mctx, PR_EXPERT_LATENT_DIM * sizeof(float), true);
    m->latent_norm_buf = pr_metal_alloc_buffer(m->mctx, PR_EXPERT_LATENT_DIM * sizeof(float), true);
    m->moe_hid_buf     = pr_metal_alloc_buffer(m->mctx, PR_ACTIVE_EXPERTS_PER_TOK * PR_EXPERT_HIDDEN_DIM * sizeof(float), true);
    m->latent_out_buf  = pr_metal_alloc_buffer(m->mctx, PR_EXPERT_LATENT_DIM * sizeof(float), true);

    m->gdp_q_raw       = pr_metal_alloc_buffer(m->mctx, 3072 * sizeof(float), true);
    m->gdp_k_raw       = pr_metal_alloc_buffer(m->mctx, 9216 * sizeof(float), true);
    m->gdp_v_raw       = pr_metal_alloc_buffer(m->mctx, 4608 * sizeof(float), true);
    m->gdp_q           = pr_metal_alloc_buffer(m->mctx, 3072 * sizeof(float), true);
    m->gdp_k           = pr_metal_alloc_buffer(m->mctx, 9216 * sizeof(float), true);
    m->gdp_v           = pr_metal_alloc_buffer(m->mctx, 4608 * sizeof(float), true);
    m->gdp_beta_raw    = pr_metal_alloc_buffer(m->mctx, 72 * sizeof(float), true);
    m->gdp_decay_raw   = pr_metal_alloc_buffer(m->mctx, 24 * sizeof(float), true);
    m->gdp_beta        = pr_metal_alloc_buffer(m->mctx, 72 * sizeof(float), true);
    m->gdp_decay       = pr_metal_alloc_buffer(m->mctx, 24 * sizeof(float), true);
    m->gdp_gate        = pr_metal_alloc_buffer(m->mctx, 1536 * sizeof(float), true);
    m->gdp_o           = pr_metal_alloc_buffer(m->mctx, 1536 * sizeof(float), true);

    m->mqa_q           = pr_metal_alloc_buffer(m->mctx, PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM * sizeof(float), true);
    m->mqa_k           = pr_metal_alloc_buffer(m->mctx, PR_MQA_HEAD_DIM * sizeof(float), true);
    m->mqa_v           = pr_metal_alloc_buffer(m->mctx, PR_MQA_HEAD_DIM * sizeof(float), true);
    m->mqa_o           = pr_metal_alloc_buffer(m->mctx, PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM * sizeof(float), true);
    m->idx_qn          = pr_metal_alloc_buffer(m->mctx, D * sizeof(float), true);
    m->idx_q           = pr_metal_alloc_buffer(m->mctx, PR_DSA_IDX_HEADS * PR_DSA_IDX_DIM * sizeof(float), true);
    m->idx_k_raw       = pr_metal_alloc_buffer(m->mctx, PR_DSA_IDX_DIM * sizeof(float), true);
    m->idx_k           = pr_metal_alloc_buffer(m->mctx, PR_DSA_IDX_DIM * sizeof(float), true);
    m->idx_w           = pr_metal_alloc_buffer(m->mctx, PR_DSA_IDX_HEADS * sizeof(float), true);
    m->dsa_scores      = pr_metal_alloc_buffer(m->mctx, m->max_seq_len * sizeof(float), true);
    m->dsa_sel_idx     = pr_metal_alloc_buffer(m->mctx, PR_DSA_TOPK * sizeof(uint32_t), true);

    m->logits_buf      = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->hdr.vocab_size * sizeof(float), false);

    /* Tier 4 states (Shared so reset is a fast zero-fill, tiny ~30 MiB total!) */
    uint64_t gdp_state_per_lyr = (uint64_t)PR_GDP_N_HEADS * PR_GDP_QK_DIM * PR_GDP_V_DIM * sizeof(float);
    m->gdp_states    = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * gdp_state_per_lyr, false);
    m->gdp_q_conv_st = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * 3u * 3072u * sizeof(float), false);
    m->gdp_k_conv_st = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * 3u * 9216u * sizeof(float), false);
    m->gdp_v_conv_st = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * 3u * 4608u * sizeof(float), false);

    for (uint32_t i = 0; i < m->n_mqa_layers && i < 8; i++) {
        m->kv_k_idx[i] = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_DSA_IDX_DIM * sizeof(float), true);
        m->kv_k[i]     = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_MQA_HEAD_DIM * sizeof(float), true);
        m->kv_v[i]     = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_MQA_HEAD_DIM * sizeof(float), true);
    }

    pr_model_reset_state(m);
    return m;
}

void pr_model_reset_state(PrModel *m) {
    if (!m) return;
    m->pos = 0;
    if (m->gdp_states) {
        memset(pr_metal_buf_contents(m->gdp_states), 0, (size_t)pr_metal_buf_allocated_size(m->gdp_states));
    }
    if (m->gdp_q_conv_st) {
        memset(pr_metal_buf_contents(m->gdp_q_conv_st), 0, (size_t)pr_metal_buf_allocated_size(m->gdp_q_conv_st));
    }
    if (m->gdp_k_conv_st) {
        memset(pr_metal_buf_contents(m->gdp_k_conv_st), 0, (size_t)pr_metal_buf_allocated_size(m->gdp_k_conv_st));
    }
    if (m->gdp_v_conv_st) {
        memset(pr_metal_buf_contents(m->gdp_v_conv_st), 0, (size_t)pr_metal_buf_allocated_size(m->gdp_v_conv_st));
    }
}

void pr_model_destroy(PrModel *m) {
    if (!m) return;
    if (m->mctx) pr_metal_pressure_stop(m->mctx);
    for (int i = 0; i < 8; i++) {
        pr_metal_buf_destroy(m->kv_k_idx[i]);
        pr_metal_buf_destroy(m->kv_k[i]);
        pr_metal_buf_destroy(m->kv_v[i]);
    }
    pr_metal_buf_destroy(m->gdp_states);
    pr_metal_buf_destroy(m->gdp_q_conv_st);
    pr_metal_buf_destroy(m->gdp_k_conv_st);
    pr_metal_buf_destroy(m->gdp_v_conv_st);
    pr_metal_buf_destroy(m->logits_buf);
    pr_metal_buf_destroy(m->dsa_sel_idx);
    pr_metal_buf_destroy(m->dsa_scores);
    pr_metal_buf_destroy(m->idx_w);
    pr_metal_buf_destroy(m->idx_k);
    pr_metal_buf_destroy(m->idx_k_raw);
    pr_metal_buf_destroy(m->idx_q);
    pr_metal_buf_destroy(m->idx_qn);
    pr_metal_buf_destroy(m->mqa_o);
    pr_metal_buf_destroy(m->mqa_v);
    pr_metal_buf_destroy(m->mqa_k);
    pr_metal_buf_destroy(m->mqa_q);
    pr_metal_buf_destroy(m->gdp_o);
    pr_metal_buf_destroy(m->gdp_gate);
    pr_metal_buf_destroy(m->gdp_decay);
    pr_metal_buf_destroy(m->gdp_beta);
    pr_metal_buf_destroy(m->gdp_decay_raw);
    pr_metal_buf_destroy(m->gdp_beta_raw);
    pr_metal_buf_destroy(m->gdp_v);
    pr_metal_buf_destroy(m->gdp_k);
    pr_metal_buf_destroy(m->gdp_q);
    pr_metal_buf_destroy(m->gdp_v_raw);
    pr_metal_buf_destroy(m->gdp_k_raw);
    pr_metal_buf_destroy(m->gdp_q_raw);
    pr_metal_buf_destroy(m->latent_out_buf);
    pr_metal_buf_destroy(m->moe_hid_buf);
    pr_metal_buf_destroy(m->latent_norm_buf);
    pr_metal_buf_destroy(m->latent_in_buf);
    pr_metal_buf_destroy(m->router_weights);
    pr_metal_buf_destroy(m->router_ids);
    pr_metal_buf_destroy(m->router_logits);
    pr_metal_buf_destroy(m->sc_norm_buf);
    pr_metal_buf_destroy(m->ffn_hid_buf);
    pr_metal_buf_destroy(m->sub_out_buf);
    pr_metal_buf_destroy(m->x_norm_buf);
    pr_metal_buf_destroy(m->streams_buf);
    pr_metal_buf_destroy(m->embed_row_buf);
    pr_cache_destroy(m->cache);
    if (m->embed_fd >= 0) close(m->embed_fd);
    pr_metal_buf_destroy(m->trunk_buf);
    pr_vm_slab_free(&m->trunk_slab);
    pr_kernels_destroy(m->kctx);
    pr_metal_destroy(m->mctx);
    free(m);
}

/* Encode one GDP mixer sublayer into an open command batch */
static void encode_gdp_mixer(PrModel *m, PrCmdBatch *b, const BlockWeights *bw) {
    const GdpOffsets *g = &bw->gdp;
    const uint32_t D = m->hdr.dim;
    const uint32_t gid = (uint32_t)bw->desc.gdp_idx;
    PrWideResArgs wargs = { .dim = D, .num_streams = PR_WIDE_STREAMS, .max_forget = 0.1f, .norm_eps = 1e-5f };

    pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, g->read_logit, g->norm, &wargs, m->x_norm_buf);
    pr_batch_barrier(b);

    /* Linear projections (all independent -> encode back-to-back before one barrier!) */
    PrBf16MatvecArgs mq   = { .M = 3072, .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mk   = { .M = 9216, .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mv   = { .M = 4608, .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mgt  = { .M = 1536, .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mbt  = { .M = 72,   .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mdc  = { .M = 24,   .K = D, .mode = PR_MATVEC_PLAIN };

    enc_trunk_matvec(b, m->trunk_buf, g->wq,      m->x_norm_buf, &mq,  m->gdp_q_raw);
    enc_trunk_matvec(b, m->trunk_buf, g->wk,      m->x_norm_buf, &mk,  m->gdp_k_raw);
    enc_trunk_matvec(b, m->trunk_buf, g->wv,      m->x_norm_buf, &mv,  m->gdp_v_raw);
    enc_trunk_matvec(b, m->trunk_buf, g->wo_gate, m->x_norm_buf, &mgt, m->gdp_gate);
    enc_trunk_matvec(b, m->trunk_buf, g->w_beta,  m->x_norm_buf, &mbt, m->gdp_beta_raw);
    enc_trunk_matvec(b, m->trunk_buf, g->w_decay, m->x_norm_buf, &mdc, m->gdp_decay_raw);
    pr_batch_barrier(b);

    /* Conv1D (k=4) + SiLU + L2-norm (apply_l2norm=2 on q adds Dk^-0.5 scale!) + beta/decay prep */
    PrGdpConvNormArgs cq = { .channels = 3072, .head_dim = 128, .apply_l2norm = 2, .eps = 1e-6f };
    PrGdpConvNormArgs ck = { .channels = 9216, .head_dim = 128, .apply_l2norm = 1, .eps = 1e-6f };
    PrGdpConvNormArgs cv = { .channels = 4608, .head_dim = 64,  .apply_l2norm = 0, .eps = 1e-6f };
    PrGdpGateDecayArgs gd = { .n_heads = 24, .num_p = 3 };

    pr_enc_gdp_conv_norm(b, m->gdp_q_conv_st, (uint64_t)gid * 3u * 3072u * sizeof(float),
                         m->trunk_buf, g->q_conv, m->gdp_q_raw, &cq, m->gdp_q);
    pr_enc_gdp_conv_norm(b, m->gdp_k_conv_st, (uint64_t)gid * 3u * 9216u * sizeof(float),
                         m->trunk_buf, g->k_conv, m->gdp_k_raw, &ck, m->gdp_k);
    pr_enc_gdp_conv_norm(b, m->gdp_v_conv_st, (uint64_t)gid * 3u * 4608u * sizeof(float),
                         m->trunk_buf, g->v_conv, m->gdp_v_raw, &cv, m->gdp_v);
    pr_enc_gdp_gate_decay(b, m->gdp_beta_raw, m->gdp_decay_raw, m->trunk_buf, g->A_log, g->dt_bias,
                          &gd, m->gdp_beta, m->gdp_decay);
    pr_batch_barrier(b);

    /* GDP P=3 recurrent state update + Mamba2 gated RMSNorm */
    uint64_t st_off = (uint64_t)gid * PR_GDP_N_HEADS * PR_GDP_QK_DIM * PR_GDP_V_DIM * sizeof(float);
    PrGdpStepArgs sargs = { .n_heads = 24, .qk_dim = 128, .v_dim = 64, .num_p = 3, .norm_eps = 1e-5f };
    pr_enc_gdp_step_bf16(b, m->gdp_states, st_off, m->gdp_q, m->gdp_k, m->gdp_v,
                         m->gdp_beta, m->gdp_decay, m->gdp_gate, m->trunk_buf, g->o_norm,
                         &sargs, m->gdp_o);
    pr_batch_barrier(b);

    /* Output projection + WideResidual write */
    PrBf16MatvecArgs mo = { .M = D, .K = 1536, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matvec(b, m->trunk_buf, g->wo, m->gdp_o, &mo, m->sub_out_buf);
    pr_batch_barrier(b);
    pr_enc_wide_write_bf16(b, m->streams_buf, m->sub_out_buf, m->trunk_buf, g->ret_logit, g->write_logit, &wargs);
}

/* Encode one SparseMQA + DSA Lightning Indexer mixer sublayer into an open command batch */
static void encode_sparse_mqa_mixer(PrModel *m, PrCmdBatch *b, const BlockWeights *bw) {
    const SparseMqaOffsets *s = &bw->mqa;
    const uint32_t D = m->hdr.dim;
    const uint32_t mid = (uint32_t)bw->desc.mqa_idx;
    const uint32_t seq_len = m->pos + 1;
    PrWideResArgs wargs = { .dim = D, .num_streams = PR_WIDE_STREAMS, .max_forget = 0.1f, .norm_eps = 1e-5f };

    pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, s->read_logit, s->norm, &wargs, m->x_norm_buf);
    pr_batch_barrier(b);

    /* MQA Q/K/V + Indexer Q-norm/K/Weights projections */
    PrBf16MatvecArgs mq  = { .M = 4096, .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mkv = { .M = 256,  .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mik = { .M = 128,  .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs miw = { .M = 4,    .K = D, .mode = PR_MATVEC_PLAIN };
    PrNormArgs ln_q      = { .dim = D, .eps = 1e-6f };

    enc_trunk_matvec(b, m->trunk_buf, s->wq, m->x_norm_buf, &mq,  m->mqa_q);
    enc_trunk_matvec(b, m->trunk_buf, s->wk, m->x_norm_buf, &mkv, m->mqa_k);
    enc_trunk_matvec(b, m->trunk_buf, s->wv, m->x_norm_buf, &mkv, m->mqa_v);
    pr_enc_layernorm_bf16(b, m->x_norm_buf, m->trunk_buf, s->idx_q_norm_w, s->idx_q_norm_b, &ln_q, m->idx_qn);
    enc_trunk_matvec(b, m->trunk_buf, s->idx_wk,     m->x_norm_buf, &mik, m->idx_k_raw);
    enc_trunk_matvec(b, m->trunk_buf, s->idx_w_proj, m->x_norm_buf, &miw, m->idx_w);
    pr_batch_barrier(b);

    /* Indexer Q projection & K LayerNorm */
    PrBf16MatvecArgs miq = { .M = 512, .K = D, .mode = PR_MATVEC_PLAIN };
    PrNormArgs ln_k      = { .dim = 128, .eps = 1e-6f };
    enc_trunk_matvec(b, m->trunk_buf, s->idx_wq_b, m->idx_qn, &miq, m->idx_q);
    pr_enc_layernorm_bf16(b, m->idx_k_raw, m->trunk_buf, s->idx_k_norm_w, s->idx_k_norm_b, &ln_k, m->idx_k);
    pr_batch_barrier(b);

    /* Append K_idx, K, V at slot m->pos */
    PrKvAppendArgs kva = { .pos = m->pos, .idx_dim = 128, .kv_dim = 256 };
    pr_enc_kv_append(b, m->idx_k, m->mqa_k, m->mqa_v, &kva, m->kv_k_idx[mid], m->kv_k[mid], m->kv_v[mid]);
    pr_batch_barrier(b);

    /* DSA Lightning Indexer scoring -> GPU Top-2048 selection -> SparseMQA decode */
    uint32_t n_sel = (seq_len < PR_DSA_TOPK) ? seq_len : PR_DSA_TOPK;
    PrDsaIndexerArgs iargs = { .seq_len = seq_len, .idx_heads = 4, .idx_dim = 128, .top_k = PR_DSA_TOPK };
    PrTopkArgs targs = { .seq_len = seq_len, .top_k = PR_DSA_TOPK };
    PrSparseMqaArgs margs = { .n_selected = n_sel, .q_heads = 16, .head_dim = 256, .inv_sqrt_d = 1.0f / 16.0f };

    pr_enc_dsa_indexer(b, m->idx_q, m->idx_w, m->kv_k_idx[mid], &iargs, m->dsa_scores);
    pr_batch_barrier(b);
    pr_enc_dsa_topk(b, m->dsa_scores, &targs, m->dsa_sel_idx);
    pr_batch_barrier(b);
    pr_enc_sparse_mqa(b, m->mqa_q, m->kv_k[mid], m->kv_v[mid], m->dsa_sel_idx, &margs, m->mqa_o);
    pr_batch_barrier(b);

    /* Output projection + WideResidual write */
    PrBf16MatvecArgs mo = { .M = D, .K = 4096, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matvec(b, m->trunk_buf, s->wo, m->mqa_o, &mo, m->sub_out_buf);
    pr_batch_barrier(b);
    pr_enc_wide_write_bf16(b, m->streams_buf, m->sub_out_buf, m->trunk_buf, s->ret_logit, s->write_logit, &wargs);
}

static bool forward_token_impl(PrModel *m, uint32_t token_id, bool is_prefill, bool compute_logits,
                               float *out_logits, PrStepTelemetry *out_tel) {
    if (!m || token_id >= m->hdr.vocab_size || m->pos >= m->max_seq_len) return false;
    double t_total0 = now_ms();
    PrStepTelemetry tel = {0};

    /* 1. Disk-offloaded 6 KiB embedding pread -> initialize 3-stream WideResidual */
    double t0 = now_ms();
    off_t emb_off = (off_t)m->embed_hdr.data_offset + (off_t)token_id * (off_t)m->embed_hdr.row_bytes;
    if (!pread_exact(m->embed_fd, pr_metal_buf_contents(m->embed_row_buf), m->embed_hdr.row_bytes, emb_off)) {
        fprintf(stderr, "[model] embedding pread failed for token %u\n", token_id);
        return false;
    }
    tel.embed_pread_ms = now_ms() - t0;

    const uint32_t D = m->hdr.dim;
    PrWideResArgs wargs = { .dim = D, .num_streams = PR_WIDE_STREAMS, .max_forget = 0.1f, .norm_eps = 1e-5f };

    PrCacheStats st_before;
    pr_cache_get_stats(m->cache, &st_before);

    /* Fused Command-Buffer Pipeline:
     *   Instead of 72 separate command buffers + 56 CPU waits per token, we keep ONE
     *   command buffer open across `CB2(L) + standalone blocks + CB1(L+1)` so every token
     *   executes in only 29 command buffers (28 router readbacks + 1 final logits/tail).
     *   Previous block's cache pins (`prev_acq`) are released right after the fused batch
     *   completes on GPU — zero async race conditions, zero GPU idle bubbles between blocks! */
    PrCmdBatch *b = pr_batch_begin(m->kctx);
    if (!b) return false;
    pr_enc_embed_streams(b, m->embed_row_buf, &wargs, m->streams_buf);
    pr_batch_barrier(b);

    bool           has_prev_acq = false;
    PrLayerAcquire prev_acq     = {0};
    double         t_stage0     = now_ms();

    /* 2. Walk all 44 blocks */
    for (uint32_t bi = 0; bi < m->n_blocks; bi++) {
        const BlockWeights *bw = &m->blocks[bi];
        PrBlockKind kind = (PrBlockKind)bw->desc.kind;

        if (kind == PR_BLOCK_GDP_ONLY) {
            encode_gdp_mixer(m, b, bw);
            pr_batch_barrier(b);
            continue;
        }

        if (kind == PR_BLOCK_DENSE_ONLY) {
            const DenseOffsets *d = &bw->dense;
            pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, d->read_logit, d->norm, &wargs, m->x_norm_buf);
            pr_batch_barrier(b);
            PrBf16MatvecArgs mw1 = { .M = PR_DENSE_FFN_DIM, .K = D, .mode = PR_MATVEC_CLAMPED_RELU2, .clamp_scale = 16.0f };
            PrBf16MatvecArgs mw2 = { .M = D, .K = PR_DENSE_FFN_DIM, .mode = PR_MATVEC_PLAIN };
            enc_trunk_matvec(b, m->trunk_buf, d->w1, m->x_norm_buf, &mw1, m->ffn_hid_buf);
            pr_batch_barrier(b);
            enc_trunk_matvec(b, m->trunk_buf, d->w2, m->ffn_hid_buf, &mw2, m->sub_out_buf);
            pr_batch_barrier(b);
            pr_enc_wide_write_bf16(b, m->streams_buf, m->sub_out_buf, m->trunk_buf, d->ret_logit, d->write_logit, &wargs);
            pr_batch_barrier(b);
            continue;
        }

        /* === Paired (Mixer + Shortcut MoE) Block with Fused CB2(L-1)+CB1(L) & Async NVMe Overlap === */
        const MoeOffsets *mo = &bw->moe;

        /* Append CB1 (Pre-mixer Shortcut Router + Latent Down-Projection) onto the ALREADY-OPEN batch `b`! */
        pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, mo->sc_read_logit, mo->sc_pre_norm,
                                   &wargs, m->sc_norm_buf);
        pr_batch_barrier(b);

        PrBf16MatvecArgs mgate = { .M = PR_EXPERTS_PER_LAYER, .K = D, .mode = PR_MATVEC_PLAIN };
        PrBf16MatvecArgs mdown = { .M = PR_EXPERT_LATENT_DIM, .K = D, .mode = PR_MATVEC_PLAIN };
        enc_trunk_matvec(b, m->trunk_buf, mo->gate,      m->sc_norm_buf, &mgate, m->router_logits);
        enc_trunk_matvec(b, m->trunk_buf, mo->down_proj, m->sc_norm_buf, &mdown, m->latent_in_buf);
        pr_batch_barrier(b);

        PrRouterArgs rargs = { .num_experts = PR_EXPERTS_PER_LAYER, .top_k = PR_ACTIVE_EXPERTS_PER_TOK, .routed_scale = 3.16f };
        pr_enc_router_topk(b, m->router_logits, m->trunk_buf, mo->router_biases,
                           &rargs, m->router_ids, m->router_weights);

        /* Commit & sync ONCE: completes CB2(L-1) + standalone blocks + CB1(L) in one GPU submit! */
        bool cb_ok = pr_batch_commit(b, true, NULL);
        b = NULL;
        if (has_prev_acq) {
            pr_cache_release_layer(m->cache, &prev_acq);
            has_prev_acq = false;
            tel.overlap_block_ms += (now_ms() - t_stage0);
        } else {
            tel.router_ms += (now_ms() - t_stage0);
        }
        if (!cb_ok) return false;

        /* Convert layer-local expert IDs [0..511] to global IDs [0..14335] and kick off ASYNC NVMe reads! */
        const uint32_t *local_ids = (const uint32_t *)pr_metal_buf_contents(m->router_ids);
        const float    *rweights  = (const float *)pr_metal_buf_contents(m->router_weights);
        uint32_t global_ids[PR_ACTIVE_EXPERTS_PER_TOK];
        uint32_t moe_base = (uint32_t)bw->desc.moe_idx * PR_EXPERTS_PER_LAYER;
        for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
            uint32_t g = moe_base + local_ids[k];
            if (m->available_experts_cap > 0 && g >= m->available_experts_cap) {
                g = g % m->available_experts_cap; /* Synthetic mini-file wrap */
            }
            global_ids[k] = g;
        }

        t_stage0 = now_ms();
        PrLayerAcquire acq;
        bool acq_ok = is_prefill
            ? pr_cache_acquire_prefill_layer(m->cache, global_ids, PR_ACTIVE_EXPERTS_PER_TOK, true, &acq)
            : pr_cache_acquire_layer(m->cache, global_ids, PR_ACTIVE_EXPERTS_PER_TOK, true, &acq);
        if (!acq_ok) {
            fprintf(stderr, "[model] expert cache acquire failed at block %u\n", bi);
            return false;
        }

        /* Open fresh batch `b` for CB2(L): Mixer + Shared Expert CONCURRENT with NVMe fetch!
         * Left OPEN at end of block so standalone blocks & CB1(L+1) (or lm_head) fuse into `b`! */
        b = pr_batch_begin(m->kctx);
        if (!b) {
            pr_cache_release_layer(m->cache, &acq);
            return false;
        }
        if (kind == PR_BLOCK_GDP_MOE) {
            encode_gdp_mixer(m, b, bw);
        } else {
            encode_sparse_mqa_mixer(m, b, bw);
        }
        pr_batch_barrier(b);

        /* Shared expert reads POST-mixer WideResidual streams */
        pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, mo->ffn_read_logit, mo->ffn_norm,
                                   &wargs, m->x_norm_buf);
        pr_batch_barrier(b);
        PrBf16MatvecArgs sw1 = { .M = PR_SHARED_HIDDEN_DIM, .K = D, .mode = PR_MATVEC_CLAMPED_RELU2, .clamp_scale = 16.0f };
        PrBf16MatvecArgs sw2 = { .M = D, .K = PR_SHARED_HIDDEN_DIM, .mode = PR_MATVEC_PLAIN };
        enc_trunk_matvec(b, m->trunk_buf, mo->shared_w1, m->x_norm_buf, &sw1, m->ffn_hid_buf);
        pr_batch_barrier(b);
        enc_trunk_matvec(b, m->trunk_buf, mo->shared_w2, m->ffn_hid_buf, &sw2, m->sub_out_buf);

        /* GPU-timeline sync on MTLSharedEvent ONLY if there were NVMe misses! */
        if (acq.miss_count > 0 && acq.io_signal_val > 0) {
            pr_batch_wait_event(b, pr_cache_io_event(m->cache), acq.io_signal_val);
        } else {
            pr_batch_barrier(b);
        }

        /* Routed MXFP4 Experts (top-10 on latent_in_buf) -> routed_expert_norm -> up_proj accumulated onto shared_experts! */
        PrLatentMoeArgs margs = {0};
        margs.num_experts = acq.count;
        margs.latent_dim  = PR_EXPERT_LATENT_DIM;
        margs.hidden_dim  = PR_EXPERT_HIDDEN_DIM;
        margs.clamp_scale = 16.0f;
        for (uint32_t k = 0; k < acq.count; k++) {
            margs.gpu_addrs[k] = acq.gpu_addrs[k];
            margs.router_weights[k] = rweights[k];
        }
        pr_enc_latent_moe(b, m->latent_in_buf, m->moe_hid_buf, m->latent_out_buf,
                          &margs, acq.chunks, acq.unique_chunk_count);
        pr_batch_barrier(b);

        PrNormArgs rn = { .dim = PR_EXPERT_LATENT_DIM, .eps = 1e-5f };
        pr_enc_rmsnorm_bf16(b, m->latent_out_buf, m->trunk_buf, mo->routed_norm, &rn, m->latent_norm_buf);
        pr_batch_barrier(b);

        PrBf16MatvecArgs mup = { .M = D, .K = PR_EXPERT_LATENT_DIM, .mode = PR_MATVEC_ACCUM };
        enc_trunk_matvec(b, m->trunk_buf, mo->up_proj, m->latent_norm_buf, &mup, m->sub_out_buf);
        pr_batch_barrier(b);

        pr_enc_wide_write_bf16(b, m->streams_buf, m->sub_out_buf, m->trunk_buf,
                               mo->ffn_ret_logit, mo->ffn_write_logit, &wargs);
        pr_batch_barrier(b);

        prev_acq = acq;
        has_prev_acq = true;
    }

    /* 3. Final WideResidual readout + RMSNorm + lm_head fused directly onto the final block's batch! */
    if (compute_logits) {
        pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, m->off_final_read_logit,
                                   m->off_final_norm, &wargs, m->x_norm_buf);
        pr_batch_barrier(b);
        PrBf16MatvecArgs mlm = { .M = m->hdr.vocab_size, .K = D, .mode = PR_MATVEC_PLAIN };
        enc_trunk_matvec(b, m->trunk_buf, m->mat_lm_head, m->x_norm_buf, &mlm, m->logits_buf);
    }

    bool final_ok = pr_batch_commit(b, true, NULL);
    if (has_prev_acq) {
        pr_cache_release_layer(m->cache, &prev_acq);
        has_prev_acq = false;
    }
    tel.lm_head_ms = now_ms() - t_stage0;
    if (!final_ok) return false;

    m->pos++;
    if (!is_prefill) {
        pr_cache_on_token_done(m->cache);
    }

    if (compute_logits && out_logits) {
        memcpy(out_logits, pr_metal_buf_contents(m->logits_buf),
               (size_t)m->hdr.vocab_size * sizeof(float));
    }
    if (out_tel) {
        PrCacheStats st_after;
        pr_cache_get_stats(m->cache, &st_after);
        tel.expert_hits = st_after.hits - st_before.hits;
        tel.expert_misses = st_after.misses - st_before.misses;
        tel.live_cache_chunks = pr_cache_live_chunks(m->cache);
        tel.total_ms = now_ms() - t_total0;
        *out_tel = tel;
    }
    return true;
}

bool pr_model_forward_token(PrModel *m, uint32_t token_id, float *out_logits, PrStepTelemetry *out_tel) {
    return forward_token_impl(m, token_id, false, true, out_logits, out_tel);
}

bool pr_model_prefill(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens,
                      float *out_logits, PrStepTelemetry *out_tel) {
    if (!m || !token_ids || n_tokens == 0) return false;
    PrStepTelemetry acc = {0};
    for (uint32_t i = 0; i < n_tokens; i++) {
        bool is_last = (i + 1 == n_tokens);
        PrStepTelemetry step = {0};
        if (!forward_token_impl(m, token_ids[i], true, is_last, is_last ? out_logits : NULL, &step)) {
            return false;
        }
        acc.total_ms         += step.total_ms;
        acc.embed_pread_ms   += step.embed_pread_ms;
        acc.router_ms        += step.router_ms;
        acc.overlap_block_ms += step.overlap_block_ms;
        acc.lm_head_ms       += step.lm_head_ms;
        acc.expert_hits      += step.expert_hits;
        acc.expert_misses    += step.expert_misses;
        acc.live_cache_chunks = step.live_cache_chunks;
    }
    if (out_tel) *out_tel = acc;
    return true;
}

bool pr_model_save_profile(const PrModel *m, const char *path) {
    return (m && m->cache && path) ? pr_cache_save_profile(m->cache, path) : false;
}

uint32_t pr_model_preloaded_experts(const PrModel *m) {
    return m ? m->preloaded_experts : 0;
}

void pr_model_get_cache_stats(const PrModel *m, PrCacheStats *out) {
    if (m && m->cache && out) pr_cache_get_stats(m->cache, out);
}

/* ---------- Recommended NemoChonk min_p / top_p Sampler ---------- */

typedef struct {
    uint32_t id;
    float    prob;
} ProbIdx;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIdx *)a)->prob;
    float pb = ((const ProbIdx *)b)->prob;
    return (pa > pb) ? -1 : (pa < pb ? 1 : 0);
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ULL;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

uint32_t pr_sample_min_p(const float *logits, uint32_t vocab_size, float temperature,
                         float top_p, float min_p, uint64_t *rng_state) {
    if (!logits || vocab_size == 0) return 0;

    uint32_t best_id = 0;
    float max_l = logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best_id = i; }
    }
    if (temperature <= 0.0f) return best_id;

    float inv_t = 1.0f / temperature;
    /* min_p filters any token with p < min_p * p_max <=> logit < max_l + temp * log(min_p) */
    float logit_floor = (min_p > 0.0f) ? (max_l + temperature * logf(min_p)) : -1e30f;

    /* Collect surviving candidates (typically < 100 tokens for min_p=0.005!) */
    uint32_t cap = 256, n = 0;
    ProbIdx *cands = malloc(cap * sizeof(ProbIdx));
    double sum = 0.0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        if (logits[i] >= logit_floor) {
            if (n == cap) {
                cap *= 2;
                cands = realloc(cands, cap * sizeof(ProbIdx));
            }
            float e = expf((logits[i] - max_l) * inv_t);
            cands[n].id = i;
            cands[n].prob = e;
            sum += (double)e;
            n++;
        }
    }
    if (n == 0 || sum <= 0.0) { free(cands); return best_id; }

    qsort(cands, n, sizeof(ProbIdx), cmp_prob_desc);
    double cum = 0.0;
    uint32_t keep = n;
    for (uint32_t i = 0; i < n; i++) {
        cands[i].prob = (float)((double)cands[i].prob / sum);
        cum += (double)cands[i].prob;
        if (top_p < 1.0f && cum >= (double)top_p) {
            keep = i + 1;
            break;
        }
    }

    double u = (double)(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0) * cum;
    double acc = 0.0;
    uint32_t chosen = cands[0].id;
    for (uint32_t i = 0; i < keep; i++) {
        acc += (double)cands[i].prob;
        if (acc >= u) { chosen = cands[i].id; break; }
    }
    free(cands);
    return chosen;
}

uint32_t pr_model_vocab_size(const PrModel *m) { return m ? m->hdr.vocab_size : 0; }
uint32_t pr_model_pos(const PrModel *m) { return m ? m->pos : 0; }
const float *pr_model_logits_ptr(const PrModel *m) {
    return (m && m->logits_buf) ? (const float *)pr_metal_buf_contents(m->logits_buf) : NULL;
}
