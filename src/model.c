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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
    if (ref.dtype == PR_DTYPE_FP4_E2M1) {
        pr_enc_fp4_matvec(b, trunk, ref.off, x, args, out, false);
    } else if (ref.dtype == PR_DTYPE_FP4_E2M1_F16) {
        pr_enc_fp4_matvec(b, trunk, ref.off, x, args, out, true);
    } else if (ref.dtype == PR_DTYPE_FP8_E4M3) {
        pr_enc_fp8_matvec(b, trunk, ref.off, x, args, out);
    } else {
        pr_enc_bf16_matvec(b, trunk, ref.off, x, args, out);
    }
}

static inline void enc_trunk_matmul_batch(PrCmdBatch *b, PrMetalBuf *trunk, PrMatRef ref,
                                          PrMetalBuf *x, uint64_t x_off,
                                          const PrMatmulBatchArgs *args,
                                          PrMetalBuf *out, uint64_t out_off) {
    if (ref.dtype == PR_DTYPE_FP4_E2M1) {
        pr_enc_fp4_matmul_batch(b, trunk, ref.off, x, x_off, args, out, out_off, false);
    } else if (ref.dtype == PR_DTYPE_FP4_E2M1_F16) {
        pr_enc_fp4_matmul_batch(b, trunk, ref.off, x, x_off, args, out, out_off, true);
    } else if (ref.dtype == PR_DTYPE_FP8_E4M3) {
        pr_enc_fp8_matmul_batch(b, trunk, ref.off, x, x_off, args, out, out_off);
    } else {
        pr_enc_bf16_matmul_batch(b, trunk, ref.off, x, x_off, args, out, out_off);
    }
}

#define PR_PREFILL_OUTER_CAP 6144u
#define PR_PREFILL_MOE_TILE  4096u
#define PR_PREFILL_SUB_MAX   256u

/* Lazily allocated Tier 3 batched prefill scratch (outer buffers grow dynamically up to 6144 tokens) */
typedef struct {
    bool        ready;
    uint32_t    outer_cap;      /* Currently allocated outer token capacity (1024..6144) */
    /* Outer [outer_cap] buffers */
    PrMetalBuf *embed_rows;     /* [outer_cap, 3072] BF16 Shared */
    PrMetalBuf *streams;        /* [outer_cap, 3, 3072] FP32 */
    PrMetalBuf *shared_out;     /* [outer_cap, 3072] FP32 (for Step D shared-expert overlap!) */
    PrMetalBuf *latent_in;      /* [outer_cap, 768] FP32 */
    PrMetalBuf *latent_out;     /* [outer_cap, 768] FP32 */
    PrMetalBuf *latent_norm;    /* [outer_cap, 768] FP32 */
    PrMetalBuf *router_ids;     /* [outer_cap, 10] U32 Shared */
    PrMetalBuf *router_weights; /* [outer_cap, 10] FP32 Shared */
    PrMetalBuf *task_tok_ids;   /* [outer_cap * 10] U32 Shared */
    PrMetalBuf *task_weights;   /* [outer_cap * 10] FP32 Shared */
    PrMetalBuf *moe_hid;        /* [PR_PREFILL_MOE_TILE=1024, 4096] FP32 (16 MiB fixed!) */
    /* Sub-chunk [S=128] buffers */
    PrMetalBuf *x_norm, *sub_out, *sc_norm;
    PrMetalBuf *ffn_hid, *router_logits;
    PrMetalBuf *gdp_q_raw, *gdp_k_raw, *gdp_v_raw;
    PrMetalBuf *gdp_q, *gdp_k, *gdp_v;
    PrMetalBuf *gdp_beta_raw, *gdp_decay_raw, *gdp_beta, *gdp_decay;
    PrMetalBuf *gdp_gate, *gdp_o, *gdp_wy_scratch;
    PrMetalBuf *mqa_q, *mqa_k, *mqa_v, *mqa_o;
    PrMetalBuf *idx_qn, *idx_q, *idx_k_raw, *idx_k, *idx_w;
    PrMetalBuf *dsa_scores, *dsa_sel_idx;
} PrPrefillScratch;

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

#define PR_PREFIX_DISK_MAX_SLOTS 16u
#define PR_PREFIX_MAGIC          0x43535250u /* "PRSC" */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tokens;
    uint32_t n_gdp_layers;
    uint32_t n_mqa_layers;
    uint32_t trunk_quant_mode;
    uint64_t hash_lo;
    uint64_t hash_hi;
    uint64_t trunk_fingerprint;
} PrPrefixFileHdr;

typedef struct {
    uint64_t norm_h;
    uint64_t norm_e;
    uint64_t norm_out;
    PrMatRef linear;
    uint64_t attn_norm;
    PrMatRef wq, wk, wv, wo;
    uint64_t idx_q_norm_w, idx_q_norm_b;
    PrMatRef idx_wq_b, idx_wk, idx_w_proj;
    uint64_t idx_k_norm_w, idx_k_norm_b;
    uint64_t sc_pre_norm;
    PrMatRef gate;
    uint64_t router_biases;
    PrMatRef down_proj;
    uint64_t routed_norm;
    PrMatRef up_proj;
    uint64_t ffn_norm;
    PrMatRef shared_w1, shared_w2;
} MtpWeights;

typedef struct {
    char      path[768];
    uint32_t  n_tokens;
    uint64_t  hash_lo;
    uint64_t  hash_hi;
    uint32_t *tokens;
} PrDiskPrefixEntry;

struct PrModel {
    PrMetalCtx    *mctx;
    PrKernelCtx   *kctx;
    PrExpertCache *cache;
    PrTrunkHeader  hdr;
    uint64_t       trunk_fingerprint;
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
    bool           has_logits;
    PrMetalBuf    *kv_k_idx[8];     /* [max_seq, 128] FP32 per SparseMQA layer */
    PrMetalBuf    *kv_k[8];         /* [max_seq, 256] FP32 */
    PrMetalBuf    *kv_v[8];         /* [max_seq, 256] FP32 */
    uint32_t       n_mqa_layers;
    uint32_t       n_gdp_layers;
    uint32_t       n_moe_layers;
    uint32_t       available_experts_cap; /* For explicit --allow-missing-experts synthetic tests */
    bool           allow_missing_experts;

    /* Multi-turn prefix snapshot (~30.2 MiB GDP + conv1d states; SparseMQA KV is append-only) */
    uint32_t          snap_pos;
    uint32_t         *snap_tokens;
    void             *snap_gdp_states;
    void             *snap_q_conv;
    void             *snap_k_conv;
    void             *snap_v_conv;

    /* Generalized on-disk content-addressed prefix state cache */
    char              prefix_cache_dir[384];
    PrDiskPrefixEntry disk_prefixes[PR_PREFIX_DISK_MAX_SLOTS];
    uint32_t          n_disk_prefixes;

    /* Elastic Tier-2 cache auto-growth & OS pressure tracking */
    uint32_t          cache_max_chunks;
    uint64_t          decode_step_count;
    double            last_pressure_warn_ms;
    double            last_grow_ms;
    uint64_t          rec_max_working_set;

    /* Lazily allocated batched prefill scratch */
    PrPrefillScratch  pf;

    /* Lazily allocated speculative verify state snapshots (5 steps = ~151 MiB Shared) */
    PrMetalBuf       *verify_logits;      /* [PR_VERIFY_MAX_BATCH, vocab] FP32 Shared */
    PrMetalBuf       *verify_gdp_hist;    /* [32, PR_VERIFY_MAX_BATCH, 24, 128, 64] FP32 Shared */
    PrMetalBuf       *verify_q_conv_hist; /* [32, PR_VERIFY_MAX_BATCH, 3, 3072] FP32 Shared */
    PrMetalBuf       *verify_k_conv_hist; /* [32, PR_VERIFY_MAX_BATCH, 3, 9216] FP32 Shared */
    PrMetalBuf       *verify_v_conv_hist; /* [32, PR_VERIFY_MAX_BATCH, 3, 4608] FP32 Shared */

    /* Optional native 1-layer depth-3 MTP speculative drafter (mtp_trunk.bin + mtp_experts.bin) */
    bool              has_mtp;
    PrVmSlab          mtp_slab;
    PrMetalBuf       *mtp_trunk_buf;      /* ~80 MiB MXFP8 MTP non-expert weights */
    PrExpertCache    *mtp_cache;          /* 2 chunks (510 MiB = 160/512 hot MTP experts) */
    MtpWeights        mtp_w;
    PrMetalBuf       *mtp_kv_k_idx;       /* [max_seq, 128] FP16 Shared */
    PrMetalBuf       *mtp_kv_k;           /* [max_seq, 256] FP16 Shared */
    PrMetalBuf       *mtp_kv_v;           /* [max_seq, 256] FP16 Shared */
    uint32_t          mtp_pos;
    uint32_t          mtp_pos_before_draft;
    PrMetalBuf       *mtp_e_buf;          /* [dim] FP32 Shared (converted embed) */
    PrMetalBuf       *mtp_h_last;         /* [dim] FP32 Shared (main model hidden state) */
    PrMetalBuf       *mtp_h_verify;       /* [PR_VERIFY_MAX_BATCH, dim] FP32 Shared */
    PrMetalBuf       *mtp_eh_buf;         /* [2*dim] FP32 Private/Shared concat [norm(e), norm(h)] */
    PrMetalBuf       *mtp_x_buf;          /* [dim] FP32 Private (MTP layer residual stream) */
    PrMetalBuf       *mtp_logits_buf;     /* [vocab] FP32 Shared */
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
        if (level >= PR_PRESSURE_WARN) {
            m->last_pressure_warn_ms = now_ms();
        }
        uint32_t before = pr_cache_live_chunks(m->cache);
        pr_cache_handle_pressure(m->cache, level);
        uint32_t after = pr_cache_live_chunks(m->cache);
        if (after != before) {
            fprintf(stderr, "[mem_pressure] OS level=%d -> shrunk Tier-2 cache %u -> %u chunks (%.2f GiB)\n",
                    (int)level, before, after, (double)after * 255.0 / 1024.0);
        }
    }
    if (m && m->mtp_cache) {
        pr_cache_handle_pressure(m->mtp_cache, level);
    }
}

static void destroy_mtp_sidecars(PrModel *m) {
    if (!m) return;
    pr_metal_buf_destroy(m->mtp_logits_buf); m->mtp_logits_buf = NULL;
    pr_metal_buf_destroy(m->mtp_x_buf);      m->mtp_x_buf      = NULL;
    pr_metal_buf_destroy(m->mtp_eh_buf);     m->mtp_eh_buf     = NULL;
    pr_metal_buf_destroy(m->mtp_h_verify);   m->mtp_h_verify   = NULL;
    pr_metal_buf_destroy(m->mtp_h_last);     m->mtp_h_last     = NULL;
    pr_metal_buf_destroy(m->mtp_e_buf);      m->mtp_e_buf      = NULL;
    pr_metal_buf_destroy(m->mtp_kv_v);       m->mtp_kv_v       = NULL;
    pr_metal_buf_destroy(m->mtp_kv_k);       m->mtp_kv_k       = NULL;
    pr_metal_buf_destroy(m->mtp_kv_k_idx);   m->mtp_kv_k_idx   = NULL;
    pr_cache_destroy(m->mtp_cache);          m->mtp_cache      = NULL;
    pr_metal_buf_destroy(m->mtp_trunk_buf);  m->mtp_trunk_buf  = NULL;
    pr_vm_slab_free(&m->mtp_slab);
    m->has_mtp = false;
}

static bool load_mtp_sidecars(PrModel *m, const PrModelConfig *cfg) {
    char mtp_trunk_path[512], mtp_exp_path[512];
    snprintf(mtp_trunk_path, sizeof(mtp_trunk_path), "%s/mtp_trunk.bin",   cfg->model_dir);
    snprintf(mtp_exp_path,   sizeof(mtp_exp_path),   "%s/mtp_experts.bin", cfg->model_dir);

    struct stat st_t, st_e;
    if (stat(mtp_trunk_path, &st_t) != 0 || stat(mtp_exp_path, &st_e) != 0) {
        return false; /* Optional sidecars absent */
    }
    if (st_e.st_size < (off_t)PR_EXPERT_BYTES) return false;

    FILE *tf = fopen(mtp_trunk_path, "rb");
    if (!tf) return false;

    PrTrunkHeader mhdr;
    if (fread(&mhdr, sizeof(mhdr), 1, tf) != 1 || mhdr.magic != PR_TRUNK_MAGIC ||
        mhdr.version != PR_FORMAT_VERSION || mhdr.dim != m->hdr.dim ||
        mhdr.n_tensors == 0 || mhdr.payload_bytes == 0) {
        fclose(tf);
        return false;
    }

    PrTensorEntry *entries = malloc((size_t)mhdr.n_tensors * sizeof(PrTensorEntry));
    if (!entries || fread(entries, sizeof(PrTensorEntry), mhdr.n_tensors, tf) != mhdr.n_tensors) {
        free(entries);
        fclose(tf);
        return false;
    }

    MtpWeights *w = &m->mtp_w;
    bool ok =
        req_off(entries, mhdr.n_tensors, "mtp_norm_h.weight",                            &w->norm_h) &&
        req_off(entries, mhdr.n_tensors, "mtp_norm_e.weight",                            &w->norm_e) &&
        req_off(entries, mhdr.n_tensors, "mtp_norm.weight",                              &w->norm_out) &&
        req_mat(entries, mhdr.n_tensors, "mtp_linear.weight",                            &w->linear) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.attention_norm.weight",           &w->attn_norm) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.attention.wq.weight",             &w->wq) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.attention.wk.weight",             &w->wk) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.attention.wv.weight",             &w->wv) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.attention.wo.weight",             &w->wo) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.attention.indexer.q_input_norm.weight", &w->idx_q_norm_w) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.attention.indexer.q_input_norm.bias",   &w->idx_q_norm_b) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.attention.indexer.wq_b.weight",         &w->idx_wq_b) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.attention.indexer.wk.weight",           &w->idx_wk) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.attention.indexer.weights_proj.weight", &w->idx_w_proj) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.attention.indexer.k_norm.weight",       &w->idx_k_norm_w) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.attention.indexer.k_norm.bias",         &w->idx_k_norm_b) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.shortcut_moe_pre_norm.weight",          &w->sc_pre_norm) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.gate.weight",                           &w->gate) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.router_biases",                         &w->router_biases) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.routed_expert_down_proj.weight",        &w->down_proj) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.routed_expert_norm.weight",             &w->routed_norm) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.routed_expert_up_proj.weight",          &w->up_proj) &&
        req_off(entries, mhdr.n_tensors, "mtp_layers.0.ffn_norm.weight",                       &w->ffn_norm) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.shared_experts.w1.weight",              &w->shared_w1) &&
        req_mat(entries, mhdr.n_tensors, "mtp_layers.0.shared_experts.w2.weight",              &w->shared_w2);
    free(entries);
    if (!ok) { fclose(tf); return false; }

    size_t slab_bytes = (size_t)mhdr.payload_bytes;
    if (!pr_vm_slab_alloc(&m->mtp_slab, mhdr.payload_bytes, PR_VM_ALLOC_VM_ALLOCATE)) { fclose(tf); return false; }
    if (fseeko(tf, (off_t)mhdr.payload_offset, SEEK_SET) != 0 ||
        fread(m->mtp_slab.ptr, 1, slab_bytes, tf) != slab_bytes) {
        fclose(tf);
        pr_vm_slab_free(&m->mtp_slab);
        return false;
    }
    fclose(tf);

    m->mtp_trunk_buf = pr_metal_wrap_nocopy_buffer(m->mctx, m->mtp_slab.ptr, m->mtp_slab.length);
    if (!m->mtp_trunk_buf) { destroy_mtp_sidecars(m); return false; }

    PrCacheConfig mccfg = {
        .backend              = PR_BACKEND_PATH_A,
        .evict_policy         = PR_EVICT_CLOCK_LFU,
        .shrink_mode          = PR_SHRINK_HARD_RELEASE,
        .sparse_page_size     = PR_SPARSE_16K,
        .initial_chunks       = 2, /* 510 MiB = 160/512 hot MTP experts (31.3%) */
        .max_chunks           = 3,
        .min_chunks           = 1,
        .age_interval_tokens  = 256,
        .use_mtlio_for_path_a = true,
        .pread_threads        = 4,
        .io_scratch_cap_bytes = 32ULL << 20,
        .io_priority          = PR_IO_PRIO_NORMAL,
        .experts_path         = mtp_exp_path,
    };
    m->mtp_cache = pr_cache_create(m->mctx, &mccfg);
    if (!m->mtp_cache) { destroy_mtp_sidecars(m); return false; }

    const uint32_t D = m->hdr.dim;
    m->mtp_kv_k_idx   = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_DSA_IDX_DIM  * sizeof(uint16_t), false);
    m->mtp_kv_k       = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_MQA_HEAD_DIM * sizeof(uint16_t), false);
    m->mtp_kv_v       = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_MQA_HEAD_DIM * sizeof(uint16_t), false);
    m->mtp_e_buf      = pr_metal_alloc_buffer(m->mctx, (uint64_t)D * sizeof(float), false);
    m->mtp_h_last     = pr_metal_alloc_buffer(m->mctx, (uint64_t)D * sizeof(float), false);
    m->mtp_h_verify   = pr_metal_alloc_buffer(m->mctx, (uint64_t)PR_VERIFY_MAX_BATCH * D * sizeof(float), false);
    m->mtp_eh_buf     = pr_metal_alloc_buffer(m->mctx, (uint64_t)2u * D * sizeof(float), false);
    m->mtp_x_buf      = pr_metal_alloc_buffer(m->mctx, (uint64_t)D * sizeof(float), true);
    m->mtp_logits_buf = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->hdr.vocab_size * sizeof(float), false);

    if (!m->mtp_kv_k_idx || !m->mtp_kv_k || !m->mtp_kv_v || !m->mtp_e_buf ||
        !m->mtp_h_last || !m->mtp_h_verify || !m->mtp_eh_buf || !m->mtp_x_buf || !m->mtp_logits_buf) {
        destroy_mtp_sidecars(m);
        return false;
    }

    m->has_mtp        = true;
    m->mtp_pos        = 0;
    fprintf(stderr, "[mtp] loaded mtp_trunk.bin (%.1f MiB) + mtp_experts.bin (2 cache chunks = 510 MiB)\n",
            (double)slab_bytes / (1024.0 * 1024.0));
    return true;
}

static bool parse_blocks_from_pattern(const char *pat, BlockWeights *blocks, uint32_t *out_n,
                                      uint32_t *out_gdp, uint32_t *out_mqa) {
    size_t len = strlen(pat);
    uint32_t nb = 0;
    int8_t gdp_ord = 0, mqa_ord = 0, moe_ord = 0;
    size_t i = 0;
    while (i < len) {
        if (nb >= PR_NUM_BLOCKS) return false;
        PrBlockDesc *d = &blocks[nb].desc;
        d->ckpt_layer_idx = (uint16_t)i;
        d->gdp_idx = -1; d->mqa_idx = -1; d->moe_idx = -1;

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
    m->n_moe_layers = 0;
    for (uint32_t bi = 0; bi < m->n_blocks; bi++) {
        if (m->blocks[bi].desc.moe_idx >= 0) m->n_moe_layers++;
    }
    m->allow_missing_experts = cfg->allow_missing_experts;
    /* Compute 64-bit FNV-1a fingerprint over trunk header + tensor directory so any repack
     * or precision-policy change automatically invalidates & prunes stale .prstate caches! */
    {
        uint64_t fp = 0xCBF29CE484222325ULL;
        const uint8_t *hb = (const uint8_t *)&m->hdr;
        for (size_t i = 0; i < sizeof(m->hdr); i++) { fp ^= hb[i]; fp *= 0x100000001B3ULL; }
        const uint8_t *eb = (const uint8_t *)entries;
        size_t elen = (size_t)m->hdr.n_tensors * sizeof(PrTensorEntry);
        for (size_t i = 0; i < elen; i++) { fp ^= eb[i]; fp *= 0x100000001B3ULL; }
        m->trunk_fingerprint = fp;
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

    /* 3. Attach Tier 2 Dynamic Expert Cache (native MXFP4 experts.bin) */
    off_t exp_size = 0;
    {
        int efd = open(experts_path, O_RDONLY);
        if (efd >= 0) {
            exp_size = lseek(efd, 0, SEEK_END);
            close(efd);
        }
    }
    uint64_t expected_experts = (uint64_t)m->n_moe_layers * PR_EXPERTS_PER_LAYER;
    uint64_t expected_bytes   = expected_experts * PR_EXPERT_BYTES;
    m->available_experts_cap  = (exp_size > 0) ? (uint32_t)((uint64_t)exp_size / PR_EXPERT_BYTES) : 0;
    if (!cfg->allow_missing_experts) {
        if (exp_size <= 0 || (uint64_t)exp_size != expected_bytes) {
            fprintf(stderr,
                    "[model] invalid or incomplete experts.bin at '%s': got %lld bytes (%u experts), "
                    "expected %llu bytes (%llu experts) — pass --allow-missing-experts only for synthetic test models\n",
                    experts_path, (long long)exp_size, m->available_experts_cap,
                    (unsigned long long)expected_bytes, (unsigned long long)expected_experts);
            pr_model_destroy(m);
            return NULL;
        }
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
    /* Startup Mach VM admission guard (inspired by Lunelette):
     *   If other apps are already occupying RAM, auto-clamp initial_chunks to leave >= 3.0 GiB
     *   headroom for macOS + KV + Tier-3 prefill ring + lazy prefill/verify scratch, avoiding
     *   startup swap thrashing. The elastic cache auto-grows back toward max_chunks once RAM frees up. */
    uint64_t avail_bytes = 0;
    if (ccfg.initial_chunks > 1 && pr_vm_available_bytes(&avail_bytes)) {
        const uint64_t D_est  = m->hdr.dim;
        const uint64_t BS_est = PR_PREFILL_SUB_MAX;
        const uint64_t BO_est = PR_PREFILL_OUTER_CAP;
        const uint64_t gdp_lyr_f32 = (uint64_t)PR_GDP_N_HEADS * PR_GDP_QK_DIM * PR_GDP_V_DIM +
                                     3u * (3072u + 9216u + 4608u);
        uint64_t kv_bytes = (uint64_t)m->n_mqa_layers * m->max_seq_len *
                            (PR_DSA_IDX_DIM + 2u * PR_MQA_HEAD_DIM) * sizeof(uint16_t);
        uint64_t ring_bytes = (uint64_t)(2u * PR_PREFILL_RING_HALF) * PR_EXPERT_BYTES;
        uint64_t pf_sub_bytes =
            (uint64_t)PR_PREFILL_MOE_TILE * PR_EXPERT_HIDDEN_DIM * sizeof(float) +
            PR_GDP_WY_SCRATCH_BYTES +
            BS_est * ((uint64_t)m->max_seq_len + PR_DSA_TOPK +
                      4u * D_est + PR_DENSE_FFN_DIM + PR_EXPERTS_PER_LAYER +
                      2u * (3072u + 9216u + 4608u + 72u + 24u + 1536u) +
                      2u * PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM + 2u * PR_MQA_HEAD_DIM +
                      PR_DSA_IDX_HEADS * PR_DSA_IDX_DIM + 2u * PR_DSA_IDX_DIM + PR_DSA_IDX_HEADS) * sizeof(float);
        uint64_t pf_outer_bytes =
            BO_est * (D_est * sizeof(uint16_t) +
                      ((PR_WIDE_STREAMS + 1u) * D_est + 3u * PR_EXPERT_LATENT_DIM +
                       4u * PR_ACTIVE_EXPERTS_PER_TOK) * sizeof(float));
        uint64_t verify_bytes =
            (uint64_t)PR_VERIFY_MAX_BATCH * ((uint64_t)m->hdr.vocab_size + (uint64_t)m->n_gdp_layers * gdp_lyr_f32) * sizeof(float);
        uint64_t base_state_bytes =
            ((uint64_t)m->n_gdp_layers * gdp_lyr_f32 + (uint64_t)m->hdr.vocab_size) * sizeof(float);
        uint64_t fixed_reserve = kv_bytes + ring_bytes + pf_sub_bytes + pf_outer_bytes +
                                 verify_bytes + base_state_bytes + (3ULL << 30);
        uint64_t chunk_bytes   = PR_CHUNK_BYTES;
        uint32_t safe_chunks   = (avail_bytes > fixed_reserve)
                                     ? (uint32_t)((avail_bytes - fixed_reserve) / chunk_bytes)
                                     : ccfg.min_chunks;
        if (safe_chunks < ccfg.min_chunks) safe_chunks = ccfg.min_chunks;
        if (safe_chunks < ccfg.initial_chunks) {
            fprintf(stderr,
                    "[mem_guard] Available RAM %.2f GiB (reserve %.2f GiB) -> clamping initial Tier-2 cache "
                    "%u -> %u chunks (%.2f GiB; elastic cap %u)\n",
                    (double)avail_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)fixed_reserve / (1024.0 * 1024.0 * 1024.0),
                    ccfg.initial_chunks, safe_chunks,
                    (double)safe_chunks * (double)chunk_bytes / (1024.0 * 1024.0 * 1024.0), ccfg.max_chunks);
            ccfg.initial_chunks = safe_chunks;
        }
    }

    m->cache = pr_cache_create(m->mctx, &ccfg);
    if (!m->cache) { pr_model_destroy(m); return NULL; }
    m->cache_max_chunks = ccfg.max_chunks;
    {
        PrDeviceInfo di;
        pr_metal_get_device_info(m->mctx, &di);
        m->rec_max_working_set = di.recommended_max_working_set;
    }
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

    /* FP16 KV cache in Shared unified memory -> 10 KiB/tok total across all 8 layers (128K = 1.25 GiB!) */
    bool base_ok = (m->embed_row_buf && m->streams_buf && m->x_norm_buf && m->sub_out_buf &&
                    m->ffn_hid_buf && m->sc_norm_buf && m->router_logits && m->router_ids &&
                    m->router_weights && m->latent_in_buf && m->latent_norm_buf && m->moe_hid_buf &&
                    m->latent_out_buf && m->gdp_q_raw && m->gdp_k_raw && m->gdp_v_raw &&
                    m->gdp_q && m->gdp_k && m->gdp_v && m->gdp_beta_raw && m->gdp_decay_raw &&
                    m->gdp_beta && m->gdp_decay && m->gdp_gate && m->gdp_o &&
                    m->mqa_q && m->mqa_k && m->mqa_v && m->mqa_o &&
                    m->idx_qn && m->idx_q && m->idx_k_raw && m->idx_k && m->idx_w &&
                    m->dsa_scores && m->dsa_sel_idx && m->logits_buf &&
                    m->gdp_states && m->gdp_q_conv_st && m->gdp_k_conv_st && m->gdp_v_conv_st);
    for (uint32_t i = 0; i < m->n_mqa_layers && i < 8; i++) {
        m->kv_k_idx[i] = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_DSA_IDX_DIM * sizeof(uint16_t), false);
        m->kv_k[i]     = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_MQA_HEAD_DIM * sizeof(uint16_t), false);
        m->kv_v[i]     = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->max_seq_len * PR_MQA_HEAD_DIM * sizeof(uint16_t), false);
        if (!m->kv_k_idx[i] || !m->kv_k[i] || !m->kv_v[i]) base_ok = false;
    }
    if (!base_ok) {
        fprintf(stderr, "[model] failed allocating Tier-3/4 scratch or KV buffers (max_seq=%u)\n", m->max_seq_len);
        pr_model_destroy(m);
        return NULL;
    }

    if (cfg->prefix_cache_dir && cfg->prefix_cache_dir[0] != '\0') {
        snprintf(m->prefix_cache_dir, sizeof(m->prefix_cache_dir), "%s", cfg->prefix_cache_dir);
        mkdir(m->prefix_cache_dir, 0755);
        DIR *dir = opendir(m->prefix_cache_dir);
        if (dir) {
            struct dirent *de;
            uint32_t pruned = 0;
            while ((de = readdir(dir)) != NULL && m->n_disk_prefixes < PR_PREFIX_DISK_MAX_SLOTS) {
                size_t nl = strlen(de->d_name);
                if (nl < 9 || strcmp(de->d_name + nl - 8, ".prstate") != 0) continue;
                char fpath[768];
                snprintf(fpath, sizeof(fpath), "%s/%s", m->prefix_cache_dir, de->d_name);
                FILE *f = fopen(fpath, "rb");
                if (!f) continue;
                PrPrefixFileHdr fh;
                bool obsolete = false;
                if (fread(&fh, sizeof(fh), 1, f) == 1 && fh.magic == PR_PREFIX_MAGIC) {
                    if (fh.version != 3 || fh.trunk_fingerprint != m->trunk_fingerprint) {
                        obsolete = true;
                    } else if (fh.n_tokens > 0 && fh.n_tokens < m->max_seq_len &&
                               fh.n_gdp_layers == m->n_gdp_layers && fh.n_mqa_layers == m->n_mqa_layers &&
                               fh.trunk_quant_mode == m->hdr.trunk_quant_mode) {
                        uint32_t *toks = malloc((size_t)fh.n_tokens * sizeof(uint32_t));
                        if (toks && fread(toks, sizeof(uint32_t), fh.n_tokens, f) == fh.n_tokens) {
                            PrDiskPrefixEntry *e = &m->disk_prefixes[m->n_disk_prefixes++];
                            snprintf(e->path, sizeof(e->path), "%s", fpath);
                            e->n_tokens = fh.n_tokens;
                            e->hash_lo  = fh.hash_lo;
                            e->hash_hi  = fh.hash_hi;
                            e->tokens   = toks;
                        } else {
                            free(toks);
                        }
                    }
                }
                fclose(f);
                if (obsolete) {
                    remove(fpath);
                    pruned++;
                }
            }
            closedir(dir);
            if (pruned > 0) {
                fprintf(stderr, "[prefix_cache] pruned %u stale/incompatible .prstate file(s) from '%s'\n",
                        pruned, m->prefix_cache_dir);
            }
            if (m->n_disk_prefixes > 0) {
                fprintf(stderr, "[prefix_cache] indexed %u on-disk prefix state(s) in '%s'\n",
                        m->n_disk_prefixes, m->prefix_cache_dir);
            }
        }
    }

    if (!cfg->disable_mtp) {
        (void)load_mtp_sidecars(m, cfg);
    }

    pr_model_reset_state(m);
    return m;
}

void pr_model_reset_state(PrModel *m) {
    if (!m) return;
    m->pos = 0;
    m->has_logits = false;
    m->snap_pos = 0;
    m->mtp_pos = 0;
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

static void free_prefill_scratch(PrPrefillScratch *pf) {
    if (!pf || !pf->ready) return;
    pr_metal_buf_destroy(pf->dsa_sel_idx);
    pr_metal_buf_destroy(pf->dsa_scores);
    pr_metal_buf_destroy(pf->idx_w);
    pr_metal_buf_destroy(pf->idx_k);
    pr_metal_buf_destroy(pf->idx_k_raw);
    pr_metal_buf_destroy(pf->idx_q);
    pr_metal_buf_destroy(pf->idx_qn);
    pr_metal_buf_destroy(pf->mqa_o);
    pr_metal_buf_destroy(pf->mqa_v);
    pr_metal_buf_destroy(pf->mqa_k);
    pr_metal_buf_destroy(pf->mqa_q);
    pr_metal_buf_destroy(pf->gdp_wy_scratch);
    pr_metal_buf_destroy(pf->gdp_o);
    pr_metal_buf_destroy(pf->gdp_gate);
    pr_metal_buf_destroy(pf->gdp_decay);
    pr_metal_buf_destroy(pf->gdp_beta);
    pr_metal_buf_destroy(pf->gdp_decay_raw);
    pr_metal_buf_destroy(pf->gdp_beta_raw);
    pr_metal_buf_destroy(pf->gdp_v);
    pr_metal_buf_destroy(pf->gdp_k);
    pr_metal_buf_destroy(pf->gdp_q);
    pr_metal_buf_destroy(pf->gdp_v_raw);
    pr_metal_buf_destroy(pf->gdp_k_raw);
    pr_metal_buf_destroy(pf->gdp_q_raw);
    pr_metal_buf_destroy(pf->router_logits);
    pr_metal_buf_destroy(pf->ffn_hid);
    pr_metal_buf_destroy(pf->sc_norm);
    pr_metal_buf_destroy(pf->sub_out);
    pr_metal_buf_destroy(pf->x_norm);
    pr_metal_buf_destroy(pf->moe_hid);
    pr_metal_buf_destroy(pf->task_weights);
    pr_metal_buf_destroy(pf->task_tok_ids);
    pr_metal_buf_destroy(pf->router_weights);
    pr_metal_buf_destroy(pf->router_ids);
    pr_metal_buf_destroy(pf->latent_norm);
    pr_metal_buf_destroy(pf->latent_out);
    pr_metal_buf_destroy(pf->latent_in);
    pr_metal_buf_destroy(pf->shared_out);
    pr_metal_buf_destroy(pf->streams);
    pr_metal_buf_destroy(pf->embed_rows);
    memset(pf, 0, sizeof(*pf));
}

static void free_prefill_outer_bufs(PrPrefillScratch *pf) {
    pr_metal_buf_destroy(pf->task_weights);   pf->task_weights   = NULL;
    pr_metal_buf_destroy(pf->task_tok_ids);   pf->task_tok_ids   = NULL;
    pr_metal_buf_destroy(pf->router_weights); pf->router_weights = NULL;
    pr_metal_buf_destroy(pf->router_ids);     pf->router_ids     = NULL;
    pr_metal_buf_destroy(pf->latent_norm);    pf->latent_norm    = NULL;
    pr_metal_buf_destroy(pf->latent_out);     pf->latent_out     = NULL;
    pr_metal_buf_destroy(pf->latent_in);      pf->latent_in      = NULL;
    pr_metal_buf_destroy(pf->shared_out);     pf->shared_out     = NULL;
    pr_metal_buf_destroy(pf->streams);        pf->streams        = NULL;
    pr_metal_buf_destroy(pf->embed_rows);     pf->embed_rows     = NULL;
    pf->outer_cap = 0;
}

static bool ensure_prefill_scratch(PrModel *m, uint32_t need_outer) {
    PrPrefillScratch *pf = &m->pf;
    const uint64_t BS = PR_PREFILL_SUB_MAX;
    const uint64_t D  = m->hdr.dim;

    uint32_t target_outer = (need_outer < 1024u) ? 1024u : need_outer;
    if (target_outer > PR_PREFILL_OUTER_CAP) target_outer = PR_PREFILL_OUTER_CAP;
    /* Round up to multiple of 1024 so we don't reallocate on slight growth */
    target_outer = ((target_outer + 1023u) / 1024u) * 1024u;
    if (target_outer > PR_PREFILL_OUTER_CAP) target_outer = PR_PREFILL_OUTER_CAP;

    if (!pf->ready) {
        pf->moe_hid        = pr_metal_alloc_buffer(m->mctx, (uint64_t)PR_PREFILL_MOE_TILE * PR_EXPERT_HIDDEN_DIM * sizeof(float), true);
        pf->x_norm         = pr_metal_alloc_buffer(m->mctx, BS * D * sizeof(float), true);
        pf->sub_out        = pr_metal_alloc_buffer(m->mctx, BS * D * sizeof(float), true);
        pf->sc_norm        = pr_metal_alloc_buffer(m->mctx, BS * D * sizeof(float), true);
        pf->ffn_hid        = pr_metal_alloc_buffer(m->mctx, BS * PR_DENSE_FFN_DIM * sizeof(float), true);
        pf->router_logits  = pr_metal_alloc_buffer(m->mctx, BS * PR_EXPERTS_PER_LAYER * sizeof(float), true);

        pf->gdp_q_raw      = pr_metal_alloc_buffer(m->mctx, BS * 3072u * sizeof(float), true);
        pf->gdp_k_raw      = pr_metal_alloc_buffer(m->mctx, BS * 9216u * sizeof(float), true);
        pf->gdp_v_raw      = pr_metal_alloc_buffer(m->mctx, BS * 4608u * sizeof(float), true);
        pf->gdp_q          = pr_metal_alloc_buffer(m->mctx, BS * 3072u * sizeof(float), true);
        pf->gdp_k          = pr_metal_alloc_buffer(m->mctx, BS * 9216u * sizeof(float), true);
        pf->gdp_v          = pr_metal_alloc_buffer(m->mctx, BS * 4608u * sizeof(float), true);
        pf->gdp_beta_raw   = pr_metal_alloc_buffer(m->mctx, BS * 72u   * sizeof(float), true);
        pf->gdp_decay_raw  = pr_metal_alloc_buffer(m->mctx, BS * 24u   * sizeof(float), true);
        pf->gdp_beta       = pr_metal_alloc_buffer(m->mctx, BS * 72u   * sizeof(float), true);
        pf->gdp_decay      = pr_metal_alloc_buffer(m->mctx, BS * 24u   * sizeof(float), true);
        pf->gdp_gate       = pr_metal_alloc_buffer(m->mctx, BS * 1536u * sizeof(float), true);
        pf->gdp_o          = pr_metal_alloc_buffer(m->mctx, BS * 1536u * sizeof(float), true);
        pf->gdp_wy_scratch = pr_metal_alloc_buffer(m->mctx, PR_GDP_WY_SCRATCH_BYTES, true);

        pf->mqa_q          = pr_metal_alloc_buffer(m->mctx, BS * PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM * sizeof(float), true);
        pf->mqa_k          = pr_metal_alloc_buffer(m->mctx, BS * PR_MQA_HEAD_DIM * sizeof(float), true);
        pf->mqa_v          = pr_metal_alloc_buffer(m->mctx, BS * PR_MQA_HEAD_DIM * sizeof(float), true);
        pf->mqa_o          = pr_metal_alloc_buffer(m->mctx, BS * PR_MQA_Q_HEADS * PR_MQA_HEAD_DIM * sizeof(float), true);
        pf->idx_qn         = pr_metal_alloc_buffer(m->mctx, BS * D * sizeof(float), true);
        pf->idx_q          = pr_metal_alloc_buffer(m->mctx, BS * PR_DSA_IDX_HEADS * PR_DSA_IDX_DIM * sizeof(float), true);
        pf->idx_k_raw      = pr_metal_alloc_buffer(m->mctx, BS * PR_DSA_IDX_DIM * sizeof(float), true);
        pf->idx_k          = pr_metal_alloc_buffer(m->mctx, BS * PR_DSA_IDX_DIM * sizeof(float), true);
        pf->idx_w          = pr_metal_alloc_buffer(m->mctx, BS * PR_DSA_IDX_HEADS * sizeof(float), true);
        pf->dsa_scores     = pr_metal_alloc_buffer(m->mctx, BS * (uint64_t)m->max_seq_len * sizeof(float), true);
        pf->dsa_sel_idx    = pr_metal_alloc_buffer(m->mctx, BS * PR_DSA_TOPK * sizeof(uint32_t), true);
        pf->ready = (pf->moe_hid && pf->x_norm && pf->sub_out && pf->sc_norm && pf->ffn_hid &&
                     pf->router_logits && pf->gdp_q_raw && pf->gdp_k_raw && pf->gdp_v_raw &&
                     pf->gdp_q && pf->gdp_k && pf->gdp_v && pf->gdp_beta_raw && pf->gdp_decay_raw &&
                     pf->gdp_beta && pf->gdp_decay && pf->gdp_gate && pf->gdp_o && pf->gdp_wy_scratch &&
                     pf->mqa_q && pf->mqa_k && pf->mqa_v && pf->mqa_o && pf->idx_qn && pf->idx_q &&
                     pf->idx_k_raw && pf->idx_k && pf->idx_w && pf->dsa_scores && pf->dsa_sel_idx);
        if (!pf->ready) { free_prefill_scratch(pf); return false; }
    }

    if (pf->outer_cap < target_outer) {
        free_prefill_outer_bufs(pf);
        const uint64_t BO = target_outer;
        pf->embed_rows     = pr_metal_alloc_buffer(m->mctx, BO * D * sizeof(uint16_t), false);
        pf->streams        = pr_metal_alloc_buffer(m->mctx, BO * PR_WIDE_STREAMS * D * sizeof(float), true);
        pf->shared_out     = pr_metal_alloc_buffer(m->mctx, BO * D * sizeof(float), true);
        pf->latent_in      = pr_metal_alloc_buffer(m->mctx, BO * PR_EXPERT_LATENT_DIM * sizeof(float), true);
        pf->latent_out     = pr_metal_alloc_buffer(m->mctx, BO * PR_EXPERT_LATENT_DIM * sizeof(float), true);
        pf->latent_norm    = pr_metal_alloc_buffer(m->mctx, BO * PR_EXPERT_LATENT_DIM * sizeof(float), true);
        pf->router_ids     = pr_metal_alloc_buffer(m->mctx, BO * PR_ACTIVE_EXPERTS_PER_TOK * sizeof(uint32_t), false);
        pf->router_weights = pr_metal_alloc_buffer(m->mctx, BO * PR_ACTIVE_EXPERTS_PER_TOK * sizeof(float), false);
        pf->task_tok_ids   = pr_metal_alloc_buffer(m->mctx, BO * PR_ACTIVE_EXPERTS_PER_TOK * sizeof(uint32_t), false);
        pf->task_weights   = pr_metal_alloc_buffer(m->mctx, BO * PR_ACTIVE_EXPERTS_PER_TOK * sizeof(float), false);
        if (!pf->embed_rows || !pf->streams || !pf->shared_out || !pf->latent_in ||
            !pf->latent_out || !pf->latent_norm || !pf->router_ids || !pf->router_weights ||
            !pf->task_tok_ids || !pf->task_weights) {
            free_prefill_outer_bufs(pf);
            return false;
        }
        pf->outer_cap = target_outer;
    }
    return true;
}

void pr_model_destroy(PrModel *m) {
    if (!m) return;
    if (m->mctx) pr_metal_pressure_stop(m->mctx);
    destroy_mtp_sidecars(m);
    pr_metal_buf_destroy(m->verify_v_conv_hist);
    pr_metal_buf_destroy(m->verify_k_conv_hist);
    pr_metal_buf_destroy(m->verify_q_conv_hist);
    pr_metal_buf_destroy(m->verify_gdp_hist);
    pr_metal_buf_destroy(m->verify_logits);
    free_prefill_scratch(&m->pf);
    for (uint32_t i = 0; i < m->n_disk_prefixes; i++) {
        free(m->disk_prefixes[i].tokens);
    }
    free(m->snap_tokens);
    free(m->snap_gdp_states);
    free(m->snap_q_conv);
    free(m->snap_k_conv);
    free(m->snap_v_conv);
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

    pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, g->read_logit, m->trunk_buf, g->norm, &wargs, m->x_norm_buf);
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
    pr_enc_gdp_gate_decay(b, m->gdp_beta_raw, m->gdp_decay_raw, m->trunk_buf, g->A_log, m->trunk_buf, g->dt_bias,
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
    pr_enc_wide_write_bf16(b, m->streams_buf, m->sub_out_buf, m->trunk_buf, g->ret_logit, m->trunk_buf, g->write_logit, &wargs);
}

/* Encode one SparseMQA + DSA Lightning Indexer mixer sublayer into an open command batch */
static void encode_sparse_mqa_mixer(PrModel *m, PrCmdBatch *b, const BlockWeights *bw) {
    const SparseMqaOffsets *s = &bw->mqa;
    const uint32_t D = m->hdr.dim;
    const uint32_t mid = (uint32_t)bw->desc.mqa_idx;
    const uint32_t seq_len = m->pos + 1;
    PrWideResArgs wargs = { .dim = D, .num_streams = PR_WIDE_STREAMS, .max_forget = 0.1f, .norm_eps = 1e-5f };

    pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, s->read_logit, m->trunk_buf, s->norm, &wargs, m->x_norm_buf);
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
    pr_enc_layernorm_bf16(b, m->x_norm_buf, m->trunk_buf, s->idx_q_norm_w, m->trunk_buf, s->idx_q_norm_b, &ln_q, m->idx_qn);
    enc_trunk_matvec(b, m->trunk_buf, s->idx_wk,     m->x_norm_buf, &mik, m->idx_k_raw);
    enc_trunk_matvec(b, m->trunk_buf, s->idx_w_proj, m->x_norm_buf, &miw, m->idx_w);
    pr_batch_barrier(b);

    /* Indexer Q projection & K LayerNorm */
    PrBf16MatvecArgs miq = { .M = 512, .K = D, .mode = PR_MATVEC_PLAIN };
    PrNormArgs ln_k      = { .dim = 128, .eps = 1e-6f };
    enc_trunk_matvec(b, m->trunk_buf, s->idx_wq_b, m->idx_qn, &miq, m->idx_q);
    pr_enc_layernorm_bf16(b, m->idx_k_raw, m->trunk_buf, s->idx_k_norm_w, m->trunk_buf, s->idx_k_norm_b, &ln_k, m->idx_k);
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
    pr_enc_wide_write_bf16(b, m->streams_buf, m->sub_out_buf, m->trunk_buf, s->ret_logit, m->trunk_buf, s->write_logit, &wargs);
}

static void maybe_grow_tier2_cache(PrModel *m) {
    m->decode_step_count++;
    /* Elastic Tier-2 auto-growth: gently expand +1 chunk (255 MiB) when OS pressure is Normal
     * and headroom >= 2.5 GiB below recommendedMaxWorkingSetSize (30s cooldown after WARN). */
    if ((m->decode_step_count & 63u) == 0u &&
        pr_cache_live_chunks(m->cache) < m->cache_max_chunks) {
        double tnow = now_ms();
        if ((tnow - m->last_pressure_warn_ms) >= 30000.0 &&
            (tnow - m->last_grow_ms) >= 5000.0 &&
            pr_os_pressure_level() == PR_PRESSURE_NORMAL) {
            PrProcMemStats pm = {0};
            uint64_t margin = (uint64_t)2560 * 1024ULL * 1024ULL;
            if (pr_proc_mem_stats(&pm) &&
                (m->rec_max_working_set == 0 ||
                 pm.phys_footprint + margin < m->rec_max_working_set)) {
                if (pr_cache_try_grow_chunk(m->cache)) {
                    m->last_grow_ms = tnow;
                    uint32_t live = pr_cache_live_chunks(m->cache);
                    fprintf(stderr, "[elastic_cache] grew Tier-2 cache -> %u/%u chunks (%.2f GiB, OS pressure=1)\n",
                            live, m->cache_max_chunks, (double)live * 255.0 / 1024.0);
                }
            }
        }
    }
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
            pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, d->read_logit, m->trunk_buf, d->norm, &wargs, m->x_norm_buf);
            pr_batch_barrier(b);
            PrBf16MatvecArgs mw1 = { .M = PR_DENSE_FFN_DIM, .K = D, .mode = PR_MATVEC_CLAMPED_RELU2, .clamp_scale = 16.0f };
            PrBf16MatvecArgs mw2 = { .M = D, .K = PR_DENSE_FFN_DIM, .mode = PR_MATVEC_PLAIN };
            enc_trunk_matvec(b, m->trunk_buf, d->w1, m->x_norm_buf, &mw1, m->ffn_hid_buf);
            pr_batch_barrier(b);
            enc_trunk_matvec(b, m->trunk_buf, d->w2, m->ffn_hid_buf, &mw2, m->sub_out_buf);
            pr_batch_barrier(b);
            pr_enc_wide_write_bf16(b, m->streams_buf, m->sub_out_buf, m->trunk_buf, d->ret_logit, m->trunk_buf, d->write_logit, &wargs);
            pr_batch_barrier(b);
            continue;
        }

        /* === Paired (Mixer + Shortcut MoE) Block with Fused CB2(L-1)+CB1(L) & Async NVMe Overlap === */
        const MoeOffsets *mo = &bw->moe;

        /* Append CB1 (Pre-mixer Shortcut Router + Latent Down-Projection) onto the ALREADY-OPEN batch `b`! */
        pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, mo->sc_read_logit, m->trunk_buf, mo->sc_pre_norm,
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
        if (!cb_ok || pr_cache_consume_io_error(m->cache)) return false;

        /* Convert layer-local expert IDs [0..511] to global IDs [0..14335] and kick off ASYNC NVMe reads! */
        const uint32_t *local_ids = (const uint32_t *)pr_metal_buf_contents(m->router_ids);
        const float    *rweights  = (const float *)pr_metal_buf_contents(m->router_weights);
        uint32_t global_ids[PR_ACTIVE_EXPERTS_PER_TOK];
        uint32_t moe_base = (uint32_t)bw->desc.moe_idx * PR_EXPERTS_PER_LAYER;
        for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
            uint32_t g = moe_base + local_ids[k];
            if (m->allow_missing_experts && m->available_experts_cap > 0 && g >= m->available_experts_cap) {
                g = g % m->available_experts_cap; /* Synthetic mini-file wrap (explicitly opted in) */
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
        pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, mo->ffn_read_logit, m->trunk_buf, mo->ffn_norm,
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

        /* Routed Experts (top-10 on latent_in_buf) -> routed_expert_norm -> up_proj accumulated onto shared_experts! */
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
                               mo->ffn_ret_logit, m->trunk_buf, mo->ffn_write_logit, &wargs);
        pr_batch_barrier(b);

        prev_acq = acq;
        has_prev_acq = true;
    }

    /* 3. Final WideResidual readout + RMSNorm + lm_head fused directly onto the final block's batch! */
    if (compute_logits) {
        PrMetalBuf *h_out = m->has_mtp ? m->mtp_h_last : m->x_norm_buf;
        pr_enc_wide_read_norm_bf16(b, m->streams_buf, m->trunk_buf, m->off_final_read_logit,
                                   m->trunk_buf, m->off_final_norm, &wargs, h_out);
        pr_batch_barrier(b);
        PrBf16MatvecArgs mlm = { .M = m->hdr.vocab_size, .K = D, .mode = PR_MATVEC_PLAIN };
        enc_trunk_matvec(b, m->trunk_buf, m->mat_lm_head, h_out, &mlm, m->logits_buf);
    }

    bool final_ok = pr_batch_commit(b, true, NULL);
    if (has_prev_acq) {
        pr_cache_release_layer(m->cache, &prev_acq);
        has_prev_acq = false;
    }
    tel.lm_head_ms = now_ms() - t_stage0;
    if (!final_ok || pr_cache_consume_io_error(m->cache)) return false;

    m->pos++;
    m->has_logits = compute_logits;
    if (!is_prefill) {
        pr_cache_on_token_done(m->cache);
        maybe_grow_tier2_cache(m);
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

/* ---------- Batched Prefill Mixer Encoders (sub-chunk S <= 128 inside outer B <= 1024) ---------- */

typedef struct {
    double gdp_proj_ms;
    double gdp_recur_ms;
    double mqa_proj_ms;
    double mqa_idx_ms;
    double mqa_topk_ms;
    double mqa_attn_ms;
    double res_encode_ms;
    double res_gpu_ms;
    double miss_io_wait_ms;
    double miss_encode_ms;
    double miss_gpu_ms;
    double miss_enqueue_ms;
    double shared_ms;
    double up_write_ms;
    uint64_t res_exp;
    uint64_t res_micro;
    uint64_t res_mpp;
    uint64_t res_toks;
    uint64_t miss_exp;
    uint64_t miss_micro;
    uint64_t miss_mpp;
    uint64_t miss_toks;
} PrPrefillProf;

static bool encode_gdp_mixer_batch(PrModel *m, PrCmdBatch **bp, const BlockWeights *bw,
                                   uint32_t sub0, uint32_t S, bool save_verify_hist,
                                   PrPrefillProf *prof) {
    PrCmdBatch *b = *bp;
    PrPrefillScratch *pf = &m->pf;
    const GdpOffsets *g = &bw->gdp;
    const uint32_t D = m->hdr.dim;
    const uint32_t gid = (uint32_t)bw->desc.gdp_idx;
    const uint64_t st_slice_off = (uint64_t)sub0 * PR_WIDE_STREAMS * D * sizeof(float);
    PrWideResArgs wargs = { .dim = D, .num_streams = PR_WIDE_STREAMS, .max_forget = 0.1f, .norm_eps = 1e-5f };

    pr_enc_wide_read_norm_bf16_batch(b, pf->streams, st_slice_off, m->trunk_buf, g->read_logit, g->norm,
                                     S, &wargs, pf->x_norm, 0);
    pr_batch_barrier(b);

    PrMatmulBatchArgs mq  = { .M = 3072, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs mk  = { .M = 9216, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs mv  = { .M = 4608, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs mgt = { .M = 1536, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs mbt = { .M = 72,   .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs mdc = { .M = 24,   .K = D, .B = S, .mode = PR_MATVEC_PLAIN };

    enc_trunk_matmul_batch(b, m->trunk_buf, g->wq,      pf->x_norm, 0, &mq,  pf->gdp_q_raw,     0);
    enc_trunk_matmul_batch(b, m->trunk_buf, g->wk,      pf->x_norm, 0, &mk,  pf->gdp_k_raw,     0);
    enc_trunk_matmul_batch(b, m->trunk_buf, g->wv,      pf->x_norm, 0, &mv,  pf->gdp_v_raw,     0);
    enc_trunk_matmul_batch(b, m->trunk_buf, g->wo_gate, pf->x_norm, 0, &mgt, pf->gdp_gate,      0);
    enc_trunk_matmul_batch(b, m->trunk_buf, g->w_beta,  pf->x_norm, 0, &mbt, pf->gdp_beta_raw,  0);
    enc_trunk_matmul_batch(b, m->trunk_buf, g->w_decay, pf->x_norm, 0, &mdc, pf->gdp_decay_raw, 0);
    pr_batch_barrier(b);

    PrGdpConvBatchArgs cq = { .channels = 3072, .head_dim = 128, .apply_l2norm = 2, .B = S, .eps = 1e-6f };
    PrGdpConvBatchArgs ck = { .channels = 9216, .head_dim = 128, .apply_l2norm = 1, .B = S, .eps = 1e-6f };
    PrGdpConvBatchArgs cv = { .channels = 4608, .head_dim = 64,  .apply_l2norm = 0, .B = S, .eps = 1e-6f };
    PrGdpGateDecayArgs gd = { .n_heads = 24, .num_p = 3 };

    uint64_t qc_off = (uint64_t)gid * 3u * 3072u * sizeof(float);
    uint64_t kc_off = (uint64_t)gid * 3u * 9216u * sizeof(float);
    uint64_t vc_off = (uint64_t)gid * 3u * 4608u * sizeof(float);
    if (save_verify_hist) {
        pr_enc_gdp_conv_norm_verify(b, m->gdp_q_conv_st, qc_off, m->trunk_buf, g->q_conv, pf->gdp_q_raw, &cq,
                                    pf->gdp_q, m->verify_q_conv_hist, (uint64_t)PR_VERIFY_MAX_BATCH * qc_off);
        pr_enc_gdp_conv_norm_verify(b, m->gdp_k_conv_st, kc_off, m->trunk_buf, g->k_conv, pf->gdp_k_raw, &ck,
                                    pf->gdp_k, m->verify_k_conv_hist, (uint64_t)PR_VERIFY_MAX_BATCH * kc_off);
        pr_enc_gdp_conv_norm_verify(b, m->gdp_v_conv_st, vc_off, m->trunk_buf, g->v_conv, pf->gdp_v_raw, &cv,
                                    pf->gdp_v, m->verify_v_conv_hist, (uint64_t)PR_VERIFY_MAX_BATCH * vc_off);
    } else {
        pr_enc_gdp_conv_norm_batch(b, m->gdp_q_conv_st, qc_off, m->trunk_buf, g->q_conv, pf->gdp_q_raw, &cq, pf->gdp_q);
        pr_enc_gdp_conv_norm_batch(b, m->gdp_k_conv_st, kc_off, m->trunk_buf, g->k_conv, pf->gdp_k_raw, &ck, pf->gdp_k);
        pr_enc_gdp_conv_norm_batch(b, m->gdp_v_conv_st, vc_off, m->trunk_buf, g->v_conv, pf->gdp_v_raw, &cv, pf->gdp_v);
    }
    pr_enc_gdp_gate_decay_batch(b, pf->gdp_beta_raw, pf->gdp_decay_raw, m->trunk_buf, g->A_log, g->dt_bias,
                                S, &gd, pf->gdp_beta, pf->gdp_decay);
    pr_batch_barrier(b);

    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->gdp_proj_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }

    uint64_t st_off = (uint64_t)gid * PR_GDP_N_HEADS * PR_GDP_QK_DIM * PR_GDP_V_DIM * sizeof(float);
    PrGdpBatchArgs sargs = { .n_heads = 24, .qk_dim = 128, .v_dim = 64, .num_p = 3, .B = S, .norm_eps = 1e-5f };
    if (save_verify_hist) {
        pr_enc_gdp_verify_bf16(b, m->gdp_states, st_off, pf->gdp_q, pf->gdp_k, pf->gdp_v,
                               pf->gdp_beta, pf->gdp_decay, pf->gdp_gate, m->trunk_buf, g->o_norm,
                               &sargs, pf->gdp_o, m->verify_gdp_hist, (uint64_t)PR_VERIFY_MAX_BATCH * st_off);
    } else {
        pr_enc_gdp_chunkwise_bf16(b, m->gdp_states, st_off, pf->gdp_q, pf->gdp_k, pf->gdp_v,
                                  pf->gdp_beta, pf->gdp_decay, pf->gdp_gate, m->trunk_buf, g->o_norm,
                                  pf->gdp_wy_scratch, &sargs, pf->gdp_o);
    }
    pr_batch_barrier(b);

    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->gdp_recur_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }

    PrMatmulBatchArgs mo = { .M = D, .K = 1536, .B = S, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matmul_batch(b, m->trunk_buf, g->wo, pf->gdp_o, 0, &mo, pf->sub_out, 0);
    pr_batch_barrier(b);
    pr_enc_wide_write_bf16_batch(b, pf->streams, st_slice_off, pf->sub_out, 0,
                                 m->trunk_buf, g->ret_logit, g->write_logit, S, &wargs);
    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->gdp_proj_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }
    return true;
}

static bool encode_sparse_mqa_mixer_batch(PrModel *m, PrCmdBatch **bp, const BlockWeights *bw,
                                          uint32_t sub0, uint32_t S, uint32_t cur_start_pos,
                                          PrPrefillProf *prof) {
    PrCmdBatch *b = *bp;
    PrPrefillScratch *pf = &m->pf;
    const SparseMqaOffsets *s = &bw->mqa;
    const uint32_t D = m->hdr.dim;
    const uint32_t mid = (uint32_t)bw->desc.mqa_idx;
    const uint64_t st_slice_off = (uint64_t)sub0 * PR_WIDE_STREAMS * D * sizeof(float);
    PrWideResArgs wargs = { .dim = D, .num_streams = PR_WIDE_STREAMS, .max_forget = 0.1f, .norm_eps = 1e-5f };

    pr_enc_wide_read_norm_bf16_batch(b, pf->streams, st_slice_off, m->trunk_buf, s->read_logit, s->norm,
                                     S, &wargs, pf->x_norm, 0);
    pr_batch_barrier(b);

    PrMatmulBatchArgs mq  = { .M = 4096, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs mkv = { .M = 256,  .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs mik = { .M = 128,  .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrMatmulBatchArgs miw = { .M = 4,    .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrNormArgs ln_q       = { .dim = D, .eps = 1e-6f };

    enc_trunk_matmul_batch(b, m->trunk_buf, s->wq, pf->x_norm, 0, &mq,  pf->mqa_q, 0);
    enc_trunk_matmul_batch(b, m->trunk_buf, s->wk, pf->x_norm, 0, &mkv, pf->mqa_k, 0);
    enc_trunk_matmul_batch(b, m->trunk_buf, s->wv, pf->x_norm, 0, &mkv, pf->mqa_v, 0);
    pr_enc_layernorm_bf16_batch(b, pf->x_norm, 0, m->trunk_buf, s->idx_q_norm_w, s->idx_q_norm_b,
                                S, &ln_q, pf->idx_qn, 0);
    enc_trunk_matmul_batch(b, m->trunk_buf, s->idx_wk,     pf->x_norm, 0, &mik, pf->idx_k_raw, 0);
    enc_trunk_matmul_batch(b, m->trunk_buf, s->idx_w_proj, pf->x_norm, 0, &miw, pf->idx_w,     0);
    pr_batch_barrier(b);

    PrMatmulBatchArgs miq = { .M = 512, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
    PrNormArgs ln_k       = { .dim = 128, .eps = 1e-6f };
    enc_trunk_matmul_batch(b, m->trunk_buf, s->idx_wq_b, pf->idx_qn, 0, &miq, pf->idx_q, 0);
    pr_enc_layernorm_bf16_batch(b, pf->idx_k_raw, 0, m->trunk_buf, s->idx_k_norm_w, s->idx_k_norm_b,
                                S, &ln_k, pf->idx_k, 0);
    pr_batch_barrier(b);

    PrKvBatchArgs kva = { .start_pos = cur_start_pos, .B = S, .idx_dim = 128, .kv_dim = 256 };
    pr_enc_kv_append_batch(b, pf->idx_k, pf->mqa_k, pf->mqa_v, &kva,
                           m->kv_k_idx[mid], m->kv_k[mid], m->kv_v[mid]);
    pr_batch_barrier(b);

    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->mqa_proj_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }

    PrDsaBatchArgs dargs = {
        .start_pos = cur_start_pos, .B = S, .max_seq = m->max_seq_len,
        .idx_heads = 4, .idx_dim = 128, .top_k = PR_DSA_TOPK
    };
    PrSparseMqaBatchArgs margs = {
        .start_pos = cur_start_pos, .B = S, .q_heads = 16, .head_dim = 256,
        .top_k = PR_DSA_TOPK, .inv_sqrt_d = 1.0f / 16.0f
    };
    pr_enc_dsa_indexer_batch(b, pf->idx_q, pf->idx_w, m->kv_k_idx[mid], &dargs, pf->dsa_scores);
    pr_batch_barrier(b);
    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->mqa_idx_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }
    pr_enc_dsa_topk_batch(b, pf->dsa_scores, &dargs, pf->dsa_sel_idx);
    pr_batch_barrier(b);
    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->mqa_topk_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }
    pr_enc_sparse_mqa_batch(b, pf->mqa_q, m->kv_k[mid], m->kv_v[mid], pf->dsa_sel_idx, &margs, pf->mqa_o);
    pr_batch_barrier(b);
    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->mqa_attn_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }

    PrMatmulBatchArgs mo = { .M = D, .K = 4096, .B = S, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matmul_batch(b, m->trunk_buf, s->wo, pf->mqa_o, 0, &mo, pf->sub_out, 0);
    pr_batch_barrier(b);
    pr_enc_wide_write_bf16_batch(b, pf->streams, st_slice_off, pf->sub_out, 0,
                                 m->trunk_buf, s->ret_logit, s->write_logit, S, &wargs);
    if (prof) {
        double gms = 0.0;
        if (!pr_batch_commit(b, true, &gms)) { *bp = NULL; return false; }
        prof->mqa_proj_ms += gms;
        b = pr_batch_begin(m->kctx);
        *bp = b;
        if (!b) return false;
    }
    return true;
}

typedef struct {
    uint32_t    local_e;
    uint32_t    global_e;
    uint64_t    gpu_addr;
    PrMetalBuf *chunk_buf;
    int32_t     packed;
} PrefillExpertRef;

/* Pack a wave of experts side-by-side into pf->moe_hid (up to PR_PREFILL_MOE_TILE=4096 rows = 64 MiB):
 *   1. All W1 dispatches execute CONCURRENTLY with ZERO barriers between them
 *   2. ONE single GPU barrier
 *   3. All W2 dispatches execute CONCURRENTLY via native Metal atomic<float> add (ZERO barriers!)
 *   4. ONE single GPU barrier before reusing pf->moe_hid for the next wave.
 * Cuts ~14,000 per-expert GPU pipeline flushes down to ~150! */
typedef struct {
    uint64_t gpu_addr;
    uint32_t tok_off;
    uint32_t tok_cnt;
    uint32_t hid_row_off;
} PackedMoeSlice;

static void enc_grouped_moe_wave(PrCmdBatch *b, PrPrefillScratch *pf,
                                 const PackedMoeSlice *slices, uint32_t n) {
    if (n == 0) return;
    const uint64_t row_bytes = (uint64_t)PR_EXPERT_HIDDEN_DIM * sizeof(float);
    for (uint32_t i = 0; i < n; i++) {
        PrGroupedMoeArgs ga = {
            .expert_gpu_addr = slices[i].gpu_addr,
            .tok_offset      = slices[i].tok_off,
            .tok_count       = slices[i].tok_cnt,
            .latent_dim      = PR_EXPERT_LATENT_DIM,
            .hidden_dim      = PR_EXPERT_HIDDEN_DIM,
            .clamp_scale     = 16.0f,
        };
        pr_enc_grouped_moe_w1(b, pf->latent_in, pf->task_tok_ids,
                              pf->moe_hid, (uint64_t)slices[i].hid_row_off * row_bytes, &ga);
    }
    pr_batch_barrier(b);
    for (uint32_t i = 0; i < n; i++) {
        PrGroupedMoeArgs ga = {
            .expert_gpu_addr = slices[i].gpu_addr,
            .tok_offset      = slices[i].tok_off,
            .tok_count       = slices[i].tok_cnt,
            .latent_dim      = PR_EXPERT_LATENT_DIM,
            .hidden_dim      = PR_EXPERT_HIDDEN_DIM,
            .clamp_scale     = 16.0f,
        };
        pr_enc_grouped_moe_w2(b, pf->moe_hid, (uint64_t)slices[i].hid_row_off * row_bytes,
                              pf->task_tok_ids, pf->task_weights, pf->latent_out, &ga);
    }
    pr_batch_barrier(b);
}

static void enc_grouped_moe_list(PrCmdBatch *b, PrPrefillScratch *pf,
                                 const uint64_t *gpu_addrs, const uint32_t *tok_offs,
                                 const uint32_t *tok_cnts, uint32_t count) {
    PackedMoeSlice wave[PR_EXPERTS_PER_LAYER];
    uint32_t wn = 0, used_rows = 0;

    for (uint32_t i = 0; i < count; i++) {
        uint32_t off = tok_offs[i];
        uint32_t rem = tok_cnts[i];
        while (rem > 0) {
            uint32_t take = rem;
            if (take > PR_PREFILL_MOE_TILE) take = PR_PREFILL_MOE_TILE;
            if (used_rows + take > PR_PREFILL_MOE_TILE) {
                enc_grouped_moe_wave(b, pf, wave, wn);
                wn = 0;
                used_rows = 0;
            }
            wave[wn++] = (PackedMoeSlice){ gpu_addrs[i], off, take, used_rows };
            used_rows += take;
            off += take;
            rem -= take;
        }
    }
    if (wn > 0) enc_grouped_moe_wave(b, pf, wave, wn);
}

static void free_verify_scratch(PrModel *m) {
    pr_metal_buf_destroy(m->verify_v_conv_hist); m->verify_v_conv_hist = NULL;
    pr_metal_buf_destroy(m->verify_k_conv_hist); m->verify_k_conv_hist = NULL;
    pr_metal_buf_destroy(m->verify_q_conv_hist); m->verify_q_conv_hist = NULL;
    pr_metal_buf_destroy(m->verify_gdp_hist);    m->verify_gdp_hist    = NULL;
    pr_metal_buf_destroy(m->verify_logits);      m->verify_logits      = NULL;
}

static bool ensure_verify_scratch(PrModel *m) {
    if (m->verify_logits && m->verify_gdp_hist &&
        m->verify_q_conv_hist && m->verify_k_conv_hist && m->verify_v_conv_hist) {
        return true;
    }
    free_verify_scratch(m);
    uint64_t gdp_layer = (uint64_t)PR_GDP_N_HEADS * PR_GDP_QK_DIM * PR_GDP_V_DIM * sizeof(float);
    m->verify_logits      = pr_metal_alloc_buffer(m->mctx, (uint64_t)PR_VERIFY_MAX_BATCH * m->hdr.vocab_size * sizeof(float), false);
    m->verify_gdp_hist    = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * PR_VERIFY_MAX_BATCH * gdp_layer, false);
    m->verify_q_conv_hist = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * PR_VERIFY_MAX_BATCH * 3u * 3072u * sizeof(float), false);
    m->verify_k_conv_hist = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * PR_VERIFY_MAX_BATCH * 3u * 9216u * sizeof(float), false);
    m->verify_v_conv_hist = pr_metal_alloc_buffer(m->mctx, (uint64_t)m->n_gdp_layers * PR_VERIFY_MAX_BATCH * 3u * 4608u * sizeof(float), false);
    if (!m->verify_logits || !m->verify_gdp_hist ||
        !m->verify_q_conv_hist || !m->verify_k_conv_hist || !m->verify_v_conv_hist) {
        free_verify_scratch(m);
        return false;
    }
    return true;
}

static void encode_moe_shared_batch(PrModel *m, PrCmdBatch *b, const MoeOffsets *mo,
                                    uint64_t st_off, uint32_t S, const PrWideResArgs *wargs,
                                    PrMetalBuf *out_buf, uint64_t out_off) {
    PrPrefillScratch *pf = &m->pf;
    const uint32_t D = m->hdr.dim;
    pr_enc_wide_read_norm_bf16_batch(b, pf->streams, st_off, m->trunk_buf,
                                     mo->ffn_read_logit, mo->ffn_norm, S, wargs, pf->x_norm, 0);
    pr_batch_barrier(b);
    PrMatmulBatchArgs sw1 = { .M = PR_SHARED_HIDDEN_DIM, .K = D, .B = S, .mode = PR_MATVEC_CLAMPED_RELU2, .clamp_scale = 16.0f };
    PrMatmulBatchArgs sw2 = { .M = D, .K = PR_SHARED_HIDDEN_DIM, .B = S, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matmul_batch(b, m->trunk_buf, mo->shared_w1, pf->x_norm,  0, &sw1, pf->ffn_hid, 0);
    pr_batch_barrier(b);
    enc_trunk_matmul_batch(b, m->trunk_buf, mo->shared_w2, pf->ffn_hid, 0, &sw2, out_buf, out_off);
    pr_batch_barrier(b);
}

static void encode_moe_up_write_batch(PrModel *m, PrCmdBatch *b, const MoeOffsets *mo,
                                      uint64_t st_off, uint64_t lat_off, uint32_t S,
                                      const PrWideResArgs *wargs,
                                      PrMetalBuf *shared_buf, uint64_t shared_off) {
    PrPrefillScratch *pf = &m->pf;
    const uint32_t D = m->hdr.dim;
    PrNormArgs rn = { .dim = PR_EXPERT_LATENT_DIM, .eps = 1e-5f };
    pr_enc_rmsnorm_bf16_batch(b, pf->latent_out, lat_off, m->trunk_buf, mo->routed_norm,
                              S, &rn, pf->latent_norm, lat_off);
    pr_batch_barrier(b);
    PrMatmulBatchArgs mup = { .M = D, .K = PR_EXPERT_LATENT_DIM, .B = S, .mode = PR_MATVEC_ACCUM };
    enc_trunk_matmul_batch(b, m->trunk_buf, mo->up_proj, pf->latent_norm, lat_off, &mup, shared_buf, shared_off);
    pr_batch_barrier(b);
    pr_enc_wide_write_bf16_batch(b, pf->streams, st_off, shared_buf, shared_off,
                                 m->trunk_buf, mo->ffn_ret_logit, mo->ffn_write_logit, S, wargs);
    pr_batch_barrier(b);
}

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

static bool prefill_chunk_batched(PrModel *m, const uint32_t *token_ids, uint32_t B,
                                  const float *img_embs, uint32_t n_img_embs, uint32_t *io_img_cursor,
                                  bool compute_last_logits, bool verify_all_logits,
                                  PrStepTelemetry *out_tel) {
    if (!m || !token_ids || B == 0 || B > PR_PREFILL_OUTER_CAP || m->pos + B > m->max_seq_len) {
        return false;
    }
    if (verify_all_logits && (B > PR_VERIFY_MAX_BATCH || !ensure_verify_scratch(m))) return false;
    if (!ensure_prefill_scratch(m, B)) return false;

    double t_total0 = now_ms();
    PrStepTelemetry tel = {0};
    PrPrefillScratch *pf = &m->pf;
    const uint32_t D = m->hdr.dim;
    const uint32_t chunk_start_pos = m->pos;
    PrWideResArgs wargs = { .dim = D, .num_streams = PR_WIDE_STREAMS, .max_forget = 0.1f, .norm_eps = 1e-5f };

    /* 1. Read B embedding rows (6 KiB each) or inject FP32->BF16 vision embeddings at [IMG] (tid == 10) */
    double t0 = now_ms();
    uint8_t *emb_dst = (uint8_t *)pr_metal_buf_contents(pf->embed_rows);
    for (uint32_t t = 0; t < B; t++) {
        if (token_ids[t] >= m->hdr.vocab_size) return false;
        if (img_embs && io_img_cursor && token_ids[t] == 10u && *io_img_cursor < n_img_embs) {
            const float *src = img_embs + (size_t)(*io_img_cursor) * D;
            uint16_t *dst = (uint16_t *)(emb_dst + (size_t)t * m->embed_hdr.row_bytes);
            for (uint32_t d = 0; d < D; d++) {
                dst[d] = f32_to_bf16_rne(src[d]);
            }
            (*io_img_cursor)++;
        } else {
            off_t off = (off_t)m->embed_hdr.data_offset + (off_t)token_ids[t] * (off_t)m->embed_hdr.row_bytes;
            if (!pread_exact(m->embed_fd, emb_dst + (size_t)t * m->embed_hdr.row_bytes, m->embed_hdr.row_bytes, off)) {
                return false;
            }
        }
    }
    tel.embed_pread_ms = now_ms() - t0;

    const bool do_prof = ((B >= 64 && getenv("PR_PROFILE") != NULL) || getenv("PR_PROFILE_ALL") != NULL);
    const bool fuse_cb = (verify_all_logits && !do_prof);
    PrCmdBatch *open_b = NULL;
    int32_t     prev_pins[PR_EXPERTS_PER_LAYER + PR_PREFILL_RING_HALF];
    uint32_t    prev_pins_n = 0;

    if (fuse_cb) {
        open_b = pr_batch_begin(m->kctx);
        if (!open_b) return false;
        pr_enc_embed_streams_batch(open_b, pf->embed_rows, B, &wargs, pf->streams, 0);
        pr_batch_barrier(open_b);
    } else {
        PrCmdBatch *b = pr_batch_begin(m->kctx);
        if (!b) return false;
        pr_enc_embed_streams_batch(b, pf->embed_rows, B, &wargs, pf->streams, 0);
        if (!pr_batch_commit(b, false, NULL)) return false;
    }

    PrCacheStats st_before;
    pr_cache_get_stats(m->cache, &st_before);

    PrPrefillProf pdet = {0};
    PrPrefillProf *pp = do_prof ? &pdet : NULL;
    double t_std_gdp = 0.0, t_std_dense = 0.0, t_pair_gdp = 0.0, t_pair_mqa = 0.0;
    double t_res_moe = 0.0, t_miss_moe = 0.0, t_shared_up = 0.0;

    /* 2. Walk all 44 blocks with grouped-expert batched execution */
    for (uint32_t bi = 0; bi < m->n_blocks; bi++) {
        const BlockWeights *bw = &m->blocks[bi];
        PrBlockKind kind = (PrBlockKind)bw->desc.kind;

        if (kind == PR_BLOCK_GDP_ONLY) {
            double tp0 = do_prof ? now_ms() : 0.0;
            PrCmdBatch *b = open_b ? open_b : pr_batch_begin(m->kctx);
            if (!b) {
                for (uint32_t p = 0; p < prev_pins_n; p++) pr_cache_unpin_packed(m->cache, prev_pins[p]);
                return false;
            }
            for (uint32_t sub0 = 0; sub0 < B; sub0 += PR_PREFILL_SUB_MAX) {
                uint32_t S = (B - sub0 < PR_PREFILL_SUB_MAX) ? (B - sub0) : PR_PREFILL_SUB_MAX;
                if (!encode_gdp_mixer_batch(m, &b, bw, sub0, S, verify_all_logits, pp)) {
                    for (uint32_t p = 0; p < prev_pins_n; p++) pr_cache_unpin_packed(m->cache, prev_pins[p]);
                    return false;
                }
                pr_batch_barrier(b);
            }
            if (open_b) {
                open_b = b;
            } else {
                if (!pr_batch_commit(b, do_prof, NULL)) return false;
            }
            if (do_prof) t_std_gdp += (now_ms() - tp0);
            continue;
        }

        if (kind == PR_BLOCK_DENSE_ONLY) {
            double tp0 = do_prof ? now_ms() : 0.0;
            const DenseOffsets *d = &bw->dense;
            PrCmdBatch *b = open_b ? open_b : pr_batch_begin(m->kctx);
            if (!b) {
                for (uint32_t p = 0; p < prev_pins_n; p++) pr_cache_unpin_packed(m->cache, prev_pins[p]);
                return false;
            }
            for (uint32_t sub0 = 0; sub0 < B; sub0 += PR_PREFILL_SUB_MAX) {
                uint32_t S = (B - sub0 < PR_PREFILL_SUB_MAX) ? (B - sub0) : PR_PREFILL_SUB_MAX;
                uint64_t st_off = (uint64_t)sub0 * PR_WIDE_STREAMS * D * sizeof(float);
                pr_enc_wide_read_norm_bf16_batch(b, pf->streams, st_off, m->trunk_buf,
                                                 d->read_logit, d->norm, S, &wargs, pf->x_norm, 0);
                pr_batch_barrier(b);
                PrMatmulBatchArgs mw1 = { .M = PR_DENSE_FFN_DIM, .K = D, .B = S, .mode = PR_MATVEC_CLAMPED_RELU2, .clamp_scale = 16.0f };
                PrMatmulBatchArgs mw2 = { .M = D, .K = PR_DENSE_FFN_DIM, .B = S, .mode = PR_MATVEC_PLAIN };
                enc_trunk_matmul_batch(b, m->trunk_buf, d->w1, pf->x_norm,  0, &mw1, pf->ffn_hid, 0);
                pr_batch_barrier(b);
                enc_trunk_matmul_batch(b, m->trunk_buf, d->w2, pf->ffn_hid, 0, &mw2, pf->sub_out, 0);
                pr_batch_barrier(b);
                pr_enc_wide_write_bf16_batch(b, pf->streams, st_off, pf->sub_out, 0,
                                             m->trunk_buf, d->ret_logit, d->write_logit, S, &wargs);
                pr_batch_barrier(b);
            }
            if (open_b) {
                open_b = b;
            } else {
                if (!pr_batch_commit(b, do_prof, NULL)) return false;
            }
            if (do_prof) t_std_dense += (now_ms() - tp0);
            continue;
        }

        /* === Paired (Mixer + Shortcut MoE) Block with Grouped-Expert Streaming! === */
        const MoeOffsets *mo = &bw->moe;

        /* Step A: Pre-mixer Shortcut Router + Latent Down-Projection for ALL B tokens.
         * When fuse_cb is active, append directly onto open_b (completing CB2(L-1) + CB1(L) in ONE sync!). */
        double t_r0 = now_ms();
        {
            PrCmdBatch *b = open_b ? open_b : pr_batch_begin(m->kctx);
            open_b = NULL;
            if (!b) {
                for (uint32_t p = 0; p < prev_pins_n; p++) pr_cache_unpin_packed(m->cache, prev_pins[p]);
                return false;
            }
            for (uint32_t sub0 = 0; sub0 < B; sub0 += PR_PREFILL_SUB_MAX) {
                uint32_t S = (B - sub0 < PR_PREFILL_SUB_MAX) ? (B - sub0) : PR_PREFILL_SUB_MAX;
                uint64_t st_off  = (uint64_t)sub0 * PR_WIDE_STREAMS * D * sizeof(float);
                uint64_t lat_off = (uint64_t)sub0 * PR_EXPERT_LATENT_DIM * sizeof(float);
                uint64_t ids_off = (uint64_t)sub0 * PR_ACTIVE_EXPERTS_PER_TOK * sizeof(uint32_t);
                uint64_t w_off   = (uint64_t)sub0 * PR_ACTIVE_EXPERTS_PER_TOK * sizeof(float);

                pr_enc_wide_read_norm_bf16_batch(b, pf->streams, st_off, m->trunk_buf,
                                                 mo->sc_read_logit, mo->sc_pre_norm, S, &wargs, pf->sc_norm, 0);
                pr_batch_barrier(b);

                PrMatmulBatchArgs mgate = { .M = PR_EXPERTS_PER_LAYER, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
                PrMatmulBatchArgs mdown = { .M = PR_EXPERT_LATENT_DIM, .K = D, .B = S, .mode = PR_MATVEC_PLAIN };
                enc_trunk_matmul_batch(b, m->trunk_buf, mo->gate,      pf->sc_norm, 0, &mgate, pf->router_logits, 0);
                enc_trunk_matmul_batch(b, m->trunk_buf, mo->down_proj, pf->sc_norm, 0, &mdown, pf->latent_in, lat_off);
                pr_batch_barrier(b);

                PrRouterArgs rargs = { .num_experts = PR_EXPERTS_PER_LAYER, .top_k = PR_ACTIVE_EXPERTS_PER_TOK, .routed_scale = 3.16f };
                pr_enc_router_topk_batch(b, pf->router_logits, 0, m->trunk_buf, mo->router_biases,
                                         S, &rargs, pf->router_ids, ids_off, pf->router_weights, w_off);
                pr_batch_barrier(b);
            }
            bool ok_a = pr_batch_commit(b, true, NULL);
            for (uint32_t p = 0; p < prev_pins_n; p++) pr_cache_unpin_packed(m->cache, prev_pins[p]);
            prev_pins_n = 0;
            if (!ok_a) return false;
        }
        tel.router_ms += (now_ms() - t_r0);

        /* Step B: Build CPU inverted index expert_e -> [(tok_idx, weight)] (< 40 us!) */
        double t_ov0 = now_ms();
        const uint32_t *rids = (const uint32_t *)pr_metal_buf_contents(pf->router_ids);
        const float    *rwts = (const float    *)pr_metal_buf_contents(pf->router_weights);
        uint32_t exp_cnt[PR_EXPERTS_PER_LAYER] = {0};
        uint32_t exp_off[PR_EXPERTS_PER_LAYER] = {0};
        uint32_t exp_cur[PR_EXPERTS_PER_LAYER] = {0};
        bool     tok0_uses[PR_EXPERTS_PER_LAYER] = {0};

        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
                uint32_t e = rids[t * PR_ACTIVE_EXPERTS_PER_TOK + k];
                if (e < PR_EXPERTS_PER_LAYER) {
                    exp_cnt[e]++;
                    if (t == 0) tok0_uses[e] = true;
                }
            }
        }
        uint32_t total_tasks = 0;
        for (uint32_t e = 0; e < PR_EXPERTS_PER_LAYER; e++) {
            exp_off[e] = total_tasks;
            exp_cur[e] = total_tasks;
            total_tasks += exp_cnt[e];
        }
        uint32_t *task_toks = (uint32_t *)pr_metal_buf_contents(pf->task_tok_ids);
        float    *task_wts  = (float    *)pr_metal_buf_contents(pf->task_weights);
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
                uint32_t e = rids[t * PR_ACTIVE_EXPERTS_PER_TOK + k];
                if (e < PR_EXPERTS_PER_LAYER) {
                    uint32_t dst = exp_cur[e]++;
                    task_toks[dst] = t;
                    task_wts[dst]  = rwts[t * PR_ACTIVE_EXPERTS_PER_TOK + k];
                }
            }
        }

        /* Partition active experts into resident (Tier 2 RAM, 0 SSD I/O) vs missing */
        PrefillExpertRef res_list[PR_EXPERTS_PER_LAYER];
        PrefillExpertRef miss_list[PR_EXPERTS_PER_LAYER];
        uint32_t res_n = 0, miss_n = 0;
        uint32_t moe_base = (uint32_t)bw->desc.moe_idx * PR_EXPERTS_PER_LAYER;

        for (uint32_t e = 0; e < PR_EXPERTS_PER_LAYER; e++) {
            if (exp_cnt[e] == 0) continue;
            uint32_t gid = moe_base + e;
            if (m->allow_missing_experts && m->available_experts_cap > 0 && gid >= m->available_experts_cap) {
                gid = gid % m->available_experts_cap;
            }
            uint64_t gaddr = 0;
            PrMetalBuf *cbuf = NULL;
            int32_t packed = -1;
            if (pr_cache_pin_if_resident(m->cache, gid, verify_all_logits, &gaddr, &cbuf, &packed)) {
                res_list[res_n++] = (PrefillExpertRef){ e, gid, gaddr, cbuf, packed };
            } else {
                miss_list[miss_n++] = (PrefillExpertRef){ e, gid, 0, NULL, -1 };
            }
        }

        /* Step C: Pre-Mixer NVMe Prefetch —
         *   - During speculative verification (verify_all_logits, miss_n <= 48), admit ONLY
         *     token-0 (guaranteed committed) misses into Tier 2 via Clock-LFU (event 0), and
         *     stream draft-only (t >= 1) misses into Tier-3 prefill ring half 1 (event 1) so
         *     rejected speculative drafts NEVER evict hot experts from Tier 2!
         *   - During prompt prefill (or fallback if Tier 2 is saturated), stream into the
         *     double-half Tier 3 isolation ring (up to 96 experts, 0 Tier-2 evictions). */
        const bool fused_small = (!do_prof && B <= PR_PREFILL_SUB_MAX && miss_n <= PR_PREFILL_RING_HALF);
        uint64_t    ring_addrs[2][PR_PREFILL_RING_HALF];
        uint64_t    ring_sig[2] = {0, 0};
        PrMetalBuf *ring_buf = NULL;
        PrMetalBuf *admit_bufs[PR_PREFILL_RING_HALF];
        int32_t     admit_packed[PR_PREFILL_RING_HALF];
        uint32_t    admit_n = 0;
        uint32_t    ring_miss_n = 0;
        PrefillExpertRef admit_refs[PR_PREFILL_RING_HALF];
        PrefillExpertRef ring_refs[PR_PREFILL_RING_HALF];

        if (verify_all_logits && fused_small && miss_n > 0) {
            uint32_t t0_n = 0, dr_n = 0;
            uint32_t t0_gids[PR_PREFILL_RING_HALF];
            uint32_t dr_gids[PR_PREFILL_RING_HALF];
            for (uint32_t k = 0; k < miss_n; k++) {
                if (tok0_uses[miss_list[k].local_e]) {
                    admit_refs[t0_n] = miss_list[k];
                    t0_gids[t0_n++]  = miss_list[k].global_e;
                } else {
                    ring_refs[dr_n]  = miss_list[k];
                    dr_gids[dr_n++]  = miss_list[k].global_e;
                }
            }
            if (t0_n > 0) {
                if (pr_cache_admit_and_load_batch(m->cache, t0_gids, t0_n, true,
                                                  ring_addrs[0], admit_bufs, admit_packed, &ring_sig[0])) {
                    admit_n = t0_n;
                } else {
                    /* Tier 2 saturated: fall back all token-0 misses to Tier-3 ring */
                    for (uint32_t k = 0; k < t0_n; k++) {
                        ring_refs[dr_n] = admit_refs[k];
                        dr_gids[dr_n++] = t0_gids[k];
                    }
                }
            }
            if (dr_n > 0) {
                if (!pr_cache_load_prefill_ring_batch(m->cache, dr_gids, dr_n, 1u, true,
                                                      ring_addrs[1], &ring_buf, &ring_sig[1])) {
                    for (uint32_t r = 0; r < res_n; r++) pr_cache_unpin_packed(m->cache, res_list[r].packed);
                    for (uint32_t k = 0; k < admit_n; k++) pr_cache_unpin_packed(m->cache, admit_packed[k]);
                    return false;
                }
                ring_miss_n = dr_n;
            }
        } else if (miss_n > 0) {
            for (uint32_t h = 0; h < 2u; h++) {
                uint32_t off0 = h * PR_PREFILL_RING_HALF;
                if (off0 >= miss_n) break;
                uint32_t bn = (miss_n - off0 < PR_PREFILL_RING_HALF) ? (miss_n - off0) : PR_PREFILL_RING_HALF;
                uint32_t gids[PR_PREFILL_RING_HALF];
                for (uint32_t k = 0; k < bn; k++) gids[k] = miss_list[off0 + k].global_e;
                if (!pr_cache_load_prefill_ring_batch(m->cache, gids, bn, h, true,
                                                      ring_addrs[h], &ring_buf, &ring_sig[h])) {
                    for (uint32_t r = 0; r < res_n; r++) pr_cache_unpin_packed(m->cache, res_list[r].packed);
                    return false;
                }
            }
        }
        {
            double tp_m0 = do_prof ? now_ms() : 0.0;
            PrCmdBatch *b = pr_batch_begin(m->kctx);
            if (!b) {
                for (uint32_t r = 0; r < res_n; r++) pr_cache_unpin_packed(m->cache, res_list[r].packed);
                for (uint32_t k = 0; k < admit_n; k++) pr_cache_unpin_packed(m->cache, admit_packed[k]);
                return false;
            }
            for (uint32_t sub0 = 0; sub0 < B; sub0 += PR_PREFILL_SUB_MAX) {
                uint32_t S = (B - sub0 < PR_PREFILL_SUB_MAX) ? (B - sub0) : PR_PREFILL_SUB_MAX;
                bool mok = (kind == PR_BLOCK_GDP_MOE)
                    ? encode_gdp_mixer_batch(m, &b, bw, sub0, S, verify_all_logits, pp)
                    : encode_sparse_mqa_mixer_batch(m, &b, bw, sub0, S, chunk_start_pos + sub0, pp);
                if (!mok) {
                    for (uint32_t r = 0; r < res_n; r++) pr_cache_unpin_packed(m->cache, res_list[r].packed);
                    for (uint32_t k = 0; k < admit_n; k++) pr_cache_unpin_packed(m->cache, admit_packed[k]);
                    return false;
                }
                pr_batch_barrier(b);
            }
            if (do_prof) {
                if (!pr_batch_commit(b, true, NULL)) {
                    for (uint32_t r = 0; r < res_n; r++) pr_cache_unpin_packed(m->cache, res_list[r].packed);
                    for (uint32_t k = 0; k < admit_n; k++) pr_cache_unpin_packed(m->cache, admit_packed[k]);
                    return false;
                }
                double dt_m = now_ms() - tp_m0;
                if (kind == PR_BLOCK_GDP_MOE) t_pair_gdp += dt_m; else t_pair_mqa += dt_m;
                tp_m0 = now_ms();
                b = pr_batch_begin(m->kctx);
                if (!b) {
                    for (uint32_t r = 0; r < res_n; r++) pr_cache_unpin_packed(m->cache, res_list[r].packed);
                    for (uint32_t k = 0; k < admit_n; k++) pr_cache_unpin_packed(m->cache, admit_packed[k]);
                    return false;
                }
            }
            pr_enc_zero_f32(b, pf->latent_out, 0, B * PR_EXPERT_LATENT_DIM);
            pr_batch_barrier(b);

            /* Mark unique resident Tier-2 chunk buffers and compute ALL resident experts in packed waves! */
            PrMetalBuf *seen_bufs[PR_MAX_CHUNKS];
            uint32_t seen_n = 0;
            uint64_t res_addrs[PR_EXPERTS_PER_LAYER];
            uint32_t res_offs[PR_EXPERTS_PER_LAYER];
            uint32_t res_cnts[PR_EXPERTS_PER_LAYER];
            for (uint32_t r = 0; r < res_n; r++) {
                bool dup = false;
                for (uint32_t s = 0; s < seen_n; s++) {
                    if (seen_bufs[s] == res_list[r].chunk_buf) { dup = true; break; }
                }
                if (!dup && seen_n < PR_MAX_CHUNKS) {
                    seen_bufs[seen_n++] = res_list[r].chunk_buf;
                    pr_enc_use_resource_read(b, res_list[r].chunk_buf);
                }
                uint32_t le = res_list[r].local_e;
                res_addrs[r] = res_list[r].gpu_addr;
                res_offs[r]  = exp_off[le];
                res_cnts[r]  = exp_cnt[le];
            }
            double t_re0 = do_prof ? now_ms() : 0.0;
            if (do_prof) {
                pdet.res_exp += res_n;
                for (uint32_t r = 0; r < res_n; r++) {
                    pdet.res_toks += res_cnts[r];
                    if (res_cnts[r] <= 8u) pdet.res_micro++; else pdet.res_mpp++;
                }
            }
            enc_grouped_moe_list(b, pf, res_addrs, res_offs, res_cnts, res_n);
            if (do_prof) pdet.res_encode_ms += (now_ms() - t_re0);

            if (fused_small) {
                /* Small-batch fused path (verify / small prefill): overlap Shared Expert with NVMe I/O,
                 * then wait on active IO events, run missing experts, routed_norm + up_proj + wide_write in ONE CB! */
                encode_moe_shared_batch(m, b, mo, 0, B, &wargs, pf->sub_out, 0);

                if (miss_n > 0) {
                    if (ring_sig[0] > 0) {
                        pr_batch_wait_event(b, pr_cache_prefill_io_event(m->cache, 0u), ring_sig[0]);
                    }
                    if (ring_sig[1] > 0) {
                        pr_batch_wait_event(b, pr_cache_prefill_io_event(m->cache, 1u), ring_sig[1]);
                    }
                    if (verify_all_logits) {
                        if (admit_n > 0) {
                            PrMetalBuf *mseen[PR_MAX_CHUNKS];
                            uint32_t mseen_n = 0;
                            for (uint32_t k = 0; k < admit_n; k++) {
                                bool dup = false;
                                for (uint32_t s = 0; s < mseen_n; s++) {
                                    if (mseen[s] == admit_bufs[k]) { dup = true; break; }
                                }
                                if (!dup && mseen_n < PR_MAX_CHUNKS) {
                                    mseen[mseen_n++] = admit_bufs[k];
                                    pr_enc_use_resource_read(b, admit_bufs[k]);
                                }
                            }
                        }
                        if (ring_miss_n > 0 && ring_buf) {
                            pr_enc_use_resource_read(b, ring_buf);
                        }
                        uint64_t comb_addrs[PR_PREFILL_RING_HALF];
                        uint32_t comb_offs[PR_PREFILL_RING_HALF];
                        uint32_t comb_cnts[PR_PREFILL_RING_HALF];
                        uint32_t cn = 0;
                        for (uint32_t k = 0; k < admit_n; k++) {
                            uint32_t le = admit_refs[k].local_e;
                            comb_addrs[cn] = ring_addrs[0][k];
                            comb_offs[cn]  = exp_off[le];
                            comb_cnts[cn]  = exp_cnt[le];
                            cn++;
                        }
                        for (uint32_t k = 0; k < ring_miss_n; k++) {
                            uint32_t le = ring_refs[k].local_e;
                            comb_addrs[cn] = ring_addrs[1][k];
                            comb_offs[cn]  = exp_off[le];
                            comb_cnts[cn]  = exp_cnt[le];
                            cn++;
                        }
                        enc_grouped_moe_list(b, pf, comb_addrs, comb_offs, comb_cnts, cn);
                    } else {
                        pr_enc_use_resource_read(b, ring_buf);
                        uint32_t m_offs[PR_PREFILL_RING_HALF];
                        uint32_t m_cnts[PR_PREFILL_RING_HALF];
                        for (uint32_t k = 0; k < miss_n; k++) {
                            uint32_t le = miss_list[k].local_e;
                            m_offs[k] = exp_off[le];
                            m_cnts[k] = exp_cnt[le];
                        }
                        enc_grouped_moe_list(b, pf, ring_addrs[0], m_offs, m_cnts, miss_n);
                    }
                }

                encode_moe_up_write_batch(m, b, mo, 0, 0, B, &wargs, pf->sub_out, 0);
                if (fuse_cb) {
                    /* Leave CB2(L) open so standalone blocks + CB1(L+1) (or lm_head) fuse into ONE CB!
                     * Keep pinned Tier-2 experts pinned until that fused CB completes on GPU. */
                    pr_batch_barrier(b);
                    open_b = b;
                    prev_pins_n = 0;
                    for (uint32_t r = 0; r < res_n; r++)   prev_pins[prev_pins_n++] = res_list[r].packed;
                    for (uint32_t k = 0; k < admit_n; k++) prev_pins[prev_pins_n++] = admit_packed[k];
                    tel.overlap_block_ms += (now_ms() - t_ov0);
                    continue;
                }
            }

            double res_gms = 0.0;
            bool ok = pr_batch_commit(b, (res_n > 0 || admit_n > 0 || !fused_small), do_prof ? &res_gms : NULL);
            for (uint32_t r = 0; r < res_n; r++) pr_cache_unpin_packed(m->cache, res_list[r].packed);
            for (uint32_t k = 0; k < admit_n; k++) pr_cache_unpin_packed(m->cache, admit_packed[k]);
            if (do_prof) {
                pdet.res_gpu_ms += res_gms;
                t_res_moe += (now_ms() - tp_m0);
            }
            if (!ok) return false;
        }
        if (fused_small) {
            tel.overlap_block_ms += (now_ms() - t_ov0);
            continue;
        }

        /* Step D: Double-buffered NVMe-overlapped grouped streaming (48 experts/batch; 2 batches ahead!)
         *   Interleave independent Shared Expert sub-chunks BEFORE wait(ring_sig[cur_half]) on the
         *   refilled batches (batch_idx >= 2) so GPU computes shared_w1/w2 while NVMe DMA is in flight! */
        const uint32_t n_subs = (B + PR_PREFILL_SUB_MAX - 1u) / PR_PREFILL_SUB_MAX;
        const uint32_t n_ring_batches = (miss_n + PR_PREFILL_RING_HALF - 1u) / PR_PREFILL_RING_HALF;
        const uint32_t overlap_batches = (n_ring_batches > 2u) ? (n_ring_batches - 2u) : 0u;
        const uint32_t subs_per_batch = (overlap_batches > 0u)
                                            ? ((n_subs + overlap_batches - 1u) / overlap_batches) : 0u;
        uint32_t shared_sub_idx = 0u;

        double tp_miss0 = do_prof ? now_ms() : 0.0;
        for (uint32_t mi = 0, batch_idx = 0; mi < miss_n; mi += PR_PREFILL_RING_HALF, batch_idx++) {
            uint32_t bn = (miss_n - mi < PR_PREFILL_RING_HALF) ? (miss_n - mi) : PR_PREFILL_RING_HALF;
            uint32_t cur_half = batch_idx & 1u;

            uint32_t sh_take = 0u;
            if (batch_idx >= 2u && shared_sub_idx < n_subs) {
                sh_take = n_subs - shared_sub_idx;
                if (sh_take > subs_per_batch) sh_take = subs_per_batch;
            }

            if (do_prof) {
                if (sh_take > 0u) {
                    PrCmdBatch *bsh = pr_batch_begin(m->kctx);
                    if (!bsh) return false;
                    for (uint32_t k = 0; k < sh_take; k++) {
                        uint32_t sub0 = (shared_sub_idx + k) * PR_PREFILL_SUB_MAX;
                        uint32_t S = (B - sub0 < PR_PREFILL_SUB_MAX) ? (B - sub0) : PR_PREFILL_SUB_MAX;
                        uint64_t st_off  = (uint64_t)sub0 * PR_WIDE_STREAMS * D * sizeof(float);
                        uint64_t out_off = (uint64_t)sub0 * D * sizeof(float);
                        encode_moe_shared_batch(m, bsh, mo, st_off, S, &wargs, pf->shared_out, out_off);
                    }
                    double sh_gms = 0.0;
                    if (!pr_batch_commit(bsh, true, &sh_gms)) return false;
                    pdet.shared_ms += sh_gms;
                    shared_sub_idx += sh_take;
                }
                if (ring_sig[cur_half] > 0) {
                    double tw0 = now_ms();
                    PrCmdBatch *bw_io = pr_batch_begin(m->kctx);
                    if (!bw_io) return false;
                    pr_batch_wait_event(bw_io, pr_cache_prefill_io_event(m->cache, cur_half), ring_sig[cur_half]);
                    if (!pr_batch_commit(bw_io, true, NULL)) return false;
                    pdet.miss_io_wait_ms += (now_ms() - tw0);
                }
            }

            PrCmdBatch *b = pr_batch_begin(m->kctx);
            if (!b) return false;
            if (!do_prof) {
                if (sh_take > 0u) {
                    for (uint32_t k = 0; k < sh_take; k++) {
                        uint32_t sub0 = (shared_sub_idx + k) * PR_PREFILL_SUB_MAX;
                        uint32_t S = (B - sub0 < PR_PREFILL_SUB_MAX) ? (B - sub0) : PR_PREFILL_SUB_MAX;
                        uint64_t st_off  = (uint64_t)sub0 * PR_WIDE_STREAMS * D * sizeof(float);
                        uint64_t out_off = (uint64_t)sub0 * D * sizeof(float);
                        encode_moe_shared_batch(m, b, mo, st_off, S, &wargs, pf->shared_out, out_off);
                    }
                    shared_sub_idx += sh_take;
                }
                if (ring_sig[cur_half] > 0) {
                    pr_batch_wait_event(b, pr_cache_prefill_io_event(m->cache, cur_half), ring_sig[cur_half]);
                }
            }
            pr_enc_use_resource_read(b, ring_buf);
            uint32_t m_offs[PR_PREFILL_RING_HALF];
            uint32_t m_cnts[PR_PREFILL_RING_HALF];
            for (uint32_t k = 0; k < bn; k++) {
                uint32_t le = miss_list[mi + k].local_e;
                m_offs[k] = exp_off[le];
                m_cnts[k] = exp_cnt[le];
                if (do_prof) {
                    pdet.miss_exp++;
                    pdet.miss_toks += m_cnts[k];
                    if (m_cnts[k] <= 8u) pdet.miss_micro++; else pdet.miss_mpp++;
                }
            }
            double t_me0 = do_prof ? now_ms() : 0.0;
            enc_grouped_moe_list(b, pf, ring_addrs[cur_half], m_offs, m_cnts, bn);
            if (do_prof) pdet.miss_encode_ms += (now_ms() - t_me0);
            double miss_gms = 0.0;
            if (!pr_batch_commit(b, true, do_prof ? &miss_gms : NULL)) return false;
            if (do_prof) pdet.miss_gpu_ms += miss_gms;

            /* cur_half is now completely consumed by GPU -> immediately refill it 2 batches ahead
             * while GPU starts computing the opposite half (already prefetched!) */
            uint32_t refill_mi = mi + 2u * PR_PREFILL_RING_HALF;
            if (refill_mi < miss_n) {
                uint32_t rbn = (miss_n - refill_mi < PR_PREFILL_RING_HALF)
                                   ? (miss_n - refill_mi) : PR_PREFILL_RING_HALF;
                uint32_t gids[PR_PREFILL_RING_HALF];
                for (uint32_t k = 0; k < rbn; k++) gids[k] = miss_list[refill_mi + k].global_e;
                double t_enq0 = do_prof ? now_ms() : 0.0;
                if (!pr_cache_load_prefill_ring_batch(m->cache, gids, rbn, cur_half, true,
                                                      ring_addrs[cur_half], &ring_buf, &ring_sig[cur_half])) {
                    return false;
                }
                if (do_prof) pdet.miss_enqueue_ms += (now_ms() - t_enq0);
            }
        }
        if (do_prof) t_miss_moe += (now_ms() - tp_miss0);

        /* Step E: Any remaining Shared Expert sub-chunks + routed_expert_norm + up_proj + WideResidual Write */
        double tp_sh0 = do_prof ? now_ms() : 0.0;
        {
            PrCmdBatch *b = pr_batch_begin(m->kctx);
            if (!b) return false;
            for (uint32_t sub_i = 0, sub0 = 0; sub0 < B; sub_i++, sub0 += PR_PREFILL_SUB_MAX) {
                uint32_t S = (B - sub0 < PR_PREFILL_SUB_MAX) ? (B - sub0) : PR_PREFILL_SUB_MAX;
                uint64_t st_off  = (uint64_t)sub0 * PR_WIDE_STREAMS * D * sizeof(float);
                uint64_t lat_off = (uint64_t)sub0 * PR_EXPERT_LATENT_DIM * sizeof(float);
                uint64_t out_off = (uint64_t)sub0 * D * sizeof(float);
                if (sub_i >= shared_sub_idx) {
                    encode_moe_shared_batch(m, b, mo, st_off, S, &wargs, pf->shared_out, out_off);
                    if (do_prof) {
                        double gms = 0.0;
                        if (!pr_batch_commit(b, true, &gms)) return false;
                        pdet.shared_ms += gms;
                        b = pr_batch_begin(m->kctx);
                        if (!b) return false;
                    }
                }
                encode_moe_up_write_batch(m, b, mo, st_off, lat_off, S, &wargs, pf->shared_out, out_off);
                if (do_prof) {
                    double gms = 0.0;
                    if (!pr_batch_commit(b, true, &gms)) return false;
                    pdet.up_write_ms += gms;
                    b = pr_batch_begin(m->kctx);
                    if (!b) return false;
                }
            }
            if (!pr_batch_commit(b, do_prof, NULL)) return false;
        }
        if (do_prof) t_shared_up += (now_ms() - tp_sh0);
        tel.overlap_block_ms += (now_ms() - t_ov0);
    }

    if (do_prof) {
        fprintf(stderr,
                "[PR_PROFILE B=%u pos=%u..%u] std_gdp=%.2fs pair_gdp=%.2fs pair_mqa=%.2fs std_dense=%.2fs "
                "router=%.2fs res_moe=%.2fs miss_moe=%.2fs shared+up=%.2fs\n",
                B, chunk_start_pos, chunk_start_pos + B,
                t_std_gdp / 1000.0, t_pair_gdp / 1000.0, t_pair_mqa / 1000.0, t_std_dense / 1000.0,
                tel.router_ms / 1000.0, t_res_moe / 1000.0, t_miss_moe / 1000.0, t_shared_up / 1000.0);
        fprintf(stderr,
                "  [DETAIL] GDP: proj=%.2fs recur=%.2fs | MQA: proj=%.2fs idx=%.2fs topk=%.2fs attn=%.2fs | "
                "shared=%.2fs up+wr=%.2fs\n",
                pdet.gdp_proj_ms / 1000.0, pdet.gdp_recur_ms / 1000.0,
                pdet.mqa_proj_ms / 1000.0, pdet.mqa_idx_ms / 1000.0, pdet.mqa_topk_ms / 1000.0, pdet.mqa_attn_ms / 1000.0,
                pdet.shared_ms / 1000.0, pdet.up_write_ms / 1000.0);
        fprintf(stderr,
                "  [MOE]    res:  exp=%llu (micro=%llu mpp=%llu) toks=%llu | enc=%.2fs gpu=%.2fs\n"
                "           miss: exp=%llu (micro=%llu mpp=%llu) toks=%llu | io_wait=%.2fs enc=%.2fs gpu=%.2fs enq=%.2fs\n",
                (unsigned long long)pdet.res_exp, (unsigned long long)pdet.res_micro,
                (unsigned long long)pdet.res_mpp, (unsigned long long)pdet.res_toks,
                pdet.res_encode_ms / 1000.0, pdet.res_gpu_ms / 1000.0,
                (unsigned long long)pdet.miss_exp, (unsigned long long)pdet.miss_micro,
                (unsigned long long)pdet.miss_mpp, (unsigned long long)pdet.miss_toks,
                pdet.miss_io_wait_ms / 1000.0, pdet.miss_encode_ms / 1000.0,
                pdet.miss_gpu_ms / 1000.0, pdet.miss_enqueue_ms / 1000.0);
    }

    /* 3. Compute final logits: all B positions in ONE micro-batch GEMV (verify), or last token only (prefill) */
    double t_lm0 = now_ms();
    {
        PrCmdBatch *b = open_b ? open_b : pr_batch_begin(m->kctx);
        open_b = NULL;
        if (!b) {
            for (uint32_t p = 0; p < prev_pins_n; p++) pr_cache_unpin_packed(m->cache, prev_pins[p]);
            return false;
        }
        if (verify_all_logits) {
            PrMetalBuf *hv = m->has_mtp ? m->mtp_h_verify : pf->x_norm;
            pr_enc_wide_read_norm_bf16_batch(b, pf->streams, 0, m->trunk_buf,
                                             m->off_final_read_logit, m->off_final_norm, B, &wargs, hv, 0);
            pr_batch_barrier(b);
            PrMatmulBatchArgs mlm = { .M = m->hdr.vocab_size, .K = D, .B = B, .mode = PR_MATVEC_PLAIN };
            enc_trunk_matmul_batch(b, m->trunk_buf, m->mat_lm_head, hv, 0, &mlm, m->verify_logits, 0);
        } else if (compute_last_logits) {
            uint64_t last_st_off = (uint64_t)(B - 1u) * PR_WIDE_STREAMS * D * sizeof(float);
            PrMetalBuf *hl = m->has_mtp ? m->mtp_h_last : m->x_norm_buf;
            pr_enc_wide_read_norm_bf16_batch(b, pf->streams, last_st_off, m->trunk_buf,
                                             m->off_final_read_logit, m->off_final_norm, 1, &wargs, hl, 0);
            pr_batch_barrier(b);
            PrBf16MatvecArgs mlm = { .M = m->hdr.vocab_size, .K = D, .mode = PR_MATVEC_PLAIN };
            enc_trunk_matvec(b, m->trunk_buf, m->mat_lm_head, hl, &mlm, m->logits_buf);
        }
        bool ok_lm = pr_batch_commit(b, true, NULL);
        for (uint32_t p = 0; p < prev_pins_n; p++) pr_cache_unpin_packed(m->cache, prev_pins[p]);
        prev_pins_n = 0;
        if (!ok_lm || pr_cache_consume_io_error(m->cache)) return false;
    }
    tel.lm_head_ms = now_ms() - t_lm0;

    m->pos += B;
    if (verify_all_logits) {
        memcpy(pr_metal_buf_contents(m->logits_buf),
               (const float *)pr_metal_buf_contents(m->verify_logits) + (size_t)(B - 1u) * m->hdr.vocab_size,
               (size_t)m->hdr.vocab_size * sizeof(float));
        if (m->has_mtp) {
            memcpy(pr_metal_buf_contents(m->mtp_h_last),
                   (const float *)pr_metal_buf_contents(m->mtp_h_verify) + (size_t)(B - 1u) * D,
                   (size_t)D * sizeof(float));
        }
        m->has_logits = true;
    } else {
        m->has_logits = compute_last_logits;
    }

    if (out_tel) {
        PrCacheStats st_after;
        pr_cache_get_stats(m->cache, &st_after);
        tel.expert_hits   = st_after.hits - st_before.hits;
        tel.expert_misses = st_after.misses - st_before.misses;
        tel.live_cache_chunks = pr_cache_live_chunks(m->cache);
        tel.total_ms = now_ms() - t_total0;
        *out_tel = tel;
    }
    return true;
}

bool pr_model_prefill_with_images(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens,
                                  const float *img_embs, uint32_t n_img_embs,
                                  float *out_logits, PrStepTelemetry *out_tel,
                                  PrPrefillProgressFn progress_fn, void *progress_ctx,
                                  uint32_t *out_done) {
    if (out_done) *out_done = 0;
    if (!m || !token_ids || n_tokens == 0) return false;
    if (n_tokens == 1 && (!img_embs || token_ids[0] != 10u)) {
        bool ok = forward_token_impl(m, token_ids[0], true, true, out_logits, out_tel);
        if (ok && out_done) *out_done = 1;
        return ok;
    }

    PrStepTelemetry acc = {0};
    double t_start = now_ms();
    uint32_t committed = 0;
    uint32_t img_cursor = 0;
    for (uint32_t off = 0; off < n_tokens; off += PR_PREFILL_OUTER_CAP) {
        uint32_t B = (n_tokens - off < PR_PREFILL_OUTER_CAP) ? (n_tokens - off) : PR_PREFILL_OUTER_CAP;
        bool is_last = (off + B == n_tokens);
        PrStepTelemetry ctel = {0};
        if (!prefill_chunk_batched(m, token_ids + off, B, img_embs, n_img_embs, &img_cursor, is_last, false, &ctel)) {
            if (out_done) *out_done = committed;
            if (out_tel) *out_tel = acc;
            return false;
        }
        committed += B;
        acc.total_ms         += ctel.total_ms;
        acc.embed_pread_ms   += ctel.embed_pread_ms;
        acc.router_ms        += ctel.router_ms;
        acc.overlap_block_ms += ctel.overlap_block_ms;
        acc.lm_head_ms       += ctel.lm_head_ms;
        acc.expert_hits      += ctel.expert_hits;
        acc.expert_misses    += ctel.expert_misses;
        acc.live_cache_chunks = ctel.live_cache_chunks;

        if (n_tokens >= 64) {
            double el_s = (now_ms() - t_start) / 1000.0;
            fprintf(stderr, "[prefill_batched] %u/%u tokens (%.2fs, %.1f tok/s | chunk=%u in %.2fs)\n",
                    committed, n_tokens, el_s, el_s > 0 ? (double)committed / el_s : 0.0,
                    B, ctel.total_ms / 1000.0);
        }
        if (progress_fn && !progress_fn(committed, n_tokens, ctel.total_ms, progress_ctx)) {
            if (out_done) *out_done = committed;
            if (out_tel) *out_tel = acc;
            return false;
        }
    }
    if (out_done) *out_done = committed;
    m->mtp_pos = 0; /* Fresh prompt turn: clear stale MTP-only KV from prior turns */
    if (out_logits) {
        memcpy(out_logits, pr_metal_buf_contents(m->logits_buf),
               (size_t)m->hdr.vocab_size * sizeof(float));
    }
    if (out_tel) *out_tel = acc;
    return true;
}

bool pr_model_prefill_ex(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens,
                         float *out_logits, PrStepTelemetry *out_tel,
                         PrPrefillProgressFn progress_fn, void *progress_ctx,
                         uint32_t *out_done) {
    return pr_model_prefill_with_images(m, token_ids, n_tokens, NULL, 0,
                                        out_logits, out_tel, progress_fn, progress_ctx, out_done);
}

bool pr_model_prefill(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens,
                      float *out_logits, PrStepTelemetry *out_tel) {
    return pr_model_prefill_ex(m, token_ids, n_tokens, out_logits, out_tel, NULL, NULL, NULL);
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

static void hash_token_prefix(const uint32_t *toks, uint32_t n, uint64_t *h_lo, uint64_t *h_hi) {
    uint64_t a = 0xCBF29CE484222325ULL;
    uint64_t b = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t x = (uint64_t)toks[i] + 0x517CC1B727220A95ULL;
        a ^= x; a *= 0x100000001B3ULL;
        b ^= (x << 13) | (x >> 51); b *= 0xBF58476D1CE4E5B9ULL;
    }
    *h_lo = a;
    *h_hi = b;
}

static bool write_exact_file(FILE *f, const void *buf, size_t nbytes) {
    return fwrite(buf, 1, nbytes, f) == nbytes;
}

static bool read_exact_file(FILE *f, void *buf, size_t nbytes) {
    return fread(buf, 1, nbytes, f) == nbytes;
}

static bool save_prefix_to_disk(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens) {
    if (m->prefix_cache_dir[0] == '\0' || n_tokens == 0) return false;
    uint64_t h_lo = 0, h_hi = 0;
    hash_token_prefix(token_ids, n_tokens, &h_lo, &h_hi);

    /* Already cached on disk? */
    for (uint32_t i = 0; i < m->n_disk_prefixes; i++) {
        PrDiskPrefixEntry *e = &m->disk_prefixes[i];
        if (e->n_tokens == n_tokens && e->hash_lo == h_lo && e->hash_hi == h_hi &&
            memcmp(e->tokens, token_ids, (size_t)n_tokens * sizeof(uint32_t)) == 0) {
            return true;
        }
    }

    /* Evict oldest slot if at capacity (max 8 files on disk to keep disk usage bounded) */
    const uint32_t max_files = 8u;
    if (m->n_disk_prefixes >= max_files) {
        remove(m->disk_prefixes[0].path);
        free(m->disk_prefixes[0].tokens);
        memmove(&m->disk_prefixes[0], &m->disk_prefixes[1],
                (m->n_disk_prefixes - 1u) * sizeof(PrDiskPrefixEntry));
        m->n_disk_prefixes--;
    }

    char fpath[768], tmp_path[784];
    snprintf(fpath, sizeof(fpath), "%s/%016llx_%u.prstate",
             m->prefix_cache_dir, (unsigned long long)h_lo, n_tokens);
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", fpath);

    double t0 = now_ms();
    FILE *f = fopen(tmp_path, "wb");
    if (!f) return false;

    PrPrefixFileHdr fh = {
        .magic             = PR_PREFIX_MAGIC,
        .version           = 3,
        .n_tokens          = n_tokens,
        .n_gdp_layers      = m->n_gdp_layers,
        .n_mqa_layers      = m->n_mqa_layers,
        .trunk_quant_mode  = m->hdr.trunk_quant_mode,
        .hash_lo           = h_lo,
        .hash_hi           = h_hi,
        .trunk_fingerprint = m->trunk_fingerprint,
    };

    bool ok = write_exact_file(f, &fh, sizeof(fh)) &&
              write_exact_file(f, token_ids, (size_t)n_tokens * sizeof(uint32_t)) &&
              write_exact_file(f, pr_metal_buf_contents(m->gdp_states),    (size_t)pr_metal_buf_allocated_size(m->gdp_states)) &&
              write_exact_file(f, pr_metal_buf_contents(m->gdp_q_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_q_conv_st)) &&
              write_exact_file(f, pr_metal_buf_contents(m->gdp_k_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_k_conv_st)) &&
              write_exact_file(f, pr_metal_buf_contents(m->gdp_v_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_v_conv_st));

    for (uint32_t i = 0; ok && i < m->n_mqa_layers && i < 8u; i++) {
        ok = ok &&
             write_exact_file(f, pr_metal_buf_contents(m->kv_k_idx[i]), (size_t)n_tokens * PR_DSA_IDX_DIM * sizeof(uint16_t)) &&
             write_exact_file(f, pr_metal_buf_contents(m->kv_k[i]),     (size_t)n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t)) &&
             write_exact_file(f, pr_metal_buf_contents(m->kv_v[i]),     (size_t)n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t));
    }
    if (fclose(f) != 0) ok = false;
    if (!ok) { remove(tmp_path); return false; }
    if (rename(tmp_path, fpath) != 0) { remove(tmp_path); return false; }

    uint32_t *copy_toks = malloc((size_t)n_tokens * sizeof(uint32_t));
    if (copy_toks) {
        memcpy(copy_toks, token_ids, (size_t)n_tokens * sizeof(uint32_t));
        PrDiskPrefixEntry *e = &m->disk_prefixes[m->n_disk_prefixes++];
        snprintf(e->path, sizeof(e->path), "%s", fpath);
        e->n_tokens = n_tokens;
        e->hash_lo  = h_lo;
        e->hash_hi  = h_hi;
        e->tokens   = copy_toks;
    }
    fprintf(stderr, "[prefix_cache] saved %u-tok state to disk in %.1f ms\n", n_tokens, now_ms() - t0);
    return true;
}

static bool load_prefix_from_disk(PrModel *m, const PrDiskPrefixEntry *e) {
    double t0 = now_ms();
    FILE *f = fopen(e->path, "rb");
    if (!f) return false;
    PrPrefixFileHdr fh;
    if (!read_exact_file(f, &fh, sizeof(fh)) || fh.magic != PR_PREFIX_MAGIC || fh.version != 3 ||
        fh.trunk_fingerprint != m->trunk_fingerprint || fh.n_tokens != e->n_tokens) {
        fclose(f);
        return false;
    }
    if (fseek(f, (long)(sizeof(fh) + (size_t)e->n_tokens * sizeof(uint32_t)), SEEK_SET) != 0) {
        fclose(f);
        return false;
    }
    bool ok = read_exact_file(f, pr_metal_buf_contents(m->gdp_states),    (size_t)pr_metal_buf_allocated_size(m->gdp_states)) &&
              read_exact_file(f, pr_metal_buf_contents(m->gdp_q_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_q_conv_st)) &&
              read_exact_file(f, pr_metal_buf_contents(m->gdp_k_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_k_conv_st)) &&
              read_exact_file(f, pr_metal_buf_contents(m->gdp_v_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_v_conv_st));
    for (uint32_t i = 0; ok && i < m->n_mqa_layers && i < 8u; i++) {
        ok = ok &&
             read_exact_file(f, pr_metal_buf_contents(m->kv_k_idx[i]), (size_t)e->n_tokens * PR_DSA_IDX_DIM * sizeof(uint16_t)) &&
             read_exact_file(f, pr_metal_buf_contents(m->kv_k[i]),     (size_t)e->n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t)) &&
             read_exact_file(f, pr_metal_buf_contents(m->kv_v[i]),     (size_t)e->n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t));
    }
    fclose(f);
    if (!ok) return false;
    m->pos = e->n_tokens;
    /* Also mirror into fast in-RAM snapshot so subsequent turns take 0.2 ms */
    pr_model_save_prefix_snapshot(m, e->tokens, e->n_tokens, false);
    fprintf(stderr, "[prefix_cache] restored %u-tok state from disk in %.1f ms!\n", e->n_tokens, now_ms() - t0);
    return true;
}

/* Save in-RAM prefix snapshot (and optionally persist full .prstate v2 to disk).
 * Invariant: SparseMQA KV buffers are strictly append-only indexed by pos, so decode tokens
 * generated after snap_pos never overwrite [0 .. snap_pos-1]. Only the ~30 MiB in-place GDP +
 * conv1d recurrent states need a RAM copy; pr_model_reset_state() clears snap_pos = 0 whenever
 * pos resets, and save/load_prefix_to_disk() serialize all 8 FP16 KV caches alongside GDP state. */
bool pr_model_save_prefix_snapshot(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens, bool persist_disk) {
    if (!m || !token_ids || n_tokens == 0 || n_tokens != m->pos) return false;
    size_t sz_st = (size_t)pr_metal_buf_allocated_size(m->gdp_states);
    size_t sz_qc = (size_t)pr_metal_buf_allocated_size(m->gdp_q_conv_st);
    size_t sz_kc = (size_t)pr_metal_buf_allocated_size(m->gdp_k_conv_st);
    size_t sz_vc = (size_t)pr_metal_buf_allocated_size(m->gdp_v_conv_st);

    if (!m->snap_gdp_states) {
        m->snap_gdp_states = malloc(sz_st);
        m->snap_q_conv     = malloc(sz_qc);
        m->snap_k_conv     = malloc(sz_kc);
        m->snap_v_conv     = malloc(sz_vc);
        if (!m->snap_gdp_states || !m->snap_q_conv || !m->snap_k_conv || !m->snap_v_conv) {
            return false;
        }
    }
    uint32_t *nt = realloc(m->snap_tokens, (size_t)n_tokens * sizeof(uint32_t));
    if (!nt) return false;
    m->snap_tokens = nt;
    memcpy(m->snap_tokens, token_ids, (size_t)n_tokens * sizeof(uint32_t));
    memcpy(m->snap_gdp_states, pr_metal_buf_contents(m->gdp_states), sz_st);
    memcpy(m->snap_q_conv,     pr_metal_buf_contents(m->gdp_q_conv_st), sz_qc);
    memcpy(m->snap_k_conv,     pr_metal_buf_contents(m->gdp_k_conv_st), sz_kc);
    memcpy(m->snap_v_conv,     pr_metal_buf_contents(m->gdp_v_conv_st), sz_vc);
    m->snap_pos = n_tokens;

    if (persist_disk && m->prefix_cache_dir[0] != '\0') {
        save_prefix_to_disk(m, token_ids, n_tokens);
    }
    return true;
}

uint32_t pr_model_restore_prefix_if_match(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens) {
    if (!m || !token_ids || n_tokens == 0) return 0;

    uint32_t best_ram = 0;
    if (m->snap_pos > 0 && n_tokens > m->snap_pos &&
        memcmp(token_ids, m->snap_tokens, (size_t)m->snap_pos * sizeof(uint32_t)) == 0) {
        best_ram = m->snap_pos;
    }

    int      best_disk_idx = -1;
    uint32_t best_disk_len = 0;
    for (uint32_t i = 0; i < m->n_disk_prefixes; i++) {
        const PrDiskPrefixEntry *e = &m->disk_prefixes[i];
        if (e->n_tokens < n_tokens && e->n_tokens > best_disk_len &&
            memcmp(token_ids, e->tokens, (size_t)e->n_tokens * sizeof(uint32_t)) == 0) {
            best_disk_len = e->n_tokens;
            best_disk_idx = (int)i;
        }
    }

    if (best_ram >= best_disk_len && best_ram > 0) {
        size_t sz_st = (size_t)pr_metal_buf_allocated_size(m->gdp_states);
        size_t sz_qc = (size_t)pr_metal_buf_allocated_size(m->gdp_q_conv_st);
        size_t sz_kc = (size_t)pr_metal_buf_allocated_size(m->gdp_k_conv_st);
        size_t sz_vc = (size_t)pr_metal_buf_allocated_size(m->gdp_v_conv_st);
        memcpy(pr_metal_buf_contents(m->gdp_states),    m->snap_gdp_states, sz_st);
        memcpy(pr_metal_buf_contents(m->gdp_q_conv_st), m->snap_q_conv,     sz_qc);
        memcpy(pr_metal_buf_contents(m->gdp_k_conv_st), m->snap_k_conv,     sz_kc);
        memcpy(pr_metal_buf_contents(m->gdp_v_conv_st), m->snap_v_conv,     sz_vc);
        m->pos = m->snap_pos;
        return m->snap_pos;
    }
    if (best_disk_idx >= 0) {
        if (load_prefix_from_disk(m, &m->disk_prefixes[best_disk_idx])) {
            return m->disk_prefixes[best_disk_idx].n_tokens;
        }
    }

    pr_model_reset_state(m);
    return 0;
}

bool pr_model_prefill_smart(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens,
                            bool allow_save, uint32_t *out_skipped) {
    if (!m || !token_ids || n_tokens == 0) return false;
    uint32_t skipped = pr_model_restore_prefix_if_match(m, token_ids, n_tokens);
    if (out_skipped) *out_skipped = skipped;

    /* Generalized automatic boundary checkpointing:
     *   If starting cold on a long prompt (>= 512 tokens) that contains a Mistral [INST] (id=3)
     *   boundary after >= 512 tokens (e.g., system prompt + tools + repo context before the
     *   user turn), checkpoint right BEFORE [INST] to disk so future sessions with ANY user
     *   question restore that entire prefix in ~20 ms! */
    uint32_t cur = skipped;
    if (allow_save && cur == 0 && m->prefix_cache_dir[0] != '\0' && n_tokens >= 512u) {
        uint32_t split_pos = 0;
        for (uint32_t i = 512u; i + 16u < n_tokens; i++) {
            if (token_ids[i] == 3u) { /* [INST] */
                split_pos = i;
                break;
            }
        }
        if (split_pos >= 512u) {
            if (!pr_model_prefill(m, token_ids, split_pos, NULL, NULL)) return false;
            pr_model_save_prefix_snapshot(m, token_ids, split_pos, true);
            cur = split_pos;
        }
    }

    uint32_t rem = n_tokens - cur;
    bool ok = (rem > 1u)
        ? pr_model_prefill(m, token_ids + cur, rem, NULL, NULL)
        : pr_model_forward_token(m, token_ids[cur], NULL, NULL);
    if (!ok) return false;

    if (allow_save) {
        /* Always cache in RAM for Turn N+1; also persist to disk if >= 1024 new tokens (e.g. big file read!) */
        bool save_disk = (m->prefix_cache_dir[0] != '\0') && (n_tokens - skipped >= 1024u) && (cur == skipped);
        pr_model_save_prefix_snapshot(m, token_ids, n_tokens, save_disk);
    }
    return true;
}

#define PR_CKPT_MAGIC 0x54504B43U /* "CKPT" */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tokens;
    uint32_t vocab_size;
    uint32_t n_gdp_layers;
    uint32_t n_mqa_layers;
    uint32_t has_logits;
    uint32_t _pad;
    uint64_t trunk_fingerprint;
} PrCkptFileHdr;

bool pr_model_checkpoint_save(PrModel *m, const char *path,
                              const uint32_t *token_ids, uint32_t n_tokens) {
    if (!m || !path || path[0] == '\0') return false;
    if (n_tokens != m->pos) return false;
    if (n_tokens > 0 && !token_ids) return false;

    char tmp_path[1040];
    int n_wr = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    if (n_wr <= 0 || (size_t)n_wr >= sizeof(tmp_path)) return false;

    FILE *f = fopen(tmp_path, "wb");
    if (!f) return false;

    PrCkptFileHdr fh = {
        .magic             = PR_CKPT_MAGIC,
        .version           = 1u,
        .n_tokens          = n_tokens,
        .vocab_size        = m->hdr.vocab_size,
        .n_gdp_layers      = m->n_gdp_layers,
        .n_mqa_layers      = m->n_mqa_layers,
        .has_logits        = m->has_logits ? 1u : 0u,
        ._pad              = 0u,
        .trunk_fingerprint = m->trunk_fingerprint,
    };

    bool ok = write_exact_file(f, &fh, sizeof(fh));
    if (ok && n_tokens > 0) {
        ok = write_exact_file(f, token_ids, (size_t)n_tokens * sizeof(uint32_t));
    }
    if (ok) {
        ok = write_exact_file(f, pr_metal_buf_contents(m->gdp_states),    (size_t)pr_metal_buf_allocated_size(m->gdp_states)) &&
             write_exact_file(f, pr_metal_buf_contents(m->gdp_q_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_q_conv_st)) &&
             write_exact_file(f, pr_metal_buf_contents(m->gdp_k_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_k_conv_st)) &&
             write_exact_file(f, pr_metal_buf_contents(m->gdp_v_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_v_conv_st));
    }
    for (uint32_t i = 0; ok && n_tokens > 0 && i < m->n_mqa_layers && i < 8u; i++) {
        ok = write_exact_file(f, pr_metal_buf_contents(m->kv_k_idx[i]), (size_t)n_tokens * PR_DSA_IDX_DIM * sizeof(uint16_t)) &&
             write_exact_file(f, pr_metal_buf_contents(m->kv_k[i]),     (size_t)n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t)) &&
             write_exact_file(f, pr_metal_buf_contents(m->kv_v[i]),     (size_t)n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t));
    }
    if (ok && fh.has_logits) {
        ok = write_exact_file(f, pr_metal_buf_contents(m->logits_buf), (size_t)m->hdr.vocab_size * sizeof(float));
    }

    if (fclose(f) != 0) ok = false;
    if (!ok) { remove(tmp_path); return false; }
    if (rename(tmp_path, path) != 0) { remove(tmp_path); return false; }
    return true;
}

bool pr_model_checkpoint_load(PrModel *m, const char *path,
                              uint32_t *out_tokens, uint32_t max_tokens,
                              uint32_t *out_n_tokens) {
    if (!m || !path || path[0] == '\0') return false;
    FILE *f = fopen(path, "rb");
    if (!f) return false;

    PrCkptFileHdr fh;
    if (!read_exact_file(f, &fh, sizeof(fh)) ||
        fh.magic != PR_CKPT_MAGIC || fh.version != 1u ||
        fh.trunk_fingerprint != m->trunk_fingerprint ||
        fh.vocab_size != m->hdr.vocab_size ||
        fh.n_gdp_layers != m->n_gdp_layers ||
        fh.n_mqa_layers != m->n_mqa_layers ||
        fh.n_tokens > m->max_seq_len) {
        fclose(f);
        return false;
    }
    if (fh.n_tokens > 0 && out_tokens && fh.n_tokens > max_tokens) {
        fclose(f);
        return false;
    }

    bool ok = true;
    if (fh.n_tokens > 0) {
        if (out_tokens) {
            ok = read_exact_file(f, out_tokens, (size_t)fh.n_tokens * sizeof(uint32_t));
        } else {
            ok = (fseek(f, (long)((size_t)fh.n_tokens * sizeof(uint32_t)), SEEK_CUR) == 0);
        }
    }
    if (ok) {
        ok = read_exact_file(f, pr_metal_buf_contents(m->gdp_states),    (size_t)pr_metal_buf_allocated_size(m->gdp_states)) &&
             read_exact_file(f, pr_metal_buf_contents(m->gdp_q_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_q_conv_st)) &&
             read_exact_file(f, pr_metal_buf_contents(m->gdp_k_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_k_conv_st)) &&
             read_exact_file(f, pr_metal_buf_contents(m->gdp_v_conv_st), (size_t)pr_metal_buf_allocated_size(m->gdp_v_conv_st));
    }
    for (uint32_t i = 0; ok && fh.n_tokens > 0 && i < m->n_mqa_layers && i < 8u; i++) {
        ok = read_exact_file(f, pr_metal_buf_contents(m->kv_k_idx[i]), (size_t)fh.n_tokens * PR_DSA_IDX_DIM * sizeof(uint16_t)) &&
             read_exact_file(f, pr_metal_buf_contents(m->kv_k[i]),     (size_t)fh.n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t)) &&
             read_exact_file(f, pr_metal_buf_contents(m->kv_v[i]),     (size_t)fh.n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t));
    }
    if (ok && fh.has_logits) {
        ok = read_exact_file(f, pr_metal_buf_contents(m->logits_buf), (size_t)m->hdr.vocab_size * sizeof(float));
    }
    fclose(f);
    if (!ok) {
        /* Partial read may have overwritten GDP/KV/history buffers — reset cleanly instead of mixed state */
        pr_model_reset_state(m);
        if (out_n_tokens) *out_n_tokens = 0;
        return false;
    }

    m->pos        = fh.n_tokens;
    m->has_logits = (fh.has_logits != 0u);
    m->snap_pos   = 0;
    m->mtp_pos    = 0;
    if (out_n_tokens) *out_n_tokens = fh.n_tokens;
    return true;
}

#define PR_KV_MAGIC 0x564B5250U /* "PRKV" */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tokens;
    uint32_t n_mqa_layers;
    uint64_t trunk_fingerprint;
} PrKvSliceHdr;

bool pr_model_kv_evict_range(PrModel *m, uint32_t start, uint32_t end) {
    if (!m || start >= end || end > m->pos) return false;
    uint32_t count = end - start;
    uint32_t tail  = m->pos - end;

    if (tail > 0) {
        for (uint32_t i = 0; i < m->n_mqa_layers && i < 8u; i++) {
            uint16_t *ki = (uint16_t *)pr_metal_buf_contents(m->kv_k_idx[i]);
            uint16_t *kk = (uint16_t *)pr_metal_buf_contents(m->kv_k[i]);
            uint16_t *kv = (uint16_t *)pr_metal_buf_contents(m->kv_v[i]);
            memmove(ki + (size_t)start * PR_DSA_IDX_DIM,
                    ki + (size_t)end   * PR_DSA_IDX_DIM,
                    (size_t)tail * PR_DSA_IDX_DIM * sizeof(uint16_t));
            memmove(kk + (size_t)start * PR_MQA_HEAD_DIM,
                    kk + (size_t)end   * PR_MQA_HEAD_DIM,
                    (size_t)tail * PR_MQA_HEAD_DIM * sizeof(uint16_t));
            memmove(kv + (size_t)start * PR_MQA_HEAD_DIM,
                    kv + (size_t)end   * PR_MQA_HEAD_DIM,
                    (size_t)tail * PR_MQA_HEAD_DIM * sizeof(uint16_t));
        }
    }
    m->pos -= count;
    m->snap_pos = 0;
    m->mtp_pos = 0;
    return true;
}

bool pr_model_kv_save_slice(const PrModel *m, uint32_t start, uint32_t end, const char *path) {
    if (!m || !path || path[0] == '\0' || start >= end || end > m->pos) return false;
    uint32_t n_tokens = end - start;

    char tmp_path[1040];
    int n_wr = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    if (n_wr <= 0 || (size_t)n_wr >= sizeof(tmp_path)) return false;

    FILE *f = fopen(tmp_path, "wb");
    if (!f) return false;

    PrKvSliceHdr fh = {
        .magic             = PR_KV_MAGIC,
        .version           = 1u,
        .n_tokens          = n_tokens,
        .n_mqa_layers      = m->n_mqa_layers,
        .trunk_fingerprint = m->trunk_fingerprint,
    };

    bool ok = write_exact_file(f, &fh, sizeof(fh));
    for (uint32_t i = 0; ok && i < m->n_mqa_layers && i < 8u; i++) {
        const uint16_t *ki = (const uint16_t *)pr_metal_buf_contents(m->kv_k_idx[i]);
        const uint16_t *kk = (const uint16_t *)pr_metal_buf_contents(m->kv_k[i]);
        const uint16_t *kv = (const uint16_t *)pr_metal_buf_contents(m->kv_v[i]);
        ok = write_exact_file(f, ki + (size_t)start * PR_DSA_IDX_DIM,  (size_t)n_tokens * PR_DSA_IDX_DIM  * sizeof(uint16_t)) &&
             write_exact_file(f, kk + (size_t)start * PR_MQA_HEAD_DIM, (size_t)n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t)) &&
             write_exact_file(f, kv + (size_t)start * PR_MQA_HEAD_DIM, (size_t)n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t));
    }
    if (fclose(f) != 0) ok = false;
    if (!ok) { remove(tmp_path); return false; }
    if (rename(tmp_path, path) != 0) { remove(tmp_path); return false; }
    return true;
}

bool pr_model_kv_mount_slice(PrModel *m, const char *path, uint32_t *out_mounted) {
    if (out_mounted) *out_mounted = 0;
    if (!m || !path || path[0] == '\0') return false;

    FILE *f = fopen(path, "rb");
    if (!f) return false;

    PrKvSliceHdr fh;
    if (!read_exact_file(f, &fh, sizeof(fh)) ||
        fh.magic != PR_KV_MAGIC || fh.version != 1u ||
        fh.trunk_fingerprint != m->trunk_fingerprint ||
        fh.n_mqa_layers != m->n_mqa_layers ||
        fh.n_tokens == 0 ||
        m->pos + fh.n_tokens > m->max_seq_len) {
        fclose(f);
        return false;
    }

    uint32_t dst = m->pos;
    bool ok = true;
    for (uint32_t i = 0; ok && i < m->n_mqa_layers && i < 8u; i++) {
        uint16_t *ki = (uint16_t *)pr_metal_buf_contents(m->kv_k_idx[i]);
        uint16_t *kk = (uint16_t *)pr_metal_buf_contents(m->kv_k[i]);
        uint16_t *kv = (uint16_t *)pr_metal_buf_contents(m->kv_v[i]);
        ok = read_exact_file(f, ki + (size_t)dst * PR_DSA_IDX_DIM,  (size_t)fh.n_tokens * PR_DSA_IDX_DIM  * sizeof(uint16_t)) &&
             read_exact_file(f, kk + (size_t)dst * PR_MQA_HEAD_DIM, (size_t)fh.n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t)) &&
             read_exact_file(f, kv + (size_t)dst * PR_MQA_HEAD_DIM, (size_t)fh.n_tokens * PR_MQA_HEAD_DIM * sizeof(uint16_t));
    }
    fclose(f);
    if (!ok) return false;

    m->pos += fh.n_tokens;
    m->snap_pos = 0;
    if (out_mounted) *out_mounted = fh.n_tokens;
    return true;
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

/* Shared min_p + top_p candidate truncation used by both standard and speculative sampling.
 * Returns heap-allocated sorted ProbIdx array (caller frees), or NULL when greedy/degenerate. */
static ProbIdx *build_filtered_probs(const float *logits, uint32_t vocab_size, float temperature,
                                     float top_p, float min_p, uint32_t *out_best_id,
                                     uint32_t *out_keep, double *out_cum) {
    uint32_t best_id = 0;
    float max_l = logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best_id = i; }
    }
    *out_best_id = best_id;
    if (temperature <= 0.0f) return NULL;

    float inv_t = 1.0f / temperature;
    /* min_p filters any token with p < min_p * p_max <=> logit < max_l + temp * log(min_p) */
    float logit_floor = (min_p > 0.0f) ? (max_l + temperature * logf(min_p)) : -1e30f;

    uint32_t cap = 256, n = 0;
    ProbIdx *cands = malloc(cap * sizeof(ProbIdx));
    double sum = 0.0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        if (logits[i] >= logit_floor) {
            if (n == cap) { cap *= 2; cands = realloc(cands, cap * sizeof(ProbIdx)); }
            float e = expf((logits[i] - max_l) * inv_t);
            cands[n].id = i;
            cands[n].prob = e;
            sum += (double)e;
            n++;
        }
    }
    if (n == 0 || sum <= 0.0) { free(cands); return NULL; }

    qsort(cands, n, sizeof(ProbIdx), cmp_prob_desc);
    double cum = 0.0;
    uint32_t keep = n;
    for (uint32_t i = 0; i < n; i++) {
        cands[i].prob = (float)((double)cands[i].prob / sum);
        cum += (double)cands[i].prob;
        if (top_p < 1.0f && cum >= (double)top_p) { keep = i + 1; break; }
    }
    *out_keep = keep;
    *out_cum  = cum;
    return cands;
}

uint32_t pr_sample_min_p(const float *logits, uint32_t vocab_size, float temperature,
                         float top_p, float min_p, uint64_t *rng_state) {
    if (!logits || vocab_size == 0) return 0;
    uint32_t best_id = 0, keep = 0;
    double cum = 0.0;
    ProbIdx *cands = build_filtered_probs(logits, vocab_size, temperature, top_p, min_p,
                                          &best_id, &keep, &cum);
    if (!cands) return best_id;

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

bool pr_model_verify_batch(PrModel *m, const uint32_t *token_ids, uint32_t B,
                           PrStepTelemetry *out_tel) {
    if (!m || !token_ids || B == 0 || B > PR_VERIFY_MAX_BATCH) return false;
    bool ok = prefill_chunk_batched(m, token_ids, B, NULL, 0, NULL, false, true, out_tel);
    if (ok) {
        pr_cache_on_token_done(m->cache);
        maybe_grow_tier2_cache(m);
    }
    return ok;
}

const float *pr_model_verify_logits_ptr(const PrModel *m, uint32_t idx) {
    if (!m || !m->verify_logits || idx >= PR_VERIFY_MAX_BATCH) return NULL;
    return (const float *)pr_metal_buf_contents(m->verify_logits) + (size_t)idx * m->hdr.vocab_size;
}

void pr_model_rollback_verify(PrModel *m, uint32_t batch_len, uint32_t keep_n) {
    if (!m || batch_len == 0 || keep_n == 0 || keep_n > batch_len || batch_len > PR_VERIFY_MAX_BATCH) return;
    if (keep_n == batch_len) return;

    m->pos = (m->pos - batch_len) + keep_n;
    const uint32_t t = keep_n - 1u;
    const size_t st_sz = (size_t)PR_GDP_N_HEADS * PR_GDP_QK_DIM * PR_GDP_V_DIM * sizeof(float);
    const size_t qc_sz = (size_t)3u * 3072u * sizeof(float);
    const size_t kc_sz = (size_t)3u * 9216u * sizeof(float);
    const size_t vc_sz = (size_t)3u * 4608u * sizeof(float);

    uint8_t *dst_st = (uint8_t *)pr_metal_buf_contents(m->gdp_states);
    uint8_t *dst_qc = (uint8_t *)pr_metal_buf_contents(m->gdp_q_conv_st);
    uint8_t *dst_kc = (uint8_t *)pr_metal_buf_contents(m->gdp_k_conv_st);
    uint8_t *dst_vc = (uint8_t *)pr_metal_buf_contents(m->gdp_v_conv_st);

    const uint8_t *src_st = (const uint8_t *)pr_metal_buf_contents(m->verify_gdp_hist);
    const uint8_t *src_qc = (const uint8_t *)pr_metal_buf_contents(m->verify_q_conv_hist);
    const uint8_t *src_kc = (const uint8_t *)pr_metal_buf_contents(m->verify_k_conv_hist);
    const uint8_t *src_vc = (const uint8_t *)pr_metal_buf_contents(m->verify_v_conv_hist);

    for (uint32_t gid = 0; gid < m->n_gdp_layers; gid++) {
        memcpy(dst_st + gid * st_sz, src_st + ((size_t)gid * PR_VERIFY_MAX_BATCH + t) * st_sz, st_sz);
        memcpy(dst_qc + gid * qc_sz, src_qc + ((size_t)gid * PR_VERIFY_MAX_BATCH + t) * qc_sz, qc_sz);
        memcpy(dst_kc + gid * kc_sz, src_kc + ((size_t)gid * PR_VERIFY_MAX_BATCH + t) * kc_sz, kc_sz);
        memcpy(dst_vc + gid * vc_sz, src_vc + ((size_t)gid * PR_VERIFY_MAX_BATCH + t) * vc_sz, vc_sz);
    }
    if (m->verify_logits && m->logits_buf) {
        memcpy(pr_metal_buf_contents(m->logits_buf),
               (const float *)pr_metal_buf_contents(m->verify_logits) + (size_t)t * m->hdr.vocab_size,
               (size_t)m->hdr.vocab_size * sizeof(float));
        if (m->has_mtp && m->mtp_h_verify && m->mtp_h_last) {
            memcpy(pr_metal_buf_contents(m->mtp_h_last),
                   (const float *)pr_metal_buf_contents(m->mtp_h_verify) + (size_t)t * m->hdr.dim,
                   (size_t)m->hdr.dim * sizeof(float));
        }
        m->has_logits = true;
    }
}

bool pr_model_has_mtp(const PrModel *m) {
    return m && m->has_mtp;
}

static inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Run 1 MTP layer step: fuses (h_in, embed(tok)) -> mtp_layers.0 (SparseMQA + Shortcut MoE) ->
 * writes updated h_out into m->mtp_x_buf and logits into m->mtp_logits_buf. */
static bool mtp_step_one(PrModel *m, PrMetalBuf *h_in, uint32_t tok_id, uint32_t *out_next_tok) {
    if (!m->has_mtp || tok_id >= m->hdr.vocab_size || m->mtp_pos >= m->max_seq_len) return false;
    const uint32_t D = m->hdr.dim;
    const MtpWeights *w = &m->mtp_w;

    /* 1. Read token embedding from tok_embeddings.bin (6 KiB pread) & convert BF16 -> FP32 */
    uint64_t row_off = m->embed_hdr.data_offset + (uint64_t)tok_id * m->embed_hdr.row_bytes;
    uint16_t *emb_bf16 = (uint16_t *)pr_metal_buf_contents(m->embed_row_buf);
    if (pread(m->embed_fd, emb_bf16, m->embed_hdr.row_bytes, (off_t)row_off) != (ssize_t)m->embed_hdr.row_bytes) {
        return false;
    }
    float *emb_f32 = (float *)pr_metal_buf_contents(m->mtp_e_buf);
    for (uint32_t i = 0; i < D; i++) emb_f32[i] = bf16_to_f32_scalar(emb_bf16[i]);

    /* 2. CB1: RMSNorm(e) + RMSNorm(h) -> concat [e_norm, h_norm] -> mtp_linear -> shortcut MoE router */
    PrCmdBatch *b = pr_batch_begin(m->kctx);
    if (!b) return false;

    PrNormArgs rn_d = { .dim = D, .eps = 1e-5f };
    pr_enc_rmsnorm_bf16_batch(b, m->mtp_e_buf, 0, m->mtp_trunk_buf, w->norm_e, 1, &rn_d, m->mtp_eh_buf, 0u);
    pr_enc_rmsnorm_bf16_batch(b, h_in,         0, m->mtp_trunk_buf, w->norm_h, 1, &rn_d, m->mtp_eh_buf, (uint64_t)D * sizeof(float));
    pr_batch_barrier(b);

    PrBf16MatvecArgs mlin = { .M = D, .K = 2u * D, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->linear, m->mtp_eh_buf, &mlin, m->mtp_x_buf);
    pr_batch_barrier(b);

    /* Pre-mixer Shortcut MoE router + latent down-proj on m->mtp_x_buf */
    pr_enc_rmsnorm_bf16(b, m->mtp_x_buf, m->mtp_trunk_buf, w->sc_pre_norm, &rn_d, m->sc_norm_buf);
    pr_batch_barrier(b);
    PrBf16MatvecArgs mg = { .M = PR_EXPERTS_PER_LAYER, .K = D, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->gate, m->sc_norm_buf, &mg, m->router_logits);
    PrBf16MatvecArgs md = { .M = PR_EXPERT_LATENT_DIM, .K = D, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->down_proj, m->sc_norm_buf, &md, m->latent_in_buf);
    pr_batch_barrier(b);
    PrRouterArgs rargs = { .num_experts = PR_EXPERTS_PER_LAYER, .top_k = PR_ACTIVE_EXPERTS_PER_TOK, .routed_scale = 3.16f };
    pr_enc_router_topk(b, m->router_logits, m->mtp_trunk_buf, w->router_biases, &rargs, m->router_ids, m->router_weights);
    if (!pr_batch_commit(b, true, NULL)) return false;

    /* 3. CPU acquires top-10 MTP experts (0..511) & launches async MTLIO misses */
    const uint32_t *rids = (const uint32_t *)pr_metal_buf_contents(m->router_ids);
    const float    *rwts = (const float *)pr_metal_buf_contents(m->router_weights);
    uint32_t local_ids[PR_ACTIVE_EXPERTS_PER_TOK];
    for (uint32_t k = 0; k < PR_ACTIVE_EXPERTS_PER_TOK; k++) {
        local_ids[k] = (rids[k] < PR_EXPERTS_PER_LAYER) ? rids[k] : 0u;
    }
    PrLayerAcquire acq = {0};
    if (!pr_cache_acquire_layer(m->mtp_cache, local_ids, PR_ACTIVE_EXPERTS_PER_TOK, true, &acq)) {
        return false;
    }

    /* 4. CB2: SparseMQA Attention + Shared Expert (overlapped with MTLIO) -> wait -> Routed MoE -> lm_head */
    b = pr_batch_begin(m->kctx);
    if (!b) { pr_cache_release_layer(m->mtp_cache, &acq); return false; }

    pr_enc_rmsnorm_bf16(b, m->mtp_x_buf, m->mtp_trunk_buf, w->attn_norm, &rn_d, m->x_norm_buf);
    pr_batch_barrier(b);

    PrBf16MatvecArgs mq  = { .M = 4096, .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mkv = { .M = 256,  .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs mik = { .M = 128,  .K = D, .mode = PR_MATVEC_PLAIN };
    PrBf16MatvecArgs miw = { .M = 4,    .K = D, .mode = PR_MATVEC_PLAIN };
    PrNormArgs ln_q      = { .dim = D, .eps = 1e-6f };

    enc_trunk_matvec(b, m->mtp_trunk_buf, w->wq, m->x_norm_buf, &mq,  m->mqa_q);
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->wk, m->x_norm_buf, &mkv, m->mqa_k);
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->wv, m->x_norm_buf, &mkv, m->mqa_v);
    pr_enc_layernorm_bf16(b, m->x_norm_buf, m->mtp_trunk_buf, w->idx_q_norm_w, m->mtp_trunk_buf, w->idx_q_norm_b, &ln_q, m->idx_qn);
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->idx_wk,     m->x_norm_buf, &mik, m->idx_k_raw);
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->idx_w_proj, m->x_norm_buf, &miw, m->idx_w);
    pr_batch_barrier(b);

    PrBf16MatvecArgs miq = { .M = 512, .K = D, .mode = PR_MATVEC_PLAIN };
    PrNormArgs ln_k      = { .dim = 128, .eps = 1e-6f };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->idx_wq_b, m->idx_qn, &miq, m->idx_q);
    pr_enc_layernorm_bf16(b, m->idx_k_raw, m->mtp_trunk_buf, w->idx_k_norm_w, m->mtp_trunk_buf, w->idx_k_norm_b, &ln_k, m->idx_k);
    pr_batch_barrier(b);

    PrKvAppendArgs kva = { .pos = m->mtp_pos, .idx_dim = 128, .kv_dim = 256 };
    pr_enc_kv_append(b, m->idx_k, m->mqa_k, m->mqa_v, &kva, m->mtp_kv_k_idx, m->mtp_kv_k, m->mtp_kv_v);
    pr_batch_barrier(b);

    uint32_t seq_len = m->mtp_pos + 1u;
    uint32_t n_sel   = (seq_len < PR_DSA_TOPK) ? seq_len : PR_DSA_TOPK;
    PrDsaIndexerArgs iargs = { .seq_len = seq_len, .idx_heads = 4, .idx_dim = 128, .top_k = PR_DSA_TOPK };
    PrTopkArgs       targs = { .seq_len = seq_len, .top_k = PR_DSA_TOPK };
    PrSparseMqaArgs  margs = { .n_selected = n_sel, .q_heads = 16, .head_dim = 256, .inv_sqrt_d = 1.0f / 16.0f };

    pr_enc_dsa_indexer(b, m->idx_q, m->idx_w, m->mtp_kv_k_idx, &iargs, m->dsa_scores);
    pr_batch_barrier(b);
    pr_enc_dsa_topk(b, m->dsa_scores, &targs, m->dsa_sel_idx);
    pr_batch_barrier(b);
    pr_enc_sparse_mqa(b, m->mqa_q, m->mtp_kv_k, m->mtp_kv_v, m->dsa_sel_idx, &margs, m->mqa_o);
    pr_batch_barrier(b);

    /* Residual 1: mtp_x_buf += wo(mqa_o) */
    PrBf16MatvecArgs mo = { .M = D, .K = 4096, .mode = PR_MATVEC_ACCUM };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->wo, m->mqa_o, &mo, m->mtp_x_buf);
    pr_batch_barrier(b);

    /* Shared Expert on post-attention mtp_x_buf -> accumulate directly into mtp_x_buf */
    pr_enc_rmsnorm_bf16(b, m->mtp_x_buf, m->mtp_trunk_buf, w->ffn_norm, &rn_d, m->x_norm_buf);
    pr_batch_barrier(b);
    PrBf16MatvecArgs ms1 = { .M = PR_SHARED_HIDDEN_DIM, .K = D, .mode = PR_MATVEC_CLAMPED_RELU2, .clamp_scale = 16.0f };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->shared_w1, m->x_norm_buf, &ms1, m->ffn_hid_buf);
    pr_batch_barrier(b);
    PrBf16MatvecArgs ms2 = { .M = D, .K = PR_SHARED_HIDDEN_DIM, .mode = PR_MATVEC_ACCUM };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->shared_w2, m->ffn_hid_buf, &ms2, m->mtp_x_buf);

    /* Wait for MTP expert MTLIO misses (if any) right before routed experts */
    if (acq.io_signal_val > 0) {
        pr_batch_wait_event(b, pr_cache_io_event(m->mtp_cache), acq.io_signal_val);
    } else {
        pr_batch_barrier(b);
    }

    PrLatentMoeArgs lmargs = {0};
    lmargs.num_experts = acq.count;
    lmargs.latent_dim  = PR_EXPERT_LATENT_DIM;
    lmargs.hidden_dim  = PR_EXPERT_HIDDEN_DIM;
    lmargs.clamp_scale = 16.0f;
    for (uint32_t k = 0; k < acq.count; k++) {
        lmargs.gpu_addrs[k]      = acq.gpu_addrs[k];
        lmargs.router_weights[k] = rwts[k];
    }
    pr_enc_latent_moe(b, m->latent_in_buf, m->moe_hid_buf, m->latent_out_buf,
                      &lmargs, acq.chunks, acq.unique_chunk_count);
    pr_batch_barrier(b);

    PrNormArgs rn_l = { .dim = PR_EXPERT_LATENT_DIM, .eps = 1e-5f };
    pr_enc_rmsnorm_bf16(b, m->latent_out_buf, m->mtp_trunk_buf, w->routed_norm, &rn_l, m->latent_norm_buf);
    pr_batch_barrier(b);

    /* Residual 2: mtp_x_buf += routed_up_proj(latent_norm_buf) */
    PrBf16MatvecArgs mup = { .M = D, .K = PR_EXPERT_LATENT_DIM, .mode = PR_MATVEC_ACCUM };
    enc_trunk_matvec(b, m->mtp_trunk_buf, w->up_proj, m->latent_norm_buf, &mup, m->mtp_x_buf);
    pr_batch_barrier(b);

    /* Final MTP RMSNorm + reuse main model's lm_head! */
    pr_enc_rmsnorm_bf16(b, m->mtp_x_buf, m->mtp_trunk_buf, w->norm_out, &rn_d, m->x_norm_buf);
    pr_batch_barrier(b);
    PrBf16MatvecArgs mlm = { .M = m->hdr.vocab_size, .K = D, .mode = PR_MATVEC_PLAIN };
    enc_trunk_matvec(b, m->trunk_buf, m->mat_lm_head, m->x_norm_buf, &mlm, m->mtp_logits_buf);

    bool ok = pr_batch_commit(b, true, NULL);
    pr_cache_release_layer(m->mtp_cache, &acq);
    if (!ok) return false;

    m->mtp_pos++;
    pr_cache_on_token_done(m->mtp_cache);

    const float *logits = (const float *)pr_metal_buf_contents(m->mtp_logits_buf);
    uint32_t best = 0;
    float best_v = logits[0];
    for (uint32_t v = 1; v < m->hdr.vocab_size; v++) {
        if (logits[v] > best_v) { best_v = logits[v]; best = v; }
    }
    *out_next_tok = best;
    return true;
}

uint32_t pr_model_mtp_draft(PrModel *m, uint32_t cur_tok, uint32_t depth, uint32_t eos_id,
                            uint32_t *out_draft, double *out_draft_ms) {
    if (out_draft_ms) *out_draft_ms = 0.0;
    if (!m || !m->has_mtp || !out_draft || depth == 0) return 0;
    if (depth > PR_MTP_MAX_DEPTH) depth = PR_MTP_MAX_DEPTH;
    if (m->mtp_pos + depth > m->max_seq_len) {
        depth = (m->mtp_pos < m->max_seq_len) ? (m->max_seq_len - m->mtp_pos) : 0u;
    }
    if (depth == 0) return 0;

    double t0 = now_ms();
    m->mtp_pos_before_draft = m->mtp_pos;
    uint32_t tok = cur_tok;
    uint32_t produced = 0;
    for (uint32_t d = 0; d < depth; d++) {
        PrMetalBuf *h_in = (d == 0) ? m->mtp_h_last : m->mtp_x_buf;
        uint32_t next_tok = 0;
        if (!mtp_step_one(m, h_in, tok, &next_tok)) break;
        if (next_tok == eos_id || next_tok >= m->hdr.vocab_size) break;
        out_draft[produced++] = next_tok;
        tok = next_tok;
    }
    if (out_draft_ms) *out_draft_ms = now_ms() - t0;
    return produced;
}

void pr_model_mtp_after_verify(PrModel *m, uint32_t dlen, uint32_t keep_n) {
    if (!m || !m->has_mtp) return;
    uint32_t keep_mtp = (keep_n < dlen) ? keep_n : dlen;
    m->mtp_pos = m->mtp_pos_before_draft + keep_mtp;
}

bool pr_sample_verify_step(const float *logits, uint32_t vocab_size, uint32_t draft_tok,
                           float temperature, float top_p, float min_p,
                           uint64_t *rng_state, uint32_t *out_tok) {
    if (!logits || vocab_size == 0 || !out_tok) return false;
    uint32_t best_id = 0, keep = 0;
    double cum = 0.0;
    ProbIdx *cands = build_filtered_probs(logits, vocab_size, temperature, top_p, min_p,
                                          &best_id, &keep, &cum);
    if (!cands) {
        *out_tok = best_id;
        return best_id == draft_tok;
    }

    /* Find normalized target probability p(draft_tok) in truncated distribution */
    double p_draft = 0.0;
    for (uint32_t i = 0; i < keep; i++) {
        if (cands[i].id == draft_tok) { p_draft = (double)cands[i].prob / cum; break; }
    }

    double u = (double)(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    if (u < p_draft) {
        free(cands);
        *out_tok = draft_tok;
        return true;
    }

    /* Exact residual distribution: p'(v) proportional to p(v) for v != draft_tok */
    double rem_sum = cum * (1.0 - p_draft);
    if (rem_sum <= 1e-12) {
        uint32_t chosen = cands[0].id;
        free(cands);
        *out_tok = chosen;
        return chosen == draft_tok;
    }
    double u2 = (double)(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0) * rem_sum;
    double acc = 0.0;
    uint32_t chosen = cands[0].id;
    for (uint32_t i = 0; i < keep; i++) {
        if (cands[i].id == draft_tok) continue;
        chosen = cands[i].id;
        acc += (double)cands[i].prob;
        if (acc >= u2) break;
    }
    free(cands);
    *out_tok = chosen;
    return false;
}

uint32_t pr_model_vocab_size(const PrModel *m) { return m ? m->hdr.vocab_size : 0; }
uint32_t pr_model_pos(const PrModel *m) { return m ? m->pos : 0; }
uint32_t pr_model_max_seq(const PrModel *m) { return m ? m->max_seq_len : 0; }
bool     pr_model_has_logits(const PrModel *m) { return m ? m->has_logits : false; }
const float *pr_model_logits_ptr(const PrModel *m) {
    return (m && m->logits_buf) ? (const float *)pr_metal_buf_contents(m->logits_buf) : NULL;
}
