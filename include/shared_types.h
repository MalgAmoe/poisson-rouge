#ifndef POISSON_ROUGE_SHARED_TYPES_H
#define POISSON_ROUGE_SHARED_TYPES_H

/*
 * Plain C11 / MSL shared layout header.
 * Included directly by .c, .m, and .metal — single source of truth.
 */

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define PR_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#include <stdint.h>
#include <stddef.h>
#define PR_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

/* === NemoChonk-Nano-95B-A7B-Preview verified M0 constants === */
#define PR_NUM_MOE_LAYERS         28u
#define PR_EXPERTS_PER_LAYER      512u
#define PR_TOTAL_EXPERTS          (PR_NUM_MOE_LAYERS * PR_EXPERTS_PER_LAYER) /* 14,336 */
#define PR_ACTIVE_EXPERTS_PER_TOK 10u

/* Exact per-expert byte layout (MXFP4 w1 + w1_scale + w2 + w2_scale) */
#define PR_EXPERT_W1_BYTES        1572864u  /* U8 [4096, 384]  = 1.500 MiB   */
#define PR_EXPERT_W1_SCALE_BYTES  98304u    /* U8 [4096, 24]   = 0.09375 MiB */
#define PR_EXPERT_W2_BYTES        1572864u  /* U8 [768, 2048]  = 1.500 MiB   */
#define PR_EXPERT_W2_SCALE_BYTES  98304u    /* U8 [768, 128]   = 0.09375 MiB */
#define PR_EXPERT_BYTES           3342336u  /* 3.1875 MiB = 204*16KiB = 51*64KiB */

/* Sub-4-bit Lloyd-Max FP16-scale expert matrix byte sizes (all exact multiples of 16 KiB!) */
#define PR_EXP_MAT_MXFP4          0u        /* Native 4.25 bpw: 1,671,168 B (102 x 16 KiB) */
#define PR_EXP_MAT_Q3             1u        /* Lloyd-Max 3.5 bpw: 1,376,256 B (84 x 16 KiB) */
#define PR_EXP_MAT_Q2             2u        /* Lloyd-Max 2.5 bpw:   983,040 B (60 x 16 KiB) */
#define PR_EXP_Q3_W_BYTES         1179648u  /* 4096*24*12 or 768*128*12 (3 x u32/blk) */
#define PR_EXP_Q3_S_BYTES         196608u   /* 4096*24*2  or 768*128*2  (FP16/blk)    */
#define PR_EXP_Q3_MAT_BYTES       1376256u  /* 84 x 16 KiB exact                      */
#define PR_EXP_Q2_W_BYTES         786432u   /* 4096*24*8  or 768*128*8  (2 x u32/blk) */
#define PR_EXP_Q2_S_BYTES         196608u   /* 4096*24*2  or 768*128*2  (FP16/blk)    */
#define PR_EXP_Q2_MAT_BYTES       983040u   /* 60 x 16 KiB exact                      */

#define PR_PAGE_16K               16384u
#define PR_PAGE_64K               65536u
#define PR_PAGE_256K              262144u

#define PR_EXPERT_TILES_16K       (PR_EXPERT_BYTES / PR_PAGE_16K) /* 204 exact */
#define PR_EXPERT_TILES_64K       (PR_EXPERT_BYTES / PR_PAGE_64K) /* 51 exact  */

/* Exact 255.0 MiB chunk = 80 native experts (up to 136 slots for Q2+Q2 2.5 bpw!) */
#define PR_SLOTS_PER_CHUNK        80u
#define PR_MAX_SLOTS_PER_CHUNK    160u
#define PR_CHUNK_BYTES            ((uint64_t)PR_SLOTS_PER_CHUNK * (uint64_t)PR_EXPERT_BYTES) /* 267,386,880 B */
#define PR_MAX_CHUNKS             80u       /* up to ~20 GiB expert cache */

/* Synthetic sentinel placed at head & tail of each expert blob in M1 benchmarks */
#define PR_SYNTH_MAGIC            0x50524558u /* "PREX" */

typedef struct {
    uint32_t magic;
    uint32_t expert_id;
    uint32_t layer_id;
    uint32_t checksum_xor;
} PrSynthHeader;

PR_STATIC_ASSERT(sizeof(PrSynthHeader) == 16, "PrSynthHeader must be 16 bytes");

/* GPU dispatch arguments for Path A (gpuAddress indirection) */
typedef struct {
    uint64_t gpu_addrs[PR_ACTIVE_EXPERTS_PER_TOK];
    uint32_t expert_ids[PR_ACTIVE_EXPERTS_PER_TOK];
    uint32_t num_experts;
    uint32_t expert_bytes;
    uint32_t stride_words; /* sampling stride in uint32_t words for bandwidth sweep */
    uint32_t _pad;
} PrPathADispatchArgs;

PR_STATIC_ASSERT(sizeof(PrPathADispatchArgs) == 136, "PrPathADispatchArgs layout");

/* GPU dispatch arguments for Path B (linear placement sparse addressing) */
typedef struct {
    uint32_t expert_ids[PR_ACTIVE_EXPERTS_PER_TOK];
    uint32_t num_experts;
    uint32_t expert_stride_bytes; /* >= PR_EXPERT_BYTES (e.g. 3342336 for 16K/64K) */
    uint32_t stride_words;
    uint32_t _pad;
} PrPathBDispatchArgs;

PR_STATIC_ASSERT(sizeof(PrPathBDispatchArgs) == 56, "PrPathBDispatchArgs layout");

/* Per-expert verification result written by GPU benchmark kernel */
typedef struct {
    uint32_t magic_ok;
    uint32_t id_ok;
    uint32_t tail_ok;
    uint32_t accum;
} PrVerifyResult;

PR_STATIC_ASSERT(sizeof(PrVerifyResult) == 16, "PrVerifyResult must be 16 bytes");

/* Synthetic mixer compute parameters (Experiment E5 overlap) */
typedef struct {
    uint32_t num_elements;
    uint32_t inner_iters;
} PrMixerArgs;

PR_STATIC_ASSERT(sizeof(PrMixerArgs) == 8, "PrMixerArgs must be 8 bytes");

/* === M2 NemoChonk-Nano Compute Kernel Constants & Dispatch Args === */
#define PR_MODEL_DIM              3072u
#define PR_DENSE_FFN_DIM          12288u
#define PR_EXPERT_LATENT_DIM      768u
#define PR_EXPERT_HIDDEN_DIM      4096u
#define PR_SHARED_HIDDEN_DIM      4096u
#define PR_MXFP4_BLOCK_SIZE       32u
#define PR_WIDE_STREAMS           3u

/* Gated DeltaProduct (GDP, 32 layers) */
#define PR_GDP_N_HEADS            24u
#define PR_GDP_QK_DIM             128u
#define PR_GDP_V_DIM              64u
#define PR_GDP_HOUSEHOLDER_P      3u
#define PR_GDP_CONV_K             4u

/* SparseMQA + DSA Lightning Indexer (8 layers) */
#define PR_MQA_Q_HEADS            16u
#define PR_MQA_KV_HEADS           1u
#define PR_MQA_HEAD_DIM           256u
#define PR_DSA_IDX_HEADS          4u
#define PR_DSA_IDX_DIM            128u
#define PR_DSA_TOPK               2048u

/* Offset of each sub-tensor inside a contiguous 3,342,336-byte expert slab */
#define PR_EXPERT_OFF_W1          0u
#define PR_EXPERT_OFF_W1_SCALE    (PR_EXPERT_OFF_W1 + PR_EXPERT_W1_BYTES)
#define PR_EXPERT_OFF_W2          (PR_EXPERT_OFF_W1_SCALE + PR_EXPERT_W1_SCALE_BYTES)
#define PR_EXPERT_OFF_W2_SCALE    (PR_EXPERT_OFF_W2 + PR_EXPERT_W2_BYTES)

typedef struct {
    uint64_t gpu_addrs[PR_ACTIVE_EXPERTS_PER_TOK];
    float    router_weights[PR_ACTIVE_EXPERTS_PER_TOK];
    uint32_t num_experts;
    uint32_t latent_dim;   /* 768  */
    uint32_t hidden_dim;   /* 4096 */
    float    clamp_scale;  /* 16.0 */
} PrLatentMoeArgs;

PR_STATIC_ASSERT(sizeof(PrLatentMoeArgs) == 136, "PrLatentMoeArgs layout");

typedef struct {
    uint32_t num_experts;  /* 512  */
    uint32_t top_k;        /* 10   */
    float    routed_scale; /* 3.16 */
    uint32_t _pad;
} PrRouterArgs;

typedef struct {
    uint32_t n_heads;      /* 24  */
    uint32_t qk_dim;       /* 128 */
    uint32_t v_dim;        /* 64  */
    uint32_t num_p;        /* 3   */
    float    norm_eps;     /* 1e-5 */
    uint32_t _pad;
} PrGdpStepArgs;

typedef struct {
    uint32_t seq_len;
    uint32_t idx_heads;    /* 4    */
    uint32_t idx_dim;      /* 128  */
    uint32_t top_k;        /* 2048 */
} PrDsaIndexerArgs;

typedef struct {
    uint32_t n_selected;   /* <= 2048 */
    uint32_t q_heads;      /* 16      */
    uint32_t head_dim;     /* 256     */
    float    inv_sqrt_d;   /* 1/16.0  */
} PrSparseMqaArgs;

typedef struct {
    uint32_t dim;          /* 3072 */
    uint32_t num_streams;  /* 3    */
    float    max_forget;   /* 0.1  */
    float    norm_eps;     /* 1e-5 */
} PrWideResArgs;

/* Trunk BF16 matvec (out[M] = W_bf16[M, K] @ x[K]) */
typedef enum {
    PR_MATVEC_PLAIN         = 0,
    PR_MATVEC_ACCUM         = 1, /* out[r] += dot */
    PR_MATVEC_CLAMPED_RELU2 = 2, /* out[r] = (clamp_scale * tanh(relu(dot)/clamp_scale))^2 */
} PrMatvecMode;

typedef struct {
    uint32_t M;           /* output rows */
    uint32_t K;           /* input cols (multiple of 4) */
    uint32_t mode;        /* PrMatvecMode */
    float    clamp_scale; /* 16.0 for PR_MATVEC_CLAMPED_RELU2 */
} PrBf16MatvecArgs;

/* GDP causal conv1d (k=4) + SiLU + optional per-head L2-norm */
typedef struct {
    uint32_t channels;    /* 3072 (q), 9216 (k), or 4608 (v) */
    uint32_t head_dim;    /* 128 for q/k (with l2_norm=1), 64 for v (l2_norm=0) */
    uint32_t apply_l2norm;/* 1 for q/k, 0 for v */
    float    eps;         /* 1e-6 */
} PrGdpConvNormArgs;

/* GDP beta & softplus decay prep */
typedef struct {
    uint32_t n_heads;     /* 24 */
    uint32_t num_p;       /* 3  */
} PrGdpGateDecayArgs;

/* Standalone RMSNorm / LayerNorm with bias */
typedef struct {
    uint32_t dim;
    float    eps;
} PrNormArgs;

/* Exact GPU top-K selection over DSA Lightning Indexer scores */
typedef struct {
    uint32_t seq_len;
    uint32_t top_k;       /* 2048 */
} PrTopkArgs;

/* Append one token's KV & indexer key into SparseMQA caches at slot `pos` */
typedef struct {
    uint32_t pos;
    uint32_t idx_dim;     /* 128 */
    uint32_t kv_dim;      /* 256 */
    uint32_t _pad;
} PrKvAppendArgs;

/* ---------- Batched Prefill Kernel Arguments (B tokens per dispatch) ---------- */

typedef struct {
    uint32_t M;           /* output rows */
    uint32_t K;           /* input cols (multiple of 32 for MXFP8, multiple of 4 for BF16) */
    uint32_t B;           /* batch size (tokens) */
    uint32_t mode;        /* PrMatvecMode */
    float    clamp_scale; /* 16.0 for PR_MATVEC_CLAMPED_RELU2 */
    uint32_t _pad;
} PrMatmulBatchArgs;

typedef struct {
    uint32_t n_heads;     /* 24 */
    uint32_t qk_dim;      /* 128 */
    uint32_t v_dim;       /* 64 */
    uint32_t num_p;       /* 3 */
    uint32_t B;           /* batch size */
    float    norm_eps;    /* 1e-5 */
} PrGdpBatchArgs;

typedef struct {
    uint32_t channels;    /* 3072, 9216, or 4608 */
    uint32_t head_dim;    /* 128 or 64 */
    uint32_t apply_l2norm;/* 0=none, 1=l2norm, 2=l2norm*Dk^-0.5 */
    uint32_t B;           /* batch size */
    float    eps;         /* 1e-6 */
    uint32_t _pad;
} PrGdpConvBatchArgs;

typedef struct {
    uint32_t start_pos;
    uint32_t B;
    uint32_t idx_dim;     /* 128 */
    uint32_t kv_dim;      /* 256 */
} PrKvBatchArgs;

typedef struct {
    uint32_t start_pos;
    uint32_t B;
    uint32_t max_seq;     /* stride between token rows in scores[B, max_seq] */
    uint32_t idx_heads;   /* 4 */
    uint32_t idx_dim;     /* 128 */
    uint32_t top_k;       /* 2048 */
} PrDsaBatchArgs;

typedef struct {
    uint32_t start_pos;
    uint32_t B;
    uint32_t q_heads;     /* 16 */
    uint32_t head_dim;    /* 256 */
    uint32_t top_k;       /* 2048 */
    float    inv_sqrt_d;  /* 1/16.0 */
} PrSparseMqaBatchArgs;

/* Single-expert grouped-token MXFP4 GEMM (reads W1/W2 once per 8 tokens routed to this expert) */
typedef struct {
    uint64_t expert_gpu_addr;
    uint32_t tok_offset;  /* offset in task_tok_ids[] / task_weights[] */
    uint32_t tok_count;   /* number of tokens in this batch routed to this expert */
    uint32_t latent_dim;  /* 768 */
    uint32_t hidden_dim;  /* 4096 */
    float    clamp_scale; /* 16.0 */
    uint32_t _pad;
} PrGroupedMoeArgs;

#endif /* POISSON_ROUGE_SHARED_TYPES_H */
