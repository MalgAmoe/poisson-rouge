#ifndef POISSON_ROUGE_MODEL_FORMAT_H
#define POISSON_ROUGE_MODEL_FORMAT_H

/*
 * Poisson Rouge On-Disk Weight Format (v1)
 *
 * Three files produced offline by tools/repack.py from official HF safetensors:
 *   1. trunk.bin          : PrTrunkHeader + PrTensorEntry[n_tensors] + 64B-aligned payloads
 *                           (~7.95 GiB in BF16 without tok_embeddings; ~4.0 GiB in MXFP8)
 *   2. tok_embeddings.bin : PrEmbedHeader (padded to 16 KiB) + BF16 [262144, 3072] (1.500 GiB)
 *                           Read on demand during decode via 6 KiB pread(fd, ..., 16384 + tok * 6144)
 *   3. experts.bin        : Raw contiguous flat file (no header, 0 bytes padding!)
 *                           14,336 experts x 3,342,336 B = 47,915,728,896 B (44.625 GiB)
 *                           Offset = (moe_layer_idx * 512 + expert_id) * PR_EXPERT_BYTES
 *                           Internal layout: [w1 | w1_scale | w2 | w2_scale] (PR_EXPERT_OFF_*)
 */

#include <stdint.h>
#include "shared_types.h"

#define PR_TRUNK_MAGIC        0x4B545250u /* "PRTK" */
#define PR_EMBED_MAGIC        0x4D455250u /* "PREM" */
#define PR_EXPERTS_Q_MAGIC    0x51584550u /* "PEXQ" (sub-4-bit experts file / pilot) */
#define PR_FORMAT_VERSION     1u

/* Optional sub-4-bit experts file header (padded to PR_PAGE_16K on disk for 16K-aligned MTLIO!) */
typedef struct {
    uint32_t magic;            /* PR_EXPERTS_Q_MAGIC */
    uint32_t version;          /* 1 */
    uint32_t w1_fmt;           /* PR_EXP_MAT_Q3 (1) or PR_EXP_MAT_Q2 (2) */
    uint32_t w2_fmt;           /* PR_EXP_MAT_Q3 (1) or PR_EXP_MAT_Q2 (2) */
    uint32_t expert_bytes;     /* 2752512 (A), 2359296 (B), or 1966080 (C) */
    uint32_t slots_per_chunk;  /* 96 (A), 112 (B), or 136 (C) */
    uint32_t layer_mask;       /* Bitmask of which MoE layers (0..27) are stored */
    uint32_t n_layers;         /* Number of stored MoE layers */
    int8_t   layer_to_slot[28];/* Maps moe_idx (0..27) -> compact layer slot in file, or -1 */
    uint32_t _pad;
} PrExpertsQHeader;

_Static_assert(sizeof(PrExpertsQHeader) == 64, "PrExpertsQHeader must be 64 bytes");
#define PR_TRUNK_NAME_MAX     80u
#define PR_NUM_BLOCKS         44u         /* Distinct layers.<idx> blocks in checkpoint */

typedef enum {
    PR_DTYPE_F32     = 0,
    PR_DTYPE_BF16    = 1,
    PR_DTYPE_F16     = 2,
    PR_DTYPE_U8           = 3,
    PR_DTYPE_FP8_E4M3     = 4,
    PR_DTYPE_FP4_E2M1     = 5, /* Block-32 E2M1 + UE8M0 scale (4.25 bpw) */
    PR_DTYPE_FP4_E2M1_F16 = 6, /* Block-32 E2M1 + FP16 scale  (4.50 bpw) */
} PrDtype;

typedef enum {
    PR_BLOCK_GDP_ONLY       = 0, /* Standalone GDP (M): 12 blocks */
    PR_BLOCK_DENSE_ONLY     = 1, /* Standalone Dense MLP (-): 4 blocks */
    PR_BLOCK_GDP_MOE        = 2, /* Paired GDP + Shortcut MoE (ME): 20 blocks */
    PR_BLOCK_SPARSE_MQA_MOE = 3, /* Paired SparseMQA + Shortcut MoE (*E): 8 blocks */
} PrBlockKind;

typedef struct {
    uint32_t magic;            /* PR_TRUNK_MAGIC */
    uint32_t version;          /* PR_FORMAT_VERSION */
    uint32_t n_tensors;        /* Number of PrTensorEntry records immediately following */
    uint32_t dim;              /* 3072 */
    uint32_t vocab_size;       /* 262144 */
    uint32_t n_sublayers;      /* 72 */
    uint32_t n_blocks;         /* 44 */
    uint32_t n_moe_layers;     /* 28 */
    uint32_t num_experts;      /* 512 */
    uint32_t top_k;            /* 10 */
    uint32_t expert_latent_dim;/* 768 */
    uint32_t expert_hidden_dim;/* 4096 */
    uint32_t expert_stride;    /* PR_EXPERT_BYTES (3,342,336) */
    uint32_t trunk_quant_mode; /* 0 = official BF16, 1 = official MXFP8 */
    uint64_t payload_offset;   /* Byte offset where tensor data begins (16 KiB aligned) */
    uint64_t payload_bytes;    /* Total bytes of tensor payloads */
    char     hybrid_pattern[80]; /* Null-terminated 72-char hybrid_layer_pattern */
} PrTrunkHeader;

PR_STATIC_ASSERT(sizeof(PrTrunkHeader) == 152, "PrTrunkHeader packed size");

typedef struct {
    char     name[PR_TRUNK_NAME_MAX]; /* Exact checkpoint tensor key, null-terminated */
    uint32_t dtype;                   /* PrDtype */
    uint32_t ndim;                    /* 1..4 */
    uint32_t shape[4];
    uint64_t offset;                  /* Byte offset relative to start of payload (64B aligned) */
    uint64_t nbytes;
} PrTensorEntry;

PR_STATIC_ASSERT(sizeof(PrTensorEntry) == 120, "PrTensorEntry packed size");

typedef struct {
    uint32_t magic;          /* PR_EMBED_MAGIC */
    uint32_t version;        /* PR_FORMAT_VERSION */
    uint32_t dtype;          /* PR_DTYPE_BF16 */
    uint32_t vocab_size;     /* 262144 */
    uint32_t dim;            /* 3072 */
    uint32_t row_bytes;      /* 6144 (dim * 2) */
    uint64_t data_offset;    /* PR_PAGE_16K (16384) */
} PrEmbedHeader;

PR_STATIC_ASSERT(sizeof(PrEmbedHeader) == 32, "PrEmbedHeader packed size");

/* Exact 44-block table mapping checkpoint `layers.<ckpt_idx>` to block kind & MoE/GDP/MQA ordinal */
typedef struct {
    uint16_t ckpt_layer_idx; /* Index N in checkpoint key `layers.<N>.*` */
    uint8_t  kind;           /* PrBlockKind */
    int8_t   gdp_idx;        /* 0..31 or -1 */
    int8_t   mqa_idx;        /* 0..7  or -1 */
    int8_t   moe_idx;        /* 0..27 or -1 (indexes into experts.bin!) */
    int8_t   dense_idx;      /* 0..3  or -1 */
    uint8_t  _pad;
} PrBlockDesc;

#endif /* POISSON_ROUGE_MODEL_FORMAT_H */
