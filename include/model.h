#ifndef POISSON_ROUGE_MODEL_H
#define POISSON_ROUGE_MODEL_H

#include <stdbool.h>
#include <stdint.h>

#include "cache.h"
#include "model_format.h"

typedef struct {
    const char        *model_dir;        /* Contains trunk.bin, tok_embeddings.bin, experts.bin */
    const char        *metallib_path;    /* Path to nemochonk_kernels.metallib */
    uint32_t           max_seq_len;      /* SparseMQA KV cache capacity (e.g. 4096..131072) */
    uint32_t           cache_chunks;     /* Initial Tier 2 chunks (each = 255 MiB = 80 experts) */
    uint32_t           cache_max_chunks;
    uint32_t           cache_min_chunks;
    PrCacheBackendKind cache_backend;    /* PR_BACKEND_PATH_A (default) or PR_BACKEND_PATH_B */
    PrShrinkMode       shrink_mode;
    bool               enable_pressure_hook;
    bool               allow_missing_experts; /* For lightweight smoke tests with fewer experts */
    bool               disable_mtp;           /* Skip loading optional mtp_trunk.bin / mtp_experts.bin */
    const char        *profile_path;          /* Optional warm-start expert frequency profile */
    const char        *prefix_cache_dir;      /* Optional on-disk content-addressed prefix state cache */
} PrModelConfig;

typedef struct {
    double total_ms;
    double embed_pread_ms;
    double router_ms;
    double overlap_block_ms;
    double lm_head_ms;
    uint64_t expert_hits;
    uint64_t expert_misses;
    uint32_t live_cache_chunks;
} PrStepTelemetry;

typedef struct PrModel PrModel;

PrModel *pr_model_load(const PrModelConfig *cfg);
void     pr_model_destroy(PrModel *m);
void     pr_model_reset_state(PrModel *m);

/* Run one decode token through all 44 blocks -> writes FP32 logits[vocab_size]. */
bool pr_model_forward_token(
    PrModel         *m,
    uint32_t         token_id,
    float           *out_logits, /* Optional; if NULL, logits stay in model buffer */
    PrStepTelemetry *out_tel
);

/* Optional per-chunk progress & cancellation callback for pr_model_prefill_ex().
 * Return true to continue, false to abort cleanly between outer chunks. */
typedef bool (*PrPrefillProgressFn)(
    uint32_t done_tokens,
    uint32_t total_tokens,
    double   chunk_ms,
    void    *user_ctx
);

/* Prefill a sequence of prompt tokens with Tier 3 ring isolation:
 *   - Expert misses stream through the dedicated prefill ring (0 Tier 2 decode evictions!)
 *   - Skips 262K-row lm_head on intermediate tokens 0..n_tokens-2, computing logits only on the last token. */
bool pr_model_prefill(
    PrModel         *m,
    const uint32_t  *token_ids,
    uint32_t         n_tokens,
    float           *out_logits, /* Optional; logits for last token */
    PrStepTelemetry *out_tel     /* Accumulated telemetry over all prompt tokens */
);

bool pr_model_prefill_ex(
    PrModel            *m,
    const uint32_t     *token_ids,
    uint32_t            n_tokens,
    float              *out_logits,
    PrStepTelemetry    *out_tel,
    PrPrefillProgressFn progress_fn,
    void               *progress_ctx,
    uint32_t           *out_done /* Optional; tokens committed before completion or cancel */
);

/* Multimodal prefill: identical to pr_model_prefill_ex, except each occurrence of
 * token ID 10 ([IMG]) consumes the next [dim] FP32 embedding from img_embs instead
 * of reading tok_embeddings[10] from disk. */
bool pr_model_prefill_with_images(
    PrModel            *m,
    const uint32_t     *token_ids,
    uint32_t            n_tokens,
    const float        *img_embs,
    uint32_t            n_img_embs,
    float              *out_logits,
    PrStepTelemetry    *out_tel,
    PrPrefillProgressFn progress_fn,
    void               *progress_ctx,
    uint32_t           *out_done
);

/* Warm-start frequency profile helpers */
bool     pr_model_save_profile(const PrModel *m, const char *path);
uint32_t pr_model_preloaded_experts(const PrModel *m);
void     pr_model_get_cache_stats(const PrModel *m, PrCacheStats *out);

/* Multi-turn prefix state cache (in-RAM + optional content-addressed on-disk `.prstate`):
 *   - `pr_model_restore_prefix_if_match` picks the LONGEST matching prefix across RAM & Disk
 *     (strictly shorter than `n_tokens` so at least the final token runs lm_head) and restores
 *     GDP + SparseMQA KV states in ~0.2 ms (RAM) or ~20 ms (NVMe).
 *   - `pr_model_save_prefix_snapshot` saves current state in RAM (and optionally to disk).
 *   - `pr_model_prefill_smart` combines longest-prefix restore + automatic boundary checkpointing
 *     (e.g., before first `[INST]` when >= 512 tokens, and at prompt end when delta >= 1024). */
bool     pr_model_save_prefix_snapshot(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens, bool persist_disk);
uint32_t pr_model_restore_prefix_if_match(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens);
bool     pr_model_prefill_smart(PrModel *m, const uint32_t *token_ids, uint32_t n_tokens,
                                bool allow_save, uint32_t *out_skipped);

/* Explicit named state checkpoints (.prckpt):
 *   Saves/restores full GDP + conv + SparseMQA FP16 KV + final logits + token history,
 *   enabling exact branching/rewind and immediate generation after restore. */
bool     pr_model_checkpoint_save(PrModel *m, const char *path,
                                  const uint32_t *token_ids, uint32_t n_tokens);
bool     pr_model_checkpoint_load(PrModel *m, const char *path,
                                  uint32_t *out_tokens, uint32_t max_tokens,
                                  uint32_t *out_n_tokens);

/* NoPE SparseMQA dynamic KV memory primitives (M8):
 *   - `pr_model_kv_evict_range`: physically compacts out KV slots [start, end) across all 8
 *     SparseMQA layers without re-prefilling (reclaims KV capacity; GDP state unchanged).
 *   - `pr_model_kv_save_slice` / `pr_model_kv_mount_slice`: capture and dynamically mount
 *     pre-encoded FP16 SparseMQA KV slices (.prkv, 10 KiB/tok) without running 95B prefill. */
bool     pr_model_kv_evict_range(PrModel *m, uint32_t start, uint32_t end);
bool     pr_model_kv_save_slice(const PrModel *m, uint32_t start, uint32_t end, const char *path);
bool     pr_model_kv_mount_slice(PrModel *m, const char *path, uint32_t *out_mounted);

/* Prompt-lookup speculative decoding (inspired by Lunelette):
 *   - `pr_model_verify_batch` runs B <= PR_VERIFY_MAX_BATCH tokens in one micro-batch
 *     (reading trunk + lm_head ONCE via register-tiled GEMV) and snapshots per-step GDP states.
 *   - `pr_model_verify_logits_ptr(m, i)` returns FP32 logits after token i (0 <= i < B).
 *   - `pr_model_rollback_verify(m, B, keep_n)` rewinds GDP + SparseMQA KV to exact state after keep_n tokens! */
#define PR_VERIFY_MAX_BATCH 5u

bool         pr_model_verify_batch(PrModel *m, const uint32_t *token_ids, uint32_t B,
                                   PrStepTelemetry *out_tel);
const float *pr_model_verify_logits_ptr(const PrModel *m, uint32_t idx);
void         pr_model_rollback_verify(PrModel *m, uint32_t batch_len, uint32_t keep_n);

/* Native 1-layer depth-3 Multi-Token Prediction (MTP) speculative drafter:
 *   Loaded automatically when optional `mtp_trunk.bin` + `mtp_experts.bin` exist in model_dir.
 *   Reuses existing SparseMQA + Shortcut-MoE Metal 4 kernels and main model's lm_head. */
#define PR_MTP_MAX_DEPTH 3u

bool     pr_model_has_mtp(const PrModel *m);
uint32_t pr_model_mtp_draft(PrModel *m, uint32_t cur_tok, uint32_t depth, uint32_t eos_id,
                            uint32_t *out_draft, double *out_draft_ms);
void     pr_model_mtp_after_verify(PrModel *m, uint32_t dlen, uint32_t keep_n);

/* Recommended NemoChonk sampler: temperature=1.0, top_p=1.0, min_p=0.005 (temp<=0 => greedy) */
uint32_t pr_sample_min_p(
    const float *logits,
    uint32_t     vocab_size,
    float        temperature,
    float        top_p,
    float        min_p,
    uint64_t    *rng_state
);

/* Exact speculative verification step for deterministic draft token `draft_tok`:
 *   - temp <= 0: greedy match (returns true iff argmax == draft_tok).
 *   - temp > 0:  exact rejection sampling (accepts with p(draft_tok); on reject samples from exact
 *                residual distribution p(v) / (1 - p(draft_tok)) for v != draft_tok). */
bool pr_sample_verify_step(
    const float *logits,
    uint32_t     vocab_size,
    uint32_t     draft_tok,
    float        temperature,
    float        top_p,
    float        min_p,
    uint64_t    *rng_state,
    uint32_t    *out_tok
);

uint32_t pr_model_vocab_size(const PrModel *m);
uint32_t pr_model_pos(const PrModel *m);
uint32_t pr_model_max_seq(const PrModel *m);
bool     pr_model_has_logits(const PrModel *m);
const float *pr_model_logits_ptr(const PrModel *m);

#endif /* POISSON_ROUGE_MODEL_H */
