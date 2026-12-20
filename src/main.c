/*
 * Poisson Rouge — CLI Entrypoint for NemoChonk-Nano-95B-A7B-Preview (M3)
 */

#include <dirent.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static volatile sig_atomic_t g_cancel_gen = 0;

static void on_sigusr1(int sig) {
    (void)sig;
    g_cancel_gen = 1;
}

#include "metal_backend.h"
#include "model.h"
#include "tokenizer.h"

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --model-dir <dir> [options]\n"
            "  --tokens N          Tokens to generate (default: 8)\n"
            "  --chunks C          Initial Tier 2 expert cache chunks (255 MiB each, default: 4)\n"
            "  --max-chunks C      Elastic Tier 2 cache upper bound (auto-grows on Normal OS pressure)\n"
            "  --max-seq N         SparseMQA KV cache length (default: 4096)\n"
            "  --temp T            Sampling temperature (default: 1.0, 0 = greedy)\n"
            "  --min-p P           min_p threshold (default: 0.005)\n"
            "  --seed S            RNG seed (default: 42)\n"
            "  --prompt-ids a,b,c  Comma-separated initial token IDs (default: 1)\n"
            "  --tekken PATH       Path to tekken.json for native C11 text prompt/output\n"
            "  --prompt TEXT       Text prompt (requires --tekken; wraps in [INST]...[/INST])\n"
            "  --system TEXT       Optional system prompt (requires --tekken)\n"
            "  --profile PATH      Load/preload hot expert profile on start & save updated counts on exit\n"
            "  --prefix-cache-dir D Persistent on-disk prefix state cache directory (.prstate)\n"
            "  --spec-draft N      Prompt-lookup speculative draft length 0..4 (default: 4, 0=off)\n"
            "  --verify-features   Run prefill-isolation + prefix-cache + spec-decode + warm-start self-test\n"
            "  --serve-stdio       Run persistent line-oriented token server on stdin/stdout\n"
            "  --metallib PATH     Path to nemochonk_kernels.metallib\n",
            prog);
}

/* Persistent warm stdio protocol for tools/vibe_bridge.py & tools/verify_parity.py:
 *   RESET
 *   GEN <csv_prompt_ids> <max_tokens> <temp> <min_p> <eos_id>
 *     -> emits: TOK <id> ... then DONE <decode_toks> <avg_ms> <hits> <misses>
 *   TOP <csv_prompt_ids> <k>
 *     -> emits: TOPK <id>:<logit> ... (for parity comparison against llama.cpp)
 *   QUIT
 */
/* 3-4-gram prompt-lookup drafter (inspired by Lunelette): scans history backwards for the
 * most recent occurrence of the last 4-gram (or 3-gram) and drafts up to max_draft tokens. */
/* Prompt-lookup n-gram drafter (5->4-gram): requires >=4-token match so a 512-expert MoE
 * only pays multi-token verify fan-out on high-confidence copies (code, identifiers, quotes). */
static uint32_t find_ngram_draft(const uint32_t *hist, uint32_t len, uint32_t eos_id,
                                 uint32_t vocab, uint32_t *draft, uint32_t max_draft) {
    if (!max_draft || len < 5u) return 0;
    for (uint32_t n = 5u; n >= 4u; n--) {
        if (len <= n) continue;
        const uint32_t *needle = hist + (len - n);
        for (uint32_t pos = len - n; pos-- > 0;) {
            if (memcmp(hist + pos, needle, (size_t)n * sizeof(uint32_t)) == 0) {
                uint32_t avail = len - (pos + n);
                uint32_t count = (avail < max_draft) ? avail : max_draft;
                uint32_t out = 0;
                for (uint32_t i = 0; i < count; i++) {
                    uint32_t tok = hist[pos + n + i];
                    if (tok >= vocab || tok == eos_id) break;
                    draft[out++] = tok;
                }
                if (out > 0) return out;
            }
        }
    }
    return 0;
}

static int run_stdio_server(PrModel *m, uint64_t seed, uint32_t spec_draft, uint32_t max_seq) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigusr1;
    sa.sa_flags   = SA_RESTART;
    sigaction(SIGUSR1, &sa, NULL);

    uint32_t vocab = pr_model_vocab_size(m);
    printf("READY vocab=%u\n", vocab);
    fflush(stdout);

    char *line = malloc(4 << 20); /* 4 MiB line buffer for 128K-256K+ token lists */
    if (!line) return 1;

    while (fgets(line, 4 << 20, stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;

        if (strcmp(line, "QUIT") == 0) {
            break;
        } else if (strcmp(line, "RESET") == 0) {
            pr_model_reset_state(m);
            printf("OK\n");
            fflush(stdout);
        } else if (strcmp(line, "STATUS") == 0) {
            PrCacheStats st = {0};
            PrProcMemStats mem = {0};
            pr_model_get_cache_stats(m, &st);
            pr_proc_mem_stats(&mem);
            printf("STATUS pos=%u phys_mib=%.1f pressure=%d hits=%llu misses=%llu\n",
                   pr_model_pos(m),
                   (double)mem.phys_footprint / (1024.0 * 1024.0),
                   (int)pr_os_pressure_level(),
                   (unsigned long long)st.hits, (unsigned long long)st.misses);
            fflush(stdout);
        } else if (strncmp(line, "SCORE ", 6) == 0) {
            /* SCORE <csv_ids> <prefix_len> <out_bin_path>
             *   Runs continuous state from pos=0 (no prefix-cache skip), prefills [0..prefix_len-1],
             *   and dumps exact FP32 full-vocab logits:
             *     - if prefix_len == n_ids: 1 vector (after final token)
             *     - if prefix_len <  n_ids: (n_ids - prefix_len) vectors scoring targets [prefix_len..n_ids-1]
             *   Prints: SCORED <n_vecs> <vocab> <mean_nll_fp64> */
            char *p = line + 6;
            char *sp1 = strchr(p, ' ');
            if (!sp1) { printf("ERR bad_args\n"); fflush(stdout); continue; }
            *sp1 = '\0';
            char *sp2 = strchr(sp1 + 1, ' ');
            if (!sp2) { printf("ERR bad_args\n"); fflush(stdout); continue; }
            *sp2 = '\0';
            uint32_t prefix_len = (uint32_t)strtoul(sp1 + 1, NULL, 10);
            const char *out_path = sp2 + 1;

            uint32_t cap = 4096, n_ids = 0;
            uint32_t *pids = malloc(cap * sizeof(uint32_t));
            char *q = p;
            while (*q) {
                char *end = NULL;
                unsigned long id = strtoul(q, &end, 10);
                if (end == q) break;
                if (n_ids == cap) { cap *= 2; pids = realloc(pids, cap * sizeof(uint32_t)); }
                pids[n_ids++] = (uint32_t)id;
                q = (*end == ',') ? (end + 1) : end;
            }
            if (n_ids == 0 || prefix_len == 0 || prefix_len > n_ids) {
                free(pids);
                printf("ERR bad_prefix_len\n");
                fflush(stdout);
                continue;
            }

            pr_model_reset_state(m);
            bool ok = pr_model_prefill(m, pids, prefix_len, NULL, NULL);
            FILE *fp = ok ? fopen(out_path, "wb") : NULL;
            if (!ok || !fp) {
                if (fp) fclose(fp);
                free(pids);
                printf("ERR score_prefill_or_io\n");
                fflush(stdout);
                continue;
            }

            uint32_t n_vecs = 0;
            double nll_sum = 0.0;
            uint32_t nll_cnt = 0;

            /* Helper macro for exact FP64 max-shifted NLL accumulation */
            #define PR_SCORE_ACCUM_NLL(lptr, tgt_id) do { \
                double _mx = (double)(lptr)[0]; \
                for (uint32_t _v = 1; _v < vocab; _v++) { \
                    double _x = (double)(lptr)[_v]; \
                    if (_x > _mx) _mx = _x; \
                } \
                double _se = 0.0; \
                for (uint32_t _v = 0; _v < vocab; _v++) _se += exp((double)(lptr)[_v] - _mx); \
                double _lse = _mx + log(_se); \
                nll_sum += (_lse - (double)(lptr)[(tgt_id)]); \
                nll_cnt++; \
            } while (0)

            const float *l0 = pr_model_logits_ptr(m);
            ok = (fwrite(l0, sizeof(float), vocab, fp) == vocab);
            n_vecs = 1;
            if (ok && prefix_len < n_ids) {
                PR_SCORE_ACCUM_NLL(l0, pids[prefix_len]);
                /* Score remaining targets pids[prefix_len + 1 .. n_ids - 1] from inputs pids[prefix_len .. n_ids - 2] */
                uint32_t cur = prefix_len;
                uint32_t last_in = n_ids - 1u; /* exclusive */
                while (ok && cur < last_in) {
                    uint32_t B = last_in - cur;
                    if (B > PR_VERIFY_MAX_BATCH) B = PR_VERIFY_MAX_BATCH;
                    ok = pr_model_verify_batch(m, pids + cur, B, NULL);
                    for (uint32_t i = 0; ok && i < B; i++) {
                        const float *vi = pr_model_verify_logits_ptr(m, i);
                        ok = (fwrite(vi, sizeof(float), vocab, fp) == vocab);
                        if (ok) {
                            PR_SCORE_ACCUM_NLL(vi, pids[cur + i + 1u]);
                            n_vecs++;
                        }
                    }
                    cur += B;
                }
            }
            #undef PR_SCORE_ACCUM_NLL

            fclose(fp);
            free(pids);
            if (!ok) {
                printf("ERR score_failed\n");
            } else {
                double mean_nll = nll_cnt ? (nll_sum / (double)nll_cnt) : 0.0;
                printf("SCORED %u %u %.8f\n", n_vecs, vocab, mean_nll);
            }
            fflush(stdout);
        } else if (strncmp(line, "GEN ", 4) == 0 || strncmp(line, "TOP ", 4) == 0) {
            bool is_top = (line[0] == 'T');
            char *p = line + 4;
            char *sp = strchr(p, ' ');
            if (!sp) { printf("ERR bad_args\n"); fflush(stdout); continue; }
            *sp = '\0';
            char *rest = sp + 1;

            /* Parse CSV prompt token IDs */
            uint32_t cap = 4096, n_prompt = 0;
            uint32_t *pids = malloc(cap * sizeof(uint32_t));
            char *q = p;
            while (*q) {
                char *end = NULL;
                unsigned long id = strtoul(q, &end, 10);
                if (end == q) break;
                if (n_prompt == cap) { cap *= 2; pids = realloc(pids, cap * sizeof(uint32_t)); }
                pids[n_prompt++] = (uint32_t)id;
                q = (*end == ',') ? (end + 1) : end;
            }
            if (n_prompt == 0) { free(pids); printf("ERR empty_prompt\n"); fflush(stdout); continue; }

            uint32_t skipped = 0;
            bool ok = pr_model_prefill_smart(m, pids, n_prompt, !is_top, &skipped);
            if (skipped > 0) {
                fprintf(stderr, "[prefix_cache] reused %u/%u prompt tokens (prefilled %u new)\n",
                        skipped, n_prompt, n_prompt - skipped);
            }
            if (!ok) { free(pids); printf("ERR forward_failed\n"); fflush(stdout); continue; }

            const float *logits = pr_model_logits_ptr(m);
            if (is_top) {
                free(pids);
                uint32_t topk = (uint32_t)strtoul(rest, NULL, 10);
                if (topk == 0 || topk > 64) topk = 10;
                uint32_t best_ids[64];
                float best_vals[64];
                for (uint32_t k = 0; k < topk; k++) { best_ids[k] = 0; best_vals[k] = -1e30f; }
                for (uint32_t v = 0; v < vocab; v++) {
                    float val = logits[v];
                    if (val > best_vals[topk - 1]) {
                        uint32_t j = topk - 1;
                        while (j > 0 && val > best_vals[j - 1]) {
                            best_vals[j] = best_vals[j - 1];
                            best_ids[j]  = best_ids[j - 1];
                            j--;
                        }
                        best_vals[j] = val;
                        best_ids[j]  = v;
                    }
                }
                printf("TOPK");
                for (uint32_t k = 0; k < topk; k++) printf(" %u:%.6f", best_ids[k], best_vals[k]);
                printf("\n");
                fflush(stdout);
                continue;
            }

            uint32_t max_toks = 64, eos_id = 2;
            float temp = 1.0f, min_p = 0.005f;
            sscanf(rest, "%u %f %f %u", &max_toks, &temp, &min_p, &eos_id);
            g_cancel_gen = 0;

            /* Keep token history (prompt + generated) for prompt-lookup speculative drafting */
            uint32_t hist_cap = n_prompt + max_toks + 16u;
            uint32_t *hist = realloc(pids, (size_t)hist_cap * sizeof(uint32_t));
            uint32_t hist_len = n_prompt;

            double sum_ms = 0.0;
            uint64_t hits = 0, misses = 0;
            uint32_t generated = 0;
            uint32_t spec_proposed = 0, spec_accepted = 0;

            /* Emit first token directly from prefill logits */
            if (max_toks > 0 && !g_cancel_gen) {
                uint32_t first_tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
                printf("TOK %u\n", first_tok);
                fflush(stdout);
                hist[hist_len++] = first_tok;
                generated++;
                if (first_tok == eos_id) max_toks = generated;
            }

            while (generated < max_toks && !g_cancel_gen) {
                uint32_t cur_tok = hist[hist_len - 1u];
                uint32_t rem = max_toks - generated;
                uint32_t max_d = (spec_draft > 0 && rem > 1u)
                                     ? ((rem - 1u < spec_draft) ? (rem - 1u) : spec_draft)
                                     : 0u;
                if (max_d > PR_VERIFY_MAX_BATCH - 1u) max_d = PR_VERIFY_MAX_BATCH - 1u;
                uint32_t cur_pos = pr_model_pos(m);
                if (cur_pos + 1u + max_d > max_seq) {
                    max_d = (cur_pos + 1u < max_seq) ? (max_seq - cur_pos - 1u) : 0u;
                }

                uint32_t draft[PR_VERIFY_MAX_BATCH];
                uint32_t dlen = (max_d > 0)
                                    ? find_ngram_draft(hist, hist_len, eos_id, vocab, draft, max_d)
                                    : 0u;

                if (dlen > 0) {
                    uint32_t batch[PR_VERIFY_MAX_BATCH];
                    batch[0] = cur_tok;
                    for (uint32_t i = 0; i < dlen; i++) batch[1u + i] = draft[i];
                    uint32_t B = 1u + dlen;

                    PrStepTelemetry tel = {0};
                    if (!pr_model_verify_batch(m, batch, B, &tel)) break;
                    sum_ms += tel.total_ms;
                    hits += tel.expert_hits;
                    misses += tel.expert_misses;
                    spec_proposed += dlen;

                    bool all_acc = true;
                    bool hit_eos = false;
                    for (uint32_t i = 0; i < dlen; i++) {
                        uint32_t chosen = 0;
                        bool acc = pr_sample_verify_step(
                            pr_model_verify_logits_ptr(m, i), vocab, draft[i],
                            temp, 1.0f, min_p, &seed, &chosen);
                        printf("TOK %u\n", chosen);
                        fflush(stdout);
                        hist[hist_len++] = chosen;
                        generated++;
                        if (acc) spec_accepted++;
                        if (chosen == eos_id) {
                            pr_model_rollback_verify(m, B, i + 1u);
                            hit_eos = true;
                            all_acc = false;
                            break;
                        }
                        if (!acc) {
                            pr_model_rollback_verify(m, B, i + 1u);
                            all_acc = false;
                            break;
                        }
                    }
                    if (hit_eos || g_cancel_gen) break;
                    if (all_acc && generated < max_toks) {
                        uint32_t bonus = pr_sample_min_p(
                            pr_model_verify_logits_ptr(m, dlen), vocab, temp, 1.0f, min_p, &seed);
                        printf("TOK %u\n", bonus);
                        fflush(stdout);
                        hist[hist_len++] = bonus;
                        generated++;
                        if (bonus == eos_id) break;
                    }
                } else {
                    PrStepTelemetry tel = {0};
                    if (!pr_model_forward_token(m, cur_tok, NULL, &tel)) break;
                    sum_ms += tel.total_ms;
                    hits += tel.expert_hits;
                    misses += tel.expert_misses;
                    logits = pr_model_logits_ptr(m);
                    uint32_t next_tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
                    printf("TOK %u\n", next_tok);
                    fflush(stdout);
                    hist[hist_len++] = next_tok;
                    generated++;
                    if (next_tok == eos_id) break;
                }
            }
            if (g_cancel_gen) {
                fprintf(stderr, "[stdio] generation cancelled via SIGUSR1 after %u tokens\n", generated);
            }
            if (spec_proposed > 0) {
                fprintf(stderr, "[spec_decode] accepted %u/%u draft tokens (%.1f%%)\n",
                        spec_accepted, spec_proposed, 100.0 * (double)spec_accepted / (double)spec_proposed);
            }
            free(hist);
            double avg = (generated > 1) ? (sum_ms / (double)(generated - 1)) : 0.0;
            printf("DONE %u %.2f %llu %llu\n", generated, avg,
                   (unsigned long long)hits, (unsigned long long)misses);
            fflush(stdout);
        } else {
            printf("ERR unknown_cmd\n");
            fflush(stdout);
        }
    }

    free(line);
    return 0;
}

static int run_feature_verification(const PrModelConfig *base_cfg, PrModel *m) {
    printf("\n=== Verifying Prefill Isolation & Warm-Start Cache Profile ===\n");
    const uint32_t vocab = pr_model_vocab_size(m);
    uint32_t seq[4] = {1, 7 % vocab, 42 % vocab, 99 % vocab};

    /* 1. Reference: 4 tokens via standard decode path (captures logits at ALL 4 positions!) */
    float *ref_all = malloc(4u * (size_t)vocab * sizeof(float));
    if (!ref_all) return 1;
    pr_model_reset_state(m);
    for (uint32_t i = 0; i < 4; i++) {
        if (!pr_model_forward_token(m, seq[i], NULL, NULL)) { free(ref_all); return 1; }
        memcpy(ref_all + (size_t)i * vocab, pr_model_logits_ptr(m), (size_t)vocab * sizeof(float));
    }
    const float *ref_logits = ref_all + 3u * (size_t)vocab;

    /* 2. Prefill isolation: Tier 2 already has warm experts; run pr_model_prefill */
    PrCacheStats st_before, st_after;
    pr_model_get_cache_stats(m, &st_before);
    pr_model_reset_state(m);
    PrStepTelemetry ptel = {0};
    if (!pr_model_prefill(m, seq, 4, NULL, &ptel)) { free(ref_all); return 1; }
    pr_model_get_cache_stats(m, &st_after);

    const float *got_logits = pr_model_logits_ptr(m);
    double max_diff = 0.0;
    for (uint32_t v = 0; v < vocab; v++) {
        double d = fabs((double)got_logits[v] - (double)ref_logits[v]);
        if (d > max_diff) max_diff = d;
    }
    uint64_t prefill_evictions = st_after.evictions - st_before.evictions;
    printf("  [Prefill Parity]   max_logit_diff=%.3e | prefill_4tok=%.1f ms | Tier-2 evictions=%llu\n",
           max_diff, ptel.total_ms, (unsigned long long)prefill_evictions);
    if (max_diff > 1e-4 || prefill_evictions != 0) {
        free(ref_all);
        fprintf(stderr, "  [FAIL] Prefill parity/isolation check failed!\n");
        return 1;
    }

    /* 3a. Per-position speculative verify logits parity + cold Tier-2 cache warming check */
    {
        PrModelConfig cold_cfg = *base_cfg;
        cold_cfg.profile_path = NULL;
        cold_cfg.prefix_cache_dir = NULL;
        cold_cfg.enable_pressure_hook = false;
        PrModel *mc = pr_model_load(&cold_cfg);
        if (!mc) { free(ref_all); return 1; }
        PrStepTelemetry t1 = {0}, t2 = {0};
        bool ok1 = pr_model_verify_batch(mc, seq, 4, &t1);
        double pos_max_diff = 0.0;
        if (ok1) {
            for (uint32_t i = 0; i < 4; i++) {
                const float *vl = pr_model_verify_logits_ptr(mc, i);
                const float *rl = ref_all + (size_t)i * vocab;
                for (uint32_t v = 0; v < vocab; v++) {
                    double d = fabs((double)vl[v] - (double)rl[v]);
                    if (d > pos_max_diff) pos_max_diff = d;
                }
            }
            /* Run a second cold-started verify batch: must hit Tier-2 experts admitted by batch 1! */
            pr_model_reset_state(mc);
            ok1 = pr_model_verify_batch(mc, seq, 4, &t2);
        }
        pr_model_destroy(mc);
        printf("  [Spec Per-Pos]     all_4_pos_max_diff=%.3e | cold_warmed_hits=%llu/%llu\n",
               pos_max_diff, (unsigned long long)t2.expert_hits,
               (unsigned long long)(t2.expert_hits + t2.expert_misses));
        if (!ok1 || pos_max_diff > 1e-4 || t2.expert_hits == 0) {
            free(ref_all);
            fprintf(stderr, "  [FAIL] Speculative per-position parity or cold Tier-2 admission failed!\n");
            return 1;
        }
    }

    /* 3b. Speculative verify + exact GDP/KV rollback parity test */
    pr_model_reset_state(m);
    if (!pr_model_forward_token(m, seq[0], NULL, NULL)) { free(ref_all); return 1; }
    /* Feed [seq[1], seq[2], WRONG_TOK, WRONG_TOK2], rollback to keep_n=2 (seq[1], seq[2]),
     * then feed seq[3] and verify logits match ref_logits (exact 4-token sequence)! */
    uint32_t vbatch[4] = { seq[1], seq[2], (seq[3] + 5u) % vocab, (seq[3] + 9u) % vocab };
    bool vb_ok = pr_model_verify_batch(m, vbatch, 4, NULL);
    if (vb_ok) {
        pr_model_rollback_verify(m, 4, 2); /* Keep only seq[1], seq[2]; discard wrong tokens! */
        vb_ok = pr_model_forward_token(m, seq[3], NULL, NULL);
    }
    double spec_diff = 0.0;
    if (vb_ok) {
        const float *sp_logits = pr_model_logits_ptr(m);
        for (uint32_t v = 0; v < vocab; v++) {
            double d = fabs((double)sp_logits[v] - (double)ref_logits[v]);
            if (d > spec_diff) spec_diff = d;
        }
    }
    printf("  [Spec Rollback]    pos=%u (expect 4) | max_logit_diff=%.3e\n", pr_model_pos(m), spec_diff);
    if (!vb_ok || pr_model_pos(m) != 4 || spec_diff > 1e-4) {
        free(ref_all);
        fprintf(stderr, "  [FAIL] Speculative verify/rollback parity check failed!\n");
        return 1;
    }

    /* 3c. On-disk prefix state cache: save 2-token prefix -> fresh PrModel -> restore -> finish 2 tokens -> exact parity! */
    const char *tmp_pcdir = "/tmp/pr_verify_prefix_cache";
    PrModelConfig pc_cfg = *base_cfg;
    pc_cfg.profile_path = NULL;
    pc_cfg.prefix_cache_dir = tmp_pcdir;
    pc_cfg.enable_pressure_hook = false;
    PrModel *mp1 = pr_model_load(&pc_cfg);
    if (!mp1) { free(ref_all); return 1; }
    bool p1_ok = pr_model_prefill(mp1, seq, 2, NULL, NULL) &&
                 pr_model_save_prefix_snapshot(mp1, seq, 2, true);
    pr_model_destroy(mp1);
    if (!p1_ok) { free(ref_all); fprintf(stderr, "  [FAIL] prefix disk save failed\n"); return 1; }

    PrModel *mp2 = pr_model_load(&pc_cfg);
    if (!mp2) { free(ref_all); return 1; }
    uint32_t skipped = 0;
    bool p2_ok = pr_model_prefill_smart(mp2, seq, 4, false, &skipped);
    double pc_diff = 0.0;
    if (p2_ok) {
        const float *pc_logits = pr_model_logits_ptr(mp2);
        for (uint32_t v = 0; v < vocab; v++) {
            double d = fabs((double)pc_logits[v] - (double)ref_logits[v]);
            if (d > pc_diff) pc_diff = d;
        }
    }
    pr_model_destroy(mp2);
    free(ref_all);
    /* Clean up temporary .prstate files & directory */
    DIR *dp = opendir(tmp_pcdir);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char fpath[512];
            snprintf(fpath, sizeof(fpath), "%s/%s", tmp_pcdir, de->d_name);
            remove(fpath);
        }
        closedir(dp);
        rmdir(tmp_pcdir);
    }
    printf("  [Disk PrefixCache] skipped=%u/4 tokens | max_logit_diff=%.3e\n", skipped, pc_diff);
    if (!p2_ok || skipped != 2 || pc_diff > 1e-4) {
        fprintf(stderr, "  [FAIL] On-disk prefix state restore parity check failed!\n");
        return 1;
    }

    /* 4. Warm-start profile: save -> load into fresh PrModel -> verify preload & cache hits */
    const char *tmp_prof = "/tmp/pr_verify_profile.bin";
    if (!pr_model_save_profile(m, tmp_prof)) {
        fprintf(stderr, "  [FAIL] pr_model_save_profile failed\n");
        return 1;
    }
    PrModelConfig warm_cfg = *base_cfg;
    warm_cfg.profile_path = tmp_prof;
    warm_cfg.enable_pressure_hook = false;
    PrModel *m2 = pr_model_load(&warm_cfg);
    if (!m2) {
        fprintf(stderr, "  [FAIL] warm-start pr_model_load failed\n");
        return 1;
    }
    uint32_t preloaded = pr_model_preloaded_experts(m2);
    PrStepTelemetry wtel = {0};
    if (!pr_model_forward_token(m2, seq[0], NULL, &wtel)) {
        pr_model_destroy(m2);
        return 1;
    }
    printf("  [Warm Profile]     preloaded=%u experts | 1st-token hits=%llu / %llu (%.1f%%)\n",
           preloaded, (unsigned long long)wtel.expert_hits,
           (unsigned long long)(wtel.expert_hits + wtel.expert_misses),
           (wtel.expert_hits + wtel.expert_misses) > 0
               ? 100.0 * (double)wtel.expert_hits / (double)(wtel.expert_hits + wtel.expert_misses)
               : 0.0);
    pr_model_destroy(m2);
    remove(tmp_prof);
    if (preloaded == 0 || wtel.expert_hits == 0) {
        fprintf(stderr, "  [FAIL] Warm-start preload did not produce cache hits!\n");
        return 1;
    }
    printf("  [PASS] Prefill isolation + warm-start cache profile verified!\n");
    return 0;
}

int main(int argc, char **argv) {
    const char *model_dir = NULL;
    const char *metallib  = "build/nemochonk_kernels.metallib";
    const char *prompt_s  = "1";
    const char *tekken_p  = NULL;
    const char *prompt_tx = NULL;
    const char *system_tx = NULL;
    const char *profile_p = NULL;
    const char *prefix_dir = NULL;
    const char *experts_q_p = NULL;
    uint32_t    experts_q_mask = 0;
    uint32_t    n_tokens  = 8;
    uint32_t    chunks    = 4;
    uint32_t    max_chunks = 0;
    uint32_t    max_seq   = 4096;
    uint32_t    spec_draft = 4;
    float       temp      = 1.0f;
    float       min_p     = 0.005f;
    uint64_t    seed      = 42;
    bool        serve_stdio = false;
    bool        verify_features = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) metallib = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) n_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) chunks = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-chunks") == 0 && i + 1 < argc) max_chunks = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--spec-draft") == 0 && i + 1 < argc) spec_draft = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_s = argv[++i];
        else if (strcmp(argv[i], "--tekken") == 0 && i + 1 < argc) tekken_p = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_tx = argv[++i];
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) system_tx = argv[++i];
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc) profile_p = argv[++i];
        else if (strcmp(argv[i], "--prefix-cache-dir") == 0 && i + 1 < argc) prefix_dir = argv[++i];
        else if (strcmp(argv[i], "--experts-q") == 0 && i + 1 < argc) experts_q_p = argv[++i];
        else if (strcmp(argv[i], "--experts-q-mask") == 0 && i + 1 < argc) experts_q_mask = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--verify-features") == 0) verify_features = true;
        else if (strcmp(argv[i], "--serve-stdio") == 0) serve_stdio = true;
        else { usage(argv[0]); return 1; }
    }

    if (!model_dir) {
        usage(argv[0]);
        return 1;
    }

    if (max_chunks < chunks) max_chunks = chunks;
    PrModelConfig cfg = {
        .model_dir             = model_dir,
        .metallib_path         = metallib,
        .max_seq_len           = max_seq,
        .cache_chunks          = chunks,
        .cache_max_chunks      = max_chunks,
        .cache_min_chunks      = 1,
        .cache_backend         = PR_BACKEND_PATH_A,
        .shrink_mode           = PR_SHRINK_HARD_RELEASE,
        .enable_pressure_hook  = true,
        .allow_missing_experts = false,
        .profile_path          = profile_p,
        .prefix_cache_dir      = prefix_dir,
        .experts_q_path        = experts_q_p,
        .experts_q_mask        = experts_q_mask,
    };

    printf("Loading Poisson Rouge model from %s (cache=%u chunks = %.2f GiB)...\n",
           model_dir, chunks, (double)chunks * 255.0 / 1024.0);
    PrModel *m = pr_model_load(&cfg);
    if (!m) return 1;

    if (profile_p && pr_model_preloaded_experts(m) > 0) {
        printf("Warm-start profile '%s': preloaded %u hot experts into Tier 2 cache.\n",
               profile_p, pr_model_preloaded_experts(m));
    }

    if (verify_features) {
        int rc = run_feature_verification(&cfg, m);
        pr_model_destroy(m);
        return rc;
    }

    if (serve_stdio) {
        int rc = run_stdio_server(m, seed, spec_draft, max_seq);
        if (profile_p) pr_model_save_profile(m, profile_p);
        pr_model_destroy(m);
        return rc;
    }

    PrProcMemStats mem;
    if (pr_proc_mem_stats(&mem)) {
        printf("Loaded! vocab=%u | phys_footprint=%.1f MiB | OS pressure=%d\n",
               pr_model_vocab_size(m), (double)mem.phys_footprint / (1024.0 * 1024.0),
               (int)pr_os_pressure_level());
    }

    /* Parse prompt token IDs (or encode text prompt via native C11 tekken.json tokenizer) */
    PrTokenizer *tokzr = NULL;
    uint32_t prompt[4096];
    uint32_t n_prompt = 0;
    if (tekken_p) {
        tokzr = pr_tok_load(tekken_p);
        if (!tokzr) { pr_model_destroy(m); return 1; }
    }
    if (tokzr && prompt_tx) {
        int64_t np = pr_tok_encode_chat_turn(tokzr, system_tx, prompt_tx, prompt, 4096);
        if (np <= 0) { pr_tok_destroy(tokzr); pr_model_destroy(m); return 1; }
        n_prompt = (uint32_t)np;
        printf("Encoded prompt (%u tokens)\n", n_prompt);
    } else {
        const char *p = prompt_s;
        while (*p && n_prompt < 4096) {
            char *end = NULL;
            unsigned long id = strtoul(p, &end, 10);
            if (end == p) break;
            prompt[n_prompt++] = (uint32_t)id;
            p = (*end == ',') ? (end + 1) : end;
        }
        if (n_prompt == 0) { prompt[0] = 1; n_prompt = 1; }
    }

    /* Prefill prompt tokens (isolated Tier 3 ring when n_prompt > 1, skips intermediate lm_head!) */
    uint32_t vocab = pr_model_vocab_size(m);
    double sum_decode_ms = 0.0;
    uint32_t decode_cnt = 0;
    uint64_t dec_hits = 0, dec_misses = 0;
    bool finite_ok = true;

    PrStepTelemetry ptel = {0};
    bool prefill_ok = (n_prompt > 1)
        ? pr_model_prefill(m, prompt, n_prompt, NULL, &ptel)
        : pr_model_forward_token(m, prompt[0], NULL, &ptel);
    if (!prefill_ok) {
        fprintf(stderr, "Prefill failed\n");
        pr_tok_destroy(tokzr);
        pr_model_destroy(m);
        return 1;
    }

    const float *logits = pr_model_logits_ptr(m);
    uint32_t nan_cnt = 0;
    for (uint32_t v = 0; v < vocab; v++) {
        if (!isfinite(logits[v])) nan_cnt++;
    }
    if (nan_cnt > 0) finite_ok = false;

    uint32_t tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
    if (!tokzr) {
        printf("  prefill (%u tok) -> next=%6u | total=%6.1fms (%.1fms/tok, lm=%.1f) | exp=%llu/%llu hit | nan=%u\n",
               n_prompt, tok, ptel.total_ms, ptel.total_ms / (double)n_prompt, ptel.lm_head_ms,
               (unsigned long long)ptel.expert_hits,
               (unsigned long long)(ptel.expert_hits + ptel.expert_misses),
               nan_cnt);
    }

    for (uint32_t step = 0; step < n_tokens; step++) {
        if (tokzr) {
            char piece[256];
            pr_tok_decode(tokzr, &tok, 1, false, piece, sizeof(piece));
            printf("%s", piece);
            fflush(stdout);
            if (tok == pr_tok_eos_id(tokzr)) break;
        }
        if (step + 1 == n_tokens && tokzr) break;

        PrStepTelemetry tel;
        if (!pr_model_forward_token(m, tok, NULL, &tel)) {
            fprintf(stderr, "Forward failed at decode step %u\n", step);
            pr_tok_destroy(tokzr);
            pr_model_destroy(m);
            return 1;
        }

        logits = pr_model_logits_ptr(m);
        nan_cnt = 0;
        for (uint32_t v = 0; v < vocab; v++) {
            if (!isfinite(logits[v])) nan_cnt++;
        }
        if (nan_cnt > 0) finite_ok = false;

        uint32_t next_tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
        if (!tokzr) {
            printf("  step %2u [DEC] tok=%6u -> next=%6u | total=%6.1fms (emb=%.2f rtr=%.1f ovlp=%.1f lm=%.1f) | exp=%llu/%llu hit | nan=%u\n",
                   step, tok, next_tok,
                   tel.total_ms, tel.embed_pread_ms, tel.router_ms, tel.overlap_block_ms, tel.lm_head_ms,
                   (unsigned long long)tel.expert_hits,
                   (unsigned long long)(tel.expert_hits + tel.expert_misses),
                   nan_cnt);
        }

        sum_decode_ms += tel.total_ms;
        dec_hits += tel.expert_hits;
        dec_misses += tel.expert_misses;
        decode_cnt++;
        tok = next_tok;
    }

    if (decode_cnt > 0) {
        double avg = sum_decode_ms / decode_cnt;
        double hit_pct = (dec_hits + dec_misses) > 0
            ? 100.0 * (double)dec_hits / (double)(dec_hits + dec_misses)
            : 0.0;
        PrProcMemStats mem_end = {0};
        pr_proc_mem_stats(&mem_end);
        printf("\nSummary: %u decode tokens | avg=%.1f ms/tok (%.2f tok/s) | cache=%.1f%% (%llu/%llu) | phys=%.0f MiB | pressure=%d | finite=%s\n",
               decode_cnt, avg, 1000.0 / avg, hit_pct,
               (unsigned long long)dec_hits, (unsigned long long)(dec_hits + dec_misses),
               (double)mem_end.phys_footprint / (1024.0 * 1024.0),
               (int)pr_os_pressure_level(),
               finite_ok ? "OK" : "FAIL (NaN/Inf!)");
    }

    if (profile_p) {
        if (pr_model_save_profile(m, profile_p)) {
            printf("Saved expert frequency profile to '%s'.\n", profile_p);
        }
    }

    pr_tok_destroy(tokzr);
    pr_model_destroy(m);
    return finite_ok ? 0 : 1;
}
