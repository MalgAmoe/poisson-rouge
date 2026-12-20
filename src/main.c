/*
 * Poisson Rouge — CLI Entrypoint for NemoChonk-Nano-95B-A7B-Preview (M3)
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_backend.h"
#include "model.h"

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --model-dir <dir> [options]\n"
            "  --tokens N          Tokens to generate (default: 8)\n"
            "  --chunks C          Initial Tier 2 expert cache chunks (255 MiB each, default: 4)\n"
            "  --max-seq N         SparseMQA KV cache length (default: 4096)\n"
            "  --temp T            Sampling temperature (default: 1.0, 0 = greedy)\n"
            "  --min-p P           min_p threshold (default: 0.005)\n"
            "  --seed S            RNG seed (default: 42)\n"
            "  --prompt-ids a,b,c  Comma-separated initial token IDs (default: 1)\n"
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
static int run_stdio_server(PrModel *m, uint64_t seed) {
    uint32_t vocab = pr_model_vocab_size(m);
    printf("READY vocab=%u\n", vocab);
    fflush(stdout);

    char *line = malloc(1 << 20); /* 1 MiB line buffer for long prompt token lists */
    if (!line) return 1;

    while (fgets(line, 1 << 20, stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;

        if (strcmp(line, "QUIT") == 0) {
            break;
        } else if (strcmp(line, "RESET") == 0) {
            pr_model_reset_state(m);
            printf("OK\n");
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

            pr_model_reset_state(m);
            bool ok = true;
            for (uint32_t i = 0; i < n_prompt; i++) {
                if (!pr_model_forward_token(m, pids[i], NULL, NULL)) { ok = false; break; }
            }
            free(pids);
            if (!ok) { printf("ERR forward_failed\n"); fflush(stdout); continue; }

            const float *logits = pr_model_logits_ptr(m);
            if (is_top) {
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

            double sum_ms = 0.0;
            uint64_t hits = 0, misses = 0;
            uint32_t generated = 0;
            for (uint32_t g = 0; g < max_toks; g++) {
                uint32_t next_tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
                printf("TOK %u\n", next_tok);
                fflush(stdout);
                generated++;
                if (next_tok == eos_id) break;
                if (g + 1 < max_toks) {
                    PrStepTelemetry tel;
                    if (!pr_model_forward_token(m, next_tok, NULL, &tel)) break;
                    sum_ms += tel.total_ms;
                    hits += tel.expert_hits;
                    misses += tel.expert_misses;
                    logits = pr_model_logits_ptr(m);
                }
            }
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

int main(int argc, char **argv) {
    const char *model_dir = NULL;
    const char *metallib  = "build/nemochonk_kernels.metallib";
    const char *prompt_s  = "1";
    uint32_t    n_tokens  = 8;
    uint32_t    chunks    = 4;
    uint32_t    max_seq   = 4096;
    float       temp      = 1.0f;
    float       min_p     = 0.005f;
    uint64_t    seed      = 42;
    bool        serve_stdio = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) metallib = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) n_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) chunks = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_s = argv[++i];
        else if (strcmp(argv[i], "--serve-stdio") == 0) serve_stdio = true;
        else { usage(argv[0]); return 1; }
    }

    if (!model_dir) {
        usage(argv[0]);
        return 1;
    }

    PrModelConfig cfg = {
        .model_dir             = model_dir,
        .metallib_path         = metallib,
        .max_seq_len           = max_seq,
        .cache_chunks          = chunks,
        .cache_max_chunks      = chunks,
        .cache_min_chunks      = 1,
        .cache_backend         = PR_BACKEND_PATH_A,
        .shrink_mode           = PR_SHRINK_HARD_RELEASE,
        .enable_pressure_hook  = true,
        .allow_missing_experts = false,
    };

    printf("Loading Poisson Rouge model from %s (cache=%u chunks = %.2f GiB)...\n",
           model_dir, chunks, (double)chunks * 255.0 / 1024.0);
    PrModel *m = pr_model_load(&cfg);
    if (!m) return 1;

    if (serve_stdio) {
        int rc = run_stdio_server(m, seed);
        pr_model_destroy(m);
        return rc;
    }

    PrProcMemStats mem;
    if (pr_proc_mem_stats(&mem)) {
        printf("Loaded! vocab=%u | phys_footprint=%.1f MiB | OS pressure=%d\n",
               pr_model_vocab_size(m), (double)mem.phys_footprint / (1024.0 * 1024.0),
               (int)pr_os_pressure_level());
    }

    /* Parse prompt token IDs */
    uint32_t prompt[256];
    uint32_t n_prompt = 0;
    const char *p = prompt_s;
    while (*p && n_prompt < 256) {
        char *end = NULL;
        unsigned long id = strtoul(p, &end, 10);
        if (end == p) break;
        prompt[n_prompt++] = (uint32_t)id;
        p = (*end == ',') ? (end + 1) : end;
    }
    if (n_prompt == 0) { prompt[0] = 1; n_prompt = 1; }

    uint32_t tok = prompt[0];
    uint32_t vocab = pr_model_vocab_size(m);
    double sum_decode_ms = 0.0;
    uint32_t decode_cnt = 0;
    bool finite_ok = true;

    for (uint32_t step = 0; step < n_prompt + n_tokens; step++) {
        bool is_prompt = (step < n_prompt);
        if (is_prompt) tok = prompt[step];

        PrStepTelemetry tel;
        if (!pr_model_forward_token(m, tok, NULL, &tel)) {
            fprintf(stderr, "Forward failed at step %u\n", step);
            pr_model_destroy(m);
            return 1;
        }

        const float *logits = pr_model_logits_ptr(m);
        uint32_t nan_cnt = 0;
        for (uint32_t v = 0; v < vocab; v++) {
            if (!isfinite(logits[v])) nan_cnt++;
        }
        if (nan_cnt > 0) finite_ok = false;

        uint32_t next_tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
        printf("  step %2u [%s] tok=%6u -> next=%6u | total=%6.1fms (emb=%.2f rtr=%.1f ovlp=%.1f lm=%.1f) | exp=%llu/%llu hit | nan=%u\n",
               step, is_prompt ? "PRM" : "DEC", tok, next_tok,
               tel.total_ms, tel.embed_pread_ms, tel.router_ms, tel.overlap_block_ms, tel.lm_head_ms,
               (unsigned long long)tel.expert_hits,
               (unsigned long long)(tel.expert_hits + tel.expert_misses),
               nan_cnt);

        if (!is_prompt) {
            sum_decode_ms += tel.total_ms;
            decode_cnt++;
        }
        tok = next_tok;
    }

    if (decode_cnt > 0) {
        double avg = sum_decode_ms / decode_cnt;
        printf("\nSummary: %u decode tokens | avg=%.1f ms/tok (%.2f tok/s) | finite=%s\n",
               decode_cnt, avg, 1000.0 / avg, finite_ok ? "OK" : "FAIL (NaN/Inf!)");
    }

    pr_model_destroy(m);
    return finite_ok ? 0 : 1;
}
