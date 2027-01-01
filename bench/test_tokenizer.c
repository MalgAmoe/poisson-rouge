/*
 * Native C11 Tekken (n4-v6) Tokenizer Test & CLI Encoder/Decoder
 */

#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer.h"

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return ((double)mach_absolute_time() * tb.numer / tb.denom) / 1e6;
}

int main(int argc, char **argv) {
    const char *path = (argc >= 2) ? argv[1] : "weights/hf/tekken.json";
    double t0 = now_ms();
    PrTokenizer *tok = pr_tok_load(path);
    double load_ms = now_ms() - t0;
    if (!tok) {
        fprintf(stderr, "Failed to load %s\n", path);
        return 1;
    }

    if (argc >= 3 && strcmp(argv[2], "--encode") == 0 && argc >= 4) {
        uint32_t ids[4096];
        int64_t n = pr_tok_encode(tok, argv[3], strlen(argv[3]), true, false, ids, 4096);
        for (int64_t i = 0; i < n; i++) {
            printf("%u%s", ids[i], (i + 1 < n) ? "," : "\n");
        }
        pr_tok_destroy(tok);
        return 0;
    }

    printf("Loaded %s in %.1f ms | vocab=%u | [INST]=%d [/INST]=%d [THINK]=%d [/THINK]=%d [TOOL_CALLS]=%d\n",
           path, load_ms, pr_tok_vocab_size(tok),
           pr_tok_special_id(tok, "[INST]"),
           pr_tok_special_id(tok, "[/INST]"),
           pr_tok_special_id(tok, "[THINK]"),
           pr_tok_special_id(tok, "[/THINK]"),
           pr_tok_special_id(tok, "[TOOL_CALLS]"));

    const char *cases[] = {
        "The capital of France is Paris.",
        "1234567890 42 3.14159",
        "static inline float ue8m0_to_float(uchar e) { return as_type<float>(uint(e) << 23u); }\n",
        ("Ch\xc3\xa2teau d'\xc3\xa9t\xc3\xa9 \xe2\x80\x94 caf\xc3\xa9 cr\xc3\xa8me, 100% fran\xc3\xa7" "ais!"),
        "Poisson rouge \xf0\x9f\x90\x9f\xf0\x9f\x9a\x80 \xe5\xa2\x97\xe5\x8a\xa0\xe3\x83\xbb\xe3\x83\x99",
    };

    bool ok = true;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint32_t ids[512];
        char dec[1024];
        int64_t n = pr_tok_encode(tok, cases[i], strlen(cases[i]), true, false, ids, 512);
        pr_tok_decode(tok, ids, (size_t)n, true, dec, sizeof(dec));
        bool rt = (strcmp(dec, cases[i]) == 0);
        if (!rt) ok = false;
        printf("  [%s] case %zu (%lld toks): ", rt ? "PASS" : "FAIL", i, (long long)n);
        for (int64_t k = 0; k < n; k++) printf("%u%s", ids[k], (k + 1 < n) ? "," : "\n");
    }

    /* Regression: invalid UTF-8 (Latin-1 'Café' + stray bytes) must NOT fail — replaces with U+FFFD */
    {
        const char bad_utf8[] = "Caf\xe9 \xff\xfe ok";
        const char expected[] = "Caf\xef\xbf\xbd \xef\xbf\xbd\xef\xbf\xbd ok";
        uint32_t ids[128];
        char dec[256];
        int64_t n = pr_tok_encode(tok, bad_utf8, sizeof(bad_utf8) - 1, false, false, ids, 128);
        bool u_ok = (n > 0);
        if (u_ok) {
            pr_tok_decode(tok, ids, (size_t)n, true, dec, sizeof(dec));
            u_ok = (strcmp(dec, expected) == 0);
        }
        if (!u_ok) ok = false;
        printf("  [%s] invalid UTF-8 sanitization (%lld toks)\n", u_ok ? "PASS" : "FAIL", (long long)n);
    }

    /* Regression: 32,000 unbroken letters must tokenize in O(n log n) (< 250 ms) with exact round-trip */
    {
        const size_t N = 32000;
        char *big = malloc(N + 1);
        uint32_t *ids = malloc((N + 4) * sizeof(uint32_t));
        char *dec = malloc(N + 64);
        memset(big, 'a', N);
        big[N] = '\0';
        double t1 = now_ms();
        int64_t n = pr_tok_encode(tok, big, N, false, false, ids, N + 4);
        double dt = now_ms() - t1;
        bool b_ok = (n > 0 && dt < 250.0);
        if (b_ok) {
            pr_tok_decode(tok, ids, (size_t)n, true, dec, N + 64);
            b_ok = (strcmp(dec, big) == 0);
        }
        if (!b_ok) ok = false;
        printf("  [%s] 32,000 unbroken letters (%lld toks in %.1f ms)\n", b_ok ? "PASS" : "FAIL", (long long)n, dt);
        free(dec);
        free(ids);
        free(big);
    }

    /* Going in circles: three copies of a passage over at least 384 tokens, nothing less */
    {
        uint32_t ids[1200];
        for (uint32_t i = 0; i < 1200; i++) ids[i] = 1000u + i;
        bool r_ok = pr_tok_repeat_period(ids, 1200) == 0;
        for (uint32_t i = 600; i < 1200; i++) ids[i] = 1000u + i % 200u; /* three copies of 200, after other text */
        r_ok = r_ok && pr_tok_repeat_period(ids, 1200) == 200 && pr_tok_repeat_period(ids, 1199) == 0;
        ids[700]++; /* the copies differ in one token */
        r_ok = r_ok && pr_tok_repeat_period(ids, 1200) == 0;
        for (uint32_t i = 0; i < 400; i++) ids[i] = i % 7u;
        r_ok = r_ok && pr_tok_repeat_period(ids, 400) == 7 && pr_tok_repeat_period(ids, 383) == 0;
        if (!r_ok) ok = false;
        printf("  [%s] repeated passage\n", r_ok ? "PASS" : "FAIL");
    }

    pr_tok_destroy(tok);
    return ok ? 0 : 1;
}
