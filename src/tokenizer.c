/*
 * Native C11 Tekken (n4-v6 / v15) BPE Tokenizer for NemoChonk-Nano-95B-A7B-Preview.
 *
 * Parses Mistral's tekken.json directly (261,144 byte-level BPE tokens + 1,000 special tokens):
 *   - Token IDs 0..999         : special_tokens[rank] (<unk>, <s>, </s>, [INST], [THINK], ...)
 *   - Token IDs 1000..262,143  : vocab[rank] (rank = id - 1000; ranks 0..255 are raw bytes)
 *   - Exact pre-tokenization via tekken.json's config.pattern (ICU NSRegularExpression)
 *   - Exact lowest-rank BPE pair merge matching tiktoken / mistral-common bit-for-bit!
 */

#include "tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_backend.h"

typedef struct {
    uint32_t off;
    uint16_t len;
    uint16_t _pad;
} TokSpan;

typedef struct {
    char    *str;
    uint32_t id;
    bool     is_control;
} SpecialTok;

struct PrTokenizer {
    uint32_t    num_special;      /* 1000 */
    uint32_t    num_bpe;          /* 261,144 */
    uint32_t    vocab_size;       /* 262,144 */
    char       *pattern;          /* Pre-tokenization regex from config.pattern */

    SpecialTok *specials;         /* [num_special] */
    uint8_t    *arena;            /* Contiguous decoded byte sequences for all BPE tokens */
    size_t      arena_len;
    TokSpan    *bpe_spans;        /* [num_bpe] indexed by rank */

    /* Open-addressed hash table mapping byte sequence -> BPE rank (UINT32_MAX = empty) */
    uint32_t   *ht_ranks;
    uint32_t    ht_mask;          /* power-of-2 - 1 (524,287 for 261,144 entries -> 50% load) */
};

static inline uint64_t fnv1a_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t ht_lookup(const PrTokenizer *tok, const uint8_t *bytes, size_t len) {
    uint32_t idx = (uint32_t)(fnv1a_bytes(bytes, len) & tok->ht_mask);
    for (;;) {
        uint32_t r = tok->ht_ranks[idx];
        if (r == UINT32_MAX) return UINT32_MAX;
        TokSpan sp = tok->bpe_spans[r];
        if (sp.len == len && memcmp(tok->arena + sp.off, bytes, len) == 0) {
            return r;
        }
        idx = (idx + 1u) & tok->ht_mask;
    }
}

static void ht_insert(PrTokenizer *tok, uint32_t rank) {
    TokSpan sp = tok->bpe_spans[rank];
    const uint8_t *bytes = tok->arena + sp.off;
    uint32_t idx = (uint32_t)(fnv1a_bytes(bytes, sp.len) & tok->ht_mask);
    while (tok->ht_ranks[idx] != UINT32_MAX) {
        idx = (idx + 1u) & tok->ht_mask;
    }
    tok->ht_ranks[idx] = rank;
}

/* ---------- Fast Base64 Decoder ---------- */

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static size_t base64_decode(const char *in, size_t in_len, uint8_t *out, size_t out_cap) {
    size_t o = 0;
    uint32_t buf = 0;
    int bits = 0;
    for (size_t i = 0; i < in_len; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c == '=') break;
        int v = b64_val(c);
        if (v < 0) continue;
        buf = (buf << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (o < out_cap) out[o++] = (uint8_t)((buf >> bits) & 0xFFu);
        }
    }
    return o;
}

/* ---------- Minimal Fast JSON Scanner for tekken.json ---------- */

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} JsonScan;

static void j_skip_ws(JsonScan *j) {
    while (j->pos < j->len) {
        char c = j->s[j->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') j->pos++;
        else break;
    }
}

/* Read JSON string (unescaping standard escapes + \uXXXX) into newly allocated buffer */
static char *j_read_string(JsonScan *j, size_t *out_len) {
    j_skip_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') return NULL;
    j->pos++;
    size_t cap = 64, n = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;

    while (j->pos < j->len) {
        char c = j->s[j->pos++];
        if (c == '"') {
            buf[n] = '\0';
            if (out_len) *out_len = n;
            return buf;
        }
        if (n + 8 >= cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        if (c != '\\') {
            buf[n++] = c;
            continue;
        }
        if (j->pos >= j->len) break;
        char esc = j->s[j->pos++];
        switch (esc) {
            case '"':  buf[n++] = '"';  break;
            case '\\': buf[n++] = '\\'; break;
            case '/':  buf[n++] = '/';  break;
            case 'b':  buf[n++] = '\b'; break;
            case 'f':  buf[n++] = '\f'; break;
            case 'n':  buf[n++] = '\n'; break;
            case 'r':  buf[n++] = '\r'; break;
            case 't':  buf[n++] = '\t'; break;
            case 'u': {
                if (j->pos + 4 > j->len) break;
                char hex[5] = { j->s[j->pos], j->s[j->pos+1], j->s[j->pos+2], j->s[j->pos+3], 0 };
                j->pos += 4;
                uint32_t cp = (uint32_t)strtoul(hex, NULL, 16);
                /* Handle UTF-16 surrogate pair */
                if (cp >= 0xD800u && cp <= 0xDBFFu && j->pos + 6 <= j->len &&
                    j->s[j->pos] == '\\' && j->s[j->pos + 1] == 'u') {
                    char hex2[5] = { j->s[j->pos+2], j->s[j->pos+3], j->s[j->pos+4], j->s[j->pos+5], 0 };
                    uint32_t lo = (uint32_t)strtoul(hex2, NULL, 16);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        j->pos += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                if (cp < 0x80u) {
                    buf[n++] = (char)cp;
                } else if (cp < 0x800u) {
                    buf[n++] = (char)(0xC0u | (cp >> 6));
                    buf[n++] = (char)(0x80u | (cp & 0x3Fu));
                } else if (cp < 0x10000u) {
                    buf[n++] = (char)(0xE0u | (cp >> 12));
                    buf[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    buf[n++] = (char)(0x80u | (cp & 0x3Fu));
                } else {
                    buf[n++] = (char)(0xF0u | (cp >> 18));
                    buf[n++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                    buf[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    buf[n++] = (char)(0x80u | (cp & 0x3Fu));
                }
                break;
            }
            default: buf[n++] = esc; break;
        }
    }
    free(buf);
    return NULL;
}

/* Fast skip over any JSON value (string, number, bool, null, object, array) */
static void j_skip_value(JsonScan *j) {
    j_skip_ws(j);
    if (j->pos >= j->len) return;
    char c = j->s[j->pos];
    if (c == '"') {
        j->pos++;
        while (j->pos < j->len) {
            char ch = j->s[j->pos++];
            if (ch == '\\') { if (j->pos < j->len) j->pos++; }
            else if (ch == '"') break;
        }
    } else if (c == '{' || c == '[') {
        char open_c = c, close_c = (c == '{') ? '}' : ']';
        int depth = 1;
        j->pos++;
        while (j->pos < j->len && depth > 0) {
            char ch = j->s[j->pos++];
            if (ch == '"') {
                while (j->pos < j->len) {
                    char s = j->s[j->pos++];
                    if (s == '\\') { if (j->pos < j->len) j->pos++; }
                    else if (s == '"') break;
                }
            } else if (ch == open_c) depth++;
            else if (ch == close_c) depth--;
        }
    } else {
        while (j->pos < j->len) {
            char ch = j->s[j->pos];
            if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') break;
            j->pos++;
        }
    }
}

static int64_t j_read_int(JsonScan *j) {
    j_skip_ws(j);
    char *end = NULL;
    int64_t v = strtoll(j->s + j->pos, &end, 10);
    if (end) j->pos = (size_t)(end - j->s);
    return v;
}

static bool j_read_bool(JsonScan *j) {
    j_skip_ws(j);
    if (j->pos + 4 <= j->len && memcmp(j->s + j->pos, "true", 4) == 0) {
        j->pos += 4; return true;
    }
    if (j->pos + 5 <= j->len && memcmp(j->s + j->pos, "false", 5) == 0) {
        j->pos += 5; return false;
    }
    j_skip_value(j);
    return false;
}

static bool j_expect(JsonScan *j, char ch) {
    j_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ch) { j->pos++; return true; }
    return false;
}

static void parse_config(JsonScan *j, PrTokenizer *tok) {
    if (!j_expect(j, '{')) { j_skip_value(j); return; }
    while (j->pos < j->len) {
        j_skip_ws(j);
        if (j->s[j->pos] == '}') { j->pos++; break; }
        char *key = j_read_string(j, NULL);
        if (!key) break;
        j_expect(j, ':');
        if (strcmp(key, "pattern") == 0) {
            free(tok->pattern);
            tok->pattern = j_read_string(j, NULL);
        } else if (strcmp(key, "default_vocab_size") == 0) {
            tok->vocab_size = (uint32_t)j_read_int(j);
        } else if (strcmp(key, "default_num_special_tokens") == 0) {
            tok->num_special = (uint32_t)j_read_int(j);
        } else {
            j_skip_value(j);
        }
        free(key);
        j_skip_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') j->pos++;
    }
}

static void parse_specials(JsonScan *j, PrTokenizer *tok) {
    if (!j_expect(j, '[')) { j_skip_value(j); return; }
    size_t cap = tok->num_special ? tok->num_special : 1024;
    tok->specials = calloc(cap, sizeof(SpecialTok));
    uint32_t max_id = 0;

    while (j->pos < j->len) {
        j_skip_ws(j);
        if (j->s[j->pos] == ']') { j->pos++; break; }
        if (!j_expect(j, '{')) { j_skip_value(j); continue; }
        uint32_t rank = 0;
        char *tstr = NULL;
        bool is_ctrl = false;
        while (j->pos < j->len) {
            j_skip_ws(j);
            if (j->s[j->pos] == '}') { j->pos++; break; }
            char *k = j_read_string(j, NULL);
            if (!k) break;
            j_expect(j, ':');
            if (strcmp(k, "rank") == 0) rank = (uint32_t)j_read_int(j);
            else if (strcmp(k, "token_str") == 0) { free(tstr); tstr = j_read_string(j, NULL); }
            else if (strcmp(k, "is_control") == 0) is_ctrl = j_read_bool(j);
            else j_skip_value(j);
            free(k);
            j_skip_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') j->pos++;
        }
        if (rank >= cap) {
            size_t ncap = (size_t)rank + 256;
            tok->specials = realloc(tok->specials, ncap * sizeof(SpecialTok));
            memset(tok->specials + cap, 0, (ncap - cap) * sizeof(SpecialTok));
            cap = ncap;
        }
        free(tok->specials[rank].str);
        tok->specials[rank].str = tstr;
        tok->specials[rank].id = rank;
        tok->specials[rank].is_control = is_ctrl;
        if (rank + 1 > max_id) max_id = rank + 1;
        j_skip_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') j->pos++;
    }
    if (max_id > tok->num_special) tok->num_special = max_id;
}

static void parse_vocab(JsonScan *j, PrTokenizer *tok) {
    if (!j_expect(j, '[')) { j_skip_value(j); return; }
    uint32_t expected_bpe = (tok->vocab_size > tok->num_special) ? (tok->vocab_size - tok->num_special) : 262144;
    size_t span_cap = expected_bpe;
    tok->bpe_spans = calloc(span_cap, sizeof(TokSpan));

    size_t arena_cap = 4 * 1024 * 1024;
    tok->arena = malloc(arena_cap);
    tok->arena_len = 0;

    uint32_t max_rank = 0;
    uint8_t tmp_dec[2048];

    while (j->pos < j->len) {
        j_skip_ws(j);
        if (j->s[j->pos] == ']') { j->pos++; break; }
        if (!j_expect(j, '{')) { j_skip_value(j); continue; }

        uint32_t rank = 0;
        const char *b64_ptr = NULL;
        size_t b64_len = 0;

        while (j->pos < j->len) {
            j_skip_ws(j);
            if (j->s[j->pos] == '}') { j->pos++; break; }
            char *k = j_read_string(j, NULL);
            if (!k) break;
            j_expect(j, ':');
            if (strcmp(k, "rank") == 0) {
                rank = (uint32_t)j_read_int(j);
            } else if (strcmp(k, "token_bytes") == 0) {
                /* Base64 has no escapes — read raw slice directly with zero malloc! */
                j_skip_ws(j);
                if (j->pos < j->len && j->s[j->pos] == '"') {
                    j->pos++;
                    b64_ptr = j->s + j->pos;
                    while (j->pos < j->len && j->s[j->pos] != '"') j->pos++;
                    b64_len = (size_t)((j->s + j->pos) - b64_ptr);
                    if (j->pos < j->len) j->pos++;
                }
            } else {
                j_skip_value(j);
            }
            free(k);
            j_skip_ws(j);
            if (j->pos < j->len && j->s[j->pos] == ',') j->pos++;
        }

        if (b64_ptr && rank < expected_bpe) {
            size_t dec_len = base64_decode(b64_ptr, b64_len, tmp_dec, sizeof(tmp_dec));
            if (tok->arena_len + dec_len > arena_cap) {
                arena_cap *= 2;
                tok->arena = realloc(tok->arena, arena_cap);
            }
            tok->bpe_spans[rank].off = (uint32_t)tok->arena_len;
            tok->bpe_spans[rank].len = (uint16_t)dec_len;
            memcpy(tok->arena + tok->arena_len, tmp_dec, dec_len);
            tok->arena_len += dec_len;
            if (rank + 1 > max_rank) max_rank = rank + 1;
        }
        j_skip_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') j->pos++;
    }
    tok->num_bpe = max_rank;
}

PrTokenizer *pr_tok_load(const char *tekken_json_path) {
    if (!tekken_json_path) return NULL;
    FILE *f = fopen(tekken_json_path, "rb");
    if (!f) {
        fprintf(stderr, "[tokenizer] cannot open '%s'\n", tekken_json_path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) { fclose(f); return NULL; }

    char *raw = malloc((size_t)fsz + 1);
    if (!raw || fread(raw, 1, (size_t)fsz, f) != (size_t)fsz) {
        free(raw); fclose(f); return NULL;
    }
    raw[fsz] = '\0';
    fclose(f);

    PrTokenizer *tok = calloc(1, sizeof(PrTokenizer));
    if (!tok) { free(raw); return NULL; }
    tok->num_special = 1000;
    tok->vocab_size  = 262144;

    JsonScan j = { .s = raw, .len = (size_t)fsz, .pos = 0 };
    if (j_expect(&j, '{')) {
        while (j.pos < j.len) {
            j_skip_ws(&j);
            if (j.s[j.pos] == '}') break;
            char *k = j_read_string(&j, NULL);
            if (!k) break;
            j_expect(&j, ':');
            if (strcmp(k, "config") == 0) parse_config(&j, tok);
            else if (strcmp(k, "special_tokens") == 0) parse_specials(&j, tok);
            else if (strcmp(k, "vocab") == 0) parse_vocab(&j, tok);
            else j_skip_value(&j);
            free(k);
            j_skip_ws(&j);
            if (j.pos < j.len && j.s[j.pos] == ',') j.pos++;
        }
    }
    free(raw);

    if (!tok->pattern || tok->num_bpe == 0) {
        fprintf(stderr, "[tokenizer] failed parsing tekken.json (bpe=%u)\n", tok->num_bpe);
        pr_tok_destroy(tok);
        return NULL;
    }

    /* Build power-of-2 open-addressed hash table (524,288 slots for 261,144 tokens) */
    uint32_t ht_sz = 1u;
    while (ht_sz < tok->num_bpe * 2u) ht_sz <<= 1u;
    tok->ht_mask = ht_sz - 1u;
    tok->ht_ranks = malloc(ht_sz * sizeof(uint32_t));
    if (!tok->ht_ranks) { pr_tok_destroy(tok); return NULL; }
    memset(tok->ht_ranks, 0xFF, ht_sz * sizeof(uint32_t));
    for (uint32_t r = 0; r < tok->num_bpe; r++) {
        if (tok->bpe_spans[r].len > 0) ht_insert(tok, r);
    }

    return tok;
}

void pr_tok_destroy(PrTokenizer *tok) {
    if (!tok) return;
    free(tok->pattern);
    if (tok->specials) {
        for (uint32_t i = 0; i < tok->num_special; i++) free(tok->specials[i].str);
        free(tok->specials);
    }
    free(tok->arena);
    free(tok->bpe_spans);
    free(tok->ht_ranks);
    free(tok);
}

uint32_t pr_tok_vocab_size(const PrTokenizer *tok) { return tok ? tok->vocab_size : 0; }
uint32_t pr_tok_bos_id(const PrTokenizer *tok)     { (void)tok; return 1u; }
uint32_t pr_tok_eos_id(const PrTokenizer *tok)     { (void)tok; return 2u; }

int32_t pr_tok_special_id(const PrTokenizer *tok, const char *name) {
    if (!tok || !tok->specials || !name) return -1;
    for (uint32_t i = 0; i < tok->num_special; i++) {
        if (tok->specials[i].str && strcmp(tok->specials[i].str, name) == 0) {
            return (int32_t)tok->specials[i].id;
        }
    }
    return -1;
}

/* Tiktoken-style lowest-rank BPE merge on a single pre-tokenized byte piece */
typedef struct {
    size_t   start;
    size_t   len;
    uint32_t rank;
} BpePart;

typedef struct {
    uint32_t rank;
    uint32_t left;
    uint32_t left_len;
    uint32_t right_len;
} BpeCand;

static inline bool bpe_cand_better(BpeCand a, BpeCand b) {
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static bool bpe_heap_push(BpeCand **heap, size_t *sz, size_t *cap, BpeCand c) {
    if (*sz >= *cap) {
        size_t ncap = (*cap > 0) ? (*cap * 2u) : 256u;
        BpeCand *nh = realloc(*heap, ncap * sizeof(BpeCand));
        if (!nh) return false;
        *heap = nh;
        *cap = ncap;
    }
    size_t i = (*sz)++;
    (*heap)[i] = c;
    while (i > 0) {
        size_t p = (i - 1u) >> 1;
        if (!bpe_cand_better((*heap)[i], (*heap)[p])) break;
        BpeCand tmp = (*heap)[p];
        (*heap)[p] = (*heap)[i];
        (*heap)[i] = tmp;
        i = p;
    }
    return true;
}

static BpeCand bpe_heap_pop(BpeCand *heap, size_t *sz) {
    BpeCand top = heap[0];
    size_t n = --(*sz);
    if (n > 0) {
        heap[0] = heap[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1u;
            size_t r = l + 1u;
            size_t best = i;
            if (l < n && bpe_cand_better(heap[l], heap[best])) best = l;
            if (r < n && bpe_cand_better(heap[r], heap[best])) best = r;
            if (best == i) break;
            BpeCand tmp = heap[best];
            heap[best] = heap[i];
            heap[i] = tmp;
            i = best;
        }
    }
    return top;
}

/* O(n log n) min-heap + doubly-linked list BPE merge for long unbroken pieces (exact same tie-break) */
static size_t bpe_encode_piece_fast(
    const PrTokenizer *tok,
    const uint8_t     *piece,
    size_t             plen,
    uint32_t          *out_ids,
    size_t             max_out
) {
    const uint32_t NONE = UINT32_MAX;
    uint32_t *prev  = malloc(plen * sizeof(uint32_t));
    uint32_t *next  = malloc(plen * sizeof(uint32_t));
    uint32_t *len   = malloc(plen * sizeof(uint32_t));
    uint32_t *rank  = malloc(plen * sizeof(uint32_t));
    uint8_t  *alive = malloc(plen);
    BpeCand  *heap  = NULL;
    size_t    hsz = 0, hcap = 0;
    if (!prev || !next || !len || !rank || !alive) {
        free(prev); free(next); free(len); free(rank); free(alive);
        return 0;
    }

    for (size_t i = 0; i < plen; i++) {
        prev[i]  = (i > 0) ? (uint32_t)(i - 1u) : NONE;
        next[i]  = (i + 1u < plen) ? (uint32_t)(i + 1u) : NONE;
        len[i]   = 1u;
        rank[i]  = (uint32_t)piece[i];
        alive[i] = 1u;
    }

    bool oom = false;
    for (size_t i = 0; i + 1u < plen; i++) {
        uint32_t r = ht_lookup(tok, piece + i, 2u);
        if (r != UINT32_MAX) {
            if (!bpe_heap_push(&heap, &hsz, &hcap, (BpeCand){ r, (uint32_t)i, 1u, 1u })) {
                oom = true; break;
            }
        }
    }

    while (!oom && hsz > 0) {
        BpeCand c = bpe_heap_pop(heap, &hsz);
        uint32_t i = c.left;
        if (!alive[i] || len[i] != c.left_len) continue;
        uint32_t j = next[i];
        if (j == NONE || !alive[j] || len[j] != c.right_len) continue;

        len[i]  += len[j];
        rank[i]  = c.rank;
        alive[j] = 0u;
        uint32_t k = next[j];
        next[i] = k;
        if (k != NONE) prev[k] = i;

        uint32_t p = prev[i];
        if (p != NONE) {
            uint32_t mr = ht_lookup(tok, piece + p, (size_t)len[p] + (size_t)len[i]);
            if (mr != UINT32_MAX) {
                if (!bpe_heap_push(&heap, &hsz, &hcap, (BpeCand){ mr, p, len[p], len[i] })) {
                    oom = true; break;
                }
            }
        }
        if (k != NONE) {
            uint32_t mr = ht_lookup(tok, piece + i, (size_t)len[i] + (size_t)len[k]);
            if (mr != UINT32_MAX) {
                if (!bpe_heap_push(&heap, &hsz, &hcap, (BpeCand){ mr, i, len[i], len[k] })) {
                    oom = true; break;
                }
            }
        }
    }

    size_t written = 0;
    if (!oom) {
        for (uint32_t cur = 0; cur != NONE && written < max_out; cur = next[cur]) {
            out_ids[written++] = rank[cur] + tok->num_special;
        }
    }

    free(heap);
    free(prev);
    free(next);
    free(len);
    free(rank);
    free(alive);
    return written;
}

static size_t bpe_encode_piece(
    const PrTokenizer *tok,
    const uint8_t     *piece,
    size_t             plen,
    uint32_t          *out_ids,
    size_t             max_out
) {
    if (plen == 0) return 0;

    /* Fast path: whole piece already in vocab */
    uint32_t whole = ht_lookup(tok, piece, plen);
    if (whole != UINT32_MAX) {
        if (max_out > 0) out_ids[0] = whole + tok->num_special;
        return 1;
    }

    if (plen > 64u) {
        return bpe_encode_piece_fast(tok, piece, plen, out_ids, max_out);
    }

    BpePart parts[64];
    for (size_t i = 0; i < plen; i++) {
        parts[i].start = i;
        parts[i].len   = 1;
        parts[i].rank  = (uint32_t)piece[i];
    }
    size_t n = plen;

    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        size_t   best_idx  = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t r = ht_lookup(tok, piece + parts[i].start, parts[i].len + parts[i + 1].len);
            if (r < best_rank) {
                best_rank = r;
                best_idx  = i;
            }
        }
        if (best_rank == UINT32_MAX) break;
        parts[best_idx].len  += parts[best_idx + 1].len;
        parts[best_idx].rank  = best_rank;
        if (best_idx + 2 < n) {
            memmove(&parts[best_idx + 1], &parts[best_idx + 2], (n - best_idx - 2) * sizeof(BpePart));
        }
        n--;
    }

    size_t written = 0;
    for (size_t i = 0; i < n && written < max_out; i++) {
        out_ids[written++] = parts[i].rank + tok->num_special;
    }
    return written;
}

static size_t utf8_valid_seq_len(const uint8_t *s, size_t rem) {
    uint8_t c0 = s[0];
    if (c0 < 0x80u) return 1u;
    if (c0 >= 0xC2u && c0 <= 0xDFu) {
        return (rem >= 2u && (s[1] & 0xC0u) == 0x80u) ? 2u : 0u;
    }
    if (c0 == 0xE0u) {
        return (rem >= 3u && s[1] >= 0xA0u && s[1] <= 0xBFu && (s[2] & 0xC0u) == 0x80u) ? 3u : 0u;
    }
    if ((c0 >= 0xE1u && c0 <= 0xECu) || (c0 >= 0xEEu && c0 <= 0xEFu)) {
        return (rem >= 3u && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) ? 3u : 0u;
    }
    if (c0 == 0xEDu) {
        return (rem >= 3u && s[1] >= 0x80u && s[1] <= 0x9Fu && (s[2] & 0xC0u) == 0x80u) ? 3u : 0u;
    }
    if (c0 == 0xF0u) {
        return (rem >= 4u && s[1] >= 0x90u && s[1] <= 0xBFu &&
                (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) ? 4u : 0u;
    }
    if (c0 >= 0xF1u && c0 <= 0xF3u) {
        return (rem >= 4u && (s[1] & 0xC0u) == 0x80u &&
                (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) ? 4u : 0u;
    }
    if (c0 == 0xF4u) {
        return (rem >= 4u && s[1] >= 0x80u && s[1] <= 0x8Fu &&
                (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) ? 4u : 0u;
    }
    return 0u;
}

/* Return NULL if `text` is already valid UTF-8 (0 allocations); otherwise return a newly
 * allocated copy with every invalid byte replaced by U+FFFD ("\xEF\xBF\xBD"). */
static char *sanitize_utf8_if_needed(const char *text, size_t text_len, size_t *out_len) {
    const uint8_t *u = (const uint8_t *)text;
    size_t i = 0;
    while (i < text_len) {
        size_t sl = utf8_valid_seq_len(u + i, text_len - i);
        if (sl == 0u) break;
        i += sl;
    }
    if (i == text_len) {
        *out_len = text_len;
        return NULL;
    }

    size_t cap = text_len + (text_len - i) * 3u + 1u;
    char *clean = malloc(cap);
    if (!clean) return NULL;
    memcpy(clean, text, i);
    size_t w = i;
    while (i < text_len) {
        size_t sl = utf8_valid_seq_len(u + i, text_len - i);
        if (sl > 0u) {
            memcpy(clean + w, text + i, sl);
            w += sl;
            i += sl;
        } else {
            clean[w++] = (char)0xEF;
            clean[w++] = (char)0xBF;
            clean[w++] = (char)0xBD;
            i++;
        }
    }
    clean[w] = '\0';
    *out_len = w;
    return clean;
}

int64_t pr_tok_encode(
    const PrTokenizer *tok,
    const char        *text,
    size_t             text_len,
    bool               add_bos,
    bool               add_eos,
    uint32_t          *out_ids,
    size_t             max_ids
) {
    if (!tok || !out_ids || max_ids == 0) return -1;
    size_t n = 0;
    if (add_bos && n < max_ids) out_ids[n++] = pr_tok_bos_id(tok);

    if (text && text_len > 0) {
        size_t clean_len = text_len;
        char *clean = sanitize_utf8_if_needed(text, text_len, &clean_len);
        const char *enc_text = clean ? clean : text;

        PrByteRange *ranges = NULL;
        size_t rcount = 0;
        if (!pr_regex_find_ranges(tok->pattern, enc_text, clean_len, &ranges, &rcount)) {
            free(clean);
            return -1;
        }
        for (size_t i = 0; i < rcount && n < max_ids; i++) {
            size_t got = bpe_encode_piece(tok, (const uint8_t *)enc_text + ranges[i].start,
                                          ranges[i].len, out_ids + n, max_ids - n);
            n += got;
        }
        free(ranges);
        free(clean);
    }

    if (add_eos && n < max_ids) out_ids[n++] = pr_tok_eos_id(tok);
    return (int64_t)n;
}

size_t pr_tok_decode(
    const PrTokenizer *tok,
    const uint32_t    *ids,
    size_t             count,
    bool               skip_special,
    char              *out_buf,
    size_t             max_len
) {
    if (!tok || !out_buf || max_len == 0) return 0;
    size_t pos = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = ids[i];
        if (id < tok->num_special) {
            if (skip_special) continue;
            const char *s = tok->specials[id].str;
            if (!s) continue;
            size_t sl = strlen(s);
            if (pos + sl >= max_len) sl = max_len - 1 - pos;
            memcpy(out_buf + pos, s, sl);
            pos += sl;
        } else {
            uint32_t rank = id - tok->num_special;
            if (rank >= tok->num_bpe) continue;
            TokSpan sp = tok->bpe_spans[rank];
            size_t sl = sp.len;
            if (pos + sl >= max_len) sl = max_len - 1 - pos;
            memcpy(out_buf + pos, tok->arena + sp.off, sl);
            pos += sl;
        }
        if (pos + 1 >= max_len) break;
    }
    out_buf[pos] = '\0';
    return pos;
}

static bool valid_reasoning_effort(const char *eff) {
    return eff && (strcmp(eff, "low") == 0 || strcmp(eff, "high") == 0 || strcmp(eff, "max") == 0);
}

int64_t pr_tok_encode_chat_turn_ex(
    const PrTokenizer *tok,
    const char        *system_prompt,
    const char        *reasoning_effort,
    const char        *user_prompt,
    uint32_t          *out_ids,
    size_t             max_ids
) {
    if (!tok || !user_prompt || !out_ids || max_ids < 16) return -1;
    size_t n = 0;
    out_ids[n++] = pr_tok_bos_id(tok);

    if (system_prompt && system_prompt[0] != '\0') {
        int32_t sp_open  = pr_tok_special_id(tok, "[SYSTEM_PROMPT]");
        int32_t sp_close = pr_tok_special_id(tok, "[/SYSTEM_PROMPT]");
        if (sp_open >= 0 && n < max_ids) out_ids[n++] = (uint32_t)sp_open;
        int64_t m = pr_tok_encode(tok, system_prompt, strlen(system_prompt), false, false,
                                  out_ids + n, max_ids - n);
        if (m < 0) return -1;
        n += (size_t)m;
        if (sp_close >= 0 && n < max_ids) out_ids[n++] = (uint32_t)sp_close;
    }

    if (valid_reasoning_effort(reasoning_effort)) {
        int32_t ms_open  = pr_tok_special_id(tok, "[MODEL_SETTINGS]");
        int32_t ms_close = pr_tok_special_id(tok, "[/MODEL_SETTINGS]");
        if (ms_open >= 0 && ms_close >= 0 && n < max_ids) {
            char settings[64];
            int slen = snprintf(settings, sizeof(settings),
                                "{\"reasoning_effort\": \"%s\"}", reasoning_effort);
            if (slen > 0 && (size_t)slen < sizeof(settings)) {
                out_ids[n++] = (uint32_t)ms_open;
                int64_t m = pr_tok_encode(tok, settings, (size_t)slen, false, false,
                                          out_ids + n, max_ids - n);
                if (m < 0) return -1;
                n += (size_t)m;
                if (n < max_ids) out_ids[n++] = (uint32_t)ms_close;
            }
        }
    }

    int32_t inst_open  = pr_tok_special_id(tok, "[INST]");
    int32_t inst_close = pr_tok_special_id(tok, "[/INST]");
    if (inst_open >= 0 && n < max_ids) out_ids[n++] = (uint32_t)inst_open;
    int64_t m = pr_tok_encode(tok, user_prompt, strlen(user_prompt), false, false,
                              out_ids + n, max_ids - n);
    if (m < 0) return -1;
    n += (size_t)m;
    if (inst_close >= 0 && n < max_ids) out_ids[n++] = (uint32_t)inst_close;
    return (int64_t)n;
}
