#define _DARWIN_C_SOURCE 1

#include "pr_tools.h"
#include "pr_fs.h"
#include "pr_platform.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <limits.h>
#include <math.h>
#include <mach/mach_time.h>
#include <regex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define PR_STR_(x) #x
#define PR_STR(x)  PR_STR_(x) /* a number from a #define, as text */

/* ---------- Timing ---------- */

static double tools_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / ((double)tb.denom * 1e6);
}

/* ---------- Self-Contained C11 SHA-256 (zero external libs) ---------- */

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

void pr_sha256_hex(const void *data, size_t len, char out_hex[65]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t H[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const uint8_t *msg = (const uint8_t *)data;
    uint64_t bit_len = (uint64_t)len * 8u;
    size_t padded_len = ((len + 9u + 63u) / 64u) * 64u;
    uint8_t *buf = calloc(padded_len, 1);
    if (!buf) {
        memset(out_hex, '0', 64);
        out_hex[64] = '\0';
        return;
    }
    if (len > 0) memcpy(buf, msg, len);
    buf[len] = 0x80u;
    for (int i = 0; i < 8; i++) {
        buf[padded_len - 1u - (size_t)i] = (uint8_t)(bit_len >> (i * 8));
    }

    for (size_t off = 0; off < padded_len; off += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            size_t j = off + (size_t)i * 4u;
            w[i] = ((uint32_t)buf[j] << 24) | ((uint32_t)buf[j + 1] << 16) |
                   ((uint32_t)buf[j + 2] << 8) | (uint32_t)buf[j + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3];
        uint32_t e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    free(buf);
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int b = 7; b >= 0; b--) {
            out_hex[i * 8 + (7 - b)] = HEX[(H[i] >> (b * 4)) & 0xFu];
        }
    }
    out_hex[64] = '\0';
}

/* ---------- Growable Buffer ---------- */

void pr_buf_append(PrBuf *b, const char *s, size_t n) {
    if (!b || !s || n == 0) return;
    if (b->len + n + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 512;
        while (ncap < b->len + n + 1) ncap *= 2;
        char *nb = realloc(b->data, ncap);
        if (!nb) return;
        b->data = nb;
        b->cap = ncap;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void pr_buf_puts(PrBuf *b, const char *s) {
    if (s) pr_buf_append(b, s, strlen(s));
}

void pr_buf_printf(PrBuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n <= 0) { va_end(ap2); return; }
    char *tmp = malloc((size_t)n + 1);
    if (tmp) {
        vsnprintf(tmp, (size_t)n + 1, fmt, ap2);
        pr_buf_append(b, tmp, (size_t)n);
        free(tmp);
    }
    va_end(ap2);
}

void pr_buf_json_str(PrBuf *b, const char *s, size_t n) {
    pr_buf_append(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        char esc[8];
        if (c == '"')       pr_buf_append(b, "\\\"", 2);
        else if (c == '\\') pr_buf_append(b, "\\\\", 2);
        else if (c == '\n') pr_buf_append(b, "\\n", 2);
        else if (c == '\r') pr_buf_append(b, "\\r", 2);
        else if (c == '\t') pr_buf_append(b, "\\t", 2);
        else if (c == '\b') pr_buf_append(b, "\\b", 2);
        else if (c == '\f') pr_buf_append(b, "\\f", 2);
        else if (c < 0x20u) {
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            pr_buf_append(b, esc, 6);
        } else {
            pr_buf_append(b, (const char *)&c, 1);
        }
    }
    pr_buf_append(b, "\"", 1);
}

void pr_buf_clear(PrBuf *b) {
    if (!b) return;
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

void pr_buf_free(PrBuf *b) {
    if (!b) return;
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

void pr_trim_line_boundary_id(PrBuf *b, size_t max_chars, int output_id, size_t orig_bytes) {
    if (!b || !b->data || b->len <= max_chars) return;
    size_t total = (orig_bytes >= b->len) ? orig_bytes : b->len;
    size_t cut = max_chars;
    size_t nl = cut;
    while (nl > max_chars / 2 && b->data[nl] != '\n') nl--;
    if (b->data[nl] == '\n') {
        cut = nl;
    } else {
        /* Avoid slicing mid-UTF-8 codepoint on huge single-line paragraphs */
        while (cut > 0 && ((unsigned char)b->data[cut] & 0xC0u) == 0x80u) cut--;
    }
    b->len = cut;
    b->data[b->len] = '\0';
    if (output_id > 0) {
        pr_buf_printf(b, "\n[TRUNCATED: showing %zu / %zu bytes — call read_tool_output(id=%d) for full output, or add pattern to search it]",
                      cut, total, output_id);
    } else {
        pr_buf_printf(b, "\n[TRUNCATED: showing %zu / %zu bytes — narrow range or path to see more]",
                      cut, total);
    }
}

/* ---------- Minimal JSON Argument Parser ---------- */

const char *pr_json_find_key(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char pat[128];
    int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pat)) return NULL;

    const char *p = json;
    int depth = 0;
    bool in_str = false;
    while (*p) {
        if (*p == '"') {
            if (!in_str) {
                if (depth == 1 && strncmp(p, pat, (size_t)plen) == 0) {
                    const char *v = p + plen;
                    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') v++;
                    if (*v == ':') {
                        v++;
                        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') v++;
                        return v;
                    }
                }
                in_str = true;
            } else {
                in_str = false;
            }
            p++;
            continue;
        }
        if (in_str) {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
            continue;
        }
        if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') depth--;
        p++;
    }
    return NULL;
}

bool pr_json_get_str(const char *json, const char *key, PrBuf *out) {
    const char *v = pr_json_find_key(json, key);
    if (!v || *v != '"') return false;
    v++;
    pr_buf_clear(out);
    while (*v && *v != '"') {
        if (*v == '\\' && v[1]) {
            v++;
            char ch = *v++;
            if (ch == 'n')      pr_buf_append(out, "\n", 1);
            else if (ch == 'r') pr_buf_append(out, "\r", 1);
            else if (ch == 't') pr_buf_append(out, "\t", 1);
            else if (ch == 'b') pr_buf_append(out, "\b", 1);
            else if (ch == 'f') pr_buf_append(out, "\f", 1);
            else if (ch == '"') pr_buf_append(out, "\"", 1);
            else if (ch == '\\') pr_buf_append(out, "\\", 1);
            else if (ch == '/') pr_buf_append(out, "/", 1);
            else if (ch == 'u' && v[0] && v[1] && v[2] && v[3]) {
                char hex[5] = {v[0], v[1], v[2], v[3], 0};
                unsigned code = (unsigned)strtoul(hex, NULL, 16);
                v += 4;
                /* Combine UTF-16 surrogate pairs (\uD800-\uDBFF + \uDC00-\uDFFF) into valid 4-byte UTF-8 */
                if (code >= 0xD800u && code <= 0xDBFFu &&
                    v[0] == '\\' && v[1] == 'u' && v[2] && v[3] && v[4] && v[5]) {
                    char hex2[5] = {v[2], v[3], v[4], v[5], 0};
                    unsigned low = (unsigned)strtoul(hex2, NULL, 16);
                    if (low >= 0xDC00u && low <= 0xDFFFu) {
                        code = 0x10000u + (((code - 0xD800u) << 10) | (low - 0xDC00u));
                        v += 6;
                    } else {
                        code = 0xFFFDu;
                    }
                } else if (code >= 0xD800u && code <= 0xDFFFu) {
                    code = 0xFFFDu;
                }
                char u8[4];
                if (code < 0x80u) {
                    u8[0] = (char)code;
                    pr_buf_append(out, u8, 1);
                } else if (code < 0x800u) {
                    u8[0] = (char)(0xC0u | (code >> 6));
                    u8[1] = (char)(0x80u | (code & 0x3Fu));
                    pr_buf_append(out, u8, 2);
                } else if (code < 0x10000u) {
                    u8[0] = (char)(0xE0u | (code >> 12));
                    u8[1] = (char)(0x80u | ((code >> 6) & 0x3Fu));
                    u8[2] = (char)(0x80u | (code & 0x3Fu));
                    pr_buf_append(out, u8, 3);
                } else {
                    u8[0] = (char)(0xF0u | (code >> 18));
                    u8[1] = (char)(0x80u | ((code >> 12) & 0x3Fu));
                    u8[2] = (char)(0x80u | ((code >> 6) & 0x3Fu));
                    u8[3] = (char)(0x80u | (code & 0x3Fu));
                    pr_buf_append(out, u8, 4);
                }
            } else {
                pr_buf_append(out, &ch, 1);
            }
        } else {
            const char *run = v;
            while (*v && *v != '"' && *v != '\\') v++;
            pr_buf_append(out, run, (size_t)(v - run));
        }
    }
    return true;
}

bool pr_json_get_int(const char *json, const char *key, int *out) {
    const char *v = pr_json_find_key(json, key);
    if (!v) return false;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    if (end == v) return false;
    *out = (int)n;
    return true;
}

bool pr_json_get_bool(const char *json, const char *key, bool *out) {
    const char *v = pr_json_find_key(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0)  { *out = true; return true; }
    if (strncmp(v, "false", 5) == 0) { *out = false; return true; }
    return false;
}

/* ---------- Mistral v15 [TOOL_CALLS] Parser ---------- */

void pr_tool_call_free(PrToolCall *tc) {
    if (!tc) return;
    pr_buf_free(&tc->args_json);
    memset(tc, 0, sizeof(*tc));
}

void pr_tool_result_free(PrToolResult *r) {
    if (!r) return;
    pr_buf_free(&r->output);
    memset(r, 0, sizeof(*r));
}

static void trim_ws_copy(const char *s, size_t n, char *dst, size_t cap) {
    while (n > 0 && isspace((unsigned char)*s)) { s++; n--; }
    while (n > 0 && isspace((unsigned char)s[n - 1])) n--;
    if (n >= cap) n = cap - 1;
    memcpy(dst, s, n);
    dst[n] = '\0';
}

/* Extract balanced `{...}` JSON object starting at `p` (or partial if still streaming). */
static bool extract_json_obj(const char *s, const char *end, PrBuf *out, bool *is_complete) {
    const char *p = s;
    while (p < end && *p != '{') p++;
    if (p >= end) {
        *is_complete = false;
        return false;
    }
    const char *start = p;
    int depth = 0;
    bool in_str = false;
    while (p < end) {
        char c = *p;
        if (in_str) {
            if (c == '\\' && p + 1 < end) p += 2;
            else {
                if (c == '"') in_str = false;
                p++;
            }
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) {
                pr_buf_clear(out);
                pr_buf_append(out, start, (size_t)(p - start + 1));
                *is_complete = true;
                return true;
            }
        }
        p++;
    }
    /* Still streaming partial JSON */
    pr_buf_clear(out);
    pr_buf_append(out, start, (size_t)(end - start));
    *is_complete = false;
    return true;
}

int pr_count_tool_calls(const char *raw) {
    int n = 0;
    for (const char *p = raw; p && (p = strstr(p, "[TOOL_CALLS]")) != NULL; p++) n++;
    return n;
}

int pr_parse_tool_calls(const char *raw, PrToolCall *out, int max_calls) {
    if (!raw || !out || max_calls <= 0) return 0;
    const char *marker = "[TOOL_CALLS]";
    const size_t mlen = strlen(marker);
    int count = 0;

    const char *p = strstr(raw, marker);
    while (p && count < max_calls) {
        const char *chunk = p + mlen;
        const char *next = strstr(chunk, marker);
        const char *end = next ? next : (chunk + strlen(chunk));

        PrToolCall *tc = &out[count];
        memset(tc, 0, sizeof(*tc));

        const char *args_tag = strstr(chunk, "[ARGS]");
        if (args_tag && args_tag < end) {
            const char *cid_tag = strstr(chunk, "[CALL_ID]");
            if (cid_tag && cid_tag < args_tag) {
                trim_ws_copy(chunk, (size_t)(cid_tag - chunk), tc->name, sizeof(tc->name));
                trim_ws_copy(cid_tag + 9, (size_t)(args_tag - (cid_tag + 9)), tc->call_id, sizeof(tc->call_id));
            } else {
                trim_ws_copy(chunk, (size_t)(args_tag - chunk), tc->name, sizeof(tc->name));
            }
            const char *a_start = args_tag + 6;
            bool ok_complete = false;
            if (!extract_json_obj(a_start, end, &tc->args_json, &ok_complete)) {
                pr_buf_puts(&tc->args_json, "{}");
            }
            tc->complete = ok_complete;
        } else {
            /* Streaming tool name before [ARGS] arrived */
            const char *cid_tag = strstr(chunk, "[CALL_ID]");
            const char *name_end = (cid_tag && cid_tag < end) ? cid_tag : end;
            trim_ws_copy(chunk, (size_t)(name_end - chunk), tc->name, sizeof(tc->name));
            tc->complete = false;
        }
        /* Nano sometimes writes the name as more() */
        size_t nl = strlen(tc->name);
        if (nl > 2 && strcmp(tc->name + nl - 2, "()") == 0) tc->name[nl - 2] = '\0';

        if (tc->name[0]) count++;
        p = next;
    }
    return count;
}

void pr_finish_tool_calls(PrToolCall *calls, int n, bool cut_off) {
    for (int i = 0; i < n; i++) {
        PrToolCall *tc = &calls[i];
        if (tc->complete || (cut_off && i == n - 1)) continue;
        if (tc->args_json.len == 0) {
            pr_buf_puts(&tc->args_json, "{}");
            tc->complete = true;
        } else {
            tc->bad_args = true;
        }
    }
}

/* ---------- Filesystem & Path Helpers ---------- */

static bool mkdir_p(const char *path) {
    if (!path || !path[0]) return false;
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return false;
        *p = '/';
    }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}

/* Safely resolve `rel` strictly inside `t->workspace_real`.
 * If `allow_missing` is true, resolves the parent directory so new files can be created. */
static bool resolve_scoped_path(const PrTools *t, const char *rel, bool allow_missing,
                                char out_abs[1024], char out_rel[512]) {
    if (!t || !t->workspace_real[0]) return false;
    if (!rel) rel = "";
    while (*rel == '/' || (*rel == '.' && rel[1] == '/')) {
        if (*rel == '/') rel++;
        else rel += 2;
    }

    char joined[1024];
    if (rel[0]) snprintf(joined, sizeof(joined), "%s/%s", t->workspace_real, rel);
    else snprintf(joined, sizeof(joined), "%s", t->workspace_real);

    char resolved[PATH_MAX];
    if (realpath(joined, resolved) != NULL) {
        size_t rlen = strlen(t->workspace_real);
        if (strncmp(resolved, t->workspace_real, rlen) != 0 ||
            (resolved[rlen] != '\0' && resolved[rlen] != '/')) {
            return false; /* Escaped workspace */
        }
        snprintf(out_abs, 1024, "%s", resolved);
        if (out_rel) {
            const char *sub = resolved + rlen;
            if (*sub == '/') sub++;
            snprintf(out_rel, 512, "%s", sub);
        }
        return true;
    }

    if (!allow_missing) return false;

    /* Reject any `..` traversal segments for non-existent paths */
    const char *p = rel;
    while (*p) {
        if (p[0] == '.' && p[1] == '.' && (p[2] == '/' || p[2] == '\0')) return false;
        const char *sl = strchr(p, '/');
        if (!sl) break;
        p = sl + 1;
    }

    /* Walk up to the longest existing ancestor and verify realpath() stays strictly inside workspace_real
     * so symlinked subdirectories can NEVER escape the workspace on file creation. */
    char probe[1024];
    snprintf(probe, sizeof(probe), "%s", joined);
    char anc_real[PATH_MAX];
    const char *tail = "";
    size_t rlen = strlen(t->workspace_real);
    for (;;) {
        char *sl = strrchr(probe, '/');
        if (!sl || sl <= probe) return false;
        *sl = '\0';
        size_t plen = (size_t)(sl - probe);
        if (plen < rlen) return false;
        if (realpath(probe, anc_real) != NULL) {
            if (strncmp(anc_real, t->workspace_real, rlen) != 0 ||
                (anc_real[rlen] != '\0' && anc_real[rlen] != '/')) {
                return false; /* Ancestor symlink escapes workspace */
            }
            tail = joined + plen + 1;
            break;
        }
    }
    if (tail[0]) {
        snprintf(out_abs, 1024, "%s/%s", anc_real, tail);
    } else {
        snprintf(out_abs, 1024, "%s", anc_real);
    }
    if (out_rel) {
        const char *sub = out_abs + rlen;
        if (*sub == '/') sub++;
        snprintf(out_rel, 512, "%s", sub);
    }
    return true;
}

static void format_size(off_t sz, char out[32]) {
    if (sz < 1024) snprintf(out, 32, "%lld B", (long long)sz);
    else if (sz < 1024 * 1024) snprintf(out, 32, "%.1f KB", (double)sz / 1024.0);
    else snprintf(out, 32, "%.1f MB", (double)sz / (1024.0 * 1024.0));
}

static bool is_binary_sample(const char *data, size_t n) {
    size_t check = n < 4096 ? n : 4096;
    for (size_t i = 0; i < check; i++) {
        if (data[i] == '\0') return true;
    }
    return false;
}

/* The whole file or NULL, never a part of it: errno is EFBIG above max_bytes (0 = no limit) */
static char *read_entire_file(const char *path, size_t max_bytes, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    size_t n = (size_t)sz;
    if (max_bytes > 0 && n > max_bytes) { fclose(fp); errno = EFBIG; return NULL; }
    char *buf = malloc(n + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1, n, fp);
    bool failed = ferror(fp) != 0;
    fclose(fp);
    if (failed) { free(buf); errno = EIO; return NULL; }
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

/* Says why load_document_text returned NULL. Call it before anything that changes errno */
static void put_read_error(PrBuf *out, const char *rel, bool is_binary) {
    int err = errno;
    if (is_binary)         pr_buf_printf(out, "'%s' is a binary file. Use run_python or view_image.", rel);
    else if (err == EFBIG) pr_buf_printf(out, "Error: '%s' is too large for this tool (max %u MB). Use bash or run_python for it.",
                                         rel, PR_MAX_FILE_BYTES / (1024u * 1024u));
    else                   pr_buf_printf(out, "Error: cannot read '%s': %s", rel, strerror(err));
}

/* ---------- Lifecycle ---------- */

static void get_durable_app_data_dir(char *out, size_t cap) {
    const char *env = getenv("PR_APP_DATA_DIR");
    if (env && env[0]) {
        snprintf(out, cap, "%s", env);
    } else {
        const char *home = getenv("HOME");
        if (home && home[0]) snprintf(out, cap, "%s/Library/Application Support/poisson-rouge", home);
        else                 snprintf(out, cap, "/tmp/poisson-rouge-data");
    }
}

void pr_tools_set_workspace(PrTools *t, const char *workspace_root) {
    if (!t || !workspace_root || !workspace_root[0]) return;
    snprintf(t->workspace_root, sizeof(t->workspace_root), "%s", workspace_root);
    char real_buf[PATH_MAX];
    if (realpath(workspace_root, real_buf) != NULL) {
        snprintf(t->workspace_real, sizeof(t->workspace_real), "%s", real_buf);
    } else {
        snprintf(t->workspace_real, sizeof(t->workspace_real), "%s", workspace_root);
    }

    char hex[65];
    pr_sha256_hex(t->workspace_real, strlen(t->workspace_real), hex);
    memcpy(t->folder_hash, hex, 12);
    t->folder_hash[12] = '\0';

    char app_data[400];
    get_durable_app_data_dir(app_data, sizeof(app_data));
    char data_dir[480]; /* durable <AppData>/workspaces/<hash> */
    snprintf(data_dir, sizeof(data_dir), "%s/workspaces/%s", app_data, t->folder_hash);
    snprintf(t->memories_dir, sizeof(t->memories_dir), "%s/notes", data_dir);
    snprintf(t->kv_dir, sizeof(t->kv_dir), "%s/kv", data_dir);
    /* Keep ephemeral spills + Seatbelt run_python scratch in /tmp (never exposes $HOME to sandbox) */
    snprintf(t->scratch_dir, sizeof(t->scratch_dir), "/tmp/pr_research/%s/scratch", t->folder_hash);

    mkdir_p(t->memories_dir);
    mkdir_p(t->kv_dir);
    mkdir_p(t->scratch_dir);
    /* Resolve /tmp -> /private/tmp so macOS Seatbelt subpath rules match canonical paths */
    char scratch_real[PATH_MAX];
    if (realpath(t->scratch_dir, scratch_real) != NULL) {
        snprintf(t->scratch_dir, sizeof(t->scratch_dir), "%s", scratch_real);
    }
    /* Resume spill output IDs past any existing tool_NNNN.txt so relaunches never collide */
    int max_oid = 0;
    DIR *sd = opendir(t->scratch_dir);
    if (sd) {
        struct dirent *sde;
        while ((sde = readdir(sd)) != NULL) {
            int oid = 0;
            if (sscanf(sde->d_name, "tool_%d.txt", &oid) == 1 && oid > max_oid) {
                max_oid = oid;
            }
        }
        closedir(sd);
    }
    t->next_output_id = max_oid;

    t->more_rel[0] = '\0';
    t->n_read_stamps = 0;
    t->n_loaded_memories = 0;
    t->n_pending_unloads = 0;
}

void pr_tools_init(PrTools *t, const char *workspace_root, bool read_only_mode) {
    memset(t, 0, sizeof(*t));
    t->read_only_mode = read_only_mode;
    t->next_job_id = 1;
    pr_tools_set_workspace(t, workspace_root ? workspace_root : ".");
}

void pr_tools_destroy(PrTools *t) {
    if (!t) return;
    for (int i = 0; i < PR_MAX_BG_JOBS; i++) {
        if (t->jobs[i].active && !t->jobs[i].exited && t->jobs[i].pid > 0) {
            kill(-t->jobs[i].pid, SIGTERM);
            kill(t->jobs[i].pid, SIGTERM);
            waitpid(t->jobs[i].pid, NULL, WNOHANG);
        }
    }
    free(t->read_stamps);
    t->read_stamps = NULL;
    t->n_read_stamps = t->cap_read_stamps = 0;
}

static void poll_bg_jobs(PrTools *t) {
    for (int i = 0; i < PR_MAX_BG_JOBS; i++) {
        PrBgJob *j = &t->jobs[i];
        if (!j->active || j->exited || j->pid <= 0) continue;
        int st = 0;
        pid_t r = waitpid(j->pid, &st, WNOHANG);
        if (r == j->pid) {
            j->exited = true;
            if (WIFEXITED(st)) j->exit_code = WEXITSTATUS(st);
            else if (WIFSIGNALED(st)) j->exit_code = 128 + WTERMSIG(st);
            else j->exit_code = -1;
        }
    }
}

int pr_tools_active_jobs(PrTools *t) {
    if (!t) return 0;
    poll_bg_jobs(t);
    int n = 0;
    for (int i = 0; i < PR_MAX_BG_JOBS; i++) {
        if (t->jobs[i].active && !t->jobs[i].exited) n++;
    }
    return n;
}

/* ---------- Schema & System Prompt Builders ---------- */

void pr_tools_build_schema_json(const PrTools *t, PrBuf *out) {
    pr_buf_clear(out);
    pr_buf_puts(out, "[");
    pr_buf_puts(out,
        "{\"type\":\"function\",\"function\":{\"name\":\"list_dir\","
        "\"description\":\"List immediate subdirectories and files (with sizes) in a directory inside the workspace.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Relative directory path (empty for root)\"}}}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"file_map\","
        "\"description\":\"Map of any file with line numbers: functions and types with their comments, headings, keys, table columns, or sample lines where there is no structure. L10-40 is where a part starts and ends. With inside, it opens one part: the steps of a function, the keys inside a key, one section of a text.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Relative path to the file\"},"
        "\"inside\":{\"type\":\"integer\",\"description\":\"A line number: map only what is inside the part with this line\"},"
        "\"start_line\":{\"type\":\"integer\",\"description\":\"Show every entry from this line on, when the map did not fit in one result\"}},\"required\":[\"path\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"grep\","
        "\"description\":\"Search text files across the workspace (or a single file/line range) using literal text or POSIX extended regex (e.g. a|b). A folder search returns the best passages in full with line numbers, then other matching lines: passages with more of the searched words, or rarer ones, come first. Use glob (e.g. '*.md', '!*.html') to narrow. They may skip .git, build, weights, hidden and git-ignored files: to search one of those, give its path.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"pattern\":{\"type\":\"string\",\"description\":\"Text or POSIX extended regex pattern\"},"
        "\"path\":{\"type\":\"string\",\"description\":\"Optional relative subdirectory or file\"},"
        "\"glob\":{\"type\":\"string\",\"description\":\"Optional file filter for directory searches: a name ('*.md'), a path from the workspace root ('docs/**/*.md'), several ('{README.md,docs/a.md}'), or what to leave out ('!*.html')\"},"
        "\"ignore_case\":{\"type\":\"boolean\",\"description\":\"Case-insensitive match (default true)\"},"
        "\"context\":{\"type\":\"integer\",\"description\":\"Context lines before/after each match when searching one file (0-5, default 0)\"},"
        "\"start_line\":{\"type\":\"integer\",\"description\":\"Optional 1-indexed start line when searching a file\"},"
        "\"end_line\":{\"type\":\"integer\",\"description\":\"Optional 1-indexed inclusive end line when searching a file\"},"
        "\"max_results\":{\"type\":\"integer\",\"description\":\"Max matching lines to show (default 35, max 150)\"}},"
        "\"required\":[\"pattern\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"description\":\"Read a line range from a workspace file (supports code, markdown, CSV, JSON, logs, PDF, Word). Returns up to ~11 KB at once, so small files come whole; pass start_line/end_line for a section. If the file goes on, the result says with which start_line.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{\"type\":\"string\",\"description\":\"Relative path to the file\"},"
        "\"start_line\":{\"type\":\"integer\",\"description\":\"1-indexed start line (default 1)\"},"
        "\"end_line\":{\"type\":\"integer\",\"description\":\"1-indexed inclusive end line\"}},"
        "\"required\":[\"path\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"more\","
        "\"description\":\"Go on inside a line that was too long for one read_file result. Takes no arguments. For the next lines of a file use read_file with start_line.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"view_image\","
        "\"description\":\"Visually inspect a workspace image (PNG/JPEG/WebP/HEIC/GIF/TIFF) or a rendered PDF page using native Pixtral vision. Great for screenshots, UI layouts, charts, diagrams, and scanned PDFs.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{\"type\":\"string\",\"description\":\"Relative path to the image or PDF file in the workspace\"},"
        "\"page\":{\"type\":\"integer\",\"description\":\"1-indexed PDF page number (default 1, ignored for non-PDF images)\"}},"
        "\"required\":[\"path\"]}}},"
    );

    if (!t->read_only_mode) {
        pr_buf_puts(out,
            "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\","
            "\"description\":\"Replace an exact unique substring in a workspace file. Read the file first. For long blocks, put [upto] on its own line between a unique start anchor and unique end anchor in old.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
            "\"path\":{\"type\":\"string\",\"description\":\"Relative path to the file\"},"
            "\"old\":{\"type\":\"string\",\"description\":\"Exact unique text to replace (may contain [upto] span anchor)\"},"
            "\"new\":{\"type\":\"string\",\"description\":\"Replacement text\"}},"
            "\"required\":[\"path\",\"old\",\"new\"]}}},"

            "{\"type\":\"function\",\"function\":{\"name\":\"write_file\","
            "\"description\":\"Create a workspace file, or overwrite one that you have read.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
            "\"path\":{\"type\":\"string\",\"description\":\"Relative path to create or overwrite\"},"
            "\"content\":{\"type\":\"string\",\"description\":\"Full file content\"}},"
            "\"required\":[\"path\",\"content\"]}}},"
        );
    }

    pr_buf_puts(out,
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\","
        "\"description\":\"Run a shell command in the workspace. Set background=true for long-running servers/watchers; inspect or stop them with bash_status/bash_stop.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"command\":{\"type\":\"string\",\"description\":\"Shell command to execute\"},"
        "\"background\":{\"type\":\"boolean\",\"description\":\"Run detached in background (default false)\"},"
        "\"timeout_s\":{\"type\":\"integer\",\"description\":\"Foreground timeout in seconds (default 20, max " PR_STR(PR_MAX_COMMAND_SECONDS) ")\"}},"
        "\"required\":[\"command\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"bash_status\","
        "\"description\":\"Check running/exited status and recent output of background bash jobs (omit job_id to list all).\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"job_id\":{\"type\":\"integer\",\"description\":\"Optional specific job id\"}}}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"bash_stop\","
        "\"description\":\"Stop a background bash job by job_id.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"job_id\":{\"type\":\"integer\",\"description\":\"Job id to stop\"}},\"required\":[\"job_id\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"run_python\","
        "\"description\":\"Run a Python 3 snippet in a read-only macOS kernel sandbox (no network; DATA_DIR=workspace, SCRATCH_DIR=writable scratch). Ideal for bulk analysis, hashing, CSV/XLSX/JSON parsing.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"code\":{\"type\":\"string\",\"description\":\"Python 3 source code\"},"
        "\"timeout_s\":{\"type\":\"integer\",\"description\":\"Timeout in seconds (default 20, max " PR_STR(PR_MAX_COMMAND_SECONDS) ")\"}},"
        "\"required\":[\"code\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"save_memory\","
        "\"description\":\"Save, update, or append to your persistent operational memory for this workspace (stored in app data, separate from repo/vault files; persists across sessions; loaded by default, or set load=false to only save it). Put substantive facts, counts, decisions, and next steps directly in content — not just links to workspace files (you do not see the content of linked files).\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"name\":{\"type\":\"string\",\"description\":\"Short slug name (e.g. overview, architecture, findings)\"},"
        "\"title\":{\"type\":\"string\",\"description\":\"Human-readable title (optional when append=true or content starts with # Heading)\"},"
        "\"content\":{\"type\":\"string\",\"description\":\"Substantive operational markdown content (facts, counts, decisions, next steps — not bare file links)\"},"
        "\"append\":{\"type\":\"boolean\",\"description\":\"Append content to an existing memory instead of replacing it (default false). To replace one, load it first\"},"
        "\"load\":{\"type\":\"boolean\",\"description\":\"Keep this memory loaded (default true; set false to only save it)\"}},"
        "\"required\":[\"name\",\"content\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"edit_memory\","
        "\"description\":\"Correct a memory in place: replace an exact unique passage, or remove it with an empty new. Load the memory first.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"name\":{\"type\":\"string\",\"description\":\"Memory slug name\"},"
        "\"old\":{\"type\":\"string\",\"description\":\"Exact unique text to replace\"},"
        "\"new\":{\"type\":\"string\",\"description\":\"Replacement text\"}},"
        "\"required\":[\"name\",\"old\",\"new\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"delete_memory\","
        "\"description\":\"Delete a memory that is no longer needed (it goes to the macOS Trash). Load it first.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"Memory slug name\"}},\"required\":[\"name\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"load_memory\","
        "\"description\":\"Load a saved memory: returns its text, and keeps it in this chat, also after compaction, until you call unload_memory.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"Memory slug name\"}},\"required\":[\"name\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"unload_memory\","
        "\"description\":\"Unload a memory when you are finished with that topic. Frees context space; the memory stays saved.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"Memory slug name\"}},\"required\":[\"name\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"list_memories\","
        "\"description\":\"List persistent memory entries saved for this workspace with sizes and whether each is loaded.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"read_tool_output\","
        "\"description\":\"Read or search a saved full tool output by its numeric id (used when an earlier tool output was truncated or removed from this chat). With pattern: only the matching lines and their line numbers.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"id\":{\"type\":\"integer\",\"description\":\"Numeric tool output artifact id (e.g. 2)\"},"
        "\"pattern\":{\"type\":\"string\",\"description\":\"Optional text or POSIX extended regex to search for (ignores case)\"},"
        "\"start_line\":{\"type\":\"integer\",\"description\":\"1-indexed start line (default 1)\"},"
        "\"end_line\":{\"type\":\"integer\",\"description\":\"1-indexed inclusive end line (default: as much as fits)\"}},"
        "\"required\":[\"id\"]}}}"
    );

    pr_buf_puts(out, "]");
}

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    /* Put overview.md / index.md first */
    bool pa = (strcmp(sa, "overview.md") == 0 || strcmp(sa, "index.md") == 0);
    bool pb = (strcmp(sb, "overview.md") == 0 || strcmp(sb, "index.md") == 0);
    if (pa != pb) return pa ? -1 : 1;
    return strcmp(sa, sb);
}

/* Fast zero-fork reader for .git/HEAD -> "branch @ short_sha" (if workspace is a git repo) */
static void read_git_head_short(const char *ws_real, char *out, size_t out_cap) {
    out[0] = '\0';
    char head_path[1200];
    snprintf(head_path, sizeof(head_path), "%s/.git/HEAD", ws_real);
    FILE *f = fopen(head_path, "r");
    if (!f) return;
    char line[256] = {0};
    if (!fgets(line, sizeof(line), f)) { fclose(f); return; }
    fclose(f);
    size_t n = strlen(line);
    while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';

    if (strncmp(line, "ref: ", 5) == 0) {
        const char *ref = line + 5;
        const char *branch = (strncmp(ref, "refs/heads/", 11) == 0) ? (ref + 11) : ref;
        char ref_path[1400], sha[64] = {0};
        snprintf(ref_path, sizeof(ref_path), "%s/.git/%s", ws_real, ref);
        FILE *rf = fopen(ref_path, "r");
        if (rf) {
            if (fgets(sha, sizeof(sha), rf)) {
                sha[7] = '\0';
            }
            fclose(rf);
        }
        if (sha[0]) snprintf(out, out_cap, "%s @ %s", branch, sha);
        else        snprintf(out, out_cap, "%s", branch);
    } else if (n >= 7) {
        line[7] = '\0';
        snprintf(out, out_cap, "detached @ %s", line);
    }
}

/* Walk workspace (depth <= 3) for the compact list of Markdown notes */
static void collect_vault_md(const char *abs_dir, const char *rel_prefix, int depth,
                             char **out_list, int *io_count, int max_count) {
    if (depth > 3 || *io_count >= max_count) return;
    DIR *d = opendir(abs_dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && *io_count < max_count) {
        if (de->d_name[0] == '.') continue;
        if (strcmp(de->d_name, "build") == 0 || strcmp(de->d_name, "node_modules") == 0 ||
            strcmp(de->d_name, "weights") == 0) continue;
        char child_abs[1280], child_rel[512];
        snprintf(child_abs, sizeof(child_abs), "%s/%s", abs_dir, de->d_name);
        if (rel_prefix[0]) snprintf(child_rel, sizeof(child_rel), "%s/%s", rel_prefix, de->d_name);
        else               snprintf(child_rel, sizeof(child_rel), "%s", de->d_name);
        struct stat st;
        if (lstat(child_abs, &st) != 0 || S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            collect_vault_md(child_abs, child_rel, depth + 1, out_list, io_count, max_count);
        } else if (S_ISREG(st.st_mode)) {
            size_t l = strlen(de->d_name);
            if ((l > 3 && strcasecmp(de->d_name + l - 3, ".md") == 0) ||
                (l > 9 && strcasecmp(de->d_name + l - 9, ".markdown") == 0)) {
                out_list[(*io_count)++] = strdup(child_rel);
            }
        }
    }
    closedir(d);
}

/* Only what stays the same between chats: the engine state after reading it is saved and reused.
 * What changes goes in with a message (pr_tools_build_workspace_info, pr_tools_build_memory_list). */
void pr_tools_build_system_prompt(const PrTools *t, bool with_tools, PrBuf *out) {
    pr_buf_clear(out);
    const char *base = strrchr(t->workspace_real, '/');
    base = base ? (base + 1) : t->workspace_real;
    pr_buf_printf(out,
        "You are Poisson Rouge, a concise, technically rigorous local coding & research companion running on Apple Silicon.\n"
        "Workspace: '%s' (cwd: %s | %s mode).\n"
        "- Never invent facts, symbols, numbers, or paths.\n"
        "- Only cite file lines, counts, or command output directly visible in your current context.\n"
        "- Link vault notes with Obsidian-style [[Note]] (no .md extension) for whole notes, and [[Note#L42|short label]] or [[Note#L42-L60|short label]] (or [short label](path#L42-L60) for non-Markdown files) whenever citing a specific line or range — works in both Chat and vault .md notes with hover Quick-Peek and full-range highlight/jump. Avoid verbose parentheticals like '(file.md, lines X-Y)'.\n",
        base,
        t->workspace_real,
        t->read_only_mode ? "READ-ONLY SANDBOX" : "READ-WRITE"
    );
    if (!with_tools) {
        pr_buf_puts(out, "- Your tools are switched off: you cannot open files or run commands now.\n");
    } else {
        pr_buf_puts(out,
            "- Explore files directly with your tools. If an earlier tool output was removed or truncated, call read_tool_output(id), re-read/re-run, or state that it was not verified.\n"
            "- Don't read large files (>24 KB) from line 1 to the end: find the lines you need, then read only those with read_file(path, start_line, end_line). Use run_python for bulk aggregation/parsing.\n"
        );
        pr_buf_puts(out,
            "- Memory (save_memory, edit_memory, delete_memory, load_memory, unload_memory, list_memories) is your operational context across runs (stored in app data, NOT workspace files, always available even in read-only mode): put substantive facts, counts, decisions, and next steps directly inside memories — not just links to workspace files (you do not see the content of linked files). Before re-exploring this workspace, check the list of saved memories in the chat and call load_memory(name) for any relevant entry (its text then stays in this chat, also after compaction, until you call unload_memory).\n"
        );
    }
}

/* Git commit and up to 40 Markdown notes, sorted. Adds nothing if there are none. */
void pr_tools_build_workspace_info(const PrTools *t, PrBuf *out) {
    char git_info[128];
    read_git_head_short(t->workspace_real, git_info, sizeof(git_info));
    if (git_info[0]) pr_buf_printf(out, "[Git: %s]\n", git_info);

    char *md_list[40];
    int n_md = 0;
    collect_vault_md(t->workspace_real, "", 0, md_list, &n_md, 40);
    if (n_md > 0) {
        qsort(md_list, (size_t)n_md, sizeof(char *), cmp_str_ptr);
        pr_buf_printf(out, "[Vault Markdown notes (%d%s): ", n_md, n_md == 40 ? "+" : "");
        for (int i = 0; i < n_md; i++) {
            if (i > 0) pr_buf_puts(out, ", ");
            pr_buf_puts(out, md_list[i]);
            free(md_list[i]);
        }
        pr_buf_puts(out, "]\n");
    }
}

/* One line per saved memory */
void pr_tools_build_memory_list(const PrTools *t, PrBuf *out) {
    char **names = NULL;
    int n_mems = 0, cap = 0;
    bool complete = true;
    DIR *d = opendir(t->memories_dir);
    struct dirent *de;
    while (d && (de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l <= 3 || strcmp(de->d_name + l - 3, ".md") != 0) continue;
        if (n_mems == cap) {
            int grown_cap = cap ? cap * 2 : 64;
            char **grown = realloc(names, (size_t)grown_cap * sizeof(*names));
            if (!grown) { complete = false; break; }
            names = grown;
            cap = grown_cap;
        }
        char *name = strdup(de->d_name);
        if (!name) { complete = false; break; }
        names[n_mems++] = name;
    }
    if (d) closedir(d);

    if (n_mems == 0 && complete) {
        pr_buf_puts(out, "[Saved memories for this workspace now: none]\n");
    } else {
        qsort(names, (size_t)n_mems, sizeof(char *), cmp_str_ptr);
        pr_buf_puts(out, "[Saved memories for this workspace now (stored in app data, NOT inside the workspace folder — call load_memory(name) to read one, never read_file/grep/bash):\n");
        for (int i = 0; i < n_mems; i++) {
            char p[1024];
            snprintf(p, sizeof(p), "%s/%s", t->memories_dir, names[i]);
            char slug[128];
            size_t sl = strlen(names[i]) - 3;
            if (sl >= sizeof(slug)) sl = sizeof(slug) - 1;
            memcpy(slug, names[i], sl);
            slug[sl] = '\0';

            struct stat st;
            size_t fsz = (stat(p, &st) == 0 && st.st_size > 0) ? (size_t)st.st_size : 0;
            size_t est_tok = (fsz + 3u) / 4u;

            char title_line[96] = {0};
            char preview_line[84] = {0};
            FILE *nf = fopen(p, "rb");
            if (nf) {
                char line[256];
                int lno = 0;
                while (fgets(line, sizeof(line), nf) && lno < 12) {
                    lno++;
                    const char *s = line;
                    while (*s == ' ' || *s == '\t') s++;
                    size_t raw_l = strlen(s);
                    while (raw_l > 0 && (s[raw_l - 1] == '\n' || s[raw_l - 1] == '\r' || s[raw_l - 1] == ' ')) raw_l--;
                    if (raw_l == 0) continue;

                    if (!title_line[0] && s[0] == '#') {
                        const char *ts = s;
                        while (*ts == '#' || *ts == ' ' || *ts == '\t') ts++;
                        size_t tl = (size_t)((s + raw_l) - ts);
                        if (tl >= sizeof(title_line)) tl = sizeof(title_line) - 1;
                        memcpy(title_line, ts, tl);
                        title_line[tl] = '\0';
                        continue;
                    }
                    if (!preview_line[0]) {
                        const char *ps = s;
                        if (strncasecmp(ps, "summary:", 8) == 0) ps += 8;
                        while (*ps == '#' || *ps == '-' || *ps == '*' || *ps == '>' || *ps == ' ' || *ps == '\t') ps++;
                        size_t pl = (size_t)((s + raw_l) - ps);
                        if (pl == 0) continue;
                        bool trunc = false;
                        if (pl > 76) { pl = 76; trunc = true; }
                        size_t w = 0;
                        for (size_t k = 0; k < pl && w + 1 < sizeof(preview_line); k++) {
                            char c = ps[k];
                            preview_line[w++] = (c == '\t' || c == '\r' || c == '\n') ? ' ' : c;
                        }
                        if (trunc && w + 3 < sizeof(preview_line)) {
                            preview_line[w++] = '.';
                            preview_line[w++] = '.';
                            preview_line[w++] = '.';
                        }
                        preview_line[w] = '\0';
                        break;
                    }
                }
                fclose(nf);
            }

            if (title_line[0] && strcasecmp(title_line, slug) != 0) {
                if (preview_line[0]) {
                    pr_buf_printf(out, "  - %s: \"%s\" — %s (~%zu tok)\n", slug, title_line, preview_line, est_tok);
                } else {
                    pr_buf_printf(out, "  - %s: \"%s\" (~%zu tok)\n", slug, title_line, est_tok);
                }
            } else if (preview_line[0]) {
                pr_buf_printf(out, "  - %s — %s (~%zu tok)\n", slug, preview_line, est_tok);
            } else {
                pr_buf_printf(out, "  - %s (~%zu tok)\n", slug, est_tok);
            }
        }
        if (!complete) pr_buf_puts(out, "  (not complete: out of memory)\n");
        pr_buf_puts(out, "]\n");
    }
    for (int i = 0; i < n_mems; i++) free(names[i]);
    free(names);
}

/* ---------- Individual Tool Implementations ---------- */

typedef struct {
    char  name[256];
    bool  is_dir;
    off_t size;
} ListEntry;

static int cmp_list_entry(const void *a, const void *b) {
    const ListEntry *ea = (const ListEntry *)a;
    const ListEntry *eb = (const ListEntry *)b;
    if (ea->is_dir != eb->is_dir) return ea->is_dir ? -1 : 1;
    return strcasecmp(ea->name, eb->name);
}

static void exec_list_dir(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf path_arg = {0};
    pr_json_get_str(args_json, "path", &path_arg);
    const char *rel = path_arg.data ? path_arg.data : "";

    char abs_p[1024], norm_rel[512];
    if (!resolve_scoped_path(t, rel, false, abs_p, norm_rel)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "list_dir(%s) -> not found", rel);
        pr_buf_printf(&res->output, "Error: directory '%s' not found or outside workspace.", rel);
        pr_buf_free(&path_arg);
        return;
    }

    DIR *d = opendir(abs_p);
    if (!d) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "list_dir(%s) -> error", norm_rel);
        pr_buf_printf(&res->output, "Error: cannot open directory '%s': %s", norm_rel, strerror(errno));
        pr_buf_free(&path_arg);
        return;
    }

    ListEntry *items = NULL;
    size_t n = 0, cap = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (n >= cap) {
            cap = cap ? cap * 2 : 64;
            ListEntry *ni = realloc(items, cap * sizeof(ListEntry));
            if (!ni) break;
            items = ni;
        }
        ListEntry *e = &items[n];
        memset(e, 0, sizeof(*e));
        snprintf(e->name, sizeof(e->name), "%s", de->d_name);
        char fp[1400];
        snprintf(fp, sizeof(fp), "%s/%s", abs_p, de->d_name);
        struct stat st;
        if (lstat(fp, &st) == 0) {
            e->is_dir = S_ISDIR(st.st_mode);
            e->size = st.st_size;
        }
        n++;
    }
    closedir(d);

    if (n > 1) qsort(items, n, sizeof(ListEntry), cmp_list_entry);

    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "%s/ (%zu items)", norm_rel[0] ? norm_rel : ".", n);
    pr_buf_printf(&res->output, "Directory %s/ (%zu entries):\n", norm_rel[0] ? norm_rel : ".", n);
    for (size_t i = 0; i < n; i++) {
        if (items[i].is_dir) {
            pr_buf_printf(&res->output, "  [DIR]  %s/\n", items[i].name);
        } else {
            char sz[32];
            format_size(items[i].size, sz);
            pr_buf_printf(&res->output, "  [FILE] %s (%s)\n", items[i].name, sz);
        }
    }
    free(items);
    pr_buf_free(&path_arg);
}

#define PR_SEARCH_PIPE_BYTES 1048576u /* folder search: grep output kept in total */

static bool run_capture_argv_ex(const char *const *argv, const char *cwd, int timeout_s,
                                bool (*is_cancelled)(void *), void *cancel_ud,
                                PrBuf *out, int *out_exit, size_t max_line_bytes) {
    int pfd[2];
    if (pipe(pfd) != 0) return false;

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]); close(pfd[1]);
        return false;
    }
    if (pid == 0) {
        setpgid(0, 0);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) { dup2(devnull, STDIN_FILENO); close(devnull); }
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        if (cwd && cwd[0]) (void)chdir(cwd);
        execvp(argv[0], (char *const *)argv);
        _exit(127);
    }

    close(pfd[1]);
    int fl = fcntl(pfd[0], F_GETFL, 0);
    fcntl(pfd[0], F_SETFL, fl | O_NONBLOCK);

    double deadline = tools_now_ms() + (double)timeout_s * 1000.0;
    bool timed_out = false;
    bool cancelled = false;
    bool exited = false;
    bool pipe_eof = false;
    int status = 0;
    char tmp[4096];
    const size_t cap_bytes = (max_line_bytes > 0) ? PR_SEARCH_PIPE_BYTES : PR_MAX_OUTPUT_BYTES;
    size_t lost = 0;
    size_t cur_line_len = 0;
    bool line_clipped = false;

    for (;;) {
        if (!pipe_eof) {
            ssize_t n = read(pfd[0], tmp, sizeof(tmp));
            if (n > 0) {
                if (max_line_bytes == 0) {
                    if (out->len < cap_bytes) pr_buf_append(out, tmp, (size_t)n);
                    else lost += (size_t)n;
                } else if (out->len < cap_bytes) {
                    const char *p = tmp;
                    const char *end = tmp + n;
                    while (p < end && out->len < cap_bytes) {
                        const char *nl = memchr(p, '\n', (size_t)(end - p));
                        const char *seg_end = nl ? nl : end;
                        size_t seg_len = (size_t)(seg_end - p);
                        if (!line_clipped) {
                            if (cur_line_len + seg_len <= max_line_bytes) {
                                pr_buf_append(out, p, seg_len);
                                cur_line_len += seg_len;
                            } else {
                                size_t take = (max_line_bytes > cur_line_len) ? (max_line_bytes - cur_line_len) : 0;
                                while (take > 0 && ((unsigned char)p[take] & 0xC0u) == 0x80u) take--;
                                if (take > 0) pr_buf_append(out, p, take);
                                pr_buf_puts(out, "...");
                                cur_line_len = max_line_bytes;
                                line_clipped = true;
                            }
                        }
                        if (nl) {
                            pr_buf_append(out, "\n", 1);
                            cur_line_len = 0;
                            line_clipped = false;
                            p = nl + 1;
                        } else {
                            break;
                        }
                    }
                }
                continue;
            }
            if (n == 0) {
                pipe_eof = true;
            } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                pipe_eof = true;
            }
        }

        if (!exited) {
            pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid) exited = true;
        }
        if (exited && pipe_eof) break;

        if (is_cancelled && is_cancelled(cancel_ud)) {
            cancelled = true;
            kill(-pid, SIGKILL);
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            break;
        }
        if (tools_now_ms() > deadline) {
            timed_out = true;
            kill(-pid, SIGKILL);
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            break;
        }
        usleep(10000);
    }
    close(pfd[0]);

    if (lost > 0) { /* at the start, where Nano sees it even if the rest is shortened */
        PrBuf whole = {0};
        pr_buf_printf(&whole, "[The output is too long to keep: the last %zu bytes of output are missing. Write it to a file instead and read parts of that.]\n", lost);
        pr_buf_append(&whole, out->data, out->len);
        pr_buf_free(out);
        *out = whole;
    }
    if (cancelled) {
        pr_buf_puts(out, "\n[cancelled]");
        if (out_exit) *out_exit = -2;
        return false;
    }
    if (timed_out) {
        pr_buf_printf(out, "\n[timeout after %ds]", timeout_s);
        if (out_exit) *out_exit = -1;
        return false;
    }
    if (out_exit) {
        if (WIFEXITED(status)) *out_exit = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) *out_exit = 128 + WTERMSIG(status);
        else *out_exit = 0;
    }
    return true;
}

static bool run_capture_argv(const char *const *argv, const char *cwd, int timeout_s,
                             bool (*is_cancelled)(void *), void *cancel_ud,
                             PrBuf *out, int *out_exit) {
    return run_capture_argv_ex(argv, cwd, timeout_s, is_cancelled, cancel_ud, out, out_exit, 0);
}

static bool path_has_ext_ci(const char *path, const char *ext) {
    size_t pl = strlen(path), el = strlen(ext);
    return pl >= el && strcasecmp(path + pl - el, ext) == 0;
}

static bool is_word_path(const char *path) {
    return path_has_ext_ci(path, ".docx") || path_has_ext_ci(path, ".doc") || path_has_ext_ci(path, ".odt") || path_has_ext_ci(path, ".rtf");
}

/* The text of a workspace file. macOS makes it for PDF and Word files. */
static char *load_document_text(PrTools *t, const char *abs_p, size_t max_bytes, size_t *out_len, bool *out_binary) {
    if (out_binary) *out_binary = false;
    if (out_len) *out_len = 0;
    if (path_has_ext_ci(abs_p, ".pdf")) {
        char *text = pr_plat_pdf_text(abs_p, out_len);
        if (text) return text;
    } else if (is_word_path(abs_p)) {
        PrBuf text = {0};
        const char *argv[] = { "/usr/bin/textutil", "-convert", "txt", "-encoding", "UTF-8", "-stdout", abs_p, NULL };
        int ec = 0;
        run_capture_argv(argv, t->workspace_real, 12, t->is_cancelled, t->cancel_ud, &text, &ec);
        if (ec == 0 && text.data && !is_binary_sample(text.data, text.len)) {
            if (out_len) *out_len = text.len;
            return text.data;
        }
        pr_buf_free(&text);
    }
    size_t clen = 0;
    char *content = read_entire_file(abs_p, max_bytes, &clen);
    if (!content) return NULL;
    if (is_binary_sample(content, clen)) {
        free(content);
        if (out_binary) *out_binary = true;
        return NULL;
    }
    if (out_len) *out_len = clen;
    return content;
}

static bool is_code_path(const char *path) {
    static const char *const EXTS[] = { ".c", ".h", ".m", ".mm", ".cpp", ".hpp", ".metal", ".py", ".js", ".ts",
                                        ".tsx", ".rs", ".go", ".java", ".swift", ".sh" };
    for (size_t i = 0; i < sizeof(EXTS) / sizeof(EXTS[0]); i++) {
        if (path_has_ext_ci(path, EXTS[i])) return true;
    }
    return strcasecmp(path, "Makefile") == 0;
}

static void append_trimmed_snippet(PrBuf *out, const char *s, size_t len, size_t max_len) {
    while (len > 0 && (*s == ' ' || *s == '\t')) { s++; len--; }
    while (len > 0 && (s[len - 1] == '\r' || s[len - 1] == '\n' || s[len - 1] == ' ' || s[len - 1] == '\t')) len--;
    size_t n = (len > max_len) ? max_len : len;
    while (n > 0 && ((unsigned char)s[n] & 0xC0u) == 0x80u) n--;
    for (size_t i = 0; i < n; i++) {
        char c = (s[i] == '\t' || s[i] == '\r' || s[i] == '\n') ? ' ' : s[i];
        pr_buf_append(out, &c, 1);
    }
    if (len > n) pr_buf_puts(out, "...");
}

static void sanitize_slug(const char *in, char out[96]);

static bool match_saved_memory_hint(const PrTools *t, const char *path_arg, char out_slug[96]) {
    if (!t || !t->memories_dir[0] || !path_arg || !path_arg[0]) return false;
    const char *base = strrchr(path_arg, '/');
    base = base ? (base + 1) : path_arg;
    if (!base[0]) return false;
    sanitize_slug(base, out_slug);
    char mp[640];
    snprintf(mp, sizeof(mp), "%s/%s.md", t->memories_dir, out_slug);
    struct stat st;
    return (stat(mp, &st) == 0 && S_ISREG(st.st_mode));
}

/* ---------- file_map: the lines where something starts ----------
 *   - notes, web pages and a few others (MAP_STARTS): the headings, or the lines that begin in a known way
 *   - everything else, by layout instead of by language: a line with indented lines below it (function, type, table),
 *     one-line blocks, `key:` and [section]; classes, and whatever fills most of the file, also show what is directly inside
 *   - each part goes on until the next one; `inside` opens one and maps what is in it the same way
 *   - where that finds little (logs, tables, long stretches of a note): lines spread evenly over the file */

typedef struct {
    const char *p;
    size_t      len; /* without spaces at the end */
    size_t      ind; /* spaces and tabs at the start; == len for an empty line */
} MapLine;

typedef struct {
    int line;  /* index into the lines */
    int depth;
    int name;  /* the line with the name of a `typedef struct {` or the text of a heading; -1: none, -2: a sample line */
    int end;   /* the last line of it */
} MapEntry;

/* Files whose structure is not in their layout: how the lines begin where something starts */
typedef struct {
    const char *ext;
    const char *starts[7];
    bool notes;    /* also headings with a line of ==== below, and samples between far-apart headings */
    bool anywhere; /* not only at the beginning of a line */
} MapStarts;

#define MAP_HASHES { "# ", "## ", "### ", "#### ", "##### ", "###### " }
static const MapStarts MAP_STARTS[] = {
    { ".md",       MAP_HASHES, true, false },
    { ".markdown", MAP_HASHES, true, false },
    { ".txt",      MAP_HASHES, true, false },
    { ".pdf",      MAP_HASHES, true, false },
    { ".docx",     { NULL }, true, false },
    { ".doc",      { NULL }, true, false },
    { ".odt",      { NULL }, true, false },
    { ".rtf",      { NULL }, true, false },
    { ".rst",      { NULL }, true, false },
    { ".log",      { NULL }, true, false },
    { ".srt",      { NULL }, true, false },
    { ".vtt",      { NULL }, true, false },
    { ".org",      { "* ", "** ", "*** ", "**** " }, true, false },
    { ".tex",      { "\\part", "\\chapter", "\\section", "\\subsection", "\\subsubsection" }, true, false },
    { ".html",     { "<title", "<h1", "<h2", "<h3", "<h4", "<h5", "<h6" }, false, true },
    { ".htm",      { "<title", "<h1", "<h2", "<h3", "<h4", "<h5", "<h6" }, false, true },
    { ".ipynb",    { "\"# ", "\"## ", "\"### ", "\"def ", "\"class " }, false, false },
    { ".diff",     { "diff ", "+++ ", "@@ " }, false, false },
    { ".patch",    { "diff ", "+++ ", "@@ " }, false, false },
    { ".sql",      { "create " }, false, false },
    { ".ics",      { "dtstart", "summary:" }, false, false },
    { ".vcf",      { "fn:" }, false, false },
};

static bool map_word(const char *s, size_t len, const char *const *words, size_t n_words) {
    for (size_t i = 0; i < len;) {
        if (s[i] == '(' || s[i] == '{' || s[i] == '=') return false;
        size_t j = i;
        while (j < len && (isalnum((unsigned char)s[j]) || s[j] == '_')) j++;
        for (size_t w = 0; w < n_words; w++) {
            if (j - i == strlen(words[w]) && memcmp(s + i, words[w], j - i) == 0) return true;
        }
        i = j > i ? j : j + 1;
    }
    return false;
}

static bool map_is_comment(const char *s, size_t len) {
    return strchr("#*%;!", s[0]) || (len >= 2 && (!memcmp(s, "//", 2) || !memcmp(s, "/*", 2) || !memcmp(s, "--", 2)));
}

/* A divider like "---- Parsing ----" */
static bool map_is_banner(const char *s, size_t len) {
    size_t i = len >= 2 && (!memcmp(s, "/*", 2) || !memcmp(s, "//", 2) || !memcmp(s, "--", 2)) ? 2 : len > 0 && s[0] == '#';
    while (i < len && s[i] == ' ') i++;
    if (i == 0 || len - i < 3 || !strchr("-=*", s[i]) || s[i + 1] != s[i] || s[i + 2] != s[i]) return false;
    while (i < len && !isalpha((unsigned char)s[i])) i++;
    return i < len;
}

/* "key": or key: , but not x:=1, std::x or http:// */
static bool map_is_key(const char *s, size_t len) {
    size_t i = s[0] == '"', from = i;
    while (i < len && (isalnum((unsigned char)s[i]) || strchr("_-.$", s[i]))) i++;
    if (i == from) return false;
    if (from && i < len && s[i] == '"') i++;
    while (i < len && s[i] == ' ') i++;
    return i < len && s[i] == ':' && (i + 1 == len || s[i + 1] == ' ' || from);
}

/* "{" alone, or C++'s "private:", which have their own indentation */
static bool map_is_filler(const char *s, size_t len) {
    static const char *const WORDS[] = { "public:", "private:", "protected:" };
    for (size_t k = 0; k < 3; k++) if (len == strlen(WORDS[k]) && !memcmp(s, WORDS[k], len)) return true;
    return len == 1 && s[0] == '{';
}

static int map_next_line(const MapLine *l, int n, int i) {
    for (i++; i < n; i++) {
        const char *s = l[i].p + l[i].ind;
        size_t len = l[i].len - l[i].ind;
        if (len > 0 && s[0] != '#' && !map_is_filler(s, len)) break;
    }
    return i;
}

/* "=====" or "-----" below a title that is not longer */
static bool map_is_underline(const MapLine *title, const MapLine *l) {
    const char *s = l->p + l->ind;
    size_t len = l->len - l->ind, width = 0;
    if (len < 3 || !strchr("=-~^", s[0]) || title->len == title->ind) return false;
    for (size_t i = 1; i < len; i++) if (s[i] != s[0]) return false;
    for (size_t i = title->ind; i < title->len; i++) width += ((unsigned char)title->p[i] & 0xC0) != 0x80;
    return width <= len && title->p[title->ind] != s[0];
}

static int map_headings(const MapLine *l, int n, const MapStarts *st, bool inside, MapEntry *out) {
    int n_out = 0, i = 0;
    bool fenced = false;
    if (st->notes && !inside && n > 0 && l[0].len == 3 && !memcmp(l[0].p, "---", 3)) { /* the properties at the top of a note */
        for (i = 1; i < n && !(l[i].len == 3 && !memcmp(l[i].p, "---", 3)); i++) {}
        i = i < n ? i + 1 : 0;
    }
    for (int from = i; i < n; i++) {
        const char *s = l[i].p + l[i].ind, *end = l[i].p + l[i].len, *hit = NULL;
        if (end - s >= 3 && (!memcmp(s, "```", 3) || !memcmp(s, "~~~", 3)) && !(i > from && map_is_underline(&l[i - 1], &l[i]))) fenced = !fenced;
        if (fenced) continue;
        if (st->notes && i > from && map_is_underline(&l[i - 1], &l[i])) {
            if (n_out == 0 || out[n_out - 1].line != i - 1) out[n_out++] = (MapEntry){ i - 1, l[i].p[l[i].ind] != '=', -1, 0 };
            continue;
        }
        int level = 0;
        for (const char *q = s; q < end && !hit && (q == s || st->anywhere); q++) {
            for (size_t k = 0; k < 7 && st->starts[k] && !hit; k++) {
                size_t len = strlen(st->starts[k]);
                if ((size_t)(end - q) >= len && !strncasecmp(q, st->starts[k], len)) { hit = q; level = (int)k; }
            }
        }
        if (!hit) continue;
        int name = -1;
        if (st->anywhere) { /* <h2> alone on its line: the text is below */
            const char *close = memchr(hit, '>', (size_t)(end - hit));
            if (close && close + 1 == end) for (name = i + 1; name < n && l[name].len == l[name].ind;) name++;
            if (name == n) name = -1;
        }
        if (!strncmp(s, "## Page ", 8) && i + 1 < n) name = i + 1; /* of a PDF: what the page begins with */
        out[n_out++] = (MapEntry){ i, level, name, 0 };
    }
    return n_out;
}

/* The line that closes what starts at line i ("}" with the same indentation), or i if nothing is inside it, or -1 */
static int map_closing_line(const MapLine *l, int n, int i) {
    int next = map_next_line(l, n, i);
    if (next == n || l[next].ind <= l[i].ind) return i;
    for (int k = next; k < n; k++) {
        const char *s = l[k].p + l[k].ind;
        if (l[k].len > l[k].ind && l[k].ind == l[i].ind && strchr("})]", s[0]) && l[k].p[l[k].len - 1] != '{') return k;
    }
    return -1;
}

/* True if what starts at line i goes on for most of the file */
static bool map_fills_file(const MapLine *l, int n, int i) {
    int end = i;
    for (int k = map_next_line(l, n, i); k < n && l[k].ind > l[i].ind; k = map_next_line(l, n, k)) end = k;
    return (end - i) * 2 > n;
}

static int map_blocks(const MapLine *l, int n, bool header, bool code, bool inside, MapEntry *out) {
    static const char *const CONTAINERS[] = { "class", "interface", "impl", "trait", "extension", "namespace", "module", "protocol" };
    static const char *const STEPS[] = { "if", "else", "elif", "elsif", "elseif", "for", "foreach", "while", "until", "unless", "switch", "case", "try", "catch", "except", "finally", "with", "do" };
    static const struct { const char *open, *close; } LONG_COMMENTS[] = { { "/*", "*/" }, { "<!--", "-->" }, { "<#", "#>" }, { "--[[", "]]" }, { "#[=", "#]=" } };
    size_t level[8] = { SIZE_MAX }; /* the indentation at each depth */
    int top = 0, n_out = 0, i = 0;
    const char *in = NULL; /* what ends the comment or long string we are in */
    while (i < n && l[i].len == l[i].ind) i++;
    const char *start = i < n ? l[i].p + l[i].ind : "";
    bool markup = start[0] == '<' && strncmp(start, "<#", 2) != 0 && strncmp(start, "<?php", 5) != 0; /* XML: only its tags */
    if (i < n && l[i].len - l[i].ind == 1 && strchr("{[", l[i].p[l[i].ind])) i = map_next_line(l, n, i); /* JSON: start inside */
    for (; i < n; i++) {
        size_t ind = l[i].ind, len = l[i].len - ind;
        const char *s = l[i].p + ind;
        if (len == 0) continue;
        if (in) {
            if (memmem(s, len, in, strlen(in))) in = NULL;
            continue;
        }
        bool comment = map_is_comment(s, len);
        for (size_t k = 0; k < sizeof(LONG_COMMENTS) / sizeof(LONG_COMMENTS[0]) && !in; k++) {
            size_t open = strlen(LONG_COMMENTS[k].open);
            if (len < open || memcmp(s, LONG_COMMENTS[k].open, open) != 0) continue;
            comment = true;
            if (!memmem(s + open, len - open, LONG_COMMENTS[k].close, strlen(LONG_COMMENTS[k].close))) in = LONG_COMMENTS[k].close;
        }
        static const char *const QUOTES[] = { "\"\"\"", "'''" };
        for (int k = 0; k < 2 && !in; k++) {
            const char *q = memmem(s, len, QUOTES[k], 3);
            if (q && !memmem(q + 3, len - (size_t)(q + 3 - s), QUOTES[k], 3)) in = QUOTES[k];
        }

        if (comment) {
            if (ind <= level[0] && map_is_banner(s, len)) out[n_out++] = (MapEntry){ i, 0, -1, 0 };
            continue;
        }
        if (map_is_filler(s, len)) continue;
        while (top > 0 && ind < level[top]) top--;
        if (ind < level[0]) level[0] = ind;
        if (ind != level[top]) continue;
        if (strchr("{}])", s[0])) {
            MapEntry *e = n_out > 0 ? &out[n_out - 1] : NULL;
            if (s[0] == '}' && len > 2 && e && e->line < i && !strncmp(l[e->line].p + l[e->line].ind, "typedef", 7)) e->name = i;
            continue;
        }
        if (len >= 3 && (!memcmp(s, "\"\"\"", 3) || !memcmp(s, "'''", 3))) continue;
        if (markup && (s[0] != '<' || len < 2 || strchr("/!?", s[1]))) continue;
        size_t word = s[0] == '@';
        while (word < len && (isalnum((unsigned char)s[word]) || s[word] == '_' || s[word] == '.')) word++;
        if (s[0] == '@' && (word == len || s[word] == '(')) continue; /* says something about the line below */
        bool step = false; /* part of a program that runs from top to bottom */
        for (size_t k = 0; k < sizeof(STEPS) / sizeof(STEPS[0]) && !step; k++) step = word == strlen(STEPS[k]) && !strncasecmp(s, STEPS[k], word);
        if (step && !inside) continue;
        if (code && s[len - 1] == ':' && map_is_key(s, len)) continue; /* a label to jump to */
        if (inside && !step && strchr(",&|+=?", s[len - 1])) continue; /* a long statement, not a part */
        int next = map_next_line(l, n, i);
        bool block = next < n && l[next].ind > ind;
        const char *open = memchr(s, '{', len), *semi = NULL;
        if (inside && open && open - s >= 2 && !memcmp(open - 2, "= {", 3)) open = NULL; /* a variable */
        for (size_t k = 0; k < len; k++) if (s[k] == ';') semi = s + k;
        bool one_line = open && (s[len - 1] == '{' || memchr(open, '}', len - (size_t)(open - s))); /* also with an empty body */
        bool prototype = header && semi && memchr(s, '(', len) &&
                         (semi + 1 == s + len || memchr(semi, '/', len - (size_t)(semi - s)));
        bool section = s[0] == '[' && s[len - 1] == ']';
        if (!block && (markup || (!one_line && !prototype && !(top == 0 && (section || map_is_key(s, len)))))) continue;
        out[n_out++] = (MapEntry){ i, top, -1, 0 };
        if (block && top + 1 < (int)(sizeof(level) / sizeof(level[0])) &&
            (map_word(s, len, CONTAINERS, sizeof(CONTAINERS) / sizeof(CONTAINERS[0])) ||
             ((s[0] == '(' || !memchr(s, '(', len)) && map_fills_file(l, n, i)))) level[++top] = l[next].ind;
    }
    return n_out;
}

/* One line for each part of the file that has no entry yet: a question if there is one, else the first line with words */
static int map_samples(const MapLine *l, int n, MapEntry *out, int n_out) {
    int parts = n > 400 ? 16 : 8, n_entries = n_out, e = 0;
    for (int b = 0; b < parts; b++) {
        int lo = (int)((long)n * b / parts), hi = (int)((long)n * (b + 1) / parts), pick = -1;
        bool words = false;
        while (e < n_entries && out[e].line < lo) e++;
        if (e < n_entries && out[e].line < hi) continue;
        for (int i = lo; i < hi; i++) {
            const char *s = l[i].p + l[i].ind;
            size_t len = l[i].len - l[i].ind;
            if (len == 0 || !strncmp(s, "```", 3)) continue;
            if (!words) {
                size_t k = 0;
                while (k < len && !isalpha((unsigned char)s[k]) && (unsigned char)s[k] < 0x80) k++;
                words = k < len;
                if (pick < 0 || words) pick = i;
            }
            if (len <= 140 && (i == 0 || l[i - 1].len == l[i - 1].ind) &&
                (s[len - 1] == '?' || !strncmp(s, "User:", 5) || !strncmp(s, "You said:", 9))) { pick = i; break; }
        }
        if (pick >= 0) out[n_out++] = (MapEntry){ pick, 0, -2, pick };
    }
    return n_out;
}

static int cmp_map_entry(const void *a, const void *b) {
    return ((const MapEntry *)a)->line - ((const MapEntry *)b)->line;
}

/* The first sentence of the comment above an entry, or of the text that opens a Python function */
static void map_append_comment(const MapLine *l, int n, int i, PrBuf *out) {
    int from = i - 1, to = i;
    while (from >= 0 && l[from].len > l[from].ind && l[from].p[l[from].ind] == '@') { from--; to--; }
    while (from >= 0 && l[from].len > l[from].ind) {
        const char *s = l[from].p + l[from].ind;
        size_t len = l[from].len - l[from].ind;
        if (len >= 2 && from == to - 1 && !memcmp(s + len - 2, "*/", 2)) { /* up to where it opens */
            while (from >= 0 && !memmem(l[from].p, l[from].len, "/*", 2)) from--;
            if (from < 0 || memcmp(l[from].p + l[from].ind, "/*", 2) != 0) from = to;
            from--;
            break;
        }
        if (!map_is_comment(s, len) || (s[0] == '#' && len > 1 && s[1] != ' ')) break;
        from--;
    }
    from++;
    if (from >= to) {
        int next = map_next_line(l, n, i);
        const char *s = next < n ? l[next].p + l[next].ind : "";
        if (next >= n || l[next].len - l[next].ind < 4 || (memcmp(s, "\"\"\"", 3) != 0 && memcmp(s, "'''", 3) != 0)) return;
        from = next;
        to = next + 3 < n ? next + 3 : n;
    }
    PrBuf text = {0};
    for (int k = from; k < to && text.len < 200; k++) {
        const char *s = l[k].p + l[k].ind, *end = l[k].p + l[k].len;
        if (map_is_banner(s, (size_t)(end - s))) { text.len = 0; continue; }
        while (s < end && strchr("/*#!%;->\"' ", *s)) s++;
        if (s == end) { if (text.len) break; continue; }
        const char *close = from > i ? memmem(s, (size_t)(end - s), "\"\"\"", 3) : NULL;
        if (from > i && !close) close = memmem(s, (size_t)(end - s), "'''", 3);
        if (text.len) pr_buf_puts(&text, " ");
        pr_buf_append(&text, s, (size_t)((close ? close : end) - s));
        if (close) break;
    }
    size_t len = text.len;
    for (size_t k = 4; k + 1 < text.len; k++) {
        if (text.data[k] == '.' && text.data[k + 1] == ' ') { len = k; break; }
    }
    while (len > 0 && strchr("*/\"' .", text.data[len - 1])) len--;
    if (len > 0) {
        pr_buf_puts(out, "  — ");
        append_trimmed_snippet(out, text.data, len, 90);
    }
    pr_buf_free(&text);
}

/* Returns the index of the first entry that did not fit, or n_entries */
static int map_print(const MapLine *l, int n, const MapEntry *e, int n_entries, int first, int step, int base, bool indent, bool comments, size_t width, PrBuf *out) {
    const size_t budget = PR_MAX_TOOL_CHARS - 800; /* leaves room for the lines around it */
    for (int k = first; k < n_entries; k += step) {
        size_t before = out->len;
        const MapLine *m = &l[e[k].line];
        pr_buf_printf(out, "L%d", base + e[k].line + 1);
        if (e[k].end > e[k].line) pr_buf_printf(out, "-%d", base + e[k].end + 1);
        pr_buf_printf(out, ": %*s", indent ? e[k].depth * 2 : 0, "");
        append_trimmed_snippet(out, m->p + m->ind, m->len - m->ind, width);
        if (e[k].name >= 0) {
            pr_buf_puts(out, " ... ");
            append_trimmed_snippet(out, l[e[k].name].p, l[e[k].name].len, 60);
        }
        if (comments && e[k].name != -2) map_append_comment(l, n, e[k].line, out);
        pr_buf_puts(out, "\n");
        if (out->len > budget) {
            out->len = before;
            out->data[before] = '\0';
            return k;
        }
    }
    return n_entries;
}

static int map_entries(const char *rel, const MapStarts *st, const MapLine *l, int n, bool inside, MapEntry *e) {
    bool header = path_has_ext_ci(rel, ".h") || path_has_ext_ci(rel, ".hpp"), notes = st && st->notes;
    int found = st ? map_headings(l, n, st, inside, e) : 0;
    bool headings = notes || found > 0;
    if (!headings) found = map_blocks(l, n, header && !inside, is_code_path(rel) && !path_has_ext_ci(rel, "Makefile"), inside, e);
    for (int i = 0; i < found; i++) { /* each goes on until the next one that is not inside it, and its comment */
        int k = i + 1;
        while (k < found && e[k].depth > e[i].depth) k++;
        int end = k < found ? e[k].line - 1 : n - 1;
        while (end > e[i].line && (l[end].len == l[end].ind || (k < found && !notes && map_is_comment(l[end].p + l[end].ind, l[end].len - l[end].ind)))) end--;
        char c = l[e[i].line].p[l[e[i].line].ind];
        int closing = headings || c == '[' || map_is_comment(&c, 1) || c == '/' ? -1 : map_closing_line(l, n, e[i].line);
        e[i].end = closing >= 0 && closing < end ? closing : end;
    }
    return found;
}

static void map_file(const char *rel, const char *content, size_t clen, int start_line, int inside, PrToolResult *res) {
    int n = 1;
    for (size_t i = 0; i < clen; i++) n += content[i] == '\n';
    if (clen > 0 && content[clen - 1] == '\n') n--;
    MapLine *l = malloc((size_t)n * sizeof(*l) + 1);
    MapEntry *e = malloc(((size_t)n + 16) * sizeof(*e)); /* one per line, and the samples */
    if (!l || !e) {
        free(l); free(e);
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "file_map(%s) -> out of memory", rel);
        pr_buf_puts(&res->output, "Error: out of memory.");
        return;
    }
    const char *p = content;
    for (int i = 0; i < n; i++) {
        const char *nl = memchr(p, '\n', (size_t)(content + clen - p));
        const char *end = nl ? nl : content + clen;
        l[i] = (MapLine){ .p = p, .len = (size_t)(end - p) };
        while (l[i].len > 0 && isspace((unsigned char)p[l[i].len - 1])) l[i].len--;
        while (l[i].ind < l[i].len && (p[l[i].ind] == ' ' || p[l[i].ind] == '\t')) l[i].ind++;
        if (nl) p = nl + 1;
    }

    const MapStarts *st = NULL;
    for (size_t i = 0; i < sizeof(MAP_STARTS) / sizeof(MAP_STARTS[0]) && !st; i++) if (path_has_ext_ci(rel, MAP_STARTS[i].ext)) st = &MAP_STARTS[i];
    bool notes = st && st->notes;
    int n_found = map_entries(rel, st, l, n, false, e);
    const MapLine *all = l;
    int base = 0, n_all = n;
    while (inside > 0) { /* open the part with that line, then the part of it with that line, ... */
        int k = n_found - 1, at = inside - 1 - base;
        while (k >= 0 && (e[k].line > at || e[k].end < at)) k--;
        if (k < 0) break;
        bool found = e[k].line == at;
        int from = e[k].line + 1;
        n = e[k].end + 1 - from;
        l += from;
        base += from;
        n_found = map_entries(rel, st, l, n, true, e);
        if (found) break;
    }
    if (inside > 0 && base == 0) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "file_map(%s) -> no part with line %d", rel, inside);
        pr_buf_printf(&res->output, "Error: line %d is not in any part of '%s' (%d lines). Call file_map without inside to see them.", inside, rel, n_all);
        free((void *)all); free(e);
        return;
    }
    int n_entries = n_found;
    if (n_found == 0 || n_found < n / 200 || (n > 20 && (notes || n_found < 3))) { /* says too little about the file */
        n_entries = map_samples(l, n, e, n_found);
        qsort(e, (size_t)n_entries, sizeof(*e), cmp_map_entry);
    }

    int first = 0;
    while (first < n_entries && base + e[first].line + 1 < start_line) first++;
    size_t width = n_found == 0 ? 300 : 110; /* a table's header says what its columns are */
    PrBuf body = {0};
    bool comments = !notes && n_found > 0;
    int stop = map_print(l, n, e, n_entries, first, 1, base, !st, comments, width, &body);
    if (stop < n_entries && comments) { /* all entries matter more than the comments */
        body.len = 0;
        comments = false;
        stop = map_print(l, n, e, n_entries, first, 1, base, !st, false, width, &body);
    }
    int step = 1;
    if (start_line <= 1 && stop > 0 && n_entries / stop >= 4) { /* nobody reads that many results: show the whole file thinly */
        for (step = n_entries / stop; stop < n_entries; step++) {
            body.len = 0;
            stop = map_print(l, n, e, n_entries, 0, step + 1, base, !st, false, width, &body);
        }
    }

    pr_buf_printf(&res->output, "Map of %s (%d lines, %.1f KB)", rel, n_all, (double)clen / 1024.0);
    if (base > 0) pr_buf_printf(&res->output, ", inside L%d-%d", base, base + n);
    pr_buf_printf(&res->output, ": %d %s", n_found, notes ? "headings" : "entries");
    if (n_entries > n_found) pr_buf_printf(&res->output, ", plus sample lines (%d) from the parts without any", n_entries - n_found);
    if (!comments && !notes && n_found > 0) pr_buf_puts(&res->output, " (too many to add their comments)");
    pr_buf_puts(&res->output, "\n");
    if (body.len > 0) pr_buf_append(&res->output, body.data, body.len);
    if (step > 1) {
        pr_buf_printf(&res->output, "[Too many entries for a few results: this is one of every %d, over the whole file. "
                      "To see all of them from a line on, call file_map with path=\"%s\" and that start_line]\n", step, rel);
    } else if (stop < n_entries) {
        pr_buf_printf(&res->output, "[%d more entries: go on with file_map, path=\"%s\", start_line=%d",
                      n_entries - stop, rel, base + e[stop].line + 1);
        if (inside > 0) pr_buf_printf(&res->output, ", inside=%d", inside);
        pr_buf_puts(&res->output, "]\n");
    }
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "map %s (%d lines)", rel, n_all);
    pr_buf_free(&body);
    free((void *)all);
    free(e);
}

static void exec_file_map(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf path_arg = {0};
    pr_json_get_str(args_json, "path", &path_arg);
    if (!path_arg.data || !path_arg.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "file_map -> missing path");
        pr_buf_puts(&res->output, "Error: file_map requires 'path'.");
        pr_buf_free(&path_arg);
        return;
    }

    char abs_p[1024], norm_rel[512];
    if (!resolve_scoped_path(t, path_arg.data, false, abs_p, norm_rel)) {
        res->ok = false;
        char mslug[96];
        if (match_saved_memory_hint(t, path_arg.data, mslug)) {
            snprintf(res->summary, sizeof(res->summary), "file_map(%s) -> saved memory", path_arg.data);
            pr_buf_printf(&res->output,
                          "Error: '%s' is not a workspace file — it is a saved Memory in app data. Call load_memory('%s') instead.",
                          path_arg.data, mslug);
        } else {
            snprintf(res->summary, sizeof(res->summary), "file_map(%s) -> not found", path_arg.data);
            pr_buf_printf(&res->output, "Error: file '%s' not found inside workspace.", path_arg.data);
        }
        pr_buf_free(&path_arg);
        return;
    }

    size_t clen = 0;
    bool is_bin = false;
    char *content = load_document_text(t, abs_p, PR_MAX_FILE_BYTES, &clen, &is_bin);
    if (!content) {
        res->ok = false;
        put_read_error(&res->output, norm_rel, is_bin);
        snprintf(res->summary, sizeof(res->summary), "file_map(%s) -> %s", norm_rel, is_bin ? "binary" : "error");
        pr_buf_free(&path_arg);
        return;
    }

    int start_line = 1, inside = 0;
    pr_json_get_int(args_json, "start_line", &start_line);
    pr_json_get_int(args_json, "inside", &inside);
    map_file(norm_rel, content, clen, start_line, inside, res);
    snprintf(res->jump_path, sizeof(res->jump_path), "%s", norm_rel);
    res->jump_line = 1;
    free(content);
    pr_buf_free(&path_arg);
}

/* Strip leading PCRE inline flags like (?i) or (?im) so POSIX ERE regcomp/BSD grep behave consistently */
static const char *strip_pcre_inline_flags(const char *pat, bool *io_ignore_case) {
    if (!pat) return "";
    while (pat[0] == '(' && pat[1] == '?') {
        const char *q = pat + 2;
        bool valid = false;
        bool neg = false;
        bool saw_i = false, i_val = true;
        while (*q && *q != ')') {
            if (*q == '-') {
                neg = true;
            } else if (*q == 'i' || *q == 'm' || *q == 's' || *q == 'x') {
                valid = true;
                if (*q == 'i') { saw_i = true; i_val = !neg; }
            } else {
                valid = false;
                break;
            }
            q++;
        }
        if (!valid || *q != ')') break;
        if (saw_i && io_ignore_case) *io_ignore_case = i_val;
        pat = q + 1;
    }
    return pat;
}

/* Single-file fast pure-C regex/literal grep with context, line range, and full-file Match Density Map */
static void grep_single_file_smart(PrTools *t, const char *abs_p, const char *norm_rel,
                                   const char *pat, bool ignore_case, int context,
                                   int start_line, int end_line, int max_results, PrToolResult *res) {
    size_t clen = 0;
    bool is_bin = false;
    char *content = load_document_text(t, abs_p, PR_MAX_FILE_BYTES, &clen, &is_bin);
    if (!content) {
        res->ok = false;
        put_read_error(&res->output, norm_rel, is_bin);
        return;
    }

    pat = strip_pcre_inline_flags(pat, &ignore_case);
    if (!pat[0]) { /* only flags, such as "(?i)" */
        free(content);
        res->ok = false;
        pr_buf_puts(&res->output, "Error: the pattern is empty.");
        return;
    }
    regex_t rx;
    bool use_rx = false;
    int rflags = REG_EXTENDED | (ignore_case ? REG_ICASE : 0);
    if (regcomp(&rx, pat, rflags) == 0) use_rx = true;

    /* Index lines once */
    int cap_l = 256, n_lines = 0;
    const char **lptr = malloc((size_t)cap_l * sizeof(const char *));
    size_t *llen = malloc((size_t)cap_l * sizeof(size_t));
    if (!lptr || !llen) {
        if (use_rx) regfree(&rx);
        free(lptr); free(llen); free(content);
        res->ok = false;
        pr_buf_puts(&res->output, "Error: out of memory.");
        return;
    }
    const char *p = content, *cend = content + clen;
    while (p < cend) {
        if (n_lines >= cap_l) {
            cap_l *= 2;
            const char **np = realloc(lptr, (size_t)cap_l * sizeof(const char *));
            size_t *nl = realloc(llen, (size_t)cap_l * sizeof(size_t));
            if (!np || !nl) { if (use_rx) regfree(&rx); free(np ? np : lptr); free(nl ? nl : llen); free(content); return; }
            lptr = np; llen = nl;
        }
        const char *nl = memchr(p, '\n', (size_t)(cend - p));
        size_t len = nl ? (size_t)(nl - p) : (size_t)(cend - p);
        while (len > 0 && p[len - 1] == '\r') len--;
        lptr[n_lines] = p;
        llen[n_lines] = len;
        n_lines++;
        if (!nl) break;
        p = nl + 1;
    }

    int lo = (start_line > 1) ? (start_line - 1) : 0;
    int hi = (end_line > 0 && end_line <= n_lines) ? end_line : n_lines;
    if (lo > n_lines) lo = n_lines;

    /* Match density buckets for remaining hits across the entire file */
    int total_matches = 0;
    int shown_matches = 0;
    int first_hit_line = 0;
    int last_shown_line = 0;
    int last_emitted = -1;
    int rem_buckets[4] = {0, 0, 0, 0};
    int rem_start = 0;

    char *line_tmp = NULL;
    size_t line_tmp_cap = 0;

    for (int i = lo; i < hi; i++) {
        size_t len = llen[i];
        bool hit = false;
        size_t match_off = 0;
        if (len + 1 > line_tmp_cap) {
            line_tmp_cap = (len + 256) * 2;
            char *nt = realloc(line_tmp, line_tmp_cap);
            if (!nt) break;
            line_tmp = nt;
        }
        memcpy(line_tmp, lptr[i], len);
        line_tmp[len] = '\0';
        if (use_rx) {
            regmatch_t pm;
            if (regexec(&rx, line_tmp, 1, &pm, 0) == 0) {
                hit = true;
                match_off = (pm.rm_so > 0) ? (size_t)pm.rm_so : 0;
            }
        } else if (!ignore_case) {
            const char *m = strstr(line_tmp, pat);
            if (m) { hit = true; match_off = (size_t)(m - line_tmp); }
        } else {
            size_t nl = strlen(pat);
            for (size_t k = 0; k + nl <= len; k++) {
                size_t m = 0;
                while (m < nl && tolower((unsigned char)line_tmp[k + m]) == tolower((unsigned char)pat[m])) m++;
                if (m == nl) { hit = true; match_off = k; break; }
            }
        }
        if (!hit) continue;

        total_matches++;
        if (first_hit_line == 0) first_hit_line = i + 1;

        const size_t grep_budget = PR_MAX_TOOL_CHARS - 900u;
        if (shown_matches < max_results && res->output.len < grep_budget) {
            int c0 = (i - context > lo) ? (i - context) : lo;
            int c1 = (i + context < hi - 1) ? (i + context) : (hi - 1);
            if (last_emitted >= 0 && c0 > last_emitted + 1 && context > 0) {
                pr_buf_puts(&res->output, "--\n");
            }
            if (c0 <= last_emitted) c0 = last_emitted + 1;
            for (int j = c0; j <= c1; j++) {
                pr_buf_printf(&res->output, "%s:%d%c ", norm_rel, j + 1, (j == i) ? ':' : '-');
                if (j == i && llen[j] > 220 && match_off > 120) {
                    size_t ws = (match_off > 70) ? (match_off - 70) : 0;
                    while (ws < llen[j] && ((unsigned char)lptr[j][ws] & 0xC0u) == 0x80u) ws++;
                    pr_buf_puts(&res->output, "...");
                    append_trimmed_snippet(&res->output, lptr[j] + ws, llen[j] - ws, 210);
                } else {
                    append_trimmed_snippet(&res->output, lptr[j], llen[j], 220);
                }
                pr_buf_puts(&res->output, "\n");
                last_emitted = j;
            }
            shown_matches++;
            last_shown_line = i + 1;
            if (shown_matches == max_results || res->output.len >= grep_budget) rem_start = i + 1;
        } else {
            if (rem_start == 0) rem_start = i + 1;
            int span = hi - rem_start;
            int bi = (span > 0) ? (int)(((int64_t)(i - rem_start) * 4) / span) : 0;
            if (bi < 0) bi = 0;
            if (bi > 3) bi = 3;
            rem_buckets[bi]++;
        }
    }

    res->ok = true;
    if (total_matches == 0) {
        pr_buf_printf(&res->output, "No matches for '%s' in %s (L%d-L%d).", pat, norm_rel, lo + 1, hi);
    } else if (total_matches > shown_matches) {
        pr_buf_printf(&res->output,
                      "[Showing %d of %d total matches in %s (L%d..L%d). Remaining %d hits by range:",
                      shown_matches, total_matches, norm_rel, first_hit_line, last_shown_line,
                      total_matches - shown_matches);
        int span = hi - rem_start;
        for (int b = 0; b < 4; b++) {
            if (rem_buckets[b] == 0) continue;
            int b_lo = rem_start + (b * span) / 4 + 1;
            int b_hi = (b == 3) ? hi : (rem_start + ((b + 1) * span) / 4);
            pr_buf_printf(&res->output, " L%d-%d (%d)", b_lo, b_hi, rem_buckets[b]);
        }
        pr_buf_puts(&res->output, ". Use start_line/end_line or a narrower pattern to jump directly to later sections.]");
    } else {
        pr_buf_printf(&res->output, "[%d match%s in %s (L%d-L%d)]",
                      total_matches, total_matches == 1 ? "" : "es", norm_rel, lo + 1, hi);
    }

    if (first_hit_line > 0) {
        snprintf(res->jump_path, sizeof(res->jump_path), "%s", norm_rel);
        res->jump_line = first_hit_line;
    }

    free(line_tmp);
    if (use_rx) regfree(&rx);
    free(lptr);
    free(llen);
    free(content);
}

/* Parse `path:lineno:content` match lines from rg / BSD grep output. */
static bool parse_grep_match_line(const char *line, size_t len,
                                  const char **out_path, size_t *out_plen, int *out_lineno) {
    const char *end = line + len;
    const char *c1 = memchr(line, ':', len);
    if (!c1 || c1 == line) return false;
    const char *d = c1 + 1;
    if (d >= end || !isdigit((unsigned char)*d)) return false;
    int ln = 0;
    while (d < end && isdigit((unsigned char)*d)) {
        if (ln < 10000000) ln = ln * 10 + (*d - '0');
        d++;
    }
    if (d >= end || *d != ':') return false;
    const char *p = line;
    size_t plen = (size_t)(c1 - line);
    if (plen >= 2 && p[0] == '.' && p[1] == '/') { p += 2; plen -= 2; }
    *out_path = p;
    *out_plen = plen;
    *out_lineno = ln;
    return true;
}

/* ---------- Folder search: finds matching lines with grep, groups them into passages and puts the best first ---------- */

#define PR_SEARCH_MAX_TERMS   24
#define PR_SEARCH_PER_FILE    100      /* matching lines taken from one file */

typedef struct {
    const char *path;      /* into the raw grep output */
    const char *text;
    int         path_len, text_len;
    int         line;
    int         passage;
} SearchHit;

typedef struct {
    int      first_hit, n_hits;   /* range in FolderSearch.hits */
    int      line0, line1;
    uint32_t terms;               /* alternatives of the pattern found in the matching lines */
    uint32_t around;              /* and in the heading or path */
    double   score;
    PrBuf    heading;
    PrBuf    text;
} SearchPassage;

typedef struct {
    regex_t        terms[PR_SEARCH_MAX_TERMS];
    int            n_terms;
    PrBuf          raw;
    SearchHit     *hits;
    int            n_hits, cap_hits;
    SearchPassage *passages;      /* best first */
    int            n_passages, cap_passages;
    bool           partial;       /* stopped early: there may be more matches */
    bool           filtered;      /* some matches were in files the glob leaves out */
} FolderSearch;

static void folder_search_free(FolderSearch *s) {
    for (int i = 0; i < s->n_terms; i++) regfree(&s->terms[i]);
    for (int i = 0; i < s->n_passages; i++) {
        pr_buf_free(&s->passages[i].heading);
        pr_buf_free(&s->passages[i].text);
    }
    free(s->passages);
    free(s->hits);
    pr_buf_free(&s->raw);
}

/* "(a|b)|c" -> "(a|b)", "c". A pattern that is one group is opened first: "(a|b)" -> "a", "b". */
static void split_search_terms(FolderSearch *s, const char *pat, bool ignore_case) {
    size_t n = strlen(pat);
    for (int pass = 0; pass < 2; pass++) {
        int depth = 0;
        bool in_set = false, whole = n >= 2 && pat[0] == '(' && pat[1] != '?' && pat[n - 1] == ')';
        size_t start = 0;
        for (size_t i = 0; i <= n; i++) {
            char c = (i < n) ? pat[i] : '|';
            if (c == '\\' && i + 1 < n) { i++; continue; }
            if (i < n && in_set) { if (c == ']') in_set = false; continue; }
            if (c == '[') in_set = true;
            else if (c == '(') depth++;
            else if (c == ')') { depth--; if (depth == 0 && i + 1 < n) whole = false; }
            if (pass == 0 || c != '|' || (depth > 0 && i < n)) continue;
            size_t len = i - start;
            if (len > 0 && s->n_terms < PR_SEARCH_MAX_TERMS) {
                char *term = strndup(pat + start, len);
                int flags = REG_EXTENDED | REG_ENHANCED | (ignore_case ? REG_ICASE : 0);
                if (term && regcomp(&s->terms[s->n_terms], term, flags) == 0) s->n_terms++;
                free(term);
            }
            start = i + 1;
        }
        if (pass == 0 && whole && depth == 0) { pat++; n -= 2; }
    }
}

/* Which terms a line contains; out_off is where the first one starts. */
static uint32_t match_search_terms(const FolderSearch *s, const char *line, size_t len, size_t *out_off) {
    uint32_t found = 0;
    size_t off = len;
    char *z = strndup(line, len);
    for (int i = 0; z && i < s->n_terms; i++) {
        regmatch_t m;
        if (regexec(&s->terms[i], z, 1, &m, 0) != 0) continue;
        found |= 1u << i;
        if ((size_t)m.rm_so < off) off = (size_t)m.rm_so;
    }
    free(z);
    if (out_off) *out_off = (off < len) ? off : 0;
    return found;
}

/* Keeps the indentation; a long line is cut to the part around the match. */
static void append_line_around(PrBuf *out, const char *s, size_t len, size_t match_off, size_t max_len) {
    size_t from = (len > max_len && match_off > max_len / 2) ? match_off - max_len / 2 : 0;
    while (from < len && ((unsigned char)s[from] & 0xC0u) == 0x80u) from++;
    size_t n = (len - from > max_len) ? max_len : len - from;
    while (n > 0 && from + n < len && ((unsigned char)s[from + n] & 0xC0u) == 0x80u) n--;
    if (from > 0) pr_buf_puts(out, "...");
    pr_buf_append(out, s + from, n);
    if (from + n < len) pr_buf_puts(out, "...");
}

static int cmp_search_hit(const void *a, const void *b) {
    const SearchHit *x = a, *y = b;
    int n = (x->path_len < y->path_len) ? x->path_len : y->path_len;
    int c = memcmp(x->path, y->path, (size_t)n);
    if (c == 0) c = x->path_len - y->path_len;
    return c ? c : (x->line - y->line);
}

static int cmp_search_passage(const void *a, const void *b) {
    const SearchPassage *x = a, *y = b;
    if (x->score != y->score) return (x->score < y->score) ? 1 : -1;
    return x->first_hit - y->first_hit;
}

static bool same_search_file(const SearchHit *a, const SearchHit *b) {
    return a->path_len == b->path_len && memcmp(a->path, b->path, (size_t)a->path_len) == 0;
}

/* Cuts one file into passages and keeps those with a match. hits[h0..h1) are the matches of this file, by line.
 * A passage is a Markdown section or a block of code, at most 24 lines; longer ones are split at blank lines. */
static bool add_file_passages(FolderSearch *s, int h0, int h1, const char *content, size_t clen, uint32_t in_path) {
    char path[512];
    snprintf(path, sizeof(path), "%.*s", s->hits[h0].path_len, s->hits[h0].path);
    bool md = path_has_ext_ci(path, ".md"), code = is_code_path(path);
    bool fenced = false;
    const char *head = NULL, *next_head = NULL;
    size_t head_len = 0, next_head_len = 0;
    const char *p = content, *end = content ? content + clen : NULL;
    int line = 1, h = h0;

    while (h < h1) {
        /* One passage: lines [line..last], text [p..q) */
        const char *q = p;
        int last = line - 1;
        size_t bytes = 0;
        bool prev_blank = false;
        while (q && q < end) {
            const char *nl = memchr(q, '\n', (size_t)(end - q));
            size_t len = (size_t)((nl ? nl : end) - q);
            bool blank = strspn(q, " \t\r") >= len;
            bool starts = false;
            if (md && len >= 3 && memcmp(q, "```", 3) == 0) fenced = !fenced;
            else if (md && !fenced && q[0] == '#' && q[strspn(q, "#")] == ' ') starts = true;
            else if (code && (isalpha((unsigned char)q[0]) || q[0] == '_')) starts = last < line || prev_blank;
            int n = last - line + 1;
            if (n > 0 && ((starts && (md || n >= 4)) || n >= 24 || bytes > 1500 || (n >= 12 && prev_blank))) {
                if (md && len >= 3 && memcmp(q, "```", 3) == 0) fenced = !fenced; /* read again by the next passage */
                break;
            }
            if (starts) { next_head = q; next_head_len = len; if (n == 0) { head = q; head_len = len; } }
            bytes += (len > 400) ? 400 : len;
            prev_blank = blank;
            last++;
            q = nl ? nl + 1 : end;
        }
        bool from_file = last >= line;
        if (from_file && s->hits[h].line > last) {
            p = q; line = last + 1;
            if (next_head) { head = next_head; head_len = next_head_len; }
            continue;
        }

        if (s->n_passages == s->cap_passages) {
            int cap = s->cap_passages ? s->cap_passages * 2 : 64;
            SearchPassage *np = realloc(s->passages, (size_t)cap * sizeof(*np));
            if (!np) return false;
            s->passages = np; s->cap_passages = cap;
        }
        SearchPassage *ps = &s->passages[s->n_passages];
        memset(ps, 0, sizeof(*ps));
        ps->first_hit = h;
        ps->around = in_path;
        ps->line0 = ps->line1 = s->hits[h].line;
        if (!from_file) { /* file too big, or changed since grep read it: the line alone */
            ps->terms = match_search_terms(s, s->hits[h].text, (size_t)s->hits[h].text_len, NULL);
            pr_buf_printf(&ps->text, "L%d: %.*s\n", s->hits[h].line, s->hits[h].text_len, s->hits[h].text);
            s->hits[h++].passage = s->n_passages;
            ps->n_hits = 1;
            s->n_passages++;
            continue;
        }
        if (head) {
            ps->around |= match_search_terms(s, head, head_len, NULL);
            if (head < p) append_trimmed_snippet(&ps->heading, head, head_len, 100);
        }
        const char *l = p;
        int shown0 = 0;
        for (int ln = line; ln <= last; ln++) {
            const char *nl = memchr(l, '\n', (size_t)(end - l));
            size_t len = (size_t)((nl ? nl : end) - l);
            while (len > 0 && l[len - 1] == '\r') len--;
            size_t off = 0;
            bool hit = h < h1 && s->hits[h].line == ln;
            if (hit) {
                ps->terms |= match_search_terms(s, l, len, &off);
                s->hits[h++].passage = s->n_passages;
                ps->n_hits++;
            }
            if (strspn(l, " \t\r") < len) {
                pr_buf_printf(&ps->text, "L%d: ", ln);
                append_line_around(&ps->text, l, len, off, 400);
                pr_buf_append(&ps->text, "\n", 1);
                if (!shown0) shown0 = ln;
                ps->line1 = ln;
            }
            l = nl ? nl + 1 : end;
        }
        ps->line0 = shown0 ? shown0 : line;
        s->n_passages++;
        p = q; line = last + 1;
        if (next_head) { head = next_head; head_len = next_head_len; }
    }
    return true;
}

/* A term counts more the fewer passages contain it, so "ROCm" outweighs "the". */
static void rank_passages(FolderSearch *s) {
    double weight[PR_SEARCH_MAX_TERMS];
    for (int t = 0; t < s->n_terms; t++) {
        int df = 0;
        for (int i = 0; i < s->n_passages; i++) df += (s->passages[i].terms >> t) & 1u;
        weight[t] = log(1.0 + (double)s->n_passages / (df + 0.5));
    }
    for (int i = 0; i < s->n_passages; i++) {
        SearchPassage *p = &s->passages[i];
        p->score = 0.05 * ((p->n_hits < 6) ? p->n_hits : 6);
        for (int t = 0; t < s->n_terms; t++) {
            if ((p->terms >> t) & 1u) p->score += weight[t];
            if ((p->around >> t) & 1u) p->score += 0.5 * weight[t];
        }
    }
    qsort(s->passages, (size_t)s->n_passages, sizeof(*s->passages), cmp_search_passage);
}

typedef struct {
    char **v;
    int    n, cap;
} StrList;

static void str_list_free(StrList *l) {
    for (int i = 0; i < l->n; i++) free(l->v[i]);
    free(l->v);
}

/* Takes over str; NULL counts as out of memory. */
static bool str_list_add(StrList *l, char *str) {
    if (str && l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 16;
        char **nv = realloc(l->v, (size_t)cap * sizeof(*nv));
        if (!nv) { free(str); return false; }
        l->v = nv; l->cap = cap;
    }
    if (str) l->v[l->n++] = str;
    return str != NULL;
}

static char *str_join(const char *a, const char *b) {
    char *str = NULL;
    return asprintf(&str, "%s%s", a, b) < 0 ? NULL : str;
}

/* Every {a,b} group multiplies the number of patterns, and all of them go on one command line. */
#define PR_GLOB_MAX_PATTERNS 1000

/* Spells out {a,b} groups, which grep does not know. The patterns are paths from the workspace root;
 * a plain file name gets a leading "**" folder. Stops past PR_GLOB_MAX_PATTERNS. False: out of memory. */
static bool expand_glob(const char *glob, StrList *out) {
    if (out->n > PR_GLOB_MAX_PATTERNS) return true;
    const char *open = strchr(glob, '{'), *close = NULL;
    int depth = 0;
    for (const char *p = open; p && *p && !close; p++) {
        if (*p == '{') depth++;
        else if (*p == '}' && --depth == 0) close = p;
    }
    if (!close) {
        bool from_root = strchr(glob, '/') != NULL;
        while (strncmp(glob, "./", 2) == 0) glob += 2;
        if (glob[0] == '/') glob++;
        return str_list_add(out, str_join(from_root ? "" : "**/", glob));
    }
    const char *alt = open + 1;
    depth = 0;
    for (const char *p = alt; p <= close; p++) {
        if (*p == '{') depth++;
        else if (*p == '}' && p < close) depth--;
        else if (p == close || (*p == ',' && depth == 0)) {
            char *one = NULL;
            if (asprintf(&one, "%.*s%.*s%s", (int)(open - glob), glob, (int)(p - alt), alt, close + 1) < 0) return false;
            bool ok = expand_glob(one, out);
            free(one);
            if (!ok) return false;
            alt = p + 1;
        }
    }
    return true;
}

/* Compares folder by folder; "**" stands for any number of folders. Both strings are cut at '/' while comparing
 * and put back. in_folder: a pattern that names a folder also matches everything in it. */
static bool glob_matches(char *pat, char *path, bool in_folder) {
    size_t pat_len = strcspn(pat, "/"), name_len = strcspn(path, "/");
    bool pat_ends = !pat[pat_len], path_ends = !path[name_len];
    if (pat_len == 2 && pat[0] == '*' && pat[1] == '*') {
        if (pat_ends) return true;
        for (char *p = path; p; ) {
            if (glob_matches(pat + 3, p, in_folder)) return true;
            p = strchr(p, '/');
            if (p) p++;
        }
        return false;
    }
    pat[pat_len] = path[name_len] = '\0';
    bool same = fnmatch(pat, path, 0) == 0;
    if (!pat_ends) pat[pat_len] = '/';
    if (!path_ends) path[name_len] = '/';
    if (!same) return false;
    if (pat_ends) return path_ends || in_folder;
    return !path_ends && glob_matches(pat + pat_len + 1, path + name_len + 1, in_folder);
}

/* Runs rg or grep into s->raw. Grep only filters by file name, so the caller still checks the whole path.
 * False: out of memory. */
static bool run_folder_grep(PrTools *t, const char *pat, bool icase, const char *rel, const StrList *globs, bool exclude,
                            FolderSearch *s) {
    const char *rg_bin = NULL;
    if (access("/opt/homebrew/bin/rg", X_OK) == 0) rg_bin = "/opt/homebrew/bin/rg";
    else if (access("/usr/local/bin/rg", X_OK) == 0) rg_bin = "/usr/local/bin/rg";

    char per_file[16];
    snprintf(per_file, sizeof(per_file), "%d", PR_SEARCH_PER_FILE);
    const char *rg_args[] = { rg_bin, "--no-heading", "--with-filename", "--line-number", "--color=never",
                              "--max-count", per_file, NULL };
    const char *grep_args[] = { "/usr/bin/grep", "-rnEI", "-m", per_file, "--exclude-dir=.git", "--exclude-dir=build",
                                "--exclude-dir=weights", NULL };
    StrList args = {0};
    bool ok = true;
    for (const char **a = rg_bin ? rg_args : grep_args; ok && *a; a++) ok = str_list_add(&args, strdup(*a));
    for (int i = 0; ok && i < globs->n; i++) {
        const char *g = globs->v[i];
        if (rg_bin) ok = str_list_add(&args, str_join(exclude ? "--glob=!" : "--glob=", g));
        else if (!exclude) ok = str_list_add(&args, str_join("--include=", strrchr(g, '/') ? strrchr(g, '/') + 1 : g));
        else if (strncmp(g, "**/", 3) == 0 && !strchr(g + 3, '/')) ok = str_list_add(&args, str_join("--exclude=", g + 3));
    }
    if (ok && icase) ok = str_list_add(&args, strdup("-i"));
    ok = ok && str_list_add(&args, strdup("--")) && str_list_add(&args, strdup(pat)) &&
         str_list_add(&args, strdup(rel[0] ? rel : "."));
    const char **argv = ok ? calloc((size_t)args.n + 1, sizeof(*argv)) : NULL;
    if (argv) {
        for (int i = 0; i < args.n; i++) argv[i] = args.v[i];
        int ec = 0;
        s->partial = !run_capture_argv_ex(argv, t->workspace_real, 12, t->is_cancelled, t->cancel_ud, &s->raw, &ec, 240u) ||
                     s->raw.len >= PR_SEARCH_PIPE_BYTES;
    }
    free(argv);
    str_list_free(&args);
    return argv != NULL;
}

/* Takes the matching lines out of s->raw, without the files the glob leaves out. False: out of memory. */
static bool collect_search_hits(FolderSearch *s, const StrList *globs, bool exclude) {
    if (!s->raw.data) return true;
    const char *end = s->raw.data + s->raw.len;
    for (const char *p = s->raw.data; p < end; ) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t len = (size_t)((nl ? nl : end) - p), plen = 0;
        const char *path = NULL;
        int line = 0;
        if (parse_grep_match_line(p, len, &path, &plen, &line)) {
            if (globs->n > 0) {
                char *name = strndup(path, plen);
                if (!name) return false;
                bool match = false;
                for (int i = 0; i < globs->n && !match; i++) match = glob_matches(globs->v[i], name, exclude);
                free(name);
                if (match == exclude) {
                    s->filtered = true;
                    if (!nl) break;
                    p = nl + 1;
                    continue;
                }
            }
            if (s->n_hits == s->cap_hits) {
                int cap = s->cap_hits ? s->cap_hits * 2 : 256;
                SearchHit *nh = realloc(s->hits, (size_t)cap * sizeof(*nh));
                if (!nh) return false;
                s->hits = nh; s->cap_hits = cap;
            }
            const char *text = memchr(path + plen + 1, ':', (size_t)(p + len - (path + plen + 1))) + 1;
            s->hits[s->n_hits++] = (SearchHit){ .path = path, .path_len = (int)plen, .line = line,
                                                .text = text, .text_len = (int)(p + len - text) };
        }
        if (!nl) break;
        p = nl + 1;
    }
    return true;
}

/* False: out of memory. No hits: s->raw holds what grep printed, if anything. */
static bool folder_search(PrTools *t, const char *pat, bool ignore_case, const char *rel, const char *glob,
                          FolderSearch *s) {
    memset(s, 0, sizeof(*s));
    bool icase = ignore_case;
    const char *bare = strip_pcre_inline_flags(pat, &icase);
    bool exclude = glob && glob[0] == '!' && glob[1];
    StrList globs = {0};
    bool ok = true;
    if (glob && glob[0]) {
        size_t len = strlen(glob);
        char *whole = str_join(glob + exclude, glob[len - 1] == '/' ? "**" : ""); /* "docs/": all in it */
        ok = whole && expand_glob(whole, &globs);
        free(whole);
    }
    if (ok && globs.n > PR_GLOB_MAX_PATTERNS) {
        pr_buf_printf(&s->raw, "Error: the {a,b} groups in glob make more than %d patterns. Nothing was searched.",
                      PR_GLOB_MAX_PATTERNS);
    } else if (ok) {
        ok = run_folder_grep(t, bare, icase, rel, &globs, exclude, s) && collect_search_hits(s, &globs, exclude);
    }
    str_list_free(&globs);
    if (!ok || s->n_hits == 0) return ok;
    qsort(s->hits, (size_t)s->n_hits, sizeof(*s->hits), cmp_search_hit);
    split_search_terms(s, bare, icase);

    size_t loaded = 0;
    for (int h0 = 0, h1; h0 < s->n_hits; h0 = h1) {
        for (h1 = h0 + 1; h1 < s->n_hits && same_search_file(&s->hits[h0], &s->hits[h1]); h1++) {}
        char abs_p[1400];
        snprintf(abs_p, sizeof(abs_p), "%s/%.*s", t->workspace_real, s->hits[h0].path_len, s->hits[h0].path);
        struct stat st;
        size_t clen = 0;
        char *content = NULL;
        if (stat(abs_p, &st) == 0 && S_ISREG(st.st_mode) && st.st_size <= 2 * 1024 * 1024 && loaded < 64u * 1024 * 1024) {
            content = read_entire_file(abs_p, 2 * 1024 * 1024, &clen);
            loaded += clen;
        }
        uint32_t in_path = match_search_terms(s, s->hits[h0].path, (size_t)s->hits[h0].path_len, NULL);
        bool ok = add_file_passages(s, h0, h1, content, clen, in_path);
        free(content);
        if (!ok) return false;
    }
    rank_passages(s);
    return true;
}

typedef struct {
    const SearchHit *hit;
    int total, shown;
} SearchFileCount;

static int cmp_search_file_left(const void *a, const void *b) {
    const SearchFileCount *x = a, *y = b;
    int lx = x->total - x->shown, ly = y->total - y->shown;
    return (lx != ly) ? (ly - lx) : cmp_search_hit(x->hit, y->hit);
}

/* The best passages in full, then single lines of the next ones, then which files have more. */
static void format_folder_search(const FolderSearch *s, int max_results, PrBuf *out) {
    const size_t passage_budget = 4500, total_budget = 6500;
    int shown = 0, full = 0;
    bool *hit_shown = calloc((size_t)s->n_hits, sizeof(bool));
    if (!hit_shown) { pr_buf_puts(out, "Error: out of memory."); return; }

    for (; full < s->n_passages && full < 5 && shown < max_results; full++) {
        const SearchPassage *p = &s->passages[full];
        if (full > 0 && (p->score < 0.4 * s->passages[0].score || out->len + p->text.len > passage_budget)) break;
        const SearchHit *h = &s->hits[p->first_hit];
        pr_buf_printf(out, "== %.*s L%d-L%d", h->path_len, h->path, p->line0, p->line1);
        if (p->heading.len) pr_buf_printf(out, " (in: %s)", p->heading.data);
        pr_buf_printf(out, "\n%s", p->text.data ? p->text.data : "");
        for (int i = 0; i < p->n_hits; i++) hit_shown[p->first_hit + i] = true;
        shown += p->n_hits;
    }
    bool titled = false;
    for (int i = full; i < s->n_passages && shown < max_results && out->len < total_budget; i++) {
        const SearchPassage *p = &s->passages[i];
        for (int k = 0; k < p->n_hits && shown < max_results && out->len < total_budget; k++) {
            const SearchHit *h = &s->hits[p->first_hit + k];
            if (!titled) pr_buf_puts(out, "== Other matching lines\n");
            titled = true;
            pr_buf_printf(out, "%.*s:%d: ", h->path_len, h->path, h->line);
            append_trimmed_snippet(out, h->text, (size_t)h->text_len, 160);
            pr_buf_append(out, "\n", 1);
            hit_shown[p->first_hit + k] = true;
            shown++;
        }
    }

    SearchFileCount *files = calloc((size_t)s->n_hits, sizeof(*files));
    int n_files = 0;
    bool capped = s->partial;
    for (int i = 0; files && i < s->n_hits; i++) {
        if (i == 0 || !same_search_file(&s->hits[i - 1], &s->hits[i])) files[n_files++].hit = &s->hits[i];
        files[n_files - 1].total++;
        files[n_files - 1].shown += hit_shown[i];
        if (files[n_files - 1].total >= PR_SEARCH_PER_FILE) capped = true;
    }
    pr_buf_printf(out, "[Showing %d of %d%s matching line%s in %d file%s, best first.", shown, s->n_hits, capped ? "+" : "",
                  s->n_hits == 1 ? "" : "s", n_files, n_files == 1 ? "" : "s");
    if (shown < s->n_hits && files) {
        qsort(files, (size_t)n_files, sizeof(*files), cmp_search_file_left);
        pr_buf_puts(out, " More in:");
        int i = 0;
        for (; i < n_files && i < 10 && files[i].total > files[i].shown; i++) {
            pr_buf_printf(out, "%s %.*s (%d)", i ? "," : "", files[i].hit->path_len, files[i].hit->path,
                          files[i].total - files[i].shown);
        }
        int rest = 0;
        for (; i < n_files; i++) rest += files[i].total > files[i].shown;
        if (rest > 0) pr_buf_printf(out, ", +%d more files", rest);
        pr_buf_puts(out, ".");
    }
    if (s->partial) pr_buf_puts(out, " The search was stopped early, so matches may be missing: narrow it with path= or glob=.");
    pr_buf_puts(out, "]");
    free(files);
    free(hit_shown);
}

int pr_tools_search(PrTools *t, const char *pattern, PrSearchHit **out, bool *more) {
    FolderSearch s;
    int n = 0;
    *out = NULL;
    *more = false;
    if (!strip_pcre_inline_flags(pattern, NULL)[0]) return 0;
    bool ok = folder_search(t, pattern, true, "", NULL, &s);
    PrSearchHit *list = ok && s.n_hits > 0 ? calloc((size_t)s.n_hits, sizeof(PrSearchHit)) : NULL;
    *more = !ok || s.partial || (s.n_hits > 0 && !list);
    for (int i = 0; list && i < s.n_passages; i++) {
        for (int k = 0; k < s.passages[i].n_hits; k++) {
            const SearchHit *h = &s.hits[s.passages[i].first_hit + k];
            PrSearchHit *o = &list[n];
            if ((size_t)h->path_len >= sizeof(o->rel)) { *more = true; continue; }
            snprintf(o->rel, sizeof(o->rel), "%.*s", h->path_len, h->path);
            o->line = h->line;
            PrBuf text = {0};
            append_trimmed_snippet(&text, h->text, (size_t)h->text_len, sizeof(o->text) - 4);
            snprintf(o->text, sizeof(o->text), "%s", text.data ? text.data : "");
            pr_buf_free(&text);
            n++;
        }
    }
    for (int i = 0, in_file = 0; ok && i < s.n_hits; i++) { /* sorted by file */
        in_file = (i > 0 && same_search_file(&s.hits[i - 1], &s.hits[i])) ? in_file + 1 : 1;
        if (in_file >= PR_SEARCH_PER_FILE) *more = true;
    }
    folder_search_free(&s);
    *out = list;
    return n;
}

static void exec_grep(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf pat = {0}, path_arg = {0}, glob_arg = {0};
    bool ignore_case = true;
    int context = 0, start_line = 0, end_line = 0, max_results = 35;
    pr_json_get_str(args_json, "pattern", &pat);
    pr_json_get_str(args_json, "path", &path_arg);
    pr_json_get_str(args_json, "glob", &glob_arg);
    pr_json_get_bool(args_json, "ignore_case", &ignore_case);
    pr_json_get_int(args_json, "context", &context);
    pr_json_get_int(args_json, "start_line", &start_line);
    pr_json_get_int(args_json, "end_line", &end_line);
    pr_json_get_int(args_json, "max_results", &max_results);

    if (context < 0) context = 0;
    if (context > 5) context = 5;
    if (max_results < 1) max_results = 35;
    if (max_results > 150) max_results = 150;

    if (!strip_pcre_inline_flags(pat.data, NULL)[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "grep -> missing pattern");
        pr_buf_puts(&res->output, "Error: grep requires a non-empty 'pattern'.");
        goto done;
    }

    char abs_p[1024], norm_rel[512];
    const char *rel = path_arg.data ? path_arg.data : "";
    if (!resolve_scoped_path(t, rel, false, abs_p, norm_rel)) {
        res->ok = false;
        char mslug[96];
        if (match_saved_memory_hint(t, rel, mslug)) {
            snprintf(res->summary, sizeof(res->summary), "grep(%s) -> saved memory", pat.data);
            pr_buf_printf(&res->output,
                          "Error: '%s' is not a workspace file — it is a saved Memory in app data. Call load_memory('%s') instead.",
                          rel, mslug);
        } else {
            snprintf(res->summary, sizeof(res->summary), "grep(%s) -> bad path", pat.data);
            pr_buf_printf(&res->output, "Error: path '%s' not found inside workspace.", rel);
        }
        goto done;
    }

    struct stat st;
    if (stat(abs_p, &st) == 0 && S_ISREG(st.st_mode)) {
        grep_single_file_smart(t, abs_p, norm_rel, pat.data, ignore_case, context,
                               start_line, end_line, max_results, res);
        snprintf(res->summary, sizeof(res->summary), "grep \"%s\" in %s", pat.data, norm_rel);
        goto done;
    }

    FolderSearch s;
    res->ok = folder_search(t, pat.data, ignore_case, norm_rel, glob_arg.data, &s);
    if (!res->ok) {
        pr_buf_puts(&res->output, "Error: out of memory.");
    } else if (s.n_hits > 0) {
        format_folder_search(&s, max_results, &res->output);
        const SearchHit *best = &s.hits[s.passages[0].first_hit];
        snprintf(res->jump_path, sizeof(res->jump_path), "%.*s", best->path_len, best->path);
        res->jump_line = best->line;
    } else if (s.raw.len > 0 && !s.filtered) { /* what grep complained about, e.g. a broken pattern */
        pr_buf_append(&res->output, s.raw.data, (s.raw.len < 1500) ? s.raw.len : 1500);
    } else {
        pr_buf_printf(&res->output, "No matches for '%s'", pat.data);
        if (glob_arg.len > 0) pr_buf_printf(&res->output, " in the files that glob '%s' selects", glob_arg.data);
        pr_buf_puts(&res->output, s.partial ? ", but the search was stopped early: narrow it with path= or glob=." : ".");
    }
    folder_search_free(&s);
    snprintf(res->summary, sizeof(res->summary), "grep \"%s\"%s%s",
             pat.data, norm_rel[0] ? " in " : "", norm_rel);

done:
    pr_buf_free(&pat);
    pr_buf_free(&path_arg);
    pr_buf_free(&glob_arg);
}

void pr_tools_clear_read_stamps(PrTools *t) {
    if (!t) return;
    t->n_read_stamps = 0;
    t->more_rel[0] = '\0';
}

static void record_read_stamp(PrTools *t, const char *abs_p) {
    if (!t || !abs_p || !abs_p[0]) return;
    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISREG(st.st_mode)) return;
    int slot = 0;
    while (slot < t->n_read_stamps && strcmp(t->read_stamps[slot].abs_path, abs_p) != 0) slot++;
    if (slot == t->cap_read_stamps) {
        int cap = t->cap_read_stamps ? t->cap_read_stamps * 2 : 16;
        PrReadStamp *ns = realloc(t->read_stamps, (size_t)cap * sizeof(*ns));
        if (!ns) return; /* the file counts as not read: editing it is refused */
        t->read_stamps = ns;
        t->cap_read_stamps = cap;
    }
    if (slot == t->n_read_stamps) t->n_read_stamps++;
    snprintf(t->read_stamps[slot].abs_path, sizeof(t->read_stamps[slot].abs_path), "%s", abs_p);
    t->read_stamps[slot].mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
    t->read_stamps[slot].mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
    t->read_stamps[slot].size       = (size_t)st.st_size;
}

/* Return 1 if fresh read stamp exists, 0 if no stamp, -1 if file changed since stamp */
static int inspect_read_stamp(const PrTools *t, const char *abs_p) {
    if (!t || !abs_p || !abs_p[0]) return 0;
    for (int i = 0; i < t->n_read_stamps; i++) {
        if (strcmp(t->read_stamps[i].abs_path, abs_p) == 0) {
            struct stat st;
            if (stat(abs_p, &st) != 0) return -1;
            bool match = ((int64_t)st.st_mtimespec.tv_sec  == t->read_stamps[i].mtime_sec &&
                          (int64_t)st.st_mtimespec.tv_nsec == t->read_stamps[i].mtime_nsec &&
                          (size_t)st.st_size               == t->read_stamps[i].size);
            return match ? 1 : -1;
        }
    }
    return 0;
}

/* As much as fits in one result; end_line < start_line means up to the end of the file */
static void read_file_range(PrTools *t, const char *rel, int start_line, int end_line,
                            size_t byte_offset, bool mid_line, PrToolResult *res) {
    char abs_p[1024], norm_rel[512];
    if (!resolve_scoped_path(t, rel, false, abs_p, norm_rel)) {
        res->ok = false;
        char mslug[96];
        if (match_saved_memory_hint(t, rel, mslug)) {
            snprintf(res->summary, sizeof(res->summary), "read(%s) -> saved memory", rel);
            pr_buf_printf(&res->output,
                          "Error: '%s' is not a workspace file — it is a saved Memory in app data. Call load_memory('%s') instead.",
                          rel, mslug);
        } else {
            snprintf(res->summary, sizeof(res->summary), "read(%s) -> not found", rel);
            pr_buf_printf(&res->output, "Error: file '%s' not found inside workspace.", rel);
        }
        return;
    }

    if (start_line < 1) start_line = 1;
    if (end_line < start_line) end_line = INT_MAX;

    size_t clen = 0;
    bool is_bin = false;
    char *content = load_document_text(t, abs_p, PR_MAX_FILE_BYTES, &clen, &is_bin);
    if (!content) {
        res->ok = false;
        put_read_error(&res->output, norm_rel, is_bin);
        snprintf(res->summary, sizeof(res->summary), "read(%s) -> %s", norm_rel, is_bin ? "binary" : "error");
        return;
    }

    /* Count total lines */
    int total_lines = 1;
    for (size_t i = 0; i < clen; i++) if (content[i] == '\n') total_lines++;

    if (start_line > total_lines) {
        free(content);
        res->ok = true;
        snprintf(res->summary, sizeof(res->summary), "%s (EOF @ L%d)", norm_rel, total_lines);
        pr_buf_printf(&res->output, "%s has %d lines (requested start_line=%d: already at EOF).",
                      norm_rel, total_lines, start_line);
        return;
    }
    if (end_line > total_lines) end_line = total_lines;

    const size_t read_budget = PR_MAX_TOOL_CHARS - 640; /* leaves room for the lines around it */
    PrBuf body = {0};
    int cur_line = 1;
    int actual_end = start_line - 1;
    size_t next_byte_off = 0;
    bool next_mid_line = false;
    bool more_remaining = false;

    const char *p = content;
    const char *cend = content + clen;

    if (byte_offset > 0 && byte_offset < clen) {
        p = content + byte_offset;
        cur_line = start_line;
    }

    while (p <= cend && cur_line <= end_line) {
        const char *nl = (p < cend) ? memchr(p, '\n', (size_t)(cend - p)) : NULL;
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(cend - p);
        if (cur_line >= start_line) {
            if (actual_end >= start_line && body.len + ll + 14 > read_budget) {
                next_byte_off = (size_t)(p - content);
                next_mid_line = false;
                more_remaining = true;
                break;
            }
            if (ll > read_budget - 128) {
                /* Byte-offset mid-line pagination (ds4 pattern): NEVER drop bytes of a giant line! */
                size_t slice = read_budget - 128;
                while (slice > 0 && ((unsigned char)p[slice] & 0xC0u) == 0x80u) slice--;
                size_t sp = slice;
                while (sp > slice / 2 && p[sp] != ' ') sp--;
                if (p[sp] == ' ') slice = sp;
                pr_buf_printf(&body, "%5d%s | %.*s\n", cur_line, mid_line ? " (cont)" : "", (int)slice, p);
                actual_end = cur_line;
                next_byte_off = (size_t)((p + slice) - content);
                next_mid_line = true;
                more_remaining = (next_byte_off < clen);
                break;
            }
            pr_buf_printf(&body, "%5d%s | %.*s\n", cur_line, mid_line ? " (cont)" : "", (int)ll, p);
            mid_line = false;
            actual_end = cur_line;
        }
        if (!nl) {
            next_byte_off = clen;
            more_remaining = false;
            break;
        }
        p = nl + 1;
        cur_line++;
        next_byte_off = (size_t)(p - content);
        more_remaining = (p < cend);
    }
    free(content);

    if (actual_end < start_line) actual_end = start_line;
    if (clen >= 1024) {
        pr_buf_printf(&res->output, "File: %s (lines %d-%d of %d | %.1f KB)\n",
                      norm_rel, start_line, actual_end, total_lines, (double)clen / 1024.0);
    } else {
        pr_buf_printf(&res->output, "File: %s (lines %d-%d of %d | %zu B)\n",
                      norm_rel, start_line, actual_end, total_lines, clen);
    }
    if (body.data && body.len > 0) pr_buf_append(&res->output, body.data, body.len);
    pr_buf_free(&body);

    record_read_stamp(t, abs_p);
    if (more_remaining && next_mid_line) {
        snprintf(t->more_rel, sizeof(t->more_rel), "%s", norm_rel);
        t->more_line = actual_end;
        t->more_byte_offset = next_byte_off;
        pr_buf_printf(&res->output, "[Line %d continues at byte %zu — call more, which takes no arguments, to go on inside this line]\n",
                      actual_end, next_byte_off);
    } else if (more_remaining) {
        /* Names the file: Nano may have read others since */
        pr_buf_printf(&res->output, "[%d more lines — go on with read_file, path=\"%s\", start_line=%d]\n",
                      total_lines - actual_end, norm_rel, actual_end + 1);
    }
    if (clen > 24576 && start_line == 1 && !next_mid_line) {
        pr_buf_printf(&res->output,
                      "[Large file (%.1f KB, %d lines): call file_map(\"%s\") for a fast full-file outline, "
                      "or grep(pattern, path=\"%s\", start_line=...) to jump directly to relevant sections.]\n",
                      (double)clen / 1024.0, total_lines, norm_rel, norm_rel);
    }

    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "%s (L%d-%d/%d)", norm_rel, start_line, actual_end, total_lines);
    snprintf(res->jump_path, sizeof(res->jump_path), "%s", norm_rel);
    res->jump_line = start_line;
}

void pr_tools_result_not_shown(PrTools *t, const PrToolCall *call) {
    bool more = strcmp(call->name, "more") == 0;
    if (!more && strcmp(call->name, "read_file") != 0) return;
    PrBuf path = {0};
    if (!more) pr_json_get_str(call->args_json.data ? call->args_json.data : "{}", "path", &path);
    char abs_p[1024], rel[512];
    if (path.data && resolve_scoped_path(t, path.data, false, abs_p, rel)) {
        for (int i = 0; i < t->n_read_stamps; i++) {
            if (strcmp(t->read_stamps[i].abs_path, abs_p) != 0) continue;
            t->read_stamps[i] = t->read_stamps[--t->n_read_stamps];
            break;
        }
    }
    pr_buf_free(&path);
    t->more_rel[0] = '\0';
}

static void exec_read_file(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf path_arg = {0};
    int sline = 1, eline = 0;
    pr_json_get_str(args_json, "path", &path_arg);
    pr_json_get_int(args_json, "start_line", &sline);
    pr_json_get_int(args_json, "end_line", &eline);
    if (!path_arg.data || !path_arg.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "read_file -> missing path");
        pr_buf_puts(&res->output, "Error: read_file requires 'path'.");
        pr_buf_free(&path_arg);
        return;
    }
    read_file_range(t, path_arg.data, sline, eline, 0, false, res);
    pr_buf_free(&path_arg);
}

static void exec_more(PrTools *t, PrToolResult *res) {
    if (!t->more_rel[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "more -> no long line");
        pr_buf_puts(&res->output, "Error: more only goes on inside a line too long for one result, and there is none. "
                                  "For the next lines of a file, call read_file with start_line.");
        return;
    }
    char rel[sizeof(t->more_rel)];
    snprintf(rel, sizeof(rel), "%s", t->more_rel);
    t->more_rel[0] = '\0'; /* set again if the line still goes on */
    read_file_range(t, rel, t->more_line, 0, t->more_byte_offset, true, res);
}

static void append_diff_lines(char sign, const char *what, const char *text, PrBuf *out) {
    int shown = 0;
    while (*text && shown < 40) {
        size_t l = strcspn(text, "\n");
        pr_buf_printf(out, "%c %.*s\n", sign, (int)l, text);
        shown++;
        text += l + (text[l] == '\n');
    }
    if (*text) pr_buf_printf(out, "%c ... (more %s lines)\n", sign, what);
}

static void build_simple_diff(const char *rel, int start_line, const char *old_s, const char *new_s, PrBuf *out) {
    pr_buf_printf(out, "--- a/%s\n+++ b/%s\n@@ line %d @@\n", rel, rel, start_line);
    append_diff_lines('-', "removed", old_s, out);
    append_diff_lines('+', "added", new_s, out);
}

static void exec_edit_file(PrTools *t, const char *args_json, PrToolResult *res) {
    if (t->read_only_mode) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit_file -> blocked (read-only)");
        pr_buf_puts(&res->output, "Error: workspace is in READ-ONLY mode. Toggle to Read-Write in the top bar to allow edits.");
        return;
    }
    PrBuf path_arg = {0}, old_arg = {0}, new_arg = {0};
    pr_json_get_str(args_json, "path", &path_arg);
    pr_json_get_str(args_json, "old", &old_arg);
    bool has_new = pr_json_get_str(args_json, "new", &new_arg);

    if (!path_arg.data || !path_arg.data[0] || !old_arg.data || !old_arg.data[0] || !has_new) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit_file -> invalid args");
        pr_buf_puts(&res->output, "Error: edit_file requires 'path', non-empty 'old', and 'new'.");
        goto done;
    }

    char abs_p[1024], norm_rel[512];
    if (!resolve_scoped_path(t, path_arg.data, false, abs_p, norm_rel)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> not found", path_arg.data);
        pr_buf_printf(&res->output, "Error: file '%s' not found inside workspace.", path_arg.data);
        goto done;
    }

    struct stat est;
    if (stat(abs_p, &est) != 0 || !S_ISREG(est.st_mode)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> not found", norm_rel);
        pr_buf_printf(&res->output, "Error: could not stat '%s'.", norm_rel);
        goto done;
    }
    if (est.st_size > (off_t)PR_MAX_FILE_BYTES) { /* before asking Nano to read it, which would fail too */
        res->ok = false;
        errno = EFBIG;
        put_read_error(&res->output, norm_rel, false);
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> too large", norm_rel);
        goto done;
    }

    /* Rule 1: require Nano to have read the file in this session, and refuse if it changed since */
    int rs = inspect_read_stamp(t, abs_p);
    if (rs == 0) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> unread file", norm_rel);
        pr_buf_printf(&res->output,
                      "Error: '%s' has not been read yet. "
                      "Call read_file(\"%s\") first before editing.",
                      norm_rel, norm_rel);
        goto done;
    }
    if (rs < 0) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> changed on disk", norm_rel);
        pr_buf_printf(&res->output,
                      "Error: '%s' was modified on disk since you last read it. "
                      "Call read_file(\"%s\") to inspect the latest contents before editing.",
                      norm_rel, norm_rel);
        goto done;
    }

    PrFileStamp before_edit = {
        .valid = true,
        .mtime_sec = est.st_mtime,
        .mtime_nsec = (int64_t)est.st_mtimespec.tv_nsec,
        .size = (size_t)est.st_size,
    };

    size_t flen = 0;
    char *content = read_entire_file(abs_p, PR_MAX_FILE_BYTES, &flen);
    if (!content) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> read error", norm_rel);
        pr_buf_printf(&res->output, "Error: could not read '%s'.", norm_rel);
        goto done;
    }

    /* Support ds4-style `[upto]` span anchor: head + "\n[upto]\n" + tail */
    const char *match_start = NULL;
    size_t match_len = 0;
    const char *upto = strstr(old_arg.data, "\n[upto]\n");
    if (!upto) upto = strstr(old_arg.data, "[upto]");

    if (upto) {
        size_t head_len = (size_t)(upto - old_arg.data);
        const char *tail = (strncmp(upto, "\n[upto]\n", 8) == 0) ? (upto + 8) : (upto + 6);
        while (head_len > 0 && old_arg.data[head_len - 1] == '\r') head_len--;
        size_t tail_len = strlen(tail);

        if (head_len == 0 || tail_len == 0) {
            free(content);
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "edit(%s) -> bad [upto]", norm_rel);
            pr_buf_puts(&res->output, "Error: [upto] requires non-empty anchor text both before and after [upto].");
            goto done;
        }
        char *head_s = malloc(head_len + 1);
        memcpy(head_s, old_arg.data, head_len);
        head_s[head_len] = '\0';

        const char *h1 = strstr(content, head_s);
        const char *h2 = h1 ? strstr(h1 + 1, head_s) : NULL;
        free(head_s);

        if (!h1) {
            free(content);
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "edit(%s) -> head not found", norm_rel);
            pr_buf_puts(&res->output, "Error: [upto] start anchor not found in file.");
            goto done;
        }
        if (h2) {
            free(content);
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "edit(%s) -> ambiguous head", norm_rel);
            pr_buf_puts(&res->output, "Error: [upto] start anchor matched multiple locations; include more context.");
            goto done;
        }
        const char *t1 = strstr(h1 + head_len, tail);
        const char *t2 = t1 ? strstr(t1 + 1, tail) : NULL;
        if (!t1) {
            free(content);
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "edit(%s) -> tail not found", norm_rel);
            pr_buf_puts(&res->output, "Error: [upto] end anchor not found after start anchor.");
            goto done;
        }
        if (t2) {
            free(content);
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "edit(%s) -> ambiguous tail", norm_rel);
            pr_buf_puts(&res->output, "Error: [upto] end anchor matched multiple times after start anchor; include more context.");
            goto done;
        }
        match_start = h1;
        match_len = (size_t)((t1 + tail_len) - h1);
    } else {
        const char *m1 = strstr(content, old_arg.data);
        const char *m2 = m1 ? strstr(m1 + 1, old_arg.data) : NULL;
        if (!m1) {
            free(content);
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "edit(%s) -> no match", norm_rel);
            pr_buf_puts(&res->output, "Error: exact 'old' text not found in file. Re-read the target lines first.");
            goto done;
        }
        if (m2) {
            free(content);
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "edit(%s) -> ambiguous", norm_rel);
            pr_buf_puts(&res->output, "Error: 'old' matched multiple occurrences; include more surrounding lines to make it unique.");
            goto done;
        }
        match_start = m1;
        match_len = old_arg.len;
    }

    size_t prefix_len = (size_t)(match_start - content);
    int start_line = 1;
    for (size_t i = 0; i < prefix_len; i++) if (content[i] == '\n') start_line++;

    char *old_span = malloc(match_len + 1);
    memcpy(old_span, match_start, match_len);
    old_span[match_len] = '\0';

    const char *new_s = new_arg.data ? new_arg.data : "";
    PrBuf updated = {0};
    pr_buf_append(&updated, content, prefix_len);
    pr_buf_append(&updated, new_s, new_arg.len);
    pr_buf_append(&updated, match_start + match_len, flen - prefix_len - match_len);

    PrWriteStatus wst = pr_fs_write_atomic(abs_p, updated.data ? updated.data : "", updated.len,
                                           true, &before_edit, NULL);
    free(content);

    if (wst == PR_WRITE_CONFLICT) {
        free(old_span);
        pr_buf_free(&updated);
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> changed on disk", norm_rel);
        pr_buf_printf(&res->output,
                      "Error: '%s' was modified on disk while editing. "
                      "Call read_file(\"%s\") to inspect the latest contents before retrying.",
                      norm_rel, norm_rel);
        goto done;
    }
    if (wst != PR_WRITE_OK) {
        free(old_span);
        pr_buf_free(&updated);
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> write failed", norm_rel);
        pr_buf_printf(&res->output, "Error: failed to write '%s': %s", norm_rel, strerror(errno));
        goto done;
    }
    record_read_stamp(t, abs_p);

    int old_nl = 0, new_nl = 0;
    for (size_t i = 0; i < match_len; i++) if (old_span[i] == '\n') old_nl++;
    for (size_t i = 0; i < new_arg.len; i++) if (new_s[i] == '\n') new_nl++;
    int old_end_line = start_line + old_nl;
    int delta = new_nl - old_nl;

    res->ok = true;
    res->is_diff = true;
    snprintf(res->summary, sizeof(res->summary), "edited %s:%d", norm_rel, start_line);
    snprintf(res->jump_path, sizeof(res->jump_path), "%s", norm_rel);
    res->jump_line = start_line;
    build_simple_diff(norm_rel, start_line, old_span, new_s, &res->output);
    free(old_span);

    /* Post-edit line-shift feedback + surrounding context (ds4 pattern — saves follow-up read_file calls) */
    if (delta != 0) {
        pr_buf_printf(&res->output, "\n[Line shift: lines after L%d moved by %+d (old L%d is now L%d)]\n",
                      old_end_line, delta, old_end_line + 1, old_end_line + 1 + delta);
    }
    if (updated.data && updated.len > 0) {
        int ctx_lo = (start_line > 3) ? (start_line - 3) : 1;
        int ctx_hi = start_line + new_nl + 3;
        if (ctx_hi > ctx_lo + 18) ctx_hi = ctx_lo + 18;
        pr_buf_printf(&res->output, "[Post-edit context %s L%d-L%d:]\n", norm_rel, ctx_lo, ctx_hi);
        const char *up = updated.data, *uend = updated.data + updated.len;
        int cln = 1;
        while (up <= uend && cln <= ctx_hi) {
            const char *nl = (up < uend) ? memchr(up, '\n', (size_t)(uend - up)) : NULL;
            size_t ll = nl ? (size_t)(nl - up) : (size_t)(uend - up);
            if (cln >= ctx_lo) {
                pr_buf_printf(&res->output, "%5d | %.*s\n", cln, (int)(ll > 200 ? 200 : ll), up);
            }
            if (!nl) break;
            up = nl + 1;
            cln++;
        }
    }
    pr_buf_free(&updated);

done:
    pr_buf_free(&path_arg);
    pr_buf_free(&old_arg);
    pr_buf_free(&new_arg);
}

static void exec_write_file(PrTools *t, const char *args_json, PrToolResult *res) {
    if (t->read_only_mode) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "write_file -> blocked (read-only)");
        pr_buf_puts(&res->output, "Error: workspace is in READ-ONLY mode.");
        return;
    }
    PrBuf path_arg = {0}, content_arg = {0};
    pr_json_get_str(args_json, "path", &path_arg);
    bool has_c = pr_json_get_str(args_json, "content", &content_arg);
    if (!path_arg.data || !path_arg.data[0] || !has_c) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "write_file -> invalid args");
        pr_buf_puts(&res->output, "Error: write_file requires 'path' and 'content'.");
        goto done;
    }

    char abs_p[1024], norm_rel[512];
    if (!resolve_scoped_path(t, path_arg.data, true, abs_p, norm_rel)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "write(%s) -> invalid path", path_arg.data);
        pr_buf_printf(&res->output, "Error: path '%s' is outside the workspace.", path_arg.data);
        goto done;
    }

    /* Guard existing files: require Nano to have read (or created) the file in this session,
     * and refuse to clobber if it changed on disk since then. */
    PrFileStamp exp_stamp = {0};
    struct stat ex_st;
    if (stat(abs_p, &ex_st) == 0 && S_ISREG(ex_st.st_mode)) {
        int rs = inspect_read_stamp(t, abs_p);
        if (rs == 0) {
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "write(%s) -> unread file", norm_rel);
            pr_buf_printf(&res->output,
                          "Error: '%s' already exists on disk and has not been read yet. "
                          "Call read_file(\"%s\") first before overwriting.",
                          norm_rel, norm_rel);
            goto done;
        }
        if (rs < 0) {
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "write(%s) -> changed on disk", norm_rel);
            pr_buf_printf(&res->output,
                          "Error: '%s' was modified on disk since you last read it. "
                          "Call read_file(\"%s\") to inspect the latest contents before overwriting.",
                          norm_rel, norm_rel);
            goto done;
        }
        exp_stamp.valid = true;
        exp_stamp.mtime_sec = ex_st.st_mtime;
        exp_stamp.mtime_nsec = (int64_t)ex_st.st_mtimespec.tv_nsec;
        exp_stamp.size = (size_t)ex_st.st_size;
    }

    PrWriteStatus wst = pr_fs_write_atomic(abs_p, content_arg.data ? content_arg.data : "", content_arg.len,
                                           true, exp_stamp.valid ? &exp_stamp : NULL, NULL);
    if (wst == PR_WRITE_CONFLICT) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "write(%s) -> changed on disk", norm_rel);
        pr_buf_printf(&res->output,
                      "Error: '%s' was modified on disk since you last read it. "
                      "Call read_file(\"%s\") to inspect the latest contents before overwriting.",
                      norm_rel, norm_rel);
        goto done;
    }
    if (wst != PR_WRITE_OK) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "write(%s) -> failed", norm_rel);
        pr_buf_printf(&res->output, "Error: could not write '%s': %s", norm_rel, strerror(errno));
        goto done;
    }
    record_read_stamp(t, abs_p);

    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "wrote %s (%zu B)", norm_rel, content_arg.len);
    snprintf(res->jump_path, sizeof(res->jump_path), "%s", norm_rel);
    res->jump_line = 1;
    pr_buf_printf(&res->output, "Wrote %zu bytes to %s.", content_arg.len, norm_rel);

done:
    pr_buf_free(&path_arg);
    pr_buf_free(&content_arg);
}

static void build_seatbelt_profile(const PrTools *t, PrBuf *prof) {
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = "/Users";
    pr_buf_clear(prof);
    pr_buf_puts(prof, "(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n");
    pr_buf_printf(prof, "(allow file-write* (subpath \"%s\") (literal \"/dev/null\"))\n", t->scratch_dir);
    pr_buf_printf(prof, "(deny file-read-data (subpath \"%s\"))\n", home);
    pr_buf_printf(prof, "(allow file-read-data (subpath \"%s\"))\n", t->workspace_real);
}

static void exec_bash(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf cmd = {0};
    bool background = false;
    int timeout_s = 20;
    pr_json_get_str(args_json, "command", &cmd);
    pr_json_get_bool(args_json, "background", &background);
    pr_json_get_int(args_json, "timeout_s", &timeout_s);

    if (!cmd.data || !cmd.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "bash -> empty command");
        pr_buf_puts(&res->output, "Error: bash requires 'command'.");
        pr_buf_free(&cmd);
        return;
    }
    if (timeout_s < 2) timeout_s = 2;
    if (timeout_s > PR_MAX_COMMAND_SECONDS) timeout_s = PR_MAX_COMMAND_SECONDS;

    if (background) {
        poll_bg_jobs(t);
        int slot = -1;
        for (int i = 0; i < PR_MAX_BG_JOBS; i++) {
            if (!t->jobs[i].active) { slot = i; break; }
        }
        if (slot < 0) {
            for (int i = 0; i < PR_MAX_BG_JOBS; i++) {
                if (t->jobs[i].exited) { slot = i; break; }
            }
        }
        if (slot < 0) {
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "bash(bg) -> job table full");
            pr_buf_puts(&res->output, "Error: max background jobs reached; stop one with bash_stop.");
            pr_buf_free(&cmd);
            return;
        }
        PrBgJob *j = &t->jobs[slot];
        memset(j, 0, sizeof(*j));
        j->id = t->next_job_id++;
        snprintf(j->cmd, sizeof(j->cmd), "%s", cmd.data);
        snprintf(j->log_path, sizeof(j->log_path), "%s/bg_job_%d.log", t->scratch_dir, j->id);

        if (t->read_only_mode && access("/usr/bin/sandbox-exec", X_OK) != 0) {
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "bash -> blocked (sandbox unavailable)");
            pr_buf_puts(&res->output, "Error: /usr/bin/sandbox-exec unavailable; bash blocked in READ-ONLY mode.");
            pr_buf_free(&cmd);
            return;
        }
        PrBuf prof = {0};
        if (t->read_only_mode) build_seatbelt_profile(t, &prof);

        pid_t pid = fork();
        if (pid == 0) {
            setpgid(0, 0);
            int fd = open(j->log_path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
            if (fd >= 0) {
                dup2(fd, STDOUT_FILENO);
                dup2(fd, STDERR_FILENO);
                close(fd);
            }
            int dn = open("/dev/null", O_RDONLY);
            if (dn >= 0) { dup2(dn, STDIN_FILENO); close(dn); }
            (void)chdir(t->workspace_real);
            if (t->read_only_mode) {
                if (access("/usr/bin/sandbox-exec", X_OK) != 0) _exit(126);
                execl("/usr/bin/sandbox-exec", "sandbox-exec", "-p", prof.data, "/bin/sh", "-c", cmd.data, (char *)NULL);
            } else {
                execl("/bin/sh", "sh", "-c", cmd.data, (char *)NULL);
            }
            _exit(127);
        }
        pr_buf_free(&prof);
        if (pid < 0) {
            res->ok = false;
            pr_buf_puts(&res->output, "Error: fork failed.");
            pr_buf_free(&cmd);
            return;
        }
        j->pid = pid;
        j->active = true;
        j->exited = false;
        res->ok = true;
        snprintf(res->summary, sizeof(res->summary), "bg job #%d (pid %d)", j->id, (int)pid);
        pr_buf_printf(&res->output, "Started background job #%d (pid %d): %s\nUse bash_status(job_id=%d) to inspect output.",
                      j->id, (int)pid, j->cmd, j->id);
        pr_buf_free(&cmd);
        return;
    }

    PrBuf prof = {0};
    int ec = 0;
    if (t->read_only_mode) {
        if (access("/usr/bin/sandbox-exec", X_OK) != 0) {
            res->ok = false;
            snprintf(res->summary, sizeof(res->summary), "bash -> blocked (sandbox unavailable)");
            pr_buf_puts(&res->output, "Error: /usr/bin/sandbox-exec unavailable; bash blocked in READ-ONLY mode.");
            pr_buf_free(&cmd);
            return;
        }
        build_seatbelt_profile(t, &prof);
        const char *argv[] = { "/usr/bin/sandbox-exec", "-p", prof.data, "/bin/sh", "-c", cmd.data, NULL };
        run_capture_argv(argv, t->workspace_real, timeout_s, t->is_cancelled, t->cancel_ud, &res->output, &ec);
    } else {
        const char *argv[] = { "/bin/sh", "-c", cmd.data, NULL };
        run_capture_argv(argv, t->workspace_real, timeout_s, t->is_cancelled, t->cancel_ud, &res->output, &ec);
    }
    pr_buf_free(&prof);

    res->ok = (ec == 0);
    char short_cmd[112];
    size_t cl = strlen(cmd.data);
    size_t copy_n = (cl > 100) ? 100 : cl;
    for (size_t i = 0; i < copy_n; i++) {
        char ch = cmd.data[i];
        short_cmd[i] = (ch == '\n' || ch == '\r' || ch == '\t') ? ' ' : ch;
    }
    if (cl > 100) {
        /* Back up to whitespace when reasonable so we don't chop mid-word */
        size_t sp = copy_n;
        while (sp > 72 && short_cmd[sp - 1] != ' ') sp--;
        if (sp > 72) copy_n = sp - 1;
        memcpy(short_cmd + copy_n, "...", 4);
    } else {
        short_cmd[copy_n] = '\0';
    }
    snprintf(res->summary, sizeof(res->summary), "$ %s (exit %d)", short_cmd, ec);
    if (res->output.len == 0) pr_buf_puts(&res->output, "(no output)");
    pr_buf_printf(&res->output, "\n[exit=%d]", ec);
    pr_buf_free(&cmd);
}

static void exec_bash_status(PrTools *t, const char *args_json, PrToolResult *res) {
    poll_bg_jobs(t);
    int jid = 0;
    bool has_id = pr_json_get_int(args_json, "job_id", &jid);
    res->ok = true;

    int shown = 0;
    for (int i = 0; i < PR_MAX_BG_JOBS; i++) {
        PrBgJob *j = &t->jobs[i];
        if (!j->active) continue;
        if (has_id && j->id != jid) continue;
        shown++;
        pr_buf_printf(&res->output, "Job #%d [%s", j->id, j->exited ? "EXITED" : "RUNNING");
        if (j->exited) pr_buf_printf(&res->output, " code=%d", j->exit_code);
        pr_buf_printf(&res->output, "] pid=%d cmd=%s\n", (int)j->pid, j->cmd);

        FILE *lf = fopen(j->log_path, "rb");
        if (lf) {
            if (fseek(lf, 0, SEEK_END) == 0) {
                long fsz = ftell(lf);
                if (fsz > 0) {
                    long want = (fsz > 2000) ? 2000 : fsz; /* all jobs may be listed together */
                    if (fseek(lf, fsz - want, SEEK_SET) == 0) {
                        char tail_buf[2001];
                        size_t got = fread(tail_buf, 1, (size_t)want, lf);
                        tail_buf[got] = '\0';
                        pr_buf_puts(&res->output, "--- output ---\n");
                        if (want < fsz) {
                            pr_buf_printf(&res->output, "[%ld bytes before this are in %s]\n", fsz - want, j->log_path);
                        }
                        pr_buf_printf(&res->output, "%s\n", tail_buf);
                    }
                }
            }
            fclose(lf);
        }
    }
    if (shown == 0) pr_buf_puts(&res->output, "No matching background jobs.");
    snprintf(res->summary, sizeof(res->summary), "bash_status (%d jobs)", shown);
}

static void exec_bash_stop(PrTools *t, const char *args_json, PrToolResult *res) {
    poll_bg_jobs(t);
    int jid = 0;
    if (!pr_json_get_int(args_json, "job_id", &jid)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "bash_stop -> missing job_id");
        pr_buf_puts(&res->output, "Error: bash_stop requires integer 'job_id'.");
        return;
    }
    for (int i = 0; i < PR_MAX_BG_JOBS; i++) {
        PrBgJob *j = &t->jobs[i];
        if (j->active && j->id == jid) {
            if (!j->exited && j->pid > 0) {
                kill(-j->pid, SIGTERM);
                kill(j->pid, SIGTERM);
                usleep(50000);
                int st = 0;
                if (waitpid(j->pid, &st, WNOHANG) == 0) {
                    kill(-j->pid, SIGKILL);
                    kill(j->pid, SIGKILL);
                    waitpid(j->pid, &st, 0);
                }
                j->exited = true;
                j->exit_code = -15;
            }
            res->ok = true;
            snprintf(res->summary, sizeof(res->summary), "stopped job #%d", jid);
            pr_buf_printf(&res->output, "Stopped background job #%d.", jid);
            return;
        }
    }
    res->ok = false;
    snprintf(res->summary, sizeof(res->summary), "bash_stop(#%d) -> not found", jid);
    pr_buf_printf(&res->output, "Error: background job #%d not found.", jid);
}

static void exec_run_python(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf code = {0};
    int timeout_s = 20;
    pr_json_get_str(args_json, "code", &code);
    pr_json_get_int(args_json, "timeout_s", &timeout_s);
    if (!code.data || !code.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "run_python -> empty code");
        pr_buf_puts(&res->output, "Error: run_python requires 'code'.");
        pr_buf_free(&code);
        return;
    }
    if (timeout_s < 2) timeout_s = 2;
    if (timeout_s > PR_MAX_COMMAND_SECONDS) timeout_s = PR_MAX_COMMAND_SECONDS;

    PrBuf prof = {0};
    build_seatbelt_profile(t, &prof);

    /* Export DATA_DIR / SCRATCH_DIR / TMPDIR via env wrapper */
    char env_data[1200], env_scratch[600], env_tmp[600];
    snprintf(env_data, sizeof(env_data), "DATA_DIR=%s", t->workspace_real);
    snprintf(env_scratch, sizeof(env_scratch), "SCRATCH_DIR=%s", t->scratch_dir);
    snprintf(env_tmp, sizeof(env_tmp), "TMPDIR=%s", t->scratch_dir);

    if (access("/usr/bin/sandbox-exec", X_OK) != 0) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "run_python -> blocked (sandbox unavailable)");
        pr_buf_puts(&res->output, "Error: /usr/bin/sandbox-exec unavailable; run_python requires kernel sandbox.");
        pr_buf_free(&prof);
        pr_buf_free(&code);
        return;
    }

    int ec = 0;
    const char *argv[] = {
        "/usr/bin/env", env_data, env_scratch, env_tmp,
        "PYTHONDONTWRITEBYTECODE=1",
        "/usr/bin/sandbox-exec", "-p", prof.data,
        "/usr/bin/python3", "-c", code.data, NULL
    };
    run_capture_argv(argv, t->workspace_real, timeout_s, t->is_cancelled, t->cancel_ud, &res->output, &ec);
    pr_buf_free(&prof);

    res->ok = (ec == 0);
    snprintf(res->summary, sizeof(res->summary), "run_python (sandboxed, exit %d)", ec);
    if (res->output.len == 0) pr_buf_puts(&res->output, "(no output)");
    pr_buf_printf(&res->output, "\n[exit=%d]", ec);
    pr_buf_free(&code);
}

/* ---------- Persistent Memory Tools ---------- */

static void sanitize_slug(const char *in, char out[96]) {
    if (!in) { strcpy(out, "memory"); return; }
    size_t in_len = strlen(in);
    if (in_len > 3 && strcasecmp(in + in_len - 3, ".md") == 0) in_len -= 3;
    size_t w = 0;
    for (size_t i = 0; i < in_len && w < 90; i++) {
        unsigned char c = (unsigned char)in[i];
        if (isalnum(c) || c == '_' || c == '-') out[w++] = (char)tolower(c);
        else if (w > 0 && out[w - 1] != '-') out[w++] = '-';
    }
    while (w > 0 && out[w - 1] == '-') w--;
    if (w == 0) { strcpy(out, "memory"); return; }
    out[w] = '\0';
}

int pr_tools_find_loaded_memory(const PrTools *t, const char *name_or_slug) {
    if (!t || !name_or_slug || !name_or_slug[0]) return -1;
    char slug[96];
    sanitize_slug(name_or_slug, slug);
    for (int i = 0; i < t->n_loaded_memories; i++) {
        if (strcmp(t->loaded_memories[i].slug, slug) == 0) return i;
    }
    return -1;
}

static size_t loaded_memory_bytes(const PrTools *t) {
    size_t total = 0;
    struct stat st;
    for (int i = 0; i < t->n_loaded_memories; i++) {
        if (stat(t->loaded_memories[i].abs_path, &st) == 0) total += (size_t)st.st_size;
    }
    return total;
}

bool pr_tools_load_memory(PrTools *t, const char *name_or_slug, char *err, size_t err_cap) {
    if (err && err_cap > 0) err[0] = '\0';
    if (!t || !name_or_slug || !name_or_slug[0]) {
        if (err && err_cap > 0) snprintf(err, err_cap, "memory name is required.");
        return false;
    }
    char slug[96];
    sanitize_slug(name_or_slug, slug);
    char md_path[640];
    snprintf(md_path, sizeof(md_path), "%s/%s.md", t->memories_dir, slug);
    struct stat st;
    if (stat(md_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err && err_cap > 0) snprintf(err, err_cap, "memory '%s' not found.", slug);
        return false;
    }
    if ((size_t)st.st_size == 0 || (size_t)st.st_size > PR_MEMORY_MAX_BYTES) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "memory '%s' size must be between 1 B and %u KB.",
                     slug, (unsigned)(PR_MEMORY_MAX_BYTES / 1024));
        }
        return false;
    }
    int idx = pr_tools_find_loaded_memory(t, slug);
    record_read_stamp(t, md_path);
    if (idx >= 0) {
        return true;
    }
    if (t->n_loaded_memories >= PR_MAX_LOADED_MEMORIES) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "maximum of %d loaded memories reached (call unload_memory first).",
                     PR_MAX_LOADED_MEMORIES);
        }
        return false;
    }
    if (loaded_memory_bytes(t) + (size_t)st.st_size > PR_MEMORY_MAX_BYTES) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "loaded memories can hold %u KB together (call unload_memory first).",
                     (unsigned)(PR_MEMORY_MAX_BYTES / 1024));
        }
        return false;
    }
    PrLoadedMemory *mm = &t->loaded_memories[t->n_loaded_memories++];
    memset(mm, 0, sizeof(*mm));
    snprintf(mm->slug, sizeof(mm->slug), "%s", slug);
    snprintf(mm->abs_path, sizeof(mm->abs_path), "%s", md_path);
    mm->mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
    mm->mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
    mm->size       = (size_t)st.st_size;
    return true;
}

/* Reading counts as having seen this version, so Nano may change the memory afterwards */
bool pr_tools_read_loaded_memory(PrTools *t, int idx, PrBuf *out) {
    PrLoadedMemory *mm = &t->loaded_memories[idx];
    struct stat st;
    if (stat(mm->abs_path, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    record_read_stamp(t, mm->abs_path);
    size_t len = 0;
    bool is_bin = false;
    char *text = load_document_text(t, mm->abs_path, PR_MEMORY_MAX_BYTES, &len, &is_bin);
    if (!text || len == 0) { free(text); return false; }
    if (!mm->in_context) { /* otherwise these describe the version in the chat, which may be older */
        mm->mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
        mm->mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
        mm->size       = (size_t)st.st_size;
    }
    pr_buf_printf(out, "[Loaded memory: %s]\n", mm->slug);
    pr_buf_append(out, text, len);
    pr_buf_printf(out, "\n[End of memory: %s]\n", mm->slug);
    free(text);
    return true;
}

bool pr_tools_unload_memory(PrTools *t, const char *name_or_slug) {
    if (!t || !name_or_slug || !name_or_slug[0]) return false;
    int idx = pr_tools_find_loaded_memory(t, name_or_slug);
    if (idx < 0) return false;
    if (t->loaded_memories[idx].in_context &&
        t->loaded_memories[idx].kv_end > t->loaded_memories[idx].kv_start &&
        t->n_pending_unloads < PR_MAX_LOADED_MEMORIES) {
        t->pending_unload_start[t->n_pending_unloads] = t->loaded_memories[idx].kv_start;
        t->pending_unload_end[t->n_pending_unloads]   = t->loaded_memories[idx].kv_end;
        t->n_pending_unloads++;
    }
    for (int i = idx; i + 1 < t->n_loaded_memories; i++) {
        t->loaded_memories[i] = t->loaded_memories[i + 1];
    }
    t->n_loaded_memories--;
    return true;
}

void pr_tools_clear_loaded_memories(PrTools *t, bool drop_list) {
    if (!t) return;
    if (drop_list) {
        t->n_loaded_memories = 0;
    } else {
        for (int i = 0; i < t->n_loaded_memories; i++) {
            t->loaded_memories[i].in_context = false;
            t->loaded_memories[i].kv_start = 0;
            t->loaded_memories[i].kv_end = 0;
        }
    }
    t->n_pending_unloads = 0;
}

bool pr_tools_delete_memory(PrTools *t, const char *name_or_slug) {
    if (!t || !name_or_slug || !name_or_slug[0]) return false;
    char slug[96];
    sanitize_slug(name_or_slug, slug);
    char md_path[640];
    snprintf(md_path, sizeof(md_path), "%s/%s.md", t->memories_dir, slug);
    if (!pr_plat_trash_file(md_path)) return false;
    (void)pr_tools_unload_memory(t, slug);
    t->memories_dirty = true;
    return true;
}

static bool content_starts_with_h1(const char *s) {
    if (!s) return false;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    return s[0] == '#' && s[1] == ' ';
}

/* Shared memory-file writer enforcing Rules 1-3 (size check, read-stamp & atomic conflict check). */
static bool save_memory_file_checked(PrTools *t, const char *slug, const char *title,
                                     const char *content, size_t content_len,
                                     bool append, bool require_fresh,
                                     bool *out_appended, size_t *out_len,
                                     char *err, size_t err_cap) {
    if (out_appended) *out_appended = false;
    if (out_len) *out_len = 0;
    if (err && err_cap > 0) err[0] = '\0';

    char md_path[640];
    snprintf(md_path, sizeof(md_path), "%s/%s.md", t->memories_dir, slug);

    PrFileStamp exp_stamp = {0};
    struct stat mst;
    bool exists = (stat(md_path, &mst) == 0 && S_ISREG(mst.st_mode));
    bool seen = !exists || inspect_read_stamp(t, md_path) == 1;
    if (exists) {
        if (append && (size_t)mst.st_size > PR_MEMORY_MAX_BYTES) {
            if (err && err_cap > 0) {
                snprintf(err, err_cap, "memory '%s' already exceeds %u KB limit; split or condense it.",
                         slug, (unsigned)(PR_MEMORY_MAX_BYTES / 1024));
            }
            return false;
        }
        if (require_fresh && !append) {
            int rs = inspect_read_stamp(t, md_path);
            if (rs == 0) {
                if (err && err_cap > 0) {
                    snprintf(err, err_cap,
                             "memory '%s' already exists on disk and has not been loaded yet. "
                             "Call load_memory('%s') first or pass append=true.",
                             slug, slug);
                }
                return false;
            }
            if (rs < 0) {
                if (err && err_cap > 0) {
                    snprintf(err, err_cap,
                             "memory '%s' was modified on disk since you last loaded or saved it. "
                             "Call load_memory('%s') to inspect the latest version before overwriting.",
                             slug, slug);
                }
                return false;
            }
        }
        exp_stamp.valid = true;
        exp_stamp.mtime_sec = mst.st_mtime;
        exp_stamp.mtime_nsec = (int64_t)mst.st_mtimespec.tv_nsec;
        exp_stamp.size = (size_t)mst.st_size;
    }

    PrBuf md = {0};
    bool appended_existing = false;
    if (append && exists) {
        size_t elen = 0;
        char *existing = read_entire_file(md_path, PR_MEMORY_MAX_BYTES, &elen);
        if (!existing) {
            if (err && err_cap > 0) snprintf(err, err_cap, "could not read existing memory '%s'.", slug);
            return false;
        }
        if (elen > 0) {
            while (elen > 0 && (existing[elen - 1] == '\n' || existing[elen - 1] == '\r')) elen--;
            pr_buf_append(&md, existing, elen);
            pr_buf_puts(&md, "\n\n");
            pr_buf_append(&md, content, content_len);
            pr_buf_puts(&md, "\n");
            appended_existing = true;
        }
        free(existing);
    }
    if (!appended_existing) {
        if (content_starts_with_h1(content)) {
            const char *cs = content;
            while (*cs == '\r' || *cs == '\n') cs++;
            pr_buf_printf(&md, "%s\n", cs);
        } else {
            pr_buf_printf(&md, "# %s\n\n%.*s\n",
                          (title && title[0]) ? title : slug,
                          (int)content_len, content);
        }
    }

    if (md.len > PR_MEMORY_MAX_BYTES) {
        pr_buf_free(&md);
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "memory '%s' would exceed %u KB limit; split into separate memories or condense.",
                     slug, (unsigned)(PR_MEMORY_MAX_BYTES / 1024));
        }
        return false;
    }

    size_t final_len = md.len;
    PrWriteStatus wst = pr_fs_write_atomic(md_path, md.data, md.len, true,
                                           exp_stamp.valid ? &exp_stamp : NULL, NULL);
    pr_buf_free(&md);
    if (wst == PR_WRITE_CONFLICT) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap,
                     "memory '%s' was modified on disk concurrently. Call load_memory('%s') to inspect it first.",
                     slug, slug);
        }
        return false;
    }
    if (wst != PR_WRITE_OK) {
        if (err && err_cap > 0) snprintf(err, err_cap, "could not write memory '%s': %s", slug, strerror(errno));
        return false;
    }

    if (seen) record_read_stamp(t, md_path); /* adding to an unread memory doesn't count as having read it */
    if (out_appended) *out_appended = appended_existing;
    if (out_len) *out_len = final_len;
    return true;
}

bool pr_tools_extract_compaction_memory(PrTools *t, char *summary_in_out, size_t *io_len,
                                        char *out_saved_slug, size_t slug_cap) {
    if (out_saved_slug && slug_cap > 0) out_saved_slug[0] = '\0';
    if (!t || !summary_in_out || !io_len || *io_len == 0) return false;

    char *open_tag = strstr(summary_in_out, "[MEMORY:");
    if (!open_tag) return false;
    char *hdr_end = strchr(open_tag, ']');
    if (!hdr_end) return false;
    char *close_tag = strstr(hdr_end + 1, "[/MEMORY]");
    if (!close_tag) return false; /* require complete block — never persist truncated tag */

    /* Parse "slug | Title" (or just "slug") inside [MEMORY: ...] */
    const char *hs = open_tag + 8;
    while (hs < hdr_end && (*hs == ' ' || *hs == '\t')) hs++;
    const char *pipe = memchr(hs, '|', (size_t)(hdr_end - hs));
    char raw_slug[96] = {0}, raw_title[128] = {0};
    if (pipe) {
        size_t sl = (size_t)(pipe - hs);
        while (sl > 0 && (hs[sl - 1] == ' ' || hs[sl - 1] == '\t')) sl--;
        if (sl >= sizeof(raw_slug)) sl = sizeof(raw_slug) - 1;
        memcpy(raw_slug, hs, sl);
        raw_slug[sl] = '\0';

        const char *ts = pipe + 1;
        while (ts < hdr_end && (*ts == ' ' || *ts == '\t')) ts++;
        size_t tl = (size_t)(hdr_end - ts);
        while (tl > 0 && (ts[tl - 1] == ' ' || ts[tl - 1] == '\t')) tl--;
        if (tl >= sizeof(raw_title)) tl = sizeof(raw_title) - 1;
        memcpy(raw_title, ts, tl);
        raw_title[tl] = '\0';
    } else {
        size_t sl = (size_t)(hdr_end - hs);
        while (sl > 0 && (hs[sl - 1] == ' ' || hs[sl - 1] == '\t')) sl--;
        if (sl >= sizeof(raw_slug)) sl = sizeof(raw_slug) - 1;
        memcpy(raw_slug, hs, sl);
        raw_slug[sl] = '\0';
    }

    const char *bs = hdr_end + 1;
    while (bs < close_tag && (*bs == '\r' || *bs == '\n' || *bs == ' ' || *bs == '\t')) bs++;
    const char *be = close_tag;
    while (be > bs && (be[-1] == '\r' || be[-1] == '\n' || be[-1] == ' ' || be[-1] == '\t')) be--;
    size_t blen = (size_t)(be - bs);

    if (!raw_slug[0] || blen < 8) return false;
    char slug[96], md_path[640];
    sanitize_slug(raw_slug, slug);
    snprintf(md_path, sizeof(md_path), "%s/%s.md", t->memories_dir, slug);
    if (access(md_path, F_OK) == 0) return false;
    char *body = strndup(bs, blen);
    bool saved = body && save_memory_file_checked(t, slug, raw_title[0] ? raw_title : slug, body, blen,
                                                  false, true, NULL, NULL, NULL, 0);
    free(body);
    if (!saved) return false;
    t->memories_dirty = true;
    if (out_saved_slug && slug_cap > 0) snprintf(out_saved_slug, slug_cap, "%s", slug);

    /* Strip the [MEMORY:...]...[/MEMORY] block cleanly from the visible compaction summary */
    char *after = close_tag + 9;
    while (*after == '\r' || *after == '\n' || *after == ' ' || *after == '\t') after++;
    char *cut = open_tag;
    while (cut > summary_in_out && (cut[-1] == '\r' || cut[-1] == '\n' || cut[-1] == ' ' || cut[-1] == '\t')) cut--;
    size_t tail_len = strlen(after);
    if (tail_len > 0 && cut > summary_in_out) {
        *cut++ = '\n';
        *cut++ = '\n';
    }
    memmove(cut, after, tail_len + 1);
    *io_len = (size_t)(cut - summary_in_out) + tail_len;
    return true;
}

/* After a memory was written: keeps it loaded, or says why not */
static void report_memory_saved(PrTools *t, const char *slug, const char *verb, size_t len, bool load_now,
                                PrToolResult *res) {
    t->memories_dirty = true;
    char lerr[192] = {0};
    bool loaded = pr_tools_find_loaded_memory(t, slug) >= 0;
    if (loaded && loaded_memory_bytes(t) > PR_MEMORY_MAX_BYTES) {
        pr_tools_unload_memory(t, slug);
        loaded = false;
        snprintf(lerr, sizeof(lerr), "it was unloaded, because loaded memories can hold %u KB together.",
                 (unsigned)(PR_MEMORY_MAX_BYTES / 1024));
    } else if (!loaded && load_now) {
        loaded = pr_tools_load_memory(t, slug, lerr, sizeof(lerr));
    }

    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "%s memory '%s' (%zu B%s)", verb, slug, len, loaded ? ", loaded" : "");
    pr_buf_printf(&res->output, "Memory '%s' %s (%zu B, ~%zu tok).%s", slug, verb, len, (len + 3u) / 4u,
                  loaded ? " It is loaded: you get its new text with the next message." : " It is not loaded.");
    if (!loaded && lerr[0]) pr_buf_printf(&res->output, " Reason: %s", lerr);
}

static void exec_save_memory(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf name = {0}, title = {0}, content = {0};
    bool append = false, load_now = true;
    pr_json_get_str(args_json, "name", &name);
    pr_json_get_str(args_json, "title", &title);
    pr_json_get_str(args_json, "content", &content);
    pr_json_get_bool(args_json, "append", &append);
    pr_json_get_bool(args_json, "load", &load_now);

    if (!name.data || !name.data[0] || !content.data || !content.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "save_memory -> missing name/content");
        pr_buf_puts(&res->output, "Error: save_memory requires non-empty 'name' and 'content'.");
        goto done;
    }

    char slug[96];
    sanitize_slug(name.data, slug);

    bool appended_existing = false;
    size_t final_len = 0;
    char merr[256] = {0};
    if (!save_memory_file_checked(t, slug, (title.data && title.data[0]) ? title.data : NULL,
                                  content.data, content.len, append, true,
                                  &appended_existing, &final_len, merr, sizeof(merr))) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "save_memory(%s) -> failed", slug);
        pr_buf_printf(&res->output, "Error: %s", merr[0] ? merr : "could not write memory.");
        goto done;
    }

    report_memory_saved(t, slug, appended_existing ? "appended" : "saved", final_len, load_now, res);

done:
    pr_buf_free(&name);
    pr_buf_free(&title);
    pr_buf_free(&content);
}

static void memory_error(PrToolResult *res, const char *tool, const char *slug, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char msg[512];
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    res->ok = false;
    snprintf(res->summary, sizeof(res->summary), "%s(%s) -> failed", tool, slug);
    pr_buf_printf(&res->output, "Error: %s", msg);
}

/* Nano may only change or delete a memory as it is now, not one it never read */
static bool memory_was_read(PrTools *t, const char *tool, const char *slug, const char *path, PrToolResult *res) {
    if (access(path, F_OK) != 0) {
        memory_error(res, tool, slug, "memory '%s' not found. Call list_memories() to see available memories.", slug);
        return false;
    }
    int seen = inspect_read_stamp(t, path);
    if (seen == 1) return true;
    memory_error(res, tool, slug, seen == 0 ? "memory '%s' has not been loaded in this chat. Call load_memory('%s') first."
                                            : "memory '%s' changed since you last read it. Call load_memory('%s') to see it as it is now.",
                 slug, slug);
    return false;
}

static void exec_edit_memory(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf name = {0}, old_arg = {0}, new_arg = {0}, updated = {0};
    char *text = NULL;
    pr_json_get_str(args_json, "name", &name);
    pr_json_get_str(args_json, "old", &old_arg);
    bool has_new = pr_json_get_str(args_json, "new", &new_arg);
    char slug[96] = "", path[640], err[256] = {0};
    if (!name.data || !name.data[0] || !old_arg.data || !old_arg.data[0] || !has_new) {
        memory_error(res, "edit_memory", "", "edit_memory requires 'name', 'old' and 'new' (empty to remove the passage).");
        goto done;
    }
    sanitize_slug(name.data, slug);
    snprintf(path, sizeof(path), "%s/%s.md", t->memories_dir, slug);
    if (!memory_was_read(t, "edit_memory", slug, path, res)) goto done;

    size_t len = 0;
    text = read_entire_file(path, PR_MEMORY_MAX_BYTES, &len);
    if (!text) {
        memory_error(res, "edit_memory", slug, "could not read memory '%s'.", slug);
        goto done;
    }
    const char *at = strstr(text, old_arg.data);
    if (!at) {
        memory_error(res, "edit_memory", slug, "exact 'old' text not found in memory '%s'. Nothing was changed. "
                     "Call load_memory('%s') to see its exact text.", slug, slug);
        goto done;
    }
    if (strstr(at + 1, old_arg.data)) {
        memory_error(res, "edit_memory", slug, "'old' is in memory '%s' more than once; include more text around it. Nothing was changed.", slug);
        goto done;
    }
    size_t before = (size_t)(at - text);
    pr_buf_append(&updated, text, before);
    if (new_arg.len > 0) pr_buf_append(&updated, new_arg.data, new_arg.len);
    pr_buf_append(&updated, at + old_arg.len, len - before - old_arg.len);
    while (updated.len > 0 && isspace((unsigned char)updated.data[updated.len - 1])) updated.data[--updated.len] = '\0';
    if (updated.len == 0) {
        memory_error(res, "edit_memory", slug, "this would leave memory '%s' empty. Call delete_memory('%s') to delete it.", slug, slug);
        goto done;
    }
    size_t final_len = 0;
    if (!save_memory_file_checked(t, slug, NULL, updated.data, updated.len, false, true, NULL, &final_len, err, sizeof(err))) {
        memory_error(res, "edit_memory", slug, "%s", err);
        goto done;
    }
    report_memory_saved(t, slug, "edited", final_len, false, res);

done:
    free(text);
    pr_buf_free(&name);
    pr_buf_free(&old_arg);
    pr_buf_free(&new_arg);
    pr_buf_free(&updated);
}

static void exec_delete_memory(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf name = {0};
    pr_json_get_str(args_json, "name", &name);
    char slug[96], path[640];
    if (!name.data || !name.data[0]) {
        memory_error(res, "delete_memory", "", "delete_memory requires 'name'.");
        pr_buf_free(&name);
        return;
    }
    sanitize_slug(name.data, slug);
    pr_buf_free(&name);
    snprintf(path, sizeof(path), "%s/%s.md", t->memories_dir, slug);
    if (!memory_was_read(t, "delete_memory", slug, path, res)) return;
    if (!pr_tools_delete_memory(t, slug)) {
        memory_error(res, "delete_memory", slug, "could not move memory '%s' to the Trash.", slug);
        return;
    }
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "deleted memory '%s'", slug);
    pr_buf_printf(&res->output, "Memory '%s' was moved to the Trash.", slug);
}

static void exec_load_memory(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf name = {0};
    pr_json_get_str(args_json, "name", &name);
    if (!name.data || !name.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "load_memory -> missing name");
        pr_buf_puts(&res->output, "Error: load_memory requires 'name'.");
        pr_buf_free(&name);
        return;
    }
    char slug[96], err[192] = {0};
    sanitize_slug(name.data, slug);
    if (!pr_tools_load_memory(t, slug, err, sizeof(err))) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "load_memory(%s) -> failed", slug);
        pr_buf_printf(&res->output, "Error: %s Call list_memories() to see available memories.",
                      err[0] ? err : "could not load memory.");
        pr_buf_free(&name);
        return;
    }
    if (!pr_tools_read_loaded_memory(t, pr_tools_find_loaded_memory(t, slug), &res->output)) {
        pr_tools_unload_memory(t, slug);
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "load_memory(%s) -> failed", slug);
        pr_buf_printf(&res->output, "Error: could not read memory '%s'.", slug);
        pr_buf_free(&name);
        return;
    }
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "loaded memory '%s'", slug);
    pr_buf_printf(&res->output, "(It stays loaded, also after compaction, until you call unload_memory('%s').)", slug);
    pr_buf_free(&name);
}

static void exec_unload_memory(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf name = {0};
    pr_json_get_str(args_json, "name", &name);
    if (!name.data || !name.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "unload_memory -> missing name");
        pr_buf_puts(&res->output, "Error: unload_memory requires 'name'.");
        pr_buf_free(&name);
        return;
    }
    char slug[96];
    sanitize_slug(name.data, slug);
    if (!pr_tools_unload_memory(t, slug)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "unload_memory(%s) -> not loaded", slug);
        pr_buf_printf(&res->output, "Memory '%s' is not loaded.", slug);
        pr_buf_free(&name);
        return;
    }
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "unloaded memory '%s'", slug);
    pr_buf_printf(&res->output, "Unloaded memory '%s' (it stays saved). Its text leaves the chat with the next message.", slug);
    pr_buf_free(&name);
}

static void exec_list_memories(PrTools *t, PrToolResult *res) {
    DIR *d = opendir(t->memories_dir);
    if (!d) {
        res->ok = true;
        snprintf(res->summary, sizeof(res->summary), "list_memories (0)");
        pr_buf_puts(&res->output, "No saved memories yet for this workspace.");
        return;
    }
    int n = 0;
    pr_buf_printf(&res->output, "Saved memories (%s):\n", t->memories_dir);
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > 3 && strcmp(de->d_name + l - 3, ".md") == 0) {
            char p[640];
            snprintf(p, sizeof(p), "%s/%s", t->memories_dir, de->d_name);
            struct stat st;
            char sz[32] = "";
            size_t fsz = 0;
            if (stat(p, &st) == 0) {
                fsz = (size_t)st.st_size;
                format_size(st.st_size, sz);
            }
            char slug[96];
            sanitize_slug(de->d_name, slug);
            int midx = pr_tools_find_loaded_memory(t, slug);
            const char *state = midx >= 0 ? "[loaded]" : "[not loaded]";
            pr_buf_printf(&res->output, "  - %s (%s, ~%zu tok) %s\n",
                          slug, sz, (fsz + 3u) / 4u, state);
            n++;
        }
    }
    closedir(d);
    if (n == 0) pr_buf_puts(&res->output, "  (none yet — use save_memory to persist working memories across turns/sessions)\n");
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "list_memories (%d)", n);
}

static bool is_supported_visual_ext(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return false;
    return strcasecmp(dot, ".png") == 0 || strcasecmp(dot, ".jpg") == 0 ||
           strcasecmp(dot, ".jpeg") == 0 || strcasecmp(dot, ".webp") == 0 ||
           strcasecmp(dot, ".gif") == 0 || strcasecmp(dot, ".bmp") == 0 ||
           strcasecmp(dot, ".tif") == 0 || strcasecmp(dot, ".tiff") == 0 ||
           strcasecmp(dot, ".heic") == 0 || strcasecmp(dot, ".pdf") == 0;
}

static void exec_view_image(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf path_arg = {0};
    int page = 1;
    pr_json_get_str(args_json, "path", &path_arg);
    pr_json_get_int(args_json, "page", &page);
    if (page < 1) page = 1;

    const char *rel = path_arg.data ? path_arg.data : "";
    char abs_p[1024], norm_rel[512];
    if (!rel[0] || !resolve_scoped_path(t, rel, false, abs_p, norm_rel)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "view_image(%s) -> not found", rel);
        pr_buf_printf(&res->output, "Error: image/PDF '%s' not found or outside workspace.", rel);
        pr_buf_free(&path_arg);
        return;
    }

    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISREG(st.st_mode)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "view_image(%s) -> not a file", norm_rel);
        pr_buf_printf(&res->output, "Error: '%s' is not a regular file.", norm_rel);
        pr_buf_free(&path_arg);
        return;
    }

    if (!is_supported_visual_ext(abs_p)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "view_image(%s) -> unsupported format", norm_rel);
        pr_buf_printf(&res->output, "Error: '%s' is not a supported image (PNG/JPEG/WebP/HEIC/GIF/TIFF) or PDF file.", norm_rel);
        pr_buf_free(&path_arg);
        return;
    }

    bool is_pdf = (strlen(abs_p) >= 4 && strcasecmp(abs_p + strlen(abs_p) - 4, ".pdf") == 0);
    res->ok = true;
    snprintf(res->jump_path, sizeof(res->jump_path), "%s", norm_rel);
    snprintf(res->attach_image_path, sizeof(res->attach_image_path), "%s", abs_p);
    res->attach_image_page = is_pdf ? page : 0;
    if (is_pdf) {
        snprintf(res->summary, sizeof(res->summary), "%s (page %d)", norm_rel, page);
        pr_buf_printf(&res->output, "Visual image attached for %s (PDF page %d):", norm_rel, page);
    } else {
        snprintf(res->summary, sizeof(res->summary), "%s", norm_rel);
        pr_buf_printf(&res->output, "Visual image attached for %s:", norm_rel);
    }
    pr_buf_free(&path_arg);
}

static void extract_meaningful_tail(const char *s, size_t len, char out[128]) {
    out[0] = '\0';
    if (!s || len == 0) return;
    const char *end = s + len;
    while (end > s) {
        while (end > s && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ' || end[-1] == '\t')) end--;
        if (end <= s) break;
        const char *ls = end;
        while (ls > s && ls[-1] != '\n') ls--;
        size_t ll = (size_t)(end - ls);
        while (ll > 0 && (*ls == ' ' || *ls == '\t')) { ls++; ll--; }
        /* Skip synthetic [exit=N] / [TRUNCATED:...] lines to grab the real last output line */
        if (ll > 0 && strncmp(ls, "[exit=", 6) != 0 && strncmp(ls, "[TRUNCATED:", 11) != 0) {
            size_t take = (ll > 96) ? 96 : ll;
            memcpy(out, ls, take);
            if (ll > 96) memcpy(out + take, "...", 4);
            else out[take] = '\0';
            return;
        }
        end = (ls > s) ? (ls - 1) : s;
    }
}

static void exec_read_tool_output(PrTools *t, const char *args_json, PrToolResult *res) {
    int id = 0, start_line = 1, end_line = 0;
    pr_json_get_int(args_json, "id", &id);
    pr_json_get_int(args_json, "start_line", &start_line);
    pr_json_get_int(args_json, "end_line", &end_line);
    if (id <= 0) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "read_tool_output -> invalid id");
        pr_buf_puts(&res->output, "Error: read_tool_output requires a positive integer 'id'.");
        return;
    }
    char path[640];
    snprintf(path, sizeof(path), "%s/tool_%04d.txt", t->scratch_dir, id);

    PrBuf pat = {0};
    pr_json_get_str(args_json, "pattern", &pat);
    if (pat.len > 0 && access(path, R_OK) == 0) {
        char name[32];
        snprintf(name, sizeof(name), "output #%d", id);
        grep_single_file_smart(t, path, name, pat.data, true, 1, start_line, end_line, 35, res);
        res->jump_path[0] = '\0'; /* not a workspace file */
        res->jump_line = 0;
        snprintf(res->summary, sizeof(res->summary), "tool #%d search '%.60s'", id, pat.data);
        pr_buf_free(&pat);
        return;
    }
    pr_buf_free(&pat);

    if (start_line < 1) start_line = 1;
    if (end_line < start_line) end_line = INT_MAX;
    size_t flen = 0;
    char *txt = read_entire_file(path, 0, &flen);
    if (!txt) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "tool #%d not found", id);
        pr_buf_printf(&res->output, "Error: tool output #%d not found (it may belong to an earlier session).", id);
        return;
    }

    int total_lines = 0;
    for (size_t i = 0; i < flen; i++) if (txt[i] == '\n') total_lines++;
    if (flen > 0 && txt[flen - 1] != '\n') total_lines++;

    res->ok = true;
    if (end_line > total_lines) end_line = total_lines;
    pr_buf_printf(&res->output, "[tool_output #%d | %d lines | %zu bytes]\n", id, total_lines, flen);

    int cur_line = 1;
    const char *p = txt;
    const char *end = txt + flen;
    while (p < end && cur_line <= end_line) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (cur_line >= start_line) {
            if (cur_line > start_line && res->output.len + ll + 128 > PR_MAX_TOOL_CHARS) break;
            pr_buf_printf(&res->output, "%4d | ", cur_line);
            pr_buf_append(&res->output, p, ll);
            pr_buf_append(&res->output, "\n", 1);
        }
        cur_line++;
        if (!nl) break;
        p = nl + 1;
    }
    free(txt);
    int last = cur_line > start_line ? cur_line - 1 : start_line;
    if (last > total_lines) last = total_lines;
    if (last < end_line) pr_buf_printf(&res->output, "[%d more lines: go on with start_line=%d]\n", end_line - last, last + 1);
    snprintf(res->summary, sizeof(res->summary), "tool #%d (L%d-L%d/%d)", id, start_line, last, total_lines);
    pr_trim_line_boundary_id(&res->output, PR_MAX_TOOL_CHARS, 0, res->output.len);
}

int pr_tools_save_spill(PrTools *t, const char *data, size_t len) {
    if (!t || !t->scratch_dir[0] || !data || len == 0) return 0;
    int oid = ++t->next_output_id;
    char spath[640];
    snprintf(spath, sizeof(spath), "%s/tool_%04d.txt", t->scratch_dir, oid);
    if (pr_fs_write_atomic(spath, data, len, false, NULL, NULL) != PR_WRITE_OK) {
        return 0;
    }
    return oid;
}

/* ---------- Main Dispatch ---------- */

void pr_tools_execute(PrTools *t, const PrToolCall *call, PrToolResult *out) {
    memset(out, 0, sizeof(*out));
    double t0 = tools_now_ms();
    if (!call || !call->complete) {
        out->ok = false;
        const char *cname = (call && call->name[0]) ? call->name : "tool";
        bool bad = call && call->bad_args;
        snprintf(out->summary, sizeof(out->summary), "%s -> %s", cname, bad ? "invalid arguments" : "call cut off");
        pr_buf_printf(&out->output, bad
                      ? "Error: the arguments of '%s' are not complete JSON: a closing quote or brace is missing. Nothing was executed."
                      : "Error: the call of '%s' was cut off, because the reply reached its length limit. "
                        "Nothing was executed. Retry with smaller content.",
                      cname);
        out->elapsed_ms = tools_now_ms() - t0;
        return;
    }
    const char *args = (call->args_json.data && call->args_json.data[0]) ? call->args_json.data : "{}";

    if (strcmp(call->name, "list_dir") == 0)                exec_list_dir(t, args, out);
    else if (strcmp(call->name, "file_map") == 0)           exec_file_map(t, args, out);
    else if (strcmp(call->name, "grep") == 0)               exec_grep(t, args, out);
    else if (strcmp(call->name, "read_file") == 0)          exec_read_file(t, args, out);
    else if (strcmp(call->name, "more") == 0)               exec_more(t, out);
    else if (strcmp(call->name, "view_image") == 0)         exec_view_image(t, args, out);
    else if (strcmp(call->name, "edit_file") == 0)          exec_edit_file(t, args, out);
    else if (strcmp(call->name, "write_file") == 0)         exec_write_file(t, args, out);
    else if (strcmp(call->name, "bash") == 0)               exec_bash(t, args, out);
    else if (strcmp(call->name, "bash_status") == 0)        exec_bash_status(t, args, out);
    else if (strcmp(call->name, "bash_stop") == 0)          exec_bash_stop(t, args, out);
    else if (strcmp(call->name, "run_python") == 0)         exec_run_python(t, args, out);
    else if (strcmp(call->name, "save_memory") == 0)        exec_save_memory(t, args, out);
    else if (strcmp(call->name, "edit_memory") == 0)        exec_edit_memory(t, args, out);
    else if (strcmp(call->name, "delete_memory") == 0)      exec_delete_memory(t, args, out);
    else if (strcmp(call->name, "load_memory") == 0)        exec_load_memory(t, args, out);
    else if (strcmp(call->name, "unload_memory") == 0)      exec_unload_memory(t, args, out);
    else if (strcmp(call->name, "list_memories") == 0)      exec_list_memories(t, out);
    else if (strcmp(call->name, "read_tool_output") == 0)   exec_read_tool_output(t, args, out);
    else {
        out->ok = false;
        snprintf(out->summary, sizeof(out->summary), "unknown tool '%s'", call->name);
        pr_buf_printf(&out->output, "Error: unknown tool '%s'.", call->name);
    }

    pr_sha256_hex(out->output.data ? out->output.data : "", out->output.len, out->sha256);

    /* Spill full untruncated output to numbered scratch artifact & apply explicit truncation marker */
    if (strcmp(call->name, "read_tool_output") != 0 && out->output.data && out->output.len > 0) {
        out->raw_bytes = out->output.len;
        extract_meaningful_tail(out->output.data, out->output.len, out->tail_line);
        out->output_id = pr_tools_save_spill(t, out->output.data, out->output.len);
        /* A memory is never cut: loading it allows Nano to replace it, and all loaded ones share PR_MEMORY_MAX_BYTES */
        if (out->output.len > PR_MAX_TOOL_CHARS && strcmp(call->name, "load_memory") != 0) {
            out->truncated = true;
            pr_trim_line_boundary_id(&out->output, PR_MAX_TOOL_CHARS, out->output_id, out->raw_bytes);
        }
    }

    out->elapsed_ms = tools_now_ms() - t0;
}
