#define _DARWIN_C_SOURCE 1

#include "pr_tools.h"
#include "pr_fs.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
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
        pr_buf_printf(b, "\n[TRUNCATED: showing %zu / %zu bytes — call read_tool_output(id=%d) for full output]",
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

        if (tc->name[0]) count++;
        p = next;
    }
    return count;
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

static char *read_entire_file(const char *path, size_t max_bytes, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    size_t n = (size_t)sz;
    if (max_bytes > 0 && n > max_bytes) n = max_bytes;
    char *buf = malloc(n + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1, n, fp);
    fclose(fp);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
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
    snprintf(t->research_dir, sizeof(t->research_dir), "%s/workspaces/%s", app_data, t->folder_hash);
    snprintf(t->memories_dir, sizeof(t->memories_dir), "%s/notes", t->research_dir);
    snprintf(t->kv_dir, sizeof(t->kv_dir), "%s/kv", t->research_dir);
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

    t->last_read_rel[0] = '\0';
    t->last_read_next_line = 1;
    t->last_read_total_lines = 0;
    t->last_read_byte_offset = 0;
    t->last_read_mid_line = false;
    memset(t->read_stamps, 0, sizeof(t->read_stamps));
    t->read_stamp_next = 0;
    t->n_pins = 0;
    t->n_mounted_memories = 0;
    t->n_pending_unmounts = 0;
    t->pins_dirty = false;
    t->memory_mounts_dirty = false;
    pr_tools_load_pins(t);
}

void pr_tools_init(PrTools *t, const char *workspace_root, bool read_only_mode) {
    memset(t, 0, sizeof(*t));
    t->read_only_mode = read_only_mode;
    t->tools_enabled = true;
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
        "\"description\":\"Fast structural map of any file (code functions/structs, markdown headings/questions/landmarks, CSV columns/sample rows, JSON/YAML/TOML keys, or log sections) with exact line numbers. Call this FIRST on large files (>24 KB) before reading.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Relative path to the file\"}},\"required\":[\"path\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"grep\","
        "\"description\":\"Search text files across the workspace (or a single file/line range) using literal text or POSIX extended regex (e.g. a|b). Directory searches cap matches per file and globally, trimming long lines and listing remaining matched files; use glob (e.g. '*.md', '!*.html') to narrow.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"pattern\":{\"type\":\"string\",\"description\":\"Text or POSIX extended regex pattern\"},"
        "\"path\":{\"type\":\"string\",\"description\":\"Optional relative subdirectory or file\"},"
        "\"glob\":{\"type\":\"string\",\"description\":\"Optional filename glob filter for directory searches (e.g. '*.md', '!*.html')\"},"
        "\"ignore_case\":{\"type\":\"boolean\",\"description\":\"Case-insensitive match (default true)\"},"
        "\"context\":{\"type\":\"integer\",\"description\":\"Context lines before/after each match (0-5, default 0)\"},"
        "\"start_line\":{\"type\":\"integer\",\"description\":\"Optional 1-indexed start line when searching a file\"},"
        "\"end_line\":{\"type\":\"integer\",\"description\":\"Optional 1-indexed inclusive end line when searching a file\"},"
        "\"max_results\":{\"type\":\"integer\",\"description\":\"Max total matches to show (default 35, max 150)\"}},"
        "\"required\":[\"pattern\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"description\":\"Read a line range from a workspace file (supports code, markdown, CSV, JSON, logs, PDF). Default peeks ~6 KB; pass start_line/end_line for targeted sections (up to 12 KB). Call more() to continue seamlessly (even mid-line).\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{\"type\":\"string\",\"description\":\"Relative path to the file\"},"
        "\"start_line\":{\"type\":\"integer\",\"description\":\"1-indexed start line (default 1)\"},"
        "\"end_line\":{\"type\":\"integer\",\"description\":\"1-indexed inclusive end line\"}},"
        "\"required\":[\"path\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"more\","
        "\"description\":\"Continue reading from the exact line/byte cursor of the file most recently opened with read_file.\","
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
            "\"description\":\"Replace an exact unique substring in a workspace file. For long blocks, put [upto] on its own line between a unique start anchor and unique end anchor in old.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
            "\"path\":{\"type\":\"string\",\"description\":\"Relative path to the file\"},"
            "\"old\":{\"type\":\"string\",\"description\":\"Exact unique text to replace (may contain [upto] span anchor)\"},"
            "\"new\":{\"type\":\"string\",\"description\":\"Replacement text\"}},"
            "\"required\":[\"path\",\"old\",\"new\"]}}},"

            "{\"type\":\"function\",\"function\":{\"name\":\"write_file\","
            "\"description\":\"Create or overwrite a workspace file with the given content.\","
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
        "\"timeout_s\":{\"type\":\"integer\",\"description\":\"Foreground timeout in seconds (default 20, max 60)\"}},"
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
        "\"timeout_s\":{\"type\":\"integer\",\"description\":\"Timeout in seconds (default 20, max 45)\"}},"
        "\"required\":[\"code\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"save_memory\","
        "\"description\":\"Save, update, or append to your persistent operational memory for this workspace (stored in app data, separate from repo/vault files; persists across sessions; loaded into active KV memory by default, or set load=false to store on disk only). Put substantive facts, counts, decisions, and next steps directly in content — not just links to workspace files (linked files are not automatically in KV).\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"name\":{\"type\":\"string\",\"description\":\"Short slug name (e.g. overview, architecture, findings)\"},"
        "\"title\":{\"type\":\"string\",\"description\":\"Human-readable title (optional when append=true or content starts with # Heading)\"},"
        "\"content\":{\"type\":\"string\",\"description\":\"Substantive operational markdown content (facts, counts, decisions, next steps — not bare file links)\"},"
        "\"append\":{\"type\":\"boolean\",\"description\":\"Append content to an existing memory instead of replacing it (default false)\"},"
        "\"load\":{\"type\":\"boolean\",\"description\":\"Keep this memory loaded in active KV memory immediately (default true; set false to store on disk only)\"}},"
        "\"required\":[\"name\",\"content\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"load_memory\","
        "\"description\":\"Load a saved memory entry into active KV memory so you can read and reference it directly across turns and compaction. Stays loaded until you call unload_memory.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"Memory slug name\"}},\"required\":[\"name\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"unload_memory\","
        "\"description\":\"Unload a memory entry from active KV memory when finished with that topic (the memory stays saved on disk).\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"Memory slug name\"}},\"required\":[\"name\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"list_memories\","
        "\"description\":\"List persistent memory entries saved for this workspace with sizes and whether each is loaded in active memory or on disk.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"pin_file\","
        "\"description\":\"Pin a workspace text/Markdown/PDF file (<=96 KB) as a persistent reference document kept available across turns and sessions. For files >96 KB, use file_map and grep instead.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Relative file path to pin\"}},\"required\":[\"path\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"unpin_file\","
        "\"description\":\"Unpin a previously pinned reference file to free context space.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Relative file path to unpin\"}},\"required\":[\"path\"]}}},"

        "{\"type\":\"function\",\"function\":{\"name\":\"read_tool_output\","
        "\"description\":\"Read lines from a saved full tool output artifact by its numeric id (used when an earlier tool output was truncated or evicted from KV).\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"id\":{\"type\":\"integer\",\"description\":\"Numeric tool output artifact id (e.g. 2)\"},"
        "\"start_line\":{\"type\":\"integer\",\"description\":\"1-indexed start line (default 1)\"},"
        "\"end_line\":{\"type\":\"integer\",\"description\":\"1-indexed inclusive end line (default start+149)\"}},"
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

/* Walk workspace (depth <= 3) for compact Vault Markdown note list in [SYSTEM_PROMPT] */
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

void pr_tools_build_system_prompt(const PrTools *t, PrBuf *out) {
    pr_buf_clear(out);
    const char *base = strrchr(t->workspace_real, '/');
    base = base ? (base + 1) : t->workspace_real;
    char git_info[128];
    read_git_head_short(t->workspace_real, git_info, sizeof(git_info));

    pr_buf_printf(out,
        "You are Poisson Rouge, a concise, technically rigorous local coding & research companion running on Apple Silicon.\n"
        "Workspace: '%s' (cwd: %s%s%s | %s mode).\n"
        "- Explore files directly with your tools. Never invent facts, symbols, numbers, or paths.\n"
        "- Only cite file lines, counts, or command output directly visible in your current context. If an earlier tool output was evicted or truncated, call read_tool_output(id), re-read/re-run, or state that it was not verified.\n"
        "- Link vault notes with Obsidian-style [[Note]] (no .md extension) for whole notes, and [[Note#L42|short label]] or [[Note#L42-L60|short label]] (or [short label](path#L42-L60) for non-Markdown files) whenever citing a specific line or range — works in both Chat and vault .md notes with hover Quick-Peek and full-range highlight/jump. Avoid verbose parentheticals like '(file.md, lines X-Y)'.\n"
        "- For large files (>24 KB — code, transcripts, logs, CSV, JSON), call file_map(path) FIRST to get an instant structural map, then use grep(pattern, path, context=1, start_line=...) or targeted read_file(path, start_line, end_line) instead of reading sequentially from line 1. Use run_python for bulk aggregation/parsing.\n",
        base,
        t->workspace_real,
        git_info[0] ? " | git: " : "",
        git_info[0] ? git_info : "",
        t->read_only_mode ? "READ-ONLY SANDBOX" : "READ-WRITE"
    );
    if (t->tools_enabled) {
        if (!t->read_only_mode) {
            pr_buf_puts(out,
                "- For code edits, prefer edit_file with exact unique old->new (or [upto] between unique start/end lines for larger spans), and verify builds/tests with bash.\n"
            );
        }
        pr_buf_puts(out,
            "- Memory (save_memory, load_memory, unload_memory, list_memories) is your operational context across runs (stored in app data, NOT workspace files, always available even in read-only mode): put substantive facts, counts, decisions, and next steps directly inside memories — not just links to workspace files (linked file contents are not automatically in KV). Before re-exploring this workspace, check Saved memories below and call load_memory(name) for any relevant entry (loaded memories stay in KV across turns and compaction until you call unload_memory). Use pin_file/unpin_file to keep key workspace files loaded.\n"
            "- When making parallel tool calls, prefer 2-4 focused calls per step so results stay untruncated.\n"
        );
    }

    /* Compact Vault Markdown map (up to 40 notes, sorted; cached inside base_state.prckpt!) */
    char *md_list[40];
    int n_md = 0;
    collect_vault_md(t->workspace_real, "", 0, md_list, &n_md, 40);
    if (n_md > 0) {
        qsort(md_list, (size_t)n_md, sizeof(char *), cmp_str_ptr);
        pr_buf_printf(out, "\nVault Markdown notes (%d%s): ", n_md, n_md == 40 ? "+" : "");
        for (int i = 0; i < n_md; i++) {
            if (i > 0) pr_buf_puts(out, ", ");
            pr_buf_puts(out, md_list[i]);
            free(md_list[i]);
        }
        pr_buf_puts(out, "\n");
    }

    /* Plain 1-line manifest of pinned reference files (no engine/cartridge jargon!) */
    if (t->n_pins > 0) {
        pr_buf_puts(out, "Pinned reference files loaded in memory: ");
        for (int i = 0; i < t->n_pins; i++) {
            if (i > 0) pr_buf_puts(out, ", ");
            pr_buf_puts(out, t->pins[i].rel_path);
        }
        pr_buf_puts(out, " (you can answer questions about them directly without re-reading unless you need exact line numbers for edit_file).\n");
    }

    /* Compact 1-line-per-memory index (memories are loaded on demand per session via load_memory) */
    if (!t->tools_enabled) return;
    DIR *d = opendir(t->memories_dir);
    if (!d) return;

    char *names[64];
    int n_mems = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && n_mems < 64) {
        size_t l = strlen(de->d_name);
        if (l > 3 && strcmp(de->d_name + l - 3, ".md") == 0) {
            names[n_mems++] = strdup(de->d_name);
        }
    }
    closedir(d);

    if (n_mems > 0) {
        qsort(names, (size_t)n_mems, sizeof(char *), cmp_str_ptr);
        pr_buf_puts(out, "\nSaved memories for this workspace (stored in app data, NOT inside the workspace folder — call load_memory(name) to load into active KV, never read_file/grep/bash):\n");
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
    }
    for (int i = 0; i < n_mems; i++) free(names[i]);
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

/* Native recursive grep fallback + subprocess helper */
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
    const size_t cap_bytes = (max_line_bytes > 0) ? 262144u : 131072u;
    size_t cur_line_len = 0;
    bool line_clipped = false;

    for (;;) {
        if (!pipe_eof) {
            ssize_t n = read(pfd[0], tmp, sizeof(tmp));
            if (n > 0) {
                if (max_line_bytes == 0) {
                    if (out->len < cap_bytes) pr_buf_append(out, tmp, (size_t)n);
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

static bool str_contains_ci(const char *hay, const char *ned) {
    size_t nl = strlen(ned);
    if (nl == 0) return true;
    for (const char *h = hay; *h; h++) {
        size_t i = 0;
        while (i < nl && h[i] && tolower((unsigned char)h[i]) == tolower((unsigned char)ned[i])) i++;
        if (i == nl) return true;
    }
    return false;
}

static void grep_walk(const char *base_real, const char *cur_abs, const char *pattern,
                      bool ignore_case, PrBuf *out, int *matches, int max_matches) {
    if (*matches >= max_matches) return;
    struct stat st;
    if (lstat(cur_abs, &st) != 0) return;
    if (S_ISLNK(st.st_mode)) return;

    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(cur_abs);
        if (!d) return;
        struct dirent *de;
        while ((de = readdir(d)) != NULL && *matches < max_matches) {
            if (de->d_name[0] == '.' && (strcmp(de->d_name, ".") == 0 ||
                strcmp(de->d_name, "..") == 0 || strcmp(de->d_name, ".git") == 0)) continue;
            if (strcmp(de->d_name, "build") == 0 || strcmp(de->d_name, "node_modules") == 0) continue;
            char child[1400];
            snprintf(child, sizeof(child), "%s/%s", cur_abs, de->d_name);
            grep_walk(base_real, child, pattern, ignore_case, out, matches, max_matches);
        }
        closedir(d);
        return;
    }

    if (!S_ISREG(st.st_mode) || st.st_size == 0 || st.st_size > 4 * 1024 * 1024) return;
    size_t flen = 0;
    char *data = read_entire_file(cur_abs, 2 * 1024 * 1024, &flen);
    if (!data) return;
    if (is_binary_sample(data, flen)) { free(data); return; }

    size_t blen = strlen(base_real);
    const char *rel = cur_abs;
    if (strncmp(cur_abs, base_real, blen) == 0) {
        rel = cur_abs + blen;
        if (*rel == '/') rel++;
    }

    int line_no = 1;
    char *p = data;
    while (*p && *matches < max_matches) {
        char *nl = strchr(p, '\n');
        if (nl) *nl = '\0';
        bool hit = ignore_case ? str_contains_ci(p, pattern) : (strstr(p, pattern) != NULL);
        if (hit) {
            size_t ll = strlen(p);
            if (ll > 220) ll = 220;
            pr_buf_printf(out, "%s:%d: %.*s\n", rel, line_no, (int)ll, p);
            (*matches)++;
        }
        if (!nl) break;
        p = nl + 1;
        line_no++;
    }
    free(data);
}

/* Helper: load workspace file text (with on-demand pdftotext for PDFs) */
static char *load_text_or_pdf(PrTools *t, const char *abs_p, size_t max_bytes, size_t *out_len, bool *out_binary) {
    if (out_binary) *out_binary = false;
    if (out_len) *out_len = 0;
    size_t pl = strlen(abs_p);
    bool is_pdf = (pl > 4 && strcasecmp(abs_p + pl - 4, ".pdf") == 0);
    if (is_pdf) {
        const char *pdf_bin = NULL;
        if (access("/opt/homebrew/bin/pdftotext", X_OK) == 0) pdf_bin = "/opt/homebrew/bin/pdftotext";
        else if (access("/usr/local/bin/pdftotext", X_OK) == 0) pdf_bin = "/usr/local/bin/pdftotext";
        if (pdf_bin) {
            PrBuf pbuf = {0};
            const char *argv[] = { pdf_bin, abs_p, "-", NULL };
            int ec = 0;
            run_capture_argv(argv, t->workspace_real, 12, t->is_cancelled, t->cancel_ud, &pbuf, &ec);
            if (ec == 0 && pbuf.data) {
                if (out_len) *out_len = pbuf.len;
                return pbuf.data;
            }
            pr_buf_free(&pbuf);
        }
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

static bool path_has_ext_ci(const char *path, const char *ext) {
    size_t pl = strlen(path), el = strlen(ext);
    return pl >= el && strcasecmp(path + pl - el, ext) == 0;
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

/* Universal <2ms C11 structural map of ANY file (code, CSV/TSV, JSON/YAML/TOML, Markdown, logs, transcripts) */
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
    char *content = load_text_or_pdf(t, abs_p, 8 * 1024 * 1024, &clen, &is_bin);
    if (!content) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "file_map(%s) -> %s", norm_rel, is_bin ? "binary" : "error");
        if (is_bin) pr_buf_printf(&res->output, "'%s' is a binary file. Use run_python or view_image.", norm_rel);
        else        pr_buf_printf(&res->output, "Error: cannot read '%s': %s", norm_rel, strerror(errno));
        pr_buf_free(&path_arg);
        return;
    }

    /* Index line starts once in a single linear pass */
    int cap_l = 256, n_lines = 0;
    const char **lptr = malloc((size_t)cap_l * sizeof(const char *));
    size_t *llen = malloc((size_t)cap_l * sizeof(size_t));
    if (!lptr || !llen) {
        free(lptr); free(llen); free(content); pr_buf_free(&path_arg);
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
            if (!np || !nl) { free(np ? np : lptr); free(nl ? nl : llen); free(content); pr_buf_free(&path_arg); return; }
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

    bool is_code = path_has_ext_ci(norm_rel, ".c") || path_has_ext_ci(norm_rel, ".h") ||
                   path_has_ext_ci(norm_rel, ".m") || path_has_ext_ci(norm_rel, ".mm") ||
                   path_has_ext_ci(norm_rel, ".cpp") || path_has_ext_ci(norm_rel, ".hpp") ||
                   path_has_ext_ci(norm_rel, ".metal") || path_has_ext_ci(norm_rel, ".py") ||
                   path_has_ext_ci(norm_rel, ".js") || path_has_ext_ci(norm_rel, ".ts") ||
                   path_has_ext_ci(norm_rel, ".tsx") || path_has_ext_ci(norm_rel, ".rs") ||
                   path_has_ext_ci(norm_rel, ".go") || path_has_ext_ci(norm_rel, ".java") ||
                   path_has_ext_ci(norm_rel, ".swift") || path_has_ext_ci(norm_rel, ".sh") ||
                   strcasecmp(norm_rel, "Makefile") == 0;
    bool is_csv  = path_has_ext_ci(norm_rel, ".csv") || path_has_ext_ci(norm_rel, ".tsv");
    bool is_struct = path_has_ext_ci(norm_rel, ".json") || path_has_ext_ci(norm_rel, ".jsonl") ||
                     path_has_ext_ci(norm_rel, ".yaml") || path_has_ext_ci(norm_rel, ".yml") ||
                     path_has_ext_ci(norm_rel, ".toml");

    pr_buf_printf(&res->output, "File Map: %s (%d lines | %.1f KB | ~%zuK tokens | type=%s)\n",
                  norm_rel, n_lines, (double)clen / 1024.0, (clen / 4096) ? (clen / 4096) : 1,
                  is_code ? "code" : (is_csv ? "table" : (is_struct ? "structured" : "document")));

    if (is_csv) {
        if (n_lines > 0) {
            pr_buf_puts(&res->output, "Header (L1): ");
            append_trimmed_snippet(&res->output, lptr[0], llen[0], 180);
            pr_buf_puts(&res->output, "\nSample rows across file:\n");
            int samples[6] = { 1, n_lines / 5, (2 * n_lines) / 5, (3 * n_lines) / 5, (4 * n_lines) / 5, n_lines - 1 };
            int last_s = -1;
            for (int k = 0; k < 6; k++) {
                int idx = samples[k];
                if (idx < 1 || idx >= n_lines || idx == last_s) continue;
                last_s = idx;
                pr_buf_printf(&res->output, "  L%d: ", idx + 1);
                append_trimmed_snippet(&res->output, lptr[idx], llen[idx], 130);
                pr_buf_puts(&res->output, "\n");
            }
        }
    } else if (is_code) {
        pr_buf_puts(&res->output, "Declarations & section headers:\n");
        int shown = 0;
        for (int i = 0; i < n_lines && shown < 55; i++) {
            const char *s = lptr[i];
            size_t len = llen[i];
            if (len < 3) continue;
            bool hit = false;
            /* Section comment banners like C block-comment or line-comment dividers */
            if (len >= 6 && ((strncmp(s, "/* ---", 6) == 0) || (strncmp(s, "// ---", 6) == 0) ||
                             (strncmp(s, "# ===", 5) == 0) || (strncmp(s, "/* ===", 6) == 0))) {
                hit = true;
            } else if (s[0] != ' ' && s[0] != '\t' && s[0] != '/' && s[0] != '*' && s[0] != '#' && s[0] != '}' && s[0] != '{') {
                /* Top-level declarations (functions, structs, classes, defs, targets) */
                if (strncmp(s, "def ", 4) == 0 || strncmp(s, "async def ", 10) == 0 ||
                    strncmp(s, "class ", 6) == 0 || strncmp(s, "fn ", 3) == 0 ||
                    strncmp(s, "pub fn ", 7) == 0 || strncmp(s, "func ", 5) == 0 ||
                    strncmp(s, "struct ", 7) == 0 || strncmp(s, "typedef ", 8) == 0 ||
                    strncmp(s, "enum ", 5) == 0 || strncmp(s, "export ", 7) == 0 ||
                    strncmp(s, "function ", 9) == 0 || strncmp(s, "@implementation ", 16) == 0 ||
                    strncmp(s, "@interface ", 11) == 0 || strncmp(s, "kernel ", 7) == 0 ||
                    (memchr(s, '(', len) != NULL && (s[len - 1] == '{' || s[len - 1] == ')' || s[len - 1] == ':'))) {
                    hit = true;
                }
            }
            if (hit) {
                pr_buf_printf(&res->output, "  L%d: ", i + 1);
                append_trimmed_snippet(&res->output, s, len, 110);
                pr_buf_puts(&res->output, "\n");
                shown++;
            }
        }
        if (shown == 0) pr_buf_puts(&res->output, "  (no top-level symbols detected)\n");
    } else if (is_struct) {
        if (path_has_ext_ci(norm_rel, ".jsonl")) {
            pr_buf_puts(&res->output, "Sample JSONL records across file:\n");
            int step = (n_lines > 12) ? (n_lines / 12) : 1;
            for (int i = 0; i < n_lines; i += step) {
                pr_buf_printf(&res->output, "  L%d: ", i + 1);
                append_trimmed_snippet(&res->output, lptr[i], llen[i], 120);
                pr_buf_puts(&res->output, "\n");
            }
        } else {
            pr_buf_puts(&res->output, "Top-level keys / sections:\n");
            int shown = 0;
            for (int i = 0; i < n_lines && shown < 50; i++) {
                const char *s = lptr[i];
                size_t len = llen[i];
                if (len < 2) continue;
                size_t ind = 0;
                while (ind < len && s[ind] == ' ') ind++;
                if (ind <= 2 && ((s[ind] == '"' && memchr(s + ind, ':', len - ind)) ||
                                 s[ind] == '[' ||
                                 (isalnum((unsigned char)s[ind]) && memchr(s + ind, ':', len - ind)))) {
                    pr_buf_printf(&res->output, "  L%d: ", i + 1);
                    append_trimmed_snippet(&res->output, s, len, 110);
                    pr_buf_puts(&res->output, "\n");
                    shown++;
                }
            }
        }
    } else {
        /* Markdown / Prose / Transcripts / Logs: headings + evenly sampled landmarks across ENTIRE file */
        int n_heads = 0;
        PrBuf heads = {0};
        for (int i = 0; i < n_lines && n_heads < 40; i++) {
            const char *s = lptr[i];
            size_t len = llen[i];
            if (len >= 2 && s[0] == '#' && (s[1] == ' ' || s[1] == '#')) {
                pr_buf_printf(&heads, "  L%d: ", i + 1);
                append_trimmed_snippet(&heads, s, len, 100);
                pr_buf_puts(&heads, "\n");
                n_heads++;
            }
        }
        if (n_heads > 0) {
            pr_buf_printf(&res->output, "Headings (%d%s):\n", n_heads, n_heads == 40 ? "+" : "");
            pr_buf_append(&res->output, heads.data, heads.len);
        }
        pr_buf_free(&heads);

        /* Always emit evenly spaced landmarks across the whole file so unheaded stretches (like ChatGPT exports or logs) are 100% visible! */
        int buckets = (n_lines > 400) ? 16 : ((n_lines > 80) ? 8 : 0);
        if (buckets > 0) {
            pr_buf_printf(&res->output, "Landmarks across L1..L%d (sampled prompts / section starts):\n", n_lines);
            int span = n_lines / buckets;
            if (span < 1) span = 1;
            for (int b = 0; b < buckets; b++) {
                int lo = b * span;
                int hi = (b + 1 == buckets) ? n_lines : (b + 1) * span;
                /* Prefer a short standalone question/prompt line (ends with '?' or follows blank line) inside this bucket */
                int pick = -1;
                for (int i = lo; i < hi; i++) {
                    size_t len = llen[i];
                    if (len >= 8 && len <= 140 && (i == 0 || llen[i - 1] == 0) &&
                        (lptr[i][len - 1] == '?' || strncmp(lptr[i], "User:", 5) == 0 ||
                         strncmp(lptr[i], "##", 2) == 0 || strncmp(lptr[i], "You said:", 9) == 0)) {
                        pick = i;
                        break;
                    }
                }
                if (pick < 0) {
                    for (int i = lo; i < hi; i++) {
                        if (llen[i] >= 6) { pick = i; break; }
                    }
                }
                if (pick >= 0) {
                    pr_buf_printf(&res->output, "  L%d: ", pick + 1);
                    append_trimmed_snippet(&res->output, lptr[pick], llen[pick], 105);
                    pr_buf_puts(&res->output, "\n");
                }
            }
        }
    }

    pr_buf_puts(&res->output, "Tip: use grep(pattern, path, context=1, start_line=...) or read_file(path, start_line, end_line) to inspect any section.");
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "map %s (%d lines)", norm_rel, n_lines);
    snprintf(res->jump_path, sizeof(res->jump_path), "%s", norm_rel);
    res->jump_line = 1;

    free(lptr);
    free(llen);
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
    char *content = load_text_or_pdf(t, abs_p, 8 * 1024 * 1024, &clen, &is_bin);
    if (!content) {
        res->ok = false;
        pr_buf_printf(&res->output, is_bin ? "'%s' is binary." : "Error reading '%s'.", norm_rel);
        return;
    }

    pat = strip_pcre_inline_flags(pat, &ignore_case);
    regex_t rx;
    bool use_rx = false;
    int rflags = REG_EXTENDED | (ignore_case ? REG_ICASE : 0);
    if (pat[0] && regcomp(&rx, pat, rflags) == 0) use_rx = true;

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

typedef struct {
    char path[256];
    int  total;
    int  shown;
} DirGrepFile;

static int cmp_dir_grep_file_desc(const void *a, const void *b) {
    const DirGrepFile *fa = (const DirGrepFile *)a;
    const DirGrepFile *fb = (const DirGrepFile *)b;
    if (fb->total != fa->total) return fb->total - fa->total;
    return strcmp(fa->path, fb->path);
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

static void format_dir_grep_output(const PrBuf *raw, const char *pat, int max_results, int per_file,
                                   PrBuf *out, char *jump_path, size_t jump_cap, int *jump_line) {
    if (!raw->data || raw->len == 0) {
        pr_buf_printf(out, "No matches for '%s'.", pat);
        return;
    }

    DirGrepFile files[256];
    int n_files = 0;
    int extra_files = 0;
    int total_matches = 0;
    int shown_matches = 0;
    bool emitting = true;
    const size_t grep_budget = PR_MAX_TOOL_CHARS - 900u;

    const char *p = raw->data;
    const char *end = raw->data + raw->len;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t llen = nl ? (size_t)(nl - p) : (size_t)(end - p);
        while (llen > 0 && p[llen - 1] == '\r') llen--;

        const char *fpath = NULL;
        size_t fplen = 0;
        int lineno = 0;
        if (parse_grep_match_line(p, llen, &fpath, &fplen, &lineno)) {
            total_matches++;
            if (total_matches == 1 && jump_path && jump_cap > 0 && fplen < jump_cap) {
                memcpy(jump_path, fpath, fplen);
                jump_path[fplen] = '\0';
                if (jump_line) *jump_line = lineno;
            }
            int fidx = -1;
            for (int i = 0; i < n_files; i++) {
                if (strlen(files[i].path) == fplen && memcmp(files[i].path, fpath, fplen) == 0) {
                    fidx = i;
                    break;
                }
            }
            if (fidx < 0) {
                if (n_files < 256) {
                    fidx = n_files++;
                    size_t cp = (fplen < sizeof(files[fidx].path) - 1) ? fplen : (sizeof(files[fidx].path) - 1);
                    memcpy(files[fidx].path, fpath, cp);
                    files[fidx].path[cp] = '\0';
                    files[fidx].total = 0;
                    files[fidx].shown = 0;
                } else {
                    extra_files++;
                }
            }
            if (fidx >= 0) files[fidx].total++;

            if (shown_matches < max_results && out->len < grep_budget) {
                const char *emit = p;
                size_t elen = llen;
                if (elen >= 2 && emit[0] == '.' && emit[1] == '/') { emit += 2; elen -= 2; }
                pr_buf_append(out, emit, elen);
                pr_buf_append(out, "\n", 1);
                shown_matches++;
                if (fidx >= 0) files[fidx].shown++;
                emitting = true;
            } else {
                emitting = false;
            }
        } else if (llen > 0 && emitting && shown_matches < max_results && out->len < grep_budget) {
            /* Context line (`path-lineno-text`) or hunk separator `--` */
            const char *emit = p;
            size_t elen = llen;
            if (elen >= 2 && emit[0] == '.' && emit[1] == '/') { emit += 2; elen -= 2; }
            pr_buf_append(out, emit, elen);
            pr_buf_append(out, "\n", 1);
        }

        if (!nl) break;
        p = nl + 1;
    }

    if (total_matches == 0) {
        /* Pass through stderr / regex errors if any, otherwise report clean zero-match */
        size_t cp = (raw->len < 1500) ? raw->len : 1500;
        pr_buf_append(out, raw->data, cp);
        return;
    }

    bool any_per_file_cap = false;
    DirGrepFile more_list[256];
    int n_more = 0;
    for (int i = 0; i < n_files; i++) {
        if (files[i].total >= per_file) any_per_file_cap = true;
        if (files[i].total > files[i].shown || files[i].total >= per_file) {
            more_list[n_more++] = files[i];
        }
    }

    if (total_matches > shown_matches || any_per_file_cap || extra_files > 0) {
        if (n_more > 1) qsort(more_list, (size_t)n_more, sizeof(DirGrepFile), cmp_dir_grep_file_desc);
        pr_buf_printf(out, "[Showing %d of %d%s matches across %d%s file%s (max %d/file).",
                      shown_matches, total_matches, any_per_file_cap ? "+" : "",
                      n_files + extra_files, extra_files > 0 ? "+" : "",
                      (n_files + extra_files == 1) ? "" : "s", per_file);
        if (n_more > 0) {
            pr_buf_puts(out, " More in: ");
            int lim = (n_more < 10) ? n_more : 10;
            for (int i = 0; i < lim; i++) {
                if (i > 0) pr_buf_puts(out, ", ");
                pr_buf_printf(out, "%s (%d%s)", more_list[i].path, more_list[i].total,
                              more_list[i].total >= per_file ? "+" : "");
            }
            if (n_more > lim || extra_files > 0) {
                pr_buf_printf(out, ", +%d more", (n_more - lim) + extra_files);
            }
            pr_buf_puts(out, ".");
        }
        pr_buf_puts(out, " Narrow with path= or glob= (e.g. glob=\"*.md\").]");
    } else {
        pr_buf_printf(out, "[%d match%s across %d file%s]",
                      total_matches, total_matches == 1 ? "" : "es",
                      n_files, n_files == 1 ? "" : "s");
    }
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

    if (!pat.data || !pat.data[0]) {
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

    /* Directory search: ripgrep first, else macOS /usr/bin/grep -rnEI, else native walker.
     * Cap per-file matches (<=10) and trim long lines on the pipe so 1 noisy HTML/JSON file
     * never starves the rest of the workspace. */
    const char *rg_bin = NULL;
    if (access("/opt/homebrew/bin/rg", X_OK) == 0) rg_bin = "/opt/homebrew/bin/rg";
    else if (access("/usr/local/bin/rg", X_OK) == 0) rg_bin = "/usr/local/bin/rg";

    int per_file = (max_results < 10) ? max_results : 10;
    char per_file_arg[32], ctx_arg[16];
    snprintf(per_file_arg, sizeof(per_file_arg), "%d", per_file);
    snprintf(ctx_arg, sizeof(ctx_arg), "%d", context);

    PrBuf raw_out = {0};
    if (rg_bin) {
        const char *argv[24];
        int ac = 0;
        argv[ac++] = rg_bin;
        argv[ac++] = "--no-heading";
        argv[ac++] = "--line-number";
        argv[ac++] = "--color=never";
        argv[ac++] = "--max-columns";
        argv[ac++] = "220";
        argv[ac++] = "--max-columns-preview";
        argv[ac++] = "--max-count";
        argv[ac++] = per_file_arg;
        if (glob_arg.data && glob_arg.data[0]) {
            argv[ac++] = "-g";
            argv[ac++] = glob_arg.data;
        }
        if (context > 0) { argv[ac++] = "-C"; argv[ac++] = ctx_arg; }
        if (ignore_case) argv[ac++] = "-i";
        argv[ac++] = "--";
        argv[ac++] = pat.data;
        argv[ac++] = norm_rel[0] ? norm_rel : ".";
        argv[ac] = NULL;

        int ec = 0;
        run_capture_argv_ex(argv, t->workspace_real, 12, t->is_cancelled, t->cancel_ud, &raw_out, &ec, 240u);
        res->ok = true;
    } else if (access("/usr/bin/grep", X_OK) == 0) {
        bool eff_icase = ignore_case;
        const char *eff_pat = strip_pcre_inline_flags(pat.data, &eff_icase);
        char glob_flag[280] = {0};
        const char *argv[22];
        int ac = 0;
        argv[ac++] = "/usr/bin/grep";
        argv[ac++] = "-rnEI";
        argv[ac++] = "-m";
        argv[ac++] = per_file_arg;
        if (context > 0) { argv[ac++] = "-C"; argv[ac++] = ctx_arg; }
        argv[ac++] = "--exclude-dir=.git";
        argv[ac++] = "--exclude-dir=build";
        argv[ac++] = "--exclude-dir=weights";
        if (glob_arg.data && glob_arg.data[0]) {
            if (glob_arg.data[0] == '!' && glob_arg.data[1]) {
                snprintf(glob_flag, sizeof(glob_flag), "--exclude=%s", glob_arg.data + 1);
            } else {
                snprintf(glob_flag, sizeof(glob_flag), "--include=%s", glob_arg.data);
            }
            argv[ac++] = glob_flag;
        }
        if (eff_icase) argv[ac++] = "-i";
        argv[ac++] = "--";
        argv[ac++] = eff_pat[0] ? eff_pat : pat.data;
        argv[ac++] = norm_rel[0] ? norm_rel : ".";
        argv[ac] = NULL;

        int ec = 0;
        run_capture_argv_ex(argv, t->workspace_real, 12, t->is_cancelled, t->cancel_ud, &raw_out, &ec, 240u);
        res->ok = true;
    } else {
        int matches = 0;
        bool eff_icase = ignore_case;
        const char *eff_pat = strip_pcre_inline_flags(pat.data, &eff_icase);
        grep_walk(t->workspace_real, abs_p, eff_pat[0] ? eff_pat : pat.data, eff_icase, &raw_out, &matches, max_results);
        res->ok = true;
    }

    format_dir_grep_output(&raw_out, pat.data, max_results, per_file,
                           &res->output, res->jump_path, sizeof(res->jump_path), &res->jump_line);
    pr_buf_free(&raw_out);

    snprintf(res->summary, sizeof(res->summary), "grep \"%s\"%s%s",
             pat.data, norm_rel[0] ? " in " : "", norm_rel);

done:
    pr_buf_free(&pat);
    pr_buf_free(&path_arg);
    pr_buf_free(&glob_arg);
}

void pr_tools_clear_read_stamps(PrTools *t) {
    if (!t) return;
    memset(t->read_stamps, 0, sizeof(t->read_stamps));
    t->read_stamp_next = 0;
    t->last_read_rel[0] = '\0';
    t->last_read_next_line = 0;
    t->last_read_total_lines = 0;
    t->last_read_byte_offset = 0;
    t->last_read_mid_line = false;
}

static void record_read_stamp(PrTools *t, const char *abs_p) {
    if (!t || !abs_p || !abs_p[0]) return;
    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISREG(st.st_mode)) return;
    int slot = -1;
    for (int i = 0; i < PR_MAX_READ_STAMPS; i++) {
        if (t->read_stamps[i].abs_path[0] && strcmp(t->read_stamps[i].abs_path, abs_p) == 0) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        slot = t->read_stamp_next % PR_MAX_READ_STAMPS;
        t->read_stamp_next = (t->read_stamp_next + 1) % PR_MAX_READ_STAMPS;
    }
    snprintf(t->read_stamps[slot].abs_path, sizeof(t->read_stamps[slot].abs_path), "%s", abs_p);
    t->read_stamps[slot].mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
    t->read_stamps[slot].mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
    t->read_stamps[slot].size       = (size_t)st.st_size;
}

/* Return 1 if fresh read stamp exists, 0 if no stamp, -1 if file changed since stamp */
static int inspect_read_stamp(const PrTools *t, const char *abs_p) {
    if (!t || !abs_p || !abs_p[0]) return 0;
    for (int i = 0; i < PR_MAX_READ_STAMPS; i++) {
        if (t->read_stamps[i].abs_path[0] && strcmp(t->read_stamps[i].abs_path, abs_p) == 0) {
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

static void read_file_range(PrTools *t, const char *rel, int start_line, int end_line,
                            bool explicit_end, size_t byte_offset, bool mid_line, PrToolResult *res) {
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
    if (!explicit_end || end_line < start_line) end_line = start_line + (explicit_end ? 219 : 99);
    if (end_line - start_line + 1 > 220) end_line = start_line + 219;

    size_t clen = 0;
    bool is_bin = false;
    char *content = load_text_or_pdf(t, abs_p, 8 * 1024 * 1024, &clen, &is_bin);
    if (!content) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "read(%s) -> %s", norm_rel, is_bin ? "binary" : "error");
        if (is_bin) pr_buf_printf(&res->output, "'%s' is a binary file. Use run_python or view_image.", norm_rel);
        else        pr_buf_printf(&res->output, "Error: cannot read '%s': %s", norm_rel, strerror(errno));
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

    /* Leaner default peek (6 KB = 2x faster prefill!) vs full 11.2 KB when caller requests an explicit range */
    const size_t read_budget = explicit_end ? (PR_MAX_TOOL_CHARS - 640) : 6000u;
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

    /* Save exact byte-offset + mid-line cursor for seamless more() + fresh mtime stamp */
    record_read_stamp(t, abs_p);
    snprintf(t->last_read_rel, sizeof(t->last_read_rel), "%s", norm_rel);
    t->last_read_next_line = next_mid_line ? actual_end : (actual_end + 1);
    t->last_read_total_lines = total_lines;
    t->last_read_byte_offset = next_byte_off;
    t->last_read_mid_line = next_mid_line;

    if (more_remaining) {
        if (next_mid_line) {
            pr_buf_printf(&res->output, "[Line %d continues at byte %zu — call more() to continue reading this line]\n",
                          actual_end, next_byte_off);
        } else {
            pr_buf_printf(&res->output, "[%d more lines remaining — call more() to continue from L%d]\n",
                          total_lines - actual_end, actual_end + 1);
        }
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

static void exec_read_file(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf path_arg = {0};
    int sline = 1, eline = 0;
    pr_json_get_str(args_json, "path", &path_arg);
    pr_json_get_int(args_json, "start_line", &sline);
    bool has_end = pr_json_get_int(args_json, "end_line", &eline);
    if (!path_arg.data || !path_arg.data[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "read_file -> missing path");
        pr_buf_puts(&res->output, "Error: read_file requires 'path'.");
        pr_buf_free(&path_arg);
        return;
    }
    read_file_range(t, path_arg.data, sline, eline, has_end, 0, false, res);
    pr_buf_free(&path_arg);
}

static void exec_more(PrTools *t, PrToolResult *res) {
    if (!t->last_read_rel[0]) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "more() -> no active file");
        pr_buf_puts(&res->output, "Error: no previous read_file call to continue from.");
        return;
    }
    read_file_range(t, t->last_read_rel, t->last_read_next_line, t->last_read_next_line + 149,
                    false, t->last_read_byte_offset, t->last_read_mid_line, res);
}

static void build_simple_diff(const char *rel, int start_line, const char *old_s, const char *new_s, PrBuf *out) {
    pr_buf_printf(out, "--- a/%s\n+++ b/%s\n@@ line %d @@\n", rel, rel, start_line);
    const char *p = old_s;
    int shown = 0;
    while (*p && shown < 40) {
        const char *nl = strchr(p, '\n');
        size_t l = nl ? (size_t)(nl - p) : strlen(p);
        pr_buf_printf(out, "- %.*s\n", (int)l, p);
        shown++;
        if (!nl) break;
        p = nl + 1;
    }
    if (*p) pr_buf_puts(out, "- ... (more removed lines)\n");

    p = new_s;
    shown = 0;
    while (*p && shown < 40) {
        const char *nl = strchr(p, '\n');
        size_t l = nl ? (size_t)(nl - p) : strlen(p);
        pr_buf_printf(out, "+ %.*s\n", (int)l, p);
        shown++;
        if (!nl) break;
        p = nl + 1;
    }
    if (*p) pr_buf_puts(out, "+ ... (more added lines)\n");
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

    /* Refuse to edit files > 8 MiB so read_entire_file never truncates and overwrites them */
    struct stat est;
    if (stat(abs_p, &est) != 0 || !S_ISREG(est.st_mode)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> not found", norm_rel);
        pr_buf_printf(&res->output, "Error: could not stat '%s'.", norm_rel);
        goto done;
    }
    if (est.st_size > 8 * 1024 * 1024) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "edit(%s) -> too large", norm_rel);
        pr_buf_printf(&res->output,
                      "Error: '%s' is %.1f MiB (max 8.0 MiB for edit_file to prevent truncation). "
                      "Use bash/python for large files.",
                      norm_rel, (double)est.st_size / (1024.0 * 1024.0));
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
    char *content = read_entire_file(abs_p, 8 * 1024 * 1024, &flen);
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
    if (timeout_s > 60) timeout_s = 60;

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
                    long want = (fsz > 2000) ? 2000 : fsz;
                    if (fseek(lf, fsz - want, SEEK_SET) == 0) {
                        char tail_buf[2001];
                        size_t got = fread(tail_buf, 1, (size_t)want, lf);
                        tail_buf[got] = '\0';
                        pr_buf_printf(&res->output, "--- output ---\n%s\n", tail_buf);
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
    if (timeout_s > 45) timeout_s = 45;

    PrBuf prof = {0};
    build_seatbelt_profile(t, &prof);

    /* Export DATA_DIR / SCRATCH_DIR / NOTES_DIR / TMPDIR via env wrapper */
    char env_data[1200], env_scratch[600], env_notes[600], env_tmp[600];
    snprintf(env_data, sizeof(env_data), "DATA_DIR=%s", t->workspace_real);
    snprintf(env_scratch, sizeof(env_scratch), "SCRATCH_DIR=%s", t->scratch_dir);
    snprintf(env_notes, sizeof(env_notes), "NOTES_DIR=%s", t->memories_dir);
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
        "/usr/bin/env", env_data, env_scratch, env_notes, env_tmp,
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

int pr_tools_find_mounted_memory(const PrTools *t, const char *name_or_slug) {
    if (!t || !name_or_slug || !name_or_slug[0]) return -1;
    char slug[96];
    sanitize_slug(name_or_slug, slug);
    for (int i = 0; i < t->n_mounted_memories; i++) {
        if (strcmp(t->mounted_memories[i].slug, slug) == 0) return i;
    }
    return -1;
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
    int idx = pr_tools_find_mounted_memory(t, slug);
    record_read_stamp(t, md_path);
    if (idx >= 0) {
        t->memory_mounts_dirty = true;
        return true;
    }
    if (t->n_mounted_memories >= PR_MAX_MOUNTED_MEMORIES) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "maximum of %d loaded memories reached (call unload_memory first).",
                     PR_MAX_MOUNTED_MEMORIES);
        }
        return false;
    }
    PrMountedMemory *mm = &t->mounted_memories[t->n_mounted_memories++];
    memset(mm, 0, sizeof(*mm));
    snprintf(mm->slug, sizeof(mm->slug), "%s", slug);
    snprintf(mm->abs_path, sizeof(mm->abs_path), "%s", md_path);
    mm->mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
    mm->mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
    mm->size       = (size_t)st.st_size;
    t->memory_mounts_dirty = true;
    return true;
}

bool pr_tools_unload_memory(PrTools *t, const char *name_or_slug) {
    if (!t || !name_or_slug || !name_or_slug[0]) return false;
    int idx = pr_tools_find_mounted_memory(t, name_or_slug);
    if (idx < 0) return false;
    if (t->mounted_memories[idx].mounted &&
        t->mounted_memories[idx].kv_end > t->mounted_memories[idx].kv_start &&
        t->n_pending_unmounts < PR_MAX_PENDING_UNMOUNTS) {
        t->pending_unmount_start[t->n_pending_unmounts] = t->mounted_memories[idx].kv_start;
        t->pending_unmount_end[t->n_pending_unmounts]   = t->mounted_memories[idx].kv_end;
        t->n_pending_unmounts++;
    }
    for (int i = idx; i + 1 < t->n_mounted_memories; i++) {
        t->mounted_memories[i] = t->mounted_memories[i + 1];
    }
    t->n_mounted_memories--;
    t->memory_mounts_dirty = true;
    return true;
}

void pr_tools_clear_memory_mounts(PrTools *t, bool drop_list) {
    if (!t) return;
    if (drop_list) {
        t->n_mounted_memories = 0;
        t->memory_mounts_dirty = false;
    } else {
        for (int i = 0; i < t->n_mounted_memories; i++) {
            t->mounted_memories[i].mounted = false;
            t->mounted_memories[i].kv_start = 0;
            t->mounted_memories[i].kv_end = 0;
        }
        if (t->n_mounted_memories > 0) t->memory_mounts_dirty = true;
    }
    t->n_pending_unmounts = 0;
}

bool pr_tools_delete_memory(PrTools *t, const char *name_or_slug) {
    if (!t || !name_or_slug || !name_or_slug[0]) return false;
    char slug[96];
    sanitize_slug(name_or_slug, slug);
    (void)pr_tools_unload_memory(t, slug);
    char md_path[640];
    snprintf(md_path, sizeof(md_path), "%s/%s.md", t->memories_dir, slug);
    if (unlink(md_path) != 0) return false;
    /* Clean up cached .prkv files for this memory */
    char hex[65], prefix[32];
    pr_sha256_hex(slug, strlen(slug), hex);
    snprintf(prefix, sizeof(prefix), "note_%.12s_", hex);
    DIR *kd = opendir(t->kv_dir);
    if (kd) {
        struct dirent *de;
        size_t plen = strlen(prefix);
        while ((de = readdir(kd)) != NULL) {
            if (strncmp(de->d_name, prefix, plen) == 0) {
                char kp[768];
                snprintf(kp, sizeof(kp), "%s/%s", t->kv_dir, de->d_name);
                unlink(kp);
            }
        }
        closedir(kd);
    }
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

    record_read_stamp(t, md_path);
    if (out_appended) *out_appended = appended_existing;
    if (out_len) *out_len = final_len;
    return true;
}

bool pr_tools_save_memory_direct(PrTools *t, const char *name, const char *title,
                                 const char *content, bool append, bool load_now,
                                 char *out_slug, size_t slug_cap) {
    if (out_slug && slug_cap > 0) out_slug[0] = '\0';
    if (!t || !name || !name[0] || !content || !content[0]) return false;

    char slug[96];
    sanitize_slug(name, slug);
    if (!save_memory_file_checked(t, slug, title, content, strlen(content),
                                  append, false, NULL, NULL, NULL, 0)) {
        return false;
    }

    t->memories_dirty = true;
    int midx = pr_tools_find_mounted_memory(t, slug);
    if (midx >= 0) {
        t->memory_mounts_dirty = true;
    } else if (load_now) {
        char lerr[128] = {0};
        (void)pr_tools_load_memory(t, slug, lerr, sizeof(lerr));
    }
    if (out_slug && slug_cap > 0) snprintf(out_slug, slug_cap, "%s", slug);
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

    bool saved = false;
    if (raw_slug[0] && blen >= 8) {
        char *body = malloc(blen + 1);
        if (body) {
            memcpy(body, bs, blen);
            body[blen] = '\0';
            /* Save to disk (or refresh if already mounted — compaction handoff already carries current context) */
            saved = pr_tools_save_memory_direct(t, raw_slug, raw_title[0] ? raw_title : raw_slug,
                                                body, false, false, out_saved_slug, slug_cap);
            free(body);
        }
    }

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
    return saved;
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

    t->memories_dirty = true;
    int midx = pr_tools_find_mounted_memory(t, slug);
    bool will_mount = false;
    if (midx >= 0) {
        t->memory_mounts_dirty = true;
        will_mount = true;
    } else if (load_now) {
        char lerr[160] = {0};
        will_mount = pr_tools_load_memory(t, slug, lerr, sizeof(lerr));
    }

    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "%s memory '%s' (%zu B%s)",
             appended_existing ? "appended" : "saved", slug, final_len,
             will_mount ? ", loaded" : "");
    pr_buf_printf(&res->output, "%s memory '%s' (%zu B, ~%zu tok).%s",
                  appended_existing ? "Appended to" : "Saved",
                  slug, final_len, (final_len + 3u) / 4u,
                  will_mount ? " Loaded/refreshed in active memory."
                             : " Stored on disk (call load_memory to load into active memory later).");

done:
    pr_buf_free(&name);
    pr_buf_free(&title);
    pr_buf_free(&content);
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
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "loaded memory '%s'", slug);
    pr_buf_printf(&res->output,
                  "Loaded memory '%s' into active memory. You can reference it directly across turns and compaction; call unload_memory('%s') when done to free context space.",
                  slug, slug);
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
        pr_buf_printf(&res->output, "Memory '%s' is not currently loaded in active memory.", slug);
        pr_buf_free(&name);
        return;
    }
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "unloaded memory '%s'", slug);
    pr_buf_printf(&res->output, "Unloaded memory '%s' from active memory (kept on disk).", slug);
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
            int midx = pr_tools_find_mounted_memory(t, slug);
            const char *state = (midx >= 0)
                ? (t->mounted_memories[midx].mounted ? "[in memory]" : "[loading]")
                : "[on disk]";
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
    if (start_line < 1) start_line = 1;
    if (end_line < start_line) end_line = start_line + 199;
    if (end_line - start_line + 1 > 220) end_line = start_line + 219;

    char path[640];
    snprintf(path, sizeof(path), "%s/tool_%04d.txt", t->scratch_dir, id);
    size_t flen = 0;
    char *txt = read_entire_file(path, 4 * 1024 * 1024, &flen);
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
    int actual_end = (end_line > total_lines) ? total_lines : end_line;
    snprintf(res->summary, sizeof(res->summary), "tool #%d (L%d-L%d/%d)", id, start_line, actual_end, total_lines);
    pr_buf_printf(&res->output, "[tool_output #%d | lines %d-%d of %d | %zu bytes]\n",
                  id, start_line, actual_end, total_lines, flen);

    int cur_line = 1;
    const char *p = txt;
    const char *end = txt + flen;
    while (p < end && cur_line <= end_line) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (cur_line >= start_line) {
            pr_buf_printf(&res->output, "%4d | ", cur_line);
            pr_buf_append(&res->output, p, ll);
            pr_buf_append(&res->output, "\n", 1);
        }
        cur_line++;
        if (!nl) break;
        p = nl + 1;
    }
    free(txt);
    pr_trim_line_boundary_id(&res->output, PR_MAX_TOOL_CHARS, 0, res->output.len);
}

char *pr_tools_load_file_text(PrTools *t, const char *abs_p, size_t max_bytes, size_t *out_len) {
    bool is_bin = false;
    return load_text_or_pdf(t, abs_p, max_bytes, out_len, &is_bin);
}

int pr_tools_find_pin(const PrTools *t, const char *rel_path) {
    if (!t || !rel_path || !rel_path[0]) return -1;
    for (int i = 0; i < t->n_pins; i++) {
        if (strcmp(t->pins[i].rel_path, rel_path) == 0) return i;
    }
    return -1;
}

void pr_tools_clear_pin_mounts(PrTools *t) {
    if (!t) return;
    for (int i = 0; i < t->n_pins; i++) {
        t->pins[i].mounted = false;
        t->pins[i].kv_start = 0;
        t->pins[i].kv_end = 0;
    }
    t->n_pending_unmounts = 0;
}

bool pr_tools_save_pins(const PrTools *t) {
    if (!t || !t->research_dir[0]) return false;
    char ppath[640];
    snprintf(ppath, sizeof(ppath), "%s/pins.json", t->research_dir);
    PrBuf sb = {0};
    pr_buf_puts(&sb, "{\n  \"pins\": [\n");
    for (int i = 0; i < t->n_pins; i++) {
        pr_buf_puts(&sb, "    ");
        pr_buf_json_str(&sb, t->pins[i].rel_path, strlen(t->pins[i].rel_path));
        pr_buf_puts(&sb, (i + 1 < t->n_pins) ? ",\n" : "\n");
    }
    pr_buf_puts(&sb, "  ]\n}\n");
    bool ok = (pr_fs_write_atomic(ppath, sb.data, sb.len, true, NULL, NULL) == PR_WRITE_OK);
    pr_buf_free(&sb);
    return ok;
}

bool pr_tools_pin_file(PrTools *t, const char *path_arg, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!t || !path_arg || !path_arg[0]) {
        if (err) snprintf(err, err_cap, "pin_file requires a non-empty path.");
        return false;
    }
    char abs_p[1024], norm_rel[512];
    if (!resolve_scoped_path(t, path_arg, false, abs_p, norm_rel)) {
        if (err) snprintf(err, err_cap, "File '%s' not found inside workspace.", path_arg);
        return false;
    }
    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err) snprintf(err, err_cap, "'%s' is not a regular file.", norm_rel);
        return false;
    }
    bool is_pdf = (strlen(norm_rel) > 4 && strcasecmp(norm_rel + strlen(norm_rel) - 4, ".pdf") == 0);
    if (!is_pdf && (size_t)st.st_size > PR_PIN_MAX_BYTES) {
        if (err) snprintf(err, err_cap, "'%s' is %.1f KB (max %d KB to pin). Use file_map(\"%s\") and grep() instead.",
                          norm_rel, (double)st.st_size / 1024.0, PR_PIN_MAX_BYTES / 1024, norm_rel);
        return false;
    }
    int idx = pr_tools_find_pin(t, norm_rel);
    if (idx >= 0) {
        t->pins[idx].mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
        t->pins[idx].mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
        t->pins[idx].size       = (size_t)st.st_size;
        return true;
    }
    if (t->n_pins >= PR_MAX_PINNED_FILES) {
        if (err) snprintf(err, err_cap, "Maximum %d pinned files reached; unpin one first.", PR_MAX_PINNED_FILES);
        return false;
    }
    PrPinnedFile *pf = &t->pins[t->n_pins++];
    memset(pf, 0, sizeof(*pf));
    snprintf(pf->rel_path, sizeof(pf->rel_path), "%s", norm_rel);
    snprintf(pf->abs_path, sizeof(pf->abs_path), "%s", abs_p);
    pf->mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
    pf->mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
    pf->size       = (size_t)st.st_size;
    t->pins_dirty = true;
    if (!pr_tools_save_pins(t)) {
        t->n_pins--;
        if (err && err_cap > 0) snprintf(err, err_cap, "Could not save pins.json: %s", strerror(errno));
        return false;
    }
    return true;
}

bool pr_tools_unpin_file(PrTools *t, const char *path_arg) {
    if (!t || !path_arg || !path_arg[0]) return false;
    char abs_p[1024], norm_rel[512];
    const char *key = path_arg;
    if (resolve_scoped_path(t, path_arg, false, abs_p, norm_rel)) key = norm_rel;
    int idx = pr_tools_find_pin(t, key);
    if (idx < 0) return false;
    PrPinnedFile saved = t->pins[idx];
    for (int i = idx; i + 1 < t->n_pins; i++) t->pins[i] = t->pins[i + 1];
    t->n_pins--;
    if (!pr_tools_save_pins(t)) {
        for (int i = t->n_pins; i > idx; i--) t->pins[i] = t->pins[i - 1];
        t->pins[idx] = saved;
        t->n_pins++;
        return false;
    }
    if (saved.mounted && saved.kv_end > saved.kv_start &&
        t->n_pending_unmounts < PR_MAX_PENDING_UNMOUNTS) {
        t->pending_unmount_start[t->n_pending_unmounts] = saved.kv_start;
        t->pending_unmount_end[t->n_pending_unmounts]   = saved.kv_end;
        t->n_pending_unmounts++;
    }
    t->pins_dirty = true;
    return true;
}

void pr_tools_load_pins(PrTools *t) {
    if (!t || !t->research_dir[0]) return;
    t->n_pins = 0;
    char ppath[640];
    snprintf(ppath, sizeof(ppath), "%s/pins.json", t->research_dir);
    size_t flen = 0;
    char *buf = read_entire_file(ppath, 64 * 1024, &flen);
    if (!buf) return;
    const char *p = pr_json_find_key(buf, "pins");
    if (p && *p == '[') {
        p++;
        while (*p && *p != ']' && t->n_pins < PR_MAX_PINNED_FILES) {
            while (*p && *p != '"' && *p != ']') p++;
            if (*p != '"') break;
            p++;
            PrBuf rel = {0};
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p++;
                pr_buf_append(&rel, p, 1);
                p++;
            }
            if (*p == '"') p++;
            if (rel.data && rel.data[0]) {
                char abs_p[1024], norm_rel[512];
                struct stat st;
                if (resolve_scoped_path(t, rel.data, false, abs_p, norm_rel) &&
                    stat(abs_p, &st) == 0 && S_ISREG(st.st_mode)) {
                    PrPinnedFile *pf = &t->pins[t->n_pins++];
                    memset(pf, 0, sizeof(*pf));
                    snprintf(pf->rel_path, sizeof(pf->rel_path), "%s", norm_rel);
                    snprintf(pf->abs_path, sizeof(pf->abs_path), "%s", abs_p);
                    pf->mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
                    pf->mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
                    pf->size       = (size_t)st.st_size;
                }
            }
            pr_buf_free(&rel);
        }
    }
    free(buf);
}

static void exec_pin_file(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf path_arg = {0};
    pr_json_get_str(args_json, "path", &path_arg);
    char err[256] = {0};
    if (!pr_tools_pin_file(t, path_arg.data ? path_arg.data : "", err, sizeof(err))) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "pin_file -> failed");
        pr_buf_printf(&res->output, "Error: %s", err[0] ? err : "could not pin file.");
        pr_buf_free(&path_arg);
        return;
    }
    char abs_p[1024], norm_rel[512];
    const char *rel = resolve_scoped_path(t, path_arg.data, false, abs_p, norm_rel) ? norm_rel : path_arg.data;
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "pinned %s", rel);
    snprintf(res->jump_path, sizeof(res->jump_path), "%s", rel);
    res->jump_line = 1;
    pr_buf_printf(&res->output, "Pinned '%s' as a persistent reference document across turns and sessions.", rel);
    pr_buf_free(&path_arg);
}

static void exec_unpin_file(PrTools *t, const char *args_json, PrToolResult *res) {
    PrBuf path_arg = {0};
    pr_json_get_str(args_json, "path", &path_arg);
    if (!path_arg.data || !path_arg.data[0] || !pr_tools_unpin_file(t, path_arg.data)) {
        res->ok = false;
        snprintf(res->summary, sizeof(res->summary), "unpin_file -> not pinned");
        pr_buf_printf(&res->output, "Error: '%s' is not currently pinned.", path_arg.data ? path_arg.data : "");
        pr_buf_free(&path_arg);
        return;
    }
    res->ok = true;
    snprintf(res->summary, sizeof(res->summary), "unpinned %s", path_arg.data);
    pr_buf_printf(&res->output, "Unpinned '%s' and released its reference context.", path_arg.data);
    pr_buf_free(&path_arg);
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
        snprintf(out->summary, sizeof(out->summary), "%s -> truncated call", cname);
        pr_buf_printf(&out->output,
                      "Error: tool call '%s' was cut off before its arguments finished (likely hit max_tokens). "
                      "Nothing was executed. Retry with smaller content or use edit_file.",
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
    else if (strcmp(call->name, "load_memory") == 0)        exec_load_memory(t, args, out);
    else if (strcmp(call->name, "unload_memory") == 0)      exec_unload_memory(t, args, out);
    else if (strcmp(call->name, "list_memories") == 0)      exec_list_memories(t, out);
    else if (strcmp(call->name, "pin_file") == 0)           exec_pin_file(t, args, out);
    else if (strcmp(call->name, "unpin_file") == 0)         exec_unpin_file(t, args, out);
    else if (strcmp(call->name, "read_tool_output") == 0)   exec_read_tool_output(t, args, out);
    else {
        out->ok = false;
        snprintf(out->summary, sizeof(out->summary), "unknown tool '%s'", call->name);
        pr_buf_printf(&out->output, "Error: unknown tool '%s'.", call->name);
    }

    /* Spill full untruncated output to numbered scratch artifact & apply explicit truncation marker */
    if (strcmp(call->name, "read_tool_output") != 0 && out->output.data && out->output.len > 0) {
        out->raw_bytes = out->output.len;
        extract_meaningful_tail(out->output.data, out->output.len, out->tail_line);
        out->output_id = pr_tools_save_spill(t, out->output.data, out->output.len);
        if (out->output.len > PR_MAX_TOOL_CHARS) {
            out->truncated = true;
            pr_trim_line_boundary_id(&out->output, PR_MAX_TOOL_CHARS, out->output_id, out->raw_bytes);
        }
    }

    out->elapsed_ms = tools_now_ms() - t0;
}
