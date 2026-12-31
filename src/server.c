/*
 * Poisson Rouge — Native Stateful NDJSON Inference Server (AF_UNIX socket & stdio)
 *
 * One minimal newline-delimited JSON protocol for both:
 *   - `--serve-sock <path>`: persistent AF_UNIX daemon (harness/UI reconnects in <1 ms
 *     with 95B weights, Tier-2 expert cache, and live KV/GDP state staying hot in RAM,
 *     plus attachable read-only subscribers for CoT sidecars & live telemetry monitors).
 *   - `--serve-stdio`: exact same NDJSON protocol over stdin/stdout for scripts & evals.
 */

#include "server.h"
#include "vision.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "metal_backend.h"

#define PR_MAX_CLIENTS      8
#define PR_MAX_STOP_IDS     16
#define PR_MAX_LINE_BYTES   (8u << 20) /* 8 MiB max NDJSON command line (256K+ token IDs) */

static volatile sig_atomic_t g_stop_server = 0;

static void on_stop_signal(int sig) {
    (void)sig;
    g_stop_server = 1;
}

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / ((double)tb.denom * 1e6);
}

/* ---------- Growable String Buffer & JSON Escaping ---------- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_init(StrBuf *sb, size_t init_cap) {
    sb->len  = 0;
    sb->cap  = init_cap ? init_cap : 256u;
    sb->data = malloc(sb->cap);
    if (sb->data) sb->data[0] = '\0';
}

static void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len  = 0;
    sb->cap  = 0;
}

static bool sb_reserve(StrBuf *sb, size_t extra) {
    if (!sb->data) return false;
    size_t need = sb->len + extra + 1u;
    if (need <= sb->cap) return true;
    size_t ncap = sb->cap * 2u;
    while (ncap < need) ncap *= 2u;
    char *p = realloc(sb->data, ncap);
    if (!p) return false;
    sb->data = p;
    sb->cap  = ncap;
    return true;
}

static void sb_putn(StrBuf *sb, const char *s, size_t n) {
    if (!sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_puts(StrBuf *sb, const char *s) {
    sb_putn(sb, s, strlen(s));
}

static void sb_printf(StrBuf *sb, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n <= 0 || !sb_reserve(sb, (size_t)n)) {
        va_end(ap2);
        return;
    }
    vsnprintf(sb->data + sb->len, (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    sb->len += (size_t)n;
}

static void sb_json_str(StrBuf *sb, const char *s, size_t n) {
    sb_putn(sb, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sb_putn(sb, "\\\"", 2); break;
            case '\\': sb_putn(sb, "\\\\", 2); break;
            case '\b': sb_putn(sb, "\\b",  2); break;
            case '\f': sb_putn(sb, "\\f",  2); break;
            case '\n': sb_putn(sb, "\\n",  2); break;
            case '\r': sb_putn(sb, "\\r",  2); break;
            case '\t': sb_putn(sb, "\\t",  2); break;
            default:
                if (c < 0x20u) {
                    sb_printf(sb, "\\u%04x", (unsigned)c);
                } else {
                    sb_putn(sb, (const char *)&c, 1);
                }
                break;
        }
    }
    sb_putn(sb, "\"", 1);
}

static void sb_append_req_id(StrBuf *sb, const char *req_id_raw) {
    if (req_id_raw && req_id_raw[0] != '\0') {
        sb_puts(sb, ",\"id\":");
        sb_puts(sb, req_id_raw);
    }
}

/* ---------- Split-UTF-8 Safe Streaming Byte Buffer ---------- */

typedef struct {
    uint8_t buf[64];
    size_t  len;
} Utf8Stream;

static void utf8_stream_init(Utf8Stream *u) {
    u->len = 0;
}

/* Push raw bytes from one BPE token; writes longest complete valid UTF-8 prefix into `out`
 * (null-terminated) and retains any trailing incomplete 1..3-byte multi-byte prefix. */
static size_t utf8_stream_push(Utf8Stream *u, const uint8_t *in, size_t in_len,
                               char *out, size_t out_cap) {
    size_t out_len = 0;
    size_t in_pos  = 0;

    while (in_pos < in_len || u->len > 0) {
        while (in_pos < in_len && u->len < sizeof(u->buf)) {
            u->buf[u->len++] = in[in_pos++];
        }
        size_t i = 0;
        bool need_more = false;
        while (i < u->len) {
            uint8_t b0 = u->buf[i];
            size_t seq_len = 0;
            if (b0 < 0x80u) {
                seq_len = 1;
            } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
                seq_len = 2;
            } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
                seq_len = 3;
            } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
                seq_len = 4;
            } else {
                /* Invalid leading byte -> emit U+FFFD */
                if (out_len + 3u < out_cap) {
                    out[out_len++] = (char)0xEF;
                    out[out_len++] = (char)0xBF;
                    out[out_len++] = (char)0xBD;
                }
                i++;
                continue;
            }

            if (i + seq_len > u->len) {
                /* Check whether partial continuation bytes so far are valid */
                bool partial_ok = true;
                for (size_t k = 1; i + k < u->len; k++) {
                    if ((u->buf[i + k] & 0xC0u) != 0x80u) { partial_ok = false; break; }
                }
                if (partial_ok && in_pos == in_len) {
                    need_more = true;
                    break;
                }
                if (!partial_ok) {
                    if (out_len + 3u < out_cap) {
                        out[out_len++] = (char)0xEF;
                        out[out_len++] = (char)0xBF;
                        out[out_len++] = (char)0xBD;
                    }
                    i++;
                    continue;
                }
                break; /* refill from in[] */
            }

            bool valid = true;
            for (size_t k = 1; k < seq_len; k++) {
                if ((u->buf[i + k] & 0xC0u) != 0x80u) { valid = false; break; }
            }
            if (valid && seq_len == 3) {
                if ((b0 == 0xE0u && u->buf[i + 1] < 0xA0u) ||
                    (b0 == 0xEDu && u->buf[i + 1] >= 0xA0u)) valid = false;
            } else if (valid && seq_len == 4) {
                if ((b0 == 0xF0u && u->buf[i + 1] < 0x90u) ||
                    (b0 == 0xF4u && u->buf[i + 1] >= 0x90u)) valid = false;
            }

            if (valid) {
                if (out_len + seq_len < out_cap) {
                    memcpy(out + out_len, u->buf + i, seq_len);
                    out_len += seq_len;
                }
                i += seq_len;
            } else {
                if (out_len + 3u < out_cap) {
                    out[out_len++] = (char)0xEF;
                    out[out_len++] = (char)0xBF;
                    out[out_len++] = (char)0xBD;
                }
                i++;
            }
        }
        if (i > 0) {
            memmove(u->buf, u->buf + i, u->len - i);
            u->len -= i;
        }
        if (need_more) break;
    }

    if (out_cap > 0) out[out_len] = '\0';
    return out_len;
}

static size_t utf8_stream_flush(Utf8Stream *u, char *out, size_t out_cap) {
    size_t out_len = 0;
    if (u->len > 0) {
        if (out_len + 3u < out_cap) {
            out[out_len++] = (char)0xEF;
            out[out_len++] = (char)0xBF;
            out[out_len++] = (char)0xBD;
        }
        u->len = 0;
    }
    if (out_cap > 0) out[out_len] = '\0';
    return out_len;
}

/* ---------- Minimal Zero-Dependency JSON Command Parser ---------- */

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} JScan;

static void j_ws(JScan *j) {
    while (j->pos < j->len) {
        char c = j->s[j->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') j->pos++;
        else break;
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void sb_put_utf8_cp(StrBuf *sb, uint32_t cp) {
    char tmp[4];
    if (cp < 0x80u) {
        tmp[0] = (char)cp;
        sb_putn(sb, tmp, 1);
    } else if (cp < 0x800u) {
        tmp[0] = (char)(0xC0u | (cp >> 6));
        tmp[1] = (char)(0x80u | (cp & 0x3Fu));
        sb_putn(sb, tmp, 2);
    } else if (cp < 0x10000u) {
        tmp[0] = (char)(0xE0u | (cp >> 12));
        tmp[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[2] = (char)(0x80u | (cp & 0x3Fu));
        sb_putn(sb, tmp, 3);
    } else if (cp <= 0x10FFFFu) {
        tmp[0] = (char)(0xF0u | (cp >> 18));
        tmp[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        tmp[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[3] = (char)(0x80u | (cp & 0x3Fu));
        sb_putn(sb, tmp, 4);
    }
}

static bool j_parse_hex4(JScan *j, uint32_t *out) {
    if (j->pos + 4u > j->len) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(j->s[j->pos + (size_t)i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t)h;
    }
    j->pos += 4u;
    *out = v;
    return true;
}

static bool j_parse_string(JScan *j, char **out_str, size_t *out_len) {
    j_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') return false;
    j->pos++;
    StrBuf sb;
    sb_init(&sb, 64);
    while (j->pos < j->len) {
        char c = j->s[j->pos++];
        if (c == '"') {
            if (out_str) *out_str = sb.data;
            else sb_free(&sb);
            if (out_len) *out_len = sb.len;
            return true;
        }
        if (c == '\\') {
            if (j->pos >= j->len) { sb_free(&sb); return false; }
            char e = j->s[j->pos++];
            switch (e) {
                case '"':  sb_putn(&sb, "\"", 1); break;
                case '\\': sb_putn(&sb, "\\", 1); break;
                case '/':  sb_putn(&sb, "/",  1); break;
                case 'b':  sb_putn(&sb, "\b", 1); break;
                case 'f':  sb_putn(&sb, "\f", 1); break;
                case 'n':  sb_putn(&sb, "\n", 1); break;
                case 'r':  sb_putn(&sb, "\r", 1); break;
                case 't':  sb_putn(&sb, "\t", 1); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!j_parse_hex4(j, &cp)) { sb_free(&sb); return false; }
                    if (cp >= 0xD800u && cp <= 0xDBFFu &&
                        j->pos + 2u <= j->len && j->s[j->pos] == '\\' && j->s[j->pos + 1] == 'u') {
                        j->pos += 2u;
                        uint32_t lo = 0;
                        if (!j_parse_hex4(j, &lo)) { sb_free(&sb); return false; }
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    sb_put_utf8_cp(&sb, cp);
                    break;
                }
                default: sb_free(&sb); return false;
            }
        } else {
            sb_putn(&sb, &c, 1);
        }
    }
    sb_free(&sb);
    return false;
}

static bool j_parse_double(JScan *j, double *out) {
    j_ws(j);
    if (j->pos >= j->len) return false;
    char *end = NULL;
    double v = strtod(j->s + j->pos, &end);
    if (end == j->s + j->pos) return false;
    j->pos = (size_t)(end - j->s);
    *out = v;
    return true;
}

static bool j_parse_u64(JScan *j, uint64_t *out) {
    j_ws(j);
    if (j->pos >= j->len || !isdigit((unsigned char)j->s[j->pos])) return false;
    char *end = NULL;
    unsigned long long v = strtoull(j->s + j->pos, &end, 10);
    if (end == j->s + j->pos) return false;
    j->pos = (size_t)(end - j->s);
    *out = (uint64_t)v;
    return true;
}

static bool j_parse_bool(JScan *j, bool *out) {
    j_ws(j);
    if (j->pos + 4u <= j->len && memcmp(j->s + j->pos, "true", 4) == 0) {
        j->pos += 4u; *out = true; return true;
    }
    if (j->pos + 5u <= j->len && memcmp(j->s + j->pos, "false", 5) == 0) {
        j->pos += 5u; *out = false; return true;
    }
    return false;
}

static bool j_skip_value(JScan *j);

static bool j_skip_array(JScan *j) {
    if (j->pos >= j->len || j->s[j->pos] != '[') return false;
    j->pos++;
    j_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return true; }
    while (j->pos < j->len) {
        if (!j_skip_value(j)) return false;
        j_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
        if (j->pos < j->len && j->s[j->pos] == ']') { j->pos++; return true; }
        return false;
    }
    return false;
}

static bool j_skip_object(JScan *j) {
    if (j->pos >= j->len || j->s[j->pos] != '{') return false;
    j->pos++;
    j_ws(j);
    if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return true; }
    while (j->pos < j->len) {
        if (!j_parse_string(j, NULL, NULL)) return false;
        j_ws(j);
        if (j->pos >= j->len || j->s[j->pos] != ':') return false;
        j->pos++;
        if (!j_skip_value(j)) return false;
        j_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
        if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return true; }
        return false;
    }
    return false;
}

static bool j_skip_value(JScan *j) {
    j_ws(j);
    if (j->pos >= j->len) return false;
    char c = j->s[j->pos];
    if (c == '"') return j_parse_string(j, NULL, NULL);
    if (c == '{') return j_skip_object(j);
    if (c == '[') return j_skip_array(j);
    if (c == 't' && j->pos + 4u <= j->len && memcmp(j->s + j->pos, "true", 4) == 0)  { j->pos += 4u; return true; }
    if (c == 'f' && j->pos + 5u <= j->len && memcmp(j->s + j->pos, "false", 5) == 0) { j->pos += 5u; return true; }
    if (c == 'n' && j->pos + 4u <= j->len && memcmp(j->s + j->pos, "null", 4) == 0)  { j->pos += 4u; return true; }
    double d = 0.0;
    return j_parse_double(j, &d);
}

static bool j_parse_u32_array(JScan *j, uint32_t **out_arr, uint32_t *out_n) {
    j_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '[') return false;
    j->pos++;
    j_ws(j);
    uint32_t cap = 64, n = 0;
    uint32_t *arr = malloc((size_t)cap * sizeof(uint32_t));
    if (!arr) return false;
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos++;
        *out_arr = arr;
        *out_n = 0;
        return true;
    }
    while (j->pos < j->len) {
        uint64_t v = 0;
        if (!j_parse_u64(j, &v)) { free(arr); return false; }
        if (n == cap) {
            cap *= 2u;
            uint32_t *na = realloc(arr, (size_t)cap * sizeof(uint32_t));
            if (!na) { free(arr); return false; }
            arr = na;
        }
        arr[n++] = (uint32_t)v;
        j_ws(j);
        if (j->pos < j->len && j->s[j->pos] == ',') { j->pos++; continue; }
        if (j->pos < j->len && j->s[j->pos] == ']') {
            j->pos++;
            *out_arr = arr;
            *out_n = n;
            return true;
        }
        free(arr);
        return false;
    }
    free(arr);
    return false;
}

typedef struct {
    char     *op;
    char      req_id_raw[96];
    char     *text;
    size_t    text_len;
    char     *system;
    char     *effort;
    char     *user;
    char     *path;
    char     *name;
    char     *out_path;
    uint32_t *ids;
    uint32_t  n_ids;
    bool      has_ids;
    uint32_t  stop_ids[PR_MAX_STOP_IDS];
    uint32_t  n_stop_ids;
    uint32_t  max_tokens;
    bool      has_max_tokens;
    uint32_t  eos_id;
    bool      has_eos_id;
    uint32_t  k;
    bool      has_k;
    uint32_t  prefix_len;
    bool      has_prefix_len;
    uint32_t  spec_draft;
    bool      has_spec_draft;
    uint32_t  mtp_depth;
    bool      has_mtp_depth;
    uint32_t  think_budget;
    bool      has_think_budget;
    uint32_t  start;
    bool      has_start;
    uint32_t  end;
    bool      has_end;
    uint32_t  page;
    bool      has_page;
    uint32_t  max_dim;
    bool      has_max_dim;
    uint64_t  seed;
    bool      has_seed;
    double    temp;
    bool      has_temp;
    double    min_p;
    bool      has_min_p;
    bool      bos;
    bool      has_bos;
    bool      reset;
    bool      has_reset;
    bool      smart_prefix;
    bool      has_smart_prefix;
    bool      gc_think;
    bool      has_gc_think;
} JsonCmd;

static void jcmd_free(JsonCmd *c) {
    free(c->op);
    free(c->text);
    free(c->system);
    free(c->effort);
    free(c->user);
    free(c->path);
    free(c->name);
    free(c->out_path);
    free(c->ids);
    memset(c, 0, sizeof(*c));
}

static bool jcmd_parse(const char *line, size_t len, JsonCmd *c) {
    memset(c, 0, sizeof(*c));
    JScan j = { .s = line, .len = len, .pos = 0 };
    j_ws(&j);
    if (j.pos >= j.len || j.s[j.pos] != '{') return false;
    j.pos++;
    j_ws(&j);
    if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; return true; }

    while (j.pos < j.len) {
        char *key = NULL;
        if (!j_parse_string(&j, &key, NULL)) { jcmd_free(c); return false; }
        j_ws(&j);
        if (j.pos >= j.len || j.s[j.pos] != ':') { free(key); jcmd_free(c); return false; }
        j.pos++;
        j_ws(&j);

        bool ok = true;
        if (strcmp(key, "op") == 0) {
            free(c->op); c->op = NULL;
            ok = j_parse_string(&j, &c->op, NULL);
        } else if (strcmp(key, "id") == 0) {
            size_t v0 = j.pos;
            ok = j_skip_value(&j);
            if (ok) {
                size_t vl = j.pos - v0;
                if (vl < sizeof(c->req_id_raw)) {
                    memcpy(c->req_id_raw, j.s + v0, vl);
                    c->req_id_raw[vl] = '\0';
                }
            }
        } else if (strcmp(key, "text") == 0) {
            free(c->text); c->text = NULL;
            ok = j_parse_string(&j, &c->text, &c->text_len);
        } else if (strcmp(key, "system") == 0) {
            free(c->system); c->system = NULL;
            if (j.pos + 4u <= j.len && memcmp(j.s + j.pos, "null", 4) == 0) { j.pos += 4u; }
            else ok = j_parse_string(&j, &c->system, NULL);
        } else if (strcmp(key, "effort") == 0 || strcmp(key, "reasoning_effort") == 0) {
            free(c->effort); c->effort = NULL;
            if (j.pos + 4u <= j.len && memcmp(j.s + j.pos, "null", 4) == 0) { j.pos += 4u; }
            else ok = j_parse_string(&j, &c->effort, NULL);
        } else if (strcmp(key, "user") == 0) {
            free(c->user); c->user = NULL;
            ok = j_parse_string(&j, &c->user, NULL);
        } else if (strcmp(key, "path") == 0) {
            free(c->path); c->path = NULL;
            ok = j_parse_string(&j, &c->path, NULL);
        } else if (strcmp(key, "name") == 0) {
            free(c->name); c->name = NULL;
            ok = j_parse_string(&j, &c->name, NULL);
        } else if (strcmp(key, "out_path") == 0) {
            free(c->out_path); c->out_path = NULL;
            ok = j_parse_string(&j, &c->out_path, NULL);
        } else if (strcmp(key, "ids") == 0) {
            free(c->ids); c->ids = NULL; c->n_ids = 0;
            ok = j_parse_u32_array(&j, &c->ids, &c->n_ids);
            c->has_ids = ok;
        } else if (strcmp(key, "stop_ids") == 0) {
            uint32_t *tmp = NULL, tn = 0;
            ok = j_parse_u32_array(&j, &tmp, &tn);
            if (ok) {
                c->n_stop_ids = (tn < PR_MAX_STOP_IDS) ? tn : PR_MAX_STOP_IDS;
                for (uint32_t i = 0; i < c->n_stop_ids; i++) c->stop_ids[i] = tmp[i];
                free(tmp);
            }
        } else if (strcmp(key, "max_tokens") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->max_tokens = (uint32_t)v; c->has_max_tokens = ok;
        } else if (strcmp(key, "eos_id") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->eos_id = (uint32_t)v; c->has_eos_id = ok;
        } else if (strcmp(key, "k") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->k = (uint32_t)v; c->has_k = ok;
        } else if (strcmp(key, "prefix_len") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->prefix_len = (uint32_t)v; c->has_prefix_len = ok;
        } else if (strcmp(key, "spec_draft") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->spec_draft = (uint32_t)v; c->has_spec_draft = ok;
        } else if (strcmp(key, "mtp_depth") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->mtp_depth = (uint32_t)v; c->has_mtp_depth = ok;
        } else if (strcmp(key, "think_budget") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->think_budget = (uint32_t)v; c->has_think_budget = ok;
        } else if (strcmp(key, "start") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->start = (uint32_t)v; c->has_start = ok;
        } else if (strcmp(key, "end") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->end = (uint32_t)v; c->has_end = ok;
        } else if (strcmp(key, "page") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->page = (uint32_t)v; c->has_page = ok;
        } else if (strcmp(key, "max_dim") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->max_dim = (uint32_t)v; c->has_max_dim = ok;
        } else if (strcmp(key, "seed") == 0) {
            uint64_t v = 0; ok = j_parse_u64(&j, &v); c->seed = v; c->has_seed = ok;
        } else if (strcmp(key, "temp") == 0 || strcmp(key, "temperature") == 0) {
            ok = j_parse_double(&j, &c->temp); c->has_temp = ok;
        } else if (strcmp(key, "min_p") == 0) {
            ok = j_parse_double(&j, &c->min_p); c->has_min_p = ok;
        } else if (strcmp(key, "bos") == 0) {
            ok = j_parse_bool(&j, &c->bos); c->has_bos = ok;
        } else if (strcmp(key, "reset") == 0) {
            ok = j_parse_bool(&j, &c->reset); c->has_reset = ok;
        } else if (strcmp(key, "smart_prefix") == 0) {
            ok = j_parse_bool(&j, &c->smart_prefix); c->has_smart_prefix = ok;
        } else if (strcmp(key, "gc_think") == 0) {
            ok = j_parse_bool(&j, &c->gc_think); c->has_gc_think = ok;
        } else {
            ok = j_skip_value(&j);
        }

        free(key);
        if (!ok) { jcmd_free(c); return false; }

        j_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == ',') { j.pos++; continue; }
        if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; return true; }
        jcmd_free(c);
        return false;
    }

    jcmd_free(c);
    return false;
}

/* ---------- Server & Client State ---------- */

typedef struct {
    int    rfd;
    int    wfd;
    bool   active;
    bool   is_subscriber;
    bool   is_stdio;
    char  *rbuf;
    size_t rlen;
    size_t rcap;
} Client;

typedef struct {
    PrModel           *m;
    const PrTokenizer *tok;
    char               sock_path[512];
    char               ckpt_dir[512];
    char               vision_bin[512];
    int                listen_fd;
    bool               is_stdio;
    bool               shutdown_req;

    Client             clients[PR_MAX_CLIENTS];

    /* Active session token history (always synchronized with pr_model_pos(m)) */
    uint32_t          *hist;
    uint32_t           hist_len;
    uint32_t           hist_cap;

    /* Last sampled & emitted token from generate() not yet fed into m->pos.
     * Avoids a wasted +65 ms decode pass on generate() completion while guaranteeing
     * zero dropped tokens on subsequent append/generate/checkpoint/top calls. */
    bool               has_pending_tok;
    uint32_t           pending_tok;

    uint64_t           seed;
    uint32_t           default_spec_draft;
    uint32_t           default_mtp_depth;

    uint32_t           eos_id;
    int32_t            think_open_id;
    int32_t            think_close_id;
    int32_t            tool_calls_id;

    /* Live cancellation tracking during prefill/generate */
    bool               op_cancelled;
    Client            *active_client;
} PrServer;

static bool write_all_fd(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n > 0) {
            off += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd = { .fd = fd, .events = POLLOUT };
            int pr = poll(&pfd, 1, 10000);
            if (pr > 0 && (pfd.revents & POLLOUT)) continue;
            if (pr < 0 && errno == EINTR) continue;
            return false;
        } else {
            return false;
        }
    }
    return true;
}

static void client_close(PrServer *s, Client *c) {
    if (!c->active) return;
    if (!c->is_stdio && c->rfd >= 0) close(c->rfd);
    free(c->rbuf);
    memset(c, 0, sizeof(*c));
    c->rfd = -1;
    c->wfd = -1;
    if (s->active_client == c) {
        s->op_cancelled = true;
        s->active_client = NULL;
    }
}

static void client_send(PrServer *s, Client *c, const char *line, size_t len) {
    if (!c || !c->active) return;
    if (!write_all_fd(c->wfd, line, len)) {
        client_close(s, c);
    }
}

static void server_broadcast(PrServer *s, Client *primary, const char *line, size_t len) {
    if (primary && primary->active) {
        client_send(s, primary, line, len);
    }
    for (int i = 0; i < PR_MAX_CLIENTS; i++) {
        Client *c = &s->clients[i];
        if (c->active && c->is_subscriber && c != primary) {
            client_send(s, c, line, len);
        }
    }
}

static void send_err(PrServer *s, Client *c, const char *req_id_raw, const char *msg) {
    StrBuf sb;
    sb_init(&sb, 128);
    sb_puts(&sb, "{\"ev\":\"err\"");
    sb_append_req_id(&sb, req_id_raw);
    sb_puts(&sb, ",\"msg\":");
    sb_json_str(&sb, msg, strlen(msg));
    sb_puts(&sb, "}\n");
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void send_ready(PrServer *s, Client *c) {
    StrBuf sb;
    sb_init(&sb, 256);
    bool has_vision = (s->vision_bin[0] != '\0' && access(s->vision_bin, R_OK) == 0);
    sb_printf(&sb,
              "{\"ev\":\"ready\",\"proto\":1,\"vocab\":%u,\"pos\":%u,\"max_seq\":%u,"
              "\"has_tokenizer\":%s,\"has_mtp\":%s,\"has_vision\":%s,\"eos_id\":%u,\"think_open\":%d,"
              "\"think_close\":%d,\"tool_calls\":%d}\n",
              pr_model_vocab_size(s->m),
              pr_model_pos(s->m) + (s->has_pending_tok ? 1u : 0u),
              pr_model_max_seq(s->m),
              s->tok ? "true" : "false",
              pr_model_has_mtp(s->m) ? "true" : "false",
              has_vision ? "true" : "false",
              s->eos_id,
              s->think_open_id,
              s->think_close_id,
              s->tool_calls_id);
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void send_status(PrServer *s, Client *c, const char *req_id_raw) {
    PrCacheStats st = {0};
    PrProcMemStats mem = {0};
    pr_model_get_cache_stats(s->m, &st);
    pr_proc_mem_stats(&mem);

    StrBuf sb;
    sb_init(&sb, 256);
    sb_puts(&sb, "{\"ev\":\"status\"");
    sb_append_req_id(&sb, req_id_raw);
    sb_printf(&sb,
              ",\"pos\":%u,\"model_pos\":%u,\"max_seq\":%u,\"vocab\":%u,"
              "\"has_logits\":%s,\"phys_mib\":%.1f,\"pressure\":%d,"
              "\"hits\":%llu,\"misses\":%llu,\"evictions\":%llu}\n",
              pr_model_pos(s->m) + (s->has_pending_tok ? 1u : 0u),
              pr_model_pos(s->m),
              pr_model_max_seq(s->m),
              pr_model_vocab_size(s->m),
              (pr_model_has_logits(s->m) || s->has_pending_tok) ? "true" : "false",
              (double)mem.phys_footprint / (1024.0 * 1024.0),
              (int)pr_os_pressure_level(),
              (unsigned long long)st.hits,
              (unsigned long long)st.misses,
              (unsigned long long)st.evictions);
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static bool hist_ensure(PrServer *s, uint32_t need) {
    if (need <= s->hist_cap) return true;
    uint32_t ncap = s->hist_cap ? s->hist_cap * 2u : 4096u;
    while (ncap < need) ncap *= 2u;
    uint32_t *nh = realloc(s->hist, (size_t)ncap * sizeof(uint32_t));
    if (!nh) return false;
    s->hist = nh;
    s->hist_cap = ncap;
    return true;
}

static bool hist_push(PrServer *s, uint32_t tid) {
    if (!hist_ensure(s, s->hist_len + 1u)) return false;
    s->hist[s->hist_len++] = tid;
    return true;
}

static void server_reset_on_error(PrServer *s) {
    pr_model_reset_state(s->m);
    s->hist_len = 0;
    s->has_pending_tok = false;
}

static bool flush_pending_tok(PrServer *s, const char **out_err) {
    if (out_err) *out_err = NULL;
    if (!s->has_pending_tok) return true;
    if (pr_model_pos(s->m) >= pr_model_max_seq(s->m)) {
        if (out_err) *out_err = "context_overflow";
        return false;
    }
    if (!pr_model_forward_token(s->m, s->pending_tok, NULL, NULL)) {
        server_reset_on_error(s);
        if (out_err) *out_err = "flush_pending_failed";
        return false;
    }
    if (!hist_push(s, s->pending_tok)) {
        if (out_err) *out_err = "oom";
        return false;
    }
    s->has_pending_tok = false;
    return true;
}

/* ---------- Non-Blocking Client Line Buffering & Async Control ---------- */

static bool client_read_some(PrServer *s, Client *c) {
    char tmp[8192];
    ssize_t n = read(c->rfd, tmp, sizeof(tmp));
    if (n > 0) {
        if (c->rlen + (size_t)n > PR_MAX_LINE_BYTES) {
            send_err(s, c, "", "line_too_long");
            client_close(s, c);
            return false;
        }
        if (c->rlen + (size_t)n + 1u > c->rcap) {
            size_t ncap = c->rcap ? c->rcap * 2u : 4096u;
            while (ncap < c->rlen + (size_t)n + 1u) ncap *= 2u;
            char *nb = realloc(c->rbuf, ncap);
            if (!nb) { client_close(s, c); return false; }
            c->rbuf = nb;
            c->rcap = ncap;
        }
        memcpy(c->rbuf + c->rlen, tmp, (size_t)n);
        c->rlen += (size_t)n;
        c->rbuf[c->rlen] = '\0';
        return true;
    }
    if (n == 0) {
        client_close(s, c);
        return false;
    }
    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) return true;
    client_close(s, c);
    return false;
}

/* Peek first '\n'-terminated line in c->rbuf without removing it. */
static bool client_peek_line(const Client *c, const char **out_ptr, size_t *out_len) {
    if (!c->active || c->rlen == 0) return false;
    const char *nl = memchr(c->rbuf, '\n', c->rlen);
    if (!nl) return false;
    *out_ptr = c->rbuf;
    *out_len = (size_t)(nl - c->rbuf);
    return true;
}

static void client_consume_line(Client *c, size_t line_len) {
    size_t drop = line_len + 1u; /* include '\n' */
    if (drop >= c->rlen) {
        c->rlen = 0;
        if (c->rbuf) c->rbuf[0] = '\0';
    } else {
        memmove(c->rbuf, c->rbuf + drop, c->rlen - drop);
        c->rlen -= drop;
        c->rbuf[c->rlen] = '\0';
    }
}

static void accept_new_client(PrServer *s) {
    if (s->listen_fd < 0) return;
    int fd = accept(s->listen_fd, NULL, NULL);
    if (fd < 0) return;

    int slot = -1;
    for (int i = 0; i < PR_MAX_CLIENTS; i++) {
        if (!s->clients[i].active) { slot = i; break; }
    }
    if (slot < 0) {
        const char *busy = "{\"ev\":\"err\",\"msg\":\"too_many_clients\"}\n";
        (void)write_all_fd(fd, busy, strlen(busy));
        close(fd);
        return;
    }

    int sockbuf = 262144;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sockbuf, sizeof(sockbuf));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sockbuf, sizeof(sockbuf));

    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);

    Client *c = &s->clients[slot];
    memset(c, 0, sizeof(*c));
    c->rfd    = fd;
    c->wfd    = fd;
    c->active = true;
    send_ready(s, c);
}

/* Non-blocking poll invoked between decode steps and prefill chunks so `cancel`,
 * client disconnect, `status`, and new `subscribe` observers take effect immediately. */
static void poll_during_op(PrServer *s) {
    if (g_stop_server) {
        s->op_cancelled = true;
        s->shutdown_req = true;
        return;
    }

    struct pollfd pfds[1 + PR_MAX_CLIENTS];
    int map[1 + PR_MAX_CLIENTS];
    nfds_t nfds = 0;

    if (s->listen_fd >= 0) {
        pfds[nfds].fd = s->listen_fd;
        pfds[nfds].events = POLLIN;
        map[nfds++] = -1;
    }
    for (int i = 0; i < PR_MAX_CLIENTS; i++) {
        if (s->clients[i].active) {
            pfds[nfds].fd = s->clients[i].rfd;
            pfds[nfds].events = POLLIN;
            map[nfds++] = i;
        }
    }
    if (nfds == 0) return;

    int rc = poll(pfds, nfds, 0);
    if (rc <= 0) return;

    for (nfds_t k = 0; k < nfds; k++) {
        if (pfds[k].revents == 0) continue;
        if (map[k] < 0) {
            if (pfds[k].revents & POLLIN) accept_new_client(s);
            continue;
        }
        Client *c = &s->clients[map[k]];
        if (!c->active) continue;
        if (pfds[k].revents & (POLLIN | POLLHUP | POLLERR)) {
            if (!client_read_some(s, c)) continue;
        }

        /* Handle lightweight control lines immediately without disturbing pipelined work */
        for (;;) {
            const char *lp = NULL;
            size_t llen = 0;
            if (!client_peek_line(c, &lp, &llen)) break;
            size_t trim = llen;
            while (trim > 0 && (lp[trim - 1] == '\r' || lp[trim - 1] == ' ' || lp[trim - 1] == '\t')) trim--;
            if (trim == 0) { client_consume_line(c, llen); continue; }

            JsonCmd cmd;
            if (!jcmd_parse(lp, trim, &cmd) || !cmd.op) {
                /* Leave malformed line to be handled in main loop or reject if not active */
                jcmd_free(&cmd);
                break;
            }
            if (strcmp(cmd.op, "cancel") == 0) {
                client_consume_line(c, llen);
                s->op_cancelled = true;
                if (c != s->active_client) {
                    StrBuf sb; sb_init(&sb, 64);
                    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"cancel\"");
                    sb_append_req_id(&sb, cmd.req_id_raw);
                    sb_puts(&sb, "}\n");
                    client_send(s, c, sb.data, sb.len);
                    sb_free(&sb);
                }
                jcmd_free(&cmd);
                continue;
            } else if (strcmp(cmd.op, "status") == 0) {
                client_consume_line(c, llen);
                send_status(s, c, cmd.req_id_raw);
                jcmd_free(&cmd);
                continue;
            } else if (strcmp(cmd.op, "subscribe") == 0) {
                client_consume_line(c, llen);
                c->is_subscriber = true;
                StrBuf sb; sb_init(&sb, 64);
                sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"subscribe\"");
                sb_append_req_id(&sb, cmd.req_id_raw);
                sb_puts(&sb, "}\n");
                client_send(s, c, sb.data, sb.len);
                sb_free(&sb);
                jcmd_free(&cmd);
                continue;
            } else if (strcmp(cmd.op, "shutdown") == 0) {
                client_consume_line(c, llen);
                s->op_cancelled = true;
                s->shutdown_req = true;
                jcmd_free(&cmd);
                break;
            } else {
                jcmd_free(&cmd);
                break; /* Keep queued for main loop */
            }
        }
    }
}

/* ---------- Prompt-Lookup N-Gram Speculative Drafter ---------- */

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
                    if (tok == 0 || tok >= vocab || tok == eos_id) break;
                    draft[out++] = tok;
                }
                if (out > 0) return out;
            }
        }
    }
    return 0;
}

static bool is_stop_tok(uint32_t tid, uint32_t eos_id, const JsonCmd *cmd) {
    if (tid == eos_id) return true;
    for (uint32_t i = 0; i < cmd->n_stop_ids; i++) {
        if (cmd->stop_ids[i] == tid) return true;
    }
    return false;
}

/* ---------- Prefill Progress Callback ---------- */

typedef struct {
    PrServer   *s;
    Client     *client;
    const char *req_id_raw;
} PrefillCbCtx;

static bool on_prefill_progress(uint32_t done, uint32_t total, double chunk_ms, void *ctx) {
    PrefillCbCtx *pc = (PrefillCbCtx *)ctx;
    StrBuf sb;
    sb_init(&sb, 128);
    sb_puts(&sb, "{\"ev\":\"prefill_progress\"");
    sb_append_req_id(&sb, pc->req_id_raw);
    sb_printf(&sb, ",\"done\":%u,\"total\":%u,\"chunk_ms\":%.1f}\n", done, total, chunk_ms);
    server_broadcast(pc->s, pc->client, sb.data, sb.len);
    sb_free(&sb);

    poll_during_op(pc->s);
    return !pc->s->op_cancelled;
}

/* ---------- Native Token Classification & Streaming Emission ---------- */

typedef enum {
    CHAN_CONTENT = 0,
    CHAN_THINK   = 1,
    CHAN_TOOL    = 2
} TokenChan;

static const char *chan_name(TokenChan ch) {
    switch (ch) {
        case CHAN_THINK: return "think";
        case CHAN_TOOL:  return "tool";
        default:         return "content";
    }
}

static void emit_token_event(PrServer *s, Client *c, const char *req_id_raw,
                             uint32_t tid, TokenChan *chan, Utf8Stream *u8) {
    bool is_special = false;
    const char *special_str = NULL;

    if ((int32_t)tid == s->think_open_id) {
        *chan = CHAN_THINK;
        is_special = true;
        special_str = "[THINK]";
    } else if ((int32_t)tid == s->think_close_id) {
        *chan = CHAN_CONTENT;
        is_special = true;
        special_str = "[/THINK]";
    } else if ((int32_t)tid == s->tool_calls_id) {
        *chan = CHAN_TOOL;
        is_special = true;
        special_str = "[TOOL_CALLS]";
    }

    char piece[512];
    size_t piece_len = 0;

    if (is_special) {
        /* Flush any pending incomplete UTF-8 before a special control token */
        if (u8->len > 0) {
            piece_len = utf8_stream_flush(u8, piece, sizeof(piece));
            if (piece_len > 0) {
                StrBuf fsb; sb_init(&fsb, 128);
                sb_puts(&fsb, "{\"ev\":\"tok\"");
                sb_append_req_id(&fsb, req_id_raw);
                sb_printf(&fsb, ",\"id\":%u,\"cls\":", tid);
                sb_json_str(&fsb, chan_name(*chan), strlen(chan_name(*chan)));
                sb_puts(&fsb, ",\"s\":");
                sb_json_str(&fsb, piece, piece_len);
                sb_puts(&fsb, "}\n");
                server_broadcast(s, c, fsb.data, fsb.len);
                sb_free(&fsb);
            }
        }
        piece_len = strlen(special_str);
        memcpy(piece, special_str, piece_len + 1u);
    } else if (s->tok) {
        char raw[256];
        size_t rlen = pr_tok_decode(s->tok, &tid, 1, true, raw, sizeof(raw));
        if (rlen > 0) {
            piece_len = utf8_stream_push(u8, (const uint8_t *)raw, rlen, piece, sizeof(piece));
        } else {
            /* Other special token (e.g. [CALL_ID], [ARGS]): decode with skip_special=false */
            rlen = pr_tok_decode(s->tok, &tid, 1, false, raw, sizeof(raw));
            if (rlen > 0) {
                is_special = true;
                piece_len = (rlen < sizeof(piece) - 1u) ? rlen : (sizeof(piece) - 1u);
                memcpy(piece, raw, piece_len);
                piece[piece_len] = '\0';
            }
        }
    }

    StrBuf sb;
    sb_init(&sb, 160);
    sb_puts(&sb, "{\"ev\":\"tok\"");
    sb_append_req_id(&sb, req_id_raw);
    sb_printf(&sb, ",\"id\":%u,\"cls\":", tid);
    sb_json_str(&sb, chan_name(*chan), strlen(chan_name(*chan)));
    if (s->tok || is_special) {
        sb_puts(&sb, ",\"s\":");
        sb_json_str(&sb, piece, piece_len);
    }
    if (is_special) {
        sb_puts(&sb, ",\"special\":true");
    }
    sb_puts(&sb, "}\n");
    server_broadcast(s, c, sb.data, sb.len);
    sb_free(&sb);
}

/* ---------- Command Handlers ---------- */

static bool resolve_ckpt_path(const PrServer *s, const JsonCmd *cmd, char *out, size_t out_cap) {
    if (cmd->path && cmd->path[0] != '\0') {
        int n = snprintf(out, out_cap, "%s", cmd->path);
        return n > 0 && (size_t)n < out_cap;
    }
    if (cmd->name && cmd->name[0] != '\0') {
        /* Reject path separators in logical checkpoint names */
        for (const char *p = cmd->name; *p; p++) {
            if (*p == '/' || *p == '\\' || (*p == '.' && p[1] == '.')) return false;
        }
        const char *base = (s->ckpt_dir[0] != '\0') ? s->ckpt_dir : "/tmp";
        int n = snprintf(out, out_cap, "%s/%s.prckpt", base, cmd->name);
        return n > 0 && (size_t)n < out_cap;
    }
    return false;
}

static void handle_append(PrServer *s, Client *c, const JsonCmd *cmd) {
    uint32_t *new_ids = NULL;
    uint32_t  n_new   = 0;
    uint32_t  vocab   = pr_model_vocab_size(s->m);

    if (cmd->reset) {
        pr_model_reset_state(s->m);
        s->hist_len = 0;
        s->has_pending_tok = false;
    }

    if (cmd->has_ids) {
        n_new = cmd->n_ids;
        if (n_new > 0) {
            new_ids = malloc((size_t)n_new * sizeof(uint32_t));
            if (!new_ids) { send_err(s, c, cmd->req_id_raw, "oom"); return; }
            memcpy(new_ids, cmd->ids, (size_t)n_new * sizeof(uint32_t));
        }
    } else if (cmd->user) {
        if (!s->tok) { send_err(s, c, cmd->req_id_raw, "tokenizer_not_loaded"); return; }
        size_t cap = strlen(cmd->user) + (cmd->system ? strlen(cmd->system) : 0u) + 64u;
        if (cap < 256u) cap = 256u;
        new_ids = malloc(cap * sizeof(uint32_t));
        if (!new_ids) { send_err(s, c, cmd->req_id_raw, "oom"); return; }

        uint32_t cur_logical = pr_model_pos(s->m) + (s->has_pending_tok ? 1u : 0u);
        if (cur_logical == 0) {
            int64_t got = pr_tok_encode_chat_turn_ex(s->tok, cmd->system, cmd->effort, cmd->user, new_ids, cap);
            if (got < 0) { free(new_ids); send_err(s, c, cmd->req_id_raw, "tokenize_failed"); return; }
            n_new = (uint32_t)got;
        } else {
            /* Continuation turn: optional </s>, optional [MODEL_SETTINGS], then [INST] user [/INST] */
            size_t pos = 0;
            uint32_t last_tok = s->has_pending_tok ? s->pending_tok
                                                   : (s->hist_len > 0 ? s->hist[s->hist_len - 1u] : 0u);
            if (last_tok != s->eos_id && pos < cap) {
                new_ids[pos++] = s->eos_id;
            }
            if (cmd->effort && (strcmp(cmd->effort, "low") == 0 ||
                                strcmp(cmd->effort, "high") == 0 ||
                                strcmp(cmd->effort, "max") == 0)) {
                int32_t ms_open  = pr_tok_special_id(s->tok, "[MODEL_SETTINGS]");
                int32_t ms_close = pr_tok_special_id(s->tok, "[/MODEL_SETTINGS]");
                if (ms_open >= 0 && ms_close >= 0 && pos < cap) {
                    char settings[64];
                    int slen = snprintf(settings, sizeof(settings),
                                        "{\"reasoning_effort\": \"%s\"}", cmd->effort);
                    if (slen > 0 && (size_t)slen < sizeof(settings)) {
                        new_ids[pos++] = (uint32_t)ms_open;
                        int64_t mg = pr_tok_encode(s->tok, settings, (size_t)slen, false, false,
                                                   new_ids + pos, cap - pos);
                        if (mg < 0) { free(new_ids); send_err(s, c, cmd->req_id_raw, "tokenize_failed"); return; }
                        pos += (size_t)mg;
                        if (pos < cap) new_ids[pos++] = (uint32_t)ms_close;
                    }
                }
            }
            int32_t inst_open  = pr_tok_special_id(s->tok, "[INST]");
            int32_t inst_close = pr_tok_special_id(s->tok, "[/INST]");
            if (inst_open >= 0 && pos < cap) new_ids[pos++] = (uint32_t)inst_open;
            int64_t got = pr_tok_encode(s->tok, cmd->user, strlen(cmd->user), false, false,
                                        new_ids + pos, cap - pos);
            if (got < 0) { free(new_ids); send_err(s, c, cmd->req_id_raw, "tokenize_failed"); return; }
            pos += (size_t)got;
            if (inst_close >= 0 && pos < cap) new_ids[pos++] = (uint32_t)inst_close;
            n_new = (uint32_t)pos;
        }
    } else if (cmd->text) {
        if (!s->tok) { send_err(s, c, cmd->req_id_raw, "tokenizer_not_loaded"); return; }
        size_t cap = cmd->text_len + 16u;
        if (cap < 64u) cap = 64u;
        new_ids = malloc(cap * sizeof(uint32_t));
        if (!new_ids) { send_err(s, c, cmd->req_id_raw, "oom"); return; }
        int64_t got = pr_tok_encode(s->tok, cmd->text, cmd->text_len, cmd->bos, false, new_ids, cap);
        if (got < 0) { free(new_ids); send_err(s, c, cmd->req_id_raw, "tokenize_failed"); return; }
        n_new = (uint32_t)got;
    } else {
        send_err(s, c, cmd->req_id_raw, "append_requires_ids_text_or_user");
        return;
    }

    if (n_new == 0) {
        free(new_ids);
        StrBuf sb; sb_init(&sb, 128);
        sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"append\"");
        sb_append_req_id(&sb, cmd->req_id_raw);
        sb_printf(&sb, ",\"added\":0,\"pos\":%u}\n",
                  pr_model_pos(s->m) + (s->has_pending_tok ? 1u : 0u));
        client_send(s, c, sb.data, sb.len);
        sb_free(&sb);
        return;
    }

    for (uint32_t i = 0; i < n_new; i++) {
        if (new_ids[i] >= vocab) {
            free(new_ids);
            send_err(s, c, cmd->req_id_raw, "token_id_out_of_range");
            return;
        }
    }

    /* Prepend pending_tok (if any) into the same batched prefill call! */
    uint32_t total_feed = n_new + (s->has_pending_tok ? 1u : 0u);
    if (pr_model_pos(s->m) + total_feed > pr_model_max_seq(s->m)) {
        free(new_ids);
        send_err(s, c, cmd->req_id_raw, "context_overflow");
        return;
    }

    uint32_t *feed = new_ids;
    if (s->has_pending_tok) {
        feed = malloc((size_t)total_feed * sizeof(uint32_t));
        if (!feed) { free(new_ids); send_err(s, c, cmd->req_id_raw, "oom"); return; }
        feed[0] = s->pending_tok;
        memcpy(feed + 1, new_ids, (size_t)n_new * sizeof(uint32_t));
        free(new_ids);
    }

    s->op_cancelled  = false;
    s->active_client = c;
    PrefillCbCtx pctx = { .s = s, .client = c, .req_id_raw = cmd->req_id_raw };
    PrStepTelemetry tel = {0};
    uint32_t done = 0;
    double t0 = now_ms();
    bool ok = pr_model_prefill_ex(s->m, feed, total_feed, NULL, &tel,
                                  on_prefill_progress, &pctx, &done);
    double elapsed = now_ms() - t0;
    s->active_client = NULL;

    /* Commit whichever tokens were actually processed into hist[] */
    if (done > 0) {
        if (s->has_pending_tok) s->has_pending_tok = false;
        if (hist_ensure(s, s->hist_len + done)) {
            memcpy(s->hist + s->hist_len, feed, (size_t)done * sizeof(uint32_t));
            s->hist_len += done;
        }
    }
    free(feed);

    if (!ok && !s->op_cancelled) {
        server_reset_on_error(s);
        send_err(s, c, cmd->req_id_raw, "prefill_failed");
        return;
    }

    StrBuf sb;
    sb_init(&sb, 192);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"append\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_printf(&sb,
              ",\"added\":%u,\"pos\":%u,\"cancelled\":%s,\"ms\":%.2f,\"hits\":%llu,\"misses\":%llu}\n",
              done, pr_model_pos(s->m),
              s->op_cancelled ? "true" : "false",
              elapsed,
              (unsigned long long)tel.expert_hits,
              (unsigned long long)tel.expert_misses);
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_append_image(PrServer *s, Client *c, const JsonCmd *cmd) {
    if (!cmd->path || cmd->path[0] == '\0') {
        send_err(s, c, cmd->req_id_raw, "append_image_requires_path");
        return;
    }
    if (s->vision_bin[0] == '\0' || access(s->vision_bin, R_OK) != 0) {
        send_err(s, c, cmd->req_id_raw, "vision_bin_missing (run: make repack-vision)");
        return;
    }

    int page = cmd->has_page ? (int)cmd->page : 1;
    uint32_t max_dim = cmd->has_max_dim ? cmd->max_dim : 896u;
    PrVisionResult vres = {0};
    char verr[256] = {0};
    if (!pr_vision_encode_image(s->vision_bin, cmd->path, page, max_dim, &vres, verr, sizeof(verr))) {
        send_err(s, c, cmd->req_id_raw, verr[0] ? verr : "vision_encode_failed");
        return;
    }

    uint32_t total_feed = vres.n_tokens + (s->has_pending_tok ? 1u : 0u);
    if (pr_model_pos(s->m) + total_feed > pr_model_max_seq(s->m)) {
        pr_vision_result_free(&vres);
        send_err(s, c, cmd->req_id_raw, "context_overflow");
        return;
    }

    uint32_t *feed = vres.tokens;
    bool free_feed = false;
    if (s->has_pending_tok) {
        feed = malloc((size_t)total_feed * sizeof(uint32_t));
        if (!feed) {
            pr_vision_result_free(&vres);
            send_err(s, c, cmd->req_id_raw, "oom");
            return;
        }
        feed[0] = s->pending_tok;
        memcpy(feed + 1, vres.tokens, (size_t)vres.n_tokens * sizeof(uint32_t));
        free_feed = true;
    }

    s->op_cancelled  = false;
    s->active_client = c;
    PrefillCbCtx pctx = { .s = s, .client = c, .req_id_raw = cmd->req_id_raw };
    PrStepTelemetry tel = {0};
    uint32_t done = 0;
    double t0 = now_ms();
    bool ok = pr_model_prefill_with_images(s->m, feed, total_feed,
                                           vres.embeddings, vres.n_merged,
                                           NULL, &tel, on_prefill_progress, &pctx, &done);
    double prefill_ms = now_ms() - t0;
    s->active_client = NULL;

    if (done > 0) {
        if (s->has_pending_tok) s->has_pending_tok = false;
        if (hist_ensure(s, s->hist_len + done)) {
            memcpy(s->hist + s->hist_len, feed, (size_t)done * sizeof(uint32_t));
            s->hist_len += done;
        }
    }
    if (free_feed) free(feed);

    if (!ok && !s->op_cancelled) {
        pr_vision_result_free(&vres);
        server_reset_on_error(s);
        send_err(s, c, cmd->req_id_raw, "prefill_image_failed");
        return;
    }

    StrBuf sb;
    sb_init(&sb, 256);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"append_image\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_printf(&sb,
              ",\"added\":%u,\"n_merged\":%u,\"grid_w\":%u,\"grid_h\":%u,"
              "\"img_w\":%u,\"img_h\":%u,\"encode_ms\":%.1f,\"prefill_ms\":%.1f,\"pos\":%u}\n",
              done, vres.n_merged, vres.grid_w, vres.grid_h,
              vres.img_w, vres.img_h, vres.encode_ms, prefill_ms, pr_model_pos(s->m));
    pr_vision_result_free(&vres);
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

typedef struct {
    uint32_t gen_start_pos;
    uint32_t think_toks;
    uint32_t think_start_pos;
    uint32_t think_end_pos;
    bool     think_closed;
} ThinkTrack;

static void think_track_note(const PrServer *s, ThinkTrack *tt, uint32_t tid,
                             TokenChan chan_after, uint32_t generated_count) {
    uint32_t slot = tt->gen_start_pos + (generated_count - 1u);
    if ((int32_t)tid == s->think_open_id) {
        if (tt->think_start_pos == UINT32_MAX) tt->think_start_pos = slot;
    } else if ((int32_t)tid == s->think_close_id) {
        if (tt->think_start_pos != UINT32_MAX && tt->think_end_pos == UINT32_MAX) {
            tt->think_end_pos = slot + 1u;
        }
        tt->think_closed = true;
    } else if (chan_after == CHAN_THINK) {
        tt->think_toks++;
    }
}

static void handle_generate(PrServer *s, Client *c, const JsonCmd *cmd) {
    uint32_t vocab    = pr_model_vocab_size(s->m);
    uint32_t max_seq  = pr_model_max_seq(s->m);
    uint32_t max_toks = cmd->has_max_tokens ? cmd->max_tokens : 256u;
    float    temp     = cmd->has_temp ? (float)cmd->temp : 1.0f;
    float    min_p    = cmd->has_min_p ? (float)cmd->min_p : 0.005f;
    uint32_t eos_id   = cmd->has_eos_id ? cmd->eos_id : s->eos_id;
    uint32_t spec_d   = cmd->has_spec_draft ? cmd->spec_draft : s->default_spec_draft;
    uint32_t mtp_d    = cmd->has_mtp_depth ? cmd->mtp_depth : s->default_mtp_depth;
    if (!pr_model_has_mtp(s->m)) mtp_d = 0u;
    if (mtp_d > PR_MTP_MAX_DEPTH) mtp_d = PR_MTP_MAX_DEPTH;
    uint64_t seed     = cmd->has_seed ? cmd->seed : s->seed;

    double t_req0 = now_ms();
    uint32_t prompt_skipped = 0;

    s->op_cancelled  = false;
    s->active_client = c;

    /* Optional one-shot prompt mode: ids provided inline on generate */
    if (cmd->has_ids) {
        if (cmd->n_ids == 0) {
            s->active_client = NULL;
            send_err(s, c, cmd->req_id_raw, "empty_prompt");
            return;
        }
        if (cmd->n_ids > max_seq) {
            s->active_client = NULL;
            send_err(s, c, cmd->req_id_raw, "context_overflow");
            return;
        }
        for (uint32_t i = 0; i < cmd->n_ids; i++) {
            if (cmd->ids[i] >= vocab) {
                s->active_client = NULL;
                send_err(s, c, cmd->req_id_raw, "token_id_out_of_range");
                return;
            }
        }
        s->has_pending_tok = false;
        bool use_smart = cmd->has_smart_prefix ? cmd->smart_prefix : !cmd->reset;
        bool ok = false;
        if (use_smart) {
            ok = pr_model_prefill_smart(s->m, cmd->ids, cmd->n_ids, true, &prompt_skipped);
        } else {
            pr_model_reset_state(s->m);
            PrefillCbCtx pctx = { .s = s, .client = c, .req_id_raw = cmd->req_id_raw };
            uint32_t done = 0;
            ok = pr_model_prefill_ex(s->m, cmd->ids, cmd->n_ids, NULL, NULL,
                                     on_prefill_progress, &pctx, &done);
        }
        if (!ok) {
            s->active_client = NULL;
            if (s->op_cancelled) {
                StrBuf sb; sb_init(&sb, 128);
                sb_puts(&sb, "{\"ev\":\"done\"");
                sb_append_req_id(&sb, cmd->req_id_raw);
                sb_printf(&sb, ",\"reason\":\"cancelled\",\"pos\":%u,\"generated\":0}\n", pr_model_pos(s->m));
                server_broadcast(s, c, sb.data, sb.len);
                sb_free(&sb);
            } else {
                server_reset_on_error(s);
                send_err(s, c, cmd->req_id_raw, "prefill_failed");
            }
            return;
        }
        if (hist_ensure(s, cmd->n_ids)) {
            memcpy(s->hist, cmd->ids, (size_t)cmd->n_ids * sizeof(uint32_t));
            s->hist_len = cmd->n_ids;
        }
    } else {
        /* Stateful mode: flush any pending token from previous generate() first */
        if (s->has_pending_tok) {
            const char *ferr = NULL;
            if (!flush_pending_tok(s, &ferr)) {
                s->active_client = NULL;
                send_err(s, c, cmd->req_id_raw, ferr ? ferr : "flush_pending_failed");
                return;
            }
        }
        if (!pr_model_has_logits(s->m)) {
            s->active_client = NULL;
            send_err(s, c, cmd->req_id_raw, "no_logits_append_first");
            return;
        }
    }

    TokenChan chan = CHAN_CONTENT;
    Utf8Stream u8;
    utf8_stream_init(&u8);

    ThinkTrack tt = {
        .gen_start_pos   = pr_model_pos(s->m),
        .think_toks      = 0u,
        .think_start_pos = UINT32_MAX,
        .think_end_pos   = UINT32_MAX,
        .think_closed    = false,
    };

    double   ttft_ms       = 0.0;
    double   decode_ms_sum = 0.0;
    double   mtp_draft_ms  = 0.0;
    uint64_t hits          = 0;
    uint64_t misses        = 0;
    uint32_t generated     = 0;
    uint32_t spec_proposed = 0;
    uint32_t spec_accepted = 0;
    uint32_t mtp_win_acc   = 0;
    uint32_t mtp_win_tot   = 0;
    uint32_t mtp_cooldown  = 0;
    const char *reason     = "length";

    /* Emit first token directly from current logits_buf */
    if (max_toks > 0 && !s->op_cancelled) {
        const float *logits = pr_model_logits_ptr(s->m);
        uint32_t first_tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
        ttft_ms = now_ms() - t_req0;
        if (is_stop_tok(first_tok, eos_id, cmd)) {
            reason = (first_tok == eos_id) ? "eos" : "stop";
            max_toks = 0;
        } else {
            emit_token_event(s, c, cmd->req_id_raw, first_tok, &chan, &u8);
            s->pending_tok     = first_tok;
            s->has_pending_tok = true;
            generated          = 1u;
            think_track_note(s, &tt, first_tok, chan, generated);
        }
    }

    while (generated < max_toks && !s->op_cancelled) {
        poll_during_op(s);
        if (s->op_cancelled) { reason = "cancelled"; break; }

        /* Native think_budget enforcement: inject [/THINK] cleanly inside the decode loop */
        if (cmd->has_think_budget && chan == CHAN_THINK && !tt.think_closed &&
            tt.think_toks >= cmd->think_budget) {
            const char *ferr = NULL;
            if (!flush_pending_tok(s, &ferr)) {
                reason = (ferr && strcmp(ferr, "flush_pending_failed") == 0) ? "error" : "context_limit";
                break;
            }
            uint32_t close_tid = (uint32_t)s->think_close_id;
            emit_token_event(s, c, cmd->req_id_raw, close_tid, &chan, &u8);
            s->pending_tok     = close_tid;
            s->has_pending_tok = true;
            generated++;
            think_track_note(s, &tt, close_tid, chan, generated);
            if (generated >= max_toks) break;
        }

        uint32_t cur_pos = pr_model_pos(s->m);
        if (cur_pos >= max_seq) { reason = "context_limit"; break; }

        uint32_t cur_tok = s->pending_tok;
        uint32_t rem     = max_toks - generated;
        uint32_t max_ng  = (spec_d > 0 && rem > 1u) ? ((rem - 1u < spec_d) ? (rem - 1u) : spec_d) : 0u;
        uint32_t max_mtp = (mtp_d > 0 && rem > 1u)  ? ((rem - 1u < mtp_d)  ? (rem - 1u) : mtp_d)  : 0u;
        if (cmd->has_think_budget && chan == CHAN_THINK && !tt.think_closed) {
            uint32_t rem_th = (cmd->think_budget > tt.think_toks) ? (cmd->think_budget - tt.think_toks) : 0u;
            if (max_ng  > rem_th) max_ng  = rem_th;
            if (max_mtp > rem_th) max_mtp = rem_th;
        }
        if (max_ng  > PR_VERIFY_MAX_BATCH - 1u) max_ng  = PR_VERIFY_MAX_BATCH - 1u;
        if (max_mtp > PR_VERIFY_MAX_BATCH - 1u) max_mtp = PR_VERIFY_MAX_BATCH - 1u;
        uint32_t avail_seq = (cur_pos + 1u < max_seq) ? (max_seq - cur_pos - 1u) : 0u;
        if (max_ng  > avail_seq) max_ng  = avail_seq;
        if (max_mtp > avail_seq) max_mtp = avail_seq;

        /* Draft candidate tokens: try free prompt-lookup n-gram first, else native MTP head! */
        uint32_t draft[PR_VERIFY_MAX_BATCH];
        uint32_t dlen = 0;
        bool used_mtp = false;
        if (max_ng > 0 && hist_ensure(s, s->hist_len + 1u)) {
            s->hist[s->hist_len] = cur_tok;
            dlen = find_ngram_draft(s->hist, s->hist_len + 1u, eos_id, vocab, draft, max_ng);
        }
        if (dlen == 0 && max_mtp > 0) {
            if (mtp_cooldown > 0) {
                mtp_cooldown--;
            } else {
                double dms = 0.0;
                dlen = pr_model_mtp_draft(s->m, cur_tok, max_mtp, eos_id, draft, &dms);
                mtp_draft_ms  += dms;
                decode_ms_sum += dms;
                used_mtp = (dlen > 0);
            }
        }

        if (dlen > 0) {
            uint32_t batch[PR_VERIFY_MAX_BATCH];
            batch[0] = cur_tok;
            for (uint32_t i = 0; i < dlen; i++) batch[1u + i] = draft[i];
            uint32_t B = 1u + dlen;

            PrStepTelemetry tel = {0};
            if (!pr_model_verify_batch(s->m, batch, B, &tel)) { reason = "error"; break; }
            decode_ms_sum += tel.total_ms;
            hits          += tel.expert_hits;
            misses        += tel.expert_misses;
            spec_proposed += dlen;

            /* cur_tok is now committed into m->pos; update hist_len as tokens are kept */
            s->has_pending_tok = false;
            (void)hist_push(s, cur_tok);

            bool all_acc = true;
            bool stopped = false;
            uint32_t keep_n = B;
            for (uint32_t i = 0; i < dlen; i++) {
                uint32_t chosen = 0;
                bool acc = pr_sample_verify_step(
                    pr_model_verify_logits_ptr(s->m, i), vocab, draft[i],
                    temp, 1.0f, min_p, &seed, &chosen);
                if (acc) spec_accepted++;

                if (is_stop_tok(chosen, eos_id, cmd)) {
                    keep_n = i + 1u;
                    pr_model_rollback_verify(s->m, B, keep_n);
                    reason  = (chosen == eos_id) ? "eos" : "stop";
                    stopped = true;
                    all_acc = false;
                    break;
                }

                emit_token_event(s, c, cmd->req_id_raw, chosen, &chan, &u8);
                generated++;
                think_track_note(s, &tt, chosen, chan, generated);

                if (!acc) {
                    /* Keep batch[0..i] (which are already in hist), discard batch[i+1..B-1].
                     * `chosen` becomes pending_tok (not yet fed into m->pos). */
                    keep_n = i + 1u;
                    pr_model_rollback_verify(s->m, B, keep_n);
                    s->pending_tok     = chosen;
                    s->has_pending_tok = true;
                    all_acc = false;
                    break;
                }

                /* Accepted draft[i] WAS fed as batch[i + 1] */
                (void)hist_push(s, chosen);
            }
            if (used_mtp) {
                pr_model_mtp_after_verify(s->m, dlen, keep_n);
                uint32_t step_acc = (keep_n > 1u) ? (keep_n - 1u) : 0u;
                mtp_win_acc += step_acc;
                mtp_win_tot += dlen;
                /* Adaptive MTP backoff: if recent acceptance drops below 58% (e.g. high-entropy T=1.0
                 * chat), pause MTP for 24 steps so free ngram-4 + B=1 decode runs at full speed. */
                if (mtp_win_tot >= 16u) {
                    if (mtp_win_acc * 100u < mtp_win_tot * 58u) {
                        mtp_cooldown = 24u;
                    }
                    mtp_win_acc = 0u;
                    mtp_win_tot = 0u;
                }
            }

            if (stopped) break;
            if (all_acc) {
                if (generated < max_toks) {
                    uint32_t bonus = pr_sample_min_p(
                        pr_model_verify_logits_ptr(s->m, dlen), vocab, temp, 1.0f, min_p, &seed);
                    if (is_stop_tok(bonus, eos_id, cmd)) {
                        reason = (bonus == eos_id) ? "eos" : "stop";
                        break;
                    }
                    emit_token_event(s, c, cmd->req_id_raw, bonus, &chan, &u8);
                    s->pending_tok     = bonus;
                    s->has_pending_tok = true;
                    generated++;
                    think_track_note(s, &tt, bonus, chan, generated);
                }
                /* If generated == max_toks with all_acc, all generated tokens are already in m->pos! */
            }
        } else {
            PrStepTelemetry tel = {0};
            if (!pr_model_forward_token(s->m, cur_tok, NULL, &tel)) { reason = "error"; break; }
            decode_ms_sum += tel.total_ms;
            hits          += tel.expert_hits;
            misses        += tel.expert_misses;
            s->has_pending_tok = false;
            (void)hist_push(s, cur_tok);

            const float *logits = pr_model_logits_ptr(s->m);
            uint32_t next_tok = pr_sample_min_p(logits, vocab, temp, 1.0f, min_p, &seed);
            if (is_stop_tok(next_tok, eos_id, cmd)) {
                reason = (next_tok == eos_id) ? "eos" : "stop";
                break;
            }
            emit_token_event(s, c, cmd->req_id_raw, next_tok, &chan, &u8);
            s->pending_tok     = next_tok;
            s->has_pending_tok = true;
            generated++;
            think_track_note(s, &tt, next_tok, chan, generated);
        }
    }

    if (s->op_cancelled) reason = "cancelled";
    bool gen_error = (strcmp(reason, "error") == 0);
    if (gen_error) {
        server_reset_on_error(s);
    }
    s->seed = seed;
    s->active_client = NULL;

    /* Optional automatic post-turn [THINK] KV garbage collection (0 re-prefill!) */
    uint32_t think_gc_evicted = 0;
    if (!gen_error && cmd->gc_think && tt.think_start_pos != UINT32_MAX && tt.think_end_pos != UINT32_MAX &&
        tt.think_end_pos > tt.think_start_pos) {
        if (pr_model_pos(s->m) < tt.think_end_pos && s->has_pending_tok) {
            const char *ferr = NULL;
            if (!flush_pending_tok(s, &ferr) && ferr && strcmp(ferr, "flush_pending_failed") == 0) {
                reason = "error";
                gen_error = true;
            }
        }
        if (!gen_error && tt.think_end_pos <= pr_model_pos(s->m) &&
            pr_model_kv_evict_range(s->m, tt.think_start_pos, tt.think_end_pos)) {
            think_gc_evicted = tt.think_end_pos - tt.think_start_pos;
            if (tt.think_end_pos <= s->hist_len) {
                memmove(s->hist + tt.think_start_pos, s->hist + tt.think_end_pos,
                        (size_t)(s->hist_len - tt.think_end_pos) * sizeof(uint32_t));
                s->hist_len -= think_gc_evicted;
            }
        }
    }

    /* Flush any trailing partial UTF-8 bytes */
    if (s->tok && u8.len > 0) {
        char rem_utf8[16];
        size_t rlen = utf8_stream_flush(&u8, rem_utf8, sizeof(rem_utf8));
        if (rlen > 0) {
            StrBuf fsb; sb_init(&fsb, 128);
            sb_puts(&fsb, "{\"ev\":\"tok\"");
            sb_append_req_id(&fsb, cmd->req_id_raw);
            sb_puts(&fsb, ",\"id\":0,\"cls\":");
            sb_json_str(&fsb, chan_name(chan), strlen(chan_name(chan)));
            sb_puts(&fsb, ",\"s\":");
            sb_json_str(&fsb, rem_utf8, rlen);
            sb_puts(&fsb, "}\n");
            server_broadcast(s, c, fsb.data, fsb.len);
            sb_free(&fsb);
        }
    }

    PrProcMemStats mem = {0};
    pr_proc_mem_stats(&mem);
    double tok_s = (generated > 1u && decode_ms_sum > 0.0)
                       ? ((double)(generated - 1u) * 1000.0 / decode_ms_sum)
                       : 0.0;

    StrBuf sb;
    sb_init(&sb, 320);
    sb_puts(&sb, "{\"ev\":\"done\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_printf(&sb,
              ",\"reason\":\"%s\",\"pos\":%u,\"generated\":%u,\"skipped\":%u,"
              "\"think_toks\":%u,\"think_gc_evicted\":%u,"
              "\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"mtp_draft_ms\":%.2f,\"tok_s\":%.2f,"
              "\"hits\":%llu,\"misses\":%llu,\"spec_proposed\":%u,\"spec_accepted\":%u,"
              "\"phys_mib\":%.1f,\"pressure\":%d}\n",
              reason,
              pr_model_pos(s->m) + (s->has_pending_tok ? 1u : 0u),
              generated,
              prompt_skipped,
              tt.think_toks,
              think_gc_evicted,
              ttft_ms,
              decode_ms_sum,
              mtp_draft_ms,
              tok_s,
              (unsigned long long)hits,
              (unsigned long long)misses,
              spec_proposed,
              spec_accepted,
              (double)mem.phys_footprint / (1024.0 * 1024.0),
              (int)pr_os_pressure_level());
    server_broadcast(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_checkpoint(PrServer *s, Client *c, const JsonCmd *cmd) {
    char path[1024];
    if (!resolve_ckpt_path(s, cmd, path, sizeof(path))) {
        send_err(s, c, cmd->req_id_raw, "checkpoint_requires_path_or_name");
        return;
    }
    const char *ferr = NULL;
    if (!flush_pending_tok(s, &ferr)) {
        send_err(s, c, cmd->req_id_raw, ferr ? ferr : "flush_pending_failed");
        return;
    }
    double t0 = now_ms();
    if (!pr_model_checkpoint_save(s->m, path, s->hist, s->hist_len)) {
        send_err(s, c, cmd->req_id_raw, "checkpoint_save_failed");
        return;
    }
    double ms = now_ms() - t0;

    StrBuf sb;
    sb_init(&sb, 256);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"checkpoint\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_puts(&sb, ",\"path\":");
    sb_json_str(&sb, path, strlen(path));
    sb_printf(&sb, ",\"pos\":%u,\"ms\":%.2f}\n", pr_model_pos(s->m), ms);
    server_broadcast(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_restore(PrServer *s, Client *c, const JsonCmd *cmd) {
    char path[1024];
    if (!resolve_ckpt_path(s, cmd, path, sizeof(path))) {
        send_err(s, c, cmd->req_id_raw, "restore_requires_path_or_name");
        return;
    }
    uint32_t max_seq = pr_model_max_seq(s->m);
    if (!hist_ensure(s, max_seq)) {
        send_err(s, c, cmd->req_id_raw, "oom");
        return;
    }
    double t0 = now_ms();
    uint32_t loaded_n = 0;
    if (!pr_model_checkpoint_load(s->m, path, s->hist, max_seq, &loaded_n)) {
        if (pr_model_pos(s->m) == 0) {
            s->hist_len = 0;
            s->has_pending_tok = false;
        }
        send_err(s, c, cmd->req_id_raw, "checkpoint_load_failed");
        return;
    }
    s->hist_len = loaded_n;
    s->has_pending_tok = false;
    double ms = now_ms() - t0;

    StrBuf sb;
    sb_init(&sb, 256);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"restore\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_puts(&sb, ",\"path\":");
    sb_json_str(&sb, path, strlen(path));
    sb_printf(&sb, ",\"pos\":%u,\"ms\":%.2f}\n", pr_model_pos(s->m), ms);
    server_broadcast(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_kv_evict(PrServer *s, Client *c, const JsonCmd *cmd) {
    if (!cmd->has_start || !cmd->has_end) {
        send_err(s, c, cmd->req_id_raw, "kv_evict_requires_start_and_end");
        return;
    }
    bool defer_flush = false;
    if (s->has_pending_tok) {
        uint32_t cur_pos = pr_model_pos(s->m);
        if (cur_pos >= pr_model_max_seq(s->m) && cmd->end <= cur_pos) {
            /* Context is full: evict first to free slots, then flush pending_tok. */
            defer_flush = true;
        } else {
            const char *ferr = NULL;
            if (!flush_pending_tok(s, &ferr)) {
                send_err(s, c, cmd->req_id_raw, ferr ? ferr : "flush_pending_failed");
                return;
            }
        }
    }
    double t0 = now_ms();
    if (!pr_model_kv_evict_range(s->m, cmd->start, cmd->end)) {
        send_err(s, c, cmd->req_id_raw, "kv_evict_invalid_range");
        return;
    }
    double ms = now_ms() - t0;
    uint32_t evicted = cmd->end - cmd->start;
    if (cmd->end <= s->hist_len) {
        memmove(s->hist + cmd->start, s->hist + cmd->end,
                (size_t)(s->hist_len - cmd->end) * sizeof(uint32_t));
        s->hist_len -= evicted;
    }
    if (defer_flush && s->has_pending_tok) {
        const char *ferr = NULL;
        if (!flush_pending_tok(s, &ferr)) {
            send_err(s, c, cmd->req_id_raw, ferr ? ferr : "flush_pending_failed");
            return;
        }
    }

    StrBuf sb;
    sb_init(&sb, 160);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"kv_evict\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_printf(&sb, ",\"evicted\":%u,\"pos\":%u,\"ms\":%.3f}\n",
              evicted, pr_model_pos(s->m), ms);
    server_broadcast(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_kv_save(PrServer *s, Client *c, const JsonCmd *cmd) {
    if (!cmd->has_start || !cmd->has_end || !cmd->path || cmd->path[0] == '\0') {
        send_err(s, c, cmd->req_id_raw, "kv_save_requires_start_end_path");
        return;
    }
    const char *ferr = NULL;
    if (!flush_pending_tok(s, &ferr)) {
        send_err(s, c, cmd->req_id_raw, ferr ? ferr : "flush_pending_failed");
        return;
    }
    double t0 = now_ms();
    if (!pr_model_kv_save_slice(s->m, cmd->start, cmd->end, cmd->path)) {
        send_err(s, c, cmd->req_id_raw, "kv_save_failed");
        return;
    }
    double ms = now_ms() - t0;

    StrBuf sb;
    sb_init(&sb, 256);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"kv_save\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_puts(&sb, ",\"path\":");
    sb_json_str(&sb, cmd->path, strlen(cmd->path));
    sb_printf(&sb, ",\"tokens\":%u,\"ms\":%.3f}\n", cmd->end - cmd->start, ms);
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_kv_mount(PrServer *s, Client *c, const JsonCmd *cmd) {
    if (!cmd->path || cmd->path[0] == '\0') {
        send_err(s, c, cmd->req_id_raw, "kv_mount_requires_path");
        return;
    }
    const char *ferr = NULL;
    if (!flush_pending_tok(s, &ferr)) {
        send_err(s, c, cmd->req_id_raw, ferr ? ferr : "flush_pending_failed");
        return;
    }
    double t0 = now_ms();
    uint32_t mounted = 0;
    if (!pr_model_kv_mount_slice(s->m, cmd->path, &mounted)) {
        send_err(s, c, cmd->req_id_raw, "kv_mount_failed");
        return;
    }
    double ms = now_ms() - t0;
    if (hist_ensure(s, s->hist_len + mounted)) {
        memset(s->hist + s->hist_len, 0, (size_t)mounted * sizeof(uint32_t));
        s->hist_len += mounted;
    }

    StrBuf sb;
    sb_init(&sb, 256);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"kv_mount\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_puts(&sb, ",\"path\":");
    sb_json_str(&sb, cmd->path, strlen(cmd->path));
    sb_printf(&sb, ",\"mounted\":%u,\"pos\":%u,\"ms\":%.3f}\n",
              mounted, pr_model_pos(s->m), ms);
    server_broadcast(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_top(PrServer *s, Client *c, const JsonCmd *cmd) {
    uint32_t vocab = pr_model_vocab_size(s->m);
    uint32_t topk  = (cmd->has_k && cmd->k > 0 && cmd->k <= 64u) ? cmd->k : 10u;

    if (cmd->has_ids) {
        if (cmd->n_ids == 0 || cmd->n_ids > pr_model_max_seq(s->m)) {
            send_err(s, c, cmd->req_id_raw, "bad_prompt_len");
            return;
        }
        s->has_pending_tok = false;
        uint32_t skipped = 0;
        if (!pr_model_prefill_smart(s->m, cmd->ids, cmd->n_ids, false, &skipped)) {
            server_reset_on_error(s);
            send_err(s, c, cmd->req_id_raw, "prefill_failed");
            return;
        }
        if (hist_ensure(s, cmd->n_ids)) {
            memcpy(s->hist, cmd->ids, (size_t)cmd->n_ids * sizeof(uint32_t));
            s->hist_len = cmd->n_ids;
        }
    } else {
        const char *ferr = NULL;
        if (!flush_pending_tok(s, &ferr)) {
            send_err(s, c, cmd->req_id_raw, ferr ? ferr : "flush_pending_failed");
            return;
        }
        if (!pr_model_has_logits(s->m)) {
            send_err(s, c, cmd->req_id_raw, "no_logits_append_first");
            return;
        }
    }

    const float *logits = pr_model_logits_ptr(s->m);
    uint32_t best_ids[64];
    float    best_vals[64];
    for (uint32_t k = 0; k < topk; k++) { best_ids[k] = 0; best_vals[k] = -1e30f; }
    for (uint32_t v = 0; v < vocab; v++) {
        float val = logits[v];
        if (val > best_vals[topk - 1u]) {
            uint32_t j = topk - 1u;
            while (j > 0 && val > best_vals[j - 1u]) {
                best_vals[j] = best_vals[j - 1u];
                best_ids[j]  = best_ids[j - 1u];
                j--;
            }
            best_vals[j] = val;
            best_ids[j]  = v;
        }
    }

    StrBuf sb;
    sb_init(&sb, 512);
    sb_puts(&sb, "{\"ev\":\"top\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_puts(&sb, ",\"items\":[");
    for (uint32_t k = 0; k < topk; k++) {
        if (k > 0) sb_putn(&sb, ",", 1);
        sb_printf(&sb, "{\"id\":%u,\"logit\":%.6f", best_ids[k], best_vals[k]);
        if (s->tok) {
            char dec[128];
            size_t dl = pr_tok_decode(s->tok, &best_ids[k], 1, false, dec, sizeof(dec));
            sb_puts(&sb, ",\"s\":");
            sb_json_str(&sb, dec, dl);
        }
        sb_putn(&sb, "}", 1);
    }
    sb_puts(&sb, "]}\n");
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_score(PrServer *s, Client *c, const JsonCmd *cmd) {
    if (!cmd->has_ids || cmd->n_ids == 0 || !cmd->out_path || cmd->out_path[0] == '\0') {
        send_err(s, c, cmd->req_id_raw, "score_requires_ids_and_out_path");
        return;
    }
    uint32_t prefix_len = cmd->has_prefix_len ? cmd->prefix_len : cmd->n_ids;
    uint32_t vocab      = pr_model_vocab_size(s->m);
    if (prefix_len == 0 || prefix_len > cmd->n_ids || cmd->n_ids > pr_model_max_seq(s->m)) {
        send_err(s, c, cmd->req_id_raw, "bad_prefix_len");
        return;
    }

    s->has_pending_tok = false;
    s->hist_len = 0;
    pr_model_reset_state(s->m);

    bool ok = pr_model_prefill(s->m, cmd->ids, prefix_len, NULL, NULL);
    FILE *fp = ok ? fopen(cmd->out_path, "wb") : NULL;
    if (!ok || !fp) {
        if (fp) fclose(fp);
        send_err(s, c, cmd->req_id_raw, "score_prefill_or_io");
        return;
    }

    uint32_t n_vecs  = 0;
    double   nll_sum = 0.0;
    uint32_t nll_cnt = 0;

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

    const float *l0 = pr_model_logits_ptr(s->m);
    ok = (fwrite(l0, sizeof(float), vocab, fp) == vocab);
    n_vecs = 1;
    if (ok && prefix_len < cmd->n_ids) {
        PR_SCORE_ACCUM_NLL(l0, cmd->ids[prefix_len]);
        uint32_t cur = prefix_len;
        uint32_t last_in = cmd->n_ids - 1u;
        while (ok && cur < last_in) {
            uint32_t B = last_in - cur;
            if (B > PR_VERIFY_MAX_BATCH) B = PR_VERIFY_MAX_BATCH;
            ok = pr_model_verify_batch(s->m, cmd->ids + cur, B, NULL);
            for (uint32_t i = 0; ok && i < B; i++) {
                const float *vi = pr_model_verify_logits_ptr(s->m, i);
                ok = (fwrite(vi, sizeof(float), vocab, fp) == vocab);
                if (ok) {
                    PR_SCORE_ACCUM_NLL(vi, cmd->ids[cur + i + 1u]);
                    n_vecs++;
                }
            }
            cur += B;
        }
    }
    #undef PR_SCORE_ACCUM_NLL

    fclose(fp);
    if (!ok) {
        send_err(s, c, cmd->req_id_raw, "score_failed");
        return;
    }

    uint32_t committed = pr_model_pos(s->m);
    if (committed <= cmd->n_ids && hist_ensure(s, committed)) {
        memcpy(s->hist, cmd->ids, (size_t)committed * sizeof(uint32_t));
        s->hist_len = committed;
    }

    double mean_nll = nll_cnt ? (nll_sum / (double)nll_cnt) : 0.0;
    StrBuf sb;
    sb_init(&sb, 160);
    sb_puts(&sb, "{\"ev\":\"scored\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_printf(&sb, ",\"n_vecs\":%u,\"vocab\":%u,\"mean_nll\":%.8f}\n", n_vecs, vocab, mean_nll);
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
}

static void handle_history(PrServer *s, Client *c, const JsonCmd *cmd) {
    uint32_t kv_pos  = pr_model_pos(s->m);
    uint32_t total   = s->hist_len + (s->has_pending_tok ? 1u : 0u);

    StrBuf dec;
    sb_init(&dec, (size_t)total * 6u + 64u);
    if (s->tok) {
        uint32_t i = 0;
        while (i < s->hist_len) {
            if (s->hist[i] == 0u) {
                uint32_t run = 0;
                while (i < s->hist_len && s->hist[i] == 0u) { i++; run++; }
                sb_printf(&dec, "[<KV_MOUNT: %u tokens>]", run);
                continue;
            }
            char tmp[256];
            size_t n = pr_tok_decode(s->tok, &s->hist[i], 1u, false, tmp, sizeof(tmp));
            if (n > 0) sb_putn(&dec, tmp, n);
            i++;
        }
        if (s->has_pending_tok) {
            char tmp[256];
            size_t n = pr_tok_decode(s->tok, &s->pending_tok, 1u, false, tmp, sizeof(tmp));
            if (n > 0) sb_putn(&dec, tmp, n);
        }
    }

    StrBuf sb;
    sb_init(&sb, dec.len + 160u);
    sb_puts(&sb, "{\"ev\":\"history\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_printf(&sb, ",\"pos\":%u,\"pending\":%s,\"tokens\":%u,\"text\":",
              kv_pos, s->has_pending_tok ? "true" : "false", total);
    sb_json_str(&sb, dec.data ? dec.data : "", dec.len);
    sb_puts(&sb, "}\n");
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
    sb_free(&dec);
}

static void handle_tokenize(PrServer *s, Client *c, const JsonCmd *cmd) {
    if (!s->tok) {
        send_err(s, c, cmd->req_id_raw, "tokenizer_not_loaded");
        return;
    }
    if (!cmd->text) {
        send_err(s, c, cmd->req_id_raw, "tokenize_requires_text");
        return;
    }
    size_t cap = cmd->text_len + 16u;
    if (cap < 64u) cap = 64u;
    uint32_t *ids = malloc(cap * sizeof(uint32_t));
    if (!ids) {
        send_err(s, c, cmd->req_id_raw, "oom");
        return;
    }
    int64_t got = pr_tok_encode(s->tok, cmd->text, cmd->text_len, cmd->bos, false, ids, cap);
    if (got < 0) {
        free(ids);
        send_err(s, c, cmd->req_id_raw, "tokenize_failed");
        return;
    }
    StrBuf sb;
    sb_init(&sb, (size_t)got * 8u + 128u);
    sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"tokenize\"");
    sb_append_req_id(&sb, cmd->req_id_raw);
    sb_printf(&sb, ",\"n\":%lld,\"ids\":[", (long long)got);
    for (int64_t i = 0; i < got; i++) {
        if (i > 0) sb_puts(&sb, ",");
        sb_printf(&sb, "%u", ids[i]);
    }
    sb_puts(&sb, "]}\n");
    client_send(s, c, sb.data, sb.len);
    sb_free(&sb);
    free(ids);
}

static void dispatch_line(PrServer *s, Client *c, const char *line, size_t len) {
    while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == ' ' || line[len - 1] == '\t')) len--;
    if (len == 0) return;

    JsonCmd cmd;
    if (!jcmd_parse(line, len, &cmd) || !cmd.op) {
        send_err(s, c, cmd.req_id_raw, "invalid_json");
        jcmd_free(&cmd);
        return;
    }

    if (strcmp(cmd.op, "status") == 0) {
        send_status(s, c, cmd.req_id_raw);
    } else if (strcmp(cmd.op, "history") == 0) {
        handle_history(s, c, &cmd);
    } else if (strcmp(cmd.op, "tokenize") == 0) {
        handle_tokenize(s, c, &cmd);
    } else if (strcmp(cmd.op, "reset") == 0) {
        pr_model_reset_state(s->m);
        s->hist_len = 0;
        s->has_pending_tok = false;
        StrBuf sb; sb_init(&sb, 96);
        sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"reset\"");
        sb_append_req_id(&sb, cmd.req_id_raw);
        sb_puts(&sb, ",\"pos\":0}\n");
        server_broadcast(s, c, sb.data, sb.len);
        sb_free(&sb);
    } else if (strcmp(cmd.op, "subscribe") == 0) {
        c->is_subscriber = true;
        StrBuf sb; sb_init(&sb, 96);
        sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"subscribe\"");
        sb_append_req_id(&sb, cmd.req_id_raw);
        sb_puts(&sb, "}\n");
        client_send(s, c, sb.data, sb.len);
        sb_free(&sb);
    } else if (strcmp(cmd.op, "cancel") == 0) {
        StrBuf sb; sb_init(&sb, 96);
        sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"cancel\"");
        sb_append_req_id(&sb, cmd.req_id_raw);
        sb_puts(&sb, "}\n");
        client_send(s, c, sb.data, sb.len);
        sb_free(&sb);
    } else if (strcmp(cmd.op, "append") == 0) {
        handle_append(s, c, &cmd);
    } else if (strcmp(cmd.op, "append_image") == 0) {
        handle_append_image(s, c, &cmd);
    } else if (strcmp(cmd.op, "generate") == 0) {
        handle_generate(s, c, &cmd);
    } else if (strcmp(cmd.op, "checkpoint") == 0) {
        handle_checkpoint(s, c, &cmd);
    } else if (strcmp(cmd.op, "restore") == 0) {
        handle_restore(s, c, &cmd);
    } else if (strcmp(cmd.op, "kv_evict") == 0) {
        handle_kv_evict(s, c, &cmd);
    } else if (strcmp(cmd.op, "kv_save") == 0) {
        handle_kv_save(s, c, &cmd);
    } else if (strcmp(cmd.op, "kv_mount") == 0) {
        handle_kv_mount(s, c, &cmd);
    } else if (strcmp(cmd.op, "top") == 0) {
        handle_top(s, c, &cmd);
    } else if (strcmp(cmd.op, "score") == 0) {
        handle_score(s, c, &cmd);
    } else if (strcmp(cmd.op, "quit") == 0) {
        StrBuf sb; sb_init(&sb, 96);
        sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"quit\"");
        sb_append_req_id(&sb, cmd.req_id_raw);
        sb_puts(&sb, "}\n");
        client_send(s, c, sb.data, sb.len);
        sb_free(&sb);
        if (s->is_stdio) s->shutdown_req = true;
        else client_close(s, c);
    } else if (strcmp(cmd.op, "shutdown") == 0) {
        StrBuf sb; sb_init(&sb, 96);
        sb_puts(&sb, "{\"ev\":\"ok\",\"op\":\"shutdown\"");
        sb_append_req_id(&sb, cmd.req_id_raw);
        sb_puts(&sb, "}\n");
        client_send(s, c, sb.data, sb.len);
        sb_free(&sb);
        s->shutdown_req = true;
    } else {
        send_err(s, c, cmd.req_id_raw, "unknown_op");
    }

    jcmd_free(&cmd);
}

/* ---------- Server Lifecycle Entrypoint ---------- */

int pr_server_run(const PrServerConfig *cfg) {
    if (!cfg || !cfg->model) return 1;

    g_stop_server = 0;
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_stop_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    PrServer s;
    memset(&s, 0, sizeof(s));
    s.m                  = cfg->model;
    s.tok                = cfg->tokenizer;
    s.listen_fd          = -1;
    s.is_stdio           = (cfg->sock_path == NULL || cfg->sock_path[0] == '\0');
    s.seed               = cfg->seed;
    s.default_spec_draft = cfg->spec_draft;
    s.default_mtp_depth  = cfg->mtp_depth;
    if (cfg->model_dir && cfg->model_dir[0] != '\0') {
        snprintf(s.vision_bin, sizeof(s.vision_bin), "%s/vision.bin", cfg->model_dir);
    }
    s.eos_id             = s.tok ? pr_tok_eos_id(s.tok) : 2u;
    s.think_open_id      = s.tok ? pr_tok_special_id(s.tok, "[THINK]")      : 34;
    s.think_close_id     = s.tok ? pr_tok_special_id(s.tok, "[/THINK]")     : 35;
    s.tool_calls_id      = s.tok ? pr_tok_special_id(s.tok, "[TOOL_CALLS]") : 9;
    if (s.think_open_id  < 0) s.think_open_id  = 34;
    if (s.think_close_id < 0) s.think_close_id = 35;
    if (s.tool_calls_id  < 0) s.tool_calls_id  = 9;

    if (cfg->checkpoint_dir && cfg->checkpoint_dir[0] != '\0') {
        snprintf(s.ckpt_dir, sizeof(s.ckpt_dir), "%s", cfg->checkpoint_dir);
        mkdir(s.ckpt_dir, 0755);
    }
    for (int i = 0; i < PR_MAX_CLIENTS; i++) {
        s.clients[i].rfd = -1;
        s.clients[i].wfd = -1;
    }

    if (s.is_stdio) {
        int fl = fcntl(STDIN_FILENO, F_GETFL, 0);
        if (fl >= 0) fcntl(STDIN_FILENO, F_SETFL, fl | O_NONBLOCK);
        s.clients[0].rfd      = STDIN_FILENO;
        s.clients[0].wfd      = STDOUT_FILENO;
        s.clients[0].active   = true;
        s.clients[0].is_stdio = true;
        send_ready(&s, &s.clients[0]);
    } else {
        snprintf(s.sock_path, sizeof(s.sock_path), "%s", cfg->sock_path);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        if (strlen(s.sock_path) >= sizeof(addr.sun_path)) {
            fprintf(stderr, "[server] socket path too long: %s\n", s.sock_path);
            return 1;
        }
        addr.sun_family = AF_UNIX;
        memcpy(addr.sun_path, s.sock_path, strlen(s.sock_path) + 1u);

        unlink(s.sock_path);
        s.listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (s.listen_fd < 0) {
            perror("[server] socket");
            return 1;
        }
        if (bind(s.listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
            perror("[server] bind");
            close(s.listen_fd);
            return 1;
        }
        chmod(s.sock_path, 0600);
        if (listen(s.listen_fd, 8) != 0) {
            perror("[server] listen");
            close(s.listen_fd);
            unlink(s.sock_path);
            return 1;
        }
        int fl = fcntl(s.listen_fd, F_GETFL, 0);
        if (fl >= 0) fcntl(s.listen_fd, F_SETFL, fl | O_NONBLOCK);

        fprintf(stderr, "[server] Listening on unix://%s (vocab=%u max_seq=%u tokenizer=%s)\n",
                s.sock_path, pr_model_vocab_size(s.m), pr_model_max_seq(s.m),
                s.tok ? "yes" : "no");
    }

    while (!s.shutdown_req && !g_stop_server) {
        /* First drain any complete buffered lines before sleeping in poll() */
        bool processed_any = false;
        for (int i = 0; i < PR_MAX_CLIENTS && !s.shutdown_req && !g_stop_server; i++) {
            Client *c = &s.clients[i];
            const char *lp = NULL;
            size_t llen = 0;
            while (c->active && !s.shutdown_req && !g_stop_server && client_peek_line(c, &lp, &llen)) {
                char *copy = malloc(llen + 1u);
                if (!copy) { client_close(&s, c); break; }
                memcpy(copy, lp, llen);
                copy[llen] = '\0';
                client_consume_line(c, llen);
                dispatch_line(&s, c, copy, llen);
                free(copy);
                processed_any = true;
            }
        }
        if (processed_any) continue;
        if (s.is_stdio && !s.clients[0].active) break;

        struct pollfd pfds[1 + PR_MAX_CLIENTS];
        int map[1 + PR_MAX_CLIENTS];
        nfds_t nfds = 0;
        if (s.listen_fd >= 0) {
            pfds[nfds].fd = s.listen_fd;
            pfds[nfds].events = POLLIN;
            map[nfds++] = -1;
        }
        for (int i = 0; i < PR_MAX_CLIENTS; i++) {
            if (s.clients[i].active) {
                pfds[nfds].fd = s.clients[i].rfd;
                pfds[nfds].events = POLLIN;
                map[nfds++] = i;
            }
        }
        if (nfds == 0) break;

        int rc = poll(pfds, nfds, 250);
        if (rc <= 0) continue;

        for (nfds_t k = 0; k < nfds; k++) {
            if (pfds[k].revents == 0) continue;
            if (map[k] < 0) {
                if (pfds[k].revents & POLLIN) accept_new_client(&s);
            } else {
                Client *c = &s.clients[map[k]];
                if (c->active && (pfds[k].revents & (POLLIN | POLLHUP | POLLERR))) {
                    (void)client_read_some(&s, c);
                }
            }
        }
    }

    for (int i = 0; i < PR_MAX_CLIENTS; i++) {
        client_close(&s, &s.clients[i]);
    }
    if (s.listen_fd >= 0) close(s.listen_fd);
    if (!s.is_stdio && s.sock_path[0] != '\0') unlink(s.sock_path);
    free(s.hist);
    return 0;
}
