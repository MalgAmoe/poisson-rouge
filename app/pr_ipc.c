#define _DARWIN_C_SOURCE 1

#include "pr_ipc.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

/* Native Mistral v15 Tekken special token IDs */
#define TOK_BOS                1u
#define TOK_EOS                2u
#define TOK_INST               3u
#define TOK_INST_END           4u
#define TOK_TOOLS              5u
#define TOK_TOOLS_END          6u
#define TOK_TOOL_RES           7u
#define TOK_TOOL_RES_END       8u
#define TOK_TOOL_CALLS         9u
#define TOK_SYS                17u
#define TOK_SYS_END            18u
#define TOK_MODEL_SETTINGS     36u
#define TOK_MODEL_SETTINGS_END 37u

#define PR_WARN_CTX_PCT        70u
#define PR_COMPACT_SOFT_PCT    80u
#define PR_MAX_AGENT_STEPS     100

/* ---------- Growable String ---------- */

void pr_str_append(PrStr *s, const char *data, size_t len) {
    if (!data || len == 0) return;
    if (s->len + len + 1 > s->cap) {
        size_t ncap = s->cap ? s->cap * 2 : 512;
        while (ncap < s->len + len + 1) ncap *= 2;
        char *nb = realloc(s->data, ncap);
        if (!nb) return;
        s->data = nb;
        s->cap = ncap;
    }
    memcpy(s->data + s->len, data, len);
    s->len += len;
    s->data[s->len] = '\0';
}

void pr_str_clear(PrStr *s) {
    s->len = 0;
    if (s->data) s->data[0] = '\0';
}

void pr_str_free(PrStr *s) {
    free(s->data);
    s->data = NULL;
    s->len = 0;
    s->cap = 0;
}

static void turn_free(PrTurn *t) {
    pr_str_free(&t->text);
    pr_str_free(&t->think);
    pr_str_free(&t->streaming_tools);
    for (int i = 0; i < t->n_tool_execs; i++) {
        pr_str_free(&t->tool_execs[i].args_preview);
        pr_str_free(&t->tool_execs[i].preview);
    }
    free(t->tool_execs);
    for (int i = 0; i < t->n_trace; i++) {
        pr_str_free(&t->trace[i].text);
    }
    free(t->trace);
    memset(t, 0, sizeof(*t));
}

static PrToolExec *turn_add_tool_exec(PrTurn *t) {
    if (t->n_tool_execs >= PR_MAX_TURN_TOOLS) return NULL;
    if (t->n_tool_execs >= t->cap_tool_execs) {
        int ncap = t->cap_tool_execs ? t->cap_tool_execs * 2 : 8;
        PrToolExec *ne = realloc(t->tool_execs, (size_t)ncap * sizeof(PrToolExec));
        if (!ne) return NULL;
        t->tool_execs = ne;
        t->cap_tool_execs = ncap;
    }
    PrToolExec *e = &t->tool_execs[t->n_tool_execs++];
    memset(e, 0, sizeof(*e));
    return e;
}

static PrTraceItem *turn_add_trace_item(PrTurn *t, PrTraceKind kind, int step) {
    if (t->n_trace >= 256) return NULL;
    if (t->n_trace >= t->cap_trace) {
        int ncap = t->cap_trace ? t->cap_trace * 2 : 16;
        PrTraceItem *ni = realloc(t->trace, (size_t)ncap * sizeof(PrTraceItem));
        if (!ni) return NULL;
        t->trace = ni;
        t->cap_trace = ncap;
    }
    PrTraceItem *it = &t->trace[t->n_trace++];
    memset(it, 0, sizeof(*it));
    it->kind = kind;
    it->step = step > 0 ? step : 1;
    it->tool_idx = -1;
    it->expanded = (kind == PR_TRACE_THINK);
    return it;
}

static void format_compact_args(const char *raw, size_t len, PrStr *out) {
    pr_str_clear(out);
    if (!raw || len == 0) return;
    size_t lim = len < 220 ? len : 220;
    char prev = 0;
    for (size_t i = 0; i < lim; i++) {
        char c = raw[i];
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        if (c == ' ' && prev == ' ') continue;
        pr_str_append(out, &c, 1);
        prev = c;
    }
    if (len > lim) pr_str_append(out, "...", 3);
}

/* ---------- Minimal JSON Helpers for NDJSON ---------- */

static size_t ipc_utf8_seq_len(const unsigned char *s, size_t rem) {
    unsigned char c0 = s[0];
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

/* JSON string escaper that also replaces invalid UTF-8 bytes with U+FFFD so the engine
 * tokenizer never rejects Latin-1/binary bytes from files or tool outputs. */
static void json_append_escaped(PrStr *out, const char *s, size_t len) {
    static const char UTF8_REPL[3] = { (char)0xEF, (char)0xBF, (char)0xBD };
    const unsigned char *u = (const unsigned char *)s;
    pr_str_append(out, "\"", 1);
    size_t i = 0;
    while (i < len) {
        unsigned char c = u[i];
        if (c < 0x80u) {
            char esc[8];
            if (c == '"')       pr_str_append(out, "\\\"", 2);
            else if (c == '\\') pr_str_append(out, "\\\\", 2);
            else if (c == '\n') pr_str_append(out, "\\n", 2);
            else if (c == '\r') pr_str_append(out, "\\r", 2);
            else if (c == '\t') pr_str_append(out, "\\t", 2);
            else if (c < 0x20u) {
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                pr_str_append(out, esc, 6);
            } else {
                pr_str_append(out, (const char *)&c, 1);
            }
            i++;
        } else {
            size_t sl = ipc_utf8_seq_len(u + i, len - i);
            if (sl > 0u) {
                pr_str_append(out, s + i, sl);
                i += sl;
            } else {
                pr_str_append(out, UTF8_REPL, 3);
                i++;
            }
        }
    }
    pr_str_append(out, "\"", 1);
}

static const char *json_find_key(const char *json, const char *key) {
    char pat[64];
    int plen = snprintf(pat, sizeof(pat), "\"%s\":", key);
    if (plen <= 0) return NULL;
    const char *p = json;
    bool in_str = false;
    while (*p) {
        if (*p == '"' && (p == json || p[-1] != '\\')) {
            if (!in_str && strncmp(p, pat, (size_t)plen) == 0) {
                const char *v = p + plen;
                while (*v == ' ' || *v == '\t') v++;
                return v;
            }
            in_str = !in_str;
        }
        p++;
    }
    return NULL;
}

static bool json_get_double(const char *json, const char *key, double *out) {
    const char *v = json_find_key(json, key);
    if (!v) return false;
    char *end = NULL;
    double d = strtod(v, &end);
    if (end == v) return false;
    *out = d;
    return true;
}

static bool json_get_u32(const char *json, const char *key, uint32_t *out) {
    double d = 0.0;
    if (!json_get_double(json, key, &d)) return false;
    *out = (d >= 0.0) ? (uint32_t)d : 0u;
    return true;
}

static bool json_get_str(const char *json, const char *key, PrStr *out) {
    const char *v = json_find_key(json, key);
    if (!v || *v != '"') return false;
    v++;
    pr_str_clear(out);
    while (*v && *v != '"') {
        if (*v == '\\' && v[1]) {
            v++;
            char ch = *v++;
            if (ch == 'n')      pr_str_append(out, "\n", 1);
            else if (ch == 'r') pr_str_append(out, "\r", 1);
            else if (ch == 't') pr_str_append(out, "\t", 1);
            else if (ch == '"') pr_str_append(out, "\"", 1);
            else if (ch == '\\') pr_str_append(out, "\\", 1);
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
                    pr_str_append(out, u8, 1);
                } else if (code < 0x800u) {
                    u8[0] = (char)(0xC0u | (code >> 6));
                    u8[1] = (char)(0x80u | (code & 0x3Fu));
                    pr_str_append(out, u8, 2);
                } else if (code < 0x10000u) {
                    u8[0] = (char)(0xE0u | (code >> 12));
                    u8[1] = (char)(0x80u | ((code >> 6) & 0x3Fu));
                    u8[2] = (char)(0x80u | (code & 0x3Fu));
                    pr_str_append(out, u8, 3);
                } else {
                    u8[0] = (char)(0xF0u | (code >> 18));
                    u8[1] = (char)(0x80u | ((code >> 12) & 0x3Fu));
                    u8[2] = (char)(0x80u | ((code >> 6) & 0x3Fu));
                    u8[3] = (char)(0x80u | (code & 0x3Fu));
                    pr_str_append(out, u8, 4);
                }
            } else {
                pr_str_append(out, &ch, 1);
            }
        } else {
            const char *run = v;
            while (*v && *v != '"' && *v != '\\') v++;
            pr_str_append(out, run, (size_t)(v - run));
        }
    }
    return true;
}

static bool send_raw_line(PrIpc *ipc, const char *line, size_t len) {
    if (ipc->sock_fd < 0) return false;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(ipc->sock_fd, line + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static void push_spark(float arr[PR_SPARK_LEN], int *count, float v) {
    if (*count < PR_SPARK_LEN) {
        arr[(*count)++] = v;
    } else {
        memmove(arr, arr + 1, (PR_SPARK_LEN - 1) * sizeof(float));
        arr[PR_SPARK_LEN - 1] = v;
    }
}

/* ---------- Token ID Dynamic Array ---------- */

typedef struct {
    uint32_t *data;
    size_t    len;
    size_t    cap;
} TokVec;

static void tokvec_push(TokVec *v, uint32_t id) {
    if (v->len + 1 > v->cap) {
        size_t ncap = v->cap ? v->cap * 2 : 256;
        uint32_t *nd = realloc(v->data, ncap * sizeof(uint32_t));
        if (!nd) return;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = id;
}

static void tokvec_free(TokVec *v) {
    free(v->data);
    v->data = NULL;
    v->len = v->cap = 0;
}

/* ---------- Browser Approval & Cancel Callbacks ---------- */

static bool ipc_is_cancelled_cb(void *ud) {
    PrIpc *ipc = (PrIpc *)ud;
    pthread_mutex_lock(&ipc->mu);
    bool c = ipc->cancel_requested || (ipc->sock_fd < 0);
    pthread_mutex_unlock(&ipc->mu);
    return c;
}

/* ---------- Synchronous RPC Helper (called ONLY from Agent Worker Thread) ---------- */

static bool ipc_rpc_call(PrIpc *ipc, const char *cmd_line, size_t cmd_len,
                         const char *expect_ev, const char *expect_op, PrStr *out_line) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd < 0) {
        pthread_mutex_unlock(&ipc->mu);
        return false;
    }
    ipc->rpc_waiting = true;
    ipc->rpc_done = false;
    ipc->rpc_ok = false;
    snprintf(ipc->rpc_expect_ev, sizeof(ipc->rpc_expect_ev), "%s", expect_ev ? expect_ev : "");
    snprintf(ipc->rpc_expect_op, sizeof(ipc->rpc_expect_op), "%s", expect_op ? expect_op : "");
    pr_str_clear(&ipc->rpc_last_line);

    bool sent = send_raw_line(ipc, cmd_line, cmd_len);
    if (!sent) {
        ipc->rpc_waiting = false;
        pthread_mutex_unlock(&ipc->mu);
        return false;
    }

    while (!ipc->rpc_done && ipc->sock_fd >= 0) {
        pthread_cond_wait(&ipc->rpc_cv, &ipc->mu);
    }
    bool ok = ipc->rpc_done && ipc->rpc_ok;
    if (out_line && ipc->rpc_last_line.data) {
        pr_str_clear(out_line);
        pr_str_append(out_line, ipc->rpc_last_line.data, ipc->rpc_last_line.len);
    }
    ipc->rpc_waiting = false;
    pthread_mutex_unlock(&ipc->mu);
    return ok;
}

static bool rpc_tokenize(PrIpc *ipc, const char *text, size_t text_len, TokVec *out_ids) {
    if (!text || text_len == 0) return true;
    PrStr cmd = {0};
    pr_str_append(&cmd, "{\"op\":\"tokenize\",\"text\":", 24);
    json_append_escaped(&cmd, text, text_len);
    pr_str_append(&cmd, "}\n", 2);

    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd.data, cmd.len, "ok", "tokenize", &resp);
    pr_str_free(&cmd);
    if (!ok || !resp.data) { pr_str_free(&resp); return false; }

    const char *arr = json_find_key(resp.data, "ids");
    if (!arr || *arr != '[') { pr_str_free(&resp); return false; }
    arr++;
    while (*arr && *arr != ']') {
        while (*arr == ' ' || *arr == ',') arr++;
        if (*arr == ']' || !*arr) break;
        char *end = NULL;
        unsigned long v = strtoul(arr, &end, 10);
        if (end == arr) break;
        tokvec_push(out_ids, (uint32_t)v);
        arr = end;
    }
    pr_str_free(&resp);
    return true;
}

static void mark_kv_lost_locked(PrIpc *ipc, const char *msg) {
    ipc->base_initialized = false;
    ipc->kv_needs_sync = true;
    ipc->pending_restore_ckpt[0] = '\0';
    pr_tools_clear_pin_mounts(&ipc->tools);
    pr_tools_clear_memory_mounts(&ipc->tools, false);
    if (msg && msg[0]) snprintf(ipc->status_msg, sizeof(ipc->status_msg), "%s", msg);
}

/* Stop during an append: the engine answers ok, but only part of the text went in */
static bool resp_is_partial(const PrStr *resp) {
    return resp->data && strstr(resp->data, "\"cancelled\":true") != NULL;
}

static bool rpc_append_ids(PrIpc *ipc, const uint32_t *ids, size_t n_ids, bool reset) {
    PrStr cmd = {0};
    pr_str_append(&cmd, "{\"op\":\"append\"", 14);
    if (reset) pr_str_append(&cmd, ",\"reset\":true", 13);
    pr_str_append(&cmd, ",\"ids\":[", 8);
    char nb[16];
    for (size_t i = 0; i < n_ids; i++) {
        if (i > 0) pr_str_append(&cmd, ",", 1);
        int l = snprintf(nb, sizeof(nb), "%u", ids[i]);
        pr_str_append(&cmd, nb, (size_t)l);
    }
    pr_str_append(&cmd, "]}\n", 3);

    pthread_mutex_lock(&ipc->mu);
    ipc->state = PR_CONN_PREFILLING;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd.data, cmd.len, "ok", "append", &resp);
    pr_str_free(&cmd);
    bool rejected = resp.data && strstr(resp.data, "\"context_overflow\"") != NULL;
    bool partial = resp_is_partial(&resp);
    pr_str_free(&resp);
    if (partial) ok = false;
    if (!ok && !rejected) {
        pthread_mutex_lock(&ipc->mu);
        mark_kv_lost_locked(ipc, partial ? "Stopped while reading — context will resync"
                                         : "Engine error during prefill — context will resync");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
    }
    return ok;
}

static bool rpc_generate_ex(PrIpc *ipc, uint32_t max_toks, uint32_t think_budget,
                            float temp, bool gc_think, uint32_t extra_stop_id) {
    char cmd[320];
    int n;
    if (extra_stop_id > 0) {
        n = snprintf(cmd, sizeof(cmd),
                     "{\"op\":\"generate\",\"max_tokens\":%u,\"temp\":%.3f,\"think_budget\":%u,"
                     "\"gc_think\":%s,\"stop_ids\":[%u]}\n",
                     max_toks, (double)temp, think_budget, gc_think ? "true" : "false", extra_stop_id);
    } else {
        n = snprintf(cmd, sizeof(cmd),
                     "{\"op\":\"generate\",\"max_tokens\":%u,\"temp\":%.3f,\"think_budget\":%u,\"gc_think\":%s}\n",
                     max_toks, (double)temp, think_budget, gc_think ? "true" : "false");
    }
    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd, (size_t)n, "done", NULL, &resp);
    pr_str_free(&resp);
    return ok;
}

static bool rpc_generate(PrIpc *ipc, uint32_t max_toks, uint32_t think_budget, float temp, bool gc_think) {
    return rpc_generate_ex(ipc, max_toks, think_budget, temp, gc_think, 0u);
}

static bool rpc_kv_evict(PrIpc *ipc, uint32_t start, uint32_t end, uint32_t *out_evicted) {
    if (end <= start) return true;
    char cmd[128];
    int n = snprintf(cmd, sizeof(cmd), "{\"op\":\"kv_evict\",\"start\":%u,\"end\":%u}\n", start, end);
    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd, (size_t)n, "ok", "kv_evict", &resp);
    if (ok && out_evicted && resp.data) {
        uint32_t ev = 0;
        if (json_get_u32(resp.data, "evicted", &ev)) *out_evicted = ev;
    }
    pr_str_free(&resp);
    return ok;
}

static bool rpc_kv_save(PrIpc *ipc, uint32_t start, uint32_t end, const char *path) {
    if (end <= start || !path || !path[0]) return false;
    PrStr cmd = {0};
    char hdr[96];
    int hn = snprintf(hdr, sizeof(hdr), "{\"op\":\"kv_save\",\"start\":%u,\"end\":%u,\"path\":", start, end);
    pr_str_append(&cmd, hdr, (size_t)hn);
    json_append_escaped(&cmd, path, strlen(path));
    pr_str_append(&cmd, "}\n", 2);
    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd.data, cmd.len, "ok", "kv_save", &resp);
    pr_str_free(&cmd);
    pr_str_free(&resp);
    return ok;
}

static bool rpc_kv_mount(PrIpc *ipc, const char *path, uint32_t *out_mounted) {
    if (!path || !path[0]) return false;
    PrStr cmd = {0};
    pr_str_append(&cmd, "{\"op\":\"kv_mount\",\"path\":", 24);
    json_append_escaped(&cmd, path, strlen(path));
    pr_str_append(&cmd, "}\n", 2);
    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd.data, cmd.len, "ok", "kv_mount", &resp);
    if (ok && out_mounted && resp.data) {
        uint32_t m = 0;
        if (json_get_u32(resp.data, "mounted", &m)) *out_mounted = m;
    }
    pr_str_free(&cmd);
    pr_str_free(&resp);
    return ok;
}

static bool rpc_checkpoint(PrIpc *ipc, const char *path);
static bool rpc_restore(PrIpc *ipc, const char *path);

static void prune_old_prkvs(const char *kv_dir, const char *prefix, const char *keep_path) {
    DIR *d = opendir(kv_dir);
    if (!d) return;
    size_t plen = strlen(prefix);
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, prefix, plen) == 0) {
            char full[768];
            snprintf(full, sizeof(full), "%s/%s", kv_dir, de->d_name);
            if (!keep_path || strcmp(full, keep_path) != 0) unlink(full);
        }
    }
    closedir(d);
}

/* Build or reuse a bare-BOS .prkv cartridge for pinned reference file `idx`.
 * Filename encodes (sha12(rel_path), mtime_sec, size) so edits auto-refresh cleanly. */
static bool ensure_pin_prkv_encoded(PrIpc *ipc, int idx) {
    char rel[512], abs_p[1024], kv_dir[512], scratch_dir[512];
    pthread_mutex_lock(&ipc->mu);
    if (idx < 0 || idx >= ipc->tools.n_pins) { pthread_mutex_unlock(&ipc->mu); return false; }
    snprintf(rel, sizeof(rel), "%s", ipc->tools.pins[idx].rel_path);
    snprintf(abs_p, sizeof(abs_p), "%s", ipc->tools.pins[idx].abs_path);
    snprintf(kv_dir, sizeof(kv_dir), "%s", ipc->tools.kv_dir);
    snprintf(scratch_dir, sizeof(scratch_dir), "%s", ipc->tools.scratch_dir);
    pthread_mutex_unlock(&ipc->mu);

    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISREG(st.st_mode)) return false;

    char hex[65];
    pr_sha256_hex(rel, strlen(rel), hex);
    char prefix[32], prkv_path[640];
    snprintf(prefix, sizeof(prefix), "pin_%.12s_", hex);
    snprintf(prkv_path, sizeof(prkv_path), "%s/%s%lld_%zu.prkv",
             kv_dir, prefix, (long long)st.st_mtimespec.tv_sec, (size_t)st.st_size);

    pthread_mutex_lock(&ipc->mu);
    if (idx < ipc->tools.n_pins && strcmp(ipc->tools.pins[idx].rel_path, rel) == 0) {
        snprintf(ipc->tools.pins[idx].prkv_path, sizeof(ipc->tools.pins[idx].prkv_path), "%s", prkv_path);
        ipc->tools.pins[idx].mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
        ipc->tools.pins[idx].mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
        ipc->tools.pins[idx].size       = (size_t)st.st_size;
    }
    pthread_mutex_unlock(&ipc->mu);

    if (access(prkv_path, R_OK) == 0) return true;

    size_t flen = 0;
    char *txt = pr_tools_load_file_text(&ipc->tools, abs_p, PR_PIN_MAX_BYTES, &flen);
    if (!txt || flen == 0) { free(txt); return false; }

    PrBuf doc = {0};
    pr_buf_printf(&doc, "[Reference file: %s]\n", rel);
    pr_buf_append(&doc, txt, flen);
    pr_buf_printf(&doc, "\n[End of %s]\n", rel);
    free(txt);

    TokVec ids = {0};
    tokvec_push(&ids, TOK_BOS);
    bool tok_ok = rpc_tokenize(ipc, doc.data, doc.len, &ids);
    pr_buf_free(&doc);
    if (!tok_ok || ids.len < 2) { tokvec_free(&ids); return false; }

    pthread_mutex_lock(&ipc->mu);
    uint32_t live_pos = ipc->pos;
    uint32_t mseq = ipc->max_seq ? ipc->max_seq : 65536u;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Caching pinned ref %s (%zu tok)...", rel, ids.len - 1);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    if (ids.len + 256u >= mseq) { tokvec_free(&ids); return false; }

    /* Snapshot live KV if non-empty, bare-BOS encode into .prkv, then restore live KV cleanly */
    char tmp_ckpt[640] = {0};
    bool saved_live = false;
    if (live_pos > 0 && scratch_dir[0]) {
        snprintf(tmp_ckpt, sizeof(tmp_ckpt), "%s/pin_encode_tmp.prckpt", scratch_dir);
        saved_live = rpc_checkpoint(ipc, tmp_ckpt);
        if (!saved_live) { tokvec_free(&ids); return false; }
    }

    bool ok = rpc_append_ids(ipc, ids.data, ids.len, true);
    tokvec_free(&ids);
    if (ok) {
        pthread_mutex_lock(&ipc->mu);
        uint32_t end_pos = ipc->pos;
        pthread_mutex_unlock(&ipc->mu);
        if (end_pos > 1u) {
            ok = rpc_kv_save(ipc, 1u, end_pos, prkv_path);
            if (ok) prune_old_prkvs(kv_dir, prefix, prkv_path);
        } else {
            ok = false;
        }
    }

    if (saved_live) {
        bool restored = rpc_restore(ipc, tmp_ckpt);
        unlink(tmp_ckpt);
        if (!restored) {
            pthread_mutex_lock(&ipc->mu);
            ipc->base_initialized = false;
            ipc->kv_needs_sync = true;
            ipc->pending_restore_ckpt[0] = '\0';
            pr_tools_clear_pin_mounts(&ipc->tools);
            pr_tools_clear_memory_mounts(&ipc->tools, false);
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Warning: live KV restore failed after caching pin — resyncing context");
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);
            return false;
        }
    }
    return ok;
}

/* Build or reuse a bare-BOS .prkv cartridge for mounted workspace memory `idx`.
 * Filename encodes (sha12(slug), mtime_sec, size) so edits auto-refresh cleanly. */
static bool ensure_memory_prkv_encoded(PrIpc *ipc, int idx) {
    char slug[96], abs_p[640], kv_dir[512], scratch_dir[512];
    pthread_mutex_lock(&ipc->mu);
    if (idx < 0 || idx >= ipc->tools.n_mounted_memories) { pthread_mutex_unlock(&ipc->mu); return false; }
    snprintf(slug, sizeof(slug), "%s", ipc->tools.mounted_memories[idx].slug);
    snprintf(abs_p, sizeof(abs_p), "%s", ipc->tools.mounted_memories[idx].abs_path);
    snprintf(kv_dir, sizeof(kv_dir), "%s", ipc->tools.kv_dir);
    snprintf(scratch_dir, sizeof(scratch_dir), "%s", ipc->tools.scratch_dir);
    pthread_mutex_unlock(&ipc->mu);

    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISREG(st.st_mode)) return false;

    char hex[65];
    pr_sha256_hex(slug, strlen(slug), hex);
    char prefix[32], prkv_path[640];
    snprintf(prefix, sizeof(prefix), "note_%.12s_", hex);
    snprintf(prkv_path, sizeof(prkv_path), "%s/%s%lld_%zu.prkv",
             kv_dir, prefix, (long long)st.st_mtimespec.tv_sec, (size_t)st.st_size);

    pthread_mutex_lock(&ipc->mu);
    if (idx < ipc->tools.n_mounted_memories && strcmp(ipc->tools.mounted_memories[idx].slug, slug) == 0) {
        snprintf(ipc->tools.mounted_memories[idx].prkv_path,
                 sizeof(ipc->tools.mounted_memories[idx].prkv_path), "%s", prkv_path);
        ipc->tools.mounted_memories[idx].mtime_sec  = (int64_t)st.st_mtimespec.tv_sec;
        ipc->tools.mounted_memories[idx].mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
        ipc->tools.mounted_memories[idx].size       = (size_t)st.st_size;
    }
    pthread_mutex_unlock(&ipc->mu);

    if (access(prkv_path, R_OK) == 0) return true;

    size_t flen = 0;
    char *txt = pr_tools_load_file_text(&ipc->tools, abs_p, PR_MEMORY_MAX_BYTES, &flen);
    if (!txt || flen == 0) { free(txt); return false; }

    PrBuf doc = {0};
    pr_buf_printf(&doc, "[Memory: %s]\n", slug);
    pr_buf_append(&doc, txt, flen);
    pr_buf_printf(&doc, "\n[End of memory: %s]\n", slug);
    free(txt);

    TokVec ids = {0};
    tokvec_push(&ids, TOK_BOS);
    bool tok_ok = rpc_tokenize(ipc, doc.data, doc.len, &ids);
    pr_buf_free(&doc);
    if (!tok_ok || ids.len < 2) { tokvec_free(&ids); return false; }

    pthread_mutex_lock(&ipc->mu);
    uint32_t live_pos = ipc->pos;
    uint32_t mseq = ipc->max_seq ? ipc->max_seq : 65536u;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Caching memory '%s' (%zu tok)...", slug, ids.len - 1);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    if (ids.len + 256u >= mseq) { tokvec_free(&ids); return false; }

    char tmp_ckpt[640] = {0};
    bool saved_live = false;
    if (live_pos > 0 && scratch_dir[0]) {
        snprintf(tmp_ckpt, sizeof(tmp_ckpt), "%s/memory_encode_tmp.prckpt", scratch_dir);
        saved_live = rpc_checkpoint(ipc, tmp_ckpt);
        if (!saved_live) { tokvec_free(&ids); return false; }
    }

    bool ok = rpc_append_ids(ipc, ids.data, ids.len, true);
    tokvec_free(&ids);
    if (ok) {
        pthread_mutex_lock(&ipc->mu);
        uint32_t end_pos = ipc->pos;
        pthread_mutex_unlock(&ipc->mu);
        if (end_pos > 1u) {
            ok = rpc_kv_save(ipc, 1u, end_pos, prkv_path);
            if (ok) prune_old_prkvs(kv_dir, prefix, prkv_path);
        } else {
            ok = false;
        }
    }

    if (saved_live) {
        bool restored = rpc_restore(ipc, tmp_ckpt);
        unlink(tmp_ckpt);
        if (!restored) {
            pthread_mutex_lock(&ipc->mu);
            ipc->base_initialized = false;
            ipc->kv_needs_sync = true;
            ipc->pending_restore_ckpt[0] = '\0';
            pr_tools_clear_pin_mounts(&ipc->tools);
            pr_tools_clear_memory_mounts(&ipc->tools, false);
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Warning: live KV restore failed after caching memory — resyncing context");
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);
            return false;
        }
    }
    return ok;
}

static void shift_kv_slots_after_evict(PrIpc *ipc, uint32_t ev_start, uint32_t evicted) {
    for (int i = 0; i < ipc->tools.n_pins; i++) {
        PrPinnedFile *pf = &ipc->tools.pins[i];
        if (pf->mounted && pf->kv_start >= ev_start) {
            pf->kv_start = (pf->kv_start >= evicted) ? (pf->kv_start - evicted) : 0;
            pf->kv_end   = (pf->kv_end >= evicted)   ? (pf->kv_end - evicted)   : 0;
        }
    }
    for (int i = 0; i < ipc->tools.n_mounted_memories; i++) {
        PrMountedMemory *mm = &ipc->tools.mounted_memories[i];
        if (mm->mounted && mm->kv_start >= ev_start) {
            mm->kv_start = (mm->kv_start >= evicted) ? (mm->kv_start - evicted) : 0;
            mm->kv_end   = (mm->kv_end >= evicted)   ? (mm->kv_end - evicted)   : 0;
        }
    }
    for (int i = 0; i < ipc->tools.n_pending_unmounts; i++) {
        if (ipc->tools.pending_unmount_start[i] >= ev_start) {
            ipc->tools.pending_unmount_start[i] = (ipc->tools.pending_unmount_start[i] >= evicted)
                ? (ipc->tools.pending_unmount_start[i] - evicted) : 0;
            ipc->tools.pending_unmount_end[i] = (ipc->tools.pending_unmount_end[i] >= evicted)
                ? (ipc->tools.pending_unmount_end[i] - evicted) : 0;
        }
    }
    if (ipc->has_pending_gc && ipc->pending_gc_start >= ev_start) {
        ipc->pending_gc_start = (ipc->pending_gc_start >= evicted) ? (ipc->pending_gc_start - evicted) : 0;
        ipc->pending_gc_end   = (ipc->pending_gc_end >= evicted)   ? (ipc->pending_gc_end - evicted)   : 0;
    }
}

static void drain_pending_unmounts_kv(PrIpc *ipc) {
    for (;;) {
        uint32_t us = 0, ue = 0;
        pthread_mutex_lock(&ipc->mu);
        if (ipc->tools.n_pending_unmounts > 0) {
            us = ipc->tools.pending_unmount_start[0];
            ue = ipc->tools.pending_unmount_end[0];
            for (int k = 0; k + 1 < ipc->tools.n_pending_unmounts; k++) {
                ipc->tools.pending_unmount_start[k] = ipc->tools.pending_unmount_start[k + 1];
                ipc->tools.pending_unmount_end[k]   = ipc->tools.pending_unmount_end[k + 1];
            }
            ipc->tools.n_pending_unmounts--;
        }
        uint32_t cur_pos = ipc->pos;
        pthread_mutex_unlock(&ipc->mu);
        if (ue <= us) break;
        if (ue <= cur_pos) {
            uint32_t ev = 0;
            if (rpc_kv_evict(ipc, us, ue, &ev) && ev > 0) {
                pthread_mutex_lock(&ipc->mu);
                shift_kv_slots_after_evict(ipc, us, ev);
                if (us < ipc->sys_tokens) {
                    ipc->sys_tokens = (ipc->sys_tokens >= ev) ? (ipc->sys_tokens - ev) : 0;
                }
                pthread_mutex_unlock(&ipc->mu);
            }
        }
    }
}

/* Sync all pinned reference files into live SparseMQA KV via ~15ms kv_mount / <1ms kv_evict. */
static void sync_pinned_files_kv(PrIpc *ipc, bool update_sys_tokens) {
    /* 1. Process deferred unmounts (user or tool called unpin_file / unload_memory) */
    drain_pending_unmounts_kv(ipc);

    /* 2. Detect any mounted pin whose file changed on disk and evict stale version */
    int n_pins = 0;
    pthread_mutex_lock(&ipc->mu);
    n_pins = ipc->tools.n_pins;
    pthread_mutex_unlock(&ipc->mu);

    for (int i = 0; i < n_pins; i++) {
        bool stale = false;
        uint32_t ms = 0, me = 0;
        pthread_mutex_lock(&ipc->mu);
        if (i < ipc->tools.n_pins && ipc->tools.pins[i].mounted) {
            struct stat st;
            if (stat(ipc->tools.pins[i].abs_path, &st) != 0 ||
                (int64_t)st.st_mtimespec.tv_sec != ipc->tools.pins[i].mtime_sec ||
                (size_t)st.st_size != ipc->tools.pins[i].size) {
                stale = true;
                ms = ipc->tools.pins[i].kv_start;
                me = ipc->tools.pins[i].kv_end;
                ipc->tools.pins[i].mounted = false;
                ipc->tools.pins[i].kv_start = 0;
                ipc->tools.pins[i].kv_end = 0;
            }
        }
        uint32_t cur_pos = ipc->pos;
        pthread_mutex_unlock(&ipc->mu);
        if (stale && me > ms && me <= cur_pos) {
            uint32_t ev = 0;
            if (rpc_kv_evict(ipc, ms, me, &ev) && ev > 0) {
                pthread_mutex_lock(&ipc->mu);
                shift_kv_slots_after_evict(ipc, ms, ev);
                if (ms < ipc->sys_tokens) {
                    ipc->sys_tokens = (ipc->sys_tokens >= ev) ? (ipc->sys_tokens - ev) : 0;
                }
                pthread_mutex_unlock(&ipc->mu);
            }
        }
    }

    /* 3. Mount every unmounted pinned reference file via .prkv (<= 65% of max_seq headroom) */
    for (int i = 0; i < n_pins; i++) {
        bool need_mount = false;
        uint32_t cur_pos = 0, mseq = 65536u;
        pthread_mutex_lock(&ipc->mu);
        if (i < ipc->tools.n_pins && !ipc->tools.pins[i].mounted) need_mount = true;
        cur_pos = ipc->pos;
        mseq = ipc->max_seq ? ipc->max_seq : 65536u;
        pthread_mutex_unlock(&ipc->mu);
        if (!need_mount) continue;
        if (cur_pos >= (mseq * 65u / 100u)) break;

        if (!ensure_pin_prkv_encoded(ipc, i)) continue;

        char prkv_p[640], rel[512];
        pthread_mutex_lock(&ipc->mu);
        if (i >= ipc->tools.n_pins) { pthread_mutex_unlock(&ipc->mu); break; }
        snprintf(prkv_p, sizeof(prkv_p), "%s", ipc->tools.pins[i].prkv_path);
        snprintf(rel, sizeof(rel), "%s", ipc->tools.pins[i].rel_path);
        uint32_t s_pos = ipc->pos;
        pthread_mutex_unlock(&ipc->mu);

        uint32_t mounted = 0;
        if (rpc_kv_mount(ipc, prkv_p, &mounted) && mounted > 0) {
            pthread_mutex_lock(&ipc->mu);
            if (i < ipc->tools.n_pins && strcmp(ipc->tools.pins[i].rel_path, rel) == 0) {
                ipc->tools.pins[i].kv_start = s_pos;
                ipc->tools.pins[i].kv_end   = ipc->pos;
                ipc->tools.pins[i].tokens   = mounted;
                ipc->tools.pins[i].mounted  = true;
            }
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Mounted pinned %s (%u tok, .prkv)", rel, mounted);
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);
        }
    }

    pthread_mutex_lock(&ipc->mu);
    if (update_sys_tokens) ipc->sys_tokens = ipc->pos;
    ipc->tools.pins_dirty = false;
    pthread_mutex_unlock(&ipc->mu);
}

/* Sync on-demand workspace memories into live SparseMQA KV via ~15ms kv_mount / <1ms kv_evict. */
static void sync_mounted_memories_kv(PrIpc *ipc, bool update_sys_tokens) {
    /* 1. Drain any pending unmounts (unload_memory / unpin_file) */
    drain_pending_unmounts_kv(ipc);

    /* 2. Detect any mounted memory whose .md file changed or was deleted on disk and evict stale KV */
    int n_mems = 0;
    pthread_mutex_lock(&ipc->mu);
    n_mems = ipc->tools.n_mounted_memories;
    pthread_mutex_unlock(&ipc->mu);

    for (int i = 0; i < n_mems; i++) {
        bool stale = false, deleted = false;
        uint32_t ms = 0, me = 0;
        pthread_mutex_lock(&ipc->mu);
        if (i < ipc->tools.n_mounted_memories && ipc->tools.mounted_memories[i].mounted) {
            struct stat st;
            if (stat(ipc->tools.mounted_memories[i].abs_path, &st) != 0 || !S_ISREG(st.st_mode)) {
                stale = true;
                deleted = true;
            } else if ((int64_t)st.st_mtimespec.tv_sec != ipc->tools.mounted_memories[i].mtime_sec ||
                       (size_t)st.st_size != ipc->tools.mounted_memories[i].size) {
                stale = true;
            }
            if (stale) {
                ms = ipc->tools.mounted_memories[i].kv_start;
                me = ipc->tools.mounted_memories[i].kv_end;
                ipc->tools.mounted_memories[i].mounted = false;
                ipc->tools.mounted_memories[i].kv_start = 0;
                ipc->tools.mounted_memories[i].kv_end = 0;
                if (deleted) {
                    for (int k = i; k + 1 < ipc->tools.n_mounted_memories; k++) {
                        ipc->tools.mounted_memories[k] = ipc->tools.mounted_memories[k + 1];
                    }
                    ipc->tools.n_mounted_memories--;
                    n_mems--;
                    i--;
                }
            }
        }
        uint32_t cur_pos = ipc->pos;
        pthread_mutex_unlock(&ipc->mu);
        if (stale && me > ms && me <= cur_pos) {
            uint32_t ev = 0;
            if (rpc_kv_evict(ipc, ms, me, &ev) && ev > 0) {
                pthread_mutex_lock(&ipc->mu);
                shift_kv_slots_after_evict(ipc, ms, ev);
                if (ms < ipc->sys_tokens) {
                    ipc->sys_tokens = (ipc->sys_tokens >= ev) ? (ipc->sys_tokens - ev) : 0;
                }
                pthread_mutex_unlock(&ipc->mu);
            }
        }
    }

    /* 3. Mount every unmounted active memory via .prkv (<= 75% of max_seq headroom) */
    pthread_mutex_lock(&ipc->mu);
    n_mems = ipc->tools.n_mounted_memories;
    pthread_mutex_unlock(&ipc->mu);

    for (int i = 0; i < n_mems; i++) {
        bool need_mount = false;
        uint32_t cur_pos = 0, mseq = 65536u;
        pthread_mutex_lock(&ipc->mu);
        if (i < ipc->tools.n_mounted_memories && !ipc->tools.mounted_memories[i].mounted) need_mount = true;
        cur_pos = ipc->pos;
        mseq = ipc->max_seq ? ipc->max_seq : 65536u;
        pthread_mutex_unlock(&ipc->mu);
        if (!need_mount) continue;
        if (cur_pos + 1024u >= mseq) break;

        if (!ensure_memory_prkv_encoded(ipc, i)) continue;

        char prkv_p[640], slug[96];
        pthread_mutex_lock(&ipc->mu);
        if (i >= ipc->tools.n_mounted_memories) { pthread_mutex_unlock(&ipc->mu); break; }
        snprintf(prkv_p, sizeof(prkv_p), "%s", ipc->tools.mounted_memories[i].prkv_path);
        snprintf(slug, sizeof(slug), "%s", ipc->tools.mounted_memories[i].slug);
        uint32_t s_pos = ipc->pos;
        pthread_mutex_unlock(&ipc->mu);

        uint32_t mounted = 0;
        if (rpc_kv_mount(ipc, prkv_p, &mounted) && mounted > 0) {
            pthread_mutex_lock(&ipc->mu);
            if (i < ipc->tools.n_mounted_memories && strcmp(ipc->tools.mounted_memories[i].slug, slug) == 0) {
                ipc->tools.mounted_memories[i].kv_start = s_pos;
                ipc->tools.mounted_memories[i].kv_end   = ipc->pos;
                ipc->tools.mounted_memories[i].tokens   = mounted;
                ipc->tools.mounted_memories[i].mounted  = true;
            }
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Loaded memory '%s' (%u tok, .prkv)", slug, mounted);
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);
        }
    }

    pthread_mutex_lock(&ipc->mu);
    if (update_sys_tokens) ipc->sys_tokens = ipc->pos;
    ipc->tools.memory_mounts_dirty = false;
    pthread_mutex_unlock(&ipc->mu);
}

static bool rpc_checkpoint(PrIpc *ipc, const char *path) {
    PrStr cmd = {0};
    pr_str_append(&cmd, "{\"op\":\"checkpoint\",\"path\":", 26);
    json_append_escaped(&cmd, path, strlen(path));
    pr_str_append(&cmd, "}\n", 2);
    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd.data, cmd.len, "ok", "checkpoint", &resp);
    pr_str_free(&cmd);
    pr_str_free(&resp);
    return ok;
}

static bool rpc_restore(PrIpc *ipc, const char *path) {
    PrStr cmd = {0};
    pr_str_append(&cmd, "{\"op\":\"restore\",\"path\":", 23);
    json_append_escaped(&cmd, path, strlen(path));
    pr_str_append(&cmd, "}\n", 2);
    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd.data, cmd.len, "ok", "restore", &resp);
    pr_str_free(&cmd);
    pr_str_free(&resp);
    return ok;
}

/* ---------- Base Context Init with Full GDN+MQA `.prckpt` Caching ---------- */

static bool rebuild_base_context(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    char eff[16];
    snprintf(eff, sizeof(eff), "%s", ipc->effort);
    bool use_tools = ipc->tools_enabled;
    pthread_mutex_unlock(&ipc->mu);

    PrBuf sys_p = {0}, tools_j = {0};
    pr_tools_build_system_prompt(&ipc->tools, &sys_p);
    if (use_tools) pr_tools_build_schema_json(&ipc->tools, &tools_j);

    /* Hash (system_prompt + effort + tools_json) for exact .prckpt cache key */
    PrBuf key_in = {0};
    pr_buf_append(&key_in, sys_p.data ? sys_p.data : "", sys_p.len);
    pr_buf_puts(&key_in, "\n");
    pr_buf_puts(&key_in, eff);
    pr_buf_puts(&key_in, "\n");
    pr_buf_append(&key_in, tools_j.data ? tools_j.data : "", tools_j.len);
    char hex[65];
    pr_sha256_hex(key_in.data ? key_in.data : "", key_in.len, hex);
    pr_buf_free(&key_in);

    char ckpt_path[640];
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/base_state.%.16s.prckpt", ipc->tools.kv_dir, hex);

    /* Fast path: restore full 40-GDN + 8-SparseMQA state in ~25 ms! */
    if (access(ckpt_path, R_OK) == 0) {
        if (rpc_restore(ipc, ckpt_path)) {
            pthread_mutex_lock(&ipc->mu);
            ipc->base_initialized = true;
            ipc->sys_tokens = ipc->pos;
            pr_tools_clear_pin_mounts(&ipc->tools);
            pr_tools_clear_memory_mounts(&ipc->tools, false);
            snprintf(ipc->base_ckpt_path, sizeof(ipc->base_ckpt_path), "%s", ckpt_path);
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Restored cached base state (%u tok, GDN+MQA)", ipc->pos);
            pthread_mutex_unlock(&ipc->mu);
            sync_pinned_files_kv(ipc, true);
            sync_mounted_memories_kv(ipc, true);
            pr_plat_wakeup(ipc->plat);
            pr_buf_free(&sys_p);
            pr_buf_free(&tools_j);
            return true;
        }
    }

    /* Full native prefill once: [BOS][SYS]...[SYS_END][MODEL_SETTINGS]...[TOOLS]... */
    TokVec ids = {0};
    tokvec_push(&ids, TOK_BOS);
    tokvec_push(&ids, TOK_SYS);
    if (!rpc_tokenize(ipc, sys_p.data, sys_p.len, &ids)) {
        tokvec_free(&ids); pr_buf_free(&sys_p); pr_buf_free(&tools_j);
        return false;
    }
    tokvec_push(&ids, TOK_SYS_END);

    if (eff[0]) {
        char ms[64];
        int ml = snprintf(ms, sizeof(ms), "{\"reasoning_effort\": \"%s\"}", eff);
        tokvec_push(&ids, TOK_MODEL_SETTINGS);
        if (!rpc_tokenize(ipc, ms, (size_t)ml, &ids)) {
            tokvec_free(&ids); pr_buf_free(&sys_p); pr_buf_free(&tools_j);
            return false;
        }
        tokvec_push(&ids, TOK_MODEL_SETTINGS_END);
    }

    if (use_tools && tools_j.len > 0) {
        tokvec_push(&ids, TOK_TOOLS);
        if (!rpc_tokenize(ipc, tools_j.data, tools_j.len, &ids)) {
            tokvec_free(&ids); pr_buf_free(&sys_p); pr_buf_free(&tools_j);
            return false;
        }
        tokvec_push(&ids, TOK_TOOLS_END);
    }

    pr_buf_free(&sys_p);
    pr_buf_free(&tools_j);

    bool ok = rpc_append_ids(ipc, ids.data, ids.len, true);
    tokvec_free(&ids);
    if (!ok) return false;

    if (rpc_checkpoint(ipc, ckpt_path)) {
        prune_old_prkvs(ipc->tools.kv_dir, "base_state.", ckpt_path);
    } else {
        fprintf(stderr, "[pr_ipc] warning: failed to save base_state cache checkpoint %s\n", ckpt_path);
    }

    pthread_mutex_lock(&ipc->mu);
    ipc->base_initialized = true;
    ipc->sys_tokens = ipc->pos;
    pr_tools_clear_pin_mounts(&ipc->tools);
    pr_tools_clear_memory_mounts(&ipc->tools, false);
    snprintf(ipc->base_ckpt_path, sizeof(ipc->base_ckpt_path), "%s", ckpt_path);
    pthread_mutex_unlock(&ipc->mu);
    sync_pinned_files_kv(ipc, true);
    sync_mounted_memories_kv(ipc, true);
    return true;
}

/* ---------- Event Handling (called on reader thread under mutex) ---------- */

static void handle_ndjson_line(PrIpc *ipc, const char *line) {
    PrStr ev = {0}, op = {0}, cls = {0}, s = {0}, msg = {0};
    if (!json_get_str(line, "ev", &ev) || !ev.data) goto cleanup;

    pthread_mutex_lock(&ipc->mu);

    if (strcmp(ev.data, "tok") == 0) {
        ipc->state = PR_CONN_STREAMING;
        /* No "id": leftover bytes of a cut-off character, not a token */
        int n_tok = json_find_key(line, "id") ? 1 : 0;
        json_get_str(line, "cls", &cls);
        json_get_str(line, "s", &s);
        bool is_special = (json_find_key(line, "special") != NULL);

        /* Real-time decode tok/s sampling every ~0.35s so sparklines animate live */
        double now = pr_plat_time_sec();
        if (ipc->stream_win_t0 <= 0.0) {
            ipc->stream_win_t0 = now;
            ipc->stream_win_toks = 0;
        }
        ipc->stream_win_toks += n_tok;
        double dt_win = now - ipc->stream_win_t0;
        if (dt_win >= 0.35 && ipc->stream_win_toks >= 2) {
            float live_ts = (float)((double)ipc->stream_win_toks / dt_win);
            if (live_ts > 0.1f && live_ts < 200.0f) {
                ipc->last_tok_s = live_ts;
                int c1 = ipc->spark_count;
                push_spark(ipc->spark_tok_s, &c1, live_ts);
                int c2 = ipc->spark_count;
                push_spark(ipc->spark_hit, &c2, ipc->last_hit_pct);
                ipc->spark_count = c1;
                snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                         "Streaming | %.1f tok/s | pos %u/%u", live_ts, ipc->pos, ipc->max_seq);
            }
            ipc->stream_win_t0 = now;
            ipc->stream_win_toks = 0;
        }

        if (ipc->compact_capturing) {
            /* Internal compaction capture: keep ONLY visible content tokens, ignore [THINK]/[TOOL_CALLS] */
            ipc->pos += (uint32_t)n_tok;
            if (!is_special && s.data && (!cls.data || strcmp(cls.data, "content") == 0)) {
                pr_str_append(&ipc->compact_buf, s.data, s.len);
            }
        } else if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
            PrTurn *t = &ipc->turns[ipc->n_turns - 1];
            t->generated += (uint32_t)n_tok;
            ipc->pos += (uint32_t)n_tok;
            if (cls.data && strcmp(cls.data, "think") == 0) {
                ipc->active_think_tokens += (uint32_t)n_tok;
                t->think_toks += (uint32_t)n_tok;
                if (t->active_think_idx < 0 || t->active_think_idx >= t->n_trace) {
                    PrTraceItem *ti = turn_add_trace_item(t, PR_TRACE_THINK, t->cur_step > 0 ? t->cur_step : 1);
                    if (ti) t->active_think_idx = t->n_trace - 1;
                    if (t->think.len > 0) pr_str_append(&t->think, "\n", 1);
                }
                if (t->active_think_idx >= 0 && t->active_think_idx < t->n_trace) {
                    t->trace[t->active_think_idx].tokens += (uint32_t)n_tok;
                    if (!is_special && s.data) {
                        pr_str_append(&t->trace[t->active_think_idx].text, s.data, s.len);
                    }
                }
                if (!is_special && s.data) pr_str_append(&t->think, s.data, s.len);
            } else if (cls.data && strcmp(cls.data, "tool") == 0) {
                if (s.data) pr_str_append(&t->streaming_tools, s.data, s.len);
            } else {
                if (!is_special && s.data && s.len > 0) {
                    if (t->need_step_sep && t->text.len > 0) {
                        if (t->text.data[t->text.len - 1] != '\n') pr_str_append(&t->text, "\n\n", 2);
                        else if (t->text.len < 2 || t->text.data[t->text.len - 2] != '\n') pr_str_append(&t->text, "\n", 1);
                        t->need_step_sep = false;
                    }
                    pr_str_append(&t->text, s.data, s.len);
                }
            }
        }
    } else if (strcmp(ev.data, "done") == 0) {
        ipc->stream_win_t0 = 0.0;
        ipc->stream_win_toks = 0;
        if (!ipc->agent_busy) ipc->state = PR_CONN_READY;
        uint32_t pos = 0, gen = 0, th_toks = 0, th_gc = 0, hits = 0, misses = 0, sp_acc = 0, sp_prop = 0;
        double tok_s = 0.0, phys = 0.0, press = 0.0;
        if (json_get_u32(line, "pos", &pos)) ipc->pos = pos;
        json_get_u32(line, "generated", &gen);
        json_get_u32(line, "think_toks", &th_toks);
        if (json_get_u32(line, "think_gc_evicted", &th_gc)) {
            ipc->total_think_gc += th_gc;
            ipc->active_think_tokens = 0;
        }
        json_get_double(line, "tok_s", &tok_s);
        json_get_u32(line, "hits", &hits);
        json_get_u32(line, "misses", &misses);
        json_get_u32(line, "spec_accepted", &sp_acc);
        json_get_u32(line, "spec_proposed", &sp_prop);
        if (json_get_double(line, "phys_mib", &phys)) ipc->phys_mib = (float)phys;
        if (json_get_double(line, "pressure", &press)) ipc->os_pressure = (int)press;

        float hit_pct = (hits + misses > 0) ? (100.0f * (float)hits / (float)(hits + misses)) : 0.0f;
        ipc->last_tok_s = (float)tok_s;
        ipc->last_hit_pct = hit_pct;
        ipc->last_spec_acc = sp_acc;
        ipc->last_spec_prop = sp_prop;

        int cnt = ipc->spark_count;
        push_spark(ipc->spark_tok_s, &cnt, (float)tok_s);
        int cnt2 = ipc->spark_count;
        push_spark(ipc->spark_hit, &cnt2, hit_pct);
        ipc->spark_count = cnt;

        if (!ipc->compact_capturing &&
            ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
            PrTurn *t = &ipc->turns[ipc->n_turns - 1];
            t->kv_end = ipc->pos;
            t->tok_s = (float)tok_s;
            t->hit_pct = hit_pct;
            if (t->generated == 0) t->generated = gen;
            if (t->think_toks == 0) t->think_toks = th_toks;
            t->think_gc_evicted += th_gc;
            t->spec_acc += sp_acc;
            t->spec_prop += sp_prop;
            t->active_think_idx = -1;
        }
        PrStr reason = {0};
        json_get_str(line, "reason", &reason);
        bool done_err = (reason.data && strcmp(reason.data, "error") == 0);
        pr_str_free(&reason);

        if (done_err) {
            mark_kv_lost_locked(ipc, "Engine error during generation — context will resync");
        } else {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Ready | %.1f tok/s | hit %.0f%% | pos %u/%u",
                     tok_s, hit_pct, ipc->pos, ipc->max_seq);
        }

        if (ipc->rpc_waiting && strcmp(ipc->rpc_expect_ev, "done") == 0) {
            pr_str_clear(&ipc->rpc_last_line);
            pr_str_append(&ipc->rpc_last_line, line, strlen(line));
            ipc->rpc_done = true;
            ipc->rpc_ok = !done_err;
            pthread_cond_broadcast(&ipc->rpc_cv);
        }
    } else if (strcmp(ev.data, "status") == 0 || strcmp(ev.data, "ready") == 0) {
        uint32_t pos = 0, mseq = 0;
        double phys = 0.0, press = 0.0;
        if (json_get_u32(line, "pos", &pos)) ipc->pos = pos;
        if (json_get_u32(line, "max_seq", &mseq) && mseq > 0) ipc->max_seq = mseq;
        if (json_get_double(line, "phys_mib", &phys)) ipc->phys_mib = (float)phys;
        if (json_get_double(line, "pressure", &press)) ipc->os_pressure = (int)press;
        if (strcmp(ev.data, "ready") == 0) {
            ipc->has_vision = (strstr(line, "\"has_vision\":true") != NULL);
        }
        if (ipc->state == PR_CONN_SPAWNING || ipc->state == PR_CONN_OFFLINE) {
            ipc->state = PR_CONN_READY;
        }
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Connected (%u/%u tokens, %.0f MiB)",
                 ipc->pos, ipc->max_seq, ipc->phys_mib);
    } else if (strcmp(ev.data, "history") == 0) {
        PrStr txt = {0};
        if (json_get_str(line, "text", &txt) && txt.data) {
            pr_str_clear(&ipc->kv_history_dump);
            pr_str_append(&ipc->kv_history_dump, txt.data, txt.len);
        }
        pr_str_free(&txt);
    } else if (strcmp(ev.data, "ok") == 0) {
        json_get_str(line, "op", &op);
        uint32_t pos = 0;
        double ms = 0.0;
        if (json_get_u32(line, "pos", &pos)) ipc->pos = pos;
        if (op.data && strcmp(op.data, "append") == 0) {
            uint32_t added = 0;
            json_get_u32(line, "added", &added);
            if (json_get_double(line, "ms", &ms) && ms > 0.1) {
                ipc->last_prefill_tok_s = (float)((double)added / (ms * 0.001));
                if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
                    ipc->turns[ipc->n_turns - 1].prefill_ms = (float)ms;
                    if (ipc->turns[ipc->n_turns - 1].kv_start == 0) {
                        ipc->turns[ipc->n_turns - 1].kv_start = ipc->pos;
                    }
                }
            }
        } else if (op.data && strcmp(op.data, "reset") == 0) {
            ipc->pos = 0;
            ipc->sys_tokens = 0;
            ipc->base_initialized = false;
            pr_tools_clear_pin_mounts(&ipc->tools);
            pr_tools_clear_memory_mounts(&ipc->tools, false);
            ipc->active_think_tokens = 0;
            ipc->total_think_gc = 0;
            ipc->total_tool_gc = 0;
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "KV context reset (pos=0)");
        } else if (op.data && strcmp(op.data, "checkpoint") == 0) {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Saved checkpoint at pos=%u", ipc->pos);
        } else if (op.data && strcmp(op.data, "restore") == 0) {
            if (ipc->restore_in_flight) {
                ipc->restore_in_flight = false;
                ipc->base_initialized = true;
                ipc->kv_needs_sync = false;
                ipc->pending_restore_ckpt[0] = '\0';
                pthread_cond_broadcast(&ipc->rpc_cv);
            }
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Restored checkpoint at pos=%u", ipc->pos);
        }

        if (ipc->rpc_waiting && strcmp(ipc->rpc_expect_ev, "ok") == 0 &&
            (ipc->rpc_expect_op[0] == '\0' || (op.data && strcmp(op.data, ipc->rpc_expect_op) == 0))) {
            pr_str_clear(&ipc->rpc_last_line);
            pr_str_append(&ipc->rpc_last_line, line, strlen(line));
            ipc->rpc_done = true;
            ipc->rpc_ok = true;
            pthread_cond_broadcast(&ipc->rpc_cv);
        }
    } else if (strcmp(ev.data, "prefill_progress") == 0 || strcmp(ev.data, "prefill") == 0) {
        ipc->state = PR_CONN_PREFILLING;
        uint32_t done_t = 0, tot_t = 0;
        json_get_u32(line, "done", &done_t);
        json_get_u32(line, "total", &tot_t);
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Prefilling %u / %u tokens...", done_t, tot_t);
    } else if (strcmp(ev.data, "err") == 0) {
        if (!ipc->agent_busy) ipc->state = PR_CONN_READY;
        json_get_str(line, "msg", &msg);
        if (msg.data && strcmp(msg.data, "flush_pending_failed") == 0) {
            mark_kv_lost_locked(ipc, "Engine error flushing pending token — context will resync");
        } else {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Engine error: %s", msg.data ? msg.data : "unknown");
        }
        if (ipc->rpc_waiting) {
            pr_str_clear(&ipc->rpc_last_line);
            pr_str_append(&ipc->rpc_last_line, line, strlen(line));
            ipc->rpc_done = true;
            ipc->rpc_ok = false;
            pthread_cond_broadcast(&ipc->rpc_cv);
        } else if (ipc->restore_in_flight) {
            /* Async restore failed (corrupt/mismatched checkpoint) — fall back to clean KV replay */
            ipc->restore_in_flight = false;
            ipc->base_initialized = false;
            ipc->kv_needs_sync = true;
            ipc->pending_restore_ckpt[0] = '\0';
            pr_tools_clear_memory_mounts(&ipc->tools, false);
            pthread_cond_broadcast(&ipc->rpc_cv);
        }
    }

    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

cleanup:
    pr_str_free(&ev);
    pr_str_free(&op);
    pr_str_free(&cls);
    pr_str_free(&s);
    pr_str_free(&msg);
}

static void *ipc_reader_main(void *arg) {
    PrIpc *ipc = (PrIpc *)arg;
    size_t cap = 65536;
    char *buf = malloc(cap);
    size_t len = 0;
    if (!buf) return NULL;

    int fd = -1;
    for (;;) {
        pthread_mutex_lock(&ipc->mu);
        fd = ipc->sock_fd;
        pthread_mutex_unlock(&ipc->mu);
        if (fd < 0) break;

        if (len + 4096 > cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) break;
            buf = nb;
        }
        ssize_t n = read(fd, buf + len, cap - len - 1);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        len += (size_t)n;
        buf[len] = '\0';

        char *start = buf;
        char *nl = NULL;
        while ((nl = strchr(start, '\n')) != NULL) {
            *nl = '\0';
            if (nl > start) handle_ndjson_line(ipc, start);
            start = nl + 1;
        }
        size_t rem = len - (size_t)(start - buf);
        if (rem > 0 && start != buf) memmove(buf, start, rem);
        len = rem;
    }

    free(buf);
    pthread_mutex_lock(&ipc->mu);
    if (fd >= 0 && ipc->sock_fd == fd) {
        close(fd);
        ipc->sock_fd = -1;
    }
    ipc->restore_in_flight = false;
    ipc->state = PR_CONN_OFFLINE;
    /* The engine may be gone together with the chat's context. Until it is replayed, nothing may
     * save the new engine's empty state over the chat's checkpoint. */
    ipc->base_initialized = false;
    if (ipc->n_turns > 0) ipc->kv_needs_sync = true;
    ipc->rpc_done = true;
    ipc->rpc_ok = false;
    pthread_cond_broadcast(&ipc->rpc_cv);
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Disconnected");
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return NULL;
}

/* ---------- Agent Worker Thread (Native Tool Loop + Batched Prefill + tool_gc) ---------- */

typedef struct {
    PrIpc *ipc;
    char  *user_msg;
    char  *image_path;
    int    image_page;
    bool   is_compact;
} AgentJob;

static uint32_t ipc_get_pos(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    uint32_t p = ipc->pos;
    pthread_mutex_unlock(&ipc->mu);
    return p;
}

static bool ipc_kv_lost(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    bool lost = ipc->kv_needs_sync;
    pthread_mutex_unlock(&ipc->mu);
    return lost;
}

static bool is_mount_tool_name(const char *name) {
    if (!name || !name[0]) return false;
    return strcmp(name, "pin_file") == 0 ||
           strcmp(name, "unpin_file") == 0 ||
           strcmp(name, "load_memory") == 0 ||
           strcmp(name, "unload_memory") == 0 ||
           strcmp(name, "save_memory") == 0;
}

static void rollback_compaction_kv(PrIpc *ipc, const char *rollback_ckpt, const char *ok_msg) {
    bool restored = rpc_restore(ipc, rollback_ckpt);
    unlink(rollback_ckpt);
    pthread_mutex_lock(&ipc->mu);
    if (!restored) {
        ipc->base_initialized = false;
        ipc->kv_needs_sync = true;
        ipc->pending_restore_ckpt[0] = '\0';
        pr_tools_clear_pin_mounts(&ipc->tools);
        pr_tools_clear_memory_mounts(&ipc->tools, false);
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Warning: compaction aborted and KV rollback failed — will resync context");
    } else if (ok_msg) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "%s", ok_msg);
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

static bool rpc_append_image(PrIpc *ipc, const char *path, int page, uint32_t max_dim) {
    if (!path || !path[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    ipc->state = PR_CONN_PREFILLING;
    const char *bn = strrchr(path, '/');
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Encoding vision: %s...", bn ? bn + 1 : path);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    PrStr cmd = {0};
    pr_str_append(&cmd, "{\"op\":\"append_image\",\"path\":", 28);
    json_append_escaped(&cmd, path, strlen(path));
    char tail[96];
    snprintf(tail, sizeof(tail), ",\"page\":%d,\"max_dim\":%u}\n", page > 0 ? page : 1, max_dim ? max_dim : 896u);
    pr_str_append(&cmd, tail, strlen(tail));

    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd.data, cmd.len, "ok", "append_image", &resp);
    pr_str_free(&cmd);
    if (resp_is_partial(&resp)) {
        ok = false;
        pthread_mutex_lock(&ipc->mu);
        mark_kv_lost_locked(ipc, "Stopped while reading the image — context will resync");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
    } else if (ok && resp.data) {
        uint32_t added = 0, iw = 0, ih = 0;
        double ems = 0.0;
        json_get_u32(resp.data, "added", &added);
        json_get_u32(resp.data, "img_w", &iw);
        json_get_u32(resp.data, "img_h", &ih);
        json_get_double(resp.data, "encode_ms", &ems);
        pthread_mutex_lock(&ipc->mu);
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Vision %ux%u (%u toks, %.1fs)", iw, ih, added, ems * 0.001);
        if (!ipc->compact_capturing &&
            ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
            PrTurn *t = &ipc->turns[ipc->n_turns - 1];
            PrTraceItem *vi = turn_add_trace_item(t, PR_TRACE_VISION, t->cur_step > 0 ? t->cur_step : 1);
            if (vi) {
                vi->tokens = added;
                snprintf(vi->label, sizeof(vi->label), "%s  %ux%u (%u toks, %.1fs)",
                         bn ? bn + 1 : path, iw, ih, added, ems * 0.001);
            }
        }
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
    } else if (!ok && resp.data && strstr(resp.data, "\"prefill_image_failed\"") != NULL) {
        pthread_mutex_lock(&ipc->mu);
        mark_kv_lost_locked(ipc, "Engine error during image prefill — context will resync");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
    }
    pr_str_free(&resp);
    return ok;
}

typedef struct {
    PrTurnRole role;
    char      *text;
    size_t     len;
} TailTurnSnap;

static void free_tail_snaps(TailTurnSnap *snaps, int n) {
    for (int i = 0; i < n; i++) free(snaps[i].text);
    free(snaps);
}

static bool str_has_nonspace(const char *s, size_t len) {
    if (!s) return false;
    for (size_t i = 0; i < len; i++) {
        if (!isspace((unsigned char)s[i])) return true;
    }
    return false;
}

/* Sync loaded saved-session turns into live KV (either ~25ms .prckpt restore OR JSON transcript replay) */
static bool sync_session_kv(PrIpc *ipc, int replay_limit) {
    pthread_mutex_lock(&ipc->mu);
    while (ipc->restore_in_flight && ipc->sock_fd >= 0) {
        pthread_cond_wait(&ipc->rpc_cv, &ipc->mu);
    }
    /* Rebuilding the base prompt wipes the engine's context, so the chat must be replayed too */
    bool needs = ipc->kv_needs_sync || !ipc->base_initialized || ipc->pos == 0;
    char ckpt[1024] = {0};
    if (ipc->pending_restore_ckpt[0]) {
        snprintf(ckpt, sizeof(ckpt), "%s", ipc->pending_restore_ckpt);
    }
    pthread_mutex_unlock(&ipc->mu);

    if (!needs) return true;

    /* Fast path: hot restore exact 40-GDN + 8-SparseMQA .prckpt in ~25ms */
    if (ckpt[0] && access(ckpt, R_OK) == 0 && rpc_restore(ipc, ckpt)) {
        pthread_mutex_lock(&ipc->mu);
        ipc->base_initialized = true;
        ipc->kv_needs_sync = false;
        ipc->pending_restore_ckpt[0] = '\0';
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Restored session KV (%u / %u tok)", ipc->pos, ipc->max_seq);
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return true;
    }

    /* Fallback path: .prckpt missing -> restore base_state and replay recent JSON turns into KV */
    if (!rebuild_base_context(ipc)) return false;

    TailTurnSnap *snaps = NULL;
    int n_snaps = 0;
    uint32_t mseq = 32768u;
    uint32_t cur_pos = 0;
    pthread_mutex_lock(&ipc->mu);
    int lim = (replay_limit >= 0 && replay_limit <= ipc->n_turns) ? replay_limit : ipc->n_turns;
    mseq = ipc->max_seq ? ipc->max_seq : 32768u;
    cur_pos = ipc->pos;
    size_t char_budget = (size_t)(mseq * 2u); /* ~50% of KV window in chars */
    size_t max_turn_chars = char_budget;
    if (max_turn_chars < 512u) max_turn_chars = 512u;
    size_t used_chars = 0;
    int skipped_oversized = 0;
    bool keep[PR_MAX_TURNS];
    memset(keep, 0, sizeof(keep));
    bool skipped_turn[PR_MAX_TURNS];
    memset(skipped_turn, 0, sizeof(skipped_turn));

    for (int i = lim - 1; i >= 0; i--) {
        size_t tl = ipc->turns[i].text.len;
        if (tl == 0) continue;
        /* Skip individual oversized turns (e.g. an earlier context_overflow message)
         * instead of breaking and dropping earlier valid conversation turns! */
        if (tl > max_turn_chars) {
            skipped_turn[i] = true;
            skipped_oversized++;
            continue;
        }
        if (used_chars + tl > char_budget) break;
        used_chars += tl;
        keep[i] = true;
        /* Stop at the latest compaction handoff card — everything before it is already summarized */
        if (ipc->turns[i].role == PR_TURN_SYSTEM_NOTE) break;
    }
    /* Drop any assistant turn paired directly with a skipped oversized user turn, and any leading assistant */
    for (int i = 0; i + 1 < lim; i++) {
        if (skipped_turn[i] && ipc->turns[i].role == PR_TURN_USER &&
            ipc->turns[i + 1].role == PR_TURN_ASSISTANT) {
            keep[i + 1] = false;
        }
    }
    for (int i = 0; i < lim; i++) {
        if (!keep[i]) continue;
        if (ipc->turns[i].role == PR_TURN_ASSISTANT) keep[i] = false;
        else break;
    }

    int kept_count = 0;
    for (int i = 0; i < lim; i++) if (keep[i]) kept_count++;
    if (kept_count > 0) {
        snaps = calloc((size_t)kept_count, sizeof(TailTurnSnap));
        if (snaps) {
            for (int i = 0; i < lim; i++) {
                if (!keep[i]) continue;
                snaps[n_snaps].role = ipc->turns[i].role;
                snaps[n_snaps].len  = ipc->turns[i].text.len;
                snaps[n_snaps].text = malloc(snaps[n_snaps].len + 1);
                if (snaps[n_snaps].text) {
                    memcpy(snaps[n_snaps].text, ipc->turns[i].text.data, snaps[n_snaps].len + 1);
                    n_snaps++;
                }
            }
        }
    }
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Replaying %d saved turns into KV...", n_snaps);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    int replayed_turns = 0;
    if (n_snaps > 0) {
        uint32_t max_replay_toks = (mseq > cur_pos + 1024u) ? (mseq - cur_pos - 1024u) : 0u;
        TokVec *per_turn = calloc((size_t)n_snaps, sizeof(TokVec));
        bool *keep_tok = calloc((size_t)n_snaps, sizeof(bool));
        bool tok_ok = (per_turn != NULL && keep_tok != NULL);
        for (int i = 0; i < n_snaps && tok_ok; i++) {
            TokVec *tid = &per_turn[i];
            if (snaps[i].role == PR_TURN_USER || snaps[i].role == PR_TURN_SYSTEM_NOTE) {
                tokvec_push(tid, TOK_INST);
                tok_ok = rpc_tokenize(ipc, snaps[i].text, snaps[i].len, tid);
                tokvec_push(tid, TOK_INST_END);
                if (tok_ok && snaps[i].role == PR_TURN_SYSTEM_NOTE) {
                    tok_ok = rpc_tokenize(ipc, "Understood.", 11, tid);
                    tokvec_push(tid, TOK_EOS);
                }
            } else if (snaps[i].role == PR_TURN_ASSISTANT) {
                tok_ok = rpc_tokenize(ipc, snaps[i].text, snaps[i].len, tid);
                tokvec_push(tid, TOK_EOS);
            }
        }
        /* Keep the NEWEST turns that fit within max_replay_toks (skipping oversized ones) */
        TokVec rids = {0};
        if (tok_ok) {
            size_t tok_used = 0;
            for (int i = n_snaps - 1; i >= 0; i--) {
                size_t tl = per_turn[i].len;
                if (tl == 0) continue;
                if (tl > max_replay_toks) {
                    skipped_oversized++;
                    /* Drop the reply to a skipped user turn too: never replay an answer without its question */
                    if (snaps[i].role == PR_TURN_USER && i + 1 < n_snaps &&
                        keep_tok[i + 1] && snaps[i + 1].role == PR_TURN_ASSISTANT) {
                        keep_tok[i + 1] = false;
                        tok_used -= per_turn[i + 1].len;
                        skipped_oversized++;
                    }
                    continue;
                }
                if (tok_used + tl > max_replay_toks) {
                    for (int j = i; j >= 0; j--) {
                        if (per_turn[j].len > 0) skipped_oversized++;
                    }
                    break;
                }
                tok_used += tl;
                keep_tok[i] = true;
            }
            for (int i = 0; i < n_snaps; i++) {
                if (!keep_tok[i]) continue;
                if (snaps[i].role == PR_TURN_ASSISTANT) {
                    keep_tok[i] = false;
                    skipped_oversized++;
                } else {
                    break;
                }
            }
            for (int i = 0; i < n_snaps; i++) {
                if (!keep_tok[i]) continue;
                replayed_turns++;
                for (size_t k = 0; k < per_turn[i].len; k++) tokvec_push(&rids, per_turn[i].data[k]);
            }
        }
        if (per_turn) {
            for (int i = 0; i < n_snaps; i++) tokvec_free(&per_turn[i]);
            free(per_turn);
        }
        free(keep_tok);

        bool app_ok = tok_ok && (rids.len == 0 || rpc_append_ids(ipc, rids.data, rids.len, false));
        tokvec_free(&rids);
        if (!app_ok) {
            free_tail_snaps(snaps, n_snaps);
            return false;
        }
    }
    free_tail_snaps(snaps, n_snaps);

    pthread_mutex_lock(&ipc->mu);
    ipc->kv_needs_sync = false;
    ipc->restore_in_flight = false;
    ipc->last_ckpt_ok = false;
    ipc->pending_restore_ckpt[0] = '\0';
    if (skipped_oversized > 0) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Replayed %d turn%s (skipped %d message%s that didn't fit)",
                 replayed_turns, replayed_turns == 1 ? "" : "s",
                 skipped_oversized, skipped_oversized == 1 ? "" : "s");
    }
    pthread_mutex_unlock(&ipc->mu);
    if (skipped_oversized > 0) pr_plat_wakeup(ipc->plat);
    return true;
}

/* Safe ds4-style compaction:
 *   1. Snapshots rollback .prckpt BEFORE sending internal compaction prompt (zero leakage on cancel/fail)
 *   2. Captures recent 1-2 completed turns verbatim so Nano keeps immediate context
 *   3. Stops summary generation on [TOOL_CALLS] and filters [THINK] tokens
 *   4. Rebuilds KV = base_state + 3-line-first summary + verbatim recent tail */
static bool perform_compaction(PrIpc *ipc, const char *reason, bool is_manual, int skip_tail_turns) {
    char root_goal[320] = {0};
    pthread_mutex_lock(&ipc->mu);
    bool allow_mem_capture = (!ipc->ephemeral_session && ipc->tools_enabled);
    for (int i = 0; i < ipc->n_turns; i++) {
        if (ipc->turns[i].role == PR_TURN_USER && ipc->turns[i].text.data && ipc->turns[i].text.len > 0) {
            size_t n = ipc->turns[i].text.len;
            if (n >= sizeof(root_goal)) n = sizeof(root_goal) - 1;
            size_t w = 0;
            for (size_t k = 0; k < n && w + 1 < sizeof(root_goal); k++) {
                char c = ipc->turns[i].text.data[k];
                root_goal[w++] = (c == '\r' || c == '\n' || c == '\t') ? ' ' : c;
            }
            root_goal[w] = '\0';
            break;
        }
    }
    pthread_mutex_unlock(&ipc->mu);

    PrBuf compact_prompt = {0};
    pr_buf_puts(&compact_prompt, "Internal context compaction request (NOT a user request).\n");
    if (root_goal[0]) {
        pr_buf_printf(&compact_prompt, "[Original Turn-1 user request: %s]\n", root_goal);
    }
    pr_buf_puts(&compact_prompt,
        "Write a concise handoff for continuing this session. Start with 3 short lines in this order:\n"
        "1. Original overarching user goal (preserve intent from the Turn-1 request above — do NOT narrow it to only the latest sub-task) + current active sub-task & binding constraints\n"
        "2. Latest verified evidence, file paths, or changes (and anything still unverified)\n"
        "3. Exact next step or blocker\n\n"
        "Then keep only earlier durable facts/decisions needed to continue without re-reading everything.\n");
    if (allow_mem_capture) {
        pr_buf_puts(&compact_prompt,
            "If you discovered durable, reusable operational facts about this workspace (substantive structure, counts, rules, architecture, or persistent decisions — NOT bare file links or transient step state), optionally append ONE concise block at the very end:\n"
            "[MEMORY: short-slug | Human Title]\n"
            "Summary: <one short line of scope/keywords>\n"
            "- <substantive durable bullet facts>\n"
            "[/MEMORY]\n"
            "Omit the [MEMORY] block completely if nothing new is worth keeping across sessions.\n");
    }
    pr_buf_puts(&compact_prompt, "Do NOT call tools, do NOT solve unfinished tasks, and stop right after the summary.");

    /* 1. Snapshot live KV for safe rollback if compaction is cancelled or fails */
    char rollback_ckpt[640] = {0};
    bool has_rollback = false;
    if (ipc->tools.scratch_dir[0]) {
        snprintf(rollback_ckpt, sizeof(rollback_ckpt), "%s/compact_rollback.prckpt", ipc->tools.scratch_dir);
        has_rollback = rpc_checkpoint(ipc, rollback_ckpt);
    }

    /* 2. Capture up to 2 recent completed exchanges verbatim (<= 5500 chars) */
    TailTurnSnap *tail = NULL;
    int n_tail = 0;
    uint32_t old_pos = 0, mseq = 32768u, sys_t = 0;
    pthread_mutex_lock(&ipc->mu);
    old_pos = ipc->pos;
    mseq = ipc->max_seq ? ipc->max_seq : 32768u;
    sys_t = ipc->sys_tokens;
    int hist_end = ipc->n_turns - skip_tail_turns;
    if (hist_end < 0) hist_end = 0;
    int tail_start = hist_end;
    size_t tail_chars = 0;
    int pairs = 0;
    for (int i = hist_end - 1; i >= 0 && pairs < 2; i--) {
        if (ipc->turns[i].role == PR_TURN_SYSTEM_NOTE) break;
        size_t tl = ipc->turns[i].text.len;
        if (tl > 3800) tl = 3800;
        if (tail_chars + tl > 5500 && tail_start < hist_end) break;
        tail_chars += tl;
        tail_start = i;
        if (ipc->turns[i].role == PR_TURN_USER) pairs++;
    }
    while (tail_start < hist_end && ipc->turns[tail_start].role == PR_TURN_ASSISTANT) tail_start++;
    if (hist_end > tail_start) {
        tail = calloc((size_t)(hist_end - tail_start), sizeof(TailTurnSnap));
        if (tail) {
            for (int i = tail_start; i < hist_end; i++) {
                if (ipc->turns[i].text.len == 0) continue;
                size_t cl = ipc->turns[i].text.len;
                if (cl > 3800) cl = 3800;
                tail[n_tail].role = ipc->turns[i].role;
                tail[n_tail].len  = cl;
                tail[n_tail].text = malloc(cl + 1);
                if (tail[n_tail].text) {
                    memcpy(tail[n_tail].text, ipc->turns[i].text.data, cl);
                    tail[n_tail].text[cl] = '\0';
                    n_tail++;
                }
            }
        }
    }
    ipc->state = PR_CONN_PREFILLING;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Compacting (%s)...", reason ? reason : "context");
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    /* 3. Ensure KV has room for compaction prompt + summary even if called at 98% full */
    if (old_pos + 1280u > mseq) {
        uint32_t ev_start = (sys_t > 0 && sys_t + 256u < old_pos) ? sys_t : 0u;
        uint32_t need_free = (old_pos + 1280u) - mseq + 512u;
        if (ev_start > 0 && ev_start + need_free < old_pos) {
            uint32_t ev = 0;
            (void)rpc_kv_evict(ipc, ev_start, ev_start + need_free, &ev);
        }
    }

    /* 4. Run internal summarization with [TOOL_CALLS] stop guard and isolated capture buffer */
    TokVec ids = {0};
    tokvec_push(&ids, TOK_EOS);
    tokvec_push(&ids, TOK_INST);
    bool ok = rpc_tokenize(ipc, compact_prompt.data, compact_prompt.len, &ids);
    pr_buf_free(&compact_prompt);
    tokvec_push(&ids, TOK_INST_END);
    if (ok) ok = rpc_append_ids(ipc, ids.data, ids.len, false);
    tokvec_free(&ids);

    if (ok && !ipc_is_cancelled_cb(ipc)) {
        pthread_mutex_lock(&ipc->mu);
        pr_str_clear(&ipc->compact_buf);
        ipc->compact_capturing = true;
        pthread_mutex_unlock(&ipc->mu);

        uint32_t max_sum = allow_mem_capture ? 1024u : 896u;
        uint32_t sum_cap = (ipc->max_tokens >= 16u && ipc->max_tokens < max_sum) ? ipc->max_tokens : max_sum;
        uint32_t th_cap  = (ipc->think_budget < 128u) ? ipc->think_budget : 128u;
        ok = rpc_generate_ex(ipc, sum_cap, th_cap, 0.15f, true, TOK_TOOL_CALLS);

        pthread_mutex_lock(&ipc->mu);
        ipc->compact_capturing = false;
        pthread_mutex_unlock(&ipc->mu);
    }

    PrStr summary = {0};
    pthread_mutex_lock(&ipc->mu);
    if (ok && !ipc->cancel_requested && ipc->compact_buf.data &&
        str_has_nonspace(ipc->compact_buf.data, ipc->compact_buf.len)) {
        pr_str_append(&summary, ipc->compact_buf.data, ipc->compact_buf.len);
    }
    pr_str_clear(&ipc->compact_buf);
    pthread_mutex_unlock(&ipc->mu);

    if (summary.len == 0) {
        pthread_mutex_lock(&ipc->mu);
        bool cancelled = ipc->cancel_requested;
        pthread_mutex_unlock(&ipc->mu);
        const char *msg = cancelled ? "Compaction cancelled — kept previous KV"
                                    : "Compaction skipped (empty summary)";
        if (has_rollback) {
            rollback_compaction_kv(ipc, rollback_ckpt, msg);
        } else {
            pthread_mutex_lock(&ipc->mu);
            ipc->base_initialized = false;
            ipc->kv_needs_sync = true;
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Warning: compaction aborted without rollback checkpoint — will resync context");
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);
        }
        free_tail_snaps(tail, n_tail);
        pr_str_free(&summary);
        return false;
    }

    /* 4b. Optionally extract complete [MEMORY: slug | Title] ... [/MEMORY] block BEFORE rebuilding base_state */
    char saved_mem_slug[96] = {0};
    if (allow_mem_capture && summary.data && summary.len > 0) {
        pthread_mutex_lock(&ipc->mu);
        (void)pr_tools_extract_compaction_memory(&ipc->tools, summary.data, &summary.len,
                                                 saved_mem_slug, sizeof(saved_mem_slug));
        pthread_mutex_unlock(&ipc->mu);
    }

    /* 5. Save searchable plain-text pre-compaction transcript as spill artifact (0 extra tools!)
     *    and rebuild clean KV: base_state + durable summary + verbatim recent tail */
    int transcript_id = 0;
    {
        PrBuf xscript = {0};
        pthread_mutex_lock(&ipc->mu);
        bool save_xscript = ipc->tools_enabled && hist_end > 0;
        if (save_xscript) {
            pr_buf_puts(&xscript, "# Pre-Compaction Conversation Transcript\n\n");
            for (int i = 0; i < hist_end && i < ipc->n_turns; i++) {
                const PrTurn *tr = &ipc->turns[i];
                const char *who = (tr->role == PR_TURN_USER) ? "User"
                                : (tr->role == PR_TURN_ASSISTANT ? "Assistant" : "Compacted");
                pr_buf_printf(&xscript, "## Turn %d [%s]\n", i + 1, who);
                if (tr->role == PR_TURN_ASSISTANT && tr->n_tool_execs > 0) {
                    pr_buf_puts(&xscript, "Tools: ");
                    for (int k = 0; k < tr->n_tool_execs; k++) {
                        if (k > 0) pr_buf_puts(&xscript, "; ");
                        pr_buf_printf(&xscript, "%s(%s)", tr->tool_execs[k].name, tr->tool_execs[k].summary);
                    }
                    pr_buf_puts(&xscript, "\n");
                }
                if (tr->text.data && tr->text.len > 0) {
                    pr_buf_append(&xscript, tr->text.data, tr->text.len);
                    pr_buf_puts(&xscript, "\n");
                }
                pr_buf_puts(&xscript, "\n");
            }
            if (xscript.len > 0) {
                transcript_id = pr_tools_save_spill(&ipc->tools, xscript.data, xscript.len);
            }
        }
        pthread_mutex_unlock(&ipc->mu);
        pr_buf_free(&xscript);
    }

    bool rebuilt = rebuild_base_context(ipc);
    if (rebuilt) {
        pthread_mutex_lock(&ipc->mu);
        int active_bg = pr_tools_active_jobs(&ipc->tools);
        pthread_mutex_unlock(&ipc->mu);
        PrBuf handoff = {0};
        pr_buf_printf(&handoff,
                      "[Compacted earlier conversation (%u -> fresh KV). Durable task-state summary:]\n%s\n",
                      old_pos, summary.data);
        if (transcript_id > 0) {
            pr_buf_printf(&handoff,
                          "(Full pre-compaction chat transcript saved as output #%d — call read_tool_output(id=%d, start_line=1, end_line=200) if an earlier detail is needed.)\n",
                          transcript_id, transcript_id);
        }
        if (active_bg > 0) {
            pr_buf_printf(&handoff, "(%d background bash job%s still running — use bash_status/bash_stop if needed.)\n",
                          active_bg, active_bg == 1 ? "" : "s");
        }
        if (saved_mem_slug[0]) {
            pr_buf_printf(&handoff, "(Saved durable workspace memory '%s' — call load_memory('%s') whenever needed.)\n",
                          saved_mem_slug, saved_mem_slug);
        }
        pthread_mutex_lock(&ipc->mu);
        if (ipc->tools.n_mounted_memories > 0) {
            int shown = 0;
            for (int i = 0; i < ipc->tools.n_mounted_memories; i++) {
                if (!ipc->tools.mounted_memories[i].mounted) continue;
                if (shown == 0) pr_buf_puts(&handoff, "(Active memories kept loaded: ");
                else            pr_buf_puts(&handoff, ", ");
                pr_buf_puts(&handoff, ipc->tools.mounted_memories[i].slug);
                shown++;
            }
            if (shown > 0) pr_buf_puts(&handoff, ".)\n");
        }
        pthread_mutex_unlock(&ipc->mu);
        pr_buf_puts(&handoff, n_tail > 0
            ? "[End summary. Most recent conversation continues verbatim below.]"
            : "[End summary. Continue from here.]");

        TokVec hids = {0};
        tokvec_push(&hids, TOK_INST);
        bool tok_ok = rpc_tokenize(ipc, handoff.data, handoff.len, &hids);
        tokvec_push(&hids, TOK_INST_END);
        if (tok_ok) tok_ok = rpc_tokenize(ipc, "Understood. Continuing from the compacted handoff.", 49, &hids);
        tokvec_push(&hids, TOK_EOS);
        pr_buf_free(&handoff);

        for (int i = 0; i < n_tail && tok_ok; i++) {
            if (tail[i].role == PR_TURN_USER) {
                tokvec_push(&hids, TOK_INST);
                tok_ok = rpc_tokenize(ipc, tail[i].text, tail[i].len, &hids);
                tokvec_push(&hids, TOK_INST_END);
            } else if (tail[i].role == PR_TURN_ASSISTANT) {
                tok_ok = rpc_tokenize(ipc, tail[i].text, tail[i].len, &hids);
                tokvec_push(&hids, TOK_EOS);
            }
        }
        rebuilt = tok_ok && rpc_append_ids(ipc, hids.data, hids.len, false);
        tokvec_free(&hids);
    }

    if (!rebuilt) {
        if (has_rollback) {
            rollback_compaction_kv(ipc, rollback_ckpt, "Compaction rebuild failed — kept previous KV");
        } else {
            pthread_mutex_lock(&ipc->mu);
            ipc->base_initialized = false;
            ipc->kv_needs_sync = true;
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Warning: compaction rebuild failed — will resync context");
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);
        }
        free_tail_snaps(tail, n_tail);
        pr_str_free(&summary);
        return false;
    }
    if (has_rollback) unlink(rollback_ckpt);

    /* 6. Update UI turns cleanly: NEVER wipe visible chat history — insert an inline compaction divider! */
    pthread_mutex_lock(&ipc->mu);
    if (ipc->n_turns < PR_MAX_TURNS) {
        int insert_at = is_manual ? ipc->n_turns : (ipc->n_turns - skip_tail_turns);
        if (insert_at < 0) insert_at = 0;
        if (insert_at > ipc->n_turns) insert_at = ipc->n_turns;
        if (insert_at < ipc->n_turns) {
            memmove(&ipc->turns[insert_at + 1], &ipc->turns[insert_at],
                    (size_t)(ipc->n_turns - insert_at) * sizeof(PrTurn));
        }
        ipc->n_turns++;
        PrTurn *nt = &ipc->turns[insert_at];
        memset(nt, 0, sizeof(*nt));
        nt->role = PR_TURN_SYSTEM_NOTE;
        char hdr[192];
        if (is_manual) {
            snprintf(hdr, sizeof(hdr), "Compacted KV %u -> %u tok (earlier messages kept above; last %d kept verbatim in KV):\n\n",
                     old_pos, ipc->pos, n_tail);
        } else {
            snprintf(hdr, sizeof(hdr), "Auto-compacted (%s): KV %u -> %u tok (last %d kept verbatim in KV):\n\n",
                     reason ? reason : "context", old_pos, ipc->pos, n_tail);
        }
        pr_str_append(&nt->text, hdr, strlen(hdr));
        pr_str_append(&nt->text, summary.data, summary.len);
        if (saved_mem_slug[0]) {
            char mnote[160];
            snprintf(mnote, sizeof(mnote), "\n\n[Saved durable memory: '%s']", saved_mem_slug);
            pr_str_append(&nt->text, mnote, strlen(mnote));
        }
    }
    ipc->last_tool_receipt[0] = '\0';
    ipc->has_pending_gc = false;
    ipc->pending_gc_heavy = false;
    ipc->pending_gc_receipt[0] = '\0';
    snprintf(ipc->status_msg, sizeof(ipc->status_msg),
             "%s! KV %u -> %u / %u tok", is_manual ? "Compacted" : "Auto-compacted", old_pos, ipc->pos, mseq);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    free_tail_snaps(tail, n_tail);
    pr_str_free(&summary);
    return true;
}

static bool commit_session_ckpt_sync(PrIpc *ipc) {
    char ckpt[1024] = {0};
    pthread_mutex_lock(&ipc->mu);
    if (!ipc->ephemeral_session && !ipc->kv_needs_sync &&
        ipc->active_ckpt_path[0] && ipc->pos > 0 && ipc->sock_fd >= 0) {
        snprintf(ckpt, sizeof(ckpt), "%s", ipc->active_ckpt_path);
    }
    pthread_mutex_unlock(&ipc->mu);
    bool ok = (ckpt[0] != '\0') ? rpc_checkpoint(ipc, ckpt) : false;
    pthread_mutex_lock(&ipc->mu);
    ipc->last_ckpt_ok = ok;
    pthread_mutex_unlock(&ipc->mu);
    return ok;
}

static void *agent_worker_main(void *arg) {
    AgentJob *job = (AgentJob *)arg;
    PrIpc *ipc = job->ipc;
    char *user_msg = job->user_msg;
    char *image_path = job->image_path;
    int image_page = job->image_page;
    bool is_compact = job->is_compact;
    free(job);

    if (is_compact) {
        (void)sync_session_kv(ipc, -1);
        bool compacted = perform_compaction(ipc, "manual /compact", true, 0);
        if (compacted) {
            (void)commit_session_ckpt_sync(ipc);
        }
        pthread_mutex_lock(&ipc->mu);
        if (compacted) ipc->turn_finished_flag = true;
        ipc->agent_busy = false;
        ipc->cancel_requested = false;
        if (ipc->sock_fd >= 0) ipc->state = PR_CONN_READY;
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return NULL;
    }

    /* Normal user turn: sync loaded session KV (or base_state) first */
    int hist_before_turn = 0;
    pthread_mutex_lock(&ipc->mu);
    hist_before_turn = (ipc->n_turns >= 2) ? (ipc->n_turns - 2) : 0;
    pthread_mutex_unlock(&ipc->mu);

    if (!sync_session_kv(ipc, hist_before_turn)) {
        pthread_mutex_lock(&ipc->mu);
        ipc->agent_busy = false;
        if (ipc->sock_fd >= 0) ipc->state = PR_CONN_READY;
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        free(user_msg);
        free(image_path);
        return NULL;
    }

    /* Automatic compaction before appending new user turn when KV >= 80% (never silently evicts loaded memories) */
    {
        pthread_mutex_lock(&ipc->mu);
        uint32_t cpos = ipc->pos;
        uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
        uint32_t st = ipc->sys_tokens;
        pthread_mutex_unlock(&ipc->mu);
        uint32_t soft_lim = (mseq * PR_COMPACT_SOFT_PCT / 100u);
        if (cpos >= soft_lim && cpos > st + 2048u) {
            (void)perform_compaction(ipc, "soft limit before user turn", false, 2);
        }
    }

    /* Mount any newly pinned files or loaded memories (~15ms .prkv) or evict stale ones (<1ms) */
    sync_pinned_files_kv(ipc, false);
    sync_mounted_memories_kv(ipc, false);
    /* If a .prkv encode failed to restore live KV, resync from transcript before continuing */
    pthread_mutex_lock(&ipc->mu);
    bool lost_kv = ipc->kv_needs_sync;
    pthread_mutex_unlock(&ipc->mu);
    if (lost_kv && !sync_session_kv(ipc, hist_before_turn)) {
        free(user_msg);
        free(image_path);
        goto finish;
    }

    /* Build user prompt (prepending active editor hint, live loaded-memories manifest, & evicted-tool receipt) */
    PrBuf full_user = {0};
    pthread_mutex_lock(&ipc->mu);
    if (ipc->active_note_rel[0]) {
        if (strncmp(ipc->active_note_rel, "memory:", 7) == 0 && ipc->active_note_rel[7]) {
            const char *ms = ipc->active_note_rel + 7;
            pr_buf_printf(&full_user,
                          "[Currently open in editor: saved memory '%s' (stored in app data, NOT a workspace file — use load_memory('%s'), not read_file)]\n",
                          ms, ms);
        } else {
            pr_buf_printf(&full_user, "[Currently open in editor: %s]\n", ipc->active_note_rel);
        }
    }
    if (ipc->tools.n_mounted_memories > 0) {
        int shown = 0;
        for (int i = 0; i < ipc->tools.n_mounted_memories; i++) {
            if (!ipc->tools.mounted_memories[i].mounted) continue;
            if (shown == 0) {
                pr_buf_puts(&full_user,
                            "[Active memories currently loaded in KV (directly readable; trust completed/verified items recorded here unless files changed): ");
            } else {
                pr_buf_puts(&full_user, ", ");
            }
            pr_buf_puts(&full_user, ipc->tools.mounted_memories[i].slug);
            shown++;
        }
        if (shown > 0) pr_buf_puts(&full_user, "]\n");
    }
    if (ipc->last_tool_receipt[0]) {
        pr_buf_printf(&full_user,
                      "[Evicted earlier raw tool outputs from KV (NOT directly visible; do not cite unrecorded stdout/lines from evicted tool logs"
                      "—anything saved in your active loaded memories remains visible; otherwise call read_tool_output(id) or re-run to verify): %s]\n\n",
                      ipc->last_tool_receipt);
        ipc->last_tool_receipt[0] = '\0';
    }
    bool first_after_base = (ipc->pos == ipc->sys_tokens);
    char eff[16];
    snprintf(eff, sizeof(eff), "%s", ipc->effort);
    uint32_t max_toks = ipc->max_tokens;
    uint32_t th_budget = ipc->think_budget;
    float temp = ipc->temp;
    bool gc_think = ipc->gc_think;
    bool use_tools = ipc->tools_enabled;
    bool gc_tools = ipc->gc_tools;
    pthread_mutex_unlock(&ipc->mu);

    pr_buf_puts(&full_user, user_msg);
    free(user_msg);

    bool ok = false;
    if (image_path && image_path[0]) {
        /* Multimodal turn: [prefix + INST] -> append_image([IMG]..[IMG_END]) -> [\n + text + /INST] */
        TokVec pre_ids = {0};
        bool pre_ok = true;
        if (!first_after_base) {
            tokvec_push(&pre_ids, TOK_EOS);
            if (eff[0]) {
                char ms[64];
                int ml = snprintf(ms, sizeof(ms), "{\"reasoning_effort\": \"%s\"}", eff);
                tokvec_push(&pre_ids, TOK_MODEL_SETTINGS);
                pre_ok = rpc_tokenize(ipc, ms, (size_t)ml, &pre_ids);
                tokvec_push(&pre_ids, TOK_MODEL_SETTINGS_END);
            }
        }
        tokvec_push(&pre_ids, TOK_INST);
        ok = pre_ok && rpc_append_ids(ipc, pre_ids.data, pre_ids.len, false);
        tokvec_free(&pre_ids);

        if (ok) {
            bool img_ok = rpc_append_image(ipc, image_path, image_page, 896u);
            if (!img_ok) {
                if (ipc_kv_lost(ipc)) {
                    ok = false;
                } else {
                    /* Graceful fallback note if vision.bin isn't present on engine */
                    pr_buf_printf(&full_user, "\n[Image attachment failed to encode: %s]", image_path);
                }
            }
        }
        free(image_path);
        image_path = NULL;

        if (ok) {
            TokVec post_ids = {0};
            bool tok_ok = rpc_tokenize(ipc, "\n", 1, &post_ids) &&
                          rpc_tokenize(ipc, full_user.data, full_user.len, &post_ids);
            tokvec_push(&post_ids, TOK_INST_END);
            ok = tok_ok && rpc_append_ids(ipc, post_ids.data, post_ids.len, false);
            tokvec_free(&post_ids);
        }
        pr_buf_free(&full_user);
    } else {
        free(image_path);
        image_path = NULL;
        TokVec uids = {0};
        bool tok_ok = true;
        if (!first_after_base) {
            tokvec_push(&uids, TOK_EOS);
            if (eff[0]) {
                char ms[64];
                int ml = snprintf(ms, sizeof(ms), "{\"reasoning_effort\": \"%s\"}", eff);
                tokvec_push(&uids, TOK_MODEL_SETTINGS);
                tok_ok = rpc_tokenize(ipc, ms, (size_t)ml, &uids);
                tokvec_push(&uids, TOK_MODEL_SETTINGS_END);
            }
        }
        tokvec_push(&uids, TOK_INST);
        if (tok_ok) tok_ok = rpc_tokenize(ipc, full_user.data, full_user.len, &uids);
        tokvec_push(&uids, TOK_INST_END);
        pr_buf_free(&full_user);

        ok = tok_ok && rpc_append_ids(ipc, uids.data, uids.len, false);
        tokvec_free(&uids);
    }
    if (!ok) goto finish;

    uint32_t tool_trace_start = ipc_get_pos(ipc);
    uint32_t last_step_end = tool_trace_start;
    int tool_steps = 0;
    bool kv_warn_sent = false;
    bool saved_mem_this_turn = false;
    PrBuf receipt = {0};

    for (int step = 0; step < PR_MAX_AGENT_STEPS; step++) {
        if (ipc_is_cancelled_cb(ipc)) break;

        /* Auto-compact mid-loop before next step if KV >= 84% (loaded memories stay mounted across compaction) */
        if (step > 0) {
            pthread_mutex_lock(&ipc->mu);
            uint32_t cpos = ipc->pos;
            uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
            uint32_t st = ipc->sys_tokens;
            pthread_mutex_unlock(&ipc->mu);
            uint32_t loop_lim = (mseq * 84u / 100u);
            if (cpos >= loop_lim && cpos > st + 2048u) {
                if (perform_compaction(ipc, "soft limit during tool loop", false, 1)) {
                    tool_trace_start = ipc_get_pos(ipc);
                    last_step_end = tool_trace_start;
                    kv_warn_sent = false;
                } else if (ipc_kv_lost(ipc)) {
                    break;
                }
            }
        }

        /* Reserve headroom so final answer / save_memory never truncates at 32K */
        pthread_mutex_lock(&ipc->mu);
        uint32_t cur_pos = ipc->pos;
        uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
        uint32_t rem = (mseq > cur_pos + 64u) ? (mseq - cur_pos - 64u) : 64u;
        uint32_t step_max = (max_toks < rem) ? max_toks : rem;
        if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
            PrTurn *at = &ipc->turns[ipc->n_turns - 1];
            pr_str_clear(&at->streaming_tools);
            at->cur_step = step + 1;
            at->active_think_idx = -1;
            if (step > 0 && at->text.len > 0) at->need_step_sep = true;
        }
        pthread_mutex_unlock(&ipc->mu);

        if (!rpc_generate(ipc, step_max, th_budget, temp, gc_think)) break;
        if (ipc_is_cancelled_cb(ipc)) break;

        /* Check if model emitted [TOOL_CALLS] */
        PrStr raw_tools = {0};
        pthread_mutex_lock(&ipc->mu);
        if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
            PrTurn *at = &ipc->turns[ipc->n_turns - 1];
            if (at->streaming_tools.len > 0) {
                pr_str_append(&raw_tools, at->streaming_tools.data, at->streaming_tools.len);
            }
        }
        pthread_mutex_unlock(&ipc->mu);

        if (!use_tools || raw_tools.len == 0) {
            pr_str_free(&raw_tools);
            break; /* Final answer complete! */
        }

        PrToolCall calls[PR_MAX_PARSED_CALLS];
        int n_calls = pr_parse_tool_calls(raw_tools.data, calls, PR_MAX_PARSED_CALLS);
        pr_str_free(&raw_tools);
        if (n_calls <= 0) break;

        tool_steps++;
        pthread_mutex_lock(&ipc->mu);
        ipc->state = PR_CONN_TOOL_EXEC;
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Running %d tool%s (step %d)...", n_calls, n_calls > 1 ? "s" : "", tool_steps);
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);

        /* Execute each tool call and batch all [TOOL_RESULTS] into ONE prefill */
        TokVec res_ids = {0};
        size_t batch_chars = 0;
        bool tool_tok_failed = false;

        for (int ci = 0; ci < n_calls; ci++) {
            if (ipc_is_cancelled_cb(ipc)) break;

            int exec_idx = -1;
            pthread_mutex_lock(&ipc->mu);
            if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
                PrTurn *at = &ipc->turns[ipc->n_turns - 1];
                PrToolExec *te = turn_add_tool_exec(at);
                if (te) {
                    exec_idx = at->n_tool_execs - 1;
                    snprintf(te->name, sizeof(te->name), "%s", calls[ci].name);
                    snprintf(te->summary, sizeof(te->summary), "running %s...", calls[ci].name);
                    te->status = PR_TOOL_RUNNING;
                    if (calls[ci].args_json.data && calls[ci].args_json.len > 0) {
                        format_compact_args(calls[ci].args_json.data, calls[ci].args_json.len, &te->args_preview);
                    }
                    PrTraceItem *ti = turn_add_trace_item(at, PR_TRACE_TOOL, step + 1);
                    if (ti) ti->tool_idx = exec_idx;
                }
            }
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);

            PrToolResult tres;
            if (is_mount_tool_name(calls[ci].name)) {
                pthread_mutex_lock(&ipc->mu);
                pr_tools_execute(&ipc->tools, &calls[ci], &tres);
                pthread_mutex_unlock(&ipc->mu);
            } else {
                pr_tools_execute(&ipc->tools, &calls[ci], &tres);
            }
            if (strcmp(calls[ci].name, "save_memory") == 0 && tres.ok) saved_mem_this_turn = true;
            pr_ipc_note_tool_mutation(ipc, calls[ci].name, &tres);

            /* Line-boundary batch pacing so parallel tool bursts stay lean */
            if (batch_chars + tres.output.len > PR_MAX_BATCH_CHARS && tres.output.len > 600) {
                size_t allow = (PR_MAX_BATCH_CHARS > batch_chars + 600)
                                   ? (PR_MAX_BATCH_CHARS - batch_chars)
                                   : 600;
                tres.truncated = true;
                pr_trim_line_boundary_id(&tres.output, allow, tres.output_id, tres.raw_bytes);
            }
            batch_chars += tres.output.len;

            /* Record honest compact receipt entry with artifact #id, truncation flag & observed tail */
            {
                char entry[320];
                bool show_tail = (tres.tail_line[0] != '\0') &&
                                 (strcmp(calls[ci].name, "bash") == 0 ||
                                  strcmp(calls[ci].name, "run_python") == 0 ||
                                  strcmp(calls[ci].name, "grep") == 0);
                if (tres.output_id > 0 && show_tail) {
                    snprintf(entry, sizeof(entry), "#%d %s(%s%s | tail: \"%.64s\")",
                             tres.output_id, calls[ci].name, tres.summary,
                             tres.truncated ? " TRUNC" : "", tres.tail_line);
                } else if (tres.output_id > 0) {
                    snprintf(entry, sizeof(entry), "#%d %s(%s%s)",
                             tres.output_id, calls[ci].name, tres.summary,
                             tres.truncated ? " TRUNC" : "");
                } else {
                    snprintf(entry, sizeof(entry), "%s(%s)", calls[ci].name, tres.summary);
                }
                if (receipt.len + strlen(entry) + 4 < 680) {
                    if (receipt.len > 0) pr_buf_puts(&receipt, "; ");
                    pr_buf_puts(&receipt, entry);
                }
            }

            /* Update live UI tool card */
            pthread_mutex_lock(&ipc->mu);
            if (exec_idx >= 0 && ipc->n_turns > 0 &&
                ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT &&
                exec_idx < ipc->turns[ipc->n_turns - 1].n_tool_execs) {
                PrToolExec *te = &ipc->turns[ipc->n_turns - 1].tool_execs[exec_idx];
                snprintf(te->summary, sizeof(te->summary), "%s", tres.summary);
                snprintf(te->jump_path, sizeof(te->jump_path), "%s", tres.jump_path);
                te->jump_line = tres.jump_line;
                te->status = tres.ok ? PR_TOOL_DONE : PR_TOOL_ERROR;
                te->is_diff = tres.is_diff;
                te->elapsed_ms = tres.elapsed_ms;
                te->expanded = tres.is_diff; /* Auto-expand diffs inside Trace panel */
                if (tres.output.data && tres.output.len > 0) {
                    size_t plen = tres.output.len < 2400 ? tres.output.len : 2400;
                    pr_str_append(&te->preview, tres.output.data, plen);
                }
            }
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);

            /* Encode [TOOL_RESULTS] ... [/TOOL_RESULTS] into batched TokVec */
            PrBuf body = {0};
            /* Once per compaction cycle, add a gentle context-pressure hint when KV >= 70%
             * INSIDE the tool result content so [TOOL_RESULTS] JSON stays strictly valid. */
            if (ci == n_calls - 1 && !kv_warn_sent) {
                pthread_mutex_lock(&ipc->mu);
                uint32_t wpos = ipc->pos;
                uint32_t wmseq = ipc->max_seq ? ipc->max_seq : 32768u;
                bool has_memories = (ipc->tools.n_mounted_memories > 0);
                pthread_mutex_unlock(&ipc->mu);
                if (wpos >= (wmseq * PR_WARN_CTX_PCT / 100u)) {
                    uint32_t pct = (uint32_t)((wpos * 100u) / wmseq);
                    if (has_memories) {
                        pr_buf_printf(&tres.output,
                                      "\n\n[Context notice: %u / %u tokens (%u%%). Before auto-compaction (~84%%), "
                                      "save any key findings you'll need with save_memory (append=true for running entries), "
                                      "or call unload_memory on finished memories to free space.]",
                                      wpos, wmseq, pct);
                    } else {
                        pr_buf_printf(&tres.output,
                                      "\n\n[Context notice: %u / %u tokens (%u%%). Before auto-compaction (~84%%), "
                                      "save any key findings you'll need with save_memory (append=true for running entries).]",
                                      wpos, wmseq, pct);
                    }
                    kv_warn_sent = true;
                }
            }

            if (calls[ci].call_id[0]) {
                pr_buf_printf(&body, "{\"call_id\":\"%s\",\"content\":", calls[ci].call_id);
                pr_buf_json_str(&body, tres.output.data ? tres.output.data : "", tres.output.len);
                pr_buf_puts(&body, "}");
            } else {
                pr_buf_append(&body, tres.output.data ? tres.output.data : "", tres.output.len);
            }

            tokvec_push(&res_ids, TOK_TOOL_RES);
            if (!rpc_tokenize(ipc, body.data, body.len, &res_ids)) {
                tool_tok_failed = true;
                pr_buf_free(&body);
                pr_tool_result_free(&tres);
                break;
            }
            if (tres.attach_image_path[0]) {
                /* Flush accumulated tokens, inject native Pixtral visual tokens, then close [/TOOL_RESULTS] */
                if (res_ids.len > 0) {
                    if (!rpc_append_ids(ipc, res_ids.data, res_ids.len, false)) {
                        tool_tok_failed = true;
                        pr_buf_free(&body);
                        pr_tool_result_free(&tres);
                        break;
                    }
                    res_ids.len = 0;
                }
                if (!rpc_append_image(ipc, tres.attach_image_path, tres.attach_image_page, 896u)) {
                    if (ipc_kv_lost(ipc)) {
                        tool_tok_failed = true;
                        pr_buf_free(&body);
                        pr_tool_result_free(&tres);
                        break;
                    }
                    const char *vfail = "\n[Error: vision encoder unavailable on engine (run make repack-vision)]";
                    if (!rpc_tokenize(ipc, vfail, strlen(vfail), &res_ids)) {
                        tool_tok_failed = true;
                        pr_buf_free(&body);
                        pr_tool_result_free(&tres);
                        break;
                    }
                }
            }
            tokvec_push(&res_ids, TOK_TOOL_RES_END);
            pr_buf_free(&body);
            pr_tool_result_free(&tres);
        }

        for (int ci = 0; ci < n_calls; ci++) pr_tool_call_free(&calls[ci]);

        if (tool_tok_failed) {
            tokvec_free(&res_ids);
            pthread_mutex_lock(&ipc->mu);
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Error: failed to tokenize tool result — turn stopped");
            pthread_mutex_unlock(&ipc->mu);
            pr_plat_wakeup(ipc->plat);
            break;
        }

        if (ipc_is_cancelled_cb(ipc)) {
            tokvec_free(&res_ids);
            break;
        }

        /* Dynamic KV headroom check (NEVER emit an orphan [/TOOL_RESULTS] when pos is high!) */
        if (res_ids.len > 0) {
            pthread_mutex_lock(&ipc->mu);
            uint32_t cur_pos = ipc->pos;
            uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
            pthread_mutex_unlock(&ipc->mu);
            uint32_t safe_prefill = (mseq > 1536u) ? (mseq - 1536u) : mseq;

            /* If earlier tool steps in THIS turn fill KV, evict them mid-turn to make room! */
            if (cur_pos + res_ids.len > safe_prefill && gc_tools && tool_steps > 1 && last_step_end > tool_trace_start) {
                uint32_t evicted = 0;
                if (rpc_kv_evict(ipc, tool_trace_start, last_step_end, &evicted) && evicted > 0) {
                    pthread_mutex_lock(&ipc->mu);
                    shift_kv_slots_after_evict(ipc, tool_trace_start, evicted);
                    ipc->total_tool_gc += evicted;
                    cur_pos = ipc->pos;
                    if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
                        ipc->turns[ipc->n_turns - 1].tool_gc_evicted += evicted;
                        ipc->turns[ipc->n_turns - 1].kv_end = ipc->pos;
                    }
                    pthread_mutex_unlock(&ipc->mu);
                    last_step_end = tool_trace_start;
                }
            }

            /* If still tight after mid-turn tool_gc, auto-compact and continue from fresh KV
             * (never append a dangling [TOOL_RESULTS] after compaction removes [TOOL_CALLS]!). */
            if (cur_pos + res_ids.len > safe_prefill) {
                if (perform_compaction(ipc, "tool result would exceed context", false, 1)) {
                    tokvec_free(&res_ids);
                    tool_trace_start = ipc_get_pos(ipc);
                    last_step_end = tool_trace_start;
                    kv_warn_sent = false;
                    continue;
                } else if (ipc_kv_lost(ipc)) {
                    tokvec_free(&res_ids);
                    break;
                }
            }

            if (cur_pos + res_ids.len > safe_prefill) {
                size_t allow = (safe_prefill > cur_pos + 32u) ? (safe_prefill - cur_pos - 32u) : 0;
                if (allow >= 96u) {
                    /* Keep opening TOK_TOOL_RES + prefix intact and close cleanly with TOK_TOOL_RES_END */
                    res_ids.len = allow;
                    tokvec_push(&res_ids, TOK_TOOL_RES_END);
                } else {
                    /* KV window is genuinely full — do NOT append corrupt orphan [/TOOL_RESULTS]! */
                    tokvec_free(&res_ids);
                    pthread_mutex_lock(&ipc->mu);
                    if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
                        PrTurn *at = &ipc->turns[ipc->n_turns - 1];
                        char warn[320];
                        snprintf(warn, sizeof(warn),
                                 "\n[Context window full (%u / %u tokens) — cannot feed tool results back to Nano. "
                                 "Click Compact Now below (or type /compact) to free space and continue.]",
                                 cur_pos, mseq);
                        pr_str_append(&at->text, warn, strlen(warn));
                    }
                    snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                             "Context full (%u/%u) — click Compact Now", cur_pos, mseq);
                    pthread_mutex_unlock(&ipc->mu);
                    pr_plat_wakeup(ipc->plat);
                    break;
                }
            }
            bool app_ok = rpc_append_ids(ipc, res_ids.data, res_ids.len, false);
            tokvec_free(&res_ids);
            if (!app_ok) break;
        } else {
            tokvec_free(&res_ids);
        }
        /* If Nano called pin_file/unpin_file or load_memory/unload_memory/save_memory in this step,
         * sync .prkv immediately and protect mounted slices from tool_gc */
        pthread_mutex_lock(&ipc->mu);
        bool do_pins_sync = ipc->tools.pins_dirty;
        bool do_mems_sync = ipc->tools.memory_mounts_dirty;
        pthread_mutex_unlock(&ipc->mu);
        if (do_pins_sync || do_mems_sync) {
            if (do_pins_sync) sync_pinned_files_kv(ipc, false);
            if (do_mems_sync) sync_mounted_memories_kv(ipc, false);
            pthread_mutex_lock(&ipc->mu);
            bool lost_mid = ipc->kv_needs_sync;
            uint32_t post_sync_pos = ipc->pos;
            pthread_mutex_unlock(&ipc->mu);
            if (lost_mid) break;
            tool_trace_start = post_sync_pos;
        }
        last_step_end = ipc_get_pos(ipc);
    }

    /* 1-Turn-Lag sub-5ms tool_gc:
     *   1. First evict the PREVIOUS turn's deferred tool trace (which stayed live in KV during
     *      this turn so immediate follow-up questions saw exact verbatim stdout/file lines!).
     *   2. Keep the CURRENT turn's tool trace hot for the next turn unless KV >= 14K tokens.
     *   Skip completely if live KV was lost mid-turn (kv_needs_sync) so stale positions are never evicted! */
    bool kv_lost = false;
    pthread_mutex_lock(&ipc->mu);
    kv_lost = ipc->kv_needs_sync;
    if (kv_lost) {
        ipc->has_pending_gc = false;
        ipc->pending_gc_heavy = false;
        ipc->pending_gc_receipt[0] = '\0';
    }
    pthread_mutex_unlock(&ipc->mu);

    if (gc_tools && !kv_lost && !ipc_is_cancelled_cb(ipc)) {
        bool do_prev_gc = false;
        bool pg_heavy = false;
        uint32_t pg_start = 0, pg_end = 0;
        int pg_turn = -1;
        char pg_receipt[768] = {0};

        pthread_mutex_lock(&ipc->mu);
        if (ipc->has_pending_gc && ipc->pending_gc_end > ipc->pending_gc_start &&
            ipc->pending_gc_end <= ipc->pos) {
            do_prev_gc = true;
            pg_heavy = ipc->pending_gc_heavy;
            pg_start = ipc->pending_gc_start;
            pg_end = ipc->pending_gc_end;
            pg_turn = ipc->pending_gc_turn_idx;
            strncpy(pg_receipt, ipc->pending_gc_receipt, sizeof(pg_receipt) - 1);
            ipc->has_pending_gc = false;
            ipc->pending_gc_heavy = false;
            ipc->pending_gc_receipt[0] = '\0';
        }
        pthread_mutex_unlock(&ipc->mu);

        if (do_prev_gc) {
            uint32_t evicted = 0;
            if (rpc_kv_evict(ipc, pg_start, pg_end, &evicted) && evicted > 0) {
                if (tool_trace_start >= pg_end) tool_trace_start -= evicted;
                if (last_step_end >= pg_end)    last_step_end -= evicted;
                pthread_mutex_lock(&ipc->mu);
                shift_kv_slots_after_evict(ipc, pg_start, evicted);
                ipc->total_tool_gc += evicted;
                if (pg_turn >= 0 && pg_turn < ipc->n_turns && ipc->turns[pg_turn].role == PR_TURN_ASSISTANT) {
                    ipc->turns[pg_turn].tool_gc_evicted += evicted;
                }
                if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
                    PrTurn *ct = &ipc->turns[ipc->n_turns - 1];
                    if (ct->kv_start >= pg_end) ct->kv_start -= evicted;
                    ct->kv_end = ipc->pos;
                }
                if (pg_receipt[0]) {
                    if (pg_heavy && evicted >= 6000u && !saved_mem_this_turn) {
                        snprintf(ipc->last_tool_receipt, sizeof(ipc->last_tool_receipt),
                                 "%.580s (Heavy exploration outputs evicted — if you discovered a reusable workspace map or rules, call save_memory.)",
                                 pg_receipt);
                    } else {
                        snprintf(ipc->last_tool_receipt, sizeof(ipc->last_tool_receipt), "%s", pg_receipt);
                    }
                }
                pthread_mutex_unlock(&ipc->mu);
            }
        }

        if (tool_steps > 0 && last_step_end > tool_trace_start) {
            bool heavy_unrecorded = (tool_steps >= 4 && !saved_mem_this_turn && !kv_warn_sent);
            if (ipc_get_pos(ipc) >= 14000u) {
                /* High KV pressure: evict current turn immediately to preserve headroom */
                uint32_t evicted = 0;
                if (rpc_kv_evict(ipc, tool_trace_start, last_step_end, &evicted) && evicted > 0) {
                    pthread_mutex_lock(&ipc->mu);
                    shift_kv_slots_after_evict(ipc, tool_trace_start, evicted);
                    ipc->total_tool_gc += evicted;
                    if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
                        ipc->turns[ipc->n_turns - 1].tool_gc_evicted += evicted;
                        ipc->turns[ipc->n_turns - 1].kv_end = ipc->pos;
                    }
                    if (receipt.data && receipt.len > 0) {
                        if (heavy_unrecorded && evicted >= 6000u) {
                            snprintf(ipc->last_tool_receipt, sizeof(ipc->last_tool_receipt),
                                     "%.580s (Heavy exploration outputs evicted — if you discovered a reusable workspace map or rules, call save_memory.)",
                                     receipt.data);
                        } else {
                            snprintf(ipc->last_tool_receipt, sizeof(ipc->last_tool_receipt), "%s", receipt.data);
                        }
                    }
                    pthread_mutex_unlock(&ipc->mu);
                }
            } else {
                /* Keep current turn's verbatim tool outputs live in KV for the next follow-up turn */
                pthread_mutex_lock(&ipc->mu);
                ipc->has_pending_gc = true;
                ipc->pending_gc_heavy = heavy_unrecorded;
                ipc->pending_gc_start = tool_trace_start;
                ipc->pending_gc_end = last_step_end;
                ipc->pending_gc_turn_idx = ipc->n_turns - 1;
                if (receipt.data && receipt.len > 0) {
                    snprintf(ipc->pending_gc_receipt, sizeof(ipc->pending_gc_receipt), "%s", receipt.data);
                } else {
                    ipc->pending_gc_receipt[0] = '\0';
                }
                pthread_mutex_unlock(&ipc->mu);
            }
        }
    }
    pr_buf_free(&receipt);

finish:
    /* Commit session .prckpt synchronously BEFORE signaling UI to write session .json */
    (void)commit_session_ckpt_sync(ipc);

    pthread_mutex_lock(&ipc->mu);
    if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
        PrTurn *at = &ipc->turns[ipc->n_turns - 1];
        pr_str_clear(&at->streaming_tools);
        if (at->text.len == 0 && !ipc->cancel_requested) {
            uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
            char diag[320];
            if (ipc->pos >= (mseq > 3072u ? mseq - 3072u : mseq)) {
                snprintf(diag, sizeof(diag),
                         "[Turn stopped with no output — KV context is nearly full (%u / %u tokens). "
                         "Click Compact Now (or type /compact) to free space and continue.]",
                         ipc->pos, mseq);
            } else if (ipc->sock_fd < 0) {
                snprintf(diag, sizeof(diag), "[Turn stopped: disconnected from engine.]");
            } else {
                snprintf(diag, sizeof(diag),
                         "[Model ended turn without a text reply (pos %u / %u; status: %s). "
                         "Inspect Trace or run /compact.]",
                         ipc->pos, mseq, ipc->status_msg);
            }
            pr_str_append(&at->text, diag, strlen(diag));
        }
    }
    ipc->agent_busy = false;
    ipc->cancel_requested = false;
    ipc->turn_finished_flag = true;
    if (ipc->sock_fd >= 0) ipc->state = PR_CONN_READY;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return NULL;
}

/* ---------- Public API ---------- */

void pr_ipc_init(PrIpc *ipc, PrPlatform *plat, const char *sock_path, const char *workspace_root) {
    signal(SIGPIPE, SIG_IGN);
    memset(ipc, 0, sizeof(*ipc));
    pthread_mutex_init(&ipc->mu, NULL);
    pthread_cond_init(&ipc->rpc_cv, NULL);
    ipc->plat = plat;
    ipc->sock_fd = -1;
    ipc->spawned_pid = -1;
    ipc->spawn_max_seq = 65536;
    ipc->max_seq = 65536;
    ipc->cache_chunks = 48;
    ipc->cache_max_chunks = 56;
    ipc->gc_think = true;
    ipc->gc_tools = true;
    ipc->tools_enabled = true;
    ipc->think_budget = 512;
    ipc->max_tokens = 2560;
    ipc->temp = 0.25f;
    strncpy(ipc->sock_path, sock_path ? sock_path : "/tmp/poisson-rouge.sock", sizeof(ipc->sock_path) - 1);
    strncpy(ipc->effort, "low", sizeof(ipc->effort) - 1);
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Nano asleep (0 MiB) — click Wake Nano when needed");

    pr_tools_init(&ipc->tools, workspace_root ? workspace_root : ".", false);
    ipc->tools.is_cancelled = ipc_is_cancelled_cb;
    ipc->tools.cancel_ud = ipc;
}

void pr_ipc_destroy(PrIpc *ipc) {
    pr_ipc_disconnect(ipc, true);
    pthread_t join_agent;
    bool do_join_agent = false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_joinable) {
        join_agent = ipc->agent_th;
        ipc->agent_joinable = false;
        do_join_agent = true;
    }
    pthread_mutex_unlock(&ipc->mu);
    if (do_join_agent && !pthread_equal(pthread_self(), join_agent)) {
        pthread_join(join_agent, NULL);
    }
    pr_tools_destroy(&ipc->tools);
    for (int i = 0; i < ipc->n_turns; i++) turn_free(&ipc->turns[i]);
    pr_str_free(&ipc->kv_history_dump);
    pr_str_free(&ipc->rpc_last_line);
    pr_str_free(&ipc->compact_buf);
    pthread_cond_destroy(&ipc->rpc_cv);
    pthread_mutex_destroy(&ipc->mu);
}

bool pr_ipc_set_workspace(PrIpc *ipc, const char *workspace_root) {
    if (!ipc) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy || ipc->turn_finished_flag) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Wait for Nano to finish before switching workspace");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    pr_tools_set_workspace(&ipc->tools, workspace_root);
    ipc->base_initialized = false;
    pthread_mutex_unlock(&ipc->mu);
    return true;
}

void pr_ipc_set_read_only(PrIpc *ipc, bool read_only) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->tools.read_only_mode != read_only) {
        ipc->tools.read_only_mode = read_only;
        ipc->base_initialized = false;
    }
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_set_tools_enabled(PrIpc *ipc, bool enabled) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->tools_enabled != enabled) {
        ipc->tools_enabled = enabled;
        ipc->tools.tools_enabled = enabled;
        ipc->base_initialized = false;
    }
    pthread_mutex_unlock(&ipc->mu);
}

bool pr_ipc_connect(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    bool already = (ipc->sock_fd >= 0);
    pthread_mutex_unlock(&ipc->mu);
    if (already) return true;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, ipc->sock_path, sizeof(addr.sun_path) - 1);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        pthread_mutex_lock(&ipc->mu);
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "No daemon at %s (click Wake Nano)", ipc->sock_path);
        pthread_mutex_unlock(&ipc->mu);
        return false;
    }

    int sockbuf = 262144;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sockbuf, sizeof(sockbuf));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sockbuf, sizeof(sockbuf));

    pthread_t old_reader;
    bool join_old = false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->reader_joinable) {
        old_reader = ipc->reader_th;
        ipc->reader_joinable = false;
        join_old = true;
    }
    pthread_mutex_unlock(&ipc->mu);
    if (join_old && !pthread_equal(pthread_self(), old_reader)) {
        pthread_join(old_reader, NULL);
    }

    pthread_mutex_lock(&ipc->mu);
    ipc->sock_fd = fd;
    ipc->state = PR_CONN_READY;
    ipc->restore_in_flight = false;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Connected to %s", ipc->sock_path);
    if (pthread_create(&ipc->reader_th, NULL, ipc_reader_main, ipc) == 0) {
        ipc->reader_joinable = true;
    }
    pthread_mutex_unlock(&ipc->mu);

    pr_ipc_request_status(ipc);
    return true;
}

typedef struct {
    PrIpc   *ipc;
    uint32_t max_seq;
    char     binary[256];
    char     model_dir[256];
    char     metallib[256];
    char     tekken[256];
    char     profile[256];
} SpawnArgs;

static void *spawn_wait_thread(void *arg) {
    SpawnArgs *sa = (SpawnArgs *)arg;
    PrIpc *ipc = sa->ipc;

    unlink(ipc->sock_path);
    pid_t pid = fork();
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        char max_seq_arg[32];
        snprintf(max_seq_arg, sizeof(max_seq_arg), "%u", sa->max_seq ? sa->max_seq : 65536u);
        const char *argv[24];
        int ac = 0;
        argv[ac++] = sa->binary;
        argv[ac++] = "--serve-sock";
        argv[ac++] = ipc->sock_path;
        argv[ac++] = "--model-dir";
        argv[ac++] = sa->model_dir;
        argv[ac++] = "--metallib";
        argv[ac++] = sa->metallib;
        argv[ac++] = "--tekken";
        argv[ac++] = sa->tekken;
        argv[ac++] = "--chunks";
        argv[ac++] = "48";
        argv[ac++] = "--max-chunks";
        argv[ac++] = "56";
        argv[ac++] = "--max-seq";
        argv[ac++] = max_seq_arg;
        argv[ac++] = "--spec-draft";
        argv[ac++] = "4";
        argv[ac++] = "--mtp-depth";
        argv[ac++] = "1";
        if (sa->profile[0] && access(sa->profile, R_OK) == 0) {
            argv[ac++] = "--profile";
            argv[ac++] = sa->profile;
        }
        argv[ac] = NULL;
        execv(sa->binary, (char *const *)argv);
        _exit(127);
    }

    if (pid > 0) {
        pthread_mutex_lock(&ipc->mu);
        ipc->spawned_pid = pid;
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Loading 95.2B weights (pid %d)...", (int)pid);
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);

        bool reaped = false;
        for (int tries = 0; tries < 1200; tries++) {
            pthread_mutex_lock(&ipc->mu);
            bool stop = ipc->spawn_cancel;
            pthread_mutex_unlock(&ipc->mu);
            if (stop) {
                free(sa);
                return NULL;
            }
            if (pr_ipc_connect(ipc)) {
                free(sa);
                return NULL;
            }
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == pid) {
                reaped = true;
                break;
            }
            usleep(50000);
        }
        if (!reaped) {
            kill(pid, SIGTERM);
            usleep(100000);
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == 0) {
                kill(pid, SIGKILL);
                (void)waitpid(pid, &st, 0);
            }
        }
        pthread_mutex_lock(&ipc->mu);
        if (ipc->spawned_pid == pid) ipc->spawned_pid = -1;
        pthread_mutex_unlock(&ipc->mu);
    }

    pthread_mutex_lock(&ipc->mu);
    ipc->state = PR_CONN_OFFLINE;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Failed to spawn %s", sa->binary);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    free(sa);
    return NULL;
}

bool pr_ipc_spawn_and_connect(PrIpc *ipc, const char *binary, const char *model_dir,
                              const char *metallib, const char *tekken, const char *profile) {
    pthread_mutex_lock(&ipc->mu);
    bool already = (ipc->sock_fd >= 0);
    pthread_mutex_unlock(&ipc->mu);
    if (already) return true;
    if (pr_ipc_connect(ipc)) return true;

    SpawnArgs *sa = calloc(1, sizeof(*sa));
    if (!sa) return false;
    sa->ipc = ipc;
    pthread_mutex_lock(&ipc->mu);
    sa->max_seq = ipc->spawn_max_seq ? ipc->spawn_max_seq : 65536u;
    pthread_mutex_unlock(&ipc->mu);
    strncpy(sa->binary, binary, sizeof(sa->binary) - 1);
    strncpy(sa->model_dir, model_dir, sizeof(sa->model_dir) - 1);
    strncpy(sa->metallib, metallib, sizeof(sa->metallib) - 1);
    strncpy(sa->tekken, tekken, sizeof(sa->tekken) - 1);
    if (profile) strncpy(sa->profile, profile, sizeof(sa->profile) - 1);

    pthread_t old_spawn;
    bool join_old = false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->spawn_joinable) {
        ipc->spawn_cancel = true;
        old_spawn = ipc->spawn_th;
        ipc->spawn_joinable = false;
        join_old = true;
    }
    pthread_mutex_unlock(&ipc->mu);
    if (join_old && !pthread_equal(pthread_self(), old_spawn)) {
        pthread_join(old_spawn, NULL);
    }

    pthread_mutex_lock(&ipc->mu);
    ipc->spawn_cancel = false;
    ipc->state = PR_CONN_SPAWNING;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Spawning Nano (%uK context)...", sa->max_seq / 1024u);
    if (pthread_create(&ipc->spawn_th, NULL, spawn_wait_thread, sa) == 0) {
        ipc->spawn_joinable = true;
    } else {
        ipc->state = PR_CONN_OFFLINE;
        free(sa);
        pthread_mutex_unlock(&ipc->mu);
        return false;
    }
    pthread_mutex_unlock(&ipc->mu);
    return true;
}

void pr_ipc_disconnect(PrIpc *ipc, bool kill_spawned) {
    pthread_t join_spawn, join_reader;
    bool do_join_spawn = false, do_join_reader = false;

    pthread_mutex_lock(&ipc->mu);
    ipc->cancel_requested = true;
    ipc->spawn_cancel = true;
    if (ipc->spawn_joinable) {
        join_spawn = ipc->spawn_th;
        ipc->spawn_joinable = false;
        do_join_spawn = true;
    }
    if (ipc->reader_joinable) {
        join_reader = ipc->reader_th;
        ipc->reader_joinable = false;
        do_join_reader = true;
    }
    if (ipc->sock_fd >= 0) {
        if (kill_spawned && ipc->spawned_pid > 0) {
            const char *q = "{\"op\":\"shutdown\"}\n";
            (void)write(ipc->sock_fd, q, strlen(q));
        }
        /* Wake reader_th with SHUT_RDWR before closing so read(fd) never races close(fd) */
        shutdown(ipc->sock_fd, SHUT_RDWR);
        if (!do_join_reader) {
            close(ipc->sock_fd);
            ipc->sock_fd = -1;
        }
    }
    pid_t sp = ipc->spawned_pid;
    if (kill_spawned) ipc->spawned_pid = -1;
    ipc->state = PR_CONN_OFFLINE;
    pthread_cond_broadcast(&ipc->rpc_cv);
    pthread_mutex_unlock(&ipc->mu);

    if (do_join_spawn && !pthread_equal(pthread_self(), join_spawn)) {
        pthread_join(join_spawn, NULL);
    }
    if (do_join_reader && !pthread_equal(pthread_self(), join_reader)) {
        pthread_join(join_reader, NULL);
    }

    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0) {
        close(ipc->sock_fd);
        ipc->sock_fd = -1;
    }
    pthread_mutex_unlock(&ipc->mu);

    if (kill_spawned && sp > 0) {
        bool reaped = false;
        for (int i = 0; i < 20; i++) {
            if (waitpid(sp, NULL, WNOHANG) == sp) { reaped = true; break; }
            if (i == 3) kill(sp, SIGTERM);
            usleep(50000);
        }
        if (!reaped) {
            kill(sp, SIGKILL);
            (void)waitpid(sp, NULL, 0);
        }
    }
}

bool pr_ipc_send_user_message_ex(PrIpc *ipc, const char *text, const char *image_path, int image_page) {
    if (!text || !text[0]) return false;
    /* Handle `/compact` slash command natively */
    if (strcmp(text, "/compact") == 0) {
        pthread_mutex_lock(&ipc->mu);
        bool can = (ipc->sock_fd >= 0 && !ipc->agent_busy && ipc->pos > 0);
        if (!can) {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     ipc->sock_fd < 0 ? "Nano is asleep — click Wake Nano first"
                                      : (ipc->agent_busy ? "Nano is busy — wait or click Stop"
                                                         : "Nothing in KV context to compact"));
        }
        pthread_mutex_unlock(&ipc->mu);
        if (!can) { pr_plat_wakeup(ipc->plat); return false; }
        pr_ipc_compact(ipc);
        return true;
    }
    if (strcmp(text, "/reset") == 0) {
        return pr_ipc_reset(ipc);
    }

    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd < 0) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Nano is asleep — click Wake Nano first");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    if (ipc->agent_busy) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Nano is busy — wait or click Stop");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    if (ipc->n_turns + 2 >= PR_MAX_TURNS) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Thread reached %d-turn limit — click + Thread to continue", PR_MAX_TURNS);
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    PrTurn *ut = &ipc->turns[ipc->n_turns++];
    memset(ut, 0, sizeof(*ut));
    ut->role = PR_TURN_USER;
    ut->kv_start = ipc->pos;
    if (image_path && image_path[0]) {
        const char *bn = strrchr(image_path, '/');
        bn = bn ? (bn + 1) : image_path;
        char hdr[320];
        if (image_page > 0) snprintf(hdr, sizeof(hdr), "[IMG: %s (p.%d)]\n", bn, image_page);
        else                snprintf(hdr, sizeof(hdr), "[IMG: %s]\n", bn);
        pr_str_append(&ut->text, hdr, strlen(hdr));
    }
    pr_str_append(&ut->text, text, strlen(text));

    PrTurn *at = &ipc->turns[ipc->n_turns++];
    memset(at, 0, sizeof(*at));
    at->role = PR_TURN_ASSISTANT;
    at->cur_step = 1;
    at->active_think_idx = -1;

    ipc->agent_busy = true;
    ipc->cancel_requested = false;
    ipc->state = PR_CONN_PREFILLING;
    ipc->active_think_tokens = 0;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    AgentJob *job = calloc(1, sizeof(*job));
    if (!job) {
        pthread_mutex_lock(&ipc->mu);
        ipc->agent_busy = false;
        pthread_mutex_unlock(&ipc->mu);
        return false;
    }
    job->ipc = ipc;
    job->user_msg = strdup(text);
    job->image_path = (image_path && image_path[0]) ? strdup(image_path) : NULL;
    job->image_page = image_page;
    job->is_compact = false;

    pthread_t old_agent;
    bool join_old = false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_joinable) {
        old_agent = ipc->agent_th;
        ipc->agent_joinable = false;
        join_old = true;
    }
    pthread_mutex_unlock(&ipc->mu);
    if (join_old && !pthread_equal(pthread_self(), old_agent)) {
        pthread_join(old_agent, NULL);
    }

    bool started = false;
    pthread_mutex_lock(&ipc->mu);
    if (pthread_create(&ipc->agent_th, NULL, agent_worker_main, job) == 0) {
        ipc->agent_joinable = true;
        started = true;
    } else {
        ipc->agent_busy = false;
        free(job->user_msg);
        free(job->image_path);
        free(job);
    }
    pthread_mutex_unlock(&ipc->mu);
    return started;
}

bool pr_ipc_send_user_message(PrIpc *ipc, const char *text) {
    return pr_ipc_send_user_message_ex(ipc, text, NULL, 0);
}

void pr_ipc_compact(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd < 0 || ipc->agent_busy || ipc->pos == 0) {
        pthread_mutex_unlock(&ipc->mu);
        return;
    }
    ipc->agent_busy = true;
    ipc->cancel_requested = false;
    ipc->state = PR_CONN_PREFILLING;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    AgentJob *job = calloc(1, sizeof(*job));
    if (!job) {
        pthread_mutex_lock(&ipc->mu);
        ipc->agent_busy = false;
        pthread_mutex_unlock(&ipc->mu);
        return;
    }
    job->ipc = ipc;
    job->is_compact = true;

    pthread_t old_agent;
    bool join_old = false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_joinable) {
        old_agent = ipc->agent_th;
        ipc->agent_joinable = false;
        join_old = true;
    }
    pthread_mutex_unlock(&ipc->mu);
    if (join_old && !pthread_equal(pthread_self(), old_agent)) {
        pthread_join(old_agent, NULL);
    }

    pthread_mutex_lock(&ipc->mu);
    if (pthread_create(&ipc->agent_th, NULL, agent_worker_main, job) == 0) {
        ipc->agent_joinable = true;
    } else {
        ipc->agent_busy = false;
        free(job);
    }
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_cancel(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    ipc->cancel_requested = true;
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"cancel\"}\n";
        send_raw_line(ipc, c, strlen(c));
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Cancelling...");
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

bool pr_ipc_reset(PrIpc *ipc) {
    if (!ipc) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy || ipc->turn_finished_flag) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Wait for Nano to finish before resetting");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"reset\"}\n";
        send_raw_line(ipc, c, strlen(c));
    }
    for (int i = 0; i < ipc->n_turns; i++) turn_free(&ipc->turns[i]);
    ipc->n_turns = 0;
    ipc->pos = 0;
    ipc->sys_tokens = 0;
    ipc->base_initialized = false;
    pr_tools_clear_read_stamps(&ipc->tools);
    pr_tools_clear_memory_mounts(&ipc->tools, true);
    ipc->kv_needs_sync = false;
    ipc->restore_in_flight = false;
    ipc->last_ckpt_ok = false;
    ipc->pending_restore_ckpt[0] = '\0';
    ipc->active_think_tokens = 0;
    ipc->total_think_gc = 0;
    ipc->total_tool_gc = 0;
    ipc->last_tool_receipt[0] = '\0';
    ipc->has_pending_gc = false;
    ipc->pending_gc_receipt[0] = '\0';
    pr_str_clear(&ipc->kv_history_dump);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return true;
}

void pr_ipc_request_status(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"status\"}\n";
        send_raw_line(ipc, c, strlen(c));
    }
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_request_history(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"history\"}\n";
        send_raw_line(ipc, c, strlen(c));
    }
    pthread_mutex_unlock(&ipc->mu);
}

bool pr_ipc_checkpoint(PrIpc *ipc, const char *path) {
    if (!ipc || !path || !path[0]) return false;
    bool sent = false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0) {
        PrStr cmd = {0};
        pr_str_append(&cmd, "{\"op\":\"checkpoint\",\"path\":", 26);
        json_append_escaped(&cmd, path, strlen(path));
        pr_str_append(&cmd, "}\n", 2);
        sent = send_raw_line(ipc, cmd.data, cmd.len);
        pr_str_free(&cmd);
        if (!sent) {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Warning: failed to send checkpoint request to engine");
        }
    }
    pthread_mutex_unlock(&ipc->mu);
    if (!sent) pr_plat_wakeup(ipc->plat);
    return sent;
}

bool pr_ipc_restore(PrIpc *ipc, const char *path) {
    if (!ipc || !path || !path[0]) return false;
    bool sent = false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0 && !ipc->agent_busy && !ipc->turn_finished_flag) {
        PrStr cmd = {0};
        pr_str_append(&cmd, "{\"op\":\"restore\",\"path\":", 23);
        json_append_escaped(&cmd, path, strlen(path));
        pr_str_append(&cmd, "}\n", 2);
        sent = send_raw_line(ipc, cmd.data, cmd.len);
        pr_str_free(&cmd);
        if (sent) {
            /* Do NOT clear kv_needs_sync optimistically — wait for engine ok/err */
            ipc->restore_in_flight = true;
            ipc->pending_restore_ckpt[0] = '\0';
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Restoring session KV...");
        } else {
            ipc->kv_needs_sync = true;
            snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                     "Warning: failed to send restore request — will resync context");
        }
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return sent;
}

void pr_ipc_set_session_ckpt(PrIpc *ipc, const char *path) {
    if (!ipc) return;
    pthread_mutex_lock(&ipc->mu);
    if (path && path[0]) {
        snprintf(ipc->active_ckpt_path, sizeof(ipc->active_ckpt_path), "%s", path);
    } else {
        ipc->active_ckpt_path[0] = '\0';
    }
    pthread_mutex_unlock(&ipc->mu);
}

bool pr_ipc_sleep_engine(PrIpc *ipc) {
    if (!ipc) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy || ipc->turn_finished_flag) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Stop Nano before sleeping engine");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"shutdown\"}\n";
        send_raw_line(ipc, c, strlen(c));
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Nano asleep (0 MiB) — click Wake Nano when needed");
    }
    ipc->base_initialized = false;
    pr_tools_clear_pin_mounts(&ipc->tools);
    pr_tools_clear_memory_mounts(&ipc->tools, false);
    if (ipc->n_turns > 0) ipc->kv_needs_sync = true;
    pthread_mutex_unlock(&ipc->mu);
    pr_ipc_disconnect(ipc, true);
    return true;
}

bool pr_ipc_is_pinned(PrIpc *ipc, const char *rel_path) {
    if (!ipc || !rel_path || !rel_path[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    bool pinned = (pr_tools_find_pin(&ipc->tools, rel_path) >= 0);
    pthread_mutex_unlock(&ipc->mu);
    return pinned;
}

bool pr_ipc_toggle_pin(PrIpc *ipc, const char *rel_path, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!ipc || !rel_path || !rel_path[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy) {
        if (err && err_cap) snprintf(err, err_cap, "Wait for Nano to finish before changing pins");
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Wait for Nano to finish before changing pins");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    bool was_pinned = (pr_tools_find_pin(&ipc->tools, rel_path) >= 0);
    bool ok = false;
    if (was_pinned) {
        ok = pr_tools_unpin_file(&ipc->tools, rel_path);
        if (ok) snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Unpinned %s", rel_path);
        else snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Failed to unpin %s", rel_path);
    } else {
        ok = pr_tools_pin_file(&ipc->tools, rel_path, err, err_cap);
        if (ok) {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Pinned %s (mounts via .prkv on next turn)", rel_path);
        } else if (err && err[0]) {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "%s", err);
        }
    }
    if (ok && ipc->pos <= ipc->sys_tokens) ipc->base_initialized = false;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return ok;
}

bool pr_ipc_toggle_memory_load(PrIpc *ipc, const char *name_or_slug) {
    if (!ipc || !name_or_slug || !name_or_slug[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Wait for Nano to finish before changing loaded memories");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    bool is_loaded = (pr_tools_find_mounted_memory(&ipc->tools, name_or_slug) >= 0);
    bool ok = false;
    if (is_loaded) {
        ok = pr_tools_unload_memory(&ipc->tools, name_or_slug);
    } else {
        char err[128] = {0};
        ok = pr_tools_load_memory(&ipc->tools, name_or_slug, err, sizeof(err));
        if (!ok && err[0]) snprintf(ipc->status_msg, sizeof(ipc->status_msg), "%s", err);
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return ok;
}

bool pr_ipc_delete_memory(PrIpc *ipc, const char *name_or_slug) {
    if (!ipc || !name_or_slug || !name_or_slug[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Wait for Nano to finish before deleting memories");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    bool ok = pr_tools_delete_memory(&ipc->tools, name_or_slug);
    if (!ok) {
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Failed to delete memory");
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return ok;
}

void pr_ipc_set_spawn_max_seq(PrIpc *ipc, uint32_t max_seq) {
    if (!ipc || max_seq < 4096u || max_seq > 131072u) return;
    pthread_mutex_lock(&ipc->mu);
    ipc->spawn_max_seq = max_seq;
    if (ipc->sock_fd < 0) ipc->max_seq = max_seq;
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_set_active_note(PrIpc *ipc, const char *rel_path) {
    pthread_mutex_lock(&ipc->mu);
    if (rel_path && rel_path[0]) {
        snprintf(ipc->active_note_rel, sizeof(ipc->active_note_rel), "%s", rel_path);
    } else {
        ipc->active_note_rel[0] = '\0';
    }
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_set_effort(PrIpc *ipc, const char *effort) {
    pthread_mutex_lock(&ipc->mu);
    if (effort && (strcmp(effort, "low") == 0 || strcmp(effort, "high") == 0 || strcmp(effort, "max") == 0)) {
        strncpy(ipc->effort, effort, sizeof(ipc->effort) - 1);
    }
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_note_tool_mutation(PrIpc *ipc, const char *tool_name, const PrToolResult *tres) {
    if (!ipc || !tool_name || !tool_name[0]) return;
    bool may_mutate =
        strcmp(tool_name, "write_file") == 0 ||
        strcmp(tool_name, "edit_file") == 0 ||
        strcmp(tool_name, "bash") == 0 ||
        strcmp(tool_name, "bash_status") == 0 ||
        strcmp(tool_name, "save_memory") == 0 ||
        strcmp(tool_name, "pin_file") == 0 ||
        strcmp(tool_name, "unpin_file") == 0;
    if (!may_mutate) return;

    pthread_mutex_lock(&ipc->mu);
    ipc->workspace_dirty_flag = true;
    if ((strcmp(tool_name, "write_file") == 0 || strcmp(tool_name, "edit_file") == 0) &&
        tres && tres->ok && tres->jump_path[0] && ipc->n_workspace_reveal_rels < 8) {
        snprintf(ipc->workspace_reveal_rels[ipc->n_workspace_reveal_rels],
                 sizeof(ipc->workspace_reveal_rels[0]), "%s", tres->jump_path);
        ipc->n_workspace_reveal_rels++;
    }
    pthread_mutex_unlock(&ipc->mu);
}
