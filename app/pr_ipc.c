#define _DARWIN_C_SOURCE 1

#include "pr_ipc.h"

#include <stdarg.h>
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
#include <time.h>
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

#define PR_TEMPERATURE         1.0   /* what Mistral recommends for this model, with the engine's min_p of 0.005 */
#define PR_WARN_CTX_PCT        70u
#define PR_COMPACT_SOFT_PCT    80u /* before a message */
#define PR_COMPACT_TASK_PCT    84u /* during a task */
#define PR_MAX_THINK_TOKENS    8192  /* per step: ends thinking that goes in circles in new words; the engine ends exact repeats itself */
#define PR_KEEP_STEPS_PCT      20u   /* of the context: the latest steps that a compaction during a task keeps word for word */
#define PR_SAME_STEPS_HINT     3     /* the same calls with the same results this often: tell Nano */
#define PR_SAME_STEPS_STOP     4     /* and if it goes on, stop */
#define PR_WAITING_MS          5000  /* a call that takes this long may be waiting for something: repeating it is fine */
#define PR_SAVE_ROOM           4096u /* free tokens Nano needs to save something before a compaction */
#define PR_NOTE_TOKENS         128u  /* a result up to this size takes no more than the note that would replace it */
#define PR_SUMMARY_TOKENS      4096u /* at most a quarter of it for thinking */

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

void pr_turn_free(PrTurn *t) {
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

bool pr_turns_reserve(PrTurn **turns, int *cap, int n) {
    if (n <= *cap) return true;
    int ncap = n < 16 ? 16 : n + n / 2;
    PrTurn *grown = realloc(*turns, (size_t)ncap * sizeof(PrTurn));
    if (!grown) return false;
    memset(grown + *cap, 0, (size_t)(ncap - *cap) * sizeof(PrTurn));
    *turns = grown;
    *cap = ncap;
    return true;
}

static PrToolExec *turn_add_tool_exec(PrTurn *t) {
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
    size_t lim = len;
    if (len > 220) for (lim = 220; lim > 0 && ((unsigned char)raw[lim] & 0xC0u) == 0x80u; lim--) {}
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

static uint32_t ipc_get_pos(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    uint32_t p = ipc->pos;
    pthread_mutex_unlock(&ipc->mu);
    return p;
}

bool pr_ipc_ckpt_tokens(const char *path, uint32_t *out_n_tokens) {
    if (out_n_tokens) *out_n_tokens = 0;
    if (!path || !path[0]) return false;
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    uint32_t hdr[3] = {0, 0, 0};
    size_t nr = fread(hdr, sizeof(uint32_t), 3, f);
    fclose(f);
    if (nr != 3 || hdr[0] != 0x54504B43U || hdr[1] != 1u) return false;
    if (out_n_tokens) *out_n_tokens = hdr[2];
    return true;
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

/* ---------- Context State ----------
 *
 * ctx_ready: the engine holds exactly this chat. When it is false, ctx_ckpt names the saved state that
 * restores it; if that is empty too, the chat is replayed from its text. Everything sent to the engine
 * that changes its context runs on the worker thread, and only the functions below change this state. */

/* ---------- What the top bar shows ---------- */

/* ---------- The Log: what happened in the chat, readable while Nano works and after a crash ----------
 * Only for reading: the app never restores anything from it. Every write goes to the file right away. */

typedef enum { LOG_OTHER, LOG_THINK, LOG_REPLY, LOG_CALLS } LogPart;

static void log_write_locked(PrIpc *ipc, const char *data, size_t len) {
    if (!ipc->active_log_path[0] || len == 0) return;
    int fd = open(ipc->active_log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    bool ok = fd >= 0;
    for (size_t done = 0; ok && done < len; ) {
        ssize_t n = write(fd, data + done, len - done);
        if (n > 0) done += (size_t)n;
        else if (n == 0 || errno != EINTR) ok = false;
    }
    int err = errno;
    if (fd >= 0) close(fd);
    ipc->log_midline = data[len - 1] != '\n';
    bool tell = !ok && !ipc->log_failed;
    ipc->log_failed = !ok;
    if (tell) pr_ipc_notice_locked(ipc, "Warning: cannot write the log of this chat: %s", strerror(err));
}

static void log_heading_locked(PrIpc *ipc, const char *title) {
    if (!ipc->active_log_path[0]) return;
    char when[32] = "";
    time_t now = time(NULL);
    struct tm tm;
    if (localtime_r(&now, &tm)) strftime(when, sizeof(when), "%Y-%m-%d %H:%M:%S", &tm);
    PrBuf b = {0};
    pr_buf_printf(&b, "%s\n=== %s  %s\n", ipc->log_midline ? "\n" : "", when, title);
    log_write_locked(ipc, b.data ? b.data : "", b.len);
    pr_buf_free(&b);
    ipc->log_part = LOG_OTHER;
}

static void log_entry_locked(PrIpc *ipc, const char *title, const char *text, size_t len) {
    log_heading_locked(ipc, title);
    log_write_locked(ipc, text ? text : "", text ? len : 0);
}

/* A piece of what Nano writes now */
static void log_stream_locked(PrIpc *ipc, LogPart part, int step, const char *s, size_t len) {
    if (ipc->log_part != (int)part) {
        char title[64];
        snprintf(title, sizeof(title), "%s (step %d)",
                 part == LOG_THINK ? "Nano thinks" : part == LOG_CALLS ? "Nano calls tools" : "Nano writes",
                 step > 0 ? step : 1);
        log_heading_locked(ipc, title);
        ipc->log_part = part;
    } else if (part == LOG_CALLS && len == 12 && memcmp(s, "[TOOL_CALLS]", 12) == 0) {
        log_write_locked(ipc, "\n", 1); /* one call per line */
    }
    log_write_locked(ipc, s, len);
}

/* A sentence of the app in Nano's reply */
static void add_app_note_locked(PrIpc *ipc, PrTurn *at, const char *note) {
    log_entry_locked(ipc, "Note of the app", note, strlen(note));
    if (at->text.len > 0) pr_str_append(&at->text, "\n\n", 2);
    pr_str_append(&at->text, note, strlen(note));
}

void pr_ipc_notice_locked(PrIpc *ipc, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ipc->notice, sizeof(ipc->notice), fmt, ap);
    va_end(ap);
    ipc->notice_t = pr_plat_time_sec();
    if (ipc->agent_busy) log_entry_locked(ipc, "Shown to the user", ipc->notice, strlen(ipc->notice));
    pr_plat_wakeup(ipc->plat);
}

void pr_ipc_notice(PrIpc *ipc, const char *msg) {
    pthread_mutex_lock(&ipc->mu);
    pr_ipc_notice_locked(ipc, "%s", msg);
    pthread_mutex_unlock(&ipc->mu);
}

/* 12345 -> "12,345" */
static void format_count(uint32_t n, char out[16]) {
    if (n >= 1000000u)   snprintf(out, 16, "%u,%03u,%03u", n / 1000000u, n / 1000u % 1000u, n % 1000u);
    else if (n >= 1000u) snprintf(out, 16, "%u,%03u", n / 1000u, n % 1000u);
    else                 snprintf(out, 16, "%u", n);
}

/* What Nano does right now. Worked out from the state every time, so it can't be out of date. */
void pr_ipc_activity_locked(const PrIpc *ipc, char *out, size_t cap) {
    const PrTurn *at = (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT)
                     ? &ipc->turns[ipc->n_turns - 1] : NULL;
    if (ipc->state == PR_CONN_OFFLINE)  { snprintf(out, cap, "Asleep"); return; }
    if (ipc->state == PR_CONN_SPAWNING) { snprintf(out, cap, "Loading the model"); return; }
    if (ipc->agent_busy && ipc->cancel_requested) { snprintf(out, cap, "Stopping"); return; }
    if (ipc->state == PR_CONN_READY && !ipc->agent_busy) {
        if (ipc->pos == 0 || ipc->max_seq == 0) snprintf(out, cap, "Ready");
        else snprintf(out, cap, "Ready · context %u%% full", (unsigned)((uint64_t)ipc->pos * 100u / ipc->max_seq));
        return;
    }
    if (ipc->state == PR_CONN_PREFILLING) {
        const char *what = ipc->doing ? ipc->doing : "Reading";
        if (ipc->read_total < 256u) { snprintf(out, cap, "%s", what); return; } /* too short to follow */
        char done[16], total[16];
        format_count(ipc->read_done, done);
        format_count(ipc->read_total, total);
        snprintf(out, cap, "%s · %s / %s tokens", what, done, total);
        return;
    }
    if (ipc->doing) { snprintf(out, cap, "%s", ipc->doing); return; }
    if (ipc->state == PR_CONN_TOOL_EXEC) {
        const char *tool = (at && at->n_tool_execs > 0) ? at->tool_execs[at->n_tool_execs - 1].name : "a tool";
        snprintf(out, cap, "Running %s", tool);
        return;
    }
    const char *what = (at && at->active_think_idx >= 0) ? "Thinking" : "Writing";
    if (ipc->last_tok_s > 0.1f) snprintf(out, cap, "%s · %.0f tok/s", what, (double)ipc->last_tok_s);
    else                        snprintf(out, cap, "%s", what);
}

/* The engine holds something else, or nothing usable */
static void ctx_lost_locked(PrIpc *ipc, const char *msg) {
    ipc->ctx_ready = false;
    ipc->ctx_ckpt[0] = '\0';
    ipc->ctx_memory_list[0] = '\0';
    ipc->pos = 0;
    ipc->sys_tokens = 0;
    ipc->n_pending_gc = 0;
    ipc->pending_gc_heavy = false;
    ipc->pending_gc_receipt[0] = '\0';
    pr_tools_clear_loaded_memories(&ipc->tools, false);
    if (msg && msg[0]) pr_ipc_notice_locked(ipc, "%s", msg);
}

static void ctx_lost(PrIpc *ipc, const char *msg) {
    pthread_mutex_lock(&ipc->mu);
    ctx_lost_locked(ipc, msg);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

static void ctx_ready_locked(PrIpc *ipc) {
    if (ipc->sock_fd < 0) return; /* the engine went away in the meantime */
    ipc->ctx_ready = true;
    ipc->ctx_ckpt[0] = '\0';
}

/* The engine is gone. Between replies the saved state holds the same context. */
static void ctx_engine_gone_locked(PrIpc *ipc) {
    if (!ipc->ctx_ready && ipc->ctx_ckpt[0] && !ipc->agent_busy) return; /* it was not loaded yet */
    uint32_t saved = 0;
    if (ipc->ctx_ready && !ipc->agent_busy && ipc->pos > 0 &&
        pr_ipc_ckpt_tokens(ipc->active_ckpt_path, &saved) && saved == ipc->pos) {
        ipc->ctx_ready = false;
        snprintf(ipc->ctx_ckpt, sizeof(ipc->ctx_ckpt), "%s", ipc->active_ckpt_path);
        return;
    }
    ctx_lost_locked(ipc, NULL);
}

void pr_ipc_ctx_open_locked(PrIpc *ipc, const char *ckpt, uint32_t pos) {
    ctx_lost_locked(ipc, NULL);
    ipc->last_tool_receipt[0] = '\0';
    if (!ckpt) return;
    snprintf(ipc->ctx_ckpt, sizeof(ipc->ctx_ckpt), "%s", ckpt);
    ipc->pos = pos;
}

static bool ctx_is_lost(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    bool lost = !ipc->ctx_ready;
    pthread_mutex_unlock(&ipc->mu);
    return lost;
}

/* The live context, set aside while the engine is used for something else */
typedef struct {
    char            path[640];
    bool            ready;
    bool            read_only;
    bool            with_tools;
    char            effort[16];
    char            memory_list[65];
    uint32_t        sys_tokens;
    PrLoadedMemory  memories[PR_MAX_LOADED_MEMORIES];
    int             n_memories;
    uint32_t        unload_start[PR_MAX_LOADED_MEMORIES];
    uint32_t        unload_end[PR_MAX_LOADED_MEMORIES];
    int             n_unloads;
    PrKvRange       gc[PR_MAX_AGENT_STEPS + 1];
    int             n_gc;
    bool            gc_heavy;
    int             gc_turn_idx;
    char            gc_receipt[PR_RECEIPT_CAP];
} CtxBackup;

static CtxBackup *ctx_backup(PrIpc *ipc, const char *name) {
    CtxBackup *b = calloc(1, sizeof(*b));
    if (!b) return NULL;
    pthread_mutex_lock(&ipc->mu);
    bool have_dir = ipc->tools.scratch_dir[0] != '\0';
    snprintf(b->path, sizeof(b->path), "%s/%s", ipc->tools.scratch_dir, name);
    b->ready = ipc->ctx_ready;
    b->read_only = ipc->ctx_read_only;
    b->with_tools = ipc->ctx_with_tools;
    memcpy(b->effort, ipc->ctx_effort, sizeof(b->effort));
    memcpy(b->memory_list, ipc->ctx_memory_list, sizeof(b->memory_list));
    b->sys_tokens = ipc->sys_tokens;
    memcpy(b->memories, ipc->tools.loaded_memories, sizeof(b->memories));
    b->n_memories = ipc->tools.n_loaded_memories;
    memcpy(b->unload_start, ipc->tools.pending_unload_start, sizeof(b->unload_start));
    memcpy(b->unload_end, ipc->tools.pending_unload_end, sizeof(b->unload_end));
    b->n_unloads = ipc->tools.n_pending_unloads;
    memcpy(b->gc, ipc->pending_gc, sizeof(b->gc));
    b->n_gc = ipc->n_pending_gc;
    b->gc_heavy = ipc->pending_gc_heavy;
    b->gc_turn_idx = ipc->pending_gc_turn_idx;
    memcpy(b->gc_receipt, ipc->pending_gc_receipt, sizeof(b->gc_receipt));
    pthread_mutex_unlock(&ipc->mu);
    if (have_dir && rpc_checkpoint(ipc, b->path)) return b;
    free(b);
    return NULL;
}

static void ctx_backup_drop(CtxBackup *b) {
    if (!b) return;
    unlink(b->path);
    free(b);
}

/* Puts the context back. Without a backup, or if restoring fails, it is lost. */
static bool ctx_rollback(PrIpc *ipc, CtxBackup *b, const char *ok_msg, const char *lost_msg) {
    if (!b || !rpc_restore(ipc, b->path)) {
        ctx_lost(ipc, lost_msg);
        ctx_backup_drop(b);
        return false;
    }
    pthread_mutex_lock(&ipc->mu);
    if (b->ready) ctx_ready_locked(ipc);
    ipc->ctx_read_only = b->read_only;
    ipc->ctx_with_tools = b->with_tools;
    memcpy(ipc->ctx_effort, b->effort, sizeof(b->effort));
    memcpy(ipc->ctx_memory_list, b->memory_list, sizeof(b->memory_list));
    ipc->sys_tokens = b->sys_tokens;
    memcpy(ipc->tools.loaded_memories, b->memories, sizeof(b->memories));
    ipc->tools.n_loaded_memories = b->n_memories;
    memcpy(ipc->tools.pending_unload_start, b->unload_start, sizeof(b->unload_start));
    memcpy(ipc->tools.pending_unload_end, b->unload_end, sizeof(b->unload_end));
    ipc->tools.n_pending_unloads = b->n_unloads;
    memcpy(ipc->pending_gc, b->gc, sizeof(b->gc));
    ipc->n_pending_gc = b->n_gc;
    ipc->pending_gc_heavy = b->gc_heavy;
    ipc->pending_gc_turn_idx = b->gc_turn_idx;
    memcpy(ipc->pending_gc_receipt, b->gc_receipt, sizeof(b->gc_receipt));
    if (ok_msg) pr_ipc_notice_locked(ipc, "%s", ok_msg);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    ctx_backup_drop(b);
    return true;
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
    ipc->read_done = 0;
    ipc->read_total = (uint32_t)n_ids;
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
        ctx_lost(ipc, partial ? NULL /* the user pressed Stop */
                              : "Engine error during prefill — context will resync");
    }
    return ok;
}

static bool rpc_generate_ex(PrIpc *ipc, uint32_t max_toks, uint32_t think_budget,
                            bool gc_think, uint32_t extra_stop_id) {
    char cmd[320];
    int n;
    if (extra_stop_id > 0) {
        n = snprintf(cmd, sizeof(cmd),
                     "{\"op\":\"generate\",\"max_tokens\":%u,\"temp\":%.3f,\"think_budget\":%u,"
                     "\"gc_think\":%s,\"stop_ids\":[%u]}\n",
                     max_toks, PR_TEMPERATURE, think_budget, gc_think ? "true" : "false", extra_stop_id);
    } else {
        n = snprintf(cmd, sizeof(cmd),
                     "{\"op\":\"generate\",\"max_tokens\":%u,\"temp\":%.3f,\"think_budget\":%u,\"gc_think\":%s}\n",
                     max_toks, PR_TEMPERATURE, think_budget, gc_think ? "true" : "false");
    }
    PrStr resp = {0};
    bool ok = ipc_rpc_call(ipc, cmd, (size_t)n, "done", NULL, &resp);
    pr_str_free(&resp);
    return ok;
}

static bool rpc_generate(PrIpc *ipc, uint32_t max_toks, uint32_t think_budget, bool gc_think) {
    return rpc_generate_ex(ipc, max_toks, think_budget, gc_think, 0u);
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

static void prune_old_ckpts(const char *kv_dir, const char *prefix, const char *keep_path) {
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

static void shift_kv_slots_after_evict(PrIpc *ipc, uint32_t ev_start, uint32_t evicted) {
    for (int i = 0; i < ipc->tools.n_loaded_memories; i++) {
        PrLoadedMemory *mm = &ipc->tools.loaded_memories[i];
        if (mm->in_context && mm->kv_start >= ev_start) {
            mm->kv_start = (mm->kv_start >= evicted) ? (mm->kv_start - evicted) : 0;
            mm->kv_end   = (mm->kv_end >= evicted)   ? (mm->kv_end - evicted)   : 0;
        }
    }
    for (int i = 0; i < ipc->tools.n_pending_unloads; i++) {
        if (ipc->tools.pending_unload_start[i] >= ev_start) {
            ipc->tools.pending_unload_start[i] = (ipc->tools.pending_unload_start[i] >= evicted)
                ? (ipc->tools.pending_unload_start[i] - evicted) : 0;
            ipc->tools.pending_unload_end[i] = (ipc->tools.pending_unload_end[i] >= evicted)
                ? (ipc->tools.pending_unload_end[i] - evicted) : 0;
        }
    }
    for (int i = 0; i < ipc->n_pending_gc; i++) {
        PrKvRange *r = &ipc->pending_gc[i];
        if (r->start >= ev_start && r->start >= evicted) *r = (PrKvRange){ r->start - evicted, r->end - evicted };
    }
}

/* Take the text of unloaded memories out of the context */
static void evict_unloaded_memories(PrIpc *ipc) {
    for (;;) {
        uint32_t us = 0, ue = 0;
        pthread_mutex_lock(&ipc->mu);
        if (ipc->tools.n_pending_unloads > 0) {
            us = ipc->tools.pending_unload_start[0];
            ue = ipc->tools.pending_unload_end[0];
            for (int k = 0; k + 1 < ipc->tools.n_pending_unloads; k++) {
                ipc->tools.pending_unload_start[k] = ipc->tools.pending_unload_start[k + 1];
                ipc->tools.pending_unload_end[k]   = ipc->tools.pending_unload_end[k + 1];
            }
            ipc->tools.n_pending_unloads--;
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

/* Take the text of memories that changed on disk out of the context; the new text goes in with the next message */
static void evict_changed_memories(PrIpc *ipc) {
    for (int i = 0; i < PR_MAX_LOADED_MEMORIES; i++) {
        uint32_t start = 0, end = 0;
        pthread_mutex_lock(&ipc->mu);
        if (i < ipc->tools.n_loaded_memories && ipc->tools.loaded_memories[i].in_context) {
            PrLoadedMemory *mm = &ipc->tools.loaded_memories[i];
            struct stat st;
            if (stat(mm->abs_path, &st) != 0 || (int64_t)st.st_mtimespec.tv_sec != mm->mtime_sec ||
                (int64_t)st.st_mtimespec.tv_nsec != mm->mtime_nsec || (size_t)st.st_size != mm->size) {
                start = mm->kv_start;
                end = mm->kv_end;
                mm->in_context = false;
                mm->kv_start = mm->kv_end = mm->tokens = 0;
            }
        }
        pthread_mutex_unlock(&ipc->mu);
        uint32_t evicted = 0;
        if (end <= start || !rpc_kv_evict(ipc, start, end, &evicted) || evicted == 0) continue;
        pthread_mutex_lock(&ipc->mu);
        shift_kv_slots_after_evict(ipc, start, evicted);
        pthread_mutex_unlock(&ipc->mu);
    }
}

/* Add the text of loaded memories that Nano does not have yet to a message. Call mark_memories_in_context
 * once the engine has read `ids`, which must start at the current position. */
static bool push_loaded_memories(PrIpc *ipc, TokVec *ids) {
    bool ok = true;
    for (int i = 0; ok; i++) {
        PrBuf text = {0};
        char slug[96];
        pthread_mutex_lock(&ipc->mu);
        if (i >= ipc->tools.n_loaded_memories) { pthread_mutex_unlock(&ipc->mu); break; }
        PrLoadedMemory *mm = &ipc->tools.loaded_memories[i];
        if (mm->in_context) { pthread_mutex_unlock(&ipc->mu); continue; }
        mm->kv_start = mm->kv_end = 0;
        snprintf(slug, sizeof(slug), "%s", mm->slug);
        if (!pr_tools_read_loaded_memory(&ipc->tools, i, &text)) {
            pr_tools_unload_memory(&ipc->tools, slug);
            i--;
            pr_buf_printf(&text, "[Memory '%s' was unloaded: it was deleted or could not be read]\n", slug);
            pr_ipc_notice_locked(ipc, "Memory '%s' was unloaded: could not read it", slug);
            mm = NULL;
        }
        uint32_t pos = ipc->pos;
        uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
        pthread_mutex_unlock(&ipc->mu);

        size_t start = ids->len;
        ok = rpc_tokenize(ipc, text.data, text.len, ids);
        pr_buf_free(&text);
        if (!ok || !mm) continue;
        if (pos + ids->len > mseq - mseq / 8u) {
            ids->len = start;
            char note[192];
            int n = snprintf(note, sizeof(note), "[Memory '%s' does not fit in the context now: unload another memory]\n", slug);
            ok = rpc_tokenize(ipc, note, (size_t)n, ids);
            pr_ipc_notice(ipc, "A loaded memory does not fit in the context now");
            continue;
        }
        pthread_mutex_lock(&ipc->mu);
        mm->kv_start = pos + (uint32_t)start;
        mm->kv_end = pos + (uint32_t)ids->len;
        mm->tokens = mm->kv_end - mm->kv_start;
        pthread_mutex_unlock(&ipc->mu);
    }
    return ok;
}

static void mark_memories_in_context(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    for (int i = 0; i < ipc->tools.n_loaded_memories; i++) {
        PrLoadedMemory *mm = &ipc->tools.loaded_memories[i];
        if (mm->kv_end > mm->kv_start) mm->in_context = true;
    }
    pthread_mutex_unlock(&ipc->mu);
}

/* Add what changes between chats: git commit and notes once per context, the memory list again whenever it
 * changed. Call mark_workspace_told with `list_hash` once the engine has read it. */
static void push_workspace_info(PrIpc *ipc, PrBuf *out, char list_hash[65]) {
    pthread_mutex_lock(&ipc->mu);
    bool with_tools = ipc->ctx_with_tools;
    pthread_mutex_unlock(&ipc->mu);
    PrBuf list = {0};
    if (with_tools) pr_tools_build_memory_list(&ipc->tools, &list); /* tools load the memories */
    pr_sha256_hex(list.data ? list.data : "", list.len, list_hash);
    pthread_mutex_lock(&ipc->mu);
    bool first = !ipc->ctx_memory_list[0];
    bool changed = strcmp(ipc->ctx_memory_list, list_hash) != 0;
    pthread_mutex_unlock(&ipc->mu);
    if (first) pr_tools_build_workspace_info(&ipc->tools, out);
    if (changed && list.data) pr_buf_append(out, list.data, list.len);
    pr_buf_free(&list);
}

static void mark_workspace_told(PrIpc *ipc, const char *list_hash) {
    pthread_mutex_lock(&ipc->mu);
    snprintf(ipc->ctx_memory_list, sizeof(ipc->ctx_memory_list), "%s", list_hash);
    pthread_mutex_unlock(&ipc->mu);
}

/* ---------- Base Context Init with Full GDN+MQA `.prckpt` Caching ---------- */

static bool base_ready(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    ipc->sys_tokens = ipc->pos;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return true;
}

static bool push_section(PrIpc *ipc, uint32_t open, const char *text, size_t len, uint32_t close, TokVec *ids) {
    tokvec_push(ids, open);
    bool ok = rpc_tokenize(ipc, text, len, ids);
    tokvec_push(ids, close);
    return ok;
}

static bool push_effort(PrIpc *ipc, const char *effort, TokVec *ids) {
    if (!effort[0]) return true;
    char ms[64];
    int ml = snprintf(ms, sizeof(ms), "{\"reasoning_effort\": \"%s\"}", effort);
    return push_section(ipc, TOK_MODEL_SETTINGS, ms, (size_t)ml, TOK_MODEL_SETTINGS_END, ids);
}

/* Leaves the engine with the system prompt, tools and effort, but without the chat */
static bool rebuild_base_context(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    ctx_lost_locked(ipc, NULL);
    ipc->ctx_read_only = ipc->tools.read_only_mode;
    ipc->ctx_with_tools = ipc->tools_enabled;
    char eff[16];
    snprintf(eff, sizeof(eff), "%s", ipc->effort);
    memcpy(ipc->ctx_effort, eff, sizeof(eff));
    bool use_tools = ipc->ctx_with_tools;
    pthread_mutex_unlock(&ipc->mu);

    PrBuf sys_p = {0}, tools_j = {0};
    pr_tools_build_system_prompt(&ipc->tools, use_tools, &sys_p);
    if (use_tools) pr_tools_build_schema_json(&ipc->tools, &tools_j);

    /* Mistral's order: system prompt, tools, then effort right before the first message */
    TokVec ids = {0};
    tokvec_push(&ids, TOK_BOS);
    bool ok = push_section(ipc, TOK_SYS, sys_p.data, sys_p.len, TOK_SYS_END, &ids);
    if (ok && tools_j.len > 0) ok = push_section(ipc, TOK_TOOLS, tools_j.data, tools_j.len, TOK_TOOLS_END, &ids);
    ok = ok && push_effort(ipc, eff, &ids);
    pr_buf_free(&sys_p);
    pr_buf_free(&tools_j);
    if (!ok) { tokvec_free(&ids); return false; }

    /* Named after the exact tokens, so a saved state never holds anything else */
    char hex[65], ckpt_path[640];
    pr_sha256_hex(ids.data, ids.len * sizeof(ids.data[0]), hex);
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/base_state.%.16s.prckpt", ipc->tools.kv_dir, hex);

    /* Fast path: restore full 40-GDN + 8-SparseMQA state in ~25 ms! */
    if (access(ckpt_path, R_OK) == 0 && rpc_restore(ipc, ckpt_path)) {
        tokvec_free(&ids);
        return base_ready(ipc);
    }

    ok = rpc_append_ids(ipc, ids.data, ids.len, true);
    tokvec_free(&ids);
    if (!ok) return false;

    if (rpc_checkpoint(ipc, ckpt_path)) {
        prune_old_ckpts(ipc->tools.kv_dir, "base_state.", ckpt_path);
    } else {
        fprintf(stderr, "[pr_ipc] warning: failed to save base_state cache checkpoint %s\n", ckpt_path);
    }

    return base_ready(ipc);
}

/* ---------- Event Handling (called on reader thread under mutex) ---------- */

static void handle_ndjson_line(PrIpc *ipc, const char *line) {
    PrStr ev = {0}, op = {0}, cls = {0}, s = {0}, msg = {0};
    if (!json_get_str(line, "ev", &ev) || !ev.data) goto cleanup;

    pthread_mutex_lock(&ipc->mu);

    if (strcmp(ev.data, "tok") == 0) {
        ipc->state = PR_CONN_STREAMING;
        /* No "id": leftover bytes of a cut-off character, not a token */
        uint32_t tok_id = 0;
        int n_tok = json_get_u32(line, "id", &tok_id) ? 1 : 0;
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
                push_spark(ipc->spark_tok_s, &ipc->n_spark_tok_s, live_ts);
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
            if (n_tok > 0) tokvec_push(&ipc->step_ids, tok_id);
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
                if (!is_special && s.data) {
                    pr_str_append(&t->think, s.data, s.len);
                    log_stream_locked(ipc, LOG_THINK, t->cur_step, s.data, s.len);
                }
            } else if (cls.data && strcmp(cls.data, "tool") == 0) {
                if (s.data) {
                    pr_str_append(&t->streaming_tools, s.data, s.len);
                    log_stream_locked(ipc, LOG_CALLS, t->cur_step, s.data, s.len);
                }
            } else {
                if (!is_special && s.data && s.len > 0) {
                    if (t->need_step_sep && t->text.len > 0) {
                        if (t->text.data[t->text.len - 1] != '\n') pr_str_append(&t->text, "\n\n", 2);
                        else if (t->text.len < 2 || t->text.data[t->text.len - 2] != '\n') pr_str_append(&t->text, "\n", 1);
                        t->need_step_sep = false;
                    }
                    pr_str_append(&t->text, s.data, s.len);
                    log_stream_locked(ipc, LOG_REPLY, t->cur_step, s.data, s.len);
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
        PrStr why = {0};
        json_get_str(line, "reason", &why);
        ipc->reply_cut_off = why.data && (strcmp(why.data, "length") == 0 || strcmp(why.data, "context_limit") == 0);
        pr_str_free(&why);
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
        ipc->last_spec_acc = sp_acc;
        ipc->last_spec_prop = sp_prop;

        push_spark(ipc->spark_tok_s, &ipc->n_spark_tok_s, (float)tok_s);
        if (hits + misses > 0) push_spark(ipc->spark_hit, &ipc->n_spark_hit, hit_pct);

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
            PrStr cut = {0};
            if (json_get_str(line, "think_cut", &cut) && cut.data) {
                const char *note = strcmp(cut.data, "loop") == 0 ? "[Thinking ended by the app: it repeated itself]"
                                                                 : "[Thinking ended by the app: it reached the limit]";
                log_entry_locked(ipc, "Note of the app", note, strlen(note));
                for (int i = t->n_trace - 1; i >= 0; i--) {
                    if (t->trace[i].kind != PR_TRACE_THINK) continue;
                    pr_str_append(&t->trace[i].text, "\n", 1);
                    pr_str_append(&t->trace[i].text, note, strlen(note));
                    break;
                }
            }
            pr_str_free(&cut);
            t->active_think_idx = -1;
        }
        PrStr reason = {0};
        json_get_str(line, "reason", &reason);
        bool done_err = (reason.data && strcmp(reason.data, "error") == 0);
        pr_str_free(&reason);

        if (done_err) {
            ctx_lost_locked(ipc, "Engine error during generation — context will resync");
        }

        if (ipc->rpc_waiting && strcmp(ipc->rpc_expect_ev, "done") == 0) {
            pr_str_clear(&ipc->rpc_last_line);
            pr_str_append(&ipc->rpc_last_line, line, strlen(line));
            ipc->rpc_done = true;
            ipc->rpc_ok = !done_err;
            pthread_cond_broadcast(&ipc->rpc_cv);
        }
    } else if (strcmp(ev.data, "status") == 0 || strcmp(ev.data, "ready") == 0) {
        uint32_t mseq = 0;
        double phys = 0.0, press = 0.0;
        if (json_get_u32(line, "max_seq", &mseq) && mseq > 0) ipc->max_seq = mseq;
        if (json_get_double(line, "phys_mib", &phys)) ipc->phys_mib = (float)phys;
        if (json_get_double(line, "pressure", &press)) ipc->os_pressure = (int)press;
        if (strcmp(ev.data, "ready") == 0) {
            ipc->has_vision = (strstr(line, "\"has_vision\":true") != NULL);
        }
        if (ipc->state == PR_CONN_SPAWNING || ipc->state == PR_CONN_OFFLINE) {
            ipc->state = PR_CONN_READY;
        }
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
        if (ipc->rpc_waiting && json_get_u32(line, "pos", &pos)) ipc->pos = pos;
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
        json_get_u32(line, "done", &ipc->read_done);
        json_get_u32(line, "total", &ipc->read_total);
    } else if (strcmp(ev.data, "err") == 0) {
        if (!ipc->agent_busy) ipc->state = PR_CONN_READY;
        json_get_str(line, "msg", &msg);
        if (msg.data && strcmp(msg.data, "flush_pending_failed") == 0) {
            ctx_lost_locked(ipc, "Engine error flushing pending token — context will resync");
        } else {
            pr_ipc_notice_locked(ipc, "Engine error: %s", msg.data ? msg.data : "unknown");
        }
        if (ipc->rpc_waiting) {
            pr_str_clear(&ipc->rpc_last_line);
            pr_str_append(&ipc->rpc_last_line, line, strlen(line));
            ipc->rpc_done = true;
            ipc->rpc_ok = false;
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
    bool unexpected = (ipc->state != PR_CONN_OFFLINE);
    ipc->state = PR_CONN_OFFLINE;
    ctx_engine_gone_locked(ipc);
    ipc->rpc_done = true;
    ipc->rpc_ok = false;
    pthread_cond_broadcast(&ipc->rpc_cv);
    if (unexpected) pr_ipc_notice_locked(ipc, "Nano's engine stopped. Click Wake Nano to start it again");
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

static bool is_loaded_memory_tool(const char *name) {
    if (!name || !name[0]) return false;
    return strcmp(name, "load_memory") == 0 ||
           strcmp(name, "unload_memory") == 0 ||
           strcmp(name, "edit_memory") == 0 ||
           strcmp(name, "delete_memory") == 0 ||
           strcmp(name, "save_memory") == 0;
}

static bool rpc_append_image(PrIpc *ipc, const char *path, int page, uint32_t max_dim) {
    if (!path || !path[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    ipc->state = PR_CONN_PREFILLING;
    const char *bn = strrchr(path, '/');
    ipc->read_total = 0;
    const char *was_doing = ipc->doing;
    ipc->doing = "Looking at the image";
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
    pthread_mutex_lock(&ipc->mu);
    ipc->doing = was_doing;
    pthread_mutex_unlock(&ipc->mu);
    pr_str_free(&cmd);
    if (resp_is_partial(&resp)) {
        ok = false;
        ctx_lost(ipc, NULL); /* the user pressed Stop */
    } else if (ok && resp.data) {
        uint32_t added = 0, iw = 0, ih = 0;
        double ems = 0.0;
        json_get_u32(resp.data, "added", &added);
        json_get_u32(resp.data, "img_w", &iw);
        json_get_u32(resp.data, "img_h", &ih);
        json_get_double(resp.data, "encode_ms", &ems);
        pthread_mutex_lock(&ipc->mu);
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
        ctx_lost(ipc, "Engine error during image prefill — context will resync");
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

/* Ends a message that is not from the user, with a reply that keeps the turns alternating */
static bool push_note_end(PrIpc *ipc, TokVec *out) {
    tokvec_push(out, TOK_INST_END);
    bool ok = rpc_tokenize(ipc, "Understood.", 11, out);
    tokvec_push(out, TOK_EOS);
    return ok;
}

/* One turn from its text, as it looks in the context after a normal reply */
static bool push_turn_tokens(PrIpc *ipc, PrTurnRole role, const char *text, size_t len, TokVec *out) {
    if (role == PR_TURN_ASSISTANT) {
        bool ok = rpc_tokenize(ipc, text, len, out);
        tokvec_push(out, TOK_EOS);
        return ok;
    }
    tokvec_push(out, TOK_INST);
    bool ok = rpc_tokenize(ipc, text, len, out);
    if (role == PR_TURN_SYSTEM_NOTE) return ok && push_note_end(ipc, out);
    tokvec_push(out, TOK_INST_END);
    return ok;
}

/* What the user wrote before turn `end`, word for word, because summaries lose or change it.
 * The first message and the newest ones that fit; anything left out or cut is marked. */
static void push_user_words_locked(PrIpc *ipc, int end, PrBuf *out) {
    enum { MAX_MESSAGE = 600, MAX_TOTAL = 4000 };
    int first = 0;
    while (first < end && (ipc->turns[first].role != PR_TURN_USER || ipc->turns[first].text.len == 0)) first++;
    if (first >= end) return;
    int from = end;
    size_t total = 0;
    for (int i = end - 1; i > first; i--) {
        if (ipc->turns[i].role != PR_TURN_USER) continue;
        total += ipc->turns[i].text.len < MAX_MESSAGE ? ipc->turns[i].text.len : MAX_MESSAGE;
        if (total > MAX_TOTAL) break;
        from = i;
    }
    int left_out = 0;
    for (int i = first + 1; i < from; i++) left_out += ipc->turns[i].role == PR_TURN_USER;

    pr_buf_puts(out, "[The user's messages before this point, word for word, oldest first. If the summary disagrees with them, they are right:]\n");
    for (int i = first; i < end; i++) {
        const PrStr *text = &ipc->turns[i].text;
        if (ipc->turns[i].role != PR_TURN_USER || text->len == 0 || (i > first && i < from)) continue;
        size_t n = text->len;
        if (n > MAX_MESSAGE) {
            n = MAX_MESSAGE;
            while (n > 0 && ((unsigned char)text->data[n] & 0xC0u) == 0x80u) n--;
        }
        pr_buf_puts(out, "- ");
        pr_buf_append(out, text->data, n);
        pr_buf_puts(out, n < text->len ? " [... cut]\n" : "\n");
        if (i == first && left_out > 0) pr_buf_printf(out, "- (%d messages left out)\n", left_out);
    }
}

/* The next message starts with [EOS] itself, so the last turn goes in without one */
static bool append_turns(PrIpc *ipc, TokVec *ids) {
    if (ids->len > 0 && ids->data[ids->len - 1] == TOK_EOS) ids->len--;
    return rpc_append_ids(ipc, ids->data, ids->len, false);
}

/* Sync loaded saved-session turns into live KV (either ~25ms .prckpt restore OR JSON transcript replay) */
static bool sync_session_kv(PrIpc *ipc, int replay_limit) {
    pthread_mutex_lock(&ipc->mu);
    /* Read-only or tools was switched: the system prompt in the context no longer matches */
    bool old_prompt = ipc->ctx_read_only != ipc->tools.read_only_mode ||
                      ipc->ctx_with_tools != ipc->tools_enabled;
    bool ready = ipc->ctx_ready && !old_prompt;
    char ckpt[1024] = {0};
    if (!old_prompt) snprintf(ckpt, sizeof(ckpt), "%s", ipc->ctx_ckpt);
    pthread_mutex_unlock(&ipc->mu);
    if (ready) return true;

    /* Fast path: hot restore exact 40-GDN + 8-SparseMQA .prckpt in ~25ms */
    if (ckpt[0] && access(ckpt, R_OK) == 0) {
        bool restored = rpc_restore(ipc, ckpt);
        pthread_mutex_lock(&ipc->mu);
        bool offline = ipc->sock_fd < 0;
        if (restored) {
            ctx_ready_locked(ipc);
        }
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        if (restored || offline) return restored && !offline;
    }

    /* Otherwise rebuild the system prompt and replay the recent turns from their text */
    if (!rebuild_base_context(ipc)) {
        ctx_lost(ipc, NULL);
        return false;
    }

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
    bool *keep = calloc((size_t)lim + 1, sizeof(bool));
    bool *skipped_turn = calloc((size_t)lim + 1, sizeof(bool));
    if (!keep || !skipped_turn) {
        pthread_mutex_unlock(&ipc->mu);
        free(keep);
        free(skipped_turn);
        ctx_lost(ipc, "Error: out of memory while loading the chat");
        return false;
    }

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
                PrBuf text = {0};
                pr_buf_append(&text, ipc->turns[i].text.data, ipc->turns[i].text.len);
                if (ipc->turns[i].role == PR_TURN_SYSTEM_NOTE) {
                    pr_buf_puts(&text, "\n");
                    push_user_words_locked(ipc, i, &text);
                }
                if (text.data) snaps[n_snaps++] = (TailTurnSnap){ .role = ipc->turns[i].role, .text = text.data, .len = text.len };
            }
        }
    }
    ipc->doing = "Loading the chat";
    pthread_mutex_unlock(&ipc->mu);
    free(keep);
    free(skipped_turn);
    pr_plat_wakeup(ipc->plat);

    int replayed_turns = 0;
    if (n_snaps > 0) {
        uint32_t max_replay_toks = (mseq > cur_pos + 1024u) ? (mseq - cur_pos - 1024u) : 0u;
        TokVec *per_turn = calloc((size_t)n_snaps, sizeof(TokVec));
        bool *keep_tok = calloc((size_t)n_snaps, sizeof(bool));
        bool tok_ok = (per_turn != NULL && keep_tok != NULL);
        for (int i = 0; i < n_snaps && tok_ok; i++) {
            TokVec *tid = &per_turn[i];
            tok_ok = push_turn_tokens(ipc, snaps[i].role, snaps[i].text, snaps[i].len, tid);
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

        bool app_ok = tok_ok && (rids.len == 0 || append_turns(ipc, &rids));
        tokvec_free(&rids);
        if (!app_ok) {
            free_tail_snaps(snaps, n_snaps);
            ctx_lost(ipc, NULL);
            return false;
        }
    }
    free_tail_snaps(snaps, n_snaps);

    pthread_mutex_lock(&ipc->mu);
    ctx_ready_locked(ipc);
    ipc->doing = NULL;
    if (skipped_oversized > 0) {
        pr_ipc_notice_locked(ipc, "Replayed %d turn%s (skipped %d message%s that didn't fit)",
                 replayed_turns, replayed_turns == 1 ? "" : "s",
                 skipped_oversized, skipped_oversized == 1 ? "" : "s");
    }
    pthread_mutex_unlock(&ipc->mu);
    if (skipped_oversized > 0) pr_plat_wakeup(ipc->plat);
    return true;
}

/* ---------- Compaction ---------- */

static void build_compaction_prompt(PrIpc *ipc, bool allow_mem_capture, PrBuf *out) {
    char root_goal[320] = {0};
    pthread_mutex_lock(&ipc->mu);
    for (int i = 0; i < ipc->n_turns; i++) {
        const PrStr *text = &ipc->turns[i].text;
        if (ipc->turns[i].role != PR_TURN_USER || !text->data || text->len == 0) continue;
        size_t n = text->len < sizeof(root_goal) ? text->len : sizeof(root_goal) - 1;
        for (size_t k = 0; k < n; k++) {
            char c = text->data[k];
            root_goal[k] = (c == '\r' || c == '\n' || c == '\t') ? ' ' : c;
        }
        break;
    }
    pthread_mutex_unlock(&ipc->mu);

    pr_buf_puts(out, "Internal context compaction request (NOT a user request).\n");
    if (root_goal[0]) {
        pr_buf_printf(out, "[Original Turn-1 user request: %s]\n", root_goal);
    }
    pr_buf_puts(out,
        "Write a handoff, so that you can go on without reading everything again. Use these headings:\n"
        "Goal: the original overarching user goal (preserve intent from the Turn-1 request above — do NOT narrow it to only the latest sub-task), the current sub-task and its binding constraints.\n"
        "Done: files changed and how, and what was verified. If nothing was changed yet, say so.\n"
        "Still to do: every remaining change, one line each: the file, what to replace, and with what. Copy exact paths, names and values, not just \"update the references\". If you already decided how to do something, write the decision down.\n"
        "Facts: only what is needed for that, and what is still unverified.\n"
        "Next step: the exact next action, or the blocker.\n"
        "Leave out everything that is finished and no longer needed.\n");
    if (allow_mem_capture) {
        pr_buf_puts(out,
            "If you discovered durable, reusable operational facts about this workspace (substantive structure, counts, rules, architecture, or persistent decisions — NOT bare file links or transient step state), optionally append ONE concise block at the very end:\n"
            "[MEMORY: short-slug | Human Title]\n"
            "Summary: <one short line of scope/keywords>\n"
            "- <substantive durable bullet facts>\n"
            "[/MEMORY]\n"
            "Omit the [MEMORY] block completely if nothing new is worth keeping across sessions.\n");
    }
    pr_buf_puts(out, "Do NOT call tools, do NOT solve unfinished tasks, and stop right after the summary.");
}

/* Copy up to 2 recent completed exchanges verbatim from the turns before hist_end, as far as they fit in
 * half a character per token of the context, which is about 15% of it. Only a single message that is
 * longer than that is cut, and says so. */
static TailTurnSnap *copy_recent_turns_locked(PrIpc *ipc, int hist_end, bool mid_task, int *n_out, int *start_out) {
    *n_out = 0;
    *start_out = hist_end;
    int start = hist_end;
    const size_t room = (ipc->max_seq ? ipc->max_seq : 32768u) / 2u;
    size_t chars = 0;
    int pairs = 0;
    for (int i = hist_end - 1; i >= 0 && pairs < 2; i--) {
        if (ipc->turns[i].role == PR_TURN_SYSTEM_NOTE) break;
        size_t tl = ipc->turns[i].text.len;
        if (chars + tl > room && start < hist_end) break;
        chars += tl;
        start = i;
        if (ipc->turns[i].role == PR_TURN_USER) pairs++;
    }
    while (start < hist_end && ipc->turns[start].role == PR_TURN_ASSISTANT) start++;
    if (mid_task && start == hist_end) {
        /* Compacted before during this task: the message Nano works on is behind that note */
        while (start > 0 && ipc->turns[start - 1].role != PR_TURN_USER) start--;
        if (start == 0) return NULL;
        hist_end = start--;
    }
    if (hist_end <= start) return NULL;
    TailTurnSnap *tail = calloc((size_t)(hist_end - start), sizeof(TailTurnSnap));
    if (!tail) return NULL;
    for (int i = start; i < hist_end; i++) {
        size_t len = ipc->turns[i].text.len;
        if (len == 0) continue;
        const char *full = ipc->turns[i].text.data;
        char mark[128] = "";
        if (len > room) {
            len = room;
            while (len > 0 && ((unsigned char)full[len] & 0xC0u) == 0x80u) len--;
            snprintf(mark, sizeof(mark), "\n[... %zu more characters: read them in the saved transcript named above]",
                     ipc->turns[i].text.len - len);
        }
        char *text = malloc(len + sizeof(mark));
        if (!text) continue;
        memcpy(text, full, len);
        strcpy(text + len, mark);
        len += strlen(mark);
        tail[(*n_out)++] = (TailTurnSnap){ .role = ipc->turns[i].role, .text = text, .len = len };
    }
    *start_out = start;
    return tail;
}

/* Run internal summarization with [TOOL_CALLS] stop guard and isolated capture buffer.
 * Returns false if it failed, was cancelled or came back empty. */
static bool generate_summary(PrIpc *ipc, bool allow_mem_capture, PrStr *summary) {
    PrBuf prompt = {0};
    build_compaction_prompt(ipc, allow_mem_capture, &prompt);
    TokVec ids = {0};
    tokvec_push(&ids, TOK_EOS);
    tokvec_push(&ids, TOK_INST);
    bool ok = rpc_tokenize(ipc, prompt.data, prompt.len, &ids);
    pr_buf_free(&prompt);
    tokvec_push(&ids, TOK_INST_END);
    if (ok) ok = rpc_append_ids(ipc, ids.data, ids.len, false);
    tokvec_free(&ids);

    if (ok && !ipc_is_cancelled_cb(ipc)) {
        pthread_mutex_lock(&ipc->mu);
        pr_str_clear(&ipc->compact_buf);
        ipc->compact_capturing = true;
        uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
        uint32_t sum_cap = (mseq > ipc->pos + 64u) ? (mseq - ipc->pos - 64u) : 64u;
        if (sum_cap > PR_SUMMARY_TOKENS) sum_cap = PR_SUMMARY_TOKENS;
        if (ipc->max_tokens > 0 && ipc->max_tokens < sum_cap) sum_cap = ipc->max_tokens;
        uint32_t th_cap = sum_cap / 4u;
        pthread_mutex_unlock(&ipc->mu);

        ok = rpc_generate_ex(ipc, sum_cap, th_cap, true, TOK_TOOL_CALLS);

        pthread_mutex_lock(&ipc->mu);
        ipc->compact_capturing = false;
        pthread_mutex_unlock(&ipc->mu);
    }

    pthread_mutex_lock(&ipc->mu);
    if (ok && !ipc->cancel_requested && ipc->compact_buf.data &&
        str_has_nonspace(ipc->compact_buf.data, ipc->compact_buf.len)) {
        pr_str_append(summary, ipc->compact_buf.data, ipc->compact_buf.len);
    }
    pr_str_clear(&ipc->compact_buf);
    pthread_mutex_unlock(&ipc->mu);
    return summary->len > 0;
}

/* Save searchable plain-text pre-compaction transcript as spill artifact (0 extra tools!).
 * Returns its output id, or 0. */
static int save_transcript(PrIpc *ipc, int hist_end) {
    int id = 0;
    PrBuf out = {0};
    pthread_mutex_lock(&ipc->mu);
    if (ipc->tools_enabled && hist_end > 0) {
        pr_buf_puts(&out, "# Pre-Compaction Conversation Transcript\n\n");
        for (int i = 0; i < hist_end && i < ipc->n_turns; i++) {
            const PrTurn *tr = &ipc->turns[i];
            const char *who = (tr->role == PR_TURN_USER) ? "User"
                            : (tr->role == PR_TURN_ASSISTANT ? "Assistant" : "Compacted");
            pr_buf_printf(&out, "## Turn %d [%s]\n", i + 1, who);
            if (tr->role == PR_TURN_ASSISTANT && tr->n_tool_execs > 0) {
                pr_buf_puts(&out, "Tools: ");
                for (int k = 0; k < tr->n_tool_execs; k++) {
                    if (k > 0) pr_buf_puts(&out, "; ");
                    pr_buf_printf(&out, "%s(%s)", tr->tool_execs[k].name, tr->tool_execs[k].summary);
                }
                pr_buf_puts(&out, "\n");
            }
            if (tr->text.data && tr->text.len > 0) {
                pr_buf_append(&out, tr->text.data, tr->text.len);
                pr_buf_puts(&out, "\n");
            }
            pr_buf_puts(&out, "\n");
        }
        if (out.len > 0) id = pr_tools_save_spill(&ipc->tools, out.data, out.len);
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_buf_free(&out);
    return id;
}

/* The message that replaces the earlier conversation */
static void build_handoff(PrIpc *ipc, const char *summary, int transcript_id,
                          const char *saved_slug, int tail_start, bool has_tail, bool mid_task, PrBuf *out) {
    pr_buf_printf(out, "[The earlier conversation was compacted. Durable task-state summary:]\n%s\n", summary);
    if (strstr(summary, "[MEMORY:")) {
        pr_buf_puts(out, "(The [MEMORY] block above is NOT saved: that memory already exists or saving failed. "
                         "Add what is new with save_memory(append=true).)\n");
    }
    if (transcript_id > 0) {
        pr_buf_printf(out,
                      "(Full pre-compaction chat transcript saved as output #%d — if an earlier detail is needed, call read_tool_output(id=%d, pattern=\"...\") to search it, or with start_line/end_line to read it.)\n",
                      transcript_id, transcript_id);
    }
    pthread_mutex_lock(&ipc->mu);
    push_user_words_locked(ipc, tail_start, out);
    int active_bg = pr_tools_active_jobs(&ipc->tools);
    if (active_bg > 0) {
        pr_buf_printf(out, "(%d background bash job%s still running — use bash_status/bash_stop if needed.)\n",
                      active_bg, active_bg == 1 ? "" : "s");
    }
    if (saved_slug[0]) {
        pr_buf_printf(out, "(Saved durable workspace memory '%s' — call load_memory('%s') whenever needed.)\n",
                      saved_slug, saved_slug);
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_buf_puts(out, has_tail && mid_task
        ? "[End summary. The last message below is the one you were already working on, and after it come your latest steps, if they fit: go on from there, do not start over.]"
        : has_tail
        ? "[End summary. Most recent conversation continues verbatim below.]"
        : "[End summary. Continue from here.]");
}

/* Rebuild clean KV: base_state + loaded memories and handoff + verbatim recent tail */
static bool rebuild_compacted_context(PrIpc *ipc, const char *summary, int transcript_id,
                                      const char *saved_slug, int tail_start,
                                      const TailTurnSnap *tail, int n_tail, bool mid_task) {
    if (!rebuild_base_context(ipc)) return false;
    PrBuf handoff = {0};
    char list_hash[65];
    push_workspace_info(ipc, &handoff, list_hash);
    build_handoff(ipc, summary, transcript_id, saved_slug, tail_start, n_tail > 0, mid_task, &handoff);
    TokVec ids = {0};
    tokvec_push(&ids, TOK_INST);
    bool ok = push_loaded_memories(ipc, &ids) && rpc_tokenize(ipc, handoff.data, handoff.len, &ids);
    pr_buf_free(&handoff);
    ok = ok && push_note_end(ipc, &ids);
    for (int i = 0; i < n_tail && ok; i++) {
        ok = push_turn_tokens(ipc, tail[i].role, tail[i].text, tail[i].len, &ids);
    }
    ok = ok && append_turns(ipc, &ids);
    if (ok) {
        mark_memories_in_context(ipc);
        mark_workspace_told(ipc, list_hash);
    }
    tokvec_free(&ids);
    return ok;
}

/* NEVER wipe visible chat history — insert an inline compaction divider before the last skip_tail_turns turns */
static void insert_compaction_note_locked(PrIpc *ipc, const char *header, const PrStr *summary,
                                          const char *saved_slug, int skip_tail_turns) {
    if (!pr_turns_reserve(&ipc->turns, &ipc->cap_turns, ipc->n_turns + 1)) {
        pr_ipc_notice_locked(ipc, "Error: out of memory, the summary is not shown in the chat");
        return;
    }
    int at = ipc->n_turns - skip_tail_turns;
    if (at < 0) at = 0;
    memmove(&ipc->turns[at + 1], &ipc->turns[at], (size_t)(ipc->n_turns - at) * sizeof(PrTurn));
    ipc->n_turns++;
    PrTurn *note = &ipc->turns[at];
    memset(note, 0, sizeof(*note));
    note->role = PR_TURN_SYSTEM_NOTE;
    pr_str_append(&note->text, header, strlen(header));
    pr_str_append(&note->text, summary->data, summary->len);
    if (saved_slug[0]) {
        char saved[160];
        snprintf(saved, sizeof(saved), "\n\n[Saved durable memory: '%s']", saved_slug);
        pr_str_append(&note->text, saved, strlen(saved));
    }
}

/* Safe ds4-style compaction:
 *   1. Snapshots rollback .prckpt BEFORE sending internal compaction prompt (zero leakage on cancel/fail)
 *   2. Captures recent 1-2 completed turns verbatim so Nano keeps immediate context
 *   3. Stops summary generation on [TOOL_CALLS] and filters [THINK] tokens
 *   4. Rebuilds KV = base_state + summary + verbatim recent tail (append_tool_results adds the latest steps)
 * The last skip_tail_turns turns are not part of the summary: 0 for a manual /compact, Nano's reply during a
 * task (several turns if the user added messages), or the message and the empty reply before it went in. */
static bool perform_compaction(PrIpc *ipc, const char *reason, int skip_tail_turns, bool mid_task) {
    CtxBackup *backup = ctx_backup(ipc, "compact_rollback.prckpt");

    pthread_mutex_lock(&ipc->mu);
    bool manual = (skip_tail_turns == 0);
    bool allow_mem_capture = (!ipc->ephemeral_session && ipc->tools_enabled);
    uint32_t old_pos = ipc->pos;
    uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
    uint32_t sys_t = ipc->sys_tokens;
    int hist_end = ipc->n_turns > skip_tail_turns ? ipc->n_turns - skip_tail_turns : 0;
    int n_tail = 0, tail_start = 0;
    TailTurnSnap *tail = copy_recent_turns_locked(ipc, hist_end, mid_task, &n_tail, &tail_start);
    ipc->state = PR_CONN_PREFILLING;
    ipc->read_total = 0;
    ipc->doing = "Compacting the chat";
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    /* Ensure KV has room for compaction prompt + summary even if called at 98% full */
    uint32_t need_free = (old_pos + 1280u > mseq) ? (old_pos + 1280u) - mseq + 512u : 0u;
    if (need_free > 0 && sys_t > 0 && sys_t + 256u < old_pos && sys_t + need_free < old_pos) {
        uint32_t ev = 0;
        (void)rpc_kv_evict(ipc, sys_t, sys_t + need_free, &ev);
    }

    PrStr summary = {0};
    bool ok = generate_summary(ipc, allow_mem_capture, &summary);
    if (!ok) {
        pthread_mutex_lock(&ipc->mu);
        bool cancelled = ipc->cancel_requested;
        pthread_mutex_unlock(&ipc->mu);
        ctx_rollback(ipc, backup, cancelled ? "Compaction cancelled — kept previous KV"
                                            : "Compaction skipped (empty summary)",
                     "Warning: compaction aborted and KV rollback failed — will resync context");
        goto done;
    }

    /* Optionally extract complete [MEMORY: slug | Title] ... [/MEMORY] block BEFORE rebuilding base_state */
    char saved_slug[96] = {0};
    if (allow_mem_capture) {
        pthread_mutex_lock(&ipc->mu);
        (void)pr_tools_extract_compaction_memory(&ipc->tools, summary.data, &summary.len,
                                                 saved_slug, sizeof(saved_slug));
        pthread_mutex_unlock(&ipc->mu);
    }
    int transcript_id = save_transcript(ipc, hist_end);
    ok = rebuild_compacted_context(ipc, summary.data, transcript_id, saved_slug, tail_start, tail, n_tail, mid_task);
    if (!ok) {
        ctx_rollback(ipc, backup, "Compaction rebuild failed — kept previous KV",
                     "Warning: compaction and KV rollback failed — will resync context");
        goto done;
    }
    ctx_backup_drop(backup);

    pthread_mutex_lock(&ipc->mu);
    ctx_ready_locked(ipc);
    char header[192];
    if (manual) {
        snprintf(header, sizeof(header), "Compacted KV %u -> %u tok (earlier messages kept above; last %d kept verbatim in KV):\n\n",
                 old_pos, ipc->pos, n_tail);
    } else {
        snprintf(header, sizeof(header), "Auto-compacted (%s): KV %u -> %u tok (last %d kept verbatim in KV):\n\n",
                 reason, old_pos, ipc->pos, n_tail);
    }
    insert_compaction_note_locked(ipc, header, &summary, saved_slug, skip_tail_turns);
    log_entry_locked(ipc, "Chat compacted", header, strlen(header));
    log_write_locked(ipc, summary.data, summary.len);
    ipc->last_tool_receipt[0] = '\0';
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

done:
    pthread_mutex_lock(&ipc->mu);
    ipc->doing = NULL;
    pthread_mutex_unlock(&ipc->mu);
    free_tail_snaps(tail, n_tail);
    pr_str_free(&summary);
    return ok;
}

/* Save the chat's context, only if the engine really holds it. If this fails, the old file no longer
 * matches the saved chat's token count and the chat is replayed from its text instead. */
static void commit_session_ckpt_sync(PrIpc *ipc) {
    char ckpt[1024] = {0};
    pthread_mutex_lock(&ipc->mu);
    if (!ipc->ephemeral_session && ipc->ctx_ready && ipc->pos > 0) {
        snprintf(ckpt, sizeof(ckpt), "%s", ipc->active_ckpt_path);
    }
    pthread_mutex_unlock(&ipc->mu);
    if (ckpt[0]) (void)rpc_checkpoint(ipc, ckpt); /* the reader thread shows the engine's error */
}

/* ---------- One Turn: context, message, reply with tools, clean-up ---------- */

typedef enum { STEP_OK, STEP_RESTART, STEP_STOP } StepResult;

/* What Nano wrote and the results, as they stand in the context but without notices. From message_at on:
 * the message the user added after them */
typedef struct {
    TokVec ids;
    size_t message_at;
} AgentStep;

typedef struct {
    /* Settings, fixed when the message is sent */
    uint32_t max_toks;
    uint32_t think_budget;
    bool     gc_think;
    bool     use_tools;
    /* Where this turn's tool calls and results sit in the context */
    uint32_t trace_start;
    uint32_t trace_end;
    PrKvRange messages[PR_MAX_AGENT_STEPS]; /* between them: what the user added, which stays */
    int      n_messages;
    int      n_added;      /* all messages added during this task, also before a compaction */
    int      tool_steps;
    bool     warned_full;  /* told Nano that the context is filling up */
    bool     saved_memory;
    bool     image_sent;   /* this step's results are partly in the context already */
    PrBuf    round;        /* this step's calls and results, to notice when Nano goes in circles */
    bool     may_wait;     /* this step may be waiting for something */
    char     last_round[65];
    int      same_rounds;  /* this many steps in a row were the same */
    PrBuf    last_output;  /* this step's last result, and where it starts in the step's results */
    size_t   last_start;
    AgentStep steps[PR_MAX_AGENT_STEPS]; /* a compaction keeps the latest ones, and every added message */
    int      n_steps;
    PrToolCall *calls;     /* of this step */
    int      *output_ids;  /* where their full results are saved; 0 = nowhere */
    int      n_calls;
    PrBuf    receipt;      /* one line per tool call, the latest ones, shown once the outputs are evicted */
    int      n_unlisted;   /* earlier calls that no longer fit in it */
} AgentTurn;

static PrTurn *reply_turn_locked(PrIpc *ipc) {
    if (ipc->n_turns <= 0 || ipc->turns[ipc->n_turns - 1].role != PR_TURN_ASSISTANT) return NULL;
    return &ipc->turns[ipc->n_turns - 1];
}

static bool context_above(PrIpc *ipc, uint32_t pct) {
    pthread_mutex_lock(&ipc->mu);
    uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
    bool above = ipc->pos >= (mseq * pct / 100u) && ipc->pos > ipc->sys_tokens + 2048u;
    pthread_mutex_unlock(&ipc->mu);
    return above;
}

/* After compaction the earlier tool outputs are gone: start counting again */
static void restart_tool_trace(PrIpc *ipc, AgentTurn *t) {
    t->trace_start = ipc_get_pos(ipc);
    t->trace_end = t->trace_start;
    t->n_messages = 0;
    t->warned_full = false;
}

/* The chat is in the engine: make room for the message and update the loaded memories */
static bool prepare_context(PrIpc *ipc, int hist_before_turn) {
    /* Automatic compaction before appending new user turn when KV >= 80% (never silently evicts loaded memories) */
    if (context_above(ipc, PR_COMPACT_SOFT_PCT)) {
        (void)perform_compaction(ipc, "soft limit before user turn", 2, false);
    }
    evict_unloaded_memories(ipc);
    evict_changed_memories(ipc);
    /* A failed compaction can lose the context: rebuild it before continuing */
    return !ctx_is_lost(ipc) || sync_session_kv(ipc, hist_before_turn);
}

/* What Nano is told ahead of the message: open file, loaded memories, evicted tool outputs */
static void push_message_notes_locked(PrIpc *ipc, PrBuf *out) {
    if (ipc->active_note_rel[0]) {
        if (strncmp(ipc->active_note_rel, "memory:", 7) == 0 && ipc->active_note_rel[7]) {
            const char *ms = ipc->active_note_rel + 7;
            pr_buf_printf(out, "[Currently open in editor: saved memory '%s' (stored in app data, NOT a workspace file", ms);
            if (ipc->tools_enabled) pr_buf_printf(out, " — use load_memory('%s'), not read_file", ms);
            pr_buf_puts(out, ")]\n");
        } else {
            pr_buf_printf(out, "[Currently open in editor: %s]\n", ipc->active_note_rel);
        }
    }
    int shown = 0;
    for (int i = 0; i < ipc->tools.n_loaded_memories; i++) {
        if (!ipc->tools.loaded_memories[i].in_context) continue;
        pr_buf_puts(out, shown == 0
            ? "[Loaded memories, their text is earlier in this chat (trust completed/verified items recorded there unless files changed): "
            : ", ");
        pr_buf_puts(out, ipc->tools.loaded_memories[i].slug);
        shown++;
    }
    if (shown > 0) pr_buf_puts(out, "]\n");
    if (ipc->last_tool_receipt[0]) {
        pr_buf_printf(out,
                      "[Earlier raw tool outputs were removed from this chat (NOT directly visible; do not cite unrecorded stdout/lines from them"
                      "—anything saved in your loaded memories remains visible%s): %s]\n\n",
                      ipc->tools_enabled ? "; otherwise call read_tool_output(id) or re-run to verify" : "",
                      ipc->last_tool_receipt);
        ipc->last_tool_receipt[0] = '\0';
    }
}

/* Ends the previous reply and opens the user message. Mistral writes the effort once, before the
 * first message, so here only if the user changed it (`new_effort`, else ""). */
static bool push_message_start(PrIpc *ipc, bool first_after_base, const char *new_effort, TokVec *ids) {
    if (!first_after_base) tokvec_push(ids, TOK_EOS);
    bool ok = push_effort(ipc, new_effort, ids);
    tokvec_push(ids, TOK_INST);
    return ok;
}

static void mark_effort_told(PrIpc *ipc, const char *effort) {
    pthread_mutex_lock(&ipc->mu);
    snprintf(ipc->ctx_effort, sizeof(ipc->ctx_effort), "%s", effort);
    pthread_mutex_unlock(&ipc->mu);
}

static bool send_user_message(PrIpc *ipc, AgentTurn *t, const char *user_msg,
                              const char *image_path, int image_page) {
    PrBuf text = {0};
    char list_hash[65];
    push_workspace_info(ipc, &text, list_hash);
    pthread_mutex_lock(&ipc->mu);
    push_message_notes_locked(ipc, &text);
    bool first_after_base = (ipc->pos == ipc->sys_tokens);
    char effort[16];
    snprintf(effort, sizeof(effort), "%s", ipc->effort);
    const char *new_effort = strcmp(effort, ipc->ctx_effort) != 0 ? effort : "";
    t->max_toks = ipc->max_tokens;
    t->think_budget = ipc->think_budget;
    t->gc_think = ipc->gc_think;
    t->use_tools = ipc->tools_enabled;
    pthread_mutex_unlock(&ipc->mu);
    pr_buf_puts(&text, user_msg);

    TokVec ids = {0};
    bool ok = push_message_start(ipc, first_after_base, new_effort, &ids) && push_loaded_memories(ipc, &ids);
    if (ok && image_path) {
        /* Multimodal turn: [prefix + INST] -> append_image([IMG]..[IMG_END]) -> [\n + text + /INST] */
        ok = rpc_append_ids(ipc, ids.data, ids.len, false);
        if (ok) {
            mark_memories_in_context(ipc);
            mark_effort_told(ipc, effort);
        }
        ids.len = 0;
        if (ok && !rpc_append_image(ipc, image_path, image_page, 896u)) {
            ok = !ctx_is_lost(ipc);
            /* Graceful fallback note if vision.bin isn't present on engine */
            pr_buf_printf(&text, "\n[Image attachment failed to encode: %s]", image_path);
        }
        ok = ok && rpc_tokenize(ipc, "\n", 1, &ids);
    }
    ok = ok && rpc_tokenize(ipc, text.data, text.len, &ids);
    tokvec_push(&ids, TOK_INST_END);
    ok = ok && rpc_append_ids(ipc, ids.data, ids.len, false);
    if (ok) {
        mark_memories_in_context(ipc);
        mark_workspace_told(ipc, list_hash);
        mark_effort_told(ipc, effort);
    }
    tokvec_free(&ids);
    pr_buf_free(&text);
    return ok;
}

/* Adds one line: id of the saved output, what the call did, and the last line of a command's output */
static void add_receipt_entry(AgentTurn *t, const char *name, const PrToolResult *res) {
    char entry[512];
    bool show_tail = (res->tail_line[0] != '\0') &&
                     (strcmp(name, "bash") == 0 || strcmp(name, "run_python") == 0 || strcmp(name, "grep") == 0);
    if (res->output_id > 0 && show_tail) {
        snprintf(entry, sizeof(entry), "#%d %s(%s%s | tail: \"%.64s\")", res->output_id, name,
                 res->summary, res->truncated ? " TRUNC" : "", res->tail_line);
    } else if (res->output_id > 0) {
        snprintf(entry, sizeof(entry), "#%d %s(%s%s)", res->output_id, name,
                 res->summary, res->truncated ? " TRUNC" : "");
    } else {
        snprintf(entry, sizeof(entry), "%s(%s)", name, res->summary);
    }
    for (char *c = entry; *c; c++) if (*c == '\n') *c = ' ';
    PrBuf *list = &t->receipt;
    pr_buf_puts(list, entry);
    pr_buf_puts(list, "\n");
    while (list->data && list->len > PR_RECEIPT_CHARS) {
        size_t line = (size_t)(strchr(list->data, '\n') - list->data) + 1;
        memmove(list->data, list->data + line, list->len - line + 1);
        list->len -= line;
        t->n_unlisted++;
    }
}

static void format_receipt(const AgentTurn *t, char out[PR_RECEIPT_CAP]) {
    out[0] = '\0';
    if (t->receipt.len == 0) return;
    size_t n = 0;
    if (t->n_unlisted > 0) n = (size_t)snprintf(out, PR_RECEIPT_CAP, "(%d earlier calls not listed) ", t->n_unlisted);
    snprintf(out + n, PR_RECEIPT_CAP - n, "%.*s", (int)t->receipt.len - 1, t->receipt.data);
    for (char *c = out; *c; c++) if (*c == '\n') *c = ';';
}

/* Adds the running tool to the chat. Returns its index, or -1 */
static int show_tool_running(PrIpc *ipc, const PrToolCall *call, int step) {
    int exec_idx = -1;
    pthread_mutex_lock(&ipc->mu);
    PrTurn *at = reply_turn_locked(ipc);
    PrToolExec *te = at ? turn_add_tool_exec(at) : NULL;
    if (te) {
        exec_idx = at->n_tool_execs - 1;
        snprintf(te->name, sizeof(te->name), "%s", call->name);
        snprintf(te->summary, sizeof(te->summary), "running %s...", call->name);
        te->status = PR_TOOL_RUNNING;
        if (call->args_json.data && call->args_json.len > 0) {
            format_compact_args(call->args_json.data, call->args_json.len, &te->args_preview);
        }
        PrTraceItem *ti = turn_add_trace_item(at, PR_TRACE_TOOL, step + 1);
        if (ti) ti->tool_idx = exec_idx;
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return exec_idx;
}

static void show_tool_result(PrIpc *ipc, int exec_idx, const char *name, const PrToolResult *res) {
    char title[400];
    snprintf(title, sizeof(title), "%s of %s: %s (%.1f s)", res->ok ? "Result" : "Error", name, res->summary,
             res->elapsed_ms / 1000.0);
    pthread_mutex_lock(&ipc->mu);
    log_entry_locked(ipc, title, res->output.data, res->output.len);
    PrTurn *at = reply_turn_locked(ipc);
    if (at && exec_idx >= 0 && exec_idx < at->n_tool_execs) {
        PrToolExec *te = &at->tool_execs[exec_idx];
        snprintf(te->summary, sizeof(te->summary), "%s", res->summary);
        snprintf(te->jump_path, sizeof(te->jump_path), "%s", res->jump_path);
        te->jump_line = res->jump_line;
        te->status = res->ok ? PR_TOOL_DONE : PR_TOOL_ERROR;
        te->is_diff = res->is_diff;
        te->elapsed_ms = res->elapsed_ms;
        te->expanded = res->is_diff; /* Auto-expand diffs inside Trace panel */
        if (res->output.data && res->output.len > 0) {
            /* The chat keeps the start of each result: one file with all of them gets too large to save after every reply */
            size_t plen = res->output.len;
            if (plen > 2400) for (plen = 2400; plen > 0 && ((unsigned char)res->output.data[plen] & 0xC0u) == 0x80u; plen--) {}
            pr_str_append(&te->preview, res->output.data, plen);
            if (plen < res->output.len) {
                const char *cut = ipc->active_log_path[0] ? "\n[shortened, full text in the log]" : "\n[shortened]";
                pr_str_append(&te->preview, cut, strlen(cut));
            }
        }
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

/* Encode [TOOL_RESULTS] ... [/TOOL_RESULTS] into batched TokVec */
static bool push_tool_result(PrIpc *ipc, const char *call_id, const PrToolResult *res, TokVec *ids) {
    PrBuf body = {0};
    const char *output = res->output.data ? res->output.data : "";
    if (call_id[0]) {
        pr_buf_printf(&body, "{\"call_id\":\"%s\",\"content\":", call_id);
        pr_buf_json_str(&body, output, res->output.len);
        pr_buf_puts(&body, "}");
    } else {
        pr_buf_append(&body, output, res->output.len);
    }
    tokvec_push(ids, TOK_TOOL_RES);
    bool ok = rpc_tokenize(ipc, body.data, body.len, ids);
    pr_buf_free(&body);
    if (ok && res->attach_image_path[0]) {
        /* The image goes in on its own. Close the result right away: whatever stops the turn later, the
         * context never ends inside it */
        if (!rpc_append_ids(ipc, ids->data, ids->len, false)) return false;
        ids->len = 0;
        if (!rpc_append_image(ipc, res->attach_image_path, res->attach_image_page, 896u)) {
            if (ctx_is_lost(ipc)) return false;
            const char *vfail = "\n[Error: vision encoder unavailable on engine (run make repack-vision)]";
            ok = rpc_tokenize(ipc, vfail, strlen(vfail), ids);
        }
        tokvec_push(ids, TOK_TOOL_RES_END);
        if (!rpc_append_ids(ipc, ids->data, ids->len, false)) {
            ctx_lost(ipc, "Error: could not add the image — context will resync");
            ok = false;
        }
        ids->len = 0;
        return ok;
    }
    if (ok) tokvec_push(ids, TOK_TOOL_RES_END);
    return ok;
}

/* Adds a call to this step. After the last one: was the step the same as the ones before? */
static void note_round(AgentTurn *t, const PrToolCall *call, const PrToolResult *res, bool last) {
    pr_buf_append(&t->round, call->name, strlen(call->name) + 1);
    pr_buf_append(&t->round, call->args_json.data ? call->args_json.data : "", call->args_json.len);
    pr_buf_append(&t->round, "", 1);
    pr_buf_append(&t->round, res->sha256, sizeof(res->sha256));
    if (strcmp(call->name, "bash_status") == 0 || res->elapsed_ms >= PR_WAITING_MS) t->may_wait = true;
    if (!last) return;
    char round[65];
    pr_sha256_hex(t->round.data, t->round.len, round);
    t->same_rounds = t->may_wait ? 0 : strcmp(round, t->last_round) == 0 ? t->same_rounds + 1 : 1;
    snprintf(t->last_round, sizeof(t->last_round), "%s", t->may_wait ? "" : round);
}

/* Would these tokens take the context to where a task is compacted? */
static bool is_past_compaction(PrIpc *ipc, size_t tokens) {
    pthread_mutex_lock(&ipc->mu);
    uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
    bool past = ipc->pos + tokens >= mseq * PR_COMPACT_TASK_PCT / 100u;
    pthread_mutex_unlock(&ipc->mu);
    return past;
}

/* No room for this result next to the ones before it: say so instead, and how to get it */
static void leave_out_result(PrIpc *ipc, const PrToolCall *call, PrToolResult *res) {
    pr_tools_result_not_shown(&ipc->tools, call);
    res->truncated = true;
    pr_buf_clear(&res->output);
    pr_buf_puts(&res->output, "[The tool ran, but the results before this one already fill the context, so this one is left out whole. ");
    if (strcmp(call->name, "read_file") == 0 || res->output_id == 0) pr_buf_puts(&res->output, "Call it again in the next step.]");
    else pr_buf_printf(&res->output, "Read it in the next step with read_tool_output(id=%d).]", res->output_id);
}

static bool run_tool_call(PrIpc *ipc, AgentTurn *t, int i, int step, TokVec *ids) {
    const PrToolCall *call = &t->calls[i];
    int exec_idx = show_tool_running(ipc, call, step);

    PrToolResult res;
    if (is_loaded_memory_tool(call->name)) {
        pthread_mutex_lock(&ipc->mu);
        pr_tools_execute(&ipc->tools, call, &res);
        pthread_mutex_unlock(&ipc->mu);
    } else {
        pr_tools_execute(&ipc->tools, call, &res);
    }
    if ((strcmp(call->name, "save_memory") == 0 || strcmp(call->name, "edit_memory") == 0) && res.ok) t->saved_memory = true;
    pr_ipc_note_tool_mutation(ipc, call->name, &res);

    note_round(t, call, &res, i == t->n_calls - 1);
    if (i == t->n_calls - 1 && t->same_rounds == PR_SAME_STEPS_HINT) {
        pr_buf_printf(&res.output, "\n[You made the same calls %d times in a row and got the same results. "
                                   "Use them, or try something else.]", PR_SAME_STEPS_HINT);
    }
    t->output_ids[i] = res.output_id;
    size_t start = ids->len;
    bool ok = true, image = res.attach_image_path[0] != '\0';
    if (!image) {
        ok = push_tool_result(ipc, call->call_id, &res, ids);
        /* Each result goes in whole or not at all. A loaded memory counts as known, so it is never left out */
        if (ok && i > 0 && strcmp(call->name, "load_memory") != 0 && ids->len - start > PR_NOTE_TOKENS && is_past_compaction(ipc, ids->len)) {
            leave_out_result(ipc, call, &res);
            ids->len = start;
            ok = push_tool_result(ipc, call->call_id, &res, ids);
        }
    }
    add_receipt_entry(t, call->name, &res);
    show_tool_result(ipc, exec_idx, call->name, &res);
    if (i == t->n_calls - 1) {
        t->last_start = start;
        t->last_output.len = 0;
        pr_buf_append(&t->last_output, res.output.data ? res.output.data : "", res.output.len);
    }
    if (image) { /* slow, so the user sees the call first */
        t->image_sent = true;
        ok = push_tool_result(ipc, call->call_id, &res, ids);
    }
    pr_tool_result_free(&res);
    return ok;
}

/* Execute each tool call and batch all [TOOL_RESULTS] into ONE prefill */
static bool run_tool_calls(PrIpc *ipc, AgentTurn *t, int step, TokVec *ids) {
    pthread_mutex_lock(&ipc->mu);
    ipc->state = PR_CONN_TOOL_EXEC;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    t->image_sent = false;
    t->round.len = 0;
    t->may_wait = false;
    tokvec_push(ids, TOK_EOS); /* ends Nano's calls */
    for (int i = 0; i < t->n_calls && !ipc_is_cancelled_cb(ipc); i++) {
        if (!run_tool_call(ipc, t, i, step, ids)) {
            pr_ipc_notice(ipc, "Error: failed to tokenize tool result — turn stopped");
            return false;
        }
    }
    return !ipc_is_cancelled_cb(ipc);
}

/* This turn's tool calls and results, without the messages added between them. Returns how many ranges */
static int tool_ranges(const AgentTurn *t, PrKvRange out[PR_MAX_AGENT_STEPS + 1]) {
    int n = 0;
    uint32_t from = t->trace_start;
    for (int i = 0; i <= t->n_messages; i++) {
        uint32_t to = i < t->n_messages ? t->messages[i].start : t->trace_end;
        if (to > from) out[n++] = (PrKvRange){ from, to };
        if (i < t->n_messages) from = t->messages[i].end;
    }
    return n;
}

/* The last range first, so that the positions of the others stay right. Returns the number of tokens removed */
static uint32_t evict_ranges(PrIpc *ipc, const PrKvRange *ranges, int n) {
    uint32_t total = 0;
    for (int i = n - 1; i >= 0; i--) {
        uint32_t evicted = 0;
        if (!rpc_kv_evict(ipc, ranges[i].start, ranges[i].end, &evicted)) break;
        pthread_mutex_lock(&ipc->mu);
        shift_kv_slots_after_evict(ipc, ranges[i].start, evicted);
        ipc->total_tool_gc += evicted;
        pthread_mutex_unlock(&ipc->mu);
        total += evicted;
    }
    return total;
}

/* Remove this turn's tool outputs from the context. Returns the number of tokens removed. */
static uint32_t evict_tool_trace(PrIpc *ipc, const AgentTurn *t) {
    PrKvRange r[PR_MAX_AGENT_STEPS + 1];
    uint32_t evicted = evict_ranges(ipc, r, tool_ranges(t, r));
    if (evicted == 0) return 0;
    pthread_mutex_lock(&ipc->mu);
    PrTurn *at = reply_turn_locked(ipc);
    if (at) {
        at->tool_gc_evicted += evicted;
        at->kv_end = ipc->pos;
    }
    pthread_mutex_unlock(&ipc->mu);
    return evicted;
}

static void show_context_full(PrIpc *ipc, uint32_t pos, uint32_t mseq) {
    pthread_mutex_lock(&ipc->mu);
    PrTurn *at = reply_turn_locked(ipc);
    if (at) {
        char warn[320];
        snprintf(warn, sizeof(warn),
                 "[Context window full (%u / %u tokens) — cannot feed tool results back to Nano. "
                 "Click Compact Now below (or type /compact) to free space and continue.]",
                 pos, mseq);
        add_app_note_locked(ipc, at, warn);
    }
    pr_ipc_notice_locked(ipc, "Context full (%u/%u) — click Compact Now", pos, mseq);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

static void tokvec_add(TokVec *v, const TokVec *more) {
    for (size_t i = 0; i < more->len; i++) tokvec_push(v, more->data[i]);
}

/* Forget the first n steps, but never a message the user added */
static void forget_steps(AgentTurn *t, int n) {
    int kept = 0;
    for (int i = 0; i < t->n_steps; i++) {
        AgentStep step = t->steps[i];
        if (i < n) {
            step.ids.len -= step.message_at;
            if (step.ids.len == 0) { tokvec_free(&step.ids); continue; }
            memmove(step.ids.data, step.ids.data + step.message_at, step.ids.len * sizeof(*step.ids.data));
            step.message_at = 0;
        }
        t->steps[kept++] = step;
    }
    memset(t->steps + kept, 0, (size_t)(t->n_steps - kept) * sizeof(*t->steps)); /* moved: a new step must not share their memory */
    t->n_steps = kept;
}

/* After a compaction: put back the latest steps that fit, as they were, and forget the rest. The added
 * messages always go back in. `pos` is where `ids` starts */
static void push_latest_steps(AgentTurn *t, uint32_t pos, size_t newest_len, size_t room, TokVec *ids) {
    int from = t->n_steps;
    size_t total = newest_len;
    for (int i = 0; i < t->n_steps; i++) total += t->steps[i].ids.len - t->steps[i].message_at;
    while (from > 0 && total + t->steps[from - 1].message_at <= room) total += t->steps[--from].message_at;
    forget_steps(t, from);
    for (int i = 0; i < t->n_steps; i++) {
        const AgentStep *step = &t->steps[i];
        uint32_t at = pos + (uint32_t)(ids->len + step->message_at);
        tokvec_add(ids, &step->ids);
        uint32_t end = pos + (uint32_t)ids->len;
        if (end > at) t->messages[t->n_messages++] = (PrKvRange){ at, end };
    }
}

/* The same results, with a notice inside the last one so that the format stays valid */
static bool push_results_with_notice(PrIpc *ipc, const AgentTurn *t, const TokVec *results, TokVec *ids) {
    for (size_t i = 0; i < t->last_start; i++) tokvec_push(ids, results->data[i]);
    PrToolResult res = {0};
    pr_buf_append(&res.output, t->last_output.data ? t->last_output.data : "", t->last_output.len);
    pr_buf_puts(&res.output,
                "\n\n[Context notice: the chat will be compacted soon. Exact numbers, sources and decisions you still need: "
                "save them now with save_memory (append=true adds to an existing memory, edit_memory corrects what changed). Then go on with the task.]");
    bool ok = push_tool_result(ipc, t->calls[t->n_calls - 1].call_id, &res, ids);
    pr_tool_result_free(&res);
    return ok;
}

/* Sent when the results don't fit, not even after a compaction. Nano has to know, or it asks for the same again. */
static bool push_results_too_long(PrIpc *ipc, const AgentTurn *t, TokVec *ids) {
    bool ok = true;
    for (int i = 0; i < t->n_calls && ok; i++) {
        PrToolResult note = {0};
        pr_tools_result_not_shown(&ipc->tools, &t->calls[i]);
        pr_buf_puts(&note.output, "[The tool ran, but its result does not fit in the context. Don't repeat the same call: ");
        if (t->output_ids[i] > 0)
            pr_buf_printf(&note.output, "read a small part with read_tool_output(id=%d, start_line, end_line) or its pattern.]", t->output_ids[i]);
        else
            pr_buf_puts(&note.output, "ask for a smaller part.]");
        ok = push_tool_result(ipc, t->calls[i].call_id, &note, ids);
        pr_tool_result_free(&note);
    }
    return ok;
}

/* Feed the results to Nano. `said` is what it wrote in this step, `message` what the user added (or empty).
 * When the context fills up, Nano is told first and gets a step to save what it needs; after that, or if
 * there is no room for it, compact. Then the latest steps and these results are added again, so that Nano
 * goes on from what it just read. Only after STEP_OK is the message in the context. */
static StepResult append_tool_results(PrIpc *ipc, AgentTurn *t, const TokVec *said, const TokVec *results,
                                      const TokVec *message) {
    pthread_mutex_lock(&ipc->mu);
    uint32_t pos = ipc->pos;
    uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
    uint32_t sys_t = ipc->sys_tokens;
    pthread_mutex_unlock(&ipc->mu);
    uint32_t limit = (mseq > 1536u) ? (mseq - 1536u) : mseq;
    uint32_t want = pos + (uint32_t)(results->len + message->len);
    uint32_t save_room = PR_SAVE_ROOM < mseq / 8u ? PR_SAVE_ROOM : mseq / 8u;

    TokVec before = {0}, changed = {0}; /* goes in ahead of the results; results that differ from `results` */
    const TokVec *send = results;
    bool ok = true;
    bool above_soft = want >= mseq * PR_COMPACT_TASK_PCT / 100u && want > sys_t + 2048u;
    if (!t->warned_full && !t->image_sent && want >= mseq * PR_WARN_CTX_PCT / 100u && want + save_room <= mseq) {
        ok = push_results_with_notice(ipc, t, results, &changed);
        send = &changed;
        t->warned_full = true;
    } else if (above_soft || want > limit) {
        if (perform_compaction(ipc, "tool results fill the context", 1 + 2 * t->n_added, true)) {
            restart_tool_trace(ipc, t);
            pos = ipc_get_pos(ipc);
            if (t->image_sent) { /* the image is gone: Nano has to look again */
                forget_steps(t, t->n_steps);
                push_latest_steps(t, pos, 0, 0, &before);
                bool added = before.len == 0 || rpc_append_ids(ipc, before.data, before.len, false);
                tokvec_free(&before);
                return added ? STEP_RESTART : STEP_STOP;
            }
            size_t room = mseq * PR_KEEP_STEPS_PCT / 100u;
            if (pos + room > limit) room = limit > pos ? limit - pos : 0;
            push_latest_steps(t, pos, said->len + results->len + message->len, room, &before);
            tokvec_add(&before, said);
        } else if (ctx_is_lost(ipc)) {
            return STEP_STOP;
        }
    }
    pos = ipc_get_pos(ipc);
    if (ok && pos + before.len + send->len + message->len > limit && !t->image_sent) {
        changed.len = 0;
        tokvec_push(&changed, TOK_EOS);
        ok = push_results_too_long(ipc, t, &changed);
        send = results = &changed;
    }

    StepResult r = STEP_STOP;
    tokvec_add(&before, send);
    tokvec_add(&before, message);
    if (!ok) pr_ipc_notice(ipc, "Error: failed to tokenize tool step — turn stopped");
    else if (pos + before.len > limit) show_context_full(ipc, pos, mseq);
    else if (before.len == 0 || rpc_append_ids(ipc, before.data, before.len, false)) r = STEP_OK;
    if (r == STEP_OK) {
        if (t->image_sent) forget_steps(t, t->n_steps); /* an image can't be put back, and neither can the steps before it */
        if (!t->image_sent || message->len > 0) {
            AgentStep *step = &t->steps[t->n_steps++];
            if (!t->image_sent) {
                tokvec_add(&step->ids, said);
                tokvec_add(&step->ids, results);
            }
            step->message_at = step->ids.len;
            tokvec_add(&step->ids, message);
        }
        pos = ipc_get_pos(ipc);
        if (message->len > 0) t->messages[t->n_messages++] = (PrKvRange){ pos - (uint32_t)message->len, pos };
    }
    tokvec_free(&before);
    tokvec_free(&changed);
    return r;
}

/* ---------- Messages written while Nano works ---------- */

/* The waiting text as tokens, ready to go in after the tool results. Empty if nothing waits */
static void start_waiting_message(PrIpc *ipc, TokVec *ids) {
    PrStr text = {0};
    pthread_mutex_lock(&ipc->mu);
    /* Two turns, and a note if the chat is compacted */
    if (ipc->waiting.len > 0 && pr_turns_reserve(&ipc->turns, &ipc->cap_turns, ipc->n_turns + 3)) {
        pr_str_append(&text, ipc->waiting.data, ipc->waiting.len);
        ipc->waiting_sending = text.len;
    }
    pthread_mutex_unlock(&ipc->mu);
    if (text.len == 0) return;
    tokvec_push(ids, TOK_INST);
    bool ok = rpc_tokenize(ipc, text.data, text.len, ids);
    tokvec_push(ids, TOK_INST_END);
    pr_str_free(&text);
    if (!ok) ids->len = 0; /* it keeps waiting */
}

/* `added`: it is in the context now. It ends the reply so far in the chat, and a new one starts below it */
static void finish_waiting_message(PrIpc *ipc, AgentTurn *t, bool added) {
    pthread_mutex_lock(&ipc->mu);
    size_t n = ipc->waiting_sending;
    ipc->waiting_sending = 0;
    PrTurn *at = reply_turn_locked(ipc);
    if (added && at) {
        pr_str_clear(&at->streaming_tools);
        at->active_think_idx = -1;
        PrTurn *ut = &ipc->turns[ipc->n_turns++];
        memset(ut, 0, sizeof(*ut));
        ut->role = PR_TURN_USER;
        ut->kv_start = t->messages[t->n_messages - 1].start;
        ut->kv_end = ipc->pos;
        pr_str_append(&ut->text, ipc->waiting.data, n);
        at->kv_end = ut->kv_start;
        PrTurn *next = &ipc->turns[ipc->n_turns++];
        memset(next, 0, sizeof(*next));
        next->role = PR_TURN_ASSISTANT;
        next->active_think_idx = -1;
        next->kv_start = ipc->pos;
        t->n_added++;
        log_entry_locked(ipc, "Message of the user, while Nano worked", ut->text.data, ut->text.len);

        size_t rest = ipc->waiting.len - n;
        if (rest >= 2) { n += 2; rest -= 2; } /* the empty line before text that was added meanwhile */
        memmove(ipc->waiting.data, ipc->waiting.data + n, rest);
        ipc->waiting.len = rest;
        ipc->waiting.data[rest] = '\0';
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

bool pr_ipc_queue_message(PrIpc *ipc, const char *text) {
    if (!text || !text[0]) return false;
    bool command = strcmp(text, "/compact") == 0 || strcmp(text, "/reset") == 0;
    pthread_mutex_lock(&ipc->mu);
    if (command) {
        pr_ipc_notice_locked(ipc, "Nano is busy — wait or click Stop");
    } else {
        if (ipc->waiting.len > 0) pr_str_append(&ipc->waiting, "\n\n", 2);
        pr_str_append(&ipc->waiting, text, strlen(text));
    }
    pthread_mutex_unlock(&ipc->mu);
    return !command;
}

char *pr_ipc_take_waiting(PrIpc *ipc) {
    char *text = NULL;
    pthread_mutex_lock(&ipc->mu);
    size_t from = ipc->waiting_sending > 0 ? ipc->waiting_sending + 2 : 0;
    if (ipc->waiting.len > from && (text = strdup(ipc->waiting.data + from)) != NULL) {
        ipc->waiting.len = ipc->waiting_sending;
        ipc->waiting.data[ipc->waiting.len] = '\0';
        ipc->waiting_give_back = false;
    }
    pthread_mutex_unlock(&ipc->mu);
    return text;
}

/* ---------- Steps ---------- */

static void free_calls(AgentTurn *t) {
    for (int i = 0; i < t->n_calls; i++) pr_tool_call_free(&t->calls[i]);
    free(t->calls);
    free(t->output_ids);
    t->calls = NULL;
    t->output_ids = NULL;
    t->n_calls = 0;
}

/* Generate once. Returns false if Nano asked for no tools, which ends the turn. */
static bool generate_step(PrIpc *ipc, AgentTurn *t, int step) {
    pthread_mutex_lock(&ipc->mu);
    uint32_t mseq = ipc->max_seq ? ipc->max_seq : 32768u;
    uint32_t room = (mseq > ipc->pos + 64u) ? (mseq - ipc->pos - 64u) : 64u;
    if (t->max_toks > 0 && t->max_toks < room) room = t->max_toks;
    ipc->step_ids.len = 0;
    ipc->log_part = LOG_OTHER;
    /* Leave at least half for the answer or the tool call */
    uint32_t think = t->think_budget < room / 2u ? t->think_budget : room / 2u;
    PrTurn *at = reply_turn_locked(ipc);
    if (at) {
        pr_str_clear(&at->streaming_tools);
        at->cur_step = step + 1;
        at->active_think_idx = -1;
        if (step > 0 && at->text.len > 0) at->need_step_sep = true;
    }
    pthread_mutex_unlock(&ipc->mu);

    if (!rpc_generate(ipc, room, think, t->gc_think)) return false;
    if (ipc_is_cancelled_cb(ipc) || !t->use_tools) return false;

    /* Check if model emitted [TOOL_CALLS] */
    PrStr raw = {0};
    pthread_mutex_lock(&ipc->mu);
    at = reply_turn_locked(ipc);
    if (at && at->streaming_tools.len > 0) pr_str_append(&raw, at->streaming_tools.data, at->streaming_tools.len);
    bool cut_off = ipc->reply_cut_off;
    pthread_mutex_unlock(&ipc->mu);
    int n = raw.len > 0 ? pr_count_tool_calls(raw.data) : 0;
    if (n > 0) {
        t->calls = calloc((size_t)n, sizeof(*t->calls));
        t->output_ids = calloc((size_t)n, sizeof(*t->output_ids));
        if (t->calls && t->output_ids) {
            t->n_calls = pr_parse_tool_calls(raw.data, t->calls, n);
            pr_finish_tool_calls(t->calls, t->n_calls, cut_off);
        } else pr_ipc_notice(ipc, "Error: out of memory — turn stopped");
    }
    pr_str_free(&raw);
    return t->n_calls > 0;
}

/* Generate, run the tools Nano asks for, feed back the results; repeat until it answers */
static void run_agent_steps(PrIpc *ipc, AgentTurn *t) {
    restart_tool_trace(ipc, t);
    bool circles = false;
    for (int step = 0; step < PR_MAX_AGENT_STEPS && !circles; step++) {
        if (ipc_is_cancelled_cb(ipc)) return;

        free_calls(t);
        if (!generate_step(ipc, t, step)) return;

        t->tool_steps++;
        TokVec said = {0}, results = {0}, message = {0};
        pthread_mutex_lock(&ipc->mu);
        tokvec_add(&said, &ipc->step_ids);
        pthread_mutex_unlock(&ipc->mu);
        bool ran = run_tool_calls(ipc, t, step, &results);
        if (ran) start_waiting_message(ipc, &message);
        StepResult fed = ran ? append_tool_results(ipc, t, &said, &results, &message) : STEP_STOP;
        if (message.len > 0) {
            finish_waiting_message(ipc, t, fed == STEP_OK);
            if (fed == STEP_OK) t->same_rounds = 0; /* the user said something new */
        }
        tokvec_free(&said);
        tokvec_free(&results);
        tokvec_free(&message);
        if (fed == STEP_STOP) return;
        if (fed == STEP_OK) t->trace_end = ipc_get_pos(ipc);
        circles = t->same_rounds >= PR_SAME_STEPS_STOP;
    }
    pthread_mutex_lock(&ipc->mu);
    PrTurn *at = reply_turn_locked(ipc);
    char note[160];
    if (circles) snprintf(note, sizeof(note), "[Stopped: Nano made the same calls %d times in a row, with the same results. "
                                              "Write \"continue\" to go on.]", PR_SAME_STEPS_STOP);
    else snprintf(note, sizeof(note), "[Stopped after %d steps. Write \"continue\" to go on.]", PR_MAX_AGENT_STEPS);
    if (at) add_app_note_locked(ipc, at, note);
    pthread_mutex_unlock(&ipc->mu);
}

static void set_tool_receipt_locked(PrIpc *ipc, const char *receipt, bool suggest_saving) {
    if (!receipt || !receipt[0]) return;
    if (suggest_saving) {
        snprintf(ipc->last_tool_receipt, sizeof(ipc->last_tool_receipt),
                 "%s (Heavy exploration outputs evicted — if you discovered a reusable workspace map or rules, call save_memory.)",
                 receipt);
    } else {
        snprintf(ipc->last_tool_receipt, sizeof(ipc->last_tool_receipt), "%s", receipt);
    }
}

/* Evict the tool outputs that the previous turn left in the context */
static void evict_previous_tool_trace(PrIpc *ipc, AgentTurn *t) {
    char receipt[PR_RECEIPT_CAP];
    pthread_mutex_lock(&ipc->mu);
    PrKvRange ranges[PR_MAX_AGENT_STEPS + 1];
    int n = ipc->n_pending_gc;
    memcpy(ranges, ipc->pending_gc, sizeof(ranges));
    uint32_t end = n > 0 ? ranges[n - 1].end : 0;
    int turn_idx = ipc->pending_gc_turn_idx;
    bool heavy = ipc->pending_gc_heavy;
    snprintf(receipt, sizeof(receipt), "%s", ipc->pending_gc_receipt);
    bool pending = n > 0 && end <= ipc->pos;
    if (pending) {
        ipc->n_pending_gc = 0;
        ipc->pending_gc_heavy = false;
        ipc->pending_gc_receipt[0] = '\0';
    }
    pthread_mutex_unlock(&ipc->mu);

    uint32_t evicted = pending ? evict_ranges(ipc, ranges, n) : 0;
    if (evicted == 0) return;
    if (t->trace_start >= end) t->trace_start -= evicted;
    if (t->trace_end >= end)   t->trace_end -= evicted;
    for (int i = 0; i < t->n_messages; i++) {
        if (t->messages[i].start >= end) t->messages[i] = (PrKvRange){ t->messages[i].start - evicted, t->messages[i].end - evicted };
    }
    pthread_mutex_lock(&ipc->mu);
    if (turn_idx >= 0 && turn_idx < ipc->n_turns && ipc->turns[turn_idx].role == PR_TURN_ASSISTANT) {
        ipc->turns[turn_idx].tool_gc_evicted += evicted;
    }
    PrTurn *at = reply_turn_locked(ipc);
    if (at) {
        if (at->kv_start >= end) at->kv_start -= evicted;
        at->kv_end = ipc->pos;
    }
    set_tool_receipt_locked(ipc, receipt, heavy && evicted >= 6000u && !t->saved_memory);
    pthread_mutex_unlock(&ipc->mu);
}

/* 1-Turn-Lag sub-5ms tool_gc:
 *   1. First evict the PREVIOUS turn's deferred tool trace (which stayed live in KV during
 *      this turn so immediate follow-up questions saw exact verbatim stdout/file lines!).
 *   2. Keep the CURRENT turn's tool trace hot for the next turn unless the context is filling up.
 *   Skip completely if the context was lost mid-turn so stale positions are never evicted! */
static void clean_up_tool_outputs(PrIpc *ipc, AgentTurn *t) {
    if (ctx_is_lost(ipc) || ipc_is_cancelled_cb(ipc)) return;
    evict_previous_tool_trace(ipc, t);
    if (t->tool_steps == 0 || t->trace_end <= t->trace_start) return;

    bool heavy = (t->tool_steps >= 4 && !t->saved_memory && !t->warned_full);
    if (context_above(ipc, PR_WARN_CTX_PCT)) {
        /* Little room left for the next message: remove them now, which is better than a compaction */
        uint32_t evicted = evict_tool_trace(ipc, t);
        if (evicted == 0) return;
        pthread_mutex_lock(&ipc->mu);
        char receipt[PR_RECEIPT_CAP];
        format_receipt(t, receipt);
        set_tool_receipt_locked(ipc, receipt, heavy && evicted >= 6000u);
        pthread_mutex_unlock(&ipc->mu);
        return;
    }
    /* Keep current turn's verbatim tool outputs live in KV for the next follow-up turn */
    pthread_mutex_lock(&ipc->mu);
    ipc->n_pending_gc = tool_ranges(t, ipc->pending_gc);
    ipc->pending_gc_heavy = heavy;
    ipc->pending_gc_turn_idx = ipc->n_turns - 1;
    format_receipt(t, ipc->pending_gc_receipt);
    pthread_mutex_unlock(&ipc->mu);
}

/* Never leave an empty reply without saying why */
static void explain_empty_reply_locked(PrIpc *ipc) {
    PrTurn *at = reply_turn_locked(ipc);
    if (!at) return;
    pr_str_clear(&at->streaming_tools);
    if (at->text.len > 0 || ipc->cancel_requested) return;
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
                 "[Model ended turn without a text reply (pos %u / %u%s%s). "
                 "Inspect Trace or run /compact.]",
                 ipc->pos, mseq, ipc->notice[0] ? "; " : "", ipc->notice);
    }
    add_app_note_locked(ipc, at, diag);
}

/* Returns false if the message never reached the engine because the chat could not be loaded */
static bool run_user_turn(PrIpc *ipc, const AgentJob *job) {
    pthread_mutex_lock(&ipc->mu);
    int hist_before_turn = (ipc->n_turns >= 2) ? (ipc->n_turns - 2) : 0;
    pthread_mutex_unlock(&ipc->mu);
    if (!sync_session_kv(ipc, hist_before_turn)) return false;

    AgentTurn t = {0};
    if (prepare_context(ipc, hist_before_turn) &&
        send_user_message(ipc, &t, job->user_msg, job->image_path, job->image_page)) {
        run_agent_steps(ipc, &t);
        clean_up_tool_outputs(ipc, &t);
    }
    pr_buf_free(&t.receipt);
    pr_buf_free(&t.last_output);
    pr_buf_free(&t.round);
    free_calls(&t);
    for (int i = 0; i < t.n_steps; i++) tokvec_free(&t.steps[i].ids);
    return true;
}

static void *agent_worker_main(void *arg) {
    AgentJob *job = (AgentJob *)arg;
    PrIpc *ipc = job->ipc;
    bool finished = job->is_compact
        ? sync_session_kv(ipc, -1) && perform_compaction(ipc, "manual /compact", 0, false)
        : run_user_turn(ipc, job);
    /* Commit session .prckpt synchronously BEFORE signaling UI to write session .json */
    if (finished) commit_session_ckpt_sync(ipc);

    pthread_mutex_lock(&ipc->mu);
    if (finished && !job->is_compact) explain_empty_reply_locked(ipc);
    if (!job->is_compact) {
        log_heading_locked(ipc, !finished ? "The message did not reach Nano" : ipc->cancel_requested ? "Stopped by the user" : "End of the reply");
    }
    if (finished) ipc->turn_finished_flag = true;
    if (!finished || ipc->cancel_requested) ipc->waiting_give_back = true;
    ipc->agent_busy = false;
    ipc->cancel_requested = false;
    ipc->doing = NULL;
    if (ipc->sock_fd >= 0) ipc->state = PR_CONN_READY;
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);

    free(job->user_msg);
    free(job->image_path);
    free(job);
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
    ipc->tools_enabled = true;
    ipc->ctx_with_tools = true;
    ipc->think_budget = PR_MAX_THINK_TOKENS;
    strncpy(ipc->sock_path, sock_path ? sock_path : "/tmp/poisson-rouge.sock", sizeof(ipc->sock_path) - 1);
    strncpy(ipc->effort, "low", sizeof(ipc->effort) - 1);

    pr_tools_init(&ipc->tools, workspace_root ? workspace_root : ".", false);
    ipc->tools.is_cancelled = ipc_is_cancelled_cb;
    ipc->tools.cancel_ud = ipc;
}

static void pr_ipc_disconnect(PrIpc *ipc, bool kill_spawned);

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
    for (int i = 0; i < ipc->n_turns; i++) pr_turn_free(&ipc->turns[i]);
    free(ipc->turns);
    pr_str_free(&ipc->kv_history_dump);
    tokvec_free(&ipc->step_ids);
    pr_str_free(&ipc->rpc_last_line);
    pr_str_free(&ipc->compact_buf);
    pr_str_free(&ipc->waiting);
    pthread_cond_destroy(&ipc->rpc_cv);
    pthread_mutex_destroy(&ipc->mu);
}

bool pr_ipc_set_workspace(PrIpc *ipc, const char *workspace_root) {
    if (!ipc) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy || ipc->turn_finished_flag) {
        pr_ipc_notice_locked(ipc, "Wait for Nano to finish before switching workspace");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    pr_tools_set_workspace(&ipc->tools, workspace_root);
    ctx_lost_locked(ipc, NULL);
    pthread_mutex_unlock(&ipc->mu);
    return true;
}

void pr_ipc_set_read_only(PrIpc *ipc, bool read_only) {
    pthread_mutex_lock(&ipc->mu);
    ipc->tools.read_only_mode = read_only; /* sync_session_kv notices the old prompt */
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_set_tools_enabled(PrIpc *ipc, bool enabled) {
    pthread_mutex_lock(&ipc->mu);
    ipc->tools_enabled = enabled; /* sync_session_kv notices the old prompt */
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
    pr_ipc_notice_locked(ipc, "Failed to spawn %s", sa->binary);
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

static void pr_ipc_disconnect(PrIpc *ipc, bool kill_spawned) {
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
        bool can = (ipc->sock_fd >= 0 && !ipc->agent_busy && ipc->n_turns > 0);
        if (!can) {
            pr_ipc_notice_locked(ipc, ipc->sock_fd < 0 ? "Nano is asleep — click Wake Nano first"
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
        pr_ipc_notice_locked(ipc, "Nano is asleep — click Wake Nano first");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    if (ipc->agent_busy) {
        pr_ipc_notice_locked(ipc, "Nano is busy — wait or click Stop");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    if (!pr_turns_reserve(&ipc->turns, &ipc->cap_turns, ipc->n_turns + 2)) {
        pr_ipc_notice_locked(ipc, "Error: out of memory, the message was not sent");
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
    ipc->waiting_give_back = false;
    ipc->state = PR_CONN_PREFILLING;
    ipc->read_total = 0;
    ipc->notice[0] = '\0';
    ipc->active_think_tokens = 0;
    log_entry_locked(ipc, "Message of the user", ut->text.data, ut->text.len);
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
    if (ipc->sock_fd < 0 || ipc->agent_busy || ipc->n_turns == 0) {
        pthread_mutex_unlock(&ipc->mu);
        return;
    }
    ipc->agent_busy = true;
    ipc->cancel_requested = false;
    ipc->waiting_give_back = false;
    ipc->state = PR_CONN_PREFILLING;
    ipc->read_total = 0;
    ipc->notice[0] = '\0';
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
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

bool pr_ipc_reset(PrIpc *ipc) {
    if (!ipc) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy || ipc->turn_finished_flag) {
        pr_ipc_notice_locked(ipc, "Wait for Nano to finish before resetting");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    for (int i = 0; i < ipc->n_turns; i++) pr_turn_free(&ipc->turns[i]);
    ipc->n_turns = 0;
    pr_ipc_ctx_open_locked(ipc, NULL, 0);
    pr_tools_clear_read_stamps(&ipc->tools);
    pr_tools_clear_loaded_memories(&ipc->tools, true);
    ipc->active_think_tokens = 0;
    ipc->total_think_gc = 0;
    ipc->total_tool_gc = 0;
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
    if (!ipc->ctx_ready && !ipc->agent_busy) {
        /* The engine may still hold another chat: never show that one here */
        const char *m = "This chat is not in the engine right now. It is loaded with your next message.";
        pr_str_clear(&ipc->kv_history_dump);
        pr_str_append(&ipc->kv_history_dump, m, strlen(m));
    } else if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"history\"}\n";
        send_raw_line(ipc, c, strlen(c));
    }
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_set_session_paths(PrIpc *ipc, const char *ckpt, const char *log) {
    if (!ipc) return;
    pthread_mutex_lock(&ipc->mu);
    snprintf(ipc->active_ckpt_path, sizeof(ipc->active_ckpt_path), "%s", ckpt ? ckpt : "");
    snprintf(ipc->active_log_path, sizeof(ipc->active_log_path), "%s", log ? log : "");
    pthread_mutex_unlock(&ipc->mu);
}

bool pr_ipc_sleep_engine(PrIpc *ipc) {
    if (!ipc) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy || ipc->turn_finished_flag) {
        pr_ipc_notice_locked(ipc, "Stop Nano before sleeping engine");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"shutdown\"}\n";
        send_raw_line(ipc, c, strlen(c));
        ipc->state = PR_CONN_OFFLINE; /* asked for: the reader has nothing to report */
    }
    ctx_engine_gone_locked(ipc);
    pthread_mutex_unlock(&ipc->mu);
    pr_ipc_disconnect(ipc, true);
    return true;
}

bool pr_ipc_toggle_memory_load(PrIpc *ipc, const char *name_or_slug) {
    if (!ipc || !name_or_slug || !name_or_slug[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy) {
        pr_ipc_notice_locked(ipc, "Wait for Nano to finish before changing loaded memories");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    bool is_loaded = (pr_tools_find_loaded_memory(&ipc->tools, name_or_slug) >= 0);
    bool ok = false;
    if (is_loaded) {
        ok = pr_tools_unload_memory(&ipc->tools, name_or_slug);
    } else {
        char err[128] = {0};
        ok = pr_tools_load_memory(&ipc->tools, name_or_slug, err, sizeof(err));
        if (!ok && err[0]) pr_ipc_notice_locked(ipc, "%s", err);
    }
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return ok;
}

bool pr_ipc_delete_memory(PrIpc *ipc, const char *name_or_slug) {
    if (!ipc || !name_or_slug || !name_or_slug[0]) return false;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->agent_busy) {
        pr_ipc_notice_locked(ipc, "Wait for Nano to finish before deleting memories");
        pthread_mutex_unlock(&ipc->mu);
        pr_plat_wakeup(ipc->plat);
        return false;
    }
    bool ok = pr_tools_delete_memory(&ipc->tools, name_or_slug);
    if (!ok) {
        pr_ipc_notice_locked(ipc, "Failed to delete memory");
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

bool pr_ipc_is_effort(const char *effort) {
    return effort && (strcmp(effort, "low") == 0 || strcmp(effort, "high") == 0 || strcmp(effort, "max") == 0);
}

void pr_ipc_set_effort(PrIpc *ipc, const char *effort) {
    pthread_mutex_lock(&ipc->mu);
    if (pr_ipc_is_effort(effort)) {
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
        strcmp(tool_name, "edit_memory") == 0 ||
        strcmp(tool_name, "delete_memory") == 0 ||
        strcmp(tool_name, "save_memory") == 0;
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
