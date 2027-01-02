/* What does the engine hold when Nano replies?
 *
 * A fake engine keeps a real context (append, checkpoint, restore, evict) and can fail at any
 * step. Every scenario checks that a reply sees all messages of its own chat, in order, and none of
 * another chat. Nothing here looks at the app's internal flags. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "pr_ipc.h"
#include "pr_sessions.h"

void   pr_plat_wakeup(PrPlatform *p) { (void)p; }
bool   pr_plat_trash_file(const char *path) { return unlink(path) == 0; }
char  *pr_plat_pdf_text(const char *path, size_t *len) { (void)path; (void)len; return NULL; }
double pr_plat_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---------- Fake engine ---------- */

#define MAX_CTX   20000
#define MAX_TEXTS 8192
#define FIRST_TEXT_ID 1000u /* below: control tokens; the same text always gets the same id */
#define FILLER_ID 999u
#define T_BOS 1u
#define T_EOS 2u
#define T_INST 3u
#define T_INST_END 4u
#define T_TOOLS 5u
#define T_TOOLS_END 6u
#define T_TOOL_RES 7u
#define T_TOOL_RES_END 8u
#define T_SYS 17u
#define T_SYS_END 18u
#define T_SETTINGS 36u
#define T_SETTINGS_END 37u
#define CKPT_MAGIC 0x54504B43u

typedef enum { F_NONE, F_REJECT, F_BREAK, F_CRASH, F_WAIT_FOR_STOP } FaultKind;

typedef struct {
    pthread_mutex_t mu;
    pthread_t       th;
    int             listen_fd;
    int             client_fd;
    atomic_bool     quit;
    atomic_bool     waiting_for_stop;

    uint32_t        ctx[MAX_CTX];
    uint32_t        n;
    char           *texts[MAX_TEXTS];
    uint32_t        n_texts;
    int             n_replies;

    char            fault_op[16];
    int             fault_after; /* how many matching ops succeed first */
    FaultKind       fault;
    bool            empty_summary;

    char            saw[512];    /* messages in the context at the last reply, in order */
    int             saw_efforts; /* times the effort is written */
    bool            saw_base;    /* system prompt, tools and effort, complete and in Mistral's order */
    int             base_reads;  /* times the system prompt was read, not restored */
    bool            saw_tools;
    bool            saw_write;   /* a tool that read-only mode hides */
    bool            saw_image;
    int             saw_memory;  /* copies of the loaded memory, any version */
    bool            saw_new_memory; /* its text after an edit */
    uint32_t        max_seq;
    bool            forgetful;   /* summaries say nothing useful */
    char            tool_calls[1200]; /* what the next reply asks for, JSON-escaped */
    int             more_tool_calls; /* ask for the same again this many times */
    bool            same_calls;   /* ask for exactly the same again, not with another number in it */
    const char     *think_cut;    /* why the engine ended the next thought, or NULL */
    bool            saw_question; /* context ended with a complete user message */
    bool            repeated_effort; /* some reply had the same effort written twice in a row */
    bool            open_result;  /* some reply started inside a tool result */
    bool            thinks;       /* think before every reply and tool call */
    bool            saw_result;   /* any tool result */
    bool            slow;         /* replies take 0.4 s and end with cache counts */
    int             saw_thoughts; /* earlier thoughts in the context at the last reply */
    int             notices_told;   /* compactions after Nano was told to save what it needs */
    int             notices_missed; /* compactions without that */
    bool            saw_notice;     /* at the last reply */
    bool            old_notice;     /* a notice came back after a compaction */
    bool            just_compacted;
    int             kept_thoughts;  /* earlier thoughts right after the last compaction */
    bool            no_end_mark;    /* some tool result did not follow the end of Nano's calls or another result */
    bool            bad_limits;   /* some reply got less room than there was, or none left after thinking */
} Fake;

static Fake F;

static void reply_line(const char *s) {
    size_t n = strlen(s), off = 0;
    while (off < n) {
        ssize_t w = write(F.client_fd, s + off, n - off);
        if (w <= 0) return;
        off += (size_t)w;
    }
}

static uint32_t intern(const char *s) {
    for (uint32_t i = 0; i < F.n_texts; i++) if (strcmp(F.texts[i], s) == 0) return FIRST_TEXT_ID + i;
    if (F.n_texts == MAX_TEXTS) { fprintf(stderr, "fake engine: too many texts\n"); exit(1); }
    F.texts[F.n_texts] = strdup(s);
    return FIRST_TEXT_ID + F.n_texts++;
}

static const char *text_of(uint32_t id) {
    return (id >= FIRST_TEXT_ID && id - FIRST_TEXT_ID < F.n_texts) ? F.texts[id - FIRST_TEXT_ID] : "";
}

/* Messages are written "msg-A1"; lists their names in order of first appearance: "A1 A2" */
static void list_messages(const uint32_t *ids, uint32_t n, char *out, size_t cap) {
    out[0] = '\0';
    for (uint32_t i = 0; i < n; i++) {
        for (const char *p = text_of(ids[i]); (p = strstr(p, "msg-")) != NULL; p += 4) {
            char name[4] = { p[4], p[4] ? p[5] : '\0', '\0', '\0' };
            if (strstr(out, name)) continue;
            size_t len = strlen(out);
            snprintf(out + len, cap - len, "%s%s", len ? " " : "", name);
        }
    }
}

static bool ctx_has(const char *needle) {
    for (uint32_t i = 0; i < F.n; i++) if (strstr(text_of(F.ctx[i]), needle)) return true;
    return false;
}

static bool starts_in_order(void) {
    const uint32_t *c = F.ctx;
    if (F.n < 10 || c[0] != T_BOS || c[1] != T_SYS || !strstr(text_of(c[2]), "You are Poisson Rouge") || c[3] != T_SYS_END) return false;
    c += 4;
    if (c[0] == T_TOOLS) {
        if (!strstr(text_of(c[1]), "List immediate subdirectories") || c[2] != T_TOOLS_END) return false;
        c += 3;
    }
    return c[0] == T_SETTINGS && strstr(text_of(c[1]), "reasoning_effort") && c[2] == T_SETTINGS_END &&
           c[3] != T_TOOLS;
}

static uint32_t num(const char *line, const char *key) {
    const char *p = strstr(line, key);
    return p ? (uint32_t)strtoul(p + strlen(key), NULL, 10) : 0u;
}

static void path_arg(const char *line, char *out, size_t cap) {
    const char *p = strstr(line, "\"path\":\"");
    size_t n = 0;
    if (p) for (p += 8; *p && *p != '"' && n + 1 < cap; p++) out[n++] = *p;
    out[n] = '\0';
}

static bool save_ids(const char *path, const uint32_t *ids, uint32_t n) {
    uint32_t hdr[3] = { CKPT_MAGIC, 1u, n };
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fwrite(hdr, sizeof(hdr), 1, f) == 1 && fwrite(ids, sizeof(uint32_t), n, f) == n;
    return fclose(f) == 0 && ok;
}

static bool load_ids(const char *path, uint32_t *ids, uint32_t *n) {
    uint32_t hdr[3] = { 0 };
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    bool ok = fread(hdr, sizeof(hdr), 1, f) == 1 && hdr[0] == CKPT_MAGIC && hdr[2] <= MAX_CTX &&
              fread(ids, sizeof(uint32_t), hdr[2], f) == hdr[2];
    fclose(f);
    *n = hdr[2];
    return ok;
}

static FaultKind take_fault(const char *op) {
    if (F.fault == F_NONE || strcmp(F.fault_op, op) != 0) return F_NONE;
    if (F.fault_after-- > 0) return F_NONE;
    FaultKind k = F.fault;
    F.fault = F_NONE;
    return k;
}

/* Reads commands until the app sends cancel. Returns false if the app went away. */
static bool wait_for_stop(FILE *rf, char *line, size_t cap) {
    pthread_mutex_unlock(&F.mu);
    atomic_store(&F.waiting_for_stop, true);
    bool got = false;
    while (!got && fgets(line, (int)cap, rf)) got = strstr(line, "\"op\":\"cancel\"") != NULL;
    atomic_store(&F.waiting_for_stop, false);
    pthread_mutex_lock(&F.mu);
    return got;
}

/* Returns false when the engine "process" ends */
static bool handle(char *line, FILE *rf, size_t cap) {
    static char out[1u << 16];
    char op[32] = { 0 }, path[1024];
    const char *o = strstr(line, "\"op\":\"");
    if (o) sscanf(o + 6, "%31[a-z_]", op);
    FaultKind fault = take_fault(op);
    if (fault == F_CRASH) return false;
    if (fault == F_REJECT) {
        snprintf(out, sizeof(out), "{\"ev\":\"err\",\"msg\":\"%s\"}\n",
                 strcmp(op, "append") == 0 ? "context_overflow" : "rejected");
        reply_line(out);
        return true;
    }
    if (fault == F_BREAK) {
        /* The real engine clears its context when an operation fails halfway */
        F.n = 0;
        if (strcmp(op, "generate") == 0) {
            reply_line("{\"ev\":\"tok\",\"id\":9,\"cls\":\"content\",\"s\":\"half a rep\"}\n");
            reply_line("{\"ev\":\"done\",\"reason\":\"error\",\"pos\":0,\"generated\":1}\n");
        } else {
            snprintf(out, sizeof(out), "{\"ev\":\"err\",\"msg\":\"%s\"}\n",
                     strcmp(op, "restore") == 0 ? "checkpoint_load_failed" : "prefill_failed");
            reply_line(out);
        }
        return true;
    }

    if (strcmp(op, "status") == 0) {
        snprintf(out, sizeof(out), "{\"ev\":\"status\",\"pos\":%u,\"max_seq\":%u}\n", F.n, F.max_seq);
        reply_line(out);
    } else if (strcmp(op, "reset") == 0) {
        F.n = 0;
        reply_line("{\"ev\":\"ok\",\"op\":\"reset\",\"pos\":0}\n");
    } else if (strcmp(op, "tokenize") == 0) {
        /* One id per text; BIGTEXT is 100, and "WEIGHS 500" says how many */
        size_t w = (size_t)snprintf(out, sizeof(out), "{\"ev\":\"ok\",\"op\":\"tokenize\",\"ids\":[%u", intern(line));
        uint32_t size = strstr(line, "BIGTEXT") ? 100u : num(line, "WEIGHS ");
        for (uint32_t i = 1; i < size; i++) w += (size_t)snprintf(out + w, sizeof(out) - w, ",%u", FILLER_ID);
        snprintf(out + w, sizeof(out) - w, "]}\n");
        reply_line(out);
    } else if (strcmp(op, "append") == 0) {
        uint32_t ids[MAX_CTX], n = 0;
        if (strstr(line, "\"reset\":true")) F.n = 0;
        char *p = strstr(line, "\"ids\":[");
        for (p = p ? p + 7 : NULL; p && *p && *p != ']'; p += (*p == ',')) ids[n++] = (uint32_t)strtoul(p, &p, 10);
        if (fault == F_WAIT_FOR_STOP) {
            if (!wait_for_stop(rf, line, cap)) return false;
            n /= 2; /* like the real engine: "ok", but only part of it went in */
        }
        if (n > 2 && ids[0] == T_BOS) F.base_reads++;
        memcpy(F.ctx + F.n, ids, n * sizeof(uint32_t));
        F.n += n;
        snprintf(out, sizeof(out), "{\"ev\":\"ok\",\"op\":\"append\",\"added\":%u,\"pos\":%u,\"cancelled\":%s,\"ms\":1.0}\n",
                 n, F.n, fault == F_WAIT_FOR_STOP ? "true" : "false");
        reply_line(out);
    } else if (strcmp(op, "append_image") == 0) {
        if (fault == F_WAIT_FOR_STOP && !wait_for_stop(rf, line, cap)) return false;
        if (fault != F_WAIT_FOR_STOP) F.ctx[F.n++] = intern("<pixels>");
        snprintf(out, sizeof(out), "{\"ev\":\"ok\",\"op\":\"append_image\",\"added\":%u,\"cancelled\":%s,\"pos\":%u}\n",
                 fault == F_WAIT_FOR_STOP ? 0u : 1u, fault == F_WAIT_FOR_STOP ? "true" : "false", F.n);
        reply_line(out);
    } else if (strcmp(op, "generate") == 0) {
        char list[512];
        list_messages(F.ctx, F.n, list, sizeof(list));
        bool compacting = strstr(line, "stop_ids") != NULL;
        int open = 0;
        for (uint32_t i = 0; i < F.n; i++) open += (F.ctx[i] == T_TOOL_RES) - (F.ctx[i] == T_TOOL_RES_END);
        if (open != 0) F.open_result = true;
        if (!compacting) {
            snprintf(F.saw, sizeof(F.saw), "%s", list);
            F.saw_base = starts_in_order();
            F.saw_efforts = 0;
            const char *last = "";
            for (uint32_t i = 0; i + 1 < F.n; i++) {
                if (F.ctx[i] != T_SETTINGS) continue;
                const char *now = text_of(F.ctx[i + 1]);
                if (strcmp(now, last) == 0) F.repeated_effort = true;
                last = now;
                F.saw_efforts++;
            }
            F.saw_tools = ctx_has("List immediate subdirectories");
            F.saw_write = ctx_has("write_file\\\"");
            F.saw_image = ctx_has("<pixels>");
            F.saw_memory = 0;
            for (uint32_t i = 0; i < F.n; i++) F.saw_memory += strstr(text_of(F.ctx[i]), "[Loaded memory: facts]") != NULL;
            F.saw_new_memory = ctx_has("[Loaded memory: facts]\\nnew memory text");
            F.saw_question = F.n > 0 && F.ctx[F.n - 1] == T_INST_END;
            F.saw_notice = ctx_has("[Context notice:");
            F.saw_result = false;
            for (uint32_t i = 0; i < F.n; i++) F.saw_result |= F.ctx[i] == T_TOOL_RES;
            if (F.just_compacted && F.saw_notice) F.old_notice = true;
            for (uint32_t i = 1; i < F.n; i++)
                if (F.ctx[i] == T_TOOL_RES && F.ctx[i - 1] != T_EOS && F.ctx[i - 1] != T_TOOL_RES_END) F.no_end_mark = true;
            F.saw_thoughts = 0;
            for (uint32_t i = 0; i < F.n; i++) F.saw_thoughts += strcmp(text_of(F.ctx[i]), "<thought>") == 0;
            if (F.just_compacted) F.kept_thoughts = F.saw_thoughts;
            F.just_compacted = false;
            uint32_t room = F.max_seq > F.n + 64u ? F.max_seq - F.n - 64u : 64u;
            if (num(line, "\"max_tokens\":") != room || num(line, "\"think_budget\":") > room / 2u) F.bad_limits = true;
            if (F.thinks) {
                snprintf(out, sizeof(out), "{\"ev\":\"tok\",\"id\":%u,\"cls\":\"think\",\"s\":\"thought\"}\n", intern("<thought>"));
                reply_line(out);
                /* Like the real engine: gc_think removes it at the end, unless the reply calls a tool */
                if (F.tool_calls[0] || !strstr(line, "\"gc_think\":true")) F.ctx[F.n++] = intern("<thought>");
            }
        }
        if (!compacting && F.tool_calls[0]) {
            /* The same calls step after step look like going in circles: number them */
            char calls[4096];
            size_t w = 0;
            for (const char *p = F.tool_calls; *p && w + 32 < sizeof(calls); p++) {
                calls[w++] = *p;
                if (*p == '{' && !F.same_calls) w += (size_t)snprintf(calls + w, sizeof(calls) - w, "\\\"n\\\":%d%s", F.more_tool_calls, p[1] == '}' ? "" : ",");
            }
            calls[w] = '\0';
            snprintf(out, sizeof(out), "{\"ev\":\"tok\",\"id\":%u,\"cls\":\"tool\",\"s\":\"%s\"}\n", intern(calls), calls);
            reply_line(out);
            F.ctx[F.n++] = intern(calls);
            if (F.more_tool_calls-- <= 0) F.tool_calls[0] = '\0';
            snprintf(out, sizeof(out), "{\"ev\":\"done\",\"reason\":\"eos\",\"pos\":%u,\"generated\":1}\n", F.n);
            reply_line(out);
            return true;
        }
        char text[640] = { 0 };
        if (compacting) {
            if (ctx_has("[Context notice:")) F.notices_told++;
            else F.notices_missed++;
            F.just_compacted = true;
            /* Summarize by naming every message, so later checks can find them */
            size_t w = 0;
            for (char *t = strtok(list, " "); t; t = strtok(NULL, " "))
                w += (size_t)snprintf(text + w, sizeof(text) - w, "msg-%s ", t);
            if (F.empty_summary) text[0] = '\0';
            if (F.forgetful) snprintf(text, sizeof(text), "summary");
        } else {
            snprintf(text, sizeof(text), "reply %d", ++F.n_replies);
        }
        if (text[0]) {
            snprintf(out, sizeof(out), "{\"ev\":\"tok\",\"id\":9,\"cls\":\"content\",\"s\":\"%s\"}\n", text);
            reply_line(out);
            F.ctx[F.n++] = intern(text);
        }
        if (F.slow && !compacting) {
            usleep(400000); /* long enough for a new speed while writing */
            reply_line("{\"ev\":\"tok\",\"id\":9,\"cls\":\"content\",\"s\":\".\"}\n");
        }
        const char *reason = "eos";
        if (fault == F_WAIT_FOR_STOP) {
            if (!wait_for_stop(rf, line, cap)) return false;
            reason = "cancelled";
        }
        char cut[40] = "";
        if (F.think_cut) snprintf(cut, sizeof(cut), ",\"think_cut\":\"%s\"", F.think_cut);
        snprintf(out, sizeof(out), "{\"ev\":\"done\",\"reason\":\"%s\",\"pos\":%u,\"generated\":1%s%s}\n", reason, F.n,
                 F.slow ? ",\"hits\":90,\"misses\":10" : "", cut);
        reply_line(out);
    } else if (strcmp(op, "checkpoint") == 0) {
        path_arg(line, path, sizeof(path));
        if (save_ids(path, F.ctx, F.n)) {
            snprintf(out, sizeof(out), "{\"ev\":\"ok\",\"op\":\"checkpoint\",\"pos\":%u}\n", F.n);
            reply_line(out);
        } else {
            reply_line("{\"ev\":\"err\",\"msg\":\"checkpoint_save_failed\"}\n");
        }
    } else if (strcmp(op, "restore") == 0) {
        path_arg(line, path, sizeof(path));
        if (load_ids(path, F.ctx, &F.n)) {
            snprintf(out, sizeof(out), "{\"ev\":\"ok\",\"op\":\"restore\",\"pos\":%u}\n", F.n);
            reply_line(out);
        } else {
            F.n = 0;
            reply_line("{\"ev\":\"err\",\"msg\":\"checkpoint_load_failed\"}\n");
        }
    } else if (strcmp(op, "kv_evict") == 0) {
        uint32_t a = num(line, "\"start\":"), b = num(line, "\"end\":");
        if (b > F.n || a >= b) {
            reply_line("{\"ev\":\"err\",\"msg\":\"bad_range\"}\n");
        } else {
            memmove(F.ctx + a, F.ctx + b, (F.n - b) * sizeof(uint32_t));
            F.n -= b - a;
            snprintf(out, sizeof(out), "{\"ev\":\"ok\",\"op\":\"kv_evict\",\"evicted\":%u,\"pos\":%u}\n", b - a, F.n);
            reply_line(out);
        }
    } else if (strcmp(op, "shutdown") == 0) {
        return false;
    }
    return true;
}

static void *fake_main(void *arg) {
    (void)arg;
    size_t cap = 1u << 20;
    char *line = malloc(cap);
    for (;;) {
        int fd = accept(F.listen_fd, NULL, NULL);
        if (fd < 0 || atomic_load(&F.quit)) { if (fd >= 0) close(fd); break; }
        FILE *rf = fdopen(fd, "r");
        pthread_mutex_lock(&F.mu);
        F.client_fd = fd;
        F.n = 0; /* a new process starts empty */
        pthread_mutex_unlock(&F.mu);
        while (fgets(line, (int)cap, rf)) {
            pthread_mutex_lock(&F.mu);
            bool alive = handle(line, rf, cap);
            pthread_mutex_unlock(&F.mu);
            if (!alive) break;
        }
        pthread_mutex_lock(&F.mu);
        F.client_fd = -1;
        fclose(rf);
        pthread_mutex_unlock(&F.mu);
    }
    free(line);
    return NULL;
}

/* ---------- The app side, as pr_app.c drives it ---------- */

static char g_dir[256], g_vault[300], g_sock[108];
static PrIpc *g_ipc;
static PrSessionStore g_store;
static const char *g_name;
static int g_failed;

static void fail(const char *what, const char *got, const char *want) {
    printf("[FAIL] %s: %s: got \"%s\", want \"%s\"\n", g_name, what, got, want);
    g_failed++;
}

static void wait_idle(void) {
    for (int i = 0; i < 5000; i++) {
        pthread_mutex_lock(&g_ipc->mu);
        bool busy = g_ipc->agent_busy;
        pthread_mutex_unlock(&g_ipc->mu);
        if (!busy) return;
        usleep(1000);
    }
    fprintf(stderr, "[FAIL] %s: app hangs\n", g_name);
    exit(1);
}

static void wait_offline(void) {
    for (int i = 0; i < 5000; i++) {
        pthread_mutex_lock(&g_ipc->mu);
        bool off = g_ipc->sock_fd < 0;
        pthread_mutex_unlock(&g_ipc->mu);
        if (off) return;
        usleep(1000);
    }
    fprintf(stderr, "[FAIL] %s: app did not notice the engine is gone\n", g_name);
    exit(1);
}

static void sync_ckpt_path(void) {
    char p[1024] = { 0 }, log[1024] = { 0 };
    if (g_store.active_id[0]) {
        pr_sessions_ckpt_path(&g_store, g_store.active_id, p, sizeof(p));
        pr_sessions_log_path(&g_store, g_store.active_id, log, sizeof(log));
    }
    pr_ipc_set_session_paths(g_ipc, p, log);
}

/* One UI frame after something happened */
static void frame(void) {
    wait_idle();
    pthread_mutex_lock(&g_ipc->mu);
    bool finished = g_ipc->turn_finished_flag;
    g_ipc->turn_finished_flag = false;
    pthread_mutex_unlock(&g_ipc->mu);
    if (finished && !pr_sessions_save_active(&g_store, g_ipc, NULL, 0)) fail("save chat", "failed", "saved");
    pr_ipc_request_status(g_ipc);
    usleep(5000);
    wait_idle();
}

static void wake_nano(void) {
    if (!pr_ipc_connect(g_ipc)) { fprintf(stderr, "[FAIL] %s: connect\n", g_name); exit(1); }
    usleep(5000);
    frame();
}

static void send_msg(const char *text) {
    pthread_mutex_lock(&F.mu);
    F.saw[0] = '\0';
    pthread_mutex_unlock(&F.mu);
    if (!pr_ipc_send_user_message(g_ipc, text)) fail("send", g_ipc->notice, "accepted");
}

static void ask(const char *text) {
    send_msg(text);
    frame();
}

/* Ask, and check which messages the engine held while replying */
static void expect(const char *text, const char *messages) {
    ask(text);
    pthread_mutex_lock(&F.mu);
    if (strcmp(F.saw, messages) != 0) fail("messages in context", F.saw, messages);
    if (F.saw[0] && !F.saw_base) fail("system prompt", "missing", "complete");
    if (F.saw[0] && F.saw_tools != g_ipc->tools_enabled) fail("tools in prompt", F.saw_tools ? "yes" : "no", F.saw_tools ? "no" : "yes");
    if (F.saw[0] && g_ipc->tools_enabled && F.saw_write == g_ipc->tools.read_only_mode)
        fail("prompt mode", F.saw_write ? "read-write" : "read-only", F.saw_write ? "read-only" : "read-write");
    if (F.saw[0] && !F.saw_question) fail("end of context", "something else", "the user's message");
    pthread_mutex_unlock(&F.mu);
}

static void stop_when_engine_waits(void) {
    for (int i = 0; i < 5000 && !atomic_load(&F.waiting_for_stop); i++) usleep(1000);
    pr_ipc_cancel(g_ipc);
    frame();
}

static void break_next(const char *op, int after, FaultKind k) {
    pthread_mutex_lock(&F.mu);
    snprintf(F.fault_op, sizeof(F.fault_op), "%s", op);
    F.fault_after = after;
    F.fault = k;
    pthread_mutex_unlock(&F.mu);
}

static void kill_engine(void) {
    pthread_mutex_lock(&F.mu);
    if (F.client_fd >= 0) shutdown(F.client_fd, SHUT_RDWR);
    pthread_mutex_unlock(&F.mu);
    wait_offline();
}

static void new_chat(const char *title, char *id_out) {
    if (!pr_ipc_reset(g_ipc)) fail("new chat", "refused", "accepted");
    pr_sessions_new_thread(&g_store, title);
    sync_ckpt_path();
    frame();
    if (id_out) snprintf(id_out, 48, "%s", g_store.active_id);
}

static void open_chat(const char *id) {
    if (!pr_sessions_load(&g_store, id, g_ipc)) fail("open chat", "failed", "opened");
    sync_ckpt_path();
    frame();
}

static void start_app(void) {
    g_ipc = calloc(1, sizeof(*g_ipc));
    pr_ipc_init(g_ipc, NULL, g_sock, g_vault);
    pr_sessions_init(&g_store, g_ipc->tools.workspace_real);
}

static void quit_app(void) {
    pr_sessions_free(&g_store);
    pr_ipc_destroy(g_ipc);
    free(g_ipc);
}

/* Quit, start again and open the chat: checks what was left on disk */
static void reopen(const char *id) {
    quit_app();
    start_app();
    wake_nano();
    open_chat(id);
}

static void damage_ckpt(const char *id) {
    char p[1024];
    struct stat sb;
    pr_sessions_ckpt_path(&g_store, id, p, sizeof(p));
    if (stat(p, &sb) != 0 || truncate(p, sb.st_size / 2) != 0) fail("saved state", "missing", p);
}

/* ---------- Scenarios. Each starts with chat A holding A1 and A2. ---------- */

static char A[48];

static void s_plain(void)            { expect("msg-A3", "A1 A2 A3"); reopen(A); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_new_chat(void)         { new_chat("B", NULL); expect("msg-B1", "B1"); expect("msg-B2", "B1 B2"); }
static void s_switch_chats(void) {
    char B[48];
    new_chat("B", B);
    expect("msg-B1", "B1");
    open_chat(A); expect("msg-A3", "A1 A2 A3");
    open_chat(B); expect("msg-B2", "B1 B2");
    open_chat(A); expect("msg-A4", "A1 A2 A3 A4");
}
static void s_damaged_file(void)     { new_chat("B", NULL); ask("msg-B1"); damage_ckpt(A); open_chat(A); expect("msg-A3", "A1 A2 A3"); reopen(A); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_restore_breaks(void)   { new_chat("B", NULL); ask("msg-B1"); break_next("restore", 0, F_BREAK); open_chat(A); expect("msg-A3", "A1 A2 A3"); }
static void s_restore_crashes(void)  { new_chat("B", NULL); ask("msg-B1"); break_next("restore", 0, F_CRASH); open_chat(A); ask("msg-A3"); wait_offline(); wake_nano(); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_open_while_asleep(void) {
    new_chat("B", NULL); ask("msg-B1");
    if (!pr_ipc_sleep_engine(g_ipc)) fail("sleep", "refused", "accepted");
    open_chat(A); wake_nano(); expect("msg-A3", "A1 A2 A3");
}
static void s_sleep(void)            { if (!pr_ipc_sleep_engine(g_ipc)) fail("sleep", "refused", "accepted"); wake_nano(); expect("msg-A3", "A1 A2 A3"); reopen(A); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_crash_idle(void)       { kill_engine(); frame(); wake_nano(); expect("msg-A3", "A1 A2 A3"); reopen(A); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_crash_reopen(void)     { kill_engine(); frame(); wake_nano(); reopen(A); expect("msg-A3", "A1 A2 A3"); }
static void s_crash_in_reply(void)   { break_next("generate", 0, F_CRASH); ask("msg-A3"); wait_offline(); wake_nano(); expect("msg-A4", "A1 A2 A3 A4"); reopen(A); expect("msg-A5", "A1 A2 A3 A4 A5"); }
static void s_reply_breaks(void)     { break_next("generate", 0, F_BREAK); ask("msg-A3"); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_prefill_breaks(void)   { break_next("append", 0, F_BREAK); ask("msg-A3"); expect("msg-A4", "A1 A2 A3 A4"); reopen(A); expect("msg-A5", "A1 A2 A3 A4 A5"); }
static void s_too_long(void)         { break_next("append", 0, F_REJECT); ask("msg-A3"); expect("msg-A4", "A1 A2 A4"); }
static void s_save_fails(void)       { break_next("checkpoint", 0, F_REJECT); ask("msg-A3"); expect("msg-A4", "A1 A2 A3 A4"); reopen(A); expect("msg-A5", "A1 A2 A3 A4 A5"); }
static void s_stop_reply(void)       { break_next("generate", 0, F_WAIT_FOR_STOP); send_msg("msg-A3"); stop_when_engine_waits(); expect("msg-A4", "A1 A2 A3 A4"); reopen(A); expect("msg-A5", "A1 A2 A3 A4 A5"); }
static void s_stop_reading(void)     { break_next("append", 0, F_WAIT_FOR_STOP); send_msg("msg-A3"); stop_when_engine_waits(); expect("msg-A4", "A1 A2 A3 A4"); reopen(A); expect("msg-A5", "A1 A2 A3 A4 A5"); }
static void s_stop_image(void) {
    break_next("append_image", 0, F_WAIT_FOR_STOP);
    if (!pr_ipc_send_user_message_ex(g_ipc, "msg-A3", "/tmp/picture.png", 0)) fail("send", "refused", "accepted");
    stop_when_engine_waits();
    expect("msg-A4", "A1 A2 A3 A4");
}
static void s_stop_base(void) {
    /* Stop while the system prompt itself is being read, then start other chats */
    pr_ipc_set_tools_enabled(g_ipc, false);
    break_next("append", 0, F_WAIT_FOR_STOP); send_msg("msg-A3"); stop_when_engine_waits();
    expect("msg-A4", "A1 A2 A3 A4");
    new_chat("B", NULL); expect("msg-B1", "B1");
}
static void s_stop_replay(void) {
    kill_engine(); frame(); wake_nano();
    break_next("append", 0, F_WAIT_FOR_STOP); send_msg("msg-A3"); stop_when_engine_waits();
    expect("msg-A4", "A1 A2 A3 A4");
}
static void s_read_only(void)        { pr_ipc_set_read_only(g_ipc, true); expect("msg-A3", "A1 A2 A3"); pr_ipc_set_read_only(g_ipc, false); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_tools_off(void)        { pr_ipc_set_tools_enabled(g_ipc, false); expect("msg-A3", "A1 A2 A3"); if (ctx_has("Saved memories for this workspace")) fail("memory list", "sent", "left out"); reopen(A); }
static void compact(void)            { pr_ipc_compact(g_ipc); frame(); }
static void s_compact(void)          { compact(); expect("msg-A3", "A1 A2 A3"); reopen(A); expect("msg-A4", "A1 A2 A3 A4"); }
static void s_compact_empty(void)    { F.empty_summary = true; compact(); expect("msg-A3", "A1 A2 A3"); }
static void s_compact_no_undo(void)  { F.empty_summary = true; break_next("restore", 0, F_BREAK); compact(); expect("msg-A3", "A1 A2 A3"); }
static void s_compact_no_save(void)  { F.empty_summary = true; break_next("checkpoint", 0, F_REJECT); compact(); expect("msg-A3", "A1 A2 A3"); }
static void s_compact_breaks(void)   { break_next("generate", 0, F_BREAK); compact(); expect("msg-A3", "A1 A2 A3"); }
static void s_compact_crashes(void)  { break_next("generate", 0, F_CRASH); compact(); wait_offline(); wake_nano(); expect("msg-A3", "A1 A2 A3"); }
static void s_compact_rebuild(void)  { break_next("append", 1, F_BREAK); compact(); expect("msg-A3", "A1 A2 A3"); }
static int n_compactions(void) {
    int notes = 0;
    for (int i = 0; i < g_ipc->n_turns; i++) notes += g_ipc->turns[i].role == PR_TURN_SYSTEM_NOTE;
    return notes;
}
/* Nano's next reply asks for these tools, and for the same again `more` times */
static void use_tools(const char *calls, int more) {
    pthread_mutex_lock(&F.mu);
    snprintf(F.tool_calls, sizeof(F.tool_calls), "%s", calls);
    F.more_tool_calls = more;
    pthread_mutex_unlock(&F.mu);
}
static void set_engine_size(uint32_t max_seq) {
    pthread_mutex_lock(&F.mu);
    F.max_seq = max_seq;
    pthread_mutex_unlock(&F.mu);
    frame();
}
static void write_vault_file(const char *name, const char *text) {
    char p[400];
    snprintf(p, sizeof(p), "%s/%s", g_vault, name);
    FILE *f = fopen(p, "wb");
    if (!f || fputs(text, f) < 0 || fclose(f) != 0) fail("vault file", "failed", "written");
}
static void s_compact_in_task(void) {
    /* After a compaction there is room for one tool result, not for two: one task needs several compactions */
    set_engine_size(32);
    use_tools("[TOOL_CALLS]list_memories[ARGS]{}", 5);
    ask("msg-A3");
    if (strcmp(F.saw, "A1 A2 A3") != 0) fail("messages in context", F.saw, "A1 A2 A3");
    if (n_compactions() != 3) fail("compactions", "another number", "3");
}
static void check_too_long(void) {
    write_vault_file("big.md", "BIGTEXT\n");
    set_engine_size(60);
    use_tools("[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"big.md\\\"}", 0);
    ask("msg-A3");
    pthread_mutex_lock(&F.mu);
    if (strcmp(F.saw, "A1 A2 A3") != 0) fail("messages in context", F.saw, "A1 A2 A3");
    if (!ctx_has("its result does not fit in the context") || !ctx_has("read_tool_output(id=")) fail("too long result", "not mentioned", "mentioned");
    if (ctx_has("BIGTEXT")) fail("too long result", "sent", "left out");
    pthread_mutex_unlock(&F.mu);
}
static void s_result_too_long(void) {
    check_too_long();
    if (n_compactions() != 1) fail("compactions", "another number", "1");
}
static void s_result_too_long_no_compact(void) { F.empty_summary = true; check_too_long(); if (n_compactions()) fail("compactions", "some", "0"); }
#define VIEW_AND_LIST "[TOOL_CALLS]view_image[ARGS]{\\\"path\\\":\\\"p.png\\\"}[TOOL_CALLS]list_memories[ARGS]{}"
static void s_image_then_full(void) {
    /* No room and nothing to compact: the turn stops, but the image's result was closed */
    write_vault_file("p.png", "x");
    F.empty_summary = true;
    set_engine_size(19);
    use_tools(VIEW_AND_LIST, 0);
    ask("msg-A3");
    if (!strstr(g_ipc->turns[g_ipc->n_turns - 1].text.data, "Context window full")) fail("reply", "goes on", "Context window full");
    set_engine_size(65536);
    expect("msg-A4", "A1 A2 A3 A4");
    if (!F.saw_image) fail("image", "gone", "still there");
}
static void s_image_then_failure(void) {
    /* One tokenizer failure per round, each time one step later: before, at and after the image */
    write_vault_file("p.png", "x");
    for (int i = 0; i < 9; i++) {
        break_next("tokenize", i, F_REJECT);
        use_tools(VIEW_AND_LIST, 0);
        ask("msg-A3");
        F.fault = F_NONE; F.tool_calls[0] = '\0';
        ask("msg-A4");
    }
}
static void s_switches_while_busy(void) {
    use_tools("[TOOL_CALLS]edit_file[ARGS]{}", 20); /* looks at the read-only switch */
    send_msg("msg-A3");
    for (int i = 0; i < 100; i++) {
        pr_ipc_set_tools_enabled(g_ipc, i & 1);
        pr_ipc_set_read_only(g_ipc, i & 1);
        usleep(100);
    }
    pr_ipc_set_read_only(g_ipc, false);
    frame();
    use_tools("", 0); /* not asked for if the tools were off when the turn began */
    expect("msg-A4", "A1 A2 A3 A4");
}
static void s_compact_stop(void)     { break_next("generate", 0, F_WAIT_FOR_STOP); pr_ipc_compact(g_ipc); stop_when_engine_waits(); expect("msg-A3", "A1 A2 A3"); }
static void s_compact_after_wake(void) { kill_engine(); frame(); wake_nano(); compact(); expect("msg-A3", "A1 A2 A3"); }
/* A loaded memory is in the context as text, once, in its latest version */
static void write_memory(const char *text) {
    char p[800];
    snprintf(p, sizeof(p), "%s/facts.md", g_ipc->tools.memories_dir);
    FILE *f = fopen(p, "w");
    if (!f) { fail("memory file", "failed", "written"); return; }
    fputs(text, f);
    fclose(f);
}
static void toggle_memory(void) {
    if (!pr_ipc_toggle_memory_load(g_ipc, "facts")) fail("load memory", g_ipc->notice, "done");
}
static void expect_memory(const char *text, const char *messages, int copies) {
    expect(text, messages);
    char got[16], want[16];
    snprintf(got, sizeof(got), "%d", F.saw_memory);
    snprintf(want, sizeof(want), "%d", copies);
    if (F.saw_memory != copies) fail("copies of the memory", got, want);
}
static void load_facts(void)         { write_memory("memory text"); toggle_memory(); expect_memory("msg-A3", "A1 A2 A3", 1); }
static void s_memory(void) {
    load_facts(); expect_memory("msg-A4", "A1 A2 A3 A4", 1);
    reopen(A); expect_memory("msg-A5", "A1 A2 A3 A4 A5", 1);
    toggle_memory(); expect_memory("msg-A6", "A1 A2 A3 A4 A5 A6", 0);
    toggle_memory(); expect_memory("msg-A7", "A1 A2 A3 A4 A5 A6 A7", 1);
}
static void s_memory_changed(void) {
    load_facts(); write_memory("new memory text");
    expect_memory("msg-A4", "A1 A2 A3 A4", 1);
    if (!F.saw_new_memory) fail("memory version", "old", "new");
}
static uint32_t count_ctx(const char *needle) {
    uint32_t n = 0;
    pthread_mutex_lock(&F.mu);
    for (uint32_t i = 0; i < F.n; i++) n += strstr(text_of(F.ctx[i]), needle) != NULL;
    pthread_mutex_unlock(&F.mu);
    return n;
}
static void expect_count(const char *needle, uint32_t want) {
    char got[16], w[16];
    snprintf(got, sizeof(got), "%u", count_ctx(needle));
    snprintf(w, sizeof(w), "%u", want);
    if (strcmp(got, w) != 0) fail(needle, got, w);
}
static void write_note(const char *name) {
    char p[800];
    snprintf(p, sizeof(p), "%s/%s.md", g_vault, name);
    FILE *f = fopen(p, "w");
    if (!f) { fail("note", "failed", "written"); return; }
    fclose(f);
}
static void s_memory_list(void) {
    /* Chat A started without memories. A new one is listed with the next message, and only once */
    expect_count("Saved memories for this workspace now: none", 1);
    write_memory("memory text");
    expect("msg-A3", "A1 A2 A3"); expect_count("  - facts", 1);
    expect("msg-A4", "A1 A2 A3 A4"); expect_count("  - facts", 1);
    write_memory("other memory text");
    expect("msg-A5", "A1 A2 A3 A4 A5"); expect_count("  - facts — other", 1);
    /* Compaction and a chat rebuilt from its text start over: listed once, also before the next message */
    compact(); expect_count("  - facts", 1);
    expect("msg-A6", "A1 A2 A3 A4 A5 A6"); expect_count("  - facts", 1);
    damage_ckpt(A); reopen(A);
    expect("msg-A7", "A1 A2 A3 A4 A5 A6 A7"); expect_count("  - facts", 1);
    /* A compaction that was undone, and a message that never went in */
    break_next("append", 1, F_BREAK); compact();
    expect("msg-A8", "A1 A2 A3 A4 A5 A6 A7 A8"); expect_count("  - facts", 1);
    write_memory("third memory text");
    break_next("append", 0, F_REJECT); ask("msg-A9");
    expect("msg-B1", "A1 A2 A3 A4 A5 A6 A7 A8 B1"); expect_count("  - facts — third", 1);
    pr_ipc_set_tools_enabled(g_ipc, false);
    ask("msg-B2"); expect_count("Saved memories", 0);
}
static void s_same_start(void) {
    /* New notes, memories and commits do not make Nano read the instructions again */
    write_note("fresh-note"); write_memory("memory text");
    int reads = F.base_reads;
    new_chat("B", NULL); expect("msg-B1", "B1");
    expect_count("fresh-note.md", 1); expect_count("  - facts", 1);
    if (F.base_reads != reads) fail("system prompt", "read again", "reused");
}
static void s_new_start(void) {
    /* The saved start holds the effort, so another effort cannot reuse it */
    int reads = F.base_reads;
    pthread_mutex_lock(&g_ipc->mu);
    char before[16];
    snprintf(before, sizeof(before), "%s", g_ipc->effort);
    snprintf(g_ipc->effort, sizeof(g_ipc->effort), "%s", strcmp(before, "max") ? "max" : "low");
    pthread_mutex_unlock(&g_ipc->mu);
    new_chat("B", NULL); expect("msg-B1", "B1");
    if (F.base_reads != reads + 1) fail("other effort", "reused", "read");
}
static void expect_efforts(const char *msg, const char *want, int times) {
    expect(msg, want);
    if (F.saw_efforts != times) fail("effort written", F.saw_efforts < times ? "too rarely" : "too often", "once per change");
}
static void s_effort_changed(void) {
    pr_ipc_set_effort(g_ipc, "max"); /* the app starts with "low" */
    /* The engine refuses the message: the new effort is not in the context yet */
    break_next("append", 0, F_REJECT); ask("msg-A3");
    expect_efforts("msg-A4", "A1 A2 A4", 2);
    expect_efforts("msg-A5", "A1 A2 A4 A5", 2);
    reopen(A); expect_efforts("msg-A6", "A1 A2 A4 A5 A6", 3);
}
static void s_memory_deleted(void) {
    load_facts();
    if (!pr_ipc_delete_memory(g_ipc, "facts")) fail("delete memory", "failed", "deleted");
    expect_memory("msg-A4", "A1 A2 A3 A4", 0);
}
static void expect_facts_now(void) {
    pthread_mutex_lock(&F.mu);
    if (!ctx_has("[Loaded memory: facts]")) fail("memory right after compaction", "missing", "there");
    pthread_mutex_unlock(&F.mu);
}
static void s_memory_compact(void) {
    load_facts(); compact();
    /* Nano may go on without a new message (compaction between two tool calls) */
    expect_facts_now();
    expect_memory("msg-A4", "A1 A2 A3 A4", 1); reopen(A); expect_memory("msg-A5", "A1 A2 A3 A4 A5", 1);
}
static void s_memory_queued(void) {
    /* Loaded, but no message was sent yet: compaction brings the text, and unloading removes only that */
    write_memory("memory text"); toggle_memory(); compact();
    expect_facts_now();
    expect_memory("msg-A3", "A1 A2 A3", 1);
    toggle_memory(); expect_memory("msg-A4", "A1 A2 A3 A4", 0);
}
static void set_max_seq(uint32_t n, uint32_t extra) {
    pthread_mutex_lock(&F.mu);
    F.max_seq = n ? n : F.n + extra;
    pthread_mutex_unlock(&F.mu);
    frame();
}
static void s_memory_no_room(void) {
    load_facts(); write_memory("new memory text");
    set_max_seq(0, 2);
    expect_memory("msg-A4", "A1 A2 A3 A4", 0);
    set_max_seq(65536, 0);
    expect_memory("msg-A5", "A1 A2 A3 A4 A5", 1);
}
static void s_compact_keeps_result(void) {
    /* The result that no longer fitted comes after the summary, together with the call */
    for (int i = 3; i < 9; i++) { char m[16]; snprintf(m, sizeof(m), "msg-A%d", i); ask(m); }
    write_memory("memory text");
    set_max_seq(0, 5);
    pthread_mutex_lock(&F.mu);
    snprintf(F.tool_calls, sizeof(F.tool_calls), "[TOOL_CALLS]list_memories[ARGS]{}");
    pthread_mutex_unlock(&F.mu);
    ask("msg-A9");
    pthread_mutex_lock(&F.mu);
    if (strcmp(F.saw, "A1 A2 A3 A4 A5 A6 A7 A8 A9") != 0) fail("messages in context", F.saw, "all");
    /* ... msg-A9 [/INST] the call as Nano wrote it [EOS] [TOOL_RESULTS] text [/TOOL_RESULTS] reply */
    const uint32_t want[] = { T_INST_END, 0u, T_EOS, T_TOOL_RES, 0u, T_TOOL_RES_END, 0u };
    const uint32_t n = sizeof(want) / sizeof(want[0]);
    for (uint32_t i = 0; i < n && F.n > n; i++)
        if (want[i] ? F.ctx[F.n - n + i] != want[i] : F.ctx[F.n - n + i] < FIRST_TEXT_ID) fail("end of context", "something else", "call and result");
    if (!strstr(text_of(F.ctx[F.n - n - 1]), "msg-A9")) fail("before the call", "something else", "msg-A9");
    if (!strstr(text_of(F.ctx[F.n - 3]), "facts")) fail("tool result", "missing", "there");
    pthread_mutex_unlock(&F.mu);
    if (n_compactions() != 1) fail("compactions", "another number", "1");
}
static void s_thinking_during_task(void) {
    pthread_mutex_lock(&F.mu);
    F.thinks = true;
    snprintf(F.tool_calls, sizeof(F.tool_calls), "[TOOL_CALLS]list_memories[ARGS]{}");
    F.more_tool_calls = 2;
    pthread_mutex_unlock(&F.mu);
    ask("msg-A3"); /* three tool calls, then the reply */
    if (F.saw_thoughts != 3) fail("thoughts at the last step", "some missing", "all 3");
    ask("msg-A4"); /* the next reply still sees the results, with the thinking between them */
    if (F.saw_thoughts != 3) fail("thoughts with the results", "some missing", "all 3");
    expect("msg-A5", "A1 A2 A3 A4 A5");
    if (F.saw_thoughts != 0) fail("thoughts after the results are removed", "still there", "none");
    expect("msg-A6", "A1 A2 A3 A4 A5 A6");
}
#define READ_BIG "[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"big.md\\\"}"
/* A task that reads the same file again and again in a context of 20,000 tokens: notice from 14,000,
 * compaction from 16,800, and up to 17,500 there is room to save something */
static void read_big_for(const char *message, const char *size, const char *calls, int again) {
    write_vault_file("big.md", size);
    set_engine_size(20000);
    use_tools(calls, again);
    ask(message);
}
static void read_big(const char *size, const char *calls, int again) { read_big_for("msg-A3", size, calls, again); }
static void s_compact_keeps_steps(void) {
    /* Steps of 505 tokens: a fifth of the context holds 7 of them, thinking included */
    F.thinks = true;
    read_big("WEIGHS 500\n", READ_BIG, 40);
    if (n_compactions() != 1) fail("compactions", "another number", "1");
    if (F.kept_thoughts != 7) fail("steps kept word for word", "another number", "7");
    if (F.notices_told != 1) fail("notice before the compaction", "missing", "there");
    F.thinks = false;
    expect("msg-A4", "A1 A2 A3 A4");
    if (ctx_has("<thought>")) fail("thoughts after the results are removed", "still there", "none");
}
static void s_compact_again(void) {
    /* A long task: the steps kept by one compaction are still whole and their own at the next ones */
    F.thinks = true;
    read_big("WEIGHS 500\n", READ_BIG, 90);
    if (n_compactions() != 3) fail("compactions", "another number", "3");
    if (F.kept_thoughts != 7) fail("steps kept word for word", "another number", "7");
    F.thinks = false;
    expect("msg-A4", "A1 A2 A3 A4");
}
static void s_notice_then_compact(void) {
    /* The second step jumps from 8,500 past the compaction limit: Nano is told first */
    read_big("WEIGHS 2130\n", READ_BIG READ_BIG READ_BIG READ_BIG, 1);
    if (n_compactions() != 0 || !F.saw_notice) fail("first time over the limit", "compacted", "told");
}
static void s_told_then_compact(void) {
    read_big("WEIGHS 2130\n", READ_BIG READ_BIG READ_BIG READ_BIG, 2);
    if (n_compactions() != 1 || F.notices_told != 1) fail("second time over the limit", "something else", "compacted");
}
static void s_no_room_for_notice(void) {
    read_big("WEIGHS 9000\n", READ_BIG, 1);
    if (n_compactions() != 1 || F.notices_missed != 1) fail("no room to save", "something else", "compacted right away");
}
static int count_in_context(const char *text) {
    int n = 0;
    for (uint32_t i = 0; i < F.n; i++) n += strstr(text_of(F.ctx[i]), text) != NULL;
    return n;
}
static void s_many_files(void) {
    /* Several files in one step: whole as long as there is room, also far beyond the size of one result */
    char text[9001];
    for (int i = 0; i < 9000; i++) text[i] = i % 50 == 49 ? '\n' : 'x';
    memcpy(text + 8990, "LAST LINE", 10);
    write_vault_file("long.md", text);
    use_tools("[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"long.md\\\"}[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"long.md\\\"}"
              "[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"long.md\\\"}[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"long.md\\\"}", 0);
    ask("msg-A3");
    if (count_in_context("LAST LINE") != 4) fail("files read in one step", "some cut", "all 4 whole");
    /* No room for all: two whole ones, and the third says that it is missing */
    read_big_for("msg-A4", "WEIGHS 6500\n", READ_BIG READ_BIG READ_BIG, 0);
    if (count_in_context("WEIGHS 6500") != 2 || count_in_context("left out whole. Call it again in the next step") != 1)
        fail("files that don't all fit", "something else", "two whole, one left out");
    if (n_compactions() != 0) fail("compactions", "some", "none");
}
static void s_no_arguments(void) {
    use_tools("[TOOL_CALLS]list_memories()", 0);
    ask("msg-A3");
    if (ctx_has("cut off") || !F.saw_result) fail("call without arguments", "refused", "run");
}
static void s_no_notice(void) {
    read_big("WEIGHS 2130\n", READ_BIG, 5);
    if (n_compactions() != 0 || F.saw_notice) fail("context below 70%", "notice or compaction", "neither");
}
static void s_cache_graph(void) {
    /* The speed moves while Nano writes; the cache only gets a point when a step ends and brings its counts */
    if (g_ipc->n_spark_hit != 0) fail("cache points without counts", "some", "none");
    int speeds = g_ipc->n_spark_tok_s;
    F.slow = true;
    ask("msg-A3");
    if (g_ipc->n_spark_tok_s != speeds + 2) fail("speed points", "another number", "2 more");
    if (g_ipc->n_spark_hit != 1 || g_ipc->spark_hit[0] != 90.0f) fail("cache points", "something else", "one, at 90%");
}
static void s_long_trace(void) {
    /* A long task: every tool call stays in the trace, also after opening the chat again */
    use_tools("[TOOL_CALLS]list_memories[ARGS]{}[TOOL_CALLS]list_memories[ARGS]{}[TOOL_CALLS]list_memories[ARGS]{}", 90);
    ask("msg-A3");
    const PrTurn *t = &g_ipc->turns[g_ipc->n_turns - 1];
    if (t->n_tool_execs != 273 || t->n_trace < 273) fail("calls in the trace", "some missing", "all 273");
    char B[48];
    new_chat("B", B);
    open_chat(A);
    t = &g_ipc->turns[g_ipc->n_turns - 1];
    if (t->n_tool_execs != 273 || t->n_trace < 273) fail("calls after opening the chat", "some missing", "all 273");
}
static void s_shortened_result(void) {
    /* The trace keeps the start of a long result and says so, without cutting a character in half */
    char text[3600] = "";
    for (int i = 0; i < 1100; i++) strcat(text, "\xe2\x82\xac");
    write_vault_file("euro.md", text);
    use_tools("[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"euro.md\\\"}", 0);
    ask("msg-A3");
    const PrToolExec *te = &g_ipc->turns[g_ipc->n_turns - 1].tool_execs[0];
    const char *mark = te->preview.data ? strstr(te->preview.data, "\n[shortened, full text in the log]") : NULL;
    if (!mark || mark[strlen(mark) - 1] != ']') { fail("long result in the trace", "not marked", "marked as shortened"); return; }
    if (mark - te->preview.data > 2400 || memcmp(mark - 3, "\xe2\x82\xac", 3) != 0) fail("end of the shortened result", "half a character", "a whole one");
}
static void s_long_chat(void) {
    /* More than 600 messages: the chat goes on, also while Nano compacts it and after opening it again */
    pthread_mutex_lock(&g_ipc->mu);
    bool ok = pr_turns_reserve(&g_ipc->turns, &g_ipc->cap_turns, 604);
    for (int i = g_ipc->n_turns; ok && i < 604; i++) {
        g_ipc->turns[i].role = i % 2 ? PR_TURN_ASSISTANT : PR_TURN_USER;
        pr_str_append(&g_ipc->turns[i].text, "old", 3);
    }
    g_ipc->n_turns = 604;
    pthread_mutex_unlock(&g_ipc->mu);
    expect("msg-A3", "A1 A2 A3");
    compact();
    if (n_compactions() != 1) fail("summary in a long chat", "missing", "shown");
    reopen(A);
    if (g_ipc->n_turns != 607) fail("messages after opening again", "some missing", "all 607");
    damage_ckpt(A);
    reopen(A);
    ask("msg-A4");
    if (!ctx_has("msg-A4")) fail("message after 607 others", "not sent", "sent");
}
static void s_results_stay(void) {
    /* 15,000 tokens of results are less than a quarter of this context: the next reply still sees them */
    write_vault_file("big.md", "WEIGHS 5000\n");
    use_tools("[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"big.md\\\"}", 2);
    ask("msg-A3");
    ask("msg-A4");
    if (!F.saw_result) fail("results at the next message", "removed", "still there");
    expect("msg-A5", "A1 A2 A3 A4 A5");
    if (F.saw_result) fail("results one message later", "still there", "removed");
}
static void s_many_calls(void) {
    char calls[1200] = "";
    for (int i = 0; i < 20; i++) strcat(calls, "[TOOL_CALLS]list_memories[ARGS]{}");
    use_tools(calls, 0);
    ask("msg-A3");
    int results = 0;
    for (uint32_t i = 0; i < F.n; i++) results += F.ctx[i] == T_TOOL_RES;
    if (results != 20) fail("results of 20 calls in one step", "some missing", "20");
}
static void s_removed_results(void) {
    /* Once the results of 120 calls are removed, the list has the latest ones and says how many it leaves out */
    char calls[1200] = "";
    for (int i = 0; i < 20; i++) strcat(calls, "[TOOL_CALLS]list_memories[ARGS]{}");
    use_tools(calls, 5);
    ask("msg-A3");
    ask("msg-A4"); /* still sees the results */
    ask("msg-A5");
    if (!ctx_has("#120 list_memories")) fail("latest call in the list of removed results", "missing", "listed");
    if (!ctx_has("earlier calls not listed")) fail("calls left out of the list", "not mentioned", "mentioned");
}
static const char *last_text(void) { return g_ipc->turns[g_ipc->n_turns - 1].text.data; }
static void s_circles(void) {
    /* The third identical step gets a hint, the fourth is the last one. The chat goes on after it */
    F.same_calls = true;
    use_tools("[TOOL_CALLS]list_memories[ARGS]{}", 50);
    ask("msg-A3");
    int results = 0, hints = 0;
    for (uint32_t i = 0; i < F.n; i++) {
        results += F.ctx[i] == T_TOOL_RES;
        hints += strstr(text_of(F.ctx[i]), "You made the same calls 3 times in a row") != NULL;
    }
    if (results != 4) fail("steps with the same calls", "another number", "4");
    if (hints != 1) fail("hint for Nano", "missing or repeated", "once");
    if (!strstr(last_text(), "same calls 4 times in a row")) fail("note for the user", "missing", "shown");
    /* Every message counts anew, and looking at a running command again and again is no circle */
    use_tools("[TOOL_CALLS]list_memories[ARGS]{}", 2);
    ask("msg-A4");
    if (strstr(last_text(), "Stopped")) fail("three identical steps", "stopped", "finished");
    use_tools("[TOOL_CALLS]bash_status[ARGS]{}", 9);
    ask("msg-A5");
    if (strstr(last_text(), "Stopped")) fail("waiting for a command", "stopped", "finished");
    /* Also with results that are too long for one step, and refer to a saved output with a new number each time */
    char *big = calloc(1, 60001);
    for (int i = 0; i < 2000; i++) memcpy(big + i * 30, "a line of thirty characters..\n", 30);
    write_vault_file("long.txt", big);
    free(big);
    use_tools("[TOOL_CALLS]bash[ARGS]{\\\"command\\\":\\\"cat long.txt\\\"}", 50);
    ask("msg-A6");
    if (!strstr(last_text(), "same calls 4 times in a row")) fail("long results", "not noticed", "stopped");
    F.tool_calls[0] = '\0';
    expect("msg-A7", "A1 A2 A3 A4 A5 A6 A7");
}
static void s_think_cut(void) {
    /* The trace says when the engine ended a thought */
    F.thinks = true;
    F.think_cut = "loop";
    ask("msg-A3");
    F.think_cut = NULL;
    const PrTurn *t = &g_ipc->turns[g_ipc->n_turns - 1];
    if (t->n_trace != 1 || !strstr(t->trace[0].text.data, "it repeated itself")) fail("ended thought", "not marked", "marked");
    ask("msg-A4");
    t = &g_ipc->turns[g_ipc->n_turns - 1];
    if (t->n_trace != 1 || strstr(t->trace[0].text.data, "ended by the app")) fail("normal thought", "marked", "not marked");
}
static void s_step_limit(void) {
    use_tools("[TOOL_CALLS]list_memories[ARGS]{}", 400);
    ask("msg-A3");
    if (!strstr(g_ipc->turns[g_ipc->n_turns - 1].text.data, "Stopped after 300 steps")) fail("step limit", "not mentioned", "mentioned");
    F.tool_calls[0] = '\0';
    expect("msg-A4", "A1 A2 A3 A4");
}
static void s_long_message(void) {
    /* The message Nano works on survives a compaction whole, or says that it was cut */
    char *text = malloc(40100);
    if (!text) return;
    memset(text, 'x', 40000);
    strcpy(text + 9000, " end-of-task");
    memcpy(text, "msg-A3 ", 7);
    read_big_for(text, "WEIGHS 9000\n", READ_BIG, 1);
    if (n_compactions() != 1) fail("compactions", "another number", "1");
    if (!ctx_has("end-of-task")) fail("end of the message", "cut", "whole");
    memset(text, 'x', 40000);
    strcpy(text + 40000, " end-of-task");
    memcpy(text, "msg-A4 ", 7);
    read_big_for(text, "WEIGHS 9000\n", READ_BIG, 1);
    if (!ctx_has("more characters")) fail("cut message", "no mark", "says so");
    free(text);
}
static void s_think_room(void) {
    F.thinks = true;
    set_max_seq(4096, 0); /* less room than the usual limit on thinking */
    expect("msg-A3", "A1 A2 A3");
}
static void s_memory_undone(void)    { load_facts(); break_next("append", 1, F_BREAK); compact(); expect_memory("msg-A4", "A1 A2 A3 A4", 1); toggle_memory(); expect_memory("msg-A5", "A1 A2 A3 A4 A5", 0); }
static void s_memory_too_long(void)  { write_memory("memory text"); toggle_memory(); break_next("append", 0, F_REJECT); ask("msg-A3"); expect_memory("msg-A4", "A1 A2 A4", 1); }
static void s_memory_stop(void)      { write_memory("memory text"); toggle_memory(); break_next("append", 0, F_WAIT_FOR_STOP); send_msg("msg-A3"); stop_when_engine_waits(); expect_memory("msg-A4", "A1 A2 A3 A4", 1); }
static void s_memory_crash(void)     { load_facts(); break_next("generate", 0, F_CRASH); ask("msg-A4"); wait_offline(); wake_nano(); expect_memory("msg-A5", "A1 A2 A3 A4 A5", 1); }
static void s_memory_other_chat(void) {
    char B[48];
    load_facts();
    new_chat("B", B); expect_memory("msg-B1", "B1", 0);
    open_chat(A); expect_memory("msg-A4", "A1 A2 A3 A4", 1);
}
static void s_memory_whole(void) {
    /* Nano loads two long memories at once: it gets every line of both, as saving over one counts on that */
    char *text = malloc(15100);
    if (!text) return;
    memset(text, 'x', 15000);
    for (int i = 79; i < 15000; i += 80) text[i] = '\n';
    strcpy(text + 15000, "\nend of facts");
    write_memory(text);
    char p[800];
    snprintf(p, sizeof(p), "%s/more.md", g_ipc->tools.memories_dir);
    strcpy(text + 15000, "\nend of more");
    FILE *f = fopen(p, "w");
    if (!f || fputs(text, f) < 0 || fclose(f) != 0) fail("memory file", "failed", "written");
    free(text);
    pthread_mutex_lock(&F.mu);
    snprintf(F.tool_calls, sizeof(F.tool_calls), "[TOOL_CALLS]load_memory[ARGS]{\\\"name\\\":\\\"facts\\\"}[TOOL_CALLS]load_memory[ARGS]{\\\"name\\\":\\\"more\\\"}");
    pthread_mutex_unlock(&F.mu);
    ask("msg-A3");
    pthread_mutex_lock(&F.mu);
    if (!ctx_has("end of facts")) fail("first memory", "cut", "whole");
    if (!ctx_has("end of more")) fail("second memory", "cut", "whole");
    pthread_mutex_unlock(&F.mu);
}
static void s_memory_open_no_tools(void) {
    /* A memory is open in the editor, but Nano has no tools to load it with */
    pr_ipc_set_active_note(g_ipc, "memory:facts");
    pr_ipc_set_tools_enabled(g_ipc, false);
    expect("msg-A3", "A1 A2 A3");
    pthread_mutex_lock(&F.mu);
    if (!ctx_has("saved memory 'facts'")) fail("open memory", "not mentioned", "mentioned");
    if (ctx_has("load_memory")) fail("tools off", "told to call load_memory", "not told");
    pthread_mutex_unlock(&F.mu);
}
static void s_memory_image(void) {
    write_memory("memory text"); toggle_memory();
    if (!pr_ipc_send_user_message_ex(g_ipc, "msg-A3", "/tmp/picture.png", 0)) fail("send", "refused", "accepted");
    frame();
    expect_memory("msg-A4", "A1 A2 A3 A4", 1);
}
static void s_memory_old_chat(void) {
    /* Chats saved when memories were mounted: the invisible slots are replaced by the text */
    load_facts();
    char p[1024];
    snprintf(p, sizeof(p), "%s/%s.json", g_store.sessions_dir, A);
    char cmd[2400];
    snprintf(cmd, sizeof(cmd), "sed -i '' -e 's/\"loaded_memories\"/\"mounted_memories\"/' -e 's/\"in_context\"/\"mounted\"/' '%s'", p);
    if (system(cmd) != 0) fail("old chat file", "failed", "written");
    open_chat(A);
    if (g_ipc->tools.n_pending_unloads != 1) fail("old slots", "kept", "removed");
    expect_memory("msg-A4", "A1 A2 A3 A4", 1);
}
static void s_compact_keeps_words(void) {
    /* The summary forgets everything: the user's own words are still there, also when the chat is replayed */
    F.forgetful = true;
    expect("msg-A3", "A1 A2 A3"); expect("msg-A4", "A1 A2 A3 A4"); expect("msg-A5", "A1 A2 A3 A4 A5");
    compact(); compact();
    expect("msg-A6", "A1 A2 A3 A4 A5 A6");
    kill_engine(); frame(); wake_nano(); damage_ckpt(A); reopen(A);
    expect("msg-A7", "A1 A2 A3 A4 A5 A6 A7");
}
static void s_sleep_keeps_image(void) {
    if (!pr_ipc_send_user_message_ex(g_ipc, "msg-A3", "/tmp/picture.png", 0)) fail("send", "refused", "accepted");
    frame();
    if (!pr_ipc_sleep_engine(g_ipc)) fail("sleep", "refused", "accepted");
    wake_nano(); expect("msg-A4", "A1 A2 A3 A4");
    if (!F.saw_image) fail("image after sleep", "gone", "still there");
    kill_engine(); frame(); wake_nano(); expect("msg-A5", "A1 A2 A3 A4 A5");
    if (!F.saw_image) fail("image after a crash", "gone", "still there");
}
static void s_mode_then_open(void) {
    new_chat("B", NULL); expect("msg-B1", "B1");
    pr_ipc_set_read_only(g_ipc, true);
    open_chat(A); expect("msg-A3", "A1 A2 A3");
    reopen(A); /* starts read-write again */ expect("msg-A4", "A1 A2 A3 A4");
}
static void s_open_then_mode(void) {
    new_chat("B", NULL); expect("msg-B1", "B1");
    open_chat(A); pr_ipc_set_read_only(g_ipc, true);
    expect("msg-A3", "A1 A2 A3");
    if (!pr_ipc_sleep_engine(g_ipc)) fail("sleep", "refused", "accepted");
    open_chat(A); pr_ipc_set_tools_enabled(g_ipc, false); wake_nano();
    expect("msg-A4", "A1 A2 A3 A4");
}
static void s_mode_during_reply(void) {
    break_next("generate", 0, F_WAIT_FOR_STOP); send_msg("msg-A3");
    for (int i = 0; i < 5000 && !atomic_load(&F.waiting_for_stop); i++) usleep(1000);
    pr_ipc_set_read_only(g_ipc, true);
    stop_when_engine_waits();
    expect("msg-A4", "A1 A2 A3 A4");
}
static void s_fork_after_stop(void) {
    char id[48];
    break_next("append", 0, F_WAIT_FOR_STOP); send_msg("msg-A3"); stop_when_engine_waits();
    if (!pr_sessions_fork_active(&g_store, g_ipc, id, sizeof(id))) fail("fork", "failed", "forked");
    sync_ckpt_path();
    reopen(id); expect("msg-A4", "A1 A2 A3 A4");
}
static void s_fork_not_loaded(void) {
    char id[48];
    new_chat("B", NULL); expect("msg-B1", "B1");
    open_chat(A);
    if (!pr_sessions_fork_active(&g_store, g_ipc, id, sizeof(id))) fail("fork", "failed", "forked");
    sync_ckpt_path();
    expect("msg-C1", "A1 A2 C1");
    open_chat(A); expect("msg-A3", "A1 A2 A3");
    open_chat(id); expect("msg-C2", "A1 A2 C1 C2");
}
#define SLEEP_CALL "[TOOL_CALLS]bash[ARGS]{\\\"command\\\":\\\"sleep 0.3\\\"}"
static void queue_msg(const char *text) { if (!pr_ipc_queue_message(g_ipc, text)) fail("queue", "refused", "accepted"); }
static void expect_waiting(const char *want) {
    char *text = pr_ipc_take_waiting(g_ipc);
    if (strcmp(text ? text : "", want) != 0) fail("waiting text", text ? text : "", want);
    free(text);
}
static uint32_t ctx_at(const char *needle) {
    for (uint32_t i = 0; i < F.n; i++) if (strstr(text_of(F.ctx[i]), needle)) return i;
    return 0;
}
static void s_waiting_goes_in(void) {
    use_tools(SLEEP_CALL, 1);
    send_msg("msg-A3");
    usleep(100000); /* the first command runs */
    queue_msg("msg-A4");
    queue_msg("msg-A5");
    frame();
    if (strcmp(F.saw, "A1 A2 A3 A4 A5") != 0) fail("messages in context", F.saw, "A1 A2 A3 A4 A5");
    uint32_t at = ctx_at("msg-A4");
    if (at < 2 || F.ctx[at - 1] != T_INST || F.ctx[at - 2] != T_TOOL_RES_END || F.ctx[at + 1] != T_INST_END) fail("place of the message", "another", "after the results");
    if (g_ipc->n_turns != 8 || strcmp(g_ipc->turns[6].text.data, "msg-A4\n\nmsg-A5") != 0) fail("messages in the chat", "others", "one below the first part of the reply");
    if (g_ipc->turns[5].n_tool_execs != 1 || g_ipc->turns[7].n_tool_execs != 1) fail("tool calls around the message", "others", "one before, one after");
    expect_waiting("");
    /* The results around it are removed after the next reply, the message is not */
    expect("msg-A6", "A1 A2 A3 A4 A5 A6");
    if (!F.saw_result) fail("results at the next message", "removed", "still there");
    expect("msg-A7", "A1 A2 A3 A4 A5 A6 A7");
    if (F.saw_result) fail("results one message later", "still there", "removed");
    if (!ctx_has("msg-A4")) fail("added message", "removed with the results", "still there");
    expect("msg-A8", "A1 A2 A3 A4 A5 A6 A7 A8");
    damage_ckpt(A); reopen(A);
    expect("msg-A9", "A1 A2 A3 A4 A5 A6 A7 A8 A9");
}
static void s_waiting_and_compaction(void) {
    /* Added early in a long task: every compaction keeps it, though the steps around it are forgotten */
    F.thinks = F.forgetful = true;
    write_vault_file("big.md", "WEIGHS 500\n");
    set_engine_size(20000);
    use_tools(READ_BIG, 90);
    send_msg("msg-A3");
    queue_msg("msg-A4");
    frame();
    if (n_compactions() != 3) fail("compactions", "another number", "3");
    if (!strstr(F.saw, "A3") || !strstr(F.saw, "A4") || ctx_at("msg-A4") < ctx_at("msg-A3")) fail("messages in context", F.saw, "A3, then A4");
    if (F.kept_thoughts != 7) fail("steps kept word for word", "another number", "7");
    F.thinks = false;
    ask("msg-A5"); ask("msg-A6");
    if (F.saw_result || !ctx_has("msg-A4")) fail("after the clean-up", "results there or message gone", "only the message");
}
static void s_waiting_at_compaction(void) {
    /* It comes with the very results that fill the context */
    F.forgetful = true;
    write_vault_file("big.md", "WEIGHS 3000\n");
    set_engine_size(20000);
    use_tools(READ_BIG READ_BIG READ_BIG, 1);
    send_msg("msg-A3");
    queue_msg("msg-A4 WEIGHS 8000");
    frame();
    if (n_compactions() < 1) fail("compactions", "none", "some");
    if (!ctx_has("msg-A3") || !ctx_has("msg-A4")) fail("messages in context", F.saw, "A3 and A4");
    expect_waiting("");
}
static void s_waiting_image(void) {
    write_vault_file("p.png", "x");
    use_tools("[TOOL_CALLS]view_image[ARGS]{\\\"path\\\":\\\"p.png\\\"}" SLEEP_CALL, 0);
    send_msg("msg-A3"); usleep(100000); queue_msg("msg-A4"); frame();
    if (strcmp(F.saw, "A1 A2 A3 A4") != 0) fail("messages in context", F.saw, "A1 A2 A3 A4");
    if (!F.saw_image) fail("image", "gone", "still there");
}
static void s_waiting_stop(void) {
    /* Nano never read it: it goes back to the user */
    break_next("generate", 0, F_WAIT_FOR_STOP); send_msg("msg-A3"); queue_msg("msg-A4"); stop_when_engine_waits();
    if (!g_ipc->waiting_give_back) fail("waiting text after Stop", "sent", "given back");
    expect_waiting("msg-A4");
    /* Stopped while it was going in, and refused by the engine */
    break_next("append", 1, F_WAIT_FOR_STOP); use_tools(SLEEP_CALL, 0); send_msg("msg-A5"); usleep(100000);
    queue_msg("msg-A6"); stop_when_engine_waits();
    expect_waiting("msg-A6");
    break_next("append", 1, F_REJECT); use_tools(SLEEP_CALL, 0); ask("msg-A7"); /* without one, for the turns */
    break_next("append", 1, F_REJECT); use_tools(SLEEP_CALL, 0); send_msg("msg-A8"); usleep(100000);
    queue_msg("msg-A9"); frame();
    expect_waiting("msg-A9");
    F.tool_calls[0] = '\0';
    /* Nano wrote its last words: it stays for the next message */
    F.slow = true; send_msg("msg-B1"); usleep(100000); queue_msg("msg-B2"); frame(); F.slow = false;
    if (g_ipc->waiting_give_back) fail("waiting text after the reply", "given back", "the next message");
    expect_waiting("msg-B2");
    if (pr_ipc_queue_message(g_ipc, "/compact")) fail("command while Nano works", "sent as text", "refused");
}
/* The log has these texts, in this order ("" ends the list) */
static void expect_log(const char *id, const char *const *texts) {
    char p[1024];
    static char log[65536];
    pr_sessions_log_path(&g_store, id, p, sizeof(p));
    FILE *f = fopen(p, "rb");
    size_t n = f ? fread(log, 1, sizeof(log) - 1, f) : 0;
    if (f) fclose(f);
    log[n] = '\0';
    const char *at = log;
    for (; **texts; texts++) {
        const char *hit = strstr(at, *texts);
        if (!hit) { fail("log", at, *texts); return; }
        at = hit + strlen(*texts);
    }
}
static void s_log(void) {
    F.thinks = true;
    use_tools("[TOOL_CALLS]list_memories[ARGS]{}", 0);
    ask("msg-A3");
    const char *const whole[] = { "Message of the user\nmsg-A3\n", "Nano thinks (step 1)\nthought\n", "Nano calls tools (step 1)\n[TOOL_CALLS]list_memories",
                                  "Result of list_memories: ", "Saved memories", "Nano thinks (step 2)\n", "Nano writes (step 2)\nreply",
                                  "End of the reply", "" };
    expect_log(A, whole);
    /* It is there while Nano still works */
    break_next("generate", 0, F_WAIT_FOR_STOP); send_msg("msg-A4");
    for (int i = 0; i < 5000 && !atomic_load(&F.waiting_for_stop); i++) usleep(1000);
    usleep(20000); /* the reader thread handles the last piece */
    const char *const running[] = { "msg-A4", "Nano thinks (step 1)", "Nano writes (step 1)\nreply", "" };
    expect_log(A, running);
    stop_when_engine_waits();
    const char *const stopped[] = { "msg-A4", "Stopped by the user", "" };
    expect_log(A, stopped);
    break_next("generate", 0, F_CRASH); ask("msg-A5"); wait_offline(); frame();
    const char *const crashed[] = { "msg-A5", "Shown to the user\n", "End of the reply", "" };
    expect_log(A, crashed);
}
static void s_log_compact(void) {
    compact();
    const char *const want[] = { "Chat compacted\n", "msg-A1", "" };
    expect_log(A, want);
}
static void s_log_files(void) {
    /* A copy of the chat has its own log; deleting the chat deletes it; a log that fails is told and stops nothing */
    char id[48], p[1024];
    if (!pr_sessions_fork_active(&g_store, g_ipc, id, sizeof(id))) fail("fork", "failed", "forked");
    sync_ckpt_path();
    ask("msg-A3");
    const char *const both[] = { "msg-A1", "msg-A2", "msg-A3", "" };
    expect_log(id, both);
    open_chat(A);
    if (!pr_sessions_delete(&g_store, id)) fail("delete", "failed", "deleted");
    pr_sessions_log_path(&g_store, id, p, sizeof(p));
    if (access(p, F_OK) == 0) fail("log of a deleted chat", "still there", "deleted");
    pr_sessions_log_path(&g_store, A, p, sizeof(p));
    unlink(p); mkdir(p, 0700);
    expect("msg-A4", "A1 A2 A4");
    if (!strstr(g_ipc->notice, "cannot write the log")) fail("log that fails", g_ipc->notice, "a warning");
    rmdir(p);
}

static const struct { const char *name; void (*run)(void); } SCENARIOS[] = {
    { "message while Nano works", s_waiting_goes_in },
    { "message while Nano works, then compactions", s_waiting_and_compaction },
    { "message with the results that fill the context", s_waiting_at_compaction },
    { "message while Nano looks at an image", s_waiting_image },
    { "message that does not go in", s_waiting_stop },
    { "log of the chat", s_log },
    { "compaction in the log", s_log_compact },
    { "log files", s_log_files },
    { "plain chat", s_plain },
    { "new chat", s_new_chat },
    { "switch between chats", s_switch_chats },
    { "saved state damaged on disk", s_damaged_file },
    { "restore fails", s_restore_breaks },
    { "engine crashes during restore", s_restore_crashes },
    { "open a chat while Nano sleeps", s_open_while_asleep },
    { "sleep and wake", s_sleep },
    { "engine crashes while idle", s_crash_idle },
    { "engine crashes, app quits before the next message", s_crash_reopen },
    { "engine crashes during a reply", s_crash_in_reply },
    { "engine error during a reply", s_reply_breaks },
    { "engine error while reading a message", s_prefill_breaks },
    { "message too long", s_too_long },
    { "saving the state fails", s_save_fails },
    { "stop during a reply", s_stop_reply },
    { "stop while Nano reads the message", s_stop_reading },
    { "stop while Nano reads an image", s_stop_image },
    { "stop while Nano reads the system prompt", s_stop_base },
    { "stop while the chat is replayed", s_stop_replay },
    { "read-only switched mid-chat", s_read_only },
    { "tools switched mid-chat", s_tools_off },
    { "compaction", s_compact },
    { "compaction gives an empty summary", s_compact_empty },
    { "compaction fails and cannot be undone", s_compact_no_undo },
    { "compaction without a backup", s_compact_no_save },
    { "engine error during compaction", s_compact_breaks },
    { "engine crashes during compaction", s_compact_crashes },
    { "engine error after compaction", s_compact_rebuild },
    { "stop during compaction", s_compact_stop },
    { "several compactions during one task", s_compact_in_task },
    { "tool result that needs a compaction", s_compact_keeps_result },
    { "tool result that never fits", s_result_too_long },
    { "tool result that never fits, compaction fails", s_result_too_long_no_compact },
    { "context full after an image", s_image_then_full },
    { "tool step fails around an image", s_image_then_failure },
    { "switching tools and read-only while Nano is busy", s_switches_while_busy },
    { "compaction right after an engine crash", s_compact_after_wake },
    { "load, reopen, unload and reload a memory", s_memory },
    { "loaded memory edited", s_memory_changed },
    { "memory list follows the saved memories", s_memory_list },
    { "new notes and memories, same instructions", s_same_start },
    { "new chat with another effort", s_new_start },
    { "effort changed mid-chat", s_effort_changed },
    { "loaded memory deleted", s_memory_deleted },
    { "loaded memory and compaction", s_memory_compact },
    { "memory loaded just before a compaction", s_memory_queued },
    { "no room for a loaded memory", s_memory_no_room },
    { "thinking stays while tools run", s_thinking_during_task },
    { "room to answer after thinking", s_think_room },
    { "compaction keeps the latest steps", s_compact_keeps_steps },
    { "compaction again in the same task", s_compact_again },
    { "one point in the cache graph per step", s_cache_graph },
    { "every tool call of a long task", s_long_trace },
    { "results stay for the next message", s_results_stay },
    { "long result in the trace", s_shortened_result },
    { "chat with 600 messages", s_long_chat },
    { "20 tool calls in one step", s_many_calls },
    { "several files in one step", s_many_files },
    { "tool call without arguments", s_no_arguments },
    { "list of removed results", s_removed_results },
    { "the same calls again and again", s_circles },
    { "thought ended by the engine", s_think_cut },
    { "step limit", s_step_limit },
    { "long message and compaction", s_long_message },
    { "told before a compaction", s_notice_then_compact },
    { "compacted after it was told", s_told_then_compact },
    { "no room to save before a compaction", s_no_room_for_notice },
    { "no notice while there is room", s_no_notice },
    { "loaded memory and a compaction that was undone", s_memory_undone },
    { "message with a new memory too long", s_memory_too_long },
    { "stop while Nano reads a new memory", s_memory_stop },
    { "engine crashes with a loaded memory", s_memory_crash },
    { "loaded memory and another chat", s_memory_other_chat },
    { "memory loaded with an image", s_memory_image },
    { "chat saved with mounted memories", s_memory_old_chat },
    { "Nano loads two long memories", s_memory_whole },
    { "memory open in the editor, tools off", s_memory_open_no_tools },
    { "summary forgets, the user's words stay", s_compact_keeps_words },
    { "images survive sleep and an idle crash", s_sleep_keeps_image },
    { "read-only switched, then another chat opened", s_mode_then_open },
    { "chat opened, then read-only or tools switched", s_open_then_mode },
    { "read-only switched during a reply", s_mode_during_reply },
    { "fork after stop while reading", s_fork_after_stop },
    { "fork a chat that is not loaded yet", s_fork_not_loaded },
};

int main(int argc, char **argv) {
    const int n = (int)(sizeof(SCENARIOS) / sizeof(SCENARIOS[0]));
    int bad = 0, ran = 0;
    pthread_mutex_init(&F.mu, NULL);
    for (int i = 0; i < n; i++) {
        g_name = SCENARIOS[i].name;
        if (argc > 1 && strcmp(argv[1], g_name) != 0) continue;
        ran++;
        g_failed = 0;
        snprintf(g_dir, sizeof(g_dir), "/tmp/pr_ctx_XXXXXX");
        if (!mkdtemp(g_dir)) { perror("mkdtemp"); return 1; }
        snprintf(g_vault, sizeof(g_vault), "%s/vault", g_dir);
        snprintf(g_sock, sizeof(g_sock), "%s/s", g_dir);
        mkdir(g_vault, 0755);
        setenv("PR_APP_DATA_DIR", g_dir, 1);
        struct sockaddr_un addr = { .sun_family = AF_UNIX };
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", g_sock);
        F.listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (bind(F.listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(F.listen_fd, 4) != 0) {
            perror("listen");
            return 1;
        }
        F.client_fd = -1;
        F.fault = F_NONE;
        F.empty_summary = false;
        F.forgetful = false;
        F.tool_calls[0] = '\0';
        F.more_tool_calls = 0;
        F.same_calls = false;
        F.think_cut = NULL;
        F.max_seq = 65536;
        F.open_result = false;
        F.repeated_effort = false;
        F.thinks = F.slow = false;
        F.bad_limits = false;
        F.notices_told = F.notices_missed = F.kept_thoughts = 0;
        F.old_notice = F.just_compacted = F.no_end_mark = false;
        atomic_store(&F.quit, false);
        pthread_create(&F.th, NULL, fake_main, NULL);

        start_app();
        wake_nano();
        new_chat("A", A);
        expect("msg-A1", "A1");
        expect("msg-A2", "A1 A2");
        SCENARIOS[i].run();
        quit_app();
        if (F.open_result) fail("tool result", "left open", "closed");
        if (F.old_notice) fail("notice after a compaction", "came back", "gone");
        if (F.no_end_mark) fail("end of Nano's calls", "not marked", "marked");
        if (F.bad_limits) fail("limits for a reply", "wrong", "all the room, at most half for thinking");
        if (F.repeated_effort) fail("effort", "written again unchanged", "written once");

        /* One last connection lets accept() return */
        atomic_store(&F.quit, true);
        int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        (void)connect(fd, (struct sockaddr *)&addr, sizeof(addr));
        pthread_join(F.th, NULL);
        close(fd);
        close(F.listen_fd);
        for (uint32_t k = 0; k < F.n_texts; k++) free(F.texts[k]);
        F.n_texts = 0;
        char cmd[320];
        snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_dir);
        (void)system(cmd);
        if (g_failed) bad++;
        else printf("[OK] %s\n", g_name);
    }
    printf("[%s] %d of %d context scenarios\n", bad ? "FAIL" : "PASS", ran - bad, ran);
    return bad || ran == 0;
}
