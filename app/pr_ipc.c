#include "pr_ipc.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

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

/* ---------- Minimal JSON String Escaping & Field Extraction ---------- */

static void json_append_escaped(PrStr *out, const char *s, size_t len) {
    pr_str_append(out, "\"", 1);
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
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
    }
    pr_str_append(out, "\"", 1);
}

/* Find `"key":` in flat NDJSON event line */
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
                unsigned code = 0;
                char hex[5] = {v[0], v[1], v[2], v[3], 0};
                code = (unsigned)strtoul(hex, NULL, 16);
                v += 4;
                char u8[4];
                if (code < 0x80u) {
                    u8[0] = (char)code;
                    pr_str_append(out, u8, 1);
                } else if (code < 0x800u) {
                    u8[0] = (char)(0xC0u | (code >> 6));
                    u8[1] = (char)(0x80u | (code & 0x3Fu));
                    pr_str_append(out, u8, 2);
                } else {
                    u8[0] = (char)(0xE0u | (code >> 12));
                    u8[1] = (char)(0x80u | ((code >> 6) & 0x3Fu));
                    u8[2] = (char)(0x80u | (code & 0x3Fu));
                    pr_str_append(out, u8, 3);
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

/* ---------- Event Handling (called on reader thread under mutex) ---------- */

static void handle_ndjson_line(PrIpc *ipc, const char *line) {
    PrStr ev = {0}, op = {0}, cls = {0}, s = {0}, msg = {0};
    if (!json_get_str(line, "ev", &ev) || !ev.data) goto cleanup;

    pthread_mutex_lock(&ipc->mu);

    if (strcmp(ev.data, "tok") == 0) {
        ipc->state = PR_CONN_STREAMING;
        uint32_t tid = 0;
        json_get_u32(line, "id", &tid);
        json_get_str(line, "cls", &cls);
        json_get_str(line, "s", &s);
        bool is_special = (json_find_key(line, "special") != NULL);

        if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
            PrTurn *t = &ipc->turns[ipc->n_turns - 1];
            t->generated++;
            ipc->pos++;
            if (cls.data && strcmp(cls.data, "think") == 0) {
                ipc->active_think_tokens++;
                t->think_toks++;
                if (!is_special && s.data) pr_str_append(&t->think, s.data, s.len);
            } else if (cls.data && strcmp(cls.data, "tool") == 0) {
                if (s.data) pr_str_append(&t->tools, s.data, s.len);
            } else {
                if (!is_special && s.data) pr_str_append(&t->text, s.data, s.len);
            }
        }
    } else if (strcmp(ev.data, "done") == 0) {
        ipc->state = PR_CONN_READY;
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
        float spec_pct = (sp_prop > 0) ? (100.0f * (float)sp_acc / (float)sp_prop) : 0.0f;
        ipc->last_tok_s = (float)tok_s;
        ipc->last_hit_pct = hit_pct;
        ipc->last_spec_acc = sp_acc;
        ipc->last_spec_prop = sp_prop;

        int cnt = ipc->spark_count;
        push_spark(ipc->spark_tok_s, &cnt, (float)tok_s);
        int cnt2 = ipc->spark_count;
        push_spark(ipc->spark_hit, &cnt2, hit_pct);
        int cnt3 = ipc->spark_count;
        push_spark(ipc->spark_spec, &cnt3, spec_pct);
        ipc->spark_count = cnt;

        if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
            PrTurn *t = &ipc->turns[ipc->n_turns - 1];
            t->kv_end = ipc->pos;
            t->tok_s = (float)tok_s;
            t->hit_pct = hit_pct;
            t->generated = gen;
            t->think_toks = th_toks;
            t->spec_acc = sp_acc;
            t->spec_prop = sp_prop;
        }
        snprintf(ipc->status_msg, sizeof(ipc->status_msg),
                 "Ready | %.1f tok/s | hit %.0f%% | pos %u/%u",
                 tok_s, hit_pct, ipc->pos, ipc->max_seq);
    } else if (strcmp(ev.data, "status") == 0) {
        uint32_t pos = 0, mseq = 0;
        double phys = 0.0, press = 0.0;
        if (json_get_u32(line, "pos", &pos)) ipc->pos = pos;
        if (json_get_u32(line, "max_seq", &mseq) && mseq > 0) ipc->max_seq = mseq;
        if (json_get_double(line, "phys_mib", &phys)) ipc->phys_mib = (float)phys;
        if (json_get_double(line, "pressure", &press)) ipc->os_pressure = (int)press;
        if (ipc->state == PR_CONN_SPAWNING || ipc->state == PR_CONN_OFFLINE) {
            ipc->state = PR_CONN_READY;
        }
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Connected (%u/%u tokens, %.0f MiB)",
                 ipc->pos, ipc->max_seq, ipc->phys_mib);
    } else if (strcmp(ev.data, "ok") == 0) {
        json_get_str(line, "op", &op);
        uint32_t pos = 0;
        double ms = 0.0;
        if (json_get_u32(line, "pos", &pos)) ipc->pos = pos;
        if (op.data && strcmp(op.data, "append") == 0) {
            uint32_t added = 0;
            json_get_u32(line, "added", &added);
            if (json_get_double(line, "ms", &ms) && ms > 0.1) {
                ipc->last_prefill_ms = (float)ms;
                ipc->last_prefill_tok_s = (float)((double)added / (ms * 0.001));
                if (ipc->n_turns > 0 && ipc->turns[ipc->n_turns - 1].role == PR_TURN_ASSISTANT) {
                    ipc->turns[ipc->n_turns - 1].prefill_ms = (float)ms;
                    ipc->turns[ipc->n_turns - 1].kv_start = ipc->pos;
                }
            }
            if (ipc->sys_tokens == 0 && ipc->pos > 0) {
                ipc->sys_tokens = (added < ipc->pos) ? (ipc->pos - added) : 0;
            }
        } else if (op.data && strcmp(op.data, "reset") == 0) {
            ipc->pos = 0;
            ipc->sys_tokens = 0;
            ipc->active_think_tokens = 0;
            ipc->total_think_gc = 0;
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "KV context reset (pos=0)");
        } else if (op.data && strcmp(op.data, "history") == 0) {
            PrStr txt = {0};
            if (json_get_str(line, "text", &txt) && txt.data) {
                pr_str_clear(&ipc->kv_history_dump);
                pr_str_append(&ipc->kv_history_dump, txt.data, txt.len);
            }
            pr_str_free(&txt);
        } else if (op.data && strcmp(op.data, "checkpoint") == 0) {
            snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Saved checkpoint at pos=%u", ipc->pos);
        }
    } else if (strcmp(ev.data, "prefill") == 0) {
        ipc->state = PR_CONN_PREFILLING;
        uint32_t done_t = 0, tot_t = 0;
        json_get_u32(line, "done", &done_t);
        json_get_u32(line, "total", &tot_t);
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Prefilling %u / %u tokens...", done_t, tot_t);
    } else if (strcmp(ev.data, "err") == 0) {
        ipc->state = PR_CONN_READY;
        json_get_str(line, "msg", &msg);
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Engine error: %s", msg.data ? msg.data : "unknown");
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

    for (;;) {
        if (len + 4096 > cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) break;
            buf = nb;
        }
        ssize_t n = read(ipc->sock_fd, buf + len, cap - len - 1);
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
    if (ipc->sock_fd >= 0) {
        close(ipc->sock_fd);
        ipc->sock_fd = -1;
    }
    ipc->reader_running = false;
    ipc->state = PR_CONN_OFFLINE;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Disconnected");
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    return NULL;
}

/* ---------- Public API ---------- */

void pr_ipc_init(PrIpc *ipc, PrPlatform *plat, const char *sock_path) {
    memset(ipc, 0, sizeof(*ipc));
    pthread_mutex_init(&ipc->mu, NULL);
    ipc->plat = plat;
    ipc->sock_fd = -1;
    ipc->spawned_pid = -1;
    ipc->max_seq = 32768;
    ipc->cache_chunks = 48;
    ipc->cache_max_chunks = 56;
    ipc->gc_think = true;
    ipc->think_budget = 512;
    ipc->max_tokens = 2048;
    ipc->temp = 0.4f;
    strncpy(ipc->sock_path, sock_path ? sock_path : "/tmp/poisson-rouge.sock", sizeof(ipc->sock_path) - 1);
    strncpy(ipc->effort, "low", sizeof(ipc->effort) - 1);
    strncpy(ipc->system_prompt,
            "You are a concise, technically rigorous local assistant running on Poisson Rouge (Apple Silicon). "
            "Be direct, accurate, and cite concrete paths or facts when referencing workspace files.",
            sizeof(ipc->system_prompt) - 1);
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Offline — click Connect or Spawn Engine");
}

void pr_ipc_destroy(PrIpc *ipc) {
    pr_ipc_disconnect(ipc, true);
    for (int i = 0; i < ipc->n_turns; i++) {
        pr_str_free(&ipc->turns[i].text);
        pr_str_free(&ipc->turns[i].think);
        pr_str_free(&ipc->turns[i].tools);
    }
    pr_str_free(&ipc->kv_history_dump);
    pthread_mutex_destroy(&ipc->mu);
}

bool pr_ipc_connect(PrIpc *ipc) {
    if (ipc->sock_fd >= 0) return true;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, ipc->sock_path, sizeof(addr.sun_path) - 1);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        pthread_mutex_lock(&ipc->mu);
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "No daemon at %s (click Spawn)", ipc->sock_path);
        pthread_mutex_unlock(&ipc->mu);
        return false;
    }

    pthread_mutex_lock(&ipc->mu);
    ipc->sock_fd = fd;
    ipc->state = PR_CONN_READY;
    ipc->reader_running = true;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Connected to %s", ipc->sock_path);
    pthread_mutex_unlock(&ipc->mu);

    pthread_create(&ipc->reader_th, NULL, ipc_reader_main, ipc);
    pthread_detach(ipc->reader_th);
    pr_ipc_request_status(ipc);
    return true;
}

typedef struct {
    PrIpc *ipc;
    char   binary[256];
    char   model_dir[256];
    char   metallib[256];
    char   tekken[256];
    char   profile[256];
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
        argv[ac++] = "32768";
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

        for (int tries = 0; tries < 240; tries++) {
            if (pr_ipc_connect(ipc)) {
                free(sa);
                return NULL;
            }
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == pid) break;
            usleep(250000);
        }
    }

    pthread_mutex_lock(&ipc->mu);
    ipc->state = PR_CONN_OFFLINE;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Failed to spawn %s", sa->binary);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
    free(sa);
    return NULL;
}

bool pr_ipc_spawn_and_connect(PrIpc *ipc, const char *binary, const char *model_dir, const char *metallib, const char *tekken, const char *profile) {
    if (ipc->sock_fd >= 0) return true;
    if (pr_ipc_connect(ipc)) return true;

    SpawnArgs *sa = calloc(1, sizeof(*sa));
    if (!sa) return false;
    sa->ipc = ipc;
    strncpy(sa->binary, binary, sizeof(sa->binary) - 1);
    strncpy(sa->model_dir, model_dir, sizeof(sa->model_dir) - 1);
    strncpy(sa->metallib, metallib, sizeof(sa->metallib) - 1);
    strncpy(sa->tekken, tekken, sizeof(sa->tekken) - 1);
    if (profile) strncpy(sa->profile, profile, sizeof(sa->profile) - 1);

    pthread_mutex_lock(&ipc->mu);
    ipc->state = PR_CONN_SPAWNING;
    snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Spawning poisson_rouge daemon...");
    pthread_mutex_unlock(&ipc->mu);

    pthread_t th;
    pthread_create(&th, NULL, spawn_wait_thread, sa);
    pthread_detach(th);
    return true;
}

void pr_ipc_disconnect(PrIpc *ipc, bool kill_spawned) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0) {
        if (kill_spawned && ipc->spawned_pid > 0) {
            const char *q = "{\"op\":\"shutdown\"}\n";
            (void)write(ipc->sock_fd, q, strlen(q));
        }
        shutdown(ipc->sock_fd, SHUT_RDWR);
        close(ipc->sock_fd);
        ipc->sock_fd = -1;
    }
    pid_t sp = ipc->spawned_pid;
    if (kill_spawned) ipc->spawned_pid = -1;
    ipc->state = PR_CONN_OFFLINE;
    pthread_mutex_unlock(&ipc->mu);

    if (kill_spawned && sp > 0) {
        usleep(100000);
        kill(sp, SIGTERM);
        waitpid(sp, NULL, WNOHANG);
    }
}

void pr_ipc_send_user_message(PrIpc *ipc, const char *text) {
    if (!text || !text[0]) return;
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd < 0 || ipc->state == PR_CONN_STREAMING || ipc->state == PR_CONN_PREFILLING) {
        pthread_mutex_unlock(&ipc->mu);
        return;
    }
    if (ipc->n_turns + 2 >= PR_MAX_TURNS) {
        pthread_mutex_unlock(&ipc->mu);
        return;
    }
    bool first_turn = (ipc->pos == 0);
    PrTurn *ut = &ipc->turns[ipc->n_turns++];
    memset(ut, 0, sizeof(*ut));
    ut->role = PR_TURN_USER;
    ut->kv_start = ipc->pos;
    pr_str_append(&ut->text, text, strlen(text));

    PrTurn *at = &ipc->turns[ipc->n_turns++];
    memset(at, 0, sizeof(*at));
    at->role = PR_TURN_ASSISTANT;

    ipc->state = PR_CONN_PREFILLING;
    ipc->active_think_tokens = 0;

    PrStr cmd1 = {0};
    pr_str_append(&cmd1, "{\"op\":\"append\",\"user\":", 22);
    json_append_escaped(&cmd1, text, strlen(text));
    if (first_turn && ipc->system_prompt[0]) {
        pr_str_append(&cmd1, ",\"system\":", 10);
        json_append_escaped(&cmd1, ipc->system_prompt, strlen(ipc->system_prompt));
    }
    if (ipc->effort[0]) {
        pr_str_append(&cmd1, ",\"effort\":", 10);
        json_append_escaped(&cmd1, ipc->effort, strlen(ipc->effort));
    }
    pr_str_append(&cmd1, "}\n", 2);

    char cmd2[256];
    int n2 = snprintf(cmd2, sizeof(cmd2),
                      "{\"op\":\"generate\",\"max_tokens\":%u,\"temp\":%.3f,\"think_budget\":%u,\"gc_think\":%s}\n",
                      ipc->max_tokens, (double)ipc->temp, ipc->think_budget, ipc->gc_think ? "true" : "false");

    send_raw_line(ipc, cmd1.data, cmd1.len);
    send_raw_line(ipc, cmd2, (size_t)n2);
    pr_str_free(&cmd1);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
}

void pr_ipc_cancel(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"cancel\"}\n";
        send_raw_line(ipc, c, strlen(c));
        snprintf(ipc->status_msg, sizeof(ipc->status_msg), "Cancelling...");
    }
    pthread_mutex_unlock(&ipc->mu);
}

void pr_ipc_reset(PrIpc *ipc) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0) {
        const char *c = "{\"op\":\"reset\"}\n";
        send_raw_line(ipc, c, strlen(c));
    }
    for (int i = 0; i < ipc->n_turns; i++) {
        pr_str_free(&ipc->turns[i].text);
        pr_str_free(&ipc->turns[i].think);
        pr_str_free(&ipc->turns[i].tools);
    }
    ipc->n_turns = 0;
    ipc->pos = 0;
    ipc->sys_tokens = 0;
    ipc->active_think_tokens = 0;
    ipc->total_think_gc = 0;
    pr_str_clear(&ipc->kv_history_dump);
    pthread_mutex_unlock(&ipc->mu);
    pr_plat_wakeup(ipc->plat);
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

void pr_ipc_checkpoint(PrIpc *ipc, const char *path) {
    pthread_mutex_lock(&ipc->mu);
    if (ipc->sock_fd >= 0 && path && path[0]) {
        PrStr cmd = {0};
        pr_str_append(&cmd, "{\"op\":\"checkpoint\",\"path\":", 26);
        json_append_escaped(&cmd, path, strlen(path));
        pr_str_append(&cmd, "}\n", 2);
        send_raw_line(ipc, cmd.data, cmd.len);
        pr_str_free(&cmd);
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
