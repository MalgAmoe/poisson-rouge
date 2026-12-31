// Poisson Rouge — Persistent Project Threads + Ephemeral Quick Ask Store

#include "pr_sessions.h"
#include "pr_fs.h"
#include "pr_vault.h"

#include <ctype.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

void pr_sessions_ckpt_path(const PrSessionStore *st, const char *id, char *out, size_t cap) {
    if (!st || !id || !id[0] || !out || cap == 0) { if (out && cap) out[0] = '\0'; return; }
    snprintf(out, cap, "%s/sess_%s.prckpt", st->kv_dir, id);
}

static void sess_json_path(const PrSessionStore *st, const char *id, char *out, size_t cap) {
    snprintf(out, cap, "%s/%s.json", st->sessions_dir, id);
}

/* Read the 12-byte prefix of a .prckpt header: magic ("CKPT"), version (1), n_tokens. */
static int cmp_session_meta(const void *a, const void *b) {
    const PrSessionMeta *sa = (const PrSessionMeta *)a;
    const PrSessionMeta *sb = (const PrSessionMeta *)b;
    if (sb->updated_at != sa->updated_at) return (sb->updated_at > sa->updated_at) ? 1 : -1;
    return strcmp(sb->id, sa->id);
}

static char *read_small_file(const char *path, size_t max_bytes, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (size_t)sz > max_bytes) { fclose(f); return NULL; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);
    if (out_len) *out_len = nr;
    return buf;
}

static char *read_file_head(const char *path, size_t max_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = malloc(max_bytes + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, max_bytes, f);
    buf[nr] = '\0';
    fclose(f);
    if (nr == 0) { free(buf); return NULL; }
    return buf;
}

void pr_sessions_init(PrSessionStore *st, const char *workspace_real) {
    memset(st, 0, sizeof(*st));
    pr_vault_workspace_dirs(workspace_real, NULL, 0,
                            st->sessions_dir, sizeof(st->sessions_dir),
                            st->kv_dir, sizeof(st->kv_dir));
    st->is_quick_ask = false;
    pr_sessions_refresh(st);
}

void pr_sessions_refresh(PrSessionStore *st) {
    if (!st || !st->sessions_dir[0]) return;
    st->count = 0;
    DIR *d = opendir(st->sessions_dir);
    if (!d) return;

    PrSessionMeta *all = NULL;
    int n_all = 0, cap_all = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l <= 5 || strcmp(de->d_name + l - 5, ".json") != 0) continue;
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", st->sessions_dir, de->d_name);
        /* Read only the leading metadata header (always in first ~256 bytes) so multi-MB threads list instantly */
        char *buf = read_file_head(path, 2048);
        if (!buf) continue;

        if (n_all >= cap_all) {
            int ncap = cap_all ? cap_all * 2 : 64;
            PrSessionMeta *na = realloc(all, (size_t)ncap * sizeof(PrSessionMeta));
            if (!na) { free(buf); break; }
            all = na;
            cap_all = ncap;
        }
        PrSessionMeta *m = &all[n_all++];
        memset(m, 0, sizeof(*m));
        size_t idl = l - 5;
        if (idl >= sizeof(m->id)) idl = sizeof(m->id) - 1;
        memcpy(m->id, de->d_name, idl);
        m->id[idl] = '\0';

        PrBuf ttl = {0};
        if (pr_json_get_str(buf, "title", &ttl) && ttl.data && ttl.data[0]) {
            snprintf(m->title, sizeof(m->title), "%s", ttl.data);
        } else {
            snprintf(m->title, sizeof(m->title), "%s", m->id);
        }
        pr_buf_free(&ttl);

        int iv = 0;
        if (pr_json_get_int(buf, "updated_at", &iv)) m->updated_at = iv;
        if (pr_json_get_int(buf, "pos", &iv))        m->pos = (uint32_t)(iv > 0 ? iv : 0);
        if (pr_json_get_int(buf, "n_turns", &iv))    m->n_turns = iv;

        char ckpt[1024];
        pr_sessions_ckpt_path(st, m->id, ckpt, sizeof(ckpt));
        uint32_t ckpt_toks = 0;
        m->has_ckpt = (m->pos > 0 && pr_ipc_ckpt_tokens(ckpt, &ckpt_toks) && ckpt_toks == m->pos);
        free(buf);
    }
    closedir(d);

    /* Sort ALL discovered threads by updated_at descending BEFORE capping to PR_MAX_SESSIONS */
    if (n_all > 1) {
        qsort(all, (size_t)n_all, sizeof(PrSessionMeta), cmp_session_meta);
    }
    st->count = (n_all < PR_MAX_SESSIONS) ? n_all : PR_MAX_SESSIONS;
    if (st->count > 0) {
        memcpy(st->list, all, (size_t)st->count * sizeof(PrSessionMeta));
    }
    free(all);
}

void pr_sessions_new_thread(PrSessionStore *st, const char *title) {
    if (!st) return;
    static unsigned seq = 1;
    st->is_quick_ask = false;
    snprintf(st->active_id, sizeof(st->active_id), "t%lld_%u", (long long)time(NULL), seq++);
    snprintf(st->active_title, sizeof(st->active_title), "%s",
             (title && title[0]) ? title : "New Thread");
}

void pr_sessions_enter_quick_ask(PrSessionStore *st) {
    if (!st) return;
    st->is_quick_ask = true;
    st->active_id[0] = '\0';
    snprintf(st->active_title, sizeof(st->active_title), "Quick Ask (ephemeral)");
}

static void derive_title_from_turns(const PrIpc *ipc, char *out, size_t cap) {
    for (int i = 0; i < ipc->n_turns; i++) {
        if (ipc->turns[i].role == PR_TURN_USER && ipc->turns[i].text.data && ipc->turns[i].text.len > 0) {
            const char *s = ipc->turns[i].text.data;
            /* Skip leading [Active note: ...] or [IMG: ...] prefix lines */
            while (*s == '[') {
                const char *nl = strchr(s, '\n');
                if (!nl) break;
                s = nl + 1;
                while (*s == '\n' || *s == ' ') s++;
            }
            size_t w = 0;
            while (s[w] && s[w] != '\n' && w + 1 < cap && w < 44) {
                out[w] = (s[w] == '\r' || s[w] == '\t') ? ' ' : s[w];
                w++;
            }
            out[w] = '\0';
            if (w > 0) return;
        }
    }
    snprintf(out, cap, "Untitled Thread");
}

/* Keep at most PR_MAX_HOT_CKPTS per workspace (~1.9 GiB at 64K) while preserving all .json transcripts */
#define PR_MAX_HOT_CKPTS 3

typedef struct {
    char    path[1024];
    int64_t mtime_sec;
    int64_t mtime_nsec;
} CkptEntry;

static int cmp_ckpt_newest(const void *a, const void *b) {
    const CkptEntry *ca = (const CkptEntry *)a;
    const CkptEntry *cb = (const CkptEntry *)b;
    if (ca->mtime_sec != cb->mtime_sec) return (cb->mtime_sec > ca->mtime_sec) ? 1 : -1;
    if (ca->mtime_nsec != cb->mtime_nsec) return (cb->mtime_nsec > ca->mtime_nsec) ? 1 : -1;
    return 0;
}

static void prune_old_session_ckpts(const PrSessionStore *st) {
    if (!st || !st->kv_dir[0]) return;
    DIR *d = opendir(st->kv_dir);
    if (!d) return;

    char active_name[96] = {0};
    if (!st->is_quick_ask && st->active_id[0]) {
        snprintf(active_name, sizeof(active_name), "sess_%s.prckpt", st->active_id);
    }

    CkptEntry *entries = NULL;
    size_t count = 0, cap = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l <= 12 || strncmp(de->d_name, "sess_", 5) != 0 ||
            strcmp(de->d_name + l - 7, ".prckpt") != 0) {
            continue;
        }
        if (active_name[0] && strcmp(de->d_name, active_name) == 0) continue;

        char full[1024];
        snprintf(full, sizeof(full), "%s/%s", st->kv_dir, de->d_name);
        struct stat sb;
        if (stat(full, &sb) != 0 || !S_ISREG(sb.st_mode)) continue;

        if (count >= cap) {
            size_t ncap = cap ? cap * 2u : 16u;
            CkptEntry *ne = realloc(entries, ncap * sizeof(CkptEntry));
            if (!ne) break;
            entries = ne;
            cap = ncap;
        }
        snprintf(entries[count].path, sizeof(entries[count].path), "%s", full);
        entries[count].mtime_sec  = (int64_t)sb.st_mtimespec.tv_sec;
        entries[count].mtime_nsec = (int64_t)sb.st_mtimespec.tv_nsec;
        count++;
    }
    closedir(d);

    size_t keep_others = active_name[0] ? (size_t)(PR_MAX_HOT_CKPTS - 1) : (size_t)PR_MAX_HOT_CKPTS;
    if (count > keep_others) {
        qsort(entries, count, sizeof(CkptEntry), cmp_ckpt_newest);
        for (size_t i = keep_others; i < count; i++) {
            (void)unlink(entries[i].path);
        }
    }
    free(entries);
}

bool pr_sessions_save_active(PrSessionStore *st, PrIpc *ipc, char *out_ckpt_path, size_t ckpt_cap) {
    if (out_ckpt_path && ckpt_cap > 0) out_ckpt_path[0] = '\0';
    if (!st || !ipc || st->is_quick_ask) return false;

    pthread_mutex_lock(&ipc->mu);
    if (ipc->n_turns == 0) {
        pthread_mutex_unlock(&ipc->mu);
        return false;
    }
    if (!st->active_id[0]) {
        pr_sessions_new_thread(st, NULL);
    }
    if (strcmp(st->active_title, "New Thread") == 0 || !st->active_title[0]) {
        derive_title_from_turns(ipc, st->active_title, sizeof(st->active_title));
    }

    int64_t now_s = (int64_t)time(NULL);
    PrBuf sb = {0};
    pr_buf_puts(&sb, "{\n  \"id\": ");
    pr_buf_json_str(&sb, st->active_id, strlen(st->active_id));
    pr_buf_puts(&sb, ",\n  \"title\": ");
    pr_buf_json_str(&sb, st->active_title, strlen(st->active_title));
    pr_buf_printf(&sb, ",\n  \"updated_at\": %lld,\n  \"pos\": %u,\n  \"n_turns\": %d,\n"
                       "  \"ctx_read_only\": %s,\n  \"ctx_with_tools\": %s,\n  \"turns\": [\n",
                  (long long)now_s, ipc->pos, ipc->n_turns,
                  ipc->ctx_read_only ? "true" : "false", ipc->ctx_with_tools ? "true" : "false");

    for (int i = 0; i < ipc->n_turns; i++) {
        const PrTurn *t = &ipc->turns[i];
        pr_buf_printf(&sb, "    {\"role\": %d, \"text\": ", (int)t->role);
        pr_buf_json_str(&sb, t->text.data ? t->text.data : "", t->text.len);
        pr_buf_puts(&sb, ", \"think\": ");
        pr_buf_json_str(&sb, t->think.data ? t->think.data : "", t->think.len);
        pr_buf_printf(&sb, ", \"generated\": %u, \"think_toks\": %u, \"kv_start\": %u, \"kv_end\": %u, "
                           "\"tool_gc\": %u, \"think_gc\": %u, \"tok_s\": %.2f, \"tools\": [",
                      t->generated, t->think_toks, t->kv_start, t->kv_end,
                      t->tool_gc_evicted, t->think_gc_evicted, (double)t->tok_s);
        for (int ti = 0; ti < t->n_tool_execs; ti++) {
            const PrToolExec *te = &t->tool_execs[ti];
            pr_buf_puts(&sb, "{\"name\": ");
            pr_buf_json_str(&sb, te->name, strlen(te->name));
            pr_buf_puts(&sb, ", \"summary\": ");
            pr_buf_json_str(&sb, te->summary, strlen(te->summary));
            pr_buf_puts(&sb, ", \"jump_path\": ");
            pr_buf_json_str(&sb, te->jump_path, strlen(te->jump_path));
            pr_buf_printf(&sb, ", \"jump_line\": %d, \"status\": %d, \"is_diff\": %s, \"ms\": %.1f, \"args\": ",
                          te->jump_line, (int)te->status, te->is_diff ? "true" : "false", te->elapsed_ms);
            pr_buf_json_str(&sb, te->args_preview.data ? te->args_preview.data : "", te->args_preview.len);
            pr_buf_puts(&sb, ", \"preview\": ");
            pr_buf_json_str(&sb, te->preview.data ? te->preview.data : "", te->preview.len);
            pr_buf_printf(&sb, "}%s", (ti + 1 < t->n_tool_execs) ? "," : "");
        }
        pr_buf_puts(&sb, "], \"trace\": [");
        for (int k = 0; k < t->n_trace; k++) {
            const PrTraceItem *tr = &t->trace[k];
            pr_buf_printf(&sb, "{\"kind\": %d, \"step\": %d, \"tool_idx\": %d, \"tokens\": %u, \"label\": ",
                          (int)tr->kind, tr->step, tr->tool_idx, tr->tokens);
            pr_buf_json_str(&sb, tr->label, strlen(tr->label));
            pr_buf_puts(&sb, ", \"text\": ");
            pr_buf_json_str(&sb, tr->text.data ? tr->text.data : "", tr->text.len);
            pr_buf_printf(&sb, "}%s", (k + 1 < t->n_trace) ? "," : "");
        }
        pr_buf_printf(&sb, "]}%s\n", (i + 1 < ipc->n_turns) ? "," : "");
    }
    pr_buf_puts(&sb, "  ],\n  \"mounted_memories\": [");
    for (int i = 0; i < ipc->tools.n_mounted_memories; i++) {
        const PrMountedMemory *mm = &ipc->tools.mounted_memories[i];
        pr_buf_printf(&sb, "%s{\"slug\": ", i > 0 ? ", " : "");
        pr_buf_json_str(&sb, mm->slug, strlen(mm->slug));
        pr_buf_printf(&sb, ", \"kv_start\": %u, \"kv_end\": %u, \"tokens\": %u, \"mtime\": %lld, \"size\": %zu, \"mounted\": %s}",
                      mm->kv_start, mm->kv_end, mm->tokens,
                      (long long)mm->mtime_sec, mm->size, mm->mounted ? "true" : "false");
    }
    pr_buf_puts(&sb, "],\n  \"mounted_pins\": [");
    bool first_pin = true;
    for (int i = 0; i < ipc->tools.n_pins; i++) {
        const PrPinnedFile *pf = &ipc->tools.pins[i];
        if (!pf->mounted) continue;
        pr_buf_printf(&sb, "%s{\"path\": ", first_pin ? "" : ", ");
        pr_buf_json_str(&sb, pf->rel_path, strlen(pf->rel_path));
        pr_buf_printf(&sb, ", \"kv_start\": %u, \"kv_end\": %u, \"mtime\": %lld, \"size\": %zu}",
                      pf->kv_start, pf->kv_end, (long long)pf->mtime_sec, pf->size);
        first_pin = false;
    }
    pr_buf_puts(&sb, "]\n}\n");
    pthread_mutex_unlock(&ipc->mu);

    char jpath[1024];
    sess_json_path(st, st->active_id, jpath, sizeof(jpath));
    PrWriteStatus wst = pr_fs_write_atomic(jpath, sb.data ? sb.data : "", sb.len, false, NULL, NULL);
    pr_buf_free(&sb);
    if (wst != PR_WRITE_OK) return false;

    if (out_ckpt_path && ckpt_cap > 0) {
        pr_sessions_ckpt_path(st, st->active_id, out_ckpt_path, ckpt_cap);
    }
    prune_old_session_ckpts(st);
    pr_sessions_refresh(st);
    return true;
}

/* Extract next top-level JSON object `{...}` inside an array `[ ... ]` */
static const char *next_json_obj(const char *p, char **out_obj) {
    *out_obj = NULL;
    while (*p && *p != '{' && *p != ']') p++;
    if (*p != '{') return NULL;
    const char *start = p;
    int depth = 0;
    bool in_str = false;
    while (*p) {
        if (*p == '"') {
            size_t bs = 0;
            const char *q = p;
            while (q > start && q[-1] == '\\') { bs++; q--; }
            if ((bs & 1u) == 0) in_str = !in_str;
        } else if (!in_str) {
            if (*p == '{') depth++;
            else if (*p == '}') { depth--; if (depth == 0) { p++; break; } }
        }
        p++;
    }
    size_t len = (size_t)(p - start);
    char *o = malloc(len + 1);
    if (!o) return NULL;
    memcpy(o, start, len);
    o[len] = '\0';
    *out_obj = o;
    return p;
}

/* Where the pinned files sit in the saved state. A file unpinned since then is removed from it. */
static void restore_pin_mounts(PrTools *t, const char *json) {
    const char *arr = pr_json_find_key(json, "mounted_pins");
    if (!arr || *arr != '[') return;
    const char *p = arr + 1;
    char *obj = NULL;
    while ((p = next_json_obj(p, &obj)) != NULL) {
        PrBuf path = {0};
        int ks = 0, ke = 0, size = 0;
        pr_json_get_int(obj, "kv_start", &ks);
        pr_json_get_int(obj, "kv_end", &ke);
        pr_json_get_int(obj, "size", &size);
        const char *mt = pr_json_find_key(obj, "mtime");
        if (pr_json_get_str(obj, "path", &path) && path.data && ks > 0 && ke > ks) {
            int idx = pr_tools_find_pin(t, path.data);
            if (idx >= 0) {
                PrPinnedFile *pf = &t->pins[idx];
                pf->kv_start = (uint32_t)ks;
                pf->kv_end = (uint32_t)ke;
                pf->tokens = (uint32_t)(ke - ks);
                pf->mtime_sec = mt ? (int64_t)strtoll(mt, NULL, 10) : 0;
                pf->size = (size_t)size;
                pf->mounted = true;
            } else if (t->n_pending_unmounts < PR_MAX_PENDING_UNMOUNTS) {
                t->pending_unmount_start[t->n_pending_unmounts] = (uint32_t)ks;
                t->pending_unmount_end[t->n_pending_unmounts] = (uint32_t)ke;
                t->n_pending_unmounts++;
            }
        }
        pr_buf_free(&path);
        free(obj);
    }
}

bool pr_sessions_load(PrSessionStore *st, const char *id, PrIpc *ipc) {
    if (!st || !id || !id[0] || !ipc) return false;

    char jpath[1024];
    sess_json_path(st, id, jpath, sizeof(jpath));
    char *buf = read_small_file(jpath, 32 * 1024 * 1024, NULL);
    if (!buf) return false;

    PrBuf ttl = {0};
    pr_json_get_str(buf, "title", &ttl);

    pthread_mutex_lock(&ipc->mu);
    /* Clear current UI turns cleanly */
    for (int i = 0; i < ipc->n_turns; i++) {
        pr_str_free(&ipc->turns[i].text);
        pr_str_free(&ipc->turns[i].think);
        pr_str_free(&ipc->turns[i].streaming_tools);
        for (int ti = 0; ti < ipc->turns[i].n_tool_execs; ti++) {
            pr_str_free(&ipc->turns[i].tool_execs[ti].args_preview);
            pr_str_free(&ipc->turns[i].tool_execs[ti].preview);
        }
        free(ipc->turns[i].tool_execs);
        for (int k = 0; k < ipc->turns[i].n_trace; k++) pr_str_free(&ipc->turns[i].trace[k].text);
        free(ipc->turns[i].trace);
        memset(&ipc->turns[i], 0, sizeof(ipc->turns[i]));
    }
    ipc->n_turns = 0;

    uint32_t saved_pos = 0;
    int pos_i = 0;
    if (pr_json_get_int(buf, "pos", &pos_i) && pos_i >= 0) saved_pos = (uint32_t)pos_i;

    const char *tp = pr_json_find_key(buf, "turns");
    if (tp && *tp == '[') {
        tp++;
        char *tobj = NULL;
        while ((tp = next_json_obj(tp, &tobj)) != NULL && ipc->n_turns < PR_MAX_TURNS) {
            PrTurn *t = &ipc->turns[ipc->n_turns++];
            memset(t, 0, sizeof(*t));
            t->active_think_idx = -1;
            int iv = 0;
            if (pr_json_get_int(tobj, "role", &iv)) t->role = (PrTurnRole)iv;
            if (pr_json_get_int(tobj, "generated", &iv)) t->generated = (uint32_t)iv;
            if (pr_json_get_int(tobj, "think_toks", &iv)) t->think_toks = (uint32_t)iv;
            if (pr_json_get_int(tobj, "kv_start", &iv)) t->kv_start = (uint32_t)iv;
            if (pr_json_get_int(tobj, "kv_end", &iv)) t->kv_end = (uint32_t)iv;
            if (pr_json_get_int(tobj, "tool_gc", &iv)) t->tool_gc_evicted = (uint32_t)iv;
            if (pr_json_get_int(tobj, "think_gc", &iv)) t->think_gc_evicted = (uint32_t)iv;

            PrBuf s = {0};
            if (pr_json_get_str(tobj, "text", &s) && s.data) pr_str_append(&t->text, s.data, s.len);
            pr_buf_clear(&s);
            if (pr_json_get_str(tobj, "think", &s) && s.data) pr_str_append(&t->think, s.data, s.len);
            pr_buf_free(&s);

            const char *tlp = pr_json_find_key(tobj, "tools");
            if (tlp && *tlp == '[') {
                tlp++;
                char *eobj = NULL;
                while ((tlp = next_json_obj(tlp, &eobj)) != NULL && t->n_tool_execs < PR_MAX_TURN_TOOLS) {
                    if (t->n_tool_execs >= t->cap_tool_execs) {
                        int nc = t->cap_tool_execs ? t->cap_tool_execs * 2 : 8;
                        PrToolExec *ne = realloc(t->tool_execs, (size_t)nc * sizeof(PrToolExec));
                        if (!ne) { free(eobj); break; }
                        t->tool_execs = ne;
                        t->cap_tool_execs = nc;
                    }
                    PrToolExec *te = &t->tool_execs[t->n_tool_execs++];
                    memset(te, 0, sizeof(*te));
                    PrBuf f1 = {0};
                    if (pr_json_get_str(eobj, "name", &f1) && f1.data) snprintf(te->name, sizeof(te->name), "%s", f1.data);
                    pr_buf_clear(&f1);
                    if (pr_json_get_str(eobj, "summary", &f1) && f1.data) snprintf(te->summary, sizeof(te->summary), "%s", f1.data);
                    pr_buf_clear(&f1);
                    if (pr_json_get_str(eobj, "jump_path", &f1) && f1.data) snprintf(te->jump_path, sizeof(te->jump_path), "%s", f1.data);
                    pr_buf_clear(&f1);
                    if (pr_json_get_str(eobj, "args", &f1) && f1.data) pr_str_append(&te->args_preview, f1.data, f1.len);
                    pr_buf_clear(&f1);
                    if (pr_json_get_str(eobj, "preview", &f1) && f1.data) pr_str_append(&te->preview, f1.data, f1.len);
                    pr_buf_free(&f1);
                    if (pr_json_get_int(eobj, "jump_line", &iv)) te->jump_line = iv;
                    if (pr_json_get_int(eobj, "status", &iv)) te->status = (PrToolStatus)iv;
                    bool bd = false;
                    if (pr_json_get_bool(eobj, "is_diff", &bd)) { te->is_diff = bd; te->expanded = bd; }
                    free(eobj);
                }
            }

            const char *trp = pr_json_find_key(tobj, "trace");
            if (trp && *trp == '[') {
                trp++;
                char *robj = NULL;
                while ((trp = next_json_obj(trp, &robj)) != NULL && t->n_trace < 256) {
                    if (t->n_trace >= t->cap_trace) {
                        int nc = t->cap_trace ? t->cap_trace * 2 : 16;
                        PrTraceItem *ni = realloc(t->trace, (size_t)nc * sizeof(PrTraceItem));
                        if (!ni) { free(robj); break; }
                        t->trace = ni;
                        t->cap_trace = nc;
                    }
                    PrTraceItem *tr = &t->trace[t->n_trace++];
                    memset(tr, 0, sizeof(*tr));
                    if (pr_json_get_int(robj, "kind", &iv)) tr->kind = (PrTraceKind)iv;
                    if (pr_json_get_int(robj, "step", &iv)) tr->step = iv;
                    if (pr_json_get_int(robj, "tool_idx", &iv)) tr->tool_idx = iv;
                    if (pr_json_get_int(robj, "tokens", &iv)) tr->tokens = (uint32_t)iv;
                    tr->expanded = (tr->kind == PR_TRACE_THINK);
                    PrBuf f2 = {0};
                    if (pr_json_get_str(robj, "label", &f2) && f2.data) snprintf(tr->label, sizeof(tr->label), "%s", f2.data);
                    pr_buf_clear(&f2);
                    if (pr_json_get_str(robj, "text", &f2) && f2.data) pr_str_append(&tr->text, f2.data, f2.len);
                    pr_buf_free(&f2);
                    free(robj);
                }
            }
            free(tobj);
        }
    }
    pr_tools_clear_read_stamps(&ipc->tools);
    pr_tools_clear_memory_mounts(&ipc->tools, true);
    char ckpt[1024];
    uint32_t ckpt_toks = 0;
    pr_sessions_ckpt_path(st, id, ckpt, sizeof(ckpt));
    bool has_ckpt = saved_pos > 0 && pr_ipc_ckpt_tokens(ckpt, &ckpt_toks) && ckpt_toks == saved_pos;
    pr_ipc_ctx_open_locked(ipc, has_ckpt ? ckpt : NULL, saved_pos);
    ipc->ctx_read_only = ipc->tools.read_only_mode; /* chats saved before these were recorded */
    ipc->ctx_with_tools = ipc->tools_enabled;
    pr_json_get_bool(buf, "ctx_read_only", &ipc->ctx_read_only);
    pr_json_get_bool(buf, "ctx_with_tools", &ipc->ctx_with_tools);
    if (has_ckpt) restore_pin_mounts(&ipc->tools, buf);
    /* Restore thread's active mounted memories (preserving exact KV slots when .prckpt exists) */
    const char *mm_arr = pr_json_find_key(buf, "mounted_memories");
    if (mm_arr && *mm_arr == '[') {
        const char *mp = mm_arr + 1;
        char *mobj = NULL;
        while ((mp = next_json_obj(mp, &mobj)) != NULL &&
               ipc->tools.n_mounted_memories < PR_MAX_MOUNTED_MEMORIES) {
            PrBuf slug = {0};
            if (pr_json_get_str(mobj, "slug", &slug) && slug.data && slug.data[0]) {
                if (pr_tools_load_memory(&ipc->tools, slug.data, NULL, 0)) {
                    int idx = pr_tools_find_mounted_memory(&ipc->tools, slug.data);
                    if (idx >= 0 && has_ckpt) {
                        bool was_m = false;
                        int ks = 0, ke = 0, toks = 0, msz = 0;
                        pr_json_get_bool(mobj, "mounted", &was_m);
                        pr_json_get_int(mobj, "kv_start", &ks);
                        pr_json_get_int(mobj, "kv_end", &ke);
                        pr_json_get_int(mobj, "tokens", &toks);
                        pr_json_get_int(mobj, "size", &msz);
                        if (was_m && ke > ks && ks >= 0) {
                            PrMountedMemory *mm = &ipc->tools.mounted_memories[idx];
                            mm->kv_start = (uint32_t)ks;
                            mm->kv_end   = (uint32_t)ke;
                            mm->tokens   = (uint32_t)(toks > 0 ? toks : (ke - ks));
                            mm->mounted  = true;
                            /* Parse 64-bit mtime if present so stale-edit detection stays exact */
                            const char *mtp = pr_json_find_key(mobj, "mtime");
                            if (mtp) mm->mtime_sec = (int64_t)strtoll(mtp, NULL, 10);
                            if (msz > 0) mm->size = (size_t)msz;
                        }
                    }
                }
            }
            pr_buf_free(&slug);
            free(mobj);
        }
    }
    pthread_mutex_unlock(&ipc->mu);

    st->is_quick_ask = false;
    snprintf(st->active_id, sizeof(st->active_id), "%s", id);
    snprintf(st->active_title, sizeof(st->active_title), "%s", (ttl.data && ttl.data[0]) ? ttl.data : id);
    pr_buf_free(&ttl);
    free(buf);
    return true;
}

bool pr_sessions_fork_active(PrSessionStore *st, PrIpc *ipc, char *out_new_id, size_t id_cap) {
    if (!st || !ipc) return false;
    char prev_id[48], prev_title[96];
    bool prev_quick = st->is_quick_ask;
    snprintf(prev_id, sizeof(prev_id), "%s", st->active_id);
    snprintf(prev_title, sizeof(prev_title), "%s", st->active_title);

    char old_ckpt[1024] = {0};
    if (!st->is_quick_ask && st->active_id[0]) {
        pr_sessions_ckpt_path(st, st->active_id, old_ckpt, sizeof(old_ckpt));
    }
    char fork_title[96];
    snprintf(fork_title, sizeof(fork_title), "%.80s (fork)", st->active_title[0] ? st->active_title : "Thread");
    pr_sessions_new_thread(st, fork_title);

    char new_ckpt[1024] = {0};
    if (!pr_sessions_save_active(st, ipc, new_ckpt, sizeof(new_ckpt))) {
        st->is_quick_ask = prev_quick;
        snprintf(st->active_id, sizeof(st->active_id), "%s", prev_id);
        snprintf(st->active_title, sizeof(st->active_title), "%s", prev_title);
        return false;
    }
    if (old_ckpt[0] && access(old_ckpt, R_OK) == 0 && new_ckpt[0]) {
        if (!pr_fs_copy_file_atomic(old_ckpt, new_ckpt, true)) {
            char new_jpath[1024];
            sess_json_path(st, st->active_id, new_jpath, sizeof(new_jpath));
            unlink(new_jpath);
            st->is_quick_ask = prev_quick;
            snprintf(st->active_id, sizeof(st->active_id), "%s", prev_id);
            snprintf(st->active_title, sizeof(st->active_title), "%s", prev_title);
            pr_sessions_refresh(st);
            return false;
        }
    }
    if (out_new_id && id_cap > 0) snprintf(out_new_id, id_cap, "%s", st->active_id);
    pr_sessions_refresh(st);
    return true;
}

bool pr_sessions_delete(PrSessionStore *st, const char *id) {
    if (!st || !id || !id[0]) return false;
    char jpath[1024], ckpt[1024];
    sess_json_path(st, id, jpath, sizeof(jpath));
    pr_sessions_ckpt_path(st, id, ckpt, sizeof(ckpt));
    bool ok = (unlink(jpath) == 0);
    (void)unlink(ckpt);
    if (strcmp(st->active_id, id) == 0) {
        st->active_id[0] = '\0';
        st->active_title[0] = '\0';
    }
    pr_sessions_refresh(st);
    return ok;
}
