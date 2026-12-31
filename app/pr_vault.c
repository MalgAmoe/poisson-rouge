// Poisson Rouge — Vault Registry & Fast [[Wiki-Link]] / Backlinks Index

#include "pr_vault.h"
#include "pr_fs.h"
#include "pr_tools.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void ensure_dir_p(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    while (len > 1 && tmp[len - 1] == '/') tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0755);
}

void pr_vault_get_app_data_dir(char *out, size_t cap) {
    if (!out || cap == 0) return;
    const char *env = getenv("PR_APP_DATA_DIR");
    if (env && env[0]) {
        snprintf(out, cap, "%s", env);
    } else {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            snprintf(out, cap, "%s/Library/Application Support/poisson-rouge", home);
        } else {
            snprintf(out, cap, "/tmp/poisson-rouge-data");
        }
    }
    ensure_dir_p(out);
}

void pr_vault_workspace_dirs(const char *workspace_real, char *out_base, size_t base_cap,
                             char *out_sessions, size_t sess_cap, char *out_kv, size_t kv_cap) {
    char app_dir[512];
    pr_vault_get_app_data_dir(app_dir, sizeof(app_dir));

    char real_buf[1024];
    const char *ws = workspace_real ? workspace_real : ".";
    if (realpath(ws, real_buf)) ws = real_buf;

    char hex[65];
    pr_sha256_hex(ws, strlen(ws), hex);
    char h12[13];
    memcpy(h12, hex, 12);
    h12[12] = '\0';

    char base[768], sess[900], kv[900];
    snprintf(base, sizeof(base), "%s/workspaces/%s", app_dir, h12);
    snprintf(sess, sizeof(sess), "%s/sessions", base);
    snprintf(kv,   sizeof(kv),   "%s/kv", base);
    ensure_dir_p(sess);
    ensure_dir_p(kv);

    if (out_base && base_cap > 0)     snprintf(out_base, base_cap, "%s", base);
    if (out_sessions && sess_cap > 0) snprintf(out_sessions, sess_cap, "%s", sess);
    if (out_kv && kv_cap > 0)         snprintf(out_kv, kv_cap, "%s", kv);
}

/* ---------- Vault Registry (config.json) ---------- */

void pr_vault_config_load(PrVaultConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->context_size = 65536u;
    pr_vault_get_app_data_dir(cfg->app_data_dir, sizeof(cfg->app_data_dir));

    char cpath[640];
    snprintf(cpath, sizeof(cpath), "%s/config.json", cfg->app_data_dir);
    FILE *f = fopen(cpath, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 256 * 1024) { fclose(f); return; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);

    PrBuf lv = {0};
    if (pr_json_get_str(buf, "last_vault", &lv) && lv.data) {
        snprintf(cfg->last_vault, sizeof(cfg->last_vault), "%s", lv.data);
    }
    pr_buf_free(&lv);

    int ctx_v = 0;
    if (pr_json_get_int(buf, "context_size", &ctx_v) && ctx_v >= 4096 && ctx_v <= 131072) {
        cfg->context_size = (uint32_t)ctx_v;
    }

    /* Parse "vaults":[ {...}, ... ] array cleanly */
    const char *vp = pr_json_find_key(buf, "vaults");
    if (vp && *vp == '[') {
        vp++;
        while (*vp && *vp != ']' && cfg->n_vaults < PR_MAX_VAULTS) {
            while (*vp && *vp != '{' && *vp != ']') vp++;
            if (*vp != '{') break;
            const char *obj_s = vp;
            int depth = 0;
            bool in_str = false;
            while (*vp) {
                if (*vp == '"' && (vp == obj_s || vp[-1] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (*vp == '{') depth++;
                    else if (*vp == '}') { depth--; if (depth == 0) { vp++; break; } }
                }
                vp++;
            }
            size_t olen = (size_t)(vp - obj_s);
            char *obj = malloc(olen + 1);
            if (!obj) break;
            memcpy(obj, obj_s, olen);
            obj[olen] = '\0';

            PrBuf nm = {0}, pt = {0};
            int ts = 0;
            if (pr_json_get_str(obj, "path", &pt) && pt.data && pt.data[0]) {
                PrVaultEntry *ve = &cfg->vaults[cfg->n_vaults++];
                memset(ve, 0, sizeof(*ve));
                snprintf(ve->path, sizeof(ve->path), "%s", pt.data);
                if (pr_json_get_str(obj, "name", &nm) && nm.data && nm.data[0]) {
                    snprintf(ve->name, sizeof(ve->name), "%s", nm.data);
                } else {
                    const char *bn = strrchr(pt.data, '/');
                    snprintf(ve->name, sizeof(ve->name), "%s", bn ? bn + 1 : pt.data);
                }
                if (pr_json_get_int(obj, "last_opened", &ts)) ve->last_opened = (int64_t)ts;
            }
            pr_buf_free(&nm);
            pr_buf_free(&pt);
            free(obj);
        }
    }
    free(buf);
}

bool pr_vault_config_save(const PrVaultConfig *cfg) {
    if (!cfg || !cfg->app_data_dir[0]) return false;
    ensure_dir_p(cfg->app_data_dir);

    PrBuf sb = {0};
    pr_buf_puts(&sb, "{\n  \"last_vault\": ");
    pr_buf_json_str(&sb, cfg->last_vault, strlen(cfg->last_vault));
    pr_buf_printf(&sb, ",\n  \"context_size\": %u,\n  \"vaults\": [\n",
                  cfg->context_size ? cfg->context_size : 65536u);
    for (int i = 0; i < cfg->n_vaults; i++) {
        const PrVaultEntry *ve = &cfg->vaults[i];
        pr_buf_puts(&sb, "    {\"name\": ");
        pr_buf_json_str(&sb, ve->name, strlen(ve->name));
        pr_buf_puts(&sb, ", \"path\": ");
        pr_buf_json_str(&sb, ve->path, strlen(ve->path));
        pr_buf_printf(&sb, ", \"last_opened\": %lld}%s\n",
                      (long long)ve->last_opened, (i + 1 < cfg->n_vaults) ? "," : "");
    }
    pr_buf_puts(&sb, "  ]\n}\n");

    char cpath[640];
    snprintf(cpath, sizeof(cpath), "%s/config.json", cfg->app_data_dir);
    bool ok = (pr_fs_write_atomic(cpath, sb.data, sb.len, true, NULL, NULL) == PR_WRITE_OK);
    pr_buf_free(&sb);
    return ok;
}

bool pr_vault_register(PrVaultConfig *cfg, const char *abs_path) {
    if (!cfg || !abs_path || !abs_path[0]) return false;
    char real_buf[1024];
    const char *canon = realpath(abs_path, real_buf) ? real_buf : abs_path;

    snprintf(cfg->last_vault, sizeof(cfg->last_vault), "%s", canon);
    int64_t now_s = (int64_t)time(NULL);

    /* Find existing entry and move it to index 0 (MRU order) */
    int found = -1;
    for (int i = 0; i < cfg->n_vaults; i++) {
        if (strcmp(cfg->vaults[i].path, canon) == 0) { found = i; break; }
    }
    if (found >= 0) {
        PrVaultEntry e = cfg->vaults[found];
        e.last_opened = now_s;
        if (found > 0) memmove(&cfg->vaults[1], &cfg->vaults[0], (size_t)found * sizeof(PrVaultEntry));
        cfg->vaults[0] = e;
    } else {
        int move_n = (cfg->n_vaults < PR_MAX_VAULTS) ? cfg->n_vaults : (PR_MAX_VAULTS - 1);
        if (move_n > 0) memmove(&cfg->vaults[1], &cfg->vaults[0], (size_t)move_n * sizeof(PrVaultEntry));
        if (cfg->n_vaults < PR_MAX_VAULTS) cfg->n_vaults++;
        PrVaultEntry *e = &cfg->vaults[0];
        memset(e, 0, sizeof(*e));
        const char *bn = strrchr(canon, '/');
        snprintf(e->name, sizeof(e->name), "%s", (bn && bn[1]) ? (bn + 1) : canon);
        snprintf(e->path, sizeof(e->path), "%s", canon);
        e->last_opened = now_s;
    }
    if (!pr_vault_config_save(cfg)) {
        fprintf(stderr, "[pr_vault] failed to save vault config: %s\n", strerror(errno));
        return false;
    }
    return true;
}

bool pr_vault_create_new(PrVaultConfig *cfg, const char *dir_path, bool write_starter_note) {
    if (!dir_path || !dir_path[0]) return false;
    ensure_dir_p(dir_path);
    struct stat st;
    if (stat(dir_path, &st) != 0 || !S_ISDIR(st.st_mode)) return false;

    if (write_starter_note) {
        char wp[1200];
        snprintf(wp, sizeof(wp), "%s/Home.md", dir_path);
        if (access(wp, F_OK) != 0) {
            const char *bn = strrchr(dir_path, '/');
            const char *vname = (bn && bn[1]) ? (bn + 1) : "Vault";
            char starter[1024];
            int sl = snprintf(starter, sizeof(starter),
                              "# %s\n\n"
                              "Welcome to your local Markdown vault.\n\n"
                              "- Link notes with `[[Wiki Links]]` or `[[Note#L10-L20|label]]` (hover to Quick-Peek, click to jump).\n"
                              "- Press `Cmd+P` to jump between notes, `Cmd+S` to save, `Cmd+E` to toggle Edit/Split/Preview.\n"
                              "- Click **Wake Nano** in the top bar whenever you want local 95B AI help organizing or researching.\n",
                              vname);
            if (sl <= 0 || (size_t)sl >= sizeof(starter) ||
                pr_fs_write_atomic(wp, starter, (size_t)sl, false, NULL, NULL) != PR_WRITE_OK) {
                return false;
            }
        }
    }
    if (cfg && !pr_vault_register(cfg, dir_path)) return false;
    return true;
}

/* ---------- Fast [[Wiki-Link]] & Backlinks Index ---------- */

static void vault_note_free(PrVaultNote *n) {
    free(n->links);
    memset(n, 0, sizeof(*n));
}

void pr_vault_index_init(PrVaultIndex *idx) {
    memset(idx, 0, sizeof(*idx));
    idx->dirty = true;
}

void pr_vault_index_free(PrVaultIndex *idx) {
    if (!idx) return;
    for (int i = 0; i < idx->n_notes; i++) vault_note_free(&idx->notes[i]);
    free(idx->notes);
    memset(idx, 0, sizeof(*idx));
}

static bool is_md_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return false;
    return strcasecmp(dot, ".md") == 0 || strcasecmp(dot, ".markdown") == 0;
}

static void extract_stem(const char *rel, char *out, size_t cap) {
    const char *bn = strrchr(rel, '/');
    bn = bn ? (bn + 1) : rel;
    const char *dot = strrchr(bn, '.');
    size_t len = dot ? (size_t)(dot - bn) : strlen(bn);
    if (len >= cap) len = cap - 1;
    memcpy(out, bn, len);
    out[len] = '\0';
}

static void note_add_link(PrVaultNote *note, const char *target, size_t tlen,
                          int line, const char *line_s, size_t line_len) {
    if (note->n_links >= PR_MAX_NOTE_LINKS || tlen == 0) return;
    if (note->n_links >= note->cap_links) {
        int ncap = note->cap_links ? note->cap_links * 2 : 8;
        PrWikiLink *nl = realloc(note->links, (size_t)ncap * sizeof(PrWikiLink));
        if (!nl) return;
        note->links = nl;
        note->cap_links = ncap;
    }
    PrWikiLink *wl = &note->links[note->n_links++];
    memset(wl, 0, sizeof(*wl));

    /* Trim leading/trailing whitespace and strip |alias or #heading */
    while (tlen > 0 && isspace((unsigned char)*target)) { target++; tlen--; }
    for (size_t i = 0; i < tlen; i++) {
        if (target[i] == '|' || target[i] == '#') { tlen = i; break; }
    }
    while (tlen > 0 && isspace((unsigned char)target[tlen - 1])) tlen--;
    if (tlen == 0) { note->n_links--; return; }
    /* Strip optional trailing .md */
    if (tlen > 3 && strncasecmp(target + tlen - 3, ".md", 3) == 0) tlen -= 3;
    if (tlen >= sizeof(wl->target)) tlen = sizeof(wl->target) - 1;
    memcpy(wl->target, target, tlen);
    wl->target[tlen] = '\0';
    wl->line = line;

    /* Store trimmed context snippet */
    while (line_len > 0 && isspace((unsigned char)*line_s)) { line_s++; line_len--; }
    if (line_len >= sizeof(wl->snippet)) line_len = sizeof(wl->snippet) - 1;
    memcpy(wl->snippet, line_s, line_len);
    wl->snippet[line_len] = '\0';
}

static void parse_markdown_note(const char *abs_path, PrVaultNote *note) {
    FILE *f = fopen(abs_path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 512 * 1024) { fclose(f); return; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);

    bool in_fence = false;
    bool got_title = false;
    int line_no = 1;
    const char *p = buf;
    const char *end = buf + nr;

    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        while (ll > 0 && p[ll - 1] == '\r') ll--;

        if (ll >= 3 && p[0] == '`' && p[1] == '`' && p[2] == '`') {
            in_fence = !in_fence;
        } else if (!in_fence) {
            if (!got_title && ll >= 2 && p[0] == '#' && p[1] == ' ') {
                const char *ts = p + 2;
                size_t tl = ll - 2;
                while (tl > 0 && isspace((unsigned char)*ts)) { ts++; tl--; }
                if (tl > 0) {
                    if (tl >= sizeof(note->title)) tl = sizeof(note->title) - 1;
                    memcpy(note->title, ts, tl);
                    note->title[tl] = '\0';
                    got_title = true;
                }
            }
            /* Scan [[wiki-links]] on this line */
            const char *q = p;
            const char *lend = p + ll;
            while (q + 4 <= lend) {
                if (q[0] == '[' && q[1] == '[') {
                    const char *close = q + 2;
                    while (close + 1 < lend && !(close[0] == ']' && close[1] == ']')) close++;
                    if (close + 1 < lend && close[0] == ']' && close[1] == ']') {
                        note_add_link(note, q + 2, (size_t)(close - (q + 2)), line_no, p, ll);
                        q = close + 2;
                        continue;
                    }
                }
                q++;
            }
        }
        line_no++;
        if (!nl) break;
        p = nl + 1;
    }
    free(buf);
}

static void walk_vault_md(PrVaultIndex *idx, const char *rel, int depth) {
    if (depth > 8 || idx->n_notes >= PR_MAX_VAULT_NOTES) return;
    char dirp[1200];
    if (rel[0]) snprintf(dirp, sizeof(dirp), "%s/%s", idx->vault_root, rel);
    else        snprintf(dirp, sizeof(dirp), "%s", idx->vault_root);

    DIR *d = opendir(dirp);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && idx->n_notes < PR_MAX_VAULT_NOTES) {
        if (de->d_name[0] == '.') continue;
        if (strcmp(de->d_name, "build") == 0 || strcmp(de->d_name, "weights") == 0 ||
            strcmp(de->d_name, "node_modules") == 0) continue;

        char sub_rel[256];
        if (rel[0]) snprintf(sub_rel, sizeof(sub_rel), "%s/%s", rel, de->d_name);
        else        snprintf(sub_rel, sizeof(sub_rel), "%s", de->d_name);

        char full[1400];
        snprintf(full, sizeof(full), "%s/%s", idx->vault_root, sub_rel);
        struct stat st;
        if (lstat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_vault_md(idx, sub_rel, depth + 1);
        } else if (S_ISREG(st.st_mode) && is_md_ext(de->d_name)) {
            if (idx->n_notes >= idx->cap_notes) {
                int ncap = idx->cap_notes ? idx->cap_notes * 2 : 64;
                PrVaultNote *nn = realloc(idx->notes, (size_t)ncap * sizeof(PrVaultNote));
                if (!nn) break;
                idx->notes = nn;
                idx->cap_notes = ncap;
            }
            PrVaultNote *note = &idx->notes[idx->n_notes++];
            memset(note, 0, sizeof(*note));
            snprintf(note->rel_path, sizeof(note->rel_path), "%s", sub_rel);
            extract_stem(sub_rel, note->stem, sizeof(note->stem));
            snprintf(note->title, sizeof(note->title), "%s", note->stem);
            note->mtime = st.st_mtime;
            parse_markdown_note(full, note);
        }
    }
    closedir(d);
}

static int cmp_vault_notes(const void *a, const void *b) {
    return strcasecmp(((const PrVaultNote *)a)->rel_path, ((const PrVaultNote *)b)->rel_path);
}

void pr_vault_index_rebuild(PrVaultIndex *idx, const char *vault_root) {
    if (!idx || !vault_root || !vault_root[0]) return;
    for (int i = 0; i < idx->n_notes; i++) vault_note_free(&idx->notes[i]);
    idx->n_notes = 0;
    snprintf(idx->vault_root, sizeof(idx->vault_root), "%s", vault_root);
    walk_vault_md(idx, "", 0);
    if (idx->n_notes > 1) {
        qsort(idx->notes, (size_t)idx->n_notes, sizeof(PrVaultNote), cmp_vault_notes);
    }
    idx->dirty = false;
}

static bool link_matches_note(const char *link_target, const char *rel_path, const char *stem) {
    if (!link_target[0]) return false;
    if (strcasecmp(link_target, stem) == 0) return true;
    /* Compare against rel_path without .md extension */
    char rel_noext[256];
    snprintf(rel_noext, sizeof(rel_noext), "%s", rel_path);
    char *dot = strrchr(rel_noext, '.');
    if (dot && (strcasecmp(dot, ".md") == 0 || strcasecmp(dot, ".markdown") == 0)) *dot = '\0';
    return strcasecmp(link_target, rel_noext) == 0 || strcasecmp(link_target, rel_path) == 0;
}

int pr_vault_get_backlinks(const PrVaultIndex *idx, const char *target_rel,
                           PrBacklink *out, int max_out) {
    if (!idx || !target_rel || !target_rel[0] || !out || max_out <= 0) return 0;
    char target_stem[128];
    extract_stem(target_rel, target_stem, sizeof(target_stem));
    int count = 0;
    for (int i = 0; i < idx->n_notes && count < max_out; i++) {
        const PrVaultNote *src = &idx->notes[i];
        if (strcasecmp(src->rel_path, target_rel) == 0) continue;
        for (int j = 0; j < src->n_links && count < max_out; j++) {
            if (link_matches_note(src->links[j].target, target_rel, target_stem)) {
                PrBacklink *bl = &out[count++];
                snprintf(bl->source_rel,   sizeof(bl->source_rel),   "%s", src->rel_path);
                snprintf(bl->source_title, sizeof(bl->source_title), "%s", src->title);
                bl->line = src->links[j].line;
                snprintf(bl->snippet,      sizeof(bl->snippet),      "%s", src->links[j].snippet);
            }
        }
    }
    return count;
}

bool pr_vault_resolve_wikilink(const PrVaultIndex *idx, const char *link_target,
                               char *out_rel, size_t out_cap) {
    if (!link_target || !link_target[0] || !out_rel || out_cap == 0) return false;
    char clean[160];
    snprintf(clean, sizeof(clean), "%s", link_target);
    char *pipe = strchr(clean, '|'); if (pipe) *pipe = '\0';
    char *hash = strchr(clean, '#'); if (hash) *hash = '\0';
    size_t n = strlen(clean);
    while (n > 0 && isspace((unsigned char)clean[n - 1])) clean[--n] = '\0';
    if (n > 3 && strcasecmp(clean + n - 3, ".md") == 0) { clean[n - 3] = '\0'; n -= 3; }

    if (idx) {
        for (int i = 0; i < idx->n_notes; i++) {
            if (link_matches_note(clean, idx->notes[i].rel_path, idx->notes[i].stem)) {
                snprintf(out_rel, out_cap, "%s", idx->notes[i].rel_path);
                return true;
            }
        }
    }
    snprintf(out_rel, out_cap, "%s.md", clean);
    return false;
}

bool pr_vault_create_note(const char *vault_root, const char *rel_or_name,
                          const char *initial_body, char *out_abs, size_t abs_cap,
                          char *out_rel, size_t rel_cap) {
    if (!vault_root || !rel_or_name || !rel_or_name[0]) return false;
    if (rel_or_name[0] == '/' || strstr(rel_or_name, "..") != NULL) return false;

    char rel[256];
    if (is_md_ext(rel_or_name)) snprintf(rel, sizeof(rel), "%s", rel_or_name);
    else                        snprintf(rel, sizeof(rel), "%s.md", rel_or_name);

    char abs_p[1280];
    snprintf(abs_p, sizeof(abs_p), "%s/%s", vault_root, rel);

    /* Ensure parent subdirectories exist */
    char *slash = strrchr(abs_p, '/');
    if (slash) {
        *slash = '\0';
        ensure_dir_p(abs_p);
        *slash = '/';
    }

    if (access(abs_p, F_OK) != 0) {
        if (initial_body && initial_body[0]) {
            if (pr_fs_write_atomic(abs_p, initial_body, strlen(initial_body), false, NULL, NULL) != PR_WRITE_OK) {
                return false;
            }
        } else {
            char stem[128], hdr[160];
            extract_stem(rel, stem, sizeof(stem));
            int hl = snprintf(hdr, sizeof(hdr), "# %s\n\n", stem);
            if (hl <= 0 || (size_t)hl >= sizeof(hdr) ||
                pr_fs_write_atomic(abs_p, hdr, (size_t)hl, false, NULL, NULL) != PR_WRITE_OK) {
                return false;
            }
        }
    }

    if (out_abs && abs_cap > 0) snprintf(out_abs, abs_cap, "%s", abs_p);
    if (out_rel && rel_cap > 0) snprintf(out_rel, rel_cap, "%s", rel);
    return true;
}

static bool vault_normalize_rel(const char *in, char *out, size_t cap) {
    if (!in || !out || cap < 2) return false;
    while (*in == '/' || isspace((unsigned char)*in)) in++;
    size_t len = strlen(in);
    while (len > 0 && (in[len - 1] == '/' || isspace((unsigned char)in[len - 1]))) len--;
    if (len == 0 || len >= cap) return false;
    memcpy(out, in, len);
    out[len] = '\0';
    /* Reject path traversal ("..") or NUL/control characters */
    const char *p = out;
    while (*p) {
        const char *sl = strchr(p, '/');
        size_t cl = sl ? (size_t)(sl - p) : strlen(p);
        if (cl == 0 || (cl == 1 && p[0] == '.') || (cl == 2 && p[0] == '.' && p[1] == '.')) return false;
        if (!sl) break;
        p = sl + 1;
    }
    return true;
}

bool pr_vault_create_folder(const char *vault_root, const char *rel_path,
                            char *out_abs, size_t abs_cap,
                            char *out_rel, size_t rel_cap) {
    if (!vault_root || !vault_root[0]) return false;
    char rel[512];
    if (!vault_normalize_rel(rel_path, rel, sizeof(rel))) return false;
    char abs_p[1280];
    snprintf(abs_p, sizeof(abs_p), "%s/%s", vault_root, rel);
    ensure_dir_p(abs_p);
    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    if (out_abs && abs_cap > 0) snprintf(out_abs, abs_cap, "%s", abs_p);
    if (out_rel && rel_cap > 0) snprintf(out_rel, rel_cap, "%s", rel);
    return true;
}

bool pr_vault_move_path(const char *vault_root, const char *src_rel, const char *dst_rel,
                        char *err_buf, size_t err_cap) {
    if (!vault_root || !vault_root[0]) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Invalid vault root");
        return false;
    }
    char srel[512], drel[512];
    if (!vault_normalize_rel(src_rel, srel, sizeof(srel)) ||
        !vault_normalize_rel(dst_rel, drel, sizeof(drel))) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Invalid path");
        return false;
    }
    if (strcmp(srel, drel) == 0) return true;

    size_t slen = strlen(srel);
    if (strncmp(drel, srel, slen) == 0 && drel[slen] == '/') {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Cannot move a folder into itself");
        return false;
    }

    char src_abs[1280], dst_abs[1280];
    snprintf(src_abs, sizeof(src_abs), "%s/%s", vault_root, srel);
    snprintf(dst_abs, sizeof(dst_abs), "%s/%s", vault_root, drel);

    struct stat sst;
    if (lstat(src_abs, &sst) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Source not found");
        return false;
    }
    /* Allow case-only rename on case-insensitive APFS, otherwise refuse to overwrite existing target */
    bool case_only = (strcasecmp(srel, drel) == 0);
    if (!case_only && access(dst_abs, F_OK) == 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Target already exists");
        return false;
    }

    char *slash = strrchr(dst_abs, '/');
    if (slash) {
        *slash = '\0';
        ensure_dir_p(dst_abs);
        *slash = '/';
    }
    if (rename(src_abs, dst_abs) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Rename failed");
        return false;
    }
    return true;
}

bool pr_vault_move_into_dir(const char *vault_root, const char *src_rel, const char *dst_dir_rel,
                            char *out_new_rel, size_t new_rel_cap,
                            char *err_buf, size_t err_cap) {
    char srel[512];
    if (!vault_normalize_rel(src_rel, srel, sizeof(srel))) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Invalid source path");
        return false;
    }
    const char *base = strrchr(srel, '/');
    base = base ? (base + 1) : srel;

    char drel[512];
    if (dst_dir_rel && dst_dir_rel[0]) {
        char norm_dir[512];
        if (!vault_normalize_rel(dst_dir_rel, norm_dir, sizeof(norm_dir))) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "Invalid destination folder");
            return false;
        }
        snprintf(drel, sizeof(drel), "%s/%s", norm_dir, base);
    } else {
        snprintf(drel, sizeof(drel), "%s", base);
    }

    if (!pr_vault_move_path(vault_root, srel, drel, err_buf, err_cap)) return false;
    if (out_new_rel && new_rel_cap > 0) snprintf(out_new_rel, new_rel_cap, "%s", drel);
    return true;
}
