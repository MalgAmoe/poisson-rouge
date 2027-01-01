// Poisson Rouge — Native RAD-Style Workbench Core (importable by both GUI & headless inspect_ui)

#include "pr_app.h"
#include "pr_fs.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *VIEW_LABELS[VIEW_COUNT] = {
    "Files",
    "Search",
    "Sessions",
    "Memory",
    "Editor",
    "Conversation",
    "Telemetry",
    "Trace",
    "KV & Context",
};

/* ---------- Workspace Collapsible Tree Scanning ---------- */

/* Makes room for one more item. Returns false when out of memory; the list stays as it was. */
static bool grow(void **items, int *cap, int n, size_t item_size) {
    if (n < *cap) return true;
    int ncap = *cap ? *cap * 2 : 64;
    void *p = realloc(*items, (size_t)ncap * item_size);
    if (!p) return false;
    *items = p;
    *cap = ncap;
    return true;
}

static bool app_is_dir_expanded(const PrApp *app, const char *rel) {
    if (!rel || !rel[0]) return false;
    uint64_t h = pr_ui_hash(rel);
    for (int i = 0; i < app->n_expanded_dirs; i++) {
        if (app->expanded_dirs[i] == h) return true;
    }
    return false;
}

static void app_set_dir_expanded(PrApp *app, const char *rel, bool expanded) {
    if (!rel || !rel[0]) return;
    uint64_t h = pr_ui_hash(rel);
    int idx = -1;
    for (int i = 0; i < app->n_expanded_dirs; i++) {
        if (app->expanded_dirs[i] == h) { idx = i; break; }
    }
    if (expanded) {
        if (idx >= 0) return;
        if (!grow((void **)&app->expanded_dirs, &app->cap_expanded_dirs, app->n_expanded_dirs, sizeof(uint64_t))) return;
        app->expanded_dirs[app->n_expanded_dirs++] = h;
    } else if (idx >= 0) {
        memmove(&app->expanded_dirs[idx], &app->expanded_dirs[idx + 1],
                (size_t)(app->n_expanded_dirs - idx - 1) * sizeof(uint64_t));
        app->n_expanded_dirs--;
    }
}

static void app_expand_ancestors(PrApp *app, const char *rel) {
    if (!rel || !rel[0]) return;
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", rel);
    for (char *p = tmp; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            app_set_dir_expanded(app, tmp, true);
            *p = '/';
        }
    }
}

static int cmp_dir_entries(const void *a, const void *b) {
    const PrDirEntry *ea = (const PrDirEntry *)a;
    const PrDirEntry *eb = (const PrDirEntry *)b;
    if (ea->is_dir != eb->is_dir) return ea->is_dir ? -1 : 1;
    return strcasecmp(ea->name, eb->name);
}

static void scan_dir_tree(PrApp *app, const char *rel_prefix, int depth) {
    char dir[1280];
    snprintf(dir, sizeof(dir), "%s%s%s", app->workspace_root, rel_prefix[0] ? "/" : "", rel_prefix);
    DIR *d = opendir(dir);
    if (!d) return;

    PrDirEntry *local = NULL;
    int n_loc = 0, cap_loc = 0;
    struct dirent *de = NULL;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (strcmp(de->d_name, ".DS_Store") == 0 || strcmp(de->d_name, ".git") == 0) continue;
        struct stat st;
        if (fstatat(dirfd(d), de->d_name, &st, 0) != 0) continue;
        if (!grow((void **)&local, &cap_loc, n_loc, sizeof(PrDirEntry))) break;
        PrDirEntry *e = &local[n_loc];
        memset(e, 0, sizeof(*e));
        snprintf(e->name, sizeof(e->name), "%s", de->d_name);
        int rl = snprintf(e->rel, sizeof(e->rel), "%s%s%s", rel_prefix, rel_prefix[0] ? "/" : "", de->d_name);
        if (rl < 0 || (size_t)rl >= sizeof(e->rel)) continue; /* a cut path would name another file */
        e->is_dir = S_ISDIR(st.st_mode);
        e->expanded = e->is_dir ? app_is_dir_expanded(app, e->rel) : false;
        e->depth = depth;
        e->size = (size_t)st.st_size;
        n_loc++;
    }
    closedir(d);

    if (n_loc > 1) qsort(local, (size_t)n_loc, sizeof(PrDirEntry), cmp_dir_entries);

    for (int i = 0; i < n_loc; i++) {
        if (!grow((void **)&app->entries, &app->cap_entries, app->n_entries, sizeof(PrDirEntry))) break;
        app->entries[app->n_entries++] = local[i];
        if (local[i].expanded) scan_dir_tree(app, local[i].rel, depth + 1);
    }
    free(local);
}

void pr_app_refresh_dir(PrApp *app) {
    app->n_entries = 0;
    scan_dir_tree(app, "", 0);
}

void pr_app_refresh_memories(PrApp *app) {
    app->n_memories = 0;
    /* Scan current workspace's durable AppData memories directory */
    const char *mdir = app->ipc.tools.memories_dir;
    if (!mdir[0]) return;
    strncpy(app->memories_dir, mdir, sizeof(app->memories_dir) - 1);
    DIR *md = opendir(mdir);
    if (!md) return;
    struct dirent *mf = NULL;
    while ((mf = readdir(md)) != NULL) {
        if (mf->d_name[0] == '.') continue;
        char fp[800];
        snprintf(fp, sizeof(fp), "%s/%s", mdir, mf->d_name);
        struct stat st;
        if (stat(fp, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (!grow((void **)&app->memories, &app->cap_memories, app->n_memories, sizeof(PrDirEntry))) break;
        PrDirEntry *e = &app->memories[app->n_memories++];
        memset(e, 0, sizeof(*e));
        snprintf(e->name, sizeof(e->name), "%s", mf->d_name);
        e->is_dir = false;
        e->size = (size_t)st.st_size;
    }
    closedir(md);
    if (app->n_memories > 1) qsort(app->memories, (size_t)app->n_memories, sizeof(PrDirEntry), cmp_dir_entries);
}

static void app_free_proj_index(PrApp *app) {
    for (int i = 0; i < app->n_proj_files; i++) free(app->proj_files[i]);
    for (int i = 0; i < app->n_proj_dirs; i++) free(app->proj_dirs[i]);
    free(app->proj_files);
    free(app->proj_dirs);
    app->proj_files = app->proj_dirs = NULL;
    app->n_proj_files = app->cap_proj_files = 0;
    app->n_proj_dirs = app->cap_proj_dirs = 0;
}

static void add_path(char ***list, int *n, int *cap, const char *path) {
    if (!grow((void **)list, cap, *n, sizeof(char *))) return;
    char *copy = strdup(path);
    if (copy) (*list)[(*n)++] = copy;
}

static void walk_proj_files(PrApp *app, const char *abs_dir, const char *rel_prefix) {
    DIR *d = opendir(abs_dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.' && (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0 ||
            strcmp(de->d_name, ".git") == 0 || strcmp(de->d_name, ".DS_Store") == 0)) continue;
        if (strcmp(de->d_name, "build") == 0 || strcmp(de->d_name, "node_modules") == 0 ||
            strcmp(de->d_name, "__pycache__") == 0) continue;
        char child_abs[1600], child_rel[512];
        int rl = snprintf(child_rel, sizeof(child_rel), "%s%s%s", rel_prefix, rel_prefix[0] ? "/" : "", de->d_name);
        if (rl < 0 || (size_t)rl >= sizeof(child_rel)) continue; /* a cut path would name another file */
        snprintf(child_abs, sizeof(child_abs), "%s/%s", app->workspace_root, child_rel);
        struct stat st;
        if (lstat(child_abs, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            add_path(&app->proj_dirs, &app->n_proj_dirs, &app->cap_proj_dirs, child_rel);
            walk_proj_files(app, child_abs, child_rel);
        } else if (S_ISREG(st.st_mode)) {
            add_path(&app->proj_files, &app->n_proj_files, &app->cap_proj_files, child_rel);
        }
    }
    closedir(d);
}

static int cmp_cstr_ci(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcasecmp(sa, sb);
}

static void app_ensure_proj_index(PrApp *app) {
    if (!app->proj_index_dirty) return;
    app_free_proj_index(app);
    walk_proj_files(app, app->workspace_root, "");
    if (app->n_proj_dirs > 1) qsort(app->proj_dirs, (size_t)app->n_proj_dirs, sizeof(char *), cmp_cstr_ci);
    app->proj_index_dirty = false;
}

static void app_clear_search(PrApp *app) {
    free(app->search_hits);
    app->search_hits = NULL;
    app->n_search_hits = 0;
    app->search_more = false;
    app->search_ran = false;
}

void pr_app_run_search(PrApp *app, const char *query) {
    app_clear_search(app);
    app->search_ran = true;
    if (!query || !query[0]) return;
    app->n_search_hits = pr_tools_search(&app->ipc.tools, query, &app->search_hits, &app->search_more);
}

static bool has_ext_ci(const char *path, const char *ext) {
    size_t pl = strlen(path), el = strlen(ext);
    return (pl > el && strcasecmp(path + pl - el, ext) == 0);
}

static bool is_image_or_pdf_path(const char *path) {
    return has_ext_ci(path, ".png") || has_ext_ci(path, ".jpg") || has_ext_ci(path, ".jpeg") ||
           has_ext_ci(path, ".webp") || has_ext_ci(path, ".heic") || has_ext_ci(path, ".gif") ||
           has_ext_ci(path, ".bmp") || has_ext_ci(path, ".tiff") || has_ext_ci(path, ".pdf");
}

static void app_load_viewer_pdf_page(PrApp *app, int page) {
    pr_plat_free_image(app->viewer_img);
    app->viewer_img = NULL;
    app->viewer_img = pr_plat_load_image(app->plat, app->viewer_abs_path, page,
                                         &app->viewer_img_w, &app->viewer_img_h, &app->viewer_pdf_total);
    if (page < 1) page = 1;
    if (app->viewer_pdf_total > 0 && page > app->viewer_pdf_total) page = app->viewer_pdf_total;
    app->viewer_pdf_page = page;
}

static void app_load_git_diff(PrApp *app) {
    pr_str_clear(&app->viewer_diff_text);
    if (!app->viewer_title[0] || !app->workspace_root[0]) return;
    int pfd[2];
    if (pipe(pfd) != 0) return;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) { dup2(devnull, STDIN_FILENO); close(devnull); }
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        const char *argv[] = { "git", "-C", app->workspace_root, "diff", "HEAD", "--", app->viewer_title, NULL };
        execvp("git", (char *const *)argv);
        _exit(127);
    }
    close(pfd[1]);
    char tmp[4096];
    ssize_t n;
    while ((n = read(pfd[0], tmp, sizeof(tmp))) > 0) {
        if (app->viewer_diff_text.len < 131072) {
            size_t take = (size_t)n;
            if (app->viewer_diff_text.len + take > 131072) take = 131072 - app->viewer_diff_text.len;
            pr_str_append(&app->viewer_diff_text, tmp, take);
        }
    }
    close(pfd[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (app->viewer_diff_text.len >= 131072) {
        const char *cut = "\n[Only the first 128 KB of the changes are shown]";
        pr_str_append(&app->viewer_diff_text, cut, strlen(cut));
    }
    if (app->viewer_diff_text.len == 0) {
        pr_str_append(&app->viewer_diff_text, "(No unstaged/staged changes vs HEAD for this file.)", 50);
    }
}

static void app_build_default_panels(PrApp *app) {
    pr_panel_free(app->root_panel);
    int left_tabs[4]   = { VIEW_FILES, VIEW_SEARCH, VIEW_SESSIONS, VIEW_MEMORY };
    int center_tabs[2] = { VIEW_FILE_VIEWER, VIEW_CONVERSATION };
    int rtop_tabs[2]   = { VIEW_TELEMETRY, VIEW_KV_INSPECTOR };
    int rbot_tabs[1]   = { VIEW_TRACE };

    PrPanel *left_p   = pr_panel_leaf(pr_ui_hash("panel_left"), left_tabs, 4);
    PrPanel *center_p = pr_panel_leaf(pr_ui_hash("panel_center"), center_tabs, 2);
    PrPanel *rtop_p   = pr_panel_leaf(pr_ui_hash("panel_rtop"), rtop_tabs, 2);
    PrPanel *rbot_p   = pr_panel_leaf(pr_ui_hash("panel_rbot"), rbot_tabs, 1);
    PrPanel *right_p  = pr_panel_split(pr_ui_hash("split_right"), PR_SPLIT_Y, 0.46f, rtop_p, rbot_p);
    PrPanel *mid_r    = pr_panel_split(pr_ui_hash("split_mid_r"), PR_SPLIT_X, 0.67f, center_p, right_p);
    app->root_panel   = pr_panel_split(pr_ui_hash("split_root"), PR_SPLIT_X, 0.22f, left_p, mid_r);
    app->left_panel   = left_p;
    app->center_panel = center_p;
    app->hide_left    = false;
    app->hide_right   = true;
}

static bool panel_in_tree(const PrPanel *root, const PrPanel *p) {
    return root && (root == p || panel_in_tree(root->child[0], p) || panel_in_tree(root->child[1], p));
}

/* Panels disappear when tabs are moved: never use focus_panel directly */
static PrPanel *app_focused_panel(PrApp *app) {
    if (!app->focus_panel || !panel_in_tree(app->root_panel, app->focus_panel)) app->focus_panel = app->center_panel;
    return app->focus_panel;
}

/* Puts back the saved panels. Keeps the default ones if the text is damaged. */
static void app_restore_layout(PrApp *app) {
    int hide_left = 0, hide_right = 0, used = 0;
    if (sscanf(app->vault_cfg.layout, "%d %d%n", &hide_left, &hide_right, &used) != 2) return;
    PrPanel *root = pr_panel_read(app->vault_cfg.layout + used, VIEW_COUNT);
    if (!root) return;
    pr_panel_free(app->root_panel);
    app->root_panel   = root;
    app->left_panel   = pr_panel_find_view(root, VIEW_FILES, NULL);
    app->center_panel = pr_panel_find_view(root, VIEW_CONVERSATION, NULL);
    app->hide_left    = hide_left != 0;
    app->hide_right   = hide_right != 0;
}

/* Every frame: save the panels and the open file when they changed */
static void app_keep_layout(PrApp *app) {
    if (app->ui.mouse_down) return; /* still dragging */
    PrVaultConfig *cfg = &app->vault_cfg;
    bool changed = false;

    char layout[sizeof(cfg->layout)];
    snprintf(layout, sizeof(layout), "%d %d ", app->hide_left, app->hide_right);
    if (pr_panel_write(app->root_panel, layout, sizeof(layout)) && strcmp(layout, cfg->layout) != 0) {
        memcpy(cfg->layout, layout, sizeof(layout));
        changed = true;
    }
    size_t rl = strlen(app->workspace_root);
    const char *rel = app->viewer_abs_path + rl + 1;
    if (cfg->n_vaults > 0 && strcmp(cfg->vaults[0].path, app->ipc.tools.workspace_real) == 0 &&
        strncmp(app->viewer_abs_path, app->workspace_root, rl) == 0 && app->viewer_abs_path[rl] == '/' &&
        strlen(rel) < sizeof(cfg->vaults[0].open_file) && strcmp(rel, cfg->vaults[0].open_file) != 0) {
        snprintf(cfg->vaults[0].open_file, sizeof(cfg->vaults[0].open_file), "%s", rel);
        changed = true;
    }
    if (changed && !pr_vault_config_save(cfg)) {
        pr_ipc_notice(&app->ipc, "Warning: could not save the panel layout and the open file");
    }
}

static void app_focus_view(PrApp *app, int view_id) {
    int ti = 0;
    PrPanel *p = pr_panel_find_view(app->root_panel, view_id, &ti);
    if (p) {
        p->active_tab = ti;
        p->collapsed = false;
        if (p != app_focused_panel(app)) app->zoomed = false;
        app->focus_panel = p;
        if (p == app->left_panel) app->hide_left = false;
        if (view_id == VIEW_TELEMETRY || view_id == VIEW_TRACE || view_id == VIEW_KV_INSPECTOR) {
            app->hide_right = false;
        }
    }
}

static void app_sync_active_editor_hint(PrApp *app) {
    if (!app->viewer_abs_path[0]) {
        pr_ipc_set_active_note(&app->ipc, "");
        return;
    }
    size_t mlen = strlen(app->memories_dir);
    if (mlen > 0 && strncmp(app->viewer_abs_path, app->memories_dir, mlen) == 0 &&
        app->viewer_abs_path[mlen] == '/') {
        const char *bn = app->viewer_abs_path + mlen + 1;
        size_t bl = strlen(bn);
        if (bl > 3 && strcasecmp(bn + bl - 3, ".md") == 0) bl -= 3;
        char hint[160];
        snprintf(hint, sizeof(hint), "memory:%.*s", (int)(bl < 120 ? bl : 120), bn);
        pr_ipc_set_active_note(&app->ipc, hint);
    } else {
        pr_ipc_set_active_note(&app->ipc, app->viewer_title);
    }
}

static void load_viewer_file(PrApp *app, const char *abs_path, const char *display_title, int target_line) {
    strncpy(app->viewer_abs_path, abs_path, sizeof(app->viewer_abs_path) - 1);
    strncpy(app->viewer_title, display_title ? display_title : abs_path, sizeof(app->viewer_title) - 1);
    app->viewer_find_open = false;
    pr_str_clear(&app->viewer_diff_text);

    pr_plat_free_image(app->viewer_img);
    app->viewer_img = NULL;
    free(app->viewer_bin);
    app->viewer_bin = NULL;
    app->viewer_bin_len = 0;
    pr_str_clear(&app->viewer_text);

    /* 1. Native Image / PDF page viewer */
    if (is_image_or_pdf_path(abs_path)) {
        app->viewer_zoom = 1.0f;
        app_load_viewer_pdf_page(app, 1);
        if (app->viewer_img) {
            app->viewer_mode = PR_VIEWER_IMAGE;
            app_focus_view(app, VIEW_FILE_VIEWER);
            return;
        }
    }

    FILE *f = fopen(abs_path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) sz = 0;
    size_t cap = (size_t)sz;
    if (cap > 256 * 1024) cap = 256 * 1024;
    uint8_t *raw = malloc(cap + 1);
    if (!raw) { fclose(f); return; }
    size_t got = fread(raw, 1, cap, f);
    raw[got] = 0;
    fclose(f);

    /* 2. Binary file -> RAD Hex Memory Inspector */
    bool is_bin = has_ext_ci(abs_path, ".bin") || has_ext_ci(abs_path, ".prckpt") ||
                  has_ext_ci(abs_path, ".metallib") ||
                  has_ext_ci(abs_path, ".o");
    if (!is_bin) {
        size_t check = got < 4096 ? got : 4096;
        for (size_t i = 0; i < check; i++) {
            if (raw[i] == 0) { is_bin = true; break; }
        }
    }
    if (is_bin) {
        size_t hlen = got < 65536 ? got : 65536;
        app->viewer_bin = malloc(hlen ? hlen : 1);
        if (app->viewer_bin && hlen > 0) memcpy(app->viewer_bin, raw, hlen);
        app->viewer_bin_len = hlen;
        app->viewer_mode = PR_VIEWER_HEX;
        free(raw);
        app_focus_view(app, VIEW_FILE_VIEWER);
        return;
    }

    /* 3. CSV / TSV -> Table Inspector, else Native Editable Markdown / Code Editor */
    if (has_ext_ci(abs_path, ".csv") || has_ext_ci(abs_path, ".tsv")) {
        pr_str_append(&app->viewer_text, (const char *)raw, got);
        free(raw);
        app->viewer_mode = PR_VIEWER_TABLE;
    } else {
        free(raw);
        app->viewer_mode = PR_VIEWER_TEXT;
        if (pr_editor_load_file(&app->editor, abs_path, app->viewer_title, target_line)) {
            app_sync_active_editor_hint(app);
        } else if (app->editor.abs_path[0]) {
            snprintf(app->viewer_abs_path, sizeof(app->viewer_abs_path), "%s", app->editor.abs_path);
            snprintf(app->viewer_title, sizeof(app->viewer_title), "%s", app->editor.rel_path);
        }
    }
    app_focus_view(app, VIEW_FILE_VIEWER);
}

/* Remember where the user is in the current file (which may have been renamed since) */
static void update_current_visit(PrApp *app) {
    if (app->n_visits == 0 || !app->viewer_abs_path[0]) return;
    PrVisit *v = &app->visits[app->cur_visit];
    snprintf(v->abs_path, sizeof(v->abs_path), "%s", app->viewer_abs_path);
    snprintf(v->title, sizeof(v->title), "%s", app->viewer_title);
    v->pos = pr_editor_get_pos(&app->editor, &app->ui, pr_ui_hash("md_editor"));
}

void pr_app_open_file_at(PrApp *app, const char *abs_path, const char *display_title, int target_line) {
    if (!abs_path || !abs_path[0]) return;
    update_current_visit(app);
    load_viewer_file(app, abs_path, display_title, target_line);
    if (strcmp(app->viewer_abs_path, abs_path) != 0) return; /* could not save the open file, so it stays open */
    if (app->n_visits > 0 && target_line <= 0 &&
        strcmp(app->visits[app->cur_visit].abs_path, abs_path) == 0) return;
    if (app->n_visits > 0) app->n_visits = ++app->cur_visit; /* opening a file forgets what was forward */
    if (app->n_visits == PR_MAX_VISITS) {
        memmove(&app->visits[0], &app->visits[1], (PR_MAX_VISITS - 1) * sizeof(PrVisit));
        app->cur_visit--;
    } else {
        app->n_visits++;
    }
    PrVisit *v = &app->visits[app->cur_visit];
    memset(v, 0, sizeof(*v));
    snprintf(v->abs_path, sizeof(v->abs_path), "%s", app->viewer_abs_path);
    snprintf(v->title, sizeof(v->title), "%s", app->viewer_title);
}

/* dir: -1 = back, 1 = forward. Skips files that are gone. */
static void app_go(PrApp *app, int dir) {
    int to = app->cur_visit + dir;
    while (to >= 0 && to < app->n_visits && access(app->visits[to].abs_path, R_OK) != 0) to += dir;
    if (to < 0 || to >= app->n_visits) return;
    update_current_visit(app);
    const PrVisit *v = &app->visits[to];
    load_viewer_file(app, v->abs_path, v->title, 0);
    if (strcmp(app->viewer_abs_path, v->abs_path) != 0) return; /* could not save the open file */
    app->cur_visit = to;
    if (app->viewer_mode == PR_VIEWER_TEXT) pr_editor_set_pos(&app->editor, &app->ui, pr_ui_hash("md_editor"), v->pos);
}

static void app_open_starter_note(PrApp *app) {
    /* The file that was open last time, else Home.md / README.md / the first note */
    const PrVaultConfig *cfg = &app->vault_cfg;
    if (cfg->n_vaults > 0 && cfg->vaults[0].open_file[0] && strcmp(cfg->vaults[0].path, app->ipc.tools.workspace_real) == 0) {
        char abs_p[1100], rel[512];
        snprintf(rel, sizeof(rel), "%s", cfg->vaults[0].open_file);
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, rel);
        struct stat st;
        if (stat(abs_p, &st) == 0 && S_ISREG(st.st_mode)) {
            pr_app_open_file(app, abs_p, rel);
            return;
        }
    }
    const char *preferred[] = { "Home.md", "README.md", "index.md" };
    for (size_t i = 0; i < sizeof(preferred) / sizeof(preferred[0]); i++) {
        char abs_p[1024];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, preferred[i]);
        struct stat st;
        if (stat(abs_p, &st) == 0 && S_ISREG(st.st_mode)) {
            pr_app_open_file(app, abs_p, preferred[i]);
            return;
        }
    }
    if (app->vault_idx.n_notes > 0) {
        char abs_p[1024];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, app->vault_idx.notes[0].rel_path);
        pr_app_open_file(app, abs_p, app->vault_idx.notes[0].rel_path);
    }
}

void pr_app_open_file(PrApp *app, const char *abs_path, const char *display_title) {
    pr_app_open_file_at(app, abs_path, display_title, 0);
}

/* ---------- Panel Views ---------- */

static bool app_block_if_busy(PrApp *app, const char *action) {
    pthread_mutex_lock(&app->ipc.mu);
    bool busy = app->ipc.agent_busy || app->ipc.turn_finished_flag;
    if (busy && action) {
        pr_ipc_notice_locked(&app->ipc, "Stop Nano before %s", action);
    }
    pthread_mutex_unlock(&app->ipc.mu);
    return busy;
}

static void app_sync_session_ckpt(PrApp *app, bool ensure_id) {
    char ckpt[1024] = {0}, log[1024] = {0};
    if (!app->sessions.is_quick_ask) {
        if (ensure_id && !app->sessions.active_id[0]) {
            pr_sessions_new_thread(&app->sessions, NULL);
        }
        if (app->sessions.active_id[0]) {
            pr_sessions_ckpt_path(&app->sessions, app->sessions.active_id, ckpt, sizeof(ckpt));
            pr_sessions_log_path(&app->sessions, app->sessions.active_id, log, sizeof(log));
        }
    }
    pr_ipc_set_session_paths(&app->ipc, ckpt, log);
}

/* If there is none, shows the folder: after a crash in the first reply only the log of that chat is left */
static void app_show_log(PrApp *app, const char *id) {
    char log[1024] = {0};
    if (id[0]) pr_sessions_log_path(&app->sessions, id, log, sizeof(log));
    if (log[0] && access(log, F_OK) == 0) {
        pr_plat_reveal_in_finder(log);
    } else {
        pr_ipc_notice(&app->ipc, "This chat has no log. Showing the folder with all logs");
        pr_plat_reveal_in_finder(app->sessions.logs_dir);
    }
}

static void app_set_workspace(PrApp *app, const char *new_path) {
    if (!app || !new_path || !new_path[0]) return;
    if (app_block_if_busy(app, "switching workspace")) return;
    if (app->editor.dirty && !pr_editor_save(&app->editor)) {
        pthread_mutex_lock(&app->ipc.mu);
        pr_ipc_notice_locked(&app->ipc, "%s",
                 app->editor.conflict_on_disk
                     ? "File changed on disk — resolve Reload/Force before switching workspace"
                     : "Failed to save editor file — workspace switch cancelled");
        pthread_mutex_unlock(&app->ipc.mu);
        return;
    }
    /* Persist and clear the outgoing vault's thread before switching so chats never cross vaults */
    pthread_mutex_lock(&app->ipc.mu);
    int cur_turns = app->ipc.n_turns;
    pthread_mutex_unlock(&app->ipc.mu);
    if (!app->sessions.is_quick_ask && cur_turns > 0) {
        if (!pr_sessions_save_active(&app->sessions, &app->ipc, NULL, 0)) {
            pr_ipc_notice(&app->ipc, "Error: failed to save current thread — workspace switch cancelled");
            return;
        }
    }
    if (!pr_ipc_reset(&app->ipc)) return;
    strncpy(app->workspace_root, new_path, sizeof(app->workspace_root) - 1);
    app->workspace_root[sizeof(app->workspace_root) - 1] = '\0';
    app->n_expanded_dirs = 0;
    app->n_visits = app->cur_visit = 0;
    app->file_menu_kind = PR_FMENU_NONE;
    app->file_modal_kind = PR_FMODAL_NONE;
    app->file_drag_armed = false;
    app->file_drag_active = false;
    app->proj_index_dirty = true;
    app_clear_search(app);
    if (!pr_vault_register(&app->vault_cfg, app->workspace_root)) {
        pr_ipc_notice(&app->ipc, "Warning: switched workspace, but failed to save vault config");
    }
    pr_vault_index_rebuild(&app->vault_idx, app->workspace_root);
    (void)pr_ipc_set_workspace(&app->ipc, app->workspace_root);
    pr_sessions_free(&app->sessions);
    pr_sessions_init(&app->sessions, app->ipc.tools.workspace_real[0] ? app->ipc.tools.workspace_real : app->workspace_root);
    app_sync_session_ckpt(app, false);
    pr_plat_watch_dir(app->plat, app->ipc.tools.workspace_real[0] ? app->ipc.tools.workspace_real : app->workspace_root);
    pr_app_refresh_dir(app);
    pr_app_refresh_memories(app);
    app_open_starter_note(app);
}

static void app_open_file_modal(PrApp *app, PrFileModalKind kind, const char *target_rel, const char *prefill) {
    app->file_menu_kind = PR_FMENU_NONE;
    app->palette_open = false;
    app->quick_open_open = false;
    app->vault_modal_open = false;
    app->file_modal_kind = kind;
    snprintf(app->file_modal_target, sizeof(app->file_modal_target), "%s", target_rel ? target_rel : "");
    app->file_modal_err[0] = '\0';
    app->file_modal_sel = 0;
    pr_text_edit_clear(&app->file_modal_input);
    if (prefill && prefill[0]) {
        size_t n = strlen(prefill);
        if (n >= app->file_modal_input.cap) n = app->file_modal_input.cap - 1;
        memcpy(app->file_modal_input.buf, prefill, n);
        app->file_modal_input.buf[n] = '\0';
        app->file_modal_input.len = n;
        app->file_modal_input.sel_anchor = 0;
        app->file_modal_input.cursor = n;
    }
    app->ui.focus_key = pr_ui_hash("file_modal_edit");
}

static void app_after_path_moved(PrApp *app, const char *old_rel, const char *new_rel) {
    if (!old_rel || !new_rel || strcmp(old_rel, new_rel) == 0) return;

    /* Migrate expanded state if a folder was moved/renamed */
    if (app_is_dir_expanded(app, old_rel)) {
        app_set_dir_expanded(app, old_rel, false);
        app_set_dir_expanded(app, new_rel, true);
    }
    app_expand_ancestors(app, new_rel);

    /* Keep open Editor synced if the active file (or an ancestor folder) moved */
    size_t olen = strlen(old_rel);
    if (app->viewer_title[0] &&
        (strcmp(app->viewer_title, old_rel) == 0 ||
         (strncmp(app->viewer_title, old_rel, olen) == 0 && app->viewer_title[olen] == '/'))) {
        char updated_rel[512];
        if (app->viewer_title[olen] == '/') {
            snprintf(updated_rel, sizeof(updated_rel), "%s%s", new_rel, app->viewer_title + olen);
        } else {
            snprintf(updated_rel, sizeof(updated_rel), "%s", new_rel);
        }
        snprintf(app->viewer_title, sizeof(app->viewer_title), "%s", updated_rel);
        snprintf(app->viewer_abs_path, sizeof(app->viewer_abs_path), "%s/%s", app->workspace_root, updated_rel);
        if (app->viewer_mode == PR_VIEWER_TEXT) {
            snprintf(app->editor.rel_path, sizeof(app->editor.rel_path), "%s", updated_rel);
            snprintf(app->editor.abs_path, sizeof(app->editor.abs_path), "%s", app->viewer_abs_path);
            pr_ipc_set_active_note(&app->ipc, app->viewer_title);
        }
    }

    app->vault_idx.dirty = true;
    app->proj_index_dirty = true;
    pr_app_refresh_dir(app);
}

static bool app_move_path_to_dir(PrApp *app, const char *src_rel, const char *dst_dir_rel, char *err_buf, size_t err_cap) {
    if (app->editor.dirty && !pr_editor_save(&app->editor)) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Could not save unsaved edits before moving");
        return false;
    }
    char new_rel[512] = {0};
    if (!pr_vault_move_into_dir(app->workspace_root, src_rel, dst_dir_rel, new_rel, sizeof(new_rel), err_buf, err_cap)) {
        return false;
    }
    if (dst_dir_rel && dst_dir_rel[0]) app_set_dir_expanded(app, dst_dir_rel, true);
    app_after_path_moved(app, src_rel, new_rel);
    return true;
}

static void app_trash_rel_path(PrApp *app, const char *rel) {
    if (!rel || !rel[0]) return;
    char abs_p[1280];
    snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, rel);
    if (!pr_plat_trash_file(abs_p)) return;

    size_t rlen = strlen(rel);
    if (app->viewer_title[0] &&
        (strcmp(app->viewer_title, rel) == 0 ||
         (strncmp(app->viewer_title, rel, rlen) == 0 && app->viewer_title[rlen] == '/'))) {
        app->viewer_title[0] = '\0';
        app->viewer_abs_path[0] = '\0';
        app->editor.dirty = false;
        app->editor.abs_path[0] = '\0';
        app->editor.rel_path[0] = '\0';
    }
    app_set_dir_expanded(app, rel, false);
    app->vault_idx.dirty = true;
    app->proj_index_dirty = true;
    pr_app_refresh_dir(app);
}

static bool drag_can_drop_on_dir(const char *src_rel, const char *dst_dir_rel) {
    if (!src_rel || !src_rel[0]) return false;
    const char *sl = strrchr(src_rel, '/');
    char cur_parent[512] = {0};
    if (sl) {
        size_t plen = (size_t)(sl - src_rel);
        if (plen >= sizeof(cur_parent)) plen = sizeof(cur_parent) - 1;
        memcpy(cur_parent, src_rel, plen);
        cur_parent[plen] = '\0';
    }
    const char *dst = dst_dir_rel ? dst_dir_rel : "";
    if (strcmp(cur_parent, dst) == 0) return false; /* already in this folder */
    if (!dst[0]) return true;                        /* moving to vault root */
    size_t slen = strlen(src_rel);
    if (strcmp(dst, src_rel) == 0) return false;
    if (strncmp(dst, src_rel, slen) == 0 && dst[slen] == '/') return false;
    return true;
}

static bool app_copy_external_file_into_vault(PrApp *app, const char *src_abs, const char *dst_dir_rel,
                                              char *out_abs, size_t abs_cap, char *out_rel, size_t rel_cap) {
    if (!src_abs || !src_abs[0]) return false;
    struct stat st;
    if (stat(src_abs, &st) != 0 || !S_ISREG(st.st_mode)) return false;

    const char *bn = strrchr(src_abs, '/');
    bn = (bn && bn[1]) ? (bn + 1) : src_abs;
    const char *dot = strrchr(bn, '.');
    char stem[192], ext[64] = {0};
    if (dot && dot > bn) {
        size_t sl = (size_t)(dot - bn);
        if (sl >= sizeof(stem)) sl = sizeof(stem) - 1;
        memcpy(stem, bn, sl);
        stem[sl] = '\0';
        snprintf(ext, sizeof(ext), "%s", dot);
    } else {
        snprintf(stem, sizeof(stem), "%s", bn);
    }

    char rel[512], dst_abs[1280];
    for (int tries = 0; tries < 100; tries++) {
        char cand[256];
        if (tries == 0) snprintf(cand, sizeof(cand), "%s%s", stem, ext);
        else            snprintf(cand, sizeof(cand), "%s-%d%s", stem, tries, ext);
        if (dst_dir_rel && dst_dir_rel[0]) snprintf(rel, sizeof(rel), "%s/%s", dst_dir_rel, cand);
        else                               snprintf(rel, sizeof(rel), "%s", cand);
        snprintf(dst_abs, sizeof(dst_abs), "%s/%s", app->workspace_root, rel);
        if (access(dst_abs, F_OK) != 0) break;
    }

    if (!pr_fs_copy_file_atomic(src_abs, dst_abs, false)) return false;
    if (out_abs && abs_cap > 0) snprintf(out_abs, abs_cap, "%s", dst_abs);
    if (out_rel && rel_cap > 0) snprintf(out_rel, rel_cap, "%s", rel);
    return true;
}

static void pr_app_open_file_range(PrApp *app, const char *abs_path, const char *display_title,
                                   int start_line, int end_line) {
    pr_app_open_file_at(app, abs_path, display_title, start_line);
    if (app->viewer_mode == PR_VIEWER_TEXT && start_line > 0) {
        app->editor.highlight_end_line = (end_line >= start_line) ? end_line : start_line;
    }
}

static int parse_line_range_str(const char *s, int *out_end) {
    if (out_end) *out_end = 0;
    if (!s) return 0;
    if (*s == 'L' || *s == 'l') s++;
    if (!isdigit((unsigned char)*s)) return 0;
    char *ep = NULL;
    long a = strtol(s, &ep, 10);
    if (a <= 0) return 0;
    long b = a;
    if (ep && *ep == '-') {
        const char *q = ep + 1;
        if (*q == 'L' || *q == 'l') q++;
        if (isdigit((unsigned char)*q)) {
            long v = strtol(q, NULL, 10);
            if (v >= a) b = v;
        }
    }
    if (out_end) *out_end = (int)b;
    return (int)a;
}

static int split_target_line(const char *src, char *out_base, size_t base_cap, int *out_end_line) {
    if (out_end_line) *out_end_line = 0;
    if (out_base != src) snprintf(out_base, base_cap, "%s", src ? src : "");
    int line = 0, end_line = 0;
    char *hash = strchr(out_base, '#');
    if (hash) {
        line = parse_line_range_str(hash + 1, &end_line);
        *hash = '\0';
    }
    char *colon = strrchr(out_base, ':');
    if (colon && isdigit((unsigned char)colon[1])) {
        if (line == 0) line = parse_line_range_str(colon + 1, &end_line);
        *colon = '\0';
    }
    if (out_end_line) *out_end_line = end_line;
    return line;
}

static bool app_resolve_memory_wikilink(const PrApp *app, const char *target,
                                        char *out_abs, size_t abs_cap,
                                        char *out_fname, size_t fname_cap) {
    if (!app || !app->memories_dir[0] || !target || !target[0]) return false;
    const char *base = strrchr(target, '/');
    base = base ? (base + 1) : target;
    size_t blen = strlen(base);
    if (blen > 3 && strcasecmp(base + blen - 3, ".md") == 0) blen -= 3;
    char slug[96];
    size_t w = 0;
    for (size_t i = 0; i < blen && w < 90; i++) {
        unsigned char c = (unsigned char)base[i];
        if (isalnum(c) || c == '_' || c == '-') slug[w++] = (char)tolower(c);
        else if (w > 0 && slug[w - 1] != '-') slug[w++] = '-';
    }
    while (w > 0 && slug[w - 1] == '-') w--;
    if (w == 0) return false;
    slug[w] = '\0';

    char abs_p[1280];
    snprintf(abs_p, sizeof(abs_p), "%s/%s.md", app->memories_dir, slug);
    struct stat st;
    if (stat(abs_p, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (out_abs && abs_cap > 0) snprintf(out_abs, abs_cap, "%s", abs_p);
    if (out_fname && fname_cap > 0) snprintf(out_fname, fname_cap, "%s.md", slug);
    return true;
}

static void app_report_hover_peek(PrApp *app, const char *target, int line, int end_line, bool is_wikilink, PrRect anchor) {
    if (!target || !target[0] || app->file_drag_active) return;
    char clean_tgt[512];
    int parsed_end = 0;
    int parsed_line = split_target_line(target, clean_tgt, sizeof(clean_tgt), &parsed_end);
    if (line <= 0 && parsed_line > 0) {
        line = parsed_line;
        end_line = parsed_end;
    }
    if (end_line < line) end_line = line;
    char rel[512] = {0};
    if (is_wikilink) {
        if (!pr_vault_resolve_wikilink(&app->vault_idx, clean_tgt, rel, sizeof(rel))) {
            char mfname[128];
            if (!app_resolve_memory_wikilink(app, clean_tgt, NULL, 0, mfname, sizeof(mfname))) return;
            snprintf(rel, sizeof(rel), "memory:%s", mfname);
        }
    } else {
        snprintf(rel, sizeof(rel), "%s", clean_tgt);
    }
    app->peek_seen_this_frame = true;
    if (strcmp(app->peek_cand_rel, rel) != 0 || app->peek_cand_line != line || app->peek_cand_end_line != end_line) {
        snprintf(app->peek_cand_rel, sizeof(app->peek_cand_rel), "%s", rel);
        app->peek_cand_line = line;
        app->peek_cand_end_line = end_line;
        app->peek_cand_rect = anchor;
        app->peek_hover_sec = 0.0f;
    } else {
        app->peek_cand_rect = anchor;
    }
}

static bool app_load_peek_content(PrApp *app, const char *rel, int line, int end_line) {
    if (!rel || !rel[0]) return false;
    if (end_line < line) end_line = line;
    if (strcmp(app->peek_rel, rel) == 0 && app->peek_line == line &&
        app->peek_end_line == end_line && app->peek_text.len > 0) return true;
    char abs_p[1280];
    if (strncmp(rel, "memory:", 7) == 0 && rel[7]) {
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->memories_dir, rel + 7);
    } else {
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, rel);
    }
    FILE *f = fopen(abs_p, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < 0) fsz = 0;

    bool is_md = has_ext_ci(rel, ".md") || has_ext_ci(rel, ".markdown");
    int start_line = 1;
    size_t max_read = (is_md && line > 0) ? 131072u : 16384u;

    /* For non-Markdown files with a line number, or very large Markdown files, seek cleanly to (line - 3) */
    if (line > 4 && (!is_md || (size_t)fsz > max_read)) {
        int want = line - 3;
        int cur_ln = 1;
        int ch;
        while (cur_ln < want && (ch = fgetc(f)) != EOF) {
            if (ch == '\n') cur_ln++;
        }
        start_line = cur_ln;
        max_read = 16384u;
    }

    char *tmp = malloc(max_read + 1);
    if (!tmp) { fclose(f); return false; }
    size_t got = fread(tmp, 1, max_read, f);
    fclose(f);
    tmp[got] = '\0';
    /* Refuse binary files */
    size_t chk = got < 512 ? got : 512;
    for (size_t i = 0; i < chk; i++) {
        if (tmp[i] == '\0') { free(tmp); return false; }
    }
    pr_str_clear(&app->peek_text);
    pr_str_append(&app->peek_text, tmp, got);
    free(tmp);
    snprintf(app->peek_rel, sizeof(app->peek_rel), "%s", rel);
    app->peek_line = line;
    app->peek_end_line = end_line;
    app->peek_line_offset = start_line - 1;
    app->peek_needs_scroll = true;
    return true;
}

static bool is_http_url(const char *s) {
    return s && (strncmp(s, "http://", 7) == 0 || strncmp(s, "https://", 8) == 0);
}

static bool resolve_local_md_link(const PrApp *app, const char *href,
                                  char *out_rel, size_t rel_cap, int *out_line, int *out_end_line) {
    if (out_line) *out_line = 0;
    if (out_end_line) *out_end_line = 0;
    if (!href || !href[0] || is_http_url(href)) return false;
    if (href[0] == '/' || href[0] == '#' || strstr(href, "..") != NULL) return false;
    const char *p = href;
    if (strncmp(p, "./", 2) == 0) p += 2;
    char clean[512];
    int end_line = 0;
    int line = split_target_line(p, clean, sizeof(clean), &end_line);
    if (!clean[0]) return false;
    char abs_p[1280];
    snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, clean);
    struct stat st;
    if (stat(abs_p, &st) == 0 && S_ISREG(st.st_mode)) {
        snprintf(out_rel, rel_cap, "%s", clean);
        if (out_line) *out_line = line;
        if (out_end_line) *out_end_line = end_line;
        return true;
    }
    return false;
}

static void app_handle_wikilink_click(PrApp *app, const char *target) {
    if (!target || !target[0]) return;
    char clean_tgt[512];
    int end_line = 0;
    int line = split_target_line(target, clean_tgt, sizeof(clean_tgt), &end_line);
    char rel[256], abs_p[1280];
    if (pr_vault_resolve_wikilink(&app->vault_idx, clean_tgt, rel, sizeof(rel))) {
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, rel);
        pr_app_open_file_range(app, abs_p, rel, line, end_line);
    } else if (app_resolve_memory_wikilink(app, clean_tgt, abs_p, sizeof(abs_p), rel, sizeof(rel))) {
        pr_app_open_file_range(app, abs_p, rel, line, end_line);
    } else if (pr_vault_create_note(app->workspace_root, rel, NULL, abs_p, sizeof(abs_p), rel, sizeof(rel))) {
        app->vault_idx.dirty = true;
        app->proj_index_dirty = true;
        pr_app_refresh_dir(app);
        pr_app_open_file(app, abs_p, rel);
    }
}

static void app_handle_md_link_click(PrApp *app, const char *url) {
    if (!url || !url[0]) return;
    if (is_http_url(url)) {
        pr_plat_open_url(url);
        return;
    }
    char rel[512];
    int line = 0, end_line = 0;
    if (resolve_local_md_link(app, url, rel, sizeof(rel), &line, &end_line)) {
        char abs_p[1280];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, rel);
        pr_app_open_file_range(app, abs_p, rel, line, end_line);
    }
}

static void app_handle_md_link_hover(PrApp *app, const char *url, PrRect anchor) {
    if (!url || !url[0]) return;
    if (is_http_url(url)) {
        snprintf(app->hover_url, sizeof(app->hover_url), "%s", url);
        app->hover_url_rect = anchor;
        return;
    }
    char rel[512];
    int line = 0, end_line = 0;
    if (resolve_local_md_link(app, url, rel, sizeof(rel), &line, &end_line)) {
        app_report_hover_peek(app, rel, line, end_line, false, anchor);
    }
}

static void draw_hover_peek_card(PrApp *app) {
    PrUi *ui = &app->ui;
    PrRect vp = ui->viewport;
    float cw = 390.0f, ch = 260.0f;
    float x0 = app->peek_anchor_rect.x0;
    float y0 = app->peek_anchor_rect.y1 + 6.0f;
    if (y0 + ch > vp.y1 - 12.0f) y0 = app->peek_anchor_rect.y0 - ch - 6.0f;
    if (y0 < 46.0f) y0 = 46.0f;
    if (x0 + cw > vp.x1 - 12.0f) x0 = vp.x1 - cw - 12.0f;
    if (x0 < 12.0f) x0 = 12.0f;

    PrRect card = pr_rect(x0, y0, x0 + cw, y0 + ch);
    app->peek_card_rect = card;

    /* Shadow + elevated warm charcoal card */
    pr_plat_push_rect(ui->plat, pr_rect(card.x0 + 3.0f, card.y0 + 5.0f, card.x1 + 3.0f, card.y1 + 7.0f),
                      pr_rgba(0x000000, 0.42f), vp, 9.0f, 0.0f, 2.5f);
    pr_plat_push_rect(ui->plat, card, ui->theme.bg_card, vp, 8.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, card, pr_rgba(0x7DAEE8, 0.24f), vp, 8.0f, 1.0f, 0.5f);
    pr_ui_obs_record(ui, "hover_peek", app->peek_rel, card, vp, true);

    /* Header: relative path (+ :line if present) + Open button */
    PrRect hdr = pr_rect(card.x0, card.y0, card.x1, card.y0 + 30.0f);
    pr_plat_push_rect(ui->plat, pr_rect(hdr.x0, hdr.y1 - 1.0f, hdr.x1, hdr.y1), ui->theme.border, card, 0.0f, 0.0f, 0.5f);
    PrRect tclip = pr_rect_intersect(pr_rect(hdr.x0 + 10.0f, hdr.y0, hdr.x1 - 62.0f, hdr.y1), card);
    char hdr_lbl[560];
    const char *disp_rel = (strncmp(app->peek_rel, "memory:", 7) == 0) ? (app->peek_rel + 7) : app->peek_rel;
    const char *disp_pfx = (strncmp(app->peek_rel, "memory:", 7) == 0) ? "Memory: " : "";
    if (app->peek_line > 0 && app->peek_end_line > app->peek_line) {
        snprintf(hdr_lbl, sizeof(hdr_lbl), "%s%s:%d-%d", disp_pfx, disp_rel, app->peek_line, app->peek_end_line);
    } else if (app->peek_line > 0) {
        snprintf(hdr_lbl, sizeof(hdr_lbl), "%s%s:%d", disp_pfx, disp_rel, app->peek_line);
    } else {
        snprintf(hdr_lbl, sizeof(hdr_lbl), "%s%s", disp_pfx, disp_rel);
    }
    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){hdr.x0 + 12.0f, hdr.y0 + 7.0f},
                      ui->theme.text, tclip, hdr_lbl, strlen(hdr_lbl));
    if (pr_ui_button(ui, pr_ui_hash("peek_open_btn"), pr_rect(hdr.x1 - 54.0f, hdr.y0 + 4.0f, hdr.x1 - 8.0f, hdr.y1 - 5.0f),
                     card, "Open", true)) {
        char abs_p[1280], rel_copy[512];
        int target_ln = app->peek_line, target_end = app->peek_end_line;
        if (strncmp(app->peek_rel, "memory:", 7) == 0 && app->peek_rel[7]) {
            snprintf(rel_copy, sizeof(rel_copy), "%s", app->peek_rel + 7);
            snprintf(abs_p, sizeof(abs_p), "%s/%s", app->memories_dir, rel_copy);
        } else {
            snprintf(rel_copy, sizeof(rel_copy), "%s", app->peek_rel);
            snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, rel_copy);
        }
        app->peek_open = false;
        pr_app_open_file_range(app, abs_p, rel_copy, target_ln, target_end);
        return;
    }

    /* Scrollable body: Markdown for .md/.markdown, crisp mono for code/text */
    PrRect body = pr_rect(card.x0, hdr.y1, card.x1, card.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_peek"), body, card, false);
    if (app->peek_needs_scroll && app->peek_line <= 0) {
        PrWidgetSlot *sl = pr_ui_slot(ui, sc.key);
        sl->scroll_target_y = sl->scroll_y = 0.0f;
        sc.scroll_y = 0.0f;
        app->peek_needs_scroll = false;
    }
    float pad = 12.0f;
    float max_w = pr_rect_w(body) - 2.0f * pad - 6.0f;
    float h = 0.0f;
    if (has_ext_ci(app->peek_rel, ".md") || has_ext_ci(app->peek_rel, ".markdown")) {
        int hl0 = (app->peek_line > app->peek_line_offset) ? (app->peek_line - app->peek_line_offset) : 0;
        int hl1 = (app->peek_end_line > app->peek_line_offset) ? (app->peek_end_line - app->peek_line_offset) : hl0;
        PrMdState mds = {
            .highlight_line     = hl0,
            .highlight_end_line = hl1,
        };
        h = pr_ui_draw_markdown(ui, pr_ui_hash("peek_md"), (PrVec2){body.x0 + pad, body.y0 + 8.0f - sc.scroll_y},
                                max_w, sc.clip, app->peek_text.data, app->peek_text.len, &mds);
        if (app->peek_needs_scroll) {
            PrWidgetSlot *sl = pr_ui_slot(ui, sc.key);
            float ty = (mds.highlight_y >= 0.0f) ? (mds.highlight_y - 24.0f) : 0.0f;
            if (ty < 0.0f) ty = 0.0f;
            sl->scroll_target_y = sl->scroll_y = ty;
            app->peek_needs_scroll = false;
            pr_plat_request_anim(ui->plat);
        }
    } else if (app->peek_line > 0) {
        /* Line-numbered code/text peek centered on app->peek_line..app->peek_end_line */
        int pe = (app->peek_end_line >= app->peek_line) ? app->peek_end_line : app->peek_line;
        PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, 11.0f);
        float lh = fm.line_height + 2.0f;
        float ly = body.y0 + 8.0f - sc.scroll_y;
        int lno = app->peek_line_offset + 1;
        size_t off = 0;
        while (off < app->peek_text.len) {
            size_t le = off;
            while (le < app->peek_text.len && app->peek_text.data[le] != '\n') le++;
            size_t ll = le - off;
            if (ll > 0 && app->peek_text.data[off + ll - 1] == '\r') ll--;
            if (ly + lh >= sc.clip.y0 && ly <= sc.clip.y1) {
                bool in_hl = (lno >= app->peek_line && lno <= pe);
                if (in_hl) {
                    PrRect hr = pr_rect(body.x0 + 4.0f, ly - 1.0f, body.x1 - 6.0f, ly + lh - 1.0f);
                    pr_plat_push_rect(ui->plat, hr, pr_rgba(0xEB5E43, 0.16f), sc.clip, 3.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(hr.x0, hr.y0 + 1.0f, hr.x0 + 2.5f, hr.y1 - 1.0f),
                                      ui->theme.accent, sc.clip, 1.0f, 0.0f, 0.5f);
                }
                char lnb[16];
                snprintf(lnb, sizeof(lnb), "%4d", lno);
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){body.x0 + 8.0f, ly + 1.0f},
                                  in_hl ? ui->theme.accent : ui->theme.text_dim,
                                  sc.clip, lnb, strlen(lnb));
                PrRect lclip = pr_rect_intersect(pr_rect(body.x0 + 44.0f, ly - 1.0f, body.x1 - 8.0f, ly + lh), sc.clip);
                if (ll > 0) {
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.0f, (PrVec2){body.x0 + 46.0f, ly},
                                      in_hl ? ui->theme.text : ui->theme.text_muted,
                                      lclip, app->peek_text.data + off, ll);
                }
            }
            ly += lh;
            lno++;
            off = (le < app->peek_text.len) ? (le + 1) : app->peek_text.len;
        }
        h = (ly + sc.scroll_y) - (body.y0 + 8.0f);
        if (app->peek_needs_scroll) {
            PrWidgetSlot *sl = pr_ui_slot(ui, sc.key);
            sl->scroll_target_y = sl->scroll_y = 0.0f;
            app->peek_needs_scroll = false;
        }
    } else {
        h = pr_ui_draw_wrapped(ui, PR_FONT_MONO, 11.0f, (PrVec2){body.x0 + pad, body.y0 + 8.0f - sc.scroll_y},
                               max_w, ui->theme.text_muted, sc.clip, app->peek_text.data, app->peek_text.len);
        app->peek_needs_scroll = false;
    }
    pr_ui_scroll_end(ui, &sc, h + 18.0f);
}

static void draw_view_files(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    app->files_drop_rect = r;
    float pad = 8.0f;
    PrRect hdr = pr_rect(r.x0 + pad, r.y0 + 6.0f, r.x1 - pad, r.y0 + 32.0f);

    /* Right-click / Ctrl-click detection on Files panel (works with MacBook two-finger tap & Ctrl+click) */
    bool rclick = false;
    PrVec2 rclick_pos = {0, 0};
    int rclick_ev_idx = -1;
    if (app->file_menu_kind == PR_FMENU_NONE && !app->palette_open &&
        !app->quick_open_open && !app->vault_modal_open && app->file_modal_kind == PR_FMODAL_NONE) {
        for (size_t ei = 0; ei < ui->n_events; ei++) {
            PrEvent *ev = &ui->events[ei];
            if (ev->kind == PR_EV_MOUSE_DOWN &&
                (ev->button == 1 || (ev->button == 0 && (ev->mods & PR_MOD_CTRL))) &&
                pr_rect_contains(r, ev->pos) && pr_rect_contains(clip, ev->pos)) {
                rclick = true;
                rclick_pos = ev->pos;
                rclick_ev_idx = (int)ei;
                break;
            }
        }
    }

    /* Promote armed drag to active drag after 5px movement */
    if (app->file_drag_armed && ui->mouse_down) {
        float dx = ui->mouse.x - app->file_drag_start.x;
        float dy = ui->mouse.y - app->file_drag_start.y;
        if (!app->file_drag_active && (dx * dx + dy * dy) > 25.0f) {
            app->file_drag_active = true;
            ui->active_key = 0;
        }
    }

    /* Minimal calm header: Vault root breadcrumb (also root drop-zone) + single '+' menu + quiet Refresh */
    float hw = pr_rect_w(hdr);
    bool compact = (hw < 210.0f);
    float ref_w = compact ? 34.0f : 54.0f;
    float plus_w = 24.0f;
    PrRect ref_r  = pr_rect(hdr.x1 - ref_w, hdr.y0 + 1.0f, hdr.x1, hdr.y1 - 1.0f);
    PrRect plus_r = pr_rect(ref_r.x0 - 4.0f - plus_w, hdr.y0 + 1.0f, ref_r.x0 - 4.0f, hdr.y1 - 1.0f);
    PrRect root_r = pr_rect(hdr.x0, hdr.y0, plus_r.x0 - 6.0f, hdr.y1);

    if (app->file_drag_active && pr_rect_contains(root_r, ui->mouse) &&
        drag_can_drop_on_dir(app->file_drag_src, "")) {
        app->file_drag_target = PR_FDROP_FILES_DIR;
        app->file_drag_hover_dir[0] = '\0';
        pr_plat_push_rect(ui->plat, root_r, pr_rgba(0xEB5E43, 0.16f), clip, 5.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, root_r, pr_rgba(0xEB5E43, 0.60f), clip, 5.0f, 1.0f, 0.5f);
    }

    const char *ws_disp = app->ipc.tools.workspace_real[0] ? app->ipc.tools.workspace_real : app->workspace_root;
    const char *base = strrchr(ws_disp, '/');
    base = (base && base[1]) ? (base + 1) : ws_disp;
    char crumb[256];
    bool hover_root_drop = (app->file_drag_active && app->file_drag_target == PR_FDROP_FILES_DIR && !app->file_drag_hover_dir[0]);
    if (hover_root_drop) {
        snprintf(crumb, sizeof(crumb), "Move to %s/", base);
    } else {
        snprintf(crumb, sizeof(crumb), "%s/", base);
    }
    PrRect cclip = pr_rect_intersect(root_r, clip);
    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){root_r.x0 + 4.0f, root_r.y0 + 5.0f},
                      hover_root_drop ? ui->theme.accent : ui->theme.text_muted,
                      cclip, crumb, strlen(crumb));

    if (pr_ui_button(ui, pr_ui_hash("btn_files_plus"), plus_r, clip, "+", true)) {
        app->file_menu_kind = PR_FMENU_PLUS;
        app->file_menu_pos = (PrVec2){ plus_r.x0 - 80.0f, plus_r.y1 + 4.0f };
        app->file_menu_target[0] = '\0';
    }
    if (pr_ui_button(ui, pr_ui_hash("btn_refresh_dir"), ref_r, clip, compact ? "Ref" : "Refresh", false)) {
        pr_app_refresh_dir(app);
        pr_app_refresh_memories(app);
        app->vault_idx.dirty = true;
    }

    PrRect list_r = pr_rect(r.x0, r.y0 + 38.0f, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_files"), list_r, clip, false);
    float y = list_r.y0 + 2.0f - sc.scroll_y;
    float row_h = 25.0f;

    bool rclick_handled = false;
    bool need_refresh = false;

    for (int i = 0; i < app->n_entries; i++) {
        PrDirEntry *e = &app->entries[i];
        PrRect rr = pr_rect(list_r.x0 + 6.0f, y, list_r.x1 - 8.0f, y + row_h);
        if (rr.y1 >= sc.clip.y0 && rr.y0 <= sc.clip.y1) {
            uint64_t k = pr_ui_hash("fentry") ^ (pr_ui_hash(e->rel) * 0x9E3779B97F4A7C15ULL);
            PrUiSignal sig = pr_ui_interact(ui, k, rr, sc.clip);

            /* Check right-click on this row */
            if (rclick && pr_rect_contains(rr, rclick_pos) && pr_rect_contains(sc.clip, rclick_pos)) {
                app->file_menu_kind = e->is_dir ? PR_FMENU_DIR : PR_FMENU_FILE;
                app->file_menu_pos = rclick_pos;
                snprintf(app->file_menu_target, sizeof(app->file_menu_target), "%s", e->rel);
                rclick_handled = true;
                if (rclick_ev_idx >= 0) ui->events[rclick_ev_idx].kind = PR_EV_NONE;
            }

            /* Arm drag on normal left-press */
            if (sig.pressed && !rclick_handled) {
                app->file_drag_armed = true;
                app->file_drag_active = false;
                app->file_drag_start = ui->mouse;
                snprintf(app->file_drag_src, sizeof(app->file_drag_src), "%s", e->rel);
                app->file_drag_is_dir = e->is_dir;
            }

            bool is_drop_target = false;
            if (app->file_drag_active && e->is_dir && pr_rect_contains(rr, ui->mouse) &&
                pr_rect_contains(sc.clip, ui->mouse) && drag_can_drop_on_dir(app->file_drag_src, e->rel)) {
                is_drop_target = true;
                app->file_drag_target = PR_FDROP_FILES_DIR;
                snprintf(app->file_drag_hover_dir, sizeof(app->file_drag_hover_dir), "%s", e->rel);
            }

            bool is_open_file = (!e->is_dir && app->viewer_title[0] && strcmp(e->rel, app->viewer_title) == 0);
            bool is_drag_src  = (app->file_drag_active && strcmp(e->rel, app->file_drag_src) == 0);

            if (is_drop_target) {
                pr_plat_push_rect(ui->plat, rr, pr_rgba(0xEB5E43, 0.16f), sc.clip, 5.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, rr, pr_rgba(0xEB5E43, 0.65f), sc.clip, 5.0f, 1.0f, 0.5f);
            } else if (is_open_file) {
                pr_plat_push_rect(ui->plat, rr, pr_rgba(0x7EB0F5, 0.085f), sc.clip, 5.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(rr.x0, rr.y0 + 5.0f, rr.x0 + 2.0f, rr.y1 - 5.0f),
                                  ui->theme.accent, sc.clip, 1.0f, 0.0f, 0.5f);
            } else if (sig.hovered && !app->file_drag_active) {
                pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 5.0f, 0.0f, 0.5f);
            }

            if (sig.clicked && !app->file_drag_active) {
                if (e->is_dir) {
                    app_set_dir_expanded(app, e->rel, !e->expanded);
                    need_refresh = true;
                } else {
                    char abs_p[1280];
                    snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, e->rel);
                    pr_app_open_file(app, abs_p, e->rel);
                }
            }

            float right_pad = 8.0f;
            if (!e->is_dir) {
                char sz[32];
                if (e->size >= 1048576) snprintf(sz, sizeof(sz), "%.1fM", (double)e->size / 1048576.0);
                else if (e->size >= 1024) snprintf(sz, sizeof(sz), "%.1fK", (double)e->size / 1024.0);
                else snprintf(sz, sizeof(sz), "%zuB", e->size);
                float sw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 10.0f, sz, strlen(sz));
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){rr.x1 - sw - 6.0f, rr.y0 + 6.0f}, ui->theme.text_dim, sc.clip, sz, strlen(sz));
                right_pad = sw + 14.0f;
            }

            float indent = 8.0f + (float)e->depth * 14.0f;
            PrRect nclip = pr_rect_intersect(pr_rect(rr.x0, rr.y0, rr.x1 - right_pad, rr.y1), sc.clip);
            if (e->is_dir) {
                const char *chev = e->expanded ? "v" : ">";
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){rr.x0 + indent, rr.y0 + 6.0f},
                                  is_drop_target ? ui->theme.accent : ui->theme.text_dim, nclip, chev, 1);
            }
            PrFontKind fk = e->is_dir ? PR_FONT_UI_BOLD : PR_FONT_UI;
            PrColor fc = is_drag_src ? ui->theme.text_dim
                       : (is_drop_target ? ui->theme.accent
                       : (e->is_dir ? ui->theme.text_muted : ui->theme.text));
            pr_plat_draw_text(ui->plat, fk, 12.5f, (PrVec2){rr.x0 + indent + 13.0f, rr.y0 + 4.0f},
                              fc, nclip, e->name, strlen(e->name));
        }
        y += row_h;
    }

    /* Right-click on empty sidebar area or header -> New Note / New Folder / Refresh menu */
    if (rclick && !rclick_handled) {
        app->file_menu_kind = PR_FMENU_EMPTY;
        app->file_menu_pos = rclick_pos;
        app->file_menu_target[0] = '\0';
        if (rclick_ev_idx >= 0) ui->events[rclick_ev_idx].kind = PR_EV_NONE;
    }

    float total_h = (y + sc.scroll_y) - list_r.y0 + 16.0f;
    pr_ui_scroll_end(ui, &sc, total_h);

    if (need_refresh) pr_app_refresh_dir(app);
}

static void draw_view_memory(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float pad = 10.0f;

    /* Snapshot loaded-memory state under IPC mutex */
    int n_in_chat = 0, n_queued = 0;
    pthread_mutex_lock(&app->ipc.mu);
    for (int i = 0; i < app->ipc.tools.n_loaded_memories; i++) {
        if (app->ipc.tools.loaded_memories[i].in_context) n_in_chat++;
        else n_queued++;
    }
    pthread_mutex_unlock(&app->ipc.mu);

    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){r.x0 + pad, r.y0 + 8.0f}, ui->theme.text_muted, clip,
                      "Memory", 6);
    char badge[48];
    if (n_in_chat > 0)       snprintf(badge, sizeof(badge), "%d in chat", n_in_chat);
    else if (n_queued > 0) snprintf(badge, sizeof(badge), pr_rect_w(r) < 240.0f ? "%d next" : "%d with next message", n_queued);
    else                   snprintf(badge, sizeof(badge), "on demand");
    float bw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 10.0f, badge, strlen(badge));
    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){r.x1 - pad - bw, r.y0 + 9.0f},
                      n_in_chat > 0 ? ui->theme.green : (n_queued > 0 ? ui->theme.blue : ui->theme.text_dim),
                      clip, badge, strlen(badge));
    float tw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, "Memory", 6);
    pr_ui_obs_record(ui, "label", "Memory", pr_rect(r.x0 + pad, r.y0 + 8.0f, r.x0 + pad + tw, r.y0 + 24.0f), clip, false);
    pr_ui_obs_record(ui, "label", badge, pr_rect(r.x1 - pad - bw, r.y0 + 8.0f, r.x1 - pad, r.y0 + 24.0f), clip, false);

    PrRect list_r = pr_rect(r.x0, r.y0 + 30.0f, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_memories"), list_r, clip, false);
    float y = list_r.y0 + 4.0f - sc.scroll_y;
    char del_mem[128] = {0};

    if (app->n_memories == 0) {
        pr_ui_draw_wrapped(ui, PR_FONT_UI, 12.0f, (PrVec2){r.x0 + pad, y}, pr_rect_w(r) - 2.0f * pad,
                           ui->theme.text_dim, sc.clip,
                           "No saved memories yet. Memories Nano saves appear here and load into active memory on demand per session.", 105);
        y += 48.0f;
    } else {
        for (int i = 0; i < app->n_memories; i++) {
            PrDirEntry *e = &app->memories[i];
            PrRect rr = pr_rect(list_r.x0 + 6.0f, y, list_r.x1 - 8.0f, y + 28.0f);
            if (rr.y1 >= sc.clip.y0 && rr.y0 <= sc.clip.y1) {
                uint64_t k = pr_ui_hash("memory_row") ^ ((uint64_t)(i + 1) * 0x517CC1B727220A95ULL);

                bool is_loaded = false, in_context = false;
                pthread_mutex_lock(&app->ipc.mu);
                int midx = pr_tools_find_loaded_memory(&app->ipc.tools, e->name);
                if (midx >= 0) {
                    is_loaded = true;
                    in_context = app->ipc.tools.loaded_memories[midx].in_context;
                }
                pthread_mutex_unlock(&app->ipc.mu);

                PrRect del_r  = pr_rect(rr.x1 - 20.0f, rr.y0 + 4.0f, rr.x1 - 2.0f, rr.y1 - 4.0f);
                const char *plbl = in_context ? "In chat"
                                 : !is_loaded ? "Saved"
                                 : pr_rect_w(rr) < 240.0f ? "Next" : "Next message";
                float pw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 9.5f, plbl, strlen(plbl));
                PrRect pill_r = pr_rect(del_r.x0 - 18.0f - pw, rr.y0 + 4.0f, del_r.x0 - 4.0f, rr.y1 - 4.0f);
                PrRect hit_r  = pr_rect(rr.x0, rr.y0, pill_r.x0 - 4.0f, rr.y1);

                PrUiSignal sig = pr_ui_interact(ui, k, hit_r, sc.clip);
                if (sig.hovered) {
                    pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                    pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 4.0f, 0.0f, 0.5f);
                } else if (in_context) {
                    pr_plat_push_rect(ui->plat, rr, pr_rgba(0x3FB950, 0.08f), sc.clip, 4.0f, 0.0f, 0.5f);
                }
                if (sig.clicked) {
                    char fp[800];
                    snprintf(fp, sizeof(fp), "%s/%s", app->memories_dir, e->name);
                    pr_app_open_file(app, fp, e->name);
                }

                /* Display slug without .md extension for cleaner scan */
                size_t nlen = strlen(e->name);
                if (nlen > 3 && strcasecmp(e->name + nlen - 3, ".md") == 0) nlen -= 3;
                PrRect tclip = pr_rect_intersect(pr_rect(rr.x0 + 6.0f, rr.y0, pill_r.x0 - 6.0f, rr.y1), sc.clip);
                pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){rr.x0 + 8.0f, rr.y0 + 6.0f},
                                  in_context ? ui->theme.green : ui->theme.text, tclip, e->name, nlen);

                /* Click to load or unload: its text is in the chat, goes in with the next message, or is only saved */
                PrUiSignal psig = pr_ui_interact(ui, k ^ 0xA11CEULL, pill_r, sc.clip);
                if (psig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                if (psig.clicked) {
                    (void)pr_ipc_toggle_memory_load(&app->ipc, e->name);
                }
                PrColor pbg = in_context ? pr_rgba(0x3FB950, psig.hovered ? 0.28f : 0.16f)
                            : is_loaded  ? pr_rgba(0x58A6FF, psig.hovered ? 0.26f : 0.16f)
                                         : (psig.hovered ? ui->theme.bg_hover : ui->theme.bg_card);
                PrColor pbd = in_context ? pr_rgba(0x3FB950, 0.55f)
                            : is_loaded  ? pr_rgba(0x58A6FF, 0.55f) : ui->theme.border;
                PrColor pfg = in_context ? ui->theme.green
                            : is_loaded  ? ui->theme.blue : ui->theme.text_dim;
                pr_plat_push_rect(ui->plat, pill_r, pbg, sc.clip, 4.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pill_r, pbd, sc.clip, 4.0f, 1.0f, 0.5f);
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 9.5f,
                                  (PrVec2){pill_r.x0 + (pr_rect_w(pill_r) - pw) * 0.5f, pill_r.y0 + 4.5f},
                                  pfg, sc.clip, plbl, strlen(plbl));

                if (pr_ui_button(ui, k ^ 0xDE1EULL, del_r, sc.clip, "x", false)) {
                    snprintf(del_mem, sizeof(del_mem), "%s", e->name);
                }
            }
            y += 30.0f;
        }
    }
    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - list_r.y0 + 12.0f);

    if (del_mem[0]) {
        if (pr_ipc_delete_memory(&app->ipc, del_mem)) {
            pr_app_refresh_memories(app);
        }
    }
}

static void draw_view_search(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float pad = 8.0f;
    PrRect in_r = pr_rect(r.x0 + pad, r.y0 + 8.0f, r.x1 - pad - 54.0f, r.y0 + 34.0f);
    PrRect go_r = pr_rect(r.x1 - pad - 48.0f, r.y0 + 8.0f, r.x1 - pad, r.y0 + 34.0f);
    bool sub = pr_ui_text_edit(ui, pr_ui_hash("proj_search_edit"), in_r, clip, &app->search_input, "Search project... (Enter)", false);
    bool clk = pr_ui_button(ui, pr_ui_hash("proj_search_go"), go_r, clip, "Go", false);
    if ((sub || clk) && app->search_input.len > 0) {
        pr_app_run_search(app, app->search_input.buf);
    }

    char hdr[64];
    if (app->search_ran) snprintf(hdr, sizeof(hdr), "%d match%s%s", app->n_search_hits, app->n_search_hits == 1 ? "" : "es",
                                  app->search_more ? " shown, there are more" : "");
    else                 snprintf(hdr, sizeof(hdr), "Cmd+Shift+F to search workspace");
    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){r.x0 + pad, r.y0 + 40.0f}, ui->theme.text_dim, clip, hdr, strlen(hdr));

    PrRect list_r = pr_rect(r.x0, r.y0 + 58.0f, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_search"), list_r, clip, false);
    float y = list_r.y0 + 2.0f - sc.scroll_y;
    float row_h = 36.0f;
    for (int i = 0; i < app->n_search_hits; i++) {
        PrSearchHit *h = &app->search_hits[i];
        PrRect rr = pr_rect(list_r.x0 + 4.0f, y, list_r.x1 - 8.0f, y + row_h);
        if (rr.y1 >= sc.clip.y0 && rr.y0 <= sc.clip.y1) {
            uint64_t k = pr_ui_hash("shit") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
            PrUiSignal sig = pr_ui_interact(ui, k, rr, sc.clip);
            if (sig.hovered) {
                pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 3.0f, 0.0f, 0.5f);
            }
            if (sig.clicked) {
                char abs_p[1024];
                snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, h->rel);
                pr_app_open_file_at(app, abs_p, h->rel, h->line);
            }
            char loc[540];
            snprintf(loc, sizeof(loc), "%s:%d", h->rel, h->line);
            pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 10.5f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 3.0f}, ui->theme.blue, sc.clip, loc, strlen(loc));
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 18.0f}, ui->theme.text_muted, sc.clip, h->text, strlen(h->text));
        }
        y += row_h + 2.0f;
    }
    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - list_r.y0 + 12.0f);
}

/* Draw colored diff/preview lines inside an expanded RAD tool card */
static float draw_tool_preview_lines(PrUi *ui, PrVec2 origin, float max_w, PrRect clip,
                                     const char *text, size_t len, bool is_diff) {
    if (!text || len == 0) return 0.0f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, 11.0f);
    float y = origin.y;
    const char *p = text;
    const char *end = text + len;
    int lines = 0;
    while (p < end && lines < 36) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        PrColor col = ui->theme.text_muted;
        if (is_diff && ll > 0) {
            if (p[0] == '+' && (ll < 3 || p[1] != '+'))      col = ui->theme.green;
            else if (p[0] == '-' && (ll < 3 || p[1] != '-')) col = ui->theme.red;
            else if (p[0] == '@')                            col = ui->theme.blue;
            else if (p[0] == '-' || p[0] == '+')             col = ui->theme.amber;
        }
        float lh = pr_ui_draw_wrapped(ui, PR_FONT_MONO, 11.0f, (PrVec2){origin.x, y}, max_w, col, clip, p, ll);
        y += (lh > fm.line_height ? lh : fm.line_height);
        lines++;
        if (!nl) break;
        p = nl + 1;
    }
    if (p < end) {
        pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){origin.x, y}, ui->theme.text_dim, clip, "... (more lines)", 16);
        y += fm.line_height;
    }
    return y - origin.y;
}

static float measure_tool_preview_lines(PrUi *ui, float max_w, const char *text, size_t len) {
    if (!text || len == 0) return 0.0f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, 11.0f);
    float h = 0.0f;
    const char *p = text;
    const char *end = text + len;
    int lines = 0;
    while (p < end && lines < 36) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        float lh = pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.0f, max_w, p, ll);
        h += (lh > fm.line_height ? lh : fm.line_height);
        lines++;
        if (!nl) break;
        p = nl + 1;
    }
    if (p < end) h += fm.line_height;
    return h;
}

/* Extract up to 6 verified workspace-relative `path` or `path:line` citations (cached on PrTurn!) */
static int extract_verified_citations(const char *ws_root, const char *text, size_t len,
                                      PrTurnCite out[6]) {
    if (!ws_root || !text || len == 0) return 0;
    int count = 0;
    size_t i = 0;
    while (i < len && count < 6) {
        while (i < len && (isspace((unsigned char)text[i]) || strchr("`'\"()[]<>,;", text[i]))) i++;
        size_t s = i;
        while (i < len && !isspace((unsigned char)text[i]) && !strchr("`'\"()[]<>,;", text[i])) i++;
        size_t tok_len = i - s;
        if (tok_len < 3 || tok_len >= 250) continue;

        /* Trim trailing punctuation (e.g. "src/server.c:722.") */
        while (tok_len > 0 && (text[s + tok_len - 1] == '.' || text[s + tok_len - 1] == ':' || text[s + tok_len - 1] == '!')) {
            tok_len--;
        }
        if (tok_len < 3) continue;

        char cand[260];
        memcpy(cand, text + s, tok_len);
        cand[tok_len] = '\0';

        /* Quick filter: must contain '/' or a known file extension or Makefile */
        if (!strchr(cand, '/') && !strchr(cand, '.') && strcmp(cand, "Makefile") != 0) continue;
        if (strstr(cand, "://") != NULL) continue; /* skip URLs */

        int end_line = 0;
        int line = split_target_line(cand, cand, sizeof(cand), &end_line);
        if (cand[0] == '/' || strstr(cand, "..") != NULL) continue;

        /* Deduplicate */
        bool dup = false;
        for (int k = 0; k < count; k++) {
            if (strcmp(out[k].rel, cand) == 0 && out[k].line == line && out[k].end_line == end_line) { dup = true; break; }
        }
        if (dup) continue;

        char abs_p[1024];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", ws_root, cand);
        struct stat st;
        if (stat(abs_p, &st) == 0 && S_ISREG(st.st_mode)) {
            snprintf(out[count].rel, sizeof(out[count].rel), "%s", cand);
            out[count].line = line;
            out[count].end_line = end_line;
            count++;
        }
    }
    return count;
}

/* Nano reads the files on disk, so an open note is saved before a message goes to it */
static bool app_save_note_for_nano(PrApp *app) {
    if (!app->editor.dirty) return true;
    if (!pr_editor_save(&app->editor)) {
        pr_ipc_notice(&app->ipc, app->editor.conflict_on_disk
                                     ? "File changed on disk — click Reload or Force before sending"
                                     : "Failed to save open note — fix save error before sending");
        return false;
    }
    app->vault_idx.dirty = true;
    return true;
}

static bool app_send_message(PrApp *app, const char *text, const char *image_path, int image_page) {
    if (!app_save_note_for_nano(app)) return false;
    if (strcmp(text, "/reset") != 0) app_sync_session_ckpt(app, true);
    if (!pr_ipc_send_user_message_ex(&app->ipc, text, image_path, image_page)) return false;
    app->chat_scroll_to_bottom = true;
    return true;
}

/* Waiting text goes back in front of what is in the text box now */
static void app_give_back_waiting(PrApp *app, const char *text) {
    PrTextEdit *ed = &app->composer;
    bool more = ed->len > 0;
    ed->cursor = ed->sel_anchor = 0;
    pr_text_edit_insert(ed, text, strlen(text));
    if (more) pr_text_edit_insert(ed, "\n\n", 2);
    ed->cursor = ed->sel_anchor = ed->len;
}

/* Nano is done and text still waits: it is the next message, or goes back if Nano was stopped or failed */
static void app_send_waiting(PrApp *app) {
    pthread_mutex_lock(&app->ipc.mu);
    bool idle = !app->ipc.agent_busy && !app->ipc.turn_finished_flag;
    bool give_back = app->ipc.waiting_give_back;
    pthread_mutex_unlock(&app->ipc.mu);
    char *text = idle ? pr_ipc_take_waiting(&app->ipc) : NULL;
    if (!text) return;
    if (give_back || !app_send_message(app, text, NULL, 0)) app_give_back_waiting(app, text);
    free(text);
}

static void draw_view_conversation(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    app->conv_drop_rect = r;
    if (app->file_drag_active && !app->file_drag_is_dir &&
        pr_rect_contains(r, ui->mouse) && pr_rect_contains(clip, ui->mouse)) {
        app->file_drag_target = PR_FDROP_CHAT;
        pr_plat_push_rect(ui->plat, r, pr_rgba(0xEB5E43, 0.06f), clip, 0.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(r.x0 + 2.0f, r.y0 + 2.0f, r.x1 - 2.0f, r.y1 - 2.0f),
                          pr_rgba(0xEB5E43, 0.55f), clip, 6.0f, 1.5f, 0.5f);
    }
    float btn_w = 78.0f;
    float ed_w = pr_rect_w(r) - btn_w - 28.0f;
    float max_comp_h = fminf(220.0f, fmaxf(96.0f, pr_rect_h(r) * 0.42f));
    float ed_pref_h = pr_ui_text_edit_preferred_height(ui, &app->composer, ed_w, 48.0f, max_comp_h - 20.0f);
    float composer_h = ed_pref_h + 20.0f;

    /* Check if KV context is nearly full */
    pthread_mutex_lock(&app->ipc.mu);
    bool is_busy = app->ipc.agent_busy ||
                   app->ipc.state == PR_CONN_STREAMING ||
                   app->ipc.state == PR_CONN_PREFILLING ||
                   app->ipc.state == PR_CONN_TOOL_EXEC;
    uint32_t cur_pos = app->ipc.pos;
    uint32_t max_seq = app->ipc.max_seq ? app->ipc.max_seq : 32768u;
    bool kv_high = (app->ipc.sock_fd >= 0 && cur_pos >= (max_seq * 78u / 100u));
    char waiting[240] = {0}; /* its beginning; the row is one line */
    size_t waiting_len = app->ipc.waiting.len;
    bool waiting_goes_in = app->ipc.waiting_sending > 0;
    if (waiting_len > 0) snprintf(waiting, sizeof(waiting), "%s", app->ipc.waiting.data);
    bool memories_dirty = app->ipc.tools.memories_dirty;
    if (memories_dirty) app->ipc.tools.memories_dirty = false;
    pthread_mutex_unlock(&app->ipc.mu);

    if (memories_dirty) pr_app_refresh_memories(app);

    float warn_h = kv_high ? 32.0f : 0.0f;
    float wait_h = waiting_len > 0 ? 30.0f : 0.0f;
    PrRect log_r = pr_rect(r.x0, r.y0, r.x1, r.y1 - composer_h - wait_h - warn_h - 1.0f);
    PrRect warn_r = pr_rect(r.x0, r.y1 - composer_h - wait_h - warn_h, r.x1, r.y1 - composer_h - wait_h);
    PrRect wait_r = pr_rect(r.x0, r.y1 - composer_h - wait_h, r.x1, r.y1 - composer_h);
    PrRect comp_bar = pr_rect(r.x0, r.y1 - composer_h, r.x1, r.y1);

    /* Pending file jump / trace inspect / clipboard copy / link click (deferred until mutex released) */
    char jump_abs[1280] = {0}, jump_ttl[512] = {0};
    char click_link[512] = {0};
    char click_wikilink[160] = {0};
    int  jump_line = 0, jump_end_line = 0;
    int  inspect_turn = -1;
    char *copy_buf = NULL;
    size_t copy_len = 0;

    /* Scrollable message stream */
    pthread_mutex_lock(&app->ipc.mu);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_chat"), log_r, clip, is_busy);

    float pad = 16.0f;
    float avail_w = pr_rect_w(log_r) - 2.0f * pad - 12.0f;
    float max_w = fminf(780.0f, avail_w > 120.0f ? avail_w : 120.0f);
    float col_x0 = log_r.x0 + 0.5f * (pr_rect_w(log_r) - 12.0f - max_w);
    if (col_x0 < log_r.x0 + pad) col_x0 = log_r.x0 + pad;
    float col_x1 = col_x0 + max_w;
    float y = log_r.y0 + 16.0f - sc.scroll_y;

    if (app->ipc.n_turns == 0) {
        float hx = col_x0 + 8.0f;
        y += 28.0f;
        if (app->logo_img) {
            pr_plat_push_image(ui->plat, app->logo_img, pr_rect(hx, y, hx + 44.0f, y + 44.0f), sc.clip, 0.0f);
            pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 20.0f, (PrVec2){hx + 56.0f, y + 3.0f}, ui->theme.text, sc.clip, "Poisson Rouge", 13);
            const char *sub = "Local 95.2B Markdown & Research Workbench";
            pr_plat_draw_text(ui->plat, PR_FONT_UI, 12.5f, (PrVec2){hx + 56.0f, y + 27.0f}, ui->theme.text_muted, sc.clip, sub, strlen(sub));
            y += 62.0f;
        } else {
            pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 20.0f, (PrVec2){hx, y}, ui->theme.text, sc.clip, "Poisson Rouge", 13);
            y += 32.0f;
        }
        const char *hints =
            "Write in your Markdown vault with zero RAM overhead, or wake Nano when you want local 95B reasoning "
            "and sandboxed research tools.\n\n"
            "Cmd+N New Note   ·   Cmd+P Quick Open   ·   Cmd+E Preview   ·   Cmd+I X-Ray   ·   Cmd+K Menu";
        y += pr_ui_draw_wrapped(ui, PR_FONT_UI, 12.5f, (PrVec2){hx, y}, max_w - 24.0f,
                                ui->theme.text_dim, sc.clip, hints, strlen(hints)) + 24.0f;
    }

    for (int i = 0; i < app->ipc.n_turns; i++) {
        PrTurn *t = &app->ipc.turns[i];
        if (t->role == PR_TURN_USER) {
            float max_bw = floorf(max_w * 0.82f);
            if (max_bw < 180.0f) max_bw = max_w;
            /* Measure longest raw line so short prompts get a snug right-aligned chat bubble */
            float longest_line = 0.0f;
            if (t->text.data && t->text.len > 0) {
                size_t p = 0;
                while (p < t->text.len) {
                    size_t le = p;
                    while (le < t->text.len && t->text.data[le] != '\n') le++;
                    float lw = pr_plat_measure_text(ui->plat, PR_FONT_UI, 13.5f, t->text.data + p, le - p);
                    if (lw > longest_line) longest_line = lw;
                    p = (le < t->text.len) ? (le + 1) : t->text.len;
                }
            }
            float bw = ceilf(longest_line) + 32.0f;
            if (bw > max_bw) bw = max_bw;
            if (bw < 84.0f) bw = 84.0f;
            float text_w = bw - 28.0f;
            float th = pr_ui_measure_wrapped(ui, PR_FONT_UI, 13.5f, text_w, t->text.data, t->text.len);
            PrRect card = pr_rect(col_x1 - bw, y, col_x1, y + th + 20.0f);
            uint64_t uk = pr_ui_hash("sel_user") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
            if ((card.y1 >= sc.clip.y0 && card.y0 <= sc.clip.y1) || ui->text_sel.owner_key == uk) {
                /* Distinct coral-kissed twilight bubble so user prompts stand out clearly from tool/code cards */
                pr_plat_push_rect(ui->plat, card, pr_rgb(0x2E2332), sc.clip, 10.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, card, pr_rgba(0xEB5E43, 0.45f), sc.clip, 10.0f, 1.0f, 0.5f);
                pr_ui_draw_selectable_wrapped(ui, uk, PR_FONT_UI, 13.5f, (PrVec2){card.x0 + 14.0f, card.y0 + 9.0f},
                                              text_w, pr_rgb(0xF5F8FC), sc.clip, t->text.data, t->text.len);
            }
            y += pr_rect_h(card) + 14.0f;
        } else if (t->role == PR_TURN_SYSTEM_NOTE) {
            float th = pr_ui_measure_wrapped(ui, PR_FONT_MONO, 12.0f, max_w - 24.0f, t->text.data, t->text.len);
            PrRect card = pr_rect(col_x0, y, col_x1, y + th + 26.0f);
            uint64_t nk = pr_ui_hash("sel_sys") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
            if ((card.y1 >= sc.clip.y0 && card.y0 <= sc.clip.y1) || ui->text_sel.owner_key == nk) {
                pr_plat_push_rect(ui->plat, card, pr_rgb(0x16211E), sc.clip, 6.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(card.x0, card.y0, card.x0 + 2.5f, card.y1), ui->theme.green, sc.clip, 1.0f, 0.0f, 0.5f);
                pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 10.0f, (PrVec2){card.x0 + 12.0f, card.y0 + 6.0f},
                                  ui->theme.green, sc.clip, "COMPACTED HANDOFF", 17);
                pr_ui_draw_selectable_wrapped(ui, nk, PR_FONT_MONO, 12.0f, (PrVec2){card.x0 + 12.0f, card.y0 + 21.0f},
                                              max_w - 24.0f, ui->theme.text, sc.clip, t->text.data, t->text.len);
            }
            y += pr_rect_h(card) + 14.0f;
        } else {
            bool is_active_turn = (is_busy && i == app->ipc.n_turns - 1);

            /* 1. Compact live activity strip (active turn) OR quiet collapsible trace summary pill (finished turn) */
            if (is_active_turn) {
                char live_hdr[192] = "Thinking...";
                const char *preview_txt = NULL;
                size_t preview_len = 0;
                PrColor stripe = ui->theme.amber;

                int step_no = t->cur_step > 0 ? t->cur_step : 1;
                char args_buf[180] = {0};
                if (t->streaming_tools.len > 0) {
                    stripe = ui->theme.purple;
                    PrToolCall scalls[2];
                    int nsc = pr_parse_tool_calls(t->streaming_tools.data, scalls, 2);
                    if (nsc > 0) {
                        snprintf(live_hdr, sizeof(live_hdr), "STEP %d  STREAMING TOOL: %s%s",
                                 step_no, scalls[0].name, scalls[0].complete ? "" : "...");
                        if (scalls[0].args_json.data && scalls[0].args_json.len > 0) {
                            size_t ncopy = scalls[0].args_json.len < sizeof(args_buf) - 1
                                               ? scalls[0].args_json.len : sizeof(args_buf) - 1;
                            memcpy(args_buf, scalls[0].args_json.data, ncopy);
                            args_buf[ncopy] = '\0';
                            preview_txt = args_buf;
                            preview_len = ncopy;
                        }
                    } else {
                        snprintf(live_hdr, sizeof(live_hdr), "STEP %d  STREAMING TOOL...", step_no);
                    }
                    for (int si = 0; si < nsc; si++) pr_tool_call_free(&scalls[si]);
                } else if (app->ipc.state == PR_CONN_TOOL_EXEC && t->n_tool_execs > 0) {
                    stripe = ui->theme.purple;
                    PrToolExec *last_te = &t->tool_execs[t->n_tool_execs - 1];
                    snprintf(live_hdr, sizeof(live_hdr), "STEP %d  RUNNING %s (%s)",
                             step_no, last_te->name, last_te->summary);
                } else if (t->active_think_idx >= 0 && t->active_think_idx < t->n_trace) {
                    PrTraceItem *ti = &t->trace[t->active_think_idx];
                    snprintf(live_hdr, sizeof(live_hdr), "STEP %d  THINKING (%u tok)...", step_no, ti->tokens);
                    preview_txt = ti->text.data;
                    preview_len = ti->text.len;
                } else if (app->ipc.state == PR_CONN_PREFILLING) {
                    stripe = ui->theme.blue;
                    pr_ipc_activity_locked(&app->ipc, live_hdr, sizeof(live_hdr));
                }

                /* Show compact tail of live thought / tool args (max ~150 chars so chat stays steady) */
                char tail_buf[180] = {0};
                if (preview_txt && preview_len > 0) {
                    size_t start = (preview_len > 150) ? (preview_len - 150) : 0;
                    while (start > 0 && start < preview_len && ((unsigned char)preview_txt[start] & 0xC0u) == 0x80u) start++;
                    size_t out_i = 0;
                    if (start > 0) { tail_buf[out_i++] = '.'; tail_buf[out_i++] = '.'; tail_buf[out_i++] = '.'; }
                    for (size_t k = start; k < preview_len && out_i + 1 < sizeof(tail_buf); k++) {
                        char ch = preview_txt[k];
                        tail_buf[out_i++] = (ch == '\n' || ch == '\r' || ch == '\t') ? ' ' : ch;
                    }
                    tail_buf[out_i] = '\0';
                }

                float card_h = tail_buf[0] ? 48.0f : 28.0f;
                PrRect lc = pr_rect(col_x0, y, col_x1, y + card_h);
                if (lc.y1 >= sc.clip.y0 && lc.y0 <= sc.clip.y1) {
                    pr_plat_push_rect(ui->plat, lc, ui->theme.bg_card, sc.clip, 6.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(lc.x0, lc.y0 + 4.0f, lc.x0 + 2.5f, lc.y1 - 4.0f), stripe, sc.clip, 1.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, lc, ui->theme.border, sc.clip, 6.0f, 1.0f, 0.5f);
                    PrRect hclip = pr_rect_intersect(pr_rect(lc.x0 + 10.0f, lc.y0, lc.x1 - 68.0f, lc.y0 + 24.0f), sc.clip);
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, (PrVec2){lc.x0 + 10.0f, lc.y0 + 6.0f},
                                      stripe, hclip, live_hdr, strlen(live_hdr));
                    PrRect tr_btn = pr_rect(lc.x1 - 60.0f, lc.y0 + 4.0f, lc.x1 - 6.0f, lc.y0 + 22.0f);
                    if (pr_ui_button(ui, pr_ui_hash("live_trace") ^ (uint64_t)i, tr_btn, sc.clip, "Trace", false)) {
                        inspect_turn = i;
                    }
                    if (tail_buf[0]) {
                        PrRect tclip = pr_rect_intersect(pr_rect(lc.x0 + 10.0f, lc.y0 + 24.0f, lc.x1 - 10.0f, lc.y1 - 4.0f), sc.clip);
                        pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){lc.x0 + 10.0f, lc.y0 + 26.0f},
                                          ui->theme.text_muted, tclip, tail_buf, strlen(tail_buf));
                    }
                }
                y += card_h + 6.0f;
            } else if (t->n_trace > 0 || t->think_toks > 0 || t->n_tool_execs > 0) {
                /* Quiet 1-line summary pill above finished answer (click to open full step-by-step Trace) */
                int max_step = 1;
                for (int k = 0; k < t->n_trace; k++) {
                    if (t->trace[k].step > max_step) max_step = t->trace[k].step;
                }
                char tools_list[128] = {0};
                int shown_tools = 0;
                for (int ti = 0; ti < t->n_tool_execs && shown_tools < 4; ti++) {
                    if (shown_tools > 0) strncat(tools_list, ", ", sizeof(tools_list) - strlen(tools_list) - 1);
                    strncat(tools_list, t->tool_execs[ti].name, sizeof(tools_list) - strlen(tools_list) - 1);
                    shown_tools++;
                }
                if (t->n_tool_execs > 4) {
                    char more_s[24];
                    snprintf(more_s, sizeof(more_s), " +%d", t->n_tool_execs - 4);
                    strncat(tools_list, more_s, sizeof(tools_list) - strlen(tools_list) - 1);
                }

                char sum_line[256];
                if (t->n_tool_execs > 0 && t->think_toks > 0) {
                    snprintf(sum_line, sizeof(sum_line), "%d step%s  ·  %s  ·  %u think tok",
                             max_step, max_step > 1 ? "s" : "", tools_list, t->think_toks);
                } else if (t->n_tool_execs > 0) {
                    snprintf(sum_line, sizeof(sum_line), "%d step%s  ·  %s",
                             max_step, max_step > 1 ? "s" : "", tools_list);
                } else {
                    snprintf(sum_line, sizeof(sum_line), "Reasoned (%u think tok)", t->think_toks);
                }

                PrRect bar = pr_rect(col_x0, y, col_x1, y + 24.0f);
                if (bar.y1 >= sc.clip.y0 && bar.y0 <= sc.clip.y1) {
                    uint64_t bk = pr_ui_hash("turn_trace_bar") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
                    PrUiSignal bsig = pr_ui_interact(ui, bk, bar, sc.clip);
                    if (bsig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                    if (bsig.clicked) inspect_turn = i;

                    pr_plat_push_rect(ui->plat, bar, bsig.hovered ? ui->theme.bg_hover : ui->theme.bg_card, sc.clip, 5.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, bar, ui->theme.border, sc.clip, 5.0f, 1.0f, 0.5f);
                    PrRect sclip = pr_rect_intersect(pr_rect(bar.x0 + 10.0f, bar.y0, bar.x1 - 66.0f, bar.y1), sc.clip);
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){bar.x0 + 10.0f, bar.y0 + 5.0f},
                                      ui->theme.text_muted, sclip, sum_line, strlen(sum_line));
                    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 10.5f, (PrVec2){bar.x1 - 52.0f, bar.y0 + 5.0f},
                                      bsig.hovered ? ui->theme.text : ui->theme.text_dim, sc.clip, "Trace >", 7);
                }
                y += 30.0f;
            }

            /* 2. Assistant answer (all tool calls including edit_file diffs live cleanly inside Trace >) */
            if (t->text.len > 0) {
                uint64_t ak = pr_ui_hash("sel_asst") ^ ((uint64_t)(i + 1) * 0x517CC1B727220A95ULL);
                PrMdState mds = { .enable_code_copy = true, .enable_wikilinks = true };
                float ah = pr_ui_draw_markdown(ui, ak, (PrVec2){col_x0 + 4.0f, y},
                                               max_w - 8.0f, sc.clip, t->text.data, t->text.len, &mds);
                if (mds.clicked_link[0]) snprintf(click_link, sizeof(click_link), "%s", mds.clicked_link);
                if (mds.hovered_link[0]) app_handle_md_link_hover(app, mds.hovered_link, mds.hovered_link_rect);
                if (mds.clicked_wikilink[0]) snprintf(click_wikilink, sizeof(click_wikilink), "%s", mds.clicked_wikilink);
                if (mds.hovered_wikilink[0]) app_report_hover_peek(app, mds.hovered_wikilink, 0, 0, true, mds.hovered_wikilink_rect);
                y += ah + 8.0f;
            }

            /* 5. Clickable verified `path:line` citation chips (cached per turn -> 0 stat() in steady frames!) + Copy button */
            if (t->text.len > 0) {
                if (t->citations_text_len != t->text.len && (!is_busy || i < app->ipc.n_turns - 1)) {
                    t->n_citations = extract_verified_citations(app->workspace_root, t->text.data, t->text.len, t->citations);
                    t->citations_text_len = t->text.len;
                }
                float cx = col_x0 + 4.0f;
                bool drew_row = false;
                for (int ci = 0; ci < t->n_citations; ci++) {
                    char clbl[296];
                    if (t->citations[ci].line > 0 && t->citations[ci].end_line > t->citations[ci].line) {
                        snprintf(clbl, sizeof(clbl), "%s:%d-%d", t->citations[ci].rel, t->citations[ci].line, t->citations[ci].end_line);
                    } else if (t->citations[ci].line > 0) {
                        snprintf(clbl, sizeof(clbl), "%s:%d", t->citations[ci].rel, t->citations[ci].line);
                    } else {
                        snprintf(clbl, sizeof(clbl), "%s", t->citations[ci].rel);
                    }
                    float cw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 10.5f, clbl, strlen(clbl)) + 16.0f;
                    if (cx + cw > col_x1 - 64.0f && drew_row) {
                        cx = col_x0 + 4.0f;
                        y += 22.0f;
                    }
                    PrRect cr = pr_rect(cx, y, cx + cw, y + 19.0f);
                    uint64_t ck = pr_ui_hash("cite") ^ ((uint64_t)(i * 16 + ci + 1) * 0x517CC1B727220A95ULL);
                    if (pr_ui_pill(ui, ck, cr, sc.clip, clbl, ui->theme.bg_card, ui->theme.text_muted)) {
                        snprintf(jump_abs, sizeof(jump_abs), "%s/%s", app->workspace_root, t->citations[ci].rel);
                        snprintf(jump_ttl, sizeof(jump_ttl), "%s", t->citations[ci].rel);
                        jump_line = t->citations[ci].line;
                        jump_end_line = t->citations[ci].end_line;
                    }
                    bool cbl = (pr_rect_w(ui->blacklist_rect) > 0.0f && pr_rect_contains(ui->blacklist_rect, ui->mouse));
                    if (!cbl && pr_rect_contains(cr, ui->mouse) && pr_rect_contains(sc.clip, ui->mouse)) {
                        app_report_hover_peek(app, t->citations[ci].rel, t->citations[ci].line, t->citations[ci].end_line, false, cr);
                    }
                    cx += cw + 6.0f;
                    drew_row = true;
                }
                if (t->tok_s > 0.0f) {
                    PrRect copy_r = pr_rect(col_x1 - 52.0f, y, col_x1, y + 19.0f);
                    uint64_t cpk = pr_ui_hash("copy_ans") ^ ((uint64_t)(i + 1) * 1315423911ULL);
                    if (pr_ui_button(ui, cpk, copy_r, sc.clip, "Copy", false)) {
                        free(copy_buf);
                        copy_buf = malloc(t->text.len + 1);
                        if (copy_buf) {
                            memcpy(copy_buf, t->text.data, t->text.len);
                            copy_buf[t->text.len] = '\0';
                            copy_len = t->text.len;
                        }
                    }
                    drew_row = true;
                }
                if (drew_row) y += 24.0f;
            }

            /* 6. Turn footer telemetry */
            if (t->tok_s > 0.0f) {
                char ft[192];
                if (t->tool_gc_evicted > 0) {
                    snprintf(ft, sizeof(ft), "%ut @ %.1f tok/s | prefill %.0fms | spec %u/%u | hit %.0f%% | tool_gc -%ut | kv [%u..%u]",
                             t->generated, t->tok_s, t->prefill_ms, t->spec_acc, t->spec_prop,
                             t->hit_pct, t->tool_gc_evicted, t->kv_start, t->kv_end);
                } else {
                    snprintf(ft, sizeof(ft), "%ut @ %.1f tok/s | prefill %.0fms | spec %u/%u | hit %.0f%% | kv [%u..%u]",
                             t->generated, t->tok_s, t->prefill_ms, t->spec_acc, t->spec_prop,
                             t->hit_pct, t->kv_start, t->kv_end);
                }
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){col_x0 + 4.0f, y},
                                  ui->theme.text_dim, sc.clip, ft, strlen(ft));
                y += 20.0f;
            }
            y += 10.0f;
        }
    }
    pthread_mutex_unlock(&app->ipc.mu);

    float chat_total_h = (y + sc.scroll_y) - log_r.y0 + 18.0f;
    if (app->chat_scroll_to_bottom) {
        PrWidgetSlot *sl = pr_ui_slot(ui, sc.key);
        float max_s = chat_total_h - pr_rect_h(sc.rect);
        if (max_s < 0.0f) max_s = 0.0f;
        sl->scroll_target_y = sl->scroll_y = max_s;
        sl->stick_bottom = true;
        app->chat_scroll_to_bottom = false;
        pr_plat_request_anim(ui->plat);
    }
    pr_ui_scroll_end(ui, &sc, chat_total_h);

    if (jump_abs[0]) pr_app_open_file_range(app, jump_abs, jump_ttl, jump_line, jump_end_line);
    if (click_link[0]) app_handle_md_link_click(app, click_link);
    if (click_wikilink[0]) app_handle_wikilink_click(app, click_wikilink);
    if (inspect_turn >= 0) {
        app->trace_live = false;
        app->trace_turn_idx = inspect_turn;
        app->hide_right = false;
        app_focus_view(app, VIEW_TRACE);
    }
    if (copy_buf) {
        pr_plat_clipboard_set(copy_buf, copy_len);
        free(copy_buf);
    }

    /* Inline Context-Nearly-Full Warning Banner with 1-click Compact Now */
    if (kv_high) {
        pr_plat_push_rect(ui->plat, warn_r, pr_rgb(0x241D14), clip, 0.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(warn_r.x0, warn_r.y0, warn_r.x1, warn_r.y0 + 1.5f), ui->theme.amber, clip, 0.0f, 0.0f, 0.5f);
        char wmsg[160];
        snprintf(wmsg, sizeof(wmsg), "Context %u / %u (%.0f%%) — compact to keep tools running",
                 cur_pos, max_seq, 100.0f * (float)cur_pos / (float)max_seq);
        PrRect wclip = pr_rect_intersect(pr_rect(warn_r.x0 + 10.0f, warn_r.y0, warn_r.x1 - 178.0f, warn_r.y1), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, (PrVec2){warn_r.x0 + 10.0f, warn_r.y0 + 8.0f},
                          ui->theme.amber, wclip, wmsg, strlen(wmsg));
        if (!is_busy) {
            if (pr_ui_button(ui, pr_ui_hash("chat_compact_now"), pr_rect(warn_r.x1 - 170.0f, warn_r.y0 + 4.0f, warn_r.x1 - 74.0f, warn_r.y1 - 4.0f),
                             clip, "Compact Now", true)) {
                app_sync_session_ckpt(app, true);
                pr_ipc_compact(&app->ipc);
            }
            if (pr_ui_button(ui, pr_ui_hash("chat_reset_kv"), pr_rect(warn_r.x1 - 68.0f, warn_r.y0 + 4.0f, warn_r.x1 - 10.0f, warn_r.y1 - 4.0f),
                             clip, "Reset", false)) {
                pr_ipc_reset(&app->ipc);
            }
        }
    }

    /* Text written while Nano works, until it goes in */
    if (waiting_len > 0) {
        pr_plat_push_rect(ui->plat, wait_r, pr_rgb(0x2E2332), clip, 0.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(wait_r.x0, wait_r.y0, wait_r.x1, wait_r.y0 + 1.0f), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
        for (char *c = waiting; *c; c++) if (*c == '\n') *c = ' ';
        const char *label = waiting_goes_in ? "Going in now:" : "After this step:";
        float lw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, label, strlen(label));
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){wait_r.x0 + 12.0f, wait_r.y0 + 7.0f},
                          ui->theme.accent, pr_rect_intersect(wait_r, clip), label, strlen(label));
        PrRect wclip = pr_rect_intersect(pr_rect(wait_r.x0 + 20.0f + lw, wait_r.y0, wait_r.x1 - 96.0f, wait_r.y1), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.5f, (PrVec2){wait_r.x0 + 20.0f + lw, wait_r.y0 + 7.0f},
                          ui->theme.text, wclip, waiting, strlen(waiting));
        if (!waiting_goes_in &&
            pr_ui_button(ui, pr_ui_hash("wait_take_back"), pr_rect(wait_r.x1 - 88.0f, wait_r.y0 + 4.0f, wait_r.x1 - 10.0f, wait_r.y1 - 4.0f),
                         clip, "Take back", false)) {
            char *text = pr_ipc_take_waiting(&app->ipc);
            if (text) app_give_back_waiting(app, text);
            free(text);
            ui->focus_key = pr_ui_hash("composer_edit");
        }
    }

    /* Bottom Prompt Composer (with optional attached image chip for Vision) */
    bool has_att = (app->attached_image_path[0] != '\0');
    float att_h = has_att ? 26.0f : 0.0f;
    if (has_att) {
        PrRect att_r = pr_rect(comp_bar.x0, comp_bar.y0 - att_h, comp_bar.x1, comp_bar.y0);
        pr_plat_push_rect(ui->plat, att_r, pr_rgb(0x161E29), clip, 0.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(att_r.x0, att_r.y0, att_r.x1, att_r.y0 + 1.0f), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
        const char *bn = strrchr(app->attached_image_path, '/');
        bn = bn ? (bn + 1) : app->attached_image_path;
        char albl[300];
        if (app->attached_image_page > 0) snprintf(albl, sizeof(albl), "IMG: %s (p.%d)", bn, app->attached_image_page);
        else                              snprintf(albl, sizeof(albl), "IMG: %s", bn);
        float aw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 10.5f, albl, strlen(albl)) + 16.0f;
        pr_ui_pill(ui, 0, pr_rect(att_r.x0 + 10.0f, att_r.y0 + 3.0f, att_r.x0 + 10.0f + aw, att_r.y1 - 3.0f),
                   clip, albl, pr_rgba(0xB69AF7, 0.18f), ui->theme.purple);
        if (pr_ui_button(ui, pr_ui_hash("att_clear"), pr_rect(att_r.x0 + 16.0f + aw, att_r.y0 + 3.0f, att_r.x0 + 38.0f + aw, att_r.y1 - 3.0f),
                         clip, "x", false)) {
            app->attached_image_path[0] = '\0';
            app->attached_image_page = 0;
        }
    }

    pr_plat_push_rect(ui->plat, comp_bar, ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(comp_bar.x0, comp_bar.y0, comp_bar.x1, comp_bar.y0 + 1.0f), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    PrRect ed_r = pr_rect(comp_bar.x0 + 10.0f, comp_bar.y0 + 10.0f, comp_bar.x1 - btn_w - 18.0f, comp_bar.y1 - 10.0f);
    PrRect send_r = pr_rect(comp_bar.x1 - btn_w - 10.0f, comp_bar.y1 - 58.0f, comp_bar.x1 - 10.0f, comp_bar.y1 - 10.0f);

    bool submitted = pr_ui_text_edit(ui, pr_ui_hash("composer_edit"), ed_r, clip, &app->composer,
                                     is_busy ? "Add a message: Nano reads it after the current step (Enter)"
                                             : "Ask Nano... (Enter send, Shift+Enter newline, /compact, Cmd+K)", true);
    bool send_clicked = pr_ui_button(ui, pr_ui_hash("btn_send"), send_r, clip, is_busy ? "Stop" : "Send", true);

    if (send_clicked && is_busy) {
        pr_ipc_cancel(&app->ipc);
    } else if (submitted && is_busy && app->composer.len > 0) {
        if (has_att) {
            pr_ipc_notice(&app->ipc, "An image can only go in when Nano is done");
        } else if (app_save_note_for_nano(app) && pr_ipc_queue_message(&app->ipc, app->composer.buf)) {
            pr_text_edit_clear(&app->composer);
        }
    } else if ((submitted || send_clicked) && !is_busy && app->composer.len > 0) {
        if (app_send_message(app, app->composer.buf, app->attached_image_path, app->attached_image_page)) {
            pr_text_edit_clear(&app->composer);
            app->attached_image_path[0] = '\0';
            app->attached_image_page = 0;
        }
    }
}

static bool line_contains_ci(const char *s, size_t slen, const char *ned, size_t nlen) {
    if (!ned || nlen == 0 || slen < nlen) return false;
    for (size_t i = 0; i + nlen <= slen; i++) {
        size_t k = 0;
        while (k < nlen && tolower((unsigned char)s[i + k]) == tolower((unsigned char)ned[k])) k++;
        if (k == nlen) return true;
    }
    return false;
}

/* ---------- Lightweight RAD-Style View Rules (extensible seam for future Graph/3D/Lua views) ---------- */

typedef struct {
    PrViewerMode mode;
    const char  *name;
    bool (*matches)(const PrApp *app);
    void (*on_activate)(PrApp *app);
    void (*draw_toolbar)(PrApp *app, PrRect hdr, PrRect clip, float *io_rx);
    void (*format_title)(const PrApp *app, char *out, size_t cap);
    void (*draw_body)(PrApp *app, PrRect body, PrRect clip);
} PrViewRule;

static bool vrule_is_text_like(const PrApp *app) {
    return app->viewer_title[0] != '\0' &&
           app->viewer_mode != PR_VIEWER_IMAGE && app->viewer_mode != PR_VIEWER_HEX;
}

/* Rule 1: Native Editable Markdown / Code Editor */
static bool vrule_text_matches(const PrApp *app) { return vrule_is_text_like(app); }
static void vrule_text_activate(PrApp *app) {
    if (app->viewer_abs_path[0] && strcmp(app->editor.abs_path, app->viewer_abs_path) != 0) {
        (void)pr_editor_load_file(&app->editor, app->viewer_abs_path, app->viewer_title, 0);
        app_sync_active_editor_hint(app);
    }
}
static void vrule_text_toolbar(PrApp *app, PrRect hdr, PrRect clip, float *io_rx) {
    PrUi *ui = &app->ui;
    float by0 = hdr.y0 + 4.0f, by1 = hdr.y1 - 5.0f;
    float rx = *io_rx;
    if (!app->viewer_title[0]) return;
    if (pr_ui_button(ui, pr_ui_hash("fv_find"), pr_rect(rx - 44.0f, by0, rx, by1), clip, "Find", app->viewer_find_open)) {
        app->viewer_find_open = !app->viewer_find_open;
        if (app->viewer_find_open) ui->focus_key = pr_ui_hash("fv_find_edit");
    }
    rx -= 48.0f;
    const char *save_lbl = app->editor.read_only ? "RO >2M"
                         : (app->editor.conflict_on_disk ? "Force*"
                         : (app->editor.dirty ? "Save*" : "Save"));
    float save_w = (app->editor.read_only || app->editor.conflict_on_disk) ? 58.0f : 48.0f;
    if (pr_ui_button(ui, pr_ui_hash("fv_save"), pr_rect(rx - save_w, by0, rx, by1), clip,
                     save_lbl, app->editor.dirty || app->editor.conflict_on_disk)) {
        if (!app->editor.read_only) {
            bool ok = app->editor.conflict_on_disk ? pr_editor_save_force(&app->editor)
                                                   : pr_editor_save(&app->editor);
            if (ok) app->vault_idx.dirty = true;
        }
    }
    rx -= (save_w + 6.0f);
    if (app->editor.conflict_on_disk) {
        if (pr_ui_button(ui, pr_ui_hash("fv_reload"), pr_rect(rx - 54.0f, by0, rx, by1), clip, "Reload", false)) {
            if (pr_editor_reload_from_disk(&app->editor)) app->vault_idx.dirty = true;
        }
        rx -= 60.0f;
    }
    if (app->editor.is_markdown) {
        static const char *MODE_LBLS[3] = { "Edit", "Split", "Preview" };
        static const PrEditMode MODE_VALS[3] = { PR_EDIT_SOURCE, PR_EDIT_SPLIT, PR_EDIT_PREVIEW };
        int act_m = (app->editor.mode == PR_EDIT_SOURCE) ? 0 : (app->editor.mode == PR_EDIT_SPLIT ? 1 : 2);
        float seg_w = 156.0f;
        int picked = pr_ui_segmented(ui, pr_ui_hash("fv_md_seg"), pr_rect(rx - seg_w, by0, rx, by1),
                                     clip, MODE_LBLS, 3, act_m);
        if (picked >= 0) app->editor.mode = MODE_VALS[picked];
        rx -= (seg_w + 10.0f);
    }
    *io_rx = rx;
}
static void vrule_text_title(const PrApp *app, char *out, size_t cap) {
    if (app->viewer_title[0]) {
        const char *tag = app->editor.truncated_on_load ? " [read-only >2 MiB]"
                        : (app->editor.conflict_on_disk ? " [disk changed!]"
                        : (app->editor.save_failed ? " [save failed!]"
                        : (app->editor.dirty ? " *" : "")));
        snprintf(out, cap, "%s%s", app->viewer_title, tag);
    }
    else snprintf(out, cap, "Editor — Cmd+N new note, Cmd+P quick open, or pick a file");
}
static void vrule_text_body(PrApp *app, PrRect body, PrRect clip) {
    PrUi *ui = &app->ui;
    if (!app->viewer_title[0]) {
        const char *empty = "No note open.\n\nPress Cmd+N (or click + in Files) to create a Markdown note,\nCmd+P to quick-open any file, or Wake Nano for local 95B AI help.";
        pr_ui_draw_wrapped(ui, PR_FONT_UI, 13.0f, (PrVec2){body.x0 + 24.0f, body.y0 + 24.0f},
                           pr_rect_w(body) - 48.0f, ui->theme.text_muted, clip, empty, strlen(empty));
        return;
    }
    const char *fq = (app->viewer_find_open && app->viewer_find_input.len > 0) ? app->viewer_find_input.buf : NULL;
    PrEditorEvent eev = pr_editor_draw(&app->editor, ui, pr_ui_hash("md_editor"), body, clip, fq);
    if (eev.saved) app->vault_idx.dirty = true;
    if (eev.hovered_wikilink[0]) {
        app_report_hover_peek(app, eev.hovered_wikilink, 0, 0, true, eev.hovered_wikilink_rect);
    }
    if (eev.hovered_link[0]) {
        app_handle_md_link_hover(app, eev.hovered_link, eev.hovered_link_rect);
    }
    if (eev.clicked_link[0]) {
        app_handle_md_link_click(app, eev.clicked_link);
    }
    if (eev.clicked_wikilink[0]) {
        app_handle_wikilink_click(app, eev.clicked_wikilink);
    }
}

/* Rule 2: Full-Color Retina Image & PDF Page Viewer */
static bool vrule_image_matches(const PrApp *app) { return app->viewer_mode == PR_VIEWER_IMAGE && app->viewer_img != NULL; }
static void vrule_image_toolbar(PrApp *app, PrRect hdr, PrRect clip, float *io_rx) {
    PrUi *ui = &app->ui;
    float by0 = hdr.y0 + 4.0f, by1 = hdr.y1 - 5.0f;
    float rx = *io_rx;
    if (!app->viewer_img) return;
    if (pr_ui_button(ui, pr_ui_hash("fv_attach"), pr_rect(rx - 104.0f, by0, rx, by1), clip, "Attach to Chat", true)) {
        strncpy(app->attached_image_path, app->viewer_abs_path, sizeof(app->attached_image_path) - 1);
        app->attached_image_page = (app->viewer_pdf_total > 1) ? app->viewer_pdf_page : 0;
        app_focus_view(app, VIEW_CONVERSATION);
        ui->focus_key = pr_ui_hash("composer_edit");
    }
    rx -= 110.0f;
    if (pr_ui_button(ui, pr_ui_hash("fv_zplus"), pr_rect(rx - 24.0f, by0, rx, by1), clip, "+", false)) {
        app->viewer_zoom = fminf(app->viewer_zoom * 1.25f, 4.0f);
    }
    rx -= 28.0f;
    if (pr_ui_button(ui, pr_ui_hash("fv_zfit"), pr_rect(rx - 32.0f, by0, rx, by1), clip, "Fit", false)) {
        app->viewer_zoom = 1.0f;
    }
    rx -= 36.0f;
    if (pr_ui_button(ui, pr_ui_hash("fv_zminus"), pr_rect(rx - 24.0f, by0, rx, by1), clip, "-", false)) {
        app->viewer_zoom = fmaxf(app->viewer_zoom * 0.8f, 0.25f);
    }
    rx -= 32.0f;
    if (app->viewer_pdf_total > 1) {
        if (pr_ui_button(ui, pr_ui_hash("fv_pnext"), pr_rect(rx - 24.0f, by0, rx, by1), clip, ">", false)) {
            app_load_viewer_pdf_page(app, app->viewer_pdf_page + 1);
        }
        rx -= 28.0f;
        if (pr_ui_button(ui, pr_ui_hash("fv_pprev"), pr_rect(rx - 24.0f, by0, rx, by1), clip, "<", false)) {
            app_load_viewer_pdf_page(app, app->viewer_pdf_page - 1);
        }
        rx -= 30.0f;
    }
    *io_rx = rx;
}
static void vrule_image_title(const PrApp *app, char *out, size_t cap) {
    if (app->viewer_pdf_total > 1) {
        snprintf(out, cap, "%s  [Page %d/%d | %dx%d | %.0f%%]",
                 app->viewer_title, app->viewer_pdf_page, app->viewer_pdf_total,
                 app->viewer_img_w, app->viewer_img_h, (double)(app->viewer_zoom * 100.0f));
    } else {
        snprintf(out, cap, "%s  [%dx%d | %.0f%%]",
                 app->viewer_title, app->viewer_img_w, app->viewer_img_h, (double)(app->viewer_zoom * 100.0f));
    }
}
static void vrule_image_body(PrApp *app, PrRect body, PrRect clip) {
    PrUi *ui = &app->ui;
    if (!app->viewer_img) return;
    pr_plat_push_rect(ui->plat, body, ui->theme.bg_input, clip, 0.0f, 0.0f, 0.5f);
    float bw = pr_rect_w(body) - 32.0f;
    float bh = pr_rect_h(body) - 32.0f;
    if (bw > 20.0f && bh > 20.0f && app->viewer_img_w > 0 && app->viewer_img_h > 0) {
        float sx = bw / (float)app->viewer_img_w;
        float sy = bh / (float)app->viewer_img_h;
        float fit = (sx < sy ? sx : sy) * app->viewer_zoom;
        float dw = (float)app->viewer_img_w * fit;
        float dh = (float)app->viewer_img_h * fit;
        float ix = body.x0 + 0.5f * (pr_rect_w(body) - dw);
        float iy = body.y0 + 0.5f * (pr_rect_h(body) - dh);
        PrRect dst = pr_rect(ix, iy, ix + dw, iy + dh);
        pr_plat_push_image(ui->plat, app->viewer_img, dst, pr_rect_intersect(body, clip), 4.0f);
        pr_plat_push_rect(ui->plat, dst, ui->theme.border, pr_rect_intersect(body, clip), 4.0f, 1.0f, 0.5f);
    }
}

/* Rule 3: CSV / TSV Column Table Inspector */
static bool vrule_table_matches(const PrApp *app) {
    return vrule_is_text_like(app) &&
           (has_ext_ci(app->viewer_title, ".csv") || has_ext_ci(app->viewer_title, ".tsv"));
}
static void vrule_table_body(PrApp *app, PrRect body, PrRect clip) {
    PrUi *ui = &app->ui;
    if (app->viewer_text.len == 0) return;
    char sep = has_ext_ci(app->viewer_title, ".tsv") ? '\t' : ',';
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_viewer"), body, clip, false);
    float y = body.y0 + 6.0f - sc.scroll_y;
    float row_h = 22.0f;
    const char *p = app->viewer_text.data, *end = p + app->viewer_text.len;
    int ridx = 0;
    while (p < end && ridx < 500) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (ll > 0 && p[ll - 1] == '\r') ll--;
        if (y + row_h >= sc.clip.y0 && y <= sc.clip.y1) {
            PrRect rr = pr_rect(body.x0 + 6.0f, y, body.x1 - 12.0f, y + row_h);
            if (ridx == 0) pr_plat_push_rect(ui->plat, rr, ui->theme.bg_card, sc.clip, 2.0f, 0.0f, 0.5f);
            else if (ridx % 2 == 0) pr_plat_push_rect(ui->plat, rr, pr_rgba(0x7EB0F5, 0.035f), sc.clip, 0.0f, 0.0f, 0.5f);
            const char *cp = p, *cend = p + ll;
            int col = 0;
            float col_w = fmaxf(90.0f, (pr_rect_w(rr) - 12.0f) / 6.0f);
            while (cp <= cend && col < 8) {
                const char *next = memchr(cp, sep, (size_t)(cend - cp));
                size_t cl = next ? (size_t)(next - cp) : (size_t)(cend - cp);
                PrRect cc = pr_rect_intersect(pr_rect(rr.x0 + 6.0f + col * col_w, y, rr.x0 + (col + 1) * col_w - 4.0f, y + row_h), sc.clip);
                pr_plat_draw_text(ui->plat, ridx == 0 ? PR_FONT_MONO_BOLD : PR_FONT_MONO, 11.0f,
                                  (PrVec2){rr.x0 + 6.0f + col * col_w, y + 4.0f},
                                  ridx == 0 ? ui->theme.text : ui->theme.text_muted, cc, cp, cl);
                col++;
                if (!next) break;
                cp = next + 1;
            }
        }
        y += row_h;
        ridx++;
        if (!nl) break;
        p = nl + 1;
    }
    pr_ui_scroll_end(ui, &sc, (float)ridx * row_h + 24.0f);
}

/* Rule 4: RAD Binary Hex + ASCII Inspector */
static bool vrule_hex_matches(const PrApp *app) { return app->viewer_mode == PR_VIEWER_HEX; }
static void vrule_hex_title(const PrApp *app, char *out, size_t cap) {
    snprintf(out, cap, "%s  [HEX %zu bytes]", app->viewer_title, app->viewer_bin_len);
}
static void vrule_hex_body(PrApp *app, PrRect body, PrRect clip) {
    PrUi *ui = &app->ui;
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_viewer"), body, clip, false);
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, 11.5f);
    float row_h = fm.line_height;
    size_t n_rows = (app->viewer_bin_len + 15u) / 16u;
    float y = body.y0 + 8.0f - sc.scroll_y;
    for (size_t row = 0; row < n_rows; row++) {
        if (y + row_h >= sc.clip.y0 && y <= sc.clip.y1) {
            size_t off = row * 16u;
            char obuf[16];
            snprintf(obuf, sizeof(obuf), "%08zx:", off);
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.5f, (PrVec2){body.x0 + 10.0f, y}, ui->theme.blue, sc.clip, obuf, 9);
            char hbuf[64], abuf[20];
            int hp = 0;
            for (size_t b = 0; b < 16u; b++) {
                if (b == 8u) hbuf[hp++] = ' ';
                if (off + b < app->viewer_bin_len) {
                    uint8_t v = app->viewer_bin[off + b];
                    hp += snprintf(hbuf + hp, sizeof(hbuf) - (size_t)hp, "%02x ", (unsigned)v);
                    abuf[b] = (v >= 0x20u && v < 0x7Fu) ? (char)v : '.';
                } else {
                    hp += snprintf(hbuf + hp, sizeof(hbuf) - (size_t)hp, "   ");
                    abuf[b] = ' ';
                }
            }
            abuf[16] = '\0';
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.5f, (PrVec2){body.x0 + 86.0f, y}, ui->theme.text, sc.clip, hbuf, (size_t)hp);
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.5f, (PrVec2){body.x0 + 448.0f, y}, ui->theme.green, sc.clip, abuf, 16);
        }
        y += row_h;
    }
    pr_ui_scroll_end(ui, &sc, (float)n_rows * row_h + 24.0f);
}

/* Rule 5: Git Diff Inspector */
static bool vrule_diff_matches(const PrApp *app) { return vrule_is_text_like(app); }
static void vrule_diff_activate(PrApp *app) { app_load_git_diff(app); }
static void vrule_diff_body(PrApp *app, PrRect body, PrRect clip) {
    PrUi *ui = &app->ui;
    float gutter_w = 46.0f;
    pr_plat_push_rect(ui->plat, pr_rect(body.x0, body.y0, body.x0 + gutter_w, body.y1), ui->theme.bg_sidebar, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(body.x0 + gutter_w, body.y0, body.x0 + gutter_w + 1.0f, body.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, 11.5f);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_viewer"), body, clip, false);
    float y = body.y0 + 8.0f - sc.scroll_y;
    if (app->viewer_diff_text.len > 0) {
        float code_x = body.x0 + gutter_w + 10.0f;
        float code_w = pr_rect_w(body) - gutter_w - 24.0f;
        if (code_w < 80.0f) code_w = 80.0f;

        const char *p = app->viewer_diff_text.data;
        const char *end = p + app->viewer_diff_text.len;
        int lno = 1;
        while (p < end) {
            const char *nl = memchr(p, '\n', (size_t)(end - p));
            size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
            float lh = (ll > 0) ? pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.5f, code_w, p, ll) : fm.line_height;
            if (lh < fm.line_height) lh = fm.line_height;

            if (y + lh >= sc.clip.y0 && y <= sc.clip.y1) {
                char lbuf[16];
                int ln = snprintf(lbuf, sizeof(lbuf), "%4d", lno);
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.0f, (PrVec2){body.x0 + 6.0f, y},
                                  ui->theme.text_dim, sc.clip, lbuf, (size_t)ln);

                if (ll > 0) {
                    PrColor col = ui->theme.text;
                    if (p[0] == '+' && (ll < 3 || p[1] != '+'))      col = ui->theme.green;
                    else if (p[0] == '-' && (ll < 3 || p[1] != '-')) col = ui->theme.red;
                    else if (p[0] == '@')                            col = ui->theme.blue;
                    else if (p[0] == '-' || p[0] == '+')             col = ui->theme.amber;
                    pr_ui_draw_wrapped(ui, PR_FONT_MONO, 11.5f, (PrVec2){code_x, y}, code_w, col, sc.clip, p, ll);
                }
            }
            y += lh;
            lno++;
            if (!nl) break;
            p = nl + 1;
        }
    }
    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - body.y0 + 24.0f);
}

static const PrViewRule VIEW_RULES[] = {
    { PR_VIEWER_TEXT,  "Source", vrule_text_matches,  vrule_text_activate, vrule_text_toolbar,  vrule_text_title,  vrule_text_body  },
    { PR_VIEWER_IMAGE, "Image",  vrule_image_matches, NULL,                vrule_image_toolbar, vrule_image_title, vrule_image_body },
    { PR_VIEWER_TABLE, "Table",  vrule_table_matches, NULL,                NULL,                NULL,              vrule_table_body },
    { PR_VIEWER_HEX,   "Hex",    vrule_hex_matches,   NULL,                NULL,                vrule_hex_title,   vrule_hex_body   },
    { PR_VIEWER_DIFF,  "Diff",   vrule_diff_matches,  vrule_diff_activate, NULL,                NULL,              vrule_diff_body  },
};

static const PrViewRule *find_view_rule(PrViewerMode mode) {
    const int n = (int)(sizeof(VIEW_RULES) / sizeof(VIEW_RULES[0]));
    for (int i = 0; i < n; i++) {
        if (VIEW_RULES[i].mode == mode) return &VIEW_RULES[i];
    }
    return &VIEW_RULES[0];
}

static void draw_view_file_viewer(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    if (app->file_drag_active && !app->file_drag_is_dir &&
        pr_rect_contains(r, ui->mouse) && pr_rect_contains(clip, ui->mouse)) {
        app->file_drag_target = PR_FDROP_EDITOR;
        pr_plat_push_rect(ui->plat, r, pr_rgba(0xEB5E43, 0.05f), clip, 0.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(r.x0 + 2.0f, r.y0 + 2.0f, r.x1 - 2.0f, r.y1 - 2.0f),
                          pr_rgba(0xEB5E43, 0.55f), clip, 6.0f, 1.5f, 0.5f);
    }

    PrRect hdr = pr_rect(r.x0, r.y0, r.x1, r.y0 + 32.0f);
    pr_plat_push_rect(ui->plat, hdr, ui->theme.bg_panel, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(hdr.x0, hdr.y1 - 1.0f, hdr.x1, hdr.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    const PrViewRule *active_rule = find_view_rule(app->viewer_mode);
    float rx = hdr.x1 - 10.0f;
    float by0 = hdr.y0 + 4.0f, by1 = hdr.y1 - 5.0f;

    /* Alternate View Rule switcher pills (automatically surfaces Table/Diff/etc. matching this target) */
    const int n_rules = (int)(sizeof(VIEW_RULES) / sizeof(VIEW_RULES[0]));
    for (int ri = n_rules - 1; ri >= 0; ri--) {
        const PrViewRule *vr = &VIEW_RULES[ri];
        if (vr->mode == PR_VIEWER_TEXT) continue; /* Source is the default when toggling off Diff/Table */
        if (!vr->matches || !vr->matches(app)) continue;
        if (vr->mode == PR_VIEWER_IMAGE || vr->mode == PR_VIEWER_HEX) continue;
        bool is_act = (app->viewer_mode == vr->mode);
        const char *blbl = is_act ? "Source" : vr->name;
        float bw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 11.0f, blbl, strlen(blbl)) + 18.0f;
        uint64_t rk = pr_ui_hash("vrule_btn") ^ ((uint64_t)(ri + 1) * 0x9E3779B97F4A7C15ULL);
        if (pr_ui_button(ui, rk, pr_rect(rx - bw, by0, rx, by1), clip, blbl, is_act)) {
            if (is_act) {
                app->viewer_mode = PR_VIEWER_TEXT;
                if (VIEW_RULES[0].on_activate) VIEW_RULES[0].on_activate(app);
            } else {
                if (vr->on_activate) vr->on_activate(app);
                app->viewer_mode = vr->mode;
            }
            active_rule = find_view_rule(app->viewer_mode);
        }
        rx -= (bw + 4.0f);
    }

    /* Active rule's own toolbar controls */
    if (active_rule->draw_toolbar) {
        active_rule->draw_toolbar(app, hdr, clip, &rx);
    }

    /* Header title */
    char ttl_buf[360];
    if (active_rule->format_title) active_rule->format_title(app, ttl_buf, sizeof(ttl_buf));
    else snprintf(ttl_buf, sizeof(ttl_buf), "%s", app->viewer_title[0] ? app->viewer_title : "Editor");
    float tx = hdr.x0 + 14.0f;
    if (app->n_visits > 1) {
        if (pr_ui_button(ui, pr_ui_hash("go_back"), pr_rect(hdr.x0 + 6.0f, by0, hdr.x0 + 28.0f, by1), clip, "<", false)) app_go(app, -1);
        if (pr_ui_button(ui, pr_ui_hash("go_forward"), pr_rect(hdr.x0 + 30.0f, by0, hdr.x0 + 52.0f, by1), clip, ">", false)) app_go(app, 1);
        tx = hdr.x0 + 60.0f;
    }
    PrRect tclip = pr_rect_intersect(pr_rect(hdr.x0, hdr.y0, rx - 4.0f, hdr.y1), clip);
    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 12.0f, (PrVec2){tx, hdr.y0 + 8.0f}, ui->theme.text, tclip, ttl_buf, strlen(ttl_buf));

    /* Optional Cmd+F in-file search strip */
    float top_y = hdr.y1;
    if (app->viewer_find_open && app->viewer_mode == PR_VIEWER_TEXT) {
        PrRect fr = pr_rect(r.x0, top_y, r.x1, top_y + 30.0f);
        pr_plat_push_rect(ui->plat, fr, ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(fr.x0, fr.y1 - 1.0f, fr.x1, fr.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
        PrRect fe = pr_rect(fr.x0 + 8.0f, fr.y0 + 3.0f, fr.x0 + 260.0f, fr.y1 - 4.0f);
        bool fenter = pr_ui_text_edit(ui, pr_ui_hash("fv_find_edit"), fe, clip, &app->viewer_find_input, "Find in file...", false);
        int n_matches = 0, jump_to = 0;
        if (app->viewer_find_input.len > 0 && app->editor.buf && app->editor.len > 0) {
            const char *p = app->editor.buf, *end = p + app->editor.len;
            int ln = 1;
            while (p < end) {
                const char *nl = memchr(p, '\n', (size_t)(end - p));
                size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
                if (line_contains_ci(p, ll, app->viewer_find_input.buf, app->viewer_find_input.len)) {
                    if (n_matches == app->viewer_find_idx) jump_to = ln;
                    n_matches++;
                }
                if (!nl) break;
                p = nl + 1;
                ln++;
            }
            if (n_matches > 0 && app->viewer_find_idx >= n_matches) app->viewer_find_idx = 0;
        }
        bool next_c = pr_ui_button(ui, pr_ui_hash("fv_fnext"), pr_rect(fe.x1 + 6.0f, fr.y0 + 3.0f, fe.x1 + 52.0f, fr.y1 - 4.0f), clip, "Next", false);
        if ((fenter || next_c) && n_matches > 0) {
            app->viewer_find_idx = (app->viewer_find_idx + 1) % n_matches;
            if (jump_to > 0) {
                app->editor.highlight_line = jump_to;
                app->editor.pending_scroll_line = jump_to;
                app->editor.pending_preview_scroll_line = jump_to;
            }
        }
        char mb[48];
        snprintf(mb, sizeof(mb), "%d matches", n_matches);
        pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){fe.x1 + 60.0f, fr.y0 + 7.0f}, ui->theme.amber, clip, mb, strlen(mb));
        top_y = fr.y1;
    }

    PrRect body = pr_rect(r.x0, top_y, r.x1, r.y1);
    if (active_rule->draw_body) {
        active_rule->draw_body(app, body, clip);
    }
}

static void draw_view_telemetry(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    pthread_mutex_lock(&app->ipc.mu);
    float tok_s = app->ipc.last_tok_s;
    float pre_ts = app->ipc.last_prefill_tok_s;
    float phys = app->ipc.phys_mib;
    int press = app->ipc.os_pressure;
    uint32_t sp_a = app->ipc.last_spec_acc, sp_p = app->ipc.last_spec_prop;
    uint32_t ch = app->ipc.cache_chunks, ch_max = app->ipc.cache_max_chunks;
    bool has_vis = app->ipc.has_vision;
    float sp_tok[PR_SPARK_LEN], sp_hit[PR_SPARK_LEN];
    int n_tok = app->ipc.n_spark_tok_s, n_hit = app->ipc.n_spark_hit;
    memcpy(sp_tok, app->ipc.spark_tok_s, sizeof(sp_tok));
    memcpy(sp_hit, app->ipc.spark_hit, sizeof(sp_hit));
    pthread_mutex_unlock(&app->ipc.mu);

    float pad = 10.0f;
    float y = r.y0 + pad;
    float w = pr_rect_w(r) - 2.0f * pad;

    /* 1. Decode tok/s sparkline */
    char v1[32];
    snprintf(v1, sizeof(v1), "%.1f tok/s", tok_s);
    pr_ui_sparkline(ui, pr_rect(r.x0 + pad, y, r.x0 + pad + w, y + 66.0f), clip,
                    sp_tok, n_tok, 0.0f, 26.0f, ui->theme.accent, "DECODE SPEED", v1);
    y += 74.0f;

    /* 2. Tier-2 Cache Hit% sparkline */
    char v2[32] = "";
    if (n_hit > 0) snprintf(v2, sizeof(v2), "%.0f%% hit", sp_hit[n_hit - 1]);
    pr_ui_sparkline(ui, pr_rect(r.x0 + pad, y, r.x0 + pad + w, y + 66.0f), clip,
                    sp_hit, n_hit, 0.0f, 100.0f, ui->theme.green, "TIER-2 CACHE HIT", v2);
    y += 76.0f;

    /* 3. Compact metric rows (adaptive for narrow panels so labels never collide with values) */
    bool compact = (w < 265.0f);
    float row_h = 22.0f;
    const char *labels[5] = {
        compact ? "Prefill"  : "Prefill Rate",
        compact ? "MTP Spec" : "MTP + Ngram Spec",
        compact ? "Cache"    : "Tier-2 Cache",
        compact ? "RAM"      : "RAM / OS Pressure",
        compact ? "Vision"   : "Pixtral Vision",
    };
    char vals[5][64];
    snprintf(vals[0], sizeof(vals[0]), "%.0f tok/s", pre_ts);
    snprintf(vals[1], sizeof(vals[1]), "%u/%u (%.0f%%)", sp_a, sp_p, sp_p ? (100.0f * sp_a / sp_p) : 0.0f);
    snprintf(vals[2], sizeof(vals[2]), "%u/%u chunks", ch, ch_max);
    if (compact) snprintf(vals[3], sizeof(vals[3]), "%.1f GiB (p=%d)", phys / 1024.0f, press);
    else         snprintf(vals[3], sizeof(vals[3]), "%.0f MiB (p=%d)", phys, press);
    snprintf(vals[4], sizeof(vals[4]), "%s", has_vis ? "Ready (on-demand)" : "Offline");

    PrColor vcols[5] = {
        ui->theme.blue,
        ui->theme.purple,
        ui->theme.text,
        (press <= 1) ? ui->theme.green : ((press == 2) ? ui->theme.amber : ui->theme.red),
        has_vis ? ui->theme.green : ui->theme.text_dim,
    };

    for (int i = 0; i < 5; i++) {
        PrRect rr = pr_rect(r.x0 + pad, y, r.x1 - pad, y + row_h);
        if (i % 2 == 0) pr_plat_push_rect(ui->plat, rr, pr_rgba(0x7EB0F5, 0.035f), clip, 3.0f, 0.0f, 0.5f);
        float vw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, vals[i], strlen(vals[i]));
        PrRect lclip = pr_rect_intersect(pr_rect(rr.x0, rr.y0, rr.x1 - vw - 12.0f, rr.y1), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 3.0f}, ui->theme.text_muted, lclip, labels[i], strlen(labels[i]));
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, (PrVec2){rr.x1 - vw - 6.0f, rr.y0 + 3.0f}, vcols[i], clip, vals[i], strlen(vals[i]));
        y += row_h + 2.0f;
    }
}

static void app_set_context_size(PrApp *app, uint32_t new_ctx) {
    if (!app || new_ctx < 4096u || new_ctx > 131072u) return;
    uint32_t old_ctx = app->vault_cfg.context_size;
    app->vault_cfg.context_size = new_ctx;
    if (!pr_vault_config_save(&app->vault_cfg)) {
        app->vault_cfg.context_size = old_ctx;
        pr_ipc_notice(&app->ipc, "Error: failed to save context size to config");
        return;
    }
    pr_ipc_set_spawn_max_seq(&app->ipc, new_ctx);

    pthread_mutex_lock(&app->ipc.mu);
    PrConnState st = app->ipc.state;
    bool busy = (app->ipc.agent_busy || app->ipc.turn_finished_flag);
    bool owned = (app->ipc.spawned_pid > 0);
    uint32_t running_ctx = app->ipc.max_seq;
    int cur_turns = app->ipc.n_turns;
    if (st == PR_CONN_OFFLINE) {
        pr_ipc_notice_locked(&app->ipc, "Context set to %uK — click Wake Nano to launch", new_ctx / 1024u);
    } else if (busy && running_ctx != new_ctx) {
        pr_ipc_notice_locked(&app->ipc, "Saved %uK context — applies on next Sleep/Wake Nano", new_ctx / 1024u);
    } else if (!owned && running_ctx != new_ctx) {
        pr_ipc_notice_locked(&app->ipc, "Saved %uK (restart external daemon with --max-seq %u)", new_ctx / 1024u, new_ctx);
    }
    pthread_mutex_unlock(&app->ipc.mu);

    /* If we own the running daemon and it is idle, restart seamlessly with the new context size */
    if (st == PR_CONN_READY && !busy && owned && running_ctx != new_ctx) {
        if (!app->sessions.is_quick_ask && cur_turns > 0) {
            if (!pr_sessions_save_active(&app->sessions, &app->ipc, NULL, 0)) {
                pr_ipc_notice(&app->ipc, "Error: failed to save thread — cancelled daemon restart");
                return;
            }
        }
        if (pr_ipc_sleep_engine(&app->ipc)) {
            usleep(120000);
            pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir,
                                     app->kernels_metallib, app->tekken_path, app->profile_path);
        }
    }
}

static void draw_view_kv_inspector(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float pad = 10.0f;
    float y = r.y0 + pad;
    float w = pr_rect_w(r) - 2.0f * pad;

    pthread_mutex_lock(&app->ipc.mu);
    uint32_t pos = app->ipc.pos;
    uint32_t mseq = app->ipc.max_seq ? app->ipc.max_seq : 65536u;
    uint32_t cfg_ctx = app->ipc.spawn_max_seq ? app->ipc.spawn_max_seq : 65536u;
    bool is_online = (app->ipc.sock_fd >= 0);
    uint32_t sys_t = app->ipc.sys_tokens;
    uint32_t th_act = app->ipc.active_think_tokens;
    uint32_t th_gc = app->ipc.total_think_gc;
    uint32_t tool_gc = app->ipc.total_tool_gc;
    bool gc_on = app->ipc.gc_think;
    int n_mmems = 0;
    uint32_t mmem_toks = 0;
    for (int i = 0; i < app->ipc.tools.n_loaded_memories; i++) {
        if (app->ipc.tools.loaded_memories[i].in_context) {
            n_mmems++;
            mmem_toks += app->ipc.tools.loaded_memories[i].tokens;
        }
    }
    pthread_mutex_unlock(&app->ipc.mu);

    bool compact_kv = (w < 265.0f);
    char hdr[96];
    if (compact_kv) snprintf(hdr, sizeof(hdr), "KV %u/%u (%.1f%%)", pos, mseq, 100.0f * (float)pos / (float)mseq);
    else            snprintf(hdr, sizeof(hdr), "LIVE KV WINDOW  %u / %u (%.1f%%)", pos, mseq, 100.0f * (float)pos / (float)mseq);
    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, (PrVec2){r.x0 + pad, y}, ui->theme.text, clip, hdr, strlen(hdr));
    y += 20.0f;

    /* Segmented KV Bar */
    PrRect bar = pr_rect(r.x0 + pad, y, r.x0 + pad + w, y + 14.0f);
    pr_plat_push_rect(ui->plat, bar, ui->theme.bg_input, clip, 3.0f, 0.0f, 0.5f);
    float sys_w = w * ((float)sys_t / (float)mseq);
    float conv_t = (pos > sys_t + th_act) ? (float)(pos - sys_t - th_act) : 0.0f;
    float conv_w = w * (conv_t / (float)mseq);
    float th_w = w * ((float)th_act / (float)mseq);
    float bx = bar.x0;
    if (sys_w > 0.5f)  { pr_plat_push_rect(ui->plat, pr_rect(bx, bar.y0, bx + sys_w, bar.y1), ui->theme.blue, clip, 2.0f, 0.0f, 0.5f); bx += sys_w; }
    if (conv_w > 0.5f) { pr_plat_push_rect(ui->plat, pr_rect(bx, bar.y0, bx + conv_w, bar.y1), ui->theme.accent, clip, 2.0f, 0.0f, 0.5f); bx += conv_w; }
    if (th_w > 0.5f)   { pr_plat_push_rect(ui->plat, pr_rect(bx, bar.y0, bx + th_w, bar.y1), ui->theme.amber, clip, 2.0f, 0.0f, 0.5f); }
    pr_plat_push_rect(ui->plat, bar, ui->theme.border, clip, 3.0f, 1.0f, 0.5f);
    y += 22.0f;

    char leg[224];
    if (n_mmems > 0) {
        if (compact_kv) {
            snprintf(leg, sizeof(leg), "S:%u T:%.0f M:%d(%ut)",
                     sys_t, conv_t, n_mmems, mmem_toks);
        } else {
            snprintf(leg, sizeof(leg), "SYS:%u TURNS:%.0f MEM:%d(%ut) GC:-%u/-%u",
                     sys_t, conv_t, n_mmems, mmem_toks, th_gc, tool_gc);
        }
    } else {
        if (compact_kv) snprintf(leg, sizeof(leg), "S:%u T:%.0f GC:-%u/-%u", sys_t, conv_t, th_gc, tool_gc);
        else            snprintf(leg, sizeof(leg), "SYS:%u  TURNS:%.0f  GC: th-%u tl-%u", sys_t, conv_t, th_gc, tool_gc);
    }
    y += pr_ui_draw_wrapped(ui, PR_FONT_MONO, 10.5f, (PrVec2){r.x0 + pad, y}, w, ui->theme.text_muted, clip, leg, strlen(leg)) + 6.0f;

    /* Action buttons: one row, or two if the panel is narrow */
    const int cols = (w >= 260.0f) ? 4 : 2;
    const float bw = (w - 6.0f * (float)(cols - 1)) / (float)cols;
    PrRect br[4];
    for (int i = 0; i < 4; i++) {
        float bx0 = r.x0 + pad + (float)(i % cols) * (bw + 6.0f);
        float by0 = y + (float)(i / cols) * 28.0f;
        br[i] = pr_rect(bx0, by0, bx0 + bw, by0 + 24.0f);
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_dump"), br[0], clip, "Dump", false)) pr_ipc_request_history(&app->ipc);
    if (pr_ui_button(ui, pr_ui_hash("kv_compact"), br[1], clip, "Compact", false)) {
        app_sync_session_ckpt(app, true);
        pr_ipc_compact(&app->ipc);
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_reset"), br[2], clip, "Reset", false)) pr_ipc_reset(&app->ipc);
    if (pr_ui_button(ui, pr_ui_hash("kv_gc_th"), br[3], clip, gc_on ? "GC: ON" : "GC: OFF", gc_on)) {
        pthread_mutex_lock(&app->ipc.mu);
        app->ipc.gc_think = !app->ipc.gc_think;
        pthread_mutex_unlock(&app->ipc.mu);
    }
    y = br[3].y1 + 4.0f;

    /* Context window selector row: Context [ 32K | 64K | 128K ] */
    float lbl_w = compact_kv ? 36.0f : 58.0f;
    pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){r.x0 + pad, y + 4.0f},
                      ui->theme.text_muted, clip, compact_kv ? "Ctx:" : "Context:", compact_kv ? 4 : 8);
    const uint32_t ctx_vals[3] = { 32768u, 65536u, 131072u };
    static const char *CTX_LBLS[3] = { "32K", "64K", "128K" };
    uint32_t active_ctx = is_online ? mseq : cfg_ctx;
    int act_idx = (active_ctx == 32768u) ? 0 : (active_ctx == 131072u ? 2 : 1);
    int picked_ctx = pr_ui_segmented(ui, pr_ui_hash("kv_ctx_seg"),
                                     pr_rect(r.x0 + pad + lbl_w, y, r.x1 - pad, y + 23.0f),
                                     clip, CTX_LBLS, 3, act_idx);
    if (picked_ctx >= 0) app_set_context_size(app, ctx_vals[picked_ctx]);
    y += 30.0f;

    /* Scrollable live KV token history dump */
    PrRect dump_r = pr_rect(r.x0 + pad, y, r.x1 - pad, r.y1 - pad);
    pr_plat_push_rect(ui->plat, dump_r, ui->theme.bg_input, clip, 4.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, dump_r, ui->theme.border, clip, 4.0f, 1.0f, 0.5f);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_kv_dump"), dump_r, clip, false);
    pthread_mutex_lock(&app->ipc.mu);
    float dh = 0.0f;
    if (app->ipc.kv_history_dump.len > 0) {
        dh = pr_ui_draw_selectable_wrapped(ui, pr_ui_hash("sel_kv_dump"), PR_FONT_MONO, 10.5f,
                                           (PrVec2){dump_r.x0 + 6.0f, dump_r.y0 + 6.0f - sc.scroll_y},
                                           pr_rect_w(dump_r) - 16.0f, ui->theme.text_muted, sc.clip,
                                           app->ipc.kv_history_dump.data, app->ipc.kv_history_dump.len);
    } else {
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){dump_r.x0 + 8.0f, dump_r.y0 + 8.0f},
                          ui->theme.text_dim, sc.clip, "Click [Dump] to inspect exact live tokens.", 42);
        dh = 24.0f;
    }
    pthread_mutex_unlock(&app->ipc.mu);
    pr_ui_scroll_end(ui, &sc, dh + 16.0f);
}

static void draw_view_trace(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    PrRect hdr = pr_rect(r.x0, r.y0, r.x1, r.y0 + 30.0f);

    char jump_abs[1280] = {0}, jump_ttl[512] = {0};
    int  jump_line = 0;

    pthread_mutex_lock(&app->ipc.mu);
    /* Collect assistant turn indices */
    int *asst_idx = calloc((size_t)app->ipc.n_turns + 1, sizeof(int));
    int n_asst = 0;
    for (int i = 0; asst_idx && i < app->ipc.n_turns; i++) {
        if (app->ipc.turns[i].role == PR_TURN_ASSISTANT) asst_idx[n_asst++] = i;
    }

    int sel_ord = n_asst - 1;
    if (!app->trace_live && n_asst > 0) {
        for (int k = 0; k < n_asst; k++) {
            if (asst_idx[k] == app->trace_turn_idx) { sel_ord = k; break; }
        }
    }
    int cur_turn = (n_asst > 0 && sel_ord >= 0) ? asst_idx[sel_ord] : -1;
    bool is_busy = app->ipc.agent_busy;

    /* Header: < T2/2 > Live, then the filter next to it, or below it if the panel is narrow */
    const bool two_rows = pr_rect_w(hdr) < 290.0f;
    const float hdr_y1 = hdr.y1 + (two_rows ? 26.0f : 0.0f);
    pr_plat_push_rect(ui->plat, pr_rect(hdr.x0, hdr.y0, hdr.x1, hdr_y1), ui->theme.bg_sidebar, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(hdr.x0, hdr_y1 - 1.0f, hdr.x1, hdr_y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
    float lx = hdr.x0 + 6.0f;
    if (pr_ui_button(ui, pr_ui_hash("tr_prev"), pr_rect(lx, hdr.y0 + 4.0f, lx + 20.0f, hdr.y1 - 4.0f), clip, "<", false)) {
        if (n_asst > 0 && sel_ord > 0) {
            app->trace_live = false;
            app->trace_turn_idx = asst_idx[sel_ord - 1];
            sel_ord--;
            cur_turn = asst_idx[sel_ord];
        }
    }
    lx += 23.0f;
    char tlbl[32];
    if (n_asst > 0) snprintf(tlbl, sizeof(tlbl), "T%d/%d", sel_ord + 1, n_asst);
    else            snprintf(tlbl, sizeof(tlbl), "T0/0");
    float tw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 10.5f, tlbl, strlen(tlbl));
    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 10.5f, (PrVec2){lx + 2.0f, hdr.y0 + 7.0f},
                      ui->theme.text, clip, tlbl, strlen(tlbl));
    lx += tw + 6.0f;
    if (pr_ui_button(ui, pr_ui_hash("tr_next"), pr_rect(lx, hdr.y0 + 4.0f, lx + 20.0f, hdr.y1 - 4.0f), clip, ">", false)) {
        if (n_asst > 0 && sel_ord + 1 < n_asst) {
            app->trace_live = false;
            app->trace_turn_idx = asst_idx[sel_ord + 1];
            sel_ord++;
            cur_turn = asst_idx[sel_ord];
        }
    }
    lx += 24.0f;
    if (pr_ui_button(ui, pr_ui_hash("tr_live"), pr_rect(lx, hdr.y0 + 4.0f, lx + 38.0f, hdr.y1 - 4.0f), clip, "Live", app->trace_live)) {
        app->trace_live = !app->trace_live;
        if (app->trace_live && n_asst > 0) {
            sel_ord = n_asst - 1;
            cur_turn = asst_idx[sel_ord];
        }
    }

    static const char *TF_LBLS[3] = { "All", "Think", "Tools" };
    int picked_tf = pr_ui_segmented(ui, pr_ui_hash("tr_filter_seg"),
                                    pr_rect(two_rows ? hdr.x0 + 6.0f : hdr.x1 - 126.0f, hdr_y1 - 27.0f, hdr.x1 - 6.0f, hdr_y1 - 3.0f),
                                    clip, TF_LBLS, 3, (int)app->trace_filter);
    if (picked_tf >= 0) app->trace_filter = (PrTraceFilter)picked_tf;

    PrRect body = pr_rect(r.x0, hdr_y1, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_trace"), body, clip, app->trace_live && is_busy);
    float pad = 8.0f;
    float max_w = pr_rect_w(body) - 2.0f * pad - 8.0f;
    float y = body.y0 + 8.0f - sc.scroll_y;

    if (cur_turn < 0) {
        const char *empty_msg = "Live reasoning, tool calls, and vision traces appear here.";
        y += pr_ui_draw_wrapped(ui, PR_FONT_UI, 11.5f, (PrVec2){body.x0 + pad, y + 4.0f},
                                max_w, ui->theme.text_dim, sc.clip, empty_msg, strlen(empty_msg)) + 8.0f;
    } else {
        PrTurn *t = &app->ipc.turns[cur_turn];
        int last_step = 0;

        /* Render true chronological step-by-step trace items */
        for (int k = 0; k < t->n_trace; k++) {
            PrTraceItem *it = &t->trace[k];
            if (app->trace_filter == PR_TRACE_FILTER_THINK && it->kind != PR_TRACE_THINK) continue;
            if (app->trace_filter == PR_TRACE_FILTER_TOOLS && it->kind == PR_TRACE_THINK) continue;

            if (it->step != last_step) {
                last_step = it->step;
                char shdr[48];
                snprintf(shdr, sizeof(shdr), "STEP %d", it->step);
                if (y + 18.0f >= sc.clip.y0 && y <= sc.clip.y1) {
                    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 9.5f, (PrVec2){body.x0 + pad, y + 2.0f},
                                      ui->theme.text_dim, sc.clip, shdr, strlen(shdr));
                    float sw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 9.5f, shdr, strlen(shdr));
                    pr_plat_push_rect(ui->plat, pr_rect(body.x0 + pad + sw + 8.0f, y + 8.0f, body.x1 - pad - 8.0f, y + 9.0f),
                                      ui->theme.border, sc.clip, 0.0f, 0.0f, 0.5f);
                }
                y += 18.0f;
            }

            if (it->kind == PR_TRACE_THINK) {
                float body_h = (it->expanded && it->text.len > 0)
                                   ? (pr_ui_measure_wrapped(ui, PR_FONT_MONO, 10.5f, max_w - 16.0f, it->text.data, it->text.len) + 8.0f)
                                   : 0.0f;
                float ch = 22.0f + body_h;
                PrRect tc = pr_rect(body.x0 + pad, y, body.x1 - pad - 6.0f, y + ch);
                if (tc.y1 >= sc.clip.y0 && tc.y0 <= sc.clip.y1) {
                    pr_plat_push_rect(ui->plat, tc, ui->theme.bg_card, sc.clip, 4.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(tc.x0, tc.y0, tc.x0 + 2.5f, tc.y1), ui->theme.amber, sc.clip, 0.0f, 0.0f, 0.5f);
                    PrRect hhit = pr_rect(tc.x0, tc.y0, tc.x1, tc.y0 + 22.0f);
                    uint64_t hk = pr_ui_hash("tr_th") ^ ((uint64_t)(cur_turn * 4096 + k + 1) * 0x9E3779B97F4A7C15ULL);
                    PrUiSignal hsig = pr_ui_interact(ui, hk, hhit, sc.clip);
                    if (hsig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                    if (hsig.clicked) it->expanded = !it->expanded;
                    char th_hdr[64];
                    snprintf(th_hdr, sizeof(th_hdr), "%s THINK (%ut)", it->expanded ? "v" : ">", it->tokens);
                    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 10.0f, (PrVec2){tc.x0 + 8.0f, tc.y0 + 4.0f},
                                      ui->theme.amber, sc.clip, th_hdr, strlen(th_hdr));
                    if (it->expanded && it->text.len > 0) {
                        pr_ui_draw_selectable_wrapped(ui, hk ^ 0x7171ULL, PR_FONT_MONO, 10.5f,
                                                      (PrVec2){tc.x0 + 8.0f, tc.y0 + 20.0f},
                                                      max_w - 16.0f, ui->theme.text_muted, sc.clip,
                                                      it->text.data, it->text.len);
                    }
                }
                y += ch + 5.0f;
            } else if (it->kind == PR_TRACE_TOOL && it->tool_idx >= 0 && it->tool_idx < t->n_tool_execs) {
                PrToolExec *te = &t->tool_execs[it->tool_idx];
                float args_h = (te->expanded && te->args_preview.len > 0)
                                   ? (pr_ui_measure_wrapped(ui, PR_FONT_MONO, 10.0f, max_w - 18.0f, te->args_preview.data, te->args_preview.len) + 4.0f)
                                   : 0.0f;
                float prev_h = 0.0f;
                if (te->expanded && te->preview.len > 0) {
                    prev_h = te->is_diff
                        ? (measure_tool_preview_lines(ui, max_w - 18.0f, te->preview.data, te->preview.len) + 10.0f)
                        : (pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.0f, max_w - 18.0f, te->preview.data, te->preview.len) + 10.0f);
                }
                float ch = 24.0f + args_h + prev_h;
                PrRect tc = pr_rect(body.x0 + pad, y, body.x1 - pad - 6.0f, y + ch);
                if (tc.y1 >= sc.clip.y0 && tc.y0 <= sc.clip.y1) {
                    PrColor stripe = (te->status == PR_TOOL_DONE) ? ui->theme.green
                                   : (te->status == PR_TOOL_ERROR ? ui->theme.red : ui->theme.purple);
                    pr_plat_push_rect(ui->plat, tc, ui->theme.bg_card, sc.clip, 4.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(tc.x0, tc.y0, tc.x0 + 2.5f, tc.y1), stripe, sc.clip, 0.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, tc, ui->theme.border, sc.clip, 4.0f, 1.0f, 0.5f);

                    float open_w = te->jump_path[0] ? 44.0f : 0.0f;
                    PrRect hhit = pr_rect(tc.x0, tc.y0, tc.x1 - open_w - 4.0f, tc.y0 + 24.0f);
                    uint64_t hk = pr_ui_hash("tr_tl") ^ ((uint64_t)(cur_turn * 4096 + k + 1) * 0x9E3779B97F4A7C15ULL);
                    PrUiSignal hsig = pr_ui_interact(ui, hk, hhit, sc.clip);
                    if (hsig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                    if (hsig.clicked) te->expanded = !te->expanded;

                    char badge[80];
                    snprintf(badge, sizeof(badge), "%s %s", te->expanded ? "v" : ">", te->name);
                    float bw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 10.5f, badge, strlen(badge));

                    char dur[24];
                    if (te->status != PR_TOOL_RUNNING) snprintf(dur, sizeof(dur), "%.0fms", te->elapsed_ms);
                    else snprintf(dur, sizeof(dur), "...");
                    float dw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 9.5f, dur, strlen(dur));
                    float rlim = tc.x1 - (te->jump_path[0] ? 48.0f : 6.0f);
                    PrRect bclip = pr_rect_intersect(pr_rect(tc.x0, tc.y0, rlim - dw - 6.0f, tc.y0 + 24.0f), sc.clip);
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 10.5f, (PrVec2){tc.x0 + 8.0f, tc.y0 + 5.0f},
                                      stripe, bclip, badge, strlen(badge));

                    PrRect sclip = pr_rect_intersect(pr_rect(tc.x0 + 12.0f + bw, tc.y0, rlim - dw - 6.0f, tc.y0 + 24.0f), sc.clip);
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){tc.x0 + 12.0f + bw, tc.y0 + 5.0f},
                                      ui->theme.text, sclip, te->summary, strlen(te->summary));
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 9.5f, (PrVec2){rlim - dw, tc.y0 + 6.0f},
                                      ui->theme.text_dim, sc.clip, dur, strlen(dur));

                    if (te->jump_path[0]) {
                        PrRect jr = pr_rect(tc.x1 - 44.0f, tc.y0 + 3.0f, tc.x1 - 4.0f, tc.y0 + 20.0f);
                        if (pr_ui_button(ui, hk ^ 0x55AAULL, jr, sc.clip, "Open", false)) {
                            snprintf(jump_abs, sizeof(jump_abs), "%s/%s", app->workspace_root, te->jump_path);
                            snprintf(jump_ttl, sizeof(jump_ttl), "%s", te->jump_path);
                            jump_line = te->jump_line;
                        }
                    }

                    if (te->expanded) {
                        float cy = tc.y0 + 24.0f;
                        if (te->args_preview.len > 0) {
                            cy += pr_ui_draw_selectable_wrapped(ui, hk ^ 0xA465ULL, PR_FONT_MONO, 10.0f,
                                                                (PrVec2){tc.x0 + 8.0f, cy},
                                                                max_w - 18.0f, ui->theme.text_dim, sc.clip,
                                                                te->args_preview.data, te->args_preview.len) + 4.0f;
                        }
                        if (te->preview.len > 0) {
                            pr_plat_push_rect(ui->plat, pr_rect(tc.x0 + 4.0f, cy, tc.x1 - 4.0f, cy + 1.0f),
                                              ui->theme.border, sc.clip, 0.0f, 0.0f, 0.5f);
                            PrRect pclip = pr_rect_intersect(pr_rect(tc.x0 + 4.0f, cy + 1.0f, tc.x1 - 4.0f, tc.y1 - 2.0f), sc.clip);
                            if (te->is_diff) {
                                draw_tool_preview_lines(ui, (PrVec2){tc.x0 + 8.0f, cy + 4.0f},
                                                        max_w - 18.0f, pclip, te->preview.data, te->preview.len, true);
                            } else {
                                pr_ui_draw_selectable_wrapped(ui, hk ^ 0xB770ULL, PR_FONT_MONO, 11.0f,
                                                              (PrVec2){tc.x0 + 8.0f, cy + 4.0f},
                                                              max_w - 18.0f, ui->theme.text_muted, pclip,
                                                              te->preview.data, te->preview.len);
                            }
                        }
                    }
                }
                y += ch + 5.0f;
            } else if (it->kind == PR_TRACE_VISION) {
                PrRect vc = pr_rect(body.x0 + pad, y, body.x1 - pad - 6.0f, y + 22.0f);
                if (vc.y1 >= sc.clip.y0 && vc.y0 <= sc.clip.y1) {
                    pr_plat_push_rect(ui->plat, vc, pr_rgb(0x1B1722), sc.clip, 4.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(vc.x0, vc.y0, vc.x0 + 2.5f, vc.y1), ui->theme.purple, sc.clip, 0.0f, 0.0f, 0.5f);
                    char vl[200];
                    snprintf(vl, sizeof(vl), "IMG  %s", it->label);
                    PrRect vclip = pr_rect_intersect(pr_rect(vc.x0 + 8.0f, vc.y0, vc.x1 - 6.0f, vc.y1), sc.clip);
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){vc.x0 + 8.0f, vc.y0 + 5.0f},
                                      ui->theme.purple, vclip, vl, strlen(vl));
                }
                y += 27.0f;
            }
        }

        /* Live Streaming [TOOL_CALLS] visualizer at the bottom of the active turn's Trace */
        if (t->streaming_tools.len > 0 && app->trace_filter != PR_TRACE_FILTER_THINK) {
            int max_calls = pr_count_tool_calls(t->streaming_tools.data);
            PrToolCall *scalls = calloc((size_t)max_calls + 1, sizeof(PrToolCall));
            int nsc = scalls ? pr_parse_tool_calls(t->streaming_tools.data, scalls, max_calls) : 0;
            for (int si = 0; si < nsc; si++) {
                /* The end of it: that is where Nano is writing */
                const char *args_s = scalls[si].args_json.data ? scalls[si].args_json.data : "";
                size_t show_len = scalls[si].args_json.len;
                char tail[368];
                if (show_len > 360) {
                    size_t from = show_len - 356;
                    while (((unsigned char)args_s[from] & 0xC0u) == 0x80u) from++;
                    show_len = (size_t)snprintf(tail, sizeof(tail), "...%s", args_s + from);
                    args_s = tail;
                }
                float ah = show_len > 0 ? pr_ui_measure_wrapped(ui, PR_FONT_MONO, 10.0f, max_w - 18.0f, args_s, show_len) : 0.0f;
                float ch = 22.0f + ah + (ah > 0 ? 8.0f : 0.0f);
                PrRect lc = pr_rect(body.x0 + pad, y, body.x1 - pad - 6.0f, y + ch);
                if (lc.y1 >= sc.clip.y0 && lc.y0 <= sc.clip.y1) {
                    pr_plat_push_rect(ui->plat, lc, pr_rgb(0x1B1722), sc.clip, 4.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(lc.x0, lc.y0, lc.x0 + 2.5f, lc.y1), ui->theme.purple, sc.clip, 0.0f, 0.0f, 0.5f);
                    char lhdr[128];
                    snprintf(lhdr, sizeof(lhdr), "STREAMING: %s%s", scalls[si].name, scalls[si].complete ? "" : " ...");
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 10.0f, (PrVec2){lc.x0 + 8.0f, lc.y0 + 4.0f},
                                      ui->theme.purple, sc.clip, lhdr, strlen(lhdr));
                    if (show_len > 0) {
                        pr_ui_draw_wrapped(ui, PR_FONT_MONO, 10.0f, (PrVec2){lc.x0 + 8.0f, lc.y0 + 20.0f},
                                           max_w - 18.0f, ui->theme.text_muted, sc.clip, args_s, show_len);
                    }
                }
                y += ch + 5.0f;
                pr_tool_call_free(&scalls[si]);
            }
            free(scalls);
        }

        /* Turn KV hygiene summary footer */
        if (t->n_trace == 0 && t->streaming_tools.len == 0) {
            pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){body.x0 + pad, y + 4.0f},
                              ui->theme.text_dim, sc.clip, "No thinking or tool calls in this turn.", 39);
            y += 24.0f;
        } else if (t->generated > 0 || t->tool_gc_evicted > 0 || t->think_gc_evicted > 0) {
            char foot[192];
            snprintf(foot, sizeof(foot), "KV [%u..%u]  |  think_gc -%ut  |  tool_gc -%ut",
                     t->kv_start, t->kv_end, t->think_gc_evicted, t->tool_gc_evicted);
            y += pr_ui_draw_wrapped(ui, PR_FONT_MONO, 9.5f, (PrVec2){body.x0 + pad, y + 4.0f}, max_w,
                                    ui->theme.text_dim, sc.clip, foot, strlen(foot)) + 8.0f;
        }
    }
    pthread_mutex_unlock(&app->ipc.mu);
    free(asst_idx);

    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - body.y0 + 16.0f);
    if (jump_abs[0]) pr_app_open_file_at(app, jump_abs, jump_ttl, jump_line);
}

static void draw_view_sessions(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float pad = 8.0f;
    PrRect hdr = pr_rect(r.x0 + pad, r.y0 + 6.0f, r.x1 - pad, r.y0 + 30.0f);
    float hw = pr_rect_w(hdr);
    bool compact = (hw < 210.0f);
    float gap = compact ? 4.0f : 6.0f;
    float b1 = compact ? 64.0f : 72.0f;
    float b3 = compact ? 38.0f : 44.0f;
    float b2 = compact ? fmaxf(58.0f, hw - b1 - b3 - 2.0f * gap) : 76.0f;

    if (pr_ui_button(ui, pr_ui_hash("sess_new"), pr_rect(hdr.x0, hdr.y0, hdr.x0 + b1, hdr.y1), clip, "+ Thread", true)) {
        if (!app_block_if_busy(app, "starting a new thread")) {
            pr_ipc_reset(&app->ipc);
            pr_sessions_new_thread(&app->sessions, NULL);
            app_sync_session_ckpt(app, false);
            app_focus_view(app, VIEW_CONVERSATION);
        }
    }
    if (pr_ui_button(ui, pr_ui_hash("sess_quick"), pr_rect(hdr.x0 + b1 + gap, hdr.y0, hdr.x0 + b1 + gap + b2, hdr.y1), clip,
                     compact ? "Quick" : "Quick Ask", app->sessions.is_quick_ask)) {
        if (!app_block_if_busy(app, "switching to Quick Ask")) {
            pr_ipc_reset(&app->ipc);
            pr_sessions_enter_quick_ask(&app->sessions);
            app_sync_session_ckpt(app, false);
            app_focus_view(app, VIEW_CONVERSATION);
        }
    }
    if (pr_ui_button(ui, pr_ui_hash("sess_fork"), pr_rect(hdr.x0 + b1 + gap + b2 + gap, hdr.y0, hdr.x0 + b1 + gap + b2 + gap + b3, hdr.y1), clip, "Fork", false)) {
        if (!app_block_if_busy(app, "forking thread")) {
            char nid[48] = {0};
            if (pr_sessions_fork_active(&app->sessions, &app->ipc, nid, sizeof(nid))) {
                app_sync_session_ckpt(app, false);
            } else {
                pr_ipc_notice(&app->ipc, "Error: failed to fork thread");
            }
        }
    }

    /* Active mode indicator */
    float y0 = hdr.y1 + 6.0f;
    char sub[160];
    if (app->sessions.is_quick_ask) {
        snprintf(sub, sizeof(sub), "Mode: Quick Ask (ephemeral)");
    } else if (app->sessions.active_title[0]) {
        snprintf(sub, sizeof(sub), "Active: %s", app->sessions.active_title);
    } else {
        snprintf(sub, sizeof(sub), "Saved threads (%d)", app->sessions.count);
    }
    PrRect sclip = pr_rect_intersect(pr_rect(r.x0 + pad, y0, r.x1 - pad, y0 + 18.0f), clip);
    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){r.x0 + pad, y0 + 1.0f},
                      app->sessions.is_quick_ask ? ui->theme.amber : ui->theme.text_muted, sclip, sub, strlen(sub));

    PrRect list_r = pr_rect(r.x0, y0 + 20.0f, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_sessions"), list_r, clip, false);
    float y = list_r.y0 + 4.0f - sc.scroll_y;

    char load_id[48] = {0};
    char del_id[48] = {0};

    if (app->sessions.count == 0) {
        const char *em = "No saved project threads yet.\nChat with Nano in Thread mode and it auto-saves here.";
        pr_ui_draw_wrapped(ui, PR_FONT_UI, 11.5f, (PrVec2){list_r.x0 + pad, y + 6.0f},
                           pr_rect_w(list_r) - 2.0f * pad, ui->theme.text_dim, sc.clip, em, strlen(em));
        y += 44.0f;
    } else {
        for (int i = 0; i < app->sessions.count; i++) {
            const PrSessionMeta *m = &app->sessions.list[i];
            bool is_act = (!app->sessions.is_quick_ask && strcmp(m->id, app->sessions.active_id) == 0);
            PrRect row = pr_rect(list_r.x0 + 6.0f, y, list_r.x1 - 8.0f, y + 38.0f);
            if (row.y1 >= sc.clip.y0 && row.y0 <= sc.clip.y1) {
                uint64_t rk = pr_ui_hash("srow") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
                PrRect hit = pr_rect(row.x0, row.y0, row.x1 - 60.0f, row.y1);
                PrUiSignal sig = pr_ui_interact(ui, rk, hit, sc.clip);
                if (sig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                if (sig.clicked) snprintf(load_id, sizeof(load_id), "%s", m->id);

                PrColor bg = is_act ? pr_rgba(0xEB5E43, 0.14f) : (sig.hovered ? ui->theme.bg_hover : ui->theme.bg_card);
                pr_plat_push_rect(ui->plat, row, bg, sc.clip, 6.0f, 0.0f, 0.5f);
                if (is_act) {
                    pr_plat_push_rect(ui->plat, pr_rect(row.x0, row.y0 + 5.0f, row.x0 + 2.5f, row.y1 - 5.0f), ui->theme.accent, sc.clip, 1.0f, 0.0f, 0.5f);
                }
                pr_plat_push_rect(ui->plat, row, ui->theme.border, sc.clip, 6.0f, 1.0f, 0.5f);

                PrRect tclip = pr_rect_intersect(pr_rect(row.x0 + 8.0f, row.y0, row.x1 - 62.0f, row.y0 + 20.0f), sc.clip);
                pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){row.x0 + 8.0f, row.y0 + 4.0f},
                                  is_act ? ui->theme.text : pr_rgb(0xC9D1D9), tclip, m->title, strlen(m->title));

                char meta[96];
                snprintf(meta, sizeof(meta), "%d turns | %u tok%s", m->n_turns, m->pos, m->has_ckpt ? " | HOT" : "");
                PrRect mclip = pr_rect_intersect(pr_rect(row.x0 + 8.0f, row.y0 + 19.0f, row.x1 - 62.0f, row.y1), sc.clip);
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 9.5f, (PrVec2){row.x0 + 8.0f, row.y0 + 21.0f},
                                  m->has_ckpt ? ui->theme.green : ui->theme.text_dim, mclip, meta, strlen(meta));

                if (pr_ui_button(ui, rk ^ 0x106ULL, pr_rect(row.x1 - 58.0f, row.y0 + 8.0f, row.x1 - 26.0f, row.y0 + 28.0f),
                                 sc.clip, "Log", false)) {
                    app_show_log(app, m->id);
                }
                if (pr_ui_button(ui, rk ^ 0xDE1EULL, pr_rect(row.x1 - 22.0f, row.y0 + 8.0f, row.x1 - 4.0f, row.y0 + 28.0f),
                                 sc.clip, "x", false)) {
                    snprintf(del_id, sizeof(del_id), "%s", m->id);
                }
            }
            y += 42.0f;
        }
    }
    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - list_r.y0 + 12.0f);

    if (del_id[0]) {
        if (strcmp(del_id, app->sessions.active_id) != 0 || !app_block_if_busy(app, "deleting active thread")) {
            if (!pr_sessions_delete(&app->sessions, del_id)) pr_ipc_notice(&app->ipc, "Error: could not delete all files of this chat");
            app_sync_session_ckpt(app, false);
        }
    } else if (load_id[0]) {
        if (!app_block_if_busy(app, "switching threads")) {
            if (pr_sessions_load(&app->sessions, load_id, &app->ipc)) {
                app_sync_session_ckpt(app, false);
                app->chat_scroll_to_bottom = true;
                app_focus_view(app, VIEW_CONVERSATION);
            } else {
                pr_ipc_notice(&app->ipc, "Error: could not open this chat, its file can't be read");
            }
        }
    }
}

typedef void (*PrViewDrawFn)(PrApp *app, PrRect r, PrRect clip);

static PrViewDrawFn view_draw_fn(int vid) {
    /* Plugin-ready view dispatch table (clean seam for future custom graph/visualizer views) */
    static const PrViewDrawFn TABLE[VIEW_COUNT] = {
        [VIEW_FILES]        = draw_view_files,
        [VIEW_SEARCH]       = draw_view_search,
        [VIEW_SESSIONS]     = draw_view_sessions,
        [VIEW_MEMORY]       = draw_view_memory,
        [VIEW_FILE_VIEWER]  = draw_view_file_viewer,
        [VIEW_CONVERSATION] = draw_view_conversation,
        [VIEW_TELEMETRY]    = draw_view_telemetry,
        [VIEW_TRACE]        = draw_view_trace,
        [VIEW_KV_INSPECTOR] = draw_view_kv_inspector,
    };
    return (vid >= 0 && vid < VIEW_COUNT) ? TABLE[vid] : NULL;
}

static void render_panel_tree(PrApp *app, PrPanel *p, PrRect clip) {
    if (!p) return;
    if (p->split_axis != PR_SPLIT_NONE) {
        render_panel_tree(app, p->child[0], clip);
        render_panel_tree(app, p->child[1], clip);
        return;
    }

    PrUi *ui = &app->ui;
    PrRect r = p->computed_rect;
    for (size_t i = 0; i < ui->n_events; i++) {
        if (ui->events[i].kind == PR_EV_MOUSE_DOWN && pr_rect_contains(r, ui->events[i].pos)) app->focus_panel = p;
    }
    bool is_center = (p == app->center_panel);
    pr_plat_push_rect(ui->plat, r, is_center ? ui->theme.bg_panel : ui->theme.bg_sidebar, clip, 0.0f, 0.0f, 0.5f);

    const char *labels[PR_UI_MAX_TABS];
    for (int i = 0; i < p->n_tabs; i++) labels[i] = VIEW_LABELS[p->tabs[i]];
    PrRect tab_r = pr_rect(r.x0, r.y0, r.x1, r.y0 + 30.0f);
    float tabs_bottom;
    p->active_tab = pr_ui_tab_bar(ui, p, tab_r, &tabs_bottom, pr_rect_intersect(r, clip), labels, p->n_tabs, p->active_tab, is_center);

    if (p->collapsed || r.y1 - tabs_bottom <= 4.0f) return;

    PrRect body = pr_rect(r.x0, tabs_bottom, r.x1, r.y1);
    PrRect bclip = pr_rect_intersect(body, clip);
    PrViewDrawFn draw_fn = view_draw_fn(p->tabs[p->active_tab]);
    if (draw_fn) draw_fn(app, body, bclip);
}

/* ---------- Top Bar & RAD Command Palette ---------- */

#define PR_NOTICE_SEC 8.0

/* Before the panels, so that a click on the card doesn't reach what is below it */
static void close_notice_on_click(PrApp *app, PrRect clip) {
    if (pr_rect_w(app->notice_rect) <= 0.0f) return;
    if (!pr_ui_interact(&app->ui, pr_ui_hash("notice"), app->notice_rect, clip).clicked) return;
    pthread_mutex_lock(&app->ipc.mu);
    app->ipc.notice[0] = '\0';
    pthread_mutex_unlock(&app->ipc.mu);
}

/* The last error or warning, in a card under the top bar. Click to close. */
static void draw_notice(PrApp *app, PrRect top, PrRect clip) {
    PrUi *ui = &app->ui;
    char text[256];
    pthread_mutex_lock(&app->ipc.mu);
    snprintf(text, sizeof(text), "%s", app->ipc.notice);
    double left = app->ipc.notice_t + PR_NOTICE_SEC - pr_plat_time_sec();
    pthread_mutex_unlock(&app->ipc.mu);
    app->notice_rect = pr_rect(0, 0, 0, 0);
    if (!text[0] || left <= 0.0) return;

    float max_w = fminf(pr_rect_w(top) - 40.0f, 640.0f) - 28.0f;
    float tw = fminf(pr_plat_measure_text(ui->plat, PR_FONT_UI, 12.0f, text, strlen(text)) + 2.0f, max_w);
    float th = pr_ui_measure_wrapped(ui, PR_FONT_UI, 12.0f, tw, text, strlen(text));
    float cx = 0.5f * (top.x0 + top.x1);
    PrRect card = pr_rect(cx - 0.5f * tw - 14.0f, top.y1 + 8.0f, cx + 0.5f * tw + 14.0f, top.y1 + 24.0f + th);
    app->notice_rect = card;
    pr_ui_obs_record(ui, "notice", text, card, clip, true);
    pr_plat_push_rect(ui->plat, card, ui->theme.bg_card, clip, 6.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, card, ui->theme.amber, clip, 6.0f, 1.0f, 0.5f);
    pr_ui_draw_wrapped(ui, PR_FONT_UI, 12.0f, (PrVec2){card.x0 + 14.0f, card.y0 + 8.0f}, tw,
                       ui->theme.amber, clip, text, strlen(text));
    pr_plat_request_anim(ui->plat); /* until it goes away */
}

static void draw_top_bar(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    pr_plat_push_rect(ui->plat, r, ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y1 - 1.0f, r.x1, r.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    /* Narrow window: leave out the texts, so that every control stays in reach (see PR_MIN_WINDOW_W) */
    bool compact = pr_rect_w(r) < 1000.0f;

    /* Leave 78px on left for macOS window traffic lights */
    float x = r.x0 + 80.0f;
    float cy = r.y0 + 9.0f;

    if (app->logo_img) {
        PrRect lr = pr_rect(x, cy, x + 22.0f, cy + 22.0f);
        pr_plat_push_image(ui->plat, app->logo_img, lr, clip, 0.0f);
        x += 27.0f;
    }
    if (!compact) {
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 13.0f, (PrVec2){x, cy + 3.0f}, ui->theme.text, clip, "Poisson Rouge", 13);
        x += 102.0f;
    }

    /* Quiet neutral Vault switcher pill */
    const char *vname = (app->vault_cfg.n_vaults > 0) ? app->vault_cfg.vaults[0].name : "Vault";
    char vlbl[64];
    size_t vlen = strlen(vname), vmax = compact ? 11u : 20u;
    if (vlen > vmax) {
        vlen = vmax;
        while (vlen > 0 && ((unsigned char)vname[vlen] & 0xC0) == 0x80) vlen--;
    }
    snprintf(vlbl, sizeof(vlbl), "%.*s%s", (int)vlen, vname, vname[vlen] ? "…" : "");
    float vw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 11.0f, vlbl, strlen(vlbl)) + 18.0f;
    vw = fminf(vw, compact ? 100.0f : 150.0f);
    if (pr_ui_pill(ui, pr_ui_hash("top_vault_btn"), pr_rect(x, cy + 1.0f, x + vw, cy + 21.0f), clip,
                   vlbl, ui->theme.bg_card, ui->theme.text_muted)) {
        app->vault_modal_open = !app->vault_modal_open;
        app->palette_open = false;
        app->quick_open_open = false;
        app->file_modal_kind = PR_FMODAL_NONE;
        app->file_menu_kind = PR_FMENU_NONE;
        if (app->vault_modal_open) {
            pr_text_edit_clear(&app->vault_new_input);
            ui->focus_key = pr_ui_hash("vault_new_edit");
        }
    }
    x += vw + 12.0f;

    pthread_mutex_lock(&app->ipc.mu);
    PrConnState st = app->ipc.state;
    char eff[16];
    snprintf(eff, sizeof(eff), "%s", app->ipc.effort);
    char smsg[256];
    pr_ipc_activity_locked(&app->ipc, smsg, sizeof(smsg));
    bool ro_mode = app->ipc.tools.read_only_mode;
    bool tools_on = app->ipc.tools_enabled;
    int bg_jobs = pr_tools_active_jobs(&app->ipc.tools);
    pthread_mutex_unlock(&app->ipc.mu);

    /* Status dot, one button, then the text: nothing moves when the text changes */
    PrColor dot_col = ui->theme.text_dim;
    if (st == PR_CONN_READY)      dot_col = ui->theme.green;
    if (st == PR_CONN_SPAWNING)   dot_col = ui->theme.amber;
    if (st == PR_CONN_PREFILLING) dot_col = ui->theme.blue;
    if (st == PR_CONN_STREAMING)  dot_col = ui->theme.accent;
    if (st == PR_CONN_TOOL_EXEC)  dot_col = ui->theme.purple;
    pr_plat_push_rect(ui->plat, pr_rect(x, cy + 7.5f, x + 7.0f, cy + 14.5f), dot_col, clip, 3.5f, 0.0f, 0.5f);
    x += 12.0f;

    if (st == PR_CONN_OFFLINE) {
        if (pr_ui_button(ui, pr_ui_hash("top_spawn"), pr_rect(x, cy, x + 84.0f, cy + 22.0f), clip, "Wake Nano", true)) {
            if (!pr_ipc_connect(&app->ipc)) {
                pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir,
                                         app->kernels_metallib, app->tekken_path, app->profile_path);
            }
        }
        x += 92.0f;
    } else if (st == PR_CONN_READY) {
        if (pr_ui_button(ui, pr_ui_hash("top_sleep"), pr_rect(x, cy, x + 80.0f, cy + 22.0f), clip, "Sleep", false)) {
            pr_ipc_sleep_engine(&app->ipc);
        }
        x += 88.0f;
    } else if (st == PR_CONN_STREAMING || st == PR_CONN_PREFILLING || st == PR_CONN_TOOL_EXEC) {
        if (pr_ui_button(ui, pr_ui_hash("top_cancel"), pr_rect(x, cy, x + 80.0f, cy + 22.0f), clip, "Stop (Esc)", true)) {
            pr_ipc_cancel(&app->ipc);
        }
        x += 88.0f;
    }

    /* Right side: Cmd+K, X-Ray drawer toggle, and (only when Nano is awake) quiet engine controls */
    bool nano_awake = (st != PR_CONN_OFFLINE);
    float rx = r.x1 - 12.0f;
    if (pr_ui_button(ui, pr_ui_hash("top_palette"), pr_rect(rx - 56.0f, cy, rx, cy + 22.0f), clip, "Cmd+K", false)) {
        app->palette_open = !app->palette_open;
        if (app->palette_open) {
            pr_text_edit_clear(&app->palette_input);
            app->palette_sel = 0;
            ui->focus_key = pr_ui_hash("palette_edit");
        }
    }
    rx -= 62.0f;

    if (pr_ui_button(ui, pr_ui_hash("top_xray"), pr_rect(rx - 54.0f, cy, rx, cy + 22.0f), clip, "X-Ray", !app->hide_right)) {
        app->hide_right = !app->hide_right;
    }
    rx -= 62.0f;

    if (nano_awake) {
        static const char *EFF_LBLS[3] = { "low", "high", "max" };
        int eff_idx = (strcmp(eff, "high") == 0) ? 1 : (strcmp(eff, "max") == 0 ? 2 : 0);
        int picked_eff = pr_ui_segmented(ui, pr_ui_hash("top_eff_seg"), pr_rect(rx - 116.0f, cy, rx, cy + 22.0f),
                                         clip, EFF_LBLS, 3, eff_idx);
        if (picked_eff >= 0) pr_ipc_set_effort(&app->ipc, EFF_LBLS[picked_eff]);
        rx -= 124.0f;

        if (pr_ui_pill(ui, pr_ui_hash("top_tools_btn"), pr_rect(rx - 54.0f, cy + 1.0f, rx, cy + 21.0f), clip,
                       tools_on ? "Tools" : "No Tools",
                       tools_on ? ui->theme.bg_card : pr_rgba(0xECC276, 0.14f),
                       tools_on ? ui->theme.text_muted : ui->theme.amber)) {
            pr_ipc_set_tools_enabled(&app->ipc, !tools_on);
        }
        rx -= 60.0f;

        if (pr_ui_pill(ui, pr_ui_hash("top_ro_btn"), pr_rect(rx - 78.0f, cy + 1.0f, rx, cy + 21.0f), clip,
                       ro_mode ? "Read-Only" : "Read-Write",
                       ro_mode ? pr_rgba(0xECC276, 0.16f) : ui->theme.bg_card,
                       ro_mode ? ui->theme.amber : ui->theme.text_muted)) {
            pr_ipc_set_read_only(&app->ipc, !ro_mode);
        }
        rx -= 86.0f;
    }

    if (app->zoomed) {
        if (pr_ui_pill(ui, pr_ui_hash("top_zoom"), pr_rect(rx - 44.0f, cy + 1.0f, rx, cy + 21.0f), clip, "Zoom",
                       pr_rgba(0xECC276, 0.16f), ui->theme.amber)) app->zoomed = false;
        rx -= 52.0f;
    }
    if (bg_jobs > 0 && !(compact && app->zoomed)) { /* no room for both */
        char jb[24];
        snprintf(jb, sizeof(jb), "%d bg", bg_jobs);
        pr_ui_pill(ui, 0, pr_rect(rx - 44.0f, cy + 1.0f, rx, cy + 21.0f), clip, jb, pr_rgba(0x7DA9D8, 0.16f), ui->theme.blue);
        rx -= 52.0f;
    }

    if (rx > x + 60.0f) {
        PrRect sclip = pr_rect_intersect(pr_rect(x, r.y0, rx - 8.0f, r.y1), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.5f, (PrVec2){x, cy + 4.0f},
                          nano_awake ? ui->theme.text_muted : ui->theme.text_dim, sclip, smsg, strlen(smsg));
        pr_ui_obs_record(ui, "status", smsg, sclip, clip, false);
    }
}

/* ---------- Shared Fuzzy Picker (Cmd+K, Cmd+P, Move-to Folder Autocomplete) ---------- */

typedef struct {
    const char *label;
    const char *detail;
    int         id;
} PrPickerItem;

static int fuzzy_match_score(const char *hay, const char *ned, size_t nlen) {
    if (!ned || nlen == 0) return 1;
    if (!hay || !hay[0]) return 0;
    size_t hlen = strlen(hay);
    /* Direct case-insensitive substring bonus */
    if (line_contains_ci(hay, hlen, ned, nlen)) {
        int bonus = 200 - (int)(hlen > 120 ? 120 : hlen);
        if (strncasecmp(hay, ned, nlen) == 0) bonus += 80;
        return bonus > 10 ? bonus : 10;
    }
    /* Subsequence fuzzy match with word-boundary & consecutive bonuses */
    size_t ni = 0;
    int score = 0;
    int streak = 0;
    for (size_t hi = 0; hi < hlen && ni < nlen; hi++) {
        if (tolower((unsigned char)hay[hi]) == tolower((unsigned char)ned[ni])) {
            score += 4 + streak * 3;
            if (hi == 0 || hay[hi - 1] == '/' || hay[hi - 1] == '_' ||
                hay[hi - 1] == '-' || hay[hi - 1] == ' ') {
                score += 12;
            }
            streak++;
            ni++;
        } else {
            streak = 0;
        }
    }
    return (ni == nlen) ? (score > 0 ? score : 1) : 0;
}

/* Returns selected item's id (>=0), -1 if open, or -2 if dismissed by clicking backdrop */
static int draw_fuzzy_picker(
    PrUi *ui, uint64_t key, const char *title, const char *placeholder,
    PrTextEdit *input, int *io_sel, const PrPickerItem *items, int n_items,
    bool mono_rows, PrColor accent_col, const char *err_msg
) {
    PrRect vp = ui->viewport;
    pr_plat_push_rect(ui->plat, vp, pr_rgba(0x000000, 0.55f), vp, 0.0f, 0.0f, 0.5f);

    typedef struct { int idx; int score; } MatchEnt;
    MatchEnt top[14];
    int n_m = 0, n_found = 0;
    for (int i = 0; i < n_items; i++) {
        int sc = fuzzy_match_score(items[i].label, input->buf, input->len);
        if (sc <= 0) continue;
        n_found++;
        /* Insertion-sort into top 14 (stable by original order on ties) */
        int pos = n_m < 14 ? n_m : 13;
        if (n_m == 14 && sc <= top[13].score) continue;
        if (n_m < 14) n_m++;
        while (pos > 0 && top[pos - 1].score < sc) {
            top[pos] = top[pos - 1];
            pos--;
        }
        top[pos] = (MatchEnt){ i, sc };
    }
    if (*io_sel >= n_m) *io_sel = (n_m > 0) ? (n_m - 1) : 0;
    if (*io_sel < 0) *io_sel = 0;

    float hdr_extra = (title && title[0]) ? 24.0f : 0.0f;
    float err_extra = (err_msg && err_msg[0]) ? 20.0f : 0.0f;
    float row_h = 27.0f;
    float pw = 520.0f;
    float more_h = n_found > n_m ? 20.0f : 0.0f;
    float ph = 62.0f + hdr_extra + err_extra + (float)(n_m > 0 ? n_m : 1) * row_h + more_h;
    if (ph < 96.0f + hdr_extra) ph = 96.0f + hdr_extra;
    if (ph > vp.y1 - 100.0f) ph = vp.y1 - 100.0f;
    PrRect box = pr_rect(0.5f * (vp.x1 - pw), 84.0f, 0.5f * (vp.x1 + pw), 84.0f + ph);

    pr_plat_push_rect(ui->plat, pr_rect(box.x0 + 3.0f, box.y0 + 6.0f, box.x1 + 3.0f, box.y1 + 8.0f),
                      pr_rgba(0x000000, 0.42f), vp, 10.0f, 0.0f, 3.0f);
    pr_plat_push_rect(ui->plat, box, ui->theme.bg_panel, vp, 8.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, box, accent_col, vp, 8.0f, 1.0f, 0.5f);

    float y = box.y0 + 12.0f;
    if (title && title[0]) {
        PrRect tclip = pr_rect_intersect(pr_rect(box.x0 + 14.0f, y, box.x1 - 14.0f, y + 20.0f), box);
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 12.0f, (PrVec2){box.x0 + 14.0f, y},
                          ui->theme.text_muted, tclip, title, strlen(title));
        y += 24.0f;
    }

    PrRect in_r = pr_rect(box.x0 + 12.0f, y, box.x1 - 12.0f, y + 32.0f);
    bool enter = pr_ui_text_edit(ui, key, in_r, box, input, placeholder, false);
    y += 40.0f;

    if (err_msg && err_msg[0]) {
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){box.x0 + 14.0f, y - 2.0f},
                          ui->theme.red, box, err_msg, strlen(err_msg));
        y += 20.0f;
    }

    for (size_t i = 0; i < ui->n_events; i++) {
        if (ui->events[i].kind == PR_EV_KEY_DOWN) {
            if (ui->events[i].key == PR_KEY_DOWN && n_m > 0) *io_sel = (*io_sel + 1) % n_m;
            if (ui->events[i].key == PR_KEY_UP && n_m > 0)   *io_sel = (*io_sel + n_m - 1) % n_m;
        }
    }

    int chosen_id = -1;
    if (enter && n_m > 0) chosen_id = items[top[*io_sel].idx].id;

    if (n_m == 0) {
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 12.0f, (PrVec2){box.x0 + 18.0f, y + 4.0f},
                          ui->theme.text_dim, box, "No matches", 10);
    }
    for (int mi = 0; mi < n_m && y + row_h - 2.0f < box.y1 - 6.0f; mi++) {
        const PrPickerItem *it = &items[top[mi].idx];
        PrRect rr = pr_rect(box.x0 + 10.0f, y, box.x1 - 10.0f, y + row_h - 2.0f);
        uint64_t rk = key ^ ((uint64_t)(mi + 1) * 0x9E3779B97F4A7C15ULL);
        PrUiSignal sig = pr_ui_interact(ui, rk, rr, box);
        pr_ui_obs_record(ui, "picker_row", it->label, rr, box, mi == *io_sel);
        if (sig.hovered) {
            *io_sel = mi;
            pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
        }
        if (sig.clicked) chosen_id = it->id;
        if (mi == *io_sel) {
            PrColor sel_bg = accent_col;
            sel_bg.a = 0.20f;
            pr_plat_push_rect(ui->plat, rr, sel_bg, box, 5.0f, 0.0f, 0.5f);
        }
        float right_pad = 10.0f;
        if (it->detail && it->detail[0]) {
            float dw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 10.5f, it->detail, strlen(it->detail));
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){rr.x1 - dw - 10.0f, rr.y0 + 5.0f},
                              ui->theme.text_dim, box, it->detail, strlen(it->detail));
            right_pad = dw + 20.0f;
        }
        PrRect lclip = pr_rect_intersect(pr_rect(rr.x0 + 10.0f, rr.y0, rr.x1 - right_pad, rr.y1), box);
        pr_plat_draw_text(ui->plat, mono_rows ? PR_FONT_MONO : PR_FONT_UI, mono_rows ? 12.0f : 12.5f,
                          (PrVec2){rr.x0 + 10.0f, rr.y0 + 4.0f},
                          (mi == *io_sel) ? ui->theme.text : ui->theme.text_muted,
                          lclip, it->label, strlen(it->label));
        y += row_h;
    }

    if (n_found > n_m) {
        char more[64];
        snprintf(more, sizeof(more), "%d more, type to narrow", n_found - n_m);
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){box.x0 + 18.0f, y + 1.0f},
                          ui->theme.text_dim, box, more, strlen(more));
        pr_ui_obs_record(ui, "label", more, pr_rect(box.x0 + 18.0f, y, box.x1 - 10.0f, y + 18.0f), box, false);
    }

    if (chosen_id < 0) {
        for (size_t ei = 0; ei < ui->n_events; ei++) {
            if (ui->events[ei].kind == PR_EV_MOUSE_DOWN && !pr_rect_contains(box, ui->events[ei].pos)) {
                return -2;
            }
        }
    }
    return chosen_id;
}

/* Every command, once: the Cmd+K menu and the shortcuts both come from this table */
typedef enum {
    CMD_PALETTE,
    CMD_QUICK_OPEN, CMD_BACK, CMD_FORWARD, CMD_NEW_NOTE, CMD_NEW_FOLDER, CMD_FIND, CMD_SEARCH, CMD_EDIT_MODE,
    CMD_VAULTS, CMD_OPEN_FOLDER,
    CMD_WAKE, CMD_SLEEP, CMD_QUICK_ASK, CMD_NEW_THREAD, CMD_COMPACT, CMD_READ_ONLY, CMD_TOOLS,
    CMD_ZOOM, CMD_LEFT_SIDEBAR, CMD_XRAY, CMD_RESET_LAYOUT,
    CMD_SHOW_EDITOR, CMD_SHOW_CHAT, CMD_SHOW_FILES, CMD_SHOW_SESSIONS, CMD_SHOW_TRACE, CMD_SHOW_LOG, CMD_WRITE,
    CMD_DUMP_KV, CMD_RESET_KV, CMD_EFFORT_LOW, CMD_EFFORT_HIGH, CMD_EFFORT_MAX, CMD_CTX_32K, CMD_CTX_64K, CMD_CTX_128K,
} PrCommand;

static const struct {
    PrCommand   id;
    const char *label;
    PrKey       key;
    uint32_t    mods;
    const char *note; /* shown in the menu if there is no shortcut */
} COMMANDS[] = {
    { CMD_PALETTE,       "Command Menu",                    PR_KEY_K,     PR_MOD_CMD, NULL },
    { CMD_QUICK_OPEN,    "Open File...",                    PR_KEY_P,     PR_MOD_CMD, NULL },
    { CMD_BACK,          "Go Back",                         PR_KEY_LEFT,  PR_MOD_CMD | PR_MOD_ALT, NULL },
    { CMD_FORWARD,       "Go Forward",                      PR_KEY_RIGHT, PR_MOD_CMD | PR_MOD_ALT, NULL },
    { CMD_NEW_NOTE,      "New Markdown Note",               PR_KEY_N,     PR_MOD_CMD, NULL },
    { CMD_NEW_FOLDER,    "New Folder in Vault",             PR_KEY_NONE,  0, NULL },
    { CMD_FIND,          "Find in File",                    PR_KEY_F,     PR_MOD_CMD, NULL },
    { CMD_SEARCH,        "Search the Vault",                PR_KEY_F,     PR_MOD_CMD | PR_MOD_SHIFT, NULL },
    { CMD_EDIT_MODE,     "Edit / Split / Preview",          PR_KEY_E,     PR_MOD_CMD, NULL },
    { CMD_VAULTS,        "Switch / Create Vault",           PR_KEY_NONE,  0, NULL },
    { CMD_OPEN_FOLDER,   "Open Workspace Folder...",        PR_KEY_O,     PR_MOD_CMD, NULL },
    { CMD_WAKE,          "Wake Nano (95.2B Local Engine)",  PR_KEY_NONE,  0, NULL },
    { CMD_SLEEP,         "Sleep Nano (Unload 95.2B)",       PR_KEY_NONE,  0, "0 MiB" },
    { CMD_QUICK_ASK,     "Quick Ask (Ephemeral Chat)",      PR_KEY_NONE,  0, NULL },
    { CMD_NEW_THREAD,    "New Persistent Project Thread",   PR_KEY_NONE,  0, NULL },
    { CMD_COMPACT,       "Compact Conversation",            PR_KEY_NONE,  0, "/compact" },
    { CMD_READ_ONLY,     "Toggle Read-Only Sandbox Mode",   PR_KEY_NONE,  0, NULL },
    { CMD_TOOLS,         "Toggle Companion Tools ON / OFF", PR_KEY_NONE,  0, NULL },
    { CMD_ZOOM,          "Zoom Panel / Show All",           PR_KEY_ENTER, PR_MOD_CMD | PR_MOD_SHIFT, NULL },
    { CMD_LEFT_SIDEBAR,  "Toggle Left Sidebar",             PR_KEY_B,     PR_MOD_CMD, NULL },
    { CMD_XRAY,          "Toggle Right X-Ray Drawer",       PR_KEY_I,     PR_MOD_CMD, NULL },
    { CMD_RESET_LAYOUT,  "Reset Panel Layout",              PR_KEY_NONE,  0, NULL },
    { CMD_SHOW_EDITOR,   "Show Editor",                     PR_KEY_1,     PR_MOD_CMD, NULL },
    { CMD_SHOW_CHAT,     "Show Conversation",               PR_KEY_2,     PR_MOD_CMD, NULL },
    { CMD_SHOW_FILES,    "Show Files",                      PR_KEY_3,     PR_MOD_CMD, NULL },
    { CMD_SHOW_SESSIONS, "Show Sessions",                   PR_KEY_4,     PR_MOD_CMD, NULL },
    { CMD_SHOW_TRACE,    "Show Trace",                      PR_KEY_5,     PR_MOD_CMD, NULL },
    { CMD_SHOW_LOG,      "Show Chat Log in Finder",         PR_KEY_NONE,  0, NULL },
    { CMD_WRITE,         "Write to Nano",                   PR_KEY_L,     PR_MOD_CMD, NULL },
    { CMD_DUMP_KV,       "Dump Live KV History",            PR_KEY_NONE,  0, NULL },
    { CMD_RESET_KV,      "Reset KV Context",                PR_KEY_NONE,  0, NULL },
    { CMD_EFFORT_LOW,    "Set Effort: low",                 PR_KEY_NONE,  0, NULL },
    { CMD_EFFORT_HIGH,   "Set Effort: high",                PR_KEY_NONE,  0, NULL },
    { CMD_EFFORT_MAX,    "Set Effort: max",                 PR_KEY_NONE,  0, NULL },
    { CMD_CTX_32K,       "Set Context: 32K",                PR_KEY_NONE,  0, "352 MiB" },
    { CMD_CTX_64K,       "Set Context: 64K",                PR_KEY_NONE,  0, "704 MiB" },
    { CMD_CTX_128K,      "Set Context: 128K",               PR_KEY_NONE,  0, "1.38 GiB" },
};
#define N_COMMANDS ((int)(sizeof(COMMANDS) / sizeof(COMMANDS[0])))

static void format_shortcut(PrKey key, uint32_t mods, char *out, size_t cap) {
    static const char *const NAMES[] = {
        [PR_KEY_ENTER] = "Enter", [PR_KEY_LEFT] = "Left", [PR_KEY_RIGHT] = "Right",
        [PR_KEY_B] = "B", [PR_KEY_E] = "E", [PR_KEY_F] = "F", [PR_KEY_I] = "I", [PR_KEY_K] = "K", [PR_KEY_L] = "L",
        [PR_KEY_N] = "N", [PR_KEY_O] = "O", [PR_KEY_P] = "P",
        [PR_KEY_1] = "1", [PR_KEY_2] = "2", [PR_KEY_3] = "3", [PR_KEY_4] = "4", [PR_KEY_5] = "5",
    };
    const char *name = (size_t)key < sizeof(NAMES) / sizeof(NAMES[0]) ? NAMES[key] : NULL;
    snprintf(out, cap, "%s%s%s%s", (mods & PR_MOD_CMD) ? "Cmd+" : "", (mods & PR_MOD_ALT) ? "Option+" : "",
             (mods & PR_MOD_SHIFT) ? "Shift+" : "", name ? name : "?");
}

static void app_run_command(PrApp *app, PrCommand cmd) {
    PrUi *ui = &app->ui;
    switch (cmd) {
        case CMD_PALETTE:
            app->quick_open_open = false;
            app->palette_open = !app->palette_open;
            if (app->palette_open) {
                pr_text_edit_clear(&app->palette_input);
                app->palette_sel = 0;
                ui->focus_key = pr_ui_hash("palette_edit");
            }
            break;
        case CMD_QUICK_OPEN:
            app->palette_open = false;
            app->quick_open_open = !app->quick_open_open;
            if (app->quick_open_open) {
                pr_text_edit_clear(&app->quick_open_input);
                app->quick_open_sel = 0;
                ui->focus_key = pr_ui_hash("quick_open_edit");
            }
            break;
        case CMD_BACK:    app_go(app, -1); break;
        case CMD_FORWARD: app_go(app, 1); break;
        case CMD_NEW_NOTE:
            if (app->file_modal_kind == PR_FMODAL_NEW_NOTE) app->file_modal_kind = PR_FMODAL_NONE;
            else app_open_file_modal(app, PR_FMODAL_NEW_NOTE, "", NULL);
            break;
        case CMD_NEW_FOLDER: app_open_file_modal(app, PR_FMODAL_NEW_FOLDER, "", NULL); break;
        case CMD_FIND:
            app->viewer_find_open = true;
            app_focus_view(app, VIEW_FILE_VIEWER);
            ui->focus_key = pr_ui_hash("fv_find_edit");
            break;
        case CMD_SEARCH:
            app->palette_open = false;
            app->quick_open_open = false;
            app_focus_view(app, VIEW_SEARCH);
            ui->focus_key = pr_ui_hash("proj_search_edit");
            break;
        case CMD_EDIT_MODE:
            if (app->editor.is_markdown) app->editor.mode = (PrEditMode)((app->editor.mode + 1) % 3);
            break;
        case CMD_VAULTS:
            app->vault_modal_open = true;
            pr_text_edit_clear(&app->vault_new_input);
            ui->focus_key = pr_ui_hash("vault_new_edit");
            break;
        case CMD_OPEN_FOLDER: pr_plat_pick_folder_async(app->plat, app->workspace_root); break;
        case CMD_WAKE:
            if (!pr_ipc_connect(&app->ipc)) {
                pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir, app->kernels_metallib, app->tekken_path, app->profile_path);
            }
            break;
        case CMD_SLEEP: pr_ipc_sleep_engine(&app->ipc); break;
        case CMD_QUICK_ASK:
            if (!app_block_if_busy(app, "switching to Quick Ask")) {
                pr_ipc_reset(&app->ipc);
                pr_sessions_enter_quick_ask(&app->sessions);
                app_sync_session_ckpt(app, false);
                app_focus_view(app, VIEW_CONVERSATION);
            }
            break;
        case CMD_NEW_THREAD:
            if (!app_block_if_busy(app, "starting a new thread")) {
                pr_ipc_reset(&app->ipc);
                pr_sessions_new_thread(&app->sessions, NULL);
                app_sync_session_ckpt(app, false);
                app_focus_view(app, VIEW_CONVERSATION);
            }
            break;
        case CMD_COMPACT:
            app_sync_session_ckpt(app, true);
            pr_ipc_compact(&app->ipc);
            break;
        case CMD_READ_ONLY: pr_ipc_set_read_only(&app->ipc, !app->ipc.tools.read_only_mode); break;
        case CMD_TOOLS:     pr_ipc_set_tools_enabled(&app->ipc, !app->ipc.tools_enabled); break;
        case CMD_ZOOM:
            app->zoomed = !app->zoomed;
            if (app->zoomed) app_focused_panel(app)->collapsed = false;
            break;
        case CMD_LEFT_SIDEBAR: app->zoomed = false; app->hide_left = !app->hide_left; break;
        case CMD_XRAY:         app->zoomed = false; app->hide_right = !app->hide_right; break;
        case CMD_RESET_LAYOUT: app->zoomed = false; app_build_default_panels(app); break;
        case CMD_SHOW_EDITOR:   app_focus_view(app, VIEW_FILE_VIEWER); break;
        case CMD_SHOW_CHAT:     app_focus_view(app, VIEW_CONVERSATION); break;
        case CMD_SHOW_FILES:    app_focus_view(app, VIEW_FILES); break;
        case CMD_SHOW_SESSIONS: app_focus_view(app, VIEW_SESSIONS); break;
        case CMD_SHOW_TRACE:    app_focus_view(app, VIEW_TRACE); break;
        case CMD_SHOW_LOG:      app_show_log(app, app->sessions.is_quick_ask ? "" : app->sessions.active_id); break;
        case CMD_WRITE:
            app->palette_open = false;
            app->quick_open_open = false;
            app_focus_view(app, VIEW_CONVERSATION);
            ui->focus_key = pr_ui_hash("composer_edit");
            break;
        case CMD_DUMP_KV:     pr_ipc_request_history(&app->ipc); break;
        case CMD_RESET_KV:    pr_ipc_reset(&app->ipc); break;
        case CMD_EFFORT_LOW:  pr_ipc_set_effort(&app->ipc, "low"); break;
        case CMD_EFFORT_HIGH: pr_ipc_set_effort(&app->ipc, "high"); break;
        case CMD_EFFORT_MAX:  pr_ipc_set_effort(&app->ipc, "max"); break;
        case CMD_CTX_32K:     app_set_context_size(app, 32768u); break;
        case CMD_CTX_64K:     app_set_context_size(app, 65536u); break;
        case CMD_CTX_128K:    app_set_context_size(app, 131072u); break;
    }
}

static void app_run_shortcuts(PrApp *app) {
    PrUi *ui = &app->ui;
    const uint32_t all = PR_MOD_CMD | PR_MOD_ALT | PR_MOD_SHIFT | PR_MOD_CTRL;
    for (size_t i = 0; i < ui->n_events; i++) {
        const PrEvent *e = &ui->events[i];
        if (e->kind != PR_EV_KEY_DOWN || e->key == PR_KEY_NONE) continue;
        for (int c = 0; c < N_COMMANDS; c++) {
            if (e->key != COMMANDS[c].key || (e->mods & all) != COMMANDS[c].mods) continue;
            ui->events_taken[i] = true; /* not also typed into a text field */
            app_run_command(app, COMMANDS[c].id);
            break;
        }
    }
}

static void draw_command_palette(PrApp *app) {
    PrPickerItem items[N_COMMANDS];
    char keys[N_COMMANDS][32];
    int n = 0;
    for (int c = 0; c < N_COMMANDS; c++) {
        if (COMMANDS[c].id == CMD_PALETTE) continue; /* this menu */
        if (COMMANDS[c].key != PR_KEY_NONE) format_shortcut(COMMANDS[c].key, COMMANDS[c].mods, keys[c], sizeof(keys[c]));
        items[n++] = (PrPickerItem){ COMMANDS[c].label, COMMANDS[c].key != PR_KEY_NONE ? keys[c] : COMMANDS[c].note, (int)COMMANDS[c].id };
    }
    int picked = draw_fuzzy_picker(&app->ui, pr_ui_hash("palette_edit"), NULL, "Type a command...",
                                   &app->palette_input, &app->palette_sel, items, n,
                                   false, app->ui.theme.accent, NULL);
    if (picked == -2) { app->palette_open = false; return; }
    if (picked >= 0) {
        app->palette_open = false;
        app->ui.focus_key = pr_ui_hash("composer_edit");
        app_run_command(app, (PrCommand)picked);
    }
}

static void draw_quick_open(PrApp *app) {
    app_ensure_proj_index(app);
    PrPickerItem *items = calloc((size_t)(app->n_proj_files > 0 ? app->n_proj_files : 1), sizeof(PrPickerItem));
    if (!items) return;
    for (int i = 0; i < app->n_proj_files; i++) {
        items[i] = (PrPickerItem){ app->proj_files[i], NULL, i };
    }
    int open_idx = draw_fuzzy_picker(&app->ui, pr_ui_hash("quick_open_edit"), NULL, "Quick Open file (Cmd+P)...",
                                     &app->quick_open_input, &app->quick_open_sel, items, app->n_proj_files,
                                     true, app->ui.theme.blue, NULL);
    free(items);
    if (open_idx == -2) { app->quick_open_open = false; return; }
    if (open_idx >= 0 && open_idx < app->n_proj_files) {
        app->quick_open_open = false;
        char abs_p[1024];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, app->proj_files[open_idx]);
        pr_app_open_file(app, abs_p, app->proj_files[open_idx]);
    }
}

static void draw_vault_modal(PrApp *app) {
    PrUi *ui = &app->ui;
    PrRect vp = ui->viewport;
    pr_plat_push_rect(ui->plat, vp, pr_rgba(0x000000, 0.55f), vp, 0.0f, 0.0f, 0.5f);

    float pw = 520.0f;
    int nv = app->vault_cfg.n_vaults;
    float ph = 136.0f + (float)(nv > 0 ? (nv < 8 ? nv : 8) : 1) * 32.0f;
    PrRect box = pr_rect(0.5f * (vp.x1 - pw), 92.0f, 0.5f * (vp.x1 + pw), 92.0f + ph);
    pr_plat_push_rect(ui->plat, box, ui->theme.bg_panel, vp, 8.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, box, ui->theme.purple, vp, 8.0f, 1.0f, 0.5f);

    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 13.0f, (PrVec2){box.x0 + 14.0f, box.y0 + 12.0f},
                      ui->theme.text, box, "Vaults & Workspaces", 19);
    if (pr_ui_button(ui, pr_ui_hash("vm_open"), pr_rect(box.x1 - 122.0f, box.y0 + 8.0f, box.x1 - 12.0f, box.y0 + 32.0f),
                     box, "Open Folder...", false)) {
        app->vault_modal_open = false;
        pr_plat_pick_folder_async(app->plat, app->workspace_root);
    }

    /* Create new vault input */
    PrRect in_r = pr_rect(box.x0 + 14.0f, box.y0 + 42.0f, box.x1 - 110.0f, box.y0 + 70.0f);
    bool enter = pr_ui_text_edit(ui, pr_ui_hash("vault_new_edit"), in_r, box, &app->vault_new_input,
                                 "New vault path (e.g. ~/Notes/MyVault)...", false);
    bool create_btn = pr_ui_button(ui, pr_ui_hash("vm_create"), pr_rect(box.x1 - 102.0f, box.y0 + 42.0f, box.x1 - 12.0f, box.y0 + 70.0f),
                                   box, "Create Vault", true);
    if ((enter || create_btn) && app->vault_new_input.len > 0) {
        char expanded[1024];
        if (app->vault_new_input.buf[0] == '~' && getenv("HOME")) {
            snprintf(expanded, sizeof(expanded), "%s%s", getenv("HOME"), app->vault_new_input.buf + 1);
        } else {
            snprintf(expanded, sizeof(expanded), "%s", app->vault_new_input.buf);
        }
        if (pr_vault_create_new(&app->vault_cfg, expanded, true)) {
            app->vault_modal_open = false;
            app_set_workspace(app, expanded);
        }
    }

    float y = box.y0 + 84.0f;
    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 10.0f, (PrVec2){box.x0 + 14.0f, y},
                      ui->theme.text_dim, box, "RECENT VAULTS", 13);
    y += 18.0f;
    char switch_to[1024] = {0};
    for (int i = 0; i < nv && i < 8; i++) {
        const PrVaultEntry *ve = &app->vault_cfg.vaults[i];
        PrRect rr = pr_rect(box.x0 + 12.0f, y, box.x1 - 12.0f, y + 28.0f);
        uint64_t vk = pr_ui_hash("vrow") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
        PrUiSignal sig = pr_ui_interact(ui, vk, rr, box);
        if (sig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
        if (sig.clicked) snprintf(switch_to, sizeof(switch_to), "%s", ve->path);
        pr_plat_push_rect(ui->plat, rr, (i == 0) ? pr_rgba(0xB69AF7, 0.16f) : (sig.hovered ? ui->theme.bg_hover : ui->theme.bg_card),
                          box, 4.0f, 0.0f, 0.5f);
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 12.0f, (PrVec2){rr.x0 + 10.0f, rr.y0 + 6.0f},
                          ui->theme.text, box, ve->name, strlen(ve->name));
        float nw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 12.0f, ve->name, strlen(ve->name));
        PrRect pclip = pr_rect_intersect(pr_rect(rr.x0 + nw + 20.0f, rr.y0, rr.x1 - 8.0f, rr.y1), box);
        pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){rr.x0 + nw + 20.0f, rr.y0 + 7.0f},
                          ui->theme.text_dim, pclip, ve->path, strlen(ve->path));
        y += 32.0f;
    }
    if (switch_to[0]) {
        app->vault_modal_open = false;
        app_set_workspace(app, switch_to);
    }
}

/* Put a file's path in the message being written, so Nano knows which file to read */
static void app_mention_file(PrApp *app, const char *rel) {
    char ref[520];
    int n = snprintf(ref, sizeof(ref), "`%s` ", rel);
    if (n > 0 && (size_t)n < sizeof(ref)) pr_text_edit_insert(&app->composer, ref, (size_t)n);
}

static void draw_file_menu(PrApp *app) {
    PrUi *ui = &app->ui;
    PrRect vp = ui->viewport;

    typedef struct {
        const char *label;
        int         action;
        bool        danger;
        bool        sep_before;
    } MenuItem;

    enum {
        ACT_NEW_NOTE = 1,
        ACT_NEW_FOLDER,
        ACT_OPEN,
        ACT_RENAME,
        ACT_MOVE,
        ACT_REVEAL,
        ACT_TRASH,
        ACT_REFRESH,
    };

    MenuItem items[8];
    int n_items = 0;
    if (app->file_menu_kind == PR_FMENU_PLUS) {
        items[n_items++] = (MenuItem){ "New Note    Cmd+N", ACT_NEW_NOTE,   false, false };
        items[n_items++] = (MenuItem){ "New Folder",        ACT_NEW_FOLDER, false, false };
    } else if (app->file_menu_kind == PR_FMENU_EMPTY) {
        items[n_items++] = (MenuItem){ "New Note",          ACT_NEW_NOTE,   false, false };
        items[n_items++] = (MenuItem){ "New Folder",        ACT_NEW_FOLDER, false, false };
        items[n_items++] = (MenuItem){ "Refresh",           ACT_REFRESH,    false, true  };
    } else if (app->file_menu_kind == PR_FMENU_DIR) {
        items[n_items++] = (MenuItem){ "New Note Here",     ACT_NEW_NOTE,   false, false };
        items[n_items++] = (MenuItem){ "New Folder Here",   ACT_NEW_FOLDER, false, false };
        items[n_items++] = (MenuItem){ "Rename...",         ACT_RENAME,     false, true  };
        items[n_items++] = (MenuItem){ "Move to...",        ACT_MOVE,       false, false };
        items[n_items++] = (MenuItem){ "Reveal in Finder",  ACT_REVEAL,     false, true  };
        items[n_items++] = (MenuItem){ "Move to Trash",     ACT_TRASH,      true,  false };
    } else if (app->file_menu_kind == PR_FMENU_FILE) {
        items[n_items++] = (MenuItem){ "Open",              ACT_OPEN,       false, false };
        items[n_items++] = (MenuItem){ "Rename...",         ACT_RENAME,     false, true  };
        items[n_items++] = (MenuItem){ "Move to...",        ACT_MOVE,       false, false };
        items[n_items++] = (MenuItem){ "Reveal in Finder",  ACT_REVEAL,     false, true  };
        items[n_items++] = (MenuItem){ "Move to Trash",     ACT_TRASH,      true,  false };
    }

    float mw = 178.0f;
    float row_h = 26.0f;
    float sep_extra = 0.0f;
    for (int i = 0; i < n_items; i++) if (items[i].sep_before) sep_extra += 7.0f;
    float mh = 10.0f + (float)n_items * row_h + sep_extra;

    float mx = app->file_menu_pos.x;
    float my = app->file_menu_pos.y;
    if (mx + mw > vp.x1 - 8.0f) mx = vp.x1 - mw - 8.0f;
    if (my + mh > vp.y1 - 8.0f) my = vp.y1 - mh - 8.0f;
    if (mx < 8.0f) mx = 8.0f;
    if (my < 44.0f) my = 44.0f;

    PrRect box = pr_rect(mx, my, mx + mw, my + mh);
    /* Subtle shadow + elevated card */
    pr_plat_push_rect(ui->plat, pr_rect(box.x0 + 2.0f, box.y0 + 4.0f, box.x1 + 2.0f, box.y1 + 6.0f),
                      pr_rgba(0x000000, 0.38f), vp, 8.0f, 0.0f, 2.0f);
    pr_plat_push_rect(ui->plat, box, ui->theme.bg_card, vp, 7.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, box, pr_rgba(0x7DAEE8, 0.24f), vp, 7.0f, 1.0f, 0.5f);

    int chosen = 0;
    float y = box.y0 + 5.0f;
    for (int i = 0; i < n_items; i++) {
        if (items[i].sep_before) {
            pr_plat_push_rect(ui->plat, pr_rect(box.x0 + 8.0f, y + 3.0f, box.x1 - 8.0f, y + 4.0f),
                              ui->theme.border, box, 0.0f, 0.0f, 0.5f);
            y += 7.0f;
        }
        PrRect rr = pr_rect(box.x0 + 5.0f, y, box.x1 - 5.0f, y + row_h);
        uint64_t mk = pr_ui_hash("fmenu_item") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
        PrUiSignal sig = pr_ui_interact(ui, mk, rr, box);
        pr_ui_obs_record(ui, "menu_item", items[i].label, rr, box, sig.hovered);
        if (sig.hovered) {
            pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
            PrColor hbg = items[i].danger ? pr_rgba(0xF06E6A, 0.16f) : ui->theme.bg_hover;
            pr_plat_push_rect(ui->plat, rr, hbg, box, 5.0f, 0.0f, 0.5f);
        }
        PrColor fg = items[i].danger ? (sig.hovered ? ui->theme.red : pr_rgba(0xF06E6A, 0.85f))
                                     : (sig.hovered ? ui->theme.text : ui->theme.text_muted);
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 12.0f, (PrVec2){rr.x0 + 9.0f, rr.y0 + 5.0f},
                          fg, box, items[i].label, strlen(items[i].label));
        if (sig.clicked) chosen = items[i].action;
        y += row_h;
    }

    /* Dismiss on click outside the menu */
    if (!chosen) {
        for (size_t ei = 0; ei < ui->n_events; ei++) {
            if (ui->events[ei].kind == PR_EV_MOUSE_DOWN && !pr_rect_contains(box, ui->events[ei].pos)) {
                app->file_menu_kind = PR_FMENU_NONE;
                break;
            }
        }
        return;
    }

    char tgt[512];
    snprintf(tgt, sizeof(tgt), "%s", app->file_menu_target);
    app->file_menu_kind = PR_FMENU_NONE;

    if (chosen == ACT_NEW_NOTE) {
        app_open_file_modal(app, PR_FMODAL_NEW_NOTE, tgt, NULL);
    } else if (chosen == ACT_NEW_FOLDER) {
        app_open_file_modal(app, PR_FMODAL_NEW_FOLDER, tgt, NULL);
    } else if (chosen == ACT_OPEN && tgt[0]) {
        char abs_p[1280];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, tgt);
        pr_app_open_file(app, abs_p, tgt);
    } else if (chosen == ACT_RENAME && tgt[0]) {
        const char *bn = strrchr(tgt, '/');
        bn = bn ? (bn + 1) : tgt;
        app_open_file_modal(app, PR_FMODAL_RENAME, tgt, bn);
    } else if (chosen == ACT_MOVE && tgt[0]) {
        app_open_file_modal(app, PR_FMODAL_MOVE, tgt, NULL);
    } else if (chosen == ACT_REVEAL && tgt[0]) {
        char abs_p[1280];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, tgt);
        pr_plat_reveal_in_finder(abs_p);
    } else if (chosen == ACT_TRASH && tgt[0]) {
        app_trash_rel_path(app, tgt);
    } else if (chosen == ACT_REFRESH) {
        pr_app_refresh_dir(app);
        pr_app_refresh_memories(app);
        app->vault_idx.dirty = true;
    }
}

static void draw_file_modal(PrApp *app) {
    PrUi *ui = &app->ui;

    /* Move-to uses the shared fuzzy folder picker so you never type paths from memory! */
    if (app->file_modal_kind == PR_FMODAL_MOVE) {
        app_ensure_proj_index(app);
        const int create_id = app->n_proj_dirs + 1; /* 0 is the vault root, then the folders */
        PrPickerItem *items = calloc((size_t)app->n_proj_dirs + 2, sizeof(PrPickerItem)); /* root and "create" */
        if (!items) return;
        int n_items = 0;
        if (drag_can_drop_on_dir(app->file_modal_target, "")) {
            items[n_items++] = (PrPickerItem){ "(vault root)", "/", 0 };
        }
        for (int i = 0; i < app->n_proj_dirs; i++) {
            if (drag_can_drop_on_dir(app->file_modal_target, app->proj_dirs[i])) {
                items[n_items++] = (PrPickerItem){ app->proj_dirs[i], "folder", i + 1 };
            }
        }
        /* Optional live "Create & move into '<typed>'" fallback when user types a new folder name */
        char create_lbl[600] = {0};
        if (app->file_modal_input.len > 0) {
            bool exact = false;
            for (int i = 0; i < app->n_proj_dirs; i++) {
                if (strcmp(app->proj_dirs[i], app->file_modal_input.buf) == 0) { exact = true; break; }
            }
            if (!exact) {
                snprintf(create_lbl, sizeof(create_lbl), "Create folder & move -> %s/", app->file_modal_input.buf);
                items[n_items++] = (PrPickerItem){ create_lbl, "new", create_id };
            }
        }
        char title_buf[600];
        snprintf(title_buf, sizeof(title_buf), "Move '%s' to folder", app->file_modal_target);
        int picked = draw_fuzzy_picker(ui, pr_ui_hash("file_modal_edit"), title_buf,
                                       "Filter vault folders (or type a new folder)...",
                                       &app->file_modal_input, &app->file_modal_sel,
                                       items, n_items, true, ui->theme.accent, app->file_modal_err);
        free(items);
        if (picked == -2) { app->file_modal_kind = PR_FMODAL_NONE; return; }
        if (picked >= 0) {
            const char *dst_dir = (picked == 0) ? ""
                                : (picked == create_id) ? app->file_modal_input.buf
                                : app->proj_dirs[picked - 1];
            if (app_move_path_to_dir(app, app->file_modal_target, dst_dir,
                                     app->file_modal_err, sizeof(app->file_modal_err))) {
                app->file_modal_kind = PR_FMODAL_NONE;
            }
        }
        return;
    }

    PrRect vp = ui->viewport;
    pr_plat_push_rect(ui->plat, vp, pr_rgba(0x000000, 0.55f), vp, 0.0f, 0.0f, 0.5f);

    const char *title = "New Markdown Note";
    const char *ph_str = "ideas/my-note.md";
    const char *btn_lbl = "Create";
    if (app->file_modal_kind == PR_FMODAL_NEW_FOLDER) {
        title = "New Folder";
        ph_str = "projects/research";
        btn_lbl = "Create";
    } else if (app->file_modal_kind == PR_FMODAL_RENAME) {
        title = "Rename";
        ph_str = "new-name.md";
        btn_lbl = "Rename";
    }

    char sub[560] = {0};
    if ((app->file_modal_kind == PR_FMODAL_NEW_NOTE || app->file_modal_kind == PR_FMODAL_NEW_FOLDER) &&
        app->file_modal_target[0]) {
        snprintf(sub, sizeof(sub), "in %s/", app->file_modal_target);
    } else if (app->file_modal_kind == PR_FMODAL_RENAME && app->file_modal_target[0]) {
        snprintf(sub, sizeof(sub), "%s", app->file_modal_target);
    }

    float pw = 450.0f;
    float ph = 94.0f + (sub[0] ? 16.0f : 0.0f) + (app->file_modal_err[0] ? 20.0f : 0.0f);
    PrRect box = pr_rect(0.5f * (vp.x1 - pw), 120.0f, 0.5f * (vp.x1 + pw), 120.0f + ph);
    pr_plat_push_rect(ui->plat, box, ui->theme.bg_panel, vp, 8.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, box, ui->theme.accent, vp, 8.0f, 1.0f, 0.5f);

    float y = box.y0 + 12.0f;
    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 12.5f, (PrVec2){box.x0 + 14.0f, y},
                      ui->theme.text, box, title, strlen(title));
    y += 20.0f;
    if (sub[0]) {
        PrRect sclip = pr_rect_intersect(pr_rect(box.x0 + 14.0f, y, box.x1 - 14.0f, y + 18.0f), box);
        pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){box.x0 + 14.0f, y},
                          ui->theme.text_dim, sclip, sub, strlen(sub));
        y += 18.0f;
    }

    PrRect in_r = pr_rect(box.x0 + 14.0f, y + 4.0f, box.x1 - 94.0f, y + 34.0f);
    bool enter = pr_ui_text_edit(ui, pr_ui_hash("file_modal_edit"), in_r, box, &app->file_modal_input, ph_str, false);
    bool ok_btn = pr_ui_button(ui, pr_ui_hash("fm_ok"), pr_rect(box.x1 - 86.0f, y + 4.0f, box.x1 - 14.0f, y + 34.0f),
                               box, btn_lbl, true);
    if (app->file_modal_err[0]) {
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){box.x0 + 14.0f, y + 40.0f},
                          ui->theme.red, box, app->file_modal_err, strlen(app->file_modal_err));
    }

    if (enter || ok_btn) {
        const char *val = app->file_modal_input.buf;
        if (app->file_modal_kind == PR_FMODAL_NEW_NOTE && val[0]) {
            char rel_in[768];
            if (app->file_modal_target[0]) snprintf(rel_in, sizeof(rel_in), "%s/%s", app->file_modal_target, val);
            else                           snprintf(rel_in, sizeof(rel_in), "%s", val);
            char abs_p[1280], rel[256];
            if (pr_vault_create_note(app->workspace_root, rel_in, NULL, abs_p, sizeof(abs_p), rel, sizeof(rel))) {
                app->file_modal_kind = PR_FMODAL_NONE;
                app_expand_ancestors(app, rel);
                app->vault_idx.dirty = true;
                app->proj_index_dirty = true;
                pr_app_refresh_dir(app);
                pr_app_open_file(app, abs_p, rel);
                ui->focus_key = pr_ui_hash("md_editor");
            } else {
                snprintf(app->file_modal_err, sizeof(app->file_modal_err), "Could not create note (check path)");
            }
        } else if (app->file_modal_kind == PR_FMODAL_NEW_FOLDER && val[0]) {
            char rel_in[768];
            if (app->file_modal_target[0]) snprintf(rel_in, sizeof(rel_in), "%s/%s", app->file_modal_target, val);
            else                           snprintf(rel_in, sizeof(rel_in), "%s", val);
            char abs_p[1280], rel[512];
            if (pr_vault_create_folder(app->workspace_root, rel_in, abs_p, sizeof(abs_p), rel, sizeof(rel))) {
                app->file_modal_kind = PR_FMODAL_NONE;
                app_expand_ancestors(app, rel);
                app_set_dir_expanded(app, rel, true);
                app->proj_index_dirty = true;
                pr_app_refresh_dir(app);
            } else {
                snprintf(app->file_modal_err, sizeof(app->file_modal_err), "Could not create folder (check path)");
            }
        } else if (app->file_modal_kind == PR_FMODAL_RENAME && val[0]) {
            bool can_rename = true;
            if (app->editor.dirty && !pr_editor_save(&app->editor)) {
                char cpath[1120] = {0};
                if (pr_editor_save_conflict_copy(&app->editor, cpath, sizeof(cpath))) {
                    const char *bn = strrchr(cpath, '/');
                    bn = bn ? (bn + 1) : cpath;
                    pthread_mutex_lock(&app->ipc.mu);
                    pr_ipc_notice_locked(&app->ipc, "Disk changed — saved your edits to %s", bn);
                    pthread_mutex_unlock(&app->ipc.mu);
                    app->proj_index_dirty = true;
                    pr_app_refresh_dir(app);
                    fprintf(stderr, "[pr_app] saved conflicted editor buffer to %s\n", cpath);
                } else {
                    snprintf(app->file_modal_err, sizeof(app->file_modal_err),
                             "Could not save edits or conflict copy — rename cancelled");
                    can_rename = false;
                }
            }
            if (can_rename) {
                const char *sl = strrchr(app->file_modal_target, '/');
                char dst_rel[768];
                if (sl) {
                    size_t pl = (size_t)(sl - app->file_modal_target);
                    snprintf(dst_rel, sizeof(dst_rel), "%.*s/%s", (int)pl, app->file_modal_target, val);
                } else {
                    snprintf(dst_rel, sizeof(dst_rel), "%s", val);
                }
                if (pr_vault_move_path(app->workspace_root, app->file_modal_target, dst_rel,
                                       app->file_modal_err, sizeof(app->file_modal_err))) {
                    app_after_path_moved(app, app->file_modal_target, dst_rel);
                    app->file_modal_kind = PR_FMODAL_NONE;
                }
            }
        }
    } else {
        for (size_t ei = 0; ei < ui->n_events; ei++) {
            if (ui->events[ei].kind == PR_EV_MOUSE_DOWN && !pr_rect_contains(box, ui->events[ei].pos)) {
                app->file_modal_kind = PR_FMODAL_NONE;
                break;
            }
        }
    }
}

/* ---------- Frame Callback ---------- */

void pr_app_frame(PrPlatform *plat, void *userdata, float dt) {
    PrApp *app = (PrApp *)userdata;
    PrUi *ui = &app->ui;

    pr_ui_begin_frame(ui, dt);

    /* Apply completed async native macOS folder picker selection */
    char picked_dir[512];
    if (pr_plat_take_picked_folder(plat, picked_dir, sizeof(picked_dir))) {
        app_set_workspace(app, picked_dir);
    }

    /* Auto-save dirty Markdown notes & live-reload external edits (e.g. Nano edit_file) */
    if (app->viewer_mode == PR_VIEWER_TEXT) {
        bool was_save_failed = app->editor.save_failed;
        if (pr_editor_tick(&app->editor, pr_plat_time_sec())) {
            app->vault_idx.dirty = true;
        } else if (!was_save_failed && app->editor.save_failed) {
            pthread_mutex_lock(&app->ipc.mu);
            pr_ipc_notice_locked(&app->ipc, "Error: auto-save failed for %s (%s)",
                     app->viewer_title[0] ? app->viewer_title : "note",
                     app->editor.save_err[0] ? app->editor.save_err : "I/O error");
            pthread_mutex_unlock(&app->ipc.mu);
        }
    }
    if (app->vault_idx.dirty) {
        pr_vault_index_rebuild(&app->vault_idx, app->workspace_root);
    }

    /* Auto-save the active thread's .json right after Nano finishes a turn (the worker already saved the
     * .prckpt), and live-refresh the vault tree on Nano file/folder mutations or macOS FSEvents. */
    bool just_finished = false;
    bool workspace_dirty = pr_plat_take_fs_dirty(plat);
    char reveal_rels[8][512];
    int  n_reveal_rels = 0;
    pthread_mutex_lock(&app->ipc.mu);
    app->ipc.ephemeral_session = app->sessions.is_quick_ask;
    if (app->ipc.turn_finished_flag) {
        app->ipc.turn_finished_flag = false;
        just_finished = true;
        workspace_dirty = true;
    }
    if (app->ipc.workspace_dirty_flag) {
        app->ipc.workspace_dirty_flag = false;
        workspace_dirty = true;
    }
    if (app->ipc.n_workspace_reveal_rels > 0) {
        n_reveal_rels = app->ipc.n_workspace_reveal_rels;
        if (n_reveal_rels > 8) n_reveal_rels = 8;
        for (int ri = 0; ri < n_reveal_rels; ri++) {
            snprintf(reveal_rels[ri], sizeof(reveal_rels[ri]), "%s", app->ipc.workspace_reveal_rels[ri]);
        }
        app->ipc.n_workspace_reveal_rels = 0;
    }
    pthread_mutex_unlock(&app->ipc.mu);
    if (workspace_dirty) {
        for (int ri = 0; ri < n_reveal_rels; ri++) {
            app_expand_ancestors(app, reveal_rels[ri]);
        }
        app->proj_index_dirty = true;
        app->vault_idx.dirty = true;
        pr_app_refresh_dir(app);
        pr_app_refresh_memories(app);
    }
    if (just_finished) {
        app->vault_idx.dirty = true;
        if (!app->sessions.is_quick_ask) {
            if (!pr_sessions_save_active(&app->sessions, &app->ipc, NULL, 0)) {
                pr_ipc_notice(&app->ipc, "Warning: failed to save thread to disk");
            }
        }
    }
    app_send_waiting(app);

    app_run_shortcuts(app);
    for (size_t i = 0; i < ui->n_events; i++) {
        PrEvent *e = &ui->events[i];
        if (e->kind == PR_EV_KEY_DOWN) {
            if (e->key == PR_KEY_ESCAPE) {
                if (app->palette_open || app->quick_open_open || app->vault_modal_open ||
                    app->file_modal_kind != PR_FMODAL_NONE || app->file_menu_kind != PR_FMENU_NONE ||
                    app->peek_open || app->viewer_find_open) {
                    app->palette_open = false;
                    app->quick_open_open = false;
                    app->vault_modal_open = false;
                    app->file_modal_kind = PR_FMODAL_NONE;
                    app->file_menu_kind = PR_FMENU_NONE;
                    app->peek_open = false;
                    app->viewer_find_open = false;
                } else {
                    pr_ipc_cancel(&app->ipc);
                }
            }
        }
    }

    PrRect vp = ui->viewport;
    PrRect top_r = pr_rect(vp.x0, vp.y0, vp.x1, vp.y0 + 40.0f);
    PrRect body_r = pr_rect(vp.x0, vp.y0 + 40.0f, vp.x1, vp.y1);

    /* Reset per-frame drop targets & hover-peek tracker */
    app->file_drag_target = PR_FDROP_NONE;
    app->files_drop_rect  = pr_rect(0, 0, 0, 0);
    app->conv_drop_rect   = pr_rect(0, 0, 0, 0);
    app->peek_seen_this_frame = false;
    app->hover_url[0] = '\0';

    /* RAD modal occlusion: blacklist background layer for modals, menus, or hovered Quick-Peek card */
    bool modal_open = app->palette_open || app->quick_open_open || app->vault_modal_open ||
                      app->file_modal_kind != PR_FMODAL_NONE;
    bool overlay_open = modal_open || (app->file_menu_kind != PR_FMENU_NONE);
    if (overlay_open) {
        app->peek_open = false;
        pr_ui_set_blacklist(ui, vp);
    } else if (app->peek_open && pr_rect_contains(app->peek_card_rect, ui->mouse)) {
        pr_ui_set_blacklist(ui, app->peek_card_rect);
    }

    close_notice_on_click(app, vp);
    draw_top_bar(app, top_r, vp);
    /* Pick active subtree cleanly when left/right sidebars are toggled via Cmd+B / Cmd+I */
    bool standard_layout = (app->root_panel && app->root_panel->split_axis == PR_SPLIT_X &&
                            app->root_panel->child[0] == app->left_panel &&
                            app->root_panel->child[1] && app->root_panel->child[1]->child[0] == app->center_panel);
    PrPanel *active_root = app->root_panel;
    if (app->zoomed && app_focused_panel(app)->collapsed) app->zoomed = false;
    if (app->zoomed) {
        active_root = app_focused_panel(app);
        memset(&ui->tab_drag, 0, sizeof(ui->tab_drag)); /* nowhere to drop a tab */
    } else if (standard_layout && app->hide_left && app->hide_right) {
        active_root = app->center_panel;
    } else if (standard_layout && app->hide_left) {
        active_root = app->root_panel->child[1];
    } else if (standard_layout && app->hide_right) {
        PrPanel tmp = *app->root_panel;
        tmp.child[1] = app->center_panel;
        pr_panel_layout(ui, &tmp, body_r, vp);
        app->root_panel->split_pct = tmp.split_pct;
        render_panel_tree(app, &tmp, vp);
        active_root = NULL;
    }
    if (active_root) {
        pr_panel_layout(ui, active_root, body_r, vp);
        render_panel_tree(app, active_root, vp);
    }

    /* RAD drag-and-drop tab move & dynamic panel splitting */
    if (!overlay_open && pr_panel_handle_tab_drag(ui, &app->root_panel, vp)) {
        app->center_panel = pr_panel_find_view(app->root_panel, VIEW_CONVERSATION, NULL);
        app->left_panel   = pr_panel_find_view(app->root_panel, VIEW_FILES, NULL);
    }

    /* Unified intra-app drag-and-drop completion (Files folder move, Chat attach/mention, Editor link/open) */
    if (app->file_drag_armed && !ui->mouse_down) {
        if (app->file_drag_active && app->file_drag_src[0]) {
            if (app->file_drag_target == PR_FDROP_FILES_DIR) {
                char merr[128] = {0};
                (void)app_move_path_to_dir(app, app->file_drag_src, app->file_drag_hover_dir, merr, sizeof(merr));
            } else if (app->file_drag_target == PR_FDROP_CHAT && !app->file_drag_is_dir) {
                if (is_image_or_pdf_path(app->file_drag_src)) {
                    snprintf(app->attached_image_path, sizeof(app->attached_image_path),
                             "%s/%s", app->workspace_root, app->file_drag_src);
                    app->attached_image_page = 0;
                } else {
                    app_mention_file(app, app->file_drag_src);
                }
                ui->focus_key = pr_ui_hash("composer_edit");
            } else if (app->file_drag_target == PR_FDROP_EDITOR && !app->file_drag_is_dir) {
                bool drop_is_md = has_ext_ci(app->file_drag_src, ".md") || has_ext_ci(app->file_drag_src, ".markdown");
                bool can_insert_wl = (app->viewer_mode == PR_VIEWER_TEXT && app->editor.is_markdown &&
                                      app->editor.mode != PR_EDIT_PREVIEW && app->viewer_title[0] &&
                                      drop_is_md && strcmp(app->file_drag_src, app->viewer_title) != 0);
                if (can_insert_wl) {
                    const char *bn = strrchr(app->file_drag_src, '/');
                    bn = bn ? (bn + 1) : app->file_drag_src;
                    const char *dot = strrchr(bn, '.');
                    size_t sl = (dot && dot > bn) ? (size_t)(dot - bn) : strlen(bn);
                    char wl[220];
                    snprintf(wl, sizeof(wl), "[[%.*s]]", (int)sl, bn);
                    pr_editor_insert_text(&app->editor, wl, strlen(wl));
                    app->vault_idx.dirty = true;
                    ui->focus_key = pr_ui_hash("md_editor");
                } else {
                    char abs_p[1280];
                    snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, app->file_drag_src);
                    pr_app_open_file(app, abs_p, app->file_drag_src);
                }
            }
        }
        app->file_drag_armed = false;
        app->file_drag_active = false;
    }

    /* Native macOS Finder file drop (PR_EV_FILE_DROP) */
    for (size_t ei = 0; ei < ui->n_events; ei++) {
        if (ui->events[ei].kind != PR_EV_FILE_DROP || !ui->events[ei].path[0]) continue;
        const char *ext_abs = ui->events[ei].path;
        PrVec2 pt = ui->events[ei].pos;
        if (pr_rect_w(app->conv_drop_rect) > 0 && pr_rect_contains(app->conv_drop_rect, pt)) {
            if (is_image_or_pdf_path(ext_abs)) {
                snprintf(app->attached_image_path, sizeof(app->attached_image_path), "%s", ext_abs);
                app->attached_image_page = 0;
            } else {
                char c_abs[1280], c_rel[512];
                if (app_copy_external_file_into_vault(app, ext_abs, "", c_abs, sizeof(c_abs), c_rel, sizeof(c_rel))) {
                    app->vault_idx.dirty = true;
                    app->proj_index_dirty = true;
                    pr_app_refresh_dir(app);
                    app_mention_file(app, c_rel);
                }
            }
            ui->focus_key = pr_ui_hash("composer_edit");
        } else {
            char c_abs[1280], c_rel[512];
            if (app_copy_external_file_into_vault(app, ext_abs, "", c_abs, sizeof(c_abs), c_rel, sizeof(c_rel))) {
                app->vault_idx.dirty = true;
                app->proj_index_dirty = true;
                pr_app_refresh_dir(app);
                if (!pr_rect_contains(app->files_drop_rect, pt)) {
                    pr_app_open_file(app, c_abs, c_rel);
                }
            }
        }
    }

    /* Floating ghost pill while dragging a file/folder */
    if (app->file_drag_active && app->file_drag_src[0]) {
        const char *bn = strrchr(app->file_drag_src, '/');
        bn = bn ? (bn + 1) : app->file_drag_src;
        char glbl[260];
        if (app->file_drag_target == PR_FDROP_CHAT) {
            snprintf(glbl, sizeof(glbl), "%s %s",
                     is_image_or_pdf_path(app->file_drag_src) ? "Attach to Chat:" : "Mention to Nano:", bn);
        } else if (app->file_drag_target == PR_FDROP_EDITOR) {
            bool drop_is_md = has_ext_ci(app->file_drag_src, ".md") || has_ext_ci(app->file_drag_src, ".markdown");
            bool can_wl = (app->viewer_mode == PR_VIEWER_TEXT && app->editor.is_markdown &&
                           app->editor.mode != PR_EDIT_PREVIEW && drop_is_md &&
                           strcmp(app->file_drag_src, app->viewer_title) != 0);
            snprintf(glbl, sizeof(glbl), "%s %s", can_wl ? "Insert [[link]]:" : "Open:", bn);
        } else {
            snprintf(glbl, sizeof(glbl), "Move %s%s", bn, app->file_drag_is_dir ? "/" : "");
        }
        float gw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, glbl, strlen(glbl)) + 20.0f;
        PrRect gr = pr_rect(ui->mouse.x + 12.0f, ui->mouse.y - 12.0f, ui->mouse.x + 12.0f + gw, ui->mouse.y + 12.0f);
        pr_plat_push_rect(ui->plat, gr, ui->theme.bg_card, vp, 6.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, gr, (app->file_drag_target != PR_FDROP_NONE) ? ui->theme.accent : pr_rgba(0x7DAEE8, 0.24f), vp, 6.0f, 1.0f, 0.5f);
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){gr.x0 + 10.0f, gr.y0 + 4.0f},
                          ui->theme.text, vp, glbl, strlen(glbl));
    }

    /* Hover Quick-Peek dwell timer & floating preview overlay */
    if (!overlay_open && !app->file_drag_active) {
        if (app->peek_seen_this_frame) {
            app->peek_hover_sec += dt;
            if (app->peek_hover_sec >= 0.22f) {
                if (app_load_peek_content(app, app->peek_cand_rel, app->peek_cand_line, app->peek_cand_end_line)) {
                    app->peek_open = true;
                    app->peek_anchor_rect = app->peek_cand_rect;
                }
            } else {
                pr_plat_request_anim(plat);
            }
        } else if (app->peek_open) {
            /* Keep card open while pointer is inside the card or bridging smoothly from anchor */
            PrRect safe_card = pr_rect(app->peek_card_rect.x0 - 12.0f, app->peek_card_rect.y0 - 12.0f,
                                       app->peek_card_rect.x1 + 12.0f, app->peek_card_rect.y1 + 12.0f);
            PrRect safe_anc  = pr_rect(app->peek_anchor_rect.x0 - 8.0f, app->peek_anchor_rect.y0 - 8.0f,
                                       app->peek_anchor_rect.x1 + 8.0f, app->peek_anchor_rect.y1 + 8.0f);
            if (!pr_rect_contains(safe_card, ui->mouse) && !pr_rect_contains(safe_anc, ui->mouse)) {
                app->peek_open = false;
                app->peek_cand_rel[0] = '\0';
                app->peek_cand_line = 0;
                app->peek_cand_end_line = 0;
                app->peek_hover_sec = 0.0f;
            }
        } else {
            app->peek_cand_rel[0] = '\0';
            app->peek_cand_line = 0;
            app->peek_cand_end_line = 0;
            app->peek_hover_sec = 0.0f;
        }
        if (app->peek_open) {
            pr_ui_set_blacklist(ui, pr_rect(0.0f, 0.0f, 0.0f, 0.0f));
            draw_hover_peek_card(app);
        } else if (app->hover_url[0]) {
            /* Right-click on a hovered HTTP link copies the URL directly to clipboard */
            for (size_t ei = 0; ei < ui->n_events; ei++) {
                PrEvent *ev = &ui->events[ei];
                if (ev->kind == PR_EV_MOUSE_DOWN &&
                    (ev->button == 1 || (ev->button == 0 && (ev->mods & PR_MOD_CTRL)))) {
                    pr_plat_clipboard_set(app->hover_url, strlen(app->hover_url));
                    app->url_copied_until_t = pr_plat_time_sec() + 1.2;
                    ev->kind = PR_EV_NONE;
                    break;
                }
            }
            bool copied_now = (pr_plat_time_sec() < app->url_copied_until_t);
            char tip[580];
            if (copied_now) {
                snprintf(tip, sizeof(tip), "Copied: %s", app->hover_url);
            } else {
                snprintf(tip, sizeof(tip), "%s   (right-click to copy)", app->hover_url);
            }
            float tw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 10.5f, tip, strlen(tip)) + 18.0f;
            float max_tw = pr_rect_w(vp) - 32.0f;
            if (tw > max_tw) tw = max_tw;
            float tx = app->hover_url_rect.x0;
            float ty = app->hover_url_rect.y1 + 5.0f;
            if (tx + tw > vp.x1 - 12.0f) tx = vp.x1 - tw - 12.0f;
            if (tx < 12.0f) tx = 12.0f;
            if (ty + 24.0f > vp.y1 - 8.0f) ty = app->hover_url_rect.y0 - 29.0f;
            PrRect tr = pr_rect(tx, ty, tx + tw, ty + 23.0f);
            pr_plat_push_rect(ui->plat, tr, ui->theme.bg_card, vp, 5.0f, 0.0f, 0.5f);
            pr_plat_push_rect(ui->plat, tr, copied_now ? ui->theme.green : pr_rgba(0x7DAEE8, 0.22f), vp, 5.0f, 1.0f, 0.5f);
            PrRect tclip = pr_rect_intersect(pr_rect(tr.x0 + 8.0f, tr.y0, tr.x1 - 8.0f, tr.y1), vp);
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){tr.x0 + 9.0f, tr.y0 + 5.0f},
                              copied_now ? ui->theme.green : ui->theme.text_muted, tclip, tip, strlen(tip));
        }
    }

    if (overlay_open) {
        pr_ui_set_blacklist(ui, pr_rect(0.0f, 0.0f, 0.0f, 0.0f));
        if (app->palette_open) draw_command_palette(app);
        else if (app->quick_open_open) draw_quick_open(app);
        else if (app->vault_modal_open) draw_vault_modal(app);
        else if (app->file_modal_kind != PR_FMODAL_NONE) draw_file_modal(app);
        else if (app->file_menu_kind != PR_FMENU_NONE) draw_file_menu(app);
    }
    draw_notice(app, top_r, vp);
    app_keep_layout(app);

    pr_ui_end_frame(ui);

    app->frame_count++;
    if (app->auto_prompt[0] && !app->auto_prompt_sent && app->frame_count >= 2) {
        pthread_mutex_lock(&app->ipc.mu);
        PrConnState st = app->ipc.state;
        pthread_mutex_unlock(&app->ipc.mu);
        if (st == PR_CONN_READY) {
            app->auto_prompt_sent = true;
            app_sync_session_ckpt(app, true);
            pr_ipc_send_user_message(&app->ipc, app->auto_prompt);
        }
        pr_plat_request_anim(plat);
    }
    if (app->smoke_exit) {
        if (app->auto_prompt[0]) {
            pthread_mutex_lock(&app->ipc.mu);
            bool busy = app->ipc.agent_busy;
            PrConnState st = app->ipc.state;
            uint32_t pos = app->ipc.pos;
            int nt = app->ipc.n_turns;
            char smsg[256];
            snprintf(smsg, sizeof(smsg), "%s", app->ipc.notice);
            pthread_mutex_unlock(&app->ipc.mu);
            if (!app->auto_prompt_sent || busy) {
                pr_plat_request_anim(plat);
            } else {
                fprintf(stderr, "[pr_app] auto-prompt OK (frames=%d, state=%d, pos=%u, turns=%d, msg=%s)\n",
                        app->frame_count, (int)st, pos, nt, smsg);
                int rc = (st == PR_CONN_READY && pos > 0) ? 0 : 1;
                pr_app_destroy(app);
                exit(rc);
            }
        } else if (app->frame_count < 3) {
            pr_plat_request_anim(plat);
        } else {
            fprintf(stderr, "[pr_app] smoke render OK (%d frames, %.0fx%.0f @ %.1fx DPI)\n",
                    app->frame_count, vp.x1, vp.y1, pr_plat_dpi_scale(plat));
            pr_app_destroy(app);
            exit(0);
        }
    }
}

void pr_app_init(PrApp *app, PrPlatform *plat, const PrAppConfig *cfg) {
    memset(app, 0, sizeof(*app));
    app->plat = plat;

    strncpy(app->engine_bin, "build/poisson_rouge", sizeof(app->engine_bin) - 1);
    strncpy(app->model_dir, "weights/repacked-fp4-trunk", sizeof(app->model_dir) - 1);
    strncpy(app->kernels_metallib, "build/nemochonk_kernels.metallib", sizeof(app->kernels_metallib) - 1);
    strncpy(app->tekken_path, "weights/hf/tekken.json", sizeof(app->tekken_path) - 1);
    strncpy(app->profile_path, "weights/cache_profile.bin", sizeof(app->profile_path) - 1);

    pr_vault_config_load(&app->vault_cfg);
    pr_vault_index_init(&app->vault_idx);
    pr_editor_init(&app->editor);

    if (cfg && cfg->workspace_root && cfg->workspace_root[0]) {
        strncpy(app->workspace_root, cfg->workspace_root, sizeof(app->workspace_root) - 1);
    } else if (app->vault_cfg.last_vault[0] && access(app->vault_cfg.last_vault, R_OK) == 0) {
        strncpy(app->workspace_root, app->vault_cfg.last_vault, sizeof(app->workspace_root) - 1);
    } else if (!getcwd(app->workspace_root, sizeof(app->workspace_root))) {
        strncpy(app->workspace_root, ".", sizeof(app->workspace_root) - 1);
    }
    pr_vault_register(&app->vault_cfg, app->workspace_root);

    if (cfg && cfg->auto_prompt && cfg->auto_prompt[0]) {
        strncpy(app->auto_prompt, cfg->auto_prompt, sizeof(app->auto_prompt) - 1);
    }
    app->smoke_exit = cfg ? cfg->smoke_exit : false;

    pr_ui_init(&app->ui, app->plat);
    app->ui.focus_key = pr_ui_hash("md_editor");
    app->trace_live = true;
    app->trace_turn_idx = -1;
    pr_text_edit_init(&app->composer, 4096);
    pr_text_edit_init(&app->palette_input, 256);
    pr_text_edit_init(&app->quick_open_input, 256);
    pr_text_edit_init(&app->viewer_find_input, 256);
    pr_text_edit_init(&app->search_input, 256);
    pr_text_edit_init(&app->vault_new_input, 512);
    pr_text_edit_init(&app->file_modal_input, 256);
    app->proj_index_dirty = true;
    app->viewer_zoom = 1.0f;

    const char *sock = (cfg && cfg->sock_path && cfg->sock_path[0]) ? cfg->sock_path : "/tmp/poisson-rouge.sock";
    pr_ipc_init(&app->ipc, app->plat, sock, app->workspace_root);
    uint32_t init_ctx = (cfg && cfg->max_seq_override >= 4096u && cfg->max_seq_override <= 131072u)
                            ? cfg->max_seq_override
                            : (app->vault_cfg.context_size ? app->vault_cfg.context_size : 65536u);
    pr_ipc_set_spawn_max_seq(&app->ipc, init_ctx);
    if (cfg && cfg->read_only) pr_ipc_set_read_only(&app->ipc, true);
    if (cfg && cfg->no_tools)  pr_ipc_set_tools_enabled(&app->ipc, false);
    if (cfg && cfg->max_tokens_override > 0) app->ipc.max_tokens = cfg->max_tokens_override;

    if (cfg && cfg->auto_spawn) {
        pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir,
                                 app->kernels_metallib, app->tekken_path, app->profile_path);
    } else if (cfg && cfg->auto_connect) {
        (void)pr_ipc_connect(&app->ipc);
    }

    /* Build default Editor-First RAD Panel Tree */
    app_build_default_panels(app);
    app_restore_layout(app);

    int lw = 0, lh = 0;
    app->logo_img = pr_plat_load_image(app->plat, "assets/logo_mark.png", 0, &lw, &lh, NULL);
    if (!app->logo_img) {
        app->logo_img = pr_plat_load_image(app->plat, "../assets/logo_mark.png", 0, &lw, &lh, NULL);
    }

    pr_vault_index_rebuild(&app->vault_idx, app->workspace_root);
    pr_sessions_init(&app->sessions, app->ipc.tools.workspace_real[0] ? app->ipc.tools.workspace_real : app->workspace_root);
    app_sync_session_ckpt(app, false);
    pr_plat_watch_dir(app->plat, app->ipc.tools.workspace_real[0] ? app->ipc.tools.workspace_real : app->workspace_root);
    pr_app_refresh_dir(app);
    pr_app_refresh_memories(app);
    app_open_starter_note(app);
}

void pr_app_destroy(PrApp *app) {
    if (!app || app->destroyed) return;
    app->destroyed = true;
    pthread_mutex_lock(&app->ipc.mu);
    bool flush_sess = (!app->ipc.agent_busy && app->ipc.turn_finished_flag);
    if (flush_sess) app->ipc.turn_finished_flag = false;
    pthread_mutex_unlock(&app->ipc.mu);
    if (flush_sess && !app->sessions.is_quick_ask) {
        if (!pr_sessions_save_active(&app->sessions, &app->ipc, NULL, 0)) {
            fprintf(stderr, "[pr_app] error: failed to save active thread on quit\n");
        }
    }
    if (app->editor.dirty && !pr_editor_save(&app->editor)) {
        char cpath[1120] = {0};
        if (pr_editor_save_conflict_copy(&app->editor, cpath, sizeof(cpath))) {
            fprintf(stderr, "[pr_app] saved conflicted editor buffer to %s\n", cpath);
        } else {
            fprintf(stderr, "[pr_app] error: failed to save unsaved editor buffer or conflict copy for %s\n",
                    app->editor.abs_path);
        }
    }
    pr_editor_free(&app->editor);
    pr_vault_index_free(&app->vault_idx);
    pr_ipc_destroy(&app->ipc);
    pr_panel_free(app->root_panel);
    pr_plat_free_image(app->logo_img);
    pr_plat_free_image(app->viewer_img);
    free(app->viewer_bin);
    free(app->entries);
    free(app->expanded_dirs);
    free(app->memories);
    app_clear_search(app);
    app_free_proj_index(app);
    pr_sessions_free(&app->sessions);
    pr_text_edit_free(&app->composer);
    pr_text_edit_free(&app->palette_input);
    pr_text_edit_free(&app->quick_open_input);
    pr_text_edit_free(&app->viewer_find_input);
    pr_text_edit_free(&app->search_input);
    pr_text_edit_free(&app->vault_new_input);
    pr_text_edit_free(&app->file_modal_input);
    pr_str_free(&app->viewer_text);
    pr_str_free(&app->viewer_diff_text);
    pr_str_free(&app->peek_text);
}
