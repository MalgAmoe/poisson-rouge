// Poisson Rouge — Native RAD-Style Workbench Core (importable by both GUI & headless inspect_ui)

#include "pr_app.h"

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static const char *VIEW_LABELS[VIEW_COUNT] = {
    "Files",
    "Notes",
    "Conversation",
    "File Viewer",
    "Telemetry",
    "KV & Context",
};

/* ---------- Workspace Directory Scanning ---------- */

static int cmp_dir_entries(const void *a, const void *b) {
    const PrDirEntry *ea = (const PrDirEntry *)a;
    const PrDirEntry *eb = (const PrDirEntry *)b;
    if (ea->is_dir != eb->is_dir) return ea->is_dir ? -1 : 1;
    return strcasecmp(ea->name, eb->name);
}

void pr_app_refresh_dir(PrApp *app) {
    app->n_entries = 0;
    char full[1024];
    if (app->cur_rel_dir[0]) {
        snprintf(full, sizeof(full), "%s/%s", app->workspace_root, app->cur_rel_dir);
    } else {
        snprintf(full, sizeof(full), "%s", app->workspace_root);
    }

    DIR *d = opendir(full);
    if (!d) return;
    struct dirent *de = NULL;
    while ((de = readdir(d)) != NULL && app->n_entries < PR_MAX_DIR_ENTRIES) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (strcmp(de->d_name, ".DS_Store") == 0 || strcmp(de->d_name, ".git") == 0) continue;
        char ep[1280];
        snprintf(ep, sizeof(ep), "%s/%s", full, de->d_name);
        struct stat st;
        if (stat(ep, &st) != 0) continue;
        PrDirEntry *e = &app->entries[app->n_entries++];
        strncpy(e->name, de->d_name, sizeof(e->name) - 1);
        e->name[sizeof(e->name) - 1] = '\0';
        e->is_dir = S_ISDIR(st.st_mode);
        e->size = (size_t)st.st_size;
    }
    closedir(d);
    if (app->n_entries > 1) {
        qsort(app->entries, (size_t)app->n_entries, sizeof(PrDirEntry), cmp_dir_entries);
    }
}

void pr_app_refresh_notes(PrApp *app) {
    app->n_notes = 0;
    /* Scan current workspace's exact /tmp/pr_research/<sha256_12>/notes/ */
    const char *ndir = app->ipc.tools.notes_dir;
    if (!ndir[0]) return;
    strncpy(app->notes_dir, ndir, sizeof(app->notes_dir) - 1);
    DIR *nd = opendir(ndir);
    if (!nd) return;
    struct dirent *nf = NULL;
    while ((nf = readdir(nd)) != NULL && app->n_notes < 64) {
        if (nf->d_name[0] == '.') continue;
        char fp[800];
        snprintf(fp, sizeof(fp), "%s/%s", ndir, nf->d_name);
        struct stat st;
        if (stat(fp, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        PrDirEntry *e = &app->notes[app->n_notes++];
        strncpy(e->name, nf->d_name, sizeof(e->name) - 1);
        e->is_dir = false;
        e->size = (size_t)st.st_size;
    }
    closedir(nd);
}

static void app_build_default_panels(PrApp *app) {
    pr_panel_free(app->root_panel);
    int left_tabs[2]   = { VIEW_FILES, VIEW_NOTES };
    int center_tabs[2] = { VIEW_CONVERSATION, VIEW_FILE_VIEWER };
    int rtop_tabs[1]   = { VIEW_TELEMETRY };
    int rbot_tabs[1]   = { VIEW_KV_INSPECTOR };

    PrPanel *left_p   = pr_panel_leaf(pr_ui_hash("panel_left"), left_tabs, 2);
    PrPanel *center_p = pr_panel_leaf(pr_ui_hash("panel_center"), center_tabs, 2);
    PrPanel *rtop_p   = pr_panel_leaf(pr_ui_hash("panel_rtop"), rtop_tabs, 1);
    PrPanel *rbot_p   = pr_panel_leaf(pr_ui_hash("panel_rbot"), rbot_tabs, 1);
    PrPanel *right_p  = pr_panel_split(pr_ui_hash("split_right"), PR_SPLIT_Y, 0.46f, rtop_p, rbot_p);
    PrPanel *mid_r    = pr_panel_split(pr_ui_hash("split_mid_r"), PR_SPLIT_X, 0.67f, center_p, right_p);
    app->root_panel   = pr_panel_split(pr_ui_hash("split_root"), PR_SPLIT_X, 0.21f, left_p, mid_r);
    app->left_panel   = left_p;
    app->center_panel = center_p;
    app->right_panel  = right_p;
    app->hide_left    = false;
    app->hide_right   = false;
}

static void app_focus_view(PrApp *app, int view_id) {
    int ti = 0;
    PrPanel *p = pr_panel_find_view(app->root_panel, view_id, &ti);
    if (p) {
        p->active_tab = ti;
        p->collapsed = false;
        if (p == app->left_panel) app->hide_left = false;
    }
}

void pr_app_open_file_at(PrApp *app, const char *abs_path, const char *display_title, int target_line) {
    FILE *f = fopen(abs_path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) sz = 0;
    if (sz > 256 * 1024) sz = 256 * 1024;
    char *raw = malloc((size_t)sz + 1);
    if (!raw) { fclose(f); return; }
    size_t got = fread(raw, 1, (size_t)sz, f);
    raw[got] = '\0';
    fclose(f);

    pr_str_clear(&app->viewer_text);
    pr_str_append(&app->viewer_text, raw, got);
    free(raw);
    strncpy(app->viewer_title, display_title, sizeof(app->viewer_title) - 1);
    app->viewer_highlight_line = (target_line > 0) ? target_line : 0;
    app->viewer_pending_scroll_line = (target_line > 0) ? target_line : 1;
    app_focus_view(app, VIEW_FILE_VIEWER);
}

void pr_app_open_file(PrApp *app, const char *abs_path, const char *display_title) {
    pr_app_open_file_at(app, abs_path, display_title, 0);
}

/* ---------- Panel Views ---------- */

static void draw_view_files(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float pad = 8.0f;
    PrRect hdr = pr_rect(r.x0 + pad, r.y0 + 6.0f, r.x1 - pad, r.y0 + 30.0f);
    if (pr_ui_button(ui, pr_ui_hash("btn_open_folder"), pr_rect(hdr.x0, hdr.y0, hdr.x0 + 106.0f, hdr.y1), clip, "Open Folder...", false)) {
        char picked[512];
        if (pr_plat_pick_folder(picked, sizeof(picked))) {
            strncpy(app->workspace_root, picked, sizeof(app->workspace_root) - 1);
            app->cur_rel_dir[0] = '\0';
            pr_ipc_set_workspace(&app->ipc, app->workspace_root);
            pr_app_refresh_dir(app);
            pr_app_refresh_notes(app);
        }
    }
    if (pr_ui_button(ui, pr_ui_hash("btn_refresh_dir"), pr_rect(hdr.x0 + 112.0f, hdr.y0, hdr.x0 + 178.0f, hdr.y1), clip, "Refresh", false)) {
        pr_app_refresh_dir(app);
        pr_app_refresh_notes(app);
    }

    /* Current path breadcrumb (use resolved real path so "." displays actual folder name) */
    const char *ws_disp = app->ipc.tools.workspace_real[0] ? app->ipc.tools.workspace_real : app->workspace_root;
    const char *base = strrchr(ws_disp, '/');
    base = (base && base[1]) ? (base + 1) : ws_disp;
    char crumb[640];
    if (app->cur_rel_dir[0]) snprintf(crumb, sizeof(crumb), "%s/%s", base, app->cur_rel_dir);
    else snprintf(crumb, sizeof(crumb), "%s/", base);
    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.0f, (PrVec2){r.x0 + pad, r.y0 + 38.0f}, ui->theme.blue, clip, crumb, strlen(crumb));

    PrRect list_r = pr_rect(r.x0, r.y0 + 58.0f, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_files"), list_r, clip, false);
    float y = list_r.y0 + 2.0f - sc.scroll_y;
    float row_h = 22.0f;

    /* Parent ".." row when inside subdir */
    if (app->cur_rel_dir[0]) {
        PrRect rr = pr_rect(list_r.x0 + 4.0f, y, list_r.x1 - 8.0f, y + row_h);
        PrUiSignal sig = pr_ui_interact(ui, pr_ui_hash("dir_parent"), rr, sc.clip);
        if (sig.hovered) {
            pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
            pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 3.0f, 0.0f, 0.5f);
        }
        if (sig.clicked) {
            char *sl = strrchr(app->cur_rel_dir, '/');
            if (sl) *sl = '\0';
            else app->cur_rel_dir[0] = '\0';
            pr_app_refresh_dir(app);
        }
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 3.0f}, ui->theme.amber, sc.clip, "../", 3);
        y += row_h;
    }

    for (int i = 0; i < app->n_entries; i++) {
        PrDirEntry *e = &app->entries[i];
        PrRect rr = pr_rect(list_r.x0 + 4.0f, y, list_r.x1 - 8.0f, y + row_h);
        if (rr.y1 >= sc.clip.y0 && rr.y0 <= sc.clip.y1) {
            uint64_t k = pr_ui_hash("fentry") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
            PrUiSignal sig = pr_ui_interact(ui, k, rr, sc.clip);
            if (sig.hovered) {
                pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 3.0f, 0.0f, 0.5f);
            }
            if (sig.clicked) {
                if (e->is_dir) {
                    if (app->cur_rel_dir[0]) {
                        size_t l = strlen(app->cur_rel_dir);
                        snprintf(app->cur_rel_dir + l, sizeof(app->cur_rel_dir) - l, "/%s", e->name);
                    } else {
                        strncpy(app->cur_rel_dir, e->name, sizeof(app->cur_rel_dir) - 1);
                    }
                    pr_app_refresh_dir(app);
                } else {
                    char abs_p[1280], title[512];
                    if (app->cur_rel_dir[0]) {
                        snprintf(abs_p, sizeof(abs_p), "%s/%s/%s", app->workspace_root, app->cur_rel_dir, e->name);
                        snprintf(title, sizeof(title), "%s/%s", app->cur_rel_dir, e->name);
                    } else {
                        snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, e->name);
                        snprintf(title, sizeof(title), "%s", e->name);
                    }
                    pr_app_open_file(app, abs_p, title);
                }
            }

            char disp[210];
            if (e->is_dir) snprintf(disp, sizeof(disp), "%s/", e->name);
            else snprintf(disp, sizeof(disp), "%s", e->name);
            PrColor fc = e->is_dir ? ui->theme.blue : ui->theme.text;
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.5f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 3.0f}, fc, sc.clip, disp, strlen(disp));

            if (!e->is_dir) {
                char sz[32];
                if (e->size >= 1048576) snprintf(sz, sizeof(sz), "%.1fM", (double)e->size / 1048576.0);
                else if (e->size >= 1024) snprintf(sz, sizeof(sz), "%.1fK", (double)e->size / 1024.0);
                else snprintf(sz, sizeof(sz), "%zuB", e->size);
                float sw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 10.0f, sz, strlen(sz));
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){rr.x1 - sw - 6.0f, rr.y0 + 4.0f}, ui->theme.text_dim, sc.clip, sz, strlen(sz));
            }
        }
        y += row_h;
    }

    float total_h = (y + sc.scroll_y) - list_r.y0 + 12.0f;
    pr_ui_scroll_end(ui, &sc, total_h);
}

static void draw_view_notes(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float pad = 10.0f;
    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){r.x0 + pad, r.y0 + 8.0f}, ui->theme.text_muted, clip,
                      "Persistent Agent Notes (/tmp/pr_research)", 41);
    PrRect list_r = pr_rect(r.x0, r.y0 + 30.0f, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_notes"), list_r, clip, false);
    float y = list_r.y0 + 4.0f - sc.scroll_y;
    if (app->n_notes == 0) {
        pr_ui_draw_wrapped(ui, PR_FONT_UI, 12.0f, (PrVec2){r.x0 + pad, y}, pr_rect_w(r) - 2.0f * pad,
                           ui->theme.text_dim, sc.clip,
                           "No saved notes yet. Notes saved by research/agent runs appear here for instant inspection.", 90);
        y += 44.0f;
    } else {
        for (int i = 0; i < app->n_notes; i++) {
            PrDirEntry *e = &app->notes[i];
            PrRect rr = pr_rect(list_r.x0 + 6.0f, y, list_r.x1 - 8.0f, y + 26.0f);
            uint64_t k = pr_ui_hash("note_row") ^ ((uint64_t)(i + 1) * 0x517CC1B727220A95ULL);
            PrUiSignal sig = pr_ui_interact(ui, k, rr, sc.clip);
            if (sig.hovered) {
                pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 4.0f, 0.0f, 0.5f);
            }
            if (sig.clicked) {
                char fp[800];
                snprintf(fp, sizeof(fp), "%s/%s", app->notes_dir, e->name);
                pr_app_open_file(app, fp, e->name);
            }
            pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 12.0f, (PrVec2){rr.x0 + 8.0f, rr.y0 + 5.0f}, ui->theme.green, sc.clip, e->name, strlen(e->name));
            y += 28.0f;
        }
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

        int line = 0;
        char *colon = strrchr(cand, ':');
        if (colon && isdigit((unsigned char)colon[1])) {
            line = atoi(colon + 1);
            *colon = '\0';
        }
        if (cand[0] == '/' || strstr(cand, "..") != NULL) continue;

        /* Deduplicate */
        bool dup = false;
        for (int k = 0; k < count; k++) {
            if (strcmp(out[k].rel, cand) == 0 && out[k].line == line) { dup = true; break; }
        }
        if (dup) continue;

        char abs_p[1024];
        snprintf(abs_p, sizeof(abs_p), "%s/%s", ws_root, cand);
        struct stat st;
        if (stat(abs_p, &st) == 0 && S_ISREG(st.st_mode)) {
            snprintf(out[count].rel, sizeof(out[count].rel), "%s", cand);
            out[count].line = line;
            count++;
        }
    }
    return count;
}

static void draw_view_conversation(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float composer_h = 68.0f;

    /* Check if a browser approval banner is pending */
    pthread_mutex_lock(&app->ipc.mu);
    bool appr_pending = app->ipc.approval.pending;
    char appr_act[32], appr_tgt[512];
    strncpy(appr_act, app->ipc.approval.action, sizeof(appr_act));
    strncpy(appr_tgt, app->ipc.approval.target, sizeof(appr_tgt));
    bool is_busy = app->ipc.agent_busy ||
                   app->ipc.state == PR_CONN_STREAMING ||
                   app->ipc.state == PR_CONN_PREFILLING ||
                   app->ipc.state == PR_CONN_TOOL_EXEC;
    bool notes_dirty = app->ipc.tools.notes_dirty;
    if (notes_dirty) app->ipc.tools.notes_dirty = false;
    pthread_mutex_unlock(&app->ipc.mu);

    if (notes_dirty) pr_app_refresh_notes(app);

    float appr_h = appr_pending ? 58.0f : 0.0f;
    PrRect log_r = pr_rect(r.x0, r.y0, r.x1, r.y1 - composer_h - appr_h - 1.0f);
    PrRect appr_r = pr_rect(r.x0, r.y1 - composer_h - appr_h, r.x1, r.y1 - composer_h);
    PrRect comp_bar = pr_rect(r.x0, r.y1 - composer_h, r.x1, r.y1);

    /* Pending file jump / clipboard copy (deferred until mutex released) */
    char jump_abs[1280] = {0}, jump_ttl[512] = {0};
    int  jump_line = 0;
    char *copy_buf = NULL;
    size_t copy_len = 0;

    /* Scrollable message stream */
    pthread_mutex_lock(&app->ipc.mu);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_chat"), log_r, clip, is_busy);

    float pad = 14.0f;
    float max_w = pr_rect_w(log_r) - 2.0f * pad - 12.0f;
    float y = log_r.y0 + 12.0f - sc.scroll_y;

    if (app->ipc.n_turns == 0) {
        const char *welcome =
            "POISSON ROUGE — Native Metal RAD-Style Local Workbench\n\n"
            "  • Engine: 95.2B NemoChonk-Nano (40 GDN + 8 SparseMQA, hybrid ngram+MTP)\n"
            "  • Tools:  list_dir, grep, read_file + more(), edit_file ([upto]), bash, run_python,\n"
            "            persistent notes, and isolated Chromium browser (google_search / visit_page)\n"
            "  • Keys:   Cmd+K Command Palette  |  Cmd+O Open Folder  |  Esc Cancel  |  /compact";
        pr_ui_draw_wrapped(ui, PR_FONT_MONO, 12.0f, (PrVec2){log_r.x0 + pad, y + 6.0f}, max_w,
                           ui->theme.text_muted, sc.clip, welcome, strlen(welcome));
        y += 148.0f;
    }

    for (int i = 0; i < app->ipc.n_turns; i++) {
        PrTurn *t = &app->ipc.turns[i];
        if (t->role == PR_TURN_USER) {
            float th = pr_ui_measure_wrapped(ui, PR_FONT_UI, 13.0f, max_w - 20.0f, t->text.data, t->text.len);
            PrRect card = pr_rect(log_r.x0 + pad, y, log_r.x1 - pad - 8.0f, y + th + 20.0f);
            if (card.y1 >= sc.clip.y0 && card.y0 <= sc.clip.y1) {
                pr_plat_push_rect(ui->plat, card, pr_rgb(0x1C222D), sc.clip, 5.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(card.x0, card.y0, card.x0 + 3.0f, card.y1), ui->theme.blue, sc.clip, 1.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, card, ui->theme.border, sc.clip, 5.0f, 1.0f, 0.5f);
                pr_ui_draw_wrapped(ui, PR_FONT_UI, 13.0f, (PrVec2){card.x0 + 12.0f, card.y0 + 9.0f},
                                   max_w - 20.0f, ui->theme.text, sc.clip, t->text.data, t->text.len);
            }
            y += pr_rect_h(card) + 10.0f;
        } else if (t->role == PR_TURN_SYSTEM_NOTE) {
            float th = pr_ui_measure_wrapped(ui, PR_FONT_MONO, 12.0f, max_w - 20.0f, t->text.data, t->text.len);
            PrRect card = pr_rect(log_r.x0 + pad, y, log_r.x1 - pad - 8.0f, y + th + 26.0f);
            if (card.y1 >= sc.clip.y0 && card.y0 <= sc.clip.y1) {
                pr_plat_push_rect(ui->plat, card, pr_rgb(0x13201D), sc.clip, 5.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(card.x0, card.y0, card.x0 + 3.0f, card.y1), ui->theme.green, sc.clip, 1.0f, 0.0f, 0.5f);
                pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 10.0f, (PrVec2){card.x0 + 10.0f, card.y0 + 5.0f},
                                  ui->theme.green, sc.clip, "COMPACTED HANDOFF", 17);
                pr_ui_draw_wrapped(ui, PR_FONT_MONO, 12.0f, (PrVec2){card.x0 + 10.0f, card.y0 + 20.0f},
                                   max_w - 20.0f, ui->theme.text, sc.clip, t->text.data, t->text.len);
            }
            y += pr_rect_h(card) + 12.0f;
        } else {
            /* 1. Optional [THINK] block */
            if (app->show_think && t->think.len > 0) {
                float th = pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.5f, max_w - 20.0f, t->think.data, t->think.len);
                PrRect tc = pr_rect(log_r.x0 + pad, y, log_r.x1 - pad - 8.0f, y + th + 26.0f);
                if (tc.y1 >= sc.clip.y0 && tc.y0 <= sc.clip.y1) {
                    pr_plat_push_rect(ui->plat, tc, pr_rgb(0x14171D), sc.clip, 4.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(tc.x0, tc.y0, tc.x0 + 2.5f, tc.y1), ui->theme.amber, sc.clip, 0.0f, 0.0f, 0.5f);
                    char th_hdr[64];
                    snprintf(th_hdr, sizeof(th_hdr), "THINK (%u tokens)", t->think_toks);
                    pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 10.0f, (PrVec2){tc.x0 + 10.0f, tc.y0 + 5.0f},
                                      ui->theme.amber, sc.clip, th_hdr, strlen(th_hdr));
                    pr_ui_draw_wrapped(ui, PR_FONT_MONO, 11.5f, (PrVec2){tc.x0 + 10.0f, tc.y0 + 20.0f},
                                       max_w - 20.0f, ui->theme.text_muted, sc.clip, t->think.data, t->think.len);
                }
                y += pr_rect_h(tc) + 8.0f;
            }

            /* 2. Completed & Running Tool Execution Cards */
            for (int ti = 0; ti < t->n_tool_execs; ti++) {
                PrToolExec *te = &t->tool_execs[ti];
                float prev_h = (te->expanded && te->preview.len > 0)
                                   ? (measure_tool_preview_lines(ui, max_w - 24.0f, te->preview.data, te->preview.len) + 12.0f)
                                   : 0.0f;
                float card_h = 26.0f + prev_h;
                PrRect tc = pr_rect(log_r.x0 + pad, y, log_r.x1 - pad - 8.0f, y + card_h);
                if (tc.y1 >= sc.clip.y0 && tc.y0 <= sc.clip.y1) {
                    PrColor stripe = (te->status == PR_TOOL_DONE) ? ui->theme.green
                                   : (te->status == PR_TOOL_ERROR ? ui->theme.red : ui->theme.purple);
                    pr_plat_push_rect(ui->plat, tc, pr_rgb(0x161B23), sc.clip, 4.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(tc.x0, tc.y0, tc.x0 + 3.0f, tc.y1), stripe, sc.clip, 1.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, tc, ui->theme.border, sc.clip, 4.0f, 1.0f, 0.5f);

                    /* Header click toggles expand/collapse */
                    PrRect hdr_hit = pr_rect(tc.x0, tc.y0, tc.x1 - (te->jump_path[0] ? 58.0f : 0.0f), tc.y0 + 26.0f);
                    uint64_t hk = pr_ui_hash("tcard") ^ ((uint64_t)(i * 100 + ti + 1) * 0x9E3779B97F4A7C15ULL);
                    PrUiSignal hsig = pr_ui_interact(ui, hk, hdr_hit, sc.clip);
                    if (hsig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                    if (hsig.clicked) te->expanded = !te->expanded;

                    /* Tool name pill + summary + ms */
                    char badge[80];
                    snprintf(badge, sizeof(badge), "%s %s", te->expanded ? "v" : ">", te->name);
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, (PrVec2){tc.x0 + 9.0f, tc.y0 + 6.0f},
                                      stripe, sc.clip, badge, strlen(badge));
                    float bw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, badge, strlen(badge));

                    char dur[32] = "";
                    if (te->status != PR_TOOL_RUNNING) snprintf(dur, sizeof(dur), "%.0fms", te->elapsed_ms);
                    else snprintf(dur, sizeof(dur), "...");
                    float dw = pr_plat_measure_text(ui->plat, PR_FONT_MONO, 10.0f, dur, strlen(dur));
                    float right_edge = tc.x1 - (te->jump_path[0] ? 60.0f : 10.0f);

                    PrRect sclip = pr_rect_intersect(pr_rect(tc.x0 + 16.0f + bw, tc.y0, right_edge - dw - 8.0f, tc.y0 + 26.0f), sc.clip);
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.0f, (PrVec2){tc.x0 + 16.0f + bw, tc.y0 + 6.0f},
                                      ui->theme.text, sclip, te->summary, strlen(te->summary));
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.0f, (PrVec2){right_edge - dw, tc.y0 + 7.0f},
                                      ui->theme.text_dim, sc.clip, dur, strlen(dur));

                    if (te->jump_path[0]) {
                        PrRect jr = pr_rect(tc.x1 - 52.0f, tc.y0 + 3.0f, tc.x1 - 6.0f, tc.y0 + 22.0f);
                        uint64_t jk = hk ^ 0x55AA55AAULL;
                        if (pr_ui_button(ui, jk, jr, sc.clip, "Open", false)) {
                            snprintf(jump_abs, sizeof(jump_abs), "%s/%s", app->workspace_root, te->jump_path);
                            snprintf(jump_ttl, sizeof(jump_ttl), "%s", te->jump_path);
                            jump_line = te->jump_line;
                        }
                    }

                    if (te->expanded && te->preview.len > 0) {
                        pr_plat_push_rect(ui->plat, pr_rect(tc.x0 + 4.0f, tc.y0 + 26.0f, tc.x1 - 4.0f, tc.y0 + 27.0f),
                                          ui->theme.border, sc.clip, 0.0f, 0.0f, 0.5f);
                        draw_tool_preview_lines(ui, (PrVec2){tc.x0 + 10.0f, tc.y0 + 31.0f},
                                                max_w - 24.0f, sc.clip, te->preview.data, te->preview.len, te->is_diff);
                    }
                }
                y += card_h + 6.0f;
            }

            /* 3. ds4-style Live Streaming Tool Call Visualizer (while [TOOL_CALLS] streams!) */
            if (t->streaming_tools.len > 0) {
                PrToolCall scalls[4];
                int nsc = pr_parse_tool_calls(t->streaming_tools.data, scalls, 4);
                for (int si = 0; si < nsc; si++) {
                    const char *args_s = scalls[si].args_json.data ? scalls[si].args_json.data : "";
                    size_t show_len = scalls[si].args_json.len;
                    if (show_len > 420) show_len = 420;
                    float ah = show_len > 0 ? pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.0f, max_w - 24.0f, args_s, show_len) : 0.0f;
                    PrRect lc = pr_rect(log_r.x0 + pad, y, log_r.x1 - pad - 8.0f, y + 26.0f + ah + (ah > 0 ? 10.0f : 0.0f));
                    if (lc.y1 >= sc.clip.y0 && lc.y0 <= sc.clip.y1) {
                        pr_plat_push_rect(ui->plat, lc, pr_rgb(0x1B1722), sc.clip, 4.0f, 0.0f, 0.5f);
                        pr_plat_push_rect(ui->plat, pr_rect(lc.x0, lc.y0, lc.x0 + 3.0f, lc.y1), ui->theme.purple, sc.clip, 1.0f, 0.0f, 0.5f);
                        char lhdr[128];
                        snprintf(lhdr, sizeof(lhdr), "STREAMING TOOL: %s%s", scalls[si].name, scalls[si].complete ? "" : " ...");
                        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, (PrVec2){lc.x0 + 10.0f, lc.y0 + 6.0f},
                                          ui->theme.purple, sc.clip, lhdr, strlen(lhdr));
                        if (show_len > 0) {
                            pr_ui_draw_wrapped(ui, PR_FONT_MONO, 11.0f, (PrVec2){lc.x0 + 10.0f, lc.y0 + 24.0f},
                                               max_w - 24.0f, ui->theme.text_muted, sc.clip, args_s, show_len);
                        }
                    }
                    y += pr_rect_h(lc) + 6.0f;
                    pr_tool_call_free(&scalls[si]);
                }
            }

            /* 4. Assistant answer */
            if (t->text.len > 0) {
                float ah = pr_ui_draw_wrapped(ui, PR_FONT_MONO, 13.0f, (PrVec2){log_r.x0 + pad + 4.0f, y},
                                              max_w - 8.0f, ui->theme.text, sc.clip, t->text.data, t->text.len);
                y += ah + 6.0f;
            } else if (is_busy && i == app->ipc.n_turns - 1 && t->streaming_tools.len == 0) {
                const char *st_s = (app->ipc.state == PR_CONN_PREFILLING) ? "Prefilling..."
                                 : (app->ipc.state == PR_CONN_TOOL_EXEC ? "Executing tools..." : "Thinking...");
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 12.0f, (PrVec2){log_r.x0 + pad + 4.0f, y},
                                  ui->theme.accent, sc.clip, st_s, strlen(st_s));
                y += 22.0f;
            }

            /* 5. Clickable verified `path:line` citation chips (cached per turn -> 0 stat() in steady frames!) + Copy button */
            if (t->text.len > 0) {
                if (t->citations_text_len != t->text.len && (!is_busy || i < app->ipc.n_turns - 1)) {
                    t->n_citations = extract_verified_citations(app->workspace_root, t->text.data, t->text.len, t->citations);
                    t->citations_text_len = t->text.len;
                }
                float cx = log_r.x0 + pad + 4.0f;
                bool drew_row = false;
                for (int ci = 0; ci < t->n_citations; ci++) {
                    char clbl[280];
                    if (t->citations[ci].line > 0) snprintf(clbl, sizeof(clbl), "%s:%d", t->citations[ci].rel, t->citations[ci].line);
                    else                           snprintf(clbl, sizeof(clbl), "%s", t->citations[ci].rel);
                    float cw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 10.5f, clbl, strlen(clbl)) + 16.0f;
                    if (cx + cw > log_r.x1 - pad - 64.0f && drew_row) {
                        cx = log_r.x0 + pad + 4.0f;
                        y += 22.0f;
                    }
                    PrRect cr = pr_rect(cx, y, cx + cw, y + 19.0f);
                    uint64_t ck = pr_ui_hash("cite") ^ ((uint64_t)(i * 16 + ci + 1) * 0x517CC1B727220A95ULL);
                    if (pr_ui_pill(ui, ck, cr, sc.clip, clbl, pr_rgba(0x58A6FF, 0.14f), ui->theme.blue)) {
                        snprintf(jump_abs, sizeof(jump_abs), "%s/%s", app->workspace_root, t->citations[ci].rel);
                        snprintf(jump_ttl, sizeof(jump_ttl), "%s", t->citations[ci].rel);
                        jump_line = t->citations[ci].line;
                    }
                    cx += cw + 6.0f;
                    drew_row = true;
                }
                if (t->tok_s > 0.0f) {
                    PrRect copy_r = pr_rect(log_r.x1 - pad - 56.0f, y, log_r.x1 - pad - 8.0f, y + 19.0f);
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
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){log_r.x0 + pad + 4.0f, y},
                                  ui->theme.text_dim, sc.clip, ft, strlen(ft));
                y += 20.0f;
            }
            y += 8.0f;
        }
    }
    pthread_mutex_unlock(&app->ipc.mu);

    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - log_r.y0 + 18.0f);

    if (jump_abs[0]) pr_app_open_file_at(app, jump_abs, jump_ttl, jump_line);
    if (copy_buf) {
        pr_plat_clipboard_set(copy_buf, copy_len);
        free(copy_buf);
    }

    /* Inline Browser Approval Bar (when google_search / visit_page awaits user consent) */
    if (appr_pending) {
        pr_plat_push_rect(ui->plat, appr_r, pr_rgb(0x231719), clip, 0.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(appr_r.x0, appr_r.y0, appr_r.x1, appr_r.y0 + 2.0f), ui->theme.accent, clip, 0.0f, 0.0f, 0.5f);
        char msg[600];
        snprintf(msg, sizeof(msg), "BROWSER APPROVAL (%s): %s", appr_act, appr_tgt);
        PrRect mclip = pr_rect_intersect(pr_rect(appr_r.x0 + 12.0f, appr_r.y0 + 6.0f, appr_r.x1 - 12.0f, appr_r.y0 + 26.0f), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){appr_r.x0 + 12.0f, appr_r.y0 + 8.0f},
                          ui->theme.accent, mclip, msg, strlen(msg));

        float bx = appr_r.x0 + 12.0f;
        float by = appr_r.y0 + 28.0f;
        if (pr_ui_button(ui, pr_ui_hash("web_allow_once"), pr_rect(bx, by, bx + 92.0f, by + 22.0f), clip, "Allow Once", true)) {
            pr_ipc_resolve_approval(&app->ipc, PR_WEB_ALLOW_ONCE);
        }
        bx += 98.0f;
        if (pr_ui_button(ui, pr_ui_hash("web_allow_sess"), pr_rect(bx, by, bx + 114.0f, by + 22.0f), clip, "Allow Session", false)) {
            pr_ipc_resolve_approval(&app->ipc, PR_WEB_ALLOW_SESSION);
        }
        bx += 120.0f;
        if (pr_ui_button(ui, pr_ui_hash("web_deny"), pr_rect(bx, by, bx + 68.0f, by + 22.0f), clip, "Deny", false)) {
            pr_ipc_resolve_approval(&app->ipc, PR_WEB_DENY);
        }
    }

    /* Bottom Prompt Composer */
    pr_plat_push_rect(ui->plat, comp_bar, ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(comp_bar.x0, comp_bar.y0, comp_bar.x1, comp_bar.y0 + 1.0f), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    float btn_w = 78.0f;
    PrRect ed_r = pr_rect(comp_bar.x0 + 10.0f, comp_bar.y0 + 10.0f, comp_bar.x1 - btn_w - 18.0f, comp_bar.y1 - 10.0f);
    PrRect send_r = pr_rect(comp_bar.x1 - btn_w - 10.0f, comp_bar.y0 + 10.0f, comp_bar.x1 - 10.0f, comp_bar.y1 - 10.0f);

    bool submitted = pr_ui_text_edit(ui, pr_ui_hash("composer_edit"), ed_r, clip, &app->composer,
                                     "Ask Nano... (Enter to send, /compact, Shift+Enter newline, Cmd+K menu)", true);
    bool send_clicked = pr_ui_button(ui, pr_ui_hash("btn_send"), send_r, clip, is_busy ? "Stop" : "Send", true);

    if (send_clicked && is_busy) {
        pr_ipc_cancel(&app->ipc);
    } else if ((submitted || send_clicked) && !is_busy && app->composer.len > 0) {
        pr_ipc_send_user_message(&app->ipc, app->composer.buf);
        pr_text_edit_clear(&app->composer);
    }
}

static void draw_view_file_viewer(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y0, r.x1, r.y0 + 26.0f), ui->theme.bg_input, clip, 0.0f, 0.0f, 0.5f);
    char ttl_buf[300];
    if (app->viewer_title[0] && app->viewer_highlight_line > 0) {
        snprintf(ttl_buf, sizeof(ttl_buf), "%s : L%d", app->viewer_title, app->viewer_highlight_line);
    } else if (app->viewer_title[0]) {
        snprintf(ttl_buf, sizeof(ttl_buf), "%s", app->viewer_title);
    } else {
        snprintf(ttl_buf, sizeof(ttl_buf), "(Click any file in Files, Notes, or a path:line chip to inspect)");
    }
    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){r.x0 + 10.0f, r.y0 + 5.0f}, ui->theme.blue, clip, ttl_buf, strlen(ttl_buf));

    PrRect body = pr_rect(r.x0, r.y0 + 26.0f, r.x1, r.y1);
    float gutter_w = 46.0f;
    pr_plat_push_rect(ui->plat, pr_rect(body.x0, body.y0, body.x0 + gutter_w, body.y1), pr_rgb(0x13161C), clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(body.x0 + gutter_w, body.y0, body.x0 + gutter_w + 1.0f, body.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, 11.5f);
    uint64_t sc_key = pr_ui_hash("scroll_viewer");
    if (app->viewer_pending_scroll_line > 0) {
        PrWidgetSlot *sl = pr_ui_slot(ui, sc_key);
        float target_y = (float)(app->viewer_pending_scroll_line - 1) * fm.line_height - pr_rect_h(body) * 0.25f;
        if (target_y < 0.0f) target_y = 0.0f;
        sl->scroll_y = target_y;
        sl->scroll_target_y = target_y;
        app->viewer_pending_scroll_line = 0;
    }

    size_t tlen = strlen(app->viewer_title);
    bool is_md = (tlen > 3 && strcasecmp(app->viewer_title + tlen - 3, ".md") == 0);
    bool is_c  = (tlen > 2 && (strcasecmp(app->viewer_title + tlen - 2, ".c") == 0 ||
                               strcasecmp(app->viewer_title + tlen - 2, ".h") == 0 ||
                               strcasecmp(app->viewer_title + tlen - 2, ".m") == 0)) ||
                 (tlen > 6 && strcasecmp(app->viewer_title + tlen - 6, ".metal") == 0);

    PrScrollCtx sc = pr_ui_scroll_begin(ui, sc_key, body, clip, false);
    float y = body.y0 + 8.0f - sc.scroll_y;
    if (app->viewer_text.len > 0) {
        float code_x = body.x0 + gutter_w + 10.0f;
        float code_w = pr_rect_w(body) - gutter_w - 24.0f;
        if (code_w < 80.0f) code_w = 80.0f;

        const char *p = app->viewer_text.data;
        const char *end = p + app->viewer_text.len;
        int lno = 1;
        while (p < end) {
            const char *nl = memchr(p, '\n', (size_t)(end - p));
            size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
            float lh = (ll > 0) ? pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.5f, code_w, p, ll) : fm.line_height;
            if (lh < fm.line_height) lh = fm.line_height;

            if (y + lh >= sc.clip.y0 && y <= sc.clip.y1) {
                bool is_hl = (app->viewer_highlight_line > 0 && lno == app->viewer_highlight_line);
                if (is_hl) {
                    pr_plat_push_rect(ui->plat, pr_rect(body.x0, y - 1.0f, body.x1 - 8.0f, y + lh + 1.0f),
                                      pr_rgba(0xE06C50, 0.16f), sc.clip, 0.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(body.x0, y - 1.0f, body.x0 + 3.0f, y + lh + 1.0f),
                                      ui->theme.accent, sc.clip, 0.0f, 0.0f, 0.5f);
                }

                char lbuf[16];
                int ln = snprintf(lbuf, sizeof(lbuf), "%4d", lno);
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.0f, (PrVec2){body.x0 + 6.0f, y},
                                  is_hl ? ui->theme.accent : ui->theme.text_dim, sc.clip, lbuf, (size_t)ln);

                if (ll > 0) {
                    const char *t = p;
                    while (t < p + ll && (*t == ' ' || *t == '\t')) t++;
                    PrFontKind fk = PR_FONT_MONO;
                    PrColor col = ui->theme.text;
                    if (is_md && t < p + ll && *t == '#') {
                        fk = PR_FONT_MONO_BOLD;
                        col = ui->theme.blue;
                    } else if (is_c && t < p + ll && *t == '#') {
                        col = ui->theme.purple;
                    } else if (t < p + ll && (*t == '#' || (t + 1 < p + ll && t[0] == '/' && (t[1] == '/' || t[1] == '*')))) {
                        col = pr_rgb(0x6E8B74);
                    } else if (is_c && (strncmp(t, "static ", 7) == 0 || strncmp(t, "typedef ", 8) == 0 ||
                                        strncmp(t, "struct ", 7) == 0 || strncmp(t, "return ", 7) == 0)) {
                        col = pr_rgb(0xD8E4F8);
                    }
                    pr_ui_draw_wrapped(ui, fk, 11.5f, (PrVec2){code_x, y}, code_w, col, sc.clip, p, ll);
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

static void draw_view_telemetry(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    pthread_mutex_lock(&app->ipc.mu);
    float tok_s = app->ipc.last_tok_s;
    float hit_p = app->ipc.last_hit_pct;
    float pre_ts = app->ipc.last_prefill_tok_s;
    float phys = app->ipc.phys_mib;
    int press = app->ipc.os_pressure;
    uint32_t sp_a = app->ipc.last_spec_acc, sp_p = app->ipc.last_spec_prop;
    uint32_t ch = app->ipc.cache_chunks, ch_max = app->ipc.cache_max_chunks;
    float sp_tok[PR_SPARK_LEN], sp_hit[PR_SPARK_LEN];
    int sp_n = app->ipc.spark_count;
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
                    sp_tok, sp_n, 0.0f, 26.0f, ui->theme.accent, "DECODE SPEED", v1);
    y += 74.0f;

    /* 2. Tier-2 Cache Hit% sparkline */
    char v2[32];
    snprintf(v2, sizeof(v2), "%.0f%% hit", hit_p);
    pr_ui_sparkline(ui, pr_rect(r.x0 + pad, y, r.x0 + pad + w, y + 66.0f), clip,
                    sp_hit, sp_n, 0.0f, 100.0f, ui->theme.green, "TIER-2 CACHE HIT", v2);
    y += 76.0f;

    /* 3. Compact metric rows (adaptive for narrow panels so labels never collide with values) */
    bool compact = (w < 265.0f);
    float row_h = 22.0f;
    const char *labels[4] = {
        compact ? "Prefill"  : "Prefill Rate",
        compact ? "MTP Spec" : "MTP + Ngram Spec",
        compact ? "Cache"    : "Tier-2 Cache",
        compact ? "RAM"      : "RAM / OS Pressure",
    };
    char vals[4][64];
    snprintf(vals[0], sizeof(vals[0]), "%.0f tok/s", pre_ts);
    snprintf(vals[1], sizeof(vals[1]), "%u/%u (%.0f%%)", sp_a, sp_p, sp_p ? (100.0f * sp_a / sp_p) : 0.0f);
    snprintf(vals[2], sizeof(vals[2]), "%u/%u chunks", ch, ch_max);
    if (compact) snprintf(vals[3], sizeof(vals[3]), "%.1f GiB (p=%d)", phys / 1024.0f, press);
    else         snprintf(vals[3], sizeof(vals[3]), "%.0f MiB (p=%d)", phys, press);

    PrColor vcols[4] = {
        ui->theme.blue,
        ui->theme.purple,
        ui->theme.text,
        (press <= 1) ? ui->theme.green : ((press == 2) ? ui->theme.amber : ui->theme.red),
    };

    for (int i = 0; i < 4; i++) {
        PrRect rr = pr_rect(r.x0 + pad, y, r.x1 - pad, y + row_h);
        if (i % 2 == 0) pr_plat_push_rect(ui->plat, rr, pr_rgba(0xFFFFFF, 0.025f), clip, 3.0f, 0.0f, 0.5f);
        float vw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, vals[i], strlen(vals[i]));
        PrRect lclip = pr_rect_intersect(pr_rect(rr.x0, rr.y0, rr.x1 - vw - 12.0f, rr.y1), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 3.0f}, ui->theme.text_muted, lclip, labels[i], strlen(labels[i]));
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.0f, (PrVec2){rr.x1 - vw - 6.0f, rr.y0 + 3.0f}, vcols[i], clip, vals[i], strlen(vals[i]));
        y += row_h + 2.0f;
    }
}

static void draw_view_kv_inspector(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float pad = 10.0f;
    float y = r.y0 + pad;
    float w = pr_rect_w(r) - 2.0f * pad;

    pthread_mutex_lock(&app->ipc.mu);
    uint32_t pos = app->ipc.pos;
    uint32_t mseq = app->ipc.max_seq ? app->ipc.max_seq : 32768;
    uint32_t sys_t = app->ipc.sys_tokens;
    uint32_t th_act = app->ipc.active_think_tokens;
    uint32_t th_gc = app->ipc.total_think_gc;
    uint32_t tool_gc = app->ipc.total_tool_gc;
    bool gc_on = app->ipc.gc_think;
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

    char leg[160];
    if (compact_kv) snprintf(leg, sizeof(leg), "S:%u T:%.0f GC:-%u/-%u", sys_t, conv_t, th_gc, tool_gc);
    else            snprintf(leg, sizeof(leg), "SYS:%u  TURNS:%.0f  GC: th-%u tl-%u", sys_t, conv_t, th_gc, tool_gc);
    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){r.x0 + pad, y}, ui->theme.text_muted, clip, leg, strlen(leg));
    y += 22.0f;

    /* Action buttons row */
    float bw = (w - 18.0f) / 4.0f;
    if (pr_ui_button(ui, pr_ui_hash("kv_dump"), pr_rect(r.x0 + pad, y, r.x0 + pad + bw, y + 24.0f), clip, "Dump", false)) {
        pr_ipc_request_history(&app->ipc);
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_compact"), pr_rect(r.x0 + pad + (bw + 6.0f), y, r.x0 + pad + 2.0f * bw + 6.0f, y + 24.0f), clip, "Compact", false)) {
        pr_ipc_compact(&app->ipc);
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_ckpt"), pr_rect(r.x0 + pad + 2.0f * (bw + 6.0f), y, r.x0 + pad + 3.0f * bw + 12.0f, y + 24.0f), clip, "Ckpt", false)) {
        pr_ipc_checkpoint(&app->ipc, "/tmp/pr_app_session.prckpt");
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_reset"), pr_rect(r.x0 + pad + 3.0f * (bw + 6.0f), y, r.x1 - pad, y + 24.0f), clip, "Reset", false)) {
        pr_ipc_reset(&app->ipc);
    }
    y += 30.0f;

    /* Toggles row */
    float tw = (w - 6.0f) / 2.0f;
    if (pr_ui_button(ui, pr_ui_hash("kv_show_th"), pr_rect(r.x0 + pad, y, r.x0 + pad + tw, y + 22.0f), clip,
                     app->show_think ? "THINK: Show" : "THINK: Hide", app->show_think)) {
        app->show_think = !app->show_think;
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_gc_th"), pr_rect(r.x0 + pad + tw + 6.0f, y, r.x1 - pad, y + 22.0f), clip,
                     gc_on ? "gc_think: ON" : "gc_think: OFF", gc_on)) {
        pthread_mutex_lock(&app->ipc.mu);
        app->ipc.gc_think = !app->ipc.gc_think;
        pthread_mutex_unlock(&app->ipc.mu);
    }
    y += 30.0f;

    /* Scrollable live KV token history dump */
    PrRect dump_r = pr_rect(r.x0 + pad, y, r.x1 - pad, r.y1 - pad);
    pr_plat_push_rect(ui->plat, dump_r, ui->theme.bg_input, clip, 4.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, dump_r, ui->theme.border, clip, 4.0f, 1.0f, 0.5f);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_kv_dump"), dump_r, clip, false);
    pthread_mutex_lock(&app->ipc.mu);
    float dh = 0.0f;
    if (app->ipc.kv_history_dump.len > 0) {
        dh = pr_ui_draw_wrapped(ui, PR_FONT_MONO, 10.5f, (PrVec2){dump_r.x0 + 6.0f, dump_r.y0 + 6.0f - sc.scroll_y},
                                pr_rect_w(dump_r) - 16.0f, ui->theme.text_muted, sc.clip,
                                app->ipc.kv_history_dump.data, app->ipc.kv_history_dump.len);
    } else {
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.0f, (PrVec2){dump_r.x0 + 8.0f, dump_r.y0 + 8.0f},
                          ui->theme.text_dim, sc.clip, "Click [Dump KV] to inspect exact live tokens.", 45);
        dh = 24.0f;
    }
    pthread_mutex_unlock(&app->ipc.mu);
    pr_ui_scroll_end(ui, &sc, dh + 16.0f);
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
    pr_plat_push_rect(ui->plat, r, ui->theme.bg_panel, clip, 0.0f, 0.0f, 0.5f);

    const char *labels[PR_UI_MAX_TABS];
    for (int i = 0; i < p->n_tabs; i++) labels[i] = VIEW_LABELS[p->tabs[i]];
    PrRect tab_r = pr_rect(r.x0, r.y0, r.x1, r.y0 + 28.0f);
    bool is_center = (p == app->center_panel);
    p->active_tab = pr_ui_tab_bar(ui, p, tab_r, clip, labels, p->n_tabs, p->active_tab, is_center);

    if (p->collapsed || pr_rect_h(r) <= 32.0f) return;

    PrRect body = pr_rect(r.x0, r.y0 + 28.0f, r.x1, r.y1);
    PrRect bclip = pr_rect_intersect(body, clip);
    int vid = p->tabs[p->active_tab];
    switch (vid) {
        case VIEW_FILES:        draw_view_files(app, body, bclip); break;
        case VIEW_NOTES:        draw_view_notes(app, body, bclip); break;
        case VIEW_CONVERSATION: draw_view_conversation(app, body, bclip); break;
        case VIEW_FILE_VIEWER:  draw_view_file_viewer(app, body, bclip); break;
        case VIEW_TELEMETRY:    draw_view_telemetry(app, body, bclip); break;
        case VIEW_KV_INSPECTOR: draw_view_kv_inspector(app, body, bclip); break;
        default: break;
    }
}

/* ---------- Top Bar & RAD Command Palette ---------- */

static void draw_top_bar(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    pr_plat_push_rect(ui->plat, r, ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y1 - 1.0f, r.x1, r.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    /* Leave 78px on left for macOS window traffic lights */
    float x = r.x0 + 82.0f;
    float cy = r.y0 + 9.0f;

    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 12.5f, (PrVec2){x, cy + 3.0f}, ui->theme.accent, clip, "POISSON ROUGE", 13);
    x += 120.0f;

    pthread_mutex_lock(&app->ipc.mu);
    PrConnState st = app->ipc.state;
    char eff[16];
    strncpy(eff, app->ipc.effort, sizeof(eff));
    char smsg[256];
    strncpy(smsg, app->ipc.status_msg, sizeof(smsg));
    bool ro_mode = app->ipc.tools.read_only_mode;
    bool tools_on = app->ipc.tools_enabled;
    int bg_jobs = pr_tools_active_jobs(&app->ipc.tools);
    pthread_mutex_unlock(&app->ipc.mu);

    const char *pill_txt = "OFFLINE";
    PrColor pbg = pr_rgba(0x636C79, 0.22f), pfg = ui->theme.text_muted;
    if (st == PR_CONN_READY)      { pill_txt = "READY";     pbg = pr_rgba(0x4EC9B0, 0.20f); pfg = ui->theme.green; }
    if (st == PR_CONN_SPAWNING)   { pill_txt = "LOADING";   pbg = pr_rgba(0xE5C07B, 0.22f); pfg = ui->theme.amber; }
    if (st == PR_CONN_PREFILLING) { pill_txt = "PREFILL";   pbg = pr_rgba(0x58A6FF, 0.22f); pfg = ui->theme.blue; }
    if (st == PR_CONN_STREAMING)  { pill_txt = "STREAMING"; pbg = pr_rgba(0xE06C50, 0.25f); pfg = ui->theme.accent; }
    if (st == PR_CONN_TOOL_EXEC)  { pill_txt = "TOOLS";     pbg = pr_rgba(0xC678DD, 0.25f); pfg = ui->theme.purple; }
    pr_ui_pill(ui, 0, pr_rect(x, cy, x + 78.0f, cy + 20.0f), clip, pill_txt, pbg, pfg);
    x += 86.0f;

    if (st == PR_CONN_OFFLINE) {
        if (pr_ui_button(ui, pr_ui_hash("top_connect"), pr_rect(x, cy - 1.0f, x + 70.0f, cy + 21.0f), clip, "Connect", false)) {
            pr_ipc_connect(&app->ipc);
        }
        x += 76.0f;
        if (pr_ui_button(ui, pr_ui_hash("top_spawn"), pr_rect(x, cy - 1.0f, x + 86.0f, cy + 21.0f), clip, "Spawn 95B", true)) {
            pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir,
                                     app->kernels_metallib, app->tekken_path, app->profile_path);
        }
        x += 94.0f;
    } else if (st == PR_CONN_STREAMING || st == PR_CONN_PREFILLING || st == PR_CONN_TOOL_EXEC) {
        if (pr_ui_button(ui, pr_ui_hash("top_cancel"), pr_rect(x, cy - 1.0f, x + 84.0f, cy + 21.0f), clip, "Stop (Esc)", true)) {
            pr_ipc_cancel(&app->ipc);
        }
        x += 92.0f;
    }

    if (bg_jobs > 0) {
        char jb[24];
        snprintf(jb, sizeof(jb), "%d bg", bg_jobs);
        pr_ui_pill(ui, 0, pr_rect(x, cy, x + 46.0f, cy + 20.0f), clip, jb, pr_rgba(0x58A6FF, 0.20f), ui->theme.blue);
        x += 52.0f;
    }

    /* Status message */
    float right_reserve = 470.0f;
    if (r.x1 - right_reserve > x + 40.0f) {
        PrRect sclip = pr_rect_intersect(pr_rect(x, r.y0, r.x1 - right_reserve, r.y1), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.0f, (PrVec2){x, cy + 3.0f}, ui->theme.text_muted, sclip, smsg, strlen(smsg));
    }

    /* Right side: Mode + Tools + Effort selector + Cmd+K palette button */
    float rx = r.x1 - 12.0f;
    if (pr_ui_button(ui, pr_ui_hash("top_palette"), pr_rect(rx - 90.0f, cy - 1.0f, rx, cy + 21.0f), clip, "Cmd+K Menu", false)) {
        app->palette_open = !app->palette_open;
        if (app->palette_open) {
            pr_text_edit_clear(&app->palette_input);
            app->palette_sel = 0;
            ui->focus_key = pr_ui_hash("palette_edit");
        }
    }
    rx -= 98.0f;

    const char *effs[3] = { "max", "high", "low" };
    for (int i = 0; i < 3; i++) {
        float bw = 42.0f;
        bool act = (strcmp(eff, effs[i]) == 0);
        uint64_t ek = pr_ui_hash("eff_btn") ^ (uint64_t)(i + 1) * 1315423911ULL;
        if (pr_ui_button(ui, ek, pr_rect(rx - bw, cy - 1.0f, rx, cy + 21.0f), clip, effs[i], act)) {
            pr_ipc_set_effort(&app->ipc, effs[i]);
        }
        rx -= (bw + 4.0f);
    }
    rx -= 6.0f;

    if (pr_ui_pill(ui, pr_ui_hash("top_tools_btn"), pr_rect(rx - 76.0f, cy, rx, cy + 20.0f), clip,
                   tools_on ? "Tools: ON" : "Tools: OFF",
                   tools_on ? pr_rgba(0x4EC9B0, 0.16f) : pr_rgba(0x636C79, 0.18f),
                   tools_on ? ui->theme.green : ui->theme.text_muted)) {
        pr_ipc_set_tools_enabled(&app->ipc, !tools_on);
    }
    rx -= 82.0f;

    if (pr_ui_pill(ui, pr_ui_hash("top_ro_btn"), pr_rect(rx - 86.0f, cy, rx, cy + 20.0f), clip,
                   ro_mode ? "Read-Only" : "Read-Write",
                   ro_mode ? pr_rgba(0xE5C07B, 0.18f) : pr_rgba(0x58A6FF, 0.15f),
                   ro_mode ? ui->theme.amber : ui->theme.blue)) {
        pr_ipc_set_read_only(&app->ipc, !ro_mode);
    }
}

static void draw_command_palette(PrApp *app) {
    PrUi *ui = &app->ui;
    PrRect vp = ui->viewport;
    pr_plat_push_rect(ui->plat, vp, pr_rgba(0x000000, 0.55f), vp, 0.0f, 0.0f, 0.5f);

    static const char *CMDS[] = {
        "Open Workspace Folder...  (Cmd+O)",
        "Spawn 95.2B Local Engine",
        "Connect to Existing Daemon",
        "Compact Conversation  (/compact)",
        "Toggle Read-Only Sandbox Mode",
        "Toggle Companion Tools ON / OFF",
        "Toggle Left Sidebar  (Cmd+B)",
        "Toggle X-Ray Panels  (Cmd+I)",
        "Reset Panel Layout",
        "Dump Live KV History",
        "Reset KV Context",
        "Save Session Checkpoint (/tmp/pr_app_session.prckpt)",
        "Set Effort: low",
        "Set Effort: high",
        "Set Effort: max",
        "Toggle [THINK] Display",
    };
    const int n_cmds = (int)(sizeof(CMDS) / sizeof(CMDS[0]));

    /* Filter first so the modal box hugs its matching commands tightly */
    int matched[16];
    int n_m = 0;
    for (int i = 0; i < n_cmds; i++) {
        if (app->palette_input.len == 0) {
            matched[n_m++] = i;
        } else {
            const char *hay = CMDS[i];
            const char *ned = app->palette_input.buf;
            size_t nl = app->palette_input.len;
            bool ok = false;
            for (const char *h = hay; *h; h++) {
                size_t k = 0;
                while (k < nl && h[k] && tolower((unsigned char)h[k]) == tolower((unsigned char)ned[k])) k++;
                if (k == nl) { ok = true; break; }
            }
            if (ok) matched[n_m++] = i;
        }
    }

    float pw = 500.0f;
    float ph = 64.0f + (float)(n_m > 0 ? n_m : 1) * 28.0f;
    if (ph < 96.0f) ph = 96.0f;
    if (ph > 428.0f) ph = 428.0f;
    PrRect box = pr_rect(0.5f * (vp.x1 - pw), 86.0f, 0.5f * (vp.x1 + pw), 86.0f + ph);
    pr_plat_push_rect(ui->plat, box, ui->theme.bg_panel, vp, 8.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, box, ui->theme.accent, vp, 8.0f, 1.0f, 0.5f);

    PrRect in_r = pr_rect(box.x0 + 12.0f, box.y0 + 12.0f, box.x1 - 12.0f, box.y0 + 44.0f);
    bool enter = pr_ui_text_edit(ui, pr_ui_hash("palette_edit"), in_r, box, &app->palette_input, "Type a command...", false);
    if (app->palette_sel >= n_m) app->palette_sel = (n_m > 0) ? (n_m - 1) : 0;

    for (size_t i = 0; i < ui->n_events; i++) {
        if (ui->events[i].kind == PR_EV_KEY_DOWN) {
            if (ui->events[i].key == PR_KEY_DOWN && n_m > 0) app->palette_sel = (app->palette_sel + 1) % n_m;
            if (ui->events[i].key == PR_KEY_UP && n_m > 0)   app->palette_sel = (app->palette_sel + n_m - 1) % n_m;
        }
    }

    int exec_cmd = -1;
    if (enter && n_m > 0) exec_cmd = matched[app->palette_sel];

    float y = box.y0 + 54.0f;
    for (int mi = 0; mi < n_m && y + 26.0f < box.y1 - 8.0f; mi++) {
        int ci = matched[mi];
        PrRect rr = pr_rect(box.x0 + 10.0f, y, box.x1 - 10.0f, y + 26.0f);
        bool hov = pr_rect_contains(rr, ui->mouse);
        if (hov) {
            app->palette_sel = mi;
            pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
            if (ui->mouse_released) exec_cmd = ci;
        }
        if (mi == app->palette_sel) {
            pr_plat_push_rect(ui->plat, rr, pr_rgba(0xE06C50, 0.22f), box, 4.0f, 0.0f, 0.5f);
        }
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 12.5f, (PrVec2){rr.x0 + 10.0f, rr.y0 + 4.0f},
                          (mi == app->palette_sel) ? ui->theme.text : ui->theme.text_muted,
                          box, CMDS[ci], strlen(CMDS[ci]));
        y += 28.0f;
    }

    if (exec_cmd >= 0) {
        app->palette_open = false;
        ui->focus_key = pr_ui_hash("composer_edit");
        switch (exec_cmd) {
            case 0: {
                char picked[512];
                if (pr_plat_pick_folder(picked, sizeof(picked))) {
                    strncpy(app->workspace_root, picked, sizeof(app->workspace_root) - 1);
                    app->cur_rel_dir[0] = '\0';
                    pr_ipc_set_workspace(&app->ipc, app->workspace_root);
                    pr_app_refresh_dir(app);
                    pr_app_refresh_notes(app);
                }
                break;
            }
            case 1: pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir, app->kernels_metallib, app->tekken_path, app->profile_path); break;
            case 2: pr_ipc_connect(&app->ipc); break;
            case 3: pr_ipc_compact(&app->ipc); break;
            case 4: pr_ipc_set_read_only(&app->ipc, !app->ipc.tools.read_only_mode); break;
            case 5: pr_ipc_set_tools_enabled(&app->ipc, !app->ipc.tools_enabled); break;
            case 6: app->hide_left = !app->hide_left; break;
            case 7: app->hide_right = !app->hide_right; break;
            case 8: app_build_default_panels(app); break;
            case 9: pr_ipc_request_history(&app->ipc); break;
            case 10: pr_ipc_reset(&app->ipc); break;
            case 11: pr_ipc_checkpoint(&app->ipc, "/tmp/pr_app_session.prckpt"); break;
            case 12: pr_ipc_set_effort(&app->ipc, "low"); break;
            case 13: pr_ipc_set_effort(&app->ipc, "high"); break;
            case 14: pr_ipc_set_effort(&app->ipc, "max"); break;
            case 15: app->show_think = !app->show_think; break;
            default: break;
        }
    }
}

/* ---------- Frame Callback ---------- */

void pr_app_frame(PrPlatform *plat, void *userdata, float dt) {
    PrApp *app = (PrApp *)userdata;
    PrUi *ui = &app->ui;

    pr_ui_begin_frame(ui, dt);

    /* Global hotkeys (Cmd+K palette, Cmd+O folder, Cmd+B/I sidebars, Cmd+1..4 tabs, Cmd+L composer, Esc cancel) */
    for (size_t i = 0; i < ui->n_events; i++) {
        PrEvent *e = &ui->events[i];
        if (e->kind == PR_EV_KEY_DOWN) {
            if (e->key == PR_KEY_K && (e->mods & PR_MOD_CMD)) {
                app->palette_open = !app->palette_open;
                if (app->palette_open) {
                    pr_text_edit_clear(&app->palette_input);
                    app->palette_sel = 0;
                    ui->focus_key = pr_ui_hash("palette_edit");
                }
            } else if (e->key == PR_KEY_O && (e->mods & PR_MOD_CMD)) {
                char picked[512];
                if (pr_plat_pick_folder(picked, sizeof(picked))) {
                    strncpy(app->workspace_root, picked, sizeof(app->workspace_root) - 1);
                    app->cur_rel_dir[0] = '\0';
                    pr_ipc_set_workspace(&app->ipc, app->workspace_root);
                    pr_app_refresh_dir(app);
                    pr_app_refresh_notes(app);
                }
            } else if (e->key == PR_KEY_B && (e->mods & PR_MOD_CMD)) {
                app->hide_left = !app->hide_left;
            } else if (e->key == PR_KEY_I && (e->mods & PR_MOD_CMD)) {
                app->hide_right = !app->hide_right;
            } else if (e->key == PR_KEY_L && (e->mods & PR_MOD_CMD)) {
                app->palette_open = false;
                app_focus_view(app, VIEW_CONVERSATION);
                ui->focus_key = pr_ui_hash("composer_edit");
            } else if (e->key == PR_KEY_1 && (e->mods & PR_MOD_CMD)) {
                app_focus_view(app, VIEW_CONVERSATION);
            } else if (e->key == PR_KEY_2 && (e->mods & PR_MOD_CMD)) {
                app_focus_view(app, VIEW_FILE_VIEWER);
            } else if (e->key == PR_KEY_3 && (e->mods & PR_MOD_CMD)) {
                app_focus_view(app, VIEW_FILES);
            } else if (e->key == PR_KEY_4 && (e->mods & PR_MOD_CMD)) {
                app_focus_view(app, VIEW_NOTES);
            } else if (e->key == PR_KEY_ESCAPE) {
                if (app->palette_open) {
                    app->palette_open = false;
                    ui->focus_key = pr_ui_hash("composer_edit");
                } else {
                    pr_ipc_cancel(&app->ipc);
                }
            }
        }
    }

    PrRect vp = ui->viewport;
    PrRect top_r = pr_rect(vp.x0, vp.y0, vp.x1, vp.y0 + 38.0f);
    PrRect body_r = pr_rect(vp.x0, vp.y0 + 38.0f, vp.x1, vp.y1);

    /* RAD modal occlusion: when Cmd+K palette is open, blacklist background layer pointer events! */
    if (app->palette_open) {
        pr_ui_set_blacklist(ui, vp);
    }

    draw_top_bar(app, top_r, vp);
    /* Pick active subtree cleanly when left/right sidebars are toggled via Cmd+B / Cmd+I */
    bool standard_layout = (app->root_panel && app->root_panel->split_axis == PR_SPLIT_X &&
                            app->root_panel->child[0] == app->left_panel &&
                            app->root_panel->child[1] && app->root_panel->child[1]->child[0] == app->center_panel);
    PrPanel *active_root = app->root_panel;
    if (standard_layout && app->hide_left && app->hide_right) {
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
    if (!app->palette_open && pr_panel_handle_tab_drag(ui, &app->root_panel, vp)) {
        app->center_panel = pr_panel_find_view(app->root_panel, VIEW_CONVERSATION, NULL);
        app->left_panel   = pr_panel_find_view(app->root_panel, VIEW_FILES, NULL);
    }

    if (app->palette_open) {
        pr_ui_set_blacklist(ui, pr_rect(0.0f, 0.0f, 0.0f, 0.0f));
        draw_command_palette(app);
    }

    pr_ui_end_frame(ui);

    app->frame_count++;
    if (app->auto_prompt[0] && !app->auto_prompt_sent && app->frame_count >= 2) {
        pthread_mutex_lock(&app->ipc.mu);
        PrConnState st = app->ipc.state;
        pthread_mutex_unlock(&app->ipc.mu);
        if (st == PR_CONN_READY) {
            app->auto_prompt_sent = true;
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
            strncpy(smsg, app->ipc.status_msg, sizeof(smsg));
            pthread_mutex_unlock(&app->ipc.mu);
            if (!app->auto_prompt_sent || busy) {
                pr_plat_request_anim(plat);
            } else {
                fprintf(stderr, "[pr_app] auto-prompt OK (frames=%d, state=%d, pos=%u, turns=%d, msg=%s)\n",
                        app->frame_count, (int)st, pos, nt, smsg);
                exit((st == PR_CONN_READY && pos > 0) ? 0 : 1);
            }
        } else if (app->frame_count < 3) {
            pr_plat_request_anim(plat);
        } else {
            fprintf(stderr, "[pr_app] smoke render OK (%d frames, %.0fx%.0f @ %.1fx DPI)\n",
                    app->frame_count, vp.x1, vp.y1, pr_plat_dpi_scale(plat));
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

    if (cfg && cfg->workspace_root && cfg->workspace_root[0]) {
        strncpy(app->workspace_root, cfg->workspace_root, sizeof(app->workspace_root) - 1);
    } else if (!getcwd(app->workspace_root, sizeof(app->workspace_root))) {
        strncpy(app->workspace_root, ".", sizeof(app->workspace_root) - 1);
    }

    if (cfg && cfg->auto_prompt && cfg->auto_prompt[0]) {
        strncpy(app->auto_prompt, cfg->auto_prompt, sizeof(app->auto_prompt) - 1);
    }
    app->smoke_exit = cfg ? cfg->smoke_exit : false;

    pr_ui_init(&app->ui, app->plat);
    app->ui.focus_key = pr_ui_hash("composer_edit");
    app->show_think = true;
    pr_text_edit_init(&app->composer, 4096);
    pr_text_edit_init(&app->palette_input, 256);

    const char *sock = (cfg && cfg->sock_path && cfg->sock_path[0]) ? cfg->sock_path : "/tmp/poisson-rouge.sock";
    pr_ipc_init(&app->ipc, app->plat, sock, app->workspace_root);
    if (cfg && cfg->read_only) pr_ipc_set_read_only(&app->ipc, true);
    if (cfg && cfg->no_tools)  pr_ipc_set_tools_enabled(&app->ipc, false);
    if (cfg && cfg->max_tokens_override > 0) app->ipc.max_tokens = cfg->max_tokens_override;

    if (cfg && cfg->auto_spawn) {
        pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir,
                                 app->kernels_metallib, app->tekken_path, app->profile_path);
    } else if (cfg && cfg->auto_connect) {
        (void)pr_ipc_connect(&app->ipc);
    }

    /* Build default RAD-style 3-column dockable binary-split Panel Tree */
    app_build_default_panels(app);

    pr_app_refresh_dir(app);
    pr_app_refresh_notes(app);
}

void pr_app_destroy(PrApp *app) {
    if (!app) return;
    pr_ipc_destroy(&app->ipc);
    pr_panel_free(app->root_panel);
    pr_text_edit_free(&app->composer);
    pr_text_edit_free(&app->palette_input);
    pr_str_free(&app->viewer_text);
}
