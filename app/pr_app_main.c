// Poisson Rouge — Native macOS RAD-Debugger-Style App (C11 + Metal + CoreText)
// Dockable binary-split X-ray panels over the stateful `poisson_rouge` daemon.

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "pr_ipc.h"
#include "pr_platform.h"
#include "pr_ui.h"

typedef enum {
    VIEW_FILES = 0,
    VIEW_NOTES,
    VIEW_CONVERSATION,
    VIEW_FILE_VIEWER,
    VIEW_TELEMETRY,
    VIEW_KV_INSPECTOR,
    VIEW_COUNT
} PrViewId;

static const char *VIEW_LABELS[VIEW_COUNT] = {
    "Files",
    "Notes",
    "Conversation",
    "File Viewer",
    "Telemetry",
    "KV & Context",
};

#define MAX_DIR_ENTRIES 256

typedef struct {
    char   name[192];
    bool   is_dir;
    size_t size;
} DirEntry;

typedef struct {
    PrPlatform *plat;
    PrUi        ui;
    PrIpc       ipc;
    PrPanel    *root_panel;
    PrPanel    *center_panel;

    /* Workspace & File Viewer */
    char        workspace_root[512];
    char        cur_rel_dir[512];
    DirEntry    entries[MAX_DIR_ENTRIES];
    int         n_entries;
    char        viewer_title[256];
    PrStr       viewer_text;

    /* Persistent notes viewer */
    char        notes_dir[512];
    DirEntry    notes[64];
    int         n_notes;

    /* Composer & options */
    PrTextEdit  composer;
    bool        show_think;
    bool        palette_open;
    PrTextEdit  palette_input;
    int         palette_sel;
    bool        smoke_exit;
    int         frame_count;

    /* Engine spawn paths */
    char        engine_bin[256];
    char        model_dir[256];
    char        kernels_metallib[256];
    char        tekken_path[256];
    char        profile_path[256];
} PrApp;

/* ---------- Workspace Directory Scanning ---------- */

static int cmp_dir_entries(const void *a, const void *b) {
    const DirEntry *ea = (const DirEntry *)a;
    const DirEntry *eb = (const DirEntry *)b;
    if (ea->is_dir != eb->is_dir) return ea->is_dir ? -1 : 1;
    return strcasecmp(ea->name, eb->name);
}

static void app_refresh_dir(PrApp *app) {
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
    while ((de = readdir(d)) != NULL && app->n_entries < MAX_DIR_ENTRIES) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (strcmp(de->d_name, ".DS_Store") == 0 || strcmp(de->d_name, ".git") == 0) continue;
        char ep[1280];
        snprintf(ep, sizeof(ep), "%s/%s", full, de->d_name);
        struct stat st;
        if (stat(ep, &st) != 0) continue;
        DirEntry *e = &app->entries[app->n_entries++];
        strncpy(e->name, de->d_name, sizeof(e->name) - 1);
        e->name[sizeof(e->name) - 1] = '\0';
        e->is_dir = S_ISDIR(st.st_mode);
        e->size = (size_t)st.st_size;
    }
    closedir(d);
    if (app->n_entries > 1) {
        qsort(app->entries, (size_t)app->n_entries, sizeof(DirEntry), cmp_dir_entries);
    }
}

static void app_refresh_notes(PrApp *app) {
    app->n_notes = 0;
    /* Scan /tmp/pr_research/<hash>/notes/ if present */
    DIR *top = opendir("/tmp/pr_research");
    if (!top) return;
    struct dirent *sub = NULL;
    while ((sub = readdir(top)) != NULL && app->n_notes < 64) {
        if (sub->d_name[0] == '.') continue;
        char ndir[640];
        snprintf(ndir, sizeof(ndir), "/tmp/pr_research/%s/notes", sub->d_name);
        DIR *nd = opendir(ndir);
        if (!nd) continue;
        strncpy(app->notes_dir, ndir, sizeof(app->notes_dir) - 1);
        struct dirent *nf = NULL;
        while ((nf = readdir(nd)) != NULL && app->n_notes < 64) {
            if (nf->d_name[0] == '.') continue;
            char fp[800];
            snprintf(fp, sizeof(fp), "%s/%s", ndir, nf->d_name);
            struct stat st;
            if (stat(fp, &st) != 0 || !S_ISREG(st.st_mode)) continue;
            DirEntry *e = &app->notes[app->n_notes++];
            strncpy(e->name, nf->d_name, sizeof(e->name) - 1);
            e->is_dir = false;
            e->size = (size_t)st.st_size;
        }
        closedir(nd);
    }
    closedir(top);
}

static void app_open_file_in_viewer(PrApp *app, const char *abs_path, const char *display_title) {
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

    /* Add crisp line numbers */
    pr_str_clear(&app->viewer_text);
    int lno = 1;
    size_t i = 0;
    while (i < got) {
        size_t nl = i;
        while (nl < got && raw[nl] != '\n') nl++;
        char hdr[16];
        int hn = snprintf(hdr, sizeof(hdr), "%4d  ", lno++);
        pr_str_append(&app->viewer_text, hdr, (size_t)hn);
        pr_str_append(&app->viewer_text, raw + i, nl - i);
        pr_str_append(&app->viewer_text, "\n", 1);
        i = (nl < got) ? (nl + 1) : got;
    }
    free(raw);
    strncpy(app->viewer_title, display_title, sizeof(app->viewer_title) - 1);
    if (app->center_panel) app->center_panel->active_tab = 1; /* Switch to File Viewer tab */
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
            app_refresh_dir(app);
        }
    }
    if (pr_ui_button(ui, pr_ui_hash("btn_refresh_dir"), pr_rect(hdr.x0 + 112.0f, hdr.y0, hdr.x0 + 178.0f, hdr.y1), clip, "Refresh", false)) {
        app_refresh_dir(app);
        app_refresh_notes(app);
    }

    /* Current path breadcrumb */
    const char *base = strrchr(app->workspace_root, '/');
    base = base ? (base + 1) : app->workspace_root;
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
        uint64_t k = pr_ui_hash("dir_parent");
        bool hov = pr_rect_contains(pr_rect_intersect(rr, sc.clip), ui->mouse);
        if (hov) {
            pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
            pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 3.0f, 0.0f, 0.5f);
            if (ui->mouse_pressed) ui->active_key = k;
            if (ui->mouse_released && ui->active_key == k) {
                char *sl = strrchr(app->cur_rel_dir, '/');
                if (sl) *sl = '\0';
                else app->cur_rel_dir[0] = '\0';
                app_refresh_dir(app);
            }
        }
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 3.0f}, ui->theme.amber, sc.clip, "../", 3);
        y += row_h;
    }

    for (int i = 0; i < app->n_entries; i++) {
        DirEntry *e = &app->entries[i];
        PrRect rr = pr_rect(list_r.x0 + 4.0f, y, list_r.x1 - 8.0f, y + row_h);
        if (rr.y1 >= sc.clip.y0 && rr.y0 <= sc.clip.y1) {
            uint64_t k = pr_ui_hash("fentry") ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
            bool hov = pr_rect_contains(pr_rect_intersect(rr, sc.clip), ui->mouse);
            if (hov) {
                pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 3.0f, 0.0f, 0.5f);
                if (ui->mouse_pressed) ui->active_key = k;
                if (ui->mouse_released && ui->active_key == k) {
                    if (e->is_dir) {
                        if (app->cur_rel_dir[0]) {
                            size_t l = strlen(app->cur_rel_dir);
                            snprintf(app->cur_rel_dir + l, sizeof(app->cur_rel_dir) - l, "/%s", e->name);
                        } else {
                            strncpy(app->cur_rel_dir, e->name, sizeof(app->cur_rel_dir) - 1);
                        }
                        app_refresh_dir(app);
                    } else {
                        char abs_p[1280], title[512];
                        if (app->cur_rel_dir[0]) {
                            snprintf(abs_p, sizeof(abs_p), "%s/%s/%s", app->workspace_root, app->cur_rel_dir, e->name);
                            snprintf(title, sizeof(title), "%s/%s", app->cur_rel_dir, e->name);
                        } else {
                            snprintf(abs_p, sizeof(abs_p), "%s/%s", app->workspace_root, e->name);
                            snprintf(title, sizeof(title), "%s", e->name);
                        }
                        app_open_file_in_viewer(app, abs_p, title);
                    }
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
            DirEntry *e = &app->notes[i];
            PrRect rr = pr_rect(list_r.x0 + 6.0f, y, list_r.x1 - 8.0f, y + 26.0f);
            uint64_t k = pr_ui_hash("note_row") ^ ((uint64_t)(i + 1) * 0x517CC1B727220A95ULL);
            bool hov = pr_rect_contains(pr_rect_intersect(rr, sc.clip), ui->mouse);
            if (hov) {
                pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                pr_plat_push_rect(ui->plat, rr, ui->theme.bg_hover, sc.clip, 4.0f, 0.0f, 0.5f);
                if (ui->mouse_pressed) ui->active_key = k;
                if (ui->mouse_released && ui->active_key == k) {
                    char fp[800];
                    snprintf(fp, sizeof(fp), "%s/%s", app->notes_dir, e->name);
                    app_open_file_in_viewer(app, fp, e->name);
                }
            }
            pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 12.0f, (PrVec2){rr.x0 + 8.0f, rr.y0 + 5.0f}, ui->theme.green, sc.clip, e->name, strlen(e->name));
            y += 28.0f;
        }
    }
    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - list_r.y0 + 12.0f);
}

static void draw_view_conversation(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    float composer_h = 84.0f;
    PrRect log_r = pr_rect(r.x0, r.y0, r.x1, r.y1 - composer_h - 1.0f);
    PrRect comp_bar = pr_rect(r.x0, r.y1 - composer_h, r.x1, r.y1);

    /* Scrollable message stream */
    pthread_mutex_lock(&app->ipc.mu);
    bool is_streaming = (app->ipc.state == PR_CONN_STREAMING || app->ipc.state == PR_CONN_PREFILLING);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_chat"), log_r, clip, is_streaming);

    float pad = 14.0f;
    float max_w = pr_rect_w(log_r) - 2.0f * pad - 12.0f;
    float y = log_r.y0 + 12.0f - sc.scroll_y;

    if (app->ipc.n_turns == 0) {
        const char *welcome =
            "POISSON ROUGE — Native Metal RAD-Style Local Workbench\n\n"
            "  • Engine: 95.2B NemoChonk-Nano (40 GDN + 8 SparseMQA, hybrid ngram+MTP)\n"
            "  • Press Cmd+K for Command Palette  |  Esc to cancel generation\n"
            "  • Click [Spawn 95B] or [Connect] in the top bar, then type below.\n"
            "  • Drag any panel divider to resize; click files on the left to inspect.";
        pr_ui_draw_wrapped(ui, PR_FONT_MONO, 12.5f, (PrVec2){log_r.x0 + pad, y + 6.0f}, max_w,
                           ui->theme.text_muted, sc.clip, welcome, strlen(welcome));
        y += 140.0f;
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
        } else {
            /* Optional [THINK] block */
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
            /* Assistant answer */
            if (t->text.len > 0) {
                float ah = pr_ui_draw_wrapped(ui, PR_FONT_MONO, 13.0f, (PrVec2){log_r.x0 + pad + 4.0f, y},
                                              max_w - 8.0f, ui->theme.text, sc.clip, t->text.data, t->text.len);
                y += ah + 6.0f;
            } else if (is_streaming && i == app->ipc.n_turns - 1) {
                const char *st_s = (app->ipc.state == PR_CONN_PREFILLING) ? "Prefilling..." : "Thinking...";
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 12.0f, (PrVec2){log_r.x0 + pad + 4.0f, y},
                                  ui->theme.accent, sc.clip, st_s, strlen(st_s));
                y += 22.0f;
            }
            /* Turn footer telemetry */
            if (t->tok_s > 0.0f) {
                char ft[160];
                snprintf(ft, sizeof(ft), "%ut @ %.1f tok/s | prefill %.0fms | spec %u/%u | hit %.0f%% | kv [%u..%u]",
                         t->generated, t->tok_s, t->prefill_ms, t->spec_acc, t->spec_prop,
                         t->hit_pct, t->kv_start, t->kv_end);
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){log_r.x0 + pad + 4.0f, y},
                                  ui->theme.text_dim, sc.clip, ft, strlen(ft));
                y += 20.0f;
            }
            y += 8.0f;
        }
    }
    pthread_mutex_unlock(&app->ipc.mu);

    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - log_r.y0 + 18.0f);

    /* Bottom Prompt Composer */
    pr_plat_push_rect(ui->plat, comp_bar, ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(comp_bar.x0, comp_bar.y0, comp_bar.x1, comp_bar.y0 + 1.0f), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    float btn_w = 78.0f;
    PrRect ed_r = pr_rect(comp_bar.x0 + 10.0f, comp_bar.y0 + 10.0f, comp_bar.x1 - btn_w - 18.0f, comp_bar.y1 - 10.0f);
    PrRect send_r = pr_rect(comp_bar.x1 - btn_w - 10.0f, comp_bar.y0 + 10.0f, comp_bar.x1 - 10.0f, comp_bar.y0 + 42.0f);

    bool submitted = pr_ui_text_edit(ui, pr_ui_hash("composer_edit"), ed_r, clip, &app->composer,
                                     "Ask Nano... (Enter to send, Shift+Enter newline, Cmd+K palette)", true);
    bool send_clicked = pr_ui_button(ui, pr_ui_hash("btn_send"), send_r, clip, is_streaming ? "Stop" : "Send", true);

    if (send_clicked && is_streaming) {
        pr_ipc_cancel(&app->ipc);
    } else if ((submitted || send_clicked) && !is_streaming && app->composer.len > 0) {
        pr_ipc_send_user_message(&app->ipc, app->composer.buf);
        pr_text_edit_clear(&app->composer);
    }
}

static void draw_view_file_viewer(PrApp *app, PrRect r, PrRect clip) {
    PrUi *ui = &app->ui;
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y0, r.x1, r.y0 + 26.0f), ui->theme.bg_input, clip, 0.0f, 0.0f, 0.5f);
    const char *ttl = app->viewer_title[0] ? app->viewer_title : "(Click any file in Files or Notes to inspect)";
    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){r.x0 + 10.0f, r.y0 + 5.0f}, ui->theme.blue, clip, ttl, strlen(ttl));

    PrRect body = pr_rect(r.x0, r.y0 + 26.0f, r.x1, r.y1);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, pr_ui_hash("scroll_viewer"), body, clip, false);
    float h = 0.0f;
    if (app->viewer_text.len > 0) {
        h = pr_ui_draw_wrapped(ui, PR_FONT_MONO, 11.5f, (PrVec2){body.x0 + 8.0f, body.y0 + 8.0f - sc.scroll_y},
                               pr_rect_w(body) - 22.0f, ui->theme.text, sc.clip, app->viewer_text.data, app->viewer_text.len);
    }
    pr_ui_scroll_end(ui, &sc, h + 24.0f);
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

    /* 3. Compact metric rows */
    char row_l[64], row_v[64];
    float row_h = 22.0f;
    const char *labels[4] = { "Prefill Rate", "MTP + Ngram Spec", "Tier-2 Cache", "RAM / OS Pressure" };
    char vals[4][64];
    snprintf(vals[0], sizeof(vals[0]), "%.0f tok/s", pre_ts);
    snprintf(vals[1], sizeof(vals[1]), "%u / %u (%.0f%%)", sp_a, sp_p, sp_p ? (100.0f * sp_a / sp_p) : 0.0f);
    snprintf(vals[2], sizeof(vals[2]), "%u / %u chunks", ch, ch_max);
    snprintf(vals[3], sizeof(vals[3]), "%.0f MiB  (p=%d)", phys, press);
    (void)row_l; (void)row_v;

    PrColor vcols[4] = {
        ui->theme.blue,
        ui->theme.purple,
        ui->theme.text,
        (press <= 1) ? ui->theme.green : ((press == 2) ? ui->theme.amber : ui->theme.red),
    };

    for (int i = 0; i < 4; i++) {
        PrRect rr = pr_rect(r.x0 + pad, y, r.x1 - pad, y + row_h);
        if (i % 2 == 0) pr_plat_push_rect(ui->plat, rr, pr_rgba(0xFFFFFF, 0.025f), clip, 3.0f, 0.0f, 0.5f);
        pr_plat_draw_text(ui->plat, PR_FONT_UI, 11.5f, (PrVec2){rr.x0 + 6.0f, rr.y0 + 3.0f}, ui->theme.text_muted, clip, labels[i], strlen(labels[i]));
        float vw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, vals[i], strlen(vals[i]));
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){rr.x1 - vw - 6.0f, rr.y0 + 3.0f}, vcols[i], clip, vals[i], strlen(vals[i]));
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
    bool gc_on = app->ipc.gc_think;
    pthread_mutex_unlock(&app->ipc.mu);

    char hdr[96];
    snprintf(hdr, sizeof(hdr), "LIVE KV WINDOW  %u / %u (%.1f%%)", pos, mseq, 100.0f * (float)pos / (float)mseq);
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

    char leg[128];
    snprintf(leg, sizeof(leg), "SYS:%u  TURNS:%.0f  THINK:%u  GC:-%u", sys_t, conv_t, th_act, th_gc);
    pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){r.x0 + pad, y}, ui->theme.text_muted, clip, leg, strlen(leg));
    y += 22.0f;

    /* Action buttons row */
    float bw = (w - 12.0f) / 3.0f;
    if (pr_ui_button(ui, pr_ui_hash("kv_dump"), pr_rect(r.x0 + pad, y, r.x0 + pad + bw, y + 24.0f), clip, "Dump KV", false)) {
        pr_ipc_request_history(&app->ipc);
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_ckpt"), pr_rect(r.x0 + pad + bw + 6.0f, y, r.x0 + pad + 2.0f * bw + 6.0f, y + 24.0f), clip, "Checkpoint", false)) {
        pr_ipc_checkpoint(&app->ipc, "/tmp/pr_app_session.prckpt");
    }
    if (pr_ui_button(ui, pr_ui_hash("kv_reset"), pr_rect(r.x0 + pad + 2.0f * (bw + 6.0f), y, r.x1 - pad, y + 24.0f), clip, "Reset", false)) {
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
    p->active_tab = pr_ui_tab_bar(ui, p->id ^ 0x11223344ULL, tab_r, clip, labels, p->n_tabs, p->active_tab, is_center);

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
    pthread_mutex_unlock(&app->ipc.mu);

    const char *pill_txt = "OFFLINE";
    PrColor pbg = pr_rgba(0x636C79, 0.22f), pfg = ui->theme.text_muted;
    if (st == PR_CONN_READY)      { pill_txt = "READY";     pbg = pr_rgba(0x4EC9B0, 0.20f); pfg = ui->theme.green; }
    if (st == PR_CONN_SPAWNING)   { pill_txt = "LOADING";   pbg = pr_rgba(0xE5C07B, 0.22f); pfg = ui->theme.amber; }
    if (st == PR_CONN_PREFILLING) { pill_txt = "PREFILL";   pbg = pr_rgba(0x58A6FF, 0.22f); pfg = ui->theme.blue; }
    if (st == PR_CONN_STREAMING)  { pill_txt = "STREAMING"; pbg = pr_rgba(0xE06C50, 0.25f); pfg = ui->theme.accent; }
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
    } else if (st == PR_CONN_STREAMING || st == PR_CONN_PREFILLING) {
        if (pr_ui_button(ui, pr_ui_hash("top_cancel"), pr_rect(x, cy - 1.0f, x + 84.0f, cy + 21.0f), clip, "Stop (Esc)", true)) {
            pr_ipc_cancel(&app->ipc);
        }
        x += 92.0f;
    }

    /* Status message */
    float right_reserve = 280.0f;
    if (r.x1 - right_reserve > x + 40.0f) {
        PrRect sclip = pr_rect_intersect(pr_rect(x, r.y0, r.x1 - right_reserve, r.y1), clip);
        pr_plat_draw_text(ui->plat, PR_FONT_MONO, 11.0f, (PrVec2){x, cy + 3.0f}, ui->theme.text_muted, sclip, smsg, strlen(smsg));
    }

    /* Right side: Effort selector + Cmd+K palette button */
    float rx = r.x1 - 12.0f;
    if (pr_ui_button(ui, pr_ui_hash("top_palette"), pr_rect(rx - 96.0f, cy - 1.0f, rx, cy + 21.0f), clip, "Cmd+K Menu", false)) {
        app->palette_open = !app->palette_open;
        if (app->palette_open) {
            pr_text_edit_clear(&app->palette_input);
            app->palette_sel = 0;
            ui->focus_key = pr_ui_hash("palette_edit");
        }
    }
    rx -= 106.0f;

    const char *effs[3] = { "max", "high", "low" };
    for (int i = 0; i < 3; i++) {
        float bw = 44.0f;
        bool act = (strcmp(eff, effs[i]) == 0);
        uint64_t ek = pr_ui_hash("eff_btn") ^ (uint64_t)(i + 1) * 1315423911ULL;
        if (pr_ui_button(ui, ek, pr_rect(rx - bw, cy - 1.0f, rx, cy + 21.0f), clip, effs[i], act)) {
            pr_ipc_set_effort(&app->ipc, effs[i]);
        }
        rx -= (bw + 4.0f);
    }
}

static void draw_command_palette(PrApp *app) {
    PrUi *ui = &app->ui;
    PrRect vp = ui->viewport;
    pr_plat_push_rect(ui->plat, vp, pr_rgba(0x000000, 0.55f), vp, 0.0f, 0.0f, 0.5f);

    float pw = 480.0f, ph = 330.0f;
    PrRect box = pr_rect(0.5f * (vp.x1 - pw), 96.0f, 0.5f * (vp.x1 + pw), 96.0f + ph);
    pr_plat_push_rect(ui->plat, box, ui->theme.bg_panel, vp, 8.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, box, ui->theme.accent, vp, 8.0f, 1.0f, 0.5f);

    static const char *CMDS[] = {
        "Open Workspace Folder...  (Cmd+O)",
        "Spawn 95.2B Local Engine",
        "Connect to Existing Daemon",
        "Dump Live KV History",
        "Reset KV Context",
        "Save Session Checkpoint (/tmp/pr_app_session.prckpt)",
        "Set Effort: low",
        "Set Effort: high",
        "Set Effort: max",
        "Toggle [THINK] Display",
    };
    const int n_cmds = (int)(sizeof(CMDS) / sizeof(CMDS[0]));

    PrRect in_r = pr_rect(box.x0 + 12.0f, box.y0 + 12.0f, box.x1 - 12.0f, box.y0 + 44.0f);
    bool enter = pr_ui_text_edit(ui, pr_ui_hash("palette_edit"), in_r, box, &app->palette_input, "Type a command...", false);

    /* Filter */
    int matched[16];
    int n_m = 0;
    for (int i = 0; i < n_cmds; i++) {
        if (app->palette_input.len == 0) {
            matched[n_m++] = i;
        } else {
            /* Simple case-insensitive substring match */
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
                    app_refresh_dir(app);
                }
                break;
            }
            case 1: pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir, app->kernels_metallib, app->tekken_path, app->profile_path); break;
            case 2: pr_ipc_connect(&app->ipc); break;
            case 3: pr_ipc_request_history(&app->ipc); break;
            case 4: pr_ipc_reset(&app->ipc); break;
            case 5: pr_ipc_checkpoint(&app->ipc, "/tmp/pr_app_session.prckpt"); break;
            case 6: pr_ipc_set_effort(&app->ipc, "low"); break;
            case 7: pr_ipc_set_effort(&app->ipc, "high"); break;
            case 8: pr_ipc_set_effort(&app->ipc, "max"); break;
            case 9: app->show_think = !app->show_think; break;
            default: break;
        }
    }
}

/* ---------- Frame Callback ---------- */

static void on_frame(PrPlatform *plat, void *userdata, float dt) {
    PrApp *app = (PrApp *)userdata;
    PrUi *ui = &app->ui;

    pr_ui_begin_frame(ui, dt);

    /* Global hotkeys (Cmd+K palette, Cmd+O folder, Esc cancel/close palette) */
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
                    app_refresh_dir(app);
                }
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

    draw_top_bar(app, top_r, vp);
    pr_panel_layout(ui, app->root_panel, body_r, vp);
    render_panel_tree(app, app->root_panel, vp);

    if (app->palette_open) {
        draw_command_palette(app);
    }

    pr_ui_end_frame(ui);

    app->frame_count++;
    if (app->smoke_exit) {
        if (app->frame_count < 3) {
            pr_plat_request_anim(plat);
        } else {
            fprintf(stderr, "[pr_app] smoke render OK (%d frames, %.0fx%.0f @ %.1fx DPI)\n",
                    app->frame_count, vp.x1, vp.y1, pr_plat_dpi_scale(plat));
            exit(0);
        }
    }
}

int main(int argc, char **argv) {
    PrApp *app = calloc(1, sizeof(*app));
    if (!app) return 1;

    const char *sock_path = "/tmp/poisson-rouge.sock";
    bool auto_spawn = false;
    strncpy(app->engine_bin, "build/poisson_rouge", sizeof(app->engine_bin) - 1);
    strncpy(app->model_dir, "weights/repacked-fp4-trunk", sizeof(app->model_dir) - 1);
    strncpy(app->kernels_metallib, "build/nemochonk_kernels.metallib", sizeof(app->kernels_metallib) - 1);
    strncpy(app->tekken_path, "weights/hf/tekken.json", sizeof(app->tekken_path) - 1);
    strncpy(app->profile_path, "weights/cache_profile.bin", sizeof(app->profile_path) - 1);
    if (!getcwd(app->workspace_root, sizeof(app->workspace_root))) {
        strncpy(app->workspace_root, ".", sizeof(app->workspace_root) - 1);
    }

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            strncpy(app->workspace_root, argv[++i], sizeof(app->workspace_root) - 1);
        } else if (strcmp(argv[i], "--sock") == 0 && i + 1 < argc) {
            sock_path = argv[++i];
        } else if (strcmp(argv[i], "--spawn") == 0) {
            auto_spawn = true;
        } else if (strcmp(argv[i], "--smoke-exit") == 0) {
            app->smoke_exit = true;
        }
    }

    PrWindowConfig wcfg = {
        .title = "Poisson Rouge — Local Workbench",
        .width = 1480,
        .height = 920,
        .metallib_path = "build/ui_rect.metallib",
    };
    app->plat = pr_plat_create(&wcfg);
    if (!app->plat) {
        free(app);
        return 1;
    }

    pr_ui_init(&app->ui, app->plat);
    app->ui.focus_key = pr_ui_hash("composer_edit");
    app->show_think = true;
    pr_text_edit_init(&app->composer, 4096);
    pr_text_edit_init(&app->palette_input, 256);

    pr_ipc_init(&app->ipc, app->plat, sock_path);
    if (auto_spawn) {
        pr_ipc_spawn_and_connect(&app->ipc, app->engine_bin, app->model_dir,
                                 app->kernels_metallib, app->tekken_path, app->profile_path);
    } else {
        (void)pr_ipc_connect(&app->ipc);
    }

    /* Build default RAD-style 3-column dockable binary-split Panel Tree */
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
    app->center_panel = center_p;

    app_refresh_dir(app);
    app_refresh_notes(app);

    pr_plat_run(app->plat, on_frame, app);

    pr_ipc_destroy(&app->ipc);
    pr_panel_free(app->root_panel);
    pr_text_edit_free(&app->composer);
    pr_text_edit_free(&app->palette_input);
    pr_str_free(&app->viewer_text);
    pr_plat_destroy(app->plat);
    free(app);
    return 0;
}
