// Poisson Rouge — Headless Offscreen Metal UI Scenario Inspector (AudioDigger-style)
// Runs the EXACT production PrApp + PrUi + Metal shader + CoreText atlas without opening a window,
// emitting paired Retina PNG + JSON layout/state snapshots and asserting geometry invariants.

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "pr_app.h"
#include "pr_tools.h"

static void write_snapshot_json(const PrApp *app, const PrUiObs *obs,
                                const char *scenario, const char *png_name,
                                int width, int height, float scale,
                                const char *json_path) {
    PrBuf j = {0};
    pr_buf_puts(&j, "{\n");
    pr_buf_printf(&j, "  \"scenario\": \"%s\",\n", scenario);
    pr_buf_printf(&j, "  \"image\": \"%s\",\n", png_name);
    pr_buf_printf(&j, "  \"width\": %d,\n  \"height\": %d,\n  \"scale\": %.1f,\n", width, height, (double)scale);
    pr_buf_printf(&j, "  \"conn_state\": %d,\n", (int)app->ipc.state);
    pr_buf_printf(&j, "  \"pos\": %u,\n  \"max_seq\": %u,\n", app->ipc.pos, app->ipc.max_seq);
    pr_buf_printf(&j, "  \"n_turns\": %d,\n", app->ipc.n_turns);
    pr_buf_printf(&j, "  \"palette_open\": %s,\n", app->palette_open ? "true" : "false");
    char activity[256];
    pr_ipc_activity_locked(&app->ipc, activity, sizeof(activity));
    pr_buf_puts(&j, "  \"activity\": ");
    pr_buf_json_str(&j, activity, strlen(activity));
    pr_buf_puts(&j, ",\n  \"notice\": ");
    pr_buf_json_str(&j, app->ipc.notice, strlen(app->ipc.notice));
    pr_buf_puts(&j, ",\n  \"widgets\": [\n");

    for (int i = 0; i < obs->count; i++) {
        const PrUiObsItem *it = &obs->items[i];
        pr_buf_printf(&j, "    {\"kind\":\"%s\",\"label\":", it->kind);
        pr_buf_json_str(&j, it->label, strlen(it->label));
        pr_buf_printf(&j,
                      ",\"rect\":[%.1f,%.1f,%.1f,%.1f],\"visible\":[%.1f,%.1f,%.1f,%.1f],\"active\":%s}%s\n",
                      (double)it->rect.x0, (double)it->rect.y0, (double)it->rect.x1, (double)it->rect.y1,
                      (double)it->visible_rect.x0, (double)it->visible_rect.y0,
                      (double)it->visible_rect.x1, (double)it->visible_rect.y1,
                      it->active ? "true" : "false",
                      (i + 1 < obs->count) ? "," : "");
    }
    pr_buf_puts(&j, "  ]\n}\n");

    FILE *fp = fopen(json_path, "wb");
    if (fp) {
        fwrite(j.data, 1, j.len, fp);
        fclose(fp);
    }
    pr_buf_free(&j);
}

static bool rects_overlap(PrRect a, PrRect b) {
    float x0 = fmaxf(a.x0, b.x0);
    float y0 = fmaxf(a.y0, b.y0);
    float x1 = fminf(a.x1, b.x1);
    float y1 = fminf(a.y1, b.y1);
    return (x1 - x0) > 1.0f && (y1 - y0) > 1.0f;
}

static bool check_invariants(const char *scenario, const PrApp *app, const PrUiObs *obs) {
    bool ok = true;
    int panels = 0;
    for (int i = 0; i < obs->count; i++) {
        const PrUiObsItem *a = &obs->items[i];
        if (strcmp(a->kind, "panel") == 0) {
            panels++;
            if (pr_rect_w(a->rect) <= 20.0f || pr_rect_h(a->rect) <= 20.0f) {
                fprintf(stderr, "[inspect_ui] FAIL %s: degenerate panel rect [%.1f,%.1f,%.1f,%.1f]\n",
                        scenario, a->rect.x0, a->rect.y0, a->rect.x1, a->rect.y1);
                ok = false;
            }
        }
        if (strcmp(a->kind, "tab") == 0 && pr_rect_w(a->visible_rect) < pr_rect_w(a->rect) - 1.0f) {
            fprintf(stderr, "[inspect_ui] FAIL %s: tab '%s' is cut off\n", scenario, a->label);
            ok = false;
        }
        /* Header texts never overlap each other */
        for (int j = i + 1; strcmp(a->kind, "label") == 0 && j < obs->count; j++) {
            const PrUiObsItem *b = &obs->items[j];
            if (strcmp(b->kind, "label") == 0 && rects_overlap(a->rect, b->rect)) {
                fprintf(stderr, "[inspect_ui] FAIL %s: '%s' overlaps '%s'\n", scenario, a->label, b->label);
                ok = false;
            }
        }
        /* Check top-bar controls (y1 <= 40) never overlap each other */
        if ((strcmp(a->kind, "button") == 0 || strcmp(a->kind, "pill") == 0) && a->rect.y1 <= 40.0f) {
            for (int j = i + 1; j < obs->count; j++) {
                const PrUiObsItem *b = &obs->items[j];
                if ((strcmp(b->kind, "button") == 0 || strcmp(b->kind, "pill") == 0) && b->rect.y1 <= 40.0f) {
                    if (rects_overlap(a->rect, b->rect)) {
                        fprintf(stderr, "[inspect_ui] FAIL %s: top-bar overlap between '%s' [%.0f..%.0f] and '%s' [%.0f..%.0f]\n",
                                scenario, a->label, a->rect.x0, a->rect.x1, b->label, b->rect.x0, b->rect.x1);
                        ok = false;
                    }
                }
            }
        }
    }
    int min_panels = (app->zoomed || (app->hide_left && app->hide_right)) ? 1 : (app->hide_right ? 2 : 4);
    if (panels < min_panels) {
        fprintf(stderr, "[inspect_ui] FAIL %s: expected >=%d panels, got %d\n", scenario, min_panels, panels);
        ok = false;
    }
    return ok;
}

static PrTurn *add_turn(PrIpc *ipc) {
    if (!pr_turns_reserve(&ipc->turns, &ipc->cap_turns, ipc->n_turns + 1)) abort();
    return &ipc->turns[ipc->n_turns++];
}

static void populate_telemetry(PrIpc *ipc) {
    ipc->state = PR_CONN_READY;
    ipc->pos = 7420;
    ipc->max_seq = 32768;
    ipc->sys_tokens = 2890;
    ipc->active_think_tokens = 140;
    ipc->total_think_gc = 680;
    ipc->total_tool_gc = 4920;
    ipc->phys_mib = 18420.0f;
    ipc->os_pressure = 1;
    ipc->last_tok_s = 16.4f;
    ipc->last_prefill_tok_s = 392.0f;
    ipc->last_spec_acc = 28;
    ipc->last_spec_prop = 36;
    ipc->has_vision = true;

    static const float toks[] = { 12.1f, 13.4f, 14.8f, 15.2f, 15.9f, 16.1f, 15.7f, 16.4f, 16.8f, 16.4f };
    static const float hits[] = { 82.0f, 88.0f, 91.0f, 94.0f, 95.0f, 96.0f, 95.0f, 97.0f, 96.0f, 96.0f };
    ipc->n_spark_tok_s = ipc->n_spark_hit = 10;
    for (int i = 0; i < 10; i++) {
        ipc->spark_tok_s[i] = toks[i];
        ipc->spark_hit[i] = hits[i];
    }
}

static void populate_rich_conversation(PrIpc *ipc) {
    PrTurn *u = add_turn(ipc);
    memset(u, 0, sizeof(*u));
    u->role = PR_TURN_USER;
    pr_str_append(&u->text, "Check write_all_fd in src/server.c and fix EAGAIN disconnects on >8KB replies.", 78);

    PrTurn *a = add_turn(ipc);
    memset(a, 0, sizeof(*a));
    a->role = PR_TURN_ASSISTANT;
    a->think_toks = 92;
    a->generated = 184;
    a->tok_s = 16.4f;
    a->prefill_ms = 412.0f;
    a->hit_pct = 96.0f;
    a->spec_acc = 28;
    a->spec_prop = 36;
    a->tool_gc_evicted = 4920;
    a->think_gc_evicted = 140;
    a->kv_start = 2940;
    a->kv_end = 7420;
    a->cur_step = 2;
    a->active_think_idx = -1;
    pr_str_append(&a->think,
                  "Accepted AF_UNIX sockets use O_NONBLOCK. If write_all_fd returns false on EAGAIN, "
                  "client_send closes the socket whenever tokenize/history exceeds 8 KiB SO_SNDBUF.", 162);

    a->cap_tool_execs = 4;
    a->tool_execs = calloc(4, sizeof(PrToolExec));
    a->n_tool_execs = 2;

    PrToolExec *t0 = &a->tool_execs[0];
    snprintf(t0->name, sizeof(t0->name), "read_file");
    snprintf(t0->summary, sizeof(t0->summary), "src/server.c (L720-L760/2372)");
    snprintf(t0->jump_path, sizeof(t0->jump_path), "src/server.c");
    t0->jump_line = 720;
    t0->status = PR_TOOL_DONE;
    t0->elapsed_ms = 2.4;
    pr_str_append(&t0->args_preview, "{\"path\":\"src/server.c\",\"start_line\":720,\"end_line\":760}", 55);

    PrToolExec *t1 = &a->tool_execs[1];
    snprintf(t1->name, sizeof(t1->name), "edit_file");
    snprintf(t1->summary, sizeof(t1->summary), "edited src/server.c:722");
    snprintf(t1->jump_path, sizeof(t1->jump_path), "src/server.c");
    t1->jump_line = 722;
    t1->status = PR_TOOL_DONE;
    t1->is_diff = true;
    t1->expanded = true;
    t1->elapsed_ms = 4.1;
    pr_str_append(&t1->args_preview, "{\"path\":\"src/server.c\",\"old\":\"...\",\"new\":\"...\"}", 47);

    /* Chronological step-by-step Trace items for the dockable Trace panel */
    a->cap_trace = 8;
    a->trace = calloc(8, sizeof(PrTraceItem));
    a->n_trace = 4;
    a->trace[0].kind = PR_TRACE_THINK;
    a->trace[0].step = 1;
    a->trace[0].tokens = 54;
    a->trace[0].expanded = true;
    pr_str_append(&a->trace[0].text, "Need to inspect write_all_fd in src/server.c around line 720 for O_NONBLOCK EAGAIN handling.", 92);
    a->trace[1].kind = PR_TRACE_TOOL;
    a->trace[1].step = 1;
    a->trace[1].tool_idx = 0;
    a->trace[2].kind = PR_TRACE_THINK;
    a->trace[2].step = 2;
    a->trace[2].tokens = 38;
    a->trace[2].expanded = true;
    pr_str_append(&a->trace[2].text, "Confirmed: write_all_fd returns false on EAGAIN >8KB. Patching with poll(POLLOUT) retry.", 88);
    a->trace[3].kind = PR_TRACE_TOOL;
    a->trace[3].step = 2;
    a->trace[3].tool_idx = 1;
    const char *diff =
        "--- a/src/server.c\n"
        "+++ b/src/server.c\n"
        "@@ line 722 @@\n"
        "- } else {\n"
        "-     return false;\n"
        "+ } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {\n"
        "+     struct pollfd pfd = { .fd = fd, .events = POLLOUT };\n"
        "+     if (poll(&pfd, 1, 10000) > 0 && (pfd.revents & POLLOUT)) continue;\n"
        "+     return false;\n";
    pr_str_append(&t1->preview, diff, strlen(diff));

    const char *ans =
        "Fixed in src/server.c:722. write_all_fd() now polls POLLOUT on EAGAIN/EWOULDBLOCK instead of "
        "dropping the client, and accept_new_client() bumps SO_SNDBUF/SO_RCVBUF to 256 KiB.";
    pr_str_append(&a->text, ans, strlen(ans));
}

static bool find_widget_center(const PrUiObs *obs, const char *kind, const char *label, PrVec2 *out) {
    for (int i = 0; i < obs->count; i++) {
        if (strcmp(obs->items[i].kind, kind) == 0 && strcmp(obs->items[i].label, label) == 0) {
            out->x = 0.5f * (obs->items[i].rect.x0 + obs->items[i].rect.x1);
            out->y = 0.5f * (obs->items[i].rect.y0 + obs->items[i].rect.y1);
            return true;
        }
    }
    return false;
}

static void focus_panel_view(PrApp *app, int view_id) {
    int ti = 0;
    PrPanel *p = pr_panel_find_view(app->root_panel, view_id, &ti);
    if (p) p->active_tab = ti;
    if (view_id == VIEW_TELEMETRY || view_id == VIEW_TRACE || view_id == VIEW_KV_INSPECTOR) {
        app->hide_right = false;
    }
}

static void press(PrPlatform *plat, PrApp *app, PrKey key, uint32_t mods) {
    pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_KEY_DOWN, .key = key, .mods = mods });
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
}

static void type_letters(PrPlatform *plat, PrApp *app, const char *s) {
    for (; *s; s++) {
        PrEvent t = { .kind = PR_EV_TEXT };
        t.text[0] = *s;
        pr_plat_inject_event(plat, t);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
    }
}

static bool text_is(const PrApp *app, const char *step, const char *want) {
    if (app->editor.buf && strcmp(app->editor.buf, want) == 0) return true;
    fprintf(stderr, "[inspect_ui] FAIL undo, %s: got '%.120s', want '%s'\n", step, app->editor.buf ? app->editor.buf : "", want);
    return false;
}

static bool write_text(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fputs(text, f) >= 0;
    return fclose(f) == 0 && ok;
}

/* Keys go through the app's own frame, like the user's */
/* Quick Open finds files in big and deep folders and says when there are more; every memory is listed, sorted */
static bool check_long_lists(PrPlatform *plat, PrApp *app, PrUiObs *obs, const char *out_dir) {
    char p[1400];
    snprintf(p, sizeof(p), "%s", app->workspace_root);
    for (int i = 0; i < 10; i++) {
        strcat(p, "/deep");
        mkdir(p, 0755);
    }
    strcat(p, "/needle.md");
    bool ok = write_text(p, "");
    for (int i = 0; i < 2100; i++) {
        snprintf(p, sizeof(p), "%s/a/more_%04d.md", app->workspace_root, i);
        ok = write_text(p, "") && ok;
    }
    for (int i = 0; i < 70; i++) {
        snprintf(p, sizeof(p), "%s/fact_%02d.md", app->ipc.tools.memories_dir, i);
        ok = write_text(p, "x\n") && ok;
    }
    pr_app_refresh_memories(app);
    bool sorted = app->n_memories >= 70;
    for (int i = 1; i < app->n_memories; i++) sorted = sorted && strcasecmp(app->memories[i - 1].name, app->memories[i].name) < 0;
    if (!ok || !sorted) {
        fprintf(stderr, "[inspect_ui] FAIL big-folder: %d memories listed, want 70, sorted\n", app->n_memories);
        return false;
    }
    app->proj_index_dirty = true;
    pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_KEY_DOWN, .key = PR_KEY_P, .mods = PR_MOD_CMD });
    for (int i = 0; i < 2; i++) pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
    PrVec2 at;
    snprintf(p, sizeof(p), "%s/big-folder-quick-open.png", out_dir);
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, p);
    if (app->n_proj_files != 2801 || !find_widget_center(obs, "label", "2787 more, type to narrow", &at)) {
        fprintf(stderr, "[inspect_ui] FAIL big-folder: Quick Open has %d of 2801 files, or does not say there are more\n", app->n_proj_files);
        return false;
    }
    PrEvent tx = { .kind = PR_EV_TEXT };
    snprintf(tx.text, sizeof(tx.text), "needle");
    pr_plat_inject_event(plat, tx);
    for (int i = 0; i < 2; i++) pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
    if (!find_widget_center(obs, "picker_row", "deep/deep/deep/deep/deep/deep/deep/deep/deep/deep/needle.md", &at)) {
        fprintf(stderr, "[inspect_ui] FAIL big-folder: Quick Open does not find a file 10 folders deep\n");
        return false;
    }
    return true;
}

static bool check_undo(PrPlatform *plat, PrApp *app, const char *note) {
    const char *typed = "one two three four five six seven eight nine ten";
    char two_lines[128];
    snprintf(two_lines, sizeof(two_lines), "%s\nx", typed);
    app->ui.focus_key = pr_ui_hash("md_editor");
    bool ok = text_is(app, "before", "");
    type_letters(plat, app, typed);
    press(plat, app, PR_KEY_ENTER, 0);
    type_letters(plat, app, "x");
    ok = ok && text_is(app, "typed", two_lines);
    press(plat, app, PR_KEY_Z, PR_MOD_CMD);
    press(plat, app, PR_KEY_Z, PR_MOD_CMD);
    ok = ok && text_is(app, "undo line 2", typed);
    press(plat, app, PR_KEY_Z, PR_MOD_CMD);
    ok = ok && text_is(app, "undo line 1", "");
    press(plat, app, PR_KEY_Z, PR_MOD_CMD); /* nothing left */
    for (int i = 0; i < 4; i++) press(plat, app, PR_KEY_Z, PR_MOD_CMD | PR_MOD_SHIFT);
    ok = ok && text_is(app, "redo", two_lines);
    for (int i = 0; i < 60; i++) press(plat, app, PR_KEY_ENTER, 0);
    for (int i = 0; i < 60; i++) press(plat, app, PR_KEY_Z, PR_MOD_CMD);
    ok = ok && text_is(app, "60 steps back", two_lines);

    /* Nano changes the open note */
    ok = ok && pr_editor_save(&app->editor) && write_text(note, "by Nano");
    app->editor.last_stat_t = 0.0;
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
    ok = ok && text_is(app, "Nano's edit", "by Nano");
    press(plat, app, PR_KEY_Z, PR_MOD_CMD);
    ok = ok && text_is(app, "undo Nano's edit", two_lines);
    press(plat, app, PR_KEY_Z, PR_MOD_CMD | PR_MOD_SHIFT);
    ok = ok && text_is(app, "redo Nano's edit", "by Nano");
    return ok && pr_editor_save(&app->editor);
}

static const PrUiObsItem *find_obs(const PrUiObs *obs, const char *kind) {
    for (int i = 0; i < obs->count; i++) if (strcmp(obs->items[i].kind, kind) == 0) return &obs->items[i];
    return NULL;
}

/* The text in the top bar always starts at the same place, and a notice has its own */
static bool check_status(PrPlatform *plat, PrApp *app, const PrUiObs *obs) {
    static const struct { PrConnState st; bool busy; const char *want; } STEPS[] = {
        { PR_CONN_READY, false, "Ready · context 22% full" },
        { PR_CONN_PREFILLING, true, "Reading · 1,200 / 3,400 tokens" },
        { PR_CONN_STREAMING, true, "Writing · 16 tok/s" },
    };
    bool ok = true;
    float x0 = 0.0f;
    pr_ipc_notice(&app->ipc, "Error: failed to save the thread");
    for (int i = 0; i < 3; i++) {
        app->ipc.state = STEPS[i].st;
        app->ipc.agent_busy = STEPS[i].busy;
        app->ipc.tools.jobs[0].active = (i == 2);
        app->ipc.read_done = 1200;
        app->ipc.read_total = 3400;
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        const PrUiObsItem *st = find_obs(obs, "status"), *no = find_obs(obs, "notice");
        if (!st || strcmp(st->label, STEPS[i].want) != 0 || !no || strstr(no->label, "failed to save") == NULL) {
            fprintf(stderr, "[inspect_ui] FAIL status: '%s', want '%s'; notice '%s'\n", st ? st->label : "", STEPS[i].want, no ? no->label : "");
            return false;
        }
        if (i == 0) x0 = st->rect.x0;
        if (st->rect.x0 != x0) { fprintf(stderr, "[inspect_ui] FAIL status: the text moved\n"); ok = false; }
    }
    app->ipc.state = PR_CONN_READY;
    app->ipc.agent_busy = false;
    app->ipc.tools.jobs[0].active = false;
    /* A click closes the notice and does nothing below it; time does the same */
    const PrUiObsItem *no = find_obs(obs, "notice");
    PrEvent click = { .kind = PR_EV_MOUSE_DOWN, .button = 0, .clicks = 1,
                      .pos = { 0.5f * (no->rect.x0 + no->rect.x1), 0.5f * (no->rect.y0 + no->rect.y1) } };
    pr_plat_inject_event(plat, click);
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
    click.kind = PR_EV_MOUSE_UP;
    pr_plat_inject_event(plat, click);
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
    if (find_obs(obs, "notice")) { fprintf(stderr, "[inspect_ui] FAIL notice: still there after a click\n"); ok = false; }
    pr_ipc_notice(&app->ipc, "Old");
    app->ipc.notice_t -= 9.0;
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
    if (find_obs(obs, "notice")) { fprintf(stderr, "[inspect_ui] FAIL notice: still there after 9 seconds\n"); ok = false; }
    return ok;
}

static bool expect(bool cond, const char *what) {
    if (!cond) fprintf(stderr, "[inspect_ui] FAIL navigation: %s\n", what);
    return cond;
}

static int count_panels(const PrUiObs *obs) {
    int n = 0;
    for (int i = 0; i < obs->count; i++) n += strcmp(obs->items[i].kind, "panel") == 0;
    return n;
}

static void frames(PrPlatform *plat, PrApp *app, int n) {
    for (int i = 0; i < n; i++) pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
}

static void press_enter(PrPlatform *plat, PrApp *app) {
    app->ui.focus_key = pr_ui_hash("composer_edit");
    PrEvent key = { .kind = PR_EV_KEY_DOWN, .key = PR_KEY_ENTER };
    pr_plat_inject_event(plat, key);
    frames(plat, app, 2);
}

/* Enter while Nano works: the text waits, can be taken back, and comes back after Stop or if it can't be sent */
static bool check_waiting(PrPlatform *plat, PrApp *app, const PrUiObs *obs, const char *out_dir) {
    const char *text = "Skip the build folder, and sort the list by size.";
    pr_text_edit_insert(&app->composer, text, strlen(text));
    press_enter(plat, app);
    char shot[600];
    snprintf(shot, sizeof(shot), "%s/waiting-message-row.png", out_dir);
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, shot);
    PrEvent click = { .kind = PR_EV_MOUSE_DOWN, .button = 0, .clicks = 1 };
    if (app->composer.len != 0 || app->ipc.waiting.len != strlen(text) || !find_widget_center(obs, "button", "Take back", &click.pos)) {
        fprintf(stderr, "[inspect_ui] FAIL waiting-message: the text does not wait\n");
        return false;
    }
    pr_text_edit_insert(&app->composer, "more", 4);
    pr_plat_inject_event(plat, click);
    frames(plat, app, 1);
    click.kind = PR_EV_MOUSE_UP;
    pr_plat_inject_event(plat, click);
    frames(plat, app, 2);
    char want[200];
    snprintf(want, sizeof(want), "%s\n\nmore", text);
    bool ok = app->ipc.waiting.len == 0 && strcmp(app->composer.buf, want) == 0;
    if (!ok) fprintf(stderr, "[inspect_ui] FAIL waiting-message: taken back as '%s'\n", app->composer.buf);
    for (int stopped = 0; stopped < 2 && ok; stopped++) {
        press_enter(plat, app);
        ok = app->composer.len == 0 && app->ipc.waiting.len == strlen(want);
        app->ipc.waiting_give_back = stopped;
        app->ipc.agent_busy = false; /* there is no engine, so sending it fails */
        app->ipc.state = PR_CONN_READY;
        frames(plat, app, 2);
        ok = ok && app->ipc.waiting.len == 0 && strcmp(app->composer.buf, want) == 0;
        if (!ok) fprintf(stderr, "[inspect_ui] FAIL waiting-message: '%s' in the box when Nano is done\n", app->composer.buf);
        app->ipc.agent_busy = true;
    }
    app->ipc.agent_busy = false;
    return ok;
}

/* The size only changes with a click, and a size picked while Nano is busy stays picked */
static bool check_context_size(PrPlatform *plat, PrApp *app, const PrUiObs *obs) {
    app->ipc.sock_fd = open("/dev/null", O_RDWR); /* connected to an engine that runs with 64K */
    app->ipc.state = PR_CONN_STREAMING;
    app->ipc.agent_busy = true;
    app->ipc.max_seq = 65536;
    app->vault_cfg.context_size = 131072;
    app->ipc.notice[0] = '\0';
    frames(plat, app, 3);
    bool ok = app->vault_cfg.context_size == 131072 && !find_obs(obs, "notice");
    if (!ok) fprintf(stderr, "[inspect_ui] FAIL context size: saved again without a click\n");
    PrEvent click = { .kind = PR_EV_MOUSE_DOWN, .button = 0, .clicks = 1 };
    if (!find_widget_center(obs, "button", "32K", &click.pos)) return false;
    pr_plat_inject_event(plat, click);
    frames(plat, app, 1);
    click.kind = PR_EV_MOUSE_UP;
    pr_plat_inject_event(plat, click);
    frames(plat, app, 3);
    if (app->vault_cfg.context_size != 32768 || !find_obs(obs, "notice")) {
        fprintf(stderr, "[inspect_ui] FAIL context size: the click was not kept (%u)\n", app->vault_cfg.context_size);
        ok = false;
    }
    close(app->ipc.sock_fd);
    app->ipc.sock_fd = -1;
    app->ipc.state = PR_CONN_READY;
    app->ipc.agent_busy = false;
    return ok;
}

static void open_note(PrPlatform *plat, PrApp *app, const char *name) {
    char p[1200];
    snprintf(p, sizeof(p), "%s/%s", app->workspace_root, name);
    pr_app_open_file(app, p, name);
    frames(plat, app, 2);
}

static bool is_button(const PrUiObsItem *w) {
    return strcmp(w->kind, "button") == 0 || strcmp(w->kind, "pill") == 0;
}

/* Every view in small windows: no button over another one, no button text cut off */
static bool check_small_panels(PrPlatform *plat, PrApp *app, const PrUiObs *obs, const char *out_dir) {
    static const float SIZES[][2] = { { PR_MIN_WINDOW_W, PR_MIN_WINDOW_H }, { 960, 640 }, { 1200, 760 }, { 1200, 760 } };
    bool ok = true;
    for (int s = 0; s < 4; s++) {
        if (s == 3) { /* side panels dragged as narrow as they go */
            app->root_panel->split_pct = 0.14f;
            app->root_panel->child[1]->split_pct = 0.86f;
        }
        pr_plat_set_viewport(plat, SIZES[s][0], SIZES[s][1], 2.0f);
        for (int v = 0; v < VIEW_COUNT * 2; v++) {
            int view = v % VIEW_COUNT;
            app->hide_left = v >= VIEW_COUNT;
            app->hide_right = false;
            focus_panel_view(app, view);
            frames(plat, app, 2);
            char png[512];
            snprintf(png, sizeof(png), "%s/small-%d-%s%d.png", out_dir, s, app->hide_left ? "noleft-" : "", view);
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, png);
            for (int i = 0; i < obs->count; i++) {
                const PrUiObsItem *a = &obs->items[i];
                if (!is_button(a) || pr_rect_h(a->visible_rect) < 1.0f) continue;
                float text_w = pr_plat_measure_text(plat, PR_FONT_UI_BOLD, 10.5f, a->label, strlen(a->label));
                if (pr_rect_w(a->visible_rect) < text_w) {
                    fprintf(stderr, "[inspect_ui] FAIL small-panels %s: '%s' is cut off\n", png, a->label);
                    ok = false;
                }
                for (int j = i + 1; j < obs->count; j++) {
                    const PrUiObsItem *b = &obs->items[j];
                    if (!is_button(b) || !rects_overlap(a->visible_rect, b->visible_rect)) continue;
                    fprintf(stderr, "[inspect_ui] FAIL small-panels %s: '%s' is over '%s'\n", png, b->label, a->label);
                    ok = false;
                }
            }
        }
    }
    return ok;
}

/* Shortcuts, back and forward, zoom, and what is still there after a restart */
static bool check_navigation(PrPlatform *plat, PrApp *app, const PrUiObs *obs, const char *ws) {
    const uint32_t go = PR_MOD_CMD | PR_MOD_ALT;
    const uint64_t scroll_key = pr_ui_hash("md_editor") ^ 0x5C8011ULL;
    bool ok = true;

    /* Back returns to the same place, past a file that is gone */
    open_note(plat, app, "long.md");
    app->editor.mode = PR_EDIT_SOURCE;
    frames(plat, app, 2);
    app->editor.cursor = app->editor.sel_anchor = 700;
    pr_ui_slot(&app->ui, scroll_key)->scroll_target_y = 900.0f;
    frames(plat, app, 60);
    open_note(plat, app, "gone.md");
    open_note(plat, app, "b.md");
    char gone[1200];
    snprintf(gone, sizeof(gone), "%s/gone.md", ws);
    unlink(gone);
    app->ui.focus_key = pr_ui_hash("md_editor");
    press(plat, app, PR_KEY_LEFT, go);
    frames(plat, app, 2);
    ok &= expect(strcmp(app->editor.rel_path, "long.md") == 0, "back did not open long.md");
    ok &= expect(app->editor.cursor == 700, "back lost the cursor");
    ok &= expect(fabsf(pr_ui_slot(&app->ui, scroll_key)->scroll_y - 900.0f) < 1.0f, "back lost the scroll position");
    press(plat, app, PR_KEY_RIGHT, go);
    ok &= expect(strcmp(app->editor.rel_path, "b.md") == 0, "forward did not open b.md");
    press(plat, app, PR_KEY_RIGHT, go);
    ok &= expect(strcmp(app->editor.rel_path, "b.md") == 0, "forward went past the end");
    press(plat, app, PR_KEY_LEFT, go);
    open_note(plat, app, "c.md");
    press(plat, app, PR_KEY_RIGHT, go);
    ok &= expect(strcmp(app->editor.rel_path, "c.md") == 0, "opening a file must forget what was forward");
    PrVec2 back;
    ok &= expect(find_widget_center(obs, "button", "<", &back), "no back button");
    for (int i = 0; i < PR_MAX_VISITS + 5; i++) open_note(plat, app, (i % 2) ? "c.md" : "b.md");
    ok &= expect(app->n_visits == PR_MAX_VISITS && app->cur_visit == PR_MAX_VISITS - 1, "the list of visits is not limited");

    /* A shortcut needs exactly its keys, and is not typed into the chat box */
    app->hide_right = true;
    press(plat, app, PR_KEY_B, PR_MOD_CMD | PR_MOD_SHIFT);
    ok &= expect(!app->hide_left, "Cmd+Shift+B is not Cmd+B");
    press(plat, app, PR_KEY_L, PR_MOD_CMD);
    press(plat, app, PR_KEY_ENTER, PR_MOD_CMD | PR_MOD_SHIFT);
    frames(plat, app, 1);
    ok &= expect(app->zoomed && count_panels(obs) == 1, "zoom does not show one panel");
    ok &= expect(app->composer.len == 0, "the zoom shortcut typed into the chat box");
    PrVec2 pill;
    ok &= expect(find_widget_center(obs, "pill", "Zoom", &pill), "no zoom pill");
    press(plat, app, PR_KEY_3, PR_MOD_CMD); /* files are in another panel */
    frames(plat, app, 1);
    ok &= expect(!app->zoomed && count_panels(obs) == 2, "showing another panel must leave zoom");

    /* The menu runs the same commands */
    press(plat, app, PR_KEY_K, PR_MOD_CMD);
    type_letters(plat, app, "zoom");
    press(plat, app, PR_KEY_ENTER, 0);
    ok &= expect(app->zoomed, "the menu did not zoom");
    press(plat, app, PR_KEY_ENTER, PR_MOD_CMD | PR_MOD_SHIFT);
    ok &= expect(!app->zoomed, "the zoom shortcut did not show all panels again");

    /* Restart */
    app->root_panel->split_pct = 0.31f;
    app->hide_right = false;
    open_note(plat, app, "b.md");
    PrApp *again = calloc(1, sizeof(*again));
    if (!again) return false;
    PrAppConfig cfg = { .workspace_root = ws, .sock_path = "/tmp/pr_inspect_unused.sock" };
    pr_app_init(again, plat, &cfg);
    ok &= expect(fabsf(again->root_panel->split_pct - 0.31f) < 0.001f && !again->hide_right, "the panels were not restored");
    ok &= expect(strcmp(again->editor.rel_path, "b.md") == 0, "the open file was not restored");
    /* Damaged: a view twice, one missing */
    snprintf(again->vault_cfg.layout, sizeof(again->vault_cfg.layout), "0 0 x 0.400 t 0 0 2 0 0 t 0 0 1 1 ");
    ok &= expect(pr_vault_config_save(&again->vault_cfg), "could not write the damaged layout");
    pr_app_destroy(again);
    pr_app_init(again, plat, &cfg);
    ok &= expect(fabsf(again->root_panel->split_pct - 0.22f) < 0.001f && again->hide_right, "a damaged layout must give the default one");
    pr_app_destroy(again);
    free(again);
    return ok;
}

static bool run_scenario(PrPlatform *plat, const char *out_dir, const char *name, float scale) {
    bool smallest = strncmp(name, "smallest-window", 15) == 0;
    int w = smallest ? PR_MIN_WINDOW_W : (strcmp(name, "narrow") == 0) ? 960 : 1480;
    int h = smallest ? PR_MIN_WINDOW_H : (strcmp(name, "narrow") == 0) ? 640 : 920;
    pr_plat_set_viewport(plat, (float)w, (float)h, scale);

    /* Isolate headless inspect app data so tests never touch user's real config/sessions */
    char app_data[256];
    snprintf(app_data, sizeof(app_data), "%s/appdata", out_dir);
    setenv("PR_APP_DATA_DIR", app_data, 1);
    char config[300], nav_ws[300];
    snprintf(config, sizeof(config), "%s/config.json", app_data);
    (void)unlink(config); /* the layout of the scenario before this one */
    bool nav = strcmp(name, "navigation") == 0;
    snprintf(nav_ws, sizeof(nav_ws), "%s/nav_vault", out_dir);
    if (nav) {
        static const char *NOTES[] = { "b.md", "c.md", "gone.md", "long.md" };
        PrBuf text = {0};
        for (int i = 0; i < 300; i++) pr_buf_printf(&text, "line %d\n", i);
        (void)mkdir(nav_ws, 0755);
        for (int i = 0; i < 4; i++) {
            char np[400];
            snprintf(np, sizeof(np), "%s/%s", nav_ws, NOTES[i]);
            if (!write_text(np, i == 3 ? text.data : "short\n")) { pr_buf_free(&text); return false; }
        }
        pr_buf_free(&text);
    }

    PrApp *app = calloc(1, sizeof(*app));
    PrUiObs *obs = calloc(1, sizeof(*obs));
    if (!app || !obs) { free(app); free(obs); return false; }

    PrAppConfig cfg = {
        .workspace_root = nav ? nav_ws : ".",
        .sock_path = "/tmp/pr_inspect_unused.sock",
        .auto_connect = false,
    };
    pr_app_init(app, plat, &cfg);
    app->ui.obs = obs;

    if (strcmp(name, "narrow") == 0) {
        populate_telemetry(&app->ipc);
        focus_panel_view(app, VIEW_TELEMETRY);
    } else if (smallest) {
        /* The widest the top bar gets: long vault name, Nano replying, background job */
        populate_telemetry(&app->ipc);
        app->ipc.tools.jobs[0].active = true;
        snprintf(app->vault_cfg.vaults[0].name, sizeof(app->vault_cfg.vaults[0].name), "A vault with a long name");
        static const char *MEMS[] = { "build-settings", "european-compute", "open-questions" };
        for (int i = 0; i < 3; i++) {
            char mp[1200];
            snprintf(mp, sizeof(mp), "%s/%s.md", app->ipc.tools.memories_dir, MEMS[i]);
            FILE *mf = fopen(mp, "wb");
            if (mf) { fprintf(mf, "# Memory %d\n", i); fclose(mf); }
        }
        (void)pr_ipc_toggle_memory_load(&app->ipc, MEMS[0]);
        (void)pr_ipc_toggle_memory_load(&app->ipc, MEMS[1]);
        app->ipc.tools.loaded_memories[0].in_context = strcmp(name, "smallest-window-next") != 0;
        pr_app_refresh_memories(app);
        app->ipc.state = PR_CONN_STREAMING;
        focus_panel_view(app, VIEW_MEMORY);
        app->zoomed = strcmp(name, "smallest-window-zoom") == 0;
    } else if (strcmp(name, "editor-preview") == 0) {
        /* Create a realistic mini vault in /tmp so Split Markdown Preview + [[links]] shine */
        char vdir[256];
        snprintf(vdir, sizeof(vdir), "%s/demo_vault", out_dir);
        pr_vault_create_new(&app->vault_cfg, vdir, true);
        char a1[512], r1[128], a2[512], r2[128];
        pr_vault_create_note(vdir, "Local Workbench Ideas",
            "# Local Workbench Ideas\n\n"
            "Building an **offline-first** Markdown & research space with on-demand local 95B AI.\n\n"
            "## Key Workflows\n"
            "- [x] Native Metal Markdown editor with Split/Preview\n"
            "- [x] Fast [[Wiki Links]] with hover Quick-Peek\n"
            "- [ ] Custom graph / canvas plugin view\n\n"
            "> Plain `.md` files stay the single source of truth; wake Nano only when needed.\n\n"
            "Related: [[Home]] and [[Research Notes]].\n",
            a1, sizeof(a1), r1, sizeof(r1));
        pr_vault_create_note(vdir, "Research Notes",
            "# Research Notes\n\nSynthesizing findings connected to [[Local Workbench Ideas]] and [[Home]].\n",
            a2, sizeof(a2), r2, sizeof(r2));
        strncpy(app->workspace_root, vdir, sizeof(app->workspace_root) - 1);
        pr_ipc_set_workspace(&app->ipc, vdir);
        pr_vault_index_rebuild(&app->vault_idx, vdir);
        pr_app_refresh_dir(app);
        pr_app_open_file(app, a1, r1);
        app->editor.mode = PR_EDIT_SPLIT;
    } else if (strcmp(name, "sessions-panel") == 0) {
        populate_telemetry(&app->ipc);
        populate_rich_conversation(&app->ipc);
        pr_sessions_new_thread(&app->sessions, "EU Compute Markets Synthesis");
        pr_sessions_save_active(&app->sessions, &app->ipc, NULL, 0);
        pr_sessions_new_thread(&app->sessions, "AF_UNIX Disconnect Fix");
        pr_sessions_save_active(&app->sessions, &app->ipc, NULL, 0);
        focus_panel_view(app, VIEW_SESSIONS);
        focus_panel_view(app, VIEW_CONVERSATION);
        focus_panel_view(app, VIEW_TELEMETRY);
    } else if (strcmp(name, "conversation-tools-diff") == 0) {
        populate_telemetry(&app->ipc);
        populate_rich_conversation(&app->ipc);
        focus_panel_view(app, VIEW_CONVERSATION);
        focus_panel_view(app, VIEW_TELEMETRY);
    } else if (strcmp(name, "streaming-tool-viz") == 0 || strcmp(name, "waiting-message") == 0) {
        populate_telemetry(&app->ipc);
        focus_panel_view(app, VIEW_CONVERSATION);
        focus_panel_view(app, VIEW_TELEMETRY);
        app->ipc.state = PR_CONN_TOOL_EXEC;
        app->ipc.agent_busy = true;
        PrTurn *u = add_turn(&app->ipc);
        u->role = PR_TURN_USER;
        const char *up = "Hash all files in this workspace with Python and find duplicates.";
        pr_str_append(&u->text, up, strlen(up));
        PrTurn *a = add_turn(&app->ipc);
        a->role = PR_TURN_ASSISTANT;
        const char *st = "[TOOL_CALLS]run_python[CALL_ID]call_01[ARGS]{\"code\":\"import hashlib, os\\nfor root, _, files in os.walk('.'):\\n    for f in files:\\n        ...";
        pr_str_append(&a->streaming_tools, st, strlen(st));
    } else if (strcmp(name, "command-palette") == 0) {
        populate_telemetry(&app->ipc);
        /* Step 1: initial frame + find Read-Write pill coords behind modal */
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrVec2 ro_pt = {0, 0};
        bool found_ro = find_widget_center(obs, "pill", "Read-Write", &ro_pt);
        /* Step 2: real synthetic Cmd+K */
        PrEvent k = { .kind = PR_EV_KEY_DOWN, .key = PR_KEY_K, .mods = PR_MOD_CMD };
        pr_plat_inject_event(plat, k);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        /* Step 3: click directly on Read-Write pill behind modal -> MUST dismiss modal without bleeding through! */
        if (found_ro) {
            PrEvent md = { .kind = PR_EV_MOUSE_DOWN, .pos = ro_pt, .button = 0 };
            PrEvent mu = { .kind = PR_EV_MOUSE_UP,   .pos = ro_pt, .button = 0 };
            pr_plat_inject_event(plat, md);
            pr_plat_inject_event(plat, mu);
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            if (app->ipc.tools.read_only_mode) {
                fprintf(stderr, "[inspect_ui] FAIL command-palette: modal click bled through to Read-Write pill!\n");
                pr_app_destroy(app); free(obs); free(app); return false;
            }
            /* Re-open palette with Cmd+K to capture filtered palette state */
            pr_plat_inject_event(plat, k);
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        }
        /* Step 4: type "comp" into palette */
        PrEvent t = { .kind = PR_EV_TEXT };
        snprintf(t.text, sizeof(t.text), "comp");
        pr_plat_inject_event(plat, t);
    } else if (strcmp(name, "quick-open") == 0) {
        populate_telemetry(&app->ipc);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrEvent kp = { .kind = PR_EV_KEY_DOWN, .key = PR_KEY_P, .mods = PR_MOD_CMD };
        pr_plat_inject_event(plat, kp);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrEvent tx = { .kind = PR_EV_TEXT };
        snprintf(tx.text, sizeof(tx.text), "pr_");
        pr_plat_inject_event(plat, tx);
    } else if (strcmp(name, "search-panel") == 0) {
        populate_telemetry(&app->ipc);
        int ti = 0;
        PrPanel *sp = pr_panel_find_view(app->root_panel, VIEW_SEARCH, &ti);
        if (sp) sp->active_tab = ti;
        pr_app_run_search(app, "write_all_fd");
    } else if (strcmp(name, "hex-viewer") == 0) {
        populate_telemetry(&app->ipc);
        pr_app_open_file(app, "build/nemochonk_kernels.metallib", "build/nemochonk_kernels.metallib");
    } else if (strcmp(name, "image-viewer") == 0) {
        populate_telemetry(&app->ipc);
        char sample_png[512];
        snprintf(sample_png, sizeof(sample_png), "%s/conversation-tools-diff.png", out_dir);
        pr_app_open_file(app, sample_png, "conversation-tools-diff.png");
    } else if (strcmp(name, "tab-drag") == 0) {
        populate_telemetry(&app->ipc);
        populate_rich_conversation(&app->ipc);
        app->hide_right = false;
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrVec2 tel_pt = {0, 0}, conv_pt = {0, 0};
        if (find_widget_center(obs, "tab", "Telemetry", &tel_pt) &&
            find_widget_center(obs, "tab", "Conversation", &conv_pt)) {
            PrEvent md = { .kind = PR_EV_MOUSE_DOWN, .pos = tel_pt, .button = 0 };
            pr_plat_inject_event(plat, md);
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            /* Drag Telemetry tab onto the left split zone of Conversation panel */
            PrVec2 drop_pt = { conv_pt.x - 10.0f, 340.0f };
            PrEvent mm = { .kind = PR_EV_MOUSE_MOVE, .pos = drop_pt };
            pr_plat_inject_event(plat, mm);
        }
    } else if (strcmp(name, "file-viewer") == 0) {
        populate_telemetry(&app->ipc);
        pr_app_open_file_at(app, "src/server.c", "src/server.c", 722);
    } else if (strcmp(name, "focus-mode") == 0) {
        populate_telemetry(&app->ipc);
        populate_rich_conversation(&app->ipc);
        app->hide_right = false;
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrEvent kb = { .kind = PR_EV_KEY_DOWN, .key = PR_KEY_B, .mods = PR_MOD_CMD };
        PrEvent ki = { .kind = PR_EV_KEY_DOWN, .key = PR_KEY_I, .mods = PR_MOD_CMD };
        pr_plat_inject_event(plat, kb);
        pr_plat_inject_event(plat, ki);
    } else if (strcmp(name, "composer-multiline") == 0) {
        populate_telemetry(&app->ipc);
        populate_rich_conversation(&app->ipc);
        focus_panel_view(app, VIEW_CONVERSATION);
        app->ui.focus_key = pr_ui_hash("composer_edit");
        const char *long_prompt =
            "Please review these 14 points across our vault and synthesize them into a single architecture note:\n"
            "1. Keep plain Markdown files on disk with zero hidden dotfiles inside vault folders.\n"
            "2. Store app config, session JSON transcripts, and heavy .prckpt KV snapshots in Application Support.\n"
            "3. Ensure Nano starts asleep (0 MiB RAM) so writing and organizing notes stays instant.\n"
            "4. Support Shift+Enter newlines and long wrapped paragraphs inside the prompt box.\n"
            "5. Auto-grow the prompt box smoothly up to ~10 lines.\n"
            "6. Once the prompt exceeds the max height, scroll automatically so the active cursor stays visible.\n"
            "7. Allow mouse-wheel scrolling and Up/Down arrow navigation inside the prompt box.\n"
            "8. Click anywhere inside the prompt to reposition the caret.\n"
            "9. Verify the Send button stays neatly anchored at the bottom-right corner.\n"
            "10. Verify the conversation stream above never overlaps the expanded composer.\n"
            "11. Check backlinks index updates immediately after edits.\n"
            "12. Check Chrome CDP visit_page handles pretty-printed /json/list without crashing.\n"
            "13. Keep zero compiler warnings under -Wall -Wextra -Wunreachable-code -Wunused.\n"
            "14. Final line: cursor should be visible right here at the bottom!";
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        /* Inject via text buffer + final character event so caret-follow scroll engages identically to real typing */
        size_t lplen = strlen(long_prompt);
        if (lplen + 16 > app->composer.cap) {
            app->composer.cap = lplen + 64;
            app->composer.buf = realloc(app->composer.buf, app->composer.cap);
        }
        memcpy(app->composer.buf, long_prompt, lplen - 1);
        app->composer.len = lplen - 1;
        app->composer.buf[app->composer.len] = '\0';
        app->composer.cursor = app->composer.len;
        app->composer.sel_anchor = app->composer.len;
        PrEvent ev = { .kind = PR_EV_TEXT };
        ev.text[0] = long_prompt[lplen - 1];
        ev.text[1] = '\0';
        pr_plat_inject_event(plat, ev);
    } else if (strcmp(name, "text-selection") == 0) {
        populate_telemetry(&app->ipc);
        populate_rich_conversation(&app->ipc);
        focus_panel_view(app, VIEW_CONVERSATION);
        app->hide_right = false;
        /* Also put text in composer with a selected word */
        const char *cp = "Copy selected substring from prompt composer";
        size_t cplen = strlen(cp);
        memcpy(app->composer.buf, cp, cplen + 1);
        app->composer.len = cplen;
        app->composer.sel_anchor = 5;
        app->composer.cursor = 23; /* "selected substring" */
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        /* Drag-select across the Assistant answer ("Fixed in src/server.c:722. write_all_fd()...") */
        PrEvent md = { .kind = PR_EV_MOUSE_DOWN, .pos = { 410.0f, 178.0f }, .button = 0, .clicks = 1 };
        pr_plat_inject_event(plat, md);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrEvent mm = { .kind = PR_EV_MOUSE_MOVE, .pos = { 760.0f, 200.0f } };
        pr_plat_inject_event(plat, mm);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrEvent mu = { .kind = PR_EV_MOUSE_UP, .pos = { 760.0f, 200.0f }, .button = 0 };
        pr_plat_inject_event(plat, mu);
    } else if (strcmp(name, "markdown-chat") == 0) {
        populate_telemetry(&app->ipc);
        focus_panel_view(app, VIEW_CONVERSATION);
        add_turn(&app->ipc);
        add_turn(&app->ipc);
        app->ipc.turns[0].role = PR_TURN_USER;
        const char *u0 = "Summarize the Tier-2 cache design and show the key struct.";
        pr_str_append(&app->ipc.turns[0].text, u0, strlen(u0));
        PrTurn *a = &app->ipc.turns[1];
        a->role = PR_TURN_ASSISTANT;
        a->generated = 198;
        a->tok_s = 18.4f;
        a->prefill_ms = 240.0f;
        a->hit_pct = 96.0f;
        a->spec_acc = 42;
        a->spec_prop = 50;
        a->kv_start = 2300;
        a->kv_end = 2560;
        const char *md_ans =
            "## Tier-2 Expert Cache Summary\n\n"
            "Poisson Rouge uses **Mach VM slabs** (`255 MiB` chunks) with *least-used* eviction:\n\n"
            "- **Zero-copy mapping:** `vm_allocate` + `newBufferWithBytesNoCopy`\n"
            "  - Async SSD loads via `MTLIOCommandQueue` (`7.54 GB/s`)\n"
            "- **Memory politeness:** shrinks in `5 ms` on macOS pressure\n\n"
            "1. Pre-mixer router selects top-10 experts.\n"
            "2. Misses stream in parallel with the GDP/SparseMQA mixer.\n\n"
            "> Tip: Keep `chunks=48` on a 32 GiB M5 for normal OS pressure.\n\n"
            "| Tier | Size | Strategy |\n"
            "| --- | --- | --- |\n"
            "| **Tier 1** | `2.85 GiB` | Pinned FP4-F16 trunk |\n"
            "| **Tier 2** | `11.95 GiB` | 48 chunks, least used out first |\n"
            "| **Tier 4** | `1.28 GiB` | GDP FP32 + FP16 KV |\n\n"
            "```c\n"
            "typedef struct {\n"
            "    uint64_t gpu_addr;\n"
            "    uint32_t expert_id;\n"
            "    uint16_t freq;\n"
            "} PrCacheSlot;\n"
            "```\n";
        pr_str_append(&a->text, md_ans, strlen(md_ans));
    } else if (strcmp(name, "kv-inspector") == 0) {
        populate_telemetry(&app->ipc);
        focus_panel_view(app, VIEW_KV_INSPECTOR);
        const char *dump =
            "[SYSTEM_PROMPT]You are Poisson Rouge, a concise, technically rigorous local coding & research companion...\n"
            "[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"list_dir\",...}}][/AVAILABLE_TOOLS]\n"
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]\n"
            "[INST]Check write_all_fd in src/server.c[/INST]\n"
            "Fixed in src/server.c:722. write_all_fd() now polls POLLOUT on EAGAIN...";
        pr_str_append(&app->ipc.kv_history_dump, dump, strlen(dump));
    } else if (strcmp(name, "files-context-menu") == 0) {
        /* Build a clean mini-vault, expand 'projects', drag 'Draft.md' into 'projects', then right-click it */
        char vdir[256], rm_v[320];
        snprintf(vdir, sizeof(vdir), "%s/tree_vault", out_dir);
        snprintf(rm_v, sizeof(rm_v), "rm -rf '%s'", vdir);
        (void)system(rm_v);
        pr_vault_create_new(&app->vault_cfg, vdir, true);
        char a1[512], r1[256], a2[512], r2[256], fa[512], fr[256];
        pr_vault_create_folder(vdir, "projects", fa, sizeof(fa), fr, sizeof(fr));
        pr_vault_create_note(vdir, "projects/Roadmap", "# Roadmap\n\n- Organize vault folders\n", a1, sizeof(a1), r1, sizeof(r1));
        pr_vault_create_note(vdir, "Draft", "# Draft\n\nReady to move into projects.\n", a2, sizeof(a2), r2, sizeof(r2));
        strncpy(app->workspace_root, vdir, sizeof(app->workspace_root) - 1);
        pr_ipc_set_workspace(&app->ipc, vdir);
        pr_vault_index_rebuild(&app->vault_idx, vdir);
        app->n_expanded_dirs = 0;
        pr_app_refresh_dir(app);
        pr_app_open_file(app, a2, r2);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* Row geometry inside Files list: top bar 40 + tab bar 30 + list_r offset 38 + 2 = y0 110, row_h = 25
         * Initial sorted order: [0] projects/ (y=110..135), [1] Draft.md (y=135..160), [2] Home.md (y=160..185) */
        /* 1. Drag Draft.md (row 1, y=147) up onto projects/ (row 0, y=122) to move it into projects/ */
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_DOWN, .pos = { 90.0f, 147.0f }, .button = 0, .clicks = 1 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_MOVE, .pos = { 90.0f, 122.0f } });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_UP,   .pos = { 90.0f, 122.0f }, .button = 0 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* projects/ auto-expanded on drop! New order: [0] projects, [1] projects/Draft.md (y=135..160), [2] projects/Roadmap.md */
        /* 2. Right-click projects/Draft.md (button=1, MacBook two-finger tap) to show floating context menu */
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_DOWN, .pos = { 105.0f, 147.0f }, .button = 1, .clicks = 1 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_UP,   .pos = { 105.0f, 147.0f }, .button = 1 });
    } else if (strcmp(name, "hover-quick-peek") == 0) {
        char vdir[256], rm_v[320];
        snprintf(vdir, sizeof(vdir), "%s/peek_vault", out_dir);
        snprintf(rm_v, sizeof(rm_v), "rm -rf '%s'", vdir);
        (void)system(rm_v);
        pr_vault_create_new(&app->vault_cfg, vdir, true);
        char a1[512], r1[128], a2[512], r2[128];
        pr_vault_create_note(vdir, "Architecture",
            "# Architecture\n\nSee [[Research Notes]] for empirical findings and [[Home]] for overview.\n",
            a1, sizeof(a1), r1, sizeof(r1));
        pr_vault_create_note(vdir, "Research Notes",
            "# Research Notes\n\nKey takeaway: **NoPE SparseMQA** lets us evict old tool outputs in **0.2 ms**.\n\n"
            "- 100% Top-1 parity\n- Zero shader changes\n",
            a2, sizeof(a2), r2, sizeof(r2));
        strncpy(app->workspace_root, vdir, sizeof(app->workspace_root) - 1);
        pr_ipc_set_workspace(&app->ipc, vdir);
        pr_vault_index_rebuild(&app->vault_idx, vdir);
        pr_app_refresh_dir(app);
        pr_app_open_file(app, a1, r1);
        app->editor.mode = PR_EDIT_SPLIT;
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrVec2 wl_pt = {0, 0};
        if (find_widget_center(obs, "wikilink", "Research Notes", &wl_pt)) {
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_MOVE, .pos = wl_pt });
            pr_plat_step_headless(plat, pr_app_frame, app, 0.12f, NULL);
            pr_plat_step_headless(plat, pr_app_frame, app, 0.25f, NULL);
        }
    } else if (strcmp(name, "unified-drag-drop") == 0) {
        char vdir[256], rm_v[320];
        snprintf(vdir, sizeof(vdir), "%s/dnd_vault", out_dir);
        snprintf(rm_v, sizeof(rm_v), "rm -rf '%s'", vdir);
        (void)system(rm_v);
        pr_vault_create_new(&app->vault_cfg, vdir, true);
        char a1[512], r1[128], a2[512], r2[128];
        pr_vault_create_note(vdir, "Alpha", "# Alpha\n\nLink: ", a1, sizeof(a1), r1, sizeof(r1));
        pr_vault_create_note(vdir, "Beta",  "# Beta\n\nReference note.\n", a2, sizeof(a2), r2, sizeof(r2));
        strncpy(app->workspace_root, vdir, sizeof(app->workspace_root) - 1);
        pr_ipc_set_workspace(&app->ipc, vdir);
        pr_vault_index_rebuild(&app->vault_idx, vdir);
        pr_app_refresh_dir(app);
        pr_app_open_file(app, a1, r1);
        app->editor.mode = PR_EDIT_SPLIT;
        app->editor.cursor = app->editor.len;
        app->editor.sel_anchor = app->editor.len;
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* 1. Drag Beta.md (row 1, y=147) onto Editor pane (x=600, y=300) -> inserts [[Beta]] */
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_DOWN, .pos = { 90.0f, 147.0f }, .button = 0, .clicks = 1 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_MOVE, .pos = { 600.0f, 300.0f } });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_UP,   .pos = { 600.0f, 300.0f }, .button = 0 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* 2. Switch to Conversation, drag Home.md (row 2, y=172) onto Chat -> its path goes into the message */
        focus_panel_view(app, VIEW_CONVERSATION);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_DOWN, .pos = { 90.0f, 172.0f }, .button = 0, .clicks = 1 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_MOVE, .pos = { 700.0f, 400.0f } });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_UP,   .pos = { 700.0f, 400.0f }, .button = 0 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* 3. Native Finder drop (PR_EV_FILE_DROP) of an image onto Chat -> attaches to Vision */
        PrEvent drop_ev = { .kind = PR_EV_FILE_DROP, .pos = { 700.0f, 400.0f } };
        snprintf(drop_ev.path, sizeof(drop_ev.path), "%s/welcome.png", out_dir);
        pr_plat_inject_event(plat, drop_ev);
    } else if (strcmp(name, "move-folder-picker") == 0) {
        char vdir[256], rm_v[320];
        snprintf(vdir, sizeof(vdir), "%s/picker_vault", out_dir);
        snprintf(rm_v, sizeof(rm_v), "rm -rf '%s'", vdir);
        (void)system(rm_v);
        pr_vault_create_new(&app->vault_cfg, vdir, true);
        char fa[512], fr[256];
        pr_vault_create_folder(vdir, "projects/alpha", fa, sizeof(fa), fr, sizeof(fr));
        pr_vault_create_folder(vdir, "projects/beta",  fa, sizeof(fa), fr, sizeof(fr));
        pr_vault_create_folder(vdir, "archive/2026",   fa, sizeof(fa), fr, sizeof(fr));
        strncpy(app->workspace_root, vdir, sizeof(app->workspace_root) - 1);
        pr_ipc_set_workspace(&app->ipc, vdir);
        pr_vault_index_rebuild(&app->vault_idx, vdir);
        app->proj_index_dirty = true;
        pr_app_refresh_dir(app);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* Right-click Home.md (row 2 after archive/, projects/ -> y=172), click "Move to...", type "alp" */
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_DOWN, .pos = { 90.0f, 172.0f }, .button = 1, .clicks = 1 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_UP,   .pos = { 90.0f, 172.0f }, .button = 1 });
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrVec2 mv_pt = {0, 0};
        if (find_widget_center(obs, "menu_item", "Move to...", &mv_pt)) {
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_DOWN, .pos = mv_pt, .button = 0, .clicks = 1 });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_UP,   .pos = mv_pt, .button = 0 });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            PrEvent tx = { .kind = PR_EV_TEXT };
            snprintf(tx.text, sizeof(tx.text), "alp");
            pr_plat_inject_event(plat, tx);
        }
    } else if (strcmp(name, "nano-created-file") == 0) {
        char vdir[256], rm_v[320];
        snprintf(vdir, sizeof(vdir), "%s/nano_fs_vault", out_dir);
        snprintf(rm_v, sizeof(rm_v), "rm -rf '%s'", vdir);
        (void)system(rm_v);
        pr_vault_create_new(&app->vault_cfg, vdir, true);
        strncpy(app->workspace_root, vdir, sizeof(app->workspace_root) - 1);
        pr_ipc_set_workspace(&app->ipc, vdir);
        pr_vault_index_rebuild(&app->vault_idx, vdir);
        app->proj_index_dirty = true;
        pr_app_refresh_dir(app);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* Simulate Nano creating a new folder + file via write_file (mid-turn, without even
         * waiting for turn end or user clicking around!) */
        PrToolCall tc = {0};
        snprintf(tc.name, sizeof(tc.name), "write_file");
        pr_buf_puts(&tc.args_json, "{\"path\":\"ideas/plan.md\",\"content\":\"# Plan\\nCreated by Nano.\\n\"}");
        tc.complete = true;
        PrToolResult tres;
        pr_tools_execute(&app->ipc.tools, &tc, &tres);
        pr_ipc_note_tool_mutation(&app->ipc, tc.name, &tres);
        pr_tool_call_free(&tc);
        pr_tool_result_free(&tres);
    } else if (strcmp(name, "small-panels") == 0) {
        populate_telemetry(&app->ipc);
        populate_rich_conversation(&app->ipc);
    } else if (nav) {
        open_note(plat, app, "c.md"); /* shows the back and forward buttons */
    } else if (strcmp(name, "notice") == 0) {
        populate_telemetry(&app->ipc);
        pr_ipc_notice(&app->ipc, "Error: auto-save failed for Research Notes.md (No space left on device)");
    } else if (strcmp(name, "big-folder") == 0) {
        char vdir[256], p[600];
        snprintf(vdir, sizeof(vdir), "%s/big_vault", out_dir);
        snprintf(p, sizeof(p), "rm -rf '%s'", vdir);
        (void)system(p);
        pr_vault_create_new(&app->vault_cfg, vdir, false);
        snprintf(p, sizeof(p), "%s/a", vdir);
        mkdir(p, 0755);
        for (int i = 0; i < 700; i++) {
            snprintf(p, sizeof(p), "%s/a/file_%03d.md", vdir, i);
            (void)write_text(p, "");
        }
        snprintf(app->workspace_root, sizeof(app->workspace_root), "%s", vdir);
        pr_ipc_set_workspace(&app->ipc, vdir);
        pr_app_refresh_dir(app);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        /* Open folder a, the first row */
        PrEvent click = { .kind = PR_EV_MOUSE_DOWN, .pos = { 90.0f, 122.0f }, .button = 0, .clicks = 1 };
        pr_plat_inject_event(plat, click);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        click.kind = PR_EV_MOUSE_UP;
        pr_plat_inject_event(plat, click);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        snprintf(p, sizeof(p), "%s/a/file_699.md", vdir);
        pr_app_open_file(app, p, "a/file_699.md");
    } else if (strcmp(name, "md-link-line-jump") == 0) {
        /* Switch to Conversation with an assistant message linking to SPEC.md#L95 and SPEC.md:95 */
        populate_telemetry(&app->ipc);
        add_turn(&app->ipc);
        add_turn(&app->ipc);
        app->ipc.turns[0].role = PR_TURN_USER;
        pr_str_append(&app->ipc.turns[0].text, "Where is the Native macOS Workbench described in SPEC.md?", 55);
        app->ipc.turns[1].role = PR_TURN_ASSISTANT;
        const char *ans = "See [[SPEC#L95-L98|Companion Tools]] — also check `SPEC.md:95-98` for the RAD-style workbench details.";
        pr_str_append(&app->ipc.turns[1].text, ans, strlen(ans));
        app->ipc.turns[1].tok_s = 18.2f;
        app->ipc.turns[1].generated = 42;
        PrPanel *cp = pr_panel_find_view(app->root_panel, VIEW_CONVERSATION, NULL);
        if (cp) {
            for (int ti = 0; ti < cp->n_tabs; ti++) {
                if (cp->tabs[ti] == VIEW_CONVERSATION) { cp->active_tab = ti; break; }
            }
        }
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

        /* Click the SPEC.md:95-98 citation pill -> jumps Editor (BOTH Source & Preview!) to range 95..98 */
        PrVec2 cite_pt = {0, 0};
        if (find_widget_center(obs, "pill", "SPEC.md:95-98", &cite_pt)) {
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_DOWN, .pos = cite_pt, .button = 0, .clicks = 1 });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_MOUSE_UP, .pos = cite_pt, .button = 0 });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            /* Settle one frame so Preview scroll snaps to highlighted block */
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        }
    }

    /* Warmup frame so layout/animations settle, then capture PNG + JSON */
    pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);

    char png_path[512], json_path[512], png_name[128];
    snprintf(png_name, sizeof(png_name), "%s.png", name);
    snprintf(png_path, sizeof(png_path), "%s/%s.png", out_dir, name);
    snprintf(json_path, sizeof(json_path), "%s/%s.json", out_dir, name);

    bool rendered = pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, png_path);
    write_snapshot_json(app, obs, name, png_name, w, h, scale, json_path);

    bool ok = rendered && check_invariants(name, app, obs);
    /* For tab-drag, also complete the drop and verify Telemetry moved cleanly into a new split */
    if (ok && strcmp(name, "tab-drag") == 0) {
        PrEvent mu = { .kind = PR_EV_MOUSE_UP, .pos = pr_plat_mouse_pos(plat), .button = 0 };
        pr_plat_inject_event(plat, mu);
        pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
        PrPanel *tp = pr_panel_find_view(app->root_panel, VIEW_TELEMETRY, NULL);
        if (!tp || tp->computed_rect.x0 > 600.0f) {
            fprintf(stderr, "[inspect_ui] FAIL tab-drag: Telemetry did not move to left split (x0=%.1f)\n",
                    tp ? tp->computed_rect.x0 : -1.0f);
            ok = false;
        }
    }
    /* For composer-multiline, assert that the prompt box actually scrolled to follow the caret! */
    if (ok && strcmp(name, "composer-multiline") == 0) {
        if (app->composer.scroll_y <= 1.0f) {
            fprintf(stderr, "[inspect_ui] FAIL composer-multiline: expected scroll_y > 0 for 14-line prompt, got %.1f\n",
                    (double)app->composer.scroll_y);
            ok = false;
        }
    }
    /* For text-selection, assert that dragging across the Assistant message created a real non-empty selection
     * AND verify macOS Option+Left / Cmd+Left / Option+Shift+Left navigation works in the composer! */
    if (ok && strcmp(name, "text-selection") == 0) {
        if (app->ui.text_sel.owner_key == 0 || app->ui.text_sel.anchor == app->ui.text_sel.caret) {
            fprintf(stderr, "[inspect_ui] FAIL text-selection: expected non-empty selection in Conversation (owner=%llu, %zu..%zu)\n",
                    (unsigned long long)app->ui.text_sel.owner_key, app->ui.text_sel.anchor, app->ui.text_sel.caret);
            ok = false;
        }
        if (ok) {
            app->ui.focus_key = pr_ui_hash("composer_edit");
            app->composer.cursor = app->composer.sel_anchor = app->composer.len; /* end of "Copy selected substring from prompt composer" */
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_KEY_DOWN, .key = PR_KEY_LEFT, .mods = PR_MOD_ALT });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            if (strcmp(app->composer.buf + app->composer.cursor, "composer") != 0) {
                fprintf(stderr, "[inspect_ui] FAIL Option+Left in composer: got '%s'\n", app->composer.buf + app->composer.cursor);
                ok = false;
            }
        }
        if (ok) {
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_KEY_DOWN, .key = PR_KEY_LEFT, .mods = PR_MOD_CMD });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            if (app->composer.cursor != 0) {
                fprintf(stderr, "[inspect_ui] FAIL Cmd+Left in composer: expected 0, got %zu\n", app->composer.cursor);
                ok = false;
            }
        }
        if (ok) {
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_KEY_DOWN, .key = PR_KEY_RIGHT, .mods = PR_MOD_ALT | PR_MOD_SHIFT });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            if (!(app->composer.sel_anchor == 0 && app->composer.cursor == 4)) {
                fprintf(stderr, "[inspect_ui] FAIL Option+Shift+Right: expected 0..4, got %zu..%zu\n",
                        app->composer.sel_anchor, app->composer.cursor);
                ok = false;
            }
        }
    }
    /* For files-context-menu, verify drag-move actually relocated Draft.md into projects/,
     * updated the open Editor path, and opened the right-click context menu! */
    if (ok && strcmp(name, "files-context-menu") == 0) {
        if (strcmp(app->viewer_title, "projects/Draft.md") != 0) {
            fprintf(stderr, "[inspect_ui] FAIL files-context-menu: expected viewer_title='projects/Draft.md' after drag-move, got '%s'\n",
                    app->viewer_title);
            ok = false;
        } else if (app->file_menu_kind != PR_FMENU_FILE || strcmp(app->file_menu_target, "projects/Draft.md") != 0) {
            fprintf(stderr, "[inspect_ui] FAIL files-context-menu: expected right-click menu on 'projects/Draft.md', got kind=%d target='%s'\n",
                    (int)app->file_menu_kind, app->file_menu_target);
            ok = false;
        }
    }
    if (ok && strcmp(name, "hover-quick-peek") == 0) {
        if (!app->peek_open || strcmp(app->peek_rel, "Research Notes.md") != 0) {
            fprintf(stderr, "[inspect_ui] FAIL hover-quick-peek: expected peek_open=1 rel='Research Notes.md', got open=%d rel='%s'\n",
                    (int)app->peek_open, app->peek_rel);
            ok = false;
        }
    }
    if (ok && strcmp(name, "unified-drag-drop") == 0) {
        if (!app->editor.buf || strstr(app->editor.buf, "[[Beta]]") == NULL) {
            fprintf(stderr, "[inspect_ui] FAIL unified-drag-drop: expected [[Beta]] inserted in editor\n");
            ok = false;
        } else if (strstr(app->composer.buf, "`Home.md` ") == NULL) {
            fprintf(stderr, "[inspect_ui] FAIL unified-drag-drop: expected `Home.md` in the message after drag to Chat\n");
            ok = false;
        } else if (strstr(app->attached_image_path, "welcome.png") == NULL) {
            fprintf(stderr, "[inspect_ui] FAIL unified-drag-drop: expected welcome.png attached via PR_EV_FILE_DROP\n");
            ok = false;
        }
    }
    if (ok && strcmp(name, "move-folder-picker") == 0) {
        if (app->file_modal_kind != PR_FMODAL_MOVE) {
            fprintf(stderr, "[inspect_ui] FAIL move-folder-picker: expected Move modal open, got %d\n", (int)app->file_modal_kind);
            ok = false;
        } else {
            /* Press Enter to confirm moving Home.md into fuzzy-matched projects/alpha! */
            pr_plat_inject_event(plat, (PrEvent){ .kind = PR_EV_KEY_DOWN, .key = PR_KEY_ENTER });
            pr_plat_step_headless(plat, pr_app_frame, app, 1.0f / 60.0f, NULL);
            char moved_p[512];
            snprintf(moved_p, sizeof(moved_p), "%s/projects/alpha/Home.md", app->workspace_root);
            if (access(moved_p, F_OK) != 0) {
                fprintf(stderr, "[inspect_ui] FAIL move-folder-picker: expected '%s' to exist after Enter\n", moved_p);
                ok = false;
            }
        }
    }
    if (ok && strcmp(name, "nano-created-file") == 0) {
        bool saw_dir = false, saw_file = false;
        for (int i = 0; i < app->n_entries; i++) {
            if (app->entries[i].is_dir && strcmp(app->entries[i].rel, "ideas") == 0) saw_dir = true;
            if (!app->entries[i].is_dir && strcmp(app->entries[i].rel, "ideas/plan.md") == 0) saw_file = true;
        }
        if (!saw_dir || !saw_file) {
            fprintf(stderr, "[inspect_ui] FAIL nano-created-file: expected sidebar to show 'ideas' (saw=%d) and 'ideas/plan.md' (saw=%d) automatically without clicking (n_entries=%d)\n",
                    (int)saw_dir, (int)saw_file, app->n_entries);
            ok = false;
        }
    }
    if (ok && strcmp(name, "small-panels") == 0) ok = check_small_panels(plat, app, obs, out_dir);
    if (ok && nav) ok = check_navigation(plat, app, obs, nav_ws);
    if (ok && strcmp(name, "notice") == 0) ok = check_status(plat, app, obs);
    if (ok && strcmp(name, "kv-inspector") == 0) ok = check_context_size(plat, app, obs);
    if (ok && strcmp(name, "waiting-message") == 0) ok = check_waiting(plat, app, obs, out_dir);
    if (ok && strcmp(name, "big-folder") == 0) {
        int files = 0;
        for (int i = 0; i < app->n_entries; i++) files += strncmp(app->entries[i].rel, "a/file_", 7) == 0;
        if (files != 700) {
            fprintf(stderr, "[inspect_ui] FAIL big-folder: the tree shows %d of 700 files\n", files);
            ok = false;
        }
        char note[600];
        snprintf(note, sizeof(note), "%s/a/file_699.md", app->workspace_root);
        ok = check_undo(plat, app, note) && ok;
        ok = check_long_lists(plat, app, obs, out_dir) && ok;
    }
    if (ok && strcmp(name, "md-link-line-jump") == 0) {
        PrWidgetSlot *prev_sl = pr_ui_slot(&app->ui, pr_ui_hash("md_editor") ^ 0x98371EULL);
        if (strcmp(app->editor.rel_path, "SPEC.md") != 0 ||
            app->editor.highlight_line != 95 || app->editor.highlight_end_line != 98) {
            fprintf(stderr, "[inspect_ui] FAIL md-link-line-jump: expected SPEC.md lines 95-98, got '%s' lines %d-%d\n",
                    app->editor.rel_path, app->editor.highlight_line, app->editor.highlight_end_line);
            ok = false;
        } else if (prev_sl->scroll_y < 100.0f) {
            fprintf(stderr, "[inspect_ui] FAIL md-link-line-jump: expected Preview pane scrolled to line 95 (scroll_y=%.1f)\n",
                    (double)prev_sl->scroll_y);
            ok = false;
        }
    }
    if (ok) {
        printf("[inspect_ui] PASS %-24s (%dx%d @ %.0fx, %d widgets) -> %s\n",
               name, w, h, (double)scale, obs->count, png_path);
    }

    pr_app_destroy(app);
    free(obs);
    free(app);
    return ok;
}

int main(int argc, char **argv) {
    const char *out_dir = (argc >= 2) ? argv[1] : "/tmp/pr_inspect_ui";
    const char *only    = (argc >= 3) ? argv[2] : "all";
    float scale         = (argc >= 4 && strcmp(argv[3], "1") == 0) ? 1.0f : 2.0f;

    (void)mkdir(out_dir, 0755);

    PrPlatform *plat = pr_plat_create_headless(1480, 920, scale, "build/ui_rect.metallib");
    if (!plat) {
        fprintf(stderr, "[inspect_ui] SKIP: Metal device unavailable (exit 77)\n");
        return 77;
    }

    static const char *SCENARIOS[] = {
        "welcome",
        "narrow",
        "smallest-window",
        "smallest-window-next",
        "smallest-window-zoom",
        "editor-preview",
        "sessions-panel",
        "conversation-tools-diff",
        "composer-multiline",
        "text-selection",
        "markdown-chat",
        "streaming-tool-viz",
        "waiting-message",
        "command-palette",
        "file-viewer",
        "kv-inspector",
        "focus-mode",
        "tab-drag",
        "quick-open",
        "search-panel",
        "hex-viewer",
        "image-viewer",
        "files-context-menu",
        "hover-quick-peek",
        "unified-drag-drop",
        "move-folder-picker",
        "nano-created-file",
        "notice",
        "navigation",
        "small-panels",
        "big-folder",
        "md-link-line-jump",
    };
    const int n_sc = (int)(sizeof(SCENARIOS) / sizeof(SCENARIOS[0]));

    int ran = 0, failed = 0;
    for (int i = 0; i < n_sc; i++) {
        if (strcmp(only, "all") != 0 && strcmp(only, SCENARIOS[i]) != 0) continue;
        ran++;
        if (!run_scenario(plat, out_dir, SCENARIOS[i], scale)) failed++;
    }

    /* Editor conflict, reload, conflict-copy, and >2 MiB read-only unit assertions */
    if (strcmp(only, "all") == 0) {
        char ed_dir[512], rm_ed[600], ed_note[600], ed_big[600], conflict_out[1120];
        snprintf(ed_dir, sizeof(ed_dir), "%s/ed_conflict_check", out_dir);
        snprintf(rm_ed, sizeof(rm_ed), "rm -rf '%s'", ed_dir);
        (void)system(rm_ed);
        mkdir(ed_dir, 0755);
        snprintf(ed_note, sizeof(ed_note), "%s/note.md", ed_dir);
        FILE *ef = fopen(ed_note, "wb");
        if (ef) { fprintf(ef, "initial\n"); fclose(ef); }

        PrEditor ed;
        pr_editor_init(&ed);
        if (!pr_editor_load_file(&ed, ed_note, "note.md", 0)) failed++;
        pr_editor_insert_text(&ed, "user ", 5);
        /* Simulate Nano modifying the file on disk while user buffer is dirty */
        ef = fopen(ed_note, "wb");
        if (ef) { fprintf(ef, "nano edit on disk\n"); fclose(ef); }
        /* First save MUST refuse & flag conflict_on_disk without overwriting disk */
        if (pr_editor_save(&ed) || !ed.conflict_on_disk) {
            fprintf(stderr, "[inspect_ui] FAIL editor conflict guard: expected save refusal + conflict flag\n");
            failed++;
        }
        /* Conflict copy preserves user's edits safely on quit */
        if (!pr_editor_save_conflict_copy(&ed, conflict_out, sizeof(conflict_out)) ||
            strstr(conflict_out, "note.conflict.md") == NULL || access(conflict_out, R_OK) != 0) {
            fprintf(stderr, "[inspect_ui] FAIL editor conflict copy: '%s'\n", conflict_out);
            failed++;
        }
        /* Reload from disk clears conflict and restores Nano's disk content */
        if (!pr_editor_reload_from_disk(&ed) || ed.conflict_on_disk || ed.dirty ||
            strstr(ed.buf, "nano edit on disk") == NULL) {
            fprintf(stderr, "[inspect_ui] FAIL editor reload_from_disk\n");
            failed++;
        }
        /* >2 MiB file opens read-only and refuses edits & saves */
        snprintf(ed_big, sizeof(ed_big), "%s/big_3m.txt", ed_dir);
        ef = fopen(ed_big, "wb");
        if (ef) {
            char blk[4096];
            memset(blk, 'x', sizeof(blk));
            for (int k = 0; k < 600; k++) fwrite(blk, 1, sizeof(blk), ef); /* ~2.4 MiB */
            fclose(ef);
        }
        if (!pr_editor_load_file(&ed, ed_big, "big_3m.txt", 0) || !ed.read_only || !ed.truncated_on_load ||
            pr_editor_save(&ed) || pr_editor_save_force(&ed)) {
            fprintf(stderr, "[inspect_ui] FAIL editor >2 MiB read-only guard\n");
            failed++;
        }
        pr_editor_free(&ed);
    }

    pr_plat_destroy(plat);
    if (ran == 0) {
        fprintf(stderr, "[inspect_ui] Unknown scenario: %s\n", only);
        return 2;
    }
    if (failed > 0) {
        fprintf(stderr, "[inspect_ui] FAILED %d / %d scenarios\n", failed, ran);
        return 1;
    }
    printf("[inspect_ui] ALL %d SCENARIOS PASSED -> %s\n", ran, out_dir);
    return 0;
}
