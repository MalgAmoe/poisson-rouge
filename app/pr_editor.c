// Poisson Rouge — Native Metal + CoreText Markdown Editor & Live Preview

#include "pr_editor.h"
#include "pr_fs.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Scroll areas of the two panes */
#define SOURCE_SCROLL  0x5C8011ULL
#define PREVIEW_SCROLL 0x98371EULL

static void undo_clear(PrUndoStack *st) {
    for (int i = 0; i < st->n; i++) free(st->v[i].text);
    st->n = 0;
}

static void undo_drop(PrUndoStack *st, int i) {
    free(st->v[i].text);
    memmove(&st->v[i], &st->v[i + 1], (size_t)(st->n - i - 1) * sizeof(PrUndoSnap));
    st->n--;
}

/* Adds the current text to `st` */
static bool undo_push(const PrEditor *ed, PrUndoStack *st) {
    if (!ed->buf) return false;
    if (st->n == st->cap) {
        int ncap = st->cap ? st->cap * 2 : 32;
        PrUndoSnap *v = realloc(st->v, (size_t)ncap * sizeof(PrUndoSnap));
        if (!v) return false;
        st->v = v;
        st->cap = ncap;
    }
    char *cp = malloc(ed->len + 1);
    if (!cp) return false;
    memcpy(cp, ed->buf, ed->len + 1);
    st->v[st->n++] = (PrUndoSnap){ .text = cp, .len = ed->len, .cursor = ed->cursor };
    size_t bytes = 0;
    for (int i = 0; i < st->n; i++) bytes += st->v[i].len;
    while (st->n > 1 && bytes > PR_EDITOR_UNDO_BYTES) {
        bytes -= st->v[0].len;
        undo_drop(st, 0);
    }
    return true;
}

/* Call before every change. Typing (or deleting) on from the same place without a pause is one step. */
static void undo_step(PrEditor *ed, PrEditKind kind, double now_sec) {
    undo_clear(&ed->redo);
    bool goes_on = kind != PR_EDIT_OTHER && kind == ed->edit_kind && ed->undo.n > 0 &&
                   ed->cursor == ed->edit_cursor && ed->sel_anchor == ed->cursor &&
                   now_sec - ed->last_edit_t < 1.0;
    if (!goes_on) (void)undo_push(ed, &ed->undo);
    ed->edit_kind = kind;
}

static bool ed_reserve(PrEditor *ed, size_t need) {
    if (need + 1 <= ed->cap) return true;
    size_t ncap = ed->cap ? ed->cap * 2 : 4096;
    while (ncap < need + 1) ncap *= 2;
    char *nb = realloc(ed->buf, ncap);
    if (!nb) return false;
    ed->buf = nb;
    ed->cap = ncap;
    return true;
}

static void ed_delete_selection(PrEditor *ed) {
    if (ed->sel_anchor == ed->cursor) return;
    size_t a = ed->sel_anchor < ed->cursor ? ed->sel_anchor : ed->cursor;
    size_t b = ed->sel_anchor > ed->cursor ? ed->sel_anchor : ed->cursor;
    if (b > ed->len) b = ed->len;
    memmove(ed->buf + a, ed->buf + b, ed->len - b + 1);
    ed->len -= (b - a);
    ed->cursor = a;
    ed->sel_anchor = a;
}

static void ed_mark_dirty(PrEditor *ed, double now_sec) {
    ed->dirty = true;
    ed->save_failed = false;
    ed->save_err[0] = '\0';
    ed->last_edit_t = now_sec;
    ed->edit_cursor = ed->cursor;
}

/* Puts back the last text of `from` and keeps the current one in `to` */
static void undo_swap(PrEditor *ed, PrUndoStack *from, PrUndoStack *to, double now_sec) {
    if (ed->read_only || from->n == 0) return;
    PrUndoSnap snap = from->v[from->n - 1];
    if (!ed_reserve(ed, snap.len) || !undo_push(ed, to)) return;
    memcpy(ed->buf, snap.text, snap.len + 1);
    ed->len = snap.len;
    ed->cursor = ed->sel_anchor = (snap.cursor <= ed->len) ? snap.cursor : ed->len;
    undo_drop(from, from->n - 1);
    ed->edit_kind = PR_EDIT_OTHER;
    ed_mark_dirty(ed, now_sec);
}

static void ed_insert(PrEditor *ed, const char *s, size_t n, double now_sec) {
    if (!ed || ed->read_only || !s || n == 0) return;
    if (ed->sel_anchor != ed->cursor) ed_delete_selection(ed);
    if (!ed_reserve(ed, ed->len + n)) return;
    memmove(ed->buf + ed->cursor + n, ed->buf + ed->cursor, ed->len - ed->cursor + 1);
    memcpy(ed->buf + ed->cursor, s, n);
    ed->len += n;
    ed->cursor += n;
    ed->sel_anchor = ed->cursor;
    ed_mark_dirty(ed, now_sec);
}

static bool has_md_ext(const char *p) {
    const char *dot = strrchr(p, '.');
    if (!dot) return false;
    return strcasecmp(dot, ".md") == 0 || strcasecmp(dot, ".markdown") == 0;
}

void pr_editor_init(PrEditor *ed) {
    memset(ed, 0, sizeof(*ed));
    ed->mode = PR_EDIT_SPLIT;
    ed_reserve(ed, 4096);
    if (ed->buf) ed->buf[0] = '\0';
}

void pr_editor_free(PrEditor *ed) {
    if (!ed) return;
    undo_clear(&ed->undo);
    undo_clear(&ed->redo);
    free(ed->undo.v);
    free(ed->redo.v);
    free(ed->buf);
    memset(ed, 0, sizeof(*ed));
}

bool pr_editor_load_file(PrEditor *ed, const char *abs_path, const char *rel_path, int jump_line) {
    if (!ed || !abs_path || !abs_path[0]) return false;
    /* Save dirty buffer before switching files; abort switch if save fails so edits aren't silently lost */
    if (ed->dirty && ed->abs_path[0] && !pr_editor_save(ed)) return false;

    FILE *f = fopen(abs_path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) sz = 0;
    const long max_edit_bytes = 2 * 1024 * 1024;
    bool oversized = (sz > max_edit_bytes);
    if (oversized) sz = max_edit_bytes;

    /* The same file again, for example after Nano changed it: undo brings the text from before back */
    bool same_file = (ed->abs_path[0] && strcmp(ed->abs_path, abs_path) == 0);
    bool kept = same_file && !ed->read_only && undo_push(ed, &ed->undo);

    if (!ed_reserve(ed, (size_t)sz + 64)) {
        if (kept) undo_drop(&ed->undo, ed->undo.n - 1);
        fclose(f);
        return false;
    }
    size_t nr = (sz > 0) ? fread(ed->buf, 1, (size_t)sz, f) : 0;
    ed->buf[nr] = '\0';
    ed->len = nr;
    fclose(f);

    if (kept) {
        const PrUndoSnap *before = &ed->undo.v[ed->undo.n - 1];
        if (before->len == nr && memcmp(before->text, ed->buf, nr) == 0) undo_drop(&ed->undo, ed->undo.n - 1);
        else undo_clear(&ed->redo);
    } else {
        undo_clear(&ed->undo);
        undo_clear(&ed->redo);
    }
    ed->edit_kind = PR_EDIT_OTHER;
    snprintf(ed->abs_path, sizeof(ed->abs_path), "%s", abs_path);
    snprintf(ed->rel_path, sizeof(ed->rel_path), "%s", rel_path ? rel_path : abs_path);
    ed->is_markdown = has_md_ext(abs_path);
    if (!ed->is_markdown) ed->mode = PR_EDIT_SOURCE;
    else if (ed->mode == PR_EDIT_SOURCE && nr == 0) ed->mode = PR_EDIT_SPLIT;

    ed->cursor = 0;
    ed->sel_anchor = 0;
    ed->dirty = false;
    ed->read_only = oversized;
    ed->truncated_on_load = oversized;
    ed->conflict_on_disk = false;
    ed->save_failed = false;
    ed->save_err[0] = '\0';
    ed->highlight_line = jump_line;
    ed->highlight_end_line = jump_line;
    ed->pending_scroll_line = jump_line;
    ed->pending_preview_scroll_line = (jump_line > 0) ? jump_line : (same_file ? 0 : -1);

    if (jump_line > 1) {
        int ln = 1;
        for (size_t i = 0; i < ed->len; i++) {
            if (ln == jump_line) { ed->cursor = ed->sel_anchor = i; break; }
            if (ed->buf[i] == '\n') ln++;
        }
    }

    struct stat st;
    if (stat(abs_path, &st) == 0) {
        ed->disk_mtime = st.st_mtime;
        ed->disk_mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
        ed->disk_size = (size_t)st.st_size;
    } else {
        ed->disk_mtime = 0;
        ed->disk_mtime_nsec = 0;
        ed->disk_size = 0;
    }
    return true;
}

static bool pr_editor_save_impl(PrEditor *ed, bool force) {
    if (!ed || !ed->abs_path[0] || !ed->buf || ed->read_only) return false;
    ed->save_failed = false;
    ed->save_err[0] = '\0';
    PrFileStamp exp = {
        .valid = (!force && ed->disk_mtime != 0),
        .mtime_sec = ed->disk_mtime,
        .mtime_nsec = ed->disk_mtime_nsec,
        .size = ed->disk_size,
    };
    PrFileStamp new_st = {0};
    PrWriteStatus wst = pr_fs_write_atomic(ed->abs_path, ed->buf, ed->len, false,
                                           exp.valid ? &exp : NULL, &new_st);
    if (wst == PR_WRITE_CONFLICT) {
        ed->conflict_on_disk = true;
        return false;
    }
    if (wst != PR_WRITE_OK) {
        ed->save_failed = true;
        snprintf(ed->save_err, sizeof(ed->save_err), "%s", strerror(errno));
        return false;
    }
    ed->dirty = false;
    ed->conflict_on_disk = false;
    ed->save_failed = false;
    ed->save_err[0] = '\0';
    if (new_st.valid) {
        ed->disk_mtime = new_st.mtime_sec;
        ed->disk_mtime_nsec = new_st.mtime_nsec;
        ed->disk_size = new_st.size;
    }
    return true;
}

bool pr_editor_save(PrEditor *ed) {
    return pr_editor_save_impl(ed, false);
}

bool pr_editor_save_force(PrEditor *ed) {
    return pr_editor_save_impl(ed, true);
}

bool pr_editor_save_conflict_copy(PrEditor *ed, char *out_path, size_t out_cap) {
    if (out_path && out_cap > 0) out_path[0] = '\0';
    if (!ed || !ed->abs_path[0] || !ed->buf || ed->read_only) return false;

    const char *slash = strrchr(ed->abs_path, '/');
    const char *dot = strrchr(ed->abs_path, '.');
    if (dot && slash && dot < slash) dot = NULL;

    char dst[1120];
    for (int attempt = 0; attempt < 100; attempt++) {
        char suf[24];
        if (attempt == 0) snprintf(suf, sizeof(suf), ".conflict");
        else              snprintf(suf, sizeof(suf), ".conflict-%d", attempt);
        if (dot) {
            size_t stem_len = (size_t)(dot - ed->abs_path);
            snprintf(dst, sizeof(dst), "%.*s%s%s", (int)stem_len, ed->abs_path, suf, dot);
        } else {
            snprintf(dst, sizeof(dst), "%s%s", ed->abs_path, suf);
        }
        if (access(dst, F_OK) != 0) break;
    }

    if (pr_fs_write_atomic(dst, ed->buf, ed->len, false, NULL, NULL) != PR_WRITE_OK) {
        return false;
    }
    ed->dirty = false;
    if (out_path && out_cap > 0) snprintf(out_path, out_cap, "%s", dst);
    return true;
}

bool pr_editor_reload_from_disk(PrEditor *ed) {
    if (!ed || !ed->abs_path[0]) return false;
    char abs_copy[1024], rel_copy[256];
    snprintf(abs_copy, sizeof(abs_copy), "%s", ed->abs_path);
    snprintf(rel_copy, sizeof(rel_copy), "%s", ed->rel_path);
    ed->dirty = false;
    ed->conflict_on_disk = false;
    ed->save_failed = false;
    ed->save_err[0] = '\0';
    return pr_editor_load_file(ed, abs_copy, rel_copy, 0);
}

bool pr_editor_tick(PrEditor *ed, double now_sec) {
    if (!ed || !ed->abs_path[0]) return false;
    /* Auto-save after 1.5s idle when user modified the note (refuses if disk changed or last save failed) */
    if (ed->dirty && !ed->read_only && !ed->conflict_on_disk && !ed->save_failed &&
        ed->last_edit_t > 0.0 && (now_sec - ed->last_edit_t) >= 1.5) {
        return pr_editor_save(ed);
    }
    /* Reload seamlessly if Nano (or an external editor) changed the file on disk */
    if (!ed->dirty && (now_sec - ed->last_stat_t) >= 0.8) {
        ed->last_stat_t = now_sec;
        struct stat st;
        if (stat(ed->abs_path, &st) == 0 &&
            (st.st_mtime != ed->disk_mtime ||
             (int64_t)st.st_mtimespec.tv_nsec != ed->disk_mtime_nsec ||
             (size_t)st.st_size != ed->disk_size)) {
            size_t old_cur = ed->cursor;
            if (pr_editor_load_file(ed, ed->abs_path, ed->rel_path, 0)) {
                size_t cur = (old_cur <= ed->len) ? old_cur : ed->len;
                while (cur > 0 && ((unsigned char)ed->buf[cur] & 0xC0u) == 0x80u) cur--;
                ed->cursor = ed->sel_anchor = cur;
                return true;
            }
        }
    }
    return false;
}

/* ---------- Line / Column Helpers ---------- */

static size_t line_start_of(const char *s, size_t pos) {
    while (pos > 0 && s[pos - 1] != '\n') pos--;
    return pos;
}

static size_t line_end_of(const char *s, size_t len, size_t pos) {
    while (pos < len && s[pos] != '\n') pos++;
    return pos;
}

static void move_vertical(PrEditor *ed, int delta_lines, bool keep_sel) {
    size_t ls = line_start_of(ed->buf, ed->cursor);
    size_t col = ed->cursor - ls;
    size_t target_ls = ls;
    if (delta_lines < 0) {
        for (int k = 0; k < -delta_lines && target_ls > 0; k++) {
            target_ls = line_start_of(ed->buf, target_ls - 1);
        }
    } else {
        for (int k = 0; k < delta_lines; k++) {
            size_t le = line_end_of(ed->buf, ed->len, target_ls);
            if (le >= ed->len) break;
            target_ls = le + 1;
        }
    }
    size_t target_le = line_end_of(ed->buf, ed->len, target_ls);
    size_t npos = target_ls + col;
    if (npos > target_le) npos = target_le;
    /* Align to UTF-8 lead byte */
    while (npos > target_ls && ((unsigned char)ed->buf[npos] & 0xC0u) == 0x80u) npos--;
    ed->cursor = npos;
    if (!keep_sel) ed->sel_anchor = ed->cursor;
}

static bool ci_contains(const char *s, size_t slen, const char *q, size_t qlen) {
    if (!q || qlen == 0 || slen < qlen) return false;
    for (size_t i = 0; i + qlen <= slen; i++) {
        size_t k = 0;
        while (k < qlen && tolower((unsigned char)s[i + k]) == tolower((unsigned char)q[k])) k++;
        if (k == qlen) return true;
    }
    return false;
}

/* ---------- Source Pane Renderer & Input ---------- */

static bool ed_is_word(unsigned char c) {
    return isalnum(c) || c == '_' || c >= 0x80u;
}

static size_t ed_word_prev(const char *s, size_t pos) {
    size_t p = pos;
    while (p > 0) {
        size_t prev = p - 1;
        while (prev > 0 && ((unsigned char)s[prev] & 0xC0u) == 0x80u) prev--;
        if (ed_is_word((unsigned char)s[prev])) break;
        p = prev;
    }
    while (p > 0) {
        size_t prev = p - 1;
        while (prev > 0 && ((unsigned char)s[prev] & 0xC0u) == 0x80u) prev--;
        if (!ed_is_word((unsigned char)s[prev])) break;
        p = prev;
    }
    return p;
}

static size_t ed_word_next(const char *s, size_t len, size_t pos) {
    size_t p = pos;
    while (p < len && !ed_is_word((unsigned char)s[p])) {
        p++;
        while (p < len && ((unsigned char)s[p] & 0xC0u) == 0x80u) p++;
    }
    while (p < len && ed_is_word((unsigned char)s[p])) {
        p++;
        while (p < len && ((unsigned char)s[p] & 0xC0u) == 0x80u) p++;
    }
    return p;
}

static void draw_source_pane(PrEditor *ed, PrUi *ui, uint64_t key, PrRect r, PrRect clip,
                             const char *find_query, PrEditorEvent *ev_out) {
    PrUiSignal sig = pr_ui_interact(ui, key, r, clip);
    if (sig.hovered || sig.dragging) pr_plat_set_cursor(ui->plat, PR_CURSOR_IBEAM);
    if (sig.pressed) ui->focus_key = key;

    bool focused = (ui->focus_key == key);
    float pt = 12.5f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, pt);
    float lh = fm.line_height + 2.0f;
    float gutter_w = 46.0f;

    PrScrollCtx sc = pr_ui_scroll_begin(ui, key ^ SOURCE_SCROLL, r, clip, false);
    if (ed->pending_scroll_line > 0) {
        PrWidgetSlot *sl = pr_ui_slot(ui, sc.key);
        float ty = (float)(ed->pending_scroll_line - 4) * lh;
        if (ty < 0.0f) ty = 0.0f;
        sl->scroll_target_y = ty;
        sl->scroll_y = ty;
        sc.scroll_y = ty;
        ed->pending_scroll_line = 0;
    }

    double now_sec = pr_plat_time_sec();

    /* Handle keyboard editing when focused */
    if (focused) {
        for (size_t i = 0; i < ui->n_events; i++) {
            if (ui->events_taken[i]) continue;
            PrEvent *e = &ui->events[i];
            if (e->kind == PR_EV_TEXT) {
                if (!ed->read_only) {
                    undo_step(ed, PR_EDIT_TYPE, now_sec);
                    ed_insert(ed, e->text, strlen(e->text), now_sec);
                }
                ui->events_taken[i] = true;
            } else if (e->kind == PR_EV_KEY_DOWN) {
                bool shift = (e->mods & PR_MOD_SHIFT) != 0;
                bool cmd   = (e->mods & PR_MOD_CMD) != 0;
                bool alt   = (e->mods & PR_MOD_ALT) != 0;
                bool ctrl  = (e->mods & PR_MOD_CTRL) != 0;
                if (e->key == PR_KEY_S && cmd) {
                    if (!ed->read_only) {
                        bool saved = ed->conflict_on_disk ? pr_editor_save_force(ed) : pr_editor_save(ed);
                        if (saved) ev_out->saved = true;
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_Z && cmd) {
                    if (shift) undo_swap(ed, &ed->redo, &ed->undo, now_sec);
                    else       undo_swap(ed, &ed->undo, &ed->redo, now_sec);
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_A && cmd) {
                    ed->sel_anchor = 0;
                    ed->cursor = ed->len;
                    ui->events_taken[i] = true;
                } else if ((e->key == PR_KEY_C || e->key == PR_KEY_X) && cmd) {
                    size_t a = ed->sel_anchor < ed->cursor ? ed->sel_anchor : ed->cursor;
                    size_t b = ed->sel_anchor > ed->cursor ? ed->sel_anchor : ed->cursor;
                    if (b > a) {
                        pr_plat_clipboard_set(ed->buf + a, b - a);
                        if (e->key == PR_KEY_X && !ed->read_only) {
                            undo_step(ed, PR_EDIT_OTHER, now_sec);
                            ed_delete_selection(ed);
                            ed_mark_dirty(ed, now_sec);
                        }
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_V && cmd) {
                    if (!ed->read_only) {
                        char *ct = pr_plat_clipboard_get();
                        if (ct) {
                            undo_step(ed, PR_EDIT_OTHER, now_sec);
                            ed_insert(ed, ct, strlen(ct), now_sec);
                            free(ct);
                        }
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_ENTER) {
                    if (!ed->read_only) {
                        undo_step(ed, PR_EDIT_OTHER, now_sec);
                        ed_insert(ed, "\n", 1, now_sec);
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_TAB) {
                    if (!ed->read_only) {
                        undo_step(ed, PR_EDIT_OTHER, now_sec);
                        ed_insert(ed, "  ", 2, now_sec);
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_BACKSPACE) {
                    if (!ed->read_only) {
                        if (ed->sel_anchor != ed->cursor) {
                            undo_step(ed, PR_EDIT_OTHER, now_sec);
                            ed_delete_selection(ed);
                            ed_mark_dirty(ed, now_sec);
                        } else if (ed->cursor > 0) {
                            undo_step(ed, PR_EDIT_DELETE, now_sec);
                            size_t prev = ed->cursor - 1;
                            if (cmd) {
                                prev = line_start_of(ed->buf, ed->cursor);
                                if (prev == ed->cursor && prev > 0) prev--;
                            } else if (alt) {
                                prev = ed_word_prev(ed->buf, ed->cursor);
                            } else {
                                while (prev > 0 && ((unsigned char)ed->buf[prev] & 0xC0u) == 0x80u) prev--;
                            }
                            memmove(ed->buf + prev, ed->buf + ed->cursor, ed->len - ed->cursor + 1);
                            ed->len -= (ed->cursor - prev);
                            ed->cursor = ed->sel_anchor = prev;
                            ed_mark_dirty(ed, now_sec);
                        }
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_DELETE) {
                    if (!ed->read_only) {
                        if (ed->sel_anchor != ed->cursor) {
                            undo_step(ed, PR_EDIT_OTHER, now_sec);
                            ed_delete_selection(ed);
                            ed_mark_dirty(ed, now_sec);
                        } else if (ed->cursor < ed->len) {
                            undo_step(ed, PR_EDIT_DELETE, now_sec);
                            size_t nxt = ed->cursor + 1;
                            if (cmd) {
                                nxt = line_end_of(ed->buf, ed->len, ed->cursor);
                                if (nxt == ed->cursor && nxt < ed->len) nxt++;
                            } else if (alt) {
                                nxt = ed_word_next(ed->buf, ed->len, ed->cursor);
                            } else {
                                while (nxt < ed->len && ((unsigned char)ed->buf[nxt] & 0xC0u) == 0x80u) nxt++;
                            }
                            memmove(ed->buf + ed->cursor, ed->buf + nxt, ed->len - nxt + 1);
                            ed->len -= (nxt - ed->cursor);
                            ed_mark_dirty(ed, now_sec);
                        }
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_LEFT) {
                    if (cmd) {
                        ed->cursor = line_start_of(ed->buf, ed->cursor);
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (alt) {
                        ed->cursor = ed_word_prev(ed->buf, ed->cursor);
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (!shift && ed->sel_anchor != ed->cursor) {
                        ed->cursor = ed->sel_anchor = (ed->cursor < ed->sel_anchor) ? ed->cursor : ed->sel_anchor;
                    } else if (ed->cursor > 0) {
                        ed->cursor--;
                        while (ed->cursor > 0 && ((unsigned char)ed->buf[ed->cursor] & 0xC0u) == 0x80u) ed->cursor--;
                        if (!shift) ed->sel_anchor = ed->cursor;
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_RIGHT) {
                    if (cmd) {
                        ed->cursor = line_end_of(ed->buf, ed->len, ed->cursor);
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (alt) {
                        ed->cursor = ed_word_next(ed->buf, ed->len, ed->cursor);
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (!shift && ed->sel_anchor != ed->cursor) {
                        ed->cursor = ed->sel_anchor = (ed->cursor > ed->sel_anchor) ? ed->cursor : ed->sel_anchor;
                    } else if (ed->cursor < ed->len) {
                        ed->cursor++;
                        while (ed->cursor < ed->len && ((unsigned char)ed->buf[ed->cursor] & 0xC0u) == 0x80u) ed->cursor++;
                        if (!shift) ed->sel_anchor = ed->cursor;
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_UP) {
                    if (cmd) {
                        ed->cursor = 0;
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else {
                        move_vertical(ed, -1, shift);
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_DOWN) {
                    if (cmd) {
                        ed->cursor = ed->len;
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else {
                        move_vertical(ed, 1, shift);
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_PAGE_UP) {
                    move_vertical(ed, -20, shift);
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_PAGE_DOWN) {
                    move_vertical(ed, 20, shift);
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_HOME || (e->key == PR_KEY_A && ctrl)) {
                    ed->cursor = line_start_of(ed->buf, ed->cursor);
                    if (!shift) ed->sel_anchor = ed->cursor;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_END || (e->key == PR_KEY_E && ctrl)) {
                    ed->cursor = line_end_of(ed->buf, ed->len, ed->cursor);
                    if (!shift) ed->sel_anchor = ed->cursor;
                    ui->events_taken[i] = true;
                }
            }
        }
    }

    /* Click-to-place caret (and drag / double-click word / triple-click line selection) on any visible line */
    if (sig.pressed || sig.dragging) {
        if (sig.pressed) ui->text_sel.owner_key = 0;
        int target_ln = (int)floorf((ui->mouse.y - (r.y0 + 10.0f - sc.scroll_y)) / lh) + 1;
        if (target_ln < 1) target_ln = 1;
        size_t p = 0;
        int cur_ln = 1;
        while (p < ed->len && cur_ln < target_ln) {
            if (ed->buf[p] == '\n') cur_ln++;
            p++;
        }
        size_t le = line_end_of(ed->buf, ed->len, p);
        float rel_x = ui->mouse.x - (r.x0 + gutter_w + 10.0f);
        size_t best = p;
        if (rel_x > 0.0f) {
            size_t scan = p;
            while (scan < le) {
                size_t nxt = scan + 1;
                while (nxt < le && ((unsigned char)ed->buf[nxt] & 0xC0u) == 0x80u) nxt++;
                float w = pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + p, nxt - p);
                if (w > rel_x + fm.mono_advance * 0.4f) break;
                best = nxt;
                scan = nxt;
            }
        }
        if (sig.pressed) {
            if (ui->mouse_clicks >= 3) {
                ed->sel_anchor = p;
                ed->cursor = le;
            } else if (ui->mouse_clicks == 2 && p < le) {
                size_t wa = best, wb = best;
                if (wa >= le && wa > p) wa--;
                while (wa > p && (isalnum((unsigned char)ed->buf[wa - 1]) || ed->buf[wa - 1] == '_')) wa--;
                while (wb < le && (isalnum((unsigned char)ed->buf[wb]) || ed->buf[wb] == '_')) wb++;
                ed->sel_anchor = wa;
                ed->cursor = wb;
            } else {
                ed->cursor = best;
                if (!(ui->mouse_mods & PR_MOD_SHIFT)) ed->sel_anchor = best;
            }
        } else if (sig.dragging && ui->mouse_clicks <= 1) {
            ed->cursor = best;
        }
    }

    /* Gutter background */
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y0, r.x0 + gutter_w, r.y1), ui->theme.bg_sidebar, sc.clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(r.x0 + gutter_w, r.y0, r.x0 + gutter_w + 1.0f, r.y1), ui->theme.border, sc.clip, 0.0f, 0.0f, 0.5f);

    /* Render lines */
    size_t sel_a = ed->sel_anchor < ed->cursor ? ed->sel_anchor : ed->cursor;
    size_t sel_b = ed->sel_anchor > ed->cursor ? ed->sel_anchor : ed->cursor;
    size_t fq_len = (find_query && find_query[0]) ? strlen(find_query) : 0;

    float y = r.y0 + 10.0f - sc.scroll_y;
    float code_x = r.x0 + gutter_w + 10.0f;
    PrRect code_clip = pr_rect_intersect(pr_rect(r.x0 + gutter_w + 2.0f, r.y0, r.x1 - 6.0f, r.y1), sc.clip);
    int lno = 1;
    size_t off = 0;
    for (;;) {
        size_t le = line_end_of(ed->buf, ed->len, off);
        size_t ll = le - off;
        bool has_caret = (ed->cursor >= off && ed->cursor <= le);

        if (y + lh >= sc.clip.y0 && y <= sc.clip.y1) {
            int hl_end = (ed->highlight_end_line >= ed->highlight_line) ? ed->highlight_end_line : ed->highlight_line;
            if (ed->highlight_line > 0 && lno >= ed->highlight_line && lno <= hl_end) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + gutter_w + 1.0f, y - 1.0f, r.x1 - 4.0f, y + lh - 1.0f),
                                  pr_rgba(0xEB5E43, 0.16f), sc.clip, 0.0f, 0.0f, 0.5f);
            } else if (has_caret && focused) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + gutter_w + 1.0f, y - 1.0f, r.x1 - 4.0f, y + lh - 1.0f),
                                  pr_rgba(0x7EB0F5, 0.06f), sc.clip, 0.0f, 0.0f, 0.5f);
            } else if (fq_len > 0 && ci_contains(ed->buf + off, ll, find_query, fq_len)) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + gutter_w + 1.0f, y - 1.0f, r.x1 - 4.0f, y + lh - 1.0f),
                                  pr_rgba(0xECC276, 0.16f), sc.clip, 0.0f, 0.0f, 0.5f);
            }

            /* Selection highlight on this line */
            if (sel_b > sel_a && sel_b > off && sel_a < le) {
                size_t sa = (sel_a > off) ? sel_a : off;
                size_t sb = (sel_b < le)  ? sel_b : le;
                float sx0 = code_x + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + off, sa - off);
                float sx1 = code_x + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + off, sb - off);
                if (sx1 <= sx0 + 2.0f) sx1 = sx0 + fm.mono_advance;
                pr_plat_push_rect(ui->plat, pr_rect(sx0, y, sx1, y + lh - 2.0f),
                                  pr_rgba(0x58A6FF, 0.28f), code_clip, 2.0f, 0.0f, 0.5f);
            }

            /* Line number */
            char lbuf[16];
            snprintf(lbuf, sizeof(lbuf), "%4d", lno);
            pr_plat_draw_text(ui->plat, PR_FONT_MONO, 10.5f, (PrVec2){r.x0 + 6.0f, y + 1.0f},
                              has_caret ? ui->theme.text_muted : ui->theme.text_dim, sc.clip, lbuf, strlen(lbuf));

            /* Markdown-aware syntax tinting in Source view */
            if (ll > 0) {
                PrColor col = ui->theme.text;
                PrFontKind fk = PR_FONT_MONO;
                const char *ls = ed->buf + off;
                if (ed->is_markdown) {
                    if (ls[0] == '#') { col = ui->theme.blue; fk = PR_FONT_MONO_BOLD; }
                    else if (ls[0] == '>') col = ui->theme.amber;
                    else if (ll >= 3 && ls[0] == '`' && ls[1] == '`' && ls[2] == '`') col = ui->theme.purple;
                    else if ((ll >= 2 && (ls[0] == '-' || ls[0] == '*') && ls[1] == ' ')) col = pr_rgb(0xC9D1D9);
                } else {
                    if (ll >= 2 && ((ls[0] == '/' && ls[1] == '/') || ls[0] == '#')) col = ui->theme.text_dim;
                }
                pr_plat_draw_text(ui->plat, fk, pt, (PrVec2){code_x, y}, col, code_clip, ls, ll);
            }

            /* Caret beam */
            if (has_caret && focused) {
                float cx = code_x + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + off, ed->cursor - off);
                pr_plat_push_rect(ui->plat, pr_rect(cx, y, cx + 2.0f, y + fm.line_height),
                                  ui->theme.accent, code_clip, 0.0f, 0.0f, 0.5f);
            }
        }
        y += lh;
        lno++;
        if (le >= ed->len) break;
        off = le + 1;
    }

    pr_ui_scroll_end(ui, &sc, (float)lno * lh + 48.0f);
}

/* ---------- Native Markdown Preview Renderer (delegates to shared pr_ui_draw_markdown) ---------- */

static void draw_preview_pane(PrEditor *ed, PrUi *ui, uint64_t key, PrRect r, PrRect clip, PrEditorEvent *ev_out) {
    pr_plat_push_rect(ui->plat, r, ui->theme.bg_panel, clip, 0.0f, 0.0f, 0.5f);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, key ^ PREVIEW_SCROLL, r, clip, false);
    if (ed->pending_preview_scroll_line < 0) {
        PrWidgetSlot *sl = pr_ui_slot(ui, sc.key);
        sl->scroll_target_y = sl->scroll_y = 0.0f;
        sc.scroll_y = 0.0f;
        ed->pending_preview_scroll_line = 0;
    }

    float pad = 24.0f;
    float avail_w = pr_rect_w(r) - 2.0f * pad - 8.0f;
    float max_w = (ed->mode == PR_EDIT_PREVIEW && avail_w > 740.0f) ? 740.0f : avail_w;
    if (max_w < 80.0f) max_w = 80.0f;
    float x0 = r.x0 + floorf(0.5f * (pr_rect_w(r) - max_w));

    PrMdState mds = {
        .enable_checkboxes  = true,
        .enable_wikilinks   = true,
        .enable_code_copy   = true,
        .highlight_line     = ed->highlight_line,
        .highlight_end_line = ed->highlight_end_line,
    };
    float content_h = pr_ui_draw_markdown(
        ui, key ^ 0x4D445056ULL, (PrVec2){x0, r.y0 + 20.0f - sc.scroll_y},
        max_w, sc.clip, ed->buf, ed->len, &mds
    );

    if (ed->pending_preview_scroll_line > 0) {
        if (mds.highlight_y >= 0.0f) {
            PrWidgetSlot *sl = pr_ui_slot(ui, sc.key);
            float ty = mds.highlight_y - 48.0f;
            if (ty < 0.0f) ty = 0.0f;
            sl->scroll_target_y = sl->scroll_y = ty;
            pr_plat_request_anim(ui->plat);
        }
        ed->pending_preview_scroll_line = 0;
    }

    if (!ed->read_only && mds.toggled_check_off >= 0 && (size_t)mds.toggled_check_off < ed->len) {
        size_t co = (size_t)mds.toggled_check_off;
        if (ed->buf[co] == ' ' || ed->buf[co] == 'x' || ed->buf[co] == 'X') {
            undo_step(ed, PR_EDIT_OTHER, pr_plat_time_sec());
            ed->buf[co] = (ed->buf[co] == ' ') ? 'x' : ' ';
            ed_mark_dirty(ed, pr_plat_time_sec());
        }
    }
    if (mds.clicked_wikilink[0]) {
        snprintf(ev_out->clicked_wikilink, sizeof(ev_out->clicked_wikilink), "%s", mds.clicked_wikilink);
    }
    if (mds.hovered_wikilink[0]) {
        snprintf(ev_out->hovered_wikilink, sizeof(ev_out->hovered_wikilink), "%s", mds.hovered_wikilink);
        ev_out->hovered_wikilink_rect = mds.hovered_wikilink_rect;
    }
    if (mds.clicked_link[0]) {
        snprintf(ev_out->clicked_link, sizeof(ev_out->clicked_link), "%s", mds.clicked_link);
    }
    if (mds.hovered_link[0]) {
        snprintf(ev_out->hovered_link, sizeof(ev_out->hovered_link), "%s", mds.hovered_link);
        ev_out->hovered_link_rect = mds.hovered_link_rect;
    }

    pr_ui_scroll_end(ui, &sc, content_h + 52.0f);
}

void pr_editor_insert_text(PrEditor *ed, const char *utf8, size_t len) {
    if (!ed || ed->read_only || !ed->buf || !utf8 || len == 0) return;
    undo_step(ed, PR_EDIT_OTHER, pr_plat_time_sec());
    ed_delete_selection(ed);
    ed_insert(ed, utf8, len, pr_plat_time_sec());
}

PrEditorPos pr_editor_get_pos(const PrEditor *ed, PrUi *ui, uint64_t key) {
    return (PrEditorPos){
        .cursor    = ed->cursor,
        .source_y  = pr_ui_slot(ui, key ^ SOURCE_SCROLL)->scroll_target_y,
        .preview_y = pr_ui_slot(ui, key ^ PREVIEW_SCROLL)->scroll_target_y,
    };
}

void pr_editor_set_pos(PrEditor *ed, PrUi *ui, uint64_t key, PrEditorPos pos) {
    size_t c = (pos.cursor <= ed->len) ? pos.cursor : ed->len; /* the file may be shorter now */
    while (c > 0 && c < ed->len && ((unsigned char)ed->buf[c] & 0xC0u) == 0x80u) c--;
    ed->cursor = ed->sel_anchor = c;
    ed->pending_scroll_line = ed->pending_preview_scroll_line = 0;
    PrWidgetSlot *src = pr_ui_slot(ui, key ^ SOURCE_SCROLL);
    src->scroll_y = src->scroll_target_y = pos.source_y;
    PrWidgetSlot *prev = pr_ui_slot(ui, key ^ PREVIEW_SCROLL);
    prev->scroll_y = prev->scroll_target_y = pos.preview_y;
}

PrEditorEvent pr_editor_draw(PrEditor *ed, PrUi *ui, uint64_t key, PrRect r, PrRect clip,
                             const char *find_query) {
    PrEditorEvent ev = {0};
    if (!ed || !ed->buf) return ev;

    if (!ed->is_markdown || ed->mode == PR_EDIT_SOURCE) {
        draw_source_pane(ed, ui, key, r, clip, find_query, &ev);
    } else if (ed->mode == PR_EDIT_PREVIEW) {
        draw_preview_pane(ed, ui, key, r, clip, &ev);
    } else {
        /* Split: live Markdown Source (left) | live rendered Preview (right) */
        float mid = floorf(r.x0 + pr_rect_w(r) * 0.5f);
        PrRect left_r  = pr_rect(r.x0, r.y0, mid - 1.0f, r.y1);
        PrRect right_r = pr_rect(mid + 1.0f, r.y0, r.x1, r.y1);
        draw_source_pane(ed, ui, key, left_r, pr_rect_intersect(left_r, clip), find_query, &ev);
        pr_plat_push_rect(ui->plat, pr_rect(mid - 1.0f, r.y0, mid + 1.0f, r.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
        draw_preview_pane(ed, ui, key, right_r, pr_rect_intersect(right_r, clip), &ev);
    }
    return ev;
}
