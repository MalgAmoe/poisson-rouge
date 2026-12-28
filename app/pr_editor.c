// Poisson Rouge — Native Metal + CoreText Markdown Editor & Live Preview

#include "pr_editor.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static void undo_clear(PrEditor *ed) {
    for (int i = 0; i < ed->n_undo; i++) free(ed->undo[i].text);
    ed->n_undo = 0;
}

static void undo_push(PrEditor *ed) {
    if (!ed->buf) return;
    if (ed->n_undo >= PR_EDITOR_UNDO_MAX) {
        free(ed->undo[0].text);
        memmove(&ed->undo[0], &ed->undo[1], (PR_EDITOR_UNDO_MAX - 1) * sizeof(PrUndoSnap));
        ed->n_undo = PR_EDITOR_UNDO_MAX - 1;
    }
    char *cp = malloc(ed->len + 1);
    if (!cp) return;
    memcpy(cp, ed->buf, ed->len + 1);
    ed->undo[ed->n_undo++] = (PrUndoSnap){ .text = cp, .len = ed->len, .cursor = ed->cursor };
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

static void ed_insert(PrEditor *ed, const char *s, size_t n, double now_sec) {
    if (!s || n == 0) return;
    if (ed->sel_anchor != ed->cursor) ed_delete_selection(ed);
    if (!ed_reserve(ed, ed->len + n)) return;
    memmove(ed->buf + ed->cursor + n, ed->buf + ed->cursor, ed->len - ed->cursor + 1);
    memcpy(ed->buf + ed->cursor, s, n);
    ed->len += n;
    ed->cursor += n;
    ed->sel_anchor = ed->cursor;
    ed->dirty = true;
    ed->last_edit_t = now_sec;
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
    undo_clear(ed);
    free(ed->buf);
    memset(ed, 0, sizeof(*ed));
}

bool pr_editor_load_file(PrEditor *ed, const char *abs_path, const char *rel_path, int jump_line) {
    if (!ed || !abs_path || !abs_path[0]) return false;
    /* Save dirty buffer before switching files */
    if (ed->dirty && ed->abs_path[0]) (void)pr_editor_save(ed);

    FILE *f = fopen(abs_path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) sz = 0;
    if (sz > 2 * 1024 * 1024) sz = 2 * 1024 * 1024;

    if (!ed_reserve(ed, (size_t)sz + 64)) { fclose(f); return false; }
    size_t nr = (sz > 0) ? fread(ed->buf, 1, (size_t)sz, f) : 0;
    ed->buf[nr] = '\0';
    ed->len = nr;
    fclose(f);

    undo_clear(ed);
    snprintf(ed->abs_path, sizeof(ed->abs_path), "%s", abs_path);
    snprintf(ed->rel_path, sizeof(ed->rel_path), "%s", rel_path ? rel_path : abs_path);
    ed->is_markdown = has_md_ext(abs_path);
    if (!ed->is_markdown) ed->mode = PR_EDIT_SOURCE;
    else if (ed->mode == PR_EDIT_SOURCE && nr == 0) ed->mode = PR_EDIT_SPLIT;

    ed->cursor = 0;
    ed->sel_anchor = 0;
    ed->dirty = false;
    ed->highlight_line = jump_line;
    ed->pending_scroll_line = jump_line;

    if (jump_line > 1) {
        int ln = 1;
        for (size_t i = 0; i < ed->len; i++) {
            if (ln == jump_line) { ed->cursor = ed->sel_anchor = i; break; }
            if (ed->buf[i] == '\n') ln++;
        }
    }

    struct stat st;
    ed->disk_mtime = (stat(abs_path, &st) == 0) ? st.st_mtime : 0;
    return true;
}

bool pr_editor_save(PrEditor *ed) {
    if (!ed || !ed->abs_path[0] || !ed->buf) return false;
    FILE *f = fopen(ed->abs_path, "wb");
    if (!f) return false;
    bool ok = (ed->len == 0 || fwrite(ed->buf, 1, ed->len, f) == ed->len);
    fclose(f);
    if (ok) {
        ed->dirty = false;
        struct stat st;
        if (stat(ed->abs_path, &st) == 0) ed->disk_mtime = st.st_mtime;
    }
    return ok;
}

bool pr_editor_tick(PrEditor *ed, double now_sec) {
    if (!ed || !ed->abs_path[0]) return false;
    /* Auto-save after 1.5s idle when user modified the note */
    if (ed->dirty && ed->last_edit_t > 0.0 && (now_sec - ed->last_edit_t) >= 1.5) {
        (void)pr_editor_save(ed);
        return true;
    }
    /* Reload seamlessly if Nano (or an external editor) changed the file on disk */
    if (!ed->dirty && (now_sec - ed->last_stat_t) >= 0.8) {
        ed->last_stat_t = now_sec;
        struct stat st;
        if (stat(ed->abs_path, &st) == 0 && st.st_mtime != ed->disk_mtime) {
            size_t old_cur = ed->cursor;
            if (pr_editor_load_file(ed, ed->abs_path, ed->rel_path, 0)) {
                ed->cursor = ed->sel_anchor = (old_cur <= ed->len) ? old_cur : ed->len;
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

    PrScrollCtx sc = pr_ui_scroll_begin(ui, key ^ 0x5C8011ULL, r, clip, false);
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
                undo_push(ed);
                ed_insert(ed, e->text, strlen(e->text), now_sec);
                ev_out->modified = true;
                ui->events_taken[i] = true;
            } else if (e->kind == PR_EV_KEY_DOWN) {
                bool shift = (e->mods & PR_MOD_SHIFT) != 0;
                bool cmd   = (e->mods & PR_MOD_CMD) != 0;
                bool alt   = (e->mods & PR_MOD_ALT) != 0;
                bool ctrl  = (e->mods & PR_MOD_CTRL) != 0;
                if (e->key == PR_KEY_S && cmd) {
                    if (pr_editor_save(ed)) ev_out->saved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_Z && cmd) {
                    if (ed->n_undo > 0) {
                        PrUndoSnap snap = ed->undo[--ed->n_undo];
                        if (ed_reserve(ed, snap.len)) {
                            memcpy(ed->buf, snap.text, snap.len + 1);
                            ed->len = snap.len;
                            ed->cursor = ed->sel_anchor = (snap.cursor <= ed->len) ? snap.cursor : ed->len;
                            ed->dirty = true;
                            ed->last_edit_t = now_sec;
                            ev_out->modified = true;
                        }
                        free(snap.text);
                    }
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
                        if (e->key == PR_KEY_X) {
                            undo_push(ed);
                            ed_delete_selection(ed);
                            ed->dirty = true;
                            ed->last_edit_t = now_sec;
                            ev_out->modified = true;
                        }
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_V && cmd) {
                    char *ct = pr_plat_clipboard_get();
                    if (ct) {
                        undo_push(ed);
                        ed_insert(ed, ct, strlen(ct), now_sec);
                        free(ct);
                        ev_out->modified = true;
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_ENTER) {
                    undo_push(ed);
                    ed_insert(ed, "\n", 1, now_sec);
                    ev_out->modified = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_TAB) {
                    undo_push(ed);
                    ed_insert(ed, "  ", 2, now_sec);
                    ev_out->modified = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_BACKSPACE) {
                    if (ed->sel_anchor != ed->cursor) {
                        undo_push(ed);
                        ed_delete_selection(ed);
                        ed->dirty = true;
                        ed->last_edit_t = now_sec;
                        ev_out->modified = true;
                    } else if (ed->cursor > 0) {
                        undo_push(ed);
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
                        ed->dirty = true;
                        ed->last_edit_t = now_sec;
                        ev_out->modified = true;
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_DELETE) {
                    if (ed->sel_anchor != ed->cursor) {
                        undo_push(ed);
                        ed_delete_selection(ed);
                        ed->dirty = true;
                        ed->last_edit_t = now_sec;
                        ev_out->modified = true;
                    } else if (ed->cursor < ed->len) {
                        undo_push(ed);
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
                        ed->dirty = true;
                        ed->last_edit_t = now_sec;
                        ev_out->modified = true;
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
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y0, r.x0 + gutter_w, r.y1), pr_rgb(0x13161C), sc.clip, 0.0f, 0.0f, 0.5f);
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
            if (has_caret && focused) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + gutter_w + 1.0f, y - 1.0f, r.x1 - 4.0f, y + lh - 1.0f),
                                  pr_rgba(0xFFFFFF, 0.035f), sc.clip, 0.0f, 0.0f, 0.5f);
            } else if (lno == ed->highlight_line) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + gutter_w + 1.0f, y - 1.0f, r.x1 - 4.0f, y + lh - 1.0f),
                                  pr_rgba(0xE06C50, 0.16f), sc.clip, 0.0f, 0.0f, 0.5f);
            } else if (fq_len > 0 && ci_contains(ed->buf + off, ll, find_query, fq_len)) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + gutter_w + 1.0f, y - 1.0f, r.x1 - 4.0f, y + lh - 1.0f),
                                  pr_rgba(0xE5C07B, 0.16f), sc.clip, 0.0f, 0.0f, 0.5f);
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

/* ---------- Native Markdown Preview Renderer ---------- */

/* Strip inline **bold** / `code` markers for clean reading text while preserving [[links]] */
static void strip_md_inline(const char *src, size_t len, char *dst, size_t cap) {
    size_t w = 0;
    for (size_t i = 0; i < len && w + 1 < cap; i++) {
        if (i + 1 < len && ((src[i] == '*' && src[i + 1] == '*') || (src[i] == '_' && src[i + 1] == '_'))) {
            i++;
            continue;
        }
        if (src[i] == '`') continue;
        dst[w++] = src[i];
    }
    dst[w] = '\0';
}

static void draw_preview_pane(PrEditor *ed, PrUi *ui, uint64_t key, PrRect r, PrRect clip, PrEditorEvent *ev_out) {
    pr_plat_push_rect(ui->plat, r, pr_rgb(0x14171D), clip, 0.0f, 0.0f, 0.5f);
    PrScrollCtx sc = pr_ui_scroll_begin(ui, key ^ 0x98371EULL, r, clip, false);

    float pad = 20.0f;
    float max_w = pr_rect_w(r) - 2.0f * pad - 8.0f;
    if (max_w < 80.0f) max_w = 80.0f;
    float y = r.y0 + 16.0f - sc.scroll_y;

    bool in_code = false;
    size_t off = 0;
    int lno = 1;
    double now_sec = pr_plat_time_sec();

    while (off <= ed->len) {
        size_t le = line_end_of(ed->buf, ed->len, off);
        size_t ll = le - off;
        const char *ls = ed->buf + off;
        while (ll > 0 && ls[ll - 1] == '\r') ll--;

        if (ll >= 3 && ls[0] == '`' && ls[1] == '`' && ls[2] == '`') {
            in_code = !in_code;
            y += 6.0f;
        } else if (in_code) {
            float ch = pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.5f, max_w - 20.0f, ls, ll);
            if (ch < 16.0f) ch = 16.0f;
            PrRect cr = pr_rect(r.x0 + pad, y, r.x1 - pad - 8.0f, y + ch + 4.0f);
            uint64_t pk = key ^ ((uint64_t)lno * 0x517CC1B727220A95ULL);
            if ((cr.y1 >= sc.clip.y0 && cr.y0 <= sc.clip.y1) || ui->text_sel.owner_key == pk) {
                pr_plat_push_rect(ui->plat, cr, pr_rgb(0x0E1117), sc.clip, 2.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(cr.x0, cr.y0, cr.x0 + 2.5f, cr.y1), ui->theme.purple, sc.clip, 0.0f, 0.0f, 0.5f);
                if (ll > 0) {
                    pr_ui_draw_selectable_wrapped(ui, pk, PR_FONT_MONO, 11.5f, (PrVec2){cr.x0 + 10.0f, cr.y0 + 2.0f},
                                                  max_w - 20.0f, pr_rgb(0xC9D1D9), sc.clip, ls, ll);
                }
            }
            y += ch + 4.0f;
        } else if (ll == 0) {
            y += 10.0f;
        } else if (ll >= 3 && ((ls[0] == '-' && ls[1] == '-' && ls[2] == '-') ||
                               (ls[0] == '*' && ls[1] == '*' && ls[2] == '*'))) {
            if (y + 8.0f >= sc.clip.y0 && y <= sc.clip.y1) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + pad, y + 4.0f, r.x1 - pad - 8.0f, y + 5.0f),
                                  ui->theme.border, sc.clip, 0.0f, 0.0f, 0.5f);
            }
            y += 14.0f;
        } else if (ls[0] == '#') {
            int lvl = 0;
            while ((size_t)lvl < ll && ls[lvl] == '#' && lvl < 4) lvl++;
            const char *txt = ls + lvl;
            size_t tlen = ll - (size_t)lvl;
            while (tlen > 0 && *txt == ' ') { txt++; tlen--; }
            float hpt = (lvl == 1) ? 19.0f : (lvl == 2 ? 15.5f : 13.5f);
            PrColor hcol = (lvl == 1) ? ui->theme.text : (lvl == 2 ? ui->theme.blue : ui->theme.amber);
            y += (lvl == 1) ? 6.0f : 4.0f;
            uint64_t pk = key ^ ((uint64_t)lno * 0x517CC1B727220A95ULL);
            float hh = pr_ui_draw_selectable_wrapped(ui, pk, PR_FONT_UI_BOLD, hpt, (PrVec2){r.x0 + pad, y},
                                                     max_w, hcol, sc.clip, txt, tlen);
            y += hh + 4.0f;
            if (lvl == 1 && y >= sc.clip.y0 && y <= sc.clip.y1) {
                pr_plat_push_rect(ui->plat, pr_rect(r.x0 + pad, y, r.x1 - pad - 8.0f, y + 1.0f),
                                  pr_rgba(0xE06C50, 0.45f), sc.clip, 0.0f, 0.0f, 0.5f);
                y += 6.0f;
            }
        } else if (ls[0] == '>') {
            const char *txt = ls + 1;
            size_t tlen = ll - 1;
            if (tlen > 0 && *txt == ' ') { txt++; tlen--; }
            char clean[1024];
            strip_md_inline(txt, tlen, clean, sizeof(clean));
            float qh = pr_ui_measure_wrapped(ui, PR_FONT_UI, 12.5f, max_w - 20.0f, clean, strlen(clean));
            PrRect qr = pr_rect(r.x0 + pad, y, r.x1 - pad - 8.0f, y + qh + 10.0f);
            uint64_t pk = key ^ ((uint64_t)lno * 0x517CC1B727220A95ULL);
            if ((qr.y1 >= sc.clip.y0 && qr.y0 <= sc.clip.y1) || ui->text_sel.owner_key == pk) {
                pr_plat_push_rect(ui->plat, qr, pr_rgba(0x58A6FF, 0.07f), sc.clip, 3.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(qr.x0, qr.y0, qr.x0 + 3.0f, qr.y1), ui->theme.blue, sc.clip, 0.0f, 0.0f, 0.5f);
                pr_ui_draw_selectable_wrapped(ui, pk, PR_FONT_UI, 12.5f, (PrVec2){qr.x0 + 12.0f, qr.y0 + 5.0f},
                                              max_w - 20.0f, ui->theme.text_muted, sc.clip, clean, strlen(clean));
            }
            y += pr_rect_h(qr) + 6.0f;
        } else if (ll >= 6 && (ls[0] == '-' || ls[0] == '*') && ls[1] == ' ' && ls[2] == '[' &&
                   (ls[3] == ' ' || ls[3] == 'x' || ls[3] == 'X') && ls[4] == ']' && ls[5] == ' ') {
            /* Interactive Markdown task checkbox: click toggles [ ] <-> [x] in source! */
            bool checked = (ls[3] == 'x' || ls[3] == 'X');
            char clean[1024];
            strip_md_inline(ls + 6, ll - 6, clean, sizeof(clean));
            PrRect cb = pr_rect(r.x0 + pad + 2.0f, y + 2.0f, r.x0 + pad + 16.0f, y + 16.0f);
            if (cb.y1 >= sc.clip.y0 && cb.y0 <= sc.clip.y1) {
                uint64_t ck = key ^ ((uint64_t)lno * 0x9E3779B97F4A7C15ULL);
                PrUiSignal csig = pr_ui_interact(ui, ck, cb, sc.clip);
                if (csig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                if (csig.clicked) {
                    undo_push(ed);
                    ed->buf[off + 3] = checked ? ' ' : 'x';
                    ed->dirty = true;
                    ed->last_edit_t = now_sec;
                    ev_out->modified = true;
                    checked = !checked;
                }
                pr_plat_push_rect(ui->plat, cb, checked ? pr_rgba(0x4EC9B0, 0.25f) : ui->theme.bg_input, sc.clip, 3.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, cb, checked ? ui->theme.green : ui->theme.border, sc.clip, 3.0f, 1.0f, 0.5f);
                if (checked) {
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 10.0f, (PrVec2){cb.x0 + 3.0f, cb.y0},
                                      ui->theme.green, sc.clip, "v", 1);
                }
            }
            uint64_t pk = key ^ ((uint64_t)lno * 0x517CC1B727220A95ULL);
            float th = pr_ui_draw_selectable_wrapped(ui, pk, PR_FONT_UI, 13.0f, (PrVec2){r.x0 + pad + 24.0f, y},
                                                     max_w - 24.0f, checked ? ui->theme.text_dim : ui->theme.text,
                                                     sc.clip, clean, strlen(clean));
            y += th + 5.0f;
        } else {
            /* Normal paragraph or bullet item */
            float indent = 0.0f;
            const char *txt = ls;
            size_t tlen = ll;
            if (ll >= 2 && (ls[0] == '-' || ls[0] == '*') && ls[1] == ' ') {
                if (y + 14.0f >= sc.clip.y0 && y <= sc.clip.y1) {
                    pr_plat_push_rect(ui->plat, pr_rect(r.x0 + pad + 5.0f, y + 7.0f, r.x0 + pad + 10.0f, y + 12.0f),
                                      ui->theme.accent, sc.clip, 2.5f, 0.0f, 0.5f);
                }
                indent = 18.0f;
                txt = ls + 2;
                tlen = ll - 2;
            }
            char clean[1024];
            strip_md_inline(txt, tlen, clean, sizeof(clean));
            uint64_t pk = key ^ ((uint64_t)lno * 0x517CC1B727220A95ULL);
            float th = pr_ui_draw_selectable_wrapped(ui, pk, PR_FONT_UI, 13.0f, (PrVec2){r.x0 + pad + indent, y},
                                                     max_w - indent, ui->theme.text, sc.clip, clean, strlen(clean));
            y += th + 4.0f;

            /* Render clickable [[Wiki Link]] pills right below any line containing [[...]] */
            const char *q = ls;
            const char *lend = ls + ll;
            float px = r.x0 + pad + indent;
            bool any_wl = false;
            while (q + 4 <= lend) {
                if (q[0] == '[' && q[1] == '[') {
                    const char *cl = q + 2;
                    while (cl + 1 < lend && !(cl[0] == ']' && cl[1] == ']')) cl++;
                    if (cl + 1 < lend && cl[0] == ']' && cl[1] == ']') {
                        size_t wl_len = (size_t)(cl - (q + 2));
                        if (wl_len > 0 && wl_len < 120) {
                            char tgt[128], lbl[140];
                            memcpy(tgt, q + 2, wl_len);
                            tgt[wl_len] = '\0';
                            snprintf(lbl, sizeof(lbl), "[[%s]]", tgt);
                            float pw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 10.5f, lbl, strlen(lbl)) + 14.0f;
                            if (px + pw > r.x1 - pad - 8.0f && any_wl) { px = r.x0 + pad + indent; y += 22.0f; }
                            PrRect pr = pr_rect(px, y, px + pw, y + 19.0f);
                            uint64_t wk = key ^ ((uint64_t)(lno * 31 + (int)(q - ls)) * 0x9E3779B97F4A7C15ULL);
                            if (pr_ui_pill(ui, wk, pr, sc.clip, lbl, pr_rgba(0xB388FF, 0.16f), ui->theme.purple)) {
                                snprintf(ev_out->clicked_wikilink, sizeof(ev_out->clicked_wikilink), "%s", tgt);
                            }
                            px += pw + 6.0f;
                            any_wl = true;
                        }
                        q = cl + 2;
                        continue;
                    }
                }
                q++;
            }
            if (any_wl) y += 24.0f;
        }

        lno++;
        if (le >= ed->len) break;
        off = le + 1;
    }

    pr_ui_scroll_end(ui, &sc, (y + sc.scroll_y) - r.y0 + 36.0f);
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
