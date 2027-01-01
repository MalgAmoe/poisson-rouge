#include "pr_ui.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static PrTheme theme_rad_dark(void) {
    PrTheme t;
    /* Oceanic midnight-blue palette harmonized with Poisson Rouge coral-red (#EB5E43) */
    t.bg_sidebar   = pr_rgb(0x0D1523);
    t.bg_panel     = pr_rgb(0x131E30);
    t.bg_header    = pr_rgb(0x0F1828);
    t.bg_card      = pr_rgb(0x1B2A42);
    t.bg_input     = pr_rgb(0x0A111C);
    t.bg_hover     = pr_rgba(0x7EB0F5, 0.09f);
    t.bg_active    = pr_rgba(0x7EB0F5, 0.16f);
    t.border       = pr_rgba(0x7DAEE8, 0.13f);
    t.accent       = pr_rgb(0xEB5E43); /* Poisson Rouge coral-red */
    t.blue         = pr_rgb(0x6EB8FF);
    t.amber        = pr_rgb(0xECC276);
    t.green        = pr_rgb(0x4FD1B8);
    t.purple       = pr_rgb(0xB69AF7);
    t.red          = pr_rgb(0xF06E6A);
    t.text         = pr_rgb(0xEDF3FA); /* cool moonlight off-white */
    t.text_muted   = pr_rgb(0x94ACC9);
    t.text_dim     = pr_rgb(0x5C7594);
    return t;
}

uint64_t pr_ui_hash(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    if (!s) return h;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

PrWidgetSlot *pr_ui_slot(PrUi *ui, uint64_t key) {
    uint32_t mask = PR_UI_STATE_CAP - 1u;
    uint32_t idx = (uint32_t)(key & mask);
    for (uint32_t i = 0; i < PR_UI_STATE_CAP; i++) {
        PrWidgetSlot *s = &ui->slots[(idx + i) & mask];
        if (!s->used) {
            memset(s, 0, sizeof(*s));
            s->key = key;
            s->used = true;
            s->stick_bottom = true;
            return s;
        }
        if (s->key == key) return s;
    }
    return &ui->slots[0];
}

void pr_ui_init(PrUi *ui, PrPlatform *plat) {
    memset(ui, 0, sizeof(*ui));
    ui->plat = plat;
    ui->theme = theme_rad_dark();
}

void pr_ui_obs_record(PrUi *ui, const char *kind, const char *label, PrRect r, PrRect clip, bool active) {
    if (!ui || !ui->obs || ui->obs->count >= PR_UI_MAX_OBS) return;
    PrUiObsItem *it = &ui->obs->items[ui->obs->count++];
    snprintf(it->kind, sizeof(it->kind), "%s", kind ? kind : "");
    snprintf(it->label, sizeof(it->label), "%s", label ? label : "");
    it->rect = r;
    it->visible_rect = pr_rect_intersect(pr_rect_intersect(r, clip), ui->viewport);
    it->active = active;
}

void pr_ui_begin_frame(PrUi *ui, float dt) {
    if (ui->obs) ui->obs->count = 0;
    ui->dt = dt;
    PrVec2 vp = pr_plat_viewport(ui->plat);
    ui->viewport = pr_rect(0.0f, 0.0f, vp.x, vp.y);
    ui->mouse = pr_plat_mouse_pos(ui->plat);
    ui->mouse_down = pr_plat_mouse_down(ui->plat, 0);
    ui->mouse_released = false;
    ui->scroll_delta = (PrVec2){0.0f, 0.0f};
    ui->blacklist_rect = pr_rect(0.0f, 0.0f, 0.0f, 0.0f);

    ui->n_events = pr_plat_pop_events(ui->plat, ui->events, 64);
    memset(ui->events_taken, 0, sizeof(ui->events_taken));
    for (size_t i = 0; i < ui->n_events; i++) {
        PrEvent *e = &ui->events[i];
        if (e->kind == PR_EV_MOUSE_DOWN && e->button == 0) {
            ui->mouse_clicks = (e->clicks > 0) ? e->clicks : 1;
            ui->mouse_mods = e->mods;
        }
        if (e->kind == PR_EV_MOUSE_UP && e->button == 0)   ui->mouse_released = true;
        if (e->kind == PR_EV_SCROLL) {
            ui->scroll_delta.x += e->scroll.x;
            ui->scroll_delta.y += e->scroll.y;
        }
    }
    if (!ui->mouse_down && ui->active_key == PR_UI_EXTERNAL_KEY) {
        ui->active_key = 0;
    }
}

void pr_ui_end_frame(PrUi *ui) {
    /* RAD external_key guard: mouse press on empty background blocks accidental drag-over clicks */
    if (ui->active_key == 0) {
        for (size_t i = 0; i < ui->n_events; i++) {
            if (!ui->events_taken[i] && ui->events[i].kind == PR_EV_MOUSE_DOWN && ui->events[i].button == 0) {
                ui->active_key = PR_UI_EXTERNAL_KEY;
                ui->text_sel.owner_key = 0;
                break;
            }
        }
    }
    if (ui->mouse_released || !ui->mouse_down) {
        ui->active_key = 0;
    }
}

void pr_ui_set_blacklist(PrUi *ui, PrRect r) {
    ui->blacklist_rect = r;
}

static bool point_in_ui_rect(const PrUi *ui, PrRect hit, PrVec2 p) {
    if (pr_rect_w(ui->blacklist_rect) > 0.0f && pr_rect_h(ui->blacklist_rect) > 0.0f &&
        pr_rect_contains(ui->blacklist_rect, p)) {
        return false;
    }
    return pr_rect_contains(hit, p);
}

PrUiSignal pr_ui_interact(PrUi *ui, uint64_t key, PrRect r, PrRect clip) {
    PrUiSignal sig = {0};
    if (!key) return sig;
    PrRect hit = pr_rect_intersect(pr_rect_intersect(r, clip), ui->viewport);

    bool can_hover = (ui->active_key == 0 || ui->active_key == key);
    if (can_hover && point_in_ui_rect(ui, hit, ui->mouse)) {
        sig.hovered = true;
    }

    for (size_t i = 0; i < ui->n_events; i++) {
        if (ui->events_taken[i]) continue;
        PrEvent *e = &ui->events[i];
        if (e->kind == PR_EV_MOUSE_DOWN && e->button == 0) {
            if (ui->active_key == 0 && point_in_ui_rect(ui, hit, e->pos)) {
                ui->active_key = key;
                sig.pressed = true;
                sig.hovered = true;
                ui->events_taken[i] = true;
            }
        } else if (e->kind == PR_EV_MOUSE_UP && e->button == 0) {
            if (ui->active_key == key) {
                ui->active_key = 0;
                if (point_in_ui_rect(ui, hit, e->pos)) {
                    sig.clicked = true;
                }
                ui->events_taken[i] = true;
            }
        }
    }

    if (ui->active_key == key && ui->mouse_down) {
        sig.dragging = true;
    }
    return sig;
}

static void animate_t(PrPlatform *plat, float *val, bool target, float dt) {
    float dst = target ? 1.0f : 0.0f;
    float rate = 1.0f - expf(-16.0f * dt);
    float diff = dst - *val;
    if (fabsf(diff) < 0.005f) {
        *val = dst;
    } else {
        *val += diff * rate;
        pr_plat_request_anim(plat);
    }
}

bool pr_ui_button(PrUi *ui, uint64_t key, PrRect r, PrRect clip, const char *label, bool active_accent) {
    pr_ui_obs_record(ui, "button", label, r, clip, active_accent);
    PrUiSignal sig = pr_ui_interact(ui, key, r, clip);
    if (sig.hovered || sig.dragging) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);

    PrWidgetSlot *sl = pr_ui_slot(ui, key);
    animate_t(ui->plat, &sl->hot_t, sig.hovered, ui->dt);
    animate_t(ui->plat, &sl->active_t, sig.dragging || sig.pressed, ui->dt);

    if (active_accent) {
        PrColor bg = pr_color_lerp(pr_rgba(0xEB5E43, 0.17f), pr_rgba(0xEB5E43, 0.27f), sl->hot_t);
        bg = pr_color_lerp(bg, pr_rgba(0xEB5E43, 0.34f), sl->active_t);
        PrColor bdr = pr_rgba(0xEB5E43, 0.40f + 0.20f * sl->hot_t);
        pr_plat_push_rect(ui->plat, r, bg, clip, 5.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, r, bdr, clip, 5.0f, 1.0f, 0.5f);
    } else {
        /* Calm ghost button: whisper-quiet at rest, soft surface fill on hover */
        PrColor bg = pr_color_lerp(pr_rgba(0xFFFFFF, 0.00f), ui->theme.bg_hover, sl->hot_t);
        bg = pr_color_lerp(bg, ui->theme.bg_active, sl->active_t);
        if (bg.a > 0.002f) {
            pr_plat_push_rect(ui->plat, r, bg, clip, 5.0f, 0.0f, 0.5f);
        }
    }

    PrColor fg = active_accent
        ? pr_rgb(0xF37C67)
        : pr_color_lerp(ui->theme.text_muted, ui->theme.text, sl->hot_t);

    if (label && label[0]) {
        float pt = 11.5f;
        PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_UI_BOLD, pt);
        float tw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, pt, label, strlen(label));
        float tx = r.x0 + 0.5f * (pr_rect_w(r) - tw);
        float ty = r.y0 + 0.5f * (pr_rect_h(r) - fm.line_height) + 1.0f;
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, pt, (PrVec2){tx, ty}, fg, pr_rect_intersect(r, clip), label, strlen(label));
    }
    return sig.clicked;
}

bool pr_ui_pill(PrUi *ui, uint64_t key, PrRect r, PrRect clip, const char *label, PrColor bg, PrColor fg) {
    pr_ui_obs_record(ui, "pill", label, r, clip, key != 0);
    PrUiSignal sig = pr_ui_interact(ui, key, r, clip);
    if (key && (sig.hovered || sig.dragging)) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
    PrColor fill = sig.hovered ? pr_color_lerp(bg, fg, 0.14f) : bg;
    pr_plat_push_rect(ui->plat, r, fill, clip, 10.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, r, pr_color_lerp(bg, fg, sig.hovered ? 0.45f : 0.22f), clip, 10.0f, 1.0f, 0.5f);
    if (label && label[0]) {
        float pt = 10.5f;
        PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_UI_BOLD, pt);
        float tw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, pt, label, strlen(label));
        float tx = r.x0 + 0.5f * (pr_rect_w(r) - tw);
        float ty = r.y0 + 0.5f * (pr_rect_h(r) - fm.line_height) + 1.0f;
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, pt, (PrVec2){tx, ty}, fg, pr_rect_intersect(r, clip), label, strlen(label));
    }
    return sig.clicked;
}

/* Returns the segment clicked in this frame, or -1 */
int pr_ui_segmented(PrUi *ui, uint64_t key, PrRect r, PrRect clip, const char **labels, int count, int active_idx) {
    if (count <= 0) return -1;
    pr_plat_push_rect(ui->plat, r, ui->theme.bg_input, clip, 6.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, r, ui->theme.border, clip, 6.0f, 1.0f, 0.5f);

    int out_idx = -1;
    float pad = 2.0f;
    float seg_w = (pr_rect_w(r) - 2.0f * pad) / (float)count;
    float pt = 11.0f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_UI_BOLD, pt);

    for (int i = 0; i < count; i++) {
        PrRect sr = pr_rect(r.x0 + pad + (float)i * seg_w, r.y0 + pad,
                            r.x0 + pad + (float)(i + 1) * seg_w, r.y1 - pad);
        uint64_t sk = key ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
        bool is_act = (i == active_idx);
        pr_ui_obs_record(ui, "button", labels[i], sr, clip, is_act);
        PrUiSignal sig = pr_ui_interact(ui, sk, sr, clip);
        if (sig.hovered || sig.dragging) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
        if (sig.clicked) out_idx = i;

        if (is_act) {
            pr_plat_push_rect(ui->plat, sr, ui->theme.bg_card, clip, 4.5f, 0.0f, 0.5f);
            pr_plat_push_rect(ui->plat, sr, pr_rgba(0x7DAEE8, 0.22f), clip, 4.5f, 1.0f, 0.5f);
        } else if (sig.hovered) {
            pr_plat_push_rect(ui->plat, sr, ui->theme.bg_hover, clip, 4.5f, 0.0f, 0.5f);
        }
        PrColor fg = is_act ? ui->theme.text : (sig.hovered ? ui->theme.text : ui->theme.text_muted);
        float tw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, pt, labels[i], strlen(labels[i]));
        float tx = sr.x0 + 0.5f * (pr_rect_w(sr) - tw);
        float ty = sr.y0 + 0.5f * (pr_rect_h(sr) - fm.line_height) + 1.0f;
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, pt, (PrVec2){tx, ty}, fg, pr_rect_intersect(sr, clip), labels[i], strlen(labels[i]));
    }
    return out_idx;
}

int pr_ui_tab_bar(PrUi *ui, PrPanel *panel, PrRect r, float *out_bottom, PrRect clip, const char **labels, int n_tabs, int active_idx, bool focused) {
    uint64_t key = panel ? (panel->id ^ 0x11223344ULL) : 0x11223344ULL;
    PrColor tab_bg = focused ? ui->theme.bg_panel : ui->theme.bg_sidebar;
    const float pt = 11.5f, row_h = pr_rect_h(r), x_first = r.x0 + 6.0f;
    float right_lim = r.x1 - (panel ? 28.0f : 4.0f); /* the first row leaves room for the collapse button */
    const float first_lim = right_lim;

    float widths[PR_UI_MAX_TABS];
    float x = x_first, bottom = r.y1;
    if (n_tabs > PR_UI_MAX_TABS) n_tabs = PR_UI_MAX_TABS;
    for (int i = 0; i < n_tabs; i++) {
        widths[i] = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, pt, labels[i], strlen(labels[i])) + 22.0f;
        if (x > x_first && x + widths[i] > right_lim) { x = x_first; bottom += row_h; right_lim = r.x1 - 4.0f; }
        x += widths[i] + 2.0f;
    }
    *out_bottom = bottom;
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y0, r.x1, bottom), ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, bottom - 1.0f, r.x1, bottom), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    /* Right-side collapse/expand button on every panel header */
    if (panel) {
        PrRect cr = pr_rect(r.x1 - 24.0f, r.y0 + 5.0f, r.x1 - 5.0f, r.y1 - 5.0f);
        uint64_t ck = panel->id ^ 0xC011A95EULL;
        PrUiSignal csig = pr_ui_interact(ui, ck, cr, clip);
        if (csig.hovered) {
            pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
            pr_plat_push_rect(ui->plat, cr, ui->theme.bg_hover, clip, 4.0f, 0.0f, 0.5f);
        }
        if (csig.clicked) panel->collapsed = !panel->collapsed;
        const char *glyph = panel->collapsed ? "+" : "-";
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 12.0f, (PrVec2){cr.x0 + 5.0f, cr.y0 + 1.0f},
                          csig.hovered ? ui->theme.text : ui->theme.text_dim, clip, glyph, 1);
    }

    int out_idx = active_idx;
    float y = r.y0;
    x = x_first;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_UI_BOLD, pt);
    right_lim = first_lim;

    for (int i = 0; i < n_tabs; i++) {
        const char *lbl = labels[i];
        float tab_w = widths[i];
        if (x > x_first && x + tab_w > right_lim) { x = x_first; y += row_h; right_lim = r.x1 - 4.0f; }
        PrRect tabs_clip = pr_rect_intersect(pr_rect(r.x0, y, right_lim, y + row_h), clip);
        PrRect tr = pr_rect(x, y + 3.0f, x + tab_w, y + row_h);
        uint64_t tkey = key ^ (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL;
        bool is_act = (i == active_idx);
        pr_ui_obs_record(ui, "tab", lbl, tr, tabs_clip, is_act);

        PrUiSignal sig = pr_ui_interact(ui, tkey, tr, tabs_clip);
        if (sig.hovered || sig.dragging) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
        if (sig.pressed && panel) {
            out_idx = i;
            if (panel->collapsed) panel->collapsed = false;
            ui->tab_drag.pressing = true;
            ui->tab_drag.active = false;
            ui->tab_drag.src_panel = panel;
            ui->tab_drag.src_tab_idx = i;
            snprintf(ui->tab_drag.label, sizeof(ui->tab_drag.label), "%s", lbl);
            ui->tab_drag.press_pos = ui->mouse;
        }
        if (sig.clicked) {
            out_idx = i;
        }

        if (is_act) {
            pr_plat_push_rect(ui->plat, tr, tab_bg, tabs_clip, 4.0f, 0.0f, 0.5f);
            PrColor bar_c = focused ? ui->theme.accent : pr_rgba(0x7DAEE8, 0.30f);
            pr_plat_push_rect(ui->plat, pr_rect(tr.x0 + 6.0f, tr.y1 - 2.0f, tr.x1 - 6.0f, tr.y1), bar_c, tabs_clip, 1.0f, 0.0f, 0.5f);
        } else if (sig.hovered) {
            pr_plat_push_rect(ui->plat, tr, ui->theme.bg_hover, tabs_clip, 4.0f, 0.0f, 0.5f);
        }
        PrColor fg = is_act ? ui->theme.text : (sig.hovered ? ui->theme.text : ui->theme.text_muted);
        float ty = tr.y0 + 0.5f * (pr_rect_h(tr) - fm.line_height) + 1.0f;
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, pt, (PrVec2){tr.x0 + 11.0f, ty}, fg, pr_rect_intersect(tr, tabs_clip), lbl, strlen(lbl));
        x += tab_w + 2.0f;
    }
    return out_idx;
}

static void ui_splitter(PrUi *ui, uint64_t key, PrRect parent_rect, PrSplitAxis axis, float *io_pct, PrRect clip) {
    float pct = *io_pct;
    PrRect bar, hit;
    if (axis == PR_SPLIT_X) {
        float sx = floorf(parent_rect.x0 + pr_rect_w(parent_rect) * pct);
        bar = pr_rect(sx - 0.5f, parent_rect.y0, sx + 0.5f, parent_rect.y1);
        hit = pr_rect(sx - 4.0f, parent_rect.y0, sx + 4.0f, parent_rect.y1);
    } else {
        float sy = floorf(parent_rect.y0 + pr_rect_h(parent_rect) * pct);
        bar = pr_rect(parent_rect.x0, sy - 0.5f, parent_rect.x1, sy + 0.5f);
        hit = pr_rect(parent_rect.x0, sy - 4.0f, parent_rect.x1, sy + 4.0f);
    }

    PrUiSignal sig = pr_ui_interact(ui, key, hit, clip);
    if (sig.hovered || sig.dragging) {
        pr_plat_set_cursor(ui->plat, (axis == PR_SPLIT_X) ? PR_CURSOR_RESIZE_EW : PR_CURSOR_RESIZE_NS);
    }
    if (sig.dragging) {
        if (axis == PR_SPLIT_X && pr_rect_w(parent_rect) > 10.0f) {
            pct = (ui->mouse.x - parent_rect.x0) / pr_rect_w(parent_rect);
        } else if (axis == PR_SPLIT_Y && pr_rect_h(parent_rect) > 10.0f) {
            pct = (ui->mouse.y - parent_rect.y0) / pr_rect_h(parent_rect);
        }
        if (pct < 0.14f) pct = 0.14f;
        if (pct > 0.86f) pct = 0.86f;
        *io_pct = pct;
    }

    PrColor col = (sig.dragging || sig.hovered) ? ui->theme.accent : ui->theme.border;
    PrRect vis = (sig.dragging || sig.hovered)
        ? ((axis == PR_SPLIT_X) ? pr_rect(bar.x0 - 1.0f, bar.y0, bar.x1 + 1.0f, bar.y1)
                                : pr_rect(bar.x0, bar.y0 - 1.0f, bar.x1, bar.y1 + 1.0f))
        : bar;
    pr_plat_push_rect(ui->plat, vis, col, clip, 0.0f, 0.0f, 0.5f);
}

/* ---------- Scroll View ---------- */

PrScrollCtx pr_ui_scroll_begin(PrUi *ui, uint64_t key, PrRect r, PrRect clip, bool auto_follow_bottom) {
    PrScrollCtx sc;
    sc.key = key;
    sc.rect = r;
    sc.clip = pr_rect_intersect(r, clip);

    PrWidgetSlot *sl = pr_ui_slot(ui, key);
    if (point_in_ui_rect(ui, sc.clip, ui->mouse) && fabsf(ui->scroll_delta.y) > 0.01f) {
        sl->scroll_target_y -= ui->scroll_delta.y * 1.4f;
        if (ui->scroll_delta.y > 0.5f) {
            sl->stick_bottom = false; /* user scrolled up */
        }
    }
    if (!auto_follow_bottom) {
        sl->stick_bottom = false;
    }
    sc.scroll_y = sl->scroll_y;
    return sc;
}

void pr_ui_scroll_end(PrUi *ui, PrScrollCtx *sc, float total_content_h) {
    PrWidgetSlot *sl = pr_ui_slot(ui, sc->key);
    float view_h = pr_rect_h(sc->rect);
    float max_scroll = total_content_h - view_h;
    if (max_scroll < 0.0f) max_scroll = 0.0f;

    if (sl->stick_bottom) {
        sl->scroll_target_y = max_scroll;
    }
    if (sl->scroll_target_y < 0.0f) sl->scroll_target_y = 0.0f;
    if (sl->scroll_target_y > max_scroll) sl->scroll_target_y = max_scroll;
    if (max_scroll > 0.0f && sl->scroll_target_y >= max_scroll - 8.0f) {
        sl->stick_bottom = true;
    }

    float diff = sl->scroll_target_y - sl->scroll_y;
    if (fabsf(diff) < 0.5f) {
        sl->scroll_y = sl->scroll_target_y;
    } else {
        sl->scroll_y += diff * (1.0f - expf(-22.0f * ui->dt));
        pr_plat_request_anim(ui->plat);
    }

    /* Thin RAD-style scrollbar thumb */
    if (max_scroll > 1.0f && view_h > 20.0f) {
        float thumb_h = view_h * (view_h / total_content_h);
        if (thumb_h < 22.0f) thumb_h = 22.0f;
        float t = sl->scroll_y / max_scroll;
        float ty = sc->rect.y0 + t * (view_h - thumb_h);
        PrRect sb = pr_rect(sc->rect.x1 - 5.0f, ty + 2.0f, sc->rect.x1 - 1.5f, ty + thumb_h - 2.0f);
        pr_plat_push_rect(ui->plat, sb, pr_rgba(0x7DAEE8, 0.30f), sc->clip, 2.0f, 0.0f, 0.5f);
    }
}

/* ---------- Word-Wrapped UTF-8 Text ---------- */

static float wrapped_text_impl(
    PrUi *ui, PrFontKind font, float pt, PrVec2 pos, float max_w,
    PrColor col, PrRect clip, const char *text, size_t len, bool do_draw
) {
    if (!text || len == 0 || max_w < 16.0f) return 0.0f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, font, pt);
    float lh = fm.line_height;
    float y = pos.y;
    size_t i = 0;

    while (i < len) {
        /* Find hard newline */
        size_t nl = i;
        while (nl < len && text[nl] != '\n') nl++;

        if (nl == i) {
            y += lh;
            i = nl + 1;
            continue;
        }

        size_t cur = i;
        while (cur < nl) {
            /* Binary/linear scan for longest prefix fitting max_w */
            size_t end = cur;
            size_t last_space = cur;
            float w = 0.0f;
            float avg_ch = fm.mono_advance;
            /* Fast path: if entire remaining line fits, emit directly */
            size_t rem = nl - cur;
            if ((float)rem * avg_ch < max_w * 0.85f ||
                pr_plat_measure_text(ui->plat, font, pt, text + cur, rem) <= max_w) {
                end = nl;
            } else {
                /* Estimate char count then step safely on UTF-8 boundaries */
                size_t p = cur;
                while (p < nl) {
                    size_t next_p = p + 1;
                    while (next_p < nl && ((unsigned char)text[next_p] & 0xC0u) == 0x80u) next_p++;
                    float cw = pr_plat_measure_text(ui->plat, font, pt, text + p, next_p - p);
                    if (w + cw > max_w && p > cur) break;
                    w += cw;
                    if (text[p] == ' ' || text[p] == '\t' || text[p] == '-' || text[p] == '/') {
                        last_space = next_p;
                    }
                    p = next_p;
                }
                end = (last_space > cur && last_space < nl && (p - last_space) < 24) ? last_space : p;
                if (end == cur) {
                    end = cur + 1;
                    while (end < nl && ((unsigned char)text[end] & 0xC0u) == 0x80u) end++;
                }
            }

            if (do_draw && y + lh >= clip.y0 && y <= clip.y1) {
                pr_plat_draw_text(ui->plat, font, pt, (PrVec2){pos.x, y}, col, clip, text + cur, end - cur);
            }
            y += lh;
            cur = end;
            while (cur < nl && text[cur] == ' ' && cur > i) cur++;
        }
        i = (nl < len) ? (nl + 1) : len;
    }
    return y - pos.y;
}

float pr_ui_measure_wrapped(PrUi *ui, PrFontKind font, float pt, float max_w, const char *text, size_t len) {
    return wrapped_text_impl(ui, font, pt, (PrVec2){0, 0}, max_w, ui->theme.text, ui->viewport, text, len, false);
}

float pr_ui_draw_wrapped(PrUi *ui, PrFontKind font, float pt, PrVec2 pos, float max_w, PrColor col, PrRect clip, const char *text, size_t len) {
    return wrapped_text_impl(ui, font, pt, pos, max_w, col, clip, text, len, true);
}

/* ---------- Telemetry Sparkline ---------- */

void pr_ui_sparkline(
    PrUi *ui, PrRect r, PrRect clip,
    const float *vals, int count, float min_v, float max_v,
    PrColor bar_col, const char *title, const char *val_str
) {
    pr_plat_push_rect(ui->plat, r, ui->theme.bg_input, clip, 4.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, r, ui->theme.border, clip, 4.0f, 1.0f, 0.5f);

    float pad = 8.0f;
    if (title) {
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 10.5f, (PrVec2){r.x0 + pad, r.y0 + 5.0f}, ui->theme.text_muted, clip, title, strlen(title));
    }
    if (val_str) {
        float vw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, val_str, strlen(val_str));
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 11.5f, (PrVec2){r.x1 - pad - vw, r.y0 + 4.0f}, bar_col, clip, val_str, strlen(val_str));
    }

    PrRect graph = pr_rect(r.x0 + pad, r.y0 + 23.0f, r.x1 - pad, r.y1 - 6.0f);
    float gw = pr_rect_w(graph);
    float gh = pr_rect_h(graph);
    if (count > 0 && gw > 8.0f && gh > 6.0f) {
        float span = max_v - min_v;
        if (span < 1e-4f) span = 1.0f;
        float step = gw / (float)count;
        float bw = (step > 2.5f) ? (step - 1.5f) : step;
        for (int i = 0; i < count; i++) {
            float norm = (vals[i] - min_v) / span;
            if (norm < 0.0f) norm = 0.0f;
            if (norm > 1.0f) norm = 1.0f;
            float bh = norm * gh;
            if (bh < 1.5f && vals[i] > 0.0f) bh = 1.5f;
            PrRect br = pr_rect(graph.x0 + (float)i * step, graph.y1 - bh, graph.x0 + (float)i * step + bw, graph.y1);
            PrColor c = bar_col;
            c.a = 0.35f + 0.65f * ((float)(i + 1) / (float)count);
            pr_plat_push_rect(ui->plat, br, c, clip, 1.0f, 0.0f, 0.5f);
        }
    }
}

/* ---------- Editable Text Box ---------- */

void pr_text_edit_init(PrTextEdit *ed, size_t cap) {
    memset(ed, 0, sizeof(*ed));
    ed->cap = (cap < 256) ? 256 : cap;
    ed->buf = calloc(ed->cap, 1);
}

void pr_text_edit_free(PrTextEdit *ed) {
    free(ed->buf);
    memset(ed, 0, sizeof(*ed));
}

void pr_text_edit_clear(PrTextEdit *ed) {
    if (ed->buf) ed->buf[0] = '\0';
    ed->len = 0;
    ed->cursor = 0;
    ed->sel_anchor = 0;
    ed->scroll_x = 0.0f;
    ed->scroll_y = 0.0f;
}

static bool is_word_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c >= 0x80u;
}

static size_t word_prev_offset(const char *s, size_t pos) {
    if (!s || pos == 0) return 0;
    size_t p = pos;
    while (p > 0) {
        size_t prev = p - 1;
        while (prev > 0 && ((unsigned char)s[prev] & 0xC0u) == 0x80u) prev--;
        if (is_word_byte((unsigned char)s[prev])) break;
        p = prev;
    }
    while (p > 0) {
        size_t prev = p - 1;
        while (prev > 0 && ((unsigned char)s[prev] & 0xC0u) == 0x80u) prev--;
        if (!is_word_byte((unsigned char)s[prev])) break;
        p = prev;
    }
    return p;
}

static size_t word_next_offset(const char *s, size_t len, size_t pos) {
    if (!s || pos >= len) return len;
    size_t p = pos;
    while (p < len && !is_word_byte((unsigned char)s[p])) {
        p++;
        while (p < len && ((unsigned char)s[p] & 0xC0u) == 0x80u) p++;
    }
    while (p < len && is_word_byte((unsigned char)s[p])) {
        p++;
        while (p < len && ((unsigned char)s[p] & 0xC0u) == 0x80u) p++;
    }
    return p;
}

static size_t para_start_offset(const char *s, size_t pos) {
    size_t p = pos;
    while (p > 0 && s[p - 1] != '\n') p--;
    return p;
}

static size_t para_end_offset(const char *s, size_t len, size_t pos) {
    size_t p = pos;
    while (p < len && s[p] != '\n') p++;
    return p;
}

static void expand_word_bounds(const char *s, size_t len, size_t pos, size_t *out_a, size_t *out_b) {
    if (!s || len == 0) { *out_a = 0; *out_b = 0; return; }
    if (pos >= len) pos = len - 1;
    /* Back up to UTF-8 lead byte */
    while (pos > 0 && ((unsigned char)s[pos] & 0xC0u) == 0x80u) pos--;
    bool w = is_word_byte((unsigned char)s[pos]);
    bool sp = (s[pos] == ' ' || s[pos] == '\t');
    size_t a = pos, b = pos + 1;
    while (b < len && ((unsigned char)s[b] & 0xC0u) == 0x80u) b++;
    while (a > 0) {
        size_t p = a - 1;
        while (p > 0 && ((unsigned char)s[p] & 0xC0u) == 0x80u) p--;
        unsigned char c = (unsigned char)s[p];
        if (w ? is_word_byte(c) : (sp ? (c == ' ' || c == '\t') : (!is_word_byte(c) && c != ' ' && c != '\t' && c != '\n'))) {
            a = p;
        } else break;
    }
    while (b < len) {
        unsigned char c = (unsigned char)s[b];
        if (w ? is_word_byte(c) : (sp ? (c == ' ' || c == '\t') : (!is_word_byte(c) && c != ' ' && c != '\t' && c != '\n'))) {
            b++;
            while (b < len && ((unsigned char)s[b] & 0xC0u) == 0x80u) b++;
        } else break;
    }
    *out_a = a;
    *out_b = b;
}

static void text_edit_delete_sel(PrTextEdit *ed) {
    if (!ed->buf || ed->sel_anchor == ed->cursor) return;
    size_t sa = ed->sel_anchor < ed->cursor ? ed->sel_anchor : ed->cursor;
    size_t sb = ed->sel_anchor > ed->cursor ? ed->sel_anchor : ed->cursor;
    if (sb > ed->len) sb = ed->len;
    if (sa > sb) sa = sb;
    memmove(ed->buf + sa, ed->buf + sb, ed->len - sb + 1);
    ed->len -= (sb - sa);
    ed->cursor = ed->sel_anchor = sa;
}

typedef struct {
    size_t start;
    size_t end;
} PrEditRow;

/* Split UTF-8 buffer into exact visual wrapped rows preserving every byte offset (1-to-1 caret mapping). */
static int text_edit_wrap_rows(
    PrUi *ui, PrFontKind font, float pt, float max_w,
    const char *text, size_t len, PrEditRow **out_rows
) {
    int cap = 32, n = 0;
    PrEditRow *rows = malloc((size_t)cap * sizeof(PrEditRow));
    if (!rows) { *out_rows = NULL; return 0; }

    if (!text || len == 0 || max_w < 16.0f) {
        rows[n++] = (PrEditRow){ 0, 0 };
        *out_rows = rows;
        return n;
    }

    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, font, pt);
    float avg_ch = fm.mono_advance > 2.0f ? fm.mono_advance : 7.5f;
    size_t i = 0;
    for (;;) {
        size_t nl = i;
        while (nl < len && text[nl] != '\n') nl++;

        if (nl == i) {
            if (n >= cap) { cap *= 2; PrEditRow *nr = realloc(rows, (size_t)cap * sizeof(PrEditRow)); if (!nr) break; rows = nr; }
            rows[n++] = (PrEditRow){ i, i };
        } else {
            size_t cur = i;
            while (cur < nl) {
                size_t rem = nl - cur;
                size_t end = cur;
                if ((float)rem * avg_ch < max_w * 0.85f ||
                    pr_plat_measure_text(ui->plat, font, pt, text + cur, rem) <= max_w) {
                    end = nl;
                } else {
                    size_t p = cur, last_space = cur;
                    float w = 0.0f;
                    while (p < nl) {
                        size_t next_p = p + 1;
                        while (next_p < nl && ((unsigned char)text[next_p] & 0xC0u) == 0x80u) next_p++;
                        float cw = pr_plat_measure_text(ui->plat, font, pt, text + p, next_p - p);
                        if (w + cw > max_w && p > cur) break;
                        w += cw;
                        if (text[p] == ' ' || text[p] == '\t' || text[p] == '-' || text[p] == '/') {
                            last_space = next_p;
                        }
                        p = next_p;
                    }
                    end = (last_space > cur && last_space < nl && (p - last_space) < 28) ? last_space : p;
                    if (end == cur) {
                        end = cur + 1;
                        while (end < nl && ((unsigned char)text[end] & 0xC0u) == 0x80u) end++;
                    }
                }
                if (n >= cap) { cap *= 2; PrEditRow *nr = realloc(rows, (size_t)cap * sizeof(PrEditRow)); if (!nr) break; rows = nr; }
                rows[n++] = (PrEditRow){ cur, end };
                cur = end;
            }
        }

        if (nl >= len) break;
        i = nl + 1;
        /* Trailing newline starts an empty visual row at end of buffer */
        if (i == len) {
            if (n >= cap) { cap *= 2; PrEditRow *nr = realloc(rows, (size_t)cap * sizeof(PrEditRow)); if (!nr) break; rows = nr; }
            rows[n++] = (PrEditRow){ len, len };
            break;
        }
    }
    *out_rows = rows;
    return n;
}

static size_t text_edit_x_to_offset(PrUi *ui, PrFontKind font, float pt, const char *s, size_t start, size_t end, float rel_x) {
    if (rel_x <= 0.0f || start >= end) return start;
    size_t p = start;
    float w = 0.0f;
    while (p < end) {
        size_t nxt = p + 1;
        while (nxt < end && ((unsigned char)s[nxt] & 0xC0u) == 0x80u) nxt++;
        float cw = pr_plat_measure_text(ui->plat, font, pt, s + p, nxt - p);
        if (w + 0.5f * cw >= rel_x) return p;
        w += cw;
        p = nxt;
    }
    return end;
}

static int text_edit_cursor_row(const PrEditRow *rows, int n_rows, size_t cursor, const char *buf) {
    for (int i = 0; i < n_rows; i++) {
        if (cursor >= rows[i].start && cursor <= rows[i].end) {
            /* If cursor is right at a soft-wrap boundary, prefer the start of the next wrapped row */
            if (cursor == rows[i].end && i + 1 < n_rows && rows[i + 1].start == cursor &&
                !(cursor > 0 && buf[cursor - 1] == '\n')) {
                return i + 1;
            }
            return i;
        }
    }
    return n_rows > 0 ? (n_rows - 1) : 0;
}

float pr_ui_text_edit_preferred_height(PrUi *ui, const PrTextEdit *ed, float box_w, float min_h, float max_h) {
    float pt = 13.0f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, pt);
    float inner_w = box_w - 24.0f; /* 10px left + 14px right (room for thin scrollbar) */
    if (!ed || ed->len == 0 || inner_w < 32.0f) return min_h;
    PrEditRow *rows = NULL;
    int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
    free(rows);
    float h = 16.0f + (float)n_rows * fm.line_height;
    if (h < min_h) h = min_h;
    if (h > max_h) h = max_h;
    return h;
}

void pr_text_edit_insert(PrTextEdit *ed, const char *s, size_t n) {
    if (!ed->buf || !s || n == 0) return;
    if (ed->sel_anchor != ed->cursor) text_edit_delete_sel(ed);
    if (ed->len + n + 1 >= ed->cap) {
        size_t ncap = ed->cap * 2 + n + 256;
        char *nb = realloc(ed->buf, ncap);
        if (!nb) return;
        ed->buf = nb;
        ed->cap = ncap;
    }
    memmove(ed->buf + ed->cursor + n, ed->buf + ed->cursor, ed->len - ed->cursor + 1);
    memcpy(ed->buf + ed->cursor, s, n);
    ed->len += n;
    ed->cursor += n;
    ed->sel_anchor = ed->cursor;
}

float pr_ui_draw_selectable_wrapped(
    PrUi *ui, uint64_t key, PrFontKind font, float pt, PrVec2 pos, float max_w,
    PrColor col, PrRect clip, const char *text, size_t len
) {
    if (!text || len == 0 || max_w < 16.0f) return 0.0f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, font, pt);
    float lh = fm.line_height;

    PrEditRow *rows = NULL;
    int n_rows = text_edit_wrap_rows(ui, font, pt, max_w, text, len, &rows);
    float total_h = (float)n_rows * lh;
    PrRect br = pr_rect(pos.x, pos.y, pos.x + max_w, pos.y + total_h);

    bool is_owner = (ui->text_sel.owner_key == key && key != 0);
    if ((br.y1 < clip.y0 || br.y0 > clip.y1) && !is_owner) {
        free(rows);
        return total_h;
    }

    PrUiSignal sig = pr_ui_interact(ui, key, br, clip);
    if (sig.hovered || sig.dragging) pr_plat_set_cursor(ui->plat, PR_CURSOR_IBEAM);

    if (sig.pressed) {
        ui->focus_key = key;
        ui->text_sel.owner_key = key;
        is_owner = true;
        int row = (int)floorf((ui->mouse.y - pos.y) / lh);
        if (row < 0) row = 0;
        if (row >= n_rows) row = n_rows - 1;
        size_t off = text_edit_x_to_offset(ui, font, pt, text, rows[row].start, rows[row].end, ui->mouse.x - pos.x);
        if (ui->mouse_clicks >= 3) {
            ui->text_sel.anchor = 0;
            ui->text_sel.caret = len;
        } else if (ui->mouse_clicks == 2) {
            expand_word_bounds(text, len, off, &ui->text_sel.anchor, &ui->text_sel.caret);
        } else {
            ui->text_sel.anchor = off;
            ui->text_sel.caret = off;
        }
    } else if (sig.dragging && is_owner && ui->mouse_clicks <= 1) {
        int row = (int)floorf((ui->mouse.y - pos.y) / lh);
        size_t off;
        if (row < 0) {
            off = 0;
        } else if (row >= n_rows) {
            off = len;
        } else {
            off = text_edit_x_to_offset(ui, font, pt, text, rows[row].start, rows[row].end, ui->mouse.x - pos.x);
        }
        ui->text_sel.caret = off;
    }

    if (is_owner) {
        if (ui->focus_key != key) {
            ui->text_sel.owner_key = 0;
            is_owner = false;
        } else {
            if (ui->text_sel.anchor > len) ui->text_sel.anchor = len;
            if (ui->text_sel.caret > len)  ui->text_sel.caret = len;
            for (size_t i = 0; i < ui->n_events; i++) {
                if (ui->events_taken[i]) continue;
                PrEvent *e = &ui->events[i];
                if (e->kind == PR_EV_KEY_DOWN && (e->mods & PR_MOD_CMD)) {
                    if (e->key == PR_KEY_C && ui->text_sel.anchor != ui->text_sel.caret) {
                        size_t sa = ui->text_sel.anchor < ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
                        size_t sb = ui->text_sel.anchor > ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
                        pr_plat_clipboard_set(text + sa, sb - sa);
                        ui->events_taken[i] = true;
                    } else if (e->key == PR_KEY_A) {
                        ui->text_sel.anchor = 0;
                        ui->text_sel.caret = len;
                        ui->events_taken[i] = true;
                    }
                }
            }
        }
    }

    size_t sa = 0, sb = 0;
    if (is_owner && ui->text_sel.anchor != ui->text_sel.caret) {
        sa = ui->text_sel.anchor < ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
        sb = ui->text_sel.anchor > ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
    }

    for (int ri = 0; ri < n_rows; ri++) {
        float ry = pos.y + (float)ri * lh;
        if (ry + lh < clip.y0 || ry > clip.y1) continue;
        size_t rs = rows[ri].start, re = rows[ri].end;
        if (sb > sa && sb > rs && sa <= re && (sa < re || (rs == re && sb > rs))) {
            size_t ha = (sa > rs) ? sa : rs;
            size_t hb = (sb < re) ? sb : re;
            float sx0 = pos.x + pr_plat_measure_text(ui->plat, font, pt, text + rs, ha - rs);
            float sx1 = pos.x + pr_plat_measure_text(ui->plat, font, pt, text + rs, hb - rs);
            if (sb > re) sx1 += fm.mono_advance * 0.5f;
            if (sx1 <= sx0 + 2.0f) sx1 = sx0 + 4.0f;
            pr_plat_push_rect(ui->plat, pr_rect(sx0, ry, sx1, ry + lh - 1.0f),
                              pr_rgba(0x58A6FF, 0.30f), clip, 2.0f, 0.0f, 0.5f);
        }
        if (re > rs) {
            pr_plat_draw_text(ui->plat, font, pt, (PrVec2){pos.x, ry}, col, clip, text + rs, re - rs);
        }
    }

    free(rows);
    return total_h;
}

bool pr_ui_text_edit(
    PrUi *ui, uint64_t key, PrRect r, PrRect clip,
    PrTextEdit *ed, const char *placeholder, bool multiline
) {
    pr_ui_obs_record(ui, "edit", ed->len > 0 ? ed->buf : placeholder, r, clip, ui->focus_key == key);
    PrUiSignal sig = pr_ui_interact(ui, key, r, clip);
    if (sig.hovered || sig.dragging) pr_plat_set_cursor(ui->plat, PR_CURSOR_IBEAM);

    float pt = (!multiline && pr_rect_h(r) <= 30.0f) ? 12.0f : 13.0f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_MONO, pt);
    float ty = multiline ? (r.y0 + 8.0f) : floorf(r.y0 + 0.5f * (pr_rect_h(r) - fm.line_height));
    if (ty < r.y0 + 2.0f) ty = r.y0 + 2.0f;
    float right_pad = multiline ? 14.0f : 10.0f;
    PrRect inner = pr_rect(r.x0 + 10.0f, ty, r.x1 - right_pad, r.y1 - (multiline ? 8.0f : 2.0f));
    float inner_w = pr_rect_w(inner);
    float inner_h = pr_rect_h(inner);
    if (inner_h < fm.line_height) inner_h = fm.line_height;

    if (ed->cursor > ed->len) ed->cursor = ed->len;
    if (ed->sel_anchor > ed->len) ed->sel_anchor = ed->len;

    bool caret_moved = false;

    if (sig.pressed || sig.dragging) {
        if (sig.pressed) {
            ui->focus_key = key;
            ui->text_sel.owner_key = 0;
        }
        size_t pos = ed->len;
        if (multiline && ed->len > 0 && inner_w > 16.0f) {
            PrEditRow *rows = NULL;
            int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
            int row = (int)floorf((ui->mouse.y - inner.y0 + ed->scroll_y) / fm.line_height);
            if (row < 0) row = 0;
            if (row >= n_rows) row = n_rows - 1;
            pos = text_edit_x_to_offset(ui, PR_FONT_MONO, pt, ed->buf, rows[row].start, rows[row].end, ui->mouse.x - inner.x0);
            free(rows);
        } else if (!multiline && ed->len > 0) {
            pos = text_edit_x_to_offset(ui, PR_FONT_MONO, pt, ed->buf, 0, ed->len, ui->mouse.x - inner.x0 + ed->scroll_x);
        }

        if (sig.pressed) {
            if (ui->mouse_clicks >= 3 && ed->len > 0) {
                ed->sel_anchor = 0;
                ed->cursor = ed->len;
            } else if (ui->mouse_clicks == 2 && ed->len > 0) {
                expand_word_bounds(ed->buf, ed->len, pos, &ed->sel_anchor, &ed->cursor);
            } else {
                ed->cursor = pos;
                if (!(ui->mouse_mods & PR_MOD_SHIFT)) ed->sel_anchor = pos;
            }
            caret_moved = true;
        } else if (sig.dragging && ui->mouse_clicks <= 1) {
            ed->cursor = pos;
            caret_moved = true;
        }
    }

    bool focused = (ui->focus_key == key);
    bool submitted = false;

    if (focused) {
        for (size_t i = 0; i < ui->n_events; i++) {
            if (ui->events_taken[i]) continue;
            PrEvent *e = &ui->events[i];
            if (e->kind == PR_EV_TEXT) {
                pr_text_edit_insert(ed, e->text, strlen(e->text));
                caret_moved = true;
                ui->events_taken[i] = true;
            } else if (e->kind == PR_EV_KEY_DOWN) {
                bool shift = (e->mods & PR_MOD_SHIFT) != 0;
                bool cmd   = (e->mods & PR_MOD_CMD) != 0;
                bool alt   = (e->mods & PR_MOD_ALT) != 0;
                bool ctrl  = (e->mods & PR_MOD_CTRL) != 0;
                if (e->key == PR_KEY_ENTER) {
                    if (multiline && shift) {
                        pr_text_edit_insert(ed, "\n", 1);
                        caret_moved = true;
                    } else {
                        submitted = true;
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_BACKSPACE) {
                    if (ed->sel_anchor != ed->cursor) {
                        text_edit_delete_sel(ed);
                    } else if (ed->cursor > 0) {
                        size_t prev = ed->cursor - 1;
                        if (cmd) {
                            if (multiline && inner_w > 16.0f) {
                                PrEditRow *rows = NULL;
                                int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
                                int cur_r = text_edit_cursor_row(rows, n_rows, ed->cursor, ed->buf);
                                prev = rows[cur_r].start;
                                if (prev == ed->cursor && cur_r > 0) prev = rows[cur_r - 1].start;
                                free(rows);
                            } else {
                                prev = 0;
                            }
                        } else if (alt) {
                            prev = word_prev_offset(ed->buf, ed->cursor);
                        } else {
                            while (prev > 0 && ((unsigned char)ed->buf[prev] & 0xC0u) == 0x80u) prev--;
                        }
                        memmove(ed->buf + prev, ed->buf + ed->cursor, ed->len - ed->cursor + 1);
                        ed->len -= (ed->cursor - prev);
                        ed->cursor = ed->sel_anchor = prev;
                    }
                    caret_moved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_DELETE) {
                    if (ed->sel_anchor != ed->cursor) {
                        text_edit_delete_sel(ed);
                    } else if (ed->cursor < ed->len) {
                        size_t nxt = ed->cursor + 1;
                        if (cmd) {
                            nxt = multiline ? para_end_offset(ed->buf, ed->len, ed->cursor) : ed->len;
                        } else if (alt) {
                            nxt = word_next_offset(ed->buf, ed->len, ed->cursor);
                        } else {
                            while (nxt < ed->len && ((unsigned char)ed->buf[nxt] & 0xC0u) == 0x80u) nxt++;
                        }
                        memmove(ed->buf + ed->cursor, ed->buf + nxt, ed->len - nxt + 1);
                        ed->len -= (nxt - ed->cursor);
                        ed->sel_anchor = ed->cursor;
                    }
                    caret_moved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_LEFT) {
                    if (cmd) {
                        if (multiline && ed->len > 0 && inner_w > 16.0f) {
                            PrEditRow *rows = NULL;
                            int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
                            int cur_r = text_edit_cursor_row(rows, n_rows, ed->cursor, ed->buf);
                            ed->cursor = rows[cur_r].start;
                            free(rows);
                        } else {
                            ed->cursor = 0;
                        }
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (alt) {
                        ed->cursor = word_prev_offset(ed->buf, ed->cursor);
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (!shift && ed->sel_anchor != ed->cursor) {
                        ed->cursor = ed->sel_anchor = (ed->cursor < ed->sel_anchor) ? ed->cursor : ed->sel_anchor;
                    } else if (ed->cursor > 0) {
                        ed->cursor--;
                        while (ed->cursor > 0 && ((unsigned char)ed->buf[ed->cursor] & 0xC0u) == 0x80u) ed->cursor--;
                        if (!shift) ed->sel_anchor = ed->cursor;
                    }
                    caret_moved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_RIGHT) {
                    if (cmd) {
                        if (multiline && ed->len > 0 && inner_w > 16.0f) {
                            PrEditRow *rows = NULL;
                            int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
                            int cur_r = text_edit_cursor_row(rows, n_rows, ed->cursor, ed->buf);
                            ed->cursor = rows[cur_r].end;
                            free(rows);
                        } else {
                            ed->cursor = ed->len;
                        }
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (alt) {
                        ed->cursor = word_next_offset(ed->buf, ed->len, ed->cursor);
                        if (!shift) ed->sel_anchor = ed->cursor;
                    } else if (!shift && ed->sel_anchor != ed->cursor) {
                        ed->cursor = ed->sel_anchor = (ed->cursor > ed->sel_anchor) ? ed->cursor : ed->sel_anchor;
                    } else if (ed->cursor < ed->len) {
                        ed->cursor++;
                        while (ed->cursor < ed->len && ((unsigned char)ed->buf[ed->cursor] & 0xC0u) == 0x80u) ed->cursor++;
                        if (!shift) ed->sel_anchor = ed->cursor;
                    }
                    caret_moved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_UP) {
                    if (cmd) {
                        ed->cursor = 0;
                        if (!shift) ed->sel_anchor = ed->cursor;
                        caret_moved = true;
                        ui->events_taken[i] = true;
                    } else if (alt) {
                        size_t ps = para_start_offset(ed->buf, ed->cursor);
                        ed->cursor = (ps == ed->cursor && ps > 0) ? para_start_offset(ed->buf, ps - 1) : ps;
                        if (!shift) ed->sel_anchor = ed->cursor;
                        caret_moved = true;
                        ui->events_taken[i] = true;
                    } else if (multiline && ed->len > 0 && inner_w > 16.0f) {
                        PrEditRow *rows = NULL;
                        int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
                        int cur_r = text_edit_cursor_row(rows, n_rows, ed->cursor, ed->buf);
                        float cur_x = pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + rows[cur_r].start, ed->cursor - rows[cur_r].start);
                        int dst_r = cur_r - 1;
                        ed->cursor = (dst_r < 0) ? 0 : text_edit_x_to_offset(ui, PR_FONT_MONO, pt, ed->buf, rows[dst_r].start, rows[dst_r].end, cur_x);
                        if (!shift) ed->sel_anchor = ed->cursor;
                        free(rows);
                        caret_moved = true;
                        ui->events_taken[i] = true;
                    }
                } else if (e->key == PR_KEY_DOWN) {
                    if (cmd) {
                        ed->cursor = ed->len;
                        if (!shift) ed->sel_anchor = ed->cursor;
                        caret_moved = true;
                        ui->events_taken[i] = true;
                    } else if (alt) {
                        size_t pe = para_end_offset(ed->buf, ed->len, ed->cursor);
                        ed->cursor = (pe == ed->cursor && pe < ed->len) ? para_end_offset(ed->buf, ed->len, pe + 1) : pe;
                        if (!shift) ed->sel_anchor = ed->cursor;
                        caret_moved = true;
                        ui->events_taken[i] = true;
                    } else if (multiline && ed->len > 0 && inner_w > 16.0f) {
                        PrEditRow *rows = NULL;
                        int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
                        int cur_r = text_edit_cursor_row(rows, n_rows, ed->cursor, ed->buf);
                        float cur_x = pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + rows[cur_r].start, ed->cursor - rows[cur_r].start);
                        int dst_r = cur_r + 1;
                        ed->cursor = (dst_r >= n_rows) ? ed->len : text_edit_x_to_offset(ui, PR_FONT_MONO, pt, ed->buf, rows[dst_r].start, rows[dst_r].end, cur_x);
                        if (!shift) ed->sel_anchor = ed->cursor;
                        free(rows);
                        caret_moved = true;
                        ui->events_taken[i] = true;
                    }
                } else if (e->key == PR_KEY_HOME || (e->key == PR_KEY_A && ctrl)) {
                    ed->cursor = (e->key == PR_KEY_A && multiline) ? para_start_offset(ed->buf, ed->cursor) : 0;
                    if (!shift) ed->sel_anchor = ed->cursor;
                    caret_moved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_END || (e->key == PR_KEY_E && ctrl)) {
                    ed->cursor = (e->key == PR_KEY_E && multiline) ? para_end_offset(ed->buf, ed->len, ed->cursor) : ed->len;
                    if (!shift) ed->sel_anchor = ed->cursor;
                    caret_moved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_A && cmd) {
                    ed->sel_anchor = 0;
                    ed->cursor = ed->len;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_C && cmd && ed->len > 0) {
                    if (ed->sel_anchor != ed->cursor) {
                        size_t sa = ed->sel_anchor < ed->cursor ? ed->sel_anchor : ed->cursor;
                        size_t sb = ed->sel_anchor > ed->cursor ? ed->sel_anchor : ed->cursor;
                        pr_plat_clipboard_set(ed->buf + sa, sb - sa);
                    } else {
                        pr_plat_clipboard_set(ed->buf, ed->len);
                    }
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_X && cmd && ed->len > 0) {
                    if (ed->sel_anchor != ed->cursor) {
                        size_t sa = ed->sel_anchor < ed->cursor ? ed->sel_anchor : ed->cursor;
                        size_t sb = ed->sel_anchor > ed->cursor ? ed->sel_anchor : ed->cursor;
                        pr_plat_clipboard_set(ed->buf + sa, sb - sa);
                        text_edit_delete_sel(ed);
                    } else {
                        pr_plat_clipboard_set(ed->buf, ed->len);
                        pr_text_edit_clear(ed);
                    }
                    caret_moved = true;
                    ui->events_taken[i] = true;
                } else if (e->key == PR_KEY_V && cmd) {
                    char *clip_txt = pr_plat_clipboard_get();
                    if (clip_txt) {
                        pr_text_edit_insert(ed, clip_txt, strlen(clip_txt));
                        free(clip_txt);
                        caret_moved = true;
                    }
                    ui->events_taken[i] = true;
                }
            }
        }
    }

    pr_plat_push_rect(ui->plat, r, ui->theme.bg_input, clip, 5.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, r, focused ? ui->theme.accent : ui->theme.border, clip, 5.0f, 1.0f, 0.5f);

    PrRect iclip = pr_rect_intersect(pr_rect(r.x0 + 8.0f, r.y0 + 4.0f, r.x1 - (multiline ? 10.0f : 8.0f), r.y1 - 4.0f), clip);

    size_t sa = ed->sel_anchor < ed->cursor ? ed->sel_anchor : ed->cursor;
    size_t sb = ed->sel_anchor > ed->cursor ? ed->sel_anchor : ed->cursor;

    if (ed->len == 0) {
        ed->scroll_x = 0.0f;
        ed->scroll_y = 0.0f;
        if (placeholder && placeholder[0]) {
            pr_plat_draw_text(ui->plat, PR_FONT_UI, pt - 0.5f, (PrVec2){inner.x0, inner.y0},
                              ui->theme.text_dim, iclip, placeholder, strlen(placeholder));
        }
        if (focused) {
            pr_plat_push_rect(ui->plat, pr_rect(inner.x0, inner.y0 + 1.0f, inner.x0 + 2.0f, inner.y0 + fm.line_height - 2.0f),
                              ui->theme.accent, iclip, 0.0f, 0.0f, 0.5f);
        }
    } else if (multiline) {
        PrEditRow *rows = NULL;
        int n_rows = text_edit_wrap_rows(ui, PR_FONT_MONO, pt, inner_w, ed->buf, ed->len, &rows);
        float total_h = (float)n_rows * fm.line_height;
        float max_scroll = total_h - inner_h;
        if (max_scroll < 0.0f) max_scroll = 0.0f;

        /* Mouse wheel scroll when hovering inside multiline box */
        if (sig.hovered && ui->scroll_delta.y != 0.0f && max_scroll > 0.0f) {
            ed->scroll_y -= ui->scroll_delta.y * 28.0f;
            ui->scroll_delta.y = 0.0f;
        }

        int cur_r = text_edit_cursor_row(rows, n_rows, ed->cursor, ed->buf);
        float caret_y_rel = (float)cur_r * fm.line_height;
        if (caret_moved) {
            if (caret_y_rel < ed->scroll_y) {
                ed->scroll_y = caret_y_rel;
            } else if (caret_y_rel + fm.line_height > ed->scroll_y + inner_h) {
                ed->scroll_y = caret_y_rel + fm.line_height - inner_h;
            }
        }
        if (ed->scroll_y < 0.0f) ed->scroll_y = 0.0f;
        if (ed->scroll_y > max_scroll) ed->scroll_y = max_scroll;

        for (int ri = 0; ri < n_rows; ri++) {
            float ry = inner.y0 + (float)ri * fm.line_height - ed->scroll_y;
            if (ry + fm.line_height < iclip.y0 || ry > iclip.y1) continue;
            size_t rs = rows[ri].start, re = rows[ri].end;
            if (sb > sa && sb > rs && sa <= re && (sa < re || (rs == re && sb > rs))) {
                size_t ha = (sa > rs) ? sa : rs;
                size_t hb = (sb < re) ? sb : re;
                float sx0 = inner.x0 + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + rs, ha - rs);
                float sx1 = inner.x0 + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf + rs, hb - rs);
                if (sb > re) sx1 += fm.mono_advance * 0.5f;
                if (sx1 <= sx0 + 2.0f) sx1 = sx0 + 4.0f;
                pr_plat_push_rect(ui->plat, pr_rect(sx0, ry, sx1, ry + fm.line_height - 1.0f),
                                  pr_rgba(0x58A6FF, 0.30f), iclip, 2.0f, 0.0f, 0.5f);
            }
            if (re > rs) {
                pr_plat_draw_text(ui->plat, PR_FONT_MONO, pt, (PrVec2){inner.x0, ry},
                                  ui->theme.text, iclip, ed->buf + rs, re - rs);
            }
        }

        if (focused && cur_r >= 0 && cur_r < n_rows) {
            float cx = inner.x0 + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt,
                                                       ed->buf + rows[cur_r].start, ed->cursor - rows[cur_r].start);
            float cy = inner.y0 + caret_y_rel - ed->scroll_y;
            if (cx > inner.x1 - 2.0f) cx = inner.x1 - 2.0f;
            pr_plat_push_rect(ui->plat, pr_rect(cx, cy + 1.0f, cx + 2.0f, cy + fm.line_height - 2.0f),
                              ui->theme.accent, iclip, 0.0f, 0.0f, 0.5f);
        }

        /* Thin scrollbar thumb when prompt exceeds max auto-grow height */
        if (max_scroll > 1.0f && inner_h > 20.0f) {
            float track_h = pr_rect_h(r) - 10.0f;
            float thumb_h = track_h * (inner_h / total_h);
            if (thumb_h < 20.0f) thumb_h = 20.0f;
            float t = ed->scroll_y / max_scroll;
            float sby = r.y0 + 5.0f + t * (track_h - thumb_h);
            PrRect sb_r = pr_rect(r.x1 - 6.0f, sby, r.x1 - 2.5f, sby + thumb_h);
            pr_plat_push_rect(ui->plat, sb_r, pr_rgba(0x7DAEE8, 0.34f), clip, 2.0f, 0.0f, 0.5f);
        }
        free(rows);
    } else {
        /* Single-line input with horizontal caret-follow scroll + selection highlight */
        float total_w = pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf, ed->len);
        float caret_x_rel = pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf, ed->cursor);
        float max_sx = total_w - inner_w + 6.0f;
        if (max_sx < 0.0f) max_sx = 0.0f;
        if (caret_moved || ed->scroll_x > max_sx) {
            if (caret_x_rel < ed->scroll_x) ed->scroll_x = caret_x_rel;
            else if (caret_x_rel > ed->scroll_x + inner_w - 6.0f) ed->scroll_x = caret_x_rel - (inner_w - 6.0f);
        }
        if (ed->scroll_x < 0.0f) ed->scroll_x = 0.0f;
        if (ed->scroll_x > max_sx) ed->scroll_x = max_sx;

        if (sb > sa) {
            float sx0 = inner.x0 + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf, sa) - ed->scroll_x;
            float sx1 = inner.x0 + pr_plat_measure_text(ui->plat, PR_FONT_MONO, pt, ed->buf, sb) - ed->scroll_x;
            pr_plat_push_rect(ui->plat, pr_rect(sx0, inner.y0, sx1, inner.y0 + fm.line_height - 1.0f),
                              pr_rgba(0x58A6FF, 0.30f), iclip, 2.0f, 0.0f, 0.5f);
        }
        pr_plat_draw_text(ui->plat, PR_FONT_MONO, pt, (PrVec2){inner.x0 - ed->scroll_x, inner.y0},
                          ui->theme.text, iclip, ed->buf, ed->len);
        if (focused) {
            float cx = inner.x0 + caret_x_rel - ed->scroll_x;
            pr_plat_push_rect(ui->plat, pr_rect(cx, inner.y0 + 1.0f, cx + 2.0f, inner.y0 + fm.line_height - 2.0f),
                              ui->theme.accent, iclip, 0.0f, 0.0f, 0.5f);
        }
    }
    return submitted;
}

/* ---------- Binary-Split Dockable Panel Tree ---------- */

static uint64_t g_panel_id_seq = 0x10000ULL;

PrPanel *pr_panel_leaf(uint64_t id, const int *tabs, int n_tabs) {
    PrPanel *p = calloc(1, sizeof(*p));
    p->id = id;
    p->split_axis = PR_SPLIT_NONE;
    p->split_pct = 0.5f;
    p->n_tabs = (n_tabs > PR_UI_MAX_TABS) ? PR_UI_MAX_TABS : n_tabs;
    for (int i = 0; i < p->n_tabs; i++) p->tabs[i] = tabs[i];
    return p;
}

PrPanel *pr_panel_split(uint64_t id, PrSplitAxis axis, float pct, PrPanel *a, PrPanel *b) {
    PrPanel *p = calloc(1, sizeof(*p));
    p->id = id;
    p->split_axis = axis;
    p->split_pct = pct;
    p->child[0] = a;
    p->child[1] = b;
    return p;
}

void pr_panel_free(PrPanel *p) {
    if (!p) return;
    pr_panel_free(p->child[0]);
    pr_panel_free(p->child[1]);
    free(p);
}

void pr_panel_layout(PrUi *ui, PrPanel *p, PrRect area, PrRect clip) {
    if (!p) return;
    p->computed_rect = area;
    if (p->split_axis == PR_SPLIT_NONE) {
        pr_ui_obs_record(ui, "panel", "", area, clip, true);
        return;
    }

    PrRect r0, r1;
    bool c0_col = (p->child[0] && p->child[0]->split_axis == PR_SPLIT_NONE && p->child[0]->collapsed);
    bool c1_col = (p->child[1] && p->child[1]->split_axis == PR_SPLIT_NONE && p->child[1]->collapsed);

    if (p->split_axis == PR_SPLIT_Y && (c0_col != c1_col)) {
        /* Collapsed vertical sibling shrinks cleanly to a 28px header strip! */
        if (c0_col) {
            r0 = pr_rect(area.x0, area.y0, area.x1, area.y0 + 28.0f);
            r1 = pr_rect(area.x0, area.y0 + 29.0f, area.x1, area.y1);
        } else {
            r0 = pr_rect(area.x0, area.y0, area.x1, area.y1 - 29.0f);
            r1 = pr_rect(area.x0, area.y1 - 28.0f, area.x1, area.y1);
        }
        pr_panel_layout(ui, p->child[0], r0, clip);
        pr_panel_layout(ui, p->child[1], r1, clip);
        return;
    }

    if (p->split_axis == PR_SPLIT_X) {
        float sx = floorf(area.x0 + pr_rect_w(area) * p->split_pct);
        r0 = pr_rect(area.x0, area.y0, sx - 1.0f, area.y1);
        r1 = pr_rect(sx + 1.0f, area.y0, area.x1, area.y1);
    } else {
        float sy = floorf(area.y0 + pr_rect_h(area) * p->split_pct);
        r0 = pr_rect(area.x0, area.y0, area.x1, sy - 1.0f);
        r1 = pr_rect(area.x0, sy + 1.0f, area.x1, area.y1);
    }
    pr_panel_layout(ui, p->child[0], r0, clip);
    pr_panel_layout(ui, p->child[1], r1, clip);
    ui_splitter(ui, p->id ^ 0x55AA55AA12345678ULL, area, p->split_axis, &p->split_pct, clip);
}

/* Split: "x 0.220 first second" (or y). Leaf: "t collapsed active count view..." */
bool pr_panel_write(const PrPanel *p, char *out, size_t cap) {
    if (!p) return false;
    size_t len = strlen(out);
    if (p->split_axis != PR_SPLIT_NONE) {
        int n = snprintf(out + len, cap - len, "%c %.3f ", p->split_axis == PR_SPLIT_X ? 'x' : 'y', (double)p->split_pct);
        return n > 0 && (size_t)n < cap - len && pr_panel_write(p->child[0], out, cap) && pr_panel_write(p->child[1], out, cap);
    }
    int n = snprintf(out + len, cap - len, "t %d %d %d ", p->collapsed, p->active_tab, p->n_tabs);
    for (int i = 0; i < p->n_tabs && n > 0 && (size_t)n < cap - len; i++) {
        len += (size_t)n;
        n = snprintf(out + len, cap - len, "%d ", p->tabs[i]);
    }
    return n > 0 && (size_t)n < cap - len;
}

static PrPanel *read_panel(const char **text, int n_views, uint32_t *seen, int depth) {
    char kind = 0;
    int used = 0;
    if (depth > n_views || sscanf(*text, " %c%n", &kind, &used) != 1) return NULL;
    *text += used;
    if (kind == 'x' || kind == 'y') {
        float pct = 0.0f;
        if (sscanf(*text, "%f%n", &pct, &used) != 1 || !(pct >= 0.12f && pct <= 0.88f)) return NULL;
        *text += used;
        PrPanel *a = read_panel(text, n_views, seen, depth + 1);
        PrPanel *b = a ? read_panel(text, n_views, seen, depth + 1) : NULL;
        if (!b) { pr_panel_free(a); return NULL; }
        return pr_panel_split(++g_panel_id_seq, kind == 'x' ? PR_SPLIT_X : PR_SPLIT_Y, pct, a, b);
    }
    int collapsed = 0, active = 0, n = 0, tabs[PR_UI_MAX_TABS];
    if (kind != 't' || sscanf(*text, "%d %d %d%n", &collapsed, &active, &n, &used) != 3) return NULL;
    if (n < 1 || n > PR_UI_MAX_TABS || active < 0 || active >= n) return NULL;
    *text += used;
    for (int i = 0; i < n; i++) {
        int v = -1;
        if (sscanf(*text, "%d%n", &v, &used) != 1 || v < 0 || v >= n_views || (*seen & (1u << v))) return NULL;
        *text += used;
        *seen |= 1u << v;
        tabs[i] = v;
    }
    PrPanel *p = pr_panel_leaf(++g_panel_id_seq, tabs, n);
    p->active_tab = active;
    p->collapsed = collapsed != 0;
    return p;
}

PrPanel *pr_panel_read(const char *text, int n_views) {
    uint32_t seen = 0;
    PrPanel *p = read_panel(&text, n_views, &seen, 0);
    if (p && seen == (1u << n_views) - 1u) return p;
    pr_panel_free(p);
    return NULL;
}

PrPanel *pr_panel_find_view(PrPanel *root, int view_id, int *out_tab_idx) {
    if (!root) return NULL;
    if (root->split_axis == PR_SPLIT_NONE) {
        for (int i = 0; i < root->n_tabs; i++) {
            if (root->tabs[i] == view_id) {
                if (out_tab_idx) *out_tab_idx = i;
                return root;
            }
        }
        return NULL;
    }
    PrPanel *f = pr_panel_find_view(root->child[0], view_id, out_tab_idx);
    return f ? f : pr_panel_find_view(root->child[1], view_id, out_tab_idx);
}

static PrPanel *find_leaf_at(PrPanel *p, PrVec2 pt) {
    if (!p) return NULL;
    if (!pr_rect_contains(p->computed_rect, pt)) return NULL;
    if (p->split_axis == PR_SPLIT_NONE) return p;
    PrPanel *a = find_leaf_at(p->child[0], pt);
    return a ? a : find_leaf_at(p->child[1], pt);
}

static PrDropZone compute_drop_zone(PrRect r, PrVec2 pt) {
    if (pt.y <= r.y0 + 32.0f) return PR_DROP_CENTER;
    float w = pr_rect_w(r), h = pr_rect_h(r);
    float rx = (pt.x - r.x0) / (w > 1.0f ? w : 1.0f);
    float ry = (pt.y - r.y0) / (h > 1.0f ? h : 1.0f);
    if (rx < 0.24f) return PR_DROP_LEFT;
    if (rx > 0.76f) return PR_DROP_RIGHT;
    if (ry < 0.24f) return PR_DROP_TOP;
    if (ry > 0.76f) return PR_DROP_BOTTOM;
    return PR_DROP_CENTER;
}

static PrRect drop_zone_rect(PrRect r, PrDropZone z) {
    float mx = 0.5f * (r.x0 + r.x1);
    float my = 0.5f * (r.y0 + r.y1);
    switch (z) {
        case PR_DROP_LEFT:   return pr_rect(r.x0 + 2.0f, r.y0 + 2.0f, mx - 2.0f, r.y1 - 2.0f);
        case PR_DROP_RIGHT:  return pr_rect(mx + 2.0f, r.y0 + 2.0f, r.x1 - 2.0f, r.y1 - 2.0f);
        case PR_DROP_TOP:    return pr_rect(r.x0 + 2.0f, r.y0 + 2.0f, r.x1 - 2.0f, my - 2.0f);
        case PR_DROP_BOTTOM: return pr_rect(r.x0 + 2.0f, my + 2.0f, r.x1 - 2.0f, r.y1 - 2.0f);
        default:             return pr_rect(r.x0 + 4.0f, r.y0 + 4.0f, r.x1 - 4.0f, r.y1 - 4.0f);
    }
}

static bool replace_panel_ptr(PrPanel **slot, PrPanel *target, PrPanel *replacement) {
    if (!slot || !*slot) return false;
    if (*slot == target) { *slot = replacement; return true; }
    if ((*slot)->split_axis == PR_SPLIT_NONE) return false;
    return replace_panel_ptr(&(*slot)->child[0], target, replacement) ||
           replace_panel_ptr(&(*slot)->child[1], target, replacement);
}

static PrPanel *prune_empty_leaves(PrPanel *p) {
    if (!p) return NULL;
    if (p->split_axis == PR_SPLIT_NONE) {
        if (p->n_tabs <= 0) { free(p); return NULL; }
        if (p->active_tab >= p->n_tabs) p->active_tab = p->n_tabs - 1;
        return p;
    }
    p->child[0] = prune_empty_leaves(p->child[0]);
    p->child[1] = prune_empty_leaves(p->child[1]);
    if (!p->child[0] && !p->child[1]) { free(p); return NULL; }
    if (!p->child[0]) { PrPanel *keep = p->child[1]; free(p); return keep; }
    if (!p->child[1]) { PrPanel *keep = p->child[0]; free(p); return keep; }
    return p;
}


bool pr_panel_handle_tab_drag(PrUi *ui, PrPanel **io_root, PrRect clip) {
    if (!ui || !io_root || !*io_root) return false;
    PrTabDrag *td = &ui->tab_drag;
    if (!td->pressing && !td->active) return false;

    if (td->pressing && !td->active) {
        float dx = ui->mouse.x - td->press_pos.x;
        float dy = ui->mouse.y - td->press_pos.y;
        if (dx * dx + dy * dy >= 36.0f) {
            td->active = true;
        }
    }

    bool changed = false;
    if (td->active) {
        PrPanel *dst = find_leaf_at(*io_root, ui->mouse);
        PrDropZone zone = dst ? compute_drop_zone(dst->computed_rect, ui->mouse) : PR_DROP_NONE;
        /* Disallow no-op drop onto same single-tab leaf */
        if (dst == td->src_panel && dst->n_tabs <= 1) zone = PR_DROP_NONE;
        if (dst == td->src_panel && zone == PR_DROP_CENTER) zone = PR_DROP_NONE;
        if (zone == PR_DROP_CENTER && dst && dst->n_tabs >= PR_UI_MAX_TABS) zone = PR_DROP_NONE;

        if (dst && zone != PR_DROP_NONE) {
            PrRect dr = drop_zone_rect(dst->computed_rect, zone);
            pr_plat_push_rect(ui->plat, dr, pr_rgba(0xEB5E43, 0.16f), clip, 4.0f, 0.0f, 0.5f);
            pr_plat_push_rect(ui->plat, dr, ui->theme.accent, clip, 4.0f, 1.5f, 0.5f);
        }

        /* Floating ghost tab pill following cursor */
        float gw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, td->label, strlen(td->label)) + 24.0f;
        PrRect gr = pr_rect(ui->mouse.x - gw * 0.5f, ui->mouse.y - 13.0f, ui->mouse.x + gw * 0.5f, ui->mouse.y + 13.0f);
        pr_plat_push_rect(ui->plat, gr, ui->theme.bg_active, clip, 5.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, gr, ui->theme.accent, clip, 5.0f, 1.0f, 0.5f);
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, 11.5f, (PrVec2){gr.x0 + 12.0f, gr.y0 + 5.0f},
                          ui->theme.text, clip, td->label, strlen(td->label));

        if (ui->mouse_released || !ui->mouse_down) {
            if (dst && zone != PR_DROP_NONE && td->src_panel &&
                td->src_tab_idx >= 0 && td->src_tab_idx < td->src_panel->n_tabs) {
                int vid = td->src_panel->tabs[td->src_tab_idx];
                /* Remove from source leaf */
                for (int k = td->src_tab_idx; k + 1 < td->src_panel->n_tabs; k++) {
                    td->src_panel->tabs[k] = td->src_panel->tabs[k + 1];
                }
                td->src_panel->n_tabs--;
                if (td->src_panel->active_tab >= td->src_panel->n_tabs && td->src_panel->n_tabs > 0) {
                    td->src_panel->active_tab = td->src_panel->n_tabs - 1;
                }

                if (zone == PR_DROP_CENTER) {
                    dst->tabs[dst->n_tabs] = vid;
                    dst->active_tab = dst->n_tabs;
                    dst->n_tabs++;
                    dst->collapsed = false;
                } else {
                    int one_tab[1] = { vid };
                    PrPanel *nl = pr_panel_leaf(++g_panel_id_seq, one_tab, 1);
                    PrSplitAxis ax = (zone == PR_DROP_LEFT || zone == PR_DROP_RIGHT) ? PR_SPLIT_X : PR_SPLIT_Y;
                    bool first = (zone == PR_DROP_LEFT || zone == PR_DROP_TOP);
                    PrPanel *sp = pr_panel_split(++g_panel_id_seq, ax, 0.5f, first ? nl : dst, first ? dst : nl);
                    replace_panel_ptr(io_root, dst, sp);
                }
                *io_root = prune_empty_leaves(*io_root);
                changed = true;
            }
            memset(td, 0, sizeof(*td));
        }
    } else if (ui->mouse_released || !ui->mouse_down) {
        memset(td, 0, sizeof(*td));
    }
    return changed;
}

/* ---------- Shared Native Markdown Renderer (Chat + Editor Preview) ---------- */

enum {
    MD_STY_NORMAL   = 0,
    MD_STY_BOLD     = 1,
    MD_STY_ITALIC   = 2,
    MD_STY_CODE     = 3,
    MD_STY_LINK     = 4,
    MD_STY_WIKILINK = 5,
};

typedef struct {
    size_t p_start;
    size_t p_end;
    bool   is_wiki;
    char   target[512];
} MdLinkSpan;

static bool md_find_marker(const char *s, size_t len, size_t from, const char *m, size_t mlen, size_t *out_pos) {
    for (size_t i = from; i + mlen <= len; i++) {
        if (s[i] == '\\' && i + 1 < len) { i++; continue; }
        if (memcmp(s + i, m, mlen) == 0) {
            if (out_pos) *out_pos = i;
            return true;
        }
    }
    return false;
}

/* Parse inline Markdown (**bold**, __bold__, *italic*, `code`, [label](url), bare https://...,
 * and optionally [[Wiki Link]] / [[Wiki Link|alias]]) into parallel visible text + style bytes. */
static size_t md_parse_inline(
    const char *src, size_t len, char **out_plain, uint8_t **out_sty,
    bool parse_wikilinks, MdLinkSpan *out_links, int max_links, int *out_n_links
) {
    if (out_n_links) *out_n_links = 0;
    size_t cap = len + 16;
    char *p = malloc(cap);
    uint8_t *st = malloc(cap);
    if (!p || !st) { free(p); free(st); *out_plain = NULL; *out_sty = NULL; return 0; }

    size_t w = 0;
    size_t i = 0;
    bool bold = false;
    while (i < len) {
        /* Backslash escape for Markdown punctuation */
        if (src[i] == '\\' && i + 1 < len &&
            (src[i + 1] == '*' || src[i + 1] == '_' || src[i + 1] == '`' ||
             src[i + 1] == '[' || src[i + 1] == ']' || src[i + 1] == '\\')) {
            p[w] = src[i + 1];
            st[w] = bold ? MD_STY_BOLD : MD_STY_NORMAL;
            w++;
            i += 2;
            continue;
        }
        /* Inline code span `...` */
        if (src[i] == '`') {
            size_t end_tick = 0;
            if (md_find_marker(src, len, i + 1, "`", 1, &end_tick) && end_tick > i + 1) {
                for (size_t k = i + 1; k < end_tick; k++) {
                    p[w] = src[k];
                    st[w] = MD_STY_CODE;
                    w++;
                }
                i = end_tick + 1;
                continue;
            }
        }
        /* Bold **...** or __...__ (streams cleanly even before closing marker arrives) */
        if (i + 1 < len && ((src[i] == '*' && src[i + 1] == '*') || (src[i] == '_' && src[i + 1] == '_'))) {
            if (bold) {
                bold = false;
                i += 2;
                continue;
            }
            /* Avoid swallowing bare `**` at end of line */
            if (i + 2 < len && src[i + 2] != ' ') {
                bold = true;
                i += 2;
                continue;
            }
        }
        /* Italic *...* (only when closed on same line and not surrounding spaces) */
        if (src[i] == '*' && !bold && i + 1 < len && src[i + 1] != ' ' && src[i + 1] != '*') {
            size_t close_it = 0;
            if (md_find_marker(src, len, i + 1, "*", 1, &close_it) && close_it > i + 1 && src[close_it - 1] != ' ') {
                for (size_t k = i + 1; k < close_it; k++) {
                    p[w] = src[k];
                    st[w] = MD_STY_ITALIC;
                    w++;
                }
                i = close_it + 1;
                continue;
            }
        }
        /* Inline [[Wiki Link]] or [[Wiki Link|alias]] (rendered inline without [[ ]] brackets) */
        if (parse_wikilinks && i + 4 <= len && src[i] == '[' && src[i + 1] == '[') {
            size_t cl = i + 2;
            while (cl + 1 < len && src[cl] != '\n' && !(src[cl] == ']' && src[cl + 1] == ']')) cl++;
            if (cl + 1 < len && src[cl] == ']' && src[cl + 1] == ']' && cl > i + 2) {
                const char *inner = src + i + 2;
                size_t ilen = cl - (i + 2);
                const char *bar = memchr(inner, '|', ilen);
                const char *tgt_s = inner;
                size_t tgt_l = bar ? (size_t)(bar - inner) : ilen;
                const char *disp_s = bar ? (bar + 1) : inner;
                size_t disp_l = bar ? (size_t)((inner + ilen) - (bar + 1)) : ilen;
                while (tgt_l > 0 && isspace((unsigned char)*tgt_s)) { tgt_s++; tgt_l--; }
                while (tgt_l > 0 && isspace((unsigned char)tgt_s[tgt_l - 1])) tgt_l--;
                if (disp_l == 0) { disp_s = tgt_s; disp_l = tgt_l; }
                if (tgt_l > 0 && disp_l > 0) {
                    size_t p_start = w;
                    for (size_t k = 0; k < disp_l; k++) {
                        p[w] = disp_s[k];
                        st[w] = MD_STY_WIKILINK;
                        w++;
                    }
                    if (out_links && out_n_links && *out_n_links < max_links) {
                        MdLinkSpan *ls = &out_links[(*out_n_links)++];
                        ls->p_start = p_start;
                        ls->p_end = w;
                        ls->is_wiki = true;
                        size_t tc = tgt_l < sizeof(ls->target) - 1 ? tgt_l : sizeof(ls->target) - 1;
                        memcpy(ls->target, tgt_s, tc);
                        ls->target[tc] = '\0';
                    }
                    i = cl + 2;
                    continue;
                }
            }
        }
        /* Standard Markdown link [label](url) — skip [[Wiki Links]] */
        if (src[i] == '[' && !(i + 1 < len && src[i + 1] == '[')) {
            size_t rb = i + 1;
            while (rb < len && src[rb] != ']' && src[rb] != '\n') rb++;
            if (rb < len && src[rb] == ']' && rb + 2 < len && src[rb + 1] == '(') {
                size_t rp = rb + 2;
                while (rp < len && src[rp] != ')' && src[rp] != '\n') rp++;
                if (rp < len && src[rp] == ')' && rb > i + 1) {
                    size_t p_start = w;
                    for (size_t k = i + 1; k < rb; k++) {
                        p[w] = src[k];
                        st[w] = MD_STY_LINK;
                        w++;
                    }
                    const char *u_s = src + rb + 2;
                    size_t u_l = rp - (rb + 2);
                    while (u_l > 0 && isspace((unsigned char)*u_s)) { u_s++; u_l--; }
                    while (u_l > 0 && isspace((unsigned char)u_s[u_l - 1])) u_l--;
                    if (u_l > 0 && out_links && out_n_links && *out_n_links < max_links) {
                        MdLinkSpan *ls = &out_links[(*out_n_links)++];
                        ls->p_start = p_start;
                        ls->p_end = w;
                        ls->is_wiki = false;
                        size_t uc = u_l < sizeof(ls->target) - 1 ? u_l : sizeof(ls->target) - 1;
                        memcpy(ls->target, u_s, uc);
                        ls->target[uc] = '\0';
                    }
                    i = rp + 1;
                    continue;
                }
            }
        }
        /* Bare http:// or https:// URL */
        if ((i + 8 <= len && strncmp(src + i, "https://", 8) == 0) ||
            (i + 7 <= len && strncmp(src + i, "http://", 7) == 0)) {
            size_t ue = i;
            while (ue < len && !isspace((unsigned char)src[ue]) &&
                   src[ue] != '<' && src[ue] != '>' && src[ue] != '"' && src[ue] != '\'') {
                ue++;
            }
            /* Trim common sentence-ending punctuation */
            while (ue > i + 8 && (src[ue - 1] == '.' || src[ue - 1] == ',' || src[ue - 1] == ';' ||
                                  src[ue - 1] == ':' || src[ue - 1] == '!' || src[ue - 1] == '?' ||
                                  src[ue - 1] == ')' || src[ue - 1] == ']')) {
                ue--;
            }
            if (ue > i + 8) {
                size_t p_start = w;
                for (size_t k = i; k < ue; k++) {
                    p[w] = src[k];
                    st[w] = MD_STY_LINK;
                    w++;
                }
                if (out_links && out_n_links && *out_n_links < max_links) {
                    MdLinkSpan *ls = &out_links[(*out_n_links)++];
                    ls->p_start = p_start;
                    ls->p_end = w;
                    ls->is_wiki = false;
                    size_t uc = (ue - i) < sizeof(ls->target) - 1 ? (ue - i) : sizeof(ls->target) - 1;
                    memcpy(ls->target, src + i, uc);
                    ls->target[uc] = '\0';
                }
                i = ue;
                continue;
            }
        }
        p[w] = src[i];
        st[w] = bold ? MD_STY_BOLD : MD_STY_NORMAL;
        w++;
        i++;
    }
    p[w] = '\0';
    *out_plain = p;
    *out_sty = st;
    return w;
}

static PrFontKind md_style_font(uint8_t sty, PrFontKind base_font) {
    if (sty == MD_STY_CODE) return PR_FONT_MONO;
    if (sty == MD_STY_BOLD) return (base_font == PR_FONT_MONO || base_font == PR_FONT_MONO_BOLD)
                                       ? PR_FONT_MONO_BOLD : PR_FONT_UI_BOLD;
    return base_font;
}

static float md_style_pt(uint8_t sty, float base_pt) {
    if (sty == MD_STY_CODE) return (base_pt > 11.5f) ? (base_pt - 1.0f) : base_pt;
    return base_pt;
}

static PrColor md_style_color(const PrUi *ui, uint8_t sty, PrColor base_col) {
    if (sty == MD_STY_CODE)     return pr_rgb(0xE6EDF3);
    if (sty == MD_STY_BOLD)     return ui->theme.text;
    if (sty == MD_STY_ITALIC)   return pr_rgb(0xC2D0E4);
    if (sty == MD_STY_LINK)     return ui->theme.blue;
    if (sty == MD_STY_WIKILINK) return ui->theme.purple;
    return base_col;
}

static float md_measure_rich_span(
    PrUi *ui, const char *plain, const uint8_t *sty, size_t a, size_t b,
    PrFontKind base_font, float base_pt
) {
    if (b <= a) return 0.0f;
    float w = 0.0f;
    size_t i = a;
    while (i < b) {
        uint8_t s = sty[i];
        size_t j = i + 1;
        while (j < b && sty[j] == s) j++;
        w += pr_plat_measure_text(ui->plat, md_style_font(s, base_font), md_style_pt(s, base_pt), plain + i, j - i);
        if (s == MD_STY_CODE) w += 6.0f; /* 3px left + 3px right pill padding */
        i = j;
    }
    return w;
}

static int md_wrap_rich_rows(
    PrUi *ui, const char *plain, const uint8_t *sty, size_t len,
    PrFontKind base_font, float base_pt, float max_w, PrEditRow **out_rows
) {
    int cap = 8, n = 0;
    PrEditRow *rows = malloc((size_t)cap * sizeof(PrEditRow));
    if (!rows) { *out_rows = NULL; return 0; }
    if (len == 0 || max_w < 16.0f) {
        rows[0] = (PrEditRow){0, len};
        *out_rows = rows;
        return 1;
    }

    size_t i = 0;
    while (i <= len) {
        size_t nl = i;
        while (nl < len && plain[nl] != '\n') nl++;
        if (nl == i) {
            if (n >= cap) {
                int ncap = cap * 2;
                PrEditRow *nr = realloc(rows, (size_t)ncap * sizeof(PrEditRow));
                if (!nr) break;
                rows = nr;
                cap = ncap;
            }
            rows[n++] = (PrEditRow){i, i};
            if (nl >= len) break;
            i = nl + 1;
            continue;
        }
        size_t cur = i;
        while (cur < nl) {
            size_t end = cur;
            if (md_measure_rich_span(ui, plain, sty, cur, nl, base_font, base_pt) <= max_w) {
                end = nl;
            } else {
                size_t p = cur, last_br = cur;
                while (p < nl) {
                    size_t next_p = p + 1;
                    while (next_p < nl && ((unsigned char)plain[next_p] & 0xC0u) == 0x80u) next_p++;
                    float w = md_measure_rich_span(ui, plain, sty, cur, next_p, base_font, base_pt);
                    if (w > max_w && p > cur) break;
                    if (plain[p] == ' ' || plain[p] == '\t' || plain[p] == '-' || plain[p] == '/') {
                        last_br = next_p;
                    }
                    p = next_p;
                }
                end = (last_br > cur && last_br < nl && (p - last_br) < 28) ? last_br : p;
                if (end == cur) {
                    end = cur + 1;
                    while (end < nl && ((unsigned char)plain[end] & 0xC0u) == 0x80u) end++;
                }
            }
            if (n >= cap) {
                int ncap = cap * 2;
                PrEditRow *nr = realloc(rows, (size_t)ncap * sizeof(PrEditRow));
                if (!nr) break;
                rows = nr;
                cap = ncap;
            }
            rows[n++] = (PrEditRow){cur, end};
            cur = end;
            while (cur < nl && plain[cur] == ' ') cur++;
        }
        if (nl >= len) break;
        i = nl + 1;
    }
    *out_rows = rows;
    return n;
}

static size_t md_rich_x_to_offset(
    PrUi *ui, const char *plain, const uint8_t *sty, size_t rs, size_t re,
    PrFontKind base_font, float base_pt, float rel_x
) {
    if (rel_x <= 0.0f || rs >= re) return rs;
    size_t best = rs;
    float prev_w = 0.0f;
    size_t p = rs;
    while (p < re) {
        size_t next_p = p + 1;
        while (next_p < re && ((unsigned char)plain[next_p] & 0xC0u) == 0x80u) next_p++;
        float w = md_measure_rich_span(ui, plain, sty, rs, next_p, base_font, base_pt);
        if (rel_x < 0.5f * (prev_w + w)) return best;
        prev_w = w;
        best = next_p;
        p = next_p;
    }
    return re;
}

/* Draw inline-styled Markdown text with drag/double-click/triple-click + Cmd+C selection
 * and inline clickable/hoverable [[Wiki Links]] (rendered cleanly without [[ ]] brackets). */
static float md_draw_rich_text(
    PrUi *ui, uint64_t key, PrFontKind base_font, float base_pt, PrVec2 pos, float max_w,
    PrColor base_col, PrRect clip, const char *md_text, size_t md_len, PrMdState *md_io
) {
    if (!md_text || md_len == 0 || max_w < 16.0f) return 0.0f;

    bool allow_wl = (md_io && md_io->enable_wikilinks);
    MdLinkSpan links[24];
    int n_links = 0;
    char *plain = NULL;
    uint8_t *sty = NULL;
    size_t plen = md_parse_inline(md_text, md_len, &plain, &sty, allow_wl, links, 24, &n_links);
    if (!plain || plen == 0) { free(plain); free(sty); return 0.0f; }

    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, base_font, base_pt);
    float lh = fm.line_height + 1.0f;

    PrEditRow *rows = NULL;
    int n_rows = md_wrap_rich_rows(ui, plain, sty, plen, base_font, base_pt, max_w, &rows);
    float total_h = (float)n_rows * lh;
    PrRect br = pr_rect(pos.x, pos.y, pos.x + max_w, pos.y + total_h);

    bool is_owner = (ui->text_sel.owner_key == key && key != 0);
    if ((br.y1 < clip.y0 || br.y0 > clip.y1) && !is_owner) {
        free(rows); free(plain); free(sty);
        return total_h;
    }

    PrUiSignal sig = pr_ui_interact(ui, key, br, clip);
    if (sig.hovered || sig.dragging) pr_plat_set_cursor(ui->plat, PR_CURSOR_IBEAM);

    if (sig.pressed) {
        ui->focus_key = key;
        ui->text_sel.owner_key = key;
        is_owner = true;
        int row = (int)floorf((ui->mouse.y - pos.y) / lh);
        if (row < 0) row = 0;
        if (row >= n_rows) row = n_rows - 1;
        size_t off = md_rich_x_to_offset(ui, plain, sty, rows[row].start, rows[row].end,
                                         base_font, base_pt, ui->mouse.x - pos.x);
        if (ui->mouse_clicks >= 3) {
            ui->text_sel.anchor = 0;
            ui->text_sel.caret = plen;
        } else if (ui->mouse_clicks == 2) {
            expand_word_bounds(plain, plen, off, &ui->text_sel.anchor, &ui->text_sel.caret);
        } else {
            ui->text_sel.anchor = off;
            ui->text_sel.caret = off;
        }
    } else if (sig.dragging && is_owner && ui->mouse_clicks <= 1) {
        int row = (int)floorf((ui->mouse.y - pos.y) / lh);
        size_t off;
        if (row < 0) off = 0;
        else if (row >= n_rows) off = plen;
        else off = md_rich_x_to_offset(ui, plain, sty, rows[row].start, rows[row].end,
                                       base_font, base_pt, ui->mouse.x - pos.x);
        ui->text_sel.caret = off;
    }

    if (is_owner) {
        if (ui->focus_key != key) {
            ui->text_sel.owner_key = 0;
            is_owner = false;
        } else {
            if (ui->text_sel.anchor > plen) ui->text_sel.anchor = plen;
            if (ui->text_sel.caret > plen)  ui->text_sel.caret = plen;
            for (size_t i = 0; i < ui->n_events; i++) {
                if (ui->events_taken[i]) continue;
                PrEvent *e = &ui->events[i];
                if (e->kind == PR_EV_KEY_DOWN && (e->mods & PR_MOD_CMD)) {
                    if (e->key == PR_KEY_C && ui->text_sel.anchor != ui->text_sel.caret) {
                        size_t sa = ui->text_sel.anchor < ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
                        size_t sb = ui->text_sel.anchor > ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
                        pr_plat_clipboard_set(plain + sa, sb - sa);
                        ui->events_taken[i] = true;
                    } else if (e->key == PR_KEY_A) {
                        ui->text_sel.anchor = 0;
                        ui->text_sel.caret = plen;
                        ui->events_taken[i] = true;
                    }
                }
            }
        }
    }

    size_t sa = 0, sb = 0;
    if (is_owner && ui->text_sel.anchor != ui->text_sel.caret) {
        sa = ui->text_sel.anchor < ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
        sb = ui->text_sel.anchor > ui->text_sel.caret ? ui->text_sel.anchor : ui->text_sel.caret;
    }

    for (int ri = 0; ri < n_rows; ri++) {
        float ry = pos.y + (float)ri * lh;
        if (ry + lh < clip.y0 || ry > clip.y1) continue;
        size_t rs = rows[ri].start, re = rows[ri].end;

        if (sb > sa && sb > rs && sa <= re && (sa < re || (rs == re && sb > rs))) {
            size_t ha = (sa > rs) ? sa : rs;
            size_t hb = (sb < re) ? sb : re;
            float sx0 = pos.x + md_measure_rich_span(ui, plain, sty, rs, ha, base_font, base_pt);
            float sx1 = pos.x + md_measure_rich_span(ui, plain, sty, rs, hb, base_font, base_pt);
            if (sb > re) sx1 += fm.mono_advance * 0.5f;
            if (sx1 <= sx0 + 2.0f) sx1 = sx0 + 4.0f;
            pr_plat_push_rect(ui->plat, pr_rect(sx0, ry, sx1, ry + lh - 1.0f),
                              pr_rgba(0x58A6FF, 0.30f), clip, 2.0f, 0.0f, 0.5f);
        }

        float rx = pos.x;
        size_t p = rs;
        while (p < re) {
            uint8_t s = sty[p];
            size_t q = p + 1;
            while (q < re && sty[q] == s) q++;
            PrFontKind fk = md_style_font(s, base_font);
            float fpt = md_style_pt(s, base_pt);
            PrColor fc = md_style_color(ui, s, base_col);
            float rw = pr_plat_measure_text(ui->plat, fk, fpt, plain + p, q - p);
            if (s == MD_STY_CODE) {
                PrRect pill = pr_rect(rx, ry, rx + rw + 6.0f, ry + lh - 1.5f);
                pr_plat_push_rect(ui->plat, pill, pr_rgba(0x7EB0F5, 0.10f), clip, 3.5f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pill, pr_rgba(0x7EB0F5, 0.16f), clip, 3.5f, 1.0f, 0.5f);
                pr_plat_draw_text(ui->plat, fk, fpt, (PrVec2){rx + 3.0f, ry + 0.5f}, fc, clip, plain + p, q - p);
                rx += rw + 6.0f;
            } else if (s == MD_STY_WIKILINK || s == MD_STY_LINK) {
                const MdLinkSpan *ls = NULL;
                for (int li = 0; li < n_links; li++) {
                    if (p >= links[li].p_start && p < links[li].p_end) { ls = &links[li]; break; }
                }
                PrRect lr = pr_rect(rx - 2.0f, ry, rx + rw + 2.0f, ry + lh - 1.5f);
                bool bl = (pr_rect_w(ui->blacklist_rect) > 0.0f && pr_rect_contains(ui->blacklist_rect, ui->mouse));
                bool hov = (!bl && pr_rect_contains(lr, ui->mouse) && pr_rect_contains(clip, ui->mouse));
                uint32_t tint_hex = (s == MD_STY_WIKILINK) ? 0xB388FFu : 0x7DA9D8u;
                if (ls) {
                    pr_ui_obs_record(ui, ls->is_wiki ? "wikilink" : "link", ls->target, lr, clip, hov);
                    if (hov) {
                        pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                        if (md_io) {
                            if (ls->is_wiki) {
                                snprintf(md_io->hovered_wikilink, sizeof(md_io->hovered_wikilink), "%s", ls->target);
                                md_io->hovered_wikilink_rect = lr;
                                if (sig.clicked && sa == sb) {
                                    snprintf(md_io->clicked_wikilink, sizeof(md_io->clicked_wikilink), "%s", ls->target);
                                }
                            } else {
                                snprintf(md_io->hovered_link, sizeof(md_io->hovered_link), "%s", ls->target);
                                md_io->hovered_link_rect = lr;
                                if (sig.clicked && sa == sb) {
                                    snprintf(md_io->clicked_link, sizeof(md_io->clicked_link), "%s", ls->target);
                                }
                            }
                        }
                    }
                }
                if (hov) {
                    pr_plat_push_rect(ui->plat, lr, pr_rgba(tint_hex, 0.14f), clip, 3.5f, 0.0f, 0.5f);
                }
                pr_plat_push_rect(ui->plat, pr_rect(rx, ry + lh - 2.5f, rx + rw, ry + lh - 1.5f),
                                  pr_rgba(tint_hex, hov ? 0.85f : 0.42f), clip, 0.0f, 0.0f, 0.5f);
                pr_plat_draw_text(ui->plat, fk, fpt, (PrVec2){rx, ry}, fc, clip, plain + p, q - p);
                rx += rw;
            } else {
                pr_plat_draw_text(ui->plat, fk, fpt, (PrVec2){rx, ry}, fc, clip, plain + p, q - p);
                rx += rw;
            }
            p = q;
        }
    }

    free(rows);
    free(plain);
    free(sty);
    return total_h;
}

static size_t md_line_end(const char *s, size_t len, size_t off) {
    while (off < len && s[off] != '\n') off++;
    return off;
}

static bool md_is_hr(const char *s, size_t len) {
    while (len > 0 && (*s == ' ' || *s == '\t')) { s++; len--; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) len--;
    if (len < 3) return false;
    char ch = s[0];
    if (ch != '-' && ch != '*' && ch != '_') return false;
    int cnt = 0;
    for (size_t i = 0; i < len; i++) {
        if (s[i] == ch) cnt++;
        else if (s[i] != ' ') return false;
    }
    return cnt >= 3;
}

static bool md_is_table_sep(const char *s, size_t len) {
    while (len > 0 && (*s == ' ' || *s == '\t')) { s++; len--; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) len--;
    if (len < 3 || memchr(s, '|', len) == NULL) return false;
    int dashes = 0;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        if (c == '-') dashes++;
        else if (c != '|' && c != ':' && c != ' ' && c != '\t') return false;
    }
    return dashes >= 2;
}

typedef struct {
    const char *ptr;
    size_t      len;
} MdCell;

static int md_split_table_row(const char *s, size_t len, MdCell out[8]) {
    while (len > 0 && (*s == ' ' || *s == '\t')) { s++; len--; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) len--;
    if (len > 0 && s[0] == '|') { s++; len--; }
    if (len > 0 && s[len - 1] == '|') len--;
    int n = 0;
    size_t i = 0;
    while (i <= len && n < 8) {
        size_t bar = i;
        while (bar < len && s[bar] != '|') bar++;
        const char *cs = s + i;
        size_t cl = bar - i;
        while (cl > 0 && (*cs == ' ' || *cs == '\t')) { cs++; cl--; }
        while (cl > 0 && (cs[cl - 1] == ' ' || cs[cl - 1] == '\t')) cl--;
        out[n++] = (MdCell){ cs, cl };
        if (bar >= len) break;
        i = bar + 1;
    }
    return n;
}

static bool md_parse_ordered_list(const char *s, size_t len, size_t *out_indent, size_t *out_num_len, size_t *out_text_off) {
    size_t ind = 0;
    while (ind < len && s[ind] == ' ') ind++;
    size_t p = ind;
    while (p < len && s[p] >= '0' && s[p] <= '9' && (p - ind) < 4) p++;
    if (p == ind || p + 1 >= len) return false;
    if ((s[p] != '.' && s[p] != ')') || s[p + 1] != ' ') return false;
    *out_indent = ind;
    *out_num_len = (p - ind) + 1;
    *out_text_off = p + 2;
    return true;
}

static int md_advance_line(const char *text, size_t a, size_t b, int *io_line) {
    int nl = 0;
    for (size_t i = a; i < b; i++) {
        if (text[i] == '\n') nl++;
    }
    int line0 = *io_line;
    *io_line = line0 + nl;
    if (nl == 0) return line0;
    return (b > a && text[b - 1] == '\n') ? (line0 + nl - 1) : (line0 + nl);
}

static void md_record_block_highlight(
    PrUi *ui, PrMdState *io_state, PrRect clip,
    float pos_x, float pos_y, float max_w,
    float y0, float y1, int blk_line0, int blk_line1
) {
    if (!io_state || io_state->highlight_line <= 0) return;
    int hl0 = io_state->highlight_line;
    int hl1 = (io_state->highlight_end_line >= hl0) ? io_state->highlight_end_line : hl0;
    bool hit = (blk_line1 >= hl0 && blk_line0 <= hl1) ||
               (io_state->highlight_y < 0.0f && blk_line0 >= hl0);
    if (!hit) return;
    if (io_state->highlight_y < 0.0f) io_state->highlight_y = y0 - pos_y;
    if (y1 >= clip.y0 && y0 <= clip.y1) {
        PrRect hr = pr_rect(pos_x - 8.0f, y0 - 2.0f, pos_x + max_w + 6.0f, y1 + 2.0f);
        pr_plat_push_rect(ui->plat, hr, pr_rgba(0xEB5E43, 0.09f), clip, 4.0f, 0.0f, 0.5f);
        pr_plat_push_rect(ui->plat, pr_rect(hr.x0, hr.y0 + 2.0f, hr.x0 + 3.0f, hr.y1 - 2.0f),
                          ui->theme.accent, clip, 1.5f, 0.0f, 0.5f);
    }
}

float pr_ui_draw_markdown(
    PrUi *ui, uint64_t key, PrVec2 pos, float max_w, PrRect clip,
    const char *text, size_t len, PrMdState *io_state
) {
    if (io_state) {
        io_state->toggled_check_off = -1;
        io_state->clicked_wikilink[0] = '\0';
        io_state->highlight_y = -1.0f;
    }
    if (!text || len == 0 || max_w < 24.0f) return 0.0f;

    bool allow_cb   = io_state && io_state->enable_checkboxes;
    bool allow_wl   = io_state && io_state->enable_wikilinks;
    bool allow_copy = !io_state || io_state->enable_code_copy;

    float y = pos.y;
    size_t off = 0;
    int block_idx = 1;
    int cur_line = 1;

    while (off < len) {
        size_t blk_start = off;
        int blk_line0 = cur_line;
        size_t le = md_line_end(text, len, off);
        size_t ll = le - off;
        const char *ls = text + off;
        while (ll > 0 && ls[ll - 1] == '\r') ll--;

        /* Trim leading spaces for fence detection */
        size_t lead = 0;
        while (lead < ll && ls[lead] == ' ') lead++;

        /* 1. Fenced code block (```lang ... ``` or EOF while streaming) */
        if (ll - lead >= 3 && ls[lead] == '`' && ls[lead + 1] == '`' && ls[lead + 2] == '`') {
            char lang[32] = {0};
            const char *lp = ls + lead + 3;
            size_t lrem = ll - lead - 3;
            while (lrem > 0 && *lp == ' ') { lp++; lrem--; }
            size_t lc = 0;
            while (lc < lrem && lc + 1 < sizeof(lang) && !isspace((unsigned char)lp[lc])) {
                lang[lc] = lp[lc];
                lc++;
            }
            lang[lc] = '\0';

            size_t code_start = (le < len) ? (le + 1) : len;
            size_t cur = code_start;
            size_t code_end = len;
            size_t next_off = len;
            while (cur < len) {
                size_t cle = md_line_end(text, len, cur);
                size_t cll = cle - cur;
                const char *cls = text + cur;
                while (cll > 0 && cls[cll - 1] == '\r') cll--;
                size_t cld = 0;
                while (cld < cll && cls[cld] == ' ') cld++;
                if (cll - cld >= 3 && cls[cld] == '`' && cls[cld + 1] == '`' && cls[cld + 2] == '`') {
                    code_end = cur;
                    next_off = (cle < len) ? (cle + 1) : len;
                    break;
                }
                if (cle >= len) { code_end = len; next_off = len; break; }
                cur = cle + 1;
            }
            while (code_end > code_start && (text[code_end - 1] == '\n' || text[code_end - 1] == '\r')) code_end--;
            size_t code_len = (code_end > code_start) ? (code_end - code_start) : 0;

            float code_w = max_w - 22.0f;
            if (code_w < 60.0f) code_w = 60.0f;
            float body_h = (code_len > 0)
                ? pr_ui_measure_wrapped(ui, PR_FONT_MONO, 11.5f, code_w, text + code_start, code_len)
                : 16.0f;
            float hdr_h = 22.0f;
            float card_h = hdr_h + body_h + 14.0f;
            PrRect card = pr_rect(pos.x, y + 3.0f, pos.x + max_w, y + 3.0f + card_h);
            uint64_t ck = key ^ ((uint64_t)block_idx * 0x517CC1B727220A95ULL);

            if ((card.y1 >= clip.y0 && card.y0 <= clip.y1) || ui->text_sel.owner_key == ck) {
                pr_plat_push_rect(ui->plat, card, ui->theme.bg_input, clip, 6.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(card.x0, card.y0, card.x1, card.y0 + hdr_h),
                                  ui->theme.bg_card, clip, 5.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, pr_rect(card.x0, card.y0 + hdr_h - 1.0f, card.x1, card.y0 + hdr_h),
                                  ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, card, ui->theme.border, clip, 6.0f, 1.0f, 0.5f);

                const char *lbl = lang[0] ? lang : "code";
                pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 10.0f, (PrVec2){card.x0 + 10.0f, card.y0 + 5.0f},
                                  ui->theme.text_muted, clip, lbl, strlen(lbl));

                if (allow_copy && code_len > 0) {
                    PrRect cp_r = pr_rect(card.x1 - 50.0f, card.y0 + 2.5f, card.x1 - 6.0f, card.y0 + hdr_h - 2.5f);
                    if (pr_ui_button(ui, ck ^ 0xC091ULL, cp_r, clip, "Copy", false)) {
                        pr_plat_clipboard_set(text + code_start, code_len);
                    }
                }
                if (code_len > 0) {
                    pr_ui_draw_selectable_wrapped(ui, ck, PR_FONT_MONO, 11.5f,
                                                  (PrVec2){card.x0 + 11.0f, card.y0 + hdr_h + 6.0f},
                                                  code_w, pr_rgb(0xC9D1D9), clip, text + code_start, code_len);
                }
            }
            y += card_h + 10.0f;
            off = next_off;
            int blk_line1 = md_advance_line(text, blk_start, off, &cur_line);
            md_record_block_highlight(ui, io_state, clip, pos.x, pos.y, max_w,
                                      card.y0, card.y1, blk_line0, blk_line1);
            block_idx++;
            continue;
        }

        /* 2. Empty line or simple HTML wrapper tag (<p ...>, </p>, <img ...>) */
        if (ll == 0 ||
            (ll - lead >= 3 && ls[lead] == '<' && ls[ll - 1] == '>' &&
             (strncmp(ls + lead, "<p", 2) == 0 || strncmp(ls + lead, "</p>", 4) == 0 ||
              strncmp(ls + lead, "<img", 4) == 0 || strncmp(ls + lead, "<br", 3) == 0 ||
              strncmp(ls + lead, "<div", 4) == 0 || strncmp(ls + lead, "</div", 5) == 0))) {
            if (ll == 0) y += 7.0f;
            off = (le < len) ? (le + 1) : len;
            (void)md_advance_line(text, blk_start, off, &cur_line);
            block_idx++;
            continue;
        }

        /* 3. Markdown Table (header row + |---|---| separator + body rows) */
        if (memchr(ls, '|', ll) != NULL && le + 1 < len) {
            size_t nle = md_line_end(text, len, le + 1);
            size_t nll = nle - (le + 1);
            const char *nls = text + le + 1;
            while (nll > 0 && nls[nll - 1] == '\r') nll--;
            if (md_is_table_sep(nls, nll)) {
                MdCell hdr_cells[8];
                int ncols = md_split_table_row(ls, ll, hdr_cells);
                if (ncols >= 2) {
                    /* Collect body rows (up to 64) */
                    typedef struct { MdCell c[8]; int nc; } MdTRow;
                    MdTRow *trows = calloc(65, sizeof(MdTRow));
                    int nrows = 0;
                    if (trows) {
                        for (int c = 0; c < ncols; c++) trows[0].c[c] = hdr_cells[c];
                        trows[0].nc = ncols;
                        nrows = 1;

                        size_t cur = (nle < len) ? (nle + 1) : len;
                        while (cur < len && nrows < 65) {
                            size_t rle = md_line_end(text, len, cur);
                            size_t rll = rle - cur;
                            const char *rls = text + cur;
                            while (rll > 0 && rls[rll - 1] == '\r') rll--;
                            if (rll == 0 || memchr(rls, '|', rll) == NULL) break;
                            trows[nrows].nc = md_split_table_row(rls, rll, trows[nrows].c);
                            if (trows[nrows].nc > ncols && trows[nrows].nc <= 8) ncols = trows[nrows].nc;
                            nrows++;
                            cur = (rle < len) ? (rle + 1) : len;
                        }

                        /* Compute column widths proportionally */
                        float col_w[8] = {0};
                        float sum_w = 0.0f;
                        for (int c = 0; c < ncols; c++) {
                            float mw = 56.0f;
                            int sample_n = nrows < 8 ? nrows : 8;
                            for (int r = 0; r < sample_n; r++) {
                                if (c < trows[r].nc && trows[r].c[c].len > 0) {
                                    float cw = pr_plat_measure_text(ui->plat, PR_FONT_UI, 12.0f,
                                                                    trows[r].c[c].ptr, trows[r].c[c].len) + 18.0f;
                                    if (cw > 260.0f) cw = 260.0f;
                                    if (cw > mw) mw = cw;
                                }
                            }
                            col_w[c] = mw;
                            sum_w += mw;
                        }
                        float scale = (sum_w > 0.0f) ? (max_w / sum_w) : 1.0f;
                        for (int c = 0; c < ncols; c++) col_w[c] *= scale;

                        float tbl_y0 = y + 3.0f;
                        float ty = tbl_y0;
                        for (int r = 0; r < nrows; r++) {
                            /* Measure row height first */
                            float rh = 22.0f;
                            for (int c = 0; c < ncols; c++) {
                                if (c < trows[r].nc && trows[r].c[c].len > 0) {
                                    float cw = col_w[c] - 12.0f;
                                    if (cw < 24.0f) cw = 24.0f;
                                    float ch = pr_ui_measure_wrapped(ui, r == 0 ? PR_FONT_UI_BOLD : PR_FONT_UI,
                                                                     12.0f, cw, trows[r].c[c].ptr, trows[r].c[c].len) + 10.0f;
                                    if (ch > rh) rh = ch;
                                }
                            }
                            PrRect rr = pr_rect(pos.x, ty, pos.x + max_w, ty + rh);
                            int row_line = (r == 0) ? blk_line0 : (blk_line0 + 1 + r);
                            int hl0 = (io_state && io_state->highlight_line > 0) ? io_state->highlight_line : 0;
                            int hl1 = (hl0 > 0 && io_state->highlight_end_line >= hl0) ? io_state->highlight_end_line : hl0;
                            bool row_hl = (hl0 > 0 &&
                                           ((row_line >= hl0 && row_line <= hl1) ||
                                            (r == 0 && blk_line0 + 1 >= hl0 && blk_line0 + 1 <= hl1) ||
                                            (io_state->highlight_y < 0.0f && row_line >= hl0)));
                            if (row_hl && io_state->highlight_y < 0.0f) io_state->highlight_y = ty - pos.y;
                            if (rr.y1 >= clip.y0 && rr.y0 <= clip.y1) {
                                if (row_hl) {
                                    pr_plat_push_rect(ui->plat, rr, pr_rgba(0xEB5E43, 0.16f), clip, 0.0f, 0.0f, 0.5f);
                                    pr_plat_push_rect(ui->plat, pr_rect(rr.x0, rr.y0 + 1.0f, rr.x0 + 3.0f, rr.y1 - 1.0f),
                                                      ui->theme.accent, clip, 1.0f, 0.0f, 0.5f);
                                } else if (r == 0) {
                                    pr_plat_push_rect(ui->plat, rr, ui->theme.bg_card, clip, 4.0f, 0.0f, 0.5f);
                                } else if (r % 2 == 0) {
                                    pr_plat_push_rect(ui->plat, rr, pr_rgba(0x7EB0F5, 0.03f), clip, 0.0f, 0.0f, 0.5f);
                                } else {
                                    pr_plat_push_rect(ui->plat, rr, ui->theme.bg_panel, clip, 0.0f, 0.0f, 0.5f);
                                }
                                if (r > 0) {
                                    pr_plat_push_rect(ui->plat, pr_rect(rr.x0, rr.y0, rr.x1, rr.y0 + 1.0f),
                                                      ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
                                }
                            }
                            float cx = pos.x;
                            for (int c = 0; c < ncols; c++) {
                                if (c > 0 && rr.y1 >= clip.y0 && rr.y0 <= clip.y1) {
                                    pr_plat_push_rect(ui->plat, pr_rect(cx, rr.y0, cx + 1.0f, rr.y1),
                                                      pr_rgba(0x7DAEE8, 0.10f), clip, 0.0f, 0.0f, 0.5f);
                                }
                                if (c < trows[r].nc && trows[r].c[c].len > 0) {
                                    float cw = col_w[c] - 12.0f;
                                    if (cw < 20.0f) cw = 20.0f;
                                    uint64_t tk = key ^ ((uint64_t)(block_idx * 1009 + r * 17 + c) * 0x517CC1B727220A95ULL);
                                    md_draw_rich_text(ui, tk, r == 0 ? PR_FONT_UI_BOLD : PR_FONT_UI, 12.0f,
                                                      (PrVec2){cx + 6.0f, ty + 4.0f}, cw,
                                                      ui->theme.text,
                                                      pr_rect_intersect(pr_rect(cx, rr.y0, cx + col_w[c], rr.y1), clip),
                                                      trows[r].c[c].ptr, trows[r].c[c].len, io_state);
                                }
                                cx += col_w[c];
                            }
                            ty += rh;
                        }
                        PrRect tbl_r = pr_rect(pos.x, tbl_y0, pos.x + max_w, ty);
                        if (tbl_r.y1 >= clip.y0 && tbl_r.y0 <= clip.y1) {
                            pr_plat_push_rect(ui->plat, tbl_r, ui->theme.border, clip, 4.0f, 1.0f, 0.5f);
                        }
                        free(trows);
                        y = ty + 8.0f;
                        off = cur;
                        (void)md_advance_line(text, blk_start, off, &cur_line);
                        block_idx++;
                        continue;
                    }
                }
            }
        }

        /* 4. Horizontal Rule */
        if (md_is_hr(ls, ll)) {
            float hr_y0 = y;
            if (y + 10.0f >= clip.y0 && y <= clip.y1) {
                pr_plat_push_rect(ui->plat, pr_rect(pos.x, y + 5.0f, pos.x + max_w, y + 6.0f),
                                  ui->theme.border, clip, 0.0f, 0.0f, 0.5f);
            }
            y += 13.0f;
            off = (le < len) ? (le + 1) : len;
            int blk_line1 = md_advance_line(text, blk_start, off, &cur_line);
            md_record_block_highlight(ui, io_state, clip, pos.x, pos.y, max_w,
                                      hr_y0, y - 3.0f, blk_line0, blk_line1);
            block_idx++;
            continue;
        }

        /* 5. Heading (# .. ####) */
        if (ls[0] == '#') {
            int lvl = 0;
            while ((size_t)lvl < ll && ls[lvl] == '#' && lvl < 4) lvl++;
            if ((size_t)lvl < ll && ls[lvl] == ' ') {
                const char *txt = ls + lvl + 1;
                size_t tlen = ll - (size_t)lvl - 1;
                float hpt = (lvl == 1) ? 19.0f : (lvl == 2 ? 15.5f : (lvl == 3 ? 13.5f : 13.0f));
                PrColor hcol = (lvl <= 2) ? ui->theme.text : ui->theme.text_muted;
                y += (lvl == 1) ? 8.0f : 6.0f;
                float h_y0 = y;
                uint64_t hk = key ^ ((uint64_t)block_idx * 0x517CC1B727220A95ULL);
                float hh = md_draw_rich_text(ui, hk, PR_FONT_UI_BOLD, hpt, (PrVec2){pos.x, y}, max_w, hcol, clip, txt, tlen, io_state);
                float h_y1 = y + hh;
                y += hh + 4.0f;
                if (lvl == 1 && y >= clip.y0 && y <= clip.y1) {
                    pr_plat_push_rect(ui->plat, pr_rect(pos.x, y, pos.x + max_w, y + 1.0f),
                                      pr_rgba(0xEB5E43, 0.38f), clip, 0.0f, 0.0f, 0.5f);
                    y += 7.0f;
                }
                off = (le < len) ? (le + 1) : len;
                int blk_line1 = md_advance_line(text, blk_start, off, &cur_line);
                md_record_block_highlight(ui, io_state, clip, pos.x, pos.y, max_w,
                                          h_y0, h_y1, blk_line0, blk_line1);
                block_idx++;
                continue;
            }
        }

        /* 6. Blockquote (> ...), grouping consecutive > lines into one callout card */
        if (ls[lead] == '>') {
            size_t qcap = 256, qlen = 0;
            char *qbuf = malloc(qcap);
            size_t cur = off;
            while (cur < len) {
                size_t qle = md_line_end(text, len, cur);
                size_t qll = qle - cur;
                const char *qls = text + cur;
                while (qll > 0 && qls[qll - 1] == '\r') qll--;
                size_t qld = 0;
                while (qld < qll && qls[qld] == ' ') qld++;
                if (qld >= qll || qls[qld] != '>') break;
                const char *qt = qls + qld + 1;
                size_t qtl = qll - qld - 1;
                if (qtl > 0 && *qt == ' ') { qt++; qtl--; }
                if (qbuf) {
                    if (qlen + qtl + 2 > qcap) {
                        qcap = (qlen + qtl + 64) * 2;
                        char *nb = realloc(qbuf, qcap);
                        if (nb) qbuf = nb;
                    }
                    if (qlen > 0) qbuf[qlen++] = '\n';
                    memcpy(qbuf + qlen, qt, qtl);
                    qlen += qtl;
                    qbuf[qlen] = '\0';
                }
                cur = (qle < len) ? (qle + 1) : len;
            }
            if (qbuf && qlen > 0) {
                uint64_t qk = key ^ ((uint64_t)block_idx * 0x517CC1B727220A95ULL);
                float qw = max_w - 22.0f;
                if (qw < 60.0f) qw = 60.0f;
                /* Measure + draw in two clean passes using same rect */
                char *qp = NULL; uint8_t *qs = NULL;
                size_t qpl = md_parse_inline(qbuf, qlen, &qp, &qs, allow_wl, NULL, 0, NULL);
                PrEditRow *qrows = NULL;
                int qnr = md_wrap_rich_rows(ui, qp ? qp : "", qs, qpl, PR_FONT_UI, 12.5f, qw, &qrows);
                PrFontMetrics qfm = pr_plat_font_metrics(ui->plat, PR_FONT_UI, 12.5f);
                float qh = (float)qnr * (qfm.line_height + 1.0f);
                free(qrows); free(qp); free(qs);

                PrRect qr = pr_rect(pos.x, y + 2.0f, pos.x + max_w, y + 2.0f + qh + 10.0f);
                if ((qr.y1 >= clip.y0 && qr.y0 <= clip.y1) || ui->text_sel.owner_key == qk) {
                    pr_plat_push_rect(ui->plat, qr, ui->theme.bg_card, clip, 5.0f, 0.0f, 0.5f);
                    pr_plat_push_rect(ui->plat, pr_rect(qr.x0, qr.y0 + 3.0f, qr.x0 + 2.5f, qr.y1 - 3.0f), pr_rgba(0xEB5E43, 0.60f), clip, 1.0f, 0.0f, 0.5f);
                    md_draw_rich_text(ui, qk, PR_FONT_UI, 12.5f, (PrVec2){qr.x0 + 13.0f, qr.y0 + 5.0f},
                                      qw, ui->theme.text_muted, clip, qbuf, qlen, io_state);
                }
                y += pr_rect_h(qr) + 7.0f;
                int blk_line1 = md_advance_line(text, blk_start, cur, &cur_line);
                md_record_block_highlight(ui, io_state, clip, pos.x, pos.y, max_w,
                                          qr.y0, qr.y1, blk_line0, blk_line1);
                free(qbuf);
                off = cur;
                block_idx++;
                continue;
            }
            free(qbuf);
            off = cur;
            (void)md_advance_line(text, blk_start, off, &cur_line);
            block_idx++;
            continue;
        }

        /* 7. Task Checkbox (- [ ] / - [x]) */
        if (ll - lead >= 6 && (ls[lead] == '-' || ls[lead] == '*' || ls[lead] == '+') &&
            ls[lead + 1] == ' ' && ls[lead + 2] == '[' &&
            (ls[lead + 3] == ' ' || ls[lead + 3] == 'x' || ls[lead + 3] == 'X') &&
            ls[lead + 4] == ']' && ls[lead + 5] == ' ') {
            int nest = (int)(lead / 2);
            if (nest > 3) nest = 3;
            float x0 = pos.x + (float)nest * 16.0f;
            bool checked = (ls[lead + 3] == 'x' || ls[lead + 3] == 'X');
            PrRect cb = pr_rect(x0 + 2.0f, y + 2.0f, x0 + 16.0f, y + 16.0f);
            if (cb.y1 >= clip.y0 && cb.y0 <= clip.y1) {
                if (allow_cb) {
                    uint64_t ck = key ^ ((uint64_t)block_idx * 0x9E3779B97F4A7C15ULL);
                    PrUiSignal csig = pr_ui_interact(ui, ck, cb, clip);
                    if (csig.hovered) pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
                    if (csig.clicked) {
                        io_state->toggled_check_off = (int)(off + lead + 3);
                        checked = !checked;
                    }
                }
                pr_plat_push_rect(ui->plat, cb, checked ? pr_rgba(0x4FD1B8, 0.25f) : ui->theme.bg_input, clip, 3.0f, 0.0f, 0.5f);
                pr_plat_push_rect(ui->plat, cb, checked ? ui->theme.green : ui->theme.border, clip, 3.0f, 1.0f, 0.5f);
                if (checked) {
                    pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 10.0f, (PrVec2){cb.x0 + 3.0f, cb.y0},
                                      ui->theme.green, clip, "v", 1);
                }
            }
            uint64_t pk = key ^ ((uint64_t)block_idx * 0x517CC1B727220A95ULL);
            float cb_y0 = y;
            float th = md_draw_rich_text(ui, pk, PR_FONT_UI, 13.0f, (PrVec2){x0 + 24.0f, y},
                                         max_w - (float)nest * 16.0f - 24.0f,
                                         checked ? ui->theme.text_dim : ui->theme.text,
                                         clip, ls + lead + 6, ll - lead - 6, io_state);
            y += th + 5.0f;
            off = (le < len) ? (le + 1) : len;
            int blk_line1 = md_advance_line(text, blk_start, off, &cur_line);
            md_record_block_highlight(ui, io_state, clip, pos.x, pos.y, max_w,
                                      cb_y0, cb_y0 + th, blk_line0, blk_line1);
            block_idx++;
            continue;
        }

        /* 8. Bullet List (- / * / + with optional nested indentation) or Ordered List (1. ) */
        float indent = 0.0f;
        const char *txt = ls;
        size_t tlen = ll;
        size_t o_ind = 0, o_nlen = 0, o_toff = 0;

        if (ll - lead >= 2 && (ls[lead] == '-' || ls[lead] == '*' || ls[lead] == '+') && ls[lead + 1] == ' ') {
            int nest = (int)(lead / 2);
            if (nest > 3) nest = 3;
            float bx = pos.x + (float)nest * 16.0f;
            if (y + 14.0f >= clip.y0 && y <= clip.y1) {
                PrRect dot = pr_rect(bx + 5.0f, y + 6.5f, bx + 10.0f, y + 11.5f);
                if (nest == 0) pr_plat_push_rect(ui->plat, dot, ui->theme.accent, clip, 2.5f, 0.0f, 0.5f);
                else           pr_plat_push_rect(ui->plat, dot, ui->theme.text_muted, clip, 2.5f, 1.0f, 0.5f);
            }
            indent = (float)nest * 16.0f + 18.0f;
            txt = ls + lead + 2;
            tlen = ll - lead - 2;
        } else if (md_parse_ordered_list(ls, ll, &o_ind, &o_nlen, &o_toff)) {
            int nest = (int)(o_ind / 2);
            if (nest > 3) nest = 3;
            float bx = pos.x + (float)nest * 16.0f;
            if (y + 16.0f >= clip.y0 && y <= clip.y1) {
                pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 12.0f, (PrVec2){bx + 2.0f, y + 1.0f},
                                  ui->theme.blue, clip, ls + o_ind, o_nlen);
            }
            float nw = pr_plat_measure_text(ui->plat, PR_FONT_MONO_BOLD, 12.0f, ls + o_ind, o_nlen) + 8.0f;
            if (nw < 22.0f) nw = 22.0f;
            indent = (float)nest * 16.0f + nw;
            txt = ls + o_toff;
            tlen = ll - o_toff;
        }

        uint64_t pk = key ^ ((uint64_t)block_idx * 0x517CC1B727220A95ULL);
        float p_y0 = y;
        float th = md_draw_rich_text(ui, pk, PR_FONT_UI, 13.0f, (PrVec2){pos.x + indent, y},
                                     max_w - indent, ui->theme.text, clip, txt, tlen, io_state);
        y += th + 4.0f;

        off = (le < len) ? (le + 1) : len;
        int blk_line1 = md_advance_line(text, blk_start, off, &cur_line);
        md_record_block_highlight(ui, io_state, clip, pos.x, pos.y, max_w,
                                  p_y0, p_y0 + th, blk_line0, blk_line1);
        block_idx++;
    }

    return y - pos.y;
}
