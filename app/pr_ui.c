#include "pr_ui.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

PrTheme pr_theme_rad_dark(void) {
    PrTheme t;
    t.bg_panel     = pr_rgb(0x16191F);
    t.bg_header    = pr_rgb(0x1B1F27);
    t.bg_input     = pr_rgb(0x12151B);
    t.bg_hover     = pr_rgb(0x232934);
    t.bg_active    = pr_rgb(0x2D3545);
    t.border       = pr_rgb(0x29303D);
    t.accent       = pr_rgb(0xE06C50); /* Poisson Rouge coral */
    t.blue         = pr_rgb(0x58A6FF);
    t.amber        = pr_rgb(0xE5C07B);
    t.green        = pr_rgb(0x4EC9B0);
    t.purple       = pr_rgb(0xB388FF);
    t.red          = pr_rgb(0xF85149);
    t.text         = pr_rgb(0xE6EDF3);
    t.text_muted   = pr_rgb(0x9BA3B0);
    t.text_dim     = pr_rgb(0x636C79);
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
    ui->theme = pr_theme_rad_dark();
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
    ui->mouse_pressed = false;
    ui->mouse_released = false;
    ui->scroll_delta = (PrVec2){0.0f, 0.0f};
    ui->blacklist_rect = pr_rect(0.0f, 0.0f, 0.0f, 0.0f);
    ui->hot_key = 0;

    ui->n_events = pr_plat_pop_events(ui->plat, ui->events, 64);
    memset(ui->events_taken, 0, sizeof(ui->events_taken));
    for (size_t i = 0; i < ui->n_events; i++) {
        PrEvent *e = &ui->events[i];
        if (e->kind == PR_EV_MOUSE_DOWN && e->button == 0) {
            ui->mouse_pressed = true;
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
        ui->hot_key = key;
    }

    for (size_t i = 0; i < ui->n_events; i++) {
        if (ui->events_taken[i]) continue;
        PrEvent *e = &ui->events[i];
        if (e->kind == PR_EV_MOUSE_DOWN && e->button == 0) {
            if (ui->active_key == 0 && point_in_ui_rect(ui, hit, e->pos)) {
                ui->hot_key = key;
                ui->active_key = key;
                sig.pressed = true;
                sig.hovered = true;
                ui->events_taken[i] = true;
            }
        } else if (e->kind == PR_EV_MOUSE_UP && e->button == 0) {
            if (ui->active_key == key) {
                ui->active_key = 0;
                sig.released = true;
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

    PrColor base = active_accent ? pr_rgba(0xE06C50, 0.22f) : ui->theme.bg_header;
    PrColor bg = pr_color_lerp(base, active_accent ? pr_rgba(0xE06C50, 0.34f) : ui->theme.bg_hover, sl->hot_t);
    bg = pr_color_lerp(bg, ui->theme.bg_active, sl->active_t);
    PrColor bdr = active_accent ? ui->theme.accent : pr_color_lerp(ui->theme.border, ui->theme.text_dim, sl->hot_t);
    PrColor fg  = active_accent ? ui->theme.accent : ui->theme.text;

    pr_plat_push_rect(ui->plat, r, bg, clip, 4.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, r, bdr, clip, 4.0f, 1.0f, 0.5f);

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
    pr_plat_push_rect(ui->plat, r, bg, clip, 9.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, r, pr_color_lerp(bg, fg, sig.hovered ? 0.65f : 0.35f), clip, 9.0f, 1.0f, 0.5f);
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

int pr_ui_tab_bar(PrUi *ui, PrPanel *panel, PrRect r, PrRect clip, const char **labels, int n_tabs, int active_idx, bool focused) {
    uint64_t key = panel ? (panel->id ^ 0x11223344ULL) : 0x11223344ULL;
    pr_plat_push_rect(ui->plat, r, ui->theme.bg_header, clip, 0.0f, 0.0f, 0.5f);
    pr_plat_push_rect(ui->plat, pr_rect(r.x0, r.y1 - 1.0f, r.x1, r.y1), ui->theme.border, clip, 0.0f, 0.0f, 0.5f);

    /* Right-side collapse/expand button on every panel header */
    float right_lim = r.x1 - 4.0f;
    if (panel) {
        PrRect cr = pr_rect(r.x1 - 24.0f, r.y0 + 5.0f, r.x1 - 5.0f, r.y1 - 5.0f);
        right_lim = cr.x0 - 4.0f;
        uint64_t ck = panel->id ^ 0xC011A95EULL;
        PrUiSignal csig = pr_ui_interact(ui, ck, cr, clip);
        if (csig.hovered) {
            pr_plat_set_cursor(ui->plat, PR_CURSOR_POINTER);
            pr_plat_push_rect(ui->plat, cr, ui->theme.bg_hover, clip, 3.0f, 0.0f, 0.5f);
        }
        if (csig.clicked) panel->collapsed = !panel->collapsed;
        const char *glyph = panel->collapsed ? "+" : "-";
        pr_plat_draw_text(ui->plat, PR_FONT_MONO_BOLD, 12.0f, (PrVec2){cr.x0 + 5.0f, cr.y0 + 1.0f},
                          csig.hovered ? ui->theme.text : ui->theme.text_dim, clip, glyph, 1);
    }

    int out_idx = active_idx;
    float x = r.x0 + 4.0f;
    float pt = 11.5f;
    PrFontMetrics fm = pr_plat_font_metrics(ui->plat, PR_FONT_UI_BOLD, pt);
    PrRect tabs_clip = pr_rect_intersect(pr_rect(r.x0, r.y0, right_lim, r.y1), clip);

    for (int i = 0; i < n_tabs; i++) {
        const char *lbl = labels[i];
        float tw = pr_plat_measure_text(ui->plat, PR_FONT_UI_BOLD, pt, lbl, strlen(lbl));
        float tab_w = tw + 22.0f;
        PrRect tr = pr_rect(x, r.y0 + 2.0f, x + tab_w, r.y1);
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
            pr_plat_push_rect(ui->plat, tr, ui->theme.bg_panel, tabs_clip, 3.0f, 0.0f, 0.5f);
            PrColor bar_c = focused ? ui->theme.accent : ui->theme.blue;
            pr_plat_push_rect(ui->plat, pr_rect(tr.x0 + 2.0f, tr.y0, tr.x1 - 2.0f, tr.y0 + 2.0f), bar_c, tabs_clip, 0.0f, 0.0f, 0.5f);
        } else if (sig.hovered) {
            pr_plat_push_rect(ui->plat, tr, ui->theme.bg_hover, tabs_clip, 3.0f, 0.0f, 0.5f);
        }
        PrColor fg = is_act ? ui->theme.text : ui->theme.text_muted;
        float ty = tr.y0 + 0.5f * (pr_rect_h(tr) - fm.line_height) + 1.0f;
        pr_plat_draw_text(ui->plat, PR_FONT_UI_BOLD, pt, (PrVec2){tr.x0 + 11.0f, ty}, fg, pr_rect_intersect(tr, tabs_clip), lbl, strlen(lbl));
        x += tab_w + 3.0f;
    }
    return out_idx;
}

void pr_ui_splitter(PrUi *ui, uint64_t key, PrRect parent_rect, PrSplitAxis axis, float *io_pct, PrRect clip) {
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
        pr_plat_push_rect(ui->plat, sb, pr_rgba(0x9BA3B0, 0.30f), sc->clip, 2.0f, 0.0f, 0.5f);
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

static void text_edit_insert(PrTextEdit *ed, const char *s, size_t n) {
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
                text_edit_insert(ed, e->text, strlen(e->text));
                caret_moved = true;
                ui->events_taken[i] = true;
            } else if (e->kind == PR_EV_KEY_DOWN) {
                bool shift = (e->mods & PR_MOD_SHIFT) != 0;
                bool cmd   = (e->mods & PR_MOD_CMD) != 0;
                bool alt   = (e->mods & PR_MOD_ALT) != 0;
                bool ctrl  = (e->mods & PR_MOD_CTRL) != 0;
                if (e->key == PR_KEY_ENTER) {
                    if (multiline && shift) {
                        text_edit_insert(ed, "\n", 1);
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
                        text_edit_insert(ed, clip_txt, strlen(clip_txt));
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
            pr_plat_push_rect(ui->plat, sb_r, pr_rgba(0x9BA3B0, 0.35f), clip, 2.0f, 0.0f, 0.5f);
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
    pr_ui_splitter(ui, p->id ^ 0x55AA55AA12345678ULL, area, p->split_axis, &p->split_pct, clip);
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

static uint64_t g_panel_id_seq = 0x10000ULL;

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
            pr_plat_push_rect(ui->plat, dr, pr_rgba(0xE06C50, 0.16f), clip, 4.0f, 0.0f, 0.5f);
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
