#ifndef PR_UI_TYPES_H
#define PR_UI_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    float x, y;
} PrVec2;

typedef struct {
    float x0, y0, x1, y1;
} PrRect;

typedef struct {
    float r, g, b, a;
} PrColor;

static inline PrRect pr_rect(float x0, float y0, float x1, float y1) {
    PrRect r = {x0, y0, x1, y1};
    return r;
}

static inline float pr_rect_w(PrRect r) { return r.x1 - r.x0; }
static inline float pr_rect_h(PrRect r) { return r.y1 - r.y0; }

static inline bool pr_rect_contains(PrRect r, PrVec2 p) {
    return p.x >= r.x0 && p.x <= r.x1 && p.y >= r.y0 && p.y <= r.y1;
}

static inline PrRect pr_rect_intersect(PrRect a, PrRect b) {
    PrRect o;
    o.x0 = (a.x0 > b.x0) ? a.x0 : b.x0;
    o.y0 = (a.y0 > b.y0) ? a.y0 : b.y0;
    o.x1 = (a.x1 < b.x1) ? a.x1 : b.x1;
    o.y1 = (a.y1 < b.y1) ? a.y1 : b.y1;
    if (o.x1 < o.x0) o.x1 = o.x0;
    if (o.y1 < o.y0) o.y1 = o.y0;
    return o;
}

static inline PrColor pr_rgba(uint32_t hex, float a) {
    PrColor c;
    c.r = (float)((hex >> 16) & 0xFFu) / 255.0f;
    c.g = (float)((hex >> 8)  & 0xFFu) / 255.0f;
    c.b = (float)(hex & 0xFFu) / 255.0f;
    c.a = a;
    return c;
}

static inline PrColor pr_rgb(uint32_t hex) {
    return pr_rgba(hex, 1.0f);
}

static inline PrColor pr_color_lerp(PrColor a, PrColor b, float t) {
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    PrColor c = {
        a.r + (b.r - a.r) * t,
        a.g + (b.g - a.g) * t,
        a.b + (b.b - a.b) * t,
        a.a + (b.a - a.a) * t,
    };
    return c;
}

/* Matches shaders/ui_rect.metal UiRectInst byte-for-byte */
typedef struct {
    float rect[4];
    float uv[4];
    float color_tl[4];
    float color_tr[4];
    float color_bl[4];
    float color_br[4];
    float clip_rect[4];
    float corner_radii[4];
    float params[4]; /* border_thickness, edge_softness, tex_weight, pad */
} PrRectInst;

typedef enum {
    PR_FONT_UI = 0,
    PR_FONT_UI_BOLD = 1,
    PR_FONT_MONO = 2,
    PR_FONT_MONO_BOLD = 3,
    PR_FONT_COUNT = 4
} PrFontKind;

typedef struct {
    float ascent;
    float descent;
    float line_height;
    float mono_advance;
} PrFontMetrics;

typedef enum {
    PR_EV_NONE = 0,
    PR_EV_MOUSE_DOWN,
    PR_EV_MOUSE_UP,
    PR_EV_MOUSE_MOVE,
    PR_EV_SCROLL,
    PR_EV_KEY_DOWN,
    PR_EV_TEXT,
    PR_EV_FILE_DROP,
} PrEventKind;

typedef enum {
    PR_KEY_NONE = 0,
    PR_KEY_ENTER,
    PR_KEY_BACKSPACE,
    PR_KEY_DELETE,
    PR_KEY_TAB,
    PR_KEY_ESCAPE,
    PR_KEY_LEFT,
    PR_KEY_RIGHT,
    PR_KEY_UP,
    PR_KEY_DOWN,
    PR_KEY_HOME,
    PR_KEY_END,
    PR_KEY_PAGE_UP,
    PR_KEY_PAGE_DOWN,
    PR_KEY_A,
    PR_KEY_B,
    PR_KEY_C,
    PR_KEY_E,
    PR_KEY_F,
    PR_KEY_I,
    PR_KEY_K,
    PR_KEY_L,
    PR_KEY_N,
    PR_KEY_O,
    PR_KEY_P,
    PR_KEY_R,
    PR_KEY_S,
    PR_KEY_V,
    PR_KEY_W,
    PR_KEY_X,
    PR_KEY_Z,
    PR_KEY_1,
    PR_KEY_2,
    PR_KEY_3,
    PR_KEY_4,
    PR_KEY_5,
} PrKey;

enum {
    PR_MOD_SHIFT = 1u << 0,
    PR_MOD_CTRL  = 1u << 1,
    PR_MOD_ALT   = 1u << 2,
    PR_MOD_CMD   = 1u << 3,
};

typedef struct {
    PrEventKind kind;
    PrVec2      pos;
    PrVec2      scroll;
    int         button; /* 0=left, 1=right */
    int         clicks;
    PrKey       key;
    uint32_t    mods;
    char        text[32];  /* UTF-8 text input */
    char        path[512]; /* OS Finder file drop absolute path (PR_EV_FILE_DROP) */
} PrEvent;

typedef enum {
    PR_CURSOR_ARROW = 0,
    PR_CURSOR_IBEAM,
    PR_CURSOR_POINTER,
    PR_CURSOR_RESIZE_EW,
    PR_CURSOR_RESIZE_NS,
} PrCursorKind;

#endif /* PR_UI_TYPES_H */
