#ifndef PR_UI_H
#define PR_UI_H

#include "pr_platform.h"

#define PR_UI_STATE_CAP    1024
#define PR_UI_MAX_TABS     6
#define PR_UI_MAX_OBS      512
#define PR_UI_EXTERNAL_KEY 0xFFFFFFFFFFFFFFFFULL

typedef struct {
    bool hovered;
    bool pressed;
    bool clicked;
    bool dragging;
} PrUiSignal;

typedef enum {
    PR_DROP_NONE = 0,
    PR_DROP_CENTER,
    PR_DROP_LEFT,
    PR_DROP_RIGHT,
    PR_DROP_TOP,
    PR_DROP_BOTTOM,
} PrDropZone;

typedef struct PrPanel PrPanel;

typedef struct {
    bool     active;     /* true once dragged past threshold */
    bool     pressing;   /* mouse held on a tab before drag threshold */
    PrPanel *src_panel;
    int      src_tab_idx;
    char     label[64];
    PrVec2   press_pos;
} PrTabDrag;

typedef struct {
    char   kind[16];  /* "button" | "pill" | "tab" | "edit" | "panel" */
    char   label[96];
    PrRect rect;
    PrRect visible_rect;
    bool   active;
} PrUiObsItem;

typedef struct {
    PrUiObsItem items[PR_UI_MAX_OBS];
    int         count;
} PrUiObs;

typedef struct {
    PrColor bg_sidebar;    /* recessed sidebar & X-ray surface */
    PrColor bg_panel;      /* elevated center canvas */
    PrColor bg_header;     /* top bar & tab chrome */
    PrColor bg_card;       /* subtle elevated card surface */
    PrColor bg_input;      /* recessed inputs, code bodies, segmented tracks */
    PrColor bg_hover;
    PrColor bg_active;
    PrColor border;        /* subtle hairline border */
    PrColor accent;        /* Poisson Rouge coral */
    PrColor blue;
    PrColor amber;
    PrColor green;
    PrColor purple;
    PrColor red;
    PrColor text;
    PrColor text_muted;
    PrColor text_dim;
} PrTheme;

typedef struct {
    uint64_t key;
    bool     used;
    float    hot_t;
    float    active_t;
    float    scroll_y;
    float    scroll_target_y;
    bool     stick_bottom;
} PrWidgetSlot;

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    size_t cursor;
    size_t sel_anchor;
    float  scroll_x;
    float  scroll_y;
} PrTextEdit;

typedef struct {
    uint64_t owner_key;
    size_t   anchor;
    size_t   caret;
} PrUiTextSel;

typedef struct {
    PrPlatform  *plat;
    PrTheme      theme;
    float        dt;
    PrRect       viewport;
    PrVec2       mouse;
    bool         mouse_down;
    bool         mouse_released;
    int          mouse_clicks;
    uint32_t     mouse_mods;
    PrVec2       scroll_delta;
    PrEvent      events[64];
    bool         events_taken[64];
    size_t       n_events;

    PrRect       blacklist_rect; /* RAD-style overlay occlusion rect */
    uint64_t     active_key;
    uint64_t     focus_key;
    PrTabDrag    tab_drag;
    PrUiTextSel  text_sel;

    PrWidgetSlot slots[PR_UI_STATE_CAP];
    PrUiObs     *obs; /* Optional headless inspection recorder (NULL in normal mode) */
} PrUi;

typedef struct {
    uint64_t key;
    PrRect   rect;
    PrRect   clip;
    float    scroll_y;
} PrScrollCtx;

/* Dockable Binary-Split Panel Tree (RAD Debugger style) */
typedef enum {
    PR_SPLIT_NONE = 0,
    PR_SPLIT_X    = 1, /* left | right */
    PR_SPLIT_Y    = 2, /* top / bottom */
} PrSplitAxis;

struct PrPanel {
    uint64_t    id;
    PrSplitAxis split_axis;
    float       split_pct; /* [0.12 .. 0.88] */
    PrPanel    *child[2];
    int         tabs[PR_UI_MAX_TABS];
    int         n_tabs;
    int         active_tab;
    bool        collapsed;
    PrRect      computed_rect;
};

/* Lifecycle */
PrTheme  pr_theme_rad_dark(void);
void     pr_ui_init(PrUi *ui, PrPlatform *plat);
void     pr_ui_begin_frame(PrUi *ui, float dt);
void     pr_ui_end_frame(PrUi *ui);

uint64_t      pr_ui_hash(const char *s);
PrWidgetSlot *pr_ui_slot(PrUi *ui, uint64_t key);
void          pr_ui_obs_record(PrUi *ui, const char *kind, const char *label, PrRect r, PrRect clip, bool active);

/* RAD-style event-consuming box interaction (respects clip, blacklist_rect, and external_key) */
PrUiSignal    pr_ui_interact(PrUi *ui, uint64_t key, PrRect r, PrRect clip);
void          pr_ui_set_blacklist(PrUi *ui, PrRect r);

/* Widgets */
bool pr_ui_button(PrUi *ui, uint64_t key, PrRect r, PrRect clip, const char *label, bool active_accent);
bool pr_ui_pill(PrUi *ui, uint64_t key, PrRect r, PrRect clip, const char *label, PrColor bg, PrColor fg);
int  pr_ui_segmented(PrUi *ui, uint64_t key, PrRect r, PrRect clip, const char **labels, int count, int active_idx);
/* Tabs that don't fit go on a new row: r is the first row, and out_bottom gets the bottom of the last one */
int  pr_ui_tab_bar(PrUi *ui, PrPanel *panel, PrRect r, float *out_bottom, PrRect clip, const char **labels, int n_tabs, int active_idx, bool focused);
void pr_ui_splitter(PrUi *ui, uint64_t key, PrRect parent_rect, PrSplitAxis axis, float *io_pct, PrRect clip);

/* Scroll view */
PrScrollCtx pr_ui_scroll_begin(PrUi *ui, uint64_t key, PrRect r, PrRect clip, bool auto_follow_bottom);
void        pr_ui_scroll_end(PrUi *ui, PrScrollCtx *sc, float total_content_h);

/* Wrapped text measurement & rendering (returns total height used in logical points) */
float pr_ui_measure_wrapped(PrUi *ui, PrFontKind font, float pt, float max_w, const char *text, size_t len);
float pr_ui_draw_wrapped(PrUi *ui, PrFontKind font, float pt, PrVec2 pos, float max_w, PrColor col, PrRect clip, const char *text, size_t len);
/* Selectable read-only wrapped text (click/drag/double-click/triple-click + Cmd+C / Cmd+A) */
float pr_ui_draw_selectable_wrapped(
    PrUi *ui, uint64_t key, PrFontKind font, float pt, PrVec2 pos, float max_w,
    PrColor col, PrRect clip, const char *text, size_t len
);

/* Shared native Markdown renderer (Chat & Editor Preview): headings, bold/italic/inline-code,
 * links, nested bullets & numbered lists, checkboxes, blockquotes, tables, and fenced code cards. */
typedef struct {
    bool   enable_checkboxes;       /* allow clicking [ ] / [x] to toggle */
    bool   enable_wikilinks;        /* render clickable [[Wiki Link]] inline */
    bool   enable_code_copy;        /* show Copy button on fenced code blocks */
    int    highlight_line;          /* input: 1-based start line to highlight & measure (0 = none) */
    int    highlight_end_line;      /* input: optional inclusive 1-based end line (0 = single line) */
    float  highlight_y;             /* output: Y offset from pos.y of highlighted block, or -1 */
    int    toggled_check_off;       /* output: byte offset of toggled checkbox char (' '/'x'), or -1 */
    char   clicked_wikilink[160];   /* output: clicked [[target]] */
    char   hovered_wikilink[160];   /* output: hovered [[target]] (for Quick-Peek overlay) */
    PrRect hovered_wikilink_rect;   /* output: anchor rect of hovered [[target]] */
    char   clicked_link[512];       /* output: clicked [label](url) or bare https://... */
    char   hovered_link[512];       /* output: hovered [label](url) or bare https://... */
    PrRect hovered_link_rect;       /* output: anchor rect of hovered link */
} PrMdState;

float pr_ui_draw_markdown(
    PrUi *ui, uint64_t key, PrVec2 pos, float max_w, PrRect clip,
    const char *text, size_t len, PrMdState *io_state
);

/* Sparkline bar graph (RAD telemetry panel) */
void pr_ui_sparkline(
    PrUi *ui, PrRect r, PrRect clip,
    const float *vals, int count, float min_v, float max_v,
    PrColor bar_col, const char *title, const char *val_str
);

/* Editable single/multiline text box. Returns true when submitted (Enter without Shift). */
float pr_ui_text_edit_preferred_height(PrUi *ui, const PrTextEdit *ed, float box_w, float min_h, float max_h);
bool pr_ui_text_edit(
    PrUi *ui, uint64_t key, PrRect r, PrRect clip,
    PrTextEdit *ed, const char *placeholder, bool multiline
);
void pr_text_edit_init(PrTextEdit *ed, size_t cap);
void pr_text_edit_free(PrTextEdit *ed);
void pr_text_edit_clear(PrTextEdit *ed);
void pr_text_edit_insert(PrTextEdit *ed, const char *s, size_t n); /* at the cursor, replacing the selection */

/* Panel tree helpers (movable, splittable, collapsible RAD panels) */
PrPanel *pr_panel_leaf(uint64_t id, const int *tabs, int n_tabs);
PrPanel *pr_panel_split(uint64_t id, PrSplitAxis axis, float pct, PrPanel *a, PrPanel *b);
void     pr_panel_free(PrPanel *p);
void     pr_panel_layout(PrUi *ui, PrPanel *p, PrRect area, PrRect clip);
/* The panel tree as one line of text, to save it. pr_panel_read returns NULL unless the text holds every view
 * 0..n_views-1 exactly once. */
bool     pr_panel_write(const PrPanel *p, char *out, size_t cap);
PrPanel *pr_panel_read(const char *text, int n_views);
PrPanel *pr_panel_find_view(PrPanel *root, int view_id, int *out_tab_idx);
/* Draw live drop-zone preview while dragging a tab and execute move/split on release.
 * Returns true if the panel tree topology changed. */
bool     pr_panel_handle_tab_drag(PrUi *ui, PrPanel **io_root, PrRect clip);

#endif /* PR_UI_H */
