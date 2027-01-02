#ifndef PR_PLATFORM_H
#define PR_PLATFORM_H

#include "pr_ui_types.h"

typedef struct PrPlatform PrPlatform;
typedef struct PrImage    PrImage;

typedef void (*PrFrameCallback)(PrPlatform *plat, void *userdata, float dt_sec);
typedef void (*PrQuitCallback)(void *userdata);

/* Smaller than this, the controls in the top bar no longer fit next to each other */
#define PR_MIN_WINDOW_W 800
#define PR_MIN_WINDOW_H 500

typedef struct {
    const char *title;
    int         width;
    int         height;
    const char *metallib_path;
} PrWindowConfig;

PrPlatform *pr_plat_create(const PrWindowConfig *cfg);
PrPlatform *pr_plat_create_headless(int width, int height, float dpi_scale, const char *metallib_path);
void        pr_plat_destroy(PrPlatform *plat);

/* Run native macOS event loop (event-driven: 0% CPU when idle). */
void pr_plat_set_quit_handler(PrPlatform *plat, PrQuitCallback on_quit, void *userdata);
void pr_plat_run(PrPlatform *plat, PrFrameCallback on_frame, void *userdata);

/* Headless deterministic stepping + offscreen Metal -> Retina PNG snapshot */
void pr_plat_set_viewport(PrPlatform *plat, float width, float height, float dpi_scale);
void pr_plat_inject_event(PrPlatform *plat, PrEvent ev);
bool pr_plat_step_headless(PrPlatform *plat, PrFrameCallback on_frame, void *userdata, float dt_sec, const char *save_png_path);

/* Thread-safe wake from background IPC threads so new tokens draw immediately. */
void pr_plat_wakeup(PrPlatform *plat);

/* Request another frame (for smooth hover/scroll/caret animations). */
void pr_plat_request_anim(PrPlatform *plat);

/* Frame state */
PrVec2   pr_plat_viewport(const PrPlatform *plat);
float    pr_plat_dpi_scale(const PrPlatform *plat);
PrVec2   pr_plat_mouse_pos(const PrPlatform *plat);
bool     pr_plat_mouse_down(const PrPlatform *plat, int button);
double   pr_plat_time_sec(void);
void     pr_plat_set_cursor(PrPlatform *plat, PrCursorKind cursor);

/* Drain queued input events for the current frame. */
size_t pr_plat_pop_events(PrPlatform *plat, PrEvent *out, size_t max_events);

/* Submit GPU drawing primitives for the current frame. */
void pr_plat_push_rect(
    PrPlatform *plat,
    PrRect      rect,
    PrColor     color,
    PrRect      clip,
    float       radius,
    float       border_thickness,
    float       softness
);

/* CoreText Retina font metrics, measurement & rendering */
PrFontMetrics pr_plat_font_metrics(PrPlatform *plat, PrFontKind kind, float pt_size);
float         pr_plat_measure_text(PrPlatform *plat, PrFontKind kind, float pt_size, const char *utf8, size_t len);
float         pr_plat_draw_text(
    PrPlatform *plat,
    PrFontKind  kind,
    float       pt_size,
    PrVec2      top_left,
    PrColor     color,
    PrRect      clip,
    const char *utf8,
    size_t      len
);

/* Full-color RGBA image & PDF-page loading (ImageIO + CoreGraphics) */
PrImage *pr_plat_load_image(PrPlatform *plat, const char *abs_path, int pdf_page,
                             int *out_w, int *out_h, int *out_total_pages);
void     pr_plat_free_image(PrImage *img);
void     pr_plat_push_image(PrPlatform *plat, PrImage *img, PrRect rect, PrRect clip, float radius);

/* The text of a PDF with "## Page 3" before each page; to be freed. NULL if it is damaged or has a password. */
char *pr_plat_pdf_text(const char *abs_path, size_t *out_len);

/* Clipboard, URL/Finder/Trash & async native macOS folder picker sheet (safe outside updateLayer) */
char *pr_plat_clipboard_get(void);
void  pr_plat_clipboard_set(const char *utf8, size_t len);
void  pr_plat_open_url(const char *url);
bool  pr_plat_trash_file(const char *abs_path);
void  pr_plat_reveal_in_finder(const char *abs_path);
void  pr_plat_pick_folder_async(PrPlatform *plat, const char *start_dir);
bool  pr_plat_take_picked_folder(PrPlatform *plat, char *out_path, size_t out_cap);

/* Live macOS FSEvents + window-focus directory watcher (0% idle CPU) */
void  pr_plat_watch_dir(PrPlatform *plat, const char *abs_dir);
bool  pr_plat_take_fs_dirty(PrPlatform *plat);

#endif /* PR_PLATFORM_H */
