#ifndef PR_APP_H
#define PR_APP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pr_ipc.h"
#include "pr_platform.h"
#include "pr_ui.h"
#include "pr_vault.h"
#include "pr_editor.h"
#include "pr_sessions.h"

typedef enum {
    VIEW_FILES = 0,
    VIEW_SEARCH,
    VIEW_SESSIONS,
    VIEW_NOTES,
    VIEW_FILE_VIEWER, /* "Editor" — native Markdown Editor/Preview + Universal Media/Hex/CSV/Diff */
    VIEW_CONVERSATION,
    VIEW_BACKLINKS,
    VIEW_TELEMETRY,
    VIEW_TRACE,
    VIEW_KV_INSPECTOR,
    VIEW_COUNT
} PrViewId;

typedef enum {
    PR_TRACE_FILTER_ALL = 0,
    PR_TRACE_FILTER_THINK,
    PR_TRACE_FILTER_TOOLS,
} PrTraceFilter;

typedef enum {
    PR_VIEWER_TEXT = 0,
    PR_VIEWER_IMAGE,
    PR_VIEWER_TABLE,
    PR_VIEWER_HEX,
    PR_VIEWER_DIFF,
} PrViewerMode;

#define PR_MAX_DIR_ENTRIES  256
#define PR_MAX_PROJ_FILES   2048
#define PR_MAX_SEARCH_HITS  128

typedef struct {
    char   name[192];
    bool   is_dir;
    size_t size;
} PrDirEntry;

typedef struct {
    char rel[256];
    int  line;
    char text[160];
} PrSearchHit;

typedef struct {
    const char *workspace_root;
    const char *sock_path;
    bool        auto_connect;
    bool        auto_spawn;
    bool        read_only;
    bool        no_tools;
    bool        smoke_exit;
    const char *auto_prompt;
    uint32_t    max_tokens_override;
} PrAppConfig;

typedef struct {
    PrPlatform *plat;
    PrUi        ui;
    PrIpc       ipc;
    PrPanel    *root_panel;
    PrPanel    *left_panel;
    PrPanel    *center_panel;
    bool        hide_left;
    bool        hide_right;

    /* Vault registry, [[wiki-link]] index, native Markdown Editor & Sessions */
    PrVaultConfig  vault_cfg;
    PrVaultIndex   vault_idx;
    PrEditor       editor;
    PrSessionStore sessions;

    /* Workspace & Universal RAD File Viewer */
    char         workspace_root[512];
    char         cur_rel_dir[512];
    PrDirEntry   entries[PR_MAX_DIR_ENTRIES];
    int          n_entries;

    PrViewerMode viewer_mode;
    char         viewer_title[256];
    char         viewer_abs_path[1024];
    PrStr        viewer_text;
    PrStr        viewer_diff_text;
    uint8_t     *viewer_bin;
    size_t       viewer_bin_len;
    PrImage     *viewer_img;
    int          viewer_img_w;
    int          viewer_img_h;
    int          viewer_pdf_page;
    int          viewer_pdf_total;
    float        viewer_zoom;
    int          viewer_highlight_line;
    int          viewer_pending_scroll_line;
    bool         viewer_find_open;
    PrTextEdit   viewer_find_input;
    int          viewer_find_idx;

    /* Project-wide fuzzy index (Cmd+P Quick Open) */
    bool         quick_open_open;
    PrTextEdit   quick_open_input;
    int          quick_open_sel;
    char       **proj_files;
    int          n_proj_files;
    bool         proj_index_dirty;

    /* Project Search view (Cmd+Shift+F) */
    PrTextEdit   search_input;
    PrSearchHit  search_hits[PR_MAX_SEARCH_HITS];
    int          n_search_hits;
    bool         search_ran;

    /* Pending image attachment for Vision chat */
    char         attached_image_path[1024];
    int          attached_image_page;

    /* Persistent notes viewer */
    char         notes_dir[512];
    PrDirEntry   notes[64];
    int          n_notes;

    /* Composer & options */
    PrTextEdit    composer;
    bool          show_think;
    bool          trace_live;
    int           trace_turn_idx;
    PrTraceFilter trace_filter;
    /* Vault switcher & New Note modals */
    bool          vault_modal_open;
    PrTextEdit    vault_new_input;
    bool          new_note_modal_open;
    PrTextEdit    new_note_input;

    bool          palette_open;
    PrTextEdit   palette_input;
    int          palette_sel;
    bool         smoke_exit;
    int          frame_count;
    char         auto_prompt[512];
    bool         auto_prompt_sent;

    /* Engine spawn paths */
    char         engine_bin[256];
    char         model_dir[256];
    char         kernels_metallib[256];
    char         tekken_path[256];
    char         profile_path[256];
} PrApp;

void pr_app_init(PrApp *app, PrPlatform *plat, const PrAppConfig *cfg);
void pr_app_destroy(PrApp *app);
void pr_app_frame(PrPlatform *plat, void *userdata, float dt);

void pr_app_refresh_dir(PrApp *app);
void pr_app_refresh_notes(PrApp *app);
void pr_app_run_search(PrApp *app, const char *query);
void pr_app_open_file(PrApp *app, const char *abs_path, const char *display_title);
void pr_app_open_file_at(PrApp *app, const char *abs_path, const char *display_title, int target_line);

#endif /* PR_APP_H */
