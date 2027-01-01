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

/* The saved panel layout uses these numbers: add new ones at the end */
typedef enum {
    VIEW_FILES = 0,
    VIEW_SEARCH,
    VIEW_SESSIONS,
    VIEW_MEMORY,
    VIEW_FILE_VIEWER, /* "Editor" — native Markdown Editor/Preview + Universal Media/Hex/CSV/Diff */
    VIEW_CONVERSATION,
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

#define PR_MAX_PROJ_FILES     2048
#define PR_MAX_SEARCH_HITS    128

typedef struct {
    char   name[192];
    char   rel[512];
    bool   is_dir;
    bool   expanded;
    int    depth;
    size_t size;
} PrDirEntry;

typedef enum {
    PR_FMENU_NONE = 0,
    PR_FMENU_PLUS,
    PR_FMENU_EMPTY,
    PR_FMENU_FILE,
    PR_FMENU_DIR,
} PrFileMenuKind;

typedef enum {
    PR_FMODAL_NONE = 0,
    PR_FMODAL_NEW_NOTE,
    PR_FMODAL_NEW_FOLDER,
    PR_FMODAL_RENAME,
    PR_FMODAL_MOVE,
} PrFileModalKind;

typedef enum {
    PR_FDROP_NONE = 0,
    PR_FDROP_FILES_DIR, /* move into vault folder / root */
    PR_FDROP_CHAT,      /* attach image/PDF for Vision, or pin text file for Nano */
    PR_FDROP_EDITOR,    /* insert [[Wiki Link]] in Markdown editor, or open file */
} PrDropTargetKind;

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
    uint32_t    max_seq_override;
} PrAppConfig;

/* A file that was open, for back and forward */
typedef struct {
    char        abs_path[1024];
    char        title[256];
    PrEditorPos pos;
} PrVisit;

#define PR_MAX_VISITS 64

typedef struct {
    PrPlatform *plat;
    PrUi        ui;
    PrIpc       ipc;
    PrPanel    *root_panel;
    PrPanel    *left_panel;
    PrPanel    *center_panel;
    PrImage    *logo_img;
    bool        hide_left;
    bool        hide_right;
    PrPanel    *focus_panel;    /* last clicked or opened; may be gone, see app_focused_panel */
    bool        zoomed;         /* only the focused panel is shown */

    /* Vault registry, [[wiki-link]] index, native Markdown Editor & Sessions */
    PrVaultConfig  vault_cfg;
    PrVaultIndex   vault_idx;
    PrEditor       editor;
    PrSessionStore sessions;

    /* Workspace & Collapsible File Tree */
    char         workspace_root[512];
    PrDirEntry  *entries;       /* visible rows: children follow their open folder */
    int          n_entries;
    int          cap_entries;
    uint64_t    *expanded_dirs;
    int          n_expanded_dirs;
    int          cap_expanded_dirs;

    /* Files panel right-click / '+' context menu & unified drag-and-drop */
    PrFileMenuKind   file_menu_kind;
    PrVec2           file_menu_pos;
    PrRect           notice_rect;   /* notice card of the last frame; empty = none */
    char             file_menu_target[512];
    bool             file_drag_armed;
    bool             file_drag_active;
    PrVec2           file_drag_start;
    char             file_drag_src[512];
    bool             file_drag_is_dir;
    PrDropTargetKind file_drag_target;
    char             file_drag_hover_dir[512];
    PrRect           files_drop_rect;
    PrRect           conv_drop_rect;

    /* Hover Quick-Peek overlay (RAD hover_eval pattern for [[Wiki Links]] & Chat citations) */
    char             peek_cand_rel[512];
    int              peek_cand_line;
    int              peek_cand_end_line;
    PrRect           peek_cand_rect;
    float            peek_hover_sec;
    bool             peek_open;
    char             peek_rel[512];
    int              peek_line;
    int              peek_end_line;
    int              peek_line_offset;
    bool             peek_needs_scroll;
    PrStr            peek_text;
    PrRect           peek_anchor_rect;
    PrRect           peek_card_rect;
    bool             peek_seen_this_frame;

    /* Subtle hover tooltip for http/https links + right-click copy feedback */
    char             hover_url[512];
    PrRect           hover_url_rect;
    double           url_copied_until_t;
    bool             chat_scroll_to_bottom;

    PrVisit      visits[PR_MAX_VISITS]; /* oldest first */
    int          n_visits;
    int          cur_visit;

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
    bool         viewer_find_open;
    PrTextEdit   viewer_find_input;
    int          viewer_find_idx;

    /* Project-wide fuzzy index (Cmd+P Quick Open & Move-to folder autocomplete) */
    bool         quick_open_open;
    PrTextEdit   quick_open_input;
    int          quick_open_sel;
    char       **proj_files;
    int          n_proj_files;
    char       **proj_dirs;
    int          n_proj_dirs;
    bool         proj_index_dirty;

    /* Project Search view (Cmd+Shift+F) */
    PrTextEdit   search_input;
    PrSearchHit  search_hits[PR_MAX_SEARCH_HITS];
    int          n_search_hits;
    bool         search_ran;

    /* Pending image attachment for Vision chat */
    char         attached_image_path[1024];
    int          attached_image_page;

    /* Persistent agent memories viewer */
    char         memories_dir[512];
    PrDirEntry   memories[64];
    int          n_memories;

    /* Composer & trace options */
    PrTextEdit    composer;
    bool          trace_live;
    int           trace_turn_idx;
    PrTraceFilter trace_filter;
    /* Vault switcher & File Action modal (New Note / New Folder / Rename / Move) */
    bool            vault_modal_open;
    PrTextEdit      vault_new_input;
    PrFileModalKind file_modal_kind;
    char            file_modal_target[512];
    char            file_modal_err[128];
    PrTextEdit      file_modal_input;
    int             file_modal_sel;

    bool          palette_open;
    PrTextEdit   palette_input;
    int          palette_sel;
    bool         smoke_exit;
    bool         destroyed;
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
void pr_app_refresh_memories(PrApp *app);
void pr_app_run_search(PrApp *app, const char *query);
void pr_app_open_file(PrApp *app, const char *abs_path, const char *display_title);
void pr_app_open_file_at(PrApp *app, const char *abs_path, const char *display_title, int target_line);

#endif /* PR_APP_H */
