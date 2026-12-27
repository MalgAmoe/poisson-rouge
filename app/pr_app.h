#ifndef PR_APP_H
#define PR_APP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pr_ipc.h"
#include "pr_platform.h"
#include "pr_ui.h"

typedef enum {
    VIEW_FILES = 0,
    VIEW_NOTES,
    VIEW_CONVERSATION,
    VIEW_FILE_VIEWER,
    VIEW_TELEMETRY,
    VIEW_KV_INSPECTOR,
    VIEW_COUNT
} PrViewId;

#define PR_MAX_DIR_ENTRIES 256

typedef struct {
    char   name[192];
    bool   is_dir;
    size_t size;
} PrDirEntry;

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
    PrPanel    *right_panel;
    bool        hide_left;
    bool        hide_right;

    /* Workspace & File Viewer */
    char        workspace_root[512];
    char        cur_rel_dir[512];
    PrDirEntry  entries[PR_MAX_DIR_ENTRIES];
    int         n_entries;
    char        viewer_title[256];
    PrStr       viewer_text;
    int         viewer_highlight_line;
    int         viewer_pending_scroll_line;

    /* Persistent notes viewer */
    char        notes_dir[512];
    PrDirEntry  notes[64];
    int         n_notes;

    /* Composer & options */
    PrTextEdit  composer;
    bool        show_think;
    bool        palette_open;
    PrTextEdit  palette_input;
    int         palette_sel;
    bool        smoke_exit;
    int         frame_count;
    char        auto_prompt[512];
    bool        auto_prompt_sent;

    /* Engine spawn paths */
    char        engine_bin[256];
    char        model_dir[256];
    char        kernels_metallib[256];
    char        tekken_path[256];
    char        profile_path[256];
} PrApp;

void pr_app_init(PrApp *app, PrPlatform *plat, const PrAppConfig *cfg);
void pr_app_destroy(PrApp *app);
void pr_app_frame(PrPlatform *plat, void *userdata, float dt);

void pr_app_refresh_dir(PrApp *app);
void pr_app_refresh_notes(PrApp *app);
void pr_app_open_file(PrApp *app, const char *abs_path, const char *display_title);
void pr_app_open_file_at(PrApp *app, const char *abs_path, const char *display_title, int target_line);

#endif /* PR_APP_H */
