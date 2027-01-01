#ifndef PR_EDITOR_H
#define PR_EDITOR_H

/*
 * Poisson Rouge — Native Metal + CoreText Markdown Editor & Live Preview
 *
 * Supports:
 *   - Edit / Split / Preview modes (Cmd+E)
 *   - Full multi-line UTF-8 editing (arrows, Home/End, PageUp/Down, Enter, Tab,
 *     click-to-place caret, selection, Cmd+A/C/X/V, Cmd+Z undo, Cmd+S save, auto-save)
 *   - Native Markdown preview (H1-H3, lists, clickable [ ]/[x] checkboxes,
 *     blockquotes, fenced code cards, horizontal rules, clickable [[Wiki Links]])
 *   - Live mtime reload when Nano updates the open file via edit_file
 */

#include "pr_ui.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PR_EDITOR_UNDO_BYTES (64u * 1024u * 1024u) /* the oldest steps are dropped above this */

typedef enum {
    PR_EDIT_SPLIT = 0,
    PR_EDIT_SOURCE,
    PR_EDIT_PREVIEW,
} PrEditMode;

typedef struct {
    char  *text;
    size_t len;
    size_t cursor;
} PrUndoSnap;

typedef struct {
    PrUndoSnap *v;
    int         n;
    int         cap;
} PrUndoStack;

typedef enum {
    PR_EDIT_OTHER = 0, /* always its own undo step */
    PR_EDIT_TYPE,
    PR_EDIT_DELETE,
} PrEditKind;

typedef struct {
    char       abs_path[1024];
    char       rel_path[256];
    bool       is_markdown;
    PrEditMode mode;

    char      *buf;
    size_t     len;
    size_t     cap;
    size_t     cursor;
    size_t     sel_anchor; /* == cursor when no selection */

    bool       dirty;
    bool       read_only;          /* true for oversized files (>2 MiB) so auto-save never truncates */
    bool       truncated_on_load;  /* true when file exceeded 2 MiB preview limit */
    bool       conflict_on_disk;   /* true when file changed on disk while dirty */
    bool       save_failed;        /* true when last save failed due to I/O error */
    char       save_err[96];       /* human-readable errno message for save_failed */
    double     last_edit_t;
    time_t     disk_mtime;
    int64_t    disk_mtime_nsec;
    size_t     disk_size;
    double     last_stat_t;

    PrUndoStack undo;              /* text before each step, oldest first */
    PrUndoStack redo;
    PrEditKind  edit_kind;         /* the last edit, to join typing into one step */
    size_t      edit_cursor;       /* where it left the cursor */

    int        highlight_line;              /* 1-based start line highlight (jump target) */
    int        highlight_end_line;          /* 1-based inclusive end line highlight (0 = single line) */
    int        pending_scroll_line;         /* >0 scrolls source pane to this line once */
    int        pending_preview_scroll_line; /* >0 scrolls preview pane to this line; -1 resets to top */
} PrEditor;

typedef struct {
    bool   saved;
    char   clicked_wikilink[160];  /* non-empty when user clicks a [[Wiki Link]] in Preview */
    char   hovered_wikilink[160];  /* non-empty when user hovers a [[Wiki Link]] in Preview */
    PrRect hovered_wikilink_rect;
    char   clicked_link[512];      /* non-empty when user clicks [label](url) or bare https://... */
    char   hovered_link[512];      /* non-empty when user hovers a link */
    PrRect hovered_link_rect;
} PrEditorEvent;

void pr_editor_init(PrEditor *ed);
void pr_editor_free(PrEditor *ed);

bool pr_editor_load_file(PrEditor *ed, const char *abs_path, const char *rel_path, int jump_line);
bool pr_editor_save(PrEditor *ed);
bool pr_editor_save_force(PrEditor *ed);
bool pr_editor_save_conflict_copy(PrEditor *ed, char *out_path, size_t out_cap);
bool pr_editor_reload_from_disk(PrEditor *ed);
void pr_editor_insert_text(PrEditor *ed, const char *utf8, size_t len);

/* Poll disk mtime (~1 Hz) and auto-save dirty buffers after idle; returns true if disk changed */
bool pr_editor_tick(PrEditor *ed, double now_sec);

/* Cursor and scrolling, to come back to the same place later. `key` is the one given to pr_editor_draw. */
typedef struct {
    size_t cursor;
    float  source_y;
    float  preview_y;
} PrEditorPos;
PrEditorPos pr_editor_get_pos(const PrEditor *ed, PrUi *ui, uint64_t key);
void        pr_editor_set_pos(PrEditor *ed, PrUi *ui, uint64_t key, PrEditorPos pos);

/* Draw editor (Source / Split / Preview) inside body rect; handles keyboard & mouse input */
PrEditorEvent pr_editor_draw(PrEditor *ed, PrUi *ui, uint64_t key, PrRect r, PrRect clip,
                             const char *find_query);

#ifdef __cplusplus
}
#endif

#endif /* PR_EDITOR_H */
