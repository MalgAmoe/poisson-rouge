#ifndef PR_TOOLS_H
#define PR_TOOLS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PR_MAX_PARSED_CALLS  16
#define PR_MAX_BG_JOBS       16
#define PR_MAX_READ_STAMPS   16
#define PR_MAX_TOOL_CHARS    12000
#define PR_MAX_BATCH_CHARS   24000

struct PrWeb;

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} PrBuf;

void pr_buf_append(PrBuf *b, const char *s, size_t n);
void pr_buf_puts(PrBuf *b, const char *s);
void pr_buf_printf(PrBuf *b, const char *fmt, ...);
void pr_buf_json_str(PrBuf *b, const char *s, size_t n);
void pr_buf_clear(PrBuf *b);
void pr_buf_free(PrBuf *b);

/* Minimal JSON field extraction helpers (used for tool args & NDJSON) */
const char *pr_json_find_key(const char *json, const char *key);
bool pr_json_get_str(const char *json, const char *key, PrBuf *out);
bool pr_json_get_int(const char *json, const char *key, int *out);
bool pr_json_get_bool(const char *json, const char *key, bool *out);

/* Parsed Mistral v15 [TOOL_CALLS] item */
typedef struct {
    char  name[64];
    char  call_id[64];
    PrBuf args_json;
    bool  complete; /* false while still streaming */
} PrToolCall;

void pr_tool_call_free(PrToolCall *tc);

/* Parse raw `[TOOL_CALLS]...` buffer into 0..max_calls items.
 * Handles complete and partially streamed tool calls for live UI visualization. */
int pr_parse_tool_calls(const char *raw, PrToolCall *out, int max_calls);

/* Background bash job (survives /compact) */
typedef struct {
    int    id;
    pid_t  pid;
    bool   active;
    bool   exited;
    int    exit_code;
    char   cmd[256];
    char   log_path[512];
} PrBgJob;

/* File read timestamp for optimistic concurrent-edit protection */
typedef struct {
    char    abs_path[1024];
    int64_t mtime_sec;
    int64_t mtime_nsec;
    size_t  size;
} PrReadStamp;

/* Execution result for one tool call */
typedef struct {
    bool   ok;
    bool   is_diff;
    bool   truncated;             /* true if output exceeded budget and was trimmed */
    int    output_id;             /* 1-based spill artifact id in scratch_dir (0 if none) */
    size_t raw_bytes;             /* untruncated byte count before trimming */
    double elapsed_ms;
    char   summary[256];          /* 1-line UI summary, e.g. "app/pr_ui.c (L10-L85)" */
    char   tail_line[128];        /* last meaningful output line for honest evicted receipt */
    char   jump_path[512];        /* optional workspace-relative file for click-to-open */
    int    jump_line;
    char   attach_image_path[1024]; /* optional abs path for native Pixtral vision injection */
    int    attach_image_page;       /* 1-based PDF page (0 for normal image) */
    PrBuf  output;                /* bounded tool result fed back to model */
} PrToolResult;

void pr_tool_result_free(PrToolResult *r);

typedef struct PrTools {
    char   workspace_root[1024];
    char   workspace_real[1024];
    char   folder_hash[16];     /* 12-hex SHA-256 prefix matching research.py */
    char   research_dir[512];   /* /tmp/pr_research/<hash> */
    char   notes_dir[512];      /* /tmp/pr_research/<hash>/notes */
    char   kv_dir[512];         /* /tmp/pr_research/<hash>/kv */
    char   scratch_dir[512];    /* /tmp/pr_research/<hash>/scratch */

    bool   read_only_mode;      /* when true: hides edit/write, sandboxes bash */
    bool   enable_web;          /* when true: exposes google_search / visit_page */
    bool   notes_dirty;         /* set when save_note modifies notes */

    /* `more()` read cursor state (ds4 byte-offset + mid-line pattern) */
    char        last_read_rel[512];
    int         last_read_next_line;
    int         last_read_total_lines;
    size_t      last_read_byte_offset;
    bool        last_read_mid_line;

    /* Recent read file stamps (blocks stale edit_file if user edited file in parallel) */
    PrReadStamp read_stamps[PR_MAX_READ_STAMPS];
    int         read_stamp_next;

    /* Background bash jobs & spilled tool output artifacts */
    PrBgJob jobs[PR_MAX_BG_JOBS];
    int     next_job_id;
    int     next_output_id;

    /* Optional local browser subsystem */
    struct PrWeb *web;

    /* Optional cancellation check */
    bool (*is_cancelled)(void *ud);
    void *cancel_ud;
} PrTools;

void pr_tools_init(PrTools *t, const char *workspace_root, bool read_only_mode);
void pr_tools_set_workspace(PrTools *t, const char *workspace_root);
void pr_tools_destroy(PrTools *t);

/* Build Mistral v15 [AVAILABLE_TOOLS] JSON schema */
void pr_tools_build_schema_json(const PrTools *t, PrBuf *out);

/* Build system prompt including workspace info & saved notes index + content */
void pr_tools_build_system_prompt(const PrTools *t, PrBuf *out);

/* Compute 16-hex SHA-256 of arbitrary bytes (for .prckpt prefix keys & folder hashes) */
void pr_sha256_hex(const void *data, size_t len, char out_hex[65]);

/* Count active background jobs */
int pr_tools_active_jobs(PrTools *t);

/* Execute a single parsed tool call */
void pr_tools_execute(PrTools *t, const PrToolCall *call, PrToolResult *out);

/* Save arbitrary text (e.g. pre-compaction chat transcript) as a numbered spill artifact
 * retrievable via read_tool_output(id). Returns 1-based output_id or 0 on error. */
int  pr_tools_save_spill(PrTools *t, const char *data, size_t len);

/* Utility: cleanly trim text on a line boundary (with optional spill artifact id) */
void pr_trim_line_boundary_id(PrBuf *b, size_t max_chars, int output_id, size_t orig_bytes);

#ifdef __cplusplus
}
#endif

#endif /* PR_TOOLS_H */
