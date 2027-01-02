#ifndef PR_TOOLS_H
#define PR_TOOLS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PR_MAX_BG_JOBS       16
#define PR_MAX_LOADED_MEMORIES  16
#define PR_MEMORY_MAX_BYTES      (32 * 1024) /* one memory, and all loaded memories together */
#define PR_MAX_TOOL_CHARS    12000
#define PR_MAX_OUTPUT_BYTES  (4u * 1024u * 1024u) /* of a command, kept for read_tool_output; Nano is told if there was more */
#define PR_MAX_FILE_BYTES    (64u * 1024u * 1024u) /* read into memory whole, next to the engine; larger files are refused */
#define PR_MAX_COMMAND_SECONDS 600 /* Nano waits for the command, so one that hangs must end; longer ones can run in the background */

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
    bool  bad_args; /* the reply ended by itself, but the arguments are not complete */
} PrToolCall;

void pr_tool_call_free(PrToolCall *tc);

/* Parse raw `[TOOL_CALLS]...` buffer into 0..max_calls items.
 * Handles complete and partially streamed tool calls for live UI visualization. */
int pr_parse_tool_calls(const char *raw, PrToolCall *out, int max_calls);
/* Once the reply has ended: a call without arguments is complete, unless the reply was cut off in it */
void pr_finish_tool_calls(PrToolCall *calls, int n, bool cut_off);
int pr_count_tool_calls(const char *raw); /* never less than what pr_parse_tool_calls finds */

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

/* A memory loaded in this chat. Nano reads its text like any other text (all 40 layers). */
typedef struct {
    char     slug[96];
    char     abs_path[640];
    int64_t  mtime_sec;   /* the version Nano was given */
    int64_t  mtime_nsec;
    size_t   size;
    uint32_t tokens;
    uint32_t kv_start;
    uint32_t kv_end;
    bool     in_context;  /* false: the text goes in with the next message or compaction */
} PrLoadedMemory;

/* Execution result for one tool call */
typedef struct {
    bool   ok;
    bool   is_diff;
    bool   truncated;             /* true if output exceeded budget and was trimmed */
    int    output_id;             /* 1-based spill artifact id in scratch_dir (0 if none) */
    size_t raw_bytes;             /* untruncated byte count before trimming */
    char   sha256[65];            /* of the whole output, to recognise the same result again */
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
    char   memories_dir[512];   /* durable <AppData>/workspaces/<hash>/notes (on-disk path kept for compatibility) */
    char   kv_dir[512];         /* durable <AppData>/workspaces/<hash>/kv (.prckpt) */
    char   scratch_dir[512];    /* ephemeral /tmp/pr_research/<hash>/scratch (Seatbelt safe) */

    _Atomic bool read_only_mode; /* when true: hides edit/write, sandboxes bash */
    bool   memories_dirty;      /* set when save_memory/delete_memory modifies memories on disk */

    /* Where more() goes on inside a line too long for one result; no file: nothing to continue */
    char        more_rel[512];
    int         more_line;
    size_t      more_byte_offset;

    /* The files read in this chat (blocks stale edit_file if user edited file in parallel) */
    PrReadStamp *read_stamps;
    int          n_read_stamps;
    int          cap_read_stamps;

    /* Memories loaded in this chat */
    PrLoadedMemory loaded_memories[PR_MAX_LOADED_MEMORIES];
    int             n_loaded_memories;

    /* Where the text of unloaded memories still sits in the context, until the next message */
    uint32_t     pending_unload_start[PR_MAX_LOADED_MEMORIES];
    uint32_t     pending_unload_end[PR_MAX_LOADED_MEMORIES];
    int          n_pending_unloads;

    /* Background bash jobs & spilled tool output artifacts */
    PrBgJob jobs[PR_MAX_BG_JOBS];
    int     next_job_id;
    int     next_output_id;

    /* Optional cancellation check */
    bool (*is_cancelled)(void *ud);
    void *cancel_ud;
} PrTools;

void pr_tools_init(PrTools *t, const char *workspace_root, bool read_only_mode);
void pr_tools_set_workspace(PrTools *t, const char *workspace_root);
void pr_tools_destroy(PrTools *t);

/* Build Mistral v15 [AVAILABLE_TOOLS] JSON schema */
void pr_tools_build_schema_json(const PrTools *t, PrBuf *out);

/* Build system prompt including workspace info & saved memories index */
void pr_tools_build_system_prompt(const PrTools *t, bool with_tools, PrBuf *out);
void pr_tools_build_workspace_info(const PrTools *t, PrBuf *out);
void pr_tools_build_memory_list(const PrTools *t, PrBuf *out);

/* Compute 16-hex SHA-256 of arbitrary bytes (for .prckpt prefix keys & folder hashes) */
void pr_sha256_hex(const void *data, size_t len, char out_hex[65]);

/* Count active background jobs */
int pr_tools_active_jobs(PrTools *t);

/* Execute a single parsed tool call */
void pr_tools_execute(PrTools *t, const PrToolCall *call, PrToolResult *out);

typedef struct {
    char rel[512];
    int  line;
    char text[160];
} PrSearchHit;

/* The user's search over the whole workspace: matching lines, best first. Returns how many, and the lines
 * in *out (free it). *more: there are matches that are not in the list. */
int  pr_tools_search(PrTools *t, const char *pattern, PrSearchHit **out, bool *more);

/* Save arbitrary text (e.g. pre-compaction chat transcript) as a numbered spill artifact
 * retrievable via read_tool_output(id). Returns 1-based output_id or 0 on error. */
int  pr_tools_save_spill(PrTools *t, const char *data, size_t len);

void  pr_tools_clear_read_stamps(PrTools *t);
/* Nano did not get this result: the file does not count as read, and more has nothing to continue */
void  pr_tools_result_not_shown(PrTools *t, const PrToolCall *call);

/* Workspace memories (.md files in memories_dir, loaded per chat) */
int   pr_tools_find_loaded_memory(const PrTools *t, const char *name_or_slug);
bool  pr_tools_load_memory(PrTools *t, const char *name_or_slug, char *err, size_t err_cap);
bool  pr_tools_read_loaded_memory(PrTools *t, int idx, PrBuf *out); /* false: the file is gone or unreadable */
bool  pr_tools_unload_memory(PrTools *t, const char *name_or_slug);
void  pr_tools_clear_loaded_memories(PrTools *t, bool drop_list);
bool  pr_tools_delete_memory(PrTools *t, const char *name_or_slug);
/* Saves the [MEMORY: ...] block of a compaction summary and removes it from the text. A block that would
 * replace an existing memory is not saved and stays in the text. */
bool  pr_tools_extract_compaction_memory(PrTools *t, char *summary_in_out, size_t *io_len,
                                         char *out_saved_slug, size_t slug_cap);

/* Utility: cleanly trim text on a line boundary (with optional spill artifact id) */
void pr_trim_line_boundary_id(PrBuf *b, size_t max_chars, int output_id, size_t orig_bytes);

#ifdef __cplusplus
}
#endif

#endif /* PR_TOOLS_H */
