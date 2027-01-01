#ifndef PR_IPC_H
#define PR_IPC_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "pr_platform.h"
#include "pr_tools.h"

#define PR_SPARK_LEN      48
#define PR_MAX_AGENT_STEPS 300 /* ends a task that never finishes; the longest real one took 90. The chat is only saved when the reply ends */
#define PR_RECEIPT_CHARS  2000 /* list of removed tool results: goes into the next message, so about 500 tokens */
#define PR_RECEIPT_CAP    (PR_RECEIPT_CHARS + 400) /* with the notes around it */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} PrStr;

typedef enum {
    PR_TURN_USER = 0,
    PR_TURN_ASSISTANT,
    PR_TURN_SYSTEM_NOTE,
} PrTurnRole;

typedef enum {
    PR_TOOL_RUNNING = 0,
    PR_TOOL_DONE,
    PR_TOOL_ERROR,
} PrToolStatus;

typedef struct {
    char         name[64];
    char         summary[256];
    char         jump_path[512];
    int          jump_line;
    PrToolStatus status;
    bool         is_diff;
    bool         expanded;      /* expand/collapse state inside Trace panel */
    double       elapsed_ms;
    PrStr        args_preview; /* compact single-line args summary for Trace panel */
    PrStr        preview;      /* bounded diff/output preview for inline/Trace card */
} PrToolExec;

typedef enum {
    PR_TRACE_THINK = 0,
    PR_TRACE_TOOL,
    PR_TRACE_VISION,
} PrTraceKind;

typedef struct {
    uint32_t *data;
    size_t    len;
    size_t    cap;
} TokVec;

typedef struct { uint32_t start, end; } PrKvRange; /* positions in the context, end not included */

typedef struct {
    PrTraceKind kind;
    int         step;        /* 1-based step index within the assistant turn */
    int         tool_idx;    /* index into PrTurn.tool_execs[] when kind == PR_TRACE_TOOL */
    uint32_t    tokens;      /* think tokens or encoded vision tokens */
    bool        expanded;    /* collapse/expand state inside Trace panel */
    char        label[160];  /* e.g. vision summary "welcome.png · 560x364 · 273t" */
    PrStr       text;        /* reasoning text when kind == PR_TRACE_THINK */
} PrTraceItem;

typedef struct {
    char rel[256];
    int  line;
    int  end_line;
} PrTurnCite;

typedef struct {
    PrTurnRole   role;
    PrStr        text;
    PrStr        think;
    PrStr        streaming_tools; /* live raw [TOOL_CALLS]... during active step */
    PrToolExec  *tool_execs;
    int          n_tool_execs;
    int          cap_tool_execs;
    PrTraceItem *trace;
    int          n_trace;
    int          cap_trace;
    int          cur_step;          /* active 1-based step during generation */
    int          active_think_idx;  /* index into trace[] for live THINK, or -1 */
    bool         need_step_sep;     /* insert \n\n before next step's streamed text */
    PrTurnCite   citations[6];
    int          n_citations;
    size_t       citations_text_len; /* cached length so stat() never runs every frame */
    uint32_t     kv_start;
    uint32_t     kv_end;
    float        tok_s;
    float        hit_pct;
    float        prefill_ms;
    uint32_t     generated;
    uint32_t     think_toks;
    uint32_t     think_gc_evicted;
    uint32_t     tool_gc_evicted;
    uint32_t     spec_acc;
    uint32_t     spec_prop;
} PrTurn;

typedef enum {
    PR_CONN_OFFLINE = 0,
    PR_CONN_SPAWNING,
    PR_CONN_READY,
    PR_CONN_PREFILLING,
    PR_CONN_STREAMING,
    PR_CONN_TOOL_EXEC,
} PrConnState;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  rpc_cv;
    pthread_t       reader_th;
    bool            reader_joinable;
    pthread_t       spawn_th;
    bool            spawn_joinable;
    bool            spawn_cancel;
    pthread_t       agent_th;
    bool            agent_joinable;
    bool            agent_busy;
    bool            cancel_requested;
    int             sock_fd;
    pid_t           spawned_pid;
    PrPlatform     *plat;

    /* Synchronous RPC handshake with reader thread */
    bool            rpc_waiting;
    bool            rpc_done;
    bool            rpc_ok;
    char            rpc_expect_ev[32]; /* "ok", "done", "history", etc. */
    char            rpc_expect_op[32]; /* optional op filter when expect_ev == "ok" */
    PrStr           rpc_last_line;

    /* Native C11 companion tools */
    PrTools         tools;
    bool            tools_enabled;
    bool            gc_tools;
    char            last_tool_receipt[PR_RECEIPT_CAP];
    /* Tool calls and results of the last reply, in order; messages the user added in between are not in them */
    PrKvRange       pending_gc[PR_MAX_AGENT_STEPS + 1];
    int             n_pending_gc;
    bool            pending_gc_heavy;
    int             pending_gc_turn_idx;
    char            pending_gc_receipt[PR_RECEIPT_CAP];
    bool            ephemeral_session;    /* true in Quick Ask (disables auto memory capture on compact) */
    char            active_note_rel[256]; /* currently open editor file (auto-hinted to Nano) */
    bool            turn_finished_flag;   /* set on turn completion for session auto-save */
    bool            workspace_dirty_flag; /* set when Nano mutates workspace files/folders/notes */
    char            workspace_reveal_rels[8][512]; /* newly written paths whose parent folders auto-expand */
    int             n_workspace_reveal_rels;
    bool            compact_capturing;    /* true while capturing internal compaction summary */
    PrStr           compact_buf;          /* captured compaction summary (isolated from UI turns) */
    /* Does the engine hold this chat? Only the ctx_ functions in pr_ipc.c change these two. */
    bool            ctx_ready;                  /* yes, exactly this chat */
    char            ctx_ckpt[1024];             /* if not: saved state that restores it ("" = replay the text) */
    bool            ctx_read_only;              /* settings the context's system prompt was built with */
    bool            ctx_with_tools;
    char            ctx_effort[16];             /* effort last written in the context ("" = unknown) */
    char            ctx_memory_list[65];        /* hash of the last memory list in the context ("" = none yet) */
    char            active_ckpt_path[1024];     /* where the worker saves the context after each reply */
    char            active_log_path[1024];      /* text file that grows while Nano works ("" = none) */
    int             log_part;                   /* LogPart being written, so its heading comes only once */
    bool            log_midline;
    bool            log_failed;                 /* the user was told; cleared by the next write that works */

    char            sock_path[256];
    char            effort[16]; /* "low" | "high" | "max" */
    char            notice[256];     /* last error or warning ("" = none); see pr_ipc_notice */
    double          notice_t;
    const char     *doing;           /* longer job that the state doesn't tell, e.g. compacting; NULL = none */
    uint32_t        read_done;       /* tokens of the text that is being read */
    uint32_t        read_total;

    PrConnState     state;
    uint32_t        pos;
    uint32_t        max_seq;
    uint32_t        spawn_max_seq; /* configured --max-seq when spawning daemon (default 65536) */
    uint32_t        sys_tokens;
    uint32_t        active_think_tokens;
    uint32_t        total_think_gc;
    uint32_t        total_tool_gc;
    uint32_t        cache_chunks;
    uint32_t        cache_max_chunks;
    float           phys_mib;
    int             os_pressure;
    float           last_tok_s;
    float           last_prefill_tok_s;
    uint32_t        last_spec_acc;
    uint32_t        last_spec_prop;
    bool            has_vision;
    bool            gc_think;
    uint32_t        think_budget; /* per step, a safety net: the effort decides how long Nano thinks */
    uint32_t        max_tokens;   /* per step, thinking included; 0 = as much as fits in the context */
    float           temp;

    /* Rolling telemetry sparklines */
    float           spark_tok_s[PR_SPARK_LEN];
    float           spark_hit[PR_SPARK_LEN];
    int             n_spark_tok_s;
    int             n_spark_hit; /* one per finished step: the engine only counts then */

    /* Real-time decode rate sampling window (for live sparklines during streaming) */
    double          stream_win_t0;
    uint32_t        stream_win_toks;

    /* Written while Nano works. Goes in after the running tool calls, or becomes the next message */
    PrStr           waiting;
    size_t          waiting_sending;   /* this much of it is going in now and can't be taken back */
    bool            waiting_give_back; /* Nano was stopped or failed: back to the text box */

    TokVec          step_ids; /* what Nano wrote in the running step, token by token */

    /* Conversation turns */
    PrTurn         *turns;     /* may move when a turn is added: see pr_turns_reserve */
    int             n_turns;
    int             cap_turns;

    /* Live KV history dump (from {"op":"history"}) */
    PrStr           kv_history_dump;
} PrIpc;

/* Room for n turns, the new ones zeroed. Do it before taking a pointer to a turn. False if out of memory */
bool pr_turns_reserve(PrTurn **turns, int *cap, int n);
void pr_turn_free(PrTurn *t);

void pr_ipc_init(PrIpc *ipc, PrPlatform *plat, const char *sock_path, const char *workspace_root);
void pr_ipc_destroy(PrIpc *ipc);

/* Errors and warnings the user has to see; they never say what Nano is doing */
void pr_ipc_notice(PrIpc *ipc, const char *msg);
void pr_ipc_notice_locked(PrIpc *ipc, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
/* "Reading · 1,200 / 3,400 tokens", "Running grep", ... Hold ipc->mu. */
void pr_ipc_activity_locked(const PrIpc *ipc, char *out, size_t cap);

bool pr_ipc_set_workspace(PrIpc *ipc, const char *workspace_root);
void pr_ipc_set_read_only(PrIpc *ipc, bool read_only);
void pr_ipc_set_tools_enabled(PrIpc *ipc, bool enabled);

bool pr_ipc_connect(PrIpc *ipc);
bool pr_ipc_spawn_and_connect(PrIpc *ipc, const char *binary, const char *model_dir,
                              const char *metallib, const char *tekken, const char *profile);
void pr_ipc_disconnect(PrIpc *ipc, bool kill_spawned);

/* High-level async operations (thread-safe; UI wakes on incoming events) */
bool pr_ipc_send_user_message(PrIpc *ipc, const char *text);
bool pr_ipc_send_user_message_ex(PrIpc *ipc, const char *text, const char *image_path, int image_page);
/* While Nano works: several messages are joined to one. False for a command, which has to wait */
bool pr_ipc_queue_message(PrIpc *ipc, const char *text);
/* The waiting text (free it), or NULL if there is none or it is already going in */
char *pr_ipc_take_waiting(PrIpc *ipc);
void pr_ipc_compact(PrIpc *ipc);
void pr_ipc_cancel(PrIpc *ipc);
bool pr_ipc_reset(PrIpc *ipc);
void pr_ipc_request_status(PrIpc *ipc);
void pr_ipc_request_history(PrIpc *ipc);
/* The chat was replaced (call with ipc->mu held). ckpt: saved state holding its `pos` tokens, or NULL. */
void pr_ipc_ctx_open_locked(PrIpc *ipc, const char *ckpt, uint32_t pos);
/* Token count in a .prckpt header; false if it is missing or not a checkpoint */
bool pr_ipc_ckpt_tokens(const char *path, uint32_t *out_n_tokens);
/* Where this chat's context and its log are saved ("" = not saved) */
void pr_ipc_set_session_paths(PrIpc *ipc, const char *ckpt, const char *log);
bool pr_ipc_sleep_engine(PrIpc *ipc);
void pr_ipc_set_active_note(PrIpc *ipc, const char *rel_path);
bool pr_ipc_is_effort(const char *effort);
void pr_ipc_set_effort(PrIpc *ipc, const char *effort);
void pr_ipc_set_spawn_max_seq(PrIpc *ipc, uint32_t max_seq);
bool pr_ipc_toggle_memory_load(PrIpc *ipc, const char *name_or_slug);
bool pr_ipc_delete_memory(PrIpc *ipc, const char *name_or_slug);
void pr_ipc_note_tool_mutation(PrIpc *ipc, const char *tool_name, const PrToolResult *tres);

/* String helpers */
void pr_str_append(PrStr *s, const char *data, size_t len);
void pr_str_clear(PrStr *s);
void pr_str_free(PrStr *s);

#endif /* PR_IPC_H */
