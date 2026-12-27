#ifndef PR_IPC_H
#define PR_IPC_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "pr_platform.h"

#define PR_SPARK_LEN 48
#define PR_MAX_TURNS 128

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

typedef struct {
    PrTurnRole role;
    PrStr      text;
    PrStr      think;
    PrStr      tools;
    uint32_t   kv_start;
    uint32_t   kv_end;
    float      tok_s;
    float      hit_pct;
    float      prefill_ms;
    uint32_t   generated;
    uint32_t   think_toks;
    uint32_t   spec_acc;
    uint32_t   spec_prop;
} PrTurn;

typedef enum {
    PR_CONN_OFFLINE = 0,
    PR_CONN_SPAWNING,
    PR_CONN_READY,
    PR_CONN_PREFILLING,
    PR_CONN_STREAMING,
} PrConnState;

typedef struct {
    pthread_mutex_t mu;
    pthread_t       reader_th;
    bool            reader_running;
    int             sock_fd;
    pid_t           spawned_pid;
    PrPlatform     *plat;

    char            sock_path[256];
    char            effort[16]; /* "low" | "high" | "max" */
    char            system_prompt[1024];
    char            status_msg[256];

    PrConnState     state;
    uint32_t        pos;
    uint32_t        max_seq;
    uint32_t        sys_tokens;
    uint32_t        active_think_tokens;
    uint32_t        total_think_gc;
    uint32_t        cache_chunks;
    uint32_t        cache_max_chunks;
    float           phys_mib;
    int             os_pressure;
    float           last_tok_s;
    float           last_hit_pct;
    float           last_prefill_ms;
    float           last_prefill_tok_s;
    uint32_t        last_spec_acc;
    uint32_t        last_spec_prop;
    bool            gc_think;
    uint32_t        think_budget;
    uint32_t        max_tokens;
    float           temp;

    /* Rolling telemetry sparklines */
    float           spark_tok_s[PR_SPARK_LEN];
    float           spark_hit[PR_SPARK_LEN];
    float           spark_spec[PR_SPARK_LEN];
    int             spark_count;

    /* Conversation turns */
    PrTurn          turns[PR_MAX_TURNS];
    int             n_turns;

    /* Live KV history dump (from {"op":"history"}) */
    PrStr           kv_history_dump;
} PrIpc;

void pr_ipc_init(PrIpc *ipc, PrPlatform *plat, const char *sock_path);
void pr_ipc_destroy(PrIpc *ipc);

bool pr_ipc_connect(PrIpc *ipc);
bool pr_ipc_spawn_and_connect(PrIpc *ipc, const char *binary, const char *model_dir, const char *metallib, const char *tekken, const char *profile);
void pr_ipc_disconnect(PrIpc *ipc, bool kill_spawned);

/* High-level async operations (thread-safe; UI wakes on incoming events) */
void pr_ipc_send_user_message(PrIpc *ipc, const char *text);
void pr_ipc_cancel(PrIpc *ipc);
void pr_ipc_reset(PrIpc *ipc);
void pr_ipc_request_status(PrIpc *ipc);
void pr_ipc_request_history(PrIpc *ipc);
void pr_ipc_checkpoint(PrIpc *ipc, const char *path);
void pr_ipc_set_effort(PrIpc *ipc, const char *effort);

/* Helper */
void pr_str_append(PrStr *s, const char *data, size_t len);
void pr_str_clear(PrStr *s);
void pr_str_free(PrStr *s);

#endif /* PR_IPC_H */
