#ifndef PR_SESSIONS_H
#define PR_SESSIONS_H

/*
 * Poisson Rouge — Persistent Project Threads + Ephemeral Quick Ask Store
 *
 * Stored in durable app data (~/Library/Application Support/poisson-rouge/workspaces/<hash>/):
 *   - sessions/<id>.json   : human-readable metadata, turns, diffs & chronological Trace (readable offline!)
 *   - logs/<id>.txt        : what happened, written while Nano works (only for reading; see pr_ipc.c)
 *   - kv/sess_<id>.prckpt  : exact 40-GDN + 8-SparseMQA binary snapshot (~25 ms hot resume when Nano wakes!)
 */

#include "pr_ipc.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char    id[48];
    char    title[96];
    int64_t updated_at;
    uint32_t pos;
    int     n_turns;
    bool    has_ckpt;
} PrSessionMeta;

typedef struct {
    char          sessions_dir[768];
    char          kv_dir[768];
    char          logs_dir[800];
    PrSessionMeta *list;               /* newest first */
    int           count;

    bool          is_quick_ask;        /* true = ephemeral scratch mode (not persisted) */
    char          active_id[48];       /* empty when Quick Ask or unsaved fresh thread */
    char          active_title[96];
} PrSessionStore;

void pr_sessions_init(PrSessionStore *st, const char *workspace_real);
void pr_sessions_free(PrSessionStore *st);
void pr_sessions_refresh(PrSessionStore *st);

/* Create a fresh persistent thread ID (does not touch engine state; caller resets KV) */
void pr_sessions_new_thread(PrSessionStore *st, const char *title);
void pr_sessions_enter_quick_ask(PrSessionStore *st);

/* Save active thread's turns + trace to JSON (and return its .prckpt path) */
bool pr_sessions_save_active(PrSessionStore *st, PrIpc *ipc, char *out_ckpt_path, size_t ckpt_cap);

/* Load a saved thread's turns + trace into PrIpc (works offline even when Nano is asleep!).
 * The engine is not touched: the worker restores or replays the chat with the next message.
 * If it returns false, nothing was changed and the open chat is still there. */
bool pr_sessions_load(PrSessionStore *st, const char *id, PrIpc *ipc);

/* Fork current active thread (.json + .prckpt + log) into a new branch thread */
bool pr_sessions_fork_active(PrSessionStore *st, PrIpc *ipc, char *out_new_id, size_t id_cap);

/* Delete a saved thread (.json + .prckpt + log) */
bool pr_sessions_delete(PrSessionStore *st, const char *id);

/* Build checkpoint path for a given session id */
void pr_sessions_ckpt_path(const PrSessionStore *st, const char *id, char *out, size_t cap);
void pr_sessions_log_path(const PrSessionStore *st, const char *id, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* PR_SESSIONS_H */
