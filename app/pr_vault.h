#ifndef PR_VAULT_H
#define PR_VAULT_H

/*
 * Poisson Rouge — Obsidian-Style Vault Registry & Fast [[Wiki-Link]] / Backlinks Index
 *
 * Pure C11, zero dependencies.
 *   - Durable app data lives in ~/Library/Application Support/poisson-rouge/
 *     (overridable via $PR_APP_DATA_DIR for isolated testing).
 *   - Vaults themselves stay 100% pure plain files on disk (.md, PDF, images, etc.).
 *   - Shared PrVaultIndex exposes notes, headings, [[links]], backlinks, and #tags
 *     as a clean seam for future graph views or plugins.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PR_MAX_VAULTS         32
#define PR_MAX_VAULT_NOTES    2048
#define PR_MAX_NOTE_LINKS     64

typedef struct {
    char   name[128];
    char   path[1024];
    int64_t last_opened;
} PrVaultEntry;

typedef struct {
    char         app_data_dir[512];
    char         last_vault[1024];
    uint32_t     context_size; /* preferred daemon --max-seq (32768 / 65536 / 131072; default 65536) */
    PrVaultEntry vaults[PR_MAX_VAULTS];
    int          n_vaults;
} PrVaultConfig;

typedef struct {
    char   target[160]; /* normalized link target (without |alias or #heading) */
    int    line;        /* 1-based line number in source note */
    char   snippet[160];/* surrounding line text for backlink preview */
} PrWikiLink;

typedef struct {
    char        rel_path[256]; /* e.g. "ideas/local-memory.md" */
    char        stem[128];     /* e.g. "local-memory" */
    char        title[160];    /* first # Heading, or stem */
    time_t      mtime;
    PrWikiLink *links;
    int         n_links;
    int         cap_links;
} PrVaultNote;

typedef struct {
    char   source_rel[256];
    char   source_title[160];
    int    line;
    char   snippet[160];
} PrBacklink;

typedef struct {
    char         vault_root[1024];
    PrVaultNote *notes;
    int          n_notes;
    int          cap_notes;
    bool         dirty;
} PrVaultIndex;

/* Resolve durable app data directory (respects $PR_APP_DATA_DIR for tests) */
void pr_vault_get_app_data_dir(char *out, size_t cap);

/* Resolve per-workspace durable subdirs under app_data_dir/workspaces/<sha256_12>/ */
void pr_vault_workspace_dirs(const char *workspace_real, char *out_base, size_t base_cap,
                             char *out_sessions, size_t sess_cap, char *out_kv, size_t kv_cap);

/* Vault registry persistence (config.json in app_data_dir) */
void pr_vault_config_load(PrVaultConfig *cfg);
bool pr_vault_config_save(const PrVaultConfig *cfg);
bool pr_vault_register(PrVaultConfig *cfg, const char *abs_path);
bool pr_vault_create_new(PrVaultConfig *cfg, const char *dir_path, bool write_starter_note);

/* Fast vault markdown scanner & [[wiki-link]] / backlinks index */
void pr_vault_index_init(PrVaultIndex *idx);
void pr_vault_index_free(PrVaultIndex *idx);
void pr_vault_index_rebuild(PrVaultIndex *idx, const char *vault_root);

/* Find all notes linking to `target_rel` (by stem or relative path) */
int  pr_vault_get_backlinks(const PrVaultIndex *idx, const char *target_rel,
                            PrBacklink *out, int max_out);

/* Resolve a [[wikilink]] target to an existing vault-relative .md path.
 * Returns true if an existing note matched; if false, writes a suggested
 * new relative path (e.g. "My Idea.md") into out_rel so click can create it. */
bool pr_vault_resolve_wikilink(const PrVaultIndex *idx, const char *link_target,
                               char *out_rel, size_t out_cap);

/* Create a new markdown note safely in vault_root (appends .md if missing) */
bool pr_vault_create_note(const char *vault_root, const char *rel_or_name,
                          const char *initial_body, char *out_abs, size_t abs_cap,
                          char *out_rel, size_t rel_cap);

/* Create a new folder safely inside vault_root */
bool pr_vault_create_folder(const char *vault_root, const char *rel_path,
                            char *out_abs, size_t abs_cap,
                            char *out_rel, size_t rel_cap);

/* Safely rename or move a file/folder inside vault_root (no traversal, no clobber, no self-nesting) */
bool pr_vault_move_path(const char *vault_root, const char *src_rel, const char *dst_rel,
                        char *err_buf, size_t err_cap);

/* Move src_rel into dst_dir_rel (empty string = vault root), writing the resulting relative path */
bool pr_vault_move_into_dir(const char *vault_root, const char *src_rel, const char *dst_dir_rel,
                            char *out_new_rel, size_t new_rel_cap,
                            char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PR_VAULT_H */
