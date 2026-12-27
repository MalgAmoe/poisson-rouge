#ifndef PR_WEB_H
#define PR_WEB_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PR_WEB_DENY = 0,
    PR_WEB_ALLOW_ONCE = 1,
    PR_WEB_ALLOW_SESSION = 2,
} PrWebDecision;

/* Called before launching the isolated browser or navigating to a URL.
 * `action` is e.g. "google_search" or "visit_page"; `target` is query or URL. */
typedef PrWebDecision (*PrWebApproveFn)(void *ud, const char *action, const char *target);
typedef bool (*PrWebCancelFn)(void *ud);

typedef struct {
    int            port;        /* default 9333 */
    const char    *profile_dir; /* default /tmp/poisson-rouge-browser */
    PrWebApproveFn approve;
    void          *approve_ud;
    PrWebCancelFn  is_cancelled;
    void          *cancel_ud;
} PrWebConfig;

typedef struct PrWeb PrWeb;

PrWeb *pr_web_create(const PrWebConfig *cfg);
void   pr_web_destroy(PrWeb *web);

/* Returns malloc'd markdown string on success, or NULL with `err` populated. */
char  *pr_web_google_search(PrWeb *web, const char *query, char *err, size_t err_cap);
char  *pr_web_visit_page(PrWeb *web, const char *url, char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PR_WEB_H */
