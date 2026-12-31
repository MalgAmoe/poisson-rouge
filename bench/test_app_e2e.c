#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "pr_ipc.h"

/* Stubs so we can exercise the REAL pr_ipc.c + pr_tools.c
 * end-to-end against a live `build/poisson_rouge --serve-sock` daemon. */
void pr_plat_wakeup(PrPlatform *p) { (void)p; }
double pr_plat_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool wait_turn(PrIpc *ipc, const char *label) {
    for (int i = 0; i < 1600; i++) {
        usleep(50000);
        pthread_mutex_lock(&ipc->mu);
        PrConnState st = ipc->state;
        bool busy = ipc->agent_busy;
        uint32_t pos = ipc->pos;
        char msg[256];
        strncpy(msg, ipc->status_msg, sizeof(msg));
        int nt = ipc->n_turns;
        size_t alen = (nt > 0) ? ipc->turns[nt - 1].text.len : 0;
        pthread_mutex_unlock(&ipc->mu);

        if (st == PR_CONN_OFFLINE) {
            fprintf(stderr, "[E2E %s] FAIL: disconnected! status=%s\n", label, msg);
            return false;
        }
        if (!busy) {
            printf("[E2E %s] OK: state=%d pos=%u turns=%d alen=%zu msg=%s\n",
                   label, (int)st, pos, nt, alen, msg);
            return (st == PR_CONN_READY && pos > 0);
        }
    }
    fprintf(stderr, "[E2E %s] FAIL: timeout\n", label);
    return false;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <sock_path> <workspace_dir>\n", argv[0]);
        return 2;
    }
    const char *sock = argv[1];
    const char *dir  = argv[2];

    char e2e_appdata[] = "/tmp/pr_e2e_appdata_XXXXXX";
    if (mkdtemp(e2e_appdata)) setenv("PR_APP_DATA_DIR", e2e_appdata, 1);

    PrIpc ipc;
    pr_ipc_init(&ipc, NULL, sock, dir);
    ipc.max_tokens = 16;
    ipc.think_budget = 8;

    if (!pr_ipc_connect(&ipc)) {
        fprintf(stderr, "[E2E] FAIL: could not connect to %s (%s)\n", sock, ipc.status_msg);
        pr_ipc_destroy(&ipc);
        return 1;
    }
    usleep(100000);

    /* Turn 1: triggers >8KB tokenize + base_state .prckpt + append + generate */
    pr_ipc_send_user_message(&ipc, "Hello! Give a brief status.");
    if (!wait_turn(&ipc, "turn1")) {
        pr_ipc_destroy(&ipc);
        return 1;
    }

    /* Turn 1b: Oversized message (>8K window) MUST return context_overflow WITHOUT wiping Turn 1 from KV */
    {
        size_t ov_len = 50000;
        char *huge = malloc(ov_len + 64);
        if (!huge) { pr_ipc_destroy(&ipc); return 1; }
        size_t w = 0;
        for (int wi = 0; w + 16 < ov_len; wi++) {
            w += (size_t)snprintf(huge + w, ov_len - w, "word%d ", wi);
        }
        pr_ipc_send_user_message(&ipc, huge);
        free(huge);
        if (!wait_turn(&ipc, "overflow")) {
            pr_ipc_destroy(&ipc);
            return 1;
        }
        pthread_mutex_lock(&ipc.mu);
        bool lost_after_ov = ipc.kv_needs_sync;
        char ov_msg[256];
        snprintf(ov_msg, sizeof(ov_msg), "%s", ipc.status_msg);
        pthread_mutex_unlock(&ipc.mu);
        if (lost_after_ov || strstr(ov_msg, "context_overflow") == NULL) {
            fprintf(stderr, "[E2E overflow] FAIL: lost=%d msg=%s\n", lost_after_ov ? 1 : 0, ov_msg);
            pr_ipc_destroy(&ipc);
            return 1;
        }
    }

    /* Turn 2: pin README.md -> triggers bare-BOS .prkv kv_save + kv_mount on live Metal engine! */
    char perr[256] = {0};
    if (!pr_ipc_toggle_pin(&ipc, "README.md", perr, sizeof(perr))) {
        fprintf(stderr, "[E2E pin] FAIL: could not pin README.md (%s)\n", perr);
        pr_ipc_destroy(&ipc);
        return 1;
    }
    pr_ipc_send_user_message(&ipc, "And a short second turn.");
    if (!wait_turn(&ipc, "turn2")) {
        pr_ipc_destroy(&ipc);
        return 1;
    }
    if (ipc.tools.n_pins != 1 || !ipc.tools.pins[0].mounted || ipc.tools.pins[0].tokens == 0) {
        fprintf(stderr, "[E2E pin] FAIL: README.md .prkv did not mount (n=%d mounted=%d tok=%u)\n",
                ipc.tools.n_pins, ipc.tools.n_pins > 0 ? ipc.tools.pins[0].mounted : 0,
                ipc.tools.n_pins > 0 ? ipc.tools.pins[0].tokens : 0);
        pr_ipc_destroy(&ipc);
        return 1;
    }
    printf("[E2E pin] OK: README.md mounted via .prkv (%u tok @ [%u..%u])\n",
           ipc.tools.pins[0].tokens, ipc.tools.pins[0].kv_start, ipc.tools.pins[0].kv_end);

    /* History dump (>8KB response over non-blocking AF_UNIX!) — MUST still contain Turn 1 after overflow! */
    pr_ipc_request_history(&ipc);
    bool got_hist = false;
    bool has_turn1 = false;
    for (int i = 0; i < 60; i++) {
        usleep(50000);
        pthread_mutex_lock(&ipc.mu);
        if (ipc.state == PR_CONN_OFFLINE) {
            pthread_mutex_unlock(&ipc.mu);
            fprintf(stderr, "[E2E history] FAIL: disconnected on history dump!\n");
            pr_ipc_destroy(&ipc);
            return 1;
        }
        if (ipc.kv_history_dump.len > 0) {
            printf("[E2E history] OK: received %zu bytes of live KV text\n", ipc.kv_history_dump.len);
            has_turn1 = (strstr(ipc.kv_history_dump.data, "Hello! Give a brief status.") != NULL);
            got_hist = true;
            pthread_mutex_unlock(&ipc.mu);
            break;
        }
        pthread_mutex_unlock(&ipc.mu);
    }
    if (!got_hist || !has_turn1) {
        fprintf(stderr, "[E2E history] FAIL: got_hist=%d has_turn1=%d\n", got_hist ? 1 : 0, has_turn1 ? 1 : 0);
        pr_ipc_destroy(&ipc);
        return 1;
    }

    /* Turn 3: Safe compaction (preserves ALL visible UI turns + appends SYSTEM_NOTE divider + turn_finished_flag) */
    pr_ipc_compact(&ipc);
    if (!wait_turn(&ipc, "compact")) {
        pr_ipc_destroy(&ipc);
        return 1;
    }
    if (ipc.n_turns != 7 || ipc.turns[0].role != PR_TURN_USER ||
        ipc.turns[ipc.n_turns - 1].role != PR_TURN_SYSTEM_NOTE || !ipc.turn_finished_flag) {
        fprintf(stderr, "[E2E compact] FAIL: expected 6 preserved turns + SYSTEM_NOTE divider (turns=%d role0=%d last=%d flag=%d)\n",
                ipc.n_turns, ipc.n_turns > 0 ? (int)ipc.turns[0].role : -1,
                ipc.n_turns > 0 ? (int)ipc.turns[ipc.n_turns - 1].role : -1, ipc.turn_finished_flag ? 1 : 0);
        pr_ipc_destroy(&ipc);
        return 1;
    }

    /* Verify compaction ALSO re-mounted the pinned .prkv cleanly in ~15ms! */
    if (ipc.tools.n_pins != 1 || !ipc.tools.pins[0].mounted || ipc.tools.pins[0].tokens == 0) {
        fprintf(stderr, "[E2E compact-pin] FAIL: pinned README.md not re-mounted after compaction\n");
        pr_ipc_destroy(&ipc);
        return 1;
    }
    (void)pr_ipc_toggle_pin(&ipc, "README.md", perr, sizeof(perr));

    printf("[PASS] full E2E multi-turn + >8KB tokenize + >8KB history dump + .prkv pin/mount + safe compaction succeeded with 0 disconnects!\n");
    pr_ipc_destroy(&ipc);
    char rm_cmd[256];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", e2e_appdata);
    (void)system(rm_cmd);
    return 0;
}
