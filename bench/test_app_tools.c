#include <arpa/inet.h>
#include <assert.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "pr_tools.h"
#include "pr_web.h"
#include "pr_vault.h"
#include "pr_sessions.h"

/* Minimal platform stubs for linking pr_ipc.o in unit tests */
void   pr_plat_wakeup(PrPlatform *p) { (void)p; }
double pr_plat_time_sec(void) { return 0.0; }

static PrWebDecision deny_all_cb(void *ud, const char *action, const char *target) {
    int *cnt = (int *)ud;
    (*cnt)++;
    (void)action;
    (void)target;
    return PR_WEB_DENY;
}

static PrWebDecision allow_once_cb(void *ud, const char *action, const char *target) {
    (void)ud;
    (void)action;
    (void)target;
    return PR_WEB_ALLOW_ONCE;
}

typedef struct {
    int  listen_fd;
    int  closed_tab;
    volatile int stop;
} MockCdp;

static void mock_ws_send_text(int fd, const char *s) {
    size_t n = strlen(s);
    uint8_t hdr[4];
    size_t hl = 0;
    hdr[hl++] = 0x81u;
    if (n < 126) {
        hdr[hl++] = (uint8_t)n;
    } else {
        hdr[hl++] = 126u;
        hdr[hl++] = (uint8_t)((n >> 8) & 0xFFu);
        hdr[hl++] = (uint8_t)(n & 0xFFu);
    }
    (void)write(fd, hdr, hl);
    (void)write(fd, s, n);
}

static bool mock_read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

static void *mock_cdp_thread(void *arg) {
    MockCdp *m = (MockCdp *)arg;
    while (!m->stop) {
        struct pollfd pfd = { .fd = m->listen_fd, .events = POLLIN };
        if (poll(&pfd, 1, 50) <= 0) continue;
        int cfd = accept(m->listen_fd, NULL, NULL);
        if (cfd < 0) continue;

        char req[2048];
        size_t rlen = 0;
        while (rlen + 1 < sizeof(req)) {
            ssize_t r = read(cfd, req + rlen, 1);
            if (r <= 0) break;
            rlen += (size_t)r;
            req[rlen] = '\0';
            if (rlen >= 4 && strcmp(req + rlen - 4, "\r\n\r\n") == 0) break;
        }

        if (strstr(req, "GET /json/version ")) {
            const char *res = "HTTP/1.1 200 OK\r\nContent-Length: 24\r\n\r\n{\"Browser\":\"MockChrome\"}";
            (void)write(cfd, res, strlen(res));
        } else if (strstr(req, "PUT /json/new?")) {
            const char *body = "{\"id\":\"TAB_TEST_1\",\"type\":\"page\"}";
            char res[256];
            int rn = snprintf(res, sizeof(res), "HTTP/1.1 200 OK\r\nContent-Length: %zu\r\n\r\n%s", strlen(body), body);
            (void)write(cfd, res, (size_t)rn);
        } else if (strstr(req, "GET /json/list ")) {
            /* Pretty-printed Chrome /json/list with space after colon: triggers pr_web.c:578 bug */
            const char *body =
                "[\n"
                "  { \"id\": \"TAB_0\", \"type\": \"page\" },\n"
                "  { \"id\": \"TAB_TEST_1\", \"type\": \"page\" }\n"
                "]\n";
            char res[512];
            int rn = snprintf(res, sizeof(res), "HTTP/1.1 200 OK\r\nContent-Length: %zu\r\n\r\n%s", strlen(body), body);
            (void)write(cfd, res, (size_t)rn);
        } else if (strstr(req, "GET /json/close/TAB_TEST_1 ")) {
            m->closed_tab++;
            const char *res = "HTTP/1.1 200 OK\r\nContent-Length: 17\r\n\r\nTarget is closing";
            (void)write(cfd, res, strlen(res));
        } else if (strstr(req, "GET /devtools/page/TAB_TEST_1 ")) {
            const char *up =
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
            (void)write(cfd, up, strlen(up));
            for (;;) {
                uint8_t h2[2];
                if (!mock_read_exact(cfd, h2, 2)) break;
                uint64_t plen = h2[1] & 0x7Fu;
                if (plen == 126u) {
                    uint8_t ext[2];
                    if (!mock_read_exact(cfd, ext, 2)) break;
                    plen = ((uint64_t)ext[0] << 8) | ext[1];
                }
                uint8_t mask[4] = {0};
                if ((h2[1] & 0x80u) && !mock_read_exact(cfd, mask, 4)) break;
                char *pay = malloc((size_t)plen + 1);
                if (!pay || (plen > 0 && !mock_read_exact(cfd, pay, (size_t)plen))) { free(pay); break; }
                if (h2[1] & 0x80u) {
                    for (size_t i = 0; i < (size_t)plen; i++) pay[i] ^= (char)mask[i & 3u];
                }
                pay[plen] = '\0';
                int id = 0;
                (void)pr_json_get_int(pay, "id", &id);
                char reply[512];
                if (strstr(pay, "readyState")) {
                    snprintf(reply, sizeof(reply), "{\"id\":%d,\"result\":{\"result\":{\"value\":\"complete|https://example.com\"}}}", id);
                } else if (strstr(pay, "Runtime.evaluate")) {
                    snprintf(reply, sizeof(reply), "{\"id\":%d,\"result\":{\"result\":{\"value\":\"# Mock Page\\nHello CDP\"}}}", id);
                } else {
                    snprintf(reply, sizeof(reply), "{\"id\":%d,\"result\":{}}", id);
                }
                mock_ws_send_text(cfd, reply);
                free(pay);
            }
        }
        close(cfd);
    }
    return NULL;
}

static void exec_helper(PrTools *t, const char *name, const char *args_json, PrToolResult *out) {
    PrToolCall tc;
    memset(&tc, 0, sizeof(tc));
    snprintf(tc.name, sizeof(tc.name), "%s", name);
    pr_buf_puts(&tc.args_json, args_json);
    tc.complete = true;
    pr_tools_execute(t, &tc, out);
    pr_tool_call_free(&tc);
}

int main(void) {
    /* 1. Verify exact SHA-256 compatibility with research.py folder hash */
    char hex[65];
    const char *ref_path = "/Users/malg/Desktop/european-compute-markets";
    pr_sha256_hex(ref_path, strlen(ref_path), hex);
    assert(strncmp(hex, "20d0726307cf", 12) == 0);
    printf("[OK] sha256 folder hash matches research.py (%.12s)\n", hex);

    /* 2. Verify Mistral v15 [TOOL_CALLS] parser (parallel + partial streaming) */
    const char *raw_parallel =
        "[TOOL_CALLS]read_file[CALL_ID]c1[ARGS]{\"path\":\"a.txt\",\"start_line\":1}"
        "[TOOL_CALLS]edit_file[CALL_ID]c2[ARGS]{\"path\":\"a.txt\",\"old\":\"foo\",\"new\":\"bar\"}";
    PrToolCall calls[4];
    int nc = pr_parse_tool_calls(raw_parallel, calls, 4);
    assert(nc == 2);
    assert(strcmp(calls[0].name, "read_file") == 0);
    assert(strcmp(calls[0].call_id, "c1") == 0);
    assert(calls[0].complete);
    assert(strcmp(calls[1].name, "edit_file") == 0);
    assert(strcmp(calls[1].call_id, "c2") == 0);
    assert(calls[1].complete);
    for (int i = 0; i < nc; i++) pr_tool_call_free(&calls[i]);

    const char *raw_partial = "[TOOL_CALLS]run_python[CALL_ID]c3[ARGS]{\"code\":\"print(1";
    nc = pr_parse_tool_calls(raw_partial, calls, 4);
    assert(nc == 1);
    assert(strcmp(calls[0].name, "run_python") == 0);
    assert(!calls[0].complete);
    pr_tool_call_free(&calls[0]);
    printf("[OK] Mistral v15 [TOOL_CALLS] parser (parallel + streaming partial)\n");

    /* 3. Create isolated temp workspace + isolated PR_APP_DATA_DIR */
    char tmp_dir[] = "/tmp/pr_tools_test_XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);
    char test_app_data[320];
    snprintf(test_app_data, sizeof(test_app_data), "%s/pr_appdata", tmp_dir);
    setenv("PR_APP_DATA_DIR", test_app_data, 1);

    PrTools tools;
    pr_tools_init(&tools, tmp_dir, false);
    int approve_calls = 0;
    PrWebConfig wcfg = {
        .port = 9399,
        .profile_dir = "/tmp/pr_test_browser_unused",
        .approve = deny_all_cb,
        .approve_ud = &approve_calls,
    };
    PrWeb *web = pr_web_create(&wcfg);
    tools.web = web;

    /* 4. write_file + list_dir + grep */
    PrToolResult r;
    exec_helper(&tools, "write_file",
                "{\"path\":\"sub/demo.txt\",\"content\":\"alpha\\nbeta\\ngamma\\ndelta\\nepsilon\\nalpha\\n\"}",
                &r);
    assert(r.ok);
    pr_tool_result_free(&r);

    exec_helper(&tools, "list_dir", "{\"path\":\"sub\"}", &r);
    assert(r.ok && strstr(r.output.data, "demo.txt") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "grep", "{\"pattern\":\"gamma\"}", &r);
    assert(r.ok && strstr(r.output.data, "sub/demo.txt:3:") != NULL);
    pr_tool_result_free(&r);
    printf("[OK] write_file, list_dir, grep\n");

    /* 5. read_file + more() 0-arg cursor continuation */
    exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\",\"start_line\":1,\"end_line\":2}", &r);
    assert(r.ok && strstr(r.output.data, "alpha") != NULL && strstr(r.output.data, "beta") != NULL);
    assert(strstr(r.output.data, "gamma") == NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "more", "{}", &r);
    assert(r.ok && strstr(r.output.data, "gamma") != NULL && strstr(r.output.data, "epsilon") != NULL);
    pr_tool_result_free(&r);
    printf("[OK] read_file + more() cursor continuation\n");

    /* 6. edit_file: ambiguous rejected, exact unique succeeds, [upto] span anchor succeeds */
    exec_helper(&tools, "edit_file",
                "{\"path\":\"sub/demo.txt\",\"old\":\"alpha\",\"new\":\"ALPHA\"}", &r);
    assert(!r.ok && strstr(r.output.data, "multiple") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "edit_file",
                "{\"path\":\"sub/demo.txt\",\"old\":\"beta\\n[upto]\\ndelta\",\"new\":\"BETA_DELTA\"}", &r);
    assert(r.ok && r.is_diff && strstr(r.output.data, "+ BETA_DELTA") != NULL);
    assert(strstr(r.output.data, "[Line shift: lines after L4 moved by -2") != NULL);
    assert(strstr(r.output.data, "[Post-edit context sub/demo.txt") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
    assert(r.ok && strstr(r.output.data, "BETA_DELTA") != NULL && strstr(r.output.data, "gamma") == NULL);
    pr_tool_result_free(&r);
    printf("[OK] edit_file (ambiguous reject + [upto] span anchor + diff)\n");

    /* 7. Read-only mode blocks edit_file & write_file */
    tools.read_only_mode = true;
    exec_helper(&tools, "write_file", "{\"path\":\"blocked.txt\",\"content\":\"no\"}", &r);
    assert(!r.ok);
    pr_tool_result_free(&r);
    tools.read_only_mode = false;
    printf("[OK] read-only mode guard\n");

    /* 8. bash foreground + background job lifecycle */
    exec_helper(&tools, "bash", "{\"command\":\"echo hello_pr\"}", &r);
    assert(r.ok && strstr(r.output.data, "hello_pr") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "bash", "{\"command\":\"echo bg_alive && sleep 5\",\"background\":true}", &r);
    assert(r.ok && strstr(r.output.data, "job #1") != NULL);
    pr_tool_result_free(&r);
    usleep(120000);
    assert(pr_tools_active_jobs(&tools) == 1);

    exec_helper(&tools, "bash_status", "{\"job_id\":1}", &r);
    assert(r.ok && strstr(r.output.data, "bg_alive") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "bash_stop", "{\"job_id\":1}", &r);
    assert(r.ok);
    pr_tool_result_free(&r);
    assert(pr_tools_active_jobs(&tools) == 0);
    printf("[OK] bash foreground + background job lifecycle\n");

    /* 9. Dynamic workspace memory: index-only prompt, append, load/unload, LRU, delete */
    exec_helper(&tools, "save_memory",
                "{\"name\":\"overview\",\"title\":\"Test Overview\",\"content\":\"Key fact: BETA_DELTA\",\"load\":false}", &r);
    assert(r.ok && tools.memories_dirty);
    assert(tools.n_mounted_memories == 0); /* explicit load=false stays on disk */
    pr_tool_result_free(&r);

    exec_helper(&tools, "save_memory",
                "{\"name\":\"overview\",\"content\":\"Second fact: GAMMA_OMEGA\",\"append\":true,\"load\":false}", &r);
    assert(r.ok && tools.n_mounted_memories == 0);
    pr_tool_result_free(&r);

    exec_helper(&tools, "list_memories", "{}", &r);
    assert(r.ok && strstr(r.output.data, "overview") != NULL && strstr(r.output.data, "[on disk]") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "read_memory", "{\"name\":\"overview.md\"}", &r);
    assert(r.ok && strstr(r.output.data, "BETA_DELTA") != NULL && strstr(r.output.data, "GAMMA_OMEGA") != NULL);
    pr_tool_result_free(&r);

    /* System prompt carries compact 1-line index only (no raw body dump!) */
    PrBuf sysp = {0};
    pr_tools_build_system_prompt(&tools, &sysp);
    assert(sysp.data && strstr(sysp.data, "Saved memories for this workspace") != NULL);
    assert(strstr(sysp.data, "overview: \"Test Overview\"") != NULL);
    assert(strstr(sysp.data, "BETA_DELTA") == NULL);
    pr_buf_free(&sysp);

    /* load_memory / unload_memory + default save_memory (auto-loads!) + LRU sequence + compaction vs reset clear */
    exec_helper(&tools, "load_memory", "{\"name\":\"overview.md\"}", &r);
    assert(r.ok && tools.n_mounted_memories == 1 && tools.memory_mounts_dirty);
    uint64_t seq1 = tools.mounted_memories[0].last_used_seq;
    pr_tool_result_free(&r);

    exec_helper(&tools, "save_memory",
                "{\"name\":\"scratch\",\"title\":\"Scratch\",\"content\":\"Temp map\"}", &r);
    assert(r.ok && tools.n_mounted_memories == 2); /* load defaults to true */
    assert(tools.mounted_memories[1].last_used_seq > seq1);
    pr_tool_result_free(&r);

    /* Simulate KV mount ranges then unload_memory queues KV eviction */
    tools.mounted_memories[0].mounted = true;
    tools.mounted_memories[0].kv_start = 100;
    tools.mounted_memories[0].kv_end = 220;
    tools.mounted_memories[0].tokens = 120;
    exec_helper(&tools, "unload_memory", "{\"name\":\"overview\"}", &r);
    assert(r.ok && tools.n_mounted_memories == 1 && tools.n_pending_unmounts == 1);
    assert(tools.pending_unmount_start[0] == 100 && tools.pending_unmount_end[0] == 220);
    pr_tool_result_free(&r);

    /* Compaction clear preserves desired mounted list; session reset drops it */
    tools.mounted_memories[0].mounted = true;
    pr_tools_clear_memory_mounts(&tools, false);
    assert(tools.n_mounted_memories == 1 && !tools.mounted_memories[0].mounted && tools.memory_mounts_dirty);
    pr_tools_clear_memory_mounts(&tools, true);
    assert(tools.n_mounted_memories == 0);

    /* UI-side delete_memory removes file cleanly */
    assert(pr_tools_delete_memory(&tools, "scratch"));
    exec_helper(&tools, "read_memory", "{\"name\":\"scratch\"}", &r);
    assert(!r.ok);
    pr_tool_result_free(&r);
    printf("[OK] dynamic workspace memory (index-only prompt, append, load/unload, LRU, delete)\n");

    /* 10. Browser approval gate (deny blocks cleanly without launching Chrome) */
    exec_helper(&tools, "google_search", "{\"query\":\"poisson rouge\"}", &r);
    assert(!r.ok && approve_calls == 1 && strstr(r.output.data, "denied") != NULL);
    pr_tool_result_free(&r);
    printf("[OK] browser approval gate blocks unapproved search\n");

    /* 11. run_python sandbox test (reads DATA_DIR, blocks writes to DATA_DIR) */
    exec_helper(&tools, "run_python",
                "{\"code\":\"import os\\nprint('DATA_OK' if os.path.exists('sub/demo.txt') else 'NO')\\n"
                "try:\\n open('sub/should_fail.txt','w').write('x')\\n print('WRITE_ESCAPED')\\n"
                "except Exception as e:\\n print('WRITE_BLOCKED')\\n\"}", &r);
    if (!r.ok || !r.output.data || strstr(r.output.data, "DATA_OK") == NULL || strstr(r.output.data, "WRITE_BLOCKED") == NULL) {
        fprintf(stderr, "run_python failed (ok=%d): %s\n", r.ok, r.output.data ? r.output.data : "(null)");
        return 1;
    }
    printf("[OK] run_python macOS Seatbelt sandbox (DATA_OK + WRITE_BLOCKED)\n");
    pr_tool_result_free(&r);

    /* 11. view_image tool (workspace-scoped PNG/PDF validation + out-of-workspace rejection) */
    {
        char img_p[512];
        snprintf(img_p, sizeof(img_p), "%s/chart.png", tmp_dir);
        FILE *fp = fopen(img_p, "wb");
        assert(fp != NULL);
        fwrite("fake-png", 1, 8, fp);
        fclose(fp);

        PrToolCall vc = {0};
        strncpy(vc.name, "view_image", sizeof(vc.name) - 1);
        pr_buf_puts(&vc.args_json, "{\"path\":\"chart.png\"}");
        pr_tools_execute(&tools, &vc, &r);
        assert(r.ok && r.attach_image_path[0] != '\0' && r.attach_image_page == 0);
        assert(strcmp(r.jump_path, "chart.png") == 0);
        pr_tool_result_free(&r);
        pr_tool_call_free(&vc);

        /* Reject unsupported extension (.txt) and out-of-workspace traversal */
        PrToolCall vb = {0};
        strncpy(vb.name, "view_image", sizeof(vb.name) - 1);
        pr_buf_puts(&vb.args_json, "{\"path\":\"../outside.png\"}");
        pr_tools_execute(&tools, &vb, &r);
        assert(!r.ok && r.attach_image_path[0] == '\0');
        pr_tool_result_free(&r);
        pr_tool_call_free(&vb);
        printf("[OK] view_image tool (workspace scoping + image attachment + traversal guard)\n");
    }

    /* 12. Tool output spill artifacts + read_tool_output(id) + [exit=0] + clean ellipsis */
    {
        /* Generate >8KB output from bash so truncation + spill artifact triggers */
        PrToolCall bc = {0};
        strncpy(bc.name, "bash", sizeof(bc.name) - 1);
        pr_buf_puts(&bc.args_json,
            "{\"command\":\"python3 -c 'for i in range(1, 401): print(f\\\"LINE_{i:04d} some_payload_value_for_spill_test\\\")' && echo FINAL_MARKER_OK\"}");
        pr_tools_execute(&tools, &bc, &r);
        assert(r.ok && r.truncated && r.output_id > 0 && r.raw_bytes > PR_MAX_TOOL_CHARS);
        assert(strstr(r.summary, "...") != NULL && strstr(r.summary, "(exit 0)") != NULL);
        assert(strstr(r.tail_line, "FINAL_MARKER_OK") != NULL);
        assert(strstr(r.output.data, "[TRUNCATED: showing") != NULL);
        assert(strstr(r.output.data, "read_tool_output(id=") != NULL);
        int saved_id = r.output_id;
        pr_tool_result_free(&r);
        pr_tool_call_free(&bc);

        /* Retrieve tail lines via read_tool_output(id=saved_id) */
        PrToolCall rc = {0};
        strncpy(rc.name, "read_tool_output", sizeof(rc.name) - 1);
        pr_buf_printf(&rc.args_json, "{\"id\":%d,\"start_line\":395,\"end_line\":410}", saved_id);
        pr_tools_execute(&tools, &rc, &r);
        assert(r.ok && strstr(r.output.data, "LINE_0400") != NULL);
        assert(strstr(r.output.data, "FINAL_MARKER_OK") != NULL);
        assert(strstr(r.output.data, "[exit=0]") != NULL);
        pr_tool_result_free(&r);
        pr_tool_call_free(&rc);

        /* Verify system prompt includes cwd + epistemic discipline */
        PrBuf sp = {0};
        pr_tools_build_system_prompt(&tools, &sp);
        assert(strstr(sp.data, "cwd: ") != NULL);
        assert(strstr(sp.data, "read_tool_output(id)") != NULL);
        pr_buf_free(&sp);
        printf("[OK] tool output spill + read_tool_output(id) + [exit=0] + clean ellipsis + cwd\n");
    }

    /* 13. Vault registry, [[wiki-link]] backlinks index, and persistent Sessions save/load/fork */
    {
        char app_data[256], vault_dir[256];
        snprintf(app_data,  sizeof(app_data),  "%s/appdata", tmp_dir);
        snprintf(vault_dir, sizeof(vault_dir), "%s/my_vault", tmp_dir);
        setenv("PR_APP_DATA_DIR", app_data, 1);

        PrVaultConfig vcfg;
        pr_vault_config_load(&vcfg);
        assert(vcfg.context_size == 65536u);
        assert(pr_vault_create_new(&vcfg, vault_dir, true));
        assert(vcfg.n_vaults == 1 && strcmp(vcfg.vaults[0].name, "my_vault") == 0);
        vcfg.context_size = 131072u;
        assert(pr_vault_config_save(&vcfg));
        PrVaultConfig vcfg2;
        pr_vault_config_load(&vcfg2);
        assert(vcfg2.context_size == 131072u);

        char n1_abs[512], n1_rel[128], n2_abs[512], n2_rel[128];
        assert(pr_vault_create_note(vault_dir, "ideas/Core Idea",
               "# Core Idea\n\nThis links to [[Home]] and [[Next Step|next]].\n- [ ] Write spec\n",
               n1_abs, sizeof(n1_abs), n1_rel, sizeof(n1_rel)));
        assert(pr_vault_create_note(vault_dir, "Next Step",
               "# Next Step\n\nFollows up on [[Core Idea]].\n",
               n2_abs, sizeof(n2_abs), n2_rel, sizeof(n2_rel)));

        PrVaultIndex vidx;
        pr_vault_index_init(&vidx);
        pr_vault_index_rebuild(&vidx, vault_dir);
        assert(vidx.n_notes == 3);

        char res_rel[256];
        assert(pr_vault_resolve_wikilink(&vidx, "Core Idea", res_rel, sizeof(res_rel)));
        assert(strcmp(res_rel, "ideas/Core Idea.md") == 0);

        PrBacklink bls[8];
        int nbl = pr_vault_get_backlinks(&vidx, "ideas/Core Idea.md", bls, 8);
        assert(nbl == 1 && strcmp(bls[0].source_rel, "Next Step.md") == 0 && bls[0].line == 3);
        pr_vault_index_free(&vidx);

        /* Persistent Sessions round-trip (offline save/load + fork + delete) */
        PrIpc mock_ipc;
        pr_ipc_init(&mock_ipc, NULL, "/tmp/pr_unit_unused.sock", vault_dir);
        mock_ipc.pos = 1420;
        mock_ipc.n_turns = 3;
        mock_ipc.turns[0].role = PR_TURN_USER;
        pr_str_append(&mock_ipc.turns[0].text, "Organize my Core Idea note \\", 28); /* trailing backslash regression! */
        mock_ipc.turns[1].role = PR_TURN_ASSISTANT;
        pr_str_append(&mock_ipc.turns[1].text, "Updated ideas/Core Idea.md with structure.", 42);
        mock_ipc.turns[1].think_toks = 44;
        mock_ipc.turns[2].role = PR_TURN_USER;
        pr_str_append(&mock_ipc.turns[2].text, "Follow-up after trailing backslash", 34);

        PrSessionStore ss;
        pr_sessions_init(&ss, vault_dir);
        pr_sessions_new_thread(&ss, NULL);
        char ckpt_p[512];
        assert(pr_sessions_save_active(&ss, &mock_ipc, ckpt_p, sizeof(ckpt_p)));
        assert(ss.count == 1 && strstr(ss.list[0].title, "Organize my Core Idea") != NULL);

        char saved_id[48];
        snprintf(saved_id, sizeof(saved_id), "%s", ss.active_id);
        char fork_id[48] = {0};
        assert(pr_sessions_fork_active(&ss, &mock_ipc, fork_id, sizeof(fork_id)));
        assert(ss.count == 2 && strcmp(fork_id, saved_id) != 0);

        pr_ipc_reset(&mock_ipc);
        assert(mock_ipc.n_turns == 0);
        assert(pr_sessions_load(&ss, saved_id, &mock_ipc, ckpt_p, sizeof(ckpt_p)));
        assert(mock_ipc.kv_needs_sync && !mock_ipc.base_initialized);
        assert(mock_ipc.n_turns == 3 &&
               strstr(mock_ipc.turns[1].text.data, "Core Idea.md") != NULL &&
               strcmp(mock_ipc.turns[2].text.data, "Follow-up after trailing backslash") == 0);
        assert(pr_sessions_delete(&ss, fork_id) && ss.count == 1);

        pr_ipc_destroy(&mock_ipc);
        setenv("PR_APP_DATA_DIR", test_app_data, 1);
        printf("[OK] vault registry, [[wiki-link]] backlinks index, and persistent sessions (save/load/fork/delete)\n");
    }

    /* 14. Mock local Chrome CDP end-to-end visit_page (regression for pr_web.c /json/list NULL strstr SIGSEGV) */
    {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 8) == 0);
        socklen_t alen = sizeof(addr);
        assert(getsockname(lfd, (struct sockaddr *)&addr, &alen) == 0);
        int port = ntohs(addr.sin_port);

        MockCdp mcdp = { .listen_fd = lfd, .closed_tab = 0, .stop = 0 };
        pthread_t th;
        assert(pthread_create(&th, NULL, mock_cdp_thread, &mcdp) == 0);

        PrWebConfig mcfg = { .port = port, .approve = allow_once_cb };
        PrWeb *mweb = pr_web_create(&mcfg);
        assert(mweb != NULL);
        char werr[256] = {0};
        char *page = pr_web_visit_page(mweb, "https://example.com", werr, sizeof(werr));
        assert(page != NULL && strstr(page, "Hello CDP") != NULL);
        assert(mcdp.closed_tab == 1);
        free(page);
        pr_web_destroy(mweb);

        mcdp.stop = 1;
        pthread_join(th, NULL);
        close(lfd);
        printf("[OK] Chrome CDP visit_page E2E + /json/list pretty-JSON page count + tab close\n");
    }

    /* 15. Large dense Markdown file (ChatGPT transcript style): lossless read_file + more() cursor + giant single line */
    {
        char big_p[512];
        snprintf(big_p, sizeof(big_p), "%s/chatgpt_long.md", tmp_dir);
        FILE *bf = fopen(big_p, "wb");
        assert(bf != NULL);
        for (int ln = 1; ln <= 80; ln++) {
            fprintf(bf, "Paragraph %02d: ", ln);
            for (int k = 0; k < 50; k++) fprintf(bf, "dense prose token ");
            fprintf(bf, "END_LINE_%02d\n", ln);
        }
        /* Line 81: single unwrapped 15 KB paragraph */
        fprintf(bf, "GIANT_LINE_START ");
        for (int k = 0; k < 1000; k++) fprintf(bf, "unwrapped text ");
        fprintf(bf, "GIANT_LINE_END\n");
        fclose(bf);

        exec_helper(&tools, "read_file", "{\"path\":\"chatgpt_long.md\"}", &r);
        assert(r.ok && !r.truncated);
        int next_ln = tools.last_read_next_line;
        /* Leaner 6 KB default peek stops well before line 80 without dropping lines */
        assert(next_ln > 1 && next_ln < 25);
        char expect_last[64];
        snprintf(expect_last, sizeof(expect_last), "END_LINE_%02d", next_ln - 1);
        assert(strstr(r.output.data, expect_last) != NULL);
        assert(strstr(r.output.data, "file_map(") != NULL);
        pr_tool_result_free(&r);

        /* more() MUST resume at exact next_ln (zero skipped lines!) */
        exec_helper(&tools, "more", "{}", &r);
        assert(r.ok && !r.truncated);
        char expect_first[64];
        snprintf(expect_first, sizeof(expect_first), "Paragraph %02d:", next_ln);
        assert(strstr(r.output.data, expect_first) != NULL);
        pr_tool_result_free(&r);

        /* Reading the 15 KB single-line paragraph uses byte-offset mid-line pagination + more() */
        exec_helper(&tools, "read_file", "{\"path\":\"chatgpt_long.md\",\"start_line\":81,\"end_line\":81}", &r);
        assert(r.ok && strstr(r.output.data, "GIANT_LINE_START") != NULL);
        assert(strstr(r.output.data, "Line 81 continues at byte") != NULL);
        assert(tools.last_read_mid_line && tools.last_read_next_line == 81);
        pr_tool_result_free(&r);

        exec_helper(&tools, "more", "{}", &r);
        assert(r.ok && strstr(r.output.data, "81 (cont)") != NULL);
        assert(strstr(r.output.data, "GIANT_LINE_END") != NULL);
        pr_tool_result_free(&r);

        /* Single-file smart grep: regex alternation, context lines, start_line/end_line, and Match Density Map */
        exec_helper(&tools, "grep",
                    "{\"pattern\":\"Paragraph\",\"path\":\"chatgpt_long.md\",\"max_results\":10,\"context\":1}", &r);
        assert(r.ok && strstr(r.output.data, "Showing 10 of 80 total matches") != NULL);
        assert(strstr(r.output.data, "Remaining 70 hits by range:") != NULL);
        pr_tool_result_free(&r);

        exec_helper(&tools, "grep",
                    "{\"pattern\":\"END_LINE_75|GIANT_LINE_START\",\"path\":\"chatgpt_long.md\",\"start_line\":60,\"end_line\":81}", &r);
        assert(r.ok && strstr(r.output.data, "END_LINE_75") != NULL && strstr(r.output.data, "GIANT_LINE_START") != NULL);
        assert(strstr(r.output.data, "END_LINE_05") == NULL);
        pr_tool_result_free(&r);
        printf("[OK] large dense file read_file + byte-offset mid-line more() + smart grep density map\n");
    }

    /* 16. Universal file_map across Markdown/transcript, C code, CSV, and JSON */
    {
        exec_helper(&tools, "file_map", "{\"path\":\"chatgpt_long.md\"}", &r);
        assert(r.ok && strstr(r.output.data, "type=document") != NULL);
        assert(strstr(r.output.data, "Landmarks across") != NULL);
        pr_tool_result_free(&r);

        exec_helper(&tools, "write_file",
                    "{\"path\":\"sub/sample.c\",\"content\":\"/* --- Core Types --- */\\n"
                    "typedef struct { int x; } Widget;\\n\\n"
                    "static int compute_sum(int a, int b) {\\n    return a + b;\\n}\\n\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);

        exec_helper(&tools, "file_map", "{\"path\":\"sub/sample.c\"}", &r);
        assert(r.ok && strstr(r.output.data, "type=code") != NULL);
        assert(strstr(r.output.data, "Widget") != NULL && strstr(r.output.data, "compute_sum") != NULL);
        pr_tool_result_free(&r);

        char csv_p[512];
        snprintf(csv_p, sizeof(csv_p), "%s/sub/metrics.csv", tmp_dir);
        FILE *cf = fopen(csv_p, "wb");
        assert(cf != NULL);
        fprintf(cf, "id,region,mw_capacity\n");
        for (int i = 1; i <= 30; i++) fprintf(cf, "%d,eu-west-%d,%d\n", i, i % 4, i * 100);
        fclose(cf);

        exec_helper(&tools, "file_map", "{\"path\":\"sub/metrics.csv\"}", &r);
        assert(r.ok && strstr(r.output.data, "type=table") != NULL);
        assert(strstr(r.output.data, "Header (L1): id,region,mw_capacity") != NULL);
        assert(strstr(r.output.data, "L31:") != NULL || strstr(r.output.data, "L30:") != NULL);
        pr_tool_result_free(&r);

        exec_helper(&tools, "write_file",
                    "{\"path\":\"sub/config.json\",\"content\":\"{\\n  \\\"model\\\": \\\"nano\\\",\\n  \\\"max_seq\\\": 32768\\n}\\n\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);

        exec_helper(&tools, "file_map", "{\"path\":\"sub/config.json\"}", &r);
        assert(r.ok && strstr(r.output.data, "type=structured") != NULL);
        assert(strstr(r.output.data, "\"model\"") != NULL && strstr(r.output.data, "\"max_seq\"") != NULL);
        pr_tool_result_free(&r);
        printf("[OK] universal file_map (document/code/CSV/JSON)\n");
    }

    /* 17. Concurrent-edit mtime guard + pre-compaction transcript spill via read_tool_output */
    {
        /* Nano reads sub/demo.txt, then user modifies it on disk concurrently */
        exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
        assert(r.ok && strstr(r.output.data, "BETA_DELTA") != NULL);
        pr_tool_result_free(&r);

        char demo_p[512];
        snprintf(demo_p, sizeof(demo_p), "%s/sub/demo.txt", tmp_dir);
        FILE *df = fopen(demo_p, "ab");
        assert(df != NULL);
        fprintf(df, "USER_CONCURRENT_EDIT\n");
        fclose(df);

        /* edit_file MUST reject stale edit and leave user's concurrent edit untouched */
        exec_helper(&tools, "edit_file",
                    "{\"path\":\"sub/demo.txt\",\"old\":\"BETA_DELTA\",\"new\":\"STALE_OVERWRITE\"}", &r);
        assert(!r.ok && strstr(r.output.data, "modified on disk") != NULL);
        pr_tool_result_free(&r);

        /* Re-reading refreshes the mtime stamp; consecutive edits by Nano both succeed */
        exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
        assert(r.ok && strstr(r.output.data, "USER_CONCURRENT_EDIT") != NULL);
        pr_tool_result_free(&r);

        exec_helper(&tools, "edit_file",
                    "{\"path\":\"sub/demo.txt\",\"old\":\"BETA_DELTA\",\"new\":\"FRESH_EDIT_1\"}", &r);
        assert(r.ok && strstr(r.output.data, "+ FRESH_EDIT_1") != NULL);
        pr_tool_result_free(&r);

        exec_helper(&tools, "edit_file",
                    "{\"path\":\"sub/demo.txt\",\"old\":\"FRESH_EDIT_1\",\"new\":\"FRESH_EDIT_2\"}", &r);
        assert(r.ok && strstr(r.output.data, "+ FRESH_EDIT_2") != NULL);
        pr_tool_result_free(&r);

        /* Pre-compaction transcript spill works even in read-only mode via read_tool_output(id) */
        const char *xscript = "## Turn 1 [User]\nRemember decision XYZ-42.\n\n## Turn 2 [Assistant]\nNoted XYZ-42.\n";
        int tid = pr_tools_save_spill(&tools, xscript, strlen(xscript));
        assert(tid > 0);
        tools.read_only_mode = true;
        char rargs[128];
        snprintf(rargs, sizeof(rargs), "{\"id\":%d,\"start_line\":1,\"end_line\":20}", tid);
        exec_helper(&tools, "read_tool_output", rargs, &r);
        assert(r.ok && strstr(r.output.data, "XYZ-42") != NULL);
        pr_tool_result_free(&r);
        tools.read_only_mode = false;
        printf("[OK] concurrent-edit mtime guard + pre-compaction transcript spill (read-only safe)\n");
    }

    /* 18. Durable App Data notes/kv dirs, Vault Markdown map, and pin_file/unpin_file persistence */
    {
        /* Durable notes & kv live under PR_APP_DATA_DIR; ephemeral Seatbelt scratch stays in /tmp */
        assert(strstr(tools.memories_dir, test_app_data) != NULL);
        assert(strstr(tools.kv_dir, test_app_data) != NULL);
        assert(strstr(tools.scratch_dir, "/tmp/pr_research/") != NULL);

        /* Pin sub/demo.txt via tool -> persisted in pins.json & shown in system prompt manifest */
        exec_helper(&tools, "pin_file", "{\"path\":\"sub/demo.txt\"}", &r);
        assert(r.ok && tools.n_pins == 1 && pr_tools_find_pin(&tools, "sub/demo.txt") == 0);
        pr_tool_result_free(&r);

        /* Oversized file (>96 KB) rejected cleanly with file_map hint */
        char huge_p[512];
        snprintf(huge_p, sizeof(huge_p), "%s/huge_ref.md", tmp_dir);
        FILE *hf = fopen(huge_p, "wb");
        assert(hf != NULL);
        for (int k = 0; k < 12000; k++) fprintf(hf, "0123456789\n");
        fclose(hf);
        exec_helper(&tools, "pin_file", "{\"path\":\"huge_ref.md\"}", &r);
        assert(!r.ok && strstr(r.output.data, "file_map(") != NULL);
        pr_tool_result_free(&r);

        /* System prompt includes Vault Markdown map AND plain pinned manifest (zero cartridge jargon!) */
        PrBuf sp = {0};
        pr_tools_build_system_prompt(&tools, &sp);
        assert(strstr(sp.data, "Vault Markdown notes") != NULL);
        assert(strstr(sp.data, "chatgpt_long.md") != NULL);
        assert(strstr(sp.data, "Pinned reference files loaded in memory: sub/demo.txt") != NULL);
        assert(strstr(sp.data, "cartridge") == NULL);
        pr_buf_free(&sp);

        /* Fresh PrTools instance reloads pins.json durably */
        PrTools tools2;
        pr_tools_init(&tools2, tmp_dir, false);
        assert(tools2.n_pins == 1 && strcmp(tools2.pins[0].rel_path, "sub/demo.txt") == 0);
        pr_tools_destroy(&tools2);

        exec_helper(&tools, "unpin_file", "{\"path\":\"sub/demo.txt\"}", &r);
        assert(r.ok && tools.n_pins == 0);
        pr_tool_result_free(&r);
        printf("[OK] durable AppData notes/kv + Vault Markdown map + pin_file/unpin_file persistence\n");
    }

    /* 19. Vault folder creation, rename, drag-move into subfolder & back to root, and safety guards */
    {
        char f_abs[512], f_rel[256], n_abs[512], n_rel[256], moved_rel[256], err[128];
        assert(pr_vault_create_folder(tmp_dir, "projects/alpha", f_abs, sizeof(f_abs), f_rel, sizeof(f_rel)));
        assert(strcmp(f_rel, "projects/alpha") == 0);
        assert(pr_vault_create_note(tmp_dir, "LooseIdea", "# Loose\n", n_abs, sizeof(n_abs), n_rel, sizeof(n_rel)));
        assert(strcmp(n_rel, "LooseIdea.md") == 0);

        /* Move note into projects/alpha */
        assert(pr_vault_move_into_dir(tmp_dir, "LooseIdea.md", "projects/alpha", moved_rel, sizeof(moved_rel), err, sizeof(err)));
        assert(strcmp(moved_rel, "projects/alpha/LooseIdea.md") == 0);

        /* Rename inside folder */
        assert(pr_vault_move_path(tmp_dir, "projects/alpha/LooseIdea.md", "projects/alpha/Refined.md", err, sizeof(err)));
        char check_p[512];
        snprintf(check_p, sizeof(check_p), "%s/projects/alpha/Refined.md", tmp_dir);
        assert(access(check_p, F_OK) == 0);

        /* Move back to vault root */
        assert(pr_vault_move_into_dir(tmp_dir, "projects/alpha/Refined.md", "", moved_rel, sizeof(moved_rel), err, sizeof(err)));
        assert(strcmp(moved_rel, "Refined.md") == 0);

        /* Safety guards: reject moving folder into itself, path traversal, and overwriting existing file */
        assert(!pr_vault_move_path(tmp_dir, "projects", "projects/alpha/projects", err, sizeof(err)));
        assert(!pr_vault_move_path(tmp_dir, "Refined.md", "../escape.md", err, sizeof(err)));
        assert(!pr_vault_move_path(tmp_dir, "Refined.md", "chatgpt_long.md", err, sizeof(err)));
        printf("[OK] vault folder creation, rename, move-into-dir, and safety guards\n");
    }

    pr_tools_destroy(&tools);
    pr_web_destroy(web);

    /* Cleanup temp dirs */
    char rm_cmd[900];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s' '%s'", tmp_dir, tools.scratch_dir);
    (void)system(rm_cmd);
    unsetenv("PR_APP_DATA_DIR");

    printf("[PASS] all app tool, parser, notes, bg-job, and browser-gate tests passed!\n");
    return 0;
}
