#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "pr_fs.h"
#include "pr_tools.h"
#include "pr_vault.h"
#include "pr_sessions.h"

/* Minimal platform stubs for linking pr_ipc.o in unit tests */
void   pr_plat_wakeup(PrPlatform *p) { (void)p; }
bool   pr_plat_trash_file(const char *path) { return unlink(path) == 0; }
char  *pr_plat_pdf_text(const char *path, size_t *len) { (void)path; (void)len; return NULL; }
double pr_plat_time_sec(void) { return 0.0; }

static void set_turns(PrIpc *ipc, int n) {
    bool ok = pr_turns_reserve(&ipc->turns, &ipc->cap_turns, n);
    assert(ok);
    ipc->n_turns = n;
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

typedef struct {
    int  listen_fd;
    char sess_ckpt_path[512];
    int  saw_kv_evict;
    int  saw_session_ckpt;
    int  saw_restore_fail;
    int  saw_utf8_repl;
    int  saw_raw_latin1;
    int  saw_empty_tool_append;
    int  saw_gen_calls;
    int  saw_append_calls;
    int  saw_turn1_replayed;
    int  saw_oversized_replayed;
    int  saw_oldest_tok_appended;
    int  saw_newest_tok_appended;
    int  saw_old_pair_appended;
    int  saw_big_tok_appended;
    bool mode_compact_rollback_fail;
    bool mode_utf8_and_tok_fail;
    bool mode_midturn_compact_lost;
    bool mode_gen_reason_error;
    bool mode_overflow_and_img_fail;
    bool mode_replay_skip_oversized;
    bool mode_replay_newest_first;
    bool mode_flush_pending_fail;
} MockRestoreFailCtx;

static void mock_write_all(int fd, const char *s) {
    size_t n = strlen(s), off = 0;
    while (off < n) {
        ssize_t w = write(fd, s + off, n - off);
        if (w <= 0) break;
        off += (size_t)w;
    }
}

static void *mock_restore_fail_server(void *arg) {
    MockRestoreFailCtx *ctx = (MockRestoreFailCtx *)arg;
    int cfd = accept(ctx->listen_fd, NULL, NULL);
    if (cfd < 0) return NULL;

    FILE *rf = fdopen(cfd, "r");
    if (!rf) { close(cfd); return NULL; }
    char line[8192];
    uint32_t pos = 15000;
    while (fgets(line, sizeof(line), rf)) {
        if (strstr(line, "\"op\":\"status\"")) {
            uint32_t mseq = ctx->mode_replay_newest_first ? 1200u
                          : (ctx->mode_replay_skip_oversized ? 8192u : 65536u);
            char resp[256];
            snprintf(resp, sizeof(resp), "{\"ev\":\"status\",\"pos\":%u,\"max_seq\":%u,\"phys_mib\":100.0,\"pressure\":1}\n", pos, mseq);
            mock_write_all(cfd, resp);
        } else if (strstr(line, "\"op\":\"tokenize\"")) {
            if (ctx->mode_replay_newest_first) {
                int tid = 3001;
                int cnt = 3;
                if (strstr(line, "OLD_TURN_USER")) { tid = 1001; cnt = 20; }
                else if (strstr(line, "OLD_TURN_ASST")) { tid = 1002; cnt = 20; }
                else if (strstr(line, "NEW_TURN_USER")) { tid = 2001; cnt = 20; }
                else if (strstr(line, "NEW_TURN_ASST")) { tid = 2002; cnt = 20; }
                else if (strstr(line, "BIG_TURN_USER")) { tid = 4001; cnt = 60; }
                else if (strstr(line, "BIG_TURN_ASST")) { tid = 4002; cnt = 20; }
                char resp[512];
                size_t off = (size_t)snprintf(resp, sizeof(resp), "{\"ev\":\"ok\",\"op\":\"tokenize\",\"ids\":[");
                for (int k = 0; k < cnt; k++) {
                    off += (size_t)snprintf(resp + off, sizeof(resp) - off, "%s%d", k ? "," : "", tid);
                }
                snprintf(resp + off, sizeof(resp) - off, "]}\n");
                mock_write_all(cfd, resp);
            } else if (ctx->mode_replay_skip_oversized) {
                if (strstr(line, "KEEP_TURN_ONE_MARKER")) ctx->saw_turn1_replayed++;
                if (strstr(line, "OVERSIZED_PAYLOAD_MARKER")) ctx->saw_oversized_replayed++;
                mock_write_all(cfd, "{\"ev\":\"ok\",\"op\":\"tokenize\",\"ids\":[10,11,12]}\n");
            } else if (ctx->mode_utf8_and_tok_fail) {
                if (strstr(line, "\xEF\xBF\xBD")) ctx->saw_utf8_repl++;
                if (strchr(line, (char)0xE9) != NULL) ctx->saw_raw_latin1++;
                if (strstr(line, "Caf")) {
                    /* Simulate tokenize_failed on tool result to ensure app stops instead of sending empty [TOOL_RESULTS] */
                    mock_write_all(cfd, "{\"ev\":\"err\",\"msg\":\"tokenize_failed\"}\n");
                } else {
                    mock_write_all(cfd, "{\"ev\":\"ok\",\"op\":\"tokenize\",\"ids\":[10,11,12]}\n");
                }
            } else {
                mock_write_all(cfd, "{\"ev\":\"ok\",\"op\":\"tokenize\",\"ids\":[10,11,12]}\n");
            }
        } else if (strstr(line, "\"op\":\"append_image\"")) {
            if (ctx->mode_overflow_and_img_fail) {
                mock_write_all(cfd, "{\"ev\":\"err\",\"msg\":\"prefill_image_failed\"}\n");
            } else {
                mock_write_all(cfd, "{\"ev\":\"ok\",\"op\":\"append_image\",\"added\":10,\"img_w\":56,\"img_h\":56,\"encode_ms\":1.0,\"pos\":130}\n");
            }
        } else if (strstr(line, "\"op\":\"append\"")) {
            ctx->saw_append_calls++;
            if (ctx->mode_overflow_and_img_fail && ctx->saw_append_calls == 1) {
                mock_write_all(cfd, "{\"ev\":\"err\",\"msg\":\"context_overflow\"}\n");
                continue;
            }
            if (ctx->mode_utf8_and_tok_fail && strstr(line, "[11,12]")) {
                ctx->saw_empty_tool_append++;
            }
            if (ctx->mode_replay_newest_first) {
                if (strstr(line, "1001") || strstr(line, "1002")) ctx->saw_oldest_tok_appended++;
                if (strstr(line, "2001") && strstr(line, "2002")) ctx->saw_newest_tok_appended++;
                if (strstr(line, "1001") && strstr(line, "1002")) ctx->saw_old_pair_appended++;
                if (strstr(line, "4001") || strstr(line, "4002")) ctx->saw_big_tok_appended++;
            }
            if (strstr(line, "\"reset\":true")) pos = 120;
            else pos += 30;
            char resp[160];
            snprintf(resp, sizeof(resp), "{\"ev\":\"ok\",\"op\":\"append\",\"added\":30,\"pos\":%u,\"ms\":1.0}\n", pos);
            mock_write_all(cfd, resp);
        } else if (strstr(line, "\"op\":\"generate\"")) {
            ctx->saw_gen_calls++;
            if (ctx->mode_compact_rollback_fail) {
                /* Return empty content so perform_compaction aborts and tries to rollback via restore */
                pos += 5;
                char resp[256];
                snprintf(resp, sizeof(resp),
                         "{\"ev\":\"done\",\"reason\":\"eos\",\"pos\":%u,\"generated\":5,\"think_toks\":0,\"think_gc_evicted\":0,\"tok_s\":20.0,\"hits\":10,\"misses\":0,\"spec_proposed\":0,\"spec_accepted\":0,\"phys_mib\":100.0,\"pressure\":1}\n",
                         pos);
                mock_write_all(cfd, resp);
            } else if (ctx->mode_midturn_compact_lost) {
                if (ctx->saw_gen_calls == 1) {
                    /* Step 0: emit a tool call, and fill the context so far that there is no room for a notice: compaction right away */
                    mock_write_all(cfd,
                        "{\"ev\":\"tok\",\"id\":9,\"cls\":\"tool\",\"s\":\"[TOOL_CALLS]list_dir[ARGS]{\\\"path\\\":\\\".\\\"}\"}\n");
                    pos = 62500;
                    char resp[256];
                    snprintf(resp, sizeof(resp),
                             "{\"ev\":\"done\",\"reason\":\"eos\",\"pos\":%u,\"generated\":10,\"think_toks\":0,\"think_gc_evicted\":0,\"tok_s\":20.0,\"hits\":10,\"misses\":0,\"spec_proposed\":0,\"spec_accepted\":0,\"phys_mib\":100.0,\"pressure\":1}\n",
                             pos);
                    mock_write_all(cfd, resp);
                } else {
                    /* Step 1 compaction summary call: return empty so compaction aborts & rollback restore fails! */
                    pos += 5;
                    char resp[256];
                    snprintf(resp, sizeof(resp),
                             "{\"ev\":\"done\",\"reason\":\"eos\",\"pos\":%u,\"generated\":5,\"think_toks\":0,\"think_gc_evicted\":0,\"tok_s\":20.0,\"hits\":10,\"misses\":0,\"spec_proposed\":0,\"spec_accepted\":0,\"phys_mib\":100.0,\"pressure\":1}\n",
                             pos);
                    mock_write_all(cfd, resp);
                }
            } else if (ctx->mode_gen_reason_error) {
                /* Engine hits disk/GPU error mid-generation and emits done with reason:"error" */
                mock_write_all(cfd, "{\"ev\":\"tok\",\"id\":9,\"cls\":\"content\",\"s\":\"partial \"}\n");
                pos = 0;
                mock_write_all(cfd,
                    "{\"ev\":\"done\",\"reason\":\"error\",\"pos\":0,\"generated\":1,\"think_toks\":0,\"think_gc_evicted\":0,\"tok_s\":10.0,\"hits\":1,\"misses\":0,\"spec_proposed\":0,\"spec_accepted\":0,\"phys_mib\":100.0,\"pressure\":1}\n");
            } else if (ctx->mode_replay_skip_oversized || ctx->mode_replay_newest_first) {
                mock_write_all(cfd, "{\"ev\":\"tok\",\"id\":9,\"cls\":\"content\",\"s\":\"ok\"}\n");
                /* Leftover bytes of a cut-off character: no id, so not a token */
                mock_write_all(cfd, "{\"ev\":\"tok\",\"cls\":\"content\",\"s\":\"\xEF\xBF\xBD\"}\n");
                pos += 2;
                mock_write_all(cfd,
                    "{\"ev\":\"done\",\"reason\":\"eos\",\"pos\":200,\"generated\":2,\"think_toks\":0,\"think_gc_evicted\":0,\"tok_s\":20.0,\"hits\":10,\"misses\":0,\"spec_proposed\":0,\"spec_accepted\":0,\"phys_mib\":100.0,\"pressure\":1}\n");
            } else if (ctx->mode_utf8_and_tok_fail) {
                mock_write_all(cfd,
                    "{\"ev\":\"tok\",\"id\":9,\"cls\":\"tool\",\"s\":\"[TOOL_CALLS]read_file[ARGS]{\\\"path\\\":\\\"latin1.txt\\\"}\"}\n");
                pos += 10;
                char resp[256];
                snprintf(resp, sizeof(resp),
                         "{\"ev\":\"done\",\"reason\":\"eos\",\"pos\":%u,\"generated\":10,\"think_toks\":0,\"think_gc_evicted\":0,\"tok_s\":20.0,\"hits\":10,\"misses\":0,\"spec_proposed\":0,\"spec_accepted\":0,\"phys_mib\":100.0,\"pressure\":1}\n",
                         pos);
                mock_write_all(cfd, resp);
            } else {
                char resp[160];
                snprintf(resp, sizeof(resp), "{\"ev\":\"done\",\"reason\":\"eos\",\"pos\":%u,\"generated\":1}\n", ++pos);
                mock_write_all(cfd, resp);
            }
        } else if (strstr(line, "\"op\":\"checkpoint\"")) {
            if (ctx->mode_flush_pending_fail) {
                mock_write_all(cfd, "{\"ev\":\"err\",\"msg\":\"flush_pending_failed\"}\n");
                continue;
            }
            if (ctx->sess_ckpt_path[0] && strstr(line, ctx->sess_ckpt_path)) {
                ctx->saw_session_ckpt++;
            }
            char resp[160];
            snprintf(resp, sizeof(resp), "{\"ev\":\"ok\",\"op\":\"checkpoint\",\"pos\":%u}\n", pos);
            mock_write_all(cfd, resp);
        } else if (strstr(line, "\"op\":\"restore\"")) {
            ctx->saw_restore_fail++;
            mock_write_all(cfd, "{\"ev\":\"err\",\"msg\":\"simulated_restore_fail\"}\n");
        } else if (strstr(line, "\"op\":\"kv_evict\"")) {
            ctx->saw_kv_evict++;
            mock_write_all(cfd, "{\"ev\":\"ok\",\"op\":\"kv_evict\",\"evicted\":10,\"pos\":110}\n");
        }
    }
    fclose(rf);
    return NULL;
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
    pr_finish_tool_calls(calls, nc, true);
    assert(!calls[0].complete && !calls[0].bad_args); /* cut off by the length limit */
    pr_finish_tool_calls(calls, nc, false);
    assert(!calls[0].complete && calls[0].bad_args);
    pr_tool_call_free(&calls[0]);

    /* A call without arguments, the way Nano wrote it, is complete once the reply has ended */
    nc = pr_parse_tool_calls("[TOOL_CALLS]more()[TOOL_CALLS]list_memories", calls, 4);
    assert(nc == 2 && strcmp(calls[0].name, "more") == 0 && !calls[0].complete);
    pr_finish_tool_calls(calls, nc, true);
    assert(calls[0].complete && strcmp(calls[0].args_json.data, "{}") == 0 && !calls[1].complete);
    pr_finish_tool_calls(calls, nc, false);
    assert(calls[1].complete);
    for (int i = 0; i < nc; i++) pr_tool_call_free(&calls[i]);
    printf("[OK] Mistral v15 [TOOL_CALLS] parser (parallel + streaming partial)\n");

    /* 3. Create isolated temp workspace + isolated PR_APP_DATA_DIR */
    char tmp_dir[] = "/tmp/pr_tools_test_XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);
    char test_app_data[320];
    snprintf(test_app_data, sizeof(test_app_data), "%s/pr_appdata", tmp_dir);
    setenv("PR_APP_DATA_DIR", test_app_data, 1);

    PrTools tools;
    pr_tools_init(&tools, tmp_dir, false);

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
    assert(r.ok && strstr(r.output.data, "== sub/demo.txt L") != NULL && strstr(r.output.data, "\nL3: ") != NULL);
    pr_tool_result_free(&r);
    printf("[OK] write_file, list_dir, grep\n");

    /* 5. read_file of a part; more is not for the next lines */
    exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\",\"start_line\":1,\"end_line\":2}", &r);
    assert(r.ok && strstr(r.output.data, "alpha") != NULL && strstr(r.output.data, "beta") != NULL);
    assert(strstr(r.output.data, "gamma") == NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "more", "{}", &r);
    assert(!r.ok && strstr(r.output.data, "start_line") != NULL);
    pr_tool_result_free(&r);

    /* A file counts as read only if Nano got the result */
    PrToolCall unseen = { .name = "read_file", .complete = true };
    pr_buf_puts(&unseen.args_json, "{\"path\":\"sub/demo.txt\"}");
    pr_tools_result_not_shown(&tools, &unseen);
    pr_tool_call_free(&unseen);
    exec_helper(&tools, "edit_file", "{\"path\":\"sub/demo.txt\",\"old\":\"beta\",\"new\":\"BETA\"}", &r);
    assert(!r.ok);
    pr_tool_result_free(&r);
    exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
    assert(r.ok);
    pr_tool_result_free(&r);
    printf("[OK] read_file of a part, and a result Nano did not get\n");

    /* 6. edit_file: ambiguous rejected, exact unique succeeds, [upto] span anchor succeeds */
    exec_helper(&tools, "edit_file",
                "{\"path\":\"sub/demo.txt\",\"old\":\"alpha\",\"new\":\"ALPHA\"}", &r);
    assert(!r.ok && strstr(r.output.data, "multiple") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "edit_file",
                "{\"path\":\"sub/demo.txt\",\"old\":\"beta\\n[upto]\\ndelta\",\"new\":\"BETA_DELTA\"}", &r);
    assert(r.ok && r.is_diff && strstr(r.output.data, "+ BETA_DELTA") != NULL);
    assert(strstr(r.output.data, "- delta\n+ BETA_DELTA\n") && !strstr(r.output.data, "(more")); /* all of it is shown */
    assert(strstr(r.output.data, "[Line shift: lines after L4 moved by -2") != NULL);
    assert(strstr(r.output.data, "[Post-edit context sub/demo.txt") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
    assert(r.ok && strstr(r.output.data, "BETA_DELTA") != NULL && strstr(r.output.data, "gamma") == NULL);
    pr_tool_result_free(&r);
    exec_helper(&tools, "write_file", "{\"path\":\"long_diff.txt\",\"content\":\"ONE\"}", &r);
    assert(r.ok);
    pr_tool_result_free(&r);
    PrBuf long_edit = {0}; /* 41 lines: one more than a diff shows */
    pr_buf_puts(&long_edit, "{\"path\":\"long_diff.txt\",\"old\":\"ONE\",\"new\":\"");
    for (int k = 1; k <= 41; k++) pr_buf_printf(&long_edit, "%sN%d", k > 1 ? "\\n" : "", k);
    pr_buf_puts(&long_edit, "\"}");
    exec_helper(&tools, "edit_file", long_edit.data, &r);
    assert(r.ok && strstr(r.output.data, "- ONE\n+ N1\n") && strstr(r.output.data, "+ N40\n+ ... (more added lines)\n"));
    pr_tool_result_free(&r);
    pr_buf_free(&long_edit);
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

    /* Long output of a background job: says what is left out and where all of it is */
    exec_helper(&tools, "bash", "{\"command\":\"seq 1 5000; echo the_end\",\"background\":true}", &r);
    assert(r.ok);
    pr_tool_result_free(&r);
    usleep(200000);
    exec_helper(&tools, "bash_status", "{\"job_id\":2}", &r);
    assert(r.ok && strstr(r.output.data, "the_end") && strstr(r.output.data, "bytes before this are in ") &&
           strstr(r.output.data, "bg_job_2.log"));
    pr_tool_result_free(&r);
    printf("[OK] bash foreground + background job lifecycle\n");

    /* 9. Dynamic workspace memory: index-only prompt, append, no duplicate H1, load/unload, delete */
    exec_helper(&tools, "save_memory",
                "{\"name\":\"overview\",\"title\":\"Test Overview\",\"content\":\"Key fact: BETA_DELTA\",\"load\":false}", &r);
    assert(r.ok && tools.memories_dirty);
    assert(tools.n_loaded_memories == 0); /* explicit load=false stays on disk */
    pr_tool_result_free(&r);

    exec_helper(&tools, "save_memory",
                "{\"name\":\"overview\",\"content\":\"Second fact: GAMMA_OMEGA\",\"append\":true,\"load\":false}", &r);
    assert(r.ok && tools.n_loaded_memories == 0);
    pr_tool_result_free(&r);

    /* Content starting with '# ' must NOT get a duplicate '# slug' prepended */
    exec_helper(&tools, "save_memory",
                "{\"name\":\"dedup-hdr\",\"content\":\"# Custom Heading\\n\\nSubstantive body\",\"load\":false}", &r);
    assert(r.ok);
    pr_tool_result_free(&r);
    {
        char mp[640];
        snprintf(mp, sizeof(mp), "%s/dedup-hdr.md", tools.memories_dir);
        FILE *mf = fopen(mp, "rb");
        assert(mf != NULL);
        char mbuf[256] = {0};
        size_t mr = fread(mbuf, 1, sizeof(mbuf) - 1, mf);
        fclose(mf);
        assert(mr > 0 && strncmp(mbuf, "# Custom Heading\n", 17) == 0);
        assert(strstr(mbuf, "# dedup-hdr") == NULL);
        assert(pr_tools_delete_memory(&tools, "dedup-hdr"));
    }

    exec_helper(&tools, "list_memories", "{}", &r);
    assert(r.ok && strstr(r.output.data, "overview") != NULL && strstr(r.output.data, "[not loaded]") != NULL);
    pr_tool_result_free(&r);

    /* Trying read_file / file_map on a saved memory redirects clearly to load_memory */
    exec_helper(&tools, "read_file", "{\"path\":\"overview.md\"}", &r);
    assert(!r.ok && strstr(r.output.data, "load_memory('overview')") != NULL);
    pr_tool_result_free(&r);
    exec_helper(&tools, "file_map", "{\"path\":\"notes/overview.md\"}", &r);
    assert(!r.ok && strstr(r.output.data, "load_memory('overview')") != NULL);
    pr_tool_result_free(&r);

    /* The memory list has one line per memory with title + 1-line preview (no full body dump!) */
    PrBuf sysp = {0};
    pr_tools_build_memory_list(&tools, &sysp);
    assert(sysp.data && strstr(sysp.data, "Saved memories for this workspace") != NULL);
    assert(strstr(sysp.data, "overview: \"Test Overview\" — Key fact: BETA_DELTA") != NULL);
    assert(strstr(sysp.data, "GAMMA_OMEGA") == NULL);
    pr_buf_free(&sysp);

    /* When tools are disabled, hide the tool instructions */
    pr_tools_build_system_prompt(&tools, false, &sysp);
    assert(strstr(sysp.data, "save_memory") == NULL);
    assert(strstr(sysp.data, "file_map") == NULL && strstr(sysp.data, "read_tool_output") == NULL);
    assert(strstr(sysp.data, "Your tools are switched off") != NULL);
    pr_buf_free(&sysp);

    /* Compaction [MEMORY: slug | Title] ... [/MEMORY] extraction (complete succeeds, truncated ignored) */
    {
        char trunc_sum[256] = "1. Goal\n2. Evidence\n3. Next\n\n[MEMORY: bad-trunc | Truncated]\n- incomplete";
        size_t tlen = strlen(trunc_sum);
        char slug_out[96] = {0};
        assert(!pr_tools_extract_compaction_memory(&tools, trunc_sum, &tlen, slug_out, sizeof(slug_out)));
        assert(slug_out[0] == '\0');

        char ok_sum[512] =
            "1. Goal: organize folder\n2. Verified 4 categories\n3. Move archives\n\n"
            "[MEMORY: folder-rules | Folder Cleanup Rules]\n"
            "Summary: target dirs, duplicate policy, archive naming\n"
            "- Keep originals in Archive/\n"
            "[/MEMORY]\n";
        size_t olen = strlen(ok_sum);
        assert(pr_tools_extract_compaction_memory(&tools, ok_sum, &olen, slug_out, sizeof(slug_out)));
        assert(strcmp(slug_out, "folder-rules") == 0);
        assert(strstr(ok_sum, "[MEMORY:") == NULL && strstr(ok_sum, "Goal: organize folder") != NULL);

        char mp[640];
        snprintf(mp, sizeof(mp), "%s/folder-rules.md", tools.memories_dir);
        FILE *mf = fopen(mp, "rb");
        assert(mf != NULL);
        char mbuf[512] = {0};
        size_t mr = fread(mbuf, 1, sizeof(mbuf) - 1, mf);
        fclose(mf);
        assert(mr > 0 && strstr(mbuf, "Folder Cleanup Rules") != NULL &&
               strstr(mbuf, "Keep originals in Archive/") != NULL);

        /* The same name again: the memory keeps its text and the block stays in the summary */
        char again[256] = "1. Goal\n\n[MEMORY: folder-rules | Folder Cleanup Rules]\n- Only this fact\n[/MEMORY]\n";
        size_t alen = strlen(again);
        assert(!pr_tools_extract_compaction_memory(&tools, again, &alen, slug_out, sizeof(slug_out)));
        assert(slug_out[0] == '\0' && strstr(again, "- Only this fact") != NULL && alen == strlen(again));
        mf = fopen(mp, "rb");
        assert(mf != NULL);
        memset(mbuf, 0, sizeof(mbuf));
        mr = fread(mbuf, 1, sizeof(mbuf) - 1, mf);
        fclose(mf);
        assert(mr > 0 && strstr(mbuf, "Keep originals in Archive/") != NULL);

        /* Verify Summary: prefix is stripped cleanly in the 1-line index preview */
        pr_tools_build_memory_list(&tools, &sysp);
        assert(sysp.data && strstr(sysp.data, "folder-rules: \"Folder Cleanup Rules\" — target dirs, duplicate policy, archive naming") != NULL);
        pr_buf_free(&sysp);
        assert(pr_tools_delete_memory(&tools, "folder-rules"));
    }

    { /* Every memory is listed, however many there are */
        for (int k = 0; k < 100; k++) {
            char args[128];
            snprintf(args, sizeof(args), "{\"name\":\"many-%03d\",\"content\":\"x\",\"load\":false}", k);
            exec_helper(&tools, "save_memory", args, &r);
            assert(r.ok);
            pr_tool_result_free(&r);
        }
        PrBuf list = {0};
        pr_tools_build_memory_list(&tools, &list);
        for (int k = 0; k < 100; k++) {
            char slug[32];
            snprintf(slug, sizeof(slug), "  - many-%03d", k);
            assert(strstr(list.data, slug) != NULL);
            assert(pr_tools_delete_memory(&tools, slug + 4));
        }
        pr_buf_free(&list);
    }

    /* load_memory / unload_memory + default save_memory (auto-loads!) + compaction vs reset clear */
    exec_helper(&tools, "load_memory", "{\"name\":\"overview.md\"}", &r);
    assert(r.ok && tools.n_loaded_memories == 1 && strstr(r.output.data, "Key fact: BETA_DELTA") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "save_memory",
                "{\"name\":\"scratch\",\"title\":\"Scratch\",\"content\":\"Temp map\"}", &r);
    assert(r.ok && tools.n_loaded_memories == 2); /* load defaults to true */
    pr_tool_result_free(&r);

    /* Give a memory a place in the context: unload_memory queues KV eviction */
    tools.loaded_memories[0].in_context = true;
    tools.loaded_memories[0].kv_start = 100;
    tools.loaded_memories[0].kv_end = 220;
    tools.loaded_memories[0].tokens = 120;
    exec_helper(&tools, "unload_memory", "{\"name\":\"overview\"}", &r);
    assert(r.ok && tools.n_loaded_memories == 1 && tools.n_pending_unloads == 1);
    assert(tools.pending_unload_start[0] == 100 && tools.pending_unload_end[0] == 220);
    pr_tool_result_free(&r);

    /* Compaction clear keeps the list of loaded memories; session reset drops it */
    tools.loaded_memories[0].in_context = true;
    pr_tools_clear_loaded_memories(&tools, false);
    assert(tools.n_loaded_memories == 1 && !tools.loaded_memories[0].in_context);
    pr_tools_clear_loaded_memories(&tools, true);
    assert(tools.n_loaded_memories == 0);

    /* Reading a loaded memory again must not hide that the text in the chat is an older version */
    exec_helper(&tools, "load_memory", "{\"name\":\"overview\"}", &r);
    assert(r.ok);
    pr_tool_result_free(&r);
    tools.loaded_memories[0].in_context = true;
    size_t size_in_chat = tools.loaded_memories[0].size;
    exec_helper(&tools, "save_memory", "{\"name\":\"overview\",\"append\":true,\"content\":\"Third fact\"}", &r);
    assert(r.ok);
    pr_tool_result_free(&r);
    exec_helper(&tools, "load_memory", "{\"name\":\"overview\"}", &r);
    assert(r.ok && strstr(r.output.data, "Third fact") != NULL);
    assert(tools.loaded_memories[0].in_context && tools.loaded_memories[0].size == size_in_chat);
    pr_tool_result_free(&r);
    pr_tools_clear_loaded_memories(&tools, true);

    /* Loaded memories share one limit; one that grows past it is unloaded, not lost */
    {
        char *args = malloc(20000);
        assert(args != NULL);
        const char *names[2] = { "big-a", "big-b" };
        for (int i = 0; i < 2; i++) {
            int n = snprintf(args, 20000, "{\"name\":\"%s\",\"content\":\"", names[i]);
            memset(args + n, 'x', 17000);
            strcpy(args + n + 17000, "\"}");
            exec_helper(&tools, "save_memory", args, &r);
            assert(r.ok && tools.n_loaded_memories == 1); /* big-b does not fit beside big-a */
            pr_tool_result_free(&r);
        }
        assert(pr_tools_unload_memory(&tools, "big-a"));
        exec_helper(&tools, "load_memory", "{\"name\":\"big-b\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        exec_helper(&tools, "load_memory", "{\"name\":\"overview\"}", &r);
        assert(r.ok && tools.n_loaded_memories == 2);
        pr_tool_result_free(&r);
        int n = snprintf(args, 20000, "{\"name\":\"overview\",\"append\":true,\"content\":\"");
        memset(args + n, 'y', 16000);
        strcpy(args + n + 16000, "\"}");
        exec_helper(&tools, "save_memory", args, &r);
        assert(r.ok && strstr(r.output.data, "unloaded") != NULL && pr_tools_find_loaded_memory(&tools, "overview") < 0);
        pr_tool_result_free(&r);
        free(args);
        pr_tools_clear_loaded_memories(&tools, true);
        assert(pr_tools_delete_memory(&tools, "big-a") && pr_tools_delete_memory(&tools, "big-b"));
    }

    /* UI-side delete_memory removes file cleanly */
    assert(pr_tools_delete_memory(&tools, "scratch"));
    exec_helper(&tools, "load_memory", "{\"name\":\"scratch\"}", &r);
    assert(!r.ok);
    pr_tool_result_free(&r);
    printf("[OK] dynamic workspace memory (index preview, no dup H1, load/unload, compaction extract, delete)\n");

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
        vc.complete = true;
        pr_tools_execute(&tools, &vc, &r);
        assert(r.ok && r.attach_image_path[0] != '\0' && r.attach_image_page == 0);
        assert(strcmp(r.jump_path, "chart.png") == 0);
        pr_tool_result_free(&r);
        pr_tool_call_free(&vc);

        /* Reject unsupported extension (.txt) and out-of-workspace traversal */
        PrToolCall vb = {0};
        strncpy(vb.name, "view_image", sizeof(vb.name) - 1);
        pr_buf_puts(&vb.args_json, "{\"path\":\"../outside.png\"}");
        vb.complete = true;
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
        bc.complete = true;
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
        rc.complete = true;
        pr_tools_execute(&tools, &rc, &r);
        assert(r.ok && strstr(r.output.data, "LINE_0400") != NULL);
        assert(strstr(r.output.data, "FINAL_MARKER_OK") != NULL);
        assert(strstr(r.output.data, "[exit=0]") != NULL);
        pr_tool_result_free(&r);
        pr_tool_call_free(&rc);

        /* Search it: line number, any case, and only within the asked lines */
        struct { const char *args, *want, *not_want; } finds[] = {
            { "\"pattern\":\"line_0234\"",                    "output #%d:234: LINE_0234", "LINE_0300" },
            { "\"pattern\":\"LINE_0(100|300)\",\"start_line\":200", "output #%d:300: LINE_0300", "LINE_0100" },
            { "\"pattern\":\"not in there\"",                 "No matches for",            "LINE_" },
        };
        for (int i = 0; i < 3; i++) {
            char fargs[160], want[80];
            snprintf(fargs, sizeof(fargs), "{\"id\":%d,%s}", saved_id, finds[i].args);
            snprintf(want, sizeof(want), finds[i].want, saved_id);
            exec_helper(&tools, "read_tool_output", fargs, &r);
            assert(r.ok && strstr(r.output.data, want) != NULL);
            assert(strstr(r.output.data, finds[i].not_want) == NULL);
            assert(r.jump_path[0] == '\0' && r.jump_line == 0);
            pr_tool_result_free(&r);
        }
        /* A pattern with only flags would match every line */
        char fargs[80];
        snprintf(fargs, sizeof(fargs), "{\"id\":%d,\"pattern\":\"(?i)\"}", saved_id);
        exec_helper(&tools, "read_tool_output", fargs, &r);
        assert(!r.ok && strstr(r.output.data, "pattern is empty") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "grep", "{\"pattern\":\"(?i)\"}", &r);
        assert(!r.ok && strstr(r.output.data, "non-empty 'pattern'") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "read_tool_output", "{\"id\":9999,\"pattern\":\"x\"}", &r);
        assert(!r.ok && strstr(r.output.data, "not found") != NULL);
        pr_tool_result_free(&r);

        /* Verify system prompt includes cwd + epistemic discipline */
        PrBuf sp = {0};
        pr_tools_build_system_prompt(&tools, true, &sp);
        assert(strstr(sp.data, "cwd: ") != NULL);
        assert(strstr(sp.data, "read_tool_output(id)") != NULL);
        pr_buf_free(&sp);
        printf("[OK] tool output spill + read_tool_output(id) + [exit=0] + clean ellipsis + cwd\n");
    }

    /* 13. Vault registry, [[wiki-link]] resolution, and persistent Sessions save/load/fork */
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

        /* Links also find notes in big and deep vaults */
        char many_dir[600], note_p[1400], deep[800] = "";
        snprintf(many_dir, sizeof(many_dir), "%s/many_notes", app_data);
        mkdir(many_dir, 0755);
        for (int i = 0; i < 2100; i++) {
            snprintf(note_p, sizeof(note_p), "%s/note %d.md", many_dir, i);
            assert(pr_fs_write_atomic(note_p, "x\n", 2, false, NULL, NULL) == PR_WRITE_OK);
        }
        for (int i = 0; i < 12; i++) {
            strcat(deep, "/level");
            snprintf(note_p, sizeof(note_p), "%s%s", many_dir, deep);
            mkdir(note_p, 0755);
        }
        snprintf(note_p, sizeof(note_p), "%s%s/Deep Note.md", many_dir, deep);
        assert(pr_fs_write_atomic(note_p, "x\n", 2, false, NULL, NULL) == PR_WRITE_OK);
        pr_vault_index_rebuild(&vidx, many_dir);
        assert(vidx.n_notes == 2101);
        assert(pr_vault_resolve_wikilink(&vidx, "Deep Note", res_rel, sizeof(res_rel)));
        pr_vault_index_free(&vidx);
        char rm_cmd[700];
        snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", many_dir);
        (void)system(rm_cmd);

        /* Persistent Sessions round-trip (offline save/load + fork + delete) */
        PrIpc mock_ipc;
        pr_ipc_init(&mock_ipc, NULL, "/tmp/pr_unit_unused.sock", vault_dir);
        mock_ipc.pos = 1420;
        set_turns(&mock_ipc, 3);
        mock_ipc.turns[0].role = PR_TURN_USER;
        pr_str_append(&mock_ipc.turns[0].text, "Organize my Core Idea note \\", 28); /* trailing backslash regression! */
        mock_ipc.turns[1].role = PR_TURN_ASSISTANT;
        pr_str_append(&mock_ipc.turns[1].text, "Updated ideas/Core Idea.md with structure.", 42);
        mock_ipc.turns[1].think_toks = 44;
        mock_ipc.turns[2].role = PR_TURN_USER;
        pr_str_append(&mock_ipc.turns[2].text, "Follow-up after trailing backslash", 34);

        PrSessionStore ss;
        /* Persist loaded memory across session save/load */
        exec_helper(&mock_ipc.tools, "save_memory", "{\"name\":\"plan\",\"content\":\"Step 1 done\"}", &r);
        assert(r.ok && mock_ipc.tools.n_loaded_memories == 1);
        pr_tool_result_free(&r);
        mock_ipc.tools.loaded_memories[0].in_context = true;
        mock_ipc.tools.loaded_memories[0].kv_start = 500;
        mock_ipc.tools.loaded_memories[0].kv_end = 680;
        mock_ipc.tools.loaded_memories[0].tokens = 180;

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
        assert(mock_ipc.n_turns == 0 && mock_ipc.tools.n_loaded_memories == 0);
        assert(pr_sessions_load(&ss, saved_id, &mock_ipc));
        assert(!mock_ipc.ctx_ready);
        assert(mock_ipc.tools.n_loaded_memories == 1 &&
               strcmp(mock_ipc.tools.loaded_memories[0].slug, "plan") == 0);
        assert(mock_ipc.n_turns == 3 &&
               strstr(mock_ipc.turns[1].text.data, "Core Idea.md") != NULL &&
               strcmp(mock_ipc.turns[2].text.data, "Follow-up after trailing backslash") == 0);
        assert(pr_sessions_delete(&ss, fork_id) && ss.count == 1);

        /* A chat with 700 messages and 40 MB opens whole */
        char long_id[48];
        set_turns(&mock_ipc, 700);
        size_t huge_len = 40u * 1024u * 1024u;
        char *huge = malloc(huge_len);
        assert(huge != NULL);
        memset(huge, 'x', huge_len);
        for (int i = 3; i < 700; i++) {
            mock_ipc.turns[i].role = i % 2 ? PR_TURN_ASSISTANT : PR_TURN_USER;
            pr_str_append(&mock_ipc.turns[i].text, "message", 7);
        }
        pr_str_append(&mock_ipc.turns[3].text, huge, huge_len);
        free(huge);
        pr_sessions_new_thread(&ss, "Long chat");
        snprintf(long_id, sizeof(long_id), "%s", ss.active_id);
        assert(pr_sessions_save_active(&ss, &mock_ipc, NULL, 0));
        pr_ipc_reset(&mock_ipc);
        assert(pr_sessions_load(&ss, long_id, &mock_ipc));
        assert(mock_ipc.n_turns == 700 && mock_ipc.turns[3].text.len == huge_len + 7);
        assert(strcmp(mock_ipc.turns[699].text.data, "message") == 0);

        /* A chat that can't be read leaves the open one alone */
        assert(!pr_sessions_load(&ss, "not_there", &mock_ipc));
        assert(mock_ipc.n_turns == 700 && strcmp(ss.active_id, long_id) == 0);

        /* All chats are listed */
        for (int i = 0; i < 200; i++) {
            char chat_p[1100];
            int cl = snprintf(chat_p, sizeof(chat_p), "%s/old%d.json", ss.sessions_dir, i);
            assert(cl > 0 && pr_fs_write_atomic(chat_p, "{\"title\": \"old\", \"updated_at\": 5}", 34, false, NULL, NULL) == PR_WRITE_OK);
        }
        pr_sessions_refresh(&ss);
        assert(ss.count == 202 && strcmp(ss.list[0].id, long_id) == 0);

        pr_sessions_free(&ss);
        pr_ipc_destroy(&mock_ipc);
        setenv("PR_APP_DATA_DIR", test_app_data, 1);
        printf("[OK] vault registry, [[wiki-link]] resolution, and persistent sessions (save/load/fork/delete)\n");
    }

    /* 15. Large dense Markdown file (ChatGPT transcript style): lossless read_file + giant single line */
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
        int next_ln = 0;
        const char *go = strstr(r.output.data, "go on with read_file, path=\"chatgpt_long.md\", start_line=");
        assert(go && sscanf(strstr(go, "start_line="), "start_line=%d", &next_ln) == 1);
        /* Stops at the size of one result, between two lines */
        assert(next_ln > 1 && next_ln < 25);
        char expect_last[64];
        snprintf(expect_last, sizeof(expect_last), "END_LINE_%02d", next_ln - 1);
        assert(strstr(r.output.data, expect_last) != NULL);
        assert(strstr(r.output.data, "file_map(") != NULL);
        pr_tool_result_free(&r);

        char go_args[80];
        snprintf(go_args, sizeof(go_args), "{\"path\":\"chatgpt_long.md\",\"start_line\":%d}", next_ln);
        exec_helper(&tools, "read_file", go_args, &r);
        assert(r.ok && !r.truncated);
        char expect_first[64];
        snprintf(expect_first, sizeof(expect_first), "Paragraph %02d:", next_ln);
        assert(strstr(r.output.data, expect_first) != NULL);
        pr_tool_result_free(&r);

        /* Reading the 15 KB single-line paragraph uses byte-offset mid-line pagination + more, also after another file was read */
        exec_helper(&tools, "read_file", "{\"path\":\"chatgpt_long.md\",\"start_line\":81,\"end_line\":81}", &r);
        assert(r.ok && strstr(r.output.data, "GIANT_LINE_START") != NULL);
        assert(strstr(r.output.data, "Line 81 continues at byte") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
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

        /* Only the size counts, not the number of lines: 800 short ones come in one piece */
        char short_p[512];
        snprintf(short_p, sizeof(short_p), "%s/short_lines.txt", tmp_dir);
        FILE *slf = fopen(short_p, "wb");
        assert(slf != NULL);
        for (int ln = 1; ln <= 800; ln++) fprintf(slf, "n%d\n", ln);
        fclose(slf);
        exec_helper(&tools, "read_file", "{\"path\":\"short_lines.txt\"}", &r);
        assert(r.ok && !r.truncated && strstr(r.output.data, "| n800\n") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "read_file", "{\"path\":\"short_lines.txt\",\"start_line\":10,\"end_line\":700}", &r);
        assert(r.ok && !r.truncated && strstr(r.output.data, "| n700\n") != NULL && strstr(r.output.data, "| n701\n") == NULL);
        pr_tool_result_free(&r);
        /* The same for a saved output, which says where to go on if it is longer */
        exec_helper(&tools, "bash", "{\"command\":\"seq 1 3000\"}", &r);
        char oa[80], go_on[64];
        snprintf(oa, sizeof(oa), "{\"id\":%d}", r.output_id);
        pr_tool_result_free(&r);
        exec_helper(&tools, "read_tool_output", oa, &r);
        assert(r.ok && strstr(r.output.data, "| 500\n") != NULL && r.output.len <= PR_MAX_TOOL_CHARS);
        int last = 0;
        const char *goes_on = strstr(r.output.data, "go on with start_line=");
        assert(goes_on && sscanf(goes_on, "go on with start_line=%d", &last) == 1);
        snprintf(go_on, sizeof(go_on), "| %d\n", last - 1);
        assert(strstr(r.output.data, go_on) != NULL);
        pr_tool_result_free(&r);
        printf("[OK] large dense file read_file + byte-offset mid-line more + smart grep density map\n");
    }

    /* 16. file_map finds the structure by layout, in any kind of file, and never leaves an entry out silently */
    {
        static const struct { const char *name, *text, *has[7], *not_has[3]; } MAPS[] = {
            { "a.c", "#include <x.h>\n/* ---- Core Types ---- */\ntypedef struct { int x; } Widget;\ntypedef struct {\n    int y;\n} Gadget;\n"
                     "\n/* Adds two. Slowly. */\nstatic int add(int a,\n               int b)\n{\n    return sub(a,\n        b);\n}\n/*\nold text:\n   more\n*/\nint n;\n",
              { "L2: /* ---- Core Types", "L3: typedef struct { int x; } Widget;", "L4-6: typedef struct { ... } Gadget;", "L9-14: static int add(int a,  — Adds two\n" },
              { "return", "old text", "int n" } },
            { "a.h", "/* Opens it. */\nbool open_it(const char *p); /* NULL: none */\nextern int n;\n", { "L2: bool open_it(const char *p);", "— Opens it\n" }, { "extern" } },
            { "a.py", "\"\"\"Module\n  text\n\"\"\"\nclass Store(Base):\n    \"\"\"Keeps notes.\"\"\"\n\n    @property\n    def load(self):\n        if x:\n            pass\n\n# Starts it.\n@cached\ndef main():\n    return 1\n",
              { "L4-13: class Store(Base):  — Keeps notes\n", "L8-13:   def load(self):", "L14-15: def main():  — Starts it\n" }, { "if x", "Module", "@" } },
            { "a.swift", "final class A {\n    /// Loads.\n    func load() {\n        run()\n    }\n}\n", { "L1-6: final class A {", "L3-5:   func load() {  — Loads\n" }, { "run" } },
            { "a.yaml", "name: ci\njobs:\n  build:\n    x: 1\n    y: 2\n", { "L1: name: ci", "L2-5: jobs:", "L3-5:   build:" }, { "x: 1" } },
            { "a.toml", "[package]\nname = \"x\"\n[deps]\n", { "L1-2: [package]", "L3: [deps]" }, { "name" } },
            { "a.json", "{\n  \"model\": \"nano\",\n  \"moe\": {\n    \"top\": 22\n  }\n}\n", { "L2: \"model\"", "L3-5: \"moe\"" }, { "top" } },
            { "min.json", "{\"a\":1}", { "L1: {\"a\":1}" }, { NULL } },
            { "a.md", "# One\ntext\n```sh\n# not a heading\n```\n## Two\n", { "2 headings", "L1-6: # One", "L6: ## Two" }, { "not a heading", "```" } },
            { "under.md", "---\ntitle: My note\n---\nTitle\n=====\ntext\n\nPart two\n--------\na long last line\n---\n", { "2 headings", "L4-11: Title\n", "L8-11: Part two\n" }, { "My note", "long last" } },
            { "a.html", "<body><h1 class=\"x\">Shop</h1>\n<p>\n  see:\n</p>\n  </p><H2>\n\nPrices\n</H2>\n", { "2 entries", "L1-8: <body><h1 class=\"x\">Shop</h1>\n", "L5-8: </p><H2> ... Prices\n" }, { "see:" } },
            { "a.xml", "<?xml version=\"1.0\"?>\n<!-- old:\n  <gone>\n -->\n<project>\n  <name>x</name>\n  <deps>\n    <dep/>\n    <dep/>\n    <dep/>\n    note:\n  </deps>\n</project>\n", { "L5-13: <project>\n", "L7-13:   <deps>" }, { "gone", "note:", "</" } },
            { "a.java", "class Shop\n{\n    @Override\n    public void open()\n    {\n        go();\n    }\n\n    // Shuts.\n    void close()\n    {\n        if (x)\n            go();\n    }\n}\n", { "3 entries", "L1-15: class Shop", "L4-7:   public void open()", "L10-14:   void close()  — Shuts\n" }, { "@Override", "if (x)" } },
            { "a.cc", "class Foo {\n public:\n  void Open() {\n    x();\n  }\n private:\n  int Get() {\n    return 1;\n  }\n};\n", { "L3-5:   void Open() {", "L7-9:   int Get() {" }, { "private" } },
            { "a.js", "var app = {\n  start: function() {\n    go();\n    go();\n    go();\n    go();\n    go();\n  },\n};\nif (x) {\n  go();\n}\n", { "L1-9: var app = {", "L2-8:   start: function() {" }, { "if (x)" } },
            { "a.f90", "! Free text:\n      module kinds\n        integer :: a\n      end module\n", { "1 entries", "L2-4: module kinds" }, { NULL } },
            { "a.ps1", "<#\n.Synopsis:\n#>\nfunction Go {\n    x\n}\n", { "1 entries", "L4-6: function Go {" }, { NULL } },
            { "a.css", "@media (min-width: 1px) {\n  .a {\n    b: c\n  }\n}\n", { "L1-5: @media (min-width: 1px) {" }, { NULL } },
            { "a.bib", "@Book{Chambers,\n  year = 2008\n}\n", { "L1-3: @Book{Chambers," }, { "year" } },
            { "a.vim", "syn match a /x*/\nsyn keyword b\n  \\ c\n", { "L2-3: syn keyword b\n" }, { NULL } }, /* ends a comment that never began */
            { "a.sql", "-- People\nCREATE TABLE users (\n  id INTEGER\n);\ncreate view v as\nselect 1;\n", { "L2-4: CREATE TABLE users (  — People\n", "L5-6: create view v as" }, { "select" } },
            { "a.patch", "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old:\n+new:\n", { "L1-6: diff --git", "L3-6: +++ b/x", "L4-6: @@ -1 +1 @@" }, { "old", "new" } },
            { "page.md", "## Page 1\nIntroduction\ntext\n", { "L1-3: ## Page 1 ... Introduction\n" }, { NULL } },
            { "label.c", "void go(void) {\n    if (x) goto done;\ndone:\n    stop();\n}\n", { "1 entries", "L1-5: void go(void) {" }, { "done:" } },
            { "a.odin", "State :: struct {\n\tx: int,\n}\n// Nothing to do.\nstop :: proc(s: ^State) {\n}\n", { "2 entries", "L1-3: State :: struct {", "L5: stop :: proc(s: ^State) {  — Nothing to do\n" }, { NULL } },
            { "a.org", "* Work\n** One\n", { "2 headings", "L2: ** One" }, { NULL } },
            { "a.srt", "1\n00:00:01,000 --> 00:00:02,000\nHello there.\n", { "0 headings", "L3: Hello there." }, { NULL } },
            { "empty.txt", "", { "0 headings" }, { NULL } },
        };
        for (size_t m = 0; m < sizeof(MAPS) / sizeof(MAPS[0]); m++) {
            char path[512], args[128];
            snprintf(path, sizeof(path), "%s/map_%s", tmp_dir, MAPS[m].name);
            FILE *mf = fopen(path, "wb");
            assert(mf != NULL);
            fputs(MAPS[m].text, mf);
            fclose(mf);
            snprintf(args, sizeof(args), "{\"path\":\"map_%s\"}", MAPS[m].name);
            exec_helper(&tools, "file_map", args, &r);
            assert(r.ok);
            for (int k = 0; k < 7 && MAPS[m].has[k]; k++) {
                if (!strstr(r.output.data, MAPS[m].has[k])) { fprintf(stderr, "no '%s' in\n%s\n", MAPS[m].has[k], r.output.data); assert(false); }
            }
            for (int k = 0; k < 3 && MAPS[m].not_has[k]; k++) {
                if (strstr(r.output.data, MAPS[m].not_has[k])) { fprintf(stderr, "'%s' in\n%s\n", MAPS[m].not_has[k], r.output.data); assert(false); }
            }
            pr_tool_result_free(&r);
        }

        /* inside opens one part, also from a line in the middle of it, as deep as needed */
        static const struct { const char *name; int inside; const char *text, *has[3], *not_has; } OPEN[] = {
            { "z.c", 1, "int go(int a,\n       int b)\n{\n    int c[] = { 1 };\n    call(a,\n         b);\n    // Big.\n    if (a > 1) {\n        run();\n    }\n    return 1;\n}\nint other(void) {\n    return 2;\n}\n",
              { "inside L1-12: 1 entries", "L8-10: if (a > 1) {  — Big\n" }, "other" },
            { "z.yaml", 4, "name: ci\njobs:\n  one:\n    steps:\n      - a: 1\n        b: 2\n  two:\n    x: 1\n", { "inside L4-6:", "L5-6: - a: 1" }, "two" },
            { "z.md", 2, "# A\ntext\n## B\nmore\n# C\nlast\n", { "inside L1-4: 1 headings", "L3-4: ## B" }, "# C" },
        };
        for (size_t m = 0; m < sizeof(OPEN) / sizeof(OPEN[0]); m++) {
            char path[512], args[128];
            snprintf(path, sizeof(path), "%s/%s", tmp_dir, OPEN[m].name);
            FILE *of = fopen(path, "wb");
            assert(of != NULL);
            fputs(OPEN[m].text, of);
            fclose(of);
            snprintf(args, sizeof(args), "{\"path\":\"%s\",\"inside\":%d}", OPEN[m].name, OPEN[m].inside);
            exec_helper(&tools, "file_map", args, &r);
            for (int k = 0; k < 3 && OPEN[m].has[k]; k++) {
                if (!strstr(r.output.data, OPEN[m].has[k])) { fprintf(stderr, "no '%s' in\n%s\n", OPEN[m].has[k], r.output.data); assert(false); }
            }
            assert(r.ok && strstr(r.output.data, OPEN[m].not_has) == NULL);
            pr_tool_result_free(&r);
        }
        exec_helper(&tools, "file_map", "{\"path\":\"z.c\",\"inside\":99}", &r);
        assert(!r.ok && strstr(r.output.data, "not in any part") != NULL);
        pr_tool_result_free(&r);

        /* A long text without headings: lines from all over it */
        exec_helper(&tools, "file_map", "{\"path\":\"chatgpt_long.md\"}", &r);
        assert(r.ok && strstr(r.output.data, "sample lines") != NULL);
        pr_tool_result_free(&r);

        /* A Word file: macOS gives its text */
        char word_p[512];
        snprintf(word_p, sizeof(word_p), "%s/map_w.rtf", tmp_dir);
        FILE *wf = fopen(word_p, "wb");
        assert(wf != NULL);
        fputs("{\\rtf1\\ansi{\\fonttbl\\f0 Times;}\\f0 Plan for March\\par We start on Monday.\\par}", wf);
        fclose(wf);
        exec_helper(&tools, "read_file", "{\"path\":\"map_w.rtf\"}", &r);
        assert(r.ok && strstr(r.output.data, "We start on Monday.") != NULL && strstr(r.output.data, "fonttbl") == NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "file_map", "{\"path\":\"map_w.rtf\"}", &r);
        assert(r.ok && strstr(r.output.data, "L1: Plan for March") != NULL);
        pr_tool_result_free(&r);

        /* A table: the columns and some rows */
        char big_p[512];
        snprintf(big_p, sizeof(big_p), "%s/map_t.csv", tmp_dir);
        FILE *bf = fopen(big_p, "wb");
        assert(bf != NULL);
        fprintf(bf, "id,region,mw_capacity\n");
        for (int k = 1; k <= 30; k++) fprintf(bf, "%d,eu-west-%d,%d\n", k, k % 4, k * 100);
        fclose(bf);
        exec_helper(&tools, "file_map", "{\"path\":\"map_t.csv\"}", &r);
        assert(r.ok && strstr(r.output.data, "L1: id,region,mw_capacity") != NULL && strstr(r.output.data, "L28: 27,") != NULL);
        pr_tool_result_free(&r);

        /* One heading in a long text does not hide the rest; samples prefer lines with words */
        snprintf(big_p, sizeof(big_p), "%s/map_one.txt", tmp_dir);
        bf = fopen(big_p, "wb");
        assert(bf != NULL);
        fprintf(bf, "# Only heading\n");
        for (int k = 2; k <= 40; k++) fprintf(bf, k % 2 ? "%d\n" : "sentence %d\n", k);
        fclose(bf);
        exec_helper(&tools, "file_map", "{\"path\":\"map_one.txt\"}", &r);
        assert(r.ok && strstr(r.output.data, "L1-40: # Only heading") != NULL && strstr(r.output.data, "L36: sentence 36") != NULL);
        assert(strstr(r.output.data, "L12: sentence 12") != NULL && strstr(r.output.data, "L11: ") == NULL);
        pr_tool_result_free(&r);

        /* Far too many entries: a few from the whole file, and it says so */
        snprintf(big_p, sizeof(big_p), "%s/map_huge.json", tmp_dir);
        bf = fopen(big_p, "wb");
        assert(bf != NULL);
        fprintf(bf, "{\n");
        for (int k = 0; k < 20000; k++) fprintf(bf, "\"key_%05d\": %d,\n", k, k);
        fprintf(bf, "\"end\": 1\n}\n");
        fclose(bf);
        exec_helper(&tools, "file_map", "{\"path\":\"map_huge.json\"}", &r);
        int last = 0, every = 0;
        for (const char *q = r.output.data; (q = strstr(q, "\"key_")) != NULL; q++) last = atoi(q + 5);
        const char *thin = strstr(r.output.data, "this is one of every ");
        assert(r.ok && !r.truncated && thin && sscanf(thin, "this is one of every %d", &every) == 1);
        assert(strstr(r.output.data, "key_00000") != NULL && strstr(r.output.data, "key_00001") == NULL && last > 19000);
        char second[32];
        snprintf(second, sizeof(second), "key_%05d", every);
        assert(strstr(r.output.data, second) != NULL); /* the number it gives is the real one */
        pr_tool_result_free(&r);
        exec_helper(&tools, "file_map", "{\"path\":\"map_huge.json\",\"start_line\":10002}", &r);
        assert(r.ok && strstr(r.output.data, "key_10000") != NULL && strstr(r.output.data, "key_10001") != NULL && strstr(r.output.data, "more entries: go on") != NULL);
        pr_tool_result_free(&r);

        /* More functions than fit: every one is in one of the results, once */
        snprintf(big_p, sizeof(big_p), "%s/map_big.c", tmp_dir);
        bf = fopen(big_p, "wb");
        assert(bf != NULL);
        for (int k = 0; k < 500; k++) fprintf(bf, "/* Does %d */\nint function_number_%03d(int first, int second) {\n    return 0;\n}\n", k, k);
        fclose(bf);
        int found = 0, go_on = 1, results = 0;
        while (go_on > 0) {
            char args[96], name[32];
            snprintf(args, sizeof(args), "{\"path\":\"map_big.c\",\"start_line\":%d}", go_on);
            exec_helper(&tools, "file_map", args, &r);
            assert(r.ok && !r.truncated && ++results < 10);
            for (;; found++) {
                snprintf(name, sizeof(name), "function_number_%03d(", found);
                if (!strstr(r.output.data, name)) break;
            }
            const char *more = strstr(r.output.data, "more entries: go on with file_map, path=\"map_big.c\", start_line=");
            go_on = 0;
            if (more) assert(sscanf(strstr(more, "start_line="), "start_line=%d", &go_on) == 1 && go_on == found * 4 + 2);
            pr_tool_result_free(&r);
        }
        assert(found == 500 && results > 1);
        printf("[OK] file_map (code, notes, data, tables, more than one result)\n");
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

    /* 18. Durable App Data notes/kv dirs, and Vault Markdown map */
    {
        /* Durable notes & kv live under PR_APP_DATA_DIR; ephemeral Seatbelt scratch stays in /tmp */
        assert(strstr(tools.memories_dir, test_app_data) != NULL);
        assert(strstr(tools.kv_dir, test_app_data) != NULL);
        assert(strstr(tools.scratch_dir, "/tmp/pr_research/") != NULL);

        /* Nano is told which Markdown notes there are */
        PrBuf sp = {0};
        pr_tools_build_workspace_info(&tools, &sp);
        assert(strstr(sp.data, "Vault Markdown notes") != NULL);
        assert(strstr(sp.data, "chatgpt_long.md") != NULL);
        pr_buf_free(&sp);

        printf("[OK] durable AppData notes/kv + Vault Markdown map\n");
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

    /* 20. Session .prckpt header validation (accept matching n_tokens, reject stale/corrupt .prckpt) */
    {
        PrIpc *ipc = calloc(1, sizeof(PrIpc));
        assert(ipc != NULL);
        pr_ipc_init(ipc, NULL, "/tmp/pr_test_unused.sock", tmp_dir);

        /* Create a memory file so loaded_memories round-trip can be verified */
        exec_helper(&ipc->tools, "save_memory",
                    "{\"name\":\"ckpt-test\",\"content\":\"Summary: test\\n- fact 1\",\"load\":true}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        assert(ipc->tools.n_loaded_memories == 1);
        ipc->tools.loaded_memories[0].in_context  = true;
        ipc->tools.loaded_memories[0].kv_start = 2900;
        ipc->tools.loaded_memories[0].kv_end   = 3100;
        ipc->tools.loaded_memories[0].tokens   = 200;

        ipc->pos = 3632;
        set_turns(ipc, 2);
        ipc->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc->turns[0].text, "hello", 5);
        ipc->turns[1].role = PR_TURN_SYSTEM_NOTE;
        pr_str_append(&ipc->turns[1].text, "Compacted KV 39628 -> 3632 tok", 30);

        PrSessionStore st;
        pr_sessions_init(&st, ipc->tools.workspace_real);
        pr_sessions_new_thread(&st, "Checkpoint Guard Test");
        char ckpt_path[1024] = {0};
        assert(pr_sessions_save_active(&st, ipc, ckpt_path, sizeof(ckpt_path)));
        assert(ckpt_path[0] != '\0');
        char saved_id[48];
        snprintf(saved_id, sizeof(saved_id), "%s", st.active_id);

        /* Case A: Stale pre-compaction .prckpt (n_tokens=39628 != json pos=3632) MUST be rejected */
        FILE *cf = fopen(ckpt_path, "wb");
        assert(cf != NULL);
        uint32_t stale_hdr[3] = { 0x54504B43U, 1u, 39628u };
        assert(fwrite(stale_hdr, sizeof(uint32_t), 3, cf) == 3);
        fclose(cf);

        pr_sessions_refresh(&st);
        assert(st.count >= 1 && !st.list[0].has_ckpt);

        assert(pr_sessions_load(&st, saved_id, ipc));
        assert(ipc->ctx_ckpt[0] == '\0');
        assert(!ipc->ctx_ready);
        /* The memory stays loaded, but its text has to go in again */
        assert(ipc->tools.n_loaded_memories == 1);
        assert(!ipc->tools.loaded_memories[0].in_context);

        /* Case B: Corrupt magic header MUST be rejected */
        cf = fopen(ckpt_path, "wb");
        assert(cf != NULL);
        uint32_t bad_hdr[3] = { 0xDEADBEEFU, 1u, 3632u };
        assert(fwrite(bad_hdr, sizeof(uint32_t), 3, cf) == 3);
        fclose(cf);
        assert(pr_sessions_load(&st, saved_id, ipc));
        assert(ipc->ctx_ckpt[0] == '\0');

        /* Case C: Valid matching .prckpt (n_tokens=3632 == json pos=3632) is accepted + loaded memories preserved */
        cf = fopen(ckpt_path, "wb");
        assert(cf != NULL);
        uint32_t ok_hdr[3] = { 0x54504B43U, 1u, 3632u };
        assert(fwrite(ok_hdr, sizeof(uint32_t), 3, cf) == 3);
        fclose(cf);

        pr_sessions_refresh(&st);
        assert(st.count >= 1 && st.list[0].has_ckpt);

        assert(pr_sessions_load(&st, saved_id, ipc));
        assert(strcmp(ipc->ctx_ckpt, ckpt_path) == 0);
        assert(ipc->tools.n_loaded_memories == 1);
        assert(ipc->tools.loaded_memories[0].in_context);
        assert(ipc->tools.loaded_memories[0].kv_start == 2900);
        assert(ipc->tools.loaded_memories[0].kv_end == 3100);

        pr_ipc_destroy(ipc);
        free(ipc);
        printf("[OK] session .prckpt header validation (stale/corrupt rejected, matching accepted)\n");
    }

    /* 21. Directory grep fairness (minified HTML line trim, per-file cap, global cap, glob filter) + (?i) parity */
    {
        char gdir[512];
        snprintf(gdir, sizeof(gdir), "%s/grep_box", tmp_dir);
        mkdir(gdir, 0755);

        /* Giant minified HTML line (~200 KB on line 1) that would otherwise starve pipe + truncate output */
        char hpath[600];
        snprintf(hpath, sizeof(hpath), "%s/a_minified.html", gdir);
        FILE *hf = fopen(hpath, "wb");
        assert(hf != NULL);
        fprintf(hf, "<div>NEEDLE_TOKEN ");
        for (int k = 0; k < 20000; k++) fprintf(hf, "0123456789");
        fprintf(hf, "</div>\n");
        for (int k = 0; k < 25; k++) fprintf(hf, "<p>NEEDLE_TOKEN row %d</p>\n", k);
        fclose(hf);

        /* Multiple clean markdown files */
        for (int fi = 0; fi < 4; fi++) {
            char mpath[600];
            snprintf(mpath, sizeof(mpath), "%s/note_%d.md", gdir, fi);
            FILE *mf = fopen(mpath, "wb");
            assert(mf != NULL);
            for (int k = 0; k < 15; k++) fprintf(mf, "Line %d mentions NEEDLE_TOKEN in note %d\n", k + 1, fi);
            fclose(mf);
        }

        /* Directory grep with max_results=12: must NOT get truncated by 200KB HTML line, must stay inside budget,
         * and must include per-file summary footer */
        exec_helper(&tools, "grep", "{\"pattern\":\"NEEDLE_TOKEN\",\"path\":\"grep_box\",\"max_results\":12}", &r);
        assert(r.ok && !r.truncated);
        assert(strstr(r.output.data, "best first") != NULL);
        assert(strstr(r.output.data, "More in:") != NULL);
        assert(strstr(r.output.data, "note_") != NULL);
        pr_tool_result_free(&r);

        /* glob="*.md" excludes the noisy HTML file completely */
        exec_helper(&tools, "grep", "{\"pattern\":\"NEEDLE_TOKEN\",\"path\":\"grep_box\",\"glob\":\"*.md\",\"max_results\":15}", &r);
        assert(r.ok && !r.truncated);
        assert(strstr(r.output.data, "a_minified.html") == NULL);
        assert(strstr(r.output.data, "note_") != NULL);
        pr_tool_result_free(&r);

        /* glob="!*.html" also excludes HTML */
        exec_helper(&tools, "grep", "{\"pattern\":\"NEEDLE_TOKEN\",\"path\":\"grep_box\",\"glob\":\"!*.html\",\"max_results\":15}", &r);
        assert(r.ok && !r.truncated);
        assert(strstr(r.output.data, "a_minified.html") == NULL);
        assert(strstr(r.output.data, "note_") != NULL);
        pr_tool_result_free(&r);

        /* (?i) PCRE inline flag works identically on single-file and directory grep */
        exec_helper(&tools, "grep", "{\"pattern\":\"(?i)(needle_token|other)\",\"path\":\"grep_box/note_0.md\",\"ignore_case\":false}", &r);
        assert(r.ok && strstr(r.output.data, "NEEDLE_TOKEN") != NULL);
        assert(strstr(r.output.data, "No matches") == NULL);
        pr_tool_result_free(&r);

        exec_helper(&tools, "grep", "{\"pattern\":\"(?i)(needle_token|other)\",\"path\":\"grep_box\",\"glob\":\"*.md\",\"ignore_case\":false,\"max_results\":5}", &r);
        assert(r.ok && strstr(r.output.data, "NEEDLE_TOKEN") != NULL);
        pr_tool_result_free(&r);

        /* Which files each glob selects: lists, paths and folders, not only file names. */
        static const char *const DIRS[] = { "glob_box", "glob_box/sub", "glob_box/sub/deep" };
        static const char *const FILES[] = { "glob_box/a.md", "glob_box/b.txt", "glob_box/sub/a.md", "glob_box/sub/deep/c.md" };
        for (int k = 0; k < 3; k++) {
            snprintf(gdir, sizeof(gdir), "%s/%s", tmp_dir, DIRS[k]);
            mkdir(gdir, 0755);
        }
        for (int k = 0; k < 4; k++) {
            char fpath[600];
            snprintf(fpath, sizeof(fpath), "%s/%s", tmp_dir, FILES[k]);
            FILE *gf = fopen(fpath, "wb");
            assert(gf != NULL);
            fprintf(gf, "GLOB_TOKEN here\n");
            fclose(gf);
        }
        static const struct { const char *glob; unsigned files; } GLOBS[] = { /* bit k: FILES[k] */
            { "*.md", 0xd }, { "a.md", 0x5 }, { "{b.txt,c.md}", 0xa }, { "*.{md,txt}", 0xf },
            { "{glob_box/a.md,glob_box/sub/deep/c.md}", 0x9 }, { "glob_box/{a,sub/{a,deep/c}}.md", 0xd },
            { "glob_box/sub/a.md", 0x4 }, { "./glob_box/sub/a.md", 0x4 }, { "glob_box/*.md", 0x1 },
            { "glob_box/**/*.md", 0xd }, { "**/deep/*", 0x8 }, { "glob_box/sub/", 0xc },
            { "!*.md", 0x2 }, { "!{b.txt,c.md}", 0x5 }, { "!glob_box/sub", 0x3 }, { "!sub", 0x3 }, { "!glob_box/a.md", 0xe },
            { "other/*.md", 0 }, { "{a.md", 0 },
        };
        for (size_t k = 0; k < sizeof(GLOBS) / sizeof(GLOBS[0]); k++) {
            char args[256];
            snprintf(args, sizeof(args), "{\"pattern\":\"GLOB_TOKEN\",\"glob\":\"%s\"}", GLOBS[k].glob);
            exec_helper(&tools, "grep", args, &r);
            unsigned found = 0;
            for (int f = 0; f < 4; f++) {
                char shown[128];
                snprintf(shown, sizeof(shown), "== %s L1-L1", FILES[f]);
                if (strstr(r.output.data, shown)) found |= 1u << f;
            }
            if (found != GLOBS[k].files) printf("glob %s: 0x%x\n%s\n", GLOBS[k].glob, found, r.output.data);
            assert(r.ok && found == GLOBS[k].files);
            assert(found || (strstr(r.output.data, "No matches") && strstr(r.output.data, GLOBS[k].glob)));
            pr_tool_result_free(&r);
        }
        exec_helper(&tools, "grep", "{\"pattern\":\"GLOB_TOKEN\",\"glob\":\"{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}\"}", &r);
        assert(strstr(r.output.data, "Nothing was searched") != NULL);
        pr_tool_result_free(&r);

        printf("[OK] directory grep (long lines, output budget, glob filter, (?i) parity)\n");
    }

    /* 21b. Folder search puts the best passage first and shows it whole, however late it comes in its file */
    {
        char sdir[512], spath[600];
        snprintf(sdir, sizeof(sdir), "%s/rank_box", tmp_dir);
        mkdir(sdir, 0755);
        for (int fi = 0; fi < 5; fi++) {
            snprintf(spath, sizeof(spath), "%s/%c_common.md", sdir, 'a' + fi);
            FILE *sf = fopen(spath, "wb");
            assert(sf != NULL);
            for (int k = 0; k < 30; k++) fprintf(sf, "Flash is mentioned here, row %d.\n\n", k);
            if (fi == 3) {
                fprintf(sf, "## Limits\n\nThis part has no searched word.\nVision on Flash does not work with ROCm,\n"
                            "but text does.\n\n```sh\n# ROCm comment, not a heading\n```\n\n## Next\n\nUnrelated.\n");
            }
            fclose(sf);
        }
        snprintf(spath, sizeof(spath), "%s/engine.c", sdir);
        FILE *sf = fopen(spath, "wb");
        assert(sf != NULL);
        fprintf(sf, "int other(void) {\n    return 1;\n}\n\nint grow_cache(int n) {\n    int room = 3;\n"
                    "    if (n > room)\n        return 0;\n    return n;\n}\n\nint last(void) {\n    return 2;\n}\n");
        fclose(sf);

        exec_helper(&tools, "grep", "{\"pattern\":\"Flash|ROCm\",\"path\":\"rank_box\"}", &r);
        assert(r.ok && !r.truncated);
        assert(strncmp(r.output.data, "== rank_box/d_common.md L61-L69\nL61: ## Limits\nL63: This part has no searched word.\n", 81) == 0);
        assert(strstr(r.output.data, "L65: but text does.\n") != NULL);
        assert(strstr(r.output.data, "L68: # ROCm comment, not a heading\n") != NULL);
        assert(strcmp(r.jump_path, "rank_box/d_common.md") == 0 && r.jump_line == 64);
        assert(strstr(r.output.data, "== Other matching lines") != NULL);
        assert(strstr(r.output.data, " of 152 matching lines in 5 files, best first. More in:") != NULL);
        pr_tool_result_free(&r);

        /* Code: the whole function with its indentation. A group around all alternatives is opened. */
        exec_helper(&tools, "grep", "{\"pattern\":\"(room|nothing_like_this)\",\"path\":\"rank_box\"}", &r);
        assert(r.ok && strstr(r.output.data, "== rank_box/engine.c L5-L10\nL5: int grow_cache(int n) {\nL6:     int room = 3;\n") != NULL);
        assert(strstr(r.output.data, "L10: }\n[Showing 2 of 2") != NULL);
        pr_tool_result_free(&r);

        exec_helper(&tools, "grep", "{\"pattern\":\"(unclosed\",\"path\":\"rank_box\"}", &r);
        assert(strstr(r.output.data, "parentheses") != NULL);
        pr_tool_result_free(&r);

        /* The search box of the app uses the same order */
        PrSearchHit *sh = NULL;
        bool more = true;
        int ns = pr_tools_search(&tools, "Flash|ROCm", &sh, &more);
        assert(ns == 152 && strcmp(sh[0].rel, "rank_box/d_common.md") == 0 && sh[0].line == 64);
        assert(strncmp(sh[0].text, "Vision on Flash", 15) == 0);
        free(sh);
        assert(pr_tools_search(&tools, "(?i)", &sh, &more) == 0 && !sh && !more);

        /* At most 100 lines of one file: the search box has to say that there are more */
        PrBuf same = {0};
        for (int i = 0; i < 150; i++) pr_buf_puts(&same, "zebra\n");
        char zebra_p[600];
        snprintf(zebra_p, sizeof(zebra_p), "%s/zebra.txt", tools.workspace_real);
        assert(pr_fs_write_atomic(zebra_p, same.data, same.len, false, NULL, NULL) == PR_WRITE_OK);
        pr_buf_free(&same);
        ns = pr_tools_search(&tools, "zebra", &sh, &more);
        assert(ns == 100 && more);
        free(sh);
        unlink(zebra_p);
        printf("[OK] folder search: best passage first, whole function or section, same order in the search box\n");
    }

    /* 22. Data-loss, security & functional regression suite (#1, #3, #4, #7, #9, #10, #11, #12) */
    {
        /* #1 Cut-off tool call (complete == false) MUST NOT execute */
        PrToolCall cut_tc;
        memset(&cut_tc, 0, sizeof(cut_tc));
        snprintf(cut_tc.name, sizeof(cut_tc.name), "write_file");
        pr_buf_puts(&cut_tc.args_json, "{\"path\":\"should_not_exist.txt\",\"content\":\"half");
        cut_tc.complete = false;
        pr_tools_execute(&tools, &cut_tc, &r);
        assert(!r.ok && strstr(r.output.data, "cut off") != NULL);
        pr_tool_result_free(&r);
        pr_tool_call_free(&cut_tc);
        char cut_p[512];
        snprintf(cut_p, sizeof(cut_p), "%s/should_not_exist.txt", tmp_dir);
        assert(access(cut_p, F_OK) != 0);

        /* #3 a file above the limit is refused by every tool, never cut; 9 MB is fine */
        char big_p[512];
        snprintf(big_p, sizeof(big_p), "%s/big_file.txt", tmp_dir);
        FILE *bf = fopen(big_p, "wb");
        assert(bf != NULL);
        fprintf(bf, "START_MARKER\n");
        char blk[4096];
        memset(blk, 'A', sizeof(blk));
        blk[sizeof(blk) - 1] = '\n';
        for (int k = 0; k < 2304; k++) fwrite(blk, 1, sizeof(blk), bf); /* 9 MiB */
        fprintf(bf, "END_MARKER\n");
        fclose(bf);
        exec_helper(&tools, "grep", "{\"pattern\":\"END_MARKER\",\"path\":\"big_file.txt\"}", &r);
        assert(r.ok && strstr(r.output.data, "END_MARKER") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "read_file", "{\"path\":\"big_file.txt\",\"start_line\":2306}", &r);
        assert(r.ok && strstr(r.output.data, "END_MARKER") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "edit_file", "{\"path\":\"big_file.txt\",\"old\":\"START_MARKER\",\"new\":\"CHANGED\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        struct stat big_st;
        assert(stat(big_p, &big_st) == 0 && big_st.st_size == 13 + 2304 * 4096 + 11 - 5);

        off_t too_big = (off_t)PR_MAX_FILE_BYTES + 1;
        assert(truncate(big_p, too_big) == 0);
        static const char *const BIG_CALLS[][2] = {
            { "read_file", "{\"path\":\"big_file.txt\"}" },
            { "file_map",  "{\"path\":\"big_file.txt\"}" },
            { "grep",      "{\"pattern\":\"START\",\"path\":\"big_file.txt\"}" },
            { "edit_file", "{\"path\":\"big_file.txt\",\"old\":\"CHANGED\",\"new\":\"X\"}" },
        };
        for (int k = 0; k < 4; k++) {
            exec_helper(&tools, BIG_CALLS[k][0], BIG_CALLS[k][1], &r);
            if (r.ok || !strstr(r.output.data, "too large")) {
                fprintf(stderr, "[FAIL] %s on a file above the limit: %.200s\n", BIG_CALLS[k][0], r.output.data);
                return 1;
            }
            pr_tool_result_free(&r);
        }
        assert(stat(big_p, &big_st) == 0 && big_st.st_size == too_big);
        unlink(big_p);

        /* #4 write_file refuses to clobber a file modified on disk since last read */
        exec_helper(&tools, "write_file", "{\"path\":\"race.txt\",\"content\":\"v1\\n\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        char race_p[512];
        snprintf(race_p, sizeof(race_p), "%s/race.txt", tmp_dir);
        FILE *rf = fopen(race_p, "ab");
        assert(rf != NULL);
        fprintf(rf, "external_user_edit\n");
        fclose(rf);
        exec_helper(&tools, "write_file", "{\"path\":\"race.txt\",\"content\":\"clobber\\n\"}", &r);
        assert(!r.ok && strstr(r.output.data, "modified on disk") != NULL);
        pr_tool_result_free(&r);

        /* #4b write_file refuses to overwrite an existing file Nano has NEVER read */
        char unread_p[512];
        snprintf(unread_p, sizeof(unread_p), "%s/unread_existing.txt", tmp_dir);
        FILE *uf = fopen(unread_p, "wb");
        assert(uf != NULL);
        fprintf(uf, "precious user content\n");
        fclose(uf);
        exec_helper(&tools, "write_file", "{\"path\":\"unread_existing.txt\",\"content\":\"wiped\"}", &r);
        assert(!r.ok && strstr(r.output.data, "has not been read yet") != NULL);
        pr_tool_result_free(&r);
        /* After read_file, write_file succeeds */
        exec_helper(&tools, "read_file", "{\"path\":\"unread_existing.txt\"}", &r);
        assert(r.ok && strstr(r.output.data, "precious user content") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "write_file", "{\"path\":\"unread_existing.txt\",\"content\":\"updated\\n\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);

        /* #7 write_file through symlinked folder escaping workspace MUST be blocked */
        char outside_dir[512], link_dir[512], escaped_f[512];
        snprintf(outside_dir, sizeof(outside_dir), "/tmp/pr_outside_%d", (int)getpid());
        mkdir(outside_dir, 0755);
        snprintf(link_dir, sizeof(link_dir), "%s/escape_link", tmp_dir);
        assert(symlink(outside_dir, link_dir) == 0);
        exec_helper(&tools, "write_file", "{\"path\":\"escape_link/sub/pwn.txt\",\"content\":\"nope\"}", &r);
        assert(!r.ok && strstr(r.output.data, "outside the workspace") != NULL);
        pr_tool_result_free(&r);
        snprintf(escaped_f, sizeof(escaped_f), "%s/sub/pwn.txt", outside_dir);
        assert(access(escaped_f, F_OK) != 0);
        unlink(link_dir);
        rmdir(outside_dir);

        /* #9 run_python SCRATCH_DIR is actually writable under macOS Seatbelt (/private/tmp) */
        exec_helper(&tools, "run_python",
                    "{\"code\":\"import os; p=os.path.join(os.environ['SCRATCH_DIR'],'ok.txt'); "
                    "open(p,'w').write('SCRATCH_OK'); print(open(p).read())\"}", &r);
        assert(r.ok && strstr(r.output.data, "SCRATCH_OK") != NULL);
        pr_tool_result_free(&r);

        /* #10 pr_ipc_send_user_message returns false with clear message when offline or full */
        PrIpc *ipc2 = calloc(1, sizeof(PrIpc));
        assert(ipc2 != NULL);
        pr_ipc_init(ipc2, NULL, "/tmp/pr_test_unused2.sock", tmp_dir);
        assert(!pr_ipc_send_user_message(ipc2, "hello while asleep"));
        assert(strstr(ipc2->notice, "asleep") != NULL);
        pr_ipc_destroy(ipc2);
        free(ipc2);

        /* #11 pr_sessions_refresh lists >4 MiB session JSON files */
        PrSessionStore st2;
        pr_sessions_init(&st2, tools.workspace_real);
        char huge_sess[1024];
        snprintf(huge_sess, sizeof(huge_sess), "%s/t_huge_5m.json", st2.sessions_dir);
        FILE *hsf = fopen(huge_sess, "wb");
        assert(hsf != NULL);
        fprintf(hsf, "{\n  \"id\": \"t_huge_5m\",\n  \"title\": \"Huge 5MB Thread\",\n  \"created_at\": 2000000000,\n  \"updated_at\": 2000000000,\n  \"pos\": 1234,\n  \"n_turns\": 10,\n  \"turns\": [\n");
        for (int k = 0; k < 1200; k++) fwrite(blk, 1, sizeof(blk), hsf); /* ~4.9 MiB */
        fprintf(hsf, "  ]\n}\n");
        fclose(hsf);
        pr_sessions_refresh(&st2);
        assert(st2.count >= 1 && strcmp(st2.list[0].id, "t_huge_5m") == 0);
        assert(strcmp(st2.list[0].title, "Huge 5MB Thread") == 0);
        unlink(huge_sess);

        /* #12a edit_file refuses unread files (Rule 1), then preserves executable mode bit (0755) after read */
        char sh_p[512];
        snprintf(sh_p, sizeof(sh_p), "%s/run.sh", tmp_dir);
        FILE *sf = fopen(sh_p, "wb");
        assert(sf != NULL);
        fprintf(sf, "#!/bin/sh\necho OLD\n");
        fclose(sf);
        assert(chmod(sh_p, 0755) == 0);
        exec_helper(&tools, "edit_file", "{\"path\":\"run.sh\",\"old\":\"OLD\",\"new\":\"NEW\"}", &r);
        assert(!r.ok && strstr(r.output.data, "has not been read yet") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&tools, "read_file", "{\"path\":\"run.sh\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        exec_helper(&tools, "edit_file", "{\"path\":\"run.sh\",\"old\":\"OLD\",\"new\":\"NEW\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        /* A file stays known as read, however many others are read after it */
        for (int i = 0; i < 40; i++) {
            char p[560], a[64];
            snprintf(p, sizeof(p), "%s/many_%d.txt", tmp_dir, i);
            FILE *mf = fopen(p, "wb");
            assert(mf != NULL && fputs("text OLD\n", mf) >= 0 && fclose(mf) == 0);
            snprintf(a, sizeof(a), "{\"path\":\"many_%d.txt\"}", i);
            exec_helper(&tools, "read_file", a, &r);
            assert(r.ok);
            pr_tool_result_free(&r);
        }
        exec_helper(&tools, "edit_file", "{\"path\":\"many_0.txt\",\"old\":\"OLD\",\"new\":\"NEW\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);

        /* Long output is kept whole; above 4 MB Nano is told that the end is missing */
        PrToolResult lr;
        exec_helper(&tools, "bash", "{\"command\":\"head -c 300000 /dev/zero | tr '\\\\0' 'a'; echo; echo LAST LINE\"}", &r);
        assert(r.ok && r.raw_bytes > 300000);
        char la[96];
        snprintf(la, sizeof(la), "{\"id\":%d,\"pattern\":\"LAST LINE\"}", r.output_id);
        exec_helper(&tools, "read_tool_output", la, &lr);
        assert(lr.ok && strstr(lr.output.data, "LAST LINE") != NULL);
        pr_tool_result_free(&lr);
        pr_tool_result_free(&r);
        exec_helper(&tools, "bash", "{\"command\":\"yes | head -c 5000000\"}", &r);
        snprintf(la, sizeof(la), "{\"id\":%d,\"pattern\":\"bytes of output are missing\"}", r.output_id);
        exec_helper(&tools, "read_tool_output", la, &lr);
        assert(strstr(r.output.data, "bytes of output are missing") != NULL);
        assert(lr.ok && strstr(lr.output.data, "bytes of output are missing") != NULL);
        pr_tool_result_free(&lr);
        pr_tool_result_free(&r);

        struct stat sh_st;
        assert(stat(sh_p, &sh_st) == 0 && (sh_st.st_mode & 0777) == 0755);

        /* #12b Surrogate pair \uD83D\uDE00 decodes to valid 4-byte UTF-8 */
        PrBuf u8out = {0};
        assert(pr_json_get_str("{\"s\":\"hi \\ud83d\\ude00!\"}", "s", &u8out));
        assert(u8out.len == 8 && memcmp(u8out.data, "hi \xF0\x9F\x98\x80!", 8) == 0);
        pr_buf_free(&u8out);

        /* #12c Timeout still fires when child closes stdout/stderr early */
        exec_helper(&tools, "bash", "{\"command\":\"exec >/dev/null 2>&1; sleep 6\",\"timeout_s\":2}", &r);
        assert(!r.ok && strstr(r.output.data, "timeout after 2s") != NULL);
        pr_tool_result_free(&r);

        /* #12d Spill next_output_id resumes past existing tool_NNNN.txt on fresh PrTools */
        int prev_id = pr_tools_save_spill(&tools, "first\n", 6);
        assert(prev_id > 0);
        PrTools tools_reinit;
        pr_tools_init(&tools_reinit, tmp_dir, false);
        assert(tools_reinit.next_output_id >= prev_id);
        int next_id = pr_tools_save_spill(&tools_reinit, "second\n", 7);
        assert(next_id > prev_id);
        pr_tools_destroy(&tools_reinit);

        printf("[OK] data-loss, security & functional regression suite (#1,#3,#4,#7,#9,#10,#11,#12)\n");
    }

    /* 23. Shared pr_fs_write_atomic (mode preservation, conflict refusal, clean temp removal on failure) */
    {
        char fp[512];
        snprintf(fp, sizeof(fp), "%s/atomic_shared.sh", tmp_dir);
        PrFileStamp st1 = {0}, st2 = {0};
        assert(pr_fs_write_atomic(fp, "#!/bin/sh\necho v1\n", 18, true, NULL, &st1) == PR_WRITE_OK);
        assert(st1.valid && st1.size == 18);
        assert(chmod(fp, 0751) == 0);
        assert(pr_fs_stat_stamp(fp, &st1));

        /* Overwrite with matching stamp succeeds and preserves 0751 permissions */
        assert(pr_fs_write_atomic(fp, "#!/bin/sh\necho v2!\n", 19, false, &st1, &st2) == PR_WRITE_OK);
        assert(st2.valid && st2.size == 19);
        struct stat ast;
        assert(stat(fp, &ast) == 0 && (ast.st_mode & 0777) == 0751);

        /* Overwrite with stale stamp st1 MUST return PR_WRITE_CONFLICT and leave v2 intact */
        assert(pr_fs_write_atomic(fp, "CLOBBER", 7, false, &st1, NULL) == PR_WRITE_CONFLICT);
        FILE *cf = fopen(fp, "rb");
        assert(cf != NULL);
        char verify[64] = {0};
        size_t nr = fread(verify, 1, sizeof(verify) - 1, cf);
        fclose(cf);
        assert(nr == 19 && strcmp(verify, "#!/bin/sh\necho v2!\n") == 0);

        /* Writing to a non-existent directory with create_parents=false fails cleanly with PR_WRITE_IO_ERR */
        char bad_fp[512];
        snprintf(bad_fp, sizeof(bad_fp), "%s/no_such_dir/file.txt", tmp_dir);
        assert(pr_fs_write_atomic(bad_fp, "x", 1, false, NULL, NULL) == PR_WRITE_IO_ERR);

        printf("[OK] shared pr_fs_write_atomic (mode bits, conflict refusal, error handling)\n");
    }

    /* 25. Shared pr_fs_copy_file_atomic + atomic spill failure handling (Rules 2-3) */
    {
        char src_p[512], dst_p[512];
        snprintf(src_p, sizeof(src_p), "%s/copy_src.bin", tmp_dir);
        snprintf(dst_p, sizeof(dst_p), "%s/copy_nested/copy_dst.bin", tmp_dir);
        assert(pr_fs_write_atomic(src_p, "BINARY_PAYLOAD_12345", 20, false, NULL, NULL) == PR_WRITE_OK);
        assert(chmod(src_p, 0750) == 0);
        assert(pr_fs_copy_file_atomic(src_p, dst_p, true));

        struct stat cst;
        assert(stat(dst_p, &cst) == 0 && cst.st_size == 20 && (cst.st_mode & 0777) == 0750);

        char bad_src[512], bad_dst[512];
        snprintf(bad_src, sizeof(bad_src), "%s/does_not_exist.bin", tmp_dir);
        snprintf(bad_dst, sizeof(bad_dst), "%s/should_not_exist.bin", tmp_dir);
        assert(!pr_fs_copy_file_atomic(bad_src, bad_dst, false));
        assert(access(bad_dst, F_OK) != 0);

        PrTools ro;
        pr_tools_init(&ro, tmp_dir, false);
        /* pr_tools_save_spill returns 0 cleanly when scratch_dir is unwritable */
        snprintf(ro.scratch_dir, sizeof(ro.scratch_dir), "%s/copy_src.bin/impossible", tmp_dir);
        assert(pr_tools_save_spill(&ro, "hello", 5) == 0);
        pr_tools_destroy(&ro);
        printf("[OK] pr_fs_copy_file_atomic + spill failure on I/O error\n");
    }

    /* 26. save_memory Rule 1 (unread / concurrent edit) & Rule 2 (> 32 KiB append) guards */
    {
        /* Pre-existing memory on disk not yet loaded in a fresh PrTools refuses overwrite (append=false) */
        char ext_mem[640];
        snprintf(ext_mem, sizeof(ext_mem), "%s/preexisting.md", tools.memories_dir);
        assert(pr_fs_write_atomic(ext_mem, "# Preexisting\n\nUser note\n", 25, true, NULL, NULL) == PR_WRITE_OK);

        exec_helper(&tools, "save_memory",
                    "{\"name\":\"preexisting\",\"content\":\"Wiped!\",\"load\":false}", &r);
        assert(!r.ok && strstr(r.output.data, "has not been loaded yet") != NULL);
        pr_tool_result_free(&r);

        /* After load_memory, concurrent external edit on disk MUST block overwrite */
        exec_helper(&tools, "load_memory", "{\"name\":\"preexisting\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        assert(pr_fs_write_atomic(ext_mem, "# Preexisting\n\nUser edited concurrently!\n", 41, false, NULL, NULL) == PR_WRITE_OK);
        exec_helper(&tools, "save_memory",
                    "{\"name\":\"preexisting\",\"content\":\"Clobber!\",\"load\":false}", &r);
        assert(!r.ok && strstr(r.output.data, "modified on disk") != NULL);
        pr_tool_result_free(&r);

        /* Adding to a memory is not reading it: no replacing, editing or deleting afterwards */
        pr_tools_clear_read_stamps(&tools);
        pr_tools_clear_loaded_memories(&tools, true);
        exec_helper(&tools, "save_memory",
                    "{\"name\":\"preexisting\",\"content\":\"Added\",\"append\":true,\"load\":false}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        const char *unread[3][2] = {
            { "save_memory",   "{\"name\":\"preexisting\",\"content\":\"Wiped!\",\"load\":false}" },
            { "edit_memory",   "{\"name\":\"preexisting\",\"old\":\"Added\",\"new\":\"Wiped!\"}" },
            { "delete_memory", "{\"name\":\"preexisting\"}" },
        };
        for (int k = 0; k < 3; k++) {
            exec_helper(&tools, unread[k][0], unread[k][1], &r);
            assert(!r.ok && strstr(r.output.data, "load_memory('preexisting')") != NULL);
            pr_tool_result_free(&r);
        }

        /* Once read, a passage can be corrected or removed. An edit that does not fit changes nothing. */
        static const struct { const char *args, *expect; bool ok; } EDITS[] = {
            { "{\"name\":\"preexisting\",\"old\":\"User edited concurrently!\",\"new\":\"774 files, 774 inodes\"}", "edited", true },
            { "{\"name\":\"preexisting\",\"old\":\"774\",\"new\":\"1\"}", "more than once", false },
            { "{\"name\":\"preexisting\",\"old\":\"791 files\",\"new\":\"1\"}", "load_memory('preexisting')", false },
            { "{\"name\":\"preexisting\",\"old\":\"Added\"}", "requires", false },
            { "{\"name\":\"preexisting\",\"old\":\"\\n\\nAdded\",\"new\":\"\"}", "edited", true },
            { "{\"name\":\"preexisting\",\"old\":\"# Preexisting\\n\\n774 files, 774 inodes\\n\",\"new\":\"\"}", "delete_memory", false },
            { "{\"name\":\"no-such\",\"old\":\"a\",\"new\":\"b\"}", "not found", false },
        };
        exec_helper(&tools, "load_memory", "{\"name\":\"preexisting\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        for (size_t k = 0; k < sizeof(EDITS) / sizeof(EDITS[0]); k++) {
            exec_helper(&tools, "edit_memory", EDITS[k].args, &r);
            assert(r.ok == EDITS[k].ok && strstr(r.output.data, EDITS[k].expect) != NULL);
            pr_tool_result_free(&r);
        }
        exec_helper(&tools, "load_memory", "{\"name\":\"preexisting\"}", &r);
        assert(r.ok && strstr(r.output.data, "# Preexisting\n\n774 files, 774 inodes\n") != NULL);
        assert(strstr(r.output.data, "Added") == NULL);
        pr_tool_result_free(&r);

        /* Deleting: the text leaves the chat too */
        int li = pr_tools_find_loaded_memory(&tools, "preexisting");
        assert(li >= 0);
        tools.loaded_memories[li].in_context = true;
        tools.loaded_memories[li].kv_start = 10;
        tools.loaded_memories[li].kv_end = 20;
        int pending = tools.n_pending_unloads;
        exec_helper(&tools, "delete_memory", "{\"name\":\"preexisting\"}", &r);
        assert(r.ok && access(ext_mem, F_OK) != 0 && tools.n_pending_unloads == pending + 1);
        assert(pr_tools_find_loaded_memory(&tools, "preexisting") < 0);
        pr_tool_result_free(&r);

        /* Oversized existing memory (> 32 KiB) refuses append=true without silently clamping/truncating */
        char big_mem[640];
        snprintf(big_mem, sizeof(big_mem), "%s/oversized.md", tools.memories_dir);
        size_t over_sz = PR_MEMORY_MAX_BYTES + 2048;
        char *over_buf = malloc(over_sz);
        assert(over_buf != NULL);
        memset(over_buf, 'X', over_sz - 1);
        over_buf[over_sz - 1] = '\n';
        assert(pr_fs_write_atomic(big_mem, over_buf, over_sz, true, NULL, NULL) == PR_WRITE_OK);
        free(over_buf);

        exec_helper(&tools, "save_memory",
                    "{\"name\":\"oversized\",\"content\":\"tiny\",\"append\":true,\"load\":false}", &r);
        assert(!r.ok && strstr(r.output.data, "exceeds") != NULL);
        pr_tool_result_free(&r);
        struct stat bst;
        assert(stat(big_mem, &bst) == 0 && (size_t)bst.st_size == over_sz);

        assert(pr_tools_delete_memory(&tools, "oversized"));
        printf("[OK] save_memory Rule 1 (unread/concurrent edit), edit_memory, delete_memory & Rule 2 (> 32 KiB append) guards\n");
    }

    /* 27. Compaction rollback restore failure marks the context lost & honest warning (Rule 3) */
    {
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_cmp_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_compact_rollback_fail = true;

        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc4 = calloc(1, sizeof(PrIpc));
        assert(ipc4 != NULL);
        pr_ipc_init(ipc4, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc4));

        pthread_mutex_lock(&ipc4->mu);
        ipc4->ctx_ready = true;
        ipc4->sys_tokens = 2500;
        ipc4->pos = 15000;
        set_turns(ipc4, 2);
        ipc4->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc4->turns[0].text, "user question", 13);
        ipc4->turns[1].role = PR_TURN_ASSISTANT;
        pr_str_append(&ipc4->turns[1].text, "assistant answer", 16);
        pthread_mutex_unlock(&ipc4->mu);

        pr_ipc_compact(ipc4);
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc4->mu);
            bool busy = ipc4->agent_busy;
            pthread_mutex_unlock(&ipc4->mu);
            if (!busy) break;
            usleep(10000);
        }

        pthread_mutex_lock(&ipc4->mu);
        assert(!ipc4->agent_busy);
        assert(!ipc4->ctx_ready);
        assert(strstr(ipc4->notice, "rollback failed") != NULL);
        pthread_mutex_unlock(&ipc4->mu);

        pr_ipc_destroy(ipc4);
        free(ipc4);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);
        assert(mctx.saw_restore_fail == 1);
        printf("[OK] compaction rollback restore failure marks the context lost with honest warning\n");
    }

    /* 28. Rule 4 PrIpc ownership guards: busy & turn_finished_flag block reset/workspace/sleep/memory changes */
    {
        PrIpc *ipc5 = calloc(1, sizeof(PrIpc));
        assert(ipc5 != NULL);
        pr_ipc_init(ipc5, NULL, "/tmp/pr_test_unused5.sock", tmp_dir);
        set_turns(ipc5, 1);
        ipc5->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc5->turns[0].text, "keep me", 7);

        /* While agent_busy == true, all UI mutations are refused */
        pthread_mutex_lock(&ipc5->mu);
        ipc5->agent_busy = true;
        pthread_mutex_unlock(&ipc5->mu);
        assert(!pr_ipc_reset(ipc5));
        assert(!pr_ipc_set_workspace(ipc5, tmp_dir));
        assert(!pr_ipc_sleep_engine(ipc5));
        assert(!pr_ipc_toggle_memory_load(ipc5, "overview"));
        assert(!pr_ipc_delete_memory(ipc5, "overview"));
        assert(ipc5->n_turns == 1);

        /* While turn_finished_flag == true (1-frame window before UI saves), reset/workspace/sleep still refused */
        pthread_mutex_lock(&ipc5->mu);
        ipc5->agent_busy = false;
        ipc5->turn_finished_flag = true;
        pthread_mutex_unlock(&ipc5->mu);
        assert(!pr_ipc_reset(ipc5));
        assert(!pr_ipc_set_workspace(ipc5, tmp_dir));
        assert(!pr_ipc_sleep_engine(ipc5));
        assert(ipc5->n_turns == 1);

        /* Once idle and saved, reset succeeds */
        pthread_mutex_lock(&ipc5->mu);
        ipc5->turn_finished_flag = false;
        pthread_mutex_unlock(&ipc5->mu);
        assert(pr_ipc_reset(ipc5));
        assert(ipc5->n_turns == 0);

        pr_ipc_destroy(ipc5);
        free(ipc5);
        printf("[OK] Rule 4 PrIpc busy & turn_finished_flag guards block unsafe UI mutations\n");
    }

    /* 29. UTF-8 sanitization in NDJSON + rpc_tokenize failure stops turn (never sends empty tool result) */
    {
        char l1_p[512];
        snprintf(l1_p, sizeof(l1_p), "%s/latin1.txt", tmp_dir);
        FILE *lf = fopen(l1_p, "wb");
        assert(lf != NULL);
        fwrite("Caf\xe9 au lait\n", 1, 13, lf);
        fclose(lf);

        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_u8_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_utf8_and_tok_fail = true;

        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc6 = calloc(1, sizeof(PrIpc));
        assert(ipc6 != NULL);
        pr_ipc_init(ipc6, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc6));
        pthread_mutex_lock(&ipc6->mu);
        ipc6->ctx_ready = true;
        ipc6->sys_tokens = 120;
        ipc6->pos = 120;
        pthread_mutex_unlock(&ipc6->mu);

        assert(pr_ipc_send_user_message(ipc6, "read latin1 file"));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc6->mu);
            bool busy = ipc6->agent_busy;
            pthread_mutex_unlock(&ipc6->mu);
            if (!busy) break;
            usleep(10000);
        }

        pthread_mutex_lock(&ipc6->mu);
        assert(!ipc6->agent_busy);
        assert(strstr(ipc6->notice, "failed to tokenize") != NULL);
        pthread_mutex_unlock(&ipc6->mu);

        pr_ipc_destroy(ipc6);
        free(ipc6);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);

        assert(mctx.saw_utf8_repl >= 1);
        assert(mctx.saw_raw_latin1 == 0);
        assert(mctx.saw_empty_tool_append == 0);
        printf("[OK] Latin-1 sanitized to U+FFFD in NDJSON & rpc_tokenize failure halts cleanly\n");
    }

    /* 30. Chat reset & thread load clear read_stamps; mid-turn compaction KV loss breaks tool loop */
    {
        PrIpc *ipc7 = calloc(1, sizeof(PrIpc));
        assert(ipc7 != NULL);
        pr_ipc_init(ipc7, NULL, "/tmp/pr_test_unused7.sock", tmp_dir);

        /* Chat 1 reads sub/demo.txt -> write_file allowed in chat 1, refused after pr_ipc_reset */
        exec_helper(&ipc7->tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        assert(pr_ipc_reset(ipc7));
        exec_helper(&ipc7->tools, "write_file", "{\"path\":\"sub/demo.txt\",\"content\":\"clobber\"}", &r);
        assert(!r.ok && strstr(r.output.data, "has not been read yet") != NULL);
        pr_tool_result_free(&r);
        exec_helper(&ipc7->tools, "edit_file", "{\"path\":\"sub/demo.txt\",\"old\":\"alpha\",\"new\":\"BETA\"}", &r);
        assert(!r.ok && strstr(r.output.data, "has not been read yet") != NULL);
        pr_tool_result_free(&r);

        /* Opening another saved thread via pr_sessions_load ALSO clears read_stamps */
        PrSessionStore ss7;
        pr_sessions_init(&ss7, ipc7->tools.workspace_real);
        pr_sessions_new_thread(&ss7, "Thread A");
        set_turns(ipc7, 1);
        ipc7->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc7->turns[0].text, "hi", 2);
        assert(pr_sessions_save_active(&ss7, ipc7, NULL, 0));
        char tid_a[48];
        snprintf(tid_a, sizeof(tid_a), "%s", ss7.active_id);

        exec_helper(&ipc7->tools, "read_file", "{\"path\":\"sub/demo.txt\"}", &r);
        assert(r.ok);
        pr_tool_result_free(&r);
        assert(pr_sessions_load(&ss7, tid_a, ipc7));
        exec_helper(&ipc7->tools, "write_file", "{\"path\":\"sub/demo.txt\",\"content\":\"clobber2\"}", &r);
        assert(!r.ok && strstr(r.output.data, "has not been read yet") != NULL);
        pr_tool_result_free(&r);
        pr_ipc_destroy(ipc7);
        free(ipc7);

        /* Mid-turn compaction rollback failure MUST break the tool loop (no 3rd generate on broken KV!) */
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_midc_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_midturn_compact_lost = true;
        snprintf(mctx.sess_ckpt_path, sizeof(mctx.sess_ckpt_path), "%s/sess_guard_test.prckpt", tmp_dir);

        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc8 = calloc(1, sizeof(PrIpc));
        assert(ipc8 != NULL);
        pr_ipc_init(ipc8, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc8));
        pthread_mutex_lock(&ipc8->mu);
        ipc8->ctx_ready = true;
        ipc8->sys_tokens = 2500;
        ipc8->pos = 10000;
        ipc8->max_seq = 65536;
        ipc8->n_pending_gc = 1; /* tool outputs of the previous turn: these positions are wrong once the context is lost */
        ipc8->pending_gc[0] = (PrKvRange){ 40, 90 };
        ipc8->pending_gc_turn_idx = 0;
        pthread_mutex_unlock(&ipc8->mu);
        pr_ipc_set_session_paths(ipc8, mctx.sess_ckpt_path, NULL);

        assert(pr_ipc_send_user_message(ipc8, "list dir and hit mid-turn compact failure"));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc8->mu);
            bool busy = ipc8->agent_busy;
            pthread_mutex_unlock(&ipc8->mu);
            if (!busy) break;
            usleep(10000);
        }

        pthread_mutex_lock(&ipc8->mu);
        assert(!ipc8->agent_busy);
        assert(!ipc8->ctx_ready);
        assert(ipc8->n_pending_gc == 0);
        pthread_mutex_unlock(&ipc8->mu);

        pr_ipc_destroy(ipc8);
        free(ipc8);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);

        /* Exactly 2 generate calls: step 0 tool call + step 1 compaction summary (NOT a 3rd broken-KV step!) */
        assert(mctx.saw_restore_fail == 1);
        assert(mctx.saw_gen_calls == 2);
        assert(mctx.saw_kv_evict == 0);
        assert(mctx.saw_session_ckpt == 0);
        printf("[OK] reset/load clear read_stamps & mid-turn compaction KV loss halts tool loop\n");
    }

    /* 31. Engine done(reason:"error") marks the context lost, skips tool_gc & session ckpt */
    {
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_gerr_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_gen_reason_error = true;
        snprintf(mctx.sess_ckpt_path, sizeof(mctx.sess_ckpt_path), "%s/gerr_sess.prckpt", tmp_dir);

        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc9 = calloc(1, sizeof(PrIpc));
        assert(ipc9 != NULL);
        pr_ipc_init(ipc9, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc9));
        pthread_mutex_lock(&ipc9->mu);
        ipc9->ctx_ready = true;
        ipc9->sys_tokens = 2500;
        ipc9->pos = 10000;
        ipc9->n_pending_gc = 1;
        ipc9->pending_gc[0] = (PrKvRange){ 40, 90 };
        pthread_mutex_unlock(&ipc9->mu);
        pr_ipc_set_session_paths(ipc9, mctx.sess_ckpt_path, NULL);

        assert(pr_ipc_send_user_message(ipc9, "trigger generation error"));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc9->mu);
            bool busy = ipc9->agent_busy;
            pthread_mutex_unlock(&ipc9->mu);
            if (!busy) break;
            usleep(10000);
        }

        pthread_mutex_lock(&ipc9->mu);
        assert(!ipc9->agent_busy);
        assert(!ipc9->ctx_ready);
        assert(ipc9->n_pending_gc == 0);
        assert(strstr(ipc9->notice, "Engine error") != NULL);
        pthread_mutex_unlock(&ipc9->mu);

        pr_ipc_destroy(ipc9);
        free(ipc9);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);

        assert(mctx.saw_kv_evict == 0);
        assert(mctx.saw_session_ckpt == 0);
        printf("[OK] done(reason=error) marks the context lost and skips tool_gc/checkpoint\n");
    }

    /* What the top bar says follows from the state alone */
    {
        PrIpc *a = calloc(1, sizeof(*a));
        assert(a);
        char txt[128];
        set_turns(a, 1);
        PrTurn *at = &a->turns[0];
        at->role = PR_TURN_ASSISTANT;
        at->active_think_idx = -1;
        #define SAYS(want) do { pr_ipc_activity_locked(a, txt, sizeof(txt)); \
            if (strcmp(txt, want) != 0) { fprintf(stderr, "got '%s', want '%s'\n", txt, want); assert(0); } } while (0)
        SAYS("Asleep");
        a->state = PR_CONN_SPAWNING;   SAYS("Loading the model");
        a->state = PR_CONN_READY;      SAYS("Ready");
        a->agent_busy = true;
        a->state = PR_CONN_PREFILLING; SAYS("Reading");
        a->read_done = 999; a->read_total = 1234567; SAYS("Reading · 999 / 1,234,567 tokens");
        a->doing = "Compacting the chat"; a->read_total = 0; SAYS("Compacting the chat");
        a->state = PR_CONN_STREAMING;  SAYS("Compacting the chat");
        a->doing = NULL;               SAYS("Writing");
        a->last_tok_s = 14.2f; at->active_think_idx = 0; SAYS("Thinking · 14 tok/s");
        PrToolExec te = { .name = "grep" };
        at->tool_execs = &te; at->n_tool_execs = 1;
        a->state = PR_CONN_TOOL_EXEC;  SAYS("Running grep");
        a->cancel_requested = true;    SAYS("Stopping");
        #undef SAYS
        free(a);
        printf("[OK] the top bar text follows from the state\n");
    }

    /* 32. context_overflow keeps KV intact; prefill_image_failed marks the context lost & stops turn */
    {
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_ov_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_overflow_and_img_fail = true;

        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc10 = calloc(1, sizeof(PrIpc));
        assert(ipc10 != NULL);
        pr_ipc_init(ipc10, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc10));
        pthread_mutex_lock(&ipc10->mu);
        ipc10->ctx_ready = true;
        ipc10->sys_tokens = 120;
        ipc10->pos = 120;
        pthread_mutex_unlock(&ipc10->mu);

        /* Case A: append returns context_overflow -> the context stays valid */
        assert(pr_ipc_send_user_message(ipc10, "too long message"));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc10->mu);
            bool busy = ipc10->agent_busy;
            pthread_mutex_unlock(&ipc10->mu);
            if (!busy) break;
            usleep(10000);
        }
        pthread_mutex_lock(&ipc10->mu);
        assert(!ipc10->agent_busy);
        assert(ipc10->ctx_ready);
        assert(strstr(ipc10->notice, "context_overflow") != NULL);
        ipc10->turn_finished_flag = false;
        pthread_mutex_unlock(&ipc10->mu);

        /* Case B: append_image returns prefill_image_failed -> context lost and no generate runs */
        char img_p[512];
        snprintf(img_p, sizeof(img_p), "%s/chart.png", tmp_dir);
        assert(pr_ipc_send_user_message_ex(ipc10, "describe image", img_p, 0));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc10->mu);
            bool busy = ipc10->agent_busy;
            pthread_mutex_unlock(&ipc10->mu);
            if (!busy) break;
            usleep(10000);
        }
        pthread_mutex_lock(&ipc10->mu);
        assert(!ipc10->agent_busy);
        assert(!ipc10->ctx_ready);
        assert(strstr(ipc10->notice, "image prefill") != NULL);
        pthread_mutex_unlock(&ipc10->mu);

        pr_ipc_destroy(ipc10);
        free(ipc10);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);
        assert(mctx.saw_gen_calls == 0);
        printf("[OK] context_overflow preserves KV & prefill_image_failed marks the context lost and halts\n");
    }

    /* 33. sync_session_kv skips oversized turn without dropping Turn 1; session .prckpt LRU caps at 3 */
    {
        /* Part A: replay from transcript with an oversized turn in the middle still replays Turn 1 */
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_rep_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_replay_skip_oversized = true;
        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc11 = calloc(1, sizeof(PrIpc));
        assert(ipc11 != NULL);
        pr_ipc_init(ipc11, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc11));

        /* Build transcript at 8K max_seq (char_budget = 16 KB):
         *   Turn 0: large 10 KB message that FITS (> char_budget/2, <= char_budget) -> MUST be kept!
         *   Turn 1: normal reply -> MUST be kept!
         *   Turn 2: huge 20 KB message (> char_budget) -> MUST be skipped without dropping Turn 0!
         *   Turn 3: diagnostic reply paired with skipped Turn 2 -> skipped cleanly. */
        pthread_mutex_lock(&ipc11->mu);
        ipc11->max_seq = 8192;
        set_turns(ipc11, 4);
        ipc11->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc11->turns[0].text, "KEEP_TURN_ONE_MARKER ", 21);
        char pad[1024];
        memset(pad, 'A', sizeof(pad));
        for (int pi = 0; pi < 10; pi++) pr_str_append(&ipc11->turns[0].text, pad, sizeof(pad));
        ipc11->turns[1].role = PR_TURN_ASSISTANT;
        pr_str_append(&ipc11->turns[1].text, "reply one", 9);
        ipc11->turns[2].role = PR_TURN_USER;
        pr_str_append(&ipc11->turns[2].text, "OVERSIZED_PAYLOAD_MARKER ", 25);
        memset(pad, 'Z', sizeof(pad));
        for (int pi = 0; pi < 20; pi++) pr_str_append(&ipc11->turns[2].text, pad, sizeof(pad));
        ipc11->turns[3].role = PR_TURN_ASSISTANT;
        pr_str_append(&ipc11->turns[3].text, "[Model ended turn without a text reply]", 39);
        pthread_mutex_unlock(&ipc11->mu);

        assert(pr_ipc_send_user_message(ipc11, "normal follow-up"));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc11->mu);
            bool busy = ipc11->agent_busy;
            pthread_mutex_unlock(&ipc11->mu);
            if (!busy) break;
            usleep(10000);
        }
        pr_ipc_destroy(ipc11);
        free(ipc11);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);

        assert(mctx.saw_turn1_replayed >= 1);
        assert(mctx.saw_oversized_replayed == 0);

        /* Part B: saving 5 threads with .prckpt files keeps only the 3 newest .prckpt files & all 5 .json files */
        char lru_vault[512];
        snprintf(lru_vault, sizeof(lru_vault), "%s/lru_vault", tmp_dir);
        mkdir(lru_vault, 0755);
        PrIpc *ipc12 = calloc(1, sizeof(PrIpc));
        assert(ipc12 != NULL);
        pr_ipc_init(ipc12, NULL, "/tmp/pr_test_unused12.sock", lru_vault);
        ipc12->pos = 100;
        set_turns(ipc12, 1);
        ipc12->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc12->turns[0].text, "thread body", 11);

        PrSessionStore ss_lru;
        pr_sessions_init(&ss_lru, ipc12->tools.workspace_real);
        char ckpts[5][1024];
        for (int ti = 0; ti < 5; ti++) {
            char ttl[32];
            snprintf(ttl, sizeof(ttl), "LRU Thread %d", ti);
            pr_sessions_new_thread(&ss_lru, ttl);
            assert(pr_sessions_save_active(&ss_lru, ipc12, ckpts[ti], sizeof(ckpts[ti])));
            uint32_t hdr[3] = { 0x54504B43U, 1u, 100u };
            assert(pr_fs_write_atomic(ckpts[ti], hdr, sizeof(hdr), true, NULL, NULL) == PR_WRITE_OK);
            usleep(20000); /* distinct mtime_nsec order */
        }
        /* Trigger one more save on thread 4 so pruning sees all 5 .prckpt files */
        assert(pr_sessions_save_active(&ss_lru, ipc12, NULL, 0));
        assert(ss_lru.count == 5);
        int hot_ckpts = 0;
        for (int ti = 0; ti < 5; ti++) {
            if (access(ckpts[ti], F_OK) == 0) hot_ckpts++;
        }
        assert(hot_ckpts == 3);
        assert(access(ckpts[0], F_OK) != 0 && access(ckpts[1], F_OK) != 0);
        assert(access(ckpts[2], F_OK) == 0 && access(ckpts[3], F_OK) == 0 && access(ckpts[4], F_OK) == 0);
        pr_ipc_destroy(ipc12);
        free(ipc12);
        printf("[OK] sync_session_kv skips oversized turns & .prckpt LRU prunes oldest beyond 3\n");
    }

    /* 34. Engine flush_pending_failed error marks the context lost & clears loaded memories (Rule 6) */
    {
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_fpf_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_flush_pending_fail = true;
        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc13 = calloc(1, sizeof(PrIpc));
        assert(ipc13 != NULL);
        pr_ipc_init(ipc13, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc13));
        pthread_mutex_lock(&ipc13->mu);
        ipc13->ctx_ready = true;
        ipc13->pos = 500;
        pthread_mutex_unlock(&ipc13->mu);

        pr_ipc_set_session_paths(ipc13, "/tmp/unused_fpf.prckpt", NULL);
        assert(pr_ipc_send_user_message(ipc13, "flush fails"));
        for (int wait_i = 0; wait_i < 100; wait_i++) {
            pthread_mutex_lock(&ipc13->mu);
            bool lost = !ipc13->agent_busy;
            pthread_mutex_unlock(&ipc13->mu);
            if (lost) break;
            usleep(10000);
        }
        pthread_mutex_lock(&ipc13->mu);
        assert(!ipc13->ctx_ready);
        assert(strstr(ipc13->notice, "flushing pending token") != NULL);
        pthread_mutex_unlock(&ipc13->mu);

        pr_ipc_destroy(ipc13);
        free(ipc13);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);
        printf("[OK] flush_pending_failed marks the context lost & invalidates damaged KV\n");
    }

    /* 35. sync_session_kv token-budget overflow keeps NEWEST turns and drops OLDEST turns;
     *     an oversized user turn is dropped together with its reply (never an answer without its question) */
    for (int big_case = 0; big_case < 2; big_case++) {
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_new_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_replay_newest_first = true;
        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc14 = calloc(1, sizeof(PrIpc));
        assert(ipc14 != NULL);
        pr_ipc_init(ipc14, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc14));

        /* max_seq=1200, base pos=120 => max_replay_toks = 56.
         * Each turn tokenizes to 21-22 tokens; 2 turns fit (43 <= 56), 3 turns don't (64 > 56).
         * big_case=0: must keep NEW_TURN_USER + NEW_TURN_ASST and drop OLD_TURN_USER + OLD_TURN_ASST.
         * big_case=1: BIG_TURN_USER (60 toks) can never fit, so BIG_TURN_ASST goes too, and the
         *             budget it used is given back so both OLD turns fit again. */
        pthread_mutex_lock(&ipc14->mu);
        ipc14->max_seq = 1200;
        set_turns(ipc14, 4);
        ipc14->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc14->turns[0].text, "OLD_TURN_USER", 13);
        ipc14->turns[1].role = PR_TURN_ASSISTANT;
        pr_str_append(&ipc14->turns[1].text, "OLD_TURN_ASST", 13);
        ipc14->turns[2].role = PR_TURN_USER;
        pr_str_append(&ipc14->turns[2].text, big_case ? "BIG_TURN_USER" : "NEW_TURN_USER", 13);
        ipc14->turns[3].role = PR_TURN_ASSISTANT;
        pr_str_append(&ipc14->turns[3].text, big_case ? "BIG_TURN_ASST" : "NEW_TURN_ASST", 13);
        pthread_mutex_unlock(&ipc14->mu);

        assert(pr_ipc_send_user_message(ipc14, "follow-up"));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc14->mu);
            bool busy = ipc14->agent_busy;
            pthread_mutex_unlock(&ipc14->mu);
            if (!busy) break;
            usleep(10000);
        }

        pthread_mutex_lock(&ipc14->mu);
        const PrTurn *reply = &ipc14->turns[ipc14->n_turns - 1];
        assert(reply->generated == 1);
        assert(reply->text.data && strcmp(reply->text.data, "ok\xEF\xBF\xBD") == 0);
        pthread_mutex_unlock(&ipc14->mu);

        pr_ipc_destroy(ipc14);
        free(ipc14);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);

        if (big_case) {
            assert(mctx.saw_big_tok_appended == 0);
            assert(mctx.saw_old_pair_appended >= 1);
            printf("[OK] sync_session_kv drops the reply together with an oversized user turn\n");
        } else {
            assert(mctx.saw_newest_tok_appended >= 1);
            assert(mctx.saw_oldest_tok_appended == 0);
            printf("[OK] sync_session_kv token-budget overflow keeps newest turns & drops oldest\n");
        }
    }

    /* 36. Whenever the base prompt has to be rebuilt, the chat is replayed after it:
     *     the engine died and came back, or read-only / tools was switched mid-chat */
    for (int cause = 0; cause < 3; cause++) {
        char sock_p[104];
        snprintf(sock_p, sizeof(sock_p), "/tmp/pr_mock_forget_%d.sock", (int)getpid());
        unlink(sock_p);
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(lfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_p);
        assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(lfd, 1) == 0);

        MockRestoreFailCtx mctx = {0};
        mctx.listen_fd = lfd;
        mctx.mode_replay_skip_oversized = true;
        pthread_t sth;
        assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);

        PrIpc *ipc15 = calloc(1, sizeof(PrIpc));
        assert(ipc15 != NULL);
        pr_ipc_init(ipc15, NULL, sock_p, tmp_dir);
        assert(pr_ipc_connect(ipc15));
        usleep(100000);

        pthread_mutex_lock(&ipc15->mu);
        ipc15->pos = 500;
        ipc15->ctx_ready = true;
        set_turns(ipc15, 2);
        ipc15->turns[0].role = PR_TURN_USER;
        pr_str_append(&ipc15->turns[0].text, "KEEP_TURN_ONE_MARKER", 20);
        ipc15->turns[1].role = PR_TURN_ASSISTANT;
        pr_str_append(&ipc15->turns[1].text, "first reply", 11);
        pthread_mutex_unlock(&ipc15->mu);

        if (cause == 0) {
            pthread_mutex_lock(&ipc15->mu);
            shutdown(ipc15->sock_fd, SHUT_RDWR);
            pthread_mutex_unlock(&ipc15->mu);
            pthread_join(sth, NULL);
            bool offline = false;
            for (int wait_i = 0; wait_i < 200 && !offline; wait_i++) {
                usleep(10000);
                pthread_mutex_lock(&ipc15->mu);
                offline = (ipc15->sock_fd < 0);
                pthread_mutex_unlock(&ipc15->mu);
            }
            assert(offline);
            /* The saved state on disk is still good: nothing may overwrite it with the new engine's */
            assert(!ipc15->ctx_ready);
            assert(pthread_create(&sth, NULL, mock_restore_fail_server, &mctx) == 0);
            assert(pr_ipc_connect(ipc15));
        } else if (cause == 1) {
            pr_ipc_set_read_only(ipc15, true);
        } else {
            pr_ipc_set_tools_enabled(ipc15, false);
        }

        assert(pr_ipc_send_user_message(ipc15, "follow-up"));
        for (int wait_i = 0; wait_i < 200; wait_i++) {
            pthread_mutex_lock(&ipc15->mu);
            bool busy = ipc15->agent_busy;
            pthread_mutex_unlock(&ipc15->mu);
            if (!busy) break;
            usleep(10000);
        }
        pr_ipc_destroy(ipc15);
        free(ipc15);
        pthread_join(sth, NULL);
        close(lfd);
        unlink(sock_p);
        if (mctx.saw_turn1_replayed < 1) {
            fprintf(stderr, "[FAIL] chat not replayed after base rebuild (cause %d)\n", cause);
            return 1;
        }
    }
    printf("[OK] chat is replayed after an engine crash, a read-only switch and a tools switch\n");

    pr_tools_destroy(&tools);

    /* Cleanup temp dirs */
    char rm_cmd[900];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s' '%s'", tmp_dir, tools.scratch_dir);
    (void)system(rm_cmd);
    unsetenv("PR_APP_DATA_DIR");

    printf("[PASS] all app tool, parser, memory, and bg-job tests passed!\n");
    return 0;
}
