#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "pr_tools.h"
#include "pr_web.h"

static PrWebDecision deny_all_cb(void *ud, const char *action, const char *target) {
    int *cnt = (int *)ud;
    (*cnt)++;
    (void)action;
    (void)target;
    return PR_WEB_DENY;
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

    /* 3. Create isolated temp workspace */
    char tmp_dir[] = "/tmp/pr_tools_test_XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);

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

    /* 9. Persistent notes + system prompt inclusion */
    exec_helper(&tools, "save_note",
                "{\"name\":\"overview\",\"title\":\"Test Overview\",\"content\":\"Key fact: BETA_DELTA\"}", &r);
    assert(r.ok && tools.notes_dirty);
    pr_tool_result_free(&r);

    exec_helper(&tools, "list_notes", "{}", &r);
    assert(r.ok && strstr(r.output.data, "overview") != NULL);
    pr_tool_result_free(&r);

    exec_helper(&tools, "read_note", "{\"name\":\"overview\"}", &r);
    assert(r.ok && strstr(r.output.data, "BETA_DELTA") != NULL);
    pr_tool_result_free(&r);

    PrBuf sysp = {0};
    pr_tools_build_system_prompt(&tools, &sysp);
    assert(sysp.data && strstr(sysp.data, "SAVED NOTE: overview") != NULL);
    pr_buf_free(&sysp);
    printf("[OK] persistent notes + system prompt injection\n");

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

    pr_tools_destroy(&tools);
    pr_web_destroy(web);

    /* Cleanup temp dirs */
    char rm_cmd[600];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s' '%s'", tmp_dir, tools.research_dir);
    (void)system(rm_cmd);

    printf("[PASS] all app tool, parser, notes, bg-job, and browser-gate tests passed!\n");
    return 0;
}
