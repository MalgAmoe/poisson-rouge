// Poisson Rouge — Thin Native macOS Desktop Launcher

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pr_app.h"

static void on_app_quit(void *ud) {
    PrApp *app = (PrApp *)ud;
    if (app) pr_app_destroy(app);
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --dir PATH       Folder to open (default: the last one)\n"
            "  --read-only      Start in Read-Only mode: Nano can't change files\n"
            "  --no-tools       Start with Nano's tools off\n"
            "  --spawn          Start the engine right away\n"
            "  --sock PATH      Engine socket (default: /tmp/poisson-rouge.sock)\n"
            "  --max-tokens N   Longest reply, in tokens\n"
            "  --max-seq N      Context size of the engine the app starts, 4096 to 131072 tokens\n",
            prog);
}

int main(int argc, char **argv) {
    PrAppConfig cfg = {
        .workspace_root = NULL,
        .sock_path = "/tmp/poisson-rouge.sock",
        .auto_connect = true,
    };

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            cfg.workspace_root = argv[++i];
        } else if (strcmp(argv[i], "--sock") == 0 && i + 1 < argc) {
            cfg.sock_path = argv[++i];
        } else if (strcmp(argv[i], "--spawn") == 0) {
            cfg.auto_spawn = true;
        } else if (strcmp(argv[i], "--read-only") == 0) {
            cfg.read_only = true;
        } else if (strcmp(argv[i], "--no-tools") == 0) {
            cfg.no_tools = true;
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            cfg.max_tokens_override = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
            cfg.max_seq_override = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option, or its value is missing: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    PrWindowConfig wcfg = {
        .title = "Poisson Rouge — Local Workbench",
        .width = 1480,
        .height = 920,
        .metallib_path = "build/ui_rect.metallib",
    };
    PrPlatform *plat = pr_plat_create(&wcfg);
    if (!plat) return 1;

    PrApp *app = calloc(1, sizeof(*app));
    if (!app) {
        pr_plat_destroy(plat);
        return 1;
    }

    pr_app_init(app, plat, &cfg);
    pr_plat_set_quit_handler(plat, on_app_quit, app);
    pr_plat_run(plat, pr_app_frame, app);

    pr_plat_set_quit_handler(plat, NULL, NULL);
    pr_app_destroy(app);
    free(app);
    pr_plat_destroy(plat);
    return 0;
}
