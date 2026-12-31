# Poisson Rouge — C11 + Objective-C (-fobjc-arc) + Metal 4 Makefile
# Always uses Apple Clang (`xcrun clang`) so macOS 26.2 SDK / Metal 4 / ARC work cleanly.

CC       := xcrun clang
METAL    := xcrun -n --toolchain Metal metal
METALLIB := xcrun -n --toolchain Metal metallib

BUILD     := build
RUN_BIN    = $(if $(filter /%,$(1)),$(1),./$(1))
CFLAGS    := -std=c11 -O2 -g -Wall -Wextra -Iinclude
OBJCFLAGS := -fobjc-arc -O2 -g -Wall -Wextra -Iinclude
LDFLAGS   := -framework Foundation -framework Metal -lm

# M1: Memory & I/O harness
M1_C_SRCS := src/vm_slab.c src/cache.c bench/bench_io_cache.c
M1_M_SRCS := src/metal_backend.m
M1_OBJS   := $(patsubst %.c,$(BUILD)/%.o,$(M1_C_SRCS)) $(patsubst %.m,$(BUILD)/%.o,$(M1_M_SRCS))
M1_BIN    := $(BUILD)/bench_io_cache
M1_SHADER := $(BUILD)/bench_kernels.metallib

# M2: Core NemoChonk Metal 4 kernels & parity suite
M2_C_SRCS := bench/test_kernels.c
M2_M_SRCS := src/metal_backend.m src/metal_kernels.m
M2_OBJS   := $(patsubst %.c,$(BUILD)/%.o,$(M2_C_SRCS)) $(patsubst %.m,$(BUILD)/%.o,$(M2_M_SRCS))
M2_BIN    := $(BUILD)/test_kernels
M2_SHADER := $(BUILD)/nemochonk_kernels.metallib

# M3: Full 44-Block Inference Engine
M3_C_SRCS := src/vm_slab.c src/cache.c src/tokenizer.c src/model.c src/server.c src/main.c
M3_M_SRCS := src/metal_backend.m src/metal_kernels.m src/vision.m
M3_OBJS   := $(patsubst %.c,$(BUILD)/%.o,$(M3_C_SRCS)) $(patsubst %.m,$(BUILD)/%.o,$(M3_M_SRCS))
M3_BIN    := $(BUILD)/poisson_rouge
M3_LDFLAGS := $(LDFLAGS) -framework ImageIO -framework CoreGraphics

# Tokenizer test binary
TOK_OBJS  := $(BUILD)/src/tokenizer.o $(BUILD)/src/metal_backend.o $(BUILD)/bench/test_tokenizer.o
TOK_BIN   := $(BUILD)/test_tokenizer

# Expert cache under memory pressure
STRESS_OBJS := $(BUILD)/src/vm_slab.o $(BUILD)/src/cache.o $(BUILD)/src/metal_backend.o $(BUILD)/bench/test_cache_stress.o
STRESS_BIN  := $(BUILD)/test_cache_stress

# Native macOS RAD-style Desktop App (C11 + ObjC ARC + Metal + CoreText)
APP_CORE_C_SRCS := app/pr_fs.c app/pr_ui.c app/pr_tools.c app/pr_ipc.c app/pr_vault.c app/pr_editor.c app/pr_sessions.c app/pr_app.c
APP_C_SRCS := $(APP_CORE_C_SRCS) app/pr_app_main.c
APP_M_SRCS := app/pr_platform_mac.m
APP_CORE_OBJS := $(patsubst %.c,$(BUILD)/%.o,$(APP_CORE_C_SRCS)) $(patsubst %.m,$(BUILD)/%.o,$(APP_M_SRCS))
APP_OBJS   := $(patsubst %.c,$(BUILD)/%.o,$(APP_C_SRCS)) $(patsubst %.m,$(BUILD)/%.o,$(APP_M_SRCS))
APP_BIN    := $(BUILD)/poisson_rouge_app
INSPECT_BIN := $(BUILD)/inspect_ui
APP_SHADER := $(BUILD)/ui_rect.metallib
APP_LDFLAGS := -framework Cocoa -framework CoreServices -framework Metal -framework QuartzCore -framework CoreText -framework ImageIO -framework Foundation -lm -lpthread

HEADERS   := include/shared_types.h include/model_format.h include/metal_backend.h \
             include/metal_backend_internal.h include/metal_kernels.h include/vm_slab.h \
             include/cache.h include/tokenizer.h include/model.h include/server.h include/vision.h \
             app/pr_fs.h app/pr_ui_types.h app/pr_platform.h app/pr_ui.h app/pr_tools.h \
             app/pr_ipc.h app/pr_vault.h app/pr_editor.h app/pr_sessions.h app/pr_app.h

.PHONY: all app inspect-ui clean asan tsan check test-kernels test-tokenizer test-python test-server test-vision test-app-tools test-app-context test-app-tools-asan test-app-tools-tsan test-app-e2e test-cache-stress smoke-44 smoke-44-mxfp8 fetch-weights repack repack-mxfp8 repack-fp4-trunk repack-mtp repack-vision

all: $(M1_BIN) $(M1_SHADER) $(M2_BIN) $(M2_SHADER) $(M3_BIN) $(TOK_BIN)

app: $(APP_BIN) $(M3_BIN) $(M2_SHADER)
	@if $(METAL) -v >/dev/null 2>&1; then $(MAKE) $(APP_SHADER); else echo "[app] using runtime Metal shader compilation (shaders/ui_rect.metal)"; fi

$(BUILD)/%.o: %.c $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Iapp -c $< -o $@

$(BUILD)/%.o: %.m $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -Iapp -c $< -o $@

$(APP_BIN): $(APP_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(APP_OBJS) $(APP_LDFLAGS) -o $@

$(INSPECT_BIN): $(APP_CORE_OBJS) $(BUILD)/tools/inspect_ui.o
	@mkdir -p $(dir $@)
	$(CC) $(APP_CORE_OBJS) $(BUILD)/tools/inspect_ui.o $(APP_LDFLAGS) -o $@

inspect-ui: $(INSPECT_BIN)
	$(call RUN_BIN,$(INSPECT_BIN)) /tmp/pr_inspect_ui all 2

$(M1_BIN): $(M1_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(M1_OBJS) $(LDFLAGS) -o $@

$(M2_BIN): $(M2_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(M2_OBJS) $(LDFLAGS) -o $@

$(M3_BIN): $(M3_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(M3_OBJS) $(M3_LDFLAGS) -o $@

$(BUILD)/test_vision: $(BUILD)/src/vision.o $(BUILD)/bench/test_vision.o
	@mkdir -p $(dir $@)
	$(CC) $(BUILD)/src/vision.o $(BUILD)/bench/test_vision.o $(M3_LDFLAGS) -o $@

test-vision: $(BUILD)/test_vision
	python3 tools/test_vision_parity.py $(BUILD)/test_vision

$(TOK_BIN): $(TOK_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(TOK_OBJS) $(LDFLAGS) -o $@

$(BUILD)/%.air: shaders/%.metal include/shared_types.h
	@mkdir -p $(dir $@)
	$(METAL) -std=metal4.0 -O2 -Iinclude -c $< -o $@

$(BUILD)/%.metallib: $(BUILD)/%.air
	$(METALLIB) $< -o $@

test-kernels: $(M2_BIN) $(M2_SHADER)
	PR_KERNELS_METALLIB=$(M2_SHADER) $(call RUN_BIN,$(M2_BIN))

$(STRESS_BIN): $(STRESS_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(STRESS_OBJS) $(LDFLAGS) -lpthread -o $@

# Writes a 1.3 GB temporary experts file and deletes it afterwards
test-cache-stress: $(STRESS_BIN) $(M1_SHADER)
	$(call RUN_BIN,$(STRESS_BIN)) $(M1_SHADER) $(BUILD)/stress_experts.bin 15

test-tokenizer: $(TOK_BIN)
	$(call RUN_BIN,$(TOK_BIN)) weights/hf/tekken.json

test-python:
	python3 tools/repack.py --self-test

$(BUILD)/test_app_tools: $(BUILD)/app/pr_fs.o $(BUILD)/app/pr_tools.o $(BUILD)/app/pr_vault.o $(BUILD)/app/pr_sessions.o $(BUILD)/app/pr_ipc.o $(BUILD)/bench/test_app_tools.o
	$(CC) $(BUILD)/app/pr_fs.o $(BUILD)/app/pr_tools.o $(BUILD)/app/pr_vault.o $(BUILD)/app/pr_sessions.o $(BUILD)/app/pr_ipc.o $(BUILD)/bench/test_app_tools.o -lpthread -o $@

test-app-tools: $(BUILD)/test_app_tools
	$(call RUN_BIN,$(BUILD)/test_app_tools)

CONTEXT_OBJS := $(BUILD)/app/pr_fs.o $(BUILD)/app/pr_tools.o $(BUILD)/app/pr_vault.o $(BUILD)/app/pr_sessions.o $(BUILD)/app/pr_ipc.o $(BUILD)/bench/test_app_context.o

$(BUILD)/test_app_context: $(CONTEXT_OBJS)
	$(CC) $(CONTEXT_OBJS) -lpthread -o $@

# What the engine holds at each reply: crashes, failed saves, Stop, chat switches, compaction
test-app-context: $(BUILD)/test_app_context
	$(call RUN_BIN,$(BUILD)/test_app_context)

# Same tests under sanitizers, in their own build folders. Any report fails the run.
test-app-tools-asan:
	$(MAKE) BUILD=$(BUILD)/asan CC="$(CC) -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer" test-app-tools test-app-context

test-app-tools-tsan:
	$(MAKE) BUILD=$(BUILD)/tsan CC="$(CC) -fsanitize=thread -fno-omit-frame-pointer" test-app-tools test-app-context

$(BUILD)/test_app_e2e: $(BUILD)/app/pr_fs.o $(BUILD)/app/pr_ipc.o $(BUILD)/app/pr_tools.o $(BUILD)/bench/test_app_e2e.o
	$(CC) $(BUILD)/app/pr_fs.o $(BUILD)/app/pr_ipc.o $(BUILD)/app/pr_tools.o $(BUILD)/bench/test_app_e2e.o -lpthread -o $(BUILD)/test_app_e2e

test-app-e2e: $(BUILD)/test_app_e2e $(M3_BIN) $(M2_SHADER)
	python3 tools/make_synth_model.py $(BUILD)/synth_e2e 262144 96
	python3 -c 'import subprocess,time,os; s="/tmp/pr_make_e2e.sock"; (os.unlink(s) if os.path.exists(s) else None); p=subprocess.Popen(["./build/poisson_rouge","--model-dir","build/synth_e2e","--metallib","build/nemochonk_kernels.metallib","--tekken","weights/hf/tekken.json","--max-seq","8192","--chunks","1","--allow-missing-experts","--serve-sock",s]); [time.sleep(0.05) for _ in range(200) if not os.path.exists(s)]; rc=subprocess.call(["./build/test_app_e2e",s,"."]); p.terminate(); p.wait(); (os.unlink(s) if os.path.exists(s) else None); raise SystemExit(rc)'
	rm -rf $(BUILD)/synth_e2e

test-server: $(M3_BIN) $(M2_SHADER)
	python3 tools/make_synth_model.py $(BUILD)/synth_server 8192 96
	python3 tools/pr_client.py --test-server --binary $(M3_BIN) --model-dir $(BUILD)/synth_server --metallib $(M2_SHADER)
	rm -rf $(BUILD)/synth_server

smoke-44: $(M3_BIN) $(M2_SHADER)
	python3 tools/make_synth_model.py $(BUILD)/synth_model 8192 96
	$(call RUN_BIN,$(M3_BIN)) --model-dir $(BUILD)/synth_model --metallib $(M2_SHADER) --tokens 4 --chunks 1 --max-seq 256 --prompt-ids 1,2,3 --allow-missing-experts
	$(call RUN_BIN,$(M3_BIN)) --model-dir $(BUILD)/synth_model --metallib $(M2_SHADER) --chunks 1 --max-seq 256 --verify-features --allow-missing-experts
	rm -rf $(BUILD)/synth_model

smoke-44-mxfp8: $(M3_BIN) $(M2_SHADER)
	uv run --no-project --with numpy python3 tools/make_synth_model.py $(BUILD)/synth_mxfp8 8192 96 --mxfp8
	$(call RUN_BIN,$(M3_BIN)) --model-dir $(BUILD)/synth_mxfp8 --metallib $(M2_SHADER) --tokens 4 --chunks 1 --max-seq 256 --prompt-ids 1,2,3 --allow-missing-experts
	$(call RUN_BIN,$(M3_BIN)) --model-dir $(BUILD)/synth_mxfp8 --metallib $(M2_SHADER) --chunks 1 --max-seq 256 --verify-features --allow-missing-experts
	rm -rf $(BUILD)/synth_mxfp8

fetch-weights:
	bash tools/fetch_weights.sh

repack:
	python3 tools/repack.py --src weights/hf --out weights/repacked

repack-mxfp8:
	uv run --no-project --with numpy python3 tools/repack.py --src weights/hf --out weights/repacked-mxfp8 --trunk-dtype mxfp8

repack-fp4-trunk:
	uv run --no-project --with numpy python3 tools/repack.py --src weights/hf --out weights/repacked-fp4-trunk \
		--trunk-dtype mxfp8 --lm-head-dtype mxfp8 --fp4-families ffn,gdp --fp4-mode fp4_f16

repack-mtp:
	uv run --no-project --with numpy python3 tools/repack.py --src weights/hf --out weights/repacked-fp4-trunk \
		--trunk-dtype mxfp8 --mtp-only

repack-vision:
	python3 tools/repack.py --src weights/hf --out weights/repacked-fp4-trunk --vision-only

check: all test-kernels test-cache-stress smoke-44 smoke-44-mxfp8 test-server test-python test-tokenizer
	@echo "ALL CHECKS PASSED"

asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="$(CFLAGS) -fsanitize=address -fno-omit-frame-pointer" \
	        OBJCFLAGS="$(OBJCFLAGS) -fsanitize=address -fno-omit-frame-pointer" \
	        LDFLAGS="$(LDFLAGS) -fsanitize=address"

tsan:
	$(MAKE) clean
	$(MAKE) CFLAGS="$(CFLAGS) -fsanitize=thread -fno-omit-frame-pointer" \
	        OBJCFLAGS="$(OBJCFLAGS) -fsanitize=thread -fno-omit-frame-pointer" \
	        LDFLAGS="$(LDFLAGS) -fsanitize=thread"

clean:
	rm -rf $(BUILD)
