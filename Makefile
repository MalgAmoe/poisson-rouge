# Poisson Rouge — C11 + Objective-C (-fobjc-arc) + Metal 4 Makefile
# Always uses Apple Clang (`xcrun clang`) so macOS 26.2 SDK / Metal 4 / ARC work cleanly.

CC       := xcrun clang
METAL    := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib

BUILD     := build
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
M2_M_SRCS := src/metal_kernels.m
M2_OBJS   := $(patsubst %.c,$(BUILD)/%.o,$(M2_C_SRCS)) $(patsubst %.m,$(BUILD)/%.o,$(M2_M_SRCS))
M2_BIN    := $(BUILD)/test_kernels
M2_SHADER := $(BUILD)/nemochonk_kernels.metallib

.PHONY: all clean asan tsan test-kernels

all: $(M1_BIN) $(M1_SHADER) $(M2_BIN) $(M2_SHADER)

$(BUILD)/%.o: %.c include/shared_types.h include/metal_backend.h include/metal_kernels.h include/vm_slab.h include/cache.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.m include/shared_types.h include/metal_backend.h include/metal_kernels.h
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(M1_BIN): $(M1_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(M1_OBJS) $(LDFLAGS) -o $@

$(M2_BIN): $(M2_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(M2_OBJS) $(LDFLAGS) -o $@

$(BUILD)/%.air: shaders/%.metal include/shared_types.h
	@mkdir -p $(dir $@)
	$(METAL) -std=metal4.0 -O2 -Iinclude -c $< -o $@

$(BUILD)/%.metallib: $(BUILD)/%.air
	$(METALLIB) $< -o $@

test-kernels: $(M2_BIN) $(M2_SHADER)
	./$(M2_BIN)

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
