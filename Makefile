SHELL := /bin/bash
CC ?= cc
AIPU_INCLUDE ?= $(firstword $(wildcard /usr/src/aipu-*/armchina-npu/include))
HOST_IS_A720_SVE2 := $(shell grep -q '0xd81' /proc/cpuinfo 2>/dev/null && grep -qw 'sve2' /proc/cpuinfo 2>/dev/null && printf 1 || printf 0)
ifeq ($(HOST_IS_A720_SVE2),1)
ARCH_CFLAGS ?= $(shell $(CC) -march=armv9.2-a+sve2+fp16+bf16+i8mm -mtune=cortex-a720 -E -x c /dev/null >/dev/null 2>&1 && printf '%s' '-march=armv9.2-a+sve2+fp16+bf16+i8mm -mtune=cortex-a720' || printf '%s' '-march=native')
else
ARCH_CFLAGS ?= $(shell $(CC) -march=native -E -x c /dev/null >/dev/null 2>&1 && printf '%s' '-march=native' || ($(CC) -mcpu=native -E -x c /dev/null >/dev/null 2>&1 && printf '%s' '-mcpu=native' || printf ''))
endif
AIPU_INC_FLAG := $(shell [ -n "$(AIPU_INCLUDE)" ] && [ -d "$(AIPU_INCLUDE)" ] && printf '%s' "-I$(AIPU_INCLUDE)")
EXTRA_CFLAGS ?=
CFLAGS ?= -O3 -g $(ARCH_CFLAGS) -fopenmp -Wall -Wextra -Werror -MMD -MP -Isrc $(AIPU_INC_FLAG) $(EXTRA_CFLAGS)
LDLIBS := -lm -fopenmp -pthread

ENV_SH := /home/me/llama-cpp/tools/local/env.sh
RUN_ENV := if [ -f "$(ENV_SH)" ]; then source "$(ENV_SH)"; fi
PROJECT_TMP_ROOT ?= $(shell $(RUN_ENV); printf '%s' "$${PROJECT_TMP_ROOT:-$${TMPDIR:-/tmp}}")
BUILD ?= $(PROJECT_TMP_ROOT)/build/zhouyi-engine
OBJDIR := $(BUILD)/obj

MODEL_DIR ?= /home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org
SHARD1 := $(MODEL_DIR)/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf
SHARD2 := $(MODEL_DIR)/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf
SHARD3 := $(MODEL_DIR)/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf

CORE_SRCS := src/zhouyi.c src/zhouyi_tec.c src/npu_prefill.c src/gguf.c src/quant.c src/quant_sve.c src/tokenizer.c src/layers.c src/engine.c src/speculative.c
CORE_OBJS := $(patsubst src/%.c,$(OBJDIR)/%.o,$(CORE_SRCS))

BINS := \
	$(BUILD)/check_cpu \
	$(BUILD)/gguf_inspect \
	$(BUILD)/m4_pack \
	$(BUILD)/m1_devtest \
	$(BUILD)/m2_replay \
	$(BUILD)/npu_prefill_test \
	$(BUILD)/engine_main \
	$(BUILD)/engine_server

all: $(BINS)

$(OBJDIR)/%.o: src/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJDIR)/%.tool.o: tools/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/check_cpu: $(OBJDIR)/check_cpu.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/engine_main: $(OBJDIR)/engine_main.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/engine_server: $(OBJDIR)/engine_server.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/gguf_inspect: $(OBJDIR)/gguf_inspect.tool.o $(OBJDIR)/gguf.o | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

$(BUILD)/m4_pack: $(OBJDIR)/m4_pack.tool.o $(OBJDIR)/quant.o $(OBJDIR)/quant_sve.o | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/m1_devtest: $(OBJDIR)/m1_devtest.tool.o $(OBJDIR)/zhouyi.o | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

$(BUILD)/m2_replay: $(OBJDIR)/m2_replay.tool.o $(OBJDIR)/zhouyi.o $(OBJDIR)/quant.o $(OBJDIR)/quant_sve.o | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/npu_prefill_test: $(OBJDIR)/npu_prefill_test.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD) $(OBJDIR):
	mkdir -p $@

# Offline CPU & mocked-driver checks (NEVER opens /dev/aipu)
check-offline: $(BUILD)/check_cpu $(BUILD)/engine_server
	$(RUN_ENV); "$(BUILD)/check_cpu" && "$(BUILD)/engine_server" --self-test

# Offline 3-shard checkpoint validation (read-only mmap, NEVER opens /dev/aipu)
check-shards: $(BUILD)/check_cpu $(BUILD)/gguf_inspect
	$(RUN_ENV); \
		"$(BUILD)/gguf_inspect" "$(SHARD1)" "$(SHARD2)" "$(SHARD3)" --layer 36 && \
		"$(BUILD)/check_cpu" --shards "$(SHARD1)" "$(SHARD2)" "$(SHARD3)"

# Opt-in live hardware targets — run ONLY when authorized and service is confirmed inactive
hw-m1: $(BUILD)/m1_devtest
	$(RUN_ENV); "$(BUILD)/m1_devtest" /dev/aipu

hw-m2-replay: $(BUILD)/m2_replay
	@test -n "$(DUMP_DIR)" || { echo "Usage: make hw-m2-replay DUMP_DIR=<capture-dir>" >&2; exit 2; }
	$(RUN_ENV); "$(BUILD)/m2_replay" "$(DUMP_DIR)" /dev/aipu 5 --pack

hw-prefill: $(BUILD)/npu_prefill_test
	$(RUN_ENV); "$(BUILD)/npu_prefill_test" "$(SHARD1)" "$(SHARD2)" "$(SHARD3)"

# Bun-only offline verification of vendored UI assets and license notices.
check-webui:
	bun tools/webui_notices.ts --check

STAGE_DIR ?= $(HOME)/.local/lib/qwen4-zhouyi-engine
SYSTEMD_USER_DIR ?= $(HOME)/.config/systemd/user

# Stage self-contained runtime (binaries + pinned q4m assets + Web UI) outside /tmp
stage-runtime: $(BUILD)/engine_server $(BUILD)/engine_main
	mkdir -p "$(STAGE_DIR)/bin"
	install -m 0755 "$(BUILD)/engine_server" "$(STAGE_DIR)/bin/engine_server.new"
	install -m 0755 "$(BUILD)/engine_main"   "$(STAGE_DIR)/bin/engine_main.new"
	mv -f "$(STAGE_DIR)/bin/engine_server.new" "$(STAGE_DIR)/bin/engine_server"
	mv -f "$(STAGE_DIR)/bin/engine_main.new"   "$(STAGE_DIR)/bin/engine_main"
	rm -rf "$(STAGE_DIR)/assets.new" "$(STAGE_DIR)/webui.new"
	cp -a assets "$(STAGE_DIR)/assets.new"
	cp -a webui  "$(STAGE_DIR)/webui.new"
	rm -rf "$(STAGE_DIR)/assets" "$(STAGE_DIR)/webui"
	mv -f "$(STAGE_DIR)/assets.new" "$(STAGE_DIR)/assets"
	mv -f "$(STAGE_DIR)/webui.new"  "$(STAGE_DIR)/webui"

# Install & enable persistent systemd user unit (port 9932)
install-service: stage-runtime
	mkdir -p "$(SYSTEMD_USER_DIR)"
	install -m 0644 systemd/user/qwen4-zhouyi-engine.service "$(SYSTEMD_USER_DIR)/qwen4-zhouyi-engine.service"
	XDG_RUNTIME_DIR="/run/user/$$(id -u)" systemctl --user daemon-reload
	XDG_RUNTIME_DIR="/run/user/$$(id -u)" systemctl --user enable --now qwen4-zhouyi-engine.service

clean:
	@case "$(BUILD)" in \
		"$(PROJECT_TMP_ROOT)"/build/*) rm -rf "$(BUILD)" ;; \
		*) echo "Refusing to clean unsafe BUILD='$(BUILD)' outside $(PROJECT_TMP_ROOT)/build/" >&2; exit 1 ;; \
	esac

-include $(OBJDIR)/*.d

.PHONY: all check-offline check-shards check-webui hw-m1 hw-m2-replay hw-prefill stage-runtime install-service clean
