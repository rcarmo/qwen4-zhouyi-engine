SHELL := /bin/bash
# Keep source in the permanent checkout. Only build/test artefacts and caches
# belong under <workspace>/tmp/qwen4-zhouyi-engine/{build,cache,runs}/.
# Inspect and validate with: bash scripts/project-env.sh make paths validate-paths
SOURCE_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ENV_SH := $(SOURCE_ROOT)/scripts/project-env.sh
RUN_ENV := source "$(ENV_SH)" >/dev/null && qwen4_init_paths && qwen4_prepare_paths

CC ?= $(shell source "$(ENV_SH)" >/dev/null && qwen4_init_paths && printf '%s' "$$QWEN4_CC")
AIPU_INCLUDE ?= $(firstword $(wildcard /usr/src/aipu-*/armchina-npu/include))
# On hosts without system Vulkan headers, pass VULKAN_INCLUDE=/path/to/include.
VULKAN_INCLUDE ?=
HOST_IS_A720_SVE2 := $(shell grep -q '0xd81' /proc/cpuinfo 2>/dev/null && grep -qw 'sve2' /proc/cpuinfo 2>/dev/null && printf 1 || printf 0)
ifeq ($(HOST_IS_A720_SVE2),1)
ARCH_CFLAGS ?= $(shell $(CC) -march=armv9.2-a+sve2+fp16+bf16+i8mm -mtune=cortex-a720 -E -x c /dev/null >/dev/null 2>&1 && printf '%s' '-march=armv9.2-a+sve2+fp16+bf16+i8mm -mtune=cortex-a720' || printf '%s' '-march=native')
else
ARCH_CFLAGS ?= $(shell $(CC) -march=native -E -x c /dev/null >/dev/null 2>&1 && printf '%s' '-march=native' || ($(CC) -mcpu=native -E -x c /dev/null >/dev/null 2>&1 && printf '%s' '-mcpu=native' || printf ''))
endif
AIPU_INC_FLAG := $(shell [ -n "$(AIPU_INCLUDE)" ] && [ -d "$(AIPU_INCLUDE)" ] && printf '%s' "-I$(AIPU_INCLUDE)")
VULKAN_INC_FLAG = $(shell [ -n "$(VULKAN_INCLUDE)" ] && [ -d "$(VULKAN_INCLUDE)/vulkan" ] && printf '%s' "-I$(VULKAN_INCLUDE)")
# Select kernels from the compiler target, not from the accelerator name.
TARGET_DEFINES := $(shell $(CC) $(ARCH_CFLAGS) -dM -E -x c /dev/null | awk '{print $$2}')
CPU_ISA ?= $(if $(filter __ARM_FEATURE_SVE2,$(TARGET_DEFINES)),arm64,$(if $(filter __x86_64__,$(TARGET_DEFINES)),x86_64,generic))
CPU_SRCS_arm64 := src/cpu/arm64/quant_sve.c
CPU_SRCS_x86_64 := src/cpu/x86_64/quant_simd.c
ifeq ($(filter $(CPU_ISA),arm64 x86_64 generic),)
$(error Unknown CPU_ISA=$(CPU_ISA))
endif
EXTRA_CFLAGS ?=
CFLAGS ?= -O3 -g $(ARCH_CFLAGS) -fopenmp -Wall -Wextra -Werror -MMD -MP -Isrc $(AIPU_INC_FLAG) $(EXTRA_CFLAGS)
LDLIBS := -lm -fopenmp -pthread
ENABLE_XE ?= 0
DEFAULT_GPU := $(if $(filter 1,$(ENABLE_XE)),xe,none)
DEFAULT_NPU := $(if $(filter 1,$(HOST_IS_A720_SVE2)),cix,none)
GPU_BACKEND ?= $(DEFAULT_GPU)
NPU_BACKEND ?= $(DEFAULT_NPU)
override ENABLE_XE := $(if $(filter xe,$(GPU_BACKEND)),1,0)
GPU_DIR := $(if $(filter none,$(GPU_BACKEND)),accel_none/gpu,$(GPU_BACKEND))
NPU_DIR := $(if $(filter none,$(NPU_BACKEND)),accel_none/npu,$(NPU_BACKEND))
CPPFLAGS += -Isrc/cpu/$(CPU_ISA) -Isrc/$(GPU_DIR) -Isrc/$(NPU_DIR) -Isrc/accel_none/gpu
ifeq ($(wildcard src/$(GPU_DIR)/gpu_runtime.h),)
$(error Unknown GPU_BACKEND=$(GPU_BACKEND))
endif
ifeq ($(wildcard src/$(NPU_DIR)/npu_runtime.h),)
$(error Unknown NPU_BACKEND=$(NPU_BACKEND))
endif
ifeq ($(GPU_BACKEND),mali)
# Share the tested Vulkan command/fence and Q8 shader path. No Intel mapping or MoE hooks.
CPPFLAGS += -Isrc/xe -I$(OBJDIR)
endif
ifneq ($(filter xe mali,$(GPU_BACKEND)),)
CPPFLAGS += -DQWEN4_HAVE_XE $(VULKAN_INC_FLAG)
VULKAN_LIB ?= -l:libvulkan.so.1
LDLIBS += $(VULKAN_LIB)
endif

PROJECT_TMP_ROOT ?= $(shell source "$(ENV_SH)" >/dev/null && qwen4_init_paths && printf '%s' "$$PROJECT_TMP_ROOT")
BUILD ?= $(shell source "$(ENV_SH)" >/dev/null && qwen4_init_paths && printf '%s' "$$QWEN4_BUILD_DIR")
# Keep feature variants separate, including the final links.
ifneq ($(GPU_BACKEND),none)
override BUILD := $(BUILD)-$(GPU_BACKEND)
endif
ifneq ($(NPU_BACKEND),$(DEFAULT_NPU))
override BUILD := $(BUILD)-npu-$(NPU_BACKEND)
endif
ifeq ($(CPU_ISA),generic)
override BUILD := $(BUILD)-generic
endif
# Explicit optimization variants never reuse ordinary objects. PGO generation
# and use share the same object paths: GCC keys profiles by those paths. Remove
# only this variant's build tree between phases, keeping PGO_DIR outside it.
LTO ?= 0
PGO ?= off
ifneq ($(filter $(LTO),0 1),$(LTO))
$(error LTO must be 0 or 1)
endif
ifneq ($(filter $(PGO),off generate use),$(PGO))
$(error PGO must be off, generate, or use)
endif
ifeq ($(LTO),1)
override BUILD := $(BUILD)-lto
override CFLAGS += -flto
# GCC can introduce x86 CPU feature references only during LTO, after archive
# scanning. Force libgcc's cpuinfo member in before the LTO link pass.
ifeq ($(filter __x86_64__,$(TARGET_DEFINES)),__x86_64__)
ifeq ($(filter __GNUC__,$(TARGET_DEFINES)),__GNUC__)
ifeq ($(filter __clang__,$(TARGET_DEFINES)),)
LDLIBS += -Wl,-u,__cpu_model
endif
endif
endif
endif
ifneq ($(PGO),off)
ifeq ($(strip $(PGO_DIR)),)
$(error PGO_DIR must name a dedicated absolute profile directory)
endif
ifeq ($(filter /%,$(PGO_DIR)),)
$(error PGO_DIR must be absolute)
endif
override PGO_DIR := $(shell realpath -m "$(PGO_DIR)")
ifeq ($(filter $(PROJECT_TMP_ROOT)/runs/% $(PROJECT_TMP_ROOT)/cache/%,$(PGO_DIR)),)
$(error PGO_DIR must be under PROJECT_TMP_ROOT/runs or PROJECT_TMP_ROOT/cache)
endif
override BUILD := $(BUILD)-pgo
ifeq ($(PGO),generate)
override CFLAGS += -fprofile-generate=$(PGO_DIR) -fprofile-update=atomic
else
override CFLAGS += -fprofile-use=$(PGO_DIR) -fprofile-correction
endif
endif
OBJDIR := $(BUILD)/obj

CIX_CHECKPOINT := Qwen4-35B-A3B-Q2_K
QWEN4_WORKSPACE_ROOT ?= $(shell source "$(ENV_SH)" >/dev/null && qwen4_init_paths && printf '%s' "$$QWEN4_WORKSPACE_ROOT")
CIX_LOCAL_DIR := $(QWEN4_WORKSPACE_ROOT)/projects/models/$(CIX_CHECKPOINT)-ggml-org
MODEL_DIR ?= $(firstword $(wildcard $(CIX_LOCAL_DIR)) $(HOME)/models/$(CIX_CHECKPOINT)-ggml-org)
SHARD1 ?= $(MODEL_DIR)/$(CIX_CHECKPOINT)-00001-of-00003.gguf
SHARD2 ?= $(MODEL_DIR)/$(CIX_CHECKPOINT)-00002-of-00003.gguf
SHARD3 ?= $(MODEL_DIR)/$(CIX_CHECKPOINT)-00003-of-00003.gguf
SHARDS ?= "$(SHARD1)" "$(SHARD2)" "$(SHARD3)"
MTP_MODEL ?= $(if $(wildcard $(MODEL_DIR)/mtp-Qwen4-35B-A3B-Q8_0.gguf),$(MODEL_DIR)/mtp-Qwen4-35B-A3B-Q8_0.gguf,$(HOME)/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf)
MMPROJ_MODEL ?= $(if $(wildcard $(MODEL_DIR)/mmproj-Qwen4-35B-A3B-Q8_0.gguf),$(MODEL_DIR)/mmproj-Qwen4-35B-A3B-Q8_0.gguf,)
CIX_CPU_PORT ?= 9932
CIX_CPU_CTX ?= 131072

CORE_SRCS := src/tokenizer.c src/layers.c src/engine.c src/speculative.c src/vision.c src/agent_tools.c
CIX_SRCS  := src/cix/zhouyi.c src/cix/zhouyi_tec.c src/cix/npu_prefill.c
TRACE_OBJ := $(OBJDIR)/trace.o
QUANT_OBJS := $(OBJDIR)/gguf.o $(OBJDIR)/quant.o $(OBJDIR)/quant_generic.o $(TRACE_OBJ) $(patsubst src/%.c,$(OBJDIR)/%.o,$(CPU_SRCS_$(CPU_ISA)))
ifneq ($(filter xe mali,$(GPU_BACKEND)),)
XE_OBJS := $(OBJDIR)/xe/xe_backend.o
QUANT_OBJS += $(XE_OBJS)
endif
CIX_OBJS := $(patsubst src/%.c,$(OBJDIR)/%.o,$(CIX_SRCS))
NPU_OBJS_cix := $(CIX_OBJS)
CORE_OBJS := $(patsubst src/%.c,$(OBJDIR)/%.o,$(CORE_SRCS)) $(NPU_OBJS_$(NPU_BACKEND)) $(QUANT_OBJS)

BINS := \
	$(BUILD)/check_cpu \
	$(BUILD)/gguf_inspect \
	$(BUILD)/m4_pack \
	$(BUILD)/engine_main \
	$(BUILD)/engine_server
ifeq ($(NPU_BACKEND),cix)
BINS += $(BUILD)/m1_devtest $(BUILD)/m2_replay $(BUILD)/npu_prefill_test
endif
ifeq ($(ENABLE_XE),1)
BINS += $(BUILD)/xe_selftest
endif

all: $(BINS)

ifneq ($(PGO),off)
.PHONY: pgo-mode-check
pgo-mode-check: | $(BUILD)
	@want='$(PGO):$(PGO_DIR)'; stamp='$(BUILD)/.pgo-mode'; \
	if [ -f "$$stamp" ] && [ "$$(cat "$$stamp")" != "$$want" ]; then \
		echo 'PGO phase/profile changed: run make clean with the same build/backend options first' >&2; exit 1; \
	fi; printf '%s\n' "$$want" > "$$stamp"
PGO_CHECK := pgo-mode-check
endif

$(OBJDIR)/%.o: src/%.c | $(OBJDIR) $(PGO_CHECK)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

$(OBJDIR)/check_cpu.tool.o $(OBJDIR)/m1_devtest.tool.o $(OBJDIR)/m2_replay.tool.o $(OBJDIR)/npu_prefill_test.tool.o: CPPFLAGS += -Isrc/cix
$(OBJDIR)/check_cix_quant.tool.o: CPPFLAGS += -Isrc/cpu/x86_64
$(OBJDIR)/%.tool.o: tools/%.c | $(OBJDIR) $(PGO_CHECK)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

# Driver mocks exercise the CIX API even when the runtime is CPU-only.
$(BUILD)/check_cpu: $(OBJDIR)/check_cpu.tool.o $(CORE_OBJS) $(CIX_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/engine_main: $(OBJDIR)/engine_main.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/engine_server: $(OBJDIR)/engine_server.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

ifeq ($(GPU_BACKEND),mali)
$(OBJDIR)/layers.o $(OBJDIR)/check_qsa.tool.o $(OBJDIR)/mali_mixers.tool.o: $(OBJDIR)/gdn_spv.inc $(OBJDIR)/sparse_spv.inc
$(OBJDIR)/%_spv.inc: src/mali/%.comp | $(OBJDIR)
	glslc -O --target-env=vulkan1.3 $< -o $@.spv
	spirv-val --target-env vulkan1.3 $@.spv
	glslc -O --target-env=vulkan1.3 -mfmt=c $< -o $@

$(BUILD)/mali_mixers: $(OBJDIR)/mali_mixers.tool.o $(filter-out $(OBJDIR)/layers.o,$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: mali-mixers hw-mali-mixers
mali-mixers: $(BUILD)/mali_mixers
hw-mali-mixers: $(BUILD)/mali_mixers
	$(RUN_ENV) && "$<"

$(OBJDIR)/xe/xe_backend.o: $(OBJDIR)/mali_spv.inc
$(OBJDIR)/mali_spv.inc: src/mali/dense.comp | $(OBJDIR)
	glslc -O --target-env=vulkan1.3 $< -o $@.spv
	spirv-val --target-env vulkan1.3 $@.spv
	glslc -O --target-env=vulkan1.3 -mfmt=c $< -o $@

$(BUILD)/mali_dense: $(OBJDIR)/mali_dense.tool.o $(QUANT_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

.PHONY: mali-dense hw-mali-dense
mali-dense: $(BUILD)/mali_dense
hw-mali-dense: $(BUILD)/mali_dense
	$(RUN_ENV) && "$(BUILD)/mali_dense"
endif

$(BUILD)/xe_selftest: $(OBJDIR)/xe_selftest.tool.o $(QUANT_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# Hardware-only synthetic phase-2 parity fixture. Build does not open a device.
ifeq ($(GPU_BACKEND),xe)
$(BUILD)/check_xe_tile: $(OBJDIR)/check_xe_tile.tool.o $(filter-out $(XE_OBJS),$(QUANT_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: xe-tile-check-build hw-xe-tile
xe-tile-check-build: $(BUILD)/check_xe_tile
hw-xe-tile: $(BUILD)/check_xe_tile
	$(RUN_ENV) && "$<"
endif

# Sigma only: never load a model or touch a device in the build-only target.
# Give the worker probes private objects so a prior normal build cannot mask
# them (and subsequent production links cannot pick them up).
ifeq ($(GPU_BACKEND)-$(CPU_ISA),xe-x86_64)
STATE_PROBES := layers quant trace
STATE_OBJS := $(filter-out $(addprefix $(OBJDIR)/,$(addsuffix .o,$(STATE_PROBES))),$(CORE_OBJS)) \
              $(addprefix $(OBJDIR)/state/,$(addsuffix .o,$(STATE_PROBES)))
$(OBJDIR)/state/%.o: src/%.c | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -UQWEN4_TRACE_Q8_WORKERS -DQWEN4_TRACE_Q8_WORKERS=1 -c -o $@ $<
$(OBJDIR)/check_xe_q8_state.tool.o: CFLAGS += -UQWEN4_TRACE_Q8_WORKERS -DQWEN4_TRACE_Q8_WORKERS=1
$(BUILD)/check_xe_q8_state: $(OBJDIR)/check_xe_q8_state.tool.o $(STATE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: xe-q8-state-build hw-xe-q8-state
xe-q8-state-build: $(BUILD)/check_xe_q8_state
# Explicit opt-in only, with live service stopped. Supply STATE_PROMPTS,
# QWEN4_PLE_PATH (external table), and the three SHARDS in order.
hw-xe-q8-state: $(BUILD)/check_xe_q8_state
	$(RUN_ENV) && test -n "$(STATE_PROMPTS)" && \
		python3 -B tools/check_xe_q8_state.py --hardware "$<" "$(STATE_PROMPTS)" $(SHARDS)
endif

$(BUILD)/xe_moe_bench: $(OBJDIR)/xe_moe_bench.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/gguf_inspect: $(OBJDIR)/gguf_inspect.tool.o $(OBJDIR)/gguf.o $(XE_OBJS) $(TRACE_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/m4_pack: $(OBJDIR)/m4_pack.tool.o $(QUANT_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/m1_devtest: $(OBJDIR)/m1_devtest.tool.o $(OBJDIR)/cix/zhouyi.o | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/m2_replay: $(OBJDIR)/m2_replay.tool.o $(OBJDIR)/cix/zhouyi.o $(QUANT_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/npu_prefill_test: $(OBJDIR)/npu_prefill_test.tool.o $(CORE_OBJS) $(CIX_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD) $(OBJDIR):
	mkdir -p $@

paths:
	@bash "$(ENV_SH)" paths

# Effective variant path, including CPU/provider and optimization suffixes.
.PHONY: print-build-dir
print-build-dir:
	@printf '%s\n' "$(BUILD)"

validate-paths:
	@bash "$(ENV_SH)" validate

ifeq ($(CPU_ISA),arm64)
ifneq ($(filter __ARM_FEATURE_MATMUL_INT8,$(TARGET_DEFINES)),)
$(BUILD)/check_arm_head: $(OBJDIR)/check_arm_head.tool.o $(QUANT_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: check-arm-head bench-arm-head
check-arm-head: $(BUILD)/check_arm_head
	$(RUN_ENV) && "$<"
bench-arm-head: $(BUILD)/check_arm_head
	$(RUN_ENV) && "$<" --bench
check-offline: check-arm-head
endif
endif

# CPU-only synthetic topology and Q8 scheduling parity (x86 provider only).
ifeq ($(CPU_ISA),x86_64)
$(BUILD)/check_xe_q8_schedule: $(OBJDIR)/check_xe_q8_schedule.tool.o $(filter-out $(OBJDIR)/quant.o,$(QUANT_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: check-xe-q8-schedule
check-xe-q8-schedule: $(BUILD)/check_xe_q8_schedule
	$(RUN_ENV) && "$<"
$(BUILD)/check_q8_verify: $(OBJDIR)/check_q8_verify.tool.o $(filter-out $(OBJDIR)/quant.o,$(QUANT_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: check-q8-verify
check-q8-verify: $(BUILD)/check_q8_verify
	$(RUN_ENV) && "$<"
# Run the actual target dispatch with synthetic weights, without a model or device.
$(BUILD)/check_stable_verify: $(OBJDIR)/check_stable_verify.tool.o $(filter-out $(OBJDIR)/engine.o,$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: check-stable-verify
check-stable-verify: $(BUILD)/check_stable_verify
	$(RUN_ENV) && "$<"
check-offline: check-xe-q8-schedule check-q8-verify check-stable-verify
endif

# Isolated synchronous mock: no GPU/NPU libraries or regular graph objects.
MOE_TRACE_CHECKS := $(BUILD)/check_xe_moe_trace-0 $(BUILD)/check_xe_moe_trace-1
$(MOE_TRACE_CHECKS): $(BUILD)/check_xe_moe_trace-%: tools/check_xe_moe_trace.c | $(BUILD)
	$(CC) -Isrc/cpu/generic -Isrc/xe -Isrc/accel_none/npu $(CFLAGS) -fno-lto -UNDEBUG -DQWEN4_HAVE_XE \
		-UQWEN4_TRACE_MOE_WORKERS -DQWEN4_TRACE_MOE_WORKERS=$* -ffunction-sections -fdata-sections \
		-Wl,--gc-sections -o $@ $< $(LDLIBS)
-include $(addsuffix .d,$(MOE_TRACE_CHECKS))
.PHONY: check-xe-moe-trace
check-xe-moe-trace: $(MOE_TRACE_CHECKS)
	$(RUN_ENV) && python3 -B tools/check_xe_moe_trace.py $^
check-offline: check-xe-moe-trace

# Synthetic WY recurrence with projection wraps and a test-owned trace sink.
# Select CPU-only providers and keep both probe variants out of regular links.
WY_CHECK_DIR := $(OBJDIR)/wy-workers
WY_CHECKS := $(addprefix $(WY_CHECK_DIR)/check_wy_workers-,0 1)
WY_CHECK_OBJS := $(addprefix $(WY_CHECK_DIR)/,gguf.o quant.o quant_generic.o $(CPU_SRCS_$(CPU_ISA):src/%.c=%.o))
WY_LAYER_OBJS := $(addprefix $(WY_CHECK_DIR)/layers-,0.o 1.o)
WY_FIXTURE_OBJS := $(addprefix $(WY_CHECK_DIR)/fixture-,0.o 1.o)
WY_CHECK_FLAGS := -Isrc/cpu/$(CPU_ISA) -Isrc/accel_none/npu -Isrc/accel_none/gpu $(CFLAGS) -fno-lto \
	-UQWEN4_HAVE_XE -UQWEN4_TRACE_Q8_WORKERS -UQWEN4_TRACE_MOE_WORKERS -UQWEN4_TRACE_WY_WORKERS \
	-MMD -MP -ffunction-sections -fdata-sections

$(WY_CHECK_OBJS): $(WY_CHECK_DIR)/%.o: src/%.c Makefile | $(OBJDIR)
	@mkdir -p $(@D)
	$(CC) $(WY_CHECK_FLAGS) -c -o $@ $<

$(WY_LAYER_OBJS): $(WY_CHECK_DIR)/layers-%.o: src/layers.c Makefile | $(OBJDIR)
	@mkdir -p $(@D)
	$(CC) $(WY_CHECK_FLAGS) -DQWEN4_TRACE_WY_WORKERS=$* -c -o $@ $<

$(WY_FIXTURE_OBJS): $(WY_CHECK_DIR)/fixture-%.o: tools/check_wy_workers.c Makefile | $(OBJDIR)
	@mkdir -p $(@D)
	$(CC) $(WY_CHECK_FLAGS) -DQWEN4_TRACE_WY_WORKERS=$* -c -o $@ $<

$(WY_CHECKS): $(WY_CHECK_DIR)/check_wy_workers-%: $(WY_CHECK_DIR)/fixture-%.o $(WY_CHECK_DIR)/layers-%.o $(WY_CHECK_OBJS)
	$(CC) $(CFLAGS) -fno-lto -Wl,--gc-sections,--wrap=matmul_bf16_f32,--wrap=matmul_any_f32 -o $@ $^ $(LDLIBS)

-include $(WY_CHECK_OBJS:.o=.d) $(WY_LAYER_OBJS:.o=.d) $(WY_FIXTURE_OBJS:.o=.d)
.PHONY: check-wy-workers
check-wy-workers: $(WY_CHECKS)
	$(RUN_ENV) && for fixture in $^; do \
		env -u OMP_THREAD_LIMIT -u OMP_PROC_BIND -u OMP_PLACES -u GOMP_CPU_AFFINITY GOMP_SPINCOUNT=20000 "$$fixture" || exit $$?; \
	done
check-offline: check-wy-workers

# Pure Xe balance policy checks run even when the Xe backend is disabled.
$(BUILD)/check_xe_balance: $(OBJDIR)/check_xe_balance.tool.o | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

.PHONY: check-xe-balance
check-xe-balance: $(BUILD)/check_xe_balance
	$(RUN_ENV) && "$<"

check-offline: check-xe-balance

# Portable, deterministic policy fixture; does not run a model or provider.
$(BUILD)/check_spec_economics: $(OBJDIR)/check_spec_economics.tool.o | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: check-spec-economics
check-spec-economics: $(BUILD)/check_spec_economics
	$(RUN_ENV) && "$<"
check-offline: check-spec-economics

.PHONY: check-heldout-cpu
check-heldout-cpu:
	source "$(CURDIR)/scripts/project-env.sh" >/dev/null && qwen4_init_paths && qwen4_prepare_paths && python3 -B tools/check_heldout_cpu.py
check-offline: check-heldout-cpu

.PHONY: check-staged-cpu
check-staged-cpu:
	source "$(CURDIR)/scripts/project-env.sh" >/dev/null && qwen4_init_paths && qwen4_prepare_paths && python3 -B tools/check_staged_cpu.py && python3 -B tools/check_sigma_window.py && python3 -B tools/check_pgo_phases.py && python3 -B tools/check_cpu_builds.py
check-offline: check-staged-cpu check-parity-cpu
.PHONY: check-parity-cpu
check-parity-cpu:
	$(RUN_ENV) && python3 -B tools/check_parity_cpu.py

.PHONY: check-service-agentic
check-service-agentic:
	$(RUN_ENV) && python3 -B tools/check_service_agentic.py
check-offline: check-service-agentic

# Offline CPU & mocked-driver checks (NEVER opens /dev/aipu)
# The synthetic fixture includes the private attention kernels, like check_xe_safety.
$(BUILD)/check_qsa: $(OBJDIR)/check_qsa.tool.o $(filter-out $(OBJDIR)/layers.o,$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

check-qsa: $(BUILD)/check_qsa
	$(RUN_ENV) && "$(BUILD)/check_qsa"

# CPU-only boundary replay; private probes never enter a serving object.
ifeq ($(GPU_BACKEND)-$(NPU_BACKEND),none-none)
# No-provider candidate only; all paths default to off.
$(OBJDIR)/layers.o $(OBJDIR)/check_qsa.tool.o $(OBJDIR)/check_qsa_boundary.tool.o: CPPFLAGS += -DQWEN4_CPU_QSA_ALIGN_64
$(BUILD)/check_qsa_boundary: $(OBJDIR)/check_qsa_boundary.tool.o $(filter-out $(OBJDIR)/layers.o,$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: check-qsa-boundary
check-qsa-boundary: $(BUILD)/check_qsa_boundary
	$(RUN_ENV) && "$<"
check-offline: check-qsa-boundary

# Explicit diagnostic only. Never link wrappers into engine_main/server or
# compile across the linker boundary with LTO. No model in the test target.
ifeq ($(CPU_ISA)-$(LTO)-$(PGO),x86_64-0-off)
$(OBJDIR)/qsa_replay.tool.o $(OBJDIR)/check_qsa_replay.tool.o: CPPFLAGS += -DQWEN4_CPU_QSA_ALIGN_64
# Fixed four-leg parity CLI: one private mixer, no hooks in shared objects.
$(OBJDIR)/parity_align.tool.o $(OBJDIR)/check_parity_align.tool.o: CPPFLAGS += -DQWEN4_CPU_QSA_ALIGN_64
$(BUILD)/parity_align $(BUILD)/check_parity_align: $(BUILD)/%: $(OBJDIR)/%.tool.o $(filter-out $(OBJDIR)/layers.o,$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: parity-align-cli check-parity-align
parity-align-cli: $(BUILD)/parity_align
check-parity-align: $(BUILD)/check_parity_align
	$(RUN_ENV) && "$<"

QSA_WRAP := -Wl,--wrap=forward_pass_run_prefill_greedy_multi_ex \
            -Wl,--wrap=forward_pass_run_greedy_ex -Wl,--wrap=forward_pass_run_tree2_greedy
$(BUILD)/qsa_replay $(BUILD)/check_qsa_replay: $(BUILD)/%: $(OBJDIR)/%.tool.o $(filter-out $(OBJDIR)/layers.o,$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) $(QSA_WRAP) -o $@ $^ $(LDLIBS)
.PHONY: qsa-replay-cli check-qsa-replay
qsa-replay-cli: $(BUILD)/qsa_replay
check-qsa-replay: $(BUILD)/check_qsa_replay
	$(RUN_ENV) && "$<"
endif
endif

$(BUILD)/check_prefix: $(OBJDIR)/check_prefix.tool.o $(filter-out $(OBJDIR)/speculative.o,$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

check-prefix: $(BUILD)/check_prefix
	$(RUN_ENV) && "$(BUILD)/check_prefix"

check-repair:
	$(RUN_ENV) && python3 -B tools/check_repair.py

# Hypothetical residency model; synthetic traces only, never opens a device.
check-residency:
	$(RUN_ENV) && python3 -B tools/residency_test.py
check-offline: check-residency

.PHONY: check-qsa check-prefix check-repair check-residency check-backend-boundaries
# Keep platform selection in the providers, including for tools that embed core .c files.
check-backend-boundaries: $(BUILD)/engine_server $(BUILD)/engine_main
	@symbols=$$(nm $^) && ! grep -E ' [Tt] qwen4_(test_verify_|verify_metrics_|verify_observe)' <<<"$$symbols"
	@! grep -aqF 'QWEN4_VERIFY_EXPERT_REUSE' $^
	@if grep -nE '^\s*#\s*(if|elif).*(__x86_64__|__aarch64__|__ARM_FEATURE|__AVX|QWEN4_HAVE_XE|QWEN4_REAL_AIPU)|^\s*#\s*include.*(immintrin|arm_neon|arm_sve|xe_backend|zhouyi|npu_prefill|quant_sve|quant_simd)\.h' $(filter-out src/stb_image.h,$(wildcard src/*.c src/*.h)) tools/engine_{main,server}.c; then \
		echo 'Move target-specific code into the selected CPU/GPU/NPU provider' >&2; exit 1; fi
ifeq ($(NPU_BACKEND),none)
	@symbols=$$(nm $^) && ! grep -E ' [Tt] zhouyi_' <<<"$$symbols"
endif
ifeq ($(GPU_BACKEND),none)
	@symbols=$$(nm $^) && ! grep -E ' [Tt] qwen4_xe_' <<<"$$symbols"
endif

# Only the model-free fixture and guarded verifier link the experimental object.
# Normal CLI/server builds never include the reuse switch or observer hooks.
ifeq ($(GPU_BACKEND),none)
VERIFY_OBJS := $(filter-out $(OBJDIR)/engine.o,$(CORE_OBJS)) $(OBJDIR)/engine.verify.o
$(OBJDIR)/engine.verify.o: src/engine.c | $(OBJDIR) $(PGO_CHECK)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DQWEN4_VERIFY_EXPERIMENT -c -o $@ $<

ifeq ($(NPU_BACKEND),none)
$(OBJDIR)/verify_model_exact.tool.o: CPPFLAGS += -DQWEN4_VERIFY_MODEL_CPU_ONLY
endif
$(BUILD)/verify_model_exact: $(OBJDIR)/verify_model_exact.tool.o $(VERIFY_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

.PHONY: check-exact-comparator verify-model-exact
verify-model-exact: $(BUILD)/verify_model_exact

check-exact-comparator: $(BUILD)/verify_model_exact
	$(RUN_ENV) && "$(BUILD)/verify_model_exact" --self-test "$$TMPDIR"
	$(RUN_ENV) && python3 -B tools/check_verify_guard.py "$<" "$(NPU_BACKEND)"

$(BUILD)/check_verify_reuse: $(OBJDIR)/check_verify_reuse.tool.o $(VERIFY_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

.PHONY: check-verify-reuse
check-verify-reuse: $(BUILD)/check_verify_reuse
	$(RUN_ENV) && OMP_NUM_THREADS=2 "$(BUILD)/check_verify_reuse"

check-offline: check-exact-comparator check-verify-reuse
endif

$(BUILD)/check_expert_raw_trace: $(OBJDIR)/check_expert_raw_trace.tool.o $(CORE_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: check-expert-raw-trace
check-expert-raw-trace: $(BUILD)/check_expert_raw_trace
	$(RUN_ENV) && python3 -B tools/check_expert_raw_trace.py "$<"
check-offline: check-expert-raw-trace

check-offline: check-qsa check-prefix check-backend-boundaries $(BUILD)/check_cpu $(BUILD)/engine_server
	$(RUN_ENV) && "$(BUILD)/check_cpu" && "$(BUILD)/engine_server" --self-test

# CPU-only validation of the original CIX three-shard checkpoint (read-only mmap).
check-shards: $(BUILD)/check_cpu $(BUILD)/gguf_inspect
	$(RUN_ENV) && \
		"$(BUILD)/gguf_inspect" $(SHARDS) --layer 36 && \
		"$(BUILD)/check_cpu" --shards $(SHARDS)

# Opt-in live hardware targets — run ONLY when authorized and service is confirmed inactive
hw-m1: $(BUILD)/m1_devtest
	$(RUN_ENV) && "$(BUILD)/m1_devtest" /dev/aipu

hw-m2-replay: $(BUILD)/m2_replay
	@test -n "$(DUMP_DIR)" || { echo "Usage: make hw-m2-replay DUMP_DIR=<capture-dir>" >&2; exit 2; }
	$(RUN_ENV) && "$(BUILD)/m2_replay" "$(DUMP_DIR)" /dev/aipu 5 --pack

hw-prefill: $(BUILD)/npu_prefill_test
	$(RUN_ENV) && "$(BUILD)/npu_prefill_test" $(SHARDS)

# Live Intel Iris Xe zero-copy host-import + SPIR-V hardware check.
ifeq ($(ENABLE_XE),1)
hw-xe: $(BUILD)/xe_selftest
	$(RUN_ENV) && "$(BUILD)/xe_selftest" $(SHARDS)

# Single-block hardware fixture. Include the backend once for private dispatch counters.
$(BUILD)/xe_moe_threshold: $(OBJDIR)/xe_moe_threshold.tool.o $(filter-out $(XE_OBJS),$(CORE_OBJS)) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

xe-moe-threshold: $(BUILD)/xe_moe_threshold

hw-xe-moe: $(BUILD)/xe_moe_bench
	$(RUN_ENV) && "$(BUILD)/xe_moe_bench" $(SHARDS)
else
hw-xe hw-xe-moe xe-moe-threshold:
	@echo 'Rebuild with ENABLE_XE=1 to run hardware checks' >&2; exit 2
endif

# Bun-only offline verification of vendored UI assets and license notices.
BUN_BIN ?= $(shell command -v bun 2>/dev/null || printf '%s' '/var/opt/piclaw/releases/piclaw-4.0.10-linux-x64-baseline-03cae157/bun/bin/bun')
# Keep CPU-only builds available on machines without Bun. When present,
# generate a runnable sibling UI; never serve the unpatched vendor capture.
.PHONY: build-webui
ifneq ($(shell command -v "$(BUN_BIN)" 2>/dev/null),)
all: build-webui
serve-cix-xe serve-cix-cpu: build-webui
endif
build-webui: | $(BUILD)
	$(RUN_ENV) && [[ $$(realpath -e "$(BUILD)") == "$$PROJECT_TMP_ROOT"/build/* ]] && \
		root=$$(mktemp -d "$(BUILD)/ui-stage.XXXXXXXX") && \
		trap 'rm -rf "$$root"' EXIT && \
		"$(BUN_BIN)" scripts/generate-integrity-webui.mjs webui "$$root/webui" && \
		if test -e "$(BUILD)/webui"; then mv "$(BUILD)/webui" "$$root/old"; fi && \
		mv "$$root/webui" "$(BUILD)/webui"

check-webui:
	$(RUN_ENV) && "$(BUN_BIN)" tools/webui_notices.ts --check
	$(RUN_ENV) && "$(BUN_BIN)" scripts/check-integrity-webui.mjs

STAGE_DIR ?= $(HOME)/.local/lib/qwen4-zhouyi-engine
SYSTEMD_USER_DIR ?= $(HOME)/.config/systemd/user

# Foreground Sigma profile: CIX speculation settings without accelerator access.
serve-cix-cpu: $(BUILD)/engine_server
	@test -r "$(MTP_MODEL)" || { echo 'Set MTP_MODEL to the original CIX Q8_0 sidecar' >&2; exit 2; }
	$(RUN_ENV) && exec env MALLOC_ARENA_MAX=2 "$(BUILD)/engine_server" \
		--host 127.0.0.1 --port "$(CIX_CPU_PORT)" --ctx-size "$(CIX_CPU_CTX)" --cpu-only \
		--mtp-model "$(MTP_MODEL)" --mtp-draft-max 2 --ngram-n 6 --ngram-m 127 \
		--spec-type ngram-simple,draft-mtp $(SHARDS)

serve-cix-xe: $(BUILD)/engine_server
	@test "$(GPU_BACKEND)" = xe || { echo 'Rebuild with ENABLE_XE=1 to run serve-cix-xe' >&2; exit 2; }
	@test -r "$(MTP_MODEL)" || { echo 'Set MTP_MODEL to the original CIX Q8_0 sidecar' >&2; exit 2; }
	$(RUN_ENV) && exec env MALLOC_ARENA_MAX=2 "$(BUILD)/engine_server" \
		--host 127.0.0.1 --port "$(CIX_CPU_PORT)" --ctx-size "$(CIX_CPU_CTX)" --xe --compact-hc \
		--mtp-model "$(MTP_MODEL)" --mtp-draft-max 2 --ngram-n 6 --ngram-m 127 \
		--spec-type ngram-simple,draft-mtp $(SHARDS)

.PHONY: serve-cix-cpu serve-cix-xe

# Stage self-contained runtime (binaries + pinned q4m assets + Web UI) outside /tmp
stage-runtime: $(BUILD)/engine_server $(BUILD)/engine_main check-webui build-webui
	mkdir -p "$(STAGE_DIR)/bin"
	install -m 0755 "$(BUILD)/engine_server" "$(STAGE_DIR)/bin/engine_server.new"
	install -m 0755 "$(BUILD)/engine_main"   "$(STAGE_DIR)/bin/engine_main.new"
	mv -f "$(STAGE_DIR)/bin/engine_server.new" "$(STAGE_DIR)/bin/engine_server"
	mv -f "$(STAGE_DIR)/bin/engine_main.new"   "$(STAGE_DIR)/bin/engine_main"
	rm -rf "$(STAGE_DIR)/assets.new" "$(STAGE_DIR)/webui.new"
	cp -a "$(BUILD)/webui" "$(STAGE_DIR)/webui.new"
	cp -a assets "$(STAGE_DIR)/assets.new"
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

-include $(OBJDIR)/*.d $(OBJDIR)/cix/*.d $(OBJDIR)/xe/*.d $(OBJDIR)/cpu/$(CPU_ISA)/*.d $(OBJDIR)/state/*.d

.PHONY: all paths validate-paths check-offline check-shards check-webui hw-m1 hw-m2-replay hw-prefill hw-xe stage-runtime install-service clean

# Test-only oracle. Use a pinned llama.cpp build with generic GGML dot symbols.
$(BUILD)/check_cix_quant: $(OBJDIR)/check_cix_quant.tool.o $(QUANT_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) -ldl

check-cix-quant: $(BUILD)/check_cix_quant
	@test -n "$(GGML_CPU_SO)" || { echo 'Set GGML_CPU_SO to a pinned libggml-cpu.so' >&2; exit 2; }
	$(RUN_ENV) && "$(BUILD)/check_cix_quant" "$(GGML_CPU_SO)" $(SHARDS)

.PHONY: check-cix-quant

ifeq ($(ENABLE_XE),1)
$(BUILD)/check_xe_safety: $(OBJDIR)/check_xe_safety.tool.o $(TRACE_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

check-xe-fallback: $(BUILD)/check_xe_safety $(BUILD)/xe_selftest
	$(RUN_ENV) && "$(BUILD)/check_xe_safety" && \
		VK_DRIVER_FILES=/nonexistent VK_ICD_FILENAMES=/nonexistent "$(BUILD)/xe_selftest" --fallback $(SHARDS)
endif
.PHONY: check-xe-fallback hw-xe-moe xe-moe-threshold
