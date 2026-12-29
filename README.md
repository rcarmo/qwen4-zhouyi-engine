<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/xe-icon-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/xe-icon-light.svg" />
  <img src="docs/xe-icon.svg" alt="Qwen4 Engine icon" width="96" height="96" align="right" />
</picture>

# Qwen4-35B-A3B Dedicated C Engine (`CIX P1 Zhouyi + SVE2` & `Intel Xe + AVX-VNNI`)

A standalone, zero-dependency pure-C inference engine, multimodal vision encoder (`--mmproj`), Landlock-sandboxed `--agent` tool runtime, and OpenAI-compatible HTTP/SSE + Web UI server for **Qwen4-35B-A3B (`qwen4exp`)** across two unified-memory SoC targets:

- **CIX P1 (`src/cix/`, `aarch64`):** 8× Armv9.2 Cortex-A720 `SVE2` + Arm China **Zhouyi v3 NPU** (`/dev/aipu`, native 2-bit `Q2_K`, 4-bit `Q4_K`, and resident `Q8_0` VLIW TEC kernels).
- **Intel Raptor Lake / Sigma (`src/xe/`, `x86_64`):** 12-core `4P + 8E` `AVX-VNNI`/`AVX2`/`F16C` + **Intel Iris Xe** (`ENABLE_XE=1`, persistent unified-RAM `HOST_CACHED` Vulkan `subgroupAdd` compute arenas).

No `llama.cpp`, `ggml`, Python, or external ML frameworks are linked at runtime — only `libc`, `libm`, `pthread`, `libgomp`, `MAP_SHARED` GGUF v3 `mmap`s, and the selected accelerators (`/dev/aipu` ioctls for `NPU_BACKEND=cix` and `libvulkan.so.1` for `GPU_BACKEND=xe` or `mali`).

<br clear="right" />

---

## Post-Load Throughput

These are historical baseline comparisons. For the current development build, see the [I8 measurements](docs/mali-vulkan.md#i8-development-configuration-and-measurements).

### 1. CIX P1 (`8× Cortex-A720 SVE2 + Zhouyi v3 NPU`, `ggml-org` `Q2_K` + `Q8_0` `MTP2`)

| Workload (`128K` server / `8K` CLI, `--npu --compact-hc`) | `llama.cpp` Baseline | Unified Engine | Gain |
|---|---:|---:|---:|
| **Target-only decode (`T = 1`, no speculation)** | `7.66 tok/s` (`130.5 ms`) | **`13.33–13.49 tok/s`** (`74.1–75.0 ms/tok`) | **`+74–76%` faster** |
| **Speculative C-code decode (`MTP2` + `Tree2` + `N-Gram`)** | `~9.6 tok/s` | **`18.23–18.94 tok/s`** (`52.81 ms/tok`) | **`+90–97%` faster** |
| **Uncached `--npu` `MTP2 + N-Gram` prefill (`1,834` tok cold)** | `26.08 tok/s` CPU | **`47.33 tok/s`** (`~55+ tok/s` warm trunk) | **`+81.5%` faster** |
| **Multimodal vision (`mmproj-Q8_0`, NYT Apollo 11 OCR)** | N/A | **`37.24 tok/s` prefill, `75.7 ms` cached TTFT, `17.79 tok/s` decode** | **Exact fine-print OCR** |
| **Exact / `Replay A` / `Pi` tool-turn TTFT** | `38.1 s` uncached | **`75.7–83.2 ms` exact / `0.65–1.98 s` `Pi` tool** | **`19×–503×` faster** |

### 2. Intel Core i5-1340P + Iris Xe (`4P + 8E AVX-VNNI + Vulkan`, `ENABLE_XE=1`)

| Workload (`RCO8` + `40.96 GB` `BF16` `--ple` + `MTP2`, `128K` ctx) | Initial Port (`C07a`) | Unified Engine | Gain |
|---|---:|---:|---:|
| **Target-only decode (`T = 1`, no speculation)** | `5.04 tok/s` (`198.4 ms`) | **`16.84 tok/s`** (`59.37 ms/tok`) | **`3.34×` faster** |
| **Speculative C-code decode (`MTP2` + `N-Gram 6/127`)** | `3.86–4.27 tok/s` | **`22.31 tok/s`** (`44.83 ms/tok`) | **`5.2×` faster** |
| **Live `--agent` multi-turn tool loops (`128K` ctx)** | `1.90 tok/s` e2e (`125.7 s`) | **`21.31–24.12 tok/s` decode** (`9.62 s` warm) | **`5.6–13.1×` faster** |
| **Uncached live HTTP prefill (`958`–`1,824` tok)** | `~18–25 tok/s` | **`119.62–122.28 tok/s`** (`125.3 tok/s` trunk) | **`4.9–6.8×` faster** |
| **Prefix / `preEncode` / `--agent` cached TTFT** | `16.8–22.4 s` uncached | **`69.5 ms` exact / `0.49 s` `preEncode`** | **`27×–241×` faster** |

---

## CPU and accelerator layout

Select `CPU_ISA`, `GPU_BACKEND`, and `NPU_BACKEND` independently. A CPU does not imply a particular GPU or NPU. See the [provider interface and build matrix](docs/architecture.md#backend-selection).

| Directory | Contents |
|---|---|
| `src/` | Portable core engine: GGUF v3 reader (`gguf.*`), BPE tokenizer (`tokenizer.*`), generic/coarse-head quantizers (`quant.*`, `quant_generic.c`), `qwen4exp` layers (`layers.*`: 4-stream HC, `4,096`-entry PLE/Engram, 30× CoW WY GDN, 10× Flash/Sparse QSA), 40-block graph (`engine.*`), `MTP2`/`tree2`/N-Gram/DRY session (`speculative.*`), 27-layer ViT (`vision.*`), and Landlock `--agent` tools (`agent_tools.*`) |
| `src/cpu/{arm64,x86_64,generic}/` | CPU quantization, HC, recurrent/attention math, shared experts, sampling and vision. Arm SVE2/NEON/I8MM and x86 AVX-VNNI/AVX2/F16C are independent of device drivers. |
| `src/cix/` | Zhouyi NPU session, `/dev/aipu` driver and quarantine, X2 TEC assembler and cooperative `q2k`/`q4m`/`q8f` prefill. |
| `src/xe/` | Iris Xe GPU mapping, Vulkan compute arenas, shaders and cooperative scheduling. |
| `src/mali/` | [Experimental Mali-G720 Vulkan prefill](docs/mali-vulkan.md) with concurrent CPU and Zhouyi NPU work. Not enabled by default. |
| `src/accel_none/{gpu,npu}/` | Independent no-device providers. No Vulkan or Zhouyi runtime is needed for CPU-only inference. |
| `tools/` | `engine_server` (OpenAI `/v1/chat/completions` + Web UI + `--agent` + `Pi` XML/token-replay), `engine_main` CLI, offline unit/shard/prefix/QSA suites, and opt-in NPU/Xe hardware harnesses |

---

## Quickstart

### Build & Offline Verification

```bash
# Portable CPU-only build, including mock tests
bash ./scripts/project-env.sh make CPU_ISA=generic GPU_BACKEND=none NPU_BACKEND=none check-offline

# CIX P1 (Armv9.2 SVE2 + Zhouyi NPU, default ENABLE_XE=0)
bash ./scripts/project-env.sh make -j8 all check-offline check-repair check-webui
bash ./scripts/project-env.sh make check-shards

# Intel Raptor Lake + Iris Xe (ENABLE_XE=1)
bash ./scripts/project-env.sh make -j8 ENABLE_XE=1 all check-offline check-repair check-webui
bash ./scripts/project-env.sh make -j1 ENABLE_XE=1 check-xe-fallback check-shards
```

### Run `engine_server` (OpenAI API + Web UI on `:9932`)

With Bun installed, `make all` builds a versioned UI beside the binaries. `make build-webui` refreshes it; `make stage-runtime` stages it with the binaries. `webui/` is the pristine upstream capture, not a deployable root. Reload old tabs after updating.

`engine_server` auto-enables `--npu` when `/dev/aipu` is present on CIX P1 (or `--xe` when built with `ENABLE_XE=1`), `--compact-hc` (Q8 HC, full Q8 target head and optional coarse MTP drafter), reasoning and output loop guards (neutral repetition penalties by default), sibling `mtp-*`/`mmproj-*` auto-discovery, startup preamble pre-warming, and Web UI speed settings:

```bash
# CIX P1 systemd user service (~/.local/lib/qwen4-zhouyi-engine, port 9932)
make install-service
XDG_RUNTIME_DIR="/run/user/$(id -u)" systemctl --user status qwen4-zhouyi-engine.service

# Foreground launch (CIX P1 or Intel Xe)
"$BUILD/engine_server" \
  --host 0.0.0.0 --port 9932 \
  --mtp-model /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf
```

---

## Documentation

- [CIX P1 runbook](docs/cix-runbook.md): service, rollback and verified 8K/32K fixtures. See [the plan](plan.md#i12--cix-p1-review-and-next-experiments) for next experiments.

- **[Prefill & Quantization Pipelines (Mermaid Diagrams)](docs/prefill-and-quantization-pipelines.md)** — End-to-end hybrid `qwen4exp` prefill graph, cooperative NPU/Xe + CPU scheduling, and `Q2_K`/`Q4_K`/`Q8_0`/`I8MM`/`output_q2h` pipelines.
- **[Architecture & Math Spec](docs/architecture.md)** — Per-chipset module map (`src/`, `src/cix/`, `src/xe/`), 3-shard GGUF layout, `output_q2h` head, and `qwen4exp` equations.
- **[Zhouyi v3 NPU Kernels](docs/npu-kernels.md)** — Pure-C X2 VLIW TEC assembler (`q2k`, `q4m`, `q8f`), 13-task TCB chains, and ASID0 arenas on CIX P1.
- **[Sigma Iris Xe Runbook & Options](docs/sigma-xe.md)** — `ENABLE_XE=1` Vulkan arenas, `qwen4-cix-sigma-lan.service`, Web UI speed settings, and `QWEN4_XE_*` tuning.
- **[Prefix Caching, CoW Slabs & Speculation](docs/prefix-caching-and-speculation.md)** — 2 MiB CoW GDN slabs, `vllm#75424` branched KV tails, `vllm#75697` reasoning eviction, and `MTP2`/`Tree2` + Ranked N-Gram.
- **[Repetition Loop Root Causes, Sampling & Weight Repair](docs/qwen4-loop-mitigation-report.md)** — Uncalibrated `IQ4_NL` PLE + 2-bit SwiGLU analysis, DRY/window penalties, `<think>` circuit-breaker, `--ple`, and `RCO8` repair.
- **[Local Pi Provider Setup](docs/pi-provider.md)** — `models.json` setup, Qwen4 `<tool_call>` control tokens, tool-call token-ID replay, and multi-turn coding-agent usage.
- **[Implementation Tracker](plan.md)** — Verification gates, checklist history, and SHA-256 provenance.

---

## License

Original engine code and documentation are released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions. The vendored [Llama Chat Web UI](webui/PROVENANCE.md) includes third-party dependencies, OFL-1.1 fonts, and **CC-BY-NC-4.0** artwork (verify with `make check-webui`), and the six pinned NPU `.bin` reference blobs are covered by [`assets/SHIPPING_EXCEPTION.md`](assets/SHIPPING_EXCEPTION.md); the complete distribution is therefore not MIT-only.
