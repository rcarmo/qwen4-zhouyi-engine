# Sigma `xe` verification

Use the original CIX engine checkpoint: the three ggml-org `Q2_K` shards (882 tensors) and the separate Unsloth `Q8_0` MTP sidecar (32 tensors). On Sigma they are in `projects/models/Qwen4-35B-A3B-Q2_K-ggml-org/` relative to the workspace. Check the files with `sha256sum --check SHA256SUMS` from that directory. `SOURCES.txt` records the pinned URLs. GSQ-RCO is a different checkpoint and is not part of this verification.

## CPU verification

From the engine checkout:

```bash
bash scripts/project-env.sh make paths validate-paths
QWEN4_CPUSET=0,2,4,6 bash scripts/project-env.sh make all check-offline check-shards check-webui
QWEN4_X86_SIMD=avx-vnni bash scripts/project-env.sh make check-cix-quant GGML_CPU_SO=/path/to/libggml-cpu.so
```

The GGML oracle is test-only. Use llama.cpp revision `8a7564c5257d9cf6ff4220a2a50845f189522db0`. Repeat with `QWEN4_X86_SIMD=scalar` and `avx2` to check the other dispatch paths. The original CIX `Hi` fixture generates token IDs `11 271 40 1044 4313 310 958 279`, with and without the external MTP sidecar.

## Run the CIX MTP profile on Sigma

The separate CPU-only LAN instance serves the [Web UI](http://192.168.1.70:9932/) and the OpenAI-compatible API at `http://192.168.1.70:9932/v1` (model `qwen4-cix-mtp`). It runs as the transient user unit `qwen4-cix-sigma-lan.service`. It has no API authentication; use it only on a trusted LAN. The existing llama.cpp service on port 11434 is unchanged.

For a foreground loopback instance, use:

```bash
QWEN4_CPUSET=0,2,4,6 bash scripts/project-env.sh make serve-cix-cpu
```

This runs a separate foreground server at `http://127.0.0.1:9932/v1`; it does not install a service or change the live llama.cpp configuration. It uses the original CIX three-shard checkpoint and Q8_0 MTP sidecar, MTP depth 2, the default compact `q2h` head and Q4_K draft experts, and ranked adaptive n-gram speculation (`6/127`). Both accelerators are disabled. Override `CIX_CPU_PORT`, `CIX_CPU_CTX`, `MODEL_DIR` or `MTP_MODEL` if needed.

On an isolated CPU-only tool loop with this speculation profile and low reasoning effort, Sigma decoded at **3.86–4.27 tokens/s** across two native tool calls and a capped final answer. It produced 239 tokens in 125.7 seconds of request time (**1.90 tokens/s** including prefill). Prompt lengths were 337, 525 and 626 tokens; the latter two turns reused 417 and 554 tokens. This run did not compare against MTP-off on the same workload.

## Vulkan build and validation

```bash
bash scripts/project-env.sh make ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include all check-xe-fallback
```

Omit `VULKAN_INCLUDE` if the headers are installed system-wide. This adds `-xe` to the build directory from `scripts/project-env.sh paths`. Use `--xe` to activate Vulkan in the CLI or server. `--cpu-only` overrides both `--xe` and `--npu`. To regenerate the checked-in SPIR-V, run `bash scripts/build-xe-shader.sh update` with glslang 16.2.0 and SPIRV-Tools 2026.1. Use `check` to verify the artifacts are reproducible.

On Sigma's Mesa 26.2.7/i915 stack, `GEM_EXECBUFFER2` returned `EFAULT` when ANV imported a read-only GGUF mapping. A private writable mapping ran on the GPU, but i915's writable pins copied all tested weight pages into anonymous memory. A shared writable Btrfs reflink kept all tested pages file-backed (6,529, 2,177 and 2,177 pages across three projections). The tested spans still matched the source files byte for byte.

Set `QWEN4_XE_REFLINK_DIR` to a workspace scratch directory on the same Btrfs filesystem as the weights. The engine opens the source read-only, creates an unnamed inode with `O_TMPFILE`, shares the file extents with `FICLONE`, and maps the clone `MAP_SHARED`. GPU imports use the clone's file-backed pages directly. The shader reads the weights; activations and results still use separate buffers. First access can fault pages into the clone's own page cache. Unset the variable to disable reflinking. If cloning fails, the original read-only mapping is used and i915 skips it. No path copies the GGUF as a fallback.

```bash
RUN_PURPOSE=cix-xe-reflink bash scripts/project-env.sh exec bash -c '
    export QWEN4_XE_REFLINK_DIR="$TMPDIR"
    exec bash scripts/project-env.sh make ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include hw-xe
'
```

`hw-xe` passed all three real Q8_0 projections, with maximum absolute error `2.6226e-6` and no fallback. The backend supports single-input-row Q8_0 operations within device limits. It uses CPU for other operations. On uncertain completion, it disables the queue and retains the backing mappings until process exit.

## Benchmark gate

Run CPU and CPU+Xe with the same Xe-enabled binary, weights, prompt, context, CPU affinity, SIMD mode and token count. Use `--spec-type none` to measure the target engine and `--repeat-warm 1` to include a prefix-replay round. Use fresh processes and alternate order. Report first-request and repeated-request times separately; a fresh process does not imply a cold OS page cache. Do not clear the system page cache. Record token IDs, evaluated and cached prompt lengths, prefill and decode rates, peak RSS and Xe counters. Treat attempted-but-failed dispatches separately from unsupported shapes that legitimately stayed on CPU.

### Matched zero-copy run on Sigma

Four fresh processes ran CPU / Xe / Xe / CPU with `QWEN4_XE_REFLINK_DIR` set for both modes. All used the same six-token prompt (`Hello, world! 1`), eight greedy output tokens, AVX-VNNI on logical CPUs `0,2,4,6` and no speculation. Prefix replay reused five prompt tokens.

| Setting | First prefill | First decode | Repeated prefill (1 evaluated token) | Repeated decode | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `--cpu-only` | 4.05–4.39 s | 1.38–3.20 tok/s | 160–378 ms | 6.71–7.37 tok/s | 5.52–5.80 GiB |
| `--xe` | 4.23–4.44 s | 0.46–0.52 tok/s | 1.45–1.65 s | 0.55–0.68 tok/s | 5.87 GiB |

All requests emitted `15 16 15 16 15 16 15 16`. Each Xe process completed 2,722 dispatches with no errors; unsupported shapes and unmapped weights still ran on CPU. The current backend creates and imports buffers and waits on a fence for each projection. This path is slower than CPU, so the LAN service remains CPU-only. Evidence is under the workspace's `tmp/qwen4-zhouyi-engine/runs/cix-xe-mapping-1c7352350cc2/` and `cix-xe-reflink-1c7352350cc2/`.

### Earlier matched fallback run on Sigma

Two fresh processes per setting, in CPU / `--xe` / `--xe` / CPU order. Both used AVX-VNNI on logical CPUs `0,2,4,6`, a 512-token context, six-token prompt `Hello, world! 1` and eight greedy output tokens without MTP. The repeated request reused five prompt tokens. No OS page-cache eviction was requested.

| Setting | First prefill | First decode | Repeated prefill (1 evaluated token) | Repeated decode | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `--cpu-only` | 799–806 ms | 6.78–7.39 tok/s | 143–155 ms | 6.52–6.70 tok/s | 5.01 GiB |
| `--xe` (CPU fallback) | 726–764 ms | 6.29–6.67 tok/s | 143–151 ms | 7.38–7.58 tok/s | 5.01 GiB |

All requests emitted `15 16 15 16 15 16 15 16`. Each `--xe` process reported zero dispatch attempts, zero successes and 2,722 eligible calls falling back because the backend was unavailable. Neither row measures GPU performance. Evidence is under the workspace's `tmp/qwen4-zhouyi-engine/runs/cix-xe-live-1c7352350cc2/` and `cix-xe-final-1c7352350cc2/`. See [the tracker](../plan.md) for remaining gates.
