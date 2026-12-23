# Sigma `xe` verification

Use the original CIX engine checkpoint: the three ggml-org `Q2_K` shards (882 tensors) and the separate Unsloth `Q8_0` MTP sidecar (32 tensors). On Sigma they are in `projects/models/Qwen4-35B-A3B-Q2_K-ggml-org/` relative to the workspace. Check the files with `sha256sum --check SHA256SUMS` from that directory. `SOURCES.txt` records the pinned URLs. GSQ-RCO is a different checkpoint and is not part of this verification.

The [Sigma benchmark archive](benchmarks/sigma-xe/README.md) contains the tuned MoE reports, fixtures, end-to-end agentic logs, and checkpoint file checksums. When `--xe` is passed, `forward_pass_init` populates one persistent coherent unified-RAM MoE weight arena (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) per layer, drops the unmapped source GGUF page-cache spans (`madvise` + `posix_fadvise`), dispatches batched MoE prefill chunks (`n_rows >= 16`, configurable via `QWEN4_XE_MOE_MIN_ROWS`) directly to Iris Xe with zero `userptr` pins or dirty-page marks, and shares the same unified WB-cached pointers with the multi-row AVX-VNNI CPU decode path.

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

On an isolated CPU-only tool loop with this speculation profile and low reasoning effort (`0,2,4,6` P-cores), the initial port (C07a) decoded at 3.86–4.27 tok/s (1.90 tok/s including prefill; 125.7 s total). After adding multi-row AVX-VNNI/AVX2/F16C `Q8_0`, `Q2_K`, `Q4_K`, `4x8` transposed `BF16`, VNNI `q2h` draft-head, GDN, and QSA kernels (C26–C27), the same three-turn CPU-only tool loop prefills at **20.4–24.8 tok/s** and decodes at **11.2–12.7 tok/s** (**38.3–39.0 s** total; **4.80–4.89 tok/s** end to end, 3.28× faster). Warm short-prompt decode on four P-cores reaches **10.75 tok/s** without MTP (`93.0 ms/tok`) and **10.87–10.94 tok/s** with MTP2 (`91.4 ms/tok`).

For the fastest overall Sigma profile (`--xe`: batched `>= 16`-row MoE prefill on Iris Xe over persistent unified-RAM coherent arenas, single-row decode on 4-P-core AVX-VNNI CPU, no `QWEN4_XE_REFLINK_DIR` required), build with `ENABLE_XE=1` and run:

```bash
QWEN4_CPUSET=0,2,4,6 GOMP_SPINCOUNT=0 bash scripts/project-env.sh make \
    ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include serve-cix-xe
```

Because `i915` rejects `I915_USERPTR_READ_ONLY` (`-ENODEV`) on Gen12 and marks writable `userptr` pages dirty on unpin (`set_page_dirty_lock`), C28–C29 replace `userptr` imports with persistent native `HOST_CACHED` Vulkan arenas set up once at model load for both routed MoE (`Q2_K`/`Q4_K`) and full-width dense `Q8_0` projections (`attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`, `mtp.eh_proj`), dropping the unmapped source GGUF page-cache spans immediately so CPU decode and Iris Xe prefill share 1× RAM (`12.6–14.6 GiB` `MemAvailable` remaining at `--ctx-size 131072`, `Writeback: 0 kB`).

C29 adapts CIX `F1`'s cooperative async accelerator/CPU execution (`qwen4_xe_dense_q8_0_coop` with register-hoisted `dp4a` `xe_q8_0.comp` `PHASE = 1`, `2.2–3.6×` faster than 4-P-core AVX-VNNI at `M = 256`, `max_abs <= 1.7e-5`) alongside unsplit `1,024`-token `--xe` prefill chunks, AVX2/F16C register-tiled QSA V-accumulation for `pos >= 256`, high-water-mark lazy zeroing on `128K` QSA/MTP KV caches, intra-batch deduplicated `4,096`-entry PLE Engram caching, AVX2 `WY` chunked GDN + `ssm_fast_forward`, and $O(1)$ intrusive-LRU expert caching:

- **1,339-token uncached prompt (`MTP2 + N-Gram`, `--xe`):** **40.00 tok/s** prefill (`33.47 s`, `43.59 tok/s` 40-layer trunk — **+90.9%** over `20.95 tok/s` `256`-chunk baseline) and **11.93 tok/s** decode (`engram_hits = 418/1411`).
- **938-token C-header edit (`MTP2 + N-Gram 6/127`, `--xe`):** **45.63 tok/s** prefill (`20.56 s`, `48.57 tok/s` 40-layer trunk) and **27.59 tok/s** (`36.25 ms/tok`) wide speculative decode (`145/145` N-Gram + `5/5` MTP2 accepted across `160` Xe MoE dispatches).
- **3-turn agentic tool loop (`--ctx-size 131072`, `--xe`):** **31.3 s** cold (`32.0 tok/s` mean prefill, `12.2 tok/s` decode, **5.97 tok/s** e2e), **28.0 s** warm uncached (**37.5 tok/s** mean / **39.5 tok/s** peak prefill, **13.1 tok/s** mean decode, **6.67 tok/s** e2e), and **14.6–14.9 s** with multi-branch prefix checkpoints (`93.5–100.8 ms` TTFT, **12.8 tok/s** e2e; `vllm#75424` sibling `B` `2.63 s` TTFT and replay `A` after `B` `97.0 ms` TTFT).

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

All requests emitted `15 16 15 16 15 16 15 16`. Each Xe process completed 2,722 dispatches with no errors; unsupported shapes and unmapped weights still ran on CPU. The baseline imported buffers and waited on a fence for each projection. This path is slower than CPU, so the LAN service remains CPU-only. Evidence is under the workspace's `tmp/qwen4-zhouyi-engine/runs/cix-xe-mapping-1c7352350cc2/` and `cix-xe-reflink-1c7352350cc2/`.

### Reusing Q8_0 dispatch resources

The Xe path now reuses the command buffer, fence, descriptor set and activation buffers. In a baseline / reuse / reuse / baseline run on the same short prompt, prefix-replay decode rose from **0.68 tok/s** to **0.71–0.81 tok/s**. The experimental 64 MiB import cache had zero hits across the full graph and skipped 16 projections per run that exceeded its budget. A 3 GiB trial stalled in repeated i915 `EXECBUFFER2` `EAGAIN` retries. The cache is off unless `QWEN4_XE_CACHE_WEIGHTS=1` is set. Logs: `tmp/qwen4-zhouyi-engine/runs/xe-reuse-e11de3c84d4c/`.

### Grouped Q2_K/Q4_K MoE prototype: no-go

`hw-xe-moe` compares the existing CPU MoE block with an isolated Vulkan prototype. Both use the real CIX router and weights with token embeddings as input. The CPU routes tokens, runs the shared expert and applies the final top-8 weighted sum. Xe runs paired Q2_K gate/up, SwiGLU, Q8_K requantisation and Q4_K down in one submission per group of up to 32 contiguous experts. Weights come from file-backed imports; intermediates stay on the GPU between dispatches. A shard can end mid-page, so the anonymous reflink is padded to the page boundary while tensor bounds still use the original file size.

```bash
RUN_PURPOSE=xe-moe QWEN4_CPUSET=0,2,4,6 OMP_NUM_THREADS=4 GOMP_SPINCOUNT=0 \
QWEN4_X86_SIMD=avx-vnni QWEN4_CTX_SIZE=512 bash scripts/project-env.sh exec bash -c '
    export QWEN4_XE_REFLINK_DIR="$TMPDIR"
    exec timeout -k 3 35 taskset -c 0,2,4,6 bash scripts/project-env.sh make \
        ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include hw-xe-moe
'
```

Median of three paired runs per case after warmup. These are isolated MoE block times, not end-to-end prefill rates.

| Block | Rows | CPU wall | Xe wall | Xe device |
|---|---:|---:|---:|---:|
| 0 | 16 | 24.6 ms | 101.1 ms | 77.2 ms |
| 0 | 32 | 37.3 ms | 128.3 ms | 87.9 ms |
| 0 | 64 | 71.7 ms | 218.3 ms | 175.7 ms |
| 0 | 128 | 107.4 ms | 432.0 ms | 314.2 ms |
| 36 | 16 | 15.8 ms | 61.9 ms | 41.8 ms |
| 36 | 32 | 34.1 ms | 113.3 ms | 82.6 ms |
| 36 | 64 | 57.1 ms | 206.1 ms | 163.1 ms |
| 36 | 128 | 107.7 ms | 379.3 ms | 313.2 ms |

All 24 pairs passed the existing `3e-5` absolute-error gate; maximum error was `1.09e-7`. Xe was 3.0–4.1× slower by median wall time. Host import calls took under 0.4 ms median per block; submit/wait also includes driver work such as page pinning. Device timestamps alone exceeded the full CPU block time in all eight cases. The shader groups routing but still computes one token/output pair per workgroup, with byte-wise unpack and shared-memory reductions. A follow-up should tile several tokens of the same expert together so they reuse decoded weights. Keep the prototype in `hw-xe-moe`; the engine does not dispatch it. Logs: `tmp/qwen4-zhouyi-engine/runs/xe-moe-e11de3c84d4c/`.

### Repeat with the inference services stopped

Both Sigma inference units were stopped before this repeat. Ports 9932 and 11434 stayed closed. Two runs of the same benchmark passed all 48 parity pairs. Xe took **3.0–4.6×** the CPU wall time across case medians. At 128 rows, blocks 0 and 36 took **106–117 ms** on CPU and **381–394 ms** on Xe; device timestamps alone took **313–334 ms**. Nonzero GT clock samples had medians of 1,450 and 1,250 MHz, and both runs reached the 1,450 MHz limit. No PL1, PL2 or thermal throttle flag appeared in the samples. These measurements do not identify a specific GPU bottleneck, but stopping the services did not close the gap.

ANV on this device advertises accelerated packed 4×8-bit integer dot products (signed and mixed signedness) and compute subgroup arithmetic. The prototype uses byte-wise multiply/add and shared-memory reductions instead. The next comparison should use the exact same CIX expert tensors and activation/route fixtures with GGML's tiled Vulkan `MUL_MAT_ID` kernels as a reference. Run a small resident-buffer control first, then compare the same kernel with file-backed imports to isolate the cost of the memory path. Prioritise packed integer dots and tiling several tokens per expert if the reference shows headroom. Keep the existing CPU path unless the complete MoE block wins, including routing and reduction, at realistic prefill batch sizes and the existing parity limit.

Logs and sampled clocks: `tmp/qwen4-zhouyi-engine/runs/xe-moe-idle-e11de3c84d4c/`.

### Earlier matched fallback run on Sigma

Two fresh processes per setting, in CPU / `--xe` / `--xe` / CPU order. Both used AVX-VNNI on logical CPUs `0,2,4,6`, a 512-token context, six-token prompt `Hello, world! 1` and eight greedy output tokens without MTP. The repeated request reused five prompt tokens. No OS page-cache eviction was requested.

| Setting | First prefill | First decode | Repeated prefill (1 evaluated token) | Repeated decode | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `--cpu-only` | 799–806 ms | 6.78–7.39 tok/s | 143–155 ms | 6.52–6.70 tok/s | 5.01 GiB |
| `--xe` (CPU fallback) | 726–764 ms | 6.29–6.67 tok/s | 143–151 ms | 7.38–7.58 tok/s | 5.01 GiB |

All requests emitted `15 16 15 16 15 16 15 16`. Each `--xe` process reported zero dispatch attempts, zero successes and 2,722 eligible calls falling back because the backend was unavailable. Neither row measures GPU performance. Evidence is under the workspace's `tmp/qwen4-zhouyi-engine/runs/cix-xe-live-1c7352350cc2/` and `cix-xe-final-1c7352350cc2/`. See [the tracker](../plan.md) for remaining gates.
