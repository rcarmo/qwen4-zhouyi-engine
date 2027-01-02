# Sigma `xe` verification

Use the original CIX engine checkpoint: the three ggml-org `Q2_K` shards (882 tensors) and the separate Unsloth `Q8_0` MTP sidecar (32 tensors). On Sigma they are in `projects/models/Qwen4-35B-A3B-Q2_K-ggml-org/` relative to the workspace. Check the files with `sha256sum --check SHA256SUMS` from that directory. `SOURCES.txt` records the pinned URLs. GSQ-RCO is a different checkpoint and is not part of this verification.

The [Sigma benchmark archive](benchmarks/sigma-xe/README.md) contains the tuned MoE reports, fixtures, end-to-end agentic logs, and checkpoint file checksums. When `--xe` is passed, `forward_pass_init` populates one persistent coherent unified-RAM MoE weight arena (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) per layer, drops the unmapped source GGUF page-cache spans (`madvise` + `posix_fadvise`), dispatches batched MoE prefill chunks (`n_rows >= 128`, configurable via `QWEN4_XE_MOE_MIN_ROWS`) directly to Iris Xe with zero `userptr` pins or dirty-page marks, and shares the same unified WB-cached pointers with the multi-row AVX-VNNI CPU decode path.

## CPU verification

From the engine checkout:

```bash
bash scripts/project-env.sh make paths validate-paths
QWEN4_CPUSET=0,2,4,6 bash scripts/project-env.sh make all check-offline check-repair check-webui
# On Sigma, stop the service before any full model test. Run each test separately.
QWEN4_CPUSET=0,2,4,6 bash scripts/project-env.sh make check-shards
QWEN4_X86_SIMD=avx-vnni bash scripts/project-env.sh make check-cix-quant GGML_CPU_SO=/path/to/libggml-cpu.so
```

The GGML oracle is test-only. Use llama.cpp revision `8a7564c5257d9cf6ff4220a2a50845f189522db0`. Repeat with `QWEN4_X86_SIMD=scalar` and `avx2` to check the other dispatch paths. The original CIX `Hi` fixture generates token IDs `11 271 40 1044 4313 310 958 279`, with and without the external MTP sidecar.

The second original fixture, `Hello, world! 1`, generates `15 16 15 16 15 16 15 16`. Both the deployed `d904e9a` and the first review build missed it. Contracting the scaled Q8_0 block product with the running sum changed rounding. The vectorised GDN recurrence also changed reduction order. The revised x86 Q8_0 kernels round the scaled block before addition. Non-compact GDN uses the reference reduction order, including during replay. `--compact-hc` keeps the fast recurrence.

On 26 December 2026 both fixtures matched the unchanged references in all 24 cases: scalar, AVX2 and AVX-VNNI, with and without MTP, on a cold prompt and an immediate repeat. The offline suite includes a separate opposing-block test for Q8_0 rounding. These results apply to the original shards without compaction. The LAN service uses different weights and has its own comparison below.

## Sparse attention review

The 4.7K HTTP comparison for `d904e9a` did **not** show a speedup. The earlier run processed 4,706 tokens in 41.397 s (113.68 tok/s). The later run processed 4,694 in 44.936 s (104.46 tok/s). The prompts differed. Flash2 required at least eight tokens per pool and at most 64 pools. The CIX model uses four and 512 respectively, so it never ran that kernel.

The revised CPU path emits selected pool IDs in order using a bitset and gathers values in 16-key tiles. `make check-qsa` compares projected attention against a scalar reference, including batches crossing the 256-score scratch boundary and the first sparse row. To time just this stage, run the resulting `check_qsa --bench` with `QWEN4_COMPACT_HC=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=false GOMP_SPINCOUNT=5000` on CPUs `0,2,4,6`.

| Synthetic KV offset | Before | Revised | Median time reduction |
|---:|---:|---:|---:|
| 4,096 | 19.475 ms | 14.806 ms | 24.0% |
| 16,384 | 27.100 ms | 23.546 ms | 13.1% |

Each cell is the median of six samples, alternating build order. Each sample averaged three passes over 96 queries after warm-up. The baseline extracted the same scoring function before tuning. Checksums matched at both offsets. These times exclude weight projections, all other layers and HTTP handling.

## Matched service checks

On 26 December 2026 the final review build matched all 16 HTTP records from `d904e9a` on prompt, cache and generation token counts and output. Both runs used the same RCO8 shards, BF16 PLE, MTP2, `--xe` and `--compact-hc`. Each run started with a 753-token warm-up. The table gives median tok/s and range for three samples per build.

| Workload | `d904e9a` | Final review build |
|---|---:|---:|
| Uncached prefill, 1,125–1,126 tokens | 118.45 (111.73–120.56) | 122.16 (118.21–122.39) |
| Uncached prefill, 4,931–4,932 tokens | 75.10 (73.54–105.97) | 105.66 (77.90–114.92) |
| Greedy Python completion, 80 tokens | 20.38 (20.11–20.40) | 20.39 (19.20–20.76) |

Each prefill used `max_tokens: 0`. Its exact replay evaluated zero tokens and took 1 ms at the client's reporting precision. The three greedy requests used `temperature: 0`, `seed: 817` and `cache_prompt: false`. Decode was effectively unchanged. The long-prompt ranges overlap and the original build ran first. These samples do not establish a repeatable service speedup.

Switching the image from red to blue and back recomputed 101 tokens each time and returned the correct colour. A request with 16 distinct images evaluated 1,091 tokens and reused all of them on replay. A separate client disconnected during prefill. The slot returned to idle in 0.256 s with no cached tokens. A fresh 12-token request, exact replay and five-token generation then passed. `/detokenize` rejected `1.1` and `1e100` with HTTP 400. The service cgroup peaked at 19.22 GiB with no OOM events or automatic restarts during the checks.

### MoE dispatch threshold

Keep `QWEN4_XE_MOE_MIN_ROWS` at 128. The earlier four-thread result on two CIX blocks did not hold consistently across 40 RCO8 blocks on 12 threads. At 64 rows, the lower threshold took 22.2% longer in alternating pairs and 3.9% less time after warm-up (median paired ratios).

The cooperative path won all 120 warmed pairs at 96, 112 and 127 rows in the [isolated block test](benchmarks/sigma-xe/c116/README.md). In the [live 128/96/128 comparison](benchmarks/sigma-xe/c119/README.md), 96 changed the 127-token greedy completion and beat both 128 runs on only 2 of 15 affected prefills. Both 128 runs returned identical choices on all 31 requests. The service runs the original 128-row binaries.

### Rollback on Sigma

Run only one full model at a time on this 32 GiB host. Stop the service and check for other model processes before running `check-shards`, `check-xe-fallback`, `hw-xe`, `hw-xe-moe` or the standalone CLI. Use the HTTP API while the service is running.

The review saved the original `engine_server` and `engine_main` together and tested restoring them. The [tracker](../plan.md#review-of-d904e9a) records the local backup and hashes. To roll back, first verify both backups and drain incoming requests. Confirm `/slots` is idle. Stop `qwen4-cix-sigma-lan.service` with `systemctl --user stop` and verify that no model process remains. Install both originals with mode `0755` in `~/.local/lib/qwen4-zhouyi-engine/bin/` and compare them with the backups before starting the unit. Check `/health` for `status: ok` and `mtp_ready: true`, then test a short completion. Restoring `d904e9a` also restores the known numerical discrepancy.

## Default Sigma LAN profile: Xe with MTP and ranked adaptive n-gram

The tracked [Sigma LAN user unit](../systemd/user/qwen4-cix-sigma-lan.service) matches the installed unit (`~/.config/systemd/user/qwen4-cix-sigma-lan.service`, binaries staged under `~/.local/lib/qwen4-zhouyi-engine`). It serves the [Web UI](http://192.168.1.70:9932/) (`http://sigma.local:9932/`) and the OpenAI-compatible API at `http://192.168.1.70:9932/v1` (model `qwen4-xe-mtp`, PiClaw provider `local-cix/qwen4-xe-mtp`) with a 131,072-token context, `--xe --no-npu --compact-hc --reasoning-effort low`, the `Qwen4-35B-A3B-Q2_K-RCO8` shards (`8` RCO-critical MoE layers upgraded to `Q4_K`), `--ple` pointing at the lossless `BF16` Engram sidecar (see [`docs/qwen4-loop-mitigation-report.md`](qwen4-loop-mitigation-report.md)), and all Web UI speed settings enabled out of the box via `/props` (`ui_settings` / `webui_settings`) and the `sigma-integrity-v3` bootstrap (`preEncodeConversation: true` backed by zero-head `max_tokens == 0` KV/GDN/MTP pre-warming, `excludeReasoningFromContext: false`, `backend_sampling: true`, `reasoningEffortDefault: "low"`, deterministic first-line titles, `maxImageMPixels: 1`, and persistent message + agentic turn `tok/s` telemetry). Pass `--api-key <key>` if authentication is required outside a trusted LAN.

The unit supplies the MTP sidecar and leaves `--spec-type` unset: the server defaults enable MTP when the sidecar is available and ranked adaptive n-gram (`6/127`). API clients can opt out independently with `enable_mtp: false` and `enable_ngram: false`. No other machine profile is changed.

The frozen 40-case greedy comparison on the deployed `72fffc5` 128K Xe profile produced matching visible and reasoning hashes, finish reasons and generated-token counts for all 40 pairs. Both modes scored 36/40 exact and 40/40 sane. These are API response comparisons, not token-ID parity or a general quality claim.

| Mode | Aggregate prefill (tok/s) | Aggregate decode (tok/s) | Accepted / offered drafts |
|---|---:|---:|---:|
| Plain (both disabled) | 84.635 | 14.076 | — |
| Combined MTP + ranked adaptive n-gram | 85.540 | 20.155 | 14,100 / 21,082 |

Both generated 24,781 tokens. Combined decode was 43.2% faster on this suite. The proposal counts combine both drafters. Evidence: `eval/paired-summary.json` and `eval-results.sha256` in the workspace’s `tmp/qwen4-zhouyi-engine/runs/deploy-72fffc5/`.

For a foreground CPU-only loopback instance, use:

```bash
bash scripts/project-env.sh make serve-cix-cpu
```

This runs a foreground server at `http://127.0.0.1:9932/v1` using all 12 physical cores (`4P + 8E`), the original CIX three-shard checkpoint and `Q8_0` MTP sidecar, MTP depth 2 (`q2h` coarse/exact head and `Q2_K`/`Q4_K` draft experts), and ranked adaptive n-gram speculation (`6/127`). Override `CIX_CPU_PORT`, `CIX_CPU_CTX`, `MODEL_DIR` or `MTP_MODEL` if needed.

On an isolated CPU-only tool loop with this speculation profile and low reasoning effort (`0,2,4,6` P-cores), the initial port (C07a) decoded at 3.86–4.27 tok/s (1.90 tok/s including prefill; 125.7 s total). After adding multi-row AVX-VNNI/AVX2/F16C `Q8_0`, `Q2_K`, `Q4_K`, `4x8` transposed `BF16`, VNNI `q2h` draft-head, GDN, and QSA kernels (C26–C27), the same three-turn CPU-only tool loop prefills at **20.4–24.8 tok/s** and decodes at **11.2–12.7 tok/s** (**38.3–39.0 s** total; **4.80–4.89 tok/s** end to end, 3.28× faster). Warm short-prompt decode on four P-cores reaches **10.75 tok/s** without MTP (`93.0 ms/tok`) and **10.87–10.94 tok/s** with MTP2 (`91.4 ms/tok`).

For the fastest overall Sigma profile (`--xe --compact-hc`: cooperative `>= 128`-row dense `Q8_0` and MoE prefill on Iris Xe + 12-core `4P + 8E` AVX-VNNI CPU over persistent unified-RAM `HOST_CACHED` arenas with `2 MiB` THP, no `QWEN4_XE_REFLINK_DIR` required), build with `ENABLE_XE=1` and run:

```bash
bash scripts/project-env.sh make ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include serve-cix-xe
```

`src/hw_caps.h` now auto-discovers all 12 physical cores (`4` Golden Cove P-cores `0,2,4,6` + `8` Gracemont E-cores `8..15`, ordered P-first so `qwen4_omp_range` assigns `2.4:1` capacity-weighted contiguous slices while 4-way sub-tiled dynamic stealing handles irregular `T = 1..15` MoE/GDN tasks; set `QWEN4_PERF_ONLY=1` for P-cores only) and initializes the server's OpenMP team directly on `infer_exec_worker_main` with `GOMP_SPINCOUNT=20000` so CPU barriers avoid `futex` syscalls while sleeping promptly during multi-millisecond `vkWaitForFences` waits.

Because `i915` rejects `I915_USERPTR_READ_ONLY` (`-ENODEV`) on Gen12 and marks writable `userptr` pages dirty on unpin (`set_page_dirty_lock`), C28–C36 replace `userptr` imports with persistent native `HOST_CACHED` Vulkan arenas (`MADV_HUGEPAGE` 2 MiB THP) set up once at model load for routed MoE (`Q2_K`/`Q4_K`), full-width dense `Q8_0` projections (`attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`, `mtp.eh_proj`), and `output.weight`, dropping the unmapped source GGUF page-cache spans immediately so CPU decode and Iris Xe prefill share 1× RAM (`10.9–15.2 GiB` `MemAvailable` remaining at `--ctx-size 131072`, `Writeback: 0 kB`).

C29–C40 combine:
1. **Asymmetric 12-core (`4P + 8E`) + 4-Column `q8_mx4_vnni` + 4-Row `q4k_quad_vnni` + 8-Subblock `q2k` + `MADV_HUGEPAGE` + Opt-In `--compact-hc` (`C30`, `C34`, `C36`, `C38`, `C40`)**: capacity-weighted `qwen4_omp_range` (`2.4:1` P:E), 4-column `q8_mx4_vnni` (`output.weight` LM head `10.24 ms` = **`52.8 GB/s`**), 4-row `q4k_quad_vnni` + SIMD 6-bit scale unpacking, 7-instruction 8-subblock `q2k_hsum8_weighted`, 2 MiB THP (`MADV_HUGEPAGE`), and opt-in `--compact-hc` (`QWEN4_COMPACT_HC=1`) load-time `BF16 -> Q8_0` compaction for the remaining `185 MB` of `HC` weights (`T = 1` drops to **71.67 ms** bit-exact and **69.45 ms peak / 70.09 ms mean** = **14.27–14.40 tok/s** unspeculated with `--compact-hc`, **`40.1 GB/s`** sustained LPDDR5 bandwidth).
2. **$O(1)$ Bigram Index + Neural-Anchored `3/4`-Gram MTP Extension + Fused `T = 2` `blk.40` Draft + 2-Branch `tree2` Verify (`C31`, `C38`, `C39`)**: incremental `4,096`-bucket bigram index across `128K` context, `Q2_K` `blk.40` draft `gate/up` (`-120 MiB` RSS), fused `T = 2` `[deferred_tok, id_last]` `eh_proj + hc_attn` catchup+draft, and 100% bit-exact 2-branch `[id_last, top1, top2]` tree verification when `p_top1 < 0.55 && p_top2 >= 0.25` (lifting non-repetitive C code decode to **20.09 tok/s** / `49.78 ms/tok` and pure technical prose with `ngram = 0/0` to **17.06–19.09 tok/s**).
3. **Subgroup-Reduced Phase-Specialised + GT-L3-Aware Hybrid Iris Xe Execution (`C32`, `C35`, `C36`)**: `GL_KHR_shader_subgroup_arithmetic` (`subgroupAdd`) across `xe_moe.comp` and `xe_q8_0.comp` (`PHASE = 1` `K = 2048`, `PHASE = 2` `K = 4096`), descriptor-binding delta caching, and GT-L3-resident `50/60/45%` splits for `>= 384` rows:
   - **Uncached `--xe --compact-hc` prefill & decode (`H9`–`H16`, `RCO8` + `40.96 GB` `BF16` `--ple` + `MTP2/Tree2` + `N-Gram 6/127`):** `8`-token L1d-resident `qsa_flash8_gqa_x86` (`QSA` `834 ms` @ `T=1024`, `920 ms` @ `pos=1K..2K`), zero-copy `qwen4_xe_moe_coop_reduce_ex` (`MoE` `2,527.2 ms` @ `T=1024`), `1.02 TFLOP/s` `q8_pack8x8_vnni` (`HC` `1,203 ms`), `hsum4x256_ps` fused `(kh, kh+16)` WY GDN (`3,544 ms`), split `W_e / W_h` `blk.40` `eh_proj` (`-37.5%` FLOPs), and zero-copy shared multi-row `q2h_mx4_vnni` trunk + MTP `output_q2h` (`head` `4.23 ms` @ `T=1`, `5.90 ms` @ `T=2`) push the `T = 1024` 40-layer trunk to **`8,174.6–8,229.7 ms` (`124.4–125.3 tok/s`)**, live HTTP / CLI end-to-end prefill to **`119.62–122.28 tok/s`** (`1,958`-tok 2-chunk CLI **`119.74 tok/s`**), pure target `forward(T = 1)` to **`59.37 ms` (`16.84 tok/s`)** (`T = 2` **`75.26 ms`**, `T = 3` **`87.02 ms`**), and live speculative server decode to **`21.16–24.12 tok/s`** (`18.33 tok/s` stochastic pure prose) at **`18.6 GiB`** peak cgroup RAM (`9.2 GiB` free, `0 B` swap).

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

`hw-xe` passed all three real Q8_0 projections, with maximum absolute error `2.6226e-6` and no fallback. The batch tests passed 8/8 dense arena dispatches and `hw-xe-moe` passed 33/33 MoE dispatches. Unsupported operations use the CPU. On uncertain completion, it disables the queue and retains the backing mappings until process exit.

## Benchmark gate

Run CPU and CPU+Xe with the same Xe-enabled binary, weights, prompt, context, CPU affinity, SIMD mode and token count. Use `--spec-type none` to measure the target engine and `--repeat-warm 1` to include a prefix-replay round. Use fresh processes and alternate order. Report first-request and repeated-request times separately; a fresh process does not imply a cold OS page cache. Do not clear the system page cache. Record token IDs, evaluated and cached prompt lengths, prefill and decode rates, peak RSS and Xe counters. Treat attempted-but-failed dispatches separately from unsupported shapes that legitimately stayed on CPU.

### Matched zero-copy run on Sigma

Four fresh processes ran CPU / Xe / Xe / CPU with `QWEN4_XE_REFLINK_DIR` set for both modes. All used the same six-token prompt (`Hello, world! 1`), eight greedy output tokens, AVX-VNNI on logical CPUs `0,2,4,6` and no speculation. Prefix replay reused five prompt tokens.

| Setting | First prefill | First decode | Repeated prefill (1 evaluated token) | Repeated decode | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `--cpu-only` | 4.05–4.39 s | 1.38–3.20 tok/s | 160–378 ms | 6.71–7.37 tok/s | 5.52–5.80 GiB |
| `--xe` | 4.23–4.44 s | 0.46–0.52 tok/s | 1.45–1.65 s | 0.55–0.68 tok/s | 5.87 GiB |

All requests emitted `15 16 15 16 15 16 15 16`. Each Xe process completed 2,722 dispatches with no errors; unsupported shapes and unmapped weights still ran on CPU. That initial `m = 1` `userptr` path imported buffers and waited on a fence for each projection, so single-row Vulkan `Q8_0` decode stays disabled unless `QWEN4_XE_Q8_DECODE=1` is set; production `--xe` uses persistent unified-RAM `HOST_CACHED` arenas (`C28`–`C40`). Evidence is under the workspace's `tmp/qwen4-zhouyi-engine/runs/cix-xe-mapping-1c7352350cc2/` and `cix-xe-reflink-1c7352350cc2/`.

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

## Sanity and anti-loop evaluation (`eval/`)

[`eval/`](../eval/README.md) provides a containerized `lm_eval[api]` (`local-chat-completions`) client harness (`40` deterministic tests across 4 categories, `10` per category) that audits both `reasoning_content` and `content` for repetition loops, max-token truncations, and exact answer accuracy against the running `qwen4-cix-sigma-lan.service` (`--xe --no-npu --compact-hc --reasoning-effort low`, RCO8 + `IQ3_XXS` PLE + MTP2/Tree2/N-Gram, `temperature=0, seed=421, cache_prompt=false`):

The table below is the historical combined-drafter run before the greedy parity fix. Acceptance counts combine MTP and n-gram proposals. For the current paired comparison, see [the deployed profile result](#run-the-xe-mtp-profile-on-sigma).

| Category | Tests | Exact Match | Sane / No-Loop | Prompt Toks | Gen Toks | Prefill (`agg` / `med` tok/s) | Decode (`agg` / `med` tok/s) | Drafts accepted / offered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `swe_bugfix` | 10 | `9/10` (`90%`) | `10/10` | 2,407 | 8,894 | `98.33` / `89.31` | `19.76` / `19.83` | `4,907 / 7,351` (`66.8%`) |
| `math_logic` | 10 | `8/10` (`80%`) | `10/10` | 1,065 | 5,687 | `76.17` / `75.03` | `20.53` / `20.67` | `3,325 / 5,081` (`65.4%`) |
| `instruction_format` | 10 | `10/10` (`100%`) | `10/10` | 1,389 | 3,847 | `82.17` / `74.73` | `20.42` / `20.28` | `2,200 / 3,256` (`67.6%`) |
| `anti_loop` | 10 | `9/10` (`90%`) | `10/10` | 1,276 | 6,239 | `78.05` / `76.59` | `20.05` / `20.14` | `3,563 / 5,490` (`64.9%`) |
| **Total / Overall** | **40** | **`36/40` (`90.0%`)** | **`40/40` (`0` loops)** | **6,137** | **24,667** | **`85.58` / `76.67`** | **`20.11` / `20.15`** | **`13,995 / 21,178` (`66.1%`)** |

On longer `512–2,048`-token uncached prompts (`runs/perf-bench-20261230/final-warm-cooled.json`), cooperative Iris Xe + 12-core AVX-VNNI prefill reaches **`122.38 tok/s`** at `512` tokens (`124.56` peak), **`129.58 tok/s`** at `1,024` tokens (`130.59` peak), and **`126.59 tok/s`** at `2,048` tokens (`126.79` peak), with **`19.96–22.06 tok/s`** speculative decode.

## Command-line options and environment variables

### `engine_server` and `engine_main` flags

| Flag | Tool | Default | Effect |
|---|---|---|---|
| `--xe` | both | on for Xe server builds, off for CLI | Enable Iris Xe Vulkan arenas and cooperative `>= 128`-row dense `Q8_0` and MoE prefill (`ENABLE_XE=1` build required) |
| `--npu` / `--no-npu` | both | off | Enable or disable `/dev/aipu` Zhouyi v3 NPU prefill |
| `--cpu-only` | both | off | Override both `--xe` and `--npu` and run all stages on CPU |
| `--compact-hc` | both | on for server, off for CLI | Set `QWEN4_COMPACT_HC=1`: convert remaining `BF16` Hyper-Connection matrices (`hc_ffn.up`, `output_hc`, `mtp.hc_*`) to `Q8_0` in RAM at load time (`-92 MiB` RSS, `-2.4 ms` per `T = 1` pass). Omit for bit-exact `check-shards` runs |
| `--ctx-size <N>`, `-c <N>` | server | `131072` | Session KV and prefix-cache token capacity (`512`–`1048576`) |
| `--mtp-model <path>`, `--spec-draft-model`, `-md` | both | auto-discovered by server | Path to the `blk.40` `Q8_0` MTP sidecar GGUF |
| `--mtp-draft-max <N>` | both | `2` | Maximum MTP draft depth per verification pass (`1`–`127`) |
| `--mmproj <path>`, `-mm <path>` | both | auto-discovered by server | Path to `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`585.7 MiB`, `qwen3vl_merger`). Enables OpenAI `image_url` / base64 image inputs and sets `vision: true` on `/props` and `/v1/models` |
| `--ple <path>` | both | none | Override `per_layer_token_embd.weight` with an external GGUF (`BF16`, `Q8_0`, `Q5_1`, or `IQ4_NL`) mapped `MADV_RANDOM | MADV_NOHUGEPAGE`, dropping Shard 2's unused `11.52 GB` `IQ4_NL` pages |
| `--compact-mmproj` / `--compact-mmproj-q2k` | both | off | Compact `--mmproj` weights in RAM to zero-padded `Q4_K` (`254.3 MiB`) or `Q2_K` (`148.3 MiB`) and release GGUF page cache. Default `Q8_0` preserves fine-print OCR accuracy and avoids load-time requantisation |
| `--image <path>` | CLI | none | Encode a local image (PNG/JPEG/BMP/GIF/TGA/PPM) with `--mmproj` and inject its 3D `IMRoPE` visual tokens into `engine_main` |
| `--warmup-file <path>` | server | none | Pre-evaluate a text or JSON chat prompt at server startup and retain its prefix checkpoint |
| `--spec-type <list>` | both | `ngram-simple,draft-mtp` | Comma-separated drafters (`ngram-simple`, `draft-mtp`, or `none`) |
| `--ngram-n <N>` / `--ngram-m <M>` | both | `6` / `127` | N-gram match length and maximum adaptive draft span |
| `--no-ngram-adaptive` / `--no-ngram-rank` | both | adaptive + ranked | Disable the `8/12/31/63/127` adaptive ladder or backwards-span ranking |
| `--reasoning-effort <lvl>` | server | `low` | Default template effort (`off`, `low`, `high`, `xhigh`) when omitted by the client |
| `--default-temp <F>`, `--temp <F>` | server | mode-aware (`0.6` / `0.7`) | Override default sampling temperature when omitted by an HTTP client (`0.6` thinking, `0.7` non-thinking; explicit `"temperature": 0` requests stay deterministic) |
| `--presence-penalty <F>` | both | `0.0` | Default presence penalty over `penalty_last_n` (`256` server, `64` CLI), exempting EOS, `</think>`, and `</tool_call>` |
| `--dry-multiplier <F>` | both | `0.0` | Exponential DRY suffix-repetition penalty multiplier (`dry_base = 1.75`, `dry_allowed_length = 2`, `dry_penalty_last_n = 2048`; set `0` to disable) |
| `--no-think-loop-break` | server | loop checks enabled | Disable the default reasoning and visible-output repetition checks. Without client limits, chat can use the remaining context. There is no separate default reasoning budget. |
| `--top-k <N>` / `--top-p <F>` / `--min-p <F>` | CLI | `20` / `0.95` / `0.0` | Standalone `engine_main` stochastic sampling cut-offs (`--repeat-penalty`, `--frequency-penalty`, and `--seed` also supported) |
| `--host <ip>` / `--port <N>` | server | `0.0.0.0` / `9932` | HTTP bind address and TCP port |
| `--alias <id>`, `--model-id <id>` | server | `qwen4-35b-a3b` | Model identifier advertised by `/v1/models` and `/props` |
| `--api-key <key>` | server | none | Require `Authorization: Bearer <key>` on HTTP API calls |
| `--webui` / `--no-webui` | server | enabled | Enable or disable static Web UI serving (`--ui` / `--no-ui` aliases) |
| `--webui-dir <dir>`, `--path <dir>` | server | auto-detected | Generated UI directory (`make build-webui` with Bun), not the vendored snapshot |
| `--ui-agent` / `--no-ui-agent` | server | enabled | Advertise `ui_agent: true/false` in `/props` (browser-only Web UI agent tools when `--agent` is omitted) |
| `--agent`, `-ag` / `--no-agent`, `-no-ag` | server | off | Enable `GET /tools` and `POST /tools` (JSON and SSE `stream: true`) exposing `bash`, `read`, `write`, and `edit` (with line-numbered `+/-` diff summaries), with path checks for writes. Shell execution requires Landlock ABI 3 or later. This is write isolation, not read or network isolation. Only expose agent mode to trusted clients. |
| `--agent-sandbox <dir>` | server | `<workspace>/tmp/qwen4-zhouyi-engine/agent-sandbox` | Safe directory where `--agent` `write`, `edit`, and Landlock-sandboxed `bash` commands are permitted to create or modify files |
| `--prompt <text>` / `--prompt-file <path>` | CLI | — | Input prompt string or file for `engine_main` |
| `--max-tokens <N>` | CLI | `16` | Tokens to generate in `engine_main` (`1`–`4096`) |
| `--repeat-warm <K>` | CLI | `0` | Run `K` warm prefix-cached passes after the initial pass |
| `--check-model` | CLI | — | Validate GGUF shards and print `token[42][0]` |
| `--self-test` | server | — | Run offline XML tool-call parser unit tests and exit |
| `--help`, `-h` | both | — | Print usage and exit |

### Runtime environment variables

| Variable | Default | Effect |
|---|---|---|
| `QWEN4_CPUSET` | auto-detected | Explicit CPU list (`"0,2,4,6"` or `"0,2,4,6,8-15"`). Defaults to `src/hw_caps.h` P+E physical-core discovery |
| `QWEN4_PERF_ONLY` | unset | Set `1` to restrict auto-discovery to highest-frequency P-cores (skipping Gracemont E-cores on hybrid x86_64) |
| `QWEN4_PE_WEIGHT` | `24` (`2.4×`) | Capacity weight (`10`–`50`, tenths) assigned to P-cores vs E-cores (`10`) in `qwen4_omp_range` |
| `QWEN4_X86_SIMD` | `auto` | x86_64 kernel dispatch override: `auto`, `avx-vnni`, `avx2`, or `scalar` |
| `GOMP_SPINCOUNT` | `20000` (`--xe` / `>8` threads) | OpenMP worker spin iterations before sleeping (`~50 µs` at `20000` avoids `futex` overhead on CPU barriers while yielding package TDP during `vkWaitForFences`) |
| `QWEN4_CTX_SIZE` | `131072` (server) / `32768` (CLI) | Context capacity when `--ctx-size` is omitted |
| `QWEN4_CACHE_MB` | `12.5%` physical RAM | CPU routed-expert cache cap in MiB (`256`–`16384`) |
| `QWEN4_COMPACT_HC` | `1` (server) / unset (CLI) | Enabled by default in `engine_server` (pass `--no-compact-hc` or `QWEN4_COMPACT_HC=0` to disable); pass `--compact-hc` or `QWEN4_COMPACT_HC=1` in `engine_main` |
| `QWEN4_NO_XE` | unset | Set `1` (or pass `--no-xe` / `--cpu-only`) to disable default Iris Xe offload in `ENABLE_XE=1` `engine_server` |
| `QWEN4_NO_WARMUP` | unset | Set `1` (or pass `--no-warmup`) to skip default zero-head plain + `--agent` preamble startup pre-warming in `engine_server` |
| `QWEN4_HC_FFN_BF16` | unset | Set `1` to keep `blk.*.hc_ffn_down_inject` in raw `BF16` instead of `Q8_0` |
| `QWEN4_ENGRAM_SETS` | `2048` (`8192` entries) | Set count (`64`–`16384`, rounded up to a power of two, 4 ways/set) for the Block-1 PLE Engram cache |
| `QWEN4_PLE_PATH` | unset | Path to external `--ple` `per_layer_token_embd.weight` GGUF override |
| `QWEN4_DISABLE_WY_GDN` | unset | Set `1` to disable `BT = 64` WY chunked Gated Delta-Net prefill |
| `QWEN4_PREFILL_CHUNK` | `1024` (`--xe`) / `1344` (`--npu`) / `256` (CPU) | Unsplit prompt prefill chunk size in tokens (`64`–`4096`) |
| `QWEN4_MTP_PMIN` | `0.15` | Step-0 MTP top-10 normalised probability gate (`0.0` disables gating) |
| `QWEN4_MTP_CHAIN_PMIN` | `0.96` | Confidence threshold required before chaining MTP draft step `>= 1` |
| `QWEN4_DISABLE_MTP_TREE2` | unset | Set `1` to disable 2-branch `[id_last, top1, top2]` MTP1 tree verification (`p_top1 < 0.55 && p_top2 >= 0.25`) |
| `QWEN4_NO_MTP_EXTEND` | unset | Set `1` to disable $O(1)$ session bigram `3/4`-gram suffix extension of step-0 MTP drafts |
| `QWEN4_MTP_Q4K_EXPS` | unset (`Q2_K` `gate/up` default) | Set `1` to pack `blk.40` draft `gate`/`up` into `Q4_K` (`432 MiB`) instead of `Q2_K` (`312 MiB`) |
| `QWEN4_MTP_KEEP_Q8_EXPS` | unset | Set `1` to retain raw `855 MiB` `Q8_0` `blk.40` draft experts without load-time requantisation |
| `QWEN4_TRUNK_Q2H` | unset | `1` enables the approximate target head experiment under compact HC. The default target is full Q8, independently of MTP. |
| `QWEN4_MTP_FULL_Q8_HEAD` / `QWEN4_TRUNK_FULL_Q8_HEAD` | unset | Disable the approximate head for both MTP and trunk, or just the trunk, respectively. |
| `QWEN4_TRACE` / legacy `QWEN4_XE_TRACE` | unset | Cross-platform JSONL timing trace; `QWEN4_TRACE` takes precedence and legacy name is used only when it is unset. Unset, empty or `0` disables; `1` or `stderr` writes stderr; otherwise append to that path. Read once. Core rows carry monotonic `ts_ms`, `pass_rows`, `block` (−1 outside layers), `phase` and `total_ms`: `layer` includes PLE, HC, mixer and MoE times (total includes both combines), `head` and `pass` summarize wall time. Xe builds add `xe_dense` (full and Xe shapes, split, path, pack/copy times) and `xe_moe` (routing counts, reduction and `device_ms`, −1 unavailable); both include `rc`, `prep_ms`, `submit_ms`, overlapping callback `cpu_ms` and remaining fence `wait_ms`. Do not add device time to wall time. |
| `QWEN4_XE_MOE_MIN_ROWS` | `128` | Minimum token rows before routing MoE blocks to Iris Xe (`<= 0` disables Xe MoE) |
| `QWEN4_XE_MOE_GPU_PCT` | `46` | Routed token-expert share (`10`–`100%`) executed on Iris Xe when `M >= 96` (sorted by descending expert token count so Iris Xe runs dense multi-token experts with zero-copy `qwen4_xe_moe_coop_reduce_ex` while 12 CPU cores run `shared_expert` + 8-column `q2k_mm_dual_vnni_fast`/`q4k_mm_dual_vnni_fast` concurrently) |
| `QWEN4_XE_MOE_MAX_CHUNK` | `1024` | Maximum rows per cooperative Iris Xe MoE chunk (`16`–`1024`) |
| `QWEN4_XE_DENSE_MIN_ROWS` | `128` | Minimum token rows before cooperative Iris Xe + CPU dense `Q8_0` dispatch (`<= 0` disables) |
| `QWEN4_XE_HEAD_MIN_ROWS` | `32` | Minimum logit rows before cooperative Iris Xe + CPU `output.weight` dispatch (`<= 0` disables). `1` opts out of CPU row-stable greedy verification when Xe is enabled. |
| `QWEN4_XE_DENSE_PCT` / `QSA_PCT` / `OUT_PCT` / `HC_PCT` | `16` / `20` / `16` / `16` (`M >= 384`), `22` / `26` / `22` / `22` (`M < 384`) | Iris Xe work share (`0`–`100%`; `N`-column split for `M <= 256`, GT-L3-resident `M`-row split for `M > 256`) |
| `QWEN4_XE_NO_ARENA` | unset | Set `1` to skip persistent `HOST_CACHED` Vulkan weight arenas (for `userptr`/reflink testing) |
| `QWEN4_VISION_MAX_PIXELS` | `524288` (`512` merged tokens) | Maximum resized pixel budget (`65536`–`4194304`) per image in `engine_server` |
| `QWEN4_XE_VIS_PCT` | `40` | Iris Xe `N`-column share (`0`–`100%`) for cooperative ViT + merger `Q8_0` execution (`PHASE = 4/5` register-hoisted `xe_q8_0.comp`; `0` disables ViT Vulkan arenas and runs on 12-core CPU) |
| `QWEN4_COMPACT_MMPROJ` | unset | Set `1` for load-time `Q4_K` (`254.3 MiB`) vision projector compaction when `--compact-mmproj` is omitted |
| `QWEN4_XE_REFLINK_DIR` | unset | Same-Btrfs scratch directory for `O_TMPFILE` + `FICLONE` `MAP_SHARED` reflinks during `hw-xe` / `hw-xe-moe` |
| `QWEN4_XE_Q8_DECODE` | unset | Set `1` to force legacy single-row `m = 1` Vulkan `Q8_0` dispatch (test-only). This opts out of CPU row-stable greedy verification when Xe is enabled. |
| `QWEN4_XE_CACHE_WEIGHTS` | unset | Set `1` to enable transient `64 MiB` Vulkan `userptr` import caching when arenas are disabled |
| `QWEN4_WEBUI_DIR` | unset | Override Web UI static directory when `--webui-dir` is omitted |
| `QWEN4_AGENT` / `LLAMA_ARG_AGENT` | unset | Set `1` or `true` to enable `--agent` built-in server tools |
| `QWEN4_AGENT_SANDBOX` | `<workspace>/tmp/qwen4-zhouyi-engine/agent-sandbox` | Override the canonical `--agent` write-sandbox directory |
| `QWEN4_PROFILE` | unset | Set `1` to print per-pass `HC / GDN / QSA / MoE / head` millisecond timings to `stderr` |
