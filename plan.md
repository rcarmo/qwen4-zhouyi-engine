# Qwen4-35B-A3B Zhouyi Engine — Implementation & Optimization Tracker

**Single authoritative tracker.** Read [`AGENTS.md`](AGENTS.md) for operating rules and [`docs/architecture.md`](docs/architecture.md) (plus [`docs/npu-kernels.md`](docs/npu-kernels.md), [`docs/prefix-caching-and-speculation.md`](docs/prefix-caching-and-speculation.md), [`docs/benchmarks.md`](docs/benchmarks.md), and [`docs/pi-provider.md`](docs/pi-provider.md)) for the consolidated code map, exact `qwen4exp` math, Zhouyi v3 NPU launch contract, and benchmarks.

**Completion rule:** Check `[x]` only after the verification command and measured result are recorded below. All implementation and optimization gates `A1–A3`, `B1–B2`, `C1–C3`, `D1–D3`, `E2–E4`, `F1–F5`, and `G1–G5` are complete.

---

## Sigma / `xe` — original CIX checkpoint

Acceptance uses the original CIX engine weights only. GSQ-RCO is a separate checkpoint and out of scope. The earlier GSQ-RCO one-token timings do not establish Xe performance. Keep device tests opt-in and leave live services untouched.

- [x] C00 · Verified three ggml-org Q2_K shards (0 + 118 + 764 tensors) and the separate Unsloth Q8_0 MTP sidecar (32 tensors). All four passed `sha256sum --check SHA256SUMS`. The weights and source URLs are in `projects/models/Qwen4-35B-A3B-Q2_K-ggml-org/` relative to the workspace.
- [x] C01 · Default `check-shards` to the verified CIX weights. `check-offline` passed. The first `check-shards` run passed inventory and split layer 36 checks, then failed at `forward_pass_init` before reaching the golden data. Restoring IQ4_NL registration for PLE fixed the bind. `QWEN4_CPUSET=0,2,4,6 bash scripts/project-env.sh make check-shards` then passed the original golden suite unchanged, including eight-token greedy parity.
- [x] C02 · `make check-cix-quant GGML_CPU_SO=…` passed against llama.cpp `8a7564c5257d9cf6ff4220a2a50845f189522db0`: seven real tensor slices, multi-block dots, Q8_K bytes with rounding ties and invalid spans.
- [x] C03 · `make check-shards` passed split layer 36 single-row, grouped, tiled and constrained-cache MoE, partial-acquire cleanup, unchanged eight-token greedy references and original replay checks. Existing ARM/SVE2 kernels remain in dispatch; ARM hardware was not exercised.
- [x] C04 · The external MTP sidecar matched eight target-only tokens on `Hi`. On `Hello, world! 1`, raw Q8_0 and both requantised expert modes (Q2_K and Q4_K) matched target-only on cold and prefix replay; each accepted 3/4 drafts and replay reused five prompt tokens. The original tool-loop fixtures passed in `check-shards`.
- [x] C05 · CPU and `ENABLE_XE=1` builds passed `check-offline`. `--cpu-only --xe --npu` on the Xe build generated token 11 with no accelerator diagnostic. Live Zhouyi requires the vendor header; the offline mock suite passes with the placeholder declarations. Its original layout is checked before routed expert packing.
- [x] C06 · `make ENABLE_XE=1 check-xe-fallback` passed five mocked submit/wait cases including timeout and device loss, retained mappings and checked that a quarantined queue is not retried. With Vulkan drivers disabled, CPU fallback was bit-identical on three actual Q8_0 projections. Rebuilding the SPIR-V with glslang 16.2.0 and SPIRV-Tools 2026.1 produced identical validated artifacts.
- [x] C07 · `check-cix-quant` passed with scalar, AVX2 and AVX-VNNI dispatch on Sigma against pinned GGML. Kept the original BF16 accumulation and prevented FMA contraction in the SIMD Q8_0 sum; all three modes then matched the eight greedy tokens for `Hello, world! 1`.
- [x] C07a · Measured 3.86–4.27 tokens/s decode and 1.90 tokens/s including prefill on a CPU-only tool loop with the CIX MTP2 and n-gram profile. See [the Sigma runbook](docs/sigma-xe.md).
- [x] C07b · Added `serve-cix-cpu` as a separate foreground profile with the original Q8_0 MTP sidecar, two-token drafts and ranked adaptive n-gram (`6/127`). `/health` confirmed readiness, and an isolated run matched the eight-token CIX golden completion with 3/4 MTP drafts accepted. The live service was untouched.
- [x] C07c · Started the separate CIX MTP CPU service at `192.168.1.70:9932`. The API matched the eight-token golden output and accepted three MTP drafts. The existing llama.cpp PID and health were unchanged.
- [x] C08 · Implemented opt-in anonymous Btrfs reflinks (`QWEN4_XE_REFLINK_DIR`) for i915. Shared writable probe spans stayed file-backed; private writable pins copied all tested pages. The original weights are opened read-only. `hw-xe` completed three real Q8_0 projections without fallback (maximum absolute error `2.6226e-6`). Unset or invalid reflink settings passed the bit-identical CPU fallback check.
- [x] C09 · Matched CPU / Xe / Xe / CPU on anonymous GGUF reflinks. Greedy IDs matched on all eight requests. Each Xe run completed 2,722 dispatches with no errors, but prefix-replay decode fell to 0.55–0.68 tok/s versus 6.71–7.37 tok/s on CPU. Keep the LAN service CPU-only. See [the Sigma runbook](docs/sigma-xe.md) for settings and results.
- [x] C10 · Documented the shared CIX checkpoint and MoE fixes, ARM-specific boundaries and native CIX verification in [the ARM backport note](docs/arm-backports.md). Native ARM and live Zhouyi verification are still required.
- [x] C11a · Verified the port before publication: `validate-paths`, `check-offline`, `check-shards`, `check-webui`, the quant oracle in scalar/AVX2/AVX-VNNI modes, the Xe build and CPU fallback checks, and SPIR-V regeneration all passed on Sigma. Neither live service was changed.
- [ ] C11b · Publish `xe` to `origin` and verify the remote ref. GitHub denied the bot write access (403).
- [x] C12 · Reused Xe command buffer, fence, descriptor set and activation buffers. In the matched four-process run, prefix-replay decode was 0.71–0.81 vs 0.68 tok/s for the original Xe path. The experimental 64 MiB weight cache had no full-graph hits; the 3 GiB trial stalled in i915. Cache remains off by default.
- [x] C13 · Implemented and measured grouped zero-copy Q2_K/Q4_K MoE in `hw-xe-moe`. All 24 pairs passed CPU parity for blocks 0 and 36 at 16–128 input rows (max abs `1.09e-7`). Xe was 3.0–4.1× slower by median wall time; device time alone exceeded total CPU time at every shape. No-go for inference integration. See [measurements and reproduction](docs/sigma-xe.md#grouped-q2_kq4_k-moe-prototype-no-go). CPU golden tests, Xe hardware/fallback, shader reproducibility and both live health checks passed.

- [x] C14 · Stopped `qwen4-cix-sigma-lan.service` and `llama-qwen4-sigma-q5pair-cache512-128k-343c.service`; both inactive and neither LAN port listening.
- [x] C15 · Repeated `hw-xe-moe` twice with both services stopped: 48/48 parity pairs passed, but median Xe wall time was 3.0–4.6× CPU. Both runs reached 1,450 MHz. Vulkan reports accelerated packed 4×8-bit integer dot products; use GGML tiled `MUL_MAT_ID` to test headroom with resident buffers before comparing file-backed imports. See [measurements](docs/sigma-xe.md#repeat-with-the-inference-services-stopped).

- [x] C16 · Approved local-only tuning in an isolated worktree: two hours, at most 10 trials, 10 minutes per trial, 16 GiB/no swap and three paired repetitions. No push, deployment or service changes.
- [x] C17 · Finished all 10 trials. Packed integer dots and four-token expert tiles (`d1dffe0`, isolated worktree) won. On held-out 128-row routes the primary latency was 380.2 ms original Xe, 131.4 ms tuned Xe and 122.8 ms CPU. Maximum absolute error `1.50e-7`; peak cgroup memory 2.21 GiB. Keep Xe out of inference. The GGML tiled/resident-buffer comparison and hardware peak are unverified. Report and patches are under [C17 report and evidence](docs/benchmarks/sigma-xe/c17/report.md).

- [x] C18 · Completed the ten-trial follow-up. One transient 256-expert weight window and guarded four-token unrolling (`a17fb76`, isolated worktree) reduced held-out 128-row MoE latency from 128.9 ms to 99.8 ms. Matched CPU measured 115.9 ms; Xe won all three paired aggregates with a 13.8 ms median lead. All parity and latency guardrails passed (max abs `9.52e-8`). Block 36 alone still trailed CPU slightly. No inference integration or deployment; GPU reduction, GGML comparison and hardware peak remain unverified. Report and patches: [C18 report and evidence](docs/benchmarks/sigma-xe/c18/report.md).

- [x] C19 · Completed ten overlap/readback trials. The retained local checkpoint `48d5ae7` overlaps the CPU shared expert with routed Xe and reduces directly from the mapped GPU output. Held-out 128-row MoE: 67.9 ms vs 93.5 ms prior Xe and 108.9 ms CPU; paired median gains 25.1 ms and 41.0 ms. Parity and small-batch regression gates passed (max abs `6.48e-8`). Separate GPU reduction was 6.6 ms slower and rejected. Both services stayed stopped; no rollout. Report and patches: [C19 report and evidence](docs/benchmarks/sigma-xe/c19/report.md).

- [x] C20 · Finished the ten-trial geometry sweep. No candidate cleared the 5 ms paired gate. Single-output SIMD16 saved 4.6 ms on the fixed fixture but was 1.5 ms slower on held-out routes. Retained `48d5ae7`: 70.7 ms vs 110.6 ms CPU on the new 128-row fixture (38.2 ms median paired lead); max absolute error `8.48e-8`. Both services stayed stopped. Report: [C20 report and evidence](docs/benchmarks/sigma-xe/c20/report.md).

- [x] C21 · Published `main` and `xe` to the private `gitea.local` repository (`rcarmo/qwen4-zhouyi-engine`) and verified both remote refs. GitHub `origin` and both inference services were left unchanged.
- [x] C22 · Saved the Gitea server public-key pin in the agent’s Git config, scoped to `https://gitea.local/`, without storing credentials or altering system TLS trust.
- [x] C23 · Completed ten P1-inspired Xe packing trials. Aligned `Q8_K` down panels gained 2.1 ms on the fixed fixture but lost 0.9 ms on held-out routes and regressed block 0 at 64 rows. Retained `48d5ae7` (66.2 ms vs 110.8 ms CPU; max abs `5.48e-8`). Report: [C23 report and evidence](docs/benchmarks/sigma-xe/c23/report.md).
- [x] C24 · Completed ten kernel-tiling and memory-locality trials from `48d5ae7`. Retained `67f2cf4` (per-expert token looping in ascending expert order, 2-row `Q2_K` `gate/up` tiling, 4-row `Q4_K` `down` tiling with hoisted register weights and `vec4` output stores, and phase-specialised Vulkan pipelines): held-out 128-row MoE dropped to **57.7 ms** vs **74.4 ms** prior Xe (+16.1 ms median paired gain) and **108.8 ms** CPU (1.89× speedup; all 8 shapes 16–128 rows beat CPU; max abs `1.20e-7`). Report: [C24 report and evidence](docs/benchmarks/sigma-xe/c24/report.md).
- [x] C25–C27 · Integrated `67f2cf4` behind `--xe` for `>= 128`-row MoE prefill (gating slow `m = 1` Vulkan `Q8_0` decode off by default and dropping duplicate reflink source page cache via `POSIX_FADV_DONTNEED`), and implemented x86_64 AVX-VNNI/AVX2/F16C multi-row `Q8_0`, `Q2_K`, `Q4_K`, `4x8` sequential-`k` `BF16`, VNNI `q2h` coarse head, GDN, and QSA kernels. Passed `check-offline`, `check-shards`, `check-webui`, `check-xe-fallback`, `hw-xe`, `hw-xe-moe`, and `check-cix-quant` (`scalar`/`avx2`/`avx-vnni`). Warm 4-P-core short-prompt decode rose to **10.75 tok/s** (MTP-off) and **10.87–10.94 tok/s** (MTP2). On the 3-turn agentic MTP2 + n-gram benchmark, `--cpu-only` reached **20.4–24.8 tok/s** prefill and **11.2–12.7 tok/s** decode (**38.3–39.0 s** total, **4.80–4.89 tok/s** end to end vs 125.7 s / 1.90 tok/s in C07a; 3.28× faster), while warm `--xe` completed 80/80 MoE dispatches with zero errors at **19.9 tok/s** prefill and **9.26–12.0 tok/s** decode (**48.7 s** total, **4.64 tok/s** end to end). Keep `--cpu-only` default due to `i915` writable-userptr dirty-page throttling across 40-layer Btrfs reflinks. Logs: [C27 benchmark archive](docs/benchmarks/sigma-xe/README.md).

- [x] C28 · Confirmed `i915` on Raptor Lake rejects `I915_USERPTR_READ_ONLY` (`-ENODEV`), so `userptr` imports cannot avoid writable page pins (`set_page_dirty_lock`). Replaced per-layer `userptr` MoE imports with persistent unified-RAM coherent Vulkan arenas (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) populated once at `forward_pass_init`, releasing unmapped GGUF page-cache spans immediately (`madvise` + `posix_fadvise`) so CPU decode and Iris Xe prefill share 1× RAM (`~11 GiB` `MemAvailable` remaining) with zero `userptr` pins, zero Btrfs reflinks, and zero dirty-page writeback (`Writeback: 0 kB`, `320/320` arena hits) during inference; raised `QWEN4_XE_MOE_MAX_ROWS` to `1024` and lowered `xe_min_rows` to `16`. Isolated 128-row MoE latency dropped from **57.7 ms** to **29.5–29.9 ms** (`20.2–22.0 ms` device, **3.3×** faster than CPU; 16-row `4.8–9.2 ms` vs `11.1–16.4 ms` CPU). End-to-end 3-turn agentic `--xe` jumped to **26.6 tok/s mean prefill (30.4 tok/s on 337 tokens)**, **10.6–12.5 tok/s decode**, and **5.92 tok/s end to end** (`40.0 s` for 237 output tokens, beating `--cpu-only`). Logs: [C28 benchmark archive](docs/benchmarks/sigma-xe/README.md).
- [x] C29 · Audited PLE Engram cache, ranked adaptive n-gram speculation, QSA/MTP KV cache & indexer, session checkpoints, and CIX `F1`/`G4`/`G5` cooperative prefill paths. Implemented: (1) CIX `F1`-style persistent unified-RAM `HOST_CACHED` dense `Q8_0` arenas (`attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`, `mtp.eh_proj`, `mtp.qsa.q`, evicting unmapped GGUF pages for 0 B net RAM delta) + register-hoisted `dp4a` `xe_q8_0.comp` (`PHASE = 1`, `2.2–3.6×` CPU at `M = 256`, `max_abs <= 1.7e-5`) + cooperative async Iris Xe / 4-P-core CPU row-splitting (`>= 64` rows, `N >= 576`) and unsplit `1,024`-token `--xe` prefill chunks; (2) AVX2/F16C register-tiled 8-head QSA V-accumulation for `seq_len >= 8, score_n >= 256` (`T=1024` QSA `9.67 -> 2.01 s`, `T=9` N-Gram QSA `289 -> 29 ms`), KV-head-outer GQA for `64 <= score_n < 256`, persistent prefill scratch, single-pass `in_q8` reuse, and high-water-mark `max_touched` lazy zeroing on `128K` QSA/MTP KV resets (`+1.7–3.7 GiB` `MemAvailable` saved); (3) `4,096`-entry (`1024 × 4`) PLE Engram cache with intra-batch duplicate n-gram deduplication (`engram_hits` `96 -> 418` on 1.34K prompt) and parallel query/gate norms; and (4) AVX2 `WY` chunked GDN + `ssm_fast_forward`, single-barrier `T <= 15` CPU MoE, parallel `q2h` exact rescoring, and $O(1)$ intrusive-LRU expert caching (`b702e04`). Passed all CPU and Xe gates (`validate-paths`, `build-xe-shader.sh check`, `ENABLE_XE=0`/`1` `check-offline`, `check-shards`, `check-webui`, `check-xe-fallback`, `hw-xe`, `hw-xe-moe`, and `check-cix-quant` across `scalar`/`avx2`/`avx-vnni`). `--xe` reached **40.00 tok/s** uncached `MTP2+N-Gram` prefill (`43.59 tok/s` trunk) at `1,339` tokens, **45.63 tok/s** prefill + **27.59 tok/s** decode on `938`-token C-header edit, and **31.3 s cold / 28.0 s warm (`37.5 tok/s` mean / `39.5 tok/s` peak prefill, `13.1 tok/s` decode, `6.67 tok/s` e2e) / 14.6 s cached (`12.8 tok/s` e2e, `93.5 ms` TTFT)** on the 3-turn `128K` agentic loop (`12.6–14.6 GiB` `MemAvailable`, `Writeback: 0 kB`). Logs: [C29 benchmark archive](docs/benchmarks/sigma-xe/README.md).
- [x] C30–C32 · Implemented and verified all three next-stage throughput tracks (`d9ca352`): (1) **C30 Asymmetric 12-Core (`4P + 8E`) Hybrid Execution** — auto-discovered P+E core ordering (`src/hw_caps.h`), single-team OpenMP initialization on `engine_server`'s inference worker (`GOMP_SPINCOUNT=20000`), capacity-weighted `qwen4_omp_range` across `Q8_0`/`argmax`/`q2h`/`Q2_K`/`Q4_K`/`BF16`, AVX2 `q8k_quant_avx2`, and 4-way sub-tiled dynamic MoE (`T = 1` **`82.2–82.8 ms`** / **`12.07–12.17 tok/s`**, `T = 2` **`104.7 ms`**, `T = 3` **`128.8 ms`**); (2) **C31 $O(1)$ Bigram Index + Neural-Anchored `3/4`-Gram MTP Suffix Extension** — `4,096`-bucket incremental bigram index across `128K` context + zero-cost `[t_{-2}, t_{-1}, id_last, mtp_tok0]` / unanimous-`3`-gram continuation extension + step-0 KV retention on `p_min = 0.15` (lifting non-repetitive C code decode to **`17.61 tok/s`** at `97.2%` MTP acceptance and C refactoring to **`20.43 tok/s`** / `48.95 ms/tok`); and (3) **C32 Subgroup-Reduced Phase-Specialised Iris Xe Execution** — `GL_KHR_shader_subgroup_arithmetic` (`subgroupAdd`) in `xe_moe.comp` and `xe_q8_0.comp` (`PHASE = 1` `K = 2048` 4-col hoisted, `PHASE = 2` `K = 4096` 2-col × 2-pair hoisted), single-pass AVX2 `FP32 -> BatchA` packing, AVX2 8-stream MoE host reduction, and rebalanced `65/75/55%` Xe/12-core-CPU splits (`>= 128` MoE rows, `>= 160` dense rows). Passed all CPU/Xe/oracle checks; uncached `1,339`-tok `--xe` prefill reached **`48.62 tok/s`** (**`52.81 tok/s`** trunk) + **`15.02 tok/s`** decode, `938`-tok C-edit reached **`48.19 tok/s`** prefill, `--cpu-only` 3-turn `128K` agentic reached **`32.8 tok/s`** prefill / **`13.9 tok/s`** decode (`31.0 s` warm, **`6.97 tok/s`** e2e), and `--xe` 3-turn `128K` agentic reached **`38.1 tok/s` mean / `39.8 tok/s` peak prefill**, **`15.65 tok/s` mean decode (`15.99 tok/s` on 128-tok pure prose, `18.30 tok/s` sibling `B`)**, **`25.30 s` warm (`7.39 tok/s` e2e)**, and **`82.2 ms` replay TTFT (`18.04 tok/s` decode)**. Logs: [C32 benchmark archive](docs/benchmarks/sigma-xe/README.md).
- [x] C34–C37 · Added 4-column `q8_mx4_vnni` / `q8_mx4_avx2` (`1×4`, `2×4`, `4×4` tiles achieving 100% SIMD lane utilization across `2.04 GB` of `Q8_0` per pass; `output.weight` LM head `10.24 ms` = `52.8 GB/s`), 7-instruction 8-subblock `q2k_hsum8_weighted`, `output.weight` unified-RAM `HOST_CACHED` arena, 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`) across GGUF mappings, Vulkan arenas, `128K` KV caches, MTP slabs, and pass workspaces, descriptor-binding delta caching, `N`-column cooperative `--xe` `Q8_0` splitting (`M <= 192`) + GT-L3-resident `M`-row splitting (`M > 192`, `50/60/45%` splits at `>= 384` rows), 12-core weighted `shared_expert` & `matmul_f32`, and zero micro-barriers in `hc_mix`. Passed all CPU, Iris Xe, and GGML-oracle gates (`validate-paths`, `build-xe-shader.sh check`, `ENABLE_XE=0`/`1` `check-offline`, `check-shards`, `check-webui`, `check-xe-fallback`, `hw-xe`, `hw-xe-moe`, `check-cix-quant` across `scalar`/`avx2`/`avx-vnni`). `T = 1` dropped to **`71.67 ms` peak / `74.46 ms` mean (`13.43–13.95 tok/s` target-only, `38.9 GB/s` sustained)**; uncached `--xe` prefill reached **`52.45 tok/s`** @ 1,068 tok (**~`57.0 tok/s` trunk**) and **`50.80 tok/s` + `18.52 tok/s` decode** @ 1,369 tok; 3-turn `128K` agentic `--xe` reached **`20.17 s` cold (`43.05 tok/s` prefill, `17.37 tok/s` decode, `8.43 tok/s` e2e)**, **`23.18 s` warm uncached (`44.90 tok/s` prefill, `18.23 tok/s` decode / `17.50 tok/s` pure prose, `9.32 tok/s` e2e — `4.91×` C07a)**, and **`11.49 s` cached (`20.95 tok/s` decode, `20.20 tok/s` e2e; `80.0 ms` replay TTFT)**. Staged and restarted `qwen4-cix-sigma-lan.service` (`http://192.168.1.70:9932/`, `local-cix/qwen4-cix-mtp`). Logs: [C36 benchmark archive](docs/benchmarks/sigma-xe/README.md).

## Original `main` repository and CIX P1 performance

- **Repository:** `main` (`https://github.com/rcarmo/qwen4-zhouyi-engine.git`), pure C (`src/`, `tools/`), vendored UI (`webui/`), pinned reference assets (`assets/`), and structured docs (`docs/`).
- **All verification gates passing (22 Dec 2026):**
  - `make all`, `make check-offline`, `make check-shards` (`882` tensors, 8-token greedy parity, `vllm#75424` `A -> Sibling B -> Replay A -> Replay B`, `vllm#75697` tool-loop lineage, `[G3]` `Q8_0 -> Q4_K/Q2_K` requantization, and `[G5]` `160`-token WY chunked GDN `< 1e-5f` FP32 state parity), `-fsanitize=address,undefined` `check-offline` + `check-shards`, and `make check-webui` (`286` dependency records / `509` SHA-256 checksums).
  - Opt-in hardware checks: `make hw-m1` (`M1 PASS`), `make hw-m2-replay` (`5/5` poisoned iterations bit-exact, `0.489–0.557 ms` wall), and `make hw-prefill` (`5.84 ms` warm mixed 2-bit `Q2_K` + 4-bit `Q4_K` vs `103.5 ms` CPU); `/sys/module/aipu/refcnt == 0` verified whenever `engine_server` is stopped; `llama-qwen4-cix-p1.service` remains `disabled`/`inactive`.
- **Headline post-model-load throughput (CIX P1: 8x Cortex-A720 SVE2 + Zhouyi v3 NPU):**
  - **Target-only decode (`T=1`):** **`11.23–11.88 tok/s`** (`84.2–89.1 ms/tok`, **+46.6–55.1%** vs `7.66 tok/s` `llama.cpp`).
  - **Speculative decode (`MTP2` `q2h` + `Q4_K` `blk.40` + Ranked Adaptive N-Gram `6/127`):** **`15.20 tok/s`** pure prose (`0` n-gram hits), **`16.59 tok/s`** C-code generation (**+73.4%** vs initial C `T=1`), **`17.69–17.80 tok/s`** code/header edits, and **`> 1.2 GiB` lower persistent RSS** (`-704 MiB` `FP16` KV + `-423 MiB` `Q4_K` MTP + `-77 MiB` `Q8_0` `hc_ffn_down`).
  - **Uncached `--npu` prefill:** **`39.87 tok/s`** cold / **`40.73 tok/s`** resident `MTP2 + N-Gram` (**+81.1%** vs `22.49` baseline, **+56.2%** vs `26.08` CPU; **`39.11 tok/s`** at `2,547` tok; **`37.06 tok/s`** at `3,879` tok) and **`43.62 tok/s`** cold / **`~52+ tok/s`** resident 40-layer trunk.
  - **Prefix / Branched / Tool-Loop TTFT:** **`127.2 ms`** exact continuation (`301x`), **`152.4 ms`** `Replay A` after `Sibling B` (`251x`), **`3.40 s`** `Sibling B` suffix edit (`11.3x`, `vllm#75424`), **`2.84 s`** `preserve_thinking: false` Turn 2 (`13.4x`, `vllm#75697`), and **`0.65–1.37 s`** live `pi` tool-result turns (`99.2–99.5%` cached even at `3,981` tok).
- **Live OpenAI Server, `systemd` Unit (`128K` ctx) & Local Pi Provider:** `qwen4-zhouyi-engine.service` (`systemd/user/qwen4-zhouyi-engine.service`, `--ctx-size 131072`, staged via `make install-service` into `~/.local/lib/qwen4-zhouyi-engine/`) serves `http://0.0.0.0:9932/` with unbounded-to-EOS generation (`max_tokens` / `n_predict <= 0` uses full remaining `128K` context window, never capped at `2048`/`8192`), clean `SIGTERM` `/dev/aipu` teardown (`329 ms`, `ExecMainStatus=0`, `aipu_refcnt=0`), and `contextWindow: 131072, maxTokens: 131072` in `~/.pi/agent/models.json` (`zhouyi-qwen4/qwen4-35b-a3b`).

---

## Active follow-up — Pi XML tool-call template & streaming compatibility (resolved)

- **Root causes identified from live Pi session `01a29ec6` (`xhigh` in `/home/me`):**
  1. **Chat-template control-token bug (`tools/engine_server.c`):** `format_tools_section` previously serialized `<tool_call>...</tool_call>` through `tv_push_text()` (`parse_special = false`), teaching Qwen4 ordinary 4-token BPE strings instead of special tokens `248058` (`sp->id_tool_start`) and `248059` (`sp->id_tool_end`). In addition, Pi sends a second `system` message 2,400+ tokens later containing its own `<tools>...</tools>` block, overwriting Qwen4's recurrent Gated Delta-Net `<tools>` association toward `<tool_calls><block><invoke>`.
  2. **Prose-prefixed & EOS-terminated alternate XML (`ea0c6ac8`, `2adebe85`, `86b7c51a`):** Qwen4 emits introductory prose before `<tool_calls>`, omits intermediate `</block>` tags between `<invoke>` blocks, and can end at `<|im_end|>` without `</tool_calls>` (or open `<tool_call>` via BPE text and close via `248059`). Earlier failed turns also remained in `messages[].content` as raw `<tool_calls><block><invoke>`, few-shotting subsequent turns.
- **Definitive fix (`tools/engine_server.c`):**
  - `append_tools_section_tokens()` and a post-`<tools>` `system` re-anchor emit real `sp->id_tool_start` (`248058`) and `sp->id_tool_end` (`248059`) control tokens, and `encode_chat_prompt()` trims `reasoning`/`content` per Qwen4's Jinja template while canonicalizing any historical unparsed `<tool_calls><block><invoke>` in assistant history into `<tool_call><function=...>`.
  - Fence-aware `tool_tag_guard_tail()` + `find_unquoted_tool_xml_start()` + `parse_text_tool_calls()` decode `<tool_calls>`, `<function_calls>`, `<antml:...>`, `<block>`, `<invoke>`, `<function=...>`, and asymmetric BPE-`<tool_call>`/`248059` tool batches after arbitrary prose (both on outer close tag and at clean `<|im_end|>` EOS, never on `length` truncation or inside backtick code fences).
- **Verification:** `make all`, `make check-offline` (`check_cpu` + `engine_server --self-test`), ASan+UBSan `make check-offline`, and `make check-webui` all pass; restaged & restarted `qwen4-zhouyi-engine.service` (`stopped_aipu_refcnt=0` $\to$ `/health` `ok`, `running_aipu_refcnt=1`) and verified live end-to-end against `:9932` on (1) the exact `01a29ec6` `xhigh` Blender/Christmas prompt (`finish_reason="tool_calls"`, 2 parallel native `bash` calls at `13.46 tok/s`, zero XML in `content`), (2) follow-up `role="tool"` continuation (`cached=3033/3085` = `98.3%`, `eval=52` in `1.98 s`, `11.85 tok/s`), and (3) resuming the 3-turn poisoned `<tool_calls><block><invoke>` transcript (`finish_reason="tool_calls"`, zero XML in `content`).

## Licensing & Attribution Notes

- Original C engine code and documentation are released under [`LICENSE`](LICENSE) (MIT), with upstream `llama.cpp` and `tinygrad` MIT notices preserved in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/).
- Vendored Llama Chat Web UI (`webui/`, upstream `1cca1774b2a06c2698de560b1d1a9824d02f2e6b`) retains third-party dependency licenses (`webui/THIRD_PARTY_NOTICES.txt`), OFL-1.1 fonts, and CC-BY-NC-4.0 artwork (with upstream `BRAND-USAGE.md` nominative permission); `make check-webui` (`bun tools/webui_notices.ts --check`) verifies all 286 dependency records and 509 notice/asset SHA-256 checksums offline.
- The six pinned NPU `.bin` reference files under `assets/` are covered by [`assets/SHIPPING_EXCEPTION.md`](assets/SHIPPING_EXCEPTION.md) outside the MIT grant.

---

## Implementation Checklist

### A. Zhouyi Device Safety, Replay Oracle & NPU Prefill (P0)

- [x] **A1 — Device & buffer ownership (`src/zhouyi.{h,c}`, `tools/check_cpu.c`).**
  - Checked ASID0 `< 0xC0000000` translation, `REQ_BUF` unwind on `mmap`/range failure, 64-bit `tcbs->pa` submit validation, `AIPU_IOCTL_BUF_CACHE_FLUSH`/`INVALID` + `dsb sy` coherency barriers, cross-thread `of_this_thread = 0` status polling, `quarantined` flag, and `unknown_jobs` pin retention (`EBUSY` on `zhouyi_free_buf`/`zhouyi_close`). Verified in `make check-offline` and `make hw-m1`.
- [x] **A2 — Trustworthy 13-task replay oracle (`tools/m2_replay.c`).**
  - Bounds-checked `ZMR1` parser, `dev_addr`-based rebasing, full DMA span checks, `0x7FC0BEEF` output poisoning, `zhouyi_cache_flush`/`invalidate`, and per-iteration bitwise/finiteness verification (`NRMSE 0.00092565` vs FP16, `0.00402906` vs CPU, `5/5` poisoned iterations bit-exact in `make hw-m2-replay`).
- [x] **A3 — Validated 13-task NPU planners & mixed-quant MoE prefill (`src/zhouyi_tec.{h,c}`, `src/npu_prefill.{h,c}`).**
  - Pure-C Zhouyi X2 VLIW TEC codegen (`ZHOUYI_KERN_F16` byte-identical to `assets/gemm_f16_24x2048x512/`, `ZHOUYI_KERN_Q2K` native 2-bit `Q2_K` gate/up, `ZHOUYI_KERN_Q8F` dynamic `nrb = 2..28` dense `Q8_0`) + pinned `q4m` `Q4_K` down (`assets/q4m_24x512x2048/`). Verified in `make check-offline` and `make hw-prefill` (`5.98–6.97 ms` warm vs `64–120 ms` CPU).

### B. Checkpoint Binding & Quantization Primitives

- [x] **B1 — Multi-shard GGUF v3 binding (`src/gguf.{h,c}`, `tools/gguf_inspect.c`, `tools/check_cpu.c`).**
  - GGUF v3 `MAP_SHARED` reader validating `0 + 118 + 764 = 882` unique tensors across 3 shards (including split `blk.36`), `general.alignment`, `dims[0]` contiguous row sizing, and negative bad-magic/version/span checks (`make check-shards` + ASan/UBSan).
- [x] **B2 — Numerical & SVE2/NEON quantization kernels (`src/quant.{h,c}`, `src/quant_sve.c`, `tools/m4_pack.c`).**
  - Exact `q8_size(2048) == 2176`, subnormal/NaN-accurate FP16/BF16 conversion, `4x2`/`3x2`/`2x2` `Q8_0`, `1x2`/`4x1`/`2x1` `Q2_K` & `Q4_K`, zero-copy indexed `matmul_q2k_q8k_indexed`, L2-blocked `4x2`/`3x2`/`2x2` `BF16`, `iq4_nl_dequant_row`, byte-exact `q4k_pack_expert` (`660,480 B`), OpenMP `q2k_pack_expert` (`540,672 B`), `q8_0_pack_q8f_matrix`, and `q2h` 2-bit coarse + exact-`Q8_0` top-256 rescored draft head.

### C. CPU Reference Graph & Bounded Expert Residency

- [x] **C1 — 4-stream Hyper-Connections, Block-1 PLE, 30x Gated Delta-Net & 10x Causal QSA (`src/layers.{h,c}`).**
  - 8-thread `hc_mix`/`hc_combine`, 4-way set-associative Engram cache on `blk.1` PLE, 30x refcounted 2 MiB CoW slab Gated Delta-Net (`ssm_run_multi_ex`), and 10x KV-head-centric register-tiled 8:1 GQA Causal QSA (`qsa_dot8_256_f32` + `qsa_acc8_v_256_f32` + `O(N)` quickselect Indexer + `attention_populate_kv`).
- [x] **C2 — Top-8 Routed MoE + Sigmoid-Gated Shared Expert (`src/layers.{h,c}`, `src/engine.c`).**
  - Top-8 router (`expert_weights_scale`, lowest-ID tie-break), single-barrier fused `Q8_0` shared expert, and 8-subtile dynamic `MUL_MAT_ID` routed MoE.
- [x] **C3 — Bounded CPU expert projection cache (`src/layers.{h,c}`, `src/hw_caps.h`).**
  - $O(1)$ indexed `(block, expert, component)` cache with pin protection and dynamic RAM sizing (`qwen4_default_cache_bytes()`, `~12.5%` of host RAM).

### D. CLI Integration, Test Suite & Promotion Gate

- [x] **D1–D3 — Standalone CLI, strict offline/hardware test split & parity gate (`tools/engine_main.c`, `Makefile`, `tools/check_cpu.c`).**
  - GPT-2/Qwen4 BPE tokenizer parity, separate `check-offline` / `check-shards` / `check-webui` vs opt-in `hw-*` targets, exact 4-prompt greedy parity, and ASan+UBSan clean verification.

### E. Speculation, Prefix Caching & OpenAI/WebUI Server

- [x] **E2–E4 — Engram/KV prefix checkpoints, standalone MTP + Ranked Adaptive N-Gram, & OpenAI HTTP/SSE server (`src/speculative.{h,c}`, `tools/engine_server.c`, `webui/`).**
  - Standalone `blk.40` NextN drafter sharing trunk `token_embd`/`output` `mmap` pages (`-1.08 GiB`), Ranked Adaptive N-Gram (`6/127`, `8/12/31/63/127` ladder), matmul-free `forward_pass_fast_forward_accepted` (`tail_replays = 0`), and multi-threaded HTTP/1.1 + SSE server with vendored Llama Chat Web UI, live `prompt_progress`, batch-synchronized `timings`, and `POST /v1/chat/completions/control` (`reasoning_end`).

### F. Phase-2 NPU/SVE2 Optimization, CoW Prefix Branching & Pi Integration

- [x] **F1 — Zero-copy ASID0 arenas & cooperative NPU/CPU prefill (`src/zhouyi_tec.c`, `src/npu_prefill.c`, `src/layers.c`, `src/engine.c`).**
  - `720`-bundle ASID0 routed expert arena + `168` resident dense `Q8_0` slots + direct L2-group burst C-unpacking (`unpack_c_tiles_direct`, `-17.3 MiB` staging) + persistent async worker (`80%` `qkv_gate`/`attn_q`, `75%` `ssm_out`/`attn_output`, `192` MoE tiles): **`38.42 tok/s`** resident `MTP2 + N-Gram` and **`48.27 tok/s`** resident trunk prefill.
- [x] **F2 — 2-Bit rescored `MTP2` head & KV-only `blk.40` catchup (`src/quant*.c`, `src/speculative.c`).**
  - `151.5 MiB` `output_q2h` + top-256 exact-`Q8_0` rescoring (`~8.5 ms`/draft) + `chain_pmin = 0.75` `MTP2` + `attention_populate_kv()`: **`15.07 tok/s`** prose, **`15.68 tok/s`** C code, **`17.80 tok/s`** C-header edits.
- [x] **F3 — Multi-offset in-pass checkpoint export & non-destructive branched KV (`vllm#75424`).**
  - `ple_run_multi_ex` / `ssm_run_multi_ex` / `forward_pass_run_multi_ex` + lazy divergent-tail QSA+MTP KV capture (`session_preserve_divergent_kv_above`): **`11.3x`** faster 1.36K sibling TTFT (`3.40 s`) and **`251–301x`** faster `A -> B -> A -> B` replay TTFT (`127–152 ms`), bit-exact in `make check-shards`.
- [x] **F4 — Reasoning-aware eviction & tool-loop lineage (`vllm#75697`).**
  - `qwen4_reasoning_reuse` (`ALWAYS` / `WITHIN_TOOL_LOOP` / `NEVER`), `_TOOL_CALL_END_WINDOW = 8`, `preserve_thinking`, and `tool_call_end_token_ids`: **`13.4x`** faster Turn-2 TTFT (`2.84 s` vs `38.13 s`) when `<think>` blocks are dropped across user turns.
- [x] **F5 — Dynamic topology auto-discovery, local Pi provider, & 3K-context QSA optimization (`src/hw_caps.h`, `src/layers.c`, `tools/engine_server.c`, `docs/`).**
  - Zero hardcoded CPU IDs, `num_threads(8)`, or fixed RAM caps; persistent OpenMP inference worker thread, `call_chatcmpl-<seq>_0` native token-stream replay (`99.5%` tool-turn cache hits), register-tiled 8-head QSA + `O(N)` quickselect Indexer (`pos=3K` QSA `42 -> 17.3 ms` on `T=2`, `138.5 -> 62.7 ms` on `T=9`, `+19–30%` live `pi` decode), structured `docs/` folder, and `.gitattributes` C Linguist metadata.

### G. Tier-1 Next-Frontier Roofline Optimizations

- [x] **G1 — In-Memory `BF16 -> Q8_0` Packing of `hc_ffn_down_inject` (`163 -> 86 MiB`) & NPU `hc_ffn_down` Offload (`src/quant.{h,c}`, `src/layers.{h,c}`, `src/npu_prefill.h`).**
  - Evidence (22 Dec 2026): packing `hc_ffn_down_inject` (`[260, 8192]`) to `Q8_0` (while keeping `hc_ffn_up` `[8192, 256]` in `BF16` by default to preserve full singular-value dynamic range; `QWEN4_HC_FFN_UP_Q8=1` SmoothQuant opt-in, `QWEN4_HC_FFN_BF16=1` raw `BF16` fallback) passes `make check-offline`, `make check-shards`, and 100% bit-exact 4-prompt greedy parity (`Hi`, `Hello world`, `Write a C function...`, `Summarize...`), cutting `HC` from `14.9 -> 13.2 ms` (`T=1` `84.2 ms`), `forward(T=2)` from `113.7 -> 105.6 ms`, and lifting 128-tok C-code decode from **`15.68 -> 16.59 tok/s` (`60.28 ms/tok`)**.
- [x] **G2 — IEEE `FP16` QSA KV Cache (`st->k`, `st->v`) with Register-Tiled `FP16 -> FP32` NEON GQA (`src/layers.{h,c}`, `src/speculative.c`, `src/engine.c`).**
  - Evidence (22 Dec 2026): storing `st->k` and `st->v` in IEEE `FP16` (`qsa_dot_256_f16`, `qsa_dot8_256_f16`, `qsa_acc8_v_256_f16`, plus `slot_p[t][k]` `T=1 == T=2..4` verify invariance) passes `make check-offline` and `make check-shards` (`8`-token `llama.cpp` reference + `vllm#75424` `A -> B -> A -> B` bit-exact replay), saves **`704 MiB`** persistent KV RSS (`32K` ctx), halves `vllm#75424` `kv_tail_blob` RAM, and slashes full-top-k (`pos=2,434`, `score_n=2,048`) `QSA` to **`11.30 ms` (`T=1`) / `13.60 ms` (`T=2`) / `16.42 ms` (`T=3`)**.
- [x] **G3 — In-Memory `Q8_0 -> Q4_K / Q2_K` Re-Quantization of MTP `blk.40` Routed Experts (`src/quant.{h,c}`, `src/speculative.{h,c}`, `tools/check_cpu.c`).**
  - Evidence (22 Dec 2026): re-quantizing `blk.40`'s 256 `Q8_0` experts (`855 MiB`, `26.7 MiB` per 8-expert draft) at `qwen4_mtp_init()` into `Q4_K` (`432 MiB`, `13.5 MiB` per draft, `-423 MiB` RSS via `MADV_DONTNEED`, with `QWEN4_MTP_Q2K_EXPS=1` `312 MiB` / `-543 MiB` RSS and `QWEN4_MTP_KEEP_Q8_EXPS=1` raw `Q8_0` fallback) preserves **100% bit-identical MTP draft acceptance** on prose (`mtp=60/78`, `target_passes=64`) while lifting prose decode to **`15.20 tok/s` (`65.81 ms/tok`)** and C-code decode to **`16.56 tok/s` (`60.39 ms/tok`)**, verified by `[G3]` NRMSE unit checks in `make check-offline`.
- [x] **G4 — Fused Single-Launch `gate + up` (`[2048 -> 1024]`) 2-Bit `Q2_K` Zhouyi TEC Kernel (`src/npu_prefill.c`, `src/layers.c`).**
  - Evidence (22 Dec 2026): `run_q2k_gu_fused_arena()` streams all `22` contiguous `(gate_q2k, up_q2k)` N-groups (`{8, 7, 7}` across 3 TECs/head) in one `ZHOUYI_KERN_Q2K` job (plus `N >= 576` full-TEC occupancy gating in `hc_linear()`), passing `make hw-prefill` (`nrmse_fp32=0.00246124`, `wall_warm` **`8.1 -> 5.844 ms`**, `-28%`), cutting `1,310`-token hardware `npu_jobs` from `5,818 -> 3,972` (`-32%`), and lifting **cold** `1,310`-token trunk prefill to **`40.86 tok/s`** (`31.35 s` forward).
- [x] **G5 — WY Chunked Gated Delta-Net (`BT = 64`) Matrix-Multiply Prefill Recurrence (`src/layers.c`, `tools/check_cpu.c`).**
  - Evidence (22 Dec 2026): factoring `64`-token sequential GDN updates via `double` cumulative log-decay + `4x4` register-blocked NEON `S_prev * {K,Q}^T` + lower-triangular `L`/`M` solves + rank-`64` state update (`QWEN4_DISABLE_WY_GDN=1` fallback) passes `make check-shards` (`< 1e-5f` FP32 state parity across `160` tokens + boundary `63` & interior `99` `vllm#75424` snapshots) and ASan+UBSan, cutting `1,310`-tok `GDN` from `10.13 -> 7.74 s` (`-23.6%`), lifting cold trunk prefill to **`43.62 tok/s`** and `MTP2 + N-Gram` server prefill from **`35.49 -> 39.87 tok/s` cold / `37.58 -> 40.73 tok/s` resident** (`39.11 tok/s` at `2.55K` tok, `37.06 tok/s` at `3.88K` tok).

---

## Prior-Feature Reuse & Architecture Decisions Checklist

- [x] **Raw driver ioctls, cache coherency, and v3 TCB + pure-C TEC construction** (`src/zhouyi.{h,c}`, `src/zhouyi_tec.{h,c}`, `tools/m2_replay.c`) — complete & hardware-verified.
- [x] **`q2k`, `q4m`, and `q8f` weight packing & zero-copy ASID0 arenas** (`src/quant.{h,c}`, `src/npu_prefill.{h,c}`) — complete (`720` expert bundles + `168` dense `Q8_0` slots).
- [x] **CPU SVE2 decode, CoW recurrent slabs, register-tiled 8:1 GQA, `MTP2` (`q2h`), and ranked suffix lookup** — complete (`11.08 tok/s` `T=1`, `15.07–17.80 tok/s` speculative).
- [x] **`vllm#75424` dual/multi-offset in-pass checkpoint export & branched KV tails** — adapted & verified bit-exact.
- [x] **`vllm#75697` reasoning-aware prefix-cache eviction & tool-loop lineage** — adapted & verified in `check-shards` and live `pi` sessions.
- [x] **Dynamic host topology, ISA, and RAM auto-discovery (`src/hw_caps.h`, `Makefile`)** — complete.
- [ ] **`Qwen4-35B-A3B-Dflash2` 5-layer parallel block drafter** — rejected after roofline audit (`412 MiB` 5-layer dense drafter vs `68 MiB` sparse `blk.40`; `+25.8 ms`/row MoE unsharing makes `T=8` `~292 ms`, yielding `9.7–15.0 tok/s` even at GB300 `AL` and losing `blk.40`'s `16 MiB` KV-only prefill shortcut).
- [ ] **Zhouyi vector-unit width-1 decode** — rejected per `qwen4-zhouyi-serving.md` (`2.4–4.5x` slower than Cortex-A720 SVE2 on `M=1`).
- [ ] **Python/socket sidecar worker & `run-cix.sh` freeze/thaw** — superseded by standalone pure-C engine.

---

## Pinned Provenance (SHA-256)

Staged worker `~/.local/lib/llama-qwen4/86adb3135-zhouyi-staged/worker/` (tinygrad `35d7790`):
```text
10194f36fd0c369d944e9276179f9317eaaaf014ff7af766b4de5bb59a1ef146  compiler/libaipu_buildtool.so
672fafb28ca775f876f1355f8a92837198ae858e434767ff140ebb353ed38cb1  compiler/libaipu_toolchain_core.so
d970f6fc62b304c9f483f271f005f11dfb11e36fb76274beddb4c59fdc0675d2  compiler/libaiputoolchain.so
1a841356994212449554a5d8a1796a8c260a16b500f86ea210b0a6733c94ad50  expert.so
```

Pinned `q4m` 24x512x2048x4 kernel assets in `assets/q4m_24x512x2048/SHA256SUMS`:
```text
8898e3bed0a501c9ad40821afa9acd3691e31f740d377604a5067fc8cd881ba7  blob.bin
372dcc471a216990517263ffa69038c4ecae1fc78559aef6c36f2fcf41091ba2  desc.bin
97cb9275a80779730e314dc706efdc7c492d3e36ac6136769e1e8739594046a2  tcbs_reference.bin
```

Engine source & vendored Llama Web UI SHA-256s (22 Dec 2026):
```text
da5b4f2e0161756b4e988eb681ee0bac3a6bd0a85fa56d24d7dcad44f3949fab  src/hw_caps.h
5d83fae24bafcab8ea2337ac37af38cff4cbe730dd1331a38e7d81eb2167fa5a  src/zhouyi.c
179eef9824d78f8f293b1b08de45627dea4408d8ea1a29d3386255ae02af9687  src/zhouyi_tec.c
dc1e0e4dd6ac7d5f9d97e3ce52cfad9aa18f22a52d7d4def7c1bfb8410b91870  src/npu_prefill.c
1d2cd09b6288efda921f286012004d81bb79553b1666b17a8c011d202a1f88a6  src/gguf.c
0fc65b3d75f316caf6edb01610ad0641894a44b1c5a93c98ac557c497e2cdddb  src/quant.c
10fef6472df570886573356b12490fc62878341aa17c2a1802e90ed393087248  src/quant_sve.c
516193ff973362ddf56d7f990e5d20ac55decf9fe16a686346ef00b4502f02ab  src/tokenizer.c
3408cc75ea67a06c0a5ef4a07437f02676912a6b12db60ef73e96c2a2a7e503d  src/layers.c
4f2c59b9601f116a0a850b28317b21ac325cd22a902df8236a0206378eb27cea  src/engine.c
1ba678682a9a0098f9681af09eea3431beb6c121d85f434850d24fb77a987ad9  src/speculative.c
b9fea4c3ab293f81bf8e91d25f1d9f6e159197ee5b491e86a1a833331e383410  tools/engine_main.c
792ccadc07957238cad35f5a5950af2f848703b66490aa7433ec1e0d6e865c5f  tools/engine_server.c
b6a4f2665f5057f762e5dfefb33783b467819160f7a050bdb7a323e424b35fc5  tools/check_cpu.c
5ae5981bac04abdc368e5731f17c2b5ddad1aa700a0cdcf87b04ad8e7897f88f  tools/m2_replay.c
f0b241870084a75749258313898f847b7d48e439ec09b61d7f94822bceeee41f  webui/index.html
d241c307c10b742605ed4f7e9e0cb3b1a133b74e41a951c8fde4586e138a94f4  webui/build.json
```
