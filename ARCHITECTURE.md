# Qwen4-35B-A3B Zhouyi Engine — Architecture & Code Map

This document is the single technical reference for `/home/me/projects/qwen4-zhouyi-engine`.
For current task status, gates, and next steps, read [`plan.md`](plan.md).

---

## 1. Repository Layout (Consolidated)

All runtime C sources live flat under `src/` (9 modules / 10 `.c` files). All build outputs go to `$PROJECT_TMP_ROOT/build/zhouyi-engine` (never inside this folder).

| Path | Role | Current Status |
|---|---|---|
| `src/hw_caps.h` | Dynamic CPU topology (`cpu_capacity` / `cpuinfo_max_freq`), OpenMP performance-core pinning, and physical-RAM cache sizing (zero hardcoded core IDs or RAM caps) | Verified (`check_cpu`, bare CLI/server launch) |
| `src/zhouyi.{h,c}` | `/dev/aipu` v3 ioctl layer: `QUERY_CAP`, `REQ_BUF`/`FREE_BUF`, `BUF_CACHE_INVALID`/`FLUSH`, checked ASID0 addresses, 128-B TCB chain builder, cross-thread job wait (`of_this_thread=0`), quarantine & buffer pinning | Verified (`make check-offline`, `make hw-m1`) |
| `src/zhouyi_tec.{h,c}` | Pure-C Zhouyi X2 VLIW 128-bit TEC machine-code assembler & 32-B DMA descriptor builder: `ZHOUYI_KERN_F16`, `ZHOUYI_KERN_Q2K` (native 2-bit `Q2_K`), and `ZHOUYI_KERN_Q8F` (resident `Q8_0` with dynamic `nrb = 2..28`, up to 336 rows/launch) | Verified byte-exact vs `assets/gemm_f16` (`check_cpu`) & live `/dev/aipu` |
| `src/npu_prefill.{h,c}` | 13-task `q4m` / `q2k` / `q8f` launch planners (`4/4/4/1`), zero-copy ASID0 `720`-bundle expert arena (`18`/layer), `168` resident dense `Q8_0` slots, direct L2-group burst C-unpacking (`unpack_c_tiles_direct`), and persistent async `pthread` NPU/CPU worker | Verified (`6.37 ms` warm vs `64.14 ms` CPU; `47.92–48.27 tok/s` resident prefill) |
| `src/gguf.{h,c}` | GGUF v3 `MAP_SHARED` mmap reader, canonical GGML type table, `general.alignment`, `dims[0]` row-major byte sizing, KV queries, 3-shard `gguf_model_set` lookup | Verified (`make check-shards`, ASan/UBSan) |
| `src/quant.{h,c}`, `src/quant_sve.c` | Armv9.2 Cortex-A720 SVE2/NEON `4x2`/`3x2`/`2x2` `Q8_0`, `1x2`/`4x1`/`2x1` `Q2_K` & `Q4_K`, zero-copy indexed `matmul_q2k_q8k_indexed`, L2-blocked `4x2`/`3x2`/`2x2` `BF16`, `q2k_pack_expert`, `q4k_pack_expert`, `q8_0_pack_q8f_matrix`, and `q2h` 2-bit coarse + exact-`Q8_0` top-256 rescored draft head | Verified (`11.08 tok/s` `T=1`, `15.64–17.80 tok/s` speculative decode) |
| `src/tokenizer.{h,c}` | Standalone GPT-2/Qwen4 BPE tokenizer (`parse_special=false` anti-injection + special-token ID lookup) | Verified (`check_cpu` roundtrip & llama.cpp parity) |
| `src/layers.{h,c}` | 8-thread 4-stream Hyper-Connections, Block-1 PLE + 4-way **Engram** `(key_normed, value)` cache, 30x **CoW 2 MiB recurrent-slab** Gated Delta-Net, 10x **KV-head-centric 8:1 GQA + 8-thread KV-split** QSA + `attention_populate_kv`, Top-8 Router, fused Shared Expert, $O(1)$ Expert Cache | Verified (bit-exact batch/incremental & golden parity) |
| `src/engine.{h,c}` | 40-block Qwen4-35B-A3B session, persistent workspaces, cooperative NPU/CPU MoE + 8-subtile dynamic CPU `MUL_MAT_ID`, CoW hybrid checkpoints, and matmul-free partial-accept fast-forward | Verified (zero target replays) |
| `src/speculative.{h,c}` | MTP (`blk.40` NextN sidecar sharing trunk `token_embd`/`output` pages, `151.5 MiB` `q2h` rescored head, KV-only `blk.40` catchup, confidence-gated `MTP2`) + Ranked Adaptive N-Gram (`6/127`) + 672-aligned CoW prefix cache (`qwen4_session`) | Verified (`15.64–17.80 tok/s`, 100% greedy parity) |
| `tools/engine_main.c` | Standalone CLI (`--check-model`, `--prompt`, `--prompt-file`, `--npu`/`--no-npu`, `--mtp-model`, `--mtp-draft-max`, `--spec-type ngram-simple,draft-mtp`) | Verified |
| `tools/engine_server.c` | Multi-threaded OpenAI-compatible HTTP/1.1 + SSE server (`0.0.0.0:9932`) serving the vendored Llama Chat Web UI (`/`, `/props`, `/v1/models`, `/v1/chat/completions`, `/v1/chat/completions/control`, `/v1/completions`, `/slots`, `/tools`, `/tokenize`) | Verified over LAN TCP |
| `webui/` | Vendored Llama Chat Web UI (`1cca1774b`, build `13144`) + 214 pre-compressed `_gzip/` assets + 286-package license manifest (`make check-webui`) | Verified (509 SHA-256 checksums + SPA + ETag 304) |
| `tools/check_cpu.c` | Offline & 3-shard test runner (`make check-offline` / `make check-shards`, ASan/UBSan clean) | Verified |
| `tools/gguf_inspect.c`, `m4_pack.c`, `m1_devtest.c`, `m2_replay.c`, `npu_prefill_test.c` | Inspector, packer verifier, and opt-in Zhouyi `/dev/aipu` hardware targets | Verified |
| `assets/q4m_24x512x2048/`, `assets/gemm_f16_24x2048x512/` | Pinned Zhouyi v3 `q4m` and reference `gemm_f16` blobs (`blob.bin`), DMA descriptors (`desc.bin`), `SHA256SUMS` (`assets/SHIPPING_EXCEPTION.md`) | Pinned from tinygrad `35d7790` |

---

## 2. Target Checkpoint & Weight Formats

**Checkpoint directory:** `/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/` (use unchanged; do not download replacement models).

| Shard File | Tensors | Contents |
|---|---:|---|
| `Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf` | `0` | GGUF v3 KV metadata (`qwen4exp.*`, `general.alignment`), tokenizer (`tokenizer.ggml.*`) |
| `Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf` | `118` | Routed expert tensors (`blk.0` .. part of `blk.36`) |
| `Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf` | `764` | Remaining `blk.36`..`39` routed experts, all routers, shared experts, mixers, HC, PLE, `token_embd`, `output` |
| **Total unique tensors** | **`882`** | **Block 36 spans shards 2 and 3; always resolve tensors by name via `gguf_model_set`, never by shard number.** No MTP block (`blk.40`) exists. |

### GGML Tensor Dimensions & Exact Byte Sizes

In GGML, **`dims[0]` is always the contiguous input width** (`K` in `x[M, K] @ W[N, K]^T`).

| Tensor Role | GGUF Name | GGML `dims` | Type (`ggml_type_id`) | Block Rule | Exact Size |
|---|---|---|---|---|---|
| Token embedding | `token_embd.weight` | `[2048, 248320]` | `Q8_0` (`8`) | 34 B / 32 vals | **2,176 B / token row** (540,344,320 B) |
| Output LM head | `output.weight` | `[2048, 248320]` | `Q8_0` (`8`) | 34 B / 32 vals | **2,176 B / vocab row** (540,344,320 B) |
| Routed gate | `blk.N.ffn_gate_exps.weight` | `[2048, 512, 256]` | `Q2_K` (`10`) | 84 B / 256 vals | **344,064 B / expert** (4,096 blocks) |
| Routed up | `blk.N.ffn_up_exps.weight` | `[2048, 512, 256]` | `Q2_K` (`10`) | 84 B / 256 vals | **344,064 B / expert** (4,096 blocks) |
| Routed down | `blk.N.ffn_down_exps.weight` | `[512, 2048, 256]` | `Q4_K` (`12`) | 144 B / 256 vals | **589,824 B / expert** (4,096 blocks; **660,480 B** packed `q4m`) |
| Router gate | `blk.N.ffn_gate_inp.weight` | `[2048, 256]` | `F32` (`0`) | 4 B / val | 2,097,152 B |
| Shared gate/up | `blk.N.ffn_{gate,up}_shexp.weight` | `[2048, 512]` | `Q8_0` (`8`) | 34 B / 32 vals | 1,114,112 B each |
| Shared down | `blk.N.ffn_down_shexp.weight` | `[512, 2048]` | `Q8_0` (`8`) | 34 B / 32 vals | 1,114,112 B |
| Shared scalar gate | `blk.N.ffn_gate_inp_shexp.weight` | `[2048]` | `F32` (`0`) | 4 B / val | 8,192 B |
| Attn HC down+inject | `blk.N.hc_attn_down_inject.weight` | `[8192, 260]` | `Q8_0` (`8`) | 34 B / 32 vals | 2,263,040 B |
| Attn HC up | `blk.N.hc_attn_up.weight` | `[256, 8192]` | `Q8_0` (`8`) | 34 B / 32 vals | 2,228,224 B |
| FFN HC down+inject | `blk.N.hc_ffn_down_inject.weight` | `[8192, 260]` | `BF16` (`30`) | 2 B / val | 4,259,840 B |
| FFN HC up | `blk.N.hc_ffn_up.weight` | `[256, 8192]` | `BF16` (`30`) | 2 B / val | 4,194,304 B |
| Output HC down / up | `output_hc_{down,up}.weight` | `[8192, 256]` / `[256, 8192]` | `BF16` (`30`) | 2 B / val | 4,194,304 B each |
| PLE global table | `per_layer_token_embd.weight` | `[ple_dim, n_rows]` | `IQ4_NL` (`20`) | 18 B / 32 vals | Lazy mmap (`iq4_nl_dequant_row`) |

---

## 3. Exact Qwen4-35B-A3B (`qwen4exp`) Graph Specification

**Authoritative C++ oracle:** `/home/me/llama-cpp/src/models/qwen4exp.cpp` (do **not** link `llama.cpp` at runtime; use it only to port exact math and generate offline test fixtures).

### Trunk Overview (40 Blocks: `b = 0 .. 39`)
1. **Embedding & 4-stream init:** Look up `token_embd.weight` row `t` (`2048` floats) and duplicate into **4 identical streams** (`streams[t, 0..3, 0..2047]`, flattened width `8192`).
2. **Per block `b` (`0 .. 39`):**
   - **If `b == 1` (PLE layer):** Run `ple_run` (`qwen4exp.cpp:1388-1502` `build_inp_ple` + `build_ple`) updating `streams`.
   - **Pre-mixer HC (`hc_mix`):** Grouped RMSNorm per 2048-stream with `[2048, 4]` gamma -> `xn [8192]`. Project `xn @ hc_attn_down_inject^T * (1/4)` -> split `lo [256]` + `inject [4]`. `gate = silu(lo) @ hc_attn_up^T [8192]`. `mixed [2048] = mean_{s=0..3}(xn[s] * sigmoid(gate[s]))`.
   - **Token mixer (EXACTLY ONE per block — NEVER parallel!):**
     - **30 Recurrent Gated Delta-Net blocks (`(b + 1) % 4 != 0`, i.e. `0,1,2, 4,5,6, ..., 38`):** `ssm_run` (`qwen4exp.cpp:1100-1215`). `attn_qkv_gate [2048 -> 12288]` splits into `qkv_mixed [8192]` + `z [4096]`. Causal `conv1d` (`kernel=4`, 3-token state) + `SiLU` -> `Q [2048]`, `K [2048]`, `V [4096]`. Per-head L2 norm on `Q, K`; `beta = sigmoid(ba[0..31])`; `gate = softplus(ba[32..63] + ssm_dt.bias) * ssm_a`; recurrent state `[128, 128, 32]` update; RMSNorm(`ssm_norm`) * **`sigmoid(z)`** (not `silu`!) -> `ssm_out [4096 -> 2048]`.
     - **10 Causal QSA + Indexer blocks (`b = 3, 7, 11, 15, 19, 23, 27, 31, 35, 39`):** `attention_run` (`qwen4exp.cpp:265-277, 672-920`). `attn_q [2048 -> 8192]` holds interleaved `[query (256) | gate (256)]` across 16 heads; `attn_k`, `attn_v` `[2048 -> 512]` (2 KV heads x 256); Q/K RMSNorm + M-RoPE; k-pool QSA indexer selects top `compress_ratio` blocks + tail; causal GQA attention gated by `sigmoid(q_gate)` -> `attn_output [4096 -> 2048]`.
   - **Post-mixer scatter (`hc_combine`):** `streams[s] += 2 * sigmoid(inject[s]) * mixer_out`.
   - **Pre-FFN HC (`hc_mix`):** Same formula with BF16 `hc_ffn_*` tensors -> `ffn_in [2048]`, `ffn_inject [4]`.
   - **MoE + Shared Expert (`engine_run_block_moe`, `qwen4exp.cpp:1217-1269`):**
     - **Routed top-8:** `scores = ffn_in @ ffn_gate_inp^T [256]`, select top-8, softmax-normalize and multiply by `expert_weights_scale`, sum `w_k * down(silu(gate(ffn_in)) * up(ffn_in))`.
     - **Shared expert:** `sh = down_shexp(silu(gate_shexp(ffn_in)) * up_shexp(ffn_in)) * sigmoid(dot(ffn_in, ffn_gate_inp_shexp))`.
     - `ffn_out = routed_sum + sh`.
   - **Post-FFN scatter (`hc_combine`):** `streams[s] += 2 * sigmoid(ffn_inject[s]) * ffn_out`.
3. **Output Head (no separate RMSNorm):** Run head-only `hc_mix` (`output_hc_norm`, `output_hc_down [8192, 256]`, `output_hc_up [256, 8192]`, no inject) on the last token's `streams` -> `last_norm [2048]`, then `logits [248320] = last_norm @ output.weight^T`.

---

## 4. Zhouyi NPU v3, Pure-C TEC Codegen (`src/zhouyi_tec.c`), & Cooperative Launch Contract

- **Device & driver:** `/dev/aipu` (`CIXH4000:00`, DKMS `aipu` 6.2.0-1, header `/usr/src/aipu-6.2.0-1/armchina-npu/include/armchina_aipu.h`), ISA v3 (`version=5`), 1 cluster, 3 cores, 4 TECs (`12` active TECs total), `asid0=0x0`, 32-bit ASID0 window `< 0xC0000000`.
- **Two address spaces — never mix them:**
  1. `AIPU_IOCTL_SCHEDULE_JOB` (`head_tcb_pa`, `first_task_tcb_pa`, `last_task_tcb_pa`, `tail_tcb_pa`) takes **64-bit physical addresses** (`tcbs.pa + off`).
  2. Pointers *inside* TCBs (`next`, `spc`, `cp`, `sp`, `pp`, `dp`, `tcbp`) and kernel parameter words (`a`, `b`, `c`, `desc`) take **32-bit ASID0-relative device addresses** (`pa - asid0`).
  3. Task stack pointer `sp` MUST be set to **stack top** (`stack_dev_addr + 8192`), never stack base.
- **Three hardware-verified NPU operators (`src/zhouyi_tec.c`, `src/npu_prefill.c`):**
  1. **Native 2-bit `Q2_K` routed `gate`/`up` (`ZHOUYI_KERN_Q2K`):** emitted directly in C (`q2k_pack_expert`: `1,536 B` 2-bit codes + `1,536 B` `(a, b)` FP16 scales = `3,072 B/slice`, **`540,672 B/expert`** — 3.88x smaller than FP16, LSRAM double-buffered `BPF = 1`).
  2. **4-bit `Q4_K` routed `down` (`q4m`, `assets/q4m_24x512x2048`):** `660,480 B/expert`, `4/4/4/1` 13-task TCB chain (`2,048 B`). Together with `ZHOUYI_KERN_Q2K`, up to `720` `(gate_q2k, up_q2k, down_q4k)` expert bundles (`18`/layer x 40 layers, `1,744,896 B` 4 KB-aligned stride) reside directly in ASID0 memory (`expert_arena_buf`) with zero per-launch weight `memcpy` (`6.37 ms` warm 24-row mixed `Q2_K`+`Q4_K` vs `64.14 ms` CPU).
  3. **Dynamic Multi-Row-Block Resident Dense `Q8_0` (`ZHOUYI_KERN_Q8F`):** emitted directly in C (`q8_0_pack_q8f_matrix`, `6,528 B/slice`, dynamic `c_stride = r5 * 2304` for `nrb = 2..28` = up to `336` rows per single launch) across `168` ASID0-resident slots (`attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`, `hc_attn_down_inject`, `hc_attn_up`, and MTP `blk.40` `eh_proj`/`qsa`/`hc_attn`), dispatched asynchronously via a persistent worker `pthread` overlapped with 8-core Cortex-A720 SVE2 execution.
- **Mandatory safety & coherency rules:**
  - Issue `AIPU_IOCTL_BUF_CACHE_FLUSH` + `dsb sy` before `SCHEDULE_JOB` and `AIPU_IOCTL_BUF_CACHE_INVALID` + `dsb sy` after `AIPU_JOB_STATE_DONE`; query job status with `of_this_thread = 0` for cross-thread polling.
  - Never unload `aipu` with a job outstanding.
  - Never retry a timed-out job (`ETIMEDOUT` -> `ZHOUYI_JOB_UNKNOWN`): keep `dev->quarantined = 1`, leave all pinned DMA buffers mapped/allocated, and fall back to CPU on separate host buffers.

---

## 5. Common Traps (Do Not Repeat Past Regressions)

1. **Do NOT confuse GGML `dims` order:** `[2048, 512]` means `K = 2048` input cols (contiguous!) and `N = 512` output rows.
2. **Do NOT index Q8_0 rows by element count:** `2048` elements in `Q8_0` occupy `2176` bytes (`q8_size(2048)`), not `2048` bytes.
3. **Do NOT preload `c.bin` or skip poisoning output buffers** in any NPU test: poison `C` with `0x7FC0BEEF` before every launch and verify finiteness + reference agreement after every launch.
4. **Do NOT pass Q2_K weights to `q4k_pack_expert`**, or alias GGML types `14` (`Q6_K`) / `2` (`Q4_0`) to `Q2_K` / `Q4_K`.
5. **Do NOT build into the project folder:** Always use `Makefile` (which resolves `$PROJECT_TMP_ROOT/build/zhouyi-engine` via `/home/me/llama-cpp/tools/local/env.sh`).

---

## 6. Historical Bring-Up Summary (Archived from `plan-history.md`)

- **Service & Phase 0 hardware baseline (21 Dec 2026):**
  - `llama-qwen4-cix-p1.service` was stopped and disabled at owner direction so direct `/dev/aipu` ioctls can run without `run-cix.sh` freeze/thaw.
  - Platform device `CIXH4000:00` on DKMS `aipu` 6.2.0-1 (`/dev/aipu` 10:265): `WSLOT_CHUNK` = 2 MiB; `residency.py` allocated 880 MiB in 82.2 ms and remapped slots in 4.1 us median / 19.2 us max.
  - Staged Python/tinygrad operator trial (`24 rows x 4 experts`, `q4m` Q4_K down, `/usr/bin/python3` 3.13): **1.344 ms wall / 1.352 ms host CPU** vs **1.719 ms wall / 8.970 ms host CPU** on native CPU graph (-21.8% wall, -84.9% host CPU); NRMSE 0.092% vs FP16 reference, 0.4026% vs Q8_K-activation CPU graph.
  - Server-socket trial (`Phase 1`) was superseded by owner direction to build a standalone raw-C engine with zero Python/tinygrad/llama.cpp runtime dependencies.
- **Checkpoint selection (21 Dec 2026):**
  - Surveyed Unsloth `UD-IQ2_S`, ISTA `GSQ-RCO-IQ2_S` (14-type mix, staged in `.downloads/gsq-iq2s/`), and `ggml-org/Qwen4-35B-A3B-GGUF` `Q2_K`.
  - Owner selected **`ggml-org` `Q2_K`** (`/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/`, 3 hash-verified shards, ~27.86 GB, fits comfortably in 62 GB host RAM with mmap): clean two-format routed split (**Q2_K** `gate`/`up` + **Q4_K** `down`), Q8_0 shared expert/embeddings/head, BF16 FFN/head HC & indexer (`q_proj [2048,512]`, `k_proj [2048,128]`), and IQ4_NL PLE table (`blk.1`).
- **Raw C milestones M1–M4 & Dec 20–21 audit findings:**
  - **M1:** `/dev/aipu` `REQ_BUF` + `mmap` + `FREE_BUF` round-trip passed (`isa_version=5`, 1 cluster, 3 cores, 4 TECs, `asid0=0x0`).
  - **M2–M4:** C TCB builder matched captured 13-task `tcbs_reference.bin` (`2,048` B) byte-for-byte; `q4k_pack_expert` matched numpy `q4m` panels byte-for-byte (`660,480` B x 4 experts); raw submit+wait mean was 0.510 ms (0.205 ms host CPU). **However, the Dec 20 audit reopened M2–M4 numerical acceptance** because `m2_dump.py` saved post-run `c.bin` identical to `c_expected.bin` and `m2_replay.c` preloaded it without poisoning.
  - **Dec 20–21 audit & consolidation:** Identified and fixed GGUF `dims[0]`/span bugs, Q8_0 `2176`-B embedding stride & FP16 subnormal/NaN bugs, 4-stream HC mix/combine, top-8 router + sigmoid-gated Q8_0 shared expert, bounded pinned `expert_cache`, mocked `A1` driver quarantine/pinning, poisoned-C `m2_replay`, and exact 13-task `npu_build_q4m_down_plan`.
  - **Dec 22 pure-C optimization, DFlash2 evaluation, & `vllm#75424` + `vllm#75697` adoption:** Added pure-C Zhouyi X2 VLIW TEC codegen (`src/zhouyi_tec.c`: `q2k`, `q8f`, `f16`), zero-copy ASID0 720-expert arena + 168 resident dense `Q8_0` slots + cooperative `80%/75%` NPU/CPU async worker (`38.42 tok/s` resident MTP2+N-Gram / `48.27 tok/s` trunk prefill), 2 MiB CoW GDN recurrent slabs, KV-head-centric 8:1 GQA + KV-chunk softmax, `1x2`/`3x2` SVE2 kernels (`11.08 tok/s` `T=1`), `151.5 MiB` `q2h` 2-bit + top-256 exact-`Q8_0` rescored `MTP2` head (`chain_pmin = 0.75`) + KV-only `blk.40` catchup (`15.07 tok/s` prose, `15.68 tok/s` code, `17.80 tok/s` edits), dynamic hardware/RAM discovery (`src/hw_caps.h`), **multi-offset in-pass checkpoint export + lazy divergent-tail KV preservation (`vllm#75424`: `11.3x` faster sibling TTFT & `251–301x` faster `A -> B -> A -> B` replay TTFT, bit-exact)**, and **reasoning-aware tool-loop eviction (`vllm#75697`: `13.4x` faster Turn-2 TTFT with `preserve_thinking: false`)**. Evaluated and rejected `Qwen4-35B-A3B-Dflash2` (`412 MiB` 5-layer block-8 drafter) due to `+25.8 ms`/row MoE unsharing (`T=8` $\approx$ `292 ms`) and loss of `blk.40`'s `16 MiB` KV-only catchup.
