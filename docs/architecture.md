# Architecture & Mathematical Specification

This document maps all C modules, GGUF v3 tensor layouts, and `qwen4exp` mathematical operators in the Qwen4-35B-A3B Zhouyi engine.

---

## 1. Source Module Map

Runtime graph and model code live in `src/`. Tools live in `tools/`. Build artifacts stay under `$PROJECT_TMP_ROOT`.

### Backend selection

Make selects one implementation of each header family by include path. A CPU target does not select an accelerator. Building a provider makes it available; it does not prove device compatibility or enable simultaneous scheduling on two accelerators.

| Selection | Provider | Examples |
|---|---|---|
| `CPU_ISA` | `src/cpu/<isa>/cpu_*.h` plus ISA kernel objects | `arm64` (SVE2), `x86_64`, `generic` (portable fallback) |
| `GPU_BACKEND` | `gpu_*.h` and optional GPU objects | `xe` (`ENABLE_XE=1` legacy alias), [experimental `mali`](mali-vulkan.md) (`--gpu --npu --compact-hc`), `none` (default) |
| `NPU_BACKEND` | `npu_runtime.h`, `npu_layers.h`, `npu_moe.h` | `cix` on detected A720/SVE2, `none` otherwise |

Use `bash scripts/project-env.sh make GPU_BACKEND=none NPU_BACKEND=none check-offline` for a native CPU-only build. `CPU_ISA=generic` also disables handwritten SIMD. The driver mocks still link CIX test objects; the no-NPU CLI and server do not. `check-backend-boundaries` guards core sources and checks runtime symbols. Only run full-model or hardware gates with the service stopped.

To add a GPU or NPU, start with its disabled headers in `src/accel_none/`, implement only the supported operations in a dedicated provider directory and wire its objects and libraries in `Makefile`. Keep device-specific thresholds, arena layout and lifecycle there. The shared graph owns the CPU fallback and waits for submitted work before reusing host buffers. `npu_submit_input` returns the submitted row count (zero on decline); `npu_submit_moe` reports whether work is pending. GPU mixer hooks return true when output is complete, while `*_try_*` matrix hooks use zero for success and one to decline. Do not infer one contract from another.

### Source map

| Path | Role |
|---|---|
| `src/hw_caps.h` | Dynamic CPU heterogeneity (`cpu_capacity` / `cpuinfo_max_freq`, hybrid P+E auto-discovery), OpenMP affinity & `GOMP_SPINCOUNT` setup, `2 MiB` THP (`MADV_HUGEPAGE`) helpers, and physical-RAM cache budget discovery |
| `src/cix/zhouyi.{h,c}` | `/dev/aipu` v3 driver layer (`QUERY_CAP`, `REQ_BUF`/`FREE_BUF`, `BUF_CACHE_FLUSH`/`INVALID`, ASID0 validation, 128-B TCB chain builder, cross-thread polling, quarantine & timeout pinning) |
| `src/cix/zhouyi_tec.{h,c}` | Pure-C Zhouyi X2 VLIW 128-bit TEC machine-code assembler & 32-B DMA descriptor generator (`ZHOUYI_KERN_F16`, `ZHOUYI_KERN_Q2K`, `ZHOUYI_KERN_Q8F`) |
| `src/cix/npu_prefill.{h,c}` | 13-task `q4m`/`q2k`/`q8f` launch planners (`4/4/4/1`), zero-copy ASID0 `720`-bundle expert arena, `384` dense `Q8_0` slots, L2-group burst C-unpacker, and async `pthread` NPU worker |
| `src/cpu/arm64/quant_sve.c` | Armv9.2 Cortex-A720 `SVE2`/`NEON` `4x2`/`3x2`/`2x2` `Q8_0`, `4x1`/`2x1`/`pair` `Q2_K` & `Q4_K`, and `q2h_dot_pair_sve128` kernels |
| `src/xe/xe_backend.{h,c}`, `src/xe/xe_{moe,q8_0}.comp` | Opt-in Iris Xe Vulkan backend (`ENABLE_XE=1`): persistent unified-RAM `HOST_CACHED` MoE & dense `Q8_0` arenas, `subgroupAdd` (`GL_KHR_shader_subgroup_arithmetic`) phase-specialised SPIR-V shaders, descriptor delta caching, and GT-L3-aware hybrid `N`-col / `M`-row cooperative execution |
| `src/cpu/x86_64/quant_simd.{h,c}` | x86_64 `AVX-VNNI`/`AVX2`/`F16C` kernels (`q8_pack8x8_vnni`, `q8_pack4x8_vnni`, `q2k_mm_dual_vnni_fast`, `q4k_mm_dual_vnni_fast`, `q2h_mx4_vnni`, `4x4` `F16`, `2D` `BF16`, `exp256_ps`) |
| `src/gguf.{h,c}` | Multi-shard GGUF v3 `MAP_SHARED` reader, `MADV_RANDOM` PLE loader, optional Btrfs `FICLONE` reflink helper, canonical GGML type table, alignment/bounds validator, and `gguf_model_set` name resolver |
| `src/quant.{h,c}`, `src/quant_generic.c`, `src/quant_iq_tables.h` | Portable quantizers, NPU packers, polymorphic `Q2_K..Q6_K`/`IQ1..IQ4_XS` dispatch, capacity-weighted `qwen4_omp_range`, and shared `151.5 MiB` `output_q2h` 2-bit coarse + exact-`Q8_0` top-`384` rescored head |
| `src/tokenizer.{h,c}` | Standalone GPT-2/Qwen4 BPE tokenizer (`parse_special=false` anti-injection + control-token lookup) |
| `src/vision.{h,c}`, `src/stb_image.h` | Pure-C Qwen4 / Qwen3-VL vision encoder (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `qwen3vl_merger`): PNG/JPEG/BMP/GIF/TGA/PPM decode, Pillow-compatible bicubic `smart_resize`, 27-layer `1152`-dim ViT with 2D rotary attention, `2x2` spatial merger to `2048`-dim embeddings, and optional `Q4_K`/`Q2_K` RAM compaction |
| `src/agent_tools.{h,c}` | Built-in `--agent` server tools (`bash`, `read`, `write`, `edit`) confined by `openat(..., O_NOFOLLOW)` and Linux Landlock LSM (`LANDLOCK_SCOPE_SIGNAL`) |
| `src/layers.{h,c}` | 4-stream Hyper-Connections (`--compact-hc` load-time `BF16 -> Q8_0`), Block-1 PLE + `8,192`-entry deduplicated Engram cache, 30x CoW 2 MiB recurrent-slab Gated Delta-Net, 10x register-tiled 8:1 GQA Causal QSA + 3D Interleaved M-RoPE (`[11, 11, 10]`) + `O(N)` quickselect Indexer + `attention_populate_kv`, 2-branch `tree2` operators, Top-8 Router, fused Shared Expert, $O(1)$ Expert Cache |
| `src/engine.{h,c}` | 40-block `qwen4exp` forward pass, Layer-0 multimodal visual embedding injection, persistent THP workspaces, cooperative NPU/Xe/CPU MoE & dense dispatch, multi-offset in-pass checkpoint export (`forward_pass_run_multi_ex`), 2-branch `tree2` greedy verify, and matmul-free partial rollback |
| `src/speculative.{h,c}` | Standalone MTP (`blk.40` NextN, fused `T = 2` deferred catchup+draft, `Q2_K` draft `gate/up`, multimodal catchup), $O(1)$ bigram-indexed Ranked Adaptive N-Gram (`6/127`) + neural-anchored `3/4`-gram suffix extension, lazy divergent-tail branched KV cache (`vllm#75424`), and reasoning-aware eviction (`vllm#75697`) |
| `tools/engine_main.c` | Standalone CLI (`--check-model`, `--prompt`, `--prompt-file`, `--mmproj`, `--image`, `--npu`/`--xe`/`--cpu-only`, `--compact-hc`, `--mtp-model`, `--spec-type`) |
| `tools/engine_server.c` | Multi-threaded OpenAI HTTP/1.1 + SSE server with a single-pool OpenMP inference worker thread, `--mmproj` OpenAI `image_url` vision + 16-slot embedding cache, `--warmup-file`, `--xe`/`--npu`/`--cpu-only`/`--compact-hc`, tool-call ID token-replay cache, and vendored Llama Chat Web UI (`webui/`) |
| `tools/check_cpu.c`, `check_qsa.c`, `check_repair.py`, `gguf_inspect.c`, `m1_devtest.c`, `m2_replay.c`, `m4_pack.c`, `npu_prefill_test.c` | Offline unit/shard suites (`make check-offline`, `make check-repair`, `make check-shards`) and opt-in `/dev/aipu` hardware targets (`make hw-m1`, `make hw-m2-replay`, `make hw-prefill`) |

---

## 2. Target Checkpoint & Why `Q8_0` Appears Alongside `Q2_K` / `Q4_K`

Target trunk: `ggml-org/Qwen4-35B-A3B-GGUF` (`Q2_K`, 3 shards, `882` unique tensors; `blk.36` spans shards 2 and 3) plus optional `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`blk.40` NextN sidecar).

In GGML, **`dims[0]` is always the contiguous input dimension `K`** (`x[M, K] @ W[N, K]^T`).

| Tensor Role | GGUF Name | GGML `dims` | Type | Exact Size |
|---|---|---|---|---|
| Token embedding | `token_embd.weight` | `[2048, 248320]` | `Q8_0` (`8`) | `2,176 B` / row (`540.3 MiB`) |
| Output LM head | `output.weight` | `[2048, 248320]` | `Q8_0` (`8`) | `2,176 B` / row (`540.3 MiB`) |
| Routed gate / up | `blk.N.ffn_{gate,up}_exps.weight` | `[2048, 512, 256]` | `Q2_K` (`10`) | `344,064 B` / expert (`540,672 B` NPU `q2k`) |
| Routed down | `blk.N.ffn_down_exps.weight` | `[512, 2048, 256]` | `Q4_K` (`12`) | `589,824 B` / expert (`660,480 B` NPU `q4m`) |
| Router gate | `blk.N.ffn_gate_inp.weight` | `[2048, 256]` | `F32` (`0`) | `2,097,152 B` |
| Shared expert | `blk.N.ffn_{gate,up,down}_shexp.weight` | `[2048, 512]` / `[512, 2048]` | `Q8_0` (`8`) | `1,114,112 B` each (`332 MiB` across 40 blocks) |
| GDN projections | `blk.N.attn_qkv_gate.weight` / `ssm_out.weight` | `[2048, 12288]` / `[4096, 2048]` | `Q8_0` (`8`) | `780 MiB` + `260 MiB` across 30 blocks |
| QSA projections | `blk.N.attn_{q,k,v,output}.weight` | `[2048, 8192/512]` / `[4096, 2048]` | `Q8_0` (`8`) | `182 MiB` across 10 blocks |
| Attn HC | `blk.N.hc_attn_{down_inject,up}.weight` | `[8192, 260]` / `[256, 8192]` | `Q8_0` (`8`) | `178 MiB` across 40 blocks |
| FFN / Head HC | `blk.N.hc_ffn_*`, `output_hc_*` | `[8192, 260/256]` / `[256, 8192]` | `BF16` (`30`) | `~330 MiB` total |
| PLE table | `per_layer_token_embd.weight` | `[ple_dim, n_rows]` | `IQ4_NL` (`20`) | Lazy `mmap` (`iq4_nl_dequant_row`) |

### Mitigating `Q8_0` Bandwidth (`~2.26 GiB` Dense Trunk + `blk.40` Sidecar)
1. **Prefill:** Dense `Q8_0` projections stay resident in Zhouyi ASID0 memory (`ZHOUYI_KERN_Q8F`, up to `336` rows/launch) overlapped `80% / 75%` asynchronously with SVE2 CPU execution, while `qwen4_mtp_catchup()` runs a dead-code-eliminated KV-only path (`attention_populate_kv()`, skipping all `256` `Q8_0` MTP experts on committed tokens).
2. **Decode:** `qwen4_mtp_init()` pre-packs a compact **2-bit coarse head (`output_q2h`, `151.5 MiB` — 3.57x smaller than `540 MiB` `Q8_0`)** and rescores the top-256 shortlist against exact `Q8_0` (`0.04 ms`), while confidence-gated 2-step `MTP2` + `4x2`/`3x2`/`2x2` SVE2 kernels amortize the trunk's `2.26 GiB` `Q8_0` read across `2–3` verified tokens per pass.

---

## 3. Exact `qwen4exp` Graph Equations

Reference numerical oracle: `/home/me/llama-cpp/src/models/qwen4exp.cpp` (never linked at runtime).

1. **Embedding & 4-stream initialization:** Dequantize `token_embd.weight[tok]` (`2048` floats) and replicate into 4 streams `streams[t, 0..3, 0..2047]` (`8192` floats/token).
2. **Per trunk block `b = 0 .. 39`:**
   - **Block-1 PLE (`b == 1`):** N-gram hash lookup into `per_layer_token_embd.weight` (`IQ4_NL`, cached in a 1,024-entry 4-way set-associative **Engram** `(key_normed, value)` cache) + dilated causal conv update on `streams`.
   - **Pre-mixer Hyper-Connection (`hc_mix`):** Per-stream RMSNorm with `[2048, 4]` gamma $\to$ `xn [8192]`; `(xn @ hc_attn_down_inject^T) * 0.25` $\to$ `lo [256]` + `inject [4]`; `gate = silu(lo) @ hc_attn_up^T [8192]`; `mixed = mean_{s=0..3}(xn[s] * sigmoid(gate[s]))`.
   - **Mutually exclusive token mixer:**
     - **30 Recurrent Gated Delta-Net blocks (`(b + 1) % 4 != 0`):** `attn_qkv_gate [2048 -> 12288]` $\to$ `qkv [8192]` + `z [4096]`; causal `conv1d` (`kernel=4`) + `SiLU` $\to$ L2-normalized `Q, K` (`16` K-heads) and `V` (`32` V-heads); `beta = sigmoid(ba[0..31])`; `gate = exp(ssm_a * softplus(ba[32..63] + dt_bias))`; recurrent state `[32, 128, 128]` update (`S = gate * S + beta * (v - (gate * S) · k) k^T`, `out = (S · q) / sqrt(128)`); `RMSNorm(out) * sigmoid(z) @ ssm_out^T`.
     - **10 Causal Gated QSA + Indexer blocks (`b = 3, 7, ..., 39`):** `attn_q [2048 -> 8192]` (`16` interleaved `[query(256) | gate(256)]` heads), `attn_k, attn_v [2048 -> 512]` (`2` KV heads, 8:1 GQA), Q/K RMSNorm + per-token NEON M-RoPE; `kpool = 4` Indexer (`O(1)` bypass for `pos < 2048`, parallel NEON + `O(N)` quickselect for `pos >= 2048`); register-tiled 8-head GQA (`qsa_dot8_256_f32` + `qsa_acc8_v_256_f32`) gated by `sigmoid(q_gate)` $\to$ `attn_output [4096 -> 2048]`.
   - **Post-mixer scatter (`hc_combine`):** `streams[s] += 2 * sigmoid(inject[s]) * mixer_out`.
   - **Pre-FFN HC (`hc_mix`):** L2-blocked `4x2`/`3x2`/`2x2` `BF16` `hc_ffn_*` $\to$ `ffn_in [2048]`, `ffn_inject [4]`.
   - **MoE + Shared Expert (`engine_run_block_moe`):** Top-8 softmax-normalized routed experts (`Q2_K` SwiGLU `gate`/`up` + `Q4_K` `down`, scaled by `expert_weights_scale`) + sigmoid-gated `Q8_0` shared expert $\to$ `hc_combine`.
3. **Output Head:** Head-only `hc_mix` (`output_hc_{norm,down,up}`) $\to$ `last_norm [2048]` $\to$ `output.weight [248,320]`.
