# Qwen4-35B-A3B Zhouyi Engine

A standalone, zero-dependency raw-C inference engine and OpenAI-compatible HTTP/SSE server for **Qwen4-35B-A3B (`qwen4exp`)** on the **CIX P1 / Sky1** SoC (Minisforum MS-R1), combining **8x Armv9.2 Cortex-A720 (`SVE2 + FP16 + BF16`)** with the **Arm China Zhouyi v3 NPU (`/dev/aipu`)**.

No `llama.cpp`, `ggml`, Python, or vendor compiler libraries are linked at runtime — only `libc`, `libm`, `pthread`, `libgomp`, `MAP_SHARED` GGUF v3 `mmap`s, and direct `/dev/aipu` kernel `ioctl`s.

---

## Highlights

- **Pure-C Zhouyi X2 VLIW TEC Machine-Code Emitter (`src/zhouyi_tec.{h,c}`):**
  - Assembles 128-bit Zhouyi X2 VLIW instruction bundles (`text`) and 32-byte DMA descriptors (`desc`) directly in C (verified byte-for-byte against pinned hardware reference blobs in `make check-offline`).
  - **Native 2-bit GGUF `Q2_K` (`q2k`) routed `gate`/`up` kernel:** streams packed 2-bit codes + 16-weight `(a, b)` FP16 scales (`540,672 B`/expert — **3.88x smaller** than FP16 panels) with LSRAM double-buffering (`BPF = 1`).
  - **4-bit GGUF `Q4_K` (`q4m`) routed `down` kernel:** `660,480 B`/expert across 12 active TECs + 1 barrier task (`4/4/4/1` TCB chain).
  - **Resident dense GGUF `Q8_0` (`q8f`) prefill kernel:** keeps all 40 blocks' `[2048 -> 12288]` (`attn_qkv_gate`) and `[2048 -> 8192]` (`attn_q`) matrices resident in ASID0 memory with zero runtime weight `memcpy`.
- **Zero-Copy ASID0 Expert Bundle Arena & Cooperative NPU/CPU Overlap (`src/npu_prefill.{h,c}`, `src/engine.c`, `src/layers.c`):**
  - Caches up to 720 complete `(gate_q2k, up_q2k, down_q4k)` routed expert bundles (`18` hottest experts/layer across all 40 layers) directly inside ASID0 memory, dispatching per-head 32-bit device addresses with **zero per-launch weight `memcpy`**.
  - Runs a persistent async worker `pthread` + dynamic multi-row-block `q8f` (`nrb = 2..28`, up to `336` rows/launch) + direct L2-group burst C-unpacking (`unpack_c_tiles_direct`, saving `17.3 MiB` of staging `memcpy`s) so Zhouyi NPU dense `Q8_0` slices and `>=12`-row 2-bit/4-bit MoE tiles execute **concurrently** with Cortex-A720 `SVE2` work (`beta_alpha`, `K/V/Indexer`, `Q8_0` shared expert, and zero-copy indexed `matmul_q2k_q8k_indexed` sparse remainders).
  - Uses `Q8_K` / `Q8_0` -> `FP16` activation reconstruction and `AIPU_IOCTL_BUF_CACHE_INVALID` coherency barriers (`6.37 ms` warm 24-row mixed `Q2_K`+`Q4_K` vs `64.14 ms` CPU reference — **10.1x** operator speedup).
- **Copy-on-Write (CoW) Recurrent Slab Arena, KV-Head-Centric GQA, & 2-Bit-Head MTP2 Speculation (`src/layers.{h,c}`, `src/quant*.c`, `src/speculative.{h,c}`):**
  - **Refcounted 2 MiB CoW recurrent slabs (`qwen4_recurrent_state`):** O(1) zero-copy checkpoint snapshots and rollbacks across all 30 Gated Delta-Net blocks (`0 B` `memcpy` on speculative accept/checkpoint; CoW allocates only on mutated blocks), plus L1-row-pinned `(head, row, time)` GDN updates.
  - **KV-head-centric 8:1 GQA & 8-thread KV-split attention:** outer-loops the `2` KV heads across all `8` query heads per GQA group (`8.0x` lower `st->k` / `st->v` bandwidth) with per-token precomputed NEON RoPE tables and 8-way parallel KV-chunk online softmax for medium/long context decode (**+31–32% faster decode at 1.3K context**).
  - Hand-tuned 128-bit SVE2 `4x2` / `3x2` / `2x2` `Q8_0`, `1x2` / `4x1` / `2x1` `Q2_K` & `Q4_K` (including zero-copy indexed `MUL_MAT_ID`), L2-blocked `4x2` / `3x2` / `2x2` `BF16`, single-barrier fused `Q8_0` shared expert, $O(1)$ expert-cache indexing, and fused 8-thread `Q8_0` LM-head argmax (**`11.08 tok/s` (`85.9–90.3 ms/tok`) pure single-token `T=1` decode — +44% over `llama.cpp` target-only**).
  - **2-Bit Coarse (`151.5 MiB`) + Top-256 Exact-`Q8_0` Rescored MTP Head & KV-Only Catchup (`qwen4_mtp_ctx`):** cuts MTP `blk.40` draft head bandwidth by **3.57x** (`540 MiB` -> `151.5 MiB` while rescoring top-256 against exact `Q8_0`), eliminates dead `blk.40` MoE/QSA work on committed prompt & verified tokens (`attention_populate_kv` + Zhouyi NPU `eh_proj`/`hc_attn`), and enables **confidence-gated 2-step MTP (`mtp_draft_max = 2`, `p >= 0.65`)** + **Ranked Adaptive N-Gram (`size_n=6, size_m=127`)** + **matmul-free zero-replay partial rollback** (`tail_replays = 0`).
  - **4-way Engram (`blk.1` PLE) cache** (`1,024` entries, ~40 MiB) + **12-slot lazy GDN/PLE/MTP checkpoint ring** with $O(1)$ QSA KV truncation and native assistant-reply token replay caching.
- **OpenAI-Compatible HTTP/1.1 + SSE Server & Llama Chat Web UI (`tools/engine_server.c`, `webui/`):**
  - Multi-threaded POSIX server with vendored Llama Chat Web UI (`webui/`, pre-compressed `_gzip/` + ETag `304` + SPA deep routes).
  - Supports `/v1/chat/completions` (JSON + SSE `stream: true`, live `prompt_progress`, batch-synchronized `timings`, `<think>` -> `reasoning_content`, `<tool_call>` -> `tool_calls`, reasoning-effort selector `Default`/`Off`/`Low`/`High`/`Extra High`, and live `POST /v1/chat/completions/control` `reasoning_end`), `/v1/completions`, `/v1/models`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/health`, and optional `--api-key`.

---

## Measured Performance (Post-Model-Load)

All measurements below were recorded on CIX P1 (`8x Cortex-A720` pinned `0,1,6-11` + `Arm China Zhouyi v3 NPU` `/dev/aipu`, `Qwen4-35B-A3B-Q2_K` 3-shard trunk + `mtp-Qwen4-35B-A3B-Q8_0.gguf`), **strictly after model/state/device initialization**.

### Prefill & Decode Throughput (`tok/s`) vs Prompt Size and Run Qualifier

| Prompt Size | Run Qualifier | Prefill (`tok/s`) | Prefill Wall (s) | Decode (`tok/s`) | Notes |
|---:|---|---:|---:|---:|---|
| **1–12 tok** | **Target-only (`T=1`, no speculation)** | `23.51` | `0.51` | **`11.08`** | **`85.9–90.3 ms/tok`** (+44% over `7.66 tok/s` `llama.cpp` target-only) |
| **2–12 tok** | **Zhouyi NPU + CPU (`--npu`, MTP2 + N-Gram)** | `21.84` | `0.55` | **`13.90–14.43`** | **`69.3–71.9 ms/tok`**; exact greedy parity vs `llama.cpp` |
| **24 tok** | **Zhouyi NPU + CPU (`--npu`, MTP2 + N-Gram C-code gen, 128 tok)** | `27.40` | `0.88` | **`15.64`** | **`63.9 ms/tok`** (+63% over target-only baseline), `70/81` (`86.4%`) MTP2 accepts, `0` tail replays |
| **366 tok** | CPU-only (`--no-npu`, MTP + N-Gram) | `27.59` | `13.26` | `9.32` | Pure 8x Cortex-A720 SVE2 baseline |
| **366 tok** | Zhouyi NPU + CPU (`--npu`, resident ASID0, MTP2 + N-Gram) | **`37.00`** | **`9.89`** | **`11.27`** | **+34.1% prefill** & **+20.9% decode** over CPU-only (`cache_n = 0`) |
| **366 tok** | **Zhouyi NPU + CPU (`--npu`, resident ASID0, trunk-only)** | **`48.27`** | **`7.58`** | **`11.08`** | **+75.0% prefill** over CPU-only (`cache_n = 0`, 40-layer trunk) |
| **730 tok** | **Zhouyi NPU + CPU (`--npu`, N-Gram + MTP2 C-header edit, 240 tok)** | **`38.20`** | **`19.11`** | **`17.69`** | **`56.5 ms/tok`** (+85% over target-only baseline), `197/231` (`85.3%`) accepted |
| **734 tok** | **Warm Prefix Edit (`cache_n = 672` CoW snap, 240 gen)** | **`327.6`** eff. | **`2.24`** | **`17.80`** | **`8.5x` faster edited-prompt prefill** + **`56.2 ms/tok` (`17.80 tok/s`)** decode |
| **1,292 tok** | CPU-only (`--no-npu`, MTP + N-Gram) | `26.08` | `49.54` | `8.02` | Pure CPU baseline (`22.49 tok/s` pre-optimization baseline) |
| **1,292 tok** | Zhouyi NPU + CPU (`--npu`, cold ASID0, MTP2 + N-Gram) | **`34.89`** | **`37.03`** | **`9.87`** | **+33.8% prefill**, **+23.1% decode** (KV-only `blk.40` + KV-split GQA) |
| **1,292 tok** | Zhouyi NPU + CPU (`--npu`, resident ASID0, MTP2 + N-Gram) | **`37.22`** | **`34.72`** | **`10.63`** | **+42.7% prefill** (+65.5% over `22.49`), **+32.5% decode** at 1.3K context |
| **1,292 tok** | **Zhouyi NPU + CPU (`--npu`, resident ASID0, trunk-only)** | **`47.92`** | **`26.96`** | **`10.50+`** | **+83.7% over CPU-only**, **+113.1% over `22.49` baseline** |
| **1,489 tok** | CPU-only (`--no-npu`, MTP + N-Gram) | `24.87` | `59.88` | `8.99` | Pure CPU baseline |
| **1,489 tok** | **Zhouyi NPU + CPU (`--npu`, cold/resident ASID0, trunk-only)** | **`40.66 / 47.62`** | **`36.62 / 31.27`** | **`10.40+`** | **+63.5% cold / +91.5% resident** prefill over CPU-only |
| **1,292 tok** | **Warm Hybrid Prefix Cache (`cache_n = 1,291`, CoW snap)** | **`11,375.0`** eff. | **`0.114`** | **`11.27+`** | **`113.6 ms` TTFT** (`305x` faster than uncached prefill) |

### Why `Q8_0` Weights Appear Alongside `Q2_K` / `Q4_K` (and How Bottlenecks Are Eliminated)

In `ggml-org`'s `Qwen4-35B-A3B-Q2_K` 3-shard checkpoint, **routed MoE experts** (`256` experts x `40` blocks) use **`Q2_K`** (`ffn_gate_exps`, `ffn_up_exps`) and **`Q4_K`** (`ffn_down_exps`), whereas **dense trunk projections and embeddings** (`token_embd`, `output.weight` `[248,320 x 2,048]` = `540 MiB`, `30x attn_qkv_gate` = `780 MiB`, `30x ssm_out` = `260 MiB`, `10x QSA` = `182 MiB`, `40x shared_expert` = `332 MiB`, `40x hc_attn` = `178 MiB`) and the **`mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar (`blk.40`)** are stored in **`Q8_0`** (`~2.26 GiB` of `Q8_0` per target step). To eliminate `Q8_0` bandwidth bottlenecks:
1. **Prefill:** Dense `Q8_0` trunk and MTP `blk.40` projections stay resident in Zhouyi ASID0 memory (`ZHOUYI_KERN_Q8F`, up to `336` rows/launch) overlapped asynchronously with 8-core Cortex-A720 SVE2 execution, while `qwen4_mtp_catchup` runs a dead-code-eliminated KV-only path (`attention_populate_kv`, skipping all `256` `Q8_0` MTP experts on committed tokens).
2. **Decode:** `qwen4_mtp_init()` pre-packs a compact **2-bit coarse head (`output_q2h`, `151.5 MiB` — 3.57x smaller than `540 MiB` `Q8_0`)** and rescores the top-256 candidates against exact `Q8_0`, while confidence-gated 2-step MTP (`MTP2`) + `4x2`/`3x2`/`2x2` SVE2 kernels amortize the trunk's `2.26 GiB` `Q8_0` read across multiple verified tokens per pass.

### Why Confidence-Gated `MTP2` + Ranked N-Gram Over `DFlash2`

`RadixArk/Qwen4-35B-A3B-Dflash2` (`395M` dense parameters, `412 MiB` in `Q8_0` + `244 MiB` rank-256 selector across 5 GQA + dynamic-conv layers tapping trunk blocks `[19, 23, 27, 31, 35]`) proposes 7 parallel tokens (`T = 8` verify batch). On `43 GB/s` LPDDR5 with a 256-expert Top-8 MoE, each extra verification row activates ~5–6 distinct experts/layer (`+25.7–26.0 ms`/row, measured `T = 7` = `264.9 ms`, `T = 8` $\approx$ `292 ms`), while DFlash2's 5-layer stack reads **`6.0x` more body weights** than sparse `blk.40` (`412 MiB` vs `68 MiB`), cannot use `blk.40`'s terminal-layer `16 MiB` KV-only catchup shortcut during prefill (`+5–7 s` prefill tax), and cannot skip step-1+ work dynamically on high-entropy tokens. Even assuming RadixArk's unpublished `sglang-day0-qwen4` tap and GB300 acceptance lengths (`AL = 3.01` MT-Bench, `4.66` pooled), `T = 8` yields `9.7–15.0 tok/s` vs **`15.64–17.80 tok/s`** for Ranked Adaptive N-Gram + Confidence-Gated `MTP2`.

---

## Repository Layout

| Path | Description |
|---|---|
| `src/zhouyi.{h,c}` | `/dev/aipu` v3 driver layer (`QUERY_CAP`, `REQ_BUF`/`FREE_BUF`, `BUF_CACHE_INVALID`, ASID0 checks, 128-B TCB chain, quarantine & timeout pinning) |
| `src/zhouyi_tec.{h,c}` | Pure-C Zhouyi X2 VLIW TEC assembler & DMA descriptor generator (`ZHOUYI_KERN_F16`, `ZHOUYI_KERN_Q8F`, `ZHOUYI_KERN_Q2K`) |
| `src/npu_prefill.{h,c}` | 13-task NPU planners, zero-copy ASID0 expert bundle arena, resident dense `Q8_0` slots, and persistent async `pthread` worker |
| `src/gguf.{h,c}` | Multi-shard GGUF v3 `MAP_SHARED` reader and tensor/KV validator |
| `src/quant.{h,c}`, `src/quant_sve.c` | Armv9.2 SVE2/NEON/BF16 kernels (`Q8_0`, `Q2_K`, `Q4_K`, `BF16`, `IQ4_NL`) + `q2k_pack_expert`, `q4k_pack_expert`, `q8_0_pack_q8f_matrix` |
| `src/tokenizer.{h,c}` | Standalone GPT-2/Qwen4 BPE tokenizer |
| `src/layers.{h,c}` | 4-stream Hyper-Connections, Block-1 PLE + 4-way Engram cache, 30x Gated Delta-Net, 10x Causal QSA + Indexer, Router, Shared Expert, $O(1)$ Expert Cache |
| `src/engine.{h,c}` | 40-block `qwen4exp` forward pass, persistent workspaces, cooperative NPU/CPU MoE, hybrid checkpoints, and matmul-free partial rollback |
| `src/speculative.{h,c}` | Standalone MTP (`blk.40` NextN), Ranked Adaptive N-Gram (`6/127`), prefix cache, and live streaming telemetry |
| `tools/engine_main.c` | Standalone CLI (`--prompt`, `--prompt-file`, `--npu` / `--no-npu`, `--mtp-model`, `--spec-type`) |
| `tools/engine_server.c` | Multi-threaded OpenAI HTTP/1.1 + SSE server + vendored Llama Chat Web UI |
| `tools/check_cpu.c`, `gguf_inspect.c`, `m1_devtest.c`, `m2_replay.c`, `m4_pack.c`, `npu_prefill_test.c` | Offline unit/shard suites and opt-in `/dev/aipu` hardware verification tools |
| `assets/` | Pinned `q4m` (`24x512x2048`) and reference `gemm_f16` (`24x2048x512`) Zhouyi v3 blobs + SHA-256 manifests |
| `webui/` | Vendored Llama Chat Web UI + `_gzip/` pre-compressed assets (`webui/PROVENANCE.md`) |

---

## Build & Verification

All build artifacts are placed out-of-tree under `$PROJECT_TMP_ROOT/build/zhouyi-engine` (or `${TMPDIR:-/tmp}/build/zhouyi-engine`).

```bash
# Build all binaries (-Wall -Wextra -Werror)
make all

# Offline CPU & mocked-driver unit tests (never opens /dev/aipu; verifies byte-exact TEC codegen)
make check-offline

# Offline 3-shard GGUF v3 binding & numerical parity checks
make check-shards MODEL_DIR=/path/to/Qwen4-35B-A3B-Q2_K-ggml-org

# Live /dev/aipu hardware checks (run when no competing NPU job is active)
make hw-m1
make hw-prefill MODEL_DIR=/path/to/Qwen4-35B-A3B-Q2_K-ggml-org
```

---

## Usage

### 1. OpenAI API + Llama Chat Web UI Server (`engine_server`)

Zhouyi NPU acceleration (`--npu`) is enabled automatically whenever `/dev/aipu` is available (pass `--no-npu` for CPU-only mode):

```bash
BUILD=$(make -s -f Makefile <<< $'print:\n\t@echo $(BUILD)' print 2>/dev/null || echo /tmp/llama-cpp/build/zhouyi-engine)

"$BUILD/engine_server" \
  --host 0.0.0.0 --port 9932 \
  --npu \
  --mtp-model /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf
```

Open `http://<host-ip>:9932/` in any browser for the full Chat UI (with reasoning-effort selector `Default` / `Off` / `Low` / `High` / `Extra High`, live prompt progress, and per-message reading/generation `tok/s` badges), or point any OpenAI SDK client at `http://<host-ip>:9932/v1`.

### 2. Standalone CLI (`engine_main`)

```bash
"$BUILD/engine_main" \
  --npu \
  --mtp-model /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type ngram-simple,draft-mtp \
  --prompt "Write a C function that sorts an array using quicksort." \
  --max-tokens 128 \
  /path/to/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf
```

### Tuning Environment Variables

- `QWEN4_CPUSET` — comma-separated CPU affinity list (default `0,1,6,7,8,9,10,11` = 8x Cortex-A720 on CIX P1).
- `QWEN4_NPU_DENSE_MB` — ASID0 budget for resident dense `Q8_0` (`q8f`) projections in MiB (default `1536`).
- `QWEN4_NPU_EXPERT_MB` — ASID0 budget for zero-copy 2-bit `Q2_K` + 4-bit `Q4_K` expert bundles in MiB (default `1200`, up to `720` bundles / `18` per layer).
- `QWEN4_NO_NPU=1` — disable `/dev/aipu` by default unless `--npu` is passed.

---

## License

Original engine code and documentation are released under the [MIT License](LICENSE),
with upstream copyright and license notices preserved in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The vendored [Llama Chat Web UI](webui/PROVENANCE.md) application is MIT, but
its dependencies retain their own licenses (including Apache-2.0), its Llama
fonts are OFL-1.1, and its Llama artwork is **CC-BY-NC-4.0 (noncommercial)**.
The complete distribution is therefore **not MIT-only**. Upstream's included
brand permission allows commercial redistribution of marks to identify or
refer to Llama.app/llama.cpp; other uses require separate permission or
replacement. See [the attribution notes](THIRD_PARTY_NOTICES.md) for scope.
Full notices and an inventory are included under `webui/`; verify them with
`bun tools/webui_notices.ts --check`.

The six pinned NPU `.bin` reference assets are retained under an explicit
[owner-approved shipping exception](assets/SHIPPING_EXCEPTION.md), outside
the MIT grant; this is not a third-party license clearance. External model
weights and system/driver components are not included.
