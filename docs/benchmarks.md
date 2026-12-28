# Measured Performance & Tuning Reference

[27 Dec 2026: deployed CIX benchmark and pending improvements](benchmarks/cix-i6.md) — matched CPU/NPU prefill, draft-depth comparisons, cache replay and output stability on `5c7931d`.

All measurements below were recorded on **CIX P1** (`8x Armv9.2 Cortex-A720` + **Arm China Zhouyi v3 NPU `/dev/aipu`**, `Qwen4-35B-A3B-Q2_K` 3-shard trunk + `mtp-Qwen4-35B-A3B-Q8_0.gguf`), **strictly after model/state/device initialization**.

---

## 1. Decode Throughput (`tok/s` & `ms/token`, Post-Prefill)

| Workload | `llama.cpp` Baseline | Initial C Baseline | Current Engine | Gain vs Initial C | Gain vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **Single-token target-only (`T=1`, no speculation)** | `7.66–8.43 tok/s` (`118.6–130.6 ms`) | `8.79–9.57 tok/s` (`104.5–113.7 ms`) | **`11.23–11.88 tok/s`** (`84.2–89.1 ms`) | **+17.3% to +35.2%** | **+33.2% to +55.1%** |
| **Short-prompt chat/summary (`MTP2 + N-Gram`)** | ~`10.3 tok/s` | `9.17–10.92 tok/s` | **`13.90–14.65 tok/s`** (`68.3–71.9 ms`) | **+32.1% to +59.8%** | **+35% to +42%** |
| **Pure prose generation (128 tok, `Q4_K` `blk.40`)** | `10.26 tok/s` | ~`11.4 tok/s` | **`15.20 tok/s`** (`65.8 ms`, `60/78` MTP2) | **+33.3%** | **+48.1%** |
| **Pure C-code generation (128 tok, quicksort)** | ~`12.5 tok/s` | ~`12.9 tok/s` | **`16.59 tok/s`** (`60.3 ms`, `68/76` MTP2) | **+28.6%** (**+73.4%** vs init `T=1`) | **+32.7%** (**+116.6%** vs `T=1`) |
| **Code / C-header edit (240 tok, `N-Gram 6/127 + MTP2`)** | `13.11 tok/s` | `13.30–14.03 tok/s` | **`17.69–17.80 tok/s`** (`56.2–56.5 ms`) | **+26.9% to +33.8%** (**+86.0%** vs `T=1`) | **+35.8%** (**+132.4%** vs `T=1`) |
| **Live `pi` agentic tool-loop (`2.5K–4.0K` tok context)** | — | `8.22–11.58 tok/s` *(pre-QSA/worker opt)* | **`10.59–15.44 tok/s`** (`FP16` KV `QSA=11.3 ms`) | **+19% to +30%** (`-1.2 GiB` RSS) | — |

---

## 2. Uncached Prefill Throughput (`cache_n = 0`)

| Prompt Size & Mode | CPU-Only (`--no-npu`) | Initial C Baseline | Current Zhouyi NPU + CPU (`--npu`) | Speedup |
|---|---:|---:|---:|---:|
| **366 tok** (`MTP2 + N-Gram`, resident ASID0) | `27.59 tok/s` (`13.26 s`) | `22.49 tok/s` | **`37.00–37.50 tok/s`** (`9.76–9.89 s`) | **+35.9%** vs CPU (**+66.7%** vs baseline) |
| **366 tok** (`40`-layer Trunk, resident ASID0) | `28.00 tok/s` (`13.07 s`) | `22.49 tok/s` | **`48.27 tok/s`** (`7.58 s`) | **+72.4%** vs CPU (**+114.6%** vs baseline) |
| **730 tok** (`MTP2 + N-Gram` C-header prompt) | ~`26.5 tok/s` (`27.5 s`) | `22.49 tok/s` | **`38.20 tok/s`** (`19.11 s`) | **+44.2%** vs CPU (**+69.9%** vs baseline) |
| **1,292–1,359 tok** (`MTP2 + N-Gram`, cold ASID0 + WY `BT=64`) | `26.08 tok/s` (`49.54 s`) | `22.49 tok/s` | **`39.87 tok/s`** (`33.44 s`) | **+52.9%** vs CPU (**+77.3%** vs baseline) |
| **1,295 tok** (`MTP2 + N-Gram`, resident ASID0 + WY `BT=64`) | `26.08 tok/s` (`49.54 s`) | `22.49 tok/s` | **`40.73 tok/s`** (`31.79 s`) | **+56.2%** vs CPU (**+81.1%** vs baseline) |
| **1,310 tok** (`40`-layer Trunk, cold ASID0 + fused `gu` + WY `BT=64`) | `26.08 tok/s` (`49.54 s`) | `22.49 tok/s` | **`43.62 tok/s`** (`30.03 s`, `29.33 s` fwd) | **+67.3%** vs CPU (**+93.9%** vs baseline) |
| **2,547–3,879 tok** (`pi` deep-context uncached, `MTP2 + N-Gram`) | — | `22.49 tok/s` | **`39.11 / 37.06 tok/s`** (`65.1 / 104.7 s`) | **+64.8% to +73.9%** vs baseline |

---

## 3. Prefix Cache, Sibling Branches (`vllm#75424`), & Tool Loops (`vllm#75697`)

| Scenario | Uncached TTFT | Cached / Branched TTFT | Cached Tokens | Speedup |
|---|---:|---:|---:|---:|
| **Exact / 1-tok continuation (`1,362` tok)** | `38,294 ms` | **`127.2 ms`** (`10,705 tok/s` eff.) | `1,361 / 1,362` | **`301x` faster** |
| **Sibling `B` with changed suffix (`vllm#75424`, `1,362` tok)** | `38,294 ms` | **`3,397.4 ms`** (`400.9 tok/s` eff.) | `1,280 / 1,362` | **`11.3x` faster** |
| **Replay `A` *after* Sibling `B` (`vllm#75424` KV tail)** | `38,294 ms` | **`152.4 ms`** (`8,915 tok/s` eff.) | `1,358 / 1,359` | **`251x` faster** |
| **Turn 2 with `preserve_thinking: false` (`vllm#75697`)** | `38,132 ms` | **`2,842.8 ms`** (`509.7 tok/s` eff.) | `1,377 / 1,449` | **`13.4x` faster** |
| **Live `pi` `bash`/`edit` tool-result turn (`2,783` tok)** | `~79,000 ms` | **`645.5–1,153.3 ms`** | `2,769 / 2,783` (`99.5%`) | **`68–122x` faster** |

---

## 4. Subsystem & Kernel Timings (`QWEN4_PROFILE=1` & `make hw-prefill`)

| Component | Baseline | Optimized | Notes |
|---|---:|---:|---|
| **Zhouyi NPU 24-row Mixed `Q2_K`+`Q4_K` MoE (`hw-prefill`)** | `14.36 ms` (FP16) / `103.5 ms` CPU | **`5.84 ms` warm** | Fused single-launch `gate+up` (`22` N-groups) + `q4m` `down` |
| **40-layer `forward(T=1)` (`pos < 64` / `pos = 2,434`)** | `105.3 ms` | **`84.2 ms` / `88.1 ms`** | `HC=13.2` (`Q8_0` `hc_ffn_down`), `QSA=11.3 ms` @ `pos=2.4K` (`FP16` KV) |
| **40-layer `forward(T=2)` (`pos < 64` / `pos = 2,434`)** | `122.5 ms` / `163.8 ms` | **`105.6 ms` / `113.7 ms`** | `FP16` KV + `Q8_0` `hc_ffn_down` cut `pos=2.4K` `QSA` to `13.6 ms` |
| **40-layer `forward(T=3)` (`pos < 64` / `pos = 2,434`)** | `152.1 ms` / `231.2 ms` | **`134.0 ms` / `140.7 ms`** | `QSA=16.4 ms` @ `score_n=2,048` (`-35%` vs `FP32` KV) |
| **30-layer Gated Delta-Net (`T=1,310` prefill)** | `10,133 ms` (serial) | **`7,745 ms` (`BT=64` WY)** | `-2.39 s/pass` via `4x4` NEON `S_prev * {K,Q}^T` + rank-64 update |

---

## 5. Runtime Environment Variables

These are source defaults, not necessarily the settings of the historical runs above. See [CIX residency, slot derivation and quarantine rules](npu-kernels.md) for what the budgets cover.

| Variable | Default | Description |
|---|---|---|
| `QWEN4_CPUSET` | Auto-detected | Optional CPU list (`"0,1,6-11"`). Defaults to `src/hw_caps.h` sysfs P+E physical-core auto-discovery |
| `QWEN4_PERF_ONLY` | Unset | Set `1` to restrict auto-discovery to highest-frequency P/big cores |
| `QWEN4_PE_WEIGHT` | `24` (`2.4×`) | Relative capacity weight (`10`–`50`, tenths) for P-cores vs E-cores (`10`) in `qwen4_omp_range` |
| `QWEN4_X86_SIMD` | `auto` | x86_64 kernel dispatch override (`auto`, `avx-vnni`, `avx2`, `scalar`) |
| `QWEN4_CACHE_MB` | `~12.5%` host RAM | Bounded CPU expert-cache cap in MiB (`[256 MiB, 16 GiB]`) |
| `QWEN4_COMPACT_HC` | Unset | Set `1` (or pass `--compact-hc`) to quantise remaining `BF16` `HC` matrices to `Q8_0` in RAM at startup |
| `QWEN4_NPU_DENSE_MB` | `1792` | MiB of logical packed `Q8_0` (`q8f`) weights, allocated per eligible matrix; excludes scratch and mapping overhead |
| `QWEN4_NPU_EXPERT_MB` | unset (720 bundles) | MiB cap converted to whole 1,744,896-byte strides, at most 720 bundles (1,198.125 MiB), 18 per layer. `0` disables the arena. |
| `QWEN4_NPU_DENSE_PCT` | `80` | NPU row share `%` for cooperative `attn_qkv_gate` & `attn_q` prefill |
| `QWEN4_NPU_OUT_PCT` | `75` | NPU row share `%` for cooperative `ssm_out` & `attn_output` prefill |
| `QWEN4_NPU_MOE_MIN_ROWS` | `12` | Minimum assignments per routed tile (4–24); distinct from the 16-row batch minimum |
| `QWEN4_NPU_MAX_TILES` | `192` | Maximum routed tiles per block (0–1024); fewer than four tiles stay on CPU |
| `QWEN4_NPU_MOE_AUTO` | unset | `1`: adapt MoE share for batches of 256+ rows. Start at 24%, move by 2 points within 16–40% based on smoothed worker/CPU completion imbalance. Separate buckets at 512 and 1024 rows. Explicit `QWEN4_NPU_MOE_PCT` overrides. |
| `QWEN4_NPU_MOE_PCT` | unset | Optional cap on the percentage of routed assignments sent to Zhouyi. Rounded down to bundles of four 24-row tiles and subject to the tile cap. `0` disables routed offload but retains dense offload. |
| `QWEN4_PROFILE_MOE` | unset | Log per-layer submission (including packing), overlapping host work and exposed wait in ms. |
| `QWEN4_TRACE` | unset | Cross-platform opt-in JSONL timing trace for every backend/build. Unset, empty or `0` disables; `1` or `stderr` writes stderr; otherwise appends to that path. Read once; `QWEN4_XE_TRACE` is accepted only when `QWEN4_TRACE` is unset. Core events: `layer` (PLE/HC/mixer/MoE split), `head` and `pass`; every row carries monotonic `ts_ms`, `pass_rows`, `block` and `phase`. Xe builds add `xe_dense` and `xe_moe` detail events. |
| `QWEN4_NO_HEAD_REPLAY` | unset | Opt out of compact final-stream replay and use the previous one-token recomputation. |
| `QWEN4_PREFILL_CHUNK` | `1344` (`--npu`) / `1024` (`--xe`) / `256` (CPU) | Unsplit prefill chunk size in tokens |
| `QWEN4_MTP_PMIN` | `0.15` | Step-0 MTP top-10 probability threshold (`0.0` disables gating) |
| `QWEN4_MTP_CHAIN_PMIN` | `0.96` | Step-1+ MTP chaining probability threshold (`mtp_draft_max = 2`) |
| `QWEN4_DISABLE_MTP_TREE2` | Unset | Set `1` to disable 2-branch `[id_last, top1, top2]` MTP1 tree verification |
| `QWEN4_NO_MTP_EXTEND` | Unset | Set `1` to disable $O(1)$ session bigram `3/4`-gram MTP suffix extension |
| `QWEN4_MTP_Q4K_EXPS` | Unset (`Q2_K` `gate/up` default) | Set `1` to use `Q4_K` (`432 MiB`) instead of `Q2_K` (`312 MiB`) for `blk.40` draft `gate`/`up` |
| `QWEN4_NO_NPU` | Unset | Set `1` to run purely on CPU unless `--npu` is passed |
| `QWEN4_PROFILE` | Unset | Set `1` to log per-pass `HC / GDN / QSA / MoE / head` millisecond breakdowns |

For Intel Core i5-1340P + Iris Xe (`ENABLE_XE=1`, `--xe`) benchmarks and Vulkan environment variables (`QWEN4_XE_*`), see [Sigma Iris Xe verification and options](sigma-xe.md) and the [Sigma benchmark archive](benchmarks/sigma-xe/README.md).
