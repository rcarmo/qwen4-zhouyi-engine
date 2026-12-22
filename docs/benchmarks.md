# Measured Performance & Tuning Reference

All measurements below were recorded on **CIX P1** (`8x Armv9.2 Cortex-A720` + **Arm China Zhouyi v3 NPU `/dev/aipu`**, `Qwen4-35B-A3B-Q2_K` 3-shard trunk + `mtp-Qwen4-35B-A3B-Q8_0.gguf`), **strictly after model/state/device initialization**.

---

## 1. Decode Throughput (`tok/s` & `ms/token`, Post-Prefill)

| Workload | `llama.cpp` Baseline | Initial C Baseline | Current Engine | Gain vs Initial C | Gain vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **Single-token target-only (`T=1`, no speculation)** | `7.66–8.43 tok/s` (`118.6–130.6 ms`) | `8.79–9.57 tok/s` (`104.5–113.7 ms`) | **`11.08 tok/s`** (`85.9–90.3 ms`) | **+15.8% to +26.0%** | **+31.4% to +44.6%** |
| **Short-prompt chat/summary (`MTP2 + N-Gram`)** | ~`10.3 tok/s` | `9.17–10.92 tok/s` | **`13.90–14.43 tok/s`** (`69.3–71.9 ms`) | **+32.1% to +51.6%** | **+35% to +40%** |
| **Pure prose generation (64 tok, `0` n-gram hits)** | `10.26 tok/s` | ~`11.4 tok/s` | **`15.07 tok/s`** (`66.4 ms`, `32/39` MTP2) | **+32.2%** | **+46.9%** |
| **Pure C-code generation (128 tok, quicksort)** | ~`12.5 tok/s` | ~`12.9 tok/s` | **`15.68 tok/s`** (`63.8 ms`, `chain_pmin=0.75`) | **+21.6%** (**+63.8%** vs `T=1`) | **+25.4%** (**+104.7%** vs `T=1`) |
| **Code / C-header edit (240 tok, `N-Gram 6/127 + MTP2`)** | `13.11 tok/s` | `13.30–14.03 tok/s` | **`17.69–17.80 tok/s`** (`56.2–56.5 ms`) | **+26.9% to +33.8%** (**+86.0%** vs `T=1`) | **+35.8%** (**+132.4%** vs `T=1`) |
| **Live `pi` agentic tool-loop (`2.5K–3.2K` tok context)** | — | `8.22–11.58 tok/s` *(pre-QSA/worker opt)* | **`11.23–15.44 tok/s`** (`13.57` `edit`, `13.83` `bash`) | **+19% to +30%** across 9 turns | — |

---

## 2. Uncached Prefill Throughput (`cache_n = 0`)

| Prompt Size & Mode | CPU-Only (`--no-npu`) | Initial C Baseline | Current Zhouyi NPU + CPU (`--npu`) | Speedup |
|---|---:|---:|---:|---:|
| **366 tok** (`MTP2 + N-Gram`, resident ASID0) | `27.59 tok/s` (`13.26 s`) | `22.49 tok/s` | **`37.00–37.50 tok/s`** (`9.76–9.89 s`) | **+35.9%** vs CPU (**+66.7%** vs baseline) |
| **366 tok** (`40`-layer Trunk, resident ASID0) | `28.00 tok/s` (`13.07 s`) | `22.49 tok/s` | **`48.27 tok/s`** (`7.58 s`) | **+72.4%** vs CPU (**+114.6%** vs baseline) |
| **730 tok** (`MTP2 + N-Gram` C-header prompt) | ~`26.5 tok/s` (`27.5 s`) | `22.49 tok/s` | **`38.20 tok/s`** (`19.11 s`) | **+44.2%** vs CPU (**+69.9%** vs baseline) |
| **1,292–1,359 tok** (`MTP2 + N-Gram`, cold ASID0) | `26.08 tok/s` (`49.54 s`) | `22.49 tok/s` | **`35.49 tok/s`** (`38.29 s`) | **+36.1%** vs CPU (**+57.8%** vs baseline) |
| **1,292–1,347 tok** (`MTP2 + N-Gram`, resident ASID0) | `26.08 tok/s` (`49.54 s`) | `22.49 tok/s` | **`37.58–38.42 tok/s`** (`35.01–35.84 s`) | **+47.3%** vs CPU (**+70.8%** vs baseline) |
| **1,292 tok** (`40`-layer Trunk, resident ASID0) | `26.08 tok/s` (`49.54 s`) | `22.49 tok/s` | **`47.92 tok/s`** (`26.96 s`) | **+83.7%** vs CPU (**+113.1%** vs baseline) |
| **1,489 tok** (`40`-layer Trunk, cold / resident ASID0) | `24.87 tok/s` (`59.88 s`) | `22.49 tok/s` | **`40.66 / 47.62 tok/s`** (`36.62 / 31.27 s`) | **+63.5% / +91.5%** vs CPU (**+111.7%** vs baseline) |
| **2,441 tok** (`pi` cold system + tools prompt, `MTP2`) | — | `22.49 tok/s` | **`35.21 tok/s`** (`69.32 s`, cold ASID0) | **+56.6%** vs baseline |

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
| **Zhouyi NPU 24-row Mixed `Q2_K`+`Q4_K` MoE (`hw-prefill`)** | `14.36 ms` (FP16) / `99.1 ms` CPU | **`5.98–6.26 ms` warm** | `2.3x` faster than FP16 NPU, `12–15x` faster than CPU |
| **40-layer `forward(T=1)` (`pos < 64`)** | `105.3 ms` | **`87.7 ms`** | `HC=14.9, GDN=29.0, QSA=8.1, MoE=22.6, head=13.1 ms` |
| **40-layer `forward(T=2)` (`pos < 64` / `pos = 3,000`)** | `122.5 ms` / `163.8 ms` | **`111.5 ms` / `125.4 ms`** | Register-tiled 8-head QSA cut `pos=3K` QSA `42 ms -> 17.3 ms` |
| **40-layer `forward(T=3)` (`pos < 64` / `pos = 3,000`)** | `152.1 ms` / `231.2 ms` | **`136.3 ms` / `163.3 ms`** | Single-pass `3x2` `Q8_0` & `BF16` + persistent OpenMP worker |
| **40-layer `forward(T=9)` (`pos = 3,000` n-gram verify)** | `533.6 ms` (`QSA=138.5 ms`) | **`368.6 ms`** (`QSA=62.7 ms`) | `-165 ms/step` on wide n-gram verifications |

---

## 5. Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `QWEN4_CPUSET` | Auto-detected | Optional CPU list (`"0,1,6-11"`). Defaults to `src/hw_caps.h` sysfs big/P-core auto-discovery |
| `QWEN4_CACHE_MB` | `~12.5%` host RAM | Bounded CPU expert-cache cap in MiB (`[256 MiB, 16 GiB]`) |
| `QWEN4_NPU_DENSE_MB` | `1536` | ASID0 budget in MiB for resident dense `Q8_0` (`q8f`) projections |
| `QWEN4_NPU_EXPERT_MB` | `1200` | ASID0 budget in MiB for zero-copy `Q2_K`+`Q4_K` expert bundles (`<= 720` bundles) |
| `QWEN4_NPU_DENSE_PCT` | `80` | NPU row share `%` for cooperative `attn_qkv_gate` & `attn_q` prefill |
| `QWEN4_NPU_OUT_PCT` | `75` | NPU row share `%` for cooperative `ssm_out` & `attn_output` prefill |
| `QWEN4_NPU_MAX_TILES` | `192` | Max `>=12`-row MoE tiles dispatched to `/dev/aipu` per block |
| `QWEN4_PREFILL_CHUNK` | `1344` (`256` CPU) | Unsplit prefill chunk size in tokens |
| `QWEN4_MTP_PMIN` | `0.0` | Step-0 MTP top-10 probability threshold |
| `QWEN4_MTP_CHAIN_PMIN` | `0.75` | Step-1+ MTP chaining probability threshold (`mtp_draft_max = 2`) |
| `QWEN4_NO_NPU` | Unset | Set `1` to run purely on CPU unless `--npu` is passed |
| `QWEN4_PROFILE` | Unset | Set `1` to log per-pass `HC / GDN / QSA / MoE / head` millisecond breakdowns |
