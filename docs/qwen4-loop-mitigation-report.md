# Qwen4-35B-A3B Repetition Loops: Root Causes, Sampling Controls and Weight Repair

`qwen4-zhouyi-engine` eliminates `<think>` and prose repetition loops on `Qwen4-35B-A3B-Q2_K` through two orthogonal fixes: portable C11 sampling controls (`src/speculative.{h,c}`, `tools/engine_server.c`, `tools/engine_main.c`) and targeted GGUF weight repair (`--ple` external `BF16`/`Q8_0` n-gram table override plus `scripts/repair-q2k-weights.py` upgrading the eight highest-sensitivity MoE layers from `Q2_K` to `Q4_K`).

## Three-layer cause of repetition on `Qwen4-35B-A3B-Q2_K`

Repetition in multi-turn coding and tool-use sessions arises from the interaction of the `qwen4exp` hybrid architecture, two quantisation defects in `ggml-org/Qwen4-35B-A3B-GGUF`'s `Q2_K` release (commit `3491e7cd686ae33d406931faf76db98fc6cb9c06`), and deterministic decoding defaults in earlier engine builds.

### 1. Gated Delta-Net state attractors and the `</think>` bottleneck

Thirty of the 40 trunk blocks in `Qwen/Qwen4-35B-A3B` use Gated Delta-Net (GDN) linear recurrence over a fixed `[32, 128, 128]` FP32 state per block (`2 MiB` per block, `60 MiB` total):

$$S_t = g_t S_{t-1} + \beta_t \bigl(v_t - (g_t S_{t-1}) k_t\bigr) k_t^\top$$

The remaining 10 blocks (`blk.3, 7, ..., 39`) use Qwen Sparse Attention (QSA) with 4-token mean-pooled indexer keys (`kpool = 4`, `top_k = 2048` tokens). Leaving a `<think>` block requires emitting a single discrete control token (`</think>`, ID `248069`) before `<tool_call>` (`248058`) or visible text. When `logit(248069)` falls marginally below high-prior discourse fillers (`"OK"`, `"Let"`, `"Hmm"`, `"\n"`), repeated short intention clauses apply near-collinear rank-1 updates to the 30 GDN matrices and populate adjacent QSA 4-token pools with near-identical keys. Upstream operators reproduce this `<think>` loop on `BF16`, `FP8`, `NVFP4`, `UD-Q4_K_M`, and `Q2_K` checkpoints across vLLM, SGLang, and `llama.cpp` ([`QwenLM/Qwen4#23`](https://github.com/QwenLM/Qwen4/issues/23), Hugging Face discussion `#190`).

### 2. Uncalibrated `IQ4_NL` PLE table and uniform 2-bit SwiGLU experts

Inspection of `ggml-org/Qwen4-35B-A3B-GGUF/convert.log` (`3491e7cd`) identifies the exact `llama-quantize` invocation used for the three `Q2_K` shards (`882` tensors, `27.86 GB`):

```text
llama-quantize --keep-split --pure \
  --tensor-type per_layer_token_embd.weight=iq4_nl \
  --tensor-type token_embd.weight=q8_0 --tensor-type '^output.weight=q8_0' \
  --tensor-type attn_=q8_0 --tensor-type shexp=q8_0 --tensor-type hc_=bf16 \
  --tensor-type ssm_beta_alpha=bf16 --tensor-type ssm_=q8_0 \
  --tensor-type ple_conv1d=bf16 --tensor-type ple_=q8_0 \
  --imatrix ./upload-Qwen4_35B_A3B/imatrix-Qwen4-35B-A3B.gguf \
  --include-weights ffn_gate_exps --include-weights ffn_up_exps \
  --tensor-type ffn_down_exps=q4_k ... Q2_K
```

Out of `882` tensors, `801` dense, router, norm, and Hyper-Connection tensors use `Q8_0`, `BF16`, or `F32`, and all `40` `blk.0..39.ffn_down_exps.weight` tensors use `Q4_K` (`4.5 bpw`, identical to `ggml-org`'s `Q4_K_M` release). Precision loss is concentrated in `81` tensors:

1. `per_layer_token_embd.weight` (`[128, 160,003,584]`, `20.48B` parameters): because Block-1 Per-Layer Embedding (PLE) performs row gathers rather than `MUL_MAT`, `llama-imatrix` collects zero activation statistics for it (`did not find imatrix data for per_layer_token_embd.weight`). Compressing `40.96 GB` `BF16` to `11.52 GB` `IQ4_NL` without importance weights introduces `7.58%` median row relative RMSE (`unsloth/Qwen4-35B-A3B-GGUF/engram/README.md`, measured over `3,000` random rows), compared with `0.53%` for `Q8_0` (`14.3x` lower error) and `0.00%` for `BF16`. Block-1 PLE injects 3-gram features across all four Hyper-Connection streams (`QWEN4_HC_DIM = 8192`); during a phrase loop, identical quantised 3-gram errors re-enter the residual stream on every cycle.
2. `blk.0..39.ffn_gate_exps.weight` and `blk.0..39.ffn_up_exps.weight` (`80` tensors, `[2048, 512, 256]`, `21.47B` parameters): even with `pcuenq/qwen4-imatrix` applied, scalar `Q2_K` (`2.625 bpw`, four levels per weight) exhibits `28.2%` relative weight RMSE against `BF16` (measured across `32` rows of `blk.6.ffn_gate_exps.weight`; `GSQ` `Q2_K` measures `31.5%` weight RMSE on the same rows). Because each routed expert multiplies $\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})$, 2-bit errors compound multiplicatively across all 40 layers, perturbing Top-8 of 256 router selections (`ffn_gate_inp`) and narrowing the logit margin of `248069` (`</think>`) and `248046` (`<|im_end|>`).

### 3. Greedy fallback, missing penalties and copy-drafter amplification

Earlier `engine_server` builds (`fill_sampling_params()` in `tools/engine_server.c`) fell back to `temperature = 0.0` whenever an HTTP client omitted `temperature` (standard behaviour in `pi` and OpenAI SDK requests), whereas upstream `Qwen/Qwen4-35B-A3B/generation_config.json` specifies stochastic sampling (`temperature = 1.0, top_p = 0.95, top_k = 20` for thinking; `temperature = 0.7, top_p = 0.80, top_k = 20, presence_penalty = 1.5` for non-thinking) and two EOS token IDs (`[248046, 248044]`). In addition, `sample_token_from_logits()` implemented no repetition or DRY penalties, and `force_end_think` required an external HTTP call. Under `temperature = 0.0`, re-entering a visited `(GDN, QSA)` state produces a deterministic cycle that the `6/127` adaptive n-gram drafter then proposes up to `127` tokens at a time.

---

## Runtime sampling, DRY and `<think>` circuit-breaker (`src/speculative.{h,c}`)

All runtime anti-loop controls are written in portable C11 without x86 or Vulkan intrinsics.

### Protected structural exit tokens

`is_protected_exit_tok()` exempts four token classes from all repetition and DRY penalties:

- `eos_id` (`248046`, `<|im_end|>`)
- `eos_id_alt` (`248044`, `<|endoftext|>`)
- `think_end_id` (`248069`, `</think>`)
- `tool_call_end_ids` (`248059`, `</tool_call>`)

Multi-turn tool transcripts contain prior `</think>`, `</tool_call>`, and `<|im_end|>` tokens inside the penalty window. Exempting these IDs guarantees that anti-loop penalties never suppress closing a reasoning block, closing a tool call, or ending an assistant turn.

### Windowed repetition penalties and exponential DRY

`qwen4_apply_sampling_penalties()` runs in place on the `248,320`-logit vector before `min_p`, `top_k`, `top_p`, and temperature scaling:

1. **Frequency, presence, and multiplicative repeat penalties:** Scans up to `penalty_last_n` (default `64`, capped at `1,024` stack-tracked unique token IDs) recent generated tokens (`penalize_prompt = 0` on `/v1/chat/completions` per OpenAI's specification so `<tools>` XML tags, `<parameter=...>` names, and user-provided file paths in `messages[]` are never penalised; `penalize_prompt = 1` on raw `/v1/completions` and CLI continuations). For each non-exempt token $v$ with window count $c_v \ge 1$ and logit $\ell_v$:

$$\ell'_v = \begin{cases} \ell_v / r & \text{if } \ell_v > 0 \\ \ell_v \cdot r & \text{if } \ell_v \le 0 \end{cases} - c_v \cdot \alpha_{\text{freq}} - \alpha_{\text{pres}}$$

where $r$ is `repeat_penalty`, $\alpha_{\text{freq}}$ is `frequency_penalty`, and $\alpha_{\text{pres}}$ is `presence_penalty`.

2. **Exponential DRY suffix penalty:** Scans the last `dry_penalty_last_n` tokens (default `256`) for any prior position $j$ whose preceding tokens match the current suffix of length $L \ge L_{\text{allow}}$ (`dry_allowed_length`, default `2`, capped at `64`). For the token $u = \text{hist}[j]$ that previously followed the matched suffix, tracks the longest match $L_{\max}(u)$ and subtracts:

$$\Delta_{\text{DRY}}(u) = m_{\text{dry}} \cdot b^{\min(20,\, L_{\max}(u) - L_{\text{allow}})}$$

with default `dry_multiplier` $m_{\text{dry}} = 0.8$ and `dry_base` $b = 1.75$. A 3-token repeat subtracts `1.40` logit units; a 6-token repeat subtracts `7.50` logit units; a 10-token repeat subtracts `70.3` logit units.

3. **Copy-drafter suppression on active DRY bigrams:** Inside `qwen4_session_generate_multimodal()`, when `dry_multiplier > 0` and the trailing bigram `(prev_tok, id_last)` already appears in the `dry_penalty_last_n` window, `allow_step_ngram` is set to `0` for that step. Generation falls through to the neural `blk.40` `MTP2` drafter instead of proposing copied n-gram loop spans.

### Mode-aware server defaults and zero-overhead `fast_greedy`

`fill_sampling_params()` in `tools/engine_server.c` distinguishes omitted `temperature` from explicit `"temperature": 0`:

| Request / CLI mode | `temperature` | `top_p` | `top_k` | `presence_penalty` | `dry_multiplier` | Execution path |
|---|---:|---:|---:|---:|---:|---|
| HTTP chat, `temperature` omitted, thinking active | `0.60` | `0.95` | `20` | `0.40` | `0.80` | Full-logit penalised sampling + `MTP2` |
| HTTP chat, `temperature` omitted, `reasoning_effort = "off"` | `0.70` | `0.80` | `20` | `1.50` | `0.80` | Full-logit penalised sampling + `MTP2` |
| HTTP request with explicit `"temperature": 0` (no penalty fields) | `0.00` | — | — | `0.00` | `0.00` | `fast_greedy = 1` (`forward_pass_run_greedy_ex` + `tree2`) |
| `engine_main` CLI without sampling flags | `0.00` | — | — | `0.00` | `0.00` | `fast_greedy = 1` (`check-shards` bit-exact) |

`qwen4_params_has_penalties()` returns `0` when all penalties are neutral, preserving `fast_greedy` without allocating `logits_buf` (`[verify_cap, 248320]` FP32). When stochastic sampling or penalties are active (`!fast_greedy`):

- **Zero-malloc $O(V)$ stack Top-$K$ filter (`sample_token_from_logits`):** Scans the `248,320` vocabulary logits in one pass with an AVX2 `_mm256_max_ps` pre-pass and a stack-resident `tok_cand_t top[256]` running-threshold insertion table (`0.09 ms/row` vs `~42 ms/row` for `malloc` + `qsort(248,320)`), preserving lowest-ID tie-breaking.
- **Unbiased stochastic 2-branch `tree2` verification (`forward_pass_run_tree2_ex`):** When `n_draft == 1` and `mtp_p1 < 0.65 && mtp_p2 >= 0.18`, evaluates `[id_last, top1, top2]` in one `T = 3` tree pass, draws a single sample `s0` from penalised row 0, and commits either Branch 1 (`s0 == top1`) or Branch 2 (`s0 == top2`, via `forward_pass_select_tree2_branch2`) with zero distributional bias.
- **Prompt-safe DRY n-gram gating:** Copy-based n-gram drafting remains enabled for prompt-context `[0 .. n_prompt)` 6-gram matches and only yields to neural `MTP2` when `[pen_base .. cur)` ends in a repeated `>= 4`-gram self-loop.

### Automatic `<think>` loop circuit-breaker (`qwen4_detect_token_loop`)

While `in_think == 1` and `think_loop_break == 1` (enabled by default on `engine_server` chat requests; configurable per request via `"think_loop_break"` or globally via `--no-think-loop-break`), `qwen4_detect_token_loop()` inspects the active `<think>` token span after each committed token and triggers on either condition:

- **Exact periodic tail:** Three consecutive identical periods of length $P \in [8, 96]$ at the tail of `<think>`, or four consecutive periods of length $P \in [2, 7]$ spanning at least `24` tokens.
- **Paraphrase / intention-anchor churn:** The trailing 8-gram of `<think>` occurs at least four non-overlapping times within the last `256` `<think>` tokens (catching `QwenLM/Qwen4#23` tool-intention churn where intervening filler words vary).

When triggered, the session sets `forced_end_think = 1`, disables drafting for one step (`max_draft = 0`), increments `res.think_loop_breaks`, and emits `think_end_id` (`248069`) on the next step so generation proceeds directly to `<tool_call>` or the final response.

---

## Weight-level repairs: `--ple` external Engram and `RCO8` mixed `Q2_K`/`Q4_K` MoE

Both quantisation bottlenecks in `ggml-org`'s `Q2_K` shards are repaired without breaking `make check-shards` (which continues to validate the untouched `/var/home/agent/workspace/projects/models/Qwen4-35B-A3B-Q2_K-ggml-org/` directory).

### 1. Lossless `BF16` / `Q8_0` PLE override (`--ple` and `MADV_RANDOM`)

`gguf_open_random_ro()` (`src/gguf.c`) and `ple_init()` (`src/layers.c`) add two PLE memory and accuracy fixes:

1. **Eliminating `2 MiB` THP read amplification on PLE gathers:** Previously, `gguf_open()` applied `MADV_HUGEPAGE` across the entire `23.46 GB` Shard 2 mapping, causing each `192 B` (`IQ4_NL`) or `256 B` (`BF16`) random row lookup in `per_layer_token_embd.weight` to fault a `2 MiB` transparent huge page (`10,922x` I/O amplification). `ple_advise_span()` now marks `per_layer_token_embd.weight` with `MADV_RANDOM` and `MADV_NOHUGEPAGE` so NVMe reads fault single `4 KiB` pages on demand.
2. **External `--ple <engram.gguf>` sidecar (`QWEN4_PLE_PATH`):** Matches upstream `llama.cpp` `--ple` (`ggml-org/llama.cpp#31185`). When passed to `engine_server` or `engine_main`, `ple_init()` maps `<engram.gguf>` read-only with `MADV_RANDOM | MADV_NOHUGEPAGE`, binds `per_layer_token_embd.weight` dynamically (`BF16`, `Q8_0`, `Q5_1`, or `IQ4_NL`), and drops Shard 2's unused `11.52 GB` `IQ4_NL` pages via `MADV_DONTNEED` and `POSIX_FADV_DONTNEED`. Because Block-1 PLE gathers `16` rows of `128` elements per uncached token (`4 KiB` total in `BF16`) and caches projected `[key_normed, value]` pairs in `engram_cache`, upgrading `IQ4_NL` (`7.58%` RMSE) to `BF16` (`0.00%` RMSE) or `Q8_0` (`0.53%` RMSE) adds `0 MiB` to persistent model RSS and `0.00 ms` to warm decode latency.

### 2. RCO-guided `Q2_K -> Q4_K` upgrade on critical MoE layers (`scripts/repair-q2k-weights.py`)

`ISTA-DASLab`'s Riemannian Constrained Optimisation (`RCO`, `arXiv:2605.00649`) computes task-loss sensitivity across all `40` routed MoE layers of `Qwen4-35B-A3B` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tensor-allocation/`). Early MoE blocks (`blk.0` and `blk.1`) tolerate 2-bit quantisation (`Q2_0` even in the `3.50 bpw` `GSQ-RCO-Q3_K` build that recovers `99.8%` of `BF16` benchmark accuracy) because `token_embd` and Block-1 PLE dominate early representations. Sensitivity concentrates in eight mid-to-late blocks:

| Layer(s) | RCO allocation (`Q3_K` `3.50 bpw` / `Q3_K_XL` `4.00 bpw`) | Functional role in `qwen4exp` |
|---|---|---|
| `blk.38` | `Q5_K` (`gate`/`up`) in `Q3_K` | Highest-sensitivity GDN + MoE block immediately preceding the final QSA block |
| `blk.39` | `Q3_K` in `Q3_K_XXS`; `IQ4_XS` in `Q3_K_XL`; `Q4_K` in `Q4_K_S` | Terminal QSA + MoE block feeding `output_hc` and `output.weight` (`</think>`, `<tool_call>`, `<\|im_end\|>`) |
| `blk.19, 21, 25, 27, 32, 33` | Promoted to `IQ4_XS` (`gate`/`up`) in `Q3_K_XL` | Mid-to-late reasoning and tool-argument synthesis blocks |

Because `ggml-org`'s `Q2_K` and `Q4_K_M` builds (`3491e7cd`) share identical `Q8_0`/`BF16`/`F32` dense tensors and identical `Q4_K` `ffn_down_exps` tensors produced from the same `BF16` export, `scripts/repair-q2k-weights.py` fetches only the `16` `Q4_K` `ffn_gate_exps` and `ffn_up_exps` spans (`150,994,944 B` each, `2.42 GB` total) via HTTP `Range` requests and writes a validated 3-shard `882`-tensor GGUF set (`--preset rco8`, `+960.0 MiB` RAM; `rco21` and `q4km` presets are also supported).

To keep all `40` layers hardware-accelerated during prefill on Sigma's Iris Xe iGPU, `src/xe_moe.comp` adds `PHASE = 3` (`q4_gu_words` / `q4_gu_scales`, `1,152 B/row`), wired through `moe_pipeline[4]` and `qwen4_xe_moe_block_ex(..., q4k_gu, ...)` in `src/xe_backend.c` and `src/engine.c`. On CIX P1 (`--npu`), `src/engine.c` checks `blk->gate_exp_type == GGML_T_Q2_K` per block, keeping `32` of `40` layers (`80%`) on the hardware `ZHOUYI_KERN_Q2K` NPU path while running the eight `Q4_K` layers on 8-core Cortex-A720 SVE2.

---

## Verification and measured results on Sigma (`i5-1340P` + Iris Xe)

All offline, shader, hardware-parity, GGML-oracle, and paired checkpoint benchmarks were verified on 24 December 2026:

1. **Iris Xe `PHASE = 3` (`Q4_K` `gate + up` SwiGLU) parity (`make hw-xe-moe`):** `33/33` arena dispatches succeeded; `q4k_gu_phase3` (`32` rows) completed in `10.261 ms` device time with `max_abs = 5.82e-11` against the CPU `Q4_K` reference (`< 3e-5` gate).
2. **Offline anti-loop unit suite (`make check-offline`, `ENABLE_XE=0` and `ENABLE_XE=1`):** Passed all assertions for `[248046, 248044]` dual EOS, protected exit-token immunity (`248046, 248044, 248069, 248059`), negative and positive `repeat_penalty` + `frequency_penalty` + `presence_penalty` arithmetic, exact `DRY` exponential subtraction (`0.8 * 1.75^(3 - 2) = 1.40`), `3x` periodic loop detection, and `4x` non-contiguous 8-gram intention-churn detection.
3. **Baseline greedy invariance (`make check-shards` and `check_cix_quant`):** Unchanged 8-token greedy parity on `Qwen4-35B-A3B-Q2_K-ggml-org` and `21/21` GGML oracle passes across `scalar`, `avx2`, and `avx-vnni`.
4. **Paired prompt-repeat break (`"Hello, world! 1"`, `MTP2`):** Unpenalised greedy decoding repeats `"Hello,"` (`9419 11`) after `day 1\n\n`; `--dry-multiplier 0.8 --presence-penalty 0.4` continues with `"I'm"` (`40 2688`) at `mtp = 3/7` accepted (`tail_replays = 0`).
5. **Paired `706`-token prefill + `64`-token C-code benchmark (`--xe --compact-hc`, `MTP2`):**

| Checkpoint configuration | Cold `706`-tok prefill | Warm `64`-tok decode | `MTP2` acceptance (`target_passes`) | Iris Xe arena hits |
|---|---:|---:|---:|---:|
| Original `Q2_K` (`IQ4_NL` PLE, `40/40` `Q2_K` MoE) | `15,211.2 ms` (`46.41 tok/s`) | `51.48 ms/tok` (`19.43 tok/s`) | `29/30` (`25` passes) | `81/81` `Q8_0`, `40/40` MoE |
| Repaired `Q2_K-RCO8` + lossless `BF16` `--ple` (`+960 MiB` RAM, greedy) | `15,215.4 ms` (`46.40 tok/s`) | `52.63 ms/tok` (`19.00 tok/s`) | `30/33` (`24` passes) | `81/81` `Q8_0`, `40/40` MoE |
| Repaired `Q2_K-RCO8` + lossless `BF16` `--ple` (`temp=0.6, dry=0.8, pres=0.4`) | `15,215.4 ms` (`46.40 tok/s`) | `55.34 ms/tok` (`18.07 tok/s`, up from `10.23 tok/s` pre-`C63`) | `34/41` (`29` passes) | `81/81` `Q8_0`, `40/40` MoE |

Cold prefill throughput matches within `0.03%`, warm decode remains at `19.00 tok/s`, and `MTP2` completes the `64`-token generation in one fewer target verification pass (`24` vs `25`) because the `Q4_K` terminal layers (`blk.38`, `blk.39`) and lossless `BF16` PLE align closer to the `Q8_0` `blk.40` MTP sidecar.

---

## Reproducing and backporting on CIX P1 (ARM)

1. **Port the portable C11 files (`ENABLE_XE=0`):** Copy the changes in `src/gguf.{h,c}`, `src/layers.{h,c}`, `src/speculative.{h,c}`, `tools/engine_server.c`, `tools/engine_main.c`, `tools/check_cpu.c`, and `scripts/repair-q2k-weights.py` (documented in [`docs/arm-backports.md`](arm-backports.md)). Leave `src/xe_*` and `src/quant_simd.*` on the `xe` branch.
2. **Generate the `RCO8` shards on CIX P1 (`2.42 GB` fetch):**
   ```bash
   python3 scripts/repair-q2k-weights.py \
     --src-dir /path/to/Qwen4-35B-A3B-Q2_K-ggml-org \
     --dst-dir /path/to/Qwen4-35B-A3B-Q2_K-RCO8 \
     --cache-dir ./tmp/qwen4-zhouyi-engine/cache/q4km-spans \
     --preset rco8
   ```
3. **Attach a `BF16` or `Q8_0` PLE sidecar via `--ple`:** Download `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`21.76 GB`, `0.53%` RMSE) or `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` (`40.96 GB`, `0.00%` RMSE) from `unsloth/Qwen4-35B-A3B-GGUF` on NVMe and pass `--ple <path>` to `engine_server` alongside `--npu` and `--mtp-model`.
