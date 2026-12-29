# Prefix Caching, CoW State Arenas & Speculative Decoding

This document covers the Copy-on-Write (CoW) recurrent state arena, multi-offset in-pass checkpoint export (`vllm#75424`), reasoning-aware eviction (`vllm#75697`), Ranked Adaptive N-Gram + `MTP2` speculation, and the `DFlash2` roofline comparison.

---

## 1. Refcounted 2 MiB Copy-on-Write (CoW) Recurrent Slabs (`src/layers.{h,c}`)

Each of Qwen4's 30 Gated Delta-Net blocks maintains a `[32, 128, 128]` FP32 recurrent state (`2 MiB` per block, `60 MiB` across all 30 blocks).
- Instead of copying `60 MiB` on every speculative verification step or prefix checkpoint, `qwen4_recurrent_state` manages a pool of lazily allocated 2 MiB slabs (`slabs[40]`, `refcnt[40]`).
- Saving a checkpoint (`ssm_cow_snap_retain`) or restoring a checkpoint (`ssm_cow_restore_from_snap`) is an **$O(1)$ integer refcount update (`0 B` `memcpy`, `~2 us`)**.
- During `ssm_run_multi_ex()`, short decode/verify batches (`seq_len < 32`) update the slab in-place in L1 registers (`gdn_scale_dot_cow_128` when `refcnt > 1`), while prefill (`seq_len >= 32`) factors **`BT = 64` WY chunks** into L1-resident `4x4` NEON `S_prev * {K,Q}^T` GEMMs + triangular `L`/`M` solves + rank-64 state updates (`-23.6%` GDN prefill time, `< 1e-5` FP32 state parity).

---

## 2. Multi-Offset In-Pass Export & Non-Destructive Branched KV (`vllm#75424`)

Adapted from [`vllm-project/vllm#75424`](https://github.com/vllm-project/vllm/pull/75424):
1. **Unsplit Multi-Offset In-Pass Checkpoint Export:**
   - Splitting prefill into small chunks to capture intermediate checkpoints starves the Zhouyi NPU's `336`-row dense and `24`-row MoE kernels.
   - Instead, `qwen4_session_generate()` runs wide unsplit `1,344`-token NPU chunks and passes ascending intra-chunk offsets `snap_indices[]` into `forward_pass_run_{greedy_}multi_ex()` (`ple_run_multi_ex()` + `ssm_run_multi_ex()`), exporting in **one pass**:
     - Every `256`-token full-block boundary (`QWEN4_CHECKPOINT_STRIDE`),
     - A `64`-token prefix-match-unit fallback (`(n_prompt - 16) & ~63`, `QWEN4_PREFIX_MATCH_UNIT`) strictly before trailing prompt/template edits, and
     - In compact mode, the final `n_prompt` state, including the last four-stream hidden row. On an exact hit, restore the recurrent and KV state and rescore that row with the output head before applying request-specific penalties or sampling. This avoids running the final prompt row through a different batch shape. Only in-pass snapshots marked `has_head_streams` qualify. Noncompact mode and `QWEN4_NO_HEAD_REPLAY=1` retain the `n_prompt - 1` state and evaluate one token.
2. **Lazy Divergent-Tail QSA + MTP KV Preservation (`A -> Sibling B -> Replay A -> Replay B`):**
   - While a checkpoint `C` lies on the active live KV trunk (`in_live_kv == 1`), it stores **`0 B`** of QSA/MTP KV.
   - When a sibling request `B` branches at `cut_pos < C->pos`, `session_preserve_divergent_kv_above()` lazily packs **only** `C`'s divergent suffix `[cut_pos & ~3 .. C->pos)` (**`~28.9 KiB/token`** with IEEE `FP16` `st->k`/`st->v` across 10 trunk + 1 MTP QSA layers) into `C->kv_tail_blob` instead of invalidating `C`.
   - On a 1,359-token `AGENTS.md` Q&A test (`A -> Sibling B -> Replay A -> Replay B`):
     - Sibling `B` hits `cached_tokens = 1,280` (**`3.40 s` vs `38.29 s` = `11.3x` faster TTFT**),
     - Replay `A` hits `cached_tokens = 1,358` (**`152.4 ms` = `251x` faster TTFT**; `A`'s fine state survived `B`),
     - Replay `B` hits `cached_tokens = 1,361` (**`127.2 ms` = `301x` faster TTFT**), with **100% bit-exact greedy token parity** verified in `make check-shards` under ASan+UBSan.

---

## Cross-turn reuse on Sigma

The server has one live history and 24 checkpoint slots. A 1,024-token Xe chunk can export four 256-token boundaries in one pass. Each offset reserves a separate slot until the pass publishes its state. The eviction policy skips reservations, even in a full pool. A common token prefix alone cannot restore the GDN recurrence. An edit before the oldest matching checkpoint can still require a full prefill.

The Web UI sends `n_predict: 0` to prefill a completed conversation. After a chat reply, a matching probe can extend the live prefix or report an existing hit. A probe that changes the prefix or visual identity receives HTTP 409 (`cache_conflict`). The UI skips the probe. An explicit `max_tokens: 0` request or normal generation can still change branches.

If a client disconnects during a chunk, the engine discards unfinished snapshots and restores QSA, GDN and PLE state at the last completed boundary. MTP advances only after the trunk completes the chunk. A late write failure on the old stream cannot cancel the next request.

Run `bash scripts/project-env.sh make check-offline` for the saturation, cancelled append, tool replay and probe tests. For a live check, compare `timings.cache_n` (reused) with `timings.prompt_n` (evaluated). `/slots` reports completed state, not the next request's prefix match. A restart loses the in-memory cache.

---

## 3. Reasoning-Aware Eviction & Tool-Loop Lineage (`vllm#75697`)

Adapted from [`vllm-project/vllm#75697`](https://github.com/vllm-project/vllm/pull/75697):
- Chat templates with `preserve_thinking: false` (including Pi's `zhouyi-qwen4` provider config) retain `<think>...</think>` *within* an active tool loop (`i > last_user_idx`), then **strip** all prior `<think>...</think>` blocks when the next `user` turn arrives.
- Pure LRU eviction ages out the tool loop's initial prompt state during multi-step reasoning/tool calls while keeping final-answer `<think>` output states that can never be matched again.
- `qwen4_session` tracks continuation lineage (`lineage_base_slot`, `lineage_prev_out_slot`, `lineage_full_tokens`) and inspects the last 8 generated tokens (`_TOOL_CALL_END_WINDOW = 8`) for `</tool_call>`:
  - **`ALWAYS` / `AUTO`:** refreshes the request's prompt state at finish (`priority = 1`) and keeps output state in normal LRU (`priority = 1`).
  - **`NEVER`:** refreshes prompt state (`priority = 1`) and deprioritizes output state (`priority = 0`, evicted first).
  - **`WITHIN_TOOL_LOOP` (auto-selected when `preserve_thinking: false`):** pins & refreshes `lineage_base_slot` (`priority = 2`); on a tool call, keeps the tool-call output state in normal LRU (`priority = 1`) for the upcoming `role: "tool"` turn; on a final answer, deprioritizes (`priority = 0`) intermediate prompt, prior tool-call output, and final-answer output states so the next user message resumes directly from `lineage_base_slot` (**`13.4x` faster Turn-2 TTFT** on 1.4K-token Q&A).

---

## 4. Speculative Decoding: Ranked Adaptive N-Gram + `MTP2` vs `DFlash2`

1. **Incremental $O(1)$ Bigram Index + Ranked Adaptive N-Gram (`size_n = 6, size_m = 127`):**
   - Maintains a `4,096`-bucket incremental bigram hash table (`ngram_head` + `ngram_prev`) across the full `128K` session context, scanning up to 16 recent suffix matches in $O(1)$ per step, ranking candidates by longest backwards context match (up to 128 tokens), and adapting width across `{8, 12, 31, 63, 127}` based on measured verify throughput (`<50%` accept yields one round to MTP).
2. **2-Bit Rescored `MTP2` (`blk.40` `Q2_K`/`Q4_K` + `output_q2h`), Neural-Anchored Suffix Extension, Fused `T = 2` Draft & 2-Branch `tree2` Verify:**
   - Shares trunk `token_embd.weight` and `output.weight` pages (`-1.08 GiB` RAM) and requantises `blk.40`'s 256 `Q8_0` routed experts (`855 MiB`) at load into `Q2_K` `gate`/`up` + `Q4_K` `down` (`312 MiB` total, releasing `855 MiB` `Q8_0` GGUF pages via `MADV_DONTNEED` for **`-543 MiB` RSS**; set `QWEN4_MTP_Q4K_EXPS=1` for `432 MiB` all-`Q4_K` or `QWEN4_MTP_KEEP_Q8_EXPS=1` for raw `Q8_0`).
   - `q2h_pack_from_q8_0()` compresses the `540 MiB` Q8_0 head into a `151.5 MiB` coarse head. Each worker rescores up to 32 local candidates against Q8_0; the merged shortlist is not a full-vocabulary scan. The unpenalised `matmul_q2h_rescore_q8_0_top2()` normalises over up to ten rescored candidates. Its confidence is not a calibrated full-vocabulary probability. `QWEN4_MTP_PMIN` defaults to `0.15`; `QWEN4_MTP_FULL_Q8_HEAD=1` also disables the compact trunk head. The trunk now scans the full Q8 head by default for prefill, replay and verification. `QWEN4_TRUNK_Q2H=1` opts into the approximate trunk experiment under compact HC; `QWEN4_TRUNK_FULL_Q8_HEAD=1` overrides it. Neither linear nor tree verification selectively rescores a proposed token.
   - **Fused `T = 2` Deferred Catchup + Draft (`has_deferred_tok`):** On `accepted == 1`, `qwen4_mtp_catchup()` defers the single committed token and fuses `[deferred_tok, id_last]` into one `T = 2` `eh_proj + hc_attn + KV` pass on the next `qwen4_mtp_draft_top2()` call, running `hc_ffn`, `MoE`, and `q2h` only on row 1.
   - **Neural-Anchored `3/4`-Gram Suffix Extension (`session_mtp_extend_draft`):** When only `mtp_tok0` was drafted (the default `QWEN4_MTP_CHAIN_PMIN` is `0.96`) and extension is eligible, looks up `[t_{-2}, t_{-1}, id_last, mtp_tok0]` (`4`-gram) or unanimous (`>= 2` hits, `0` conflicts) `[t_{-1}, id_last, mtp_tok0]` (`3`-gram) in the session bigram index to append `1..3` continuation tokens at `0.000 ms` extra `blk.40` cost (disable via `QWEN4_NO_MTP_EXTEND=1`).
   - **Bit-Exact 2-Branch MTP1 Tree Verification (`forward_pass_run_tree2_greedy`):** On greedy pure-prose steps where no suffix extension matched and `p_top1 < 0.55 && p_top2 >= 0.25`, evaluates `[id_last, top1, top2]` in a single `T = 3` trunk pass with `top1` and `top2` sharing RoPE position `pos + 1` (`ple_run_tree2_ex`, `ssm_run_tree2_ex`, `attention_run_tree2`). If `top1` matches, live state is already at `post_t1` (`0.000 ms`); if `top2` rescues a `top1` miss, `forward_pass_select_tree2_branch2()` commits `top2`'s cached KV/GDN/PLE state without re-running matmuls (disable via `QWEN4_DISABLE_MTP_TREE2=1`).
   - Linear partial accepts use matmul-free `forward_pass_fast_forward_accepted()` (`tail_replays = 0`).

### CIX verification widths and DFlash2

For a linear draft, **T = 1 anchor + number of proposals**. The first adaptive n-gram width of 8 therefore means T=9, not T=8. On this Arm build `attention_cpu_range` switches to wide scheduling at T=8. The opt-in approximate trunk uses Q2H only up to eight rows; T=9 falls back to the full head. Also, the opt-in Mali sparse split can start at T=8 after the sparse boundary. See [I12](../plan.md#i12--cix-p1-review-and-next-experiments) for the controls needed to separate these effects.

[RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is **not implemented in this engine**. Its five GQA/conv layers use target taps `[19, 23, 27, 31, 35]`. A full block is one anchor and seven proposals. The local Q8_0 GGUF is 431,124,576 bytes; file size is not a measurement of per-step traffic.

- **Historical estimate:** the old `~292 ms` T=8 verifier and `9.7–15.0 tok/s` projection used earlier CPU timings and acceptance from a GB300/NVFP4 target. They are not current measurements. Verification cost depends on how many distinct experts each additional row activates.
- **Different runtime and target:** `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-dflash2-20261208/README.md` reports 12.83–13.04 tok/s with one DFlash2 proposal versus 12.99–14.15 for MTP on **UD-IQ4_XS**. That fork used the next layer’s gated attention read. It does not execute this engine’s kernels.
- **Decision:** retain MTP2 + ranked n-gram. To evaluate DFlash2 on Q2_K, measure accepted output tokens per verification and total time including capture, drafting, verification and state recovery. Compare prompt processing separately: MTP can use the terminal block’s KV-only shortcut.

---

## 5. Anti-Loop Sampling, Exponential DRY & `<think>` Circuit-Breaker (`src/speculative.{h,c}`)

`Qwen4-35B-A3B` combines 30 fixed-state Gated Delta-Net recurrent layers with 4-token key-pooled QSA (`QwenLM/Qwen4#23`). On the `ggml-org` `Q2_K` build (uniform 2-bit `ffn_gate_exps`/`ffn_up_exps` and uncalibrated `IQ4_NL` PLE), unpenalised greedy decoding or short repeated `<think>` intentions (`"Let me write the tool call."`, `"OK. Here goes."`) can lock into periodic cycles or suppress `</think>` (`248069`).

`qwen4_session_generate_multimodal()` and `engine_server` prevent and break repetition loops with zero impact on `check-shards` greedy parity:

1. **Dual EOS Termination (`[248046, 248044]`):** Matches upstream `generation_config.json` by stopping immediately on either `<|im_end|>` (`248046`) or `<|endoftext|>` (`248044`).
2. **Protected Structural Exit Tokens (`is_protected_exit_tok`):** `eos_id`, `eos_id_alt`, `</think>` (`248069`), and `</tool_call>` (`248059`) are exempt from `repeat_penalty`, `frequency_penalty`, `presence_penalty`, and `DRY` so multi-turn histories containing previous `</think>` or `</tool_call>` tags never penalise terminating the active thought or tool block.
3. **OpenAI / `llama.cpp` Window Penalties + Exponential DRY (`qwen4_apply_sampling_penalties`):**
   - Applies `repeat_penalty` (`v <= 0 ? v * rep : v / rep`), `frequency_penalty`, and `presence_penalty` over `penalty_last_n` (server default `256`, library `64`).
   - Scans `dry_penalty_last_n` (default `2048`) for trailing suffix matches of length `L >= dry_allowed_length` (default `2`) and subtracts `dry_multiplier * dry_base^(L - allowed)` (`dry_base = 1.75`) from any token that previously extended that suffix.
   - When `dry_multiplier > 0` and the trailing bigram already repeats in `dry_penalty_last_n`, suppresses copy-based N-Gram drafting for that step so neural `MTP2` proposes non-repeating continuations instead of copying up to 127 loop tokens.
4. **Mode-Aware Server Defaults vs Explicit `temperature: 0` (`fill_sampling_params`):**
   - Omitted temperature/top-p defaults to 0.6/0.95 when thinking and 0.7/0.80 otherwise. Top-k defaults to 20. Repeat defaults to 1; frequency, presence and DRY default to zero. See [generation integrity](pi-provider.md#6-generation-integrity) for controls, code and assistant boundaries and the independent loop guards.
   - Explicit `"temperature": 0` without penalty parameters keeps `fast_greedy = 1` (`forward_pass_run_greedy_ex` + `tree2`) with zero logit-buffer overhead.

### Chat loop detection and token limits

- Omitted or negative completion limits use the remaining context. Reasoning has no separate default budget. Explicit limits count accepted drafts. `thinking_budget_tokens: 0` closes reasoning immediately. Zero completion tokens request prefill only.
- The guard checks generated tokens, not the prompt. It looks for consecutive identical cycles (up to 2,048 tokens per cycle, at least 24 tokens of evidence) or three disjoint, ordered 96-token passages with at most four edits per comparison. It searches the previous 16,384 tokens for near repeats. A repeated heading alone is insufficient. Repeated boilerplate can still trigger the guard.
- Reasoning loops force `</think>`. For sampled chat without tools or a response format, the first exact output cycle gets one target-only step excluding the repeated continuation. A persistent cycle stops generation. Greedy, tool and structured requests stop instead of substituting a token. The server reports `loop_detection` alongside usage. A loop stop is not a clean EOS for parsing unfinished tools. Use `think_loop_break: false` or `output_loop_break: false` for deliberate repetition.
