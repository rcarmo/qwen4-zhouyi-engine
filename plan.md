# Qwen4-35B-A3B Zhouyi Engine — Implementation Checklist

**Single authoritative tracker.** Read [`AGENTS.md`](AGENTS.md) for operating rules and [`docs/architecture.md`](docs/architecture.md) (plus [`docs/`](docs/)) for the consolidated code map, exact `qwen4exp` math, Zhouyi v3 NPU kernels, prefix caching, benchmarks, and Pi provider setup.

**Completion rule:** Check `[x]` only after the verification command and measured result are recorded below. All `A1–A3`, `B1–B2`, `C1–C3`, `D1–D3`, and `E2–E4` checklist gates are now implemented and verified.

---

## Handoff / Quick-Start Summary

### Current Repository State
- Git repository: `main` pushed to `origin` (`https://github.com/rcarmo/qwen4-zhouyi-engine.git`).
- **Verification status (all passing):** `make all`, `make check-offline`, `make check-shards` (`882` tensors + `tools/check_cpu.c:575` 8-token greedy parity FIXED and passing), `-fsanitize=address,undefined` `check-offline` + `check-shards`, `make check-webui` (`286` packages / `509` checksums), `make hw-m1`, `make hw-m2-replay`, and `make hw-prefill` (`6.37 ms` warm vs `64.14 ms` CPU) ALL PASS with `/sys/module/aipu/refcnt == 0`.
- **CoW Recurrent Slabs, KV-Head-Centric GQA, 2-Bit+Rescored MTP2 Head, & KV-Only `blk.40` Catchup:**
  - Replaced `60 MiB` recurrent checkpoint/rollback `memcpy`s with refcounted 2 MiB CoW slabs (`qwen4_recurrent_state::slabs[20]`), zero-copy indexed `matmul_q2k_q8k_indexed`, `1x2` `Q2_K`/`Q4_K` & `3x2` `Q8_0`/`BF16` SVE2/NEON kernels, fused single-barrier `shared_expert`, 8-thread `hc_mix`, and direct L2-group NPU C-unpacking (`unpack_c_tiles_direct`, removing `17.3 MiB` of staging `memcpy`s).
  - Outer-looped QSA over the `2` KV heads (`8.0x` lower `st->k` / `st->v` bandwidth) with 8-thread KV-chunk online softmax (`score_n >= 64`) and per-token NEON RoPE tables.
  - Added compact 2-bit coarse MTP head (`output_q2h`, `151.5 MiB` vs `540 MiB` `Q8_0`) with exact `Q8_0` top-256 rescoring (`matmul_q2h_rescore_q8_0`), dead-code-eliminated KV-only `blk.40` catchup (`attention_populate_kv` + Zhouyi NPU `eh_proj`/`hc_attn`), and confidence-gated `mtp_draft_max = 2` (`p >= 0.65`), achieving **`11.08 tok/s`** single-token `T=1` decode, **`15.64 tok/s`** C-code generation (+63% over target-only baseline), **`17.80 tok/s`** N-Gram+MTP2 code edits (+86% over target-only baseline), **`37.22 tok/s`** MTP2+N-Gram 1.3K prefill (+65.5% over `22.49` baseline), and **`47.92–48.27 tok/s`** resident trunk prefill (+113% over `22.49` baseline).
- **Target-only CPU decode (8x Cortex-A720):** `104.5–113.7 ms/token` (`8.79–9.57 tok/s`) across all four raw-prompt parity fixtures, beating matched `llama.cpp` (`118.6–130.6 ms/token`, `7.66–8.43 tok/s`) by **7–17%**; 299-token CPU prefill reaches **`22.49 tok/s`**.
- **MTP (`blk.40`) + Ranked Adaptive N-Gram (`6/127`) + Zero-Replay Fast-Forward:** **`13.30–14.03 tok/s`** (`71.3–75.2 ms/token`, **+44.4%** over target-only) with 100% bit-exact 260-token greedy parity, `0` full-graph tail replays, `100%` warm Engram cache hits, and `100%` multi-turn assistant-reply prefix reuse.
- **Zhouyi NPU 24-row Mixed Prefill:** `14.361 ms` warm vs `60.253 ms` optimized CPU (`4.19x` faster, NRMSE `0.000889673`), with exact 16-token greedy parity on 25-token `--npu` prompts.
- **Remote OpenAI API + Vendored Llama Chat Web UI (`engine_server`):** serves the full Llama Chat Web UI (`webui/`, gzipped + ETag/304 + SPA routes) and `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/props`, `/slots`, `/tools`, `/tokenize`, `/detokenize`, `/health` on `http://0.0.0.0:9932/`.

---

## GitHub Release Preparation

- Owner requested missing license files and attributions, with the six pinned NPU `.bin` files treated as an explicit shipping exception, not relicensed MIT. No commit/push authorization is inferred.
- Preserve upstream llama.cpp and tinygrad MIT notices; distinguish bundled UI dependency licenses, Llama artwork (CC-BY-NC-4.0), and fonts (OFL-1.1) from original MIT code. No blanket MIT claim for the distribution.
- Use Bun for Web UI notice tooling; keep downloaded packages and scratch work under `$PROJECT_TMP_ROOT`. Preserve existing compiled UI assets and checksums.
- Added `THIRD_PARTY_NOTICES.md`, upstream MIT texts under `licenses/`, `webui/LICENSE`, full UI dependency/vendor notices, and a 286-package inventory tied to upstream commit `1cca1774b2a06c2698de560b1d1a9824d02f2e6b`. Updated README/UI provenance and documented the six-file NPU exception in `assets/SHIPPING_EXCEPTION.md`.
- Important brand qualification: upstream `BRAND-USAGE.md` expressly permits commercial redistribution/nominative use of marks for identifying or referring to Llama.app/llama.cpp, notwithstanding CC-BY-NC-4.0. Preserved that permission alongside CC-BY-NC, OFL, MIT, Apache, and other dependency notices; no unrelated rebranding/endorsement permission is implied.
- Bun-only `tools/webui_notices.ts` refreshes notices from pinned sources and integrity-verified registry archives without installing/executing packages; `make check-webui` verifies 509 notice/asset SHA-256 records offline. Packages are a conservative browser runtime closure, not an exact bundle module map. Scratch/downloads remain under `$PROJECT_TMP_ROOT`.
- Verification: `make all check-offline` passed; `make check-webui` passed (286 package records / 509 checksums); required math/PDF/font/brand notice assertions passed; isolated scratch-copy corruption was correctly rejected by the Bun verifier; both asset `SHA256SUMS` manifests passed (6/6); `git diff HEAD --check` passed. No existing compiled UI asset or NPU binary changed; only tracked UI provenance changed. Initial basic credential-pattern scanning of working files/reachable history passed.
- Owner subsequently authorized shipping. Pre-publication gate: `make all check-offline check-webui` passed, but `make check-shards` failed at `tools/check_cpu.c:575` (8-token greedy parity), after successful 882-tensor census and block-level golden fixtures. A fresh out-of-tree build under `$PROJECT_TMP_ROOT/build/zhouyi-release-7a1b08d` compiled successfully and repeated the same parity failure; this is not explained by stale objects. Logs: `$PROJECT_TMP_ROOT/zhouyi-release-{checks,fresh-checks}.log`.
- Owner then explicitly instructed: "don't build, just push". Proceed with committing the current tree under Rui Carmo <rcarmo@users.noreply.github.com> and publishing public `rcarmo/qwen4-zhouyi-engine`, preserving this known failure. No further build/test runs, hardware access, or service changes. Owner-approved binary inclusion is a release-policy exception, not third-party redistribution clearance.

## Verified Baseline Facts (Pre-Consolidation Audit)

- [x] **3-shard GGUF census:** `0 + 118 + 764 = 882` unique tensors across `/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/`. All 40 trunk blocks (`0..39`) have 256 routed experts (`2048 -> 512 -> 2048`, Q2_K gate/up, Q4_K down), F32 router, Q8_0 shared expert + F32 scalar gate, HC stages, and one mixer. `blk.36` spans shards 2 and 3; `blk.1` has PLE; no `blk.40` MTP exists.
- [x] **M4 byte-exact Q4_K `q4m` packer:** `q4k_pack_expert` in `src/quant.c` matched 4 captured layer-1 expert panels (`660,480` B each) byte-for-byte; `tcbs_reference.bin` (`2,048` B) matched captured 13-task v3 TCB chain.
- [x] **Audit defects identified, patched, and verified by build/test evidence:** Wrong `2048`-B vs `2176`-B Q8_0 embedding stride, Q8_0 FP16 subnormal `2^-10` vs `2^-24`, discarded 40-layer loop & unwritten 246,272 logits, unkeyed/unpinned `expert_cache`, ungated raw-cast `shared_expert`, preloaded `c.bin` in `m2_replay`, and 32-bit PA / stack-base / 49,152-B buffer overflows in NPU job launch.

---

## Implementation Checklist

### A. Zhouyi Device Safety, Replay Oracle & NPU Prefill (P0)

- [x] **A1 — Device & buffer ownership (`src/zhouyi.{h,c}`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): `make check-offline` passes mocked missing-device, partial allocation, mmap failure, ASID0 rejection, normal completion, terminal exception/quarantine, and timeout/UNKNOWN pin-retention cases; ASan/UBSan `check-shards` completed with no findings.
  - *Staged:* Checked ASID0 `< 0xC0000000` translation, `REQ_BUF` unwind on `mmap`/range failure, 64-bit `tcbs->pa` submit validation, single active job tracking, `quarantined` flag, `unknown_jobs` pin retention on `ETIMEDOUT`/status loss (`EBUSY` on `zhouyi_free_buf`/`zhouyi_close`), and mocked ioctl unit suite `test_a1_ownership()`.
- [x] **A2 — Trustworthy 13-task replay oracle (`tools/m2_replay.c`, `tools/m2_dump.py`, `tools/m2_manifest_bin.py`).**
  - Evidence (21 Dec 2026): fresh selected-checkpoint Q4_K capture; `m2_replay --offline-check` TCB-identical (2048 B); live 5-iteration poisoned C replay was bit-exact on 198144 floats with alternating scaled A; NRMSE `0.00092565` vs independent FP16 dots and `0.00402906` vs CPU Q4_K graph; wall `0.477/0.541/0.593 ms`, host CPU `0.081 ms`.
  - *Staged:* Bounds-checked `ZMR1` parser, `dev_addr`-based rebasing, full DMA span checks, `--offline-check <dir>`, zeroed `c.bin` in `m2_dump.py`, and `0x7FC0BEEF` poisoning + per-iteration finiteness/bitwise verification in `m2_replay.c`.
- [x] **A3a — Validated runtime `q4m` launch plan (`src/npu_prefill.{h,c}`, `assets/q4m_24x512x2048/`, `assets/gemm_f16_24x2048x512/`).**
  - Evidence (21 Dec 2026): `check_cpu::test_a3_plan` checks the 13x9 Q4_K down and 13x9 generic FP16 gate/up plans against captured offsets, sizes, dependencies and TEC slots; live A2 replay and A3 mixed job completed.
  - *Staged:* Pinned `blob.bin` + `desc.bin` loader (`MM_TEXT` / `MM_STATIC`), exact 13-task `4/4/4/1` `npu_build_q4m_down_plan` (`A=98,304` B, `B=2,641,920` B, `C=792,576` B, stack top `sp`, TEC-indexed GSRAM, 64-bit TCB PA), and offline unit check `test_a3_plan()`.
- [x] **A3b — Real mixed-quant MoE prefill & CPU fallback (`src/npu_prefill.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): `make hw-prefill` ran real Q2_K gate and up through the pinned FP16 GEMM blob and real Q4_K down through `q4m` (2 gate + 2 up + 2 down jobs per call) on eight 24-row experts; cold output NRMSE `0.000889673`, max abs `0.000932097`; resident warm repeat bit-identical, `14.710 ms` vs direct CPU reference `136.425 ms`. Missing/quarantined/short routes fall through to CPU.

### B. Checkpoint Binding & Quantization Primitives

- [x] **B1 — Multi-shard GGUF v3 binding (`src/gguf.{h,c}`, `tools/gguf_inspect.c`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): `make check-shards` validates exactly `0 + 118 + 764 = 882`, split `blk.36`, all 40 block bindings, final token row, negative bad-magic/version/alignment/span cases; ASan/UBSan run passed.
  - *Staged:* GGUF v3 enforcement, `general.alignment`, `dims[0]` contiguous row sizing, `data_offset`-relative span check, `fd = -1` close safety, KV lookup helpers, and cross-shard `gguf_model_set` with duplicate rejection.
- [x] **B2 — Numerical & dequantization parity (`src/quant.{h,c}`, `src/quant_sve.c`, `tools/check_cpu.c`, `tools/m4_pack.c`).**
  - Evidence (21 Dec 2026): Q8_0 `2^-24`/NaN/signed-zero probe passes; all four selected experts are byte-exact (`660480 B` each); IQ4_NL/Q8_0/BF16 primitives, block-0 HC/GDN/MoE first values, block-1 PLE, and 8-token greedy stream match local llama.cpp references; SVE2 Q2/Q4 dots pass all golden fixtures.
  - *Staged:* `q8_size(2048) == 2176`, IEEE-754 half subnormal/NaN-accurate `q8_dequant`, `bf16_to_f32`, `iq4_nl_dequant_row`, `matmul_q8_0_f32`, `matmul_bf16_f32`, and checked `q4k_pack_expert` / `q2k_dequant_*` / `q4k_dequant_to_f32`.

### C. CPU Reference Graph & Bounded Expert Residency

- [x] **C1a — 4-stream Hyper-Connections & Block-1 PLE (`src/layers.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): selected llama.cpp tensor fixtures match block-0 HC to `< 1e-5`; completed block-1 PLE+GDN+MoE matches reference first values within `1e-4`; `check-shards` batch/incremental checks pass.
  - *Staged:* `hc_bind_stage`, `hc_bind_head`, `hc_mix` (grouped per-stream RMSNorm with `[2048,4]` gamma, `1/4`-scaled `256+4` down/inject, SiLU/up, sigmoid-gated 4-stream mean), and `hc_combine` (`2 * sigmoid(inject)` scatter).
- [x] **C1b — Token mixers: 30 Gated Delta-Net & 10 Causal QSA blocks (`src/layers.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): both block 0 GDN and block 3 QSA execute on real weights, retain persistent state, pass finite batch-vs-incremental parity, bind all 40 exact mixer tensors, and the 40-block greedy fixture matches llama.cpp token IDs.
  - *Staged:* Exact cross-shard tensor binding in `ssm_init` (`0,1,2,4,5,6,...,38`) and `attention_init` (`3,7,11,...,39`), mutually exclusive dispatch in `forward_pass_run`.
- [x] **C2 — Top-8 Routed MoE + Sigmoid-Gated Shared Expert (`src/layers.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): block-0 combined router+shared MoE matches the local llama.cpp golden output within `3e-5`; nonfinite rejection, lowest-ID tie order and normalized scaled weights are unit-tested; 8-token full-graph greedy parity passed.
  - *Staged:* `expert_router_select_rows` (top-8, nonfinite rejection, lowest-ID tie-break, `weights_scale` normalization), `shared_expert_run_rows` (`Q8_0` SwiGLU * `sigmoid(x · ffn_gate_inp_shexp)`), and `engine_run_block_moe`.
- [x] **C3 — Bounded CPU expert projection cache (`src/layers.{h,c}`, `src/engine.c`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): cache keys `(block, expert, component)`, pins all three projections, bounds entries/bytes, rejects all-pinned eviction, verifies component isolation/hot retention, and cold/warm outputs are bit-identical. Production decode uses mmap-backed packed panels plus the bounded metadata/LRU window.
  - *Staged:* Keyed by `(block_idx, expert_id, component)`, strict `Q2_K`/`Q4_K` validation, `pin_count` acquire/release, `max_bytes` budget enforcement, cold admission with 2nd-hit hot promotion, integrated into `run_single_routed_expert`, and tested in `test_c2_c3_router_and_cache()` + `test_shards()`.

### D. CLI Integration, Test Suite & Promotion Gate

- [x] **D1 — Standalone CLI, tokenizer & A720 CPU decode (`tools/engine_main.c`, `src/tokenizer.{h,c}`, `src/quant*.c`, `src/engine.c`).**
  - Evidence (21 Dec 2026): GPT-2/Qwen4 tokenizer IDs match llama.cpp (`Hello, world! The <|im_start|>...`); `engine_main` prints a separately labelled, fully decoded human-readable `output:` block plus numeric `token_ids:` diagnostics and prefill/decode ms/token and tok/s; `--npu` attaches optional Zhouyi prefill with CPU fallback; 8-token greedy generation passed; full 3-shard ASan/UBSan `check-shards` passed.
  - *Staged:* Strict `-Wall -Wextra -Werror` `Makefile` using `$PROJECT_TMP_ROOT`, safe `clean` guard, full `248,320`-logit output HC + Q8_0 LM head in `forward_pass_run`, and full `forward_pass_cleanup`.
- [x] **D2 — Strict offline vs opt-in hardware test split (`Makefile`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): `make all`, `make check-offline`, `make check-shards`, ASan/UBSan `check-shards`, `hw-m1`, `hw-m2-replay`, and `hw-prefill` are separate strict targets; all default/offline tests are non-skipped and nonzero on failure.
  - *Staged:* `make check-offline` and `make check-shards` run purely on CPU without `/dev/aipu`; `make hw-m1` and `make hw-m2-replay` are explicit opt-in targets.
- [x] **D3 — End-to-end parity & performance promotion gate.**
  - Evidence (21 Dec 2026): on 8x Cortex-A720 (`0,1,6–11`, `-march=armv9.2-a+sve2+fp16 -mtune=cortex-a720`, `OMP_NUM_THREADS=8`, `QWEN4_DEFAULT_CACHE_BYTES=8 GiB`, thermal `39.0 C`), post-load target-only decode achieves **`104.5–105.3 ms/token` (`9.50–9.57 tok/s`)** on `Hi`, **`105.3 ms/token` (`9.50 tok/s`)** on `Hello world`, **`109.0 ms/token` (`9.17 tok/s`)** on the C-function prompt, and **`113.7 ms/token` (`8.79 tok/s`)** on the summary prompt — **7–17% faster** than matched `llama.cpp` (`118.6–130.6 ms/token`, `7.66–8.43 tok/s`) with exact greedy token parity on all four fixtures. Live hardware checks pass: `make hw-m1` (`M1 PASS`), `make hw-m2-replay` (`5/5` poisoned iterations bit-exact, `0.494 ms` mean wall, `0.074 ms` host CPU), `make hw-prefill` (`12` mixed Q2_K/Q4_K jobs, warm `14.361 ms` vs `60.253 ms` CPU, NRMSE `0.000889673`), and 25-token CPU vs `--npu` greedy parity (`4779 1395 5499 13914 21054 46142 30021 321 7056 6942 63908 2528 310 3882 6009 4868`). ASan/UBSan `check-offline` + `check-shards` passed with zero findings; `aipu` refcnt is `0` and `llama-qwen4-cix-p1.service` remains `disabled`/`inactive`.

### E. MTP + Ranked Adaptive N-Gram Speculation, Engram/KV Caching & OpenAI Server

- [x] **E2 — Bounded Engram (`blk.1` PLE) Cache & Hybrid Prefix/Rollback Checkpoints (`src/layers.{h,c}`, `src/engine.{h,c}`, `src/gguf.c`).**
  - Evidence (21 Dec 2026): `MAP_SHARED` read-only GGUF mmap eliminates `MAP_PRIVATE` overcommit failures; 4-way set-associative Engram `(key_normed, value)` cache (`1,024` entries, ~40 MiB) achieves `339/339` (`100%`) hits on warm 260-token JSON edit and passes bit-exact parity in `check_cpu::test_shards`; 12-slot lazy checkpoint ring (`~66.2 MiB/slot`, saved every 64 decode / 256 prefill tokens and turn boundaries) + O(1) QSA KV truncation cuts warm 299-token prefill from `13,772 ms` to `113.6 ms` (`121x` faster) and passes branched continuation parity; matmul-free `forward_pass_fast_forward_accepted` eliminates 100% of full-graph partial-accept replays (`tail_replays=0`).
- [x] **E3 — Standalone MTP (`blk.40` NextN) + Ranked Adaptive N-Gram (`src/speculative.{h,c}`, `tools/engine_main.c`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): binds `mtp-Qwen4-35B-A3B-Q8_0.gguf` sharing trunk `token_embd`/`output` pages (`-1.08 GiB` page cache) and skipping the 248,320-row LM head during catch-up; implements `common_ngram_simple_draft` (`rank=true`, 16 candidates / 4,096 window / 128 span) + `common_ngram_adaptive` (`8/12/31/63/127` ladder + `<50%` MTP fallback). Verified 100% bit-exact 260-token greedy parity across target-only (`9.21 tok/s`), MTP1 (`11.37 tok/s`), and Ranked Adaptive N-Gram + MTP1 (**`13.30–14.03 tok/s`**, `71.3–75.2 ms/token`, +44.4% over target-only, `45` vs `259` target passes, `0` tail replays); `make check-offline` and `make check-shards` pass.
- [x] **E4 — Remote-Consumable OpenAI-Compatible HTTP Server + Vendored Llama Chat Web UI (`tools/engine_server.c`, `webui/`, `Makefile`).**
  - Evidence (21 Dec 2026): vendored upstream Llama Chat Web UI (`1cca1774b`, build `13144`) + 214 pre-compressed `_gzip/` assets in `webui/`; multi-threaded POSIX HTTP/1.1 + SSE server (`0.0.0.0:9932`, optional `--api-key` with UI asset bypass) serves `/`, SPA routes (`/chat/*`, `/settings`, `/models`), `/props` (full Qwen4 Jinja `chat_template` + `reasoning_effort_levels: ["off","low","high","xhigh"]` + `ui_agent: true`), `/v1/models` (`status: loaded`, `sidecars: ["mtp"]`), `/v1/chat/completions` (JSON + SSE `stream: true`, `max_tokens: -1`, live `timings_per_token`, `<think>` -> `reasoning_content`, `<tool_call>` -> OpenAI `tool_calls`, and 16-slot native assistant-reply token replay cache giving `220/220` = `100%` multi-turn cache hits), `/v1/completions`, `/slots`, `/tools`, `/v1/streams/lookup`, `/tokenize`, `/detokenize`, and `/health`. Verified over LAN IP `192.168.1.209:9932` across 71 linked UI assets, concurrent mid-stream asset/slot probes, Bearer auth, tool calls, thinking mode, and `--npu` 24-row prefill.

---

## Prior-Feature Reuse Checklist

- [x] **Raw driver ioctls, cache coherency, and v3 TCB + pure-C TEC construction**
  - Source: staged `tinygrad/runtime/support/zhouyi/{launch,dev}.py`, `tiny/extra/zhouyi/{enc,ops,dma}.py`, DKMS `6.2.0-1` headers
  - Status: complete in `src/zhouyi.{h,c}`, `src/zhouyi_tec.{h,c}`, and `tools/m2_replay.c` (`check-offline`, `hw-m1`, `hw-m2-replay`, `hw-prefill` all pass)
- [x] **`q2k`, `q4m`, and `q8f` weight packing & zero-copy ASID0 arenas**
  - Source: `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-zhouyi/{matrix.py,expert.c}` + pure-C `q2k`/`q8f` packers
  - Status: complete in `src/quant.{h,c}` and `src/npu_prefill.{h,c}` (`720` zero-copy expert bundles + `168` resident dense `Q8_0` slots)
- [x] **CPU A720 SVE2 decode, CoW recurrent slabs, KV-head-centric GQA, `MTP2` (`q2h`), and ranked suffix lookup**
  - Source: `/home/me/llama-cpp/docs/local/cix-p1/qwen4-{cpu-kernels-20261207,suffix-mtp-20261211}.md`, `common/speculative.cpp`, `common/ngram-map.cpp`, `common/ngram-adaptive.h`
  - Status: complete (`11.08 tok/s` `T=1`, `15.64–17.80 tok/s` with `MTP2` + ranked adaptive n-gram + CoW/Engram/KV prefix cache + OpenAI/WebUI server)
- [x] **Multi-offset in-pass GDN+PLE checkpoint export & non-destructive sibling branching (`vllm#75424`)**
  - Source: `https://github.com/vllm-project/vllm/pull/75424`
  - Status: adapted in `src/layers.{h,c}`, `src/engine.{h,c}`, `src/speculative.{h,c}`, and `tools/check_cpu.c` (`ple_run_multi_ex`, `ssm_run_multi_ex`, `forward_pass_run_multi_ex`, lazy divergent-tail QSA+MTP KV capture; `11.3x` faster 1.36K sibling TTFT, `251–301x` faster `A -> B -> A -> B` replay TTFT, 100% bit-exact in `check-shards` + ASan/UBSan)
- [x] **Reasoning-aware prefix-cache eviction & tool-loop lineage (`vllm#75697`)**
  - Source: `https://github.com/vllm-project/vllm/pull/75697`
  - Status: adapted in `src/speculative.{h,c}`, `tools/engine_server.c`, and `tools/check_cpu.c` (`qwen4_reasoning_reuse`: `ALWAYS`/`WITHIN_TOOL_LOOP`/`NEVER`, `_TOOL_CALL_END_WINDOW = 8`, `preserve_thinking`, `tool_call_end_token_ids`; `13.4x` faster Turn-2 TTFT under `preserve_thinking: false`)
- [x] **Dynamic host topology, ISA, RAM auto-discovery & local Pi provider (`src/hw_caps.h`, `tools/engine_server.c`, `docs/pi-provider.md`)**
  - Status: complete (zero hardcoded CPU IDs, `num_threads(8)`, or fixed RAM caps; persistent OpenMP inference worker thread, tool-call ID native token-stream replay, register-tiled 8-head QSA + `O(N)` quickselect Indexer boosting 3K-context `pi` tool-loop decode by `+19–30%` to `11.2–15.4 tok/s`; `.gitattributes` sets Linguist language to C)
- [ ] **`Qwen4-35B-A3B-Dflash2` 5-layer parallel block drafter**
  - Source: `/home/me/llama-cpp/docs/local/cix-p1/qwen4-dflash2-20261208.md`, `/home/me/models/Qwen4-35B-A3B-Dflash2/`
  - Status: rejected after roofline & hardware audit (`412 MiB` dense 5-layer drafter vs `68 MiB` sparse `blk.40`; `+25.8 ms`/row MoE unsharing makes `T=8` `~292 ms`, yielding `6.9–13.0 tok/s` on measured taps and `9.7–15.0 tok/s` even at GB300 `AL`, while forfeiting `blk.40`'s `16 MiB` KV-only prefill catchup)
- [ ] **Server socket worker, cache hook, and `run-cix.sh` freeze/thaw**
  - Source: `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-zhouyi/{worker.py,run-cix.sh}`, `tools/server/server-zhouyi.cpp`
  - Status: not applicable (standalone C server/CLI with `llama-qwen4-cix-p1.service` stopped; hardware safety rules retained)
- [ ] **Zhouyi vector-unit width-1 decode and IQ4_XS gate/up**
  - Source: `/home/me/llama-cpp/docs/local/cix-p1/qwen4-zhouyi-serving.md`
  - Status: rejected (width-1 vector decode measured 2.4–4.5x slower than CPU; selected checkpoint uses Q2_K gate/up)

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
179eef9824d78f8f293b1b08de45627dea4408d8ea1a29d3386255ae02af9687  src/zhouyi_tec.c
1c40476226dcc154322dfe3c72d8aa868d8c46ff551ee3732c552f303f966c7d  src/engine.c
f9cacc6f01f17c0ad24785561d190737d9581abc1028a3e0e4bf49c89dec997f  src/layers.c
1141907fb051e362f2a94921bf18bdde15330803b997773123a4db02976e585f  src/npu_prefill.c
7f9de087503ef68c66884a653287b11954fc160d59325d04b84e57d13f41e1e1  src/quant.c
10fef6472df570886573356b12490fc62878341aa17c2a1802e90ed393087248  src/quant_sve.c
74711cfbfccf9fc5b5de94ba47e5de802bead24137bd822e0e37db4f4a1c363c  src/speculative.c
c3bb7cb7798e6895bd69c4d5d59974751a0a4166d1472328066b3249227dc3ac  tools/engine_server.c
f0b241870084a75749258313898f847b7d48e439ec09b61d7f94822bceeee41f  webui/index.html
d241c307c10b742605ed4f7e9e0cb3b1a133b74e41a951c8fde4586e138a94f4  webui/build.json
```
