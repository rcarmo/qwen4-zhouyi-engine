# Qwen4-35B-A3B Zhouyi Engine — Implementation Checklist

**Single authoritative tracker.** Read [`AGENTS.md`](AGENTS.md) for operating rules and [`ARCHITECTURE.md`](ARCHITECTURE.md) for the consolidated code map, exact `qwen4exp` math, and Zhouyi v3 NPU launch spec.

**Completion rule:** Check `[x]` **only** after running the verification command and recording the measured result in this file. Code staged during the 21 Dec consolidation has **not yet been compiled or executed** — compile and run tests first.

---

## Handoff for Next Model (Start Here)

### Current Repository State
- **Consolidated source tree (`src/`):** 6 flat C module pairs — `zhouyi.{h,c}`, `npu_prefill.{h,c}`, `gguf.{h,c}`, `quant.{h,c}`, `layers.{h,c}`, `engine.{h,c}`.
- **Consolidated tools (`tools/`):** 6 C programs (`check_cpu`, `gguf_inspect`, `m4_pack`, `m1_devtest`, `m2_replay`, `engine_main`) + 3 offline Python helpers (`m2_dump.py`, `m2_manifest_bin.py`, `gguf_census.py`).
- **Pinned kernel assets:** `assets/q4m_24x512x2048/{blob.bin,desc.bin,tcbs_reference.bin,SHA256SUMS}`.
- **Staged but unbuilt fixes already in `src/` and `tools/`:**
  - `A1` mocked `/dev/aipu` ops, checked ASID0 bounds, 64-bit TCB submit PAs, quarantine, and timeout buffer pinning (`src/zhouyi.c`, `tools/check_cpu.c`).
  - `A2` non-preloaded, NaN-poisoned per-iteration `c` check + `--offline-check` mode (`tools/m2_replay.c`, `tools/m2_dump.py`, `tools/m2_manifest_bin.py`).
  - `A3` exact 13-task `4/4/4/1` Q4_K down parameter planner matching M2 prefix sums & TEC GSRAM slots (`src/npu_prefill.c`).
  - `B1` GGUF v3 check, `general.alignment`, `dims[0]` contiguous row sizing, `data_offset`-relative span check, KV readers, and 3-shard `gguf_model_set` (`src/gguf.c`).
  - `B2` exact IEEE-754 FP16 subnormal/NaN `q8_dequant`, `iq4_nl_dequant_row`, `matmul_q8_0_f32`, `matmul_bf16_f32`, and `2176`-B token embedding stride (`src/quant.c`, `src/engine.c`).
  - `C1` (partial) 4-stream `hc_mix`, `hc_combine`, and output `hc_bind_head` (`src/layers.c`).
  - `C2` & `C3` multi-row top-8 softmax router, Q8_0 sigmoid-gated shared expert, and bounded `pin_count` + `max_bytes` `expert_cache` (`src/layers.c`, `src/engine.c`).
- **Locate all remaining `TODO` / `NOTE` markers:**
  ```sh
  rg -n 'TODO\(|FIXME\(|NOTE\(' src tools Makefile
  ```

### Ordered Execution Sequence
1. **Build & run offline baseline (no `/dev/aipu` access):**
   - Confirm `XDG_RUNTIME_DIR=/run/user/1000 systemctl --user is-active llama-qwen4-cix-p1.service` prints `inactive`.
   - Run `make all`, `make check-offline`, and `make check-shards`. Fix any compiler errors (`-Wall -Wextra -Werror`) or test failures first.
2. **Close `A1` and `A2` (device safety & poisoned replay oracle):**
   - Run `python3 tools/m2_manifest_bin.py /tmp/llama-cpp/runs/zhouyi-engine/m2-dump` and `"$BUILD/m2_replay" --offline-check /tmp/llama-cpp/runs/zhouyi-engine/m2-dump`.
   - Complete `TODO(A2)` in `tools/m2_replay.c` / `tools/m2_dump.py` (scaled-input second pass + float64 FP16-input dot NRMSE <= 0.1% and <= 0.41% vs CPU Q4_K graph), then run live hardware replay and record wall/CPU times.
3. **Close `B2` and `C1`–`C3` (complete CPU reference graph offline):**
   - Port `ple_run` (`blk.1`), `ssm_run` (30 Gated Delta-Net blocks; note `sigmoid(z)` output gate), and `attention_run` (10 QSA + k-pool Indexer blocks: `3,7,...,39`) in `src/layers.c` from `/home/me/llama-cpp/src/models/qwen4exp.cpp`, plus persistent sequence caches in `src/engine.c`.
   - Add offline golden fixture comparisons against `ggml` / `llama.cpp` in `tools/check_cpu.c` (`TODO(D2)`).
4. **Close `A3` (real mixed-quant Zhouyi prefill + CPU fallback):**
   - Implement FP16 `A` tile packing (`98,304` B) and padded `C` unpacking (`792,576` B), Q2_K `gate`/`up` NPU execution (FP16 `gemm_gs` blob from `q2k_dequant_tensor` panels or dedicated Q2_K kernel — never `q4m`), SwiGLU, `npu_job_run_q4m_down`, route gather/scatter, and seamless CPU fallback in `src/npu_prefill.c` + `src/engine.c`.
5. **Close `D1`–`D3` (BPE CLI, A720 SVE2 decode, sanitizers & promotion benchmark):**
   - Implement GGUF BPE tokenizer + greedy generation CLI in `tools/engine_main.c`, add A720 SVE2/NEON dot-product fast paths in `src/quant.c`, run ASan/UBSan checks, and record the `D3` parity & latency comparison against `llama.cpp`.

---

## Verified Baseline Facts (Pre-Consolidation Audit)

- [x] **3-shard GGUF census:** `0 + 118 + 764 = 882` unique tensors across `/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/`. All 40 trunk blocks (`0..39`) have 256 routed experts (`2048 -> 512 -> 2048`, Q2_K gate/up, Q4_K down), F32 router, Q8_0 shared expert + F32 scalar gate, HC stages, and one mixer. `blk.36` spans shards 2 and 3; `blk.1` has PLE; no `blk.40` MTP exists.
- [x] **M4 byte-exact Q4_K `q4m` packer:** `q4k_pack_expert` in `src/quant.c` matched 4 captured layer-1 expert panels (`660,480` B each) byte-for-byte; `tcbs_reference.bin` (`2,048` B) matched captured 13-task v3 TCB chain.
- [x] **Audit defects identified & patched in source (pending Step 1 build/run verification):** Wrong `2048`-B vs `2176`-B Q8_0 embedding stride, Q8_0 FP16 subnormal `2^-10` vs `2^-24`, discarded 40-layer loop & unwritten 246,272 logits, unkeyed/unpinned `expert_cache`, ungated raw-cast `shared_expert`, preloaded `c.bin` in `m2_replay`, and 32-bit PA / stack-base / 49,152-B buffer overflows in NPU job launch.

---

## Implementation Checklist

### A. Zhouyi Device Safety, Replay Oracle & NPU Prefill (P0)

- [x] **A1 — Device & buffer ownership (`src/zhouyi.{h,c}`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): `make check-offline` passes mocked missing-device, partial allocation, mmap failure, ASID0 rejection, normal completion, terminal exception/quarantine, and timeout/UNKNOWN pin-retention cases; ASan/UBSan `check-shards` completed with no findings.
  - *Staged:* Checked ASID0 `< 0xC0000000` translation, `REQ_BUF` unwind on `mmap`/range failure, 64-bit `tcbs->pa` submit validation, single active job tracking, `quarantined` flag, `unknown_jobs` pin retention on `ETIMEDOUT`/status loss (`EBUSY` on `zhouyi_free_buf`/`zhouyi_close`), and mocked ioctl unit suite `test_a1_ownership()`.
  - *Remaining:* Compile under `-Wall -Wextra -Werror`, run `make check-offline`, and test `ASan`/`UBSan` on `check_cpu` to prove zero leaks on normal paths and zero premature frees on `ETIMEDOUT`.
- [x] **A2 — Trustworthy 13-task replay oracle (`tools/m2_replay.c`, `tools/m2_dump.py`, `tools/m2_manifest_bin.py`).**
  - Evidence (21 Dec 2026): fresh selected-checkpoint Q4_K capture; `m2_replay --offline-check` TCB-identical (2048 B); live 5-iteration poisoned C replay was bit-exact on 198144 floats with alternating scaled A; NRMSE `0.00092565` vs independent FP16 dots and `0.00402906` vs CPU Q4_K graph; wall `0.477/0.541/0.593 ms`, host CPU `0.081 ms`.
  - *Staged:* Bounds-checked `ZMR1` parser, `dev_addr`-based rebasing, full DMA span checks, `--offline-check <dir>`, zeroed `c.bin` in `m2_dump.py`, and `0x7FC0BEEF` poisoning + per-iteration finiteness/bitwise verification in `m2_replay.c`.
  - *Remaining (`TODO(A2)`):* Verify `--offline-check` first; add scaled-input second launch (proving output changes with input) and independent float64 FP16-input dot check (`NRMSE <= 0.1%` vs FP16 dots, `<= 0.41%` vs CPU Q4_K graph); run on `/dev/aipu` (`Qwen4-35B-A3B-Q2_K` shard 2 `blk.1` down experts) within 20% of `1.344 ms` operator wall and `<= 2.0 ms` host CPU; record transfer/pack costs separately.
- [x] **A3a — Validated runtime `q4m` launch plan (`src/npu_prefill.{h,c}`, `assets/q4m_24x512x2048/`, `assets/gemm_f16_24x2048x512/`).**
  - Evidence (21 Dec 2026): `check_cpu::test_a3_plan` checks the 13x9 Q4_K down and 13x9 generic FP16 gate/up plans against captured offsets, sizes, dependencies and TEC slots; live A2 replay and A3 mixed job completed.
  - *Staged:* Pinned `blob.bin` + `desc.bin` loader (`MM_TEXT` / `MM_STATIC`), exact 13-task `4/4/4/1` `npu_build_q4m_down_plan` (`A=98,304` B, `B=2,641,920` B, `C=792,576` B, stack top `sp`, TEC-indexed GSRAM, 64-bit TCB PA), and offline unit check `test_a3_plan()`.
  - *Remaining:* Verify all 13 x 9 words in `test_a3_plan()` against `m2-dump/param0..12.bin` offline before any runtime submit.
- [x] **A3b — Real mixed-quant MoE prefill & CPU fallback (`src/npu_prefill.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): `make hw-prefill` ran real Q2_K gate and up through the pinned FP16 GEMM blob and real Q4_K down through `q4m` (2 gate + 2 up + 2 down jobs per call) on eight 24-row experts; cold output NRMSE `0.000889673`, max abs `0.000932097`; resident warm repeat bit-identical, `14.710 ms` vs direct CPU reference `136.425 ms`. Missing/quarantined/short routes fall through to CPU.
  - *Remaining (`TODO(A3)`):* Implement FP16 `A` tile gather/pack and padded 2064-col `C` unpack/scatter; implement Zhouyi NPU execution for **Q2_K** `gate`/`up` (`2048 -> 512`, via FP16 `gemm_gs` kernel on `q2k_dequant_tensor` panels or dedicated Q2_K kernel — never `q4m`), SwiGLU, and **Q4_K** `down` (`512 -> 2048`); handle short/uneven expert batches and split `blk.36`; record completed NPU job counts per projection; verify seamless CPU fallback when `/dev/aipu` is missing or quarantined.

### B. Checkpoint Binding & Quantization Primitives

- [x] **B1 — Multi-shard GGUF v3 binding (`src/gguf.{h,c}`, `tools/gguf_inspect.c`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): `make check-shards` validates exactly `0 + 118 + 764 = 882`, split `blk.36`, all 40 block bindings, final token row, negative bad-magic/version/alignment/span cases; ASan/UBSan run passed.
  - *Staged:* GGUF v3 enforcement, `general.alignment`, `dims[0]` contiguous row sizing, `data_offset`-relative span check, `fd = -1` close safety, KV lookup helpers, and cross-shard `gguf_model_set` with duplicate rejection.
  - *Remaining:* Run `make check-shards` to verify `0 + 118 + 764 = 882` unique tensors, `blk.18`/`34`/`36` resolution, and add negative unit tests in `check_cpu` rejecting truncated, duplicate, unaligned, and wrong-version GGUF buffers before any device allocation.
- [x] **B2 — Numerical & dequantization parity (`src/quant.{h,c}`, `src/quant_sve.c`, `tools/check_cpu.c`, `tools/m4_pack.c`).**
  - Evidence (21 Dec 2026): Q8_0 `2^-24`/NaN/signed-zero probe passes; all four selected experts are byte-exact (`660480 B` each); IQ4_NL/Q8_0/BF16 primitives, block-0 HC/GDN/MoE first values, block-1 PLE, and 8-token greedy stream match local llama.cpp references; SVE2 Q2/Q4 dots pass all golden fixtures.
  - *Staged:* `q8_size(2048) == 2176`, IEEE-754 half subnormal/NaN-accurate `q8_dequant`, `bf16_to_f32`, `iq4_nl_dequant_row`, `matmul_q8_0_f32`, `matmul_bf16_f32`, and checked `q4k_pack_expert` / `q2k_dequant_*` / `q4k_dequant_to_f32`.
  - *Remaining (`TODO(D2)`):* Run `test_b2_numerics()`, run `m4_pack` on all 4 captured experts, and compare offline fixtures for first/last `token_embd` rows (`0` and `248319`), experts `0` and `255` (`Q2_K` and `Q4_K`), `BF16`, and `IQ4_NL` against `ggml` reference values with nonzero exit on mismatch.

### C. CPU Reference Graph & Bounded Expert Residency

- [x] **C1a — 4-stream Hyper-Connections & Block-1 PLE (`src/layers.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): selected llama.cpp tensor fixtures match block-0 HC to `< 1e-5`; completed block-1 PLE+GDN+MoE matches reference first values within `1e-4`; `check-shards` batch/incremental checks pass.
  - *Staged:* `hc_bind_stage`, `hc_bind_head`, `hc_mix` (grouped per-stream RMSNorm with `[2048,4]` gamma, `1/4`-scaled `256+4` down/inject, SiLU/up, sigmoid-gated 4-stream mean), and `hc_combine` (`2 * sigmoid(inject)` scatter).
  - *Remaining (`TODO(C1)`):* Implement `ple_init` + `ple_run` (`blk.1` n-gram XOR-mul hash, `iq4_nl_dequant_row` gather, signed-sqrt sigmoid gate, dilated depthwise `conv1d` with persistent history) and verify `hc_mix` / `hc_combine` / `hc_bind_head` / `ple_run` numerically against `qwen4exp.cpp`.
- [x] **C1b — Token mixers: 30 Gated Delta-Net & 10 Causal QSA blocks (`src/layers.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): both block 0 GDN and block 3 QSA execute on real weights, retain persistent state, pass finite batch-vs-incremental parity, bind all 40 exact mixer tensors, and the 40-block greedy fixture matches llama.cpp token IDs.
  - *Staged:* Exact cross-shard tensor binding in `ssm_init` (`0,1,2,4,5,6,...,38`) and `attention_init` (`3,7,11,...,39`), mutually exclusive dispatch in `forward_pass_run`.
  - *Remaining (`TODO(C1)`):* Implement `ssm_run` (8192-ch causal `conv1d` + SiLU, L2 Q/K norm, `[128,128,32]` recurrent delta-net state, RMSNorm * **`sigmoid(z)`** -> `ssm_out`) and `attention_run` (interleaved `[q|gate]` 16 heads, 2 KV heads, Q/K RMSNorm + M-RoPE, k-pool QSA indexer selection, `sigmoid(q_gate)` -> `attn_output`), plus persistent caches and `forward_pass_reset`. Verify `blk.0` and `blk.3` intermediate outputs and batched-vs-incremental state parity against `llama.cpp`.
- [x] **C2 — Top-8 Routed MoE + Sigmoid-Gated Shared Expert (`src/layers.{h,c}`, `src/engine.c`).**
  - Evidence (21 Dec 2026): block-0 combined router+shared MoE matches the local llama.cpp golden output within `3e-5`; nonfinite rejection, lowest-ID tie order and normalized scaled weights are unit-tested; 8-token full-graph greedy parity passed.
  - *Staged:* `expert_router_select_rows` (top-8, nonfinite rejection, lowest-ID tie-break, `weights_scale` normalization), `shared_expert_run_rows` (`Q8_0` SwiGLU * `sigmoid(x · ffn_gate_inp_shexp)`), and `engine_run_block_moe`.
  - *Remaining (`NOTE(C2)`):* Verify exact float32 softmax/top-8 tie & rounding parity and combined `blk.0` MoE output against `llama.cpp`, and assert in `check_cpu` that perturbing a selected expert weight changes downstream layer output.
- [x] **C3 — Bounded CPU expert projection cache (`src/layers.{h,c}`, `src/engine.c`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): cache keys `(block, expert, component)`, pins all three projections, bounds entries/bytes, rejects all-pinned eviction, verifies component isolation/hot retention, and cold/warm outputs are bit-identical. Production decode uses mmap-backed packed panels plus the bounded metadata/LRU window.
  - *Staged:* Keyed by `(block_idx, expert_id, component)`, strict `Q2_K`/`Q4_K` validation, `pin_count` acquire/release, `max_bytes` budget enforcement, cold admission with 2nd-hit hot promotion, integrated into `run_single_routed_expert`, and tested in `test_c2_c3_router_and_cache()` + `test_shards()`.
  - *Remaining:* Compile and run `make check-offline` and `make check-shards` to record nonzero-block hit/miss counts, all-pinned rejection, byte-cap eviction, and bit-identical cold/warm outputs.

### D. CLI Integration, Test Suite & Promotion Gate

- [x] **D1 — Standalone CLI, tokenizer & A720 CPU decode (`tools/engine_main.c`, `src/tokenizer.{h,c}`, `src/quant*.c`, `src/engine.c`).**
  - Evidence (21 Dec 2026): GPT-2/Qwen4 tokenizer IDs match llama.cpp (`Hello, world! The <|im_start|>...`); `engine_main` prints prompt/output as readable text plus token IDs and prefill/decode ms/token and tok/s; `--npu` attaches optional Zhouyi prefill with CPU fallback; 8-token greedy generation passed; full 3-shard ASan/UBSan `check-shards` passed.
  - *Staged:* Strict `-Wall -Wextra -Werror` `Makefile` using `$PROJECT_TMP_ROOT`, safe `clean` guard, full `248,320`-logit output HC + Q8_0 LM head in `forward_pass_run`, and full `forward_pass_cleanup`.
  - *Remaining (`TODO(D1)`):* Implement GGUF BPE tokenizer (`tokenizer.ggml.*` from shard 1), microbatch prefill + stateful single-token decode loop, greedy argmax + EOS stop in `tools/engine_main.c`; add A720 SVE2/NEON fast paths in `src/quant.c`; verify all 248,320 logits finite and run ASan/UBSan across init/run/reset/teardown and invalid inputs.
- [x] **D2 — Strict offline vs opt-in hardware test split (`Makefile`, `tools/check_cpu.c`).**
  - Evidence (21 Dec 2026): `make all`, `make check-offline`, `make check-shards`, ASan/UBSan `check-shards`, `hw-m1`, `hw-m2-replay`, and `hw-prefill` are separate strict targets; all default/offline tests are non-skipped and nonzero on failure.
  - *Staged:* `make check-offline` and `make check-shards` run purely on CPU without `/dev/aipu`; `make hw-m1` and `make hw-m2-replay` are explicit opt-in targets.
  - *Remaining (`TODO(D2)`):* Populate golden `ggml` / `llama.cpp` reference fixtures in `check_cpu` for `B2`, `C1a`, `C1b`, `C2`, and `D1`, ensuring every failure exits nonzero with zero skipped checks.
- [ ] **D3 — End-to-end parity & performance promotion gate.**
  - Evidence so far (21 Dec 2026): fixed `Hi` prompt matches llama.cpp greedy IDs `11 271 40 1044 4313 310 958 279`; warm 8-expert mixed NPU routed prefill is `14.710 ms` vs CPU `136.425 ms` with `0.000889673` NRMSE; service remains inactive and `aipu` refcount is zero. **Not promotable yet:** matched standalone CPU decode is `~0.56-0.63 s/token` (`~1.6-1.8 tok/s`) versus installed llama.cpp `~0.20 s/token` in the short run, exceeding the <=5% decode-regression gate. Continue only with measured A720 kernel optimization; do not relitigate vector-unit decode.
  - *Remaining:* Record source SHA-256s, shard hashes, runtime flags, thread placement, cache budget, sample counts, and thermal state. Compare fixed-prompt greedy token IDs and boundary logits against `llama.cpp` across three arms: CPU-only, Zhouyi NPU prefill, and forced CPU fallback. Require greedy token parity, verified mixed-weight NPU job completions, a reproducible prefill win per `/home/me/llama-cpp/docs/local/cix-p1/qwen4-zhouyi-serving.md`, `<= 5%` decode regression, zero in-flight jobs on exit, and `llama-qwen4-cix-p1.service` still `inactive`. (Optional M6 `btaipucc` fusion starts only after `D3` passes.)

---

## Prior-Feature Reuse Checklist

- [x] **Raw driver ioctls and v3 TCB construction**
  - Source: staged `tinygrad/runtime/support/zhouyi/{launch,dev}.py`, DKMS `6.2.0-1` headers
  - Status: adapted in `src/zhouyi.{h,c}` and `tools/m2_replay.c` (`A1`/`A2` runtime verification pending)
- [x] **`q4m` Q4_K weight packing**
  - Source: `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-zhouyi/{matrix.py,expert.c}`
  - Status: adapted in `src/quant.{h,c}` (`q4k_pack_expert`, applies to Q4_K `down` only)
- [ ] **Two-bank 2 MiB remappable weight window**
  - Source: `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-zhouyi/residency.py` (historic 4.1–22 us median remap)
  - Status: deferred until `A1`–`A3` and `C3` bounded RAM residency baseline are verified
- [ ] **CPU A720 SVE2 decode, MTP, and suffix lookup**
  - Source: `/home/me/llama-cpp/docs/local/cix-p1/qwen4-{cpu-kernels-20261207,suffix-mtp-20261211}.md`
  - Status: SVE2 dot-product decode scheduled in `D1` after scalar parity; no MTP block (`blk.40`) in selected checkpoint; suffix lookup optional post-`D3`
- [ ] **Server socket worker, cache hook, and `run-cix.sh` freeze/thaw**
  - Source: `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-zhouyi/{worker.py,run-cix.sh}`, `tools/server/server-zhouyi.cpp`
  - Status: not applicable (standalone CLI with `llama-qwen4-cix-p1.service` stopped; hardware safety rules retained)
- [ ] **Zhouyi vector-unit width-1 decode and IQ4_XS gate/up**
  - Source: `/home/me/llama-cpp/docs/local/cix-p1/qwen4-zhouyi-serving.md`
  - Status: rejected (width-1 vector decode measured 2.4–4.5x slower than CPU; selected checkpoint uses Q2_K gate/up)
- [ ] **Vendor `btaipucc` kernel fusion (M6)**
  - Source: staged `compiler/libaiputoolchain.so`
  - Status: deferred strictly until after `D3` passes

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
