# Staged Sigma CPU trials

**No model, service or accelerator action without an explicitly dispatched, isolated window.** Pause clients first. Only the separate `sigma-window.sh` controls the Sigma service; it accepts the fixed budgeted timing, parity, QSA observer or PGO train-only runners, not arbitrary commands or builds. It checks the live unit PID/owner/cgroup, health, slots, connections, host pressure, port drain and process-group/transient-unit drain; its restoration trap is installed before stopping. If drain cannot be proven it intentionally refuses to restart an overlapping model: operator intervention is then required. SIGKILL, machine loss or a broken systemd bus cannot be made safe by a shell trap; a human must monitor and be ready to recover the service. Restore checks include health, owner, cgroup and slots, and log host swap counters. The prior smoke saw ~77 MiB global swap-out **during restart**, not during model legs; do not assume the next restore has zero impact.

The runner caps each model process in a transient user cgroup (24 GiB in the examples, no cgroup swap, hard NVMe read/IOPS and runtime caps), pins two CPUs, lowers priority, and aborts on host load or CPU pressure, memory pressure, swap-out growth, reserve violation or sustained disk saturation. Require load1 below 3 before stopping and at the start of the window; during a capped leg allow load1 below 4 only while CPU PSI `some` avg10 is below 3% and memory PSI `some` avg10 is below 2%. Load includes I/O-waiting benchmark tasks; these additional checks distinguish them from actual host contention. The controller checks for swap-out growth throughout the model-only window, including between legs and after the last leg drains. It validates the effective cgroup memory/I/O settings inside the child. These limits are operational guards, not approval to stop a service. Verify they are appropriate for the host, filesystem and user cgroup; the block device must be the actual backing device. Do not run another full model or a build concurrently. Do not clear caches or use CIX/NPU/GPU. **Sigma is not MS-R1.**

## Short first timing window

The following exact command builds one fresh CPU baseline **while the service remains live**, then runs three model-only legs after explicit window dispatch. Run from `/var/home/agent/workspace/qwen4-zhouyi-portable`; verify `0,2` remain available P-cores and `/dev/nvme0n1` remains the backing device. Freeze the source, wait for other builders to finish, and retain the printed build log/hash. Select only the original `ggml-org` Q2_K shards and matching Q8_0 sidecar, **not** RCO8. The short code prompt is byte-identical to the successful smoke fixture, not a calibrated high/low suite.

```bash
cd /var/home/agent/workspace/qwen4-zhouyi-portable
export BUILD_CONFIG="sigma-timing-$(date -u +%Y%m%dT%H%M%SZ)-$$" RUN_PURPOSE=sigma-timing
B=$(bash scripts/project-env.sh make --no-print-directory GPU_BACKEND=none NPU_BACKEND=none print-build-dir)
nice -n 10 ionice -c 2 -n 7 bash scripts/project-env.sh make -j2 GPU_BACKEND=none NPU_BACKEND=none "$B/engine_main"
sha256sum "$B/engine_main"
M=/var/home/agent/workspace/projects/models/Qwen4-35B-A3B-Q2_K-ggml-org
bash scripts/project-env.sh exec bash scripts/sigma-window.sh --confirm-service-window --max-seconds 270 -- timing \
  --binary "baseline=$B/engine_main" --baseline baseline \
  --prompt code=docs/benchmarks/portable-cpu/preflight-code.txt \
  --shard "$M/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf" \
  --shard "$M/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf" \
  --shard "$M/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf" \
  --mtp "$M/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
  --stage timing --sampling greedy --mode plain --mode spec --mode econ --require-greedy-match \
  --cpuset 0,2 --threads 2 --simd avx-vnni --tokens 8 --repetitions 1 \
  --leg-seconds 95 --total-seconds 240 --memory-mib 24576 --reserve-mib 3072 \
  --io-device /dev/nvme0n1 --io-bytes-per-sec 160000000 --io-iops 3000 --label first
```

The 19:39 smoke had 68 + 11 + 12 seconds for these three capped legs and 19 seconds to restore (~110 seconds total). That first leg suffered colder page-cache/I/O conditions: these are scheduling observations, **not comparable performance results**. The 270-second window budget starts before stop and is followed by restoration/drain time; per-leg/total deadlines can abort sooner. Different load/cache/builds can exceed this estimate. No trace is collected in the timing stage. `--require-greedy-match` makes a difference across modes or cold/warm a failure, rather than quietly passing it. The target-only leg explicitly sets `--spec-type none` with **no MTP model**. Sampling is deliberately omitted from this first run.

## Selectable follow-ups: #2, #3, #8

`bash scripts/build-cpu-variants.sh` makes **fresh** CPU-only baseline and LTO builds, with `-j2` and nice/ionice. It records complete commands, wall times, compiler, source HEAD/status/tracked diff/untracked hashes, binary paths/hashes/sizes and refuses mismatched source snapshots. It never runs a model or touches a service. Run it before isolation, after all other builds have drained. Inspect the printed manifest directory; get paths from its `baseline.sha256` and `lto.sha256`. The PGO use binary is recorded separately by the phased workflow below.

The staged runner accepts repeated `--binary label=/path/engine_main`, `--prompt label=path`, `--mode plain|spec|econ` and `--sampling greedy|sampled`. `--baseline` picks the reference binary, `--repetitions` controls size, and prompt order alternates mode and binary order across prompts and repetitions. The ordinary first-round #3/#8 choice is one baseline, two **distinct** held-out prompts (`heldout-low.txt`, `heldout-code.txt`), the three modes, greedy and one repetition: **six serial legs**, not a mandatory 72-process matrix. Two repetitions reverse each prompt's order. Labels are hypotheses; calibrate actual n-gram and MTP accepted/offered rates per prompt and cold/warm round. Zero offers means uncalibrated, not zero acceptance. Longer prompts or output lengths require a separately approved budget and may take substantially longer than the short smoke.

For #2, use the same held-out prompt(s), mode, token limit, affinity and sampling across baseline/LTO/PGO binaries; select `--mode plain` for a small first build comparison. For #3/#8, compare `plain`, current speculation `spec`, and governor `econ`, with actual accept/offered counts and IDs in each round. Sampling with a fixed seed is diagnostic: different speculative RNG consumption can produce different sampled IDs without demonstrating a defect. For greedy, investigate **any** ID mismatch before considering timing. Do not confuse the MTP-configured governor's internal catch-up baseline with the true MTP-disabled `plain` mode.

Use `--stage timing` for timings with **no trace**. Use a separately scheduled, smaller `--stage diagnostic` with `--mode plain --mode econ` to capture economics state changes, candidate reprobes and trace row widths; never mix its trace-affected timings into the performance comparison. `--require-greedy-match` requires `plain` and `greedy`. Each run writes `manifest.json` (source binary/prompt SHA-256, model file paths/sizes, settings, budget and host snapshot), raw logs/optional trace, incremental `results.json`, `summary.json` and `status.json` including abort reason. `summary.json` supplies per-case acceptance, cold/warm IDs versus target and baseline binary, plus raw decode ratios. These ratios are **not** acceptance or latency claims: the OS page cache is not cleared, cold refers to the process's first round, warm to its replay, and case order/cache state confound comparisons. Weight SHA-256 provenance is recorded in the model directory's `SHA256SUMS`; the harness records sizes rather than rereading tens of GiB for hashing during a window.

The runner's `--plan-only` prints the exact schedule and a deliberately rough ETA extrapolated from the 8-token smoke (first leg 68 s, later legs 12 s); it does **not** stop services or launch models. It does not predict PGO, longer prompts/tokens, host pressure, build time or restoration. Run the model-free plan outside `sigma-window.sh` with the same staged-runner options plus `--launcher scripts/cpu-budget-run.sh --plan-only`; no `--confirm-isolated` is needed. A separate diagnostic or matched build comparison needs its own authorized window and explicit wall budget; do not assume this first authorization covers it.

## #3 / #8: isolated parity diagnosis (not a benchmark)

The 64-token `heldout-low.txt` calibration aborted on plain vs speculative ID parity. It did **not** establish low acceptance. These commands plan only; they need neither binaries nor weights:

```bash
bash scripts/project-env.sh exec python3 -B scripts/parity-cpu.py --trace off --plan-only
bash scripts/project-env.sh exec python3 -B scripts/parity-cpu.py --trace on --plan-only
bash scripts/project-env.sh make -j1 GPU_BACKEND=none NPU_BACKEND=none check-q8-verify check-parity-cpu
```

Each trace setting is a separate four-leg experiment: clean `0a1c6bf` plain/spec, then instrumented plain/spec. No trace-setting crossover, governor, retries, or timing conclusions. Greedy seed 817, 64 IDs, two CPU workers on 0,2, one warm replay per leg. The helper checks the original prompt digest, ordered original shards and sidecar, `--spec-type none` without MTP vs `ngram-simple,draft-mtp` with depth cap two. Allow 150 s per leg and 420 s total per experiment, with the original memory, CPU and I/O guard. Timeout requests TERM and allows up to 15 s **for drain only**. Never restore on uncertain drain.

For a supervised, explicitly dispatched window only, the controller accepts `--confirm-service-window --max-seconds 450 -- parity --trace off --base ELF --base-pin SHA --instrumented ELF --build-pin SHA --weights DIR` via `bash scripts/project-env.sh exec bash scripts/sigma-window.sh`. Use `--trace on` instead for a separate diagnostic window. Supply each flag exactly once, with a separate value. No extra flags, runner or launcher overrides. The controller alone supplies `--execute --confirm-isolated`; it preflights the fixed helper before stopping and refuses stale output, active benchmark units, noncanonical paths and binaries outside `$PROJECT_TMP_ROOT/build/<variant>/engine_main`. The outer stop-to-workflow cap is 450 seconds, followed by drain and restoration. An interrupted helper has up to 20 seconds to drain before restoration is blocked. A nonzero workflow exit (including mismatch 3) still requires verified restoration.

Before downtime independently review the clean checkout, matched compiler/options and CPU-only `--base` CLI, supplying its binary SHA-256 as `--base-pin` (the hash alone cannot attest the build). Supply `--instrumented` from a fresh `build-cpu-variants.sh --study` build and its reviewed **receipt** SHA-256 as `--build-pin`. The clean control stays independently pinned. The instrumented checkout can be a later checkpoint: the receipt covers its actual HEAD, root, working inputs, compiler, command log and CLI. A HEAD change alone invalidates the old receipt; rebuild and review before dispatch. Use `--weights` for the original directory described below; verify contents independently before downtime. Use fresh project run paths. The old CLI needs neither split counters nor trace boundaries. Both streams, including its generated text and all IDs, go to anonymous Linux memory descriptors. Traces use stderr and are never saved. Keep only guard TSVs and `status.json` under `$QWEN4_RUN_DIR/parity-trace-{off,on}`. No raw text, IDs, logits, trace payloads or output digests.

Exit 0 means equal for these cases only; 3 means at least one difference; 2 means invalid or incomplete (also treat missing status as aborted). A mismatch is a diagnostic result: collect all four valid legs to compare each cold/warm pair and each same-phase pair across builds and modes. Report only equality and first differing zero-based index. An invalid leg, timeout, input drift or guard breach aborts immediately. This matrix cannot isolate the first divergent arithmetic operation or distinguish a scoring difference from inherited state.

### Dense QSA boundary (model-free only)

`bash scripts/project-env.sh make -j1 GPU_BACKEND=none NPU_BACKEND=none check-qsa-boundary` runs the real short-batch CPU `attention_mix` in a separate test executable. The probes count single-head and eight-head dots, not predicted dispatch alone. The fixture freezes synthetic projected Q/gates, index queries and FP16 KV after the observed mix, replays a private batch, then builds an independent causal KV image for each serial row. For tree row 2 the slot at offset+2 replaces offset+1; the preceding sibling is not visible. The observed outputs are never destinations for replay.

At offset 62 the first row has 63 keys, so **all** rows use the single-head path. Serial rows starting with 64 keys use grouped dots. On x86 with AVX2/FMA/F16C, single-head dots accumulate alternating groups of eight in two FP32 vectors; grouped dots accumulate in one vector per head. The synthetic products in dimensions 0, 8 and 16 are `256, 2^-16, -256`. In one lane, `(256 - 256) + 2^-16` survives, but `(256 + 2^-16) - 256` rounds the half-ULP away under round-to-nearest-even. After `1/16` scaling this gives `2^-20` versus zero. Both paths use FP32 `expf` and normalization and FP64 V accumulation. Check bit equality separately from the existing absolute `3e-5` double-reference tolerance. Generic/scalar kernels need not diverge. This is a counterexample, not a reconstruction of a real pass.

**Experimental alignment, off by default.** In no-provider builds only, `QWEN4_QSA_ALIGN_64=1` uses the full per-row single-head or grouped path for mixed 2–7-row non-prefill batches below 256 selected keys. Unset the variable or set `0` to disable. `check-qsa-boundary` exercises both settings and checks actual dot and V dispatch. The guarded launcher never forwards the variable. Use the dedicated observer option below, not an environment override.

### Bounded QSA observer (separate diagnostic, not a serving feature)

Build and test **without starting inference** in a fresh project environment:

```bash
nice -n15 ionice -c3 bash scripts/project-env.sh make -j1 CPU_ISA=x86_64 GPU_BACKEND=none NPU_BACKEND=none LTO=0 PGO=off paths validate-paths check-qsa-boundary check-qsa-replay qsa-replay-cli
```

Only those explicit replay targets link the GNU pass wrappers. The CLI has one engine/sidecar, two sequential cold sessions, observer off then on, with identical greedy defaults (seed 817, MTP depth 2, n-gram, 64 generated positions). A fresh session resets live state; model weights, process caches and the underlying engine are shared. Both runs record ordered successful target geometry, including prefill, start positions, rows, head widths, linear/tree mode and snapshot counts. The observer copies only on the second session’s first decode pass, at block 3, offset 62, width 3. This happens after the **real target pass returns** and before verification can roll back or pick a sibling. The fixed, preallocated private copy contains projected Q/gates, index queries, the first 65 physical FP16 KV slots and the mix output. It does not retain pointers to session storage. No replay or floating-point comparison runs inside a session.

Only after teardown, require identical complete generated ID arrays and pass geometry. Reject partial coverage, missing capture, wrong shape, nonfinite values, or any mismatch in the actual-path batch control or 63-key anchor. Independently replay each causal row with disjoint scratch; use the sibling remap described above. The process suppresses engine streams, rejects extra `QWEN4_*` flags, disables core dumps and wipes its capture, scratch, input and comparison buffers. It emits only equality, first zero-based indices (`-1` = none), and window counters. `advanced_positions` is the next pass offset minus 62, **not** which sibling survived. With alignment off, exit 0 does not require the 64-key rows to match. With alignment on, **all three** serial rows must match bitwise. Any nonzero exit, incomplete output, guard failure or changed input invalidates the run. A difference is local to these projected inputs: this cannot establish equal incoming state vs plain, downstream effects, or the cause of the index-10 discrepancy. Observer parity checks observable IDs/geometry, not every internal bit or equivalence to a separately compiled binary.

#### Sigma: one supervised `qsa-replay` window

Use the permanent Sigma checkout under the workspace and a fresh CPU diagnostic build. Keep the same `BUILD_CONFIG` for the pair, but use a fresh `RUN_PURPOSE` per window. Start from a clean shell without path overrides, inherited `QWEN4_QSA_ALIGN_64` (even empty), or extra experimental flags. Run the model-free build above before downtime. Independently review the source, compiler flags, built `$QWEN4_BUILD_DIR/qsa_replay` SHA-256 and controller/helper before setting `REVIEWED_QSA_PIN`. The pin is an external review input, not a way to approve any local binary. No other model or window may be running besides the originally active user service.

**Before downtime**, at low priority, verify the original Q2_K and MTP contents and record the printed 64-character weight identity as `REVIEWED_WEIGHTS_PIN`:

```bash
nice -n15 ionice -c3 bash scripts/project-env.sh exec /usr/bin/python3 -I -B scripts/qsa-window.py --verify-weights
```

This reads all four weight files once, compares them with the fixed original `SHA256SUMS` declaration and requires unchanged ordered path/device/inode/size/mtime/ctime metadata. The window rechecks that identity, not weight contents. The fixed launcher SHA-256 is `321080d2ac759dcec6a07b76fae9f0c934060cba319f1014aafc709235104183`; prompt and checksum declaration use the existing parity pins. No alternate paths, flags, helper, trace, CPU budget or isolation environment assertion are accepted.

The only optional suffix is `--align on` or `--align off`. Omission and explicit off preserve the original control. Only on passes a fixed argv pair through the unchanged launcher; the private diagnostic sets `QWEN4_QSA_ALIGN_64=1` after any OpenMP re-exec. It holds that setting for **both** observer-off/on sessions and private replay. On requires a mode acknowledgement; an older control-only ELF cannot run it. Both `qsa-replay` and `parity-align` require an externally reviewed `--source-pin` in addition to the executable and weight pins. Use the same checkout and verify this identity before and after the fresh build:

```bash
bash scripts/project-env.sh exec /usr/bin/python3 -I -B -c "import runpy; print(runpy.run_path('scripts/qsa-window.py')['source_pin']())"
```

The digest covers HEAD, checkout root, Makefile, src, tools and scripts. It is not a fixed historical HEAD or proof of compilation. A new checkpoint needs a new review and pin even with identical working files. The controller checks the reviewed digest before stop; the helper rechecks it inside the window and at final audit. Verify `source_sha256` in the result. Historical two-pin observer commands are refused before service access.

**Only after review and downtime approval**, choose one window, not a loop. The example assumes a newly built `qsa-align-diag` variant and unused paths; change the labels if already used. For an independently approved off control substitute `RUN_PURPOSE=qsa-align-off` and `--align off`. Do not call the launcher or inner action directly:

```bash
BUILD_CONFIG=qsa-align-diag RUN_PURPOSE=qsa-align-on \
  bash scripts/project-env.sh exec bash scripts/sigma-window.sh --confirm-service-window --max-seconds 270 -- \
  qsa-replay --exe-pin "${REVIEWED_QSA_PIN:?}" --weights-pin "${REVIEWED_WEIGHTS_PIN:?}" \
  --source-pin "${REVIEWED_SOURCE_PIN:?}" --align on
```

The controller checks pins, a fresh output directory, host pressure, sole server, owner/cgroup, health, idle slots, no established clients and no live benchmark units. Before stop, dispatch and restoration, the controller requires both `systemctl --user list-jobs` and `list-units` to succeed with no matching `qwen4-bench-*.service` jobs or live units. A queued start blocks the window even without a model process. It stops `qwen4-cix-sigma-lan.service` via `systemctl --user`, checks model, port and transient drain, and runs one 240-second transient budget leg inside the 270-second monotonic window. CPUs `0,2`, two threads, AVX-VNNI; 24,576 MiB cap, 3,072 MiB reserve, no swap, NVMe read cap 160,000,000 bytes/s and 3,000 IOPS. No firewall or persistent unit changes.

Require controller exit **0**, `restored_pid=… workflow_rc=0` in `$QWEN4_RUN_DIR/window-*.log`, healthy sole restored server and matching `guard.tsv` digest and `align` in `result.json` under `$QWEN4_RUN_DIR/qsa-observer-on` (on) or `$QWEN4_RUN_DIR/qsa-observer` (off). The inner result alone is provisional. Raw streams stay anonymous; only the six strictly validated lines are reduced to equality, window counters and first differing indices, plus input and guard provenance. `first_serial_indices[0]` must be `-1`; on requires `[-1,-1,-1]`. Missing evidence, any nonzero exit, pin drift, swap growth or timeout invalidates the run. No automatic retry. On interruption allow up to 20 seconds for workflow drain. Exit 97 means restoration blocked: inspect the process group, model processes, port and user benchmark units before any manual restart. Exit 98 means restoration could not be verified; inspect the original user service and health before proceeding.

#### Optional independent clean-base/instrumented control

This existing parity window compares plain and speculative IDs across clean and instrumented CLIs, **alignment off**. It does not accept `--align`, test an aligned CLI, or compare IDs between observer windows. Use the separate reviewed base binary and current study receipt pins described above. Only with separate approval and a fresh run directory:

```bash
BUILD_CONFIG=qsa-align-ctrl RUN_PURPOSE=qsa-align-parity \
  bash scripts/project-env.sh exec bash scripts/sigma-window.sh --confirm-service-window --max-seconds 450 -- \
  parity --trace off --base "${CLEAN_CLI:?}" --base-pin "${REVIEWED_BASE_PIN:?}" \
  --instrumented "${STUDY_CLI:?}" --build-pin "${REVIEWED_RECEIPT_PIN:?}" --weights "${ORIGINAL_WEIGHTS:?}"
```

### Fixed 64-ID alignment matrix (`parity-align`)

Separate from the projected-input observer and the clean-build control. The only permitted matrix is **off-plain → off-spec → on-plain → on-spec**, one private CPU process at a time, each with a cold round and one warm replay. Greedy seed 817, fixed 62-token prompt, 64 generated IDs, no tracing or governor. Plain loads no sidecar and disables both proposal types. Spec uses the reviewed MTP sidecar (depth 2) and n-gram defaults. Each leg starts afresh; there is no retry or automatic second window.

Before downtime, independently review a fresh build and its source/ELF digests. Example preparation (model-free; use a new config if rebuilding):

```bash
BUILD_CONFIG=parity-align-diag RUN_PURPOSE=parity-align-prep OMP_NUM_THREADS=2 \
  nice -n15 ionice -c3 bash scripts/project-env.sh make -j1 CPU_ISA=x86_64 GPU_BACKEND=none NPU_BACKEND=none LTO=0 PGO=off paths validate-paths check-parity-align parity-align-cli
BUILD_CONFIG=parity-align-diag RUN_PURPOSE=parity-align-prep bash scripts/project-env.sh exec \
  /usr/bin/python3 -I -B -c "import runpy; print(runpy.run_path('scripts/qsa-window.py')['source_pin']())"
```

Also verify the complete original weight set with `--verify-weights` as above **before** downtime. The fixed helper checks all three external pins before stop, after isolation, before every leg and at final audit, plus the same fixed launcher, prompt, source HEAD and declaration pins as the observer. Use the reviewed digest of `parity_align`, **not** `qsa_replay`, the source identity printed above (not a diff digest), and a fresh run directory. Reject any inherited `QWEN4_QSA_ALIGN_64`, including `0` or empty. No runner, trace, per-mode or budget options. **Only after review and explicit dispatch**:

```bash
BUILD_CONFIG=parity-align-diag RUN_PURPOSE=parity-align \
  bash scripts/project-env.sh exec bash scripts/sigma-window.sh --confirm-service-window --max-seconds 450 -- \
  parity-align --exe-pin "${REVIEWED_PARITY_PIN:?}" --weights-pin "${REVIEWED_WEIGHTS_PIN:?}" --source-pin "${REVIEWED_SOURCE_PIN:?}"
```

Only the private CLI accepts `--align off|on`, set by the helper. It enables the variable internally after OpenMP re-exec. For each round, check the effective mode and actual block-3 non-prefill dispatch at offset 62 after selection/remap: no mixed hit for plain, exactly one 63/64 hit for spec, alignment applied only in on-spec. Missing or extra hits, stale markers, early stops, invalid cache accounting or partial rounds abort. No engine text is decoded; both streams use anonymous memory descriptors, and only the helper sees IDs. The shared budget launcher is unchanged. Same guard, drain and sole-server restoration requirements as the observer; 150 s per leg, 420 s total inner budget, 450 s controller budget.

`$QWEN4_RUN_DIR/parity-align/result.json` preserves the 16 raw equality/first-mismatch comparisons (four cold/warm, six cross-leg pairs per phase), guard metadata and provenance. The raw `state` and exit codes are unchanged: **0** = all equal, **3** = complete matrix with differences. **Neither is an acceptance verdict.**

Read `acceptance.provisional_verdict` only after verifying all four guard digests, the final swap/deadline checks, matching `restored_pid=… workflow_rc=…` and healthy sole-server restoration. Any other exit, missing result, failed restoration or guard violation invalidates even a provisional pass.

- `pass`: all four cold/warm repeats stable, on-plain identical to off-plain, off-spec first differs from off-plain at zero-based index 10, and on-spec equals on-plain across all 64 IDs. Each cross-leg check must hold in **both** phases. This necessarily gives raw `mismatch` and exit 3.
- `fail`: any repeat drift, changed plain control or aligned plain/spec mismatch, even at index 63.
- `inconclusive`: the other gates hold but the baseline discrepancy is absent or at the wrong index. This includes all-equal exit 0.

These gates concern only this fixture. They do not establish general parity, speed or suitability for promotion.

## #3 / #8: calibrate before measuring

These two **plan-only** invocations are model-free. Run from the checkout root. The build path can be prospective. A plan neither checks weights nor authorizes downtime. The 8-token smoke estimate is not a forecast for 64 tokens.

```bash
export BUILD_CONFIG=sigma-econ-cpu RUN_PURPOSE=sigma-econ
source scripts/project-env.sh
qwen4_init_paths
M=/var/home/agent/workspace/projects/models/Qwen4-35B-A3B-Q2_K-ggml-org
D=docs/benchmarks/portable-cpu
study=(--economics-study --binary "base=$QWEN4_BUILD_DIR/engine_main" --baseline base
  --prompt "low=$D/heldout-low.txt" --prompt "code=$D/preflight-code.txt"
  --shard "$M/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf"
  --shard "$M/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf"
  --shard "$M/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf"
  --mtp "$M/mtp-Qwen4-35B-A3B-Q8_0.gguf" --cpuset 0,2 --threads 2 --tokens 64
  --sampling greedy --require-greedy-match --leg-seconds 150 --memory-mib 24576
  --reserve-mib 3072 --io-device /dev/nvme0n1 --io-bytes-per-sec 160000000 --io-iops 3000)
cal=(--stage diagnostic --repetitions 1 --total-seconds 420 --label calibration)
timed=(--stage timing --repetitions 6 --total-seconds 1440 --label balanced
  --calibration "$QWEN4_RUN_DIR/calibration")
plan=(bash scripts/project-env.sh exec python3 -B scripts/staged-cpu.py --plan-only --launcher scripts/cpu-budget-run.sh)
"${plan[@]}" "${study[@]}" "${cal[@]}"
"${plan[@]}" "${study[@]}" "${timed[@]}"
```

For real trials first build **outside downtime** with `bash scripts/build-cpu-variants.sh --study` using the same fresh `BUILD_CONFIG`, `RUN_PURPOSE` and project environment as the plan, with `BUILD` unset. Review `study-build.log`, `study-build.json` and both printed hashes. Add `study+=(--build-pin "$REVIEWED_RECEIPT_SHA256")` with the reviewed **receipt** SHA-256 for both windows. The receipt binds the CLI, build commands, compiler, HEAD and working Makefile, `src`, `tools` and `scripts` (including uncommitted inputs). Do not edit between windows. The runner pins the original `SHA256SUMS` declaration and ordered filenames and checks per-file metadata (device, inode, size, mtime and ctime). This detects drift but **does not verify weight contents**. Verify weight provenance separately before downtime; never rehash the large files in-window.

The noncompact CPU replay must have `cached=N−1`, `eval=1` after cold `cached=0`, `eval=N`. The independently rounded rates and times must agree to their printed precision. Trace checks require successful positive-width passes and reconcile prefill, target calls, tree alternatives, offers, commits and matched EOS. The guard checks the current eight-column format, sample times and coverage, reserve, unchanged swap-out, load, PSI and sustained disk saturation. Require fresh calibration: preflight-code previously stopped at 31 IDs with a 32-token cap and may not meet the 64-ID gate.

Before a separately supervised service window, verify the backing device and CPU set, freeze inputs and review budgets. Reuse the fixed `timing` workflow of `sigma-window.sh` with the study and phase arrays, **not** the plan array. Require sustained idle and recheck clients and builders before stopping. Keep guard, service-drain and restoration evidence for each window. No builds, concurrency, retries or window chaining. The runner does not verify service restoration. Use a new run directory for another approved experiment; do not overwrite or cherry-pick trials.

1. Calibration: six serial traced legs, no timing ratios. `plain` selects `none` with no sidecar, `spec` uses current n-gram/MTP2, `econ` adds only the governor. Demand identical greedy IDs across cold/warm, modes and later repeats. **Stop** unless `status.json` is complete and `summary.json` → `study.calibrated` is true. Both current-spec rounds of each prompt must reach 64 IDs with ≥16 native MTP positions offered and ≤25% accepted for low, ≥75% for code. No offers, too few offers, short output, intermediate acceptance or a reversed label do not calibrate. Predeclare replacements before another window.
2. Inspect `results.json` per round: neural `mtp_native` counts exclude history `mtp_ext` suffixes (up to three positions); legacy `mtp` includes both. A matched EOS counts as accepted; tree alternatives count as one position. `spec_econ` records actual probe attempts (including misses), remaining backoff, governor depth before/after, native width and extension. Transitions reset at each round. Report absent parking, reprobes or depth changes as **unobserved**, not proof of adaptation. Diagnostic timing affects governor choices.
3. Timing: 36 serial untraced legs; all six mode orders **per prompt**. The runner checks calibration evidence and input identities, then stops at ID, mode, workload, trace, guard or budget failure. Always inspect `status.json` first: incomplete sets are not evidence. Compare post-prefill **throughput** per paired warm repeat, with cold reported separately. `study.spread` reports min/median/max and threshold-hit counts. Low requires econ/plain ≥0.95. Code requires current > plain and `(econ − plain)/(current − plain)` ≥0.90; nonpositive gain gives null retention and misses the gate. Mixed repeats are inconsistent, not a pooled pass. No automatic promotion.

## PGO: prepare, train-only, use

`prepare` and `use` build with `-j2`, nice and ionice; they must run **outside** service downtime. `train` only launches two guarded model legs and never calls Make or the compiler. It preserves the exact object/profile paths required by GCC, requires the same checkout HEAD, source file hashes, compiler command/binary hash and instrumented binary hash, and stores profile hashes before use. A failed/interrupted training leaves `train.started` without `trained`; prepare a **new** bundle instead of retrying against partial profile data. The train prompts below are disjoint from the held-out prompts. The source must be frozen across all three phases; changing code or HEAD intentionally aborts use. This is preparation, not an authorization to train.

```bash
# Service remains live; no concurrent model/build work. Capture the printed bundle path.
PGO_ID="sigma-$(date -u +%Y%m%dT%H%M%SZ)-$$"
PREP=$(bash scripts/pgo-train.sh prepare --id "$PGO_ID")
printf '%s\n' "$PREP"
PGO=$(printf '%s\n' "$PREP" | sed -n 's/^PREPARED bundle=\([^ ]*\) instrumented=.*/\1/p')
test -n "$PGO" && test -f "$PGO/prepared"

# Only after a *separately* dispatched isolated training window. Set model M as above.
export BENCH_LEG_SECONDS=150 BENCH_TRAIN_TOTAL_SECONDS=280 BENCH_MEMORY_MIB=24576 BENCH_RESERVE_MIB=3072
export BENCH_IO_DEVICE=/dev/nvme0n1 BENCH_IO_BYTES_PER_SEC=160000000 BENCH_IO_IOPS=3000
export BENCH_CPUSET=0,2 OMP_NUM_THREADS=2 QWEN4_X86_SIMD=avx-vnni PGO_TOKENS=16
bash scripts/project-env.sh exec bash scripts/sigma-window.sh --confirm-service-window --max-seconds 300 -- train \
  --bundle "$PGO" \
  "$M/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf" \
  "$M/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf" \
  "$M/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf" \
  docs/benchmarks/portable-cpu/train-prose.txt docs/benchmarks/portable-cpu/train-code.txt

# Only after confirming the service is restored and healthy; still no concurrent builds.
bash scripts/pgo-train.sh use --bundle "$PGO"
cat "$PGO/profile-use.sha256" "$PGO/profile-use.size"
```

The old smoke's 68 + 12 seconds for two much shorter, uninstrumented legs is only a **lower-fidelity scheduling reference**; PGO instrumentation and longer prompts/tokens may be slower. A 300-second controller limit plus restoration is an upper guard, not a prediction. Inspect `prepare.log`, `prepare.time`, `train-config`, `train-*.log`, `train-*.guard.tsv`, `train.status`, `profile.sha256`, `use.log`, `use.time` and hashes. PGO profiles must be validated with held-out parity and matched baseline/LTO/PGO trials before any promotion.

## Measured Sigma check

The [28 December result](sigma-2026-12-28.md) records the first completed real prepare/train/use workflow and the held-out baseline/LTO/PGO check. It includes binary sizes, warm decode, greedy output parity, and a separate high-MTP-acceptance case. It does not establish a performance win or satisfy MS-R1 requirements.

## Offline checks and evidence

`bash scripts/project-env.sh make check-staged-cpu` exercises mock orchestration, selectors, counterbalancing, trace separation, summary/calibration, failures and signal/drain, build manifests and phased PGO. These fake timing values are **never measurements**. Optional `QWEN4_PREFLIGHT_DIR` points the test at the real read-only `io-capped.IQNOa9` logs for parser compatibility; no weights are opened. The real preflight established operation only, not performance, high/low classification, full-model stochastic parity, PGO benefit, #3/#8 acceptance, or MS-R1 gates. The older `scripts/heldout-cpu.py` is retained as a parser/legacy offline fixture; its default large matrix has no production resource supervisor and is not the approved staged workflow.
