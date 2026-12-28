# Staged Sigma CPU trials

**No model, service or accelerator action without an explicitly dispatched, isolated window.** Pause clients first. Only the separate `sigma-window.sh` controls the Sigma service; it accepts the fixed budgeted timing or PGO train-only runners, not arbitrary commands or builds. It checks the live unit PID/owner/cgroup, health, slots, connections, host pressure, port drain and process-group/transient-unit drain; its restoration trap is installed before stopping. If drain cannot be proven it intentionally refuses to restart an overlapping model: operator intervention is then required. SIGKILL, machine loss or a broken systemd bus cannot be made safe by a shell trap; a human must monitor and be ready to recover the service. Restore checks include health, owner, cgroup and slots, and log host swap counters. The prior smoke saw ~77 MiB global swap-out **during restart**, not during model legs; do not assume the next restore has zero impact.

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
