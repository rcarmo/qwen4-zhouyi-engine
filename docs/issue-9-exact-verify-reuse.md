# Issue #9 — bounded exact CPU verify reuse (offline prototype)

Base `89c57b948284aa609f8f6bf9e1997ecc9edcba07`. This is an opt-in experiment, not issue acceptance or a performance claim. The production default is unchanged. Set `QWEN4_VERIFY_EXPERT_REUSE=1` to consider reuse; all other values are off.

## Scope and identity

Only checkpointed or tree verification, 2–15 rows, in the **existing per-row CPU fallback** when the active experts do not fit the cache. The standard small verify grouped-kernel path and other grouped, prefill and single-token paths are unmodified. The GPU provider must be `none` and the NPU handle null; no accelerator call is changed. Allocation failure falls through to original computation. This deliberately narrow path may be rare or absent with ordinary cache settings; it must not be forced by changing defaults to claim performance.

Entries exist only during one block invocation, are freed on success or error, and never span contexts, blocks, passes, checkpoints or model lifetimes. A match requires the same expert, all three acquired weight pointers and types, and exact bytes of the complete Q8_K input actually passed to the same `run_packed_expert` kernel with the same fixed shape. The acquired bindings and quantization remain in the same block; input quantization and shared expert still run normally. Reuse additionally requires the same worker thread and matching captured floating-point environment. Failure to read that environment or a change in it during the original call (including exception flags) prevents admission. This skips only the existing per-row expert call and copies its pre-weight output. The original per-row accumulation and route multiplier order are unchanged. Misses execute the original kernel in the same OpenMP loop and iteration as before. No grouped kernel changes shape. Same expert ID alone is never sufficient.

Scratch is bounded by 15 × 8 entries (~1.3 MiB); linear comparisons, allocations and copies could outweigh any savings. Verify with real traffic before considering broader use. The offline fixture entry point supplies the verification indicator directly to the production block function; it does not claim to simulate a full forward/checkpoint.

## Counters and evidence

With `QWEN4_PROFILE=1`, `profile verify_reuse` reports candidates, executed and skipped **only for eligible block calls where scratch allocation succeeded**; `executed` counts actual calls from inside the per-expert loop and candidates = executed + skipped on a successful pass. Zero/no line does not distinguish an ineligible path from allocation failure. Existing MoE `unique` is a sum of unique expert IDs per block, not a global unique count, and its other timing categories do not provide isolated reuse overhead. Use matched profiling/tracing and per-block instrumentation to measure actual unique/executed experts and eligibility rates in real workloads.

`tools/check_verify_reuse.c` creates synthetic Q2_K/Q4_K routed weights and Q8_0 shared weights, invokes the real router, cache, shared expert, per-row packed expert kernels and ordered combination, and checks every output byte. Four rows contain an identical activation pair, a different-route activation, and the same routes with different quantized activation. The eligible 32 candidates execute 24 packed expert calls and skip 8; disabled, non-verify and grouped controls remain byte-identical with no candidates; position and released cache pins are checked. Repeated calls confirm no cross-invocation reuse. This is not a full recurrent/KV state or checkpoint replay test.

Both `GPU_BACKEND=none NPU_BACKEND=none` native x86 and `CPU_ISA=generic GPU_BACKEND=none NPU_BACKEND=cix` offline suites passed, including the fixture and mock driver tests, with `-j2`, `OMP_NUM_THREADS=2`, `nice`/`ionice`; no model, shards, device or service touched. Logs are `tmp/qwen4-zhouyi-engine/runs/issue9-native-offline.log` and `tmp/qwen4-zhouyi-engine/runs/issue9-generic-cix-offline.log` relative to the workspace. Initial full-suite attempts required adding the existing extracted binutils and its libraries to the execution environment and explicitly selecting the extracted compiler (putting binutils in PATH also exposes a header-less `cc`); no source/build defaults were changed.

After the Hydra relay reconnected, inspected the surviving diff and added the worker/FP checks above; the interrupted edit had not landed. Native x86/no-NPU and generic CPU/CIX mock `paths validate-paths all check-offline check-backend-boundaries check-repair` still passed, including the integration fixture with 8 of 32 calls skipped. Logs are `tmp/qwen4-zhouyi-engine/runs/issue9-recovery-89c57b9/`.

## Outstanding acceptance

Real-model matched on/off greedy token and **logit-byte** parity, recurrent/KV/PLE and checkpoint/branch replay parity, realistic verify milliseconds, actual unique/executed/skipped experts, eligible-path frequency, and sustained end-to-end benefit remain unmeasured. Also verify heterogeneous CPU thread/rounding environment invariance before deployment; synthetic fixtures do not establish every floating-point input or architecture. No CIX/GPU acceptance or device measurements are implied. Keep the issue open and the feature off until all required gates are met.

## Full-model on/off verifier prepared, not executed

`tools/verify_model_exact.c` is an opt-in verifier, not a serving change. Build
it with **both** providers disabled; a CIX/GPU-provider binary is compiled to
reject model execution. A direct invocation also fails without the explicit
guard marker. `scripts/verify-exact-guard.py` is the fixed child of the existing
Sigma `cpu-budget-run.sh` cgroup launcher: it checks a finite memory cap,
zero swap, finite read bandwidth **and** IOPS, an actually loaded/inactive
Sigma service, no known model process, a CPU-only verifier ELF, and new evidence
files inside the guarded scratch directory. It neither stops nor starts the
service. The existing `sigma-window.sh` currently dispatches only its staged
timing/train commands; it needs an explicitly allowlisted verifier command (or
a separately reviewed equivalent window controller) before this leg can be
run under it. The marker is an accident guard, not a security boundary.

Each mode initializes once, prefills token IDs `42..49`, saves a live
checkpoint, and restores it for off/on tests using the same model bindings and
draft IDs `50..53`. The instrumented forward has an inline checkpoint after
the first draft token; both passes restore it and run the remaining three-token
replay. A streamed, byte-exact comparator checks before/after live state,
per-block pre-router FFN activations, ordered routed expert IDs and router
weights, all verification and replay logits and greedy IDs, full live GDN
delta/convolution and PLE histories, live QSA K/V and index vectors, and
inline SSM/PLE/head checkpoint contents. MRoPE must be inactive; any mismatch,
missing/truncated/extra evidence, or unsupported state fails. The audit is
scoped to checkpoint verification; there is no change to routing arithmetic.
Both modes also run a separately timed uninstrumented forward, again comparing
logits, state and checkpoint across on/off. Wall times are a single ordered
pair with warm-cache/order effects, **not** a speedup claim.

The records report assignments, per-block unique-expert sum, grouped blocks
and assignments, per-row blocks, reuse-eligible blocks, actual per-row
executions/skips, scratch allocation failures and audit-affected wall times.
Unique sums are not grouped kernel invocation counts. Each mode runs in a
separate process: `ordinary` uses the engine's real cache defaults; the
`constrained` mode explicitly uses 24 entries/12 MiB (room for eight experts)
only to exercise the constrained fallback. It does not imply production
eligibility or benefit, and actual identical quantized activations/hits are
not guaranteed by these draft tokens. Zero eligible blocks, zero hits, or
allocation failures are reported as such; they cannot establish a positive
reuse claim. The verifier establishes no sampling equivalence, MTP draft
acceptance rate, context-distribution coverage or statistical speed benefit.

### Offline validation, 2026-12-28

Using `bash scripts/project-env.sh make -j2`, `nice -n 15`, `ionice -c3` and
`OMP_NUM_THREADS=2`, both native/no-NPU and generic/CIX-mock `check-offline
check-repair` passed. No model, service, device or model contents were opened.
The real synthetic block test still skips 8/32 packed expert calls with
byte-identical outputs. New tests cover metrics/observer invocation, the actual
same-worker FP-environment predicate with an alternate rounding mode,
comparator acceptance and rejection of altered bytes, FFN input, routes,
router weights, schema and truncation, mocked cgroup/service/process/path
refusals, and direct unguarded execution refusal. Logs:
`/var/home/agent/workspace/tmp/qwen4-zhouyi-engine/runs/issue9-acceptance-native.log`
and `/var/home/agent/workspace/tmp/qwen4-zhouyi-engine/runs/issue9-acceptance-cix.log`.
The model comparator and guard have **not** yet been exercised together on a
model; these model-free checks are not full-model acceptance.

### Future isolated-window command (NOT run)

First build outside the window using the same configured compiler/toolchain as
the offline checks:

```bash
RUN_PURPOSE=issue9-acceptance ionice -c3 nice -n 15 bash scripts/project-env.sh make -j2 GPU_BACKEND=none NPU_BACKEND=none verify-model-exact
```

 Before authorizing the window,
review the fixed shard identity and associated model `SHA256SUMS` without
rehashing weights during a live-service period, arrange a reviewed window
controller to stop and restore the service, and explicitly authorize both
serial legs. The following is the exact guarded child command to run *inside*
that approved inactive-service window, after setting `BENCH_*` to the reviewed
Sigma budget and `M` to the verified three-shard model directory. It does not
control the service. The existing Sigma example is memory 24576 MiB, reserve
3072 MiB, `/dev/nvme0n1`, 160000000 bytes/s, 3000 IOPS, CPUs `0,2`, two
threads; revalidate all values against the live host and workload before use.
Set `BENCH_LEG_SECONDS` to a reviewed per-leg cap. Keep raw stdout/stderr and
guard TSVs as acceptance evidence; use a fresh ID on a retry.

```bash
cd /var/home/agent/workspace/qwen4-zhouyi-exact-verify
export M=/path/to/verified/Qwen4-35B-A3B-Q2_K-ggml-org
export RUN_PURPOSE=issue9-acceptance
# Set BENCH_LEG_SECONDS, BENCH_MEMORY_MIB, BENCH_RESERVE_MIB,
# BENCH_IO_DEVICE, BENCH_IO_BYTES_PER_SEC, BENCH_IO_IOPS,
# BENCH_CPUSET and OMP_NUM_THREADS to the approved values first.
bash scripts/project-env.sh exec bash -c '
  set -euo pipefail
  : "${M:?}" "${BENCH_LEG_SECONDS:?}" "${BENCH_MEMORY_MIB:?}" "${BENCH_RESERVE_MIB:?}"
  : "${BENCH_IO_DEVICE:?}" "${BENCH_IO_BYTES_PER_SEC:?}" "${BENCH_IO_IOPS:?}" "${BENCH_CPUSET:?}" "${OMP_NUM_THREADS:?}"
  umask 077
  export TMPDIR="$QWEN4_RUN_DIR/verify-window-$PPID" TMP="$QWEN4_RUN_DIR/verify-window-$PPID" TEMP="$QWEN4_RUN_DIR/verify-window-$PPID"
  mkdir -m 700 "$TMPDIR"
  for mode in ordinary constrained; do
    export BENCH_GUARD_LOG="$TMPDIR/$mode.guard.tsv"
    bash /var/home/agent/workspace/qwen4-zhouyi-portable/scripts/cpu-budget-run.sh \
      /usr/bin/python3 -B "$QWEN4_SOURCE_DIR/scripts/verify-exact-guard.py" \
      --cpu-only --binary "$QWEN4_BUILD_DIR/verify_model_exact" --mode "$mode" \
      --audit "$TMPDIR/$mode.audit.bin" --state "$TMPDIR/$mode.state.bin" \
      --shards "$M/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf" \
               "$M/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf" \
               "$M/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf" \
      >"$TMPDIR/$mode.log" 2>&1
  done
'
```

Planning estimate: **about 6–8 minutes plus service restoration and health
checks**, unmeasured for this verifier; bound each leg and the overall window
in the controller and abort rather than silently retry. Two legs each include
model initialization, an eight-token prefill, two audited verify/replay pairs,
two additional timing forwards and several hundred MiB of evidence I/O. Allow
at least 1 GiB for both evidence sets. The prior 68-second first cold / 12-second
subsequent short smoke legs are only a rough scheduling reference, not a
prediction of this heavier workload. Failure or an elapsed window leaves
acceptance unmet and the retained evidence for review. Service restoration and
health checks remain the controller's responsibility.
