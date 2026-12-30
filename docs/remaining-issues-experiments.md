# Experimental speculation and expert-cache policies

Both options are off by default. Offline fixtures are not evidence of model
bit identity or performance; do not promote either policy without authorised,
isolated matched model replay and benchmark results.

## Speculation economics: `QWEN4_SPEC_ECON=1`

Each request starts with four target-only baseline passes and periodically
samples another. A token-weighted exponentially smoothed wall-time-per-token
estimate compares target-only and speculative passes. Time runs from before
proposal through verification, rollback and MTP catchup, excluding output
callbacks. When MTP is configured, target-only passes still maintain MTP state
for later probes. Their cost is an internal baseline, not a measurement of a
run with MTP fully disabled. Three consecutive expensive estimates park the
relevant n-gram or MTP arm; reprobes back off geometrically to 256 passes. A due
MTP probe takes priority over n-gram; an empty probe backs off so it cannot
monopolise the scheduler. MTP starts at depth one and adjusts within the configured maximum
after consecutive favourable or unfavourable samples. Existing n-gram width
selection, sampling, verification and checkpoint code remain in use.

`QWEN4_TRACE=<path>` emits `spec_econ` events with committed count, baseline,
parked states and MTP depth. Timing noise, output equivalence with MTP and
stochastic sampling, and held-out performance are not yet characterised.

## Raw expert-cache scan bypass: `QWEN4_EXPERT_SCAN_BYPASS=1`

Prefill and checkpoint/tree verification borrow validated GGUF source spans
without admitting or evicting raw-cache metadata. Bypasses do not take or
release cache pins. Ordinary no-checkpoint decode and the public direct MoE
entry point retain normal caching. The span must remain valid for the lifetime
of the model mapping, as for the existing borrowed cache. This is a coarse
scan-protection experiment, not cost-aware admission or page pinning: raw
entries are borrowed pointers and metadata hits do not establish page
residency. Real-model replay, page-fault/load telemetry and matched throughput
are required to evaluate it.

The cache statistics separately count successful **owned dequantizations**, their output bytes and subsequent owned-buffer hits. These count actual calls avoided on that API, not disk I/O. `QWEN4_EXPERT_COST_PROFILE=1` additionally measures monotonic elapsed time inside successful dequantization (excluding allocation); it may include CPU work and source page faults and is not an I/O measurement. The current engine MoE path calls only the borrowed raw API; owned dequantization is exercised by offline fixtures and these counters should remain zero during ordinary raw-only decode. This instrumentation is not cost-aware admission. No runtime load-cost estimate or speedup is inferred from metadata hits; a safe, useful admission policy needs a measured materialization path and explicit fallback/ownership semantics.

### Measuring metadata retention (#4)

Enable `QWEN4_EXPERT_RAW_PROFILE=1` **and** `QWEN4_TRACE=<path>` for diagnostics only. `expert_raw` records pass kind, bypass selection, return code, ordinary raw hits/misses, admissions, evictions, successful bypasses, cache limits, entries and logical bytes. For a scan, `protected_before` counts hot borrowed entries previously touched by profiled ordinary decode; `protected_after` counts surviving members of that same set, not replacements with the same key. Start tracing before warming decode. Discard failed passes. Compare decode hits divided by hits plus misses before and after the scan, separately from the survival fraction. A zero denominator is unmeasured. Profiling walks the cache on scans; collect throughput with profiling and tracing off. No pointers, prompt bytes or weight data are emitted by this event.

Only effective snapshots count: null or out-of-range snapshots ignored by the forward API do not select bypass. A raw cache hit or bypass of an existing key requires the same borrowed source address, quantization type and byte length. Never rebind a key or mix in an owned buffer. A failed pass can still touch cache state; restart the measurement rather than interpreting later retention in that run.

`make check-expert-raw-trace` checks the real forward entry points with an empty model, including failed-pass cleanup. `check_cpu` exercises actual admission under pressure, a live pin, eviction and re-admission of the same key, mismatched source and ownership, and a no-pressure control. These are not long-prefill measurements.

## Exact verify reuse (#9): offline experiment only

Only the verifier and its synthetic block fixture link `engine.verify.o`. Neither `engine_main` nor `engine_server` contains this switch. The verifier compares off/on by setting `QWEN4_VERIFY_EXPERT_REUSE=1` internally. It considers only 2–15-row checkpoint/tree verification in the per-row CPU fallback, never grouped kernels or ordinary decode. A match requires identical quantized input bytes, expert, all three immutable weight bindings and types, worker and unchanged FP environment in the same block call. It copies the pre-weight expert output and preserves the original accumulation order. Scratch is bounded by 15 × 8 entries and freed before returning.

**The normal target cache excludes this path.** For 2048 × 512 matrices, Q2_K/Q2_K/Q4_K needs `(84+84+144) × 4096` bytes per expert. The largest eligible width (15 × 8 assignments) needs 360 metadata slots and 146.25 MiB, or 202.5 MiB even for three Q4_K matrices. Without an override, the default floor is 256 MiB and at least 1,024 slots. The grouped path therefore wins the dispatch check first. `check-verify-reuse` tests that boundary with real synthetic Q2_K/Q4_K calls. A smaller cache can demonstrate correctness but cannot establish a normal-cache speedup. Production benefit would require a separately validated grouped-kernel design.

`bash scripts/project-env.sh make GPU_BACKEND=none NPU_BACKEND=none verify-model-exact` builds only. The comparator targets the original Q2_K/Q2_K/Q4_K experts and full Q8_0 head, **not** RCO8 or other mixed variants. The ordinary and explicitly constrained (24 entries, 12 MiB) cases are distinct. The tool compares reuse off against on for routed inputs, IDs and weights in block order, logits, greedy IDs, recurrent/PLE/KV state, checkpoints and replay. It checks every assignment, rejects skipping more than the duplicate assignments and reports `reuse_exercised=no` if nothing was skipped. This compares corresponding runs, not different batch shapes. Neither a parity pass with no skips nor one ordered timing pair proves a gain. The synthetic fixture is not a full-model result.

`scripts/verify-exact-guard.py` is a child guard, not a service controller or a security boundary. **No verifier command is enabled in the Sigma window dispatcher.** Do not run full-model checks without a separately reviewed, budgeted and authorized isolation/restoration window.

- The controller must serialize model work, verify shard provenance and storage mapping, pin the approved `--binary-sha256` and `--io-device` (major:minor), and enforce CPU affinity, deadline, drain and restoration. The guard checks the supplied identity and limits; it does not establish their provenance.
- Inside the launcher's `qwen4-bench-*.service` cgroup the guard checks at most 24 GiB RAM, zero swap and at most 160 MB/s and 3,000 read IOPS on the named device. It checks for a loaded, inactive Sigma service with no main PID, no known model process and no listener on port 9932 before executing the checked ELF by descriptor. Those checks are snapshots, not ongoing monitoring.
- Use canonical absolute paths: a verifier under the project scratch `build/`, three distinct shards, and two new evidence files directly in an owner-only `TMPDIR` under project scratch `runs/` with at least 512 MiB free. Evidence contains private binary activations and state. Files are created exclusively, mode 0600; treat incomplete files as failed evidence.

Offline policy and cache fixtures are part of `bash scripts/project-env.sh
make check-offline`; none opens `/dev/aipu`. The [held-out CPU procedure](benchmarks/portable-cpu/README.md) requires a separately authorised isolated model window.
