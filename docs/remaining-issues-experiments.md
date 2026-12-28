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

Offline policy and cache fixtures are part of `bash scripts/project-env.sh
make check-offline`; none opens `/dev/aipu`. The [held-out CPU procedure](benchmarks/portable-cpu/README.md) requires a separately authorised isolated model window.
