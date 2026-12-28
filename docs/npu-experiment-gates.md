# CIX NPU experiment gates

Review of GitHub issues [#5](https://github.com/rcarmo/qwen4-zhouyi-engine/issues/5) and [#6](https://github.com/rcarmo/qwen4-zhouyi-engine/issues/6), against main `7c9f2df` on 28 December 2026. The [tracker](../plan.md) records the interrupted job and current quarantine. **Do not open `/dev/aipu`, retry a job, start the NPU service, unload the driver or free job-owned buffers until an independently authorised recovery establishes quiescence.** A mock test is not a hardware recovery or coherency proof.

## Quick-win candidates (#5)

None of the performance changes is enabled. Each requires its own default-off flag, offline correctness and quarantine tests, then job-latency and representative end-to-end measurements after recovery:

- **Scoped invalidate:** establish the loaded driver's descriptor and cache-line semantics first. The logical output span differs by kernel and includes both fused gate/up outputs. Interior addresses, alignment and preserving neighbouring dirty data need proof. Whole-buffer invalidate failure now propagates and quarantines in the mock-tested runtime path; scoped boundaries, full-output poison and hardware parity are still required.
- **Skip allocation memset:** defer. Zeroing currently covers requested data, load overhang and page padding. Audit every device-read buffer and prove all bytes initialized before use with nonzero-pattern mock mappings; partial strip-boundary poisoning is not a full write-before-read proof.
- **Wait strategy:** repeated interrupted `QUERY_STATUS` calls must not evade the deadline. Loss of status or timeout must retain pins and quarantine, and a retired exception must not be confused with an unknown job. A userspace deadline cannot bound a blocking ioctl: verify the *loaded* driver's contract before considering `WAIT_STATUS` or busy polling.
- **Worker affinity:** the worker also packs and runs routed work, so pinning it to an A520 is not automatically beneficial. Respect the process's original allowed cpuset and topology, fail safely on missing or ambiguous topology and affinity errors, and measure contention and prefill separately.

The available on-disk driver and the loaded module were not shown to have identical builds during the incident. Do not assume documentation for one proves the other's behaviour.

## Expert residency (#6)

[The I6 report](benchmarks/cix-i6.md) compares the same 1,242-token input twice: CPU 48.62/73.39 tok/s and default 18-per-layer NPU 58.63/58.85 tok/s. The spread is large and this is **not** a three-way comparison. The later 8K tests in `plan.md` compare NPU against NPU plus Mali sparse work, with load and output-drift caveats; they do not supply a CPU/NPU/Mali-only table. No go/no-go on WBUF performance follows from these numbers.

[`tools/residency.py`](../tools/residency.md) is a tested hypothetical simulator for normalized route histograms at 18, 64, 112 and 160 entries per layer. No committed producer of actual expert-ID traces was identified; synthetic tests are not measured hit rates. At the existing packed stride, reserving 64/layer alone exceeds the current 3 GiB contiguous ASID0 address bound. A WBUF/SLOT design would need independently proven addressing, coherence, ownership and cleanup, not merely enough host RAM.

After recovery, collect complete, parity-checked route captures and matched CPU, NPU and Mali-only prefill samples on the same quantization and representative prompts. Record hit-rate and performance numbers and a go/no-go before prototyping; until then #6 remains open.
