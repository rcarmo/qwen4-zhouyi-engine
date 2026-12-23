# Sigma Iris Xe MoE: overlap and direct reduction

The retained checkpoint, `48d5ae721dd8bcd751f18143fece0a98cddf1b4f`, took **67.9 ms** in the held-out 128-row MoE benchmark, against **93.5 ms** for the prior Xe checkpoint `a17fb76` and **108.9 ms** for matched CPU. All three paired runs improved over prior Xe by 23.7–31.5 ms, and beat CPU by 37.4–44.0 ms. Median paired gains were **25.1 ms** and **41.0 ms**, respectively.

## Retained changes

- Submit the routed Xe work before running the shared expert on CPU. Wait for the fence before inspecting device results or releasing the weight imports. This saved 24.3 ms median paired on the fixed 128-row fixture.
- Reduce directly from the coherent mapped output after the fence. This removed an intermediate host copy and saved 12.0 ms median paired in its own comparison. Keep the CPU's top-k accumulation order and validate final results. The two fixed-fixture gains are separate comparisons and should not be added to the held-out result.
- Keep one transient full-layer import and one GPU submission per MoE block. CPU routing and the shared expert are unchanged mathematically. GPU-side weighted reduction passed parity but was 6.6 ms slower in its paired trial.

## Held-out results

Each value is the median of three process medians, in milliseconds. The aggregate above takes the mean of the per-process block medians for layers 0 and 36 at 128 rows, then the median across process pairs. Both Xe checkpoints used the same fixtures, real CIX Q2_K/Q4_K weights, zero-copy Btrfs reflink imports, and four P-cores. The held-out token IDs were `1597 + 967 × row_index`, fixed before the trial. `submit_wait_ms` includes the overlapping CPU callback for the retained path and is not a GPU-only timing.

| Block | Rows | CPU wall | Prior Xe wall | Retained Xe wall | Retained device time |
|---|---:|---:|---:|---:|---:|
| 0 | 16 | 17.4 | 27.7 | 22.6 | 12.9 |
| 0 | 32 | 33.3 | 40.7 | 34.5 | 21.8 |
| 0 | 64 | 57.2 | 51.9 | 42.3 | 27.2 |
| 0 | 128 | 105.7 | 88.0 | 62.6 | 38.5 |
| 36 | 16 | 18.2 | 20.7 | 17.3 | 7.6 |
| 36 | 32 | 30.1 | 30.9 | 25.3 | 14.5 |
| 36 | 64 | 55.1 | 54.4 | 41.1 | 25.9 |
| 36 | 128 | 112.2 | 102.5 | 73.3 | 53.2 |

All timed held-out comparisons passed. Maximum absolute error was `6.48e-8` against a `3e-5` limit. The retained variant passed offline, fallback, shader reproducibility and small-batch latency checks. The experiment cgroup peaked at 1.97 GiB without swap. Xe won both 128-row blocks but not every smaller case.

## Ten bounded trials

| Trial | Change | Median paired gain vs then-best | Decision |
|---|---|---:|---|
| 1 | Unmodified `a17fb76` | — | Baseline |
| 2 | First overlap implementation | — | Build failed: local name collision |
| 3 | CPU shared expert overlaps routed Xe | +24.3 ms | Kept |
| 4 | GPU-side weighted reduction | −6.6 ms | Rejected |
| 5 | Reduce directly from mapped GPU output | +12.0 ms | Kept |
| 6 | Parallel fused CPU reduction | +2.2 ms | Below 5 ms gate |
| 7 | Eliminate three reduction barriers | +0.7 ms | Below gate |
| 8 | Use only two overlapping CPU workers | −5.5 ms | Rejected |
| 9 | Schedule token tiles before output rows | −0.5 ms | Rejected |
| 10 | Held-out vs prior Xe and CPU | +25.1 ms vs prior Xe | Confirm incumbent |

The 10-trial round is complete. These measurements cover isolated MoE blocks, not full-model prefill or agentic decode. A hardware peak and comparison against GGML tiled `MUL_MAT_ID` are unverified. The next promotion gate is measured end-to-end prefill at realistic batch sizes with CPU fallback for small batches, unchanged greedy output and MTP replay, and no service deployment during tests.

The local checkpoint is in the isolated `src/` worktree. Retained patches: `patches/003.patch` and `patches/005.patch`. Raw evidence: `raw/010/heldout-summary.json` and `evidence/`. Nothing was merged, pushed, or deployed. Both production inference services stayed stopped.
