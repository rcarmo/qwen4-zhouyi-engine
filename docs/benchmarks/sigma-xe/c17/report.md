# Sigma Iris Xe MoE tuning

Packed 4×8-bit integer dots and four routed tokens per weight tile were the best tested configuration for zero-copy Q2_K/Q4_K MoE. On held-out routes at 128 rows, the original Xe prototype took 380.2 ms and the tuned shader took 131.4 ms (2.89× faster). The matched CPU took 122.8 ms by the same aggregate metric. The Xe path stays out of inference.

## Held-out results

Each value is the median of three process medians, in milliseconds. Each process paired CPU and Xe. The primary metric is the median across processes of the mean of the two 128-row Xe block medians, which need not equal the mean of the individual table entries. Held-out token IDs were fixed before measurement (`1200 + 131 × row_index`). Original CIX weights, four P-cores, AVX-VNNI CPU, and anonymous Btrfs reflink imports were unchanged.

| Block | Rows | CPU wall (tuned-run control) | Original Xe wall | Tuned Xe wall | Tuned Xe device |
|---|---:|---:|---:|---:|---:|
| 0 | 16 | 15.4 | 94.8 | 30.5 | 15.6 |
| 0 | 32 | 30.1 | 126.9 | 46.8 | 27.5 |
| 0 | 64 | 57.9 | 221.0 | 76.5 | 45.7 |
| 0 | 128 | 117.3 | 378.8 | 124.4 | 61.7 |
| 36 | 16 | 14.8 | 60.2 | 26.2 | 11.5 |
| 36 | 32 | 27.4 | 112.5 | 38.9 | 19.2 |
| 36 | 64 | 54.6 | 203.4 | 70.4 | 36.4 |
| 36 | 128 | 121.7 | 382.2 | 138.4 | 81.9 |

Median paired held-out gain: 248.8 ms. Every held-out run passed all 24 CPU parity comparisons; maximum absolute error was `1.50e-7` against the `3e-5` limit. Offline, fallback, and generated SPIR-V checks passed for the retained variants. Disassembly contains `OpSUDot`. Maximum cgroup peak was 2.21 GiB, with swap disabled. Both inference services stayed stopped.

## Recorded trials

| Trial | Change | Verdict | Median paired gain vs then-best |
|---|---|---|---:|
| 1 | Original prototype (`44ad2f7`) | Baseline | — |
| 2 | Aligned word loads and packed integer dots (`01b28db`) | Kept | +246.4 ms |
| 3 | Unconstrained subgroup reduction | Failed parity (`4.42e-5`) | — |
| 4 | Parallel Q8_K requantisation | Rejected | −0.8 ms |
| 5 | Four-token expert tiles (`d1dffe0`) | Kept | +8.4 ms |
| 6 | Required SIMD32 and ordered shuffle reduction | Rejected | −13.1 ms |
| 7 | Two-token tiles | Rejected | −5.5 ms |
| 8 | Eight-token tiles | Rejected | −1.9 ms |
| 9 | Two outputs per workgroup | Rejected | −14.1 ms |
| 10 | Original baseline vs incumbent on held-out routes | Confirmed incumbent | +248.8 ms for incumbent |

The 10-trial limit is exhausted. This is the best configuration found, not a hardware peak. GGML tiled `MUL_MAT_ID` and a matched resident-buffer control were not measured in this campaign. The current kernel already beats the full CPU block on device time at 128 rows. The next comparison should isolate the remaining wall time: the tuned path still uses eight synchronous submissions, copies routed expert outputs to the host, and reduces them on the CPU. Measure a resident-buffer reference and the cost of fewer submissions or on-device reduction before changing inference dispatch.

Best local checkpoint: `d1dffe0ca6b3cba992b6241d3fc6e848dc43e9e6` in the detached `src/` worktree. Retained patches: `patches/002.patch` and `patches/005.patch`. Raw timings and receipts: `raw/` and `evidence/`. Nothing was pushed or deployed.
