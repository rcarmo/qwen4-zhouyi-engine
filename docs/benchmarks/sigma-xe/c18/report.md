# Sigma Iris Xe MoE: one submission per block

The best local checkpoint, `a17fb7630ae5db697277bd3bb30881cb1fa9a1e4`, cut held-out 128-row Xe MoE wall time to **99.8 ms**, versus **128.9 ms** for the prior tuned Xe version and **115.9 ms** for matched CPU. Xe won all three held-out aggregate pairs, by **11.7–17.9 ms** (median paired lead **13.8 ms**). The aggregate is the mean of the per-process block medians for layers 0 and 36, then the median across three alternating process pairs.

## What changed

- Import one layer's three GGUF weight spans for a single submission, then release them when the fence signals. The 256-expert span totals 312 MiB before page alignment. No persistent weight cache and no weight upload.
- Unroll four-token shader loops with uniform tail guards. Retain packed integer dots and the existing four-token tile.
- CPU routing, shared expert, result readback, and CPU weighted reduction are unchanged. GPU reduction and GGML tiled `MUL_MAT_ID` were not tested in this round.

## Held-out 128-row results

Each value is the median of the three per-process medians, in milliseconds. The aggregate statistic above is computed per process, so it need not equal the mean of these individual columns.

| Block | CPU wall | Prior Xe wall | Tuned Xe wall | Tuned device time |
|---|---:|---:|---:|---:|
| 0 | 122.7 | 124.7 | 90.0 | 41.1 |
| 36 | 107.9 | 133.2 | 109.0 | 61.2 |

No latency guardrail regressed relative to the prior Xe implementation. This is not a win over CPU at every shape or block. Results cover isolated MoE block latency, not end-to-end inference. The held-out token IDs were `26301 + 733 × row_index`, fixed before the trial. All held-out parity pairs passed with maximum absolute error `9.52e-8` (limit `3e-5`); offline, fallback, and generated SPIR-V checks also passed. Peak experiment cgroup usage was 1.91 GiB, without swap.

## Trial outcomes

| Trial | Change | Paired improvement vs then-best | Decision |
|---|---|---:|---|
| 1 | Eight-submit baseline `d1dffe0` | — | Baseline |
| 2 | Four submissions, 64 experts each | +18.2 ms | Keep |
| 3 | Two submissions, 128 experts each | +13.3 ms | Keep |
| 4 | One transient window, 256 experts | +18.1 ms | Keep |
| 5 | Phase-specialized pipelines | +2.1 ms | Below 5 ms gate |
| 6 | Vectorized Q8_K packing | +0.1 ms | Below gate |
| 7 | 16-lane workgroups | −1.8 ms | Reject |
| 8 | Eight-token Q4_K down tiles | +2.8 ms | Below gate |
| 9 | Guarded tile unrolling | +5.4 ms | Keep |
| 10 | Held-out vs prior Xe and CPU | +29.2 ms vs prior Xe | Confirm incumbent |

This completes the 10-trial follow-up. It establishes a win over CPU on the agreed aggregate. It does not establish a hardware peak. Preserve `a17fb76` in the isolated worktree; nothing was merged, pushed, or deployed. Both production inference services stayed stopped. Retained review patches: `patches/002.patch`, `003.patch`, `004.patch`, `009.patch`; raw evidence: `raw/010/heldout-summary.json` and `evidence/`.
