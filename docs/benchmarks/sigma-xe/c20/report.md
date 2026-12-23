# Sigma Iris Xe MoE: workgroup geometry

The ten-trial geometry round retained `48d5ae721dd8bcd751f18143fece0a98cddf1b4f`. No candidate cleared the 5 ms paired improvement gate. On a new held-out route fixture at 128 rows, the incumbent took **70.7 ms** versus **110.6 ms** on matched CPU (1.56× speedup). The median paired CPU lead was **38.2 ms**. Incumbent median GPU device time was 48.1 ms.

## Trials

| Trial | Change | Median paired gain vs incumbent | Result |
|---|---|---:|---|
| 1 | Unmodified `48d5ae7` | — | Baseline: 64.0 ms median on the fixed fixture |
| 2 | One SIMD16 subgroup per output | +4.6 ms | Below 5 ms gate |
| 3 | Four SIMD8 outputs per workgroup | −10.5 ms | Reject |
| 4 | Two SIMD16 outputs per workgroup | +2.3 ms | Below gate |
| 5 | Full SIMD32 subgroup reduction | −5.5 ms | Reject |
| 6 | Two SIMD16 outputs for Q4_K down only | −3.9 ms | Reject |
| 7 | Two-token tiles for Q2_K gate/up only | +4.6 ms | Below gate |
| 8 | Pack independent activation quantizations into active lanes | −0.5 ms | Reject |
| 9 | SIMD16 plus two-token gate tiles | +2.6 ms | Below gate |
| 10 | Single-output SIMD16 on held-out routes | −1.5 ms | Reject; block 0 regressed by 7.1 ms |

All timed runs passed CPU parity. Held-out maximum absolute error was `8.48e-8` against a `3e-5` limit. The held-out IDs were `4271 + 1409 × row_index`, fixed before the comparison. The aggregate takes the per-process mean of the two 128-row block medians, then the median of three alternating process pairs. Both variants used the original CIX weights, anonymous Btrfs reflink imports, and four P-cores. Both LAN services stayed stopped. Nothing was merged, pushed, or deployed.

The geometry sweep did not find another material gain. Full-model prefill and the GGML tiled `MUL_MAT_ID` comparison remain unmeasured. Measure those before spending another round on workgroup geometry. Raw runs and receipts are in `raw/` and `evidence/`; no new candidate patch was retained.
