# Sigma Iris Xe MoE: P1-inspired packing

Keep `48d5ae721dd8bcd751f18143fece0a98cddf1b4f`. None of the eight candidates cleared the 5 ms paired improvement gate. On fresh routes at 128 rows, the retained kernel measured **66.2 ms** versus **110.8 ms** for matched CPU (1.67×; 41.2 ms median paired lead). This is isolated MoE block latency, not full-model prefill.

## What carried over from P1

The Zhouyi P1 packers arrange codes and scale factors in the order the TEC consumes them, store contiguous gate/up panels, and gather routed input directly into activation slices. This round borrowed aligned code/activation panels, packed-plane reuse, and phase-specific kernels. It did not copy P1's FP16 scale layout or build a resident expert arena: every Xe trial read the original Q2_K and Q4_K weight spans through anonymous Btrfs reflink imports.

| Trial | Change | Median paired gain vs `48d5ae7` |
|---|---|---:|
| 001 | Baseline: 74.8 ms median fixed-fixture latency | — |
| 002 | Reuse a Q2_K code quartet across four planes | −0.5 ms |
| 003 | Align gate/up input activation panels | −2.7 ms |
| 004 | Cooperatively quantise each activation block | −15.9 ms |
| 005 | Reuse a Q4_K vector for both nibble planes | −4.1 ms |
| 006 | Load Q4_K codes and headers as aligned vectors | −5.7 ms |
| 007 | Specialise gate/up, quantise and down separately | −2.3 ms |
| 008 | Generate aligned activation panels for down | +2.1 ms |
| 009 | Vectorise rounding and packed stores for trial 008 | −4.5 ms |
| 010 | Recheck trial 008 on held-out routes | −0.9 ms |

Trial 008 was 0.9 ms slower on held-out routes and regressed block 0 at 64 rows by 5.6 ms. It was not retained. All 10 trials passed offline, Vulkan fallback and CPU parity checks. Held-out maximum absolute error was `5.48e-8` (limit `3e-5`); no submissions failed. Peak cgroup memory was 1.50 GiB. Both inference services stayed inactive, and no code was deployed or pushed.

The held-out fixture used token IDs `5323 + 1021 × row_index`. Each sample was the mean of the per-process 128-row medians for blocks 0 and 36; three serial process pairs alternated candidate and control order. See `raw/`, `evidence/`, and `patches/` for the measurements, receipts and diffs.

Next, compare the same expert shapes with GGML's tiled `MUL_MAT_ID` using resident and file-backed buffers. That would separate layout and kernel gains from the cost of the import path. Full-model prefill remains unmeasured.
