# Sigma Iris Xe MoE: per-expert looping and 2D multi-row tiling

The retained checkpoint, `67f2cf483c4e70957ce680181d847232c18c826f`, cut held-out 128-row MoE block latency to **57.7 ms**, down from **74.4 ms** for the prior Xe checkpoint `48d5ae7` and **108.8 ms** for matched AVX-VNNI CPU (1.29× faster than prior Xe; 1.89× faster than CPU). Across the three alternating process pairs on unseen routes, `67f2cf4` saved **15.2–16.7 ms** over `48d5ae7` (median **16.1 ms**) and led CPU by **49.5–51.3 ms** (median **51.1 ms**). All eight tested shapes (16–128 rows on blocks 0 and 36) beat both `48d5ae7` and matched CPU. These measurements cover isolated MoE blocks, not full-model prefill or decode.

## Bottlenecks identified in `48d5ae7`

1. Splitting routed assignments at `TILE = 4` produced 341 tiles for 193 unique experts on block 0 and 327 tiles for 157 unique experts on block 36 at 128 rows, re-reading 43–52% of active expert weights across separate workgroups.
2. Computing a single output row per workgroup launched up to 698,368 Phase 2 (`down`) workgroups per block, re-reading `Q8_K` intermediate activations 2,048 times per routed token and writing scalar 4-byte outputs.
3. Compiling all three MoE phases as a single unspecialised shader tied register and shared-memory allocation across `gate/up`, activation quantisation, and `down`.

## Retained design (`005.patch`, commit `67f2cf4`)

- Group all tokens routed to each active expert in ascending expert order so PPGTT 4 KiB page accesses stay sequential, and loop over those tokens in 4-token chunks inside one workgroup.
- Specialise three Vulkan compute pipelines via `constant_id = 0` (`gate/up`, `quantise`, `down`) while keeping a single command-buffer submission per MoE block.
- Tile **2 output rows per workgroup** in Phase 0 (`Q2_K` `gate` and `up`, `256 × active_experts` workgroups), reusing each `Q8_K` input load across four dot products (`2 rows × gate/up`).
- Tile **4 output rows per workgroup** in Phase 2 (`Q4_K` `down`, `512 × active_experts` workgroups), hoisting all four rows' `Q4_K` weights and scales outside the token loop so each active expert's `down` weights are read once from memory, `Q8_K` intermediate reads drop 4×, and outputs store as aligned `vec4` vectors.

## Held-out results (`6701 + 1607 × row_index`)

Each entry is the median across three process medians, in milliseconds.

| Block | Rows | Matched CPU wall | Prior Xe (`48d5ae7`) | New Xe (`67f2cf4`) | New Xe device | Paired gain vs `48d5ae7` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 23.9 ms | 25.2 ms | **21.4 ms** | 10.6 ms | +4.0 ms |
| 0 | 32 | 30.9 ms | 37.8 ms | **30.7 ms** | 19.9 ms | +7.5 ms |
| 0 | 64 | 56.6 ms | 43.8 ms | **35.7 ms** | 22.2 ms | +8.5 ms |
| 0 | 128 | 109.0 ms | 64.8 ms | **49.3 ms** | 30.6 ms | +15.5 ms |
| 36 | 16 | 18.7 ms | 17.8 ms | **15.2 ms** | 6.2 ms | +2.5 ms |
| 36 | 32 | 31.7 ms | 26.0 ms | **22.4 ms** | 11.4 ms | +3.6 ms |
| 36 | 64 | 71.6 ms | 42.5 ms | **35.2 ms** | 21.8 ms | +7.3 ms |
| 36 | 128 | 109.4 ms | 82.2 ms | **66.7 ms** | 43.8 ms | +16.6 ms |

## Campaign trials

| Trial | Commit | Change | Median paired gain vs current best | Verdict |
|---:|---|---|---:|---|
| 001 | `48d5ae7` | Baseline measurement (70.5 ms median on fixed fixture) | — | Baseline |
| 002 | `e160455` | Prefer `HOST_CACHED_BIT` memory type on host-pointer import | −1.3 ms | Discard |
| 003 | `0431c0c` | `subgroupAdd` reduction and uniform `Q4_K` scale header loads on 1-row kernel | −4.2 ms | Discard |
| 004 | `4e09606` | One workgroup per active expert-row, looping 4-token chunks (`ROWS = 1`) | +4.2 ms | Below 5 ms gate |
| 005 | `67f2cf4` | Per-expert token loop + 2×/4× multi-row output tiling + phase-specialised pipelines | **+6.4 ms** | **Keep** |
| 006 | `45671d5` | Longest-first tile sort (`qsort`) + 1-barrier `subgroupAdd` on `67f2cf4` (thrashed 4 KiB PPGTT TLB) | −6.8 ms | Discard |
| 007 | `1a22a53` | 16-token ascending batch cap + OpenMP post-fence reduction (+6.9 ms on block 36) | +3.3 ms | Below 5 ms gate |
| 008 | `848a4b1` | Bit-packed 8-row `Q4_K` `down` tiling (`ROWS_P2 = 8`) + 16-token cap | −3.7 ms | Discard |
| 009 | `b212023` | 8-token `Q2_K` Phase 0 tile (`TILE0 = 8`) + 32-lane Phase 1 quantisation | −10.7 ms | Discard |
| 010 | `67f2cf4` | Held-out route verification vs `48d5ae7` and matched CPU | **+16.1 ms** vs `48d5ae7` | **Verified** |

## Verification and remaining risks

All ten trials passed `check-offline`, `check-xe-fallback`, SPIR-V validation, and 24 paired CPU parity checks per run. Maximum absolute error on held-out routes was `1.20e-7` against the `3e-5` ceiling. Peak cgroup memory was 2.11 GiB (`oom_kill = 0`), with zero submission errors. Both Sigma inference services stayed stopped, and nothing was merged, pushed, or deployed.

In Trial 007 (`1a22a53`), capping extreme hot-expert tiles at 16 tokens in ascending expert order plus OpenMP post-fence reduction saved a further 6.9 ms on block 36 (3.3 ms overall median over `67f2cf4`), below the 5 ms incremental retention threshold. Next, integrate `67f2cf4` behind an opt-in prefill batch threshold and measure end-to-end full-model prefill and greedy/MTP parity, or compare against GGML's resident-buffer `MUL_MAT_ID` to bound remaining hardware headroom.
