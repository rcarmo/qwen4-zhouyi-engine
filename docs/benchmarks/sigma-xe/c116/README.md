# C116: 12-core MoE dispatch on Sigma, 26 December 2026

Keep `QWEN4_XE_MOE_MIN_ROWS=128` for now. At 64 rows the lower threshold was slower when alternating paths but slightly faster after warm-up. Test **96** against 128 in the next service window. That avoids routing all experts to Xe at 64–95 rows. It selects the same cooperative path as 64 at 96–127 rows. Neither setting changes the dispatch at 128 or above.

## Block timings

The table shows the median of `100 × (1 − ms64 / ms128)` across paired block calls. Positive values mean less time at threshold 64. Wins count pairs where `ms64 < ms128`. The 63- and 128-row controls use the same path under both settings.

| Rows | Alternating reduction | Wins | Warm reduction | Wins |
|---:|---:|---:|---:|---:|
| 63 | +0.6% | 175/320 | -0.1% | 17/40 |
| 64 | -22.2% | 125/320 | +3.9% | 27/40 |
| 80 | +7.0% | 187/320 | +6.6% | 31/40 |
| 95 | +25.6% | 241/320 | +6.6% | 32/40 |
| 96 | +13.6% | 201/320 | +20.0% | 40/40 |
| 112 | +21.8% | 320/320 | +24.7% | 40/40 |
| 127 | +24.1% | 320/320 | +27.8% | 40/40 |
| 128 | +0.5% | 181/320 | +0.2% | 25/40 |

At 64 rows, threshold 64 won only 1/160 pairs when 128 ran first, against 124/160 when 64 ran first. Inputs also varied with order. At 96 rows it won 160/160 and 41/160 respectively. The second sweep repeated each input in both orders. At 96, 112 and 127 rows the cooperative path won all 120 warm pairs. The 112- and 127-row results held in all 640 alternating pairs too.

These are isolated `engine_run_block_moe` calls, including routing, shared expert and reduction. Inputs are token embeddings, not the activations of a complete forward pass. The results do not measure HTTP latency or generation quality. No service restart or runtime change was made.

## Checks and inputs

- [Alternating](alternating.csv), `d05a03c`: all 40 RCO8 blocks individually in order `(17 × i + 7) mod 40`. After one warm-up pair per size, run eight timed pairs with rotating sizes and alternating order. All 2,560 comparisons passed, maximum absolute difference `3.461e-7` or less. All 2,880 expected Xe submissions including warm-up used the arena.
- [Steady](steady.csv), `fc7b7f4`: blocks 0, 19, 36, 4, 24, 12, 39, 28, 8 and 16. Use two new ranges of token IDs, each in both orders. For each path discard three calls and average the next three. Compare the final outputs. All 320 comparisons passed, maximum absolute difference `1.363e-7` or less. All 1,920 expected Xe submissions used the arena.
- The fixture rejects non-finite results, absolute differences of `3e-5` or more, unexpected dispatch counts and CPU fallback. `first` is the threshold run first, `gate` is the gate/up quantisation and `ms128` and `ms64` are elapsed milliseconds. The Q4_K gate/up blocks are 19, 21, 25, 27, 32, 33, 38 and 39. The rest use Q2_K. All down projections use Q4_K.

## Repeat one block

Build from the engine checkout. Set `VULKAN_INCLUDE` to the SDK include directory if needed. Set `MODEL` to the RCO8 directory. The opt-in fixture maps the shards read-only and binds one MoE block per process. Run blocks serially on an idle host. Each scope peaked below 1 GiB on Sigma.

```bash
export BUILD_CONFIG=sigma-threshold
bash scripts/project-env.sh make ENABLE_XE=1 VULKAN_INCLUDE="${VULKAN_INCLUDE:-}" xe-moe-threshold
export OMP_NUM_THREADS=12 OMP_DYNAMIC=false GOMP_SPINCOUNT=20000
export GOMP_CPU_AFFINITY='0 2 4 6 8 9 10 11 12 13 14 15' QWEN4_COMPACT_HC=1
run_block() {
    local block=$1; shift
    systemd-run --user --scope --quiet -p MemoryMax=2200M -p MemorySwapMax=0 \
        bash scripts/project-env.sh exec bash -c 'exec "$QWEN4_BUILD_DIR-xe/xe_moe_threshold" "$@"' \
        _ "$block" "$MODEL"/Qwen4-35B-A3B-Q2_K-RCO8-0000{1,2,3}-of-00003.gguf "$@"
}
run_block 0
run_block 0 --steady
```
