# Sigma Iris Xe benchmark archive

The fastest verified MoE checkpoint is `48d5ae721dd8bcd751f18143fece0a98cddf1b4f`. It is an ancestor of this `xe` branch. The engine does not dispatch the tuned MoE kernel during inference; the measurements below are for isolated MoE blocks, not full-model prefill or decode.

| Round | Change | Held-out Xe at 128 rows | Matched CPU |
|---|---|---:|---:|
| [C17](c17/report.md) | Packed dots and four-token tiling | 131.4 ms | 122.8 ms |
| [C18](c18/report.md) | One weight window and submission per block | 99.8 ms | 115.9 ms |
| [C19](c19/report.md) | CPU shared expert overlaps Xe; direct reduction | 67.9 ms | 108.9 ms |
| [C20](c20/report.md) | New route fixture; no geometry change retained | 70.7 ms | 110.6 ms |

Use the reports for within-round comparisons. The route fixtures differ across rounds. Each round includes its trial receipts, logs, candidate patches and held-out benchmark source. The C19 and C20 timed fixtures use the batch API when present; `tools/xe_moe_bench.c` is the earlier standalone harness and does not exercise the same overlap path.

- [Checkpoint sources](checkpoint/SOURCES.txt) and [SHA-256 checksums](checkpoint/SHA256SUMS) identify the original CIX shards and separate MTP sidecar. The weights are not stored in Git.
- The [CPU agentic run log](agentic-cpu/results.log) records the three-turn CIX MTP2 and ranked adaptive n-gram test.
- See [Sigma verification](../../sigma-xe.md) for build and CPU test commands. Run hardware checks only by request. No service changes are needed for offline checks.
