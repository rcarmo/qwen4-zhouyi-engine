# Sigma Iris Xe & x86_64 benchmark archive

This directory archives the bounded Iris Xe MoE kernel tuning campaigns (`C17`–`C20`, `C23`–`C24`, `C28`, `C32`, `C36`, `C40`) and the end-to-end CPU and `--xe` agentic inference benchmarks (`C07a`, `C27`–`C40`) on Sigma (Intel Core i5-1340P, 4 P-cores `0,2,4,6` + 8 Gracemont E-cores `8..15`, Iris Xe RPL-P `8086:a7a0`, Mesa 26.2.7 / `i915`).

[C116: 12-core RCO8 MoE dispatch](c116/README.md) compares 64 and 128 as the minimum row count for Xe.

[C119: live 128/96/128 comparison](c119/README.md) records why the service keeps the 128-row default.

## Isolated 128-row MoE block progression

| Round | Retained / tested change | Xe at 128 rows | Matched CPU |
|---|---|---:|---:|
| [C17](c17/report.md) | Packed 4×8-bit integer dots and four-token expert tiling | 131.4 ms | 122.8 ms |
| [C18](c18/report.md) | One transient 256-expert weight window and submission per block | 99.8 ms | 115.9 ms |
| [C19](c19/report.md) | CPU shared expert overlaps routed Xe; direct reduction | 67.9 ms | 108.9 ms |
| [C20](c20/report.md) | Workgroup geometry sweep; retained `48d5ae7` | 70.7 ms | 110.6 ms |
| [C23](c23/report.md) | P1-inspired panel alignment and phase sweep; retained `48d5ae7` | 66.2 ms | 110.8 ms |
| [C24](c24/report.md) | Per-expert token loop + 2×/4× multi-row output tiling + phase-specialised pipelines (`67f2cf4`, userptr) | 57.7 ms | 108.8 ms |
| **C28** | **Persistent unified-RAM coherent arenas (`HOST_CACHED` native `VkBuffer`, zero `userptr` / dirty pages)** | **29.5–29.9 ms** (`20.2–22.0 ms` device) | 50.0–102.5 ms |

Use each round's report for paired within-round comparisons; held-out route seeds differ across rounds. Each campaign subdirectory contains its trial receipts (`evidence/`), logs (`raw/`), candidate patches (`patches/`), and held-out benchmark source (`heldout/`).

## End-to-end 3-turn agentic MTP2 + n-gram benchmarks

All runs used the original CIX three-shard `Q2_K` checkpoint and separate `Q8_0` MTP sidecar, `--mtp-draft-max 2 --ngram-n 6 --ngram-m 127 --spec-type ngram-simple,draft-mtp`, `reasoning_effort="low"`, and logical P-cores `0,2,4,6`.

| Run | Mode | Prefill throughput | Decode throughput | Total 3-turn wall | End-to-end tok/s | Log |
|---|---|---:|---:|---:|---:|---|
| C07a baseline | `--cpu-only` (1×1 SIMD, scalar BF16/GDN/QSA/`q2h`) | 6.36–8.59 tok/s | 3.86–4.27 tok/s | 125.7 s (239 out) | 1.90 tok/s | [agentic-cpu/results.log](agentic-cpu/results.log) |
| C27 CPU | `--cpu-only` (multi-row AVX-VNNI/AVX2/F16C, 4×8 BF16, VNNI `q2h`) | 20.4–24.8 tok/s | 11.2–12.7 tok/s | 38.3–39.0 s (187 out) | 4.80–4.89 tok/s | [c27/agentic-cpu.log](c27/agentic-cpu.log) |
| C27 Xe (userptr) | `--xe` (`O_TMPFILE` Btrfs reflink `userptr`, `>= 128` rows) | 19.6–20.6 tok/s | 9.26–12.0 tok/s | 48.7 s (226 out) | 4.64 tok/s | [c27/agentic-xe.log](c27/agentic-xe.log) |
| C28 Xe (unified MoE arena) | `--xe` (persistent `HOST_CACHED` MoE arenas, `>= 16` rows, no reflink) | 26.6 tok/s mean (30.4 tok/s peak) | 10.6–12.5 tok/s | 40.0 s (237 out) | 5.92 tok/s | [c28/agentic-xe-arena.log](c28/agentic-xe-arena.log) |
| C29 CPU (QSA/Engram/GDN/KV) | `--cpu-only` (4P, AVX2/F16C QSA V-accum, lazy 128K KV reset, 4K Engram dedup) | 22.0–26.5 tok/s | 11.1–20.6 tok/s | 35.6 s cold / 16.9 s cached | 4.77 / 13.72 tok/s | [c29/agentic-cpu.log](c29/agentic-cpu.log) |
| C29 Xe (coop dense Q8_0 + MoE) | `--xe` (4P + CIX `F1` coop `dp4a` `Q8_0` + MoE arenas, `1024`-tok chunks) | 37.5 tok/s warm (40.0–45.6 tok/s @ 1K) | 12.2–13.9 tok/s (27.6 tok/s C-edit) | 31.3 s cold / 28.0 s warm / 14.6 s cached | 5.97 / 6.67 / 12.78 tok/s | [c29/agentic-xe.log](c29/agentic-xe.log), [c29/agentic-xe-warm-server.log](c29/agentic-xe-warm-server.log) |
| C30–C32 CPU (12-core 4P+8E + MTP-extend) | `--cpu-only` (auto 4P+8E weighted split + 4× MoE sub-tiling + O(1) 3/4-gram MTP extend) | 32.8 tok/s warm (33.8 tok/s peak) | 13.2–17.1 tok/s (20.4 tok/s C-refactor) | 32.4 s cold / 31.0 s warm (216 out) / 16.8 s cached (232 out) | 5.25 / 6.97 / 13.80 tok/s | [c32/agentic-cpu.log](c32/agentic-cpu.log) |
| C30–C32 Xe (12c 4P+8E + MTP-ext + `subgroupAdd` Xe) | `--xe` (auto 4P+8E + `subgroupAdd` phase-specialised `Q8_0`/MoE + direct `FP32` pack) | 38.1 tok/s warm (39.8–48.6 tok/s @ 0.3–1.34K) | 14.8–18.3 tok/s (16.0 pure prose) | 30.9 s cold / 25.3 s warm / 14.9 s cached | 6.98 / 7.39 / 11.29 tok/s | [c32/agentic-xe.log](c32/agentic-xe.log), [c32/agentic-xe-server.log](c32/agentic-xe-server.log) |
| C34–C36 CPU (`q8_mx4` + `q2k_hsum8` + THP + 0 micro-barriers) | `--cpu-only` (4-col `q8_mx4_vnni`, 8-subblock `q2k`, `MADV_HUGEPAGE`, 12c `shared_expert`) | 44.7 tok/s warm (45.4 tok/s peak) | 17.9 tok/s warm (17.0 pure prose, 20.9 cached, 35.9 peak) | 26.1 s cold / 23.4 s warm (216 out) / 11.5 s cached (232 out) | 6.51 / 9.22 / 20.15 tok/s | [c36/agentic-cpu.log](c36/agentic-cpu.log) |
| C34–C36 Xe (`q8_mx4` + THP + GT-L3 hybrid 50/50 Xe) | `--xe` (unified `HOST_CACHED` arenas incl. `output.weight`, `MADV_HUGEPAGE`, 50/50 `>=384` Xe) | 44.9 tok/s warm (45.8–52.5 tok/s @ 0.3–1.4K; ~57 tok/s trunk) | 18.2 tok/s warm (17.5 pure prose, 21.0 cached, 35.4 peak) | 20.2 s cold / 23.2 s warm / 11.5 s cached | 8.43 / 9.32 / 20.20 tok/s | [c36/agentic-xe.log](c36/agentic-xe.log), [c36/agentic-xe-server.log](c36/agentic-xe-server.log) |
| **C38–C40 Xe Exact (`q4k_quad` + `Q2_K` MTP + `tree2`)** | **`--xe` (bit-exact: 4-row `q4k_quad_vnni`, `Q2_K` `blk.40`, fused `T=2` draft, 2-branch `tree2`)** | **45.4 tok/s warm (46.8 tok/s @ 333 tok)** | **18.0–21.0 tok/s warm (20.7 cached, 31.6 peak)** | **21.3 s cold / 23.2 s warm (216 out) / 11.6 s cached (232 out)** | **7.99 cold / 9.29 warm / 19.97 cached tok/s** | [c40/agentic-xe-exact.log](c40/agentic-xe-exact.log) |
| **C38–C40 Xe `--compact-hc` (`q4k_quad` + `tree2` + `Q8_0` HC)** | **`--xe --compact-hc` (all `HC` matrices in `Q8_0` -> `q8_mx4_vnni`, `69.45 ms` `T=1`, `-212 MB` RSS)** | **48.3 tok/s warm (49.0–52.5 tok/s @ 0.3–1.1K; ~57.1 tok/s trunk)** | **18.8 tok/s cold / 19.6 tok/s cached (19.1 on 128-tok pure prose, 20.9 tool-calls)** | **22.4 s cold (216 out) / 27.5 s warm (320 out!) / 11.1 s cached (216 out)** | **9.63 cold / 11.65 warm / 19.41 cached tok/s** | [c40/agentic-xe-compact-hc.log](c40/agentic-xe-compact-hc.log), [c40/agentic-xe-compact-hc-server.log](c40/agentic-xe-compact-hc-server.log) |

Warm short-prompt decode logs (`--repeat-warm 1`, 4 P-cores): [MTP-off 10.75 tok/s](c27/decode-mtp-off.log) and [MTP2 10.87 tok/s](c27/decode-mtp-on.log).

- [Checkpoint sources](checkpoint/SOURCES.txt) and [SHA-256 checksums](checkpoint/SHA256SUMS) identify the original CIX shards and separate MTP sidecar. Weight files are not stored in Git.
- See [Sigma verification](../../sigma-xe.md) for build, CPU, and opt-in hardware check commands.
