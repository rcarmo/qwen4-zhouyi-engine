# Sigma Iris Xe & x86_64 benchmark archive

This directory archives the bounded Iris Xe MoE kernel tuning campaigns (`C17`–`C20`, `C23`–`C24`, `C28`) and the end-to-end CPU and `--xe` agentic inference benchmarks (`C07a`, `C27`–`C29`) on Sigma (Intel Core i5-1340P, 4 P-cores `0,2,4,6`, Iris Xe RPL-P `8086:a7a0`, Mesa 26.2.7 / `i915`).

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
| **C29 CPU (QSA/Engram/GDN/KV)** | **`--cpu-only` (AVX2/F16C QSA V-accum, lazy 128K KV reset, 4K Engram dedup, O(1) cache)** | **22.0–26.5 tok/s** | **11.1–20.6 tok/s** | **35.6 s cold / 16.9 s cached** | **4.77 / 13.72 tok/s** | [c29/agentic-cpu.log](c29/agentic-cpu.log) |
| **C29 Xe (coop dense Q8_0 + MoE)** | **`--xe` (CIX `F1` coop async `dp4a` `Q8_0` + MoE arenas, `1024`-tok chunks)** | **37.5 tok/s warm (39.5 tok/s peak; 40.0–45.6 tok/s @ 1K)** | **12.2–13.9 tok/s (27.6 tok/s C-edit)** | **31.3 s cold / 28.0 s warm / 14.6 s cached (187 out)** | **5.97 cold / 6.67 warm / 12.78 cached tok/s** | [c29/agentic-xe.log](c29/agentic-xe.log), [c29/agentic-xe-warm-server.log](c29/agentic-xe-warm-server.log) |

Warm short-prompt decode logs (`--repeat-warm 1`, 4 P-cores): [MTP-off 10.75 tok/s](c27/decode-mtp-off.log) and [MTP2 10.87 tok/s](c27/decode-mtp-on.log).

- [Checkpoint sources](checkpoint/SOURCES.txt) and [SHA-256 checksums](checkpoint/SHA256SUMS) identify the original CIX shards and separate MTP sidecar. Weight files are not stored in Git.
- See [Sigma verification](../../sigma-xe.md) for build, CPU, and opt-in hardware check commands.
