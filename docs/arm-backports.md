# ARM/CIX backport candidates from `xe`

Backport the shared checkpoint and MoE fixes first. The original CIX weights passed the x86 tests on Sigma. Native AArch64/SVE2 and live Zhouyi tests have not run against this branch. Keep the existing ARM CPU and NPU kernels as the baseline.

| Priority | Candidate | What to bring over |
|---|---|---|
| 1 | Checkpoint binding and IQ4_NL PLE | Use the GGUF tensor type and checked span when binding embeddings, PLE and projection matrices (`src/gguf.c`, `src/engine.c`, `src/layers.c`). Include the IQ4_NL decoder and codebook. `src/quant_x86.c` contains portable type dispatch and dequantisation despite its filename. Extract the CIX formats and the tests they need; keep the existing SVE paths for Q8_0 and K-quants. |
| 2 | Routed MoE strides and cache unwind | Derive the gate, up and down expert strides from their own GGUF types. Take the single-row, grouped and tiled fixes together, including release of partially acquired cache entries and error propagation (`engine.c`, `layers.c` and their headers). Keep the live routed packer gated to Q2_K gate/up and Q4_K down; keep the existing Q8_0 checks on dense NPU projections. |
| 3 | Regression tests and CPU-only operation | Bring over split layer 36, constrained-cache, partial-acquire and replay cases from `tools/check_cpu.c` and real quant rows from `tools/check_cix_quant.c`. Keep the greedy reference IDs and BF16 accumulation order. Consider the explicit `--cpu-only` override and workspace build paths in a separate tooling change. The fallback Zhouyi declarations are for mock tests only; live builds must use the installed `armchina_aipu.h`. |

Leave `src/quant_simd.*` AVX/F16C/VNNI dispatch, the `#if defined(__x86_64__)` blocks in `src/quant.c` and `src/layers.c`, Sigma's CPU affinity policy, Vulkan/SPIR-V (`src/xe_*`), and Btrfs reflink imports (`QWEN4_HAVE_XE` in `src/gguf.c` and `src/engine.c`) on `xe`. The MTP recipe and Armv9.2 SVE2/NEON multi-row kernels already exist on CIX; reuse the parity checks and exact sidecar rather than changing the CIX service settings.

## Verify on CIX before merging

1. Use the same three-shard Q2_K trunk and separate Q8_0 sidecar listed in [the Sigma runbook](sigma-xe.md). Build on AArch64 with `ENABLE_XE=0`; run `bash scripts/project-env.sh make all check-offline check-shards MODEL_DIR=/path/to/CIX-checkpoint`. Verify the 882-tensor inventory, split layer 36, and the original greedy and replay fixtures. Run the quant oracle against a native build of the pinned GGML revision with generic dot symbols exported.
2. Compare CPU-only target and MTP2 runs using `--repeat-warm 1`, including default Q4_K draft experts, `QWEN4_MTP_KEEP_Q8_EXPS=1`, and `QWEN4_MTP_Q2K_EXPS=1`. For `Hi`, check token IDs `11 271 40 1044 4313 310 958 279`. On the `Hello, world! 1` prefix replay, check five reused prompt tokens and record MTP accepts and replays. Compare native SVE2 prefill and decode rates to the original CIX branch at the same affinity and context.
3. With the vendor UAPI and an authorised maintenance window, run `hw-m1`, `hw-m2-replay DUMP_DIR=…` with the known-good capture, and `hw-prefill`. Verify the original routed layout, nonzero dense and routed NPU counters on supported shapes, and CPU fallback on unsupported layouts. Compare output and prefill timings to the known-good build before changing any service.
