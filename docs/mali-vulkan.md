# Mali-G720 MC10 on CIX P1: Vulkan prefill experiment

**Opt-in.** The I8 dev machine uses adaptive Zhouyi MoE offload and 6% Mali sparse attention alongside the A720 CPU. Dense and recurrent GPU paths were also deployed and measured but are now off. Single-token decode, the expert router and the K-quantized routed experts do not move to Vulkan.

**Long-context follow-up:** the sparse split is not prefill-only. In the 8K test, eight n-gram proposals plus the anchor triggered a full-prefix copy for one GPU row in each QSA layer. [I11](../plan.md#i11--long-context-diagnosis-27-dec-2026) separates this decode cost from prefill and documents why the 32K runs do not establish a speedup. See the [runbook](cix-runbook.md) for reproduction and rollback.

## I8 development configuration and measurements

Build with `bash scripts/project-env.sh make GPU_BACKEND=mali NPU_BACKEND=cix all check-offline mali-mixers`. Run `make GPU_BACKEND=mali hw-mali-mixers` through the same environment for the synthetic GPU/CPU comparisons. This requires PanVK hardware, not the model or the NPU. The fixture requires a successful GPU submission, checks state at interior and boundary snapshots and final output, and checks sparse attention at 8K and 32K against the CPU using 97 projected rows. A CPU fallback alone cannot pass it.

Enable the GPU with `--gpu` (CLI) or `QWEN4_MALI=1` (server). The current machine's `~/.config/systemd/user/qwen4-zhouyi-engine.service.d/dev-i8.conf` sets:

```ini
[Service]
Environment=QWEN4_NPU_MOE_AUTO=1 QWEN4_MALI=1 QWEN4_MALI_QSA=1 QWEN4_MALI_QSA_PCT=6 QWEN4_MALI_GDN=0 QWEN4_MALI_COLS=0
```

- `QWEN4_MALI_GDN=1`: direct FP32 recurrence with two 8-lane reductions per 16-lane subgroup. `QWEN4_MALI_GDN_HEADS` selects 1–32 V heads (default 8); CPU updates the others while the GPU runs. Segments stop at snapshots or 256 rows. The original state stays intact until completion so a failed segment can fall back to CPU WY. Compact prefill only, not tree verify or decode.
- `QWEN4_MALI_QSA=1`: use `QWEN4_MALI_QSA_PCT` (default 16) to select up to 512 sparse suffix rows per chunk. CPU selects the exact four-token pools and causal tail. Vulkan scores pairs of query heads sharing an FP16 KV head; the CPU handles earlier rows concurrently. The first dropped pool is at 2,052 tokens. Context above 65,536 tokens stays on CPU to bound staging. Total mixer scratch request is limited to 160 MiB.
- `QWEN4_PROFILE_GPU=1` separates staging, elapsed submit-to-fence time including host work, and readback. `/health` counters `gpu_gdn_jobs` and `gpu_sparse_jobs` count successful submissions, not rows or layers. `python3 -B tools/mali_freq.py COMMAND ...` samples active clocks at ~10 ms and reports kernel residency deltas and runtime-active milliseconds. Suspended GPUs can report stale clocks. These are device-wide counters, not timestamps for individual kernels.

The initial full-GPU GDN took 76–79 ms warm for 355 rows; the split version reached 25–31 ms with 8 GPU heads in one sweep. Its CPU reference is direct recurrence, **not** the engine's faster fused WY prefill. Paired-head sparse scoring reduced the initial 48/97 split from ~201 to ~117 ms at 8K. Smaller shares worked better. Integrated sparse output NRMSE was below 5.4e-7 at 8K and 32K. These are projected fixtures, not 32K request benchmarks.

| 2,532-token source, MTP2, adaptive NPU | Prefill tok/s | GPU runtime active |
|---|---:|---:|
| No GPU | 64.212 | 0 s |
| Dense + GDN + sparse 16% | 52.465 | 19.650 s |
| Sparse only 16% | 60.087 | 4.792 s |
| Sparse only 6% | 64.300 | 2.273 s |

All four produced the same eight token IDs. The 6% result is effectively tied with CPU+NPU. In a separate 2,579-token HTTP test with 6% sparse, enabling both dense and GDN gave 60.504 tok/s vs 64.652 without them. The responses differed in wording but correctly identified `/dev/aipu`; both exact replays matched within configuration. All active clock samples during both HTTP tests were at 1 GHz. This is not evidence for changing the governor. The stock service unit does not enable these experiments.

### Constraints for future staging changes

- Before allocating persistent buffers, measure the union of cells selected by the GPU suffix. A remap must preserve CPU selection order, ties, partial pools and causal tails. Full resident KV at 32K would cost 640 MiB for ten layers, excluding MTP and scratch. Invalidate by session, layer and state version on rollback, tree commits, cancelled pre-encode or image/RoPE changes.
- Compare any GDN state reuse against fused CPU WY. Export every required snapshot and preserve the original slab until all segments succeed. Never commit partial GPU results.
- Keep the 160 MiB scratch cap, 64 KiB allocation rounding, finite-output checks and serialized command/descriptor ownership. A second queue does not guarantee safe reuse. Test negative shapes, incomplete coverage and CPU fallback; quarantine unresolved work. Gate arithmetic changes on shard parity, cold/replay IDs and end-to-end measurements, not clock samples.

## Orion O6N evidence

Reviewed [matsta10/orion-o6n-linux, 6a9ee49](https://github.com/matsta10/orion-o6n-linux/tree/6a9ee49d72f7a6886ce245c529e473b019abf9ec), particularly the [Mali patch](https://github.com/matsta10/orion-o6n-linux/blob/6a9ee49d72f7a6886ce245c529e473b019abf9ec/llama.cpp/mali-g720.patch), [benchmark caveats](https://github.com/matsta10/orion-o6n-linux/blob/6a9ee49d72f7a6886ce245c529e473b019abf9ec/benchmarks/README.md), [raw logs](https://github.com/matsta10/orion-o6n-linux/tree/6a9ee49d72f7a6886ce245c529e473b019abf9ec/benchmarks/raw/2026-12-23) and [driver notes](https://github.com/matsta10/orion-o6n-linux/blob/6a9ee49d72f7a6886ce245c529e473b019abf9ec/gpu/README.md). These are external observations, not local results.

The 23 December logs for Qwen3.6-35B-A3B Q4_0 report 67.07/14.69 tok/s (8 A720s), 5.51/10.90 (upstream Vulkan), and 78.68/16.14 (patched Vulkan) for pp512/tg128. The large ratio against upstream is **not** a 14× gain over CPU. The upstream baseline regressed from 13.49 on 19 December. The patched build also includes changes beyond the published patch. The author rejects earlier 216 and 120 tok/s runs due to invalid output; numeric operator counts, not a substring match on `tests passed`, are required.

- Dense: medium 64×64 tile, 256 threads, K step 32, subgroup 16, reduced per-thread register pressure. We tested this geometry, not the ggml shader implementation.
- Routed: 128×16 fits about 16 assignments per expert at 512×8/256. The patch changes **both** tile and dispatch divisors. The author reports little benefit for K-quants. Our routed weights are Q2_K/Q4_K, so the Q4_0 result is not a reason to migrate them or requantize the model.
- GDN: eight lanes per column and two columns per subgroup are a candidate for a dedicated state-update fixture. Our code uses chunked WY recurrence, CoW snapshots and CPU decode. A GPU implementation must include snapshot and state handoff costs.
- Attention: try at most eight rows per workgroup at head dimension 256. The quoted 72% improvement came from an otherwise invalid cooperative-matrix configuration. Test the sparse pool boundary and long contexts independently. Do not assume a dense attention implementation preserves QSA selection.
- Local PanVK supports signed packed dot products; mixed-signed acceleration and `VK_EXT_external_memory_host` were not advertised. No cooperative-matrix path was selected. The synthetic run sampled 72–1000 MHz under `simple_ondemand`, including CPU phases. Those samples do not prove the GPU's frequency during any particular dispatch.

## Driver decision

The O6N tests use kernel 7.3.6-cix4, kbase r53p0 and proprietary r54p1 userspace. This MS-R1 has Armbian `6.18.65-current-cix-p1`, Panthor on `CIXH5000:00`, and Mesa 26.1.6 PanVK (nonconformant warning). `mali_kbase` is not installed. Swapping an ICD alone cannot provide `/dev/mali0`. The O6N kernel patches, firmware path and module assumptions do not establish compatibility here. No driver, firmware, initramfs or governor change was made. A future comparison needs a compatible kernel module and existing firmware, a rollback plan and an isolated userspace ICD, not global library replacement.

## Local implementation and reproduction

```sh
bash scripts/project-env.sh make GPU_BACKEND=mali NPU_BACKEND=cix all check-offline mali-dense
# Synthetic only. No GGUF or /dev/aipu. Requires glslc and spirv-val to build.
QWEN4_MALI_LOCAL_Y=4 bash scripts/project-env.sh make GPU_BACKEND=mali hw-mali-dense
```

Use the `-mali` build of `engine_main` with `--gpu --npu --compact-hc` and the usual three shards **only with the server stopped and aipu refcount zero**. `QWEN4_MALI_VERIFY=1` recomputes the GPU region on CPU and logs relative error; this affects timing. Verify actual `q8_batch_successes` and the count of zero-error panels. The Vulkan runtime still labels shared counters `xe:`. Use `--npu` without `--gpu` as a control. `--cpu-only` disables both. The no-device providers handle unsupported operations.

The Xe fence/callback implementation and Vulkan arena ownership are reused. The Mali profile matches `13b5:c8700008`, enables maintenance4 for LocalSizeId and never imports host pointers. `src/mali/pack.h` copies the first `QWEN4_MALI_COLS` columns of each block's Q8_0 input projection to block-transposed coherent storage. Default 1024, multiples of 64 through 2048, up to 180 MiB for 40 layers. CPU and NPU weights remain GGUF-backed. The NPU worker takes leading rows, the GPU takes a column prefix of the remaining rows when at least 64 remain, and the CPU callback computes the remaining columns before the Vulkan fence wait. This permits overlap; it is not a hardware timeline measurement. CPU recomputes the tail on failure.

The initial Xe shader was slow on PanVK. A separate signed `OpSDot` shader with four rows × four columns per invocation, no shared-memory reduction and one burst readback was faster. A nonfinite final-page result on the initial allocation led to 64 KiB scratch rounding. A partial 1028-column mirror also failed and is rejected. Root cause not proven. Leave experimental and test every new shape.

### Workgroup sweep

234 rows, K=2048, 12,288 total columns. Two passes in order Y=4,16,8,8,16,4; discard iteration 0 per shape. GPU-only measures 1024 columns including activation packing, dispatch, fence and readback. Mixed measures the full matrix including the other 11,264 CPU columns. CPU-only controls varied from 26.30 to 29.47 ms by group median.

| Local X×Y | Output columns × rows | GPU-only median ms | Mixed median ms |
|---|---:|---:|---:|
| 16×4 | 64×16 | 5.828 | 30.678 |
| 16×8 | 64×32 | 6.199 | 32.011 |
| 16×16 | 64×64 | 6.417 | 32.904 |

All 360 accepted dispatches passed, including checks on partial row tiles and untouched output columns. After explicit maintenance4 enablement another 180 passed. The 64×64 geometry is not faster here. Keep Y=4 for this workload.

### Full graph

[I6 source fixture](benchmarks/cix-i6.md), 1,242 tokens, eight generated, target-only, compact, cap 192. Each pair used the same experimental executable.

| NPU dense row setting | GPU disabled tok/s | GPU enabled tok/s |
|---|---:|---:|
| 80% | 49.884 | 50.405 |
| 68% | 49.877 | 48.806 |
| 74% | 50.633 | 49.851 |

Each GPU run completed 40 dispatches. All six outputs matched. Separate verification runs with 64×16 and 64×64 checked all 40 panels each with zero measured relative error. The 64×64 run used MTP2; replay reused 1242/1242 prompt tokens, took 6.941 ms to rescore the head and reproduced the eight IDs. No consistent wall-time win from dense GPU overlap. Next measure the exposed NPU wait and CPU/GPU contention, then compare a state-update or sparse-attention kernel rather than increasing the GPU share blindly.
