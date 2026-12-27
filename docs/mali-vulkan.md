# Mali-G720 MC10 on CIX P1: Vulkan prefill experiment

**Opt-in, not a service default.** The deployed I6 configuration uses the Zhouyi NPU and A720 CPU. The experimental path uses Mali for some prefill columns; it does not move single-token decode, the expert router or the K-quantized routed experts to Vulkan.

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
