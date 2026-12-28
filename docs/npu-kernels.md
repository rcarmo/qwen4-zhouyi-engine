# Zhouyi v3 NPU Kernels, Pure-C VLIW Codegen & Safety Contract

This document specifies the `/dev/aipu` hardware interface (`src/cix/zhouyi.{h,c}`), the pure-C Zhouyi X2 VLIW TEC assembler (`src/cix/zhouyi_tec.{h,c}`), and the zero-copy ASID0 prefill runtime (`src/cix/npu_prefill.{h,c}`).

---

## 1. Hardware Topology & Two-Address-Space Rules

- **Recorded target:** Arm China Zhouyi v3 (`CIXH4000:00` on CIX P1 / Sky1, `/dev/aipu`, `aipu` 6.2.0-1; see module provenance below), ISA `version = 5`, `1` cluster, `3` cores, `4` TECs/core (`12` active TECs total), `asid0 = 0x0`, 32-bit ASID0 window `< 0xC0000000`.
- **Strict address-space separation:**
  1. `AIPU_IOCTL_SCHEDULE_JOB` descriptor fields (`head_tcb_pa`, `first_task_tcb_pa`, `last_task_tcb_pa`, `tail_tcb_pa`) take **64-bit driver `pa` addresses** (`tcbs.pa + offset`).
  2. Pointers *inside* TCBs (`next`, `spc`, `cp`, `sp`, `pp`, `dp`, `tcbp`) and kernel parameter words (`a`, `b`, `c`, `desc`) take **32-bit ASID0-relative device addresses** (`pa - asid0`).
  3. Every task's stack pointer `sp` must point to **stack top** (`stack_dev_addr + 8192`), never stack base.
- **Prefill TCB chain** (not a general limit on the submission API): `3` head/init TCBs + `13` task TCBs (`2,048 B` total, 128 B/TCB) arranged in `4` groups `[4, 4, 4, 1]` with `dep = [0, 0, 0, 32]` (`12` parallel compute TECs + `1` completion barrier task).

---

## 2. Pure-C Zhouyi X2 VLIW TEC Codegen (`src/cix/zhouyi_tec.{h,c}`)

The Q2K, Q8F and reference F16 paths assemble 128-bit instruction bundles (`text`) and 32-byte DMA descriptors (`desc`) in C. The Q4M down projection loads pinned assets. Neither path requires Python or the vendor compiler at runtime. `check_cpu::test_a3_plan()` verifies byte-for-byte identity against `assets/gemm_f16_24x2048x512/{blob.bin,desc.bin}`.

| Kernel | Role | Weight Layout & Size | Notes |
|---|---|---|---|
| **`ZHOUYI_KERN_Q2K`** | Routed MoE `gate` & `up` (`[2048 -> 512]`) | `1,536 B` 2-bit codes + `1,536 B` `(a, b)` FP16 scales = `3,072 B/slice`, **`540,672 B/expert`** | One quarter of the padded FP16 panel; LSRAM double-buffered (`BPF = 1`) |
| **`q4m`** (`assets/q4m_24x512x2048`) | Routed MoE `down` (`[512 -> 2048]`) | 4-bit `Q4_K` packed nibbles + FP16 `(a, b)` scales, **`660,480 B/expert`** | Pinned reference kernel (`SHIPPING_EXCEPTION.md`), `4` experts/launch |
| **`ZHOUYI_KERN_Q8F`** | Dense `Q8_0` prefill (`attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`, `blk.40` `eh_proj`, ViT QKV/output) | `6,144 B` int8 codes + `384 B` FP16 scales = `6,528 B/slice` | Dynamic multi-row-block `c_stride = r5 * 2304` (`op_mul_r`) for **even `nrb = 2..28` (up to `336` rows per single launch)** |
| **`ZHOUYI_KERN_F16`** | Reference FP16 GEMM (`24 x 2048 x 512`) | `12,288 B/slice` (`2,162,688 B/expert`) | Retained for byte-exact VLIW assembler verification in `make check-offline` |

---

## 3. Zero-Copy ASID0 Arenas & Cooperative NPU/CPU Overlap

### What the budgets cover

- **Routed experts.** Each bundle contains packed gate and up (`540,672 B` each) and down (`660,480 B`): `1,741,824 B` useful, `1,744,896 B` stride aligned to 4 KiB. `prefill_init()` defaults to **720 bundles**, not a fixed MiB value. A nonnegative `QWEN4_NPU_EXPERT_MB` sets `min(720, floor(MiB × 2^20 / 1744896))`. At the cap, the first cold admission requests the entire **1,198.125 MiB** arena. `prefill_ensure_expert_bundle()` admits at most 18 per trunk layer, without eviction. `npu_submit_moe()` considers the current batch in descending row count; the first residents need not be the hottest over a session. Cold admission needs ≥64 batch rows; reuse needs ≥16 in the engine route path.
- **Zero-copy after packing.** The host stages and copies each admitted bundle once. `run_q2k_gu_fused_arena()` then addresses 22 contiguous gate/up groups per head (8/7/7 across three TECs) in one launch; `run_q4m_down_arena()` addresses down weights in place. `pack_a_slices_ptrs()` still gathers activations. Output unpack copies up to `28 × 3 × 768 = 64,512 B` per group into host scratch before scattering, using 64-byte NEON copies on AArch64. This is not a guarantee of any particular bus transaction or cache type.
- **Dense weights.** `QWEN4_NPU_DENSE_MB` defaults to **1,792 MiB** of logical packed Q8F weights. `ensure_dense_q8_resident()` charges `ceil(N/48) × (K/128) × 6528` bytes per matrix (`K` a multiple of 128). It allocates on first eligible use (≥64 submitted rows), reuses from 16 rows and marks budget/allocation failures against that slot. A slot identifies one fixed matrix for the context lifetime, not a content-keyed cache.
- **Not a fit guarantee.** The two default ceilings sum to 2,990.125 MiB, not the live allocation. The 3 GiB ASID0 window also covers eight preallocated payload buffers (`28,514,304 B` logical), job resources and allocation overhead. `zhouyi_req_buf()` requests `round_up(logical_bytes + 16, 4096)` and validates the whole returned mapping. Fragmentation and other allocations can prevent residency.

### Dense slot map

`NPU_DENSE_SLOTS = 384` is table capacity (`0..383`), not a count of offloaded matrices. The graph derives these IDs from `src/cix/npu_layers.h`, `src/cix/npu_runtime.h` and the call sites in `src/{layers,speculative,vision}.c`:

| Projection | Formula | IDs | Count |
|---|---|---|---:|
| Trunk mixer input/output | `2b + {0,1}`, blocks 0–39 | 0–79 | 80 |
| MTP mixer input/output | same formula, block 40 | 80–81 | 2 |
| MTP `eh_proj` | `npu_mtp_slot()` | 82 | 1 |
| HC attention down/up | `84 + 2b + {0,1}`, blocks 0–40 | 84–165 | 82 |
| HC FFN down/up | `168 + 2b + {0,1}`, blocks 0–40 | 168–249 | 82 |
| ViT QKV/output | `256 + 2b + {0,1}` | 256–309 for 27 layers; through 319 at the loader limit of 32 | 54 or 64 |

These formulas cover **301 distinct IDs** with the 27-layer projector (**311** at the loader limit). They leave gaps at 83, 166–167, 250–255 and above the final ViT ID. They overstate actual dispatch:

- HC assigns IDs only for Q8_0 and sets both head slots to `-1`. `npu_try_hc()` requires `M ≥ 192`, `N ≥ 576`, `K ≥ 2048`; down/inject has `N = 260` and up has `K = 256`. **No current HC matrix qualifies**, even with compact HC.
- MTP catch-up populates KV without running the full QSA mixer; draft attention runs on one row, below the 16-row minimum. Thus 80–81 are formula IDs only on these paths. Slot 82 can qualify because `eh_proj` uses four rows per token.
- This leaves **at most 135 candidates** (`80 + 1 + 54`, or **145** with 32 vision layers) before weight type, enabled paths, batch size and allocation checks. For example, with all eligible Q8_0 projections, 30 SSM and 10 QSA trunk blocks, MTP and 27 noncompact ViT layers, the packed weight sum is `1,501,335,552 B`. This is a shape calculation, not measured residency.

### One outstanding command

The persistent `npu_worker_main` pthread overlaps **one** dense or routed command with independent CPU work. Defaults target 80% of input and 75% of output rows (rounded in 24- and 12-row units respectively), and cap routing at 192 tiles per block (12–24 rows each by default). These are policy targets, not measured shares. One command can issue multiple sequential hardware jobs.

Both async submit APIs return `-1`/`EBUSY` if the command slot is reserved, queued, executing or **finished but not consumed**. Dense preparation reserves it before packing and releases it on preparation failure. The successful submitter keeps arguments and output storage alive until one matching `npu_wait_async()` consumes the result. The slot lock does not make concurrent synchronous device access or context teardown safe. `test_async_worker()` in `tools/check_cpu.c` exercises this contract with mocks.

---

## 4. Cache Coherency & Mandatory Driver Safety Rules

### What the engine actually does

1. `zhouyi_req_buf()` requests the default region with ASID 0 and maps the returned `dev_offset` read/write with `MAP_SHARED`. It zeroes the returned mapping. The real driver interface comes from `armchina_aipu.h`; the fallback declarations in `src/cix/zhouyi.h` are for offline mocks.
2. Production `npu_job_exec_prepared()` writes parameters and TCBs, poisons the first and last word of each 768-byte C strip with `0x7FC0BEEF`, and pins the job buffers. **It does not call `zhouyi_cache_flush()`** for inputs, weights, TCBs or parameters. `zhouyi_submit()` issues `dsb sy` on AArch64 before `AIPU_IOCTL_SCHEDULE_JOB`.
3. `zhouyi_wait()` queries with `of_this_thread = 0`, matches the job ID and issues another `dsb sy` on `DONE`. Only after a successful wait does prefill attempt `AIPU_IOCTL_BUF_CACHE_INVALID` on the **whole mapped C buffer**. If invalidation fails, prefill rejects the output and quarantines the device. Unlike a lost status, this is a retired job. Finiteness checks on consumed values cannot detect every stale or partial write.
4. **Replay differs:** `tools/m2_replay.c` poisons every logical output word, attempts `AIPU_IOCTL_BUF_CACHE_FLUSH` for every replay buffer before submission, attempts C invalidation after success and checks each logical output bitwise and for finiteness. Replay ignores cache-helper return codes. A passing replay therefore does not establish that production inputs need no flush.

The production path relies on the driver mapping or platform making CPU writes visible to the NPU without an explicit userspace clean. `MAP_SHARED` specifies sharing, not DMA coherency; `dsb sy` orders/completes accesses but does not itself clean or invalidate cache lines. The [read-only investigation](../plan.md) identified a boot-pinned module distinct from the installed DKMS build. Confirm the matching module's allocator, mapping attributes, cache operations and completion semantics before relying on or changing this assumption. Offline mocks cannot establish hardware visibility.

### Retirement and quarantine

- `zhouyi_submit()` permits only one in-flight job per device. A matching `DONE` releases pins. The wrapper treats a matching non-`DONE` status as a retired fault: it releases pins, returns `EIO` and quarantines the device. That relies on the driver returning only terminal statuses for the matching ID.
- A timeout or non-`EINTR` query failure leaves retirement **unknown**. Interrupted polls count against the deadline; the userspace watchdog cannot preempt a blocked ioctl. `ZHOUYI_JOB_UNKNOWN` retains the pins and quarantines the device. `zhouyi_free_buf()` and `zhouyi_close()` refuse release with `EBUSY` while jobs are in flight or unknown. Joining the host worker is not a DMA fence.
- **Never retry an unresolved job, reuse/unmap/free its buffers, unload/reset the driver or restart against that device.** Use separate host memory for CPU fallback. Process exit, zero module references and runtime suspend do not prove retirement. The interrupted 32K run remains quarantined pending separately authorised recovery; see [plan.md](../plan.md).
