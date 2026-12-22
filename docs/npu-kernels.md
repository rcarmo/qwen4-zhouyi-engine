# Zhouyi v3 NPU Kernels, Pure-C VLIW Codegen & Safety Contract

This document specifies the `/dev/aipu` hardware interface (`src/zhouyi.{h,c}`), the pure-C Zhouyi X2 VLIW TEC assembler (`src/zhouyi_tec.{h,c}`), and the zero-copy ASID0 prefill runtime (`src/npu_prefill.{h,c}`).

---

## 1. Hardware Topology & Two-Address-Space Rules

- **Target NPU:** Arm China Zhouyi v3 (`CIXH4000:00` on CIX P1 / Sky1, DKMS `aipu` 6.2.0-1, `/dev/aipu`), ISA `version = 5`, `1` cluster, `3` cores, `4` TECs/core (`12` active TECs total), `asid0 = 0x0`, 32-bit ASID0 window `< 0xC0000000`.
- **Strict address-space separation:**
  1. `AIPU_IOCTL_SCHEDULE_JOB` descriptor fields (`head_tcb_pa`, `first_task_tcb_pa`, `last_task_tcb_pa`, `tail_tcb_pa`) take **64-bit physical addresses** (`tcbs.pa + offset`).
  2. Pointers *inside* TCBs (`next`, `spc`, `cp`, `sp`, `pp`, `dp`, `tcbp`) and kernel parameter words (`a`, `b`, `c`, `desc`) take **32-bit ASID0-relative device addresses** (`pa - asid0`).
  3. Every task's stack pointer `sp` must point to **stack top** (`stack_dev_addr + 8192`), never stack base.
- **TCB Chain Layout:** `3` head/init TCBs + `13` task TCBs (`2,048 B` total, 128 B/TCB) arranged in `4` groups `[4, 4, 4, 1]` with `dep = [0, 0, 0, 32]` (`12` parallel compute TECs + `1` completion barrier task).

---

## 2. Pure-C Zhouyi X2 VLIW TEC Codegen (`src/zhouyi_tec.{h,c}`)

All 128-bit Zhouyi X2 VLIW instruction bundles (`text`) and 32-byte DMA descriptors (`desc`) are assembled directly in C with zero Python or vendor compiler (`libaiputoolchain.so`) runtime dependency. `check_cpu::test_a3_plan()` verifies byte-for-byte identity against `assets/gemm_f16_24x2048x512/{blob.bin,desc.bin}`.

| Kernel | Role | Weight Layout & Size | Notes |
|---|---|---|---|
| **`ZHOUYI_KERN_Q2K`** | Routed MoE `gate` & `up` (`[2048 -> 512]`) | `1,536 B` 2-bit codes + `1,536 B` `(a, b)` FP16 scales = `3,072 B/slice`, **`540,672 B/expert`** | **3.88x smaller** than FP16 panels; LSRAM double-buffered (`BPF = 1`) |
| **`q4m`** (`assets/q4m_24x512x2048`) | Routed MoE `down` (`[512 -> 2048]`) | 4-bit `Q4_K` packed nibbles + FP16 `(a, b)` scales, **`660,480 B/expert`** | Pinned reference kernel (`SHIPPING_EXCEPTION.md`), `4` experts/launch |
| **`ZHOUYI_KERN_Q8F`** | Dense `Q8_0` prefill (`attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`, `hc_attn_down`, `blk.40` `eh_proj`) | `6,144 B` int8 codes + `384 B` FP16 scales = `6,528 B/slice` | Dynamic multi-row-block `c_stride = r5 * 2304` (`op_mul_r`) for **`nrb = 2..28` (up to `336` rows per single launch)** |
| **`ZHOUYI_KERN_F16`** | Reference FP16 GEMM (`24 x 2048 x 512`) | `12,288 B/slice` (`2.16 MiB/expert`) | Retained for byte-exact VLIW assembler verification in `make check-offline` |

---

## 3. Zero-Copy ASID0 Arenas & Cooperative NPU/CPU Overlap

1. **Zero-Copy Routed Expert Bundle Arena (`expert_arena_buf`):**
   - Stores up to **`720` complete `(gate_q2k, up_q2k, down_q4k)` expert bundles** (`18` hottest experts/layer x `40` layers, `1,744,896 B` 4 KB-aligned stride, `~1.17 GiB` default via `QWEN4_NPU_EXPERT_MB`) directly inside ASID0 memory.
   - `run_q2k_gu_fused_arena()` streams all **`22` contiguous `(gate_q2k, up_q2k)` N-groups (`{8, 7, 7}` across 3 TECs/head)** in a single `ZHOUYI_KERN_Q2K` launch (cutting ASID0 MoE NPU launches by `33%` and halving `A` DMA reads; **`5.84 ms` warm** in `make hw-prefill`), followed by `run_q4m_down_arena()` (**`0 B` per-launch weight `memcpy`**).
2. **Resident Dense `Q8_0` Slots (`256` slots, `QWEN4_NPU_DENSE_MB`):**
   - Packs full-TEC (`N >= 576`) dense `Q8_0` matrices once on first cold prefill (`>= 64` rows) using OpenMP-parallel `q8_0_pack_q8f_matrix()` and reuses them across all subsequent requests; narrow `N = 260` HC down projections stay on 8-core SVE2 `4x2` to avoid 50% TEC under-utilization.
3. **Direct Burst Unpacking & Async Worker Overlap:**
   - `pack_a_slices_ptrs()` gathers routed token activations directly from row pointers without intermediate `gu_inputs` staging.
   - `unpack_c_tiles_direct()` streams each complete `(max_rb * ns * 768 B)` group (`<= 64.5 KiB`) from uncached `/dev/aipu` `mmap` memory in one unbroken 64-B NEON `vld1q_u8_x4` AXI4 burst into stack L1/L2 before scattering to row-major output (eliminating `17.3 MiB` of host staging buffers).
   - A persistent async `pthread` (`npu_worker_main`) runs `80%` of `attn_qkv_gate`/`attn_q`, `75%` of `ssm_out`/`attn_output`, and up to `192` `>=12`-row MoE tiles on `/dev/aipu` concurrently while the CPU performance cores execute `beta_alpha`, `K/V/Indexer`, the remaining `20–25%` dense rows, `shared_expert`, and sparse MoE remainders.

---

## 4. Cache Coherency & Mandatory Driver Safety Rules

- **Cache coherency:** Every NPU launch flushes input/TCB/param buffers (`AIPU_IOCTL_BUF_CACHE_FLUSH` + `dsb sy`) before `AIPU_IOCTL_SCHEDULE_JOB`, polls status with `of_this_thread = 0` so worker `pthread`s can wait on main-thread device handles, and invalidates output buffers (`AIPU_IOCTL_BUF_CACHE_INVALID` + `dsb sy`) after `AIPU_JOB_STATE_DONE`.
- **Output poisoning:** `npu_prefill.c` and `tools/m2_replay.c` poison output strip boundaries (`0x7FC0BEEF`) before launch and verify finiteness on unpack.
- **Timeout & error quarantine:**
  - Never unload `aipu` with an unresolved job; never retry a timed-out job (`ETIMEDOUT` $\to$ `ZHOUYI_JOB_UNKNOWN`).
  - On any timeout or ioctl status loss, set `dev->quarantined = 1`, keep all in-flight DMA buffers pinned (`EBUSY` on `zhouyi_free_buf`/`zhouyi_close`), and fall back cleanly to SVE2 CPU on separate host memory.
