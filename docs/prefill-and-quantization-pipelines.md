# Qwen4-35B-A3B Prefill & Quantization Pipelines

This reference documents the end-to-end **hybrid prefill graph**, **cooperative accelerator/CPU scheduling**, and **exact weight/activation quantization pipelines** across both unified-memory backends in the repository:

- **CIX P1 (`src/cix/`):** 8× Armv9.2 Cortex-A720 (`SVE2 + I8MM + BF16 + FP16`) + Arm China **Zhouyi v3 NPU** (`/dev/aipu`, 3 cores × 4 X2 VLIW TECs = 12 compute tasks + 1 barrier task).
- **Sigma (`src/xe/`):** 12-core Intel Core i5-1340P (`4P + 8E` `AVX-VNNI + AVX2 + F16C`) + **Intel Iris Xe** (`ENABLE_XE=1`, unified-RAM `HOST_CACHED` Vulkan `subgroupAdd` compute arenas).

---

## 1. End-to-End Multimodal & Hybrid Prefill Pipeline

```mermaid
flowchart TD
    subgraph IN["1. Input, Multimodal Vision & Prefix Match"]
        TOK["Prompt BPE Tokens + Optional Images"]
        VIT["27-Layer Pure-C ViT (--mmproj Q8_0)\n16x16 Patches -> 8x64 FlashAttn + Zhouyi q8f / Xe dp4a\n2x2 Spatial Merger -> 2048-d vis_spans + 3D IMRoPE [11,11,10]"]
        PFX["CoW Prefix & Lineage Lookup (vllm#75424 + vllm#75697)\n256-tok Block / 64-tok Fallback / Fine (N-1) Checkpoints\nLazy Divergent QSA+MTP FP16 KV Tail Preservation"]
        CHK["Balanced Chunk Slicer\nCIX Zhouyi NPU: up to 1,344 rows | Intel Iris Xe: up to 1,024 rows"]
        EMBD["Token Embedding Gather (token_embd.weight Q8_0)\n+ Layer-0 Visual Span Injection -> 4-Stream State [T, 4, 2048]"]
        TOK --> VIT --> PFX --> CHK --> EMBD
    end

    subgraph TRUNK["2. 40-Block qwen4exp Trunk (b = 0 .. 39)"]
        PLE["Block 1 Only: Per-Layer Token Embedding (PLE)\nAsync MADV_WILLNEED Prefetch + 4,096-Entry Engram Cache\nIntra-Batch N-Gram Dedup + QD=12 Gather (IQ4_NL or --ple BF16/Q8_0)\n+ Pre-Transposed 4-Tap Causal Conv1D (8192-d) + SiLU"]
        HCA["Pre-Mixer 4-Stream Hyper-Connection (hc_mix)\nPer-Stream RMSNorm [2048x4] -> Q8_0 down_inject [8192 -> 260]\nSiLU(lo[256]) -> Q8_0 up [256 -> 8192] -> Sigmoid Stream Mean [T, 2048]\nShared 2.6 MiB / Single-Instance Workspace (-7.1 GiB RSS)"]

        subgraph MIX["Mutually Exclusive Token Mixer"]
            GDN["30x Recurrent Gated Delta-Net ((b+1) % 4 != 0)\nCoop NPU/Xe + CPU Q8_0 attn_qkv_gate [2048 -> 12288] + BF16 beta_alpha\nPaired (kh, kh+16) Conv1D + SiLU + L2 Norm\nBT=64 WY Chunked Matrix Recurrence (4x4 NEON / AVX2)\nRefcounted 2 MiB CoW State Slabs [32, 128, 128] -> Coop Q8_0 ssm_out"]
            QSA["10x Causal Gated QSA + Pool Indexer (b = 3, 7, ..., 39)\nCoop NPU/Xe + CPU Q8_0 attn_q [2048 -> 8192] + Fused Q8_0 K/V/Idx\n3D IMRoPE + Demand-Paged IEEE FP16 KV Cache (128K ctx)\npos < 2048: 8-Query x 16-Key L1d Online-Softmax Flash8-GQA\npos >= 2048: 512x 4-Token Pool Quickselect + Sparse 8:1 GQA\nSigmoid Gate -> Coop Q8_0 attn_output [4096 -> 2048]"]
        end

        HCF["Post-Mixer hc_combine (2*sigmoid(inject)) + Pre-FFN hc_mix\nCompacted Q8_0 hc_ffn_down_inject + SmoothQuant/Q8_0 hc_ffn_up"]
        MOE["Cooperative Top-8 Routed MoE (256 Experts) + Shared Q8_0 Expert\nF32 Router Top-8 Softmax -> Group Tokens by Expert Density\nHeavy Experts (>=12 rows CIX / >=128 rows Xe): Async NPU/Xe Arena\nConcurrent CPU: Fused Shared Q8_0 Expert + Sparse Tail Experts (I8MM / VNNI)\n+Post-FFN hc_combine -> 4-Stream State [T, 4, 2048]"]
        SNAP["In-Pass Multi-Offset Checkpoint Export (vllm#75424)\nZero-Rerun CoW Snapshot of GDN Slabs + PLE History at 64/256/(N-1)"]

        EMBD --> PLE --> HCA
        HCA --> GDN & QSA
        GDN & QSA --> HCF --> MOE --> SNAP
    end

    subgraph TAIL["3. Output Head & Zero-Overhead MTP Catchup"]
        MTP["Standalone blk.40 NextN MTP KV Catchup (512-tok Zero-Copy Slices)\nSplit eh_proj (e_norm once + 4x h_norm, -37.5% FLOPs)\nKV-Only attention_populate_kv(T-1) + Last-Row MoE (Skips 256 Experts on Prefix!)"]
        HEAD["Final Token Output Head (Skipped on max_tokens=0 preEncode!)\noutput_hc -> Shared 151.5 MiB 2-Bit output_q2h Coarse Scan\n+ Per-Thread Top-32 -> Global Top-384 Exact Q8_0 Rescore"]
        SNAP --> MTP --> HEAD
    end
```

---

## 2. Cooperative Accelerator + Multi-Core CPU Overlap during Prefill

Both backends hide CPU work behind asynchronous accelerator DMA/compute instead of stalling host cores on device waits:

```mermaid
sequenceDiagram
    participant CPU as Host CPU Pool<br/>(8x A720 SVE2+I8MM or 4P+8E AVX-VNNI)
    participant WRK as Async Accelerator Queue<br/>(Zhouyi /dev/aipu Worker or Iris Xe VkFence)
    participant MEM as Unified LPDDR5 Memory<br/>(ASID0 CMA Arenas / Vulkan HOST_CACHED)

    Note over CPU,MEM: Stage A — Dense Mixer Input Projection (M >= 16..64 rows)
    CPU->>MEM: Pack/Quantize Input Activations (FP16 L2 Tiles for NPU / Q8_0 for Xe)
    CPU->>WRK: Submit 80% Rows (CIX q8f, <=336 rows/job) or N-Col Split (Xe dp4a)
    par Concurrent Execution
        WRK->>MEM: Stream Resident Q8_0 Weights -> Write Output Tile
    and Host Overlap
        CPU->>CPU: Compute Remaining 20..80% Q8_0 Rows (I8MM / VNNI) + BF16 beta_alpha / K,V,Idx
    end
    WRK-->>CPU: Barrier Complete + Burst Unpack

    Note over CPU,MEM: Stage B — Top-8 Routed MoE + Shared Expert (256 Experts)
    CPU->>CPU: F32 Router Gate [T, 2048] @ [256, 2048]^T -> Histogram & Sort Active Experts
    CPU->>WRK: Dispatch Dense Expert Tiles (CIX: >=12-row 4-Expert Bundles | Xe: Top 46% Load)
    par Concurrent Execution
        WRK->>MEM: CIX: Fused Single-Launch 2-Bit q2k (gate+up, 22 groups) -> SiLU*Mul -> 4-Bit q4m (down)<br/>Xe: Phase-Specialised subgroupAdd Q2_K/Q4_K Shaders
    and Host Overlap
        CPU->>CPU: Run Fused Q8_0 Shared Expert (gate+up+down) + Remaining Sparse Routed Experts<br/>(CIX: vusmmlaq_s32 I8MM Q2_K/Q4_K | Xe: 8-col q2k/q4k_mm_dual_vnni_fast)
    end
    WRK-->>CPU: Merge Weighted Expert Outputs into [T, 2048] -> hc_combine
```

---

## 3. Weight & Activation Quantization Pipelines

### 3.1 Master Tensor Format & Hardware Dispatch Matrix

| Tensor Family | Checkpoint Type | Superblock / Row Layout | CIX P1 Prefill (`src/cix/`) | CIX P1 Decode (`src/cix/`) | Sigma Xe (`src/xe/`) |
|---|---|---|---|---|---|
| **Routed `ffn_gate/up_exps`** | `Q2_K` (`10`) | `84 B` / `256` wts (`16B` sc/min + `64B` 2b `qs` + `FP16 d, dmin`) | **Zhouyi `ZHOUYI_KERN_Q2K`** (`540,672 B`/exp, fused `gate+up` 1 launch) + CPU **`I8MM` `vusmmlaq_s32`** | `M=1`: SVE2 `SDOT` pair<br>`M>=2`: **Pre-scaled `0..45` `uint8` `I8MM` `vusmmlaq_s32`** | Iris Xe `PHASE 1/2` `subgroupAdd` + `8`-col `q2k_mm_dual_vnni_fast` |
| **Routed `ffn_down_exps`** | `Q4_K` (`12`) | `144 B` / `256` wts (`FP16 d, dmin` + `12B` packed 6b sc/min + `128B` 4b `qs`) | **Zhouyi `q4m` blob** (`660,480 B`/exp, `4` experts × `24` rows) + CPU **`I8MM` `vusmmlaq_s32`** | `M=1`: SVE2 `SDOT` pair<br>`M>=2`: **Nibble-zipped `I8MM` `vusmmlaq_s32`** | Iris Xe `PHASE 2` 4-row `subgroupAdd` + `8`-col `q4k_mm_dual_vnni_fast` |
| **Dense Mixer, Shared Exp, ViT** | `Q8_0` (`8`) | `34 B` / `32` wts (`FP16 d` + `32B` `int8 qs`) | **Zhouyi `ZHOUYI_KERN_Q8F`** (`168+` resident ASID0 slots, `nrb=2..28`) + **`I8MM` `vmmlaq_s32` `8×4`** | `M=1`: SVE2 `SDOT` pair<br>`M>=2`: **`cix_q8_pack2` `I8MM` `vmmlaq_s32` (`0` hsums)** | Iris Xe `dp4a` `xe_q8_0.comp` + `1.02 TFLOP/s` `q8_pack8x8_vnni` |
| **Hyper-Connections & `beta_alpha`** | `BF16` (`30`) $\to$ `Q8_0` | `2 B` / wt (`--compact-hc` packs HC `BF16 -> Q8_0` at load, `-169 MiB` RSS) | **`vbfmmlaq_f32` 2D single-team** (`beta_alpha`) + `I8MM` `Q8_0` (`hc_mix`) | Single-team **0-heap stack SVE2 `hc_mix`** (`-164` barriers/pass) | Single-team `bf16_mm_avx2` + fused `hc_mix` |
| **Block-1 PLE Table** | `IQ4_NL` (`20`) / `--ple BF16` | `18 B` / `32` wts (`FP16 d` + `16B` 4b non-linear codebook indices) | `MADV_RANDOM` + async `MADV_WILLNEED` + `QD=12` gather + `4,096`-entry Engram cache | Hit (`0.2 ms`): NEON `ple_conv1d_8192` + `cix_silu_vec_neon` | Same (`QD=12` NVMe overlap + AVX2 `ple_conv1d`) |
| **Trunk + `blk.40` MTP LM Head** | `Q8_0` (`8`) + **`output_q2h`** | `248,320 × 2,048`: `540.3 MiB` `Q8_0` + **`151.5 MiB` `q2h` (`20 B` / `64` wts)** | Skipped on intermediate chunks & `max_tokens=0` `preEncode`; evaluated on final row | **`q2h_quad_sve128` (`M=1`) / `q2h_mx4_sve128` (`M=2..8`)** $\to$ Top-`384` exact `Q8_0` rescore | `q2h_oct_vnni` / `q2h_mx4_vnni` $\to$ Top-`384` exact `Q8_0` rescore |

---

### 3.2 `Q2_K` & `Q4_K` Dual-Target Weight Repacking & `I8MM` / `VNNI` Execution

```mermaid
flowchart LR
    subgraph GGUF["Read-Only GGUF v3 mmap"]
        Q2["Q2_K Superblock (84 B / 256 wts)\nsc[16] (4b scale | 4b min)\nqs[64] (2-bit crumbs 0..3)\nd (FP16), dmin (FP16)"]
        Q4["Q4_K Superblock (144 B / 256 wts)\nd (FP16), dmin (FP16)\nscales[12] (packed 6b sc & min)\nqs[128] (4-bit nibbles 0..15)"]
        ACT["FP32 Activations x[M, K]"]
    end

    subgraph NPU_PATH["CIX P1 Zhouyi v3 NPU Path (Prefill Heavy Tiles)"]
        A_F16["FP16 L2-Tiled Activation Pack\n[4 heads x slices x 24 rows]"]
        P_Q2K["q2k_pack_expert (540,672 B/exp)\nFused gate+up (22 N-groups {8,7,7})\n2-bit weights + FP16 scale/bias"]
        P_Q4M["q4k_pack_expert (660,480 B/exp)\n43 N-groups x 4-expert bundle\n4-bit nibbles + FP16 a, b"]
        TEC["12x Zhouyi X2 VLIW TECs\nHardware FP16 MAC + Burst C-Unpack"]
        Q2 --> P_Q2K --> TEC
        Q4 --> P_Q4M --> TEC
        ACT --> A_F16 --> TEC
    end

    subgraph CPU_PATH["Cortex-A720 I8MM & x86 AVX-VNNI Path (Decode & Sparse Tiles)"]
        Q8K["q8k_quant_row -> Q8_K (292 B / 256)\nd (FP32) + qs[256] (int8) + bsums[16] (int16)\n64-bit Zipped 2-Row Tiles [m0(8B) | m1(8B)]"]
        I8_Q2["Pre-Scaled Crumb Zip (Once per 64-Row Strip!)\nu8_wt = crumb(0..3) * scale(0..15) in [0..45]\n64-bit Zip [w0(8B) | w1(8B)] -> 32x vusmmlaq_s32\n(Zero inner scale multiplies, 32 MACs/insn!)"]
        I8_Q4["Sub-Block Nibble Zip (Once per 64-Row Strip!)\nu8_wt = nibble(0..15), 64-bit Zip [w0 | w1]\n4x vusmmlaq_s32 per 32-wt sub-block * sc[sb]\n- dmin * dot(mins[8], bsums_pair[8])"]
        Q2 --> I8_Q2
        Q4 --> I8_Q4
        ACT --> Q8K --> I8_Q2 & I8_Q4
    end
```

---

### 3.3 `Q8_0` `I8MM` (`vmmlaq_s32`) Matrix-Tile Pipeline (`32 MACs/insn`, Zero Horizontal Reductions)

On Cortex-A720 (`+i8mm`), `SDOT` computes 4×4 dot products (16 MACs/instruction) and requires a horizontal lane sum (`svaddv`). By interleaving pairs of rows along 64-bit (`8`-byte) boundaries with `vzip1q_s64` / `vzip2q_s64`, **`vmmlaq_s32` computes a `2×8 × 8×2 -> 2×2` matrix product (32 MACs/instruction) directly into final output lanes**:

```mermaid
flowchart LR
    subgraph PACKA["1. Pre-Pack Activation Pairs Once (cix_q8_pack2)"]
        AR["aq[m0], aq[m1] (34 B/blk)\nd0, d1 (FP16 -> FP32)\nqs0[32], qs1[32] (int8)"]
        AZ["vzip1q_s64 / vzip2q_s64\nqs[0]: [m0[0..7]  | m1[0..7]]\nqs[1]: [m0[8..15] | m1[8..15]]\nqs[2]: [m0[16..23]| m1[16..23]]\nqs[3]: [m0[24..31]| m1[24..31]]"]
        AR --> AZ
    end

    subgraph STREAMB["2. Stream 4 Weight Rows Once Across 8 Activation Rows"]
        BR["B_q8[n0..n3] (4 cols)\nbd0..bd3 (FP16 -> FP32)"]
        BZ["64-bit Zip Pair (n0,n1) & (n2,n3)\nw01[0..3]: [n0[8B] | n1[8B]]\nw23[0..3]: [n2[8B] | n3[8B]]"]
        BR --> BZ
    end

    subgraph MMLA["3. 8x4 Register-Blocked I8MM Accumulate"]
        MM["4x vmmlaq_s32 per (group g=0..3, col-pair)\ns01 = [m0.n0, m0.n1, m1.n0, m1.n1] (exact int32)\nf01[g] += float(s01) * {d0*bd0, d0*bd1, d1*bd0, d1*bd1}\nZero horizontal reductions -> Direct store to C[8 x 4]"]
        AZ & BZ --> MM
    end
```

---

### 3.4 Shared `151.5 MiB` `output_q2h` Two-Stage Coarse + Exact-`Q8_0` LM Head

Evaluating all `248,320` vocabulary rows in `Q8_0` (`540.3 MiB`) on every trunk verify and `blk.40` MTP draft step would consume **`> 1.08 GiB`** of LPDDR5 bandwidth per speculative step. Instead, `output_q2h` shares a single **`151.5 MiB`** 2-bit asymmetric coarse table between the trunk and `blk.40` MTP (`0 B` additional RAM when MTP is loaded) and rescores the top candidates against exact `Q8_0`:

```mermaid
flowchart LR
    H["Hidden State last_norm[M, 2048]\n(M = 1..4 Verify Rows)"] --> QA["q8_0_quant_row -> aq[M][64 x 34B]\nPrecompute per-block:\na2[m][b] = 2 * ad\nabias[m][b] = -3 * ad * sum(qs[0..31])"]
    W2["Shared output_q2h [248,320 x 640 B] (151.5 MiB)\nPer 64 weights (20 B): FP16 d0, d1 + 16B packed 2-bit crumbs u in {0..3}\nRepresents symmetric {-3d, -1d, +1d, +3d} = (2*u - 3)*d"] --> MX4["q2h_mx4_sve128 (M>=2) / q2h_quad_sve128 (M=1)\nUnpack 4 vocab rows ONCE in registers across all M tokens\ndot(aq, (2u - 3)d) = a2*d*SDOT(aq, u) + abias*d"]
    QA --> MX4
    MX4 --> HEAP["Per-Thread 32-Entry Min-Heap per Row m\n(8 threads x 32 = 256..384 top candidates,\n99.85% of vocab pruned in L1!)"]
    HEAP --> EX["In-Thread Exact Q8_0 Rescore\nq8_0_q8_0_dot_sve128 against mmap'd output.weight\n(Only 384 x 2,176 B = 816 KiB exact Q8_0 read!)"]
    EX --> OUT["Exact Rescored Logits & Argmax\n(< 5.9 ms for M=2 across 248,320 vocab!)"]
```

### Summary of Measured Impact on CIX P1 (`8× Cortex-A720 + Zhouyi v3 NPU`)

| Metric | Initial C Baseline | Pre-Merge `main` | Unified `main` (`SVE2 + I8MM + BF16 + Flash8 + NPU`) |
|---|---:|---:|---:|
| **Target-only decode (`T = 1`)** | `9.57 tok/s` (`104.5 ms`) | `11.88 tok/s` (`84.2 ms`) | **`13.33–13.49 tok/s` (`74.1–75.0 ms/tok`)** |
| **Speculative C-code decode (`MTP2`)** | `9.57 tok/s` | `16.59 tok/s` (`60.3 ms`) | **`18.23–18.94 tok/s` (`52.81 ms/tok`, `+97.9%`)** |
| **Uncached `--npu` prefill (`1,834` tok)** | `22.49 tok/s` | `39.87 tok/s` (`1.31K` tok) | **`47.33 tok/s` (`38.75 s`, `-46.9 s` CPU time)** |
| **Multimodal NYT Apollo 11 (`test-1.jpeg`)** | N/A | N/A | **`37.24 tok/s` prefill, `75.7 ms` cached TTFT, `17.79 tok/s` decode** |
| **Active `128K`-ctx service RSS** | `~28 GiB` | `~13.8 GiB` | **`1.0–1.9 GiB` idle/short (`42.2 GiB` host `MemAvailable`)** |
