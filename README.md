<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/xe-icon-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/xe-icon-light.svg" />
  <img src="docs/xe-icon.svg" alt="Qwen4 Xe Engine icon" width="96" height="96" align="right" />
</picture>

# Qwen4-35B-A3B Engine (`xe` & Zhouyi)

A standalone, zero-dependency pure-C inference engine, multimodal vision encoder, and OpenAI-compatible HTTP/SSE server for **Qwen4-35B-A3B (`qwen4exp`)** across two unified-memory hardware targets:

- **Intel Core i5-1340P (`4P + 8E` AVX-VNNI/AVX2/F16C) + Iris Xe (`ENABLE_XE=1`, `--xe --compact-hc`):** persistent unified-RAM `HOST_CACHED` Vulkan compute arenas (`subgroupAdd` `Q2_K`/`Q4_K` MoE & `Q8_0` shaders), `1.02 TFLOP/s` `8×8` VNNI `Q8_0`, `8`-token L1d Flash-GQA, zero-copy shared `151.5 MiB` `q2h_mx4_vnni` head, lossless `40.96 GB` `BF16` `--ple` with async `MADV_WILLNEED` NVMe overlap, `--mmproj` ViT, and Landlock-sandboxed `--agent` tools.
- **CIX P1 / Sky1 (`8× Armv9.2 SVE2` + Arm China Zhouyi v3 NPU `/dev/aipu`, `--npu`):** pure-C Zhouyi X2 VLIW machine-code generation (`q2k`, `q8f`, `f16`) and zero-copy ASID0 arenas.

No `llama.cpp`, `ggml`, Python, or vendor compiler libraries are linked at runtime — only `libc`, `libm`, `pthread`, `libgomp`, `MAP_SHARED` GGUF v3 `mmap`s, and optional `libvulkan.so.1` (`ENABLE_XE=1`) or `/dev/aipu` `ioctl`s.

<br clear="right" />

---

## Headline Performance — Intel Core i5-1340P + Iris Xe (`xe` Fork, Sigma)

| Workload (`--xe --compact-hc`, `RCO8` + `40.96 GB` `BF16` `--ple` + `MTP2`) | Initial Port (`C07a`) | Current `xe` Engine | Gain |
|---|---:|---:|---:|
| **Target-only decode (`T = 1`, no speculation)** | `5.04 tok/s` (`198.4 ms`) | **`16.84 tok/s`** (`59.37 ms/tok`) | **`3.34×` faster** |
| **Speculative C-code decode (`MTP2` + `N-Gram 6/127`)** | `3.86–4.27 tok/s` | **`22.31 tok/s`** (`44.83 ms/tok`) | **`5.2×` faster** |
| **Web UI stochastic code / pure prose / `--agent` decode** | `3.86–4.27 tok/s` | **`21.16 / 18.33 / 21.31–24.12 tok/s`** | **`4.3–5.6×` faster** |
| **Uncached live HTTP prefill (`958`–`1,824` tok)** | `~18–25 tok/s` | **`119.62–122.28 tok/s`** (`124.4–125.3 tok/s` trunk) | **`4.9–6.8×` faster** |
| **Background `preEncode` Turn-2 TTFT (`229` tok, `202` cached)** | `~2.5 s` | **`0.49 s`** (`0.71 ms` on exact hit; `18.6 GiB` cgroup RAM) | **`5.1×` faster** |

---

## Headline Performance (Post-Model-Load, CIX P1)

| Workload | Baseline | Current Engine | Gain |
|---|---:|---:|---:|
| **Target-only decode (`T=1`, no speculation)** | `7.66 tok/s` (`llama.cpp`) / `9.57` (init C) | **`11.23–11.88 tok/s`** (`84.2–89.1 ms/tok`) | **+46.6% to +55.1%** vs `llama.cpp` |
| **Pure prose / C-code decode (`MTP2` `q2h` + `Q4_K`)** | `10.26–12.50 tok/s` | **`15.20 / 16.59 tok/s`** (`65.8 / 60.3 ms/tok`) | **+59% to +73%** vs init `T=1` |
| **Code & file-edit decode (`N-Gram 6/127 + MTP2`)** | `13.11 tok/s` | **`17.69–17.80 tok/s`** (`56.2 ms/tok`) | **+86.0%** vs init `T=1` |
| **Live `pi` agentic tool loops (`2.5K–4.0K` ctx)** | `8.22–11.58 tok/s` | **`10.59–15.44 tok/s`** (`99.2–99.5%` tool-turn cache) | **+19% to +30%** |
| **1.3K–3.9K prefill (`MTP2 + N-Gram`, `--npu`)** | `22.49 tok/s` (`26.08` CPU) | **`39.87` cold / `40.73 tok/s` resident** (`37.06` @ `3.9K`) | **+81.1%** vs baseline |
| **1.3K–1.5K prefill (`40`-layer Trunk, `--npu`)** | `22.49 tok/s` (`26.08` CPU) | **`43.62` cold / `~52+ tok/s` resident** | **+93.9% to +131%** vs baseline |
| **Prefix / Sibling / Reasoning-Drop TTFT (`1.4K–4.0K`)** | `38.1–104.7 s` uncached | **`0.13 s` exact / `1.37 s` `pi` @ `4K` / `2.84 s` `vllm#75697` / `3.40 s` `vllm#75424`** | **`11.3x–301x` faster** |

---

## Key Highlights

- **Pure-C Zhouyi v3 NPU Prefill (`src/zhouyi_tec.c`, `src/npu_prefill.c`):** Assembles 128-bit Zhouyi X2 VLIW kernels (`q2k`, `q8f`, `f16`) in C, streams **fused single-launch `gate + up` (`22` N-groups)** + `q4m` `down` directly from a `720`-bundle zero-copy ASID0 arena (`5.84 ms` warm 24-row mixed MoE, `-32%` NPU job launches), and overlaps `80%`/`75%` dense `Q8_0` (`nrb = 2..28`) + MoE tiles asynchronously against CPU work.
- **WY Chunked Gated Delta-Net (`BT = 64`) & CoW Slabs (`src/layers.c`):** Factors 64-token prefill recurrences into L1-resident `4x4` NEON matrix multiplications (`-23.6%` GDN prefill time, `< 1e-5` FP32 state parity) backed by $O(1)$ refcounted 2 MiB Copy-on-Write slabs.
- **IEEE `FP16` QSA KV Cache & Register-Tiled 8:1 GQA (`src/layers.c`):** Halves scattered deep-context KV bandwidth (`pos = 2.4K` full-top-$k$ `QSA = 11.3 ms` `T=1` / `13.6 ms` `T=2`), saves **`704 MiB`** persistent KV RSS (`32K` ctx), and halves branched checkpoint KV tails.
- **Compact `MTP2` (`q2h` + `Q4_K` `blk.40`) & `Q8_0` `hc_ffn_down` (`src/quant*.c`, `src/speculative.c`):** Shares trunk `mmap` pages (`-1.08 GiB`), packs a `151.5 MiB` 2-bit coarse + top-256 exact-`Q8_0` rescored draft head, re-quantizes `blk.40` routed experts from `Q8_0` to `Q4_K` at load (`-423 MiB` RSS via `MADV_DONTNEED`, zero acceptance loss), and packs `hc_ffn_down_inject` to `Q8_0` (`-77 MiB`, `16.59 tok/s` C-code decode).
- **`vllm#75424` + `vllm#75697` Prefix Caching & Local Pi Provider (`src/speculative.c`, `tools/engine_server.c`):** Exports `256`/`64`/fine checkpoints in a single unsplit NPU pass, preserves divergent sibling KV tails, applies reasoning-aware tool-loop eviction (`WITHIN_TOOL_LOOP`), and replays native `call_chatcmpl-<seq>_0` token IDs (`99.2–99.5%` Pi tool-turn cache hits).
- **Dynamic Hardware Auto-Discovery (`src/hw_caps.h`, `Makefile`):** Zero hardcoded core IDs, thread counts, ISA flags, or RAM caps — automatically detects heterogeneous big/P cores, SVE2/FP16/BF16 support, and host RAM.

---

## Quickstart

### 1. Build & Verify

Build outputs, caches and scratch stay under the workspace's `tmp/qwen4-zhouyi-engine/`.

```bash
bash scripts/project-env.sh make paths validate-paths
bash scripts/project-env.sh make all check-offline
bash scripts/project-env.sh make check-shards MODEL_DIR=/path/to/Qwen4-35B-A3B-Q2_K-ggml-org
```

On Sigma, `check-shards` defaults to the original CIX three-shard Q2_K checkpoint. See [the Sigma `xe` runbook](docs/sigma-xe.md) for the exact MTP sidecar, optional Vulkan build and verification steps. See [the ARM backport note](docs/arm-backports.md) for portable fixes and the CIX verification checklist. Use `hw-m1` and `hw-prefill` only for authorised Zhouyi hardware checks.

### 2. Run the OpenAI API + Llama Chat Web UI Server (Foreground or `systemd`)

```bash
# Stage self-contained runtime (~/.local/lib/qwen4-zhouyi-engine) & enable user service:
make install-service
systemctl --user status qwen4-zhouyi-engine.service

# Or run directly in the foreground:
"$BUILD/engine_server" \
  --host 0.0.0.0 --port 9932 --npu \
  --mtp-model /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf
```

Open `http://<host-ip>:9932/` for the bundled Chat UI (with `Off` / `Low` / `High` / `Extra High` thinking controls and live `tok/s` badges), or point OpenAI clients and **Pi** (`pi --model zhouyi-qwen4/qwen4-35b-a3b:low`) at `http://127.0.0.1:9932/v1`.

### 3. Standalone CLI

```bash
"$BUILD/engine_main" --npu \
  --mtp-model /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type ngram-simple,draft-mtp \
  --prompt "Write a C function that sorts an array using quicksort." --max-tokens 128 \
  /path/to/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf
```

---

## Documentation

- **[Sigma Iris Xe Runbook & Options](docs/sigma-xe.md)** — Vulkan `ENABLE_XE=1` build, unified-RAM `HOST_CACHED` arenas, `qwen4-cix-sigma-lan.service` setup, Web UI speed settings, and `QWEN4_XE_*` tuning variables.
- **[Architecture & Math Spec](docs/architecture.md)** — Module map, 3-shard GGUF layout, why `Q8_0` weights exist & how `output_q2h` eliminates `Q8_0` draft bottlenecks, and exact `qwen4exp` equations.
- **[Zhouyi v3 NPU Kernels & VLIW Codegen](docs/npu-kernels.md)** — Pure-C X2 VLIW TEC assembler (`q2k`, `q8f`, `f16`), zero-copy ASID0 expert/dense arenas, cooperative NPU/CPU overlap, and driver safety rules.
- **[Prefix Caching, CoW Slabs & Speculation](docs/prefix-caching-and-speculation.md)** — 2 MiB CoW GDN slabs, `vllm#75424` in-pass multi-checkpoint export & branched KV tails, `vllm#75697` reasoning-aware eviction, `MTP2` + Ranked N-Gram, and `DFlash2` roofline analysis.
- **[Repetition Loop Root Causes, Sampling & Weight Repair](docs/qwen4-loop-mitigation-report.md)** — GDN/`</think>` state attractors, uncalibrated `IQ4_NL` PLE + 2-bit SwiGLU analysis, DRY/window penalties, `<think>` circuit-breaker, `--ple` override, and `RCO8` `Q4_K` weight repair.
- **[Benchmarks & Tuning Reference](docs/benchmarks.md)** — Full post-load prefill, decode, TTFT, and per-subsystem `QWEN4_PROFILE=1` tables plus environment variables.
- **[Local Pi Provider Setup](docs/pi-provider.md)** — `~/.pi/agent/models.json` configuration, tool-call token-ID replay, and multi-turn coding-agent usage.
- **[Implementation Tracker](plan.md)** — Verification gates, checklist history, and SHA-256 provenance.

---

## License

Original engine code and documentation are released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions. The vendored [Llama Chat Web UI](webui/PROVENANCE.md) includes third-party dependencies, OFL-1.1 fonts, and **CC-BY-NC-4.0** artwork (verify with `make check-webui`), and the six pinned NPU `.bin` reference blobs are covered by [`assets/SHIPPING_EXCEPTION.md`](assets/SHIPPING_EXCEPTION.md); the complete distribution is therefore not MIT-only.
