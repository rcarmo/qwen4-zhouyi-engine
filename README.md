<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/xe-icon-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/xe-icon-light.svg" />
  <img src="docs/xe-icon.svg" alt="Qwen4 Xe Engine icon" width="96" height="96" align="right" />
</picture>

# Qwen4-35B-A3B Xe Engine

A standalone, zero-dependency pure-C inference engine, multimodal vision encoder, and OpenAI-compatible HTTP/SSE + Web UI server for **Qwen4-35B-A3B (`qwen4exp`)** on **Intel Core i5-1340P (`4P + 8E` AVX-VNNI/AVX2/F16C) + Iris Xe (`ENABLE_XE=1`)** unified-memory systems.

No `llama.cpp`, `ggml`, Python, or external ML frameworks are linked at runtime — only `libc`, `libm`, `pthread`, `libgomp`, `MAP_SHARED` GGUF v3 `mmap`s, and `libvulkan.so.1` over persistent unified-RAM `HOST_CACHED` Vulkan compute arenas (`1×` weight footprint, zero `userptr` writeback). Upstream Armv9.2 SVE2 + Zhouyi v3 NPU (`/dev/aipu`) support remains intact under `ENABLE_XE=0` (see [`docs/arm-backports.md`](docs/arm-backports.md)).

<br clear="right" />

---

The [matched Sigma service checks](docs/sigma-xe.md#matched-service-checks) cover uncached prefill, greedy decode, image replay and recovery after a client disconnect. See [CPU verification](docs/sigma-xe.md#cpu-verification) for the original CIX token sequences.

## Historical measurements after model load (Intel Core i5-1340P + Iris Xe)

| Workload (`RCO8` + `40.96 GB` `BF16` `--ple` + `MTP2`, `128K` ctx) | Initial Port (`C07a`) | Earlier `xe` runs | Gain |
|---|---:|---:|---:|
| **Target-only decode (`T = 1`, no speculation)** | `5.04 tok/s` (`198.4 ms`) | **`16.84 tok/s`** (`59.37 ms/tok`) | **`3.34×` faster** |
| **Speculative C-code decode (`MTP2` + `N-Gram 6/127`)** | `3.86–4.27 tok/s` | **`22.31 tok/s`** (`44.83 ms/tok`) | **`5.2×` faster** |
| **Web UI stochastic code / pure prose decode** | `3.86–4.27 tok/s` | **`21.16 / 18.33 tok/s`** (`19.84 tok/s` CLI prose) | **`4.3–5.0×` faster** |
| **Live `--agent` multi-turn tool loops (`128K` ctx)** | `1.90 tok/s` e2e (`125.7 s`) | **`21.31–24.12 tok/s` decode** (`9.62 s` warm 4-turn) | **`5.6–13.1×` faster** |
| **Uncached live HTTP prefill (`958`–`1,824` tok)** | `~18–25 tok/s` | **`119.62–122.28 tok/s`** (`119.74 tok/s` `1.96K` CLI) | **`4.9–6.8×` faster** |
| **`T = 1024` 40-layer trunk (`QWEN4_PROFILE=1`)** | `~44.9 s` (`22.8 tok/s`) | **`8.17–8.23 s`** (`124.4–125.3 tok/s`) | **`5.48×` faster** |
| **Prefix / `preEncode` / `--agent` cached TTFT** | `16.8–22.4 s` uncached | **`69.5 ms` exact / `0.49 s` `preEncode` / `0.63 s` `--agent`** | **`27×–241×` faster** |

---

## Key Highlights

- **High-Performance Server Defaults (`tools/engine_server.c`):** Out of the box, `engine_server` enables `--xe` (`ENABLE_XE=1`), `--compact-hc` (SmoothQuant `Q8_0` HC + fast SIMD/VNNI dispatch), `--reasoning-effort low`, Ranked Adaptive `6/127` N-Gram + auto-discovered `MTP2` (`draft_max = 2`) and `--mmproj` sidecars, dual plain + `--agent` zero-head startup KV/Vulkan pre-warming, append-only multi-turn KV/GDN prefix continuity (`0.34 s` post-tool follow-up TTFT) + same-turn/cross-turn assistant & tool-call DRY, and Web UI speed settings (`preEncodeConversation`, `backend_sampling`, `maxImageMPixels: 1`, and live `tok/s` telemetry).
- **Cooperative Iris Xe + 12-Core (`4P + 8E`) Execution (`src/xe_backend.c`, `src/xe_moe.comp`, `src/xe_q8_0.comp`, `src/quant_simd.c`):** Persistent unified-RAM `HOST_CACHED` Vulkan arenas (`subgroupAdd` `Q2_K`/`Q4_K` MoE and `Q8_0` shaders), zero-copy `qwen4_xe_moe_coop_reduce_ex` (`46%` Iris Xe dense experts overlapped with 12-core `shared_expert` + `8`-column `q2k_mm_dual_vnni_fast`/`q4k_mm_dual_vnni_fast`), and `8×8` VNNI `Q8_0` with per-block rounding (`q8_pack8x8_vnni`).
- **Attention and GDN (`src/layers.c`):** Dense prefill uses eight-query Flash-GQA. For the CIX checkpoint, sparse attention selects 512 four-token pools and includes the incomplete causal tail. The first sparse row is token 2,052. GDN pairs heads `(kh, kh+16)` for the convolution and WY update. See [Sigma measurements](docs/sigma-xe.md#sparse-attention-review).
- **Zero-Copy Shared `151.5 MiB` `q2h_mx4_vnni` Head & Async `41 GB` `BF16` `--ple` (`src/quant.c`, `src/engine.c`, `src/speculative.c`):** Shares one `151.5 MiB` `2`-bit coarse + exact-`Q8_0` top-`384` rescored head across trunk and `blk.40` MTP (`head` `4.23 ms` @ `T=1`, `5.90 ms` @ `T=2`, `0 B` extra RAM), splits `blk.40` `eh_proj` (`-37.5%` FLOPs), and overlaps `QD = 12` parallel `--ple` NVMe reads behind `MADV_WILLNEED` (`18.6 GiB` cgroup RAM at `128K` ctx, `0 B` swap).
- **Pure-C Vision (`--mmproj`) & Landlock `--agent` Sandbox (`src/vision.c`, `src/agent_tools.c`):** 27-layer ViT + `2×2` `qwen3vl_merger` + 3D Interleaved M-RoPE `[11, 11, 10]` (`2.63 s` warm for `1,200` patches -> `300` visual tokens) and built-in `bash`, `read`, `write`, `edit` tools confined by `O_NOFOLLOW` and Linux Landlock LSM (`abi = 11`).

---

## Quickstart

### 1. Build & Verify

On Sigma, edit and build from `<workspace>/qwen4-zhouyi-engine` (`xe`, tracking `gitea/xe`). Keep checkouts outside `tmp/`. Build outputs, caches and test runs stay under `<workspace>/tmp/qwen4-zhouyi-engine/`.

```bash
BUILD_CONFIG=sigma-e2e bash ./scripts/project-env.sh make paths validate-paths
BUILD_CONFIG=sigma-e2e bash ./scripts/project-env.sh make ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include \
  all check-offline check-repair check-webui
# On Sigma stop the service first. Never run two full models together.
BUILD_CONFIG=sigma-e2e bash ./scripts/project-env.sh make -j1 ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include \
  check-xe-fallback check-shards
```

See [the Sigma `xe` runbook](docs/sigma-xe.md) for SPIR-V shader verification (`scripts/build-xe-shader.sh check`), `hw-xe` / `hw-xe-moe` hardware checks, `RCO8` weight repair, and `QWEN4_XE_*` options.

### 2. Run the OpenAI API + Web UI Server

All high-performance flags (`--xe`, `--compact-hc`, `--reasoning-effort low`, `N-Gram 6/127`, sibling `mtp-*`/`mmproj-*` auto-discovery, startup KV/Vulkan pre-warming, and Web UI speed settings) are enabled by default:

```bash
"$BUILD/engine_server" \
  --host 0.0.0.0 --port 9932 --alias qwen4-xe-mtp --agent \
  --ple /path/to/per_layer_token_embd_bf16.gguf \
  /path/to/Qwen4-35B-A3B-Q2_K-RCO8-0000{1,2,3}-of-00003.gguf
```

Stage binaries + assets + Web UI to `~/.local/lib/qwen4-zhouyi-engine` with `make ENABLE_XE=1 ... stage-runtime` (see [`systemd/user/qwen4-cix-sigma-lan.service`](systemd/user/qwen4-cix-sigma-lan.service)). Open `http://<host-ip>:9932/` for the bundled Web UI or point OpenAI / PiClaw / `pi` clients (`local-cix/qwen4-xe-mtp`) at `http://<host-ip>:9932/v1`.

### 3. Standalone CLI

```bash
"$BUILD/engine_main" --xe --compact-hc \
  --ple /path/to/per_layer_token_embd_bf16.gguf \
  --mtp-model /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --prompt "Write a compact C function uint32_t fnv1a32(const void *data, size_t len)." --max-tokens 96 \
  /path/to/Qwen4-35B-A3B-Q2_K-RCO8-0000{1,2,3}-of-00003.gguf
```

---

## Documentation

- **[Sigma Iris Xe Runbook & Options](docs/sigma-xe.md)** — Vulkan `ENABLE_XE=1` build, unified-RAM `HOST_CACHED` arenas, `qwen4-cix-sigma-lan.service` setup, Web UI speed settings, and `QWEN4_XE_*` tuning variables.
- **[Architecture & Math Spec](docs/architecture.md)** — Module map, 3-shard GGUF layout, `output_q2h` coarse/exact head, and `qwen4exp` equations.
- **[Prefix Caching, CoW Slabs & Speculation](docs/prefix-caching-and-speculation.md)** — 2 MiB CoW GDN slabs, `vllm#75424` in-pass multi-checkpoint export & branched KV tails, `vllm#75697` reasoning-aware eviction, and `MTP2` + Ranked N-Gram.
- **[Repetition Loop Root Causes, Sampling & Weight Repair](docs/qwen4-loop-mitigation-report.md)** — Uncalibrated `IQ4_NL` PLE + 2-bit SwiGLU analysis, DRY/window penalties, `<think>` circuit-breaker, `--ple` override, and `RCO8` `Q4_K` weight repair.
- **[ARM / CIX P1 Backport & Zhouyi NPU Notes](docs/arm-backports.md)** — Portable fixes and CIX P1 / [Zhouyi X2 VLIW kernel](docs/npu-kernels.md) reference.
- **[Local Pi Provider Setup](docs/pi-provider.md)** — `models.json` configuration, tool-call token-ID replay, and multi-turn coding-agent usage.
- **[Implementation Tracker](plan.md)** — Verification gates, checklist history, and SHA-256 provenance.

---

## License

Original engine code and documentation are released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions. The vendored [Llama Chat Web UI](webui/PROVENANCE.md) includes third-party dependencies, OFL-1.1 fonts, and **CC-BY-NC-4.0** artwork (verify with `make check-webui`), and the six pinned NPU `.bin` reference blobs are covered by [`assets/SHIPPING_EXCEPTION.md`](assets/SHIPPING_EXCEPTION.md); the complete distribution is therefore not MIT-only.
