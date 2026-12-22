# Qwen4-35B-A3B Zhouyi Engine

A standalone, zero-dependency pure-C inference engine and OpenAI-compatible HTTP/SSE server for **Qwen4-35B-A3B (`qwen4exp`)** on the **CIX P1 / Sky1** SoC (Minisforum MS-R1), combining **Armv9.2 SVE2** performance cores with the **Arm China Zhouyi v3 NPU (`/dev/aipu`)**.

No `llama.cpp`, `ggml`, Python, or vendor compiler libraries are linked at runtime — only `libc`, `libm`, `pthread`, `libgomp`, `MAP_SHARED` GGUF v3 `mmap`s, pure-C Zhouyi X2 VLIW machine-code generation, and direct `/dev/aipu` `ioctl`s.

---

## Headline Performance (Post-Model-Load, CIX P1)

| Workload | Baseline | Current Engine | Gain |
|---|---:|---:|---:|
| **Target-only decode (`T=1`, no speculation)** | `7.66 tok/s` (`llama.cpp`) / `9.57` (init C) | **`11.08 tok/s`** (`85.9–90.3 ms/tok`) | **+44.6%** vs `llama.cpp` |
| **Pure prose / C-code decode (`MTP2` `q2h`)** | `10.26–12.50 tok/s` | **`15.07 / 15.68 tok/s`** | **+57% to +64%** vs `T=1` |
| **Code & file-edit decode (`N-Gram 6/127 + MTP2`)** | `13.11 tok/s` | **`17.69–17.80 tok/s`** (`56.2 ms/tok`) | **+86.0%** vs `T=1` |
| **Live `pi` agentic tool loops (`2.5K–3.2K` ctx)** | `8.22–11.58 tok/s` | **`11.23–15.44 tok/s`** (`99.5%` tool-turn cache) | **+19% to +30%** |
| **1.3K–1.5K prefill (`MTP2 + N-Gram`, `--npu`)** | `22.49 tok/s` (`26.08` CPU) | **`37.58–38.42 tok/s`** (resident ASID0) | **+70.8%** vs baseline |
| **1.3K–1.5K prefill (`40`-layer Trunk, `--npu`)** | `22.49 tok/s` (`26.08` CPU) | **`47.62–48.27 tok/s`** (resident ASID0) | **+114.6%** vs baseline |
| **Prefix / Sibling / Reasoning-Drop TTFT (`1.4K` tok)** | `38.1–38.3 s` uncached | **`0.13 s` exact / `2.84 s` `vllm#75697` / `3.40 s` `vllm#75424`** | **`11.3x–301x` faster** |

---

## Quickstart

### 1. Build & Verify

Build outputs go out-of-tree to `$PROJECT_TMP_ROOT/build/zhouyi-engine` (or `${TMPDIR:-/tmp}/build/zhouyi-engine`):

```bash
make all
make check-offline                                           # CPU + mocked-driver + VLIW codegen tests
make check-shards MODEL_DIR=/path/to/Qwen4-35B-A3B-Q2_K      # 882-tensor, greedy parity, vllm#75424/#75697
make hw-m1 && make hw-prefill                                # Opt-in /dev/aipu hardware checks
```

### 2. Run the OpenAI API + Llama Chat Web UI Server

```bash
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

- **[Architecture & Math Spec](docs/architecture.md)** — Module map, 3-shard GGUF layout, why `Q8_0` weights exist & how `output_q2h` eliminates `Q8_0` draft bottlenecks, and exact `qwen4exp` equations.
- **[Zhouyi v3 NPU Kernels & VLIW Codegen](docs/npu-kernels.md)** — Pure-C X2 VLIW TEC assembler (`q2k`, `q8f`, `f16`), zero-copy ASID0 expert/dense arenas, cooperative NPU/CPU overlap, and driver safety rules.
- **[Prefix Caching, CoW Slabs & Speculation](docs/prefix-caching-and-speculation.md)** — 2 MiB CoW GDN slabs, `vllm#75424` in-pass multi-checkpoint export & branched KV tails, `vllm#75697` reasoning-aware eviction, `MTP2` + Ranked N-Gram, and `DFlash2` roofline analysis.
- **[Benchmarks & Tuning Reference](docs/benchmarks.md)** — Full post-load prefill, decode, TTFT, and per-subsystem `QWEN4_PROFILE=1` tables plus environment variables.
- **[Local Pi Provider Setup](docs/pi-provider.md)** — `~/.pi/agent/models.json` configuration, tool-call token-ID replay, and multi-turn coding-agent usage.
- **[Implementation Tracker](plan.md)** — Verification gates, checklist history, and SHA-256 provenance.

---

## License

Original engine code and documentation are released under the [MIT License](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions. The vendored [Llama Chat Web UI](webui/PROVENANCE.md) includes third-party dependencies, OFL-1.1 fonts, and **CC-BY-NC-4.0** artwork (verify with `make check-webui`), and the six pinned NPU `.bin` reference blobs are covered by [`assets/SHIPPING_EXCEPTION.md`](assets/SHIPPING_EXCEPTION.md); the complete distribution is therefore not MIT-only.
