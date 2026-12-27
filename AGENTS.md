# Qwen4 unified dedicated engine (`CIX P1 Zhouyi + SVE2` & `Sigma Iris Xe + AVX-VNNI`)

This repository serves both hardware targets from one per-chipset source tree:
- **Core (`src/`):** portable `qwen4exp` graph, GGUF v3 reader, tokenizer, generic/coarse-head quantizers, CoW prefix/speculation (`MTP2`, `tree2`, bigram/ranked N-Gram, DRY), pure-C `--mmproj` vision, and Landlock `--agent` tools.
- **CPU (`src/cpu/{arm64,x86_64,generic}/`):** selected via `CPU_ISA`, independently of accelerator hardware. Keep ISA checks here, not in the shared graph.
- **NPU (`NPU_BACKEND=cix` on CIX P1):** `src/cix/` owns Zhouyi v3 driver, TEC and prefill policy.
- **GPU (`GPU_BACKEND=xe`, also `ENABLE_XE=1`):** `src/xe/` owns Intel Iris Xe Vulkan arenas and shaders. Disabled providers are in `src/accel_none/{gpu,npu}/`.

On CIX P1, this folder lives at `/home/me/projects/qwen4-zhouyi-engine` and
references `/home/me/llama-cpp` (`repo:` / `~/llama-cpp/`) as the numerical
oracle. On Sigma, use the permanent `<workspace>/qwen4-zhouyi-engine` checkout
(never place a checkout or worktree inside `tmp/`). Run full-model tests one at
a time with the live inference service stopped.

## Project state & navigation (read in this order)

1. **[`plan.md`](plan.md) — Single authoritative progress tracker & handoff:**
   Contains the current project state, the `A1`–`D3` implementation checklist,
   and the mandatory prior-feature reuse checklist. Start with
   [`docs/handoff-cix.md`](docs/handoff-cix.md) for the current CIX service,
   rollback and next benchmarks. Record every phase, decision, measurement,
   and blocker in `plan.md` before starting the next step; never report
   progress from memory or chat alone.
2. **[`docs/architecture.md`](docs/architecture.md) & [`docs/`](docs/) — Structured technical reference:**
   Maps core `src/`, CPU `src/cpu/`, CIX `src/cix/` and Xe `src/xe/`,
   all `tools/` binaries, the 3-shard `ggml-org` Q2_K checkpoint
   (`882` tensors) + MTP `blk.40` & `--mmproj` sidecars, the Zhouyi v3 TCB +
   `q2k`/`q4m`/`q8f` contract ([`docs/npu-kernels.md`](docs/npu-kernels.md)),
   Sigma Iris Xe Vulkan arenas ([`docs/sigma-xe.md`](docs/sigma-xe.md)),
   CoW/`vllm#75424`/`vllm#75697` prefix caching ([`docs/prefix-caching-and-speculation.md`](docs/prefix-caching-and-speculation.md)),
   anti-loop sampling & `RCO8` repair ([`docs/qwen4-loop-mitigation-report.md`](docs/qwen4-loop-mitigation-report.md)),
   and local Pi provider setup ([`docs/pi-provider.md`](docs/pi-provider.md)).
3. **Code work markers & build entry points:**
   - Locate remaining tasks by ID: `rg -n 'TODO\(|FIXME\(|NOTE\(' src tools Makefile`
   - Offline compile + unit/mock checks (never opens `/dev/aipu`): `make check-offline`
   - Offline 3-shard GGUF/HC/MoE checks (never opens `/dev/aipu`): `make check-shards`

## Scope and reuse

- Reference `/home/me/llama-cpp/src/models/qwen4exp.cpp` as the exact numerical
  oracle for the Qwen4-35B-A3B graph, and reuse the validated patterns from
  `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-zhouyi/` (`run-cix.sh`,
  `screen.py`, `matrix.py`, `expert.c`, `worker.py`). Read
  `/home/me/llama-cpp/docs/local/cix-p1/qwen4-zhouyi-serving.md` for measured
  wins, losses, and promotion checks before changing NPU dispatch.
- Keep the prior-feature reuse checklist in `plan.md` current as work proceeds.
- Target checkpoint: `/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/` unchanged
  (Q2_K routed gate/up, Q4_K routed down, Q8_0 shared expert & head).
- Decode stays on A720 CPU (scalar baseline first, then SVE2/NEON) unless a new
  measurement proves otherwise; the vector-unit width-1 decode loss is
  documented and must not be re-litigated without new evidence.

## Hardware and service state

- NPU: Arm China Zhouyi, platform device `CIXH4000:00`, driver `aipu` 6.2.0-1
  (DKMS), char device `/dev/aipu` (10:265). Driver headers/source:
  `/usr/src/aipu-6.2.0-1/armchina-npu/`.
- Staged worker and vendor toolchain:
  `~/.local/lib/llama-qwen4/86adb3135-zhouyi-staged/worker/` (SHA-256 checksums
  in `plan.md`); pinned `q4m` kernel blob in `assets/q4m_24x512x2048/`.
- The production Qwen4 service unit `llama-qwen4-cix-p1.service` (systemd user
  unit) was stopped and disabled on 21 December 2026 at the owner's direction
  for this campaign. Keep it stopped during campaign work. Restart only when
  instructed via `systemctl --user enable --now llama-qwen4-cix-p1.service`
  with `XDG_RUNTIME_DIR=/run/user/1000`, per
  `/home/me/llama-cpp/docs/local/cix-p1/qwen4-service-runbook.md`.

## Constraints

- Run builds and tests through `bash scripts/project-env.sh make` (on CIX P1,
  sourcing `/home/me/llama-cpp/tools/local/env.sh` is also respected). All
  build, cache, and test outputs stay outside the source checkout (`$PROJECT_TMP_ROOT`,
  i.e. `<workspace>/tmp/qwen4-zhouyi-engine/` on Piclaw workspaces or
  `/tmp/{llama-cpp,qwen4-zhouyi-engine}` on CIX P1). Use `make paths validate-paths`
  to inspect and verify this layout; never create build trees inside the source repo.
- Do not unload the `aipu` driver with a job outstanding; do not retry a
  timed-out kernel job; never unmap or `FREE_BUF` memory owned by an unresolved
  job. Quarantine `/dev/aipu` and fall back to CPU on any device error.
- No firmware or bootloader changes.
- Commits follow the fork rules; this folder's files may be committed only with
  the owner's checkpoint authorisation.
