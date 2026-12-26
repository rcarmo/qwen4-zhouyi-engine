# Qwen4 Zhouyi dedicated engine campaign

On Sigma, use the permanent checkout `<workspace>/qwen4-zhouyi-engine` on
`xe`, tracking `gitea/xe`. Keep all maintained source, scripts, documentation
and fixtures here. Never put a checkout or development worktree in `tmp/`.
Commit and push each verified Xe checkpoint, then verify the remote branch.
Run full-model tests one at a time with the inference service stopped.

The original CIX notes below use `/home/me/llama-cpp` for the upstream
reference. Paths prefixed with `repo:` or `~/llama-cpp/` refer to that tree.

Goal: a standalone raw-C Qwen4-35B-A3B engine for the CIX P1 (Minisforum MS-R1)
Arm China Zhouyi NPU, modelled on single-model single-chip engines: bounded
resident weights, Zhouyi NPU-owned prefill matmul, A720 SVE2 CPU-owned decode,
with zero runtime Python, tinygrad, or llama.cpp dependencies.

## Project state & navigation (read in this order)

1. **[`plan.md`](plan.md) — Single authoritative progress tracker & handoff:**
   Contains the current project state, the `A1`–`D3` implementation checklist,
   the mandatory prior-feature reuse checklist, and the **Handoff for Next
   Model** starting sequence. Record every phase, decision, measurement, and
   blocker in `plan.md` before starting the next step; never report progress
   from memory or chat alone.
2. **[`docs/architecture.md`](docs/architecture.md) & [`docs/`](docs/) — Structured technical reference:**
   Maps all 10 `src/` C modules (`hw_caps`, `zhouyi`, `zhouyi_tec`, `npu_prefill`,
   `gguf`, `quant`/`quant_sve`, `tokenizer`, `layers`, `engine`, `speculative`),
   all `tools/` binaries, the 3-shard `ggml-org` Q2_K checkpoint (`882` tensors)
   + MTP `blk.40` sidecar, the Zhouyi v3 TCB + `q2k`/`q4m`/`q8f` contract
   ([`docs/npu-kernels.md`](docs/npu-kernels.md)), CoW/`vllm#75424`/`vllm#75697`
   prefix caching ([`docs/prefix-caching-and-speculation.md`](docs/prefix-caching-and-speculation.md)),
   benchmarks ([`docs/benchmarks.md`](docs/benchmarks.md)), and local Pi provider
   setup ([`docs/pi-provider.md`](docs/pi-provider.md)).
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

- Run builds and tests through `bash scripts/project-env.sh make` or
  `bash scripts/project-env.sh exec`. Keep build outputs, caches and scratch
  under the actual workspace's `tmp/qwen4-zhouyi-engine/{build,cache,runs}/`.
  Use `paths` and `validate-paths` to inspect and verify this layout. Do not
  use system temporary directories or change existing runtime state.
- Do not unload the `aipu` driver with a job outstanding; do not retry a
  timed-out kernel job; never unmap or `FREE_BUF` memory owned by an unresolved
  job. Quarantine `/dev/aipu` and fall back to CPU on any device error.
- No firmware or bootloader changes.
- Commits follow the fork rules; this folder's files may be committed only with
  the owner's checkpoint authorisation.
