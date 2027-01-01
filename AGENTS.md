# Qwen4 unified dedicated engine (CIX P1 Zhouyi + SVE2 and Sigma Iris Xe + AVX-VNNI)

This repository serves both hardware targets from one source tree. Code for
each chipset is in its own directory:

- `src/` contains the portable core: the `qwen4exp` graph, the GGUF v3 reader,
  the tokenizer, the generic and coarse-head quantizers, CoW prefix caching and
  speculation (`MTP2`, `tree2`, bigram and ranked N-Gram, DRY), pure-C
  `--mmproj` vision and the Landlock `--agent` tools.
- `src/cpu/{arm64,x86_64,generic}/` contains the CPU code. `CPU_ISA` selects it,
  independently of the accelerator hardware. Keep ISA checks in this directory.
  Do not put ISA checks in the shared graph.
- `src/cix/` contains the CIX P1 NPU provider (`NPU_BACKEND=cix`): the Zhouyi v3
  driver, TEC and prefill policy.
- `src/xe/` contains the Intel Iris Xe GPU provider: the Vulkan arenas and
  shaders. `GPU_BACKEND=xe` or `ENABLE_XE=1` selects it.
- `src/accel_none/{gpu,npu}/` contains the disabled GPU and NPU providers.

## Checkouts

- On CIX P1, the checkout is `/home/me/projects/qwen4-zhouyi-engine`. It uses
  `/home/me/llama-cpp` (also `repo:` or `~/llama-cpp/`) as the numerical oracle.
- On Sigma, use the permanent `<workspace>/qwen4-zhouyi-engine` checkout.
  Never put a checkout or worktree inside `tmp/`.

## Read first, in this order

1. [`plan.md`](plan.md) is the single progress tracker and handoff record. It
   contains the current project state, the `A1`–`D3` implementation checklist
   and the mandatory prior-feature reuse checklist.
   - For the CIX service, rollback and benchmark procedures, start with
     [`docs/cix-runbook.md`](docs/cix-runbook.md).
   - Record each phase, decision, measurement and blocker in `plan.md` before
     you start the next step.
   - Never report progress from memory or chat alone.
2. [`docs/architecture.md`](docs/architecture.md) and the other files in
   [`docs/`](docs/) are the technical reference. They describe:
   - core `src/`, CPU `src/cpu/`, CIX `src/cix/` and Xe `src/xe/`;
   - all `tools/` binaries;
   - the 3-shard `ggml-org` Q2_K checkpoint (`882` tensors), with the MTP
     `blk.40` and `--mmproj` sidecars;
   - the Zhouyi v3 TCB and the `q2k`/`q4m`/`q8f` contract
     ([`docs/npu-kernels.md`](docs/npu-kernels.md));
   - the Sigma Iris Xe Vulkan arenas ([`docs/sigma-xe.md`](docs/sigma-xe.md));
   - CoW, `vllm#75424` and `vllm#75697` prefix caching
     ([`docs/prefix-caching-and-speculation.md`](docs/prefix-caching-and-speculation.md));
   - anti-loop sampling and `RCO8` repair
     ([`docs/qwen4-loop-mitigation-report.md`](docs/qwen4-loop-mitigation-report.md));
   - local Pi provider setup ([`docs/pi-provider.md`](docs/pi-provider.md)).
3. Work markers and build entry points:
   - Find remaining tasks by ID: `rg -n 'TODO\(|FIXME\(|NOTE\(' src tools Makefile`
   - Offline compile, unit and mock checks: `make check-offline`. This target
     never opens `/dev/aipu`.
   - Offline 3-shard GGUF, HC and MoE checks: `make check-shards`. This target
     never opens `/dev/aipu`.

## Agent workflow

- Terra orchestrates and runs tests.
- Astra implements changes and writes test specifications.
- Sol independently reviews, tests and debugs.
- Luna handles CI and merging.

Rules:

- Delegate the stages in sequence. Use parallel agents only when Rui explicitly
  requests them.
- Pass the exact candidate commit from each stage to the next.
- If a requested model is unavailable, ask before you use a substitute.
- Use shell tools. Do not use terminal panes.

## Git, commits and publishing

- Work from verified GitHub `main`.
- Never merge the divergent Sigma branch wholesale. Preserve its useful
  unpublished changes and their provenance.
- Commits follow the fork rules. Commit files in this folder only with the
  owner's checkpoint authorisation.
- Rui's explicit merge request authorises that merge. Without it, get checkpoint
  authorisation before you commit or publish.
- Verify the final remote SHA. Report the actual CI status.

## Tests

- Run full-model tests one at a time. Stop the live inference service before
  each full-model test.
- Reuse the existing complex-sequence and agentic tests.
- Add deterministic mock and negative controls.
- Never execute model-generated code or tool calls during tests.
- Identify each result as a protocol pass, a model-quality observation or
  unmeasured behaviour. Do not combine these categories.

## Sigma service and deployment

Sigma is a development machine. It has **one inference service and one model
instance**.

1. Build while the live service is available.
2. Stop and drain the live instance before you run a candidate.
3. Replace the service after the tests pass.

For deployment:

- Use a bounded idle window, a detached shell or controller, a verified rollback
  and health checks.
- When Rui requests deployment, a brief client interruption is acceptable.
- Do not make iptables, nftables or other firewall changes.

## Builds and output paths

- Run builds and tests through `bash scripts/project-env.sh make`. On CIX P1,
  the build also respects a sourced `/home/me/llama-cpp/tools/local/env.sh`.
- Keep all build, cache and test outputs outside the source checkout, in
  `$PROJECT_TMP_ROOT`:
  - on Piclaw workspaces: `<workspace>/tmp/qwen4-zhouyi-engine/`;
  - on CIX P1: `/tmp/{llama-cpp,qwen4-zhouyi-engine}`.
- Never create build trees inside the source repository.
- Use `make paths validate-paths` to inspect and verify this layout.

## Scope and reuse

- Use `/home/me/llama-cpp/src/models/qwen4exp.cpp` as the exact numerical oracle
  for the Qwen4-35B-A3B graph.
- Reuse the validated patterns in
  `/home/me/llama-cpp/benchmarks/cix-p1/qwen4-zhouyi/`: `run-cix.sh`,
  `screen.py`, `matrix.py`, `expert.c` and `worker.py`.
- Before you change NPU dispatch, read
  `/home/me/llama-cpp/docs/local/cix-p1/qwen4-zhouyi-serving.md`. It records
  measured wins, losses and promotion checks.
- Keep the prior-feature reuse checklist in `plan.md` current as work proceeds.
- Do not change the target checkpoint,
  `/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/` (Q2_K routed gate/up, Q4_K
  routed down, Q8_0 shared expert and head).
- Keep decode on the A720 CPU: scalar baseline first, then SVE2/NEON. Change
  this only if a new measurement proves otherwise.
- The width-1 decode loss on the vector units is documented. Do not reopen it
  without new evidence.

## CIX P1 hardware and service state

- NPU: Arm China Zhouyi, platform device `CIXH4000:00`, driver `aipu` 6.2.0-1
  (DKMS), character device `/dev/aipu` (10:265).
- Driver headers and source: `/usr/src/aipu-6.2.0-1/armchina-npu/`.
- Staged worker and vendor toolchain:
  `~/.local/lib/llama-qwen4/86adb3135-zhouyi-staged/worker/`. Their SHA-256
  checksums are in `plan.md`.
- Pinned `q4m` kernel blob: `assets/q4m_24x512x2048/`.
- `llama-qwen4-cix-p1.service` is the production Qwen4 service, a systemd user
  unit. It was stopped and disabled on 21 December 2026 at the owner's direction
  for this campaign.
  - Keep it stopped during campaign work.
  - Restart it only when instructed, as
    `/home/me/llama-cpp/docs/local/cix-p1/qwen4-service-runbook.md` describes:

    ```sh
    XDG_RUNTIME_DIR=/run/user/1000 systemctl --user enable --now llama-qwen4-cix-p1.service
    ```

## Device and platform safety

- Do not unload the `aipu` driver while a job is outstanding.
- Do not retry a timed-out kernel job.
- Never unmap or `FREE_BUF` memory that an unresolved job owns.
- On any device error, quarantine `/dev/aipu` and fall back to the CPU.
- Do not change firmware or the bootloader.

## Records and clean-up

- Record decisions, test results and blockers in `plan.md`.
- Use `git worktree remove` to remove completed, clean and merged worktrees.
- Keep dirty, unmerged or uncertain work. Keep the rollback evidence you need.
- Clean up completed transient service units and task-owned scratch. Do not
  touch unrelated data.
