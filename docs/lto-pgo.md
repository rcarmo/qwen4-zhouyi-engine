# Opt-in LTO and GCC PGO

The normal build remains unchanged. `LTO=1` adds link-time optimisation to compile and link, and selects a separate build directory. The x86 GCC LTO link forces libgcc's CPU-feature member because GCC may introduce references only during LTO. Arm and generic builds do not acquire an accelerator dependency. Compiler/version combinations must be validated independently; LTO may expose new diagnostics under `-Werror`.

For a model-free smoke test, run `bash scripts/project-env.sh make LTO=1 all check-offline`. This tests neither model parity nor performance. Use a dedicated `BUILD_CONFIG` for each concurrent build. Objects are separated by LTO, PGO, CPU and accelerator variant.

GCC profile modes are `PGO=generate` and `PGO=use`, with an explicit absolute `PGO_DIR` under `$PROJECT_TMP_ROOT/runs/` or `$PROJECT_TMP_ROOT/cache/`. Generate and use deliberately use the **same object paths**: GCC ties its `.gcda` files to those paths. `make clean` with the same backend and LTO/PGO options must remove that build variant between phases; it does not remove the profile. The build refuses a changed PGO phase/profile without cleaning. Missing or stale profile diagnostics remain errors; do not suppress them to make a release build pass. Use a fresh profile for each compiler, source and configuration; do not merge unrelated runs.

For an explicitly authorised, isolated **CPU-only full-model training window**, provide three shards and two representative UTF-8 prompt files (prose and code):

```sh
bash scripts/pgo-train.sh --confirm-isolated shard1.gguf shard2.gguf shard3.gguf prose.txt code.txt
```

The script creates a unique workspace-scoped build and profile directory, builds an instrumented `engine_main`, executes both prompt families with 128 output tokens and one warm replay, cleans only its own build variant, then builds a profile-use binary. It never controls services or devices. Its CPU-only corpus is an initial training input, not evidence that the resulting profile is representative of a CIX, GPU, MTP or production workload. For a different backend, train explicitly with that backend's verified safe workflow and identical build paths; never bypass device quarantine. Logs and profiles remain under the project run directory.

Before considering release, compare the exact baseline, LTO and LTO+PGO executables on held-out prompts with the same compiler, backend, thread settings and model. Record binary sizes, prefill and decode tokens/s, build time, greedy IDs and prefix/speculation/state parity. Include sampled/RNG tests and robustness checks. Do not change defaults on synthetic tests or timings from another machine. CIX measurements require a separately authorised safe recovery and maintenance window.
