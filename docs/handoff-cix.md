# CIX P1 development handoff — 27 December 2026

**Start here.** [`plan.md`](../plan.md) is the authoritative tracker; [I7](../plan.md#i7--compact-replay-and-cooperative-compute) and [I8](../plan.md#i8--development-service-upgrade) record the work and validation in order. [`AGENTS.md`](../AGENTS.md) has the safety rules. [Mali measurements and Orion O6N comparison](mali-vulkan.md) and [I6 baseline](benchmarks/cix-i6.md) explain the tuning decisions.

## Repository and machine

- Continue from GitHub `origin/main`, in `/home/me/projects/qwen4-zhouyi-engine`. History through `aa8a612` was fast-forwarded from `work/parallel-prefill`; `work/backend-split` was already an ancestor. Local work branch names were removed; remote historical refs were not deleted. The deployed binaries were built at **`c57eda2`**. Subsequent changes through this handoff are documentation only. The mirrored Gitea/GitHub `xe` tip `0c45044` is already in `main`; do not re-merge it as if it were new work.
- CIX P1 MS-R1, `aarch64`, Cortex-A720 SVE2 with I8MM, Zhouyi v3 via `aipu` 6.2.0-1, Mali-G720 MC10 (`13b5:c8700008`) via Panthor and Mesa PanVK 26.1.6 on `6.18.65-current-cix-p1`. No CIX proprietary GPU driver, governor, firmware, bootloader or kernel changes were made. The Orion O6N results use a different driver, kernel and Q4_0 weights; do not copy its speedups into results for our Q2_K/Q4_K checkpoint.
- Original trunk: `/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf`. MTP: `/home/me/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf`. Vision: `mmproj-Qwen4-35B-A3B-Q8_0.gguf` beside the trunk, auto-discovered, SHA-256 `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491`. The deployment does not modify the checkpoint. Numerical reference is `/home/me/llama-cpp/src/models/qwen4exp.cpp`.
- Use `source /home/me/llama-cpp/tools/local/env.sh` or `bash scripts/project-env.sh make ...`. On this host the scratch root is `/tmp/llama-cpp`, on tmpfs. Do not assume any `/tmp` fixture, build, rollback copy or log survives a reboot. All reproducible inputs below come from committed source or local model paths; no benchmark script depends on an unpublished conversation.

## What is running

`qwen4-zhouyi-engine.service` is a **user unit**, port `9932`, context `131072`, `--npu`, MTP2 + ranked adaptive n-gram. `ExecStart` is the tracked [unit](../systemd/user/qwen4-zhouyi-engine.service); the dev-only override lives at `~/.config/systemd/user/qwen4-zhouyi-engine.service.d/dev-i8.conf`:

```ini
[Service]
Environment=QWEN4_NPU_MOE_AUTO=1 QWEN4_MALI=1 QWEN4_MALI_QSA=1 QWEN4_MALI_QSA_PCT=6 QWEN4_MALI_GDN=0 QWEN4_MALI_COLS=0
```

Adaptive NPU scheduling and **6% sparse suffix offload** are live. Mali dense and GDN are available in the binary but **disabled** in this override because they lost wall time on the full-model test. GPU does not execute width-one decode or routed K-quant experts. `/health` reports cumulative **successful submissions** in `gpu_gdn_jobs` and `gpu_sparse_jobs`, not layer or token counts. A probe below the sparse boundary can show zero sparse jobs even when correctly configured. `llama-qwen4-cix-p1.service` is disabled and inactive; do not start it.

| Staged binary in `~/.local/lib/qwen4-zhouyi-engine/bin/` | SHA-256 |
|---|---|
| `engine_server` (also checked against the running PID's `/proc/.../exe`) | `b46751b34e4f38be79bc68c2bc26bdf1659dfcbb5d044d33b29111f80c57037f` |
| `engine_main` | `f8f8fda70fa5a8fde3469e37c7ef23ad0df200aedae8a77985074988a51b10d2` |

At the handoff, `/health` reported NPU and MTP ready, 555 NPU dense jobs, 7,047 MoE jobs, 10 GPU sparse jobs, and zero GPU GDN jobs. `aipu` refcount **1 while serving is expected**. The Rexweb viewer uses the transient `qwen4-rexweb-preview.service` over HTTPS at `https://cix-acpi:9933/`. It started at 11:02:47 UTC with `RuntimeMaxSec=8h`; if it expires or the machine reboots, the pane may stop loading even while the actual HTTP Web UI at `:9932` remains healthy. The bridge script was local scratch, not a deployed engine dependency. Follow the rexweb embed guidance if recreating the preview; never add certificates, private keys or Pi session data to the repo.

## Build, stage, verify, roll back

Use the same build variant for timing and deployment. `GPU_BACKEND=mali` requires `glslc`, `spirv-val`, Vulkan headers and `libvulkan.so.1`; `NPU_BACKEND=cix` uses the installed driver headers. The Makefile appends `-mali` to the base `BUILD` path. The main comparison platform for `GPU_BACKEND=xe` remains Sigma. An Arm host compilation or mocked Xe tests do not establish Xe hardware performance.

```bash
source /home/me/llama-cpp/tools/local/env.sh
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export BUILD="$PROJECT_TMP_ROOT/build/i9-handoff"
unit=qwen4-zhouyi-engine.service
stage="$HOME/.local/lib/qwen4-zhouyi-engine"
make -j6 GPU_BACKEND=mali NPU_BACKEND=cix all check-offline check-webui check-repair
curl -fsS http://127.0.0.1:9932/slots | python3 -c 'import json,sys;assert not any(s["is_processing"] for s in json.load(sys.stdin))'
systemctl --user stop "$unit"
test "$(</sys/module/aipu/refcnt)" = 0
make -s GPU_BACKEND=mali NPU_BACKEND=cix check-shards
# For a deployment, keep both binaries and copy the dev override before staging.
backup=$(mktemp -d "$PROJECT_TMP_ROOT/qwen4-rollback.XXXXXXXX")
cp -p "$stage"/bin/engine_{main,server} "$backup/"
cp -p "$HOME/.config/systemd/user/$unit.d/dev-i8.conf" "$backup/"
sha256sum "$backup"/engine_{main,server}
make -s GPU_BACKEND=mali NPU_BACKEND=cix stage-runtime
systemctl --user start "$unit"
curl -fsS --retry 20 --retry-connrefused --retry-delay 1 http://127.0.0.1:9932/health
```

The above is the procedure, **not** an instruction to re-stage the current verified binary just to start an investigation. Run one full-model/device benchmark at a time. Confirm idle slots before stopping the service. If a job times out, do not retry it, release outstanding job-owned memory or unload the driver; quarantine and follow `AGENTS.md`. Do not start the service if `/dev/aipu` is still owned by an unresolved job. Synthetic Vulkan fixtures do not open `/dev/aipu` or load the model; run them in isolation for reliable performance.

To roll back a new candidate, stop the service, verify refcount zero, restore the backed-up pair and override, `systemctl --user daemon-reload`, restart, and check `/health` and `/props`. **To disable only sparse GPU on the existing binary**, set `QWEN4_MALI_QSA=0` in `dev-i8.conf` and restart at an idle boundary; leave adaptive NPU on. To revert all the way to pre-I8 I5/I6, `/tmp/llama-cpp/i8/prior/` held CLI `ad40c456…` and server `3c6df983…` at handoff; restore those and remove `dev-i8.conf` after backing it up. If that temporary archive disappears, rebuild `b0096d4` with `GPU_BACKEND=none NPU_BACKEND=cix` in a separate permanent checkout, and an out-of-tree `BUILD`. Verify the new fallback binary rather than assuming the rebuild's hash matches. If a deployment changes the web assets or kernels as well, restore those from the same revision as its binaries instead of mixing versions.

## Results worth carrying forward

| Finding | Evidence and limitation |
|---|---|
| Adaptive MoE reduced exposed wait | 1,242-token auto/fixed/auto: **63.834 / 58.324 / 67.154 tok/s**, waits **202.845 / 2673.47 / 0.166 ms** across 40 blocks. Same eight IDs. Per-device, per-size-bucket controller uses worker and CPU completion; initial 24%, moves by 2 points within 16–40%; fixed env budget overrides. This is a development default, not a broad benchmark average. |
| Exact compact replay fixed the tested cold/replay drift | Save final **streams** at N and rescore the head; never cache sampled IDs. 2,579-token live replay: **6.883 ms**, all 2,579 prompt tokens cached, identical text within the same config. Noncompact retains N−1 behavior. Target vs speculative compact prose, and different CPU/GPU configs, can still differ. |
| Wider Q2H was safe and faster in the scan fixture | Bitwise **unrescored** comparison `M=3..8`; four-row scan **11.95 → 9.82 ms**, eight-row **23.89 → 19.61 ms**. Not a whole-decode speedup claim. |
| Sparse GPU correctness is established on the tested shapes, not a full-context win | Integrated projected fixtures at 8K/32K: NRMSE ~`5.3e-7`. 2,532-token graph: no GPU **64.212**, sparse 6% **64.300**, sparse 16% **60.087**, dense+GDN+sparse 16% **52.465 tok/s**. Same eight IDs. The 6% comparison is a tie within noise, not a reason to raise share. |
| GPU GDN has snapshot-capable CPU/GPU overlap, not a production speedup | Eight lanes per row, split heads and exports at boundaries passed synthetic state and graph checks. Direct FP32 recurrence is not the same comparator as fused CPU WY. The all-path HTTP run completed 360 GDN submissions (multiple segments per layer), 10 sparse jobs and **60.504 tok/s**, vs sparse-only **64.652 tok/s** with 10 sparse jobs. Different wording across modes, each exact replay matched its own cold run. |
| Clock ramp is not the main bottleneck in those long HTTP cases | Active samples all at 1 GHz; device runtime-active **16.712 s** all-path vs **2.342 s** sparse-only. Clocks reported while suspended are stale. No frequency writes. |

Validation at `c57eda2`: default, Xe and Mali `check-offline`, generic/no-device `check-offline`, Mali ASan+UBSan offline, CIX/Mali `check-shards` (882 tensors), repair and Web UI integrity passed. The exact shard gate is **not** proof of cross-mode compact parity. Live `/health`, `/props`, and HTTP tests proved the deployed branch, including actual Vulkan dispatches. Raw local evidence: `$PROJECT_TMP_ROOT/i8/{offmali,offxe,offnone,offgeneric,asan,mali-shards,mix3,all8,qsa8,qsa6,stock8,live-all,live-sparse}` and `$PROJECT_TMP_ROOT/i7/{auto8,auto8b,ctrl8}.source_target`. See [I8](../plan.md#i8--development-service-upgrade) for provenance. Do not report a 32K full-model result from a projected fixture.

## Resume here: full 8K/32K measurements before memory optimization

**Prepared and tokenizer-verified, not run through inference.** These are raw source prompts (no chat template, no retrieval claim). Build fixtures from the deployed source revision so future edits cannot change the token counts. While the service is still up, verify with the lightweight tokenizer endpoint (no inference):

```bash
source /home/me/llama-cpp/tools/local/env.sh
mkdir -p "$PROJECT_TMP_ROOT/i9"
export FIX="$PROJECT_TMP_ROOT/i9"
python3 -B - <<'PY'
import hashlib,json,os,pathlib,subprocess,urllib.request
files=('zhouyi','npu_prefill','zhouyi_tec')
source=b''.join(subprocess.check_output(['git','show',f'c57eda2:src/cix/{p}.c']) for p in files)
root=pathlib.Path(os.environ['FIX'])
for n,b,digest in [
    (8192,22898,'f8d9f0a86d8e2bee420fd8e1c653afab66ed85ec51c082831b1a354a20793a5d'),
    (32768,94742,'bff65c795b316c38c117bca31b848cdc5e966f0f4890bbe699e417cbcfe9cbdf'),
]:
    fixture=source[:b]
    assert hashlib.sha256(fixture).hexdigest()==digest
    req=urllib.request.Request('http://127.0.0.1:9932/tokenize',
        data=json.dumps({'content':fixture.decode('utf-8')}).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=20) as r:
        assert len(json.load(r)['tokens'])==n
    (root/f'{n}.txt').write_bytes(fixture)
    print(n,b,digest)
PY
```

Then stop the service after the idle check, confirm refcount zero, and use one `GPU_BACKEND=mali` executable for both modes. Do **not** use 8,192 or 32,768 as the context capacity for prompts of that exact size; generation needs room. Before the stop, estimate the maintenance window: from ~64 tok/s at 2.5K, **one** 32K prefill alone can take 8–10 minutes or more; do not mistake a shell timeout for a completed run. Start with an 8K pair. Example after the stop, from a shell where `BUILD` points to the unsuffixed directory above:

```bash
model="$HOME/models/Qwen4-35B-A3B-Q2_K-ggml-org"
shards=("$model"/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf)
mtp="$HOME/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf"
export QWEN4_CTX_SIZE=65536 QWEN4_NPU_MOE_AUTO=1 QWEN4_PROFILE=1
export QWEN4_PROFILE_GPU=1 QWEN4_PROFILE_MOE=1
export QWEN4_MALI_COLS=0 QWEN4_MALI_GDN=0 QWEN4_MALI_QSA_PCT=6
unset QWEN4_NPU_MOE_PCT QWEN4_NO_NPU QWEN4_NO_XE QWEN4_NO_HEAD_REPLAY QWEN4_PREFILL_CHUNK
for mode in npu sparse6; do
    test "$(systemctl --user is-active "$unit")" = inactive
    test "$(</sys/module/aipu/refcnt)" = 0
    flags=()
    export QWEN4_MALI_QSA=0
    if [ "$mode" = sparse6 ]; then flags=(--gpu); export QWEN4_MALI_QSA=1; fi
    python3 -B tools/mali_freq.py "$BUILD-mali/engine_main" --npu "${flags[@]}" \
        --compact-hc --temp 0 --spec-type ngram-simple,draft-mtp --mtp-model "$mtp" \
        --prompt-file "$FIX/8192.txt" --max-tokens 32 --repeat-warm 1 "${shards[@]}" \
        > "$FIX/8192-$mode.log" 2>&1
    grep -E '^(metrics:|token_ids:|speculative:|devfreq)' "$FIX/8192-$mode.log"
done
```

For the real comparisons, preserve machine load, timings distribution, peak RSS/runtimes/media state, driver/firmware identifiers, shader/NPU job failures, dispatch counts and actual cold/replay tokens. Reverse the pair order, hold chunk size and target/speculation mode constant, and separately check a structured long retrieval or Pi cross-turn fixture for quality. Keep no-GPU adaptive NPU as the primary control; separately test fixed budget and CPU-only if they answer a specific question. Synthesized KV inputs are correctness fixtures, not substitutes for full-model measurements. Restore the service once the device refcount is zero and check `/health` from both the service and preview if the latter is still running.

## Where to reduce memory traffic

1. **Measure staging per block first.** Current `src/mali/gpu_mixers.h:gpu_sparse` hands full K and V prefixes to `src/xe/xe_backend.c:qwen4_vk_mix`, which copies four bindings to shared coherent scratch, submits, runs the CPU tail callback, then reads back. Two `512 × FP16` KV rows cost **2 KiB per token per attention layer**, so ~16 MiB per layer at 8K and ~64 MiB at 32K, **per submission**. This repeats for each chunk. `stage_ms` includes setup/copies, `overlap_ms` includes host work before the fence, and `read_ms` includes readback. None alone is GPU-only time. Check `QWEN4_PROFILE_GPU=1`, `QWEN4_PROFILE_MOE=1` and `tools/mali_freq.py` with cold/reused requests.
2. **Reduce QSA bytes without changing visible keys.** Start with a bounded, sorted union of cells actually selected by GPU rows, remapping keys with exact CPU-selected IDs (including ties, causal tails and partial pools). Measure distinct cells/bytes, packing/remap cost and total time; per-query gather can duplicate more than copying a prefix. If that does not win, consider bounded per-layer resident KV with incremental dirty-range uploads, but budget ~640 MiB for full 32K KV on ten layers plus any MTP/staging. Do not use raw GGUF host import on PanVK. Resident versions must distinguish layer/session, live epoch, rollback/truncate and tree branch commits, image/RoPE state, and preEncode/cancellation. Reusing a stale GPU tail can silently produce plausible wrong tokens. Send only the sparse suffix of crossing chunks; keep pool selection on CPU.
3. **Separate recurrence outputs from state traffic.** `gpu_gdn` currently sends conv/gates/betas and initial GPU heads and reads outputs plus terminal state per segment; CPU handles other heads. Explore ping-pong buffers kept within a pass, exporting only at true snapshot boundaries, with a CPU fallback that never commits partial state. Preserve recurrence output norm/gates, the MTP pending row, and prefix/CoW ownership. Compare against fused WY, not just direct CPU recurrence. Do not enable GDN merely because a fixture matches.
4. **Promotion gates.** Keep a scratch allocation cap (currently 160 MiB/mixer, 64 KiB rounded end for the tested PanVK readback issue), nonfinite/finiteness checks, and lifetime/fence ownership. Command buffer/descriptor storage currently belongs to the serialized Vulkan provider; two queues do not by themselves make buffers safe to reuse. Add negative shape/coverage tests. When changing arithmetic, compare checked lane outputs, noncompact shard parity, cold/exact replay IDs and mismatched cross-mode logits, sparse 2052 transition and tail cells, and 8K/32K end-to-end deltas. Do not increase GPU share or change drivers based on occupancy or frequency alone.

No follow-up 8K/32K generation job is running at handoff. Work remaining is intentionally not marked complete in the tracker.
