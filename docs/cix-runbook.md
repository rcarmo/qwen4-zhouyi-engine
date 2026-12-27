# CIX P1 service and benchmark runbook

Use this from the repository root on CIX. [Operating rules](../AGENTS.md) govern device safety. [I11](../plan.md#i11--long-context-diagnosis-27-dec-2026) records the long-context diagnosis; [I12](../plan.md#i12--cix-p1-review-and-next-experiments) tracks open work. This file describes how to operate the service, not a second checklist.

## Reference deployment (verified 27 December 2026)

- Source `c57eda2` on `main`, `GPU_BACKEND=mali NPU_BACKEND=cix`. Verify the running executable and override before assuming this configuration is still installed.
- CIX P1 MS-R1, `aarch64`, Cortex-A720 SVE2 with I8MM, Zhouyi v3 via `aipu` 6.2.0-1, Mali-G720 MC10 (`13b5:c8700008`) via Panthor and Mesa PanVK 26.1.6 on `6.18.65-current-cix-p1`. No CIX proprietary GPU driver, governor, firmware, bootloader or kernel changes were made. The Orion O6N results use a different driver, kernel and Q4_0 weights; do not copy its speedups into results for our Q2_K/Q4_K checkpoint.
- Original trunk: `/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf`. MTP: `/home/me/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf`. Vision: `mmproj-Qwen4-35B-A3B-Q8_0.gguf` beside the trunk, auto-discovered, SHA-256 `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491`. The deployment does not modify the checkpoint. Numerical reference is `/home/me/llama-cpp/src/models/qwen4exp.cpp`.
- Use `source /home/me/llama-cpp/tools/local/env.sh` or `bash scripts/project-env.sh make ...`. On this host the scratch root is `/tmp/llama-cpp`, on tmpfs. Do not assume any `/tmp` fixture, build, rollback copy or log survives a reboot. All reproducible inputs below come from committed source or local model paths; no benchmark script depends on an unpublished conversation.

### Service and rollback identity

`qwen4-zhouyi-engine.service` is a **user unit**, port `9932`, context `131072`, `--npu`, MTP2 + ranked adaptive n-gram. `ExecStart` is the tracked [unit](../systemd/user/qwen4-zhouyi-engine.service); the dev-only override lives at `~/.config/systemd/user/qwen4-zhouyi-engine.service.d/dev-i8.conf`:

```ini
[Service]
Environment=QWEN4_NPU_MOE_AUTO=1 QWEN4_MALI=1 QWEN4_MALI_QSA=1 QWEN4_MALI_QSA_PCT=6 QWEN4_MALI_GDN=0 QWEN4_MALI_COLS=0
```

**Installed, not recommended for all workloads:** adaptive NPU scheduling and 6% sparse suffix offload. Even a nine-row n-gram verification can dispatch a single GPU row and stage the full KV prefix. Use no GPU as the control. Mali dense and GDN are available in the binary but **disabled** in this override because they lost wall time on the full-model test. GPU does not execute width-one decode or routed K-quant experts. `/health` reports cumulative **successful submissions** in `gpu_gdn_jobs` and `gpu_sparse_jobs`, not layer or token counts. A probe below the sparse boundary can show zero sparse jobs even when correctly configured. `llama-qwen4-cix-p1.service` is disabled and inactive; do not start it.

| Staged binary in `~/.local/lib/qwen4-zhouyi-engine/bin/` | SHA-256 |
|---|---|
| `engine_server` (also checked against the running PID's `/proc/.../exe`) | `b46751b34e4f38be79bc68c2bc26bdf1659dfcbb5d044d33b29111f80c57037f` |
| `engine_main` | `f8f8fda70fa5a8fde3469e37c7ef23ad0df200aedae8a77985074988a51b10d2` |

The optional `qwen4-rexweb-preview.service` HTTPS bridge on `:9933` is transient. Its expiry does not mean the HTTP service on `:9932` is down. Check `/health` directly.

## Operate safely

Use one Bash shell. Define these helpers first. Only call `stop_idle` in a reserved maintenance window, with clients paused. If the slot check fails, leave the service alone.

```bash
source /home/me/llama-cpp/tools/local/env.sh
export XDG_RUNTIME_DIR=/run/user/$(id -u)
unit=qwen4-zhouyi-engine.service
stage="$HOME/.local/lib/qwen4-zhouyi-engine"
override="$HOME/.config/systemd/user/$unit.d/dev-i8.conf"
base=http://127.0.0.1:9932
check_live() {
    curl -fsS --retry 20 --retry-connrefused --retry-delay 1 "$base/health" || return 1
    curl -fsS "$base/slots" || return 1
    sha256sum "/proc/$(systemctl --user show -p MainPID --value "$unit")/exe" "$stage"/bin/engine_{server,main} || return 1
    cat "$override" /sys/module/aipu/refcnt
}
stopped() {
    test "$(systemctl --user is-active "$unit")" = inactive && test "$(</sys/module/aipu/refcnt)" = 0
}
stop_idle() {
    curl -fsS "$base/slots" | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s and all(x["is_processing"] is False for x in s) else 1)' || return 1
    systemctl --user stop "$unit" && stopped
}
check_live
```

**After any run:** inspect exit status and logs for errors first. A timeout or unresolved job is a quarantine event: no retry, driver unload, unmap, free or restart against that device. A zero refcount alone does not clear a fault. Never start a second full-model process. On normal completion, restore the service promptly, including after a run discarded for load:

```bash
stopped && systemctl --user start "$unit" && check_live
```

Expect `status=ok`, MTP, n-gram and NPU ready, idle slot `n_ctx=131072`, matching server hashes and `aipu` refcount **1** while serving. Check `/props` for vision and the preview only if active. Leave `llama-qwen4-cix-p1.service` inactive and disabled. Do not rely on a detached launcher to restore service.

## Build and rollback

**No staging needed for measurements.** Use the staged CLI for a baseline. To build a candidate, set an unsuffixed, out-of-tree `BUILD` and use the same flags for validation and staging. Mali needs `glslc`, `spirv-val`, Vulkan headers and `libvulkan.so.1`. Make appends `-mali`.

```bash
export BUILD="$PROJECT_TMP_ROOT/build/cix-candidate"
cix_make() { bash scripts/project-env.sh make GPU_BACKEND=mali NPU_BACKEND=cix "$@"; }
cix_make -j6 all check-offline check-webui check-repair
```

Only after successful offline checks: `stop_idle && cix_make check-shards`. Run device tests individually, then restore as above. Before a separately approved deployment, with service stopped and all gates passed, save the **whole** previous runtime (`stage-runtime` also replaces `assets/` and `webui/`):

```bash
backup_runtime() {
    stopped || return 1
    backup=$(mktemp -d "$PROJECT_TMP_ROOT/qwen4-rollback.XXXXXXXX") || return 1
    cp -a "$stage"/{bin,assets,webui} "$override" "$backup/" || return 1
    sha256sum "$backup"/bin/engine_{main,server} "$backup/dev-i8.conf" || return 1
    printf 'Backup: %s\n' "$backup"
}
```

Run `backup_runtime` and verify the copy before `cix_make stage-runtime`; never proceed after a failed backup. Keep a durable copy if rollback must survive reboot. Restore service and verify the new hashes. To roll back, stop when idle, verify zero refcount and no unresolved jobs, replace the staged `bin/`, `assets/`, `webui/` and override with the matching backup (do not overlay incompatible files), run `systemctl --user daemon-reload`, restart and verify. If the temporary backup is gone, rebuild the reference revision in a permanent checkout and repeat validation; do not assume identical hashes. To disable only sparse QSA, back up the override, change `QWEN4_MALI_QSA=0`, reload and restart at an idle boundary. No restage needed.

## Reproduce the 8K and 32K runs

Both sizes ran through the full model. **No quiet 32K pair yet.** The [Mali fixtures](mali-vulkan.md) test arithmetic, not full-model throughput. While the service is running, regenerate these raw source prompts and verify them against its tokenizer (no chat template):

```bash
FIX=$(mktemp -d "$PROJECT_TMP_ROOT/cix-bench.XXXXXXXX") || exit 1
export FIX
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

Reserve at least 25 minutes for one 32K pair (twice that for both orders). Check external CPU use over a sustained interval **and throughout each process**, not just load average at launch. Record external cores from `/proc/stat` minus the engine's CPU time, peak RSS, driver and governor, timings, job counts, IDs, errors and exit status. Discard contested runs; do not interrupt an outstanding job. Keep both modes on one executable. Use the same context capacity with room for generation.

```bash
cli="$stage/bin/engine_main"  # or: cli="$BUILD-mali/engine_main"
bench_one() (
    set -euo pipefail
    stopped || exit 1
    case "$1" in 8192|32768) ;; *) exit 2 ;; esac
    flags=()
    unset QWEN4_MALI QWEN4_NPU_MOE_PCT QWEN4_NO_NPU QWEN4_NO_XE QWEN4_NO_HEAD_REPLAY QWEN4_PREFILL_CHUNK
    case "$2" in
        npu) export QWEN4_MALI_QSA=0 ;;
        sparse6) flags=(--gpu); export QWEN4_MALI_QSA=1 ;;
        *) exit 2 ;;
    esac
    model="$HOME/models/Qwen4-35B-A3B-Q2_K-ggml-org"
    shards=("$model"/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf)
    mtp="$HOME/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf"
    export QWEN4_CTX_SIZE=65536 QWEN4_NPU_MOE_AUTO=1 QWEN4_PROFILE=1
    export QWEN4_PROFILE_GPU=1 QWEN4_PROFILE_MOE=1
    export QWEN4_MALI_COLS=0 QWEN4_MALI_GDN=0 QWEN4_MALI_QSA_PCT=6
    log="$FIX/$1-$2-$3.log"
    test -s "$FIX/$1.txt" && test -x "$cli" || exit 1
    set -C
    python3 -B tools/mali_freq.py "$cli" --npu "${flags[@]}" \
        --compact-hc --temp 0 --spec-type ngram-simple,draft-mtp --mtp-model "$mtp" \
        --prompt-file "$FIX/$1.txt" --max-tokens 32 --repeat-warm 1 "${shards[@]}" \
        > "$log" 2>&1
    grep -E '^(metrics:|token_ids:|speculative:|devfreq|MHz=)' "$log"
    stopped || exit 1
)
```

After verifying the fixtures and executable, use `stop_idle && bench_one 32768 npu r1`. Inspect the log and load before `bench_one 32768 sparse6 r1`. Repeat in reverse order with a new tag (`r2`) when feasible. Substitute `8192` for shorter tests. Restore service after the window using the procedure above. Log cold and replay separately; 32 outputs normally means 31 timed decode tokens. This is a source-continuation benchmark, not a retrieval or tool-use quality test.
