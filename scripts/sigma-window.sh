#!/usr/bin/env bash
# Sigma-only service isolation. Only the fixed, budgeted model runner may run in the window.
set -euo pipefail
if [[ $# -lt 4 || $1 != --confirm-service-window || $2 != --max-seconds || ! $3 =~ ^[1-9][0-9]*$ || $4 != -- ]]; then
 echo "Usage: $0 --confirm-service-window --max-seconds N -- timing [staged-cpu options] | parity --trace off|on --base ELF --base-pin SHA --instrumented ELF --build-pin SHA --weights DIR | qsa-replay --exe-pin SHA --weights-pin SHA --source-pin SHA [--align on|off] | parity-align --exe-pin SHA --weights-pin SHA --source-pin SHA | train --bundle PATH shard1 shard2 shard3 prose code" >&2; exit 2
fi
max=$3; shift 4; (( $# )) || exit 2
mode=$1; shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
runner="$script_dir/staged-cpu.py"; launcher="$script_dir/cpu-budget-run.sh"
[[ -x $launcher ]] || { echo 'ABORT: missing fixed budget launcher' >&2; exit 2; }
: "${QWEN4_RUN_DIR:?Use project-env.sh exec}" "${PROJECT_TMP_ROOT:?Use project-env.sh exec}"
is_engine() { [[ ${1##*/} == engine_main && -x $1 && -f $1 && $(head -c4 "$1" | od -An -tx1 | tr -d ' \n') == 7f454c46 ]]; }
case $mode in
 parity-align)
  runner="$script_dir/qsa-window.py"
  [[ $max == 450 && $# == 6 && $1 == --exe-pin && $3 == --weights-pin && $5 == --source-pin &&
     ! -v QWEN4_QSA_ALIGN_64 && $2 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ && $6 =~ ^[0-9a-f]{64}$ &&
     -f $runner && ! -L $runner && ! -L $launcher ]] || {
    echo 'ABORT: parity-align requires 450 seconds, clean environment and three reviewed pins' >&2; exit 2; }
  umask 077
  /usr/bin/python3 -I -B "$runner" --matrix-preflight "$2" "$4" "$6" || exit 2
  set -- /usr/bin/python3 -I -B "$runner" --matrix-window "$2" "$4" "$6" ;;
 qsa-replay)
  runner="$script_dir/qsa-window.py"
  # Preserve the reviewed control. Only one optional trailing pair; never
  # derive a mode from the caller's environment or forward arbitrary flags.
  align=off
  if [[ $# == 8 && $7 == --align && ( $8 == on || $8 == off ) ]]; then
    align=$8; set -- "$1" "$2" "$3" "$4" "$5" "$6"
  fi
  [[ $max == 270 && $# == 6 && $1 == --exe-pin && $3 == --weights-pin && $5 == --source-pin &&
     ! -v QWEN4_QSA_ALIGN_64 && $2 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ && $6 =~ ^[0-9a-f]{64}$ &&
     -f $runner && ! -L $runner && ! -L $launcher ]] || {
    echo 'ABORT: qsa-replay requires 270 seconds, clean environment and --exe-pin SHA --weights-pin SHA --source-pin SHA [--align on|off]' >&2; exit 2; }
  umask 077
  source_pin=$(/usr/bin/python3 -I -B "$runner" --preflight "$2" "$4" "$align") || exit 2
  [[ $source_pin == "$6" ]] || { echo 'ABORT: reviewed QSA source pin mismatch' >&2; exit 2; }
  set -- /usr/bin/python3 -I -B "$runner" --inside-window "$2" "$4" "$align" "$source_pin" ;;
 parity)
  runner="$script_dir/parity-cpu.py"
  [[ $# == 12 && ${#max} -le 3 && $max -le 450 && -f $runner && ! -L $runner && ! -L $launcher ]] || {
    echo 'ABORT: parity requires the fixed helper, six flag/value pairs and at most 450 seconds' >&2; exit 2; }
  # Validate the exact argument vector and reviewed inputs before any service
  # access. The helper rechecks pins after isolation and before every leg.
  if ! /usr/bin/python3 -I -B - "$runner" "$@" <<'PYTHON'
import os, re, runpy, sys
from pathlib import Path
from types import SimpleNamespace

def require(ok):
    if not ok: raise ValueError()

try:
    opts = dict(zip(sys.argv[2::2], sys.argv[3::2]))
    require(set(opts) == {'--trace','--base','--base-pin','--instrumented','--build-pin','--weights'})
    require(opts['--trace'] in ('on','off'))
    for key in ('--base-pin','--build-pin'): require(re.fullmatch('[a-f0-9]{64}', opts[key]))
    project = Path(os.environ['PROJECT_TMP_ROOT']).resolve(strict=True)
    root = Path(os.environ['QWEN4_RUN_DIR']).resolve(strict=True)
    require(root.is_relative_to(project/'runs') and Path(os.environ['TMPDIR']).resolve(strict=True) == root/'tmp')
    result = root/('parity-trace-'+opts['--trace'])
    require(not result.exists() and not result.is_symlink())
    for key in ('--base','--instrumented','--weights'):
        value = opts[key]
        require(re.fullmatch(r'/[A-Za-z0-9_./+-]+', value))
        path = Path(value).resolve(strict=True)
        require(str(path) == value)
        if key == '--weights':
            require(path.is_dir())
        else:
            require(path.parent.parent == project/'build' and path.name == 'engine_main')
            require(path.is_file() and os.access(path, os.X_OK))
            # Reject unrelated/renamed ELFs and reversed builds. These CLI
            # markers are sanity checks; the reviewed pins are authoritative.
            require(path.stat().st_size <= 64 * 1024 * 1024)
            image = path.read_bytes()
            header = image[:64]
            require(b'engine_main: MTP blk.40 ready' in image and b'--repeat-warm' in image)
            require((b'draft_split: round=' in image) == (key == '--instrumented'))
            require(len(header) == 64 and header[:7] == b'\x7fELF\x02\x01\x01')
            require(header[16:18] in (b'\x02\x00', b'\x03\x00') and header[18:20] == b'\x3e\x00')
        opts[key] = path
    require(not opts['--base'].samefile(opts['--instrumented']))
    helper = runpy.run_path(sys.argv[1])
    helper['plan'](opts['--trace'] == 'on')
    helper['inputs'](SimpleNamespace(**{k[2:].replace('-','_'): v for k,v in opts.items()}))
except Exception:
    sys.exit(2)
PYTHON
  then echo 'ABORT: invalid parity flags, paths, output directory or input pins' >&2; exit 2; fi
  set -- /usr/bin/python3 -I -B "$runner" --execute --confirm-isolated "$@" ;;
 timing)
  [[ -f $runner ]] || { echo 'ABORT: missing staged runner' >&2; exit 2; }
  # Reject alternate launchers and require prebuilt ELF engine_main binaries before any stop.
  need_binary=0; binaries=0
  for arg in "$@"; do
   if (( need_binary )); then
     path=${arg#*=}; [[ $arg == *=* ]] && is_engine "$path" || { echo 'ABORT: binary must be a prebuilt ELF engine_main' >&2; exit 2; }
     need_binary=0; binaries=$((binaries+1)); continue
   fi
   case $arg in --binary) need_binary=1;; --binary=*|--launcher|--launcher=*|--confirm-isolated|--plan-only) echo "ABORT: forbidden runner option $arg" >&2; exit 2;; esac
  done
  (( binaries > 0 && need_binary == 0 )) || { echo 'ABORT: supply prebuilt --binary label=.../engine_main' >&2; exit 2; }
  set -- /usr/bin/python3 -B "$runner" --confirm-isolated --launcher "$launcher" "$@" ;;
 train)
  [[ $# == 7 && $1 == --bundle && -f $script_dir/pgo-train.sh ]] || { echo 'ABORT: train requires a prepared bundle and five inputs' >&2; exit 2; }
  bundle=$(realpath -e "$2") || exit 2
  case "$bundle" in "$PROJECT_TMP_ROOT"/runs/*) ;; *) echo 'ABORT: bundle outside project run root' >&2; exit 2;; esac
  [[ -f $bundle/prepared && -f $bundle/build-path && ! -e $bundle/train.started ]] || { echo 'ABORT: bundle is not fresh/prepared' >&2; exit 2; }
  is_engine "$(cat "$bundle/build-path")/engine_main" || { echo 'ABORT: missing prebuilt instrumented ELF engine' >&2; exit 2; }
  shift 2
  export PGO_LAUNCHER="$launcher"
  set -- /usr/bin/bash "$script_dir/pgo-train.sh" train --bundle "$bundle" --confirm-isolated "$@" ;;
 *) echo 'ABORT: only fixed model-only timing/train/parity/parity-align/qsa-replay are permitted; builds are forbidden' >&2; exit 2;;
esac
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
unit=qwen4-cix-sigma-lan.service
log="$QWEN4_RUN_DIR/window-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee "$log") 2>&1
exec 9>"$PROJECT_TMP_ROOT/runs/sigma-window.lock"; flock -n 9 || { echo 'ABORT: another window controller holds lock'; exit 2; }
svc() { systemctl --user "$@"; }
bench_clear() {
  # A waiting start can have neither an active unit nor a process yet. Read
  # jobs first so a transition from queued to active cannot slip between reads.
  local jobs units
  jobs=$(svc list-jobs 'qwen4-bench-*.service' --no-legend --no-pager --plain) || return 1
  units=$(svc list-units 'qwen4-bench-*.service' --state=active,activating,deactivating,reloading --no-legend --no-pager --plain) || return 1
  [[ -z $jobs && -z $units ]]
}
models() { ps -eo pid=,comm= | awk '$2 ~ /^(engine_server|engine_main|qsa_replay|parity_align|llama-server|ollama|llama_server|llama-cli)$/ {print}'; }
health() { curl -fsS --max-time 3 http://127.0.0.1:9932/health | /usr/bin/python3 -I -B -c 'import json,sys; d=json.load(sys.stdin); assert d["status"]=="ok" and d["mtp_ready"] is True'; }
idle() { curl -fsS --max-time 3 http://127.0.0.1:9932/slots | /usr/bin/python3 -I -B -c 'import json,sys; s=json.load(sys.stdin); assert s and all(x.get("is_processing") is False for x in s)'; }
snapshot() {
 printf '%s %s load=%s\n' "$(date -Is)" "$1" "$(cut -d' ' -f1-3 /proc/loadavg)"
 grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
 awk '$1=="pswpin" || $1=="pswpout"' /proc/vmstat
 for f in /proc/pressure/{cpu,memory,io}; do echo "$f"; cat "$f"; done
}
under() { awk -v x="$1" -v n="$2" 'BEGIN {exit !(x+0<n+0)}'; }
pressure_ok() { under "$(cut -d' ' -f1 /proc/loadavg)" 3 && under "$(awk '$1=="some" {split($2,a,"=");print a[2]}' /proc/pressure/cpu)" 3 && under "$(awk '$1=="some" {split($2,a,"=");print a[2]}' /proc/pressure/memory)" 2; }
read_swap_out() { awk '$1=="pswpout" {print $2; found=1} END {exit !found}' /proc/vmstat; }
swap_ok() {
  local now
  now=$(read_swap_out) && [[ $now =~ ^[0-9]+$ ]] || { echo 'ABORT: cannot read host swap-out counter'; return 1; }
  (( now <= swap_at_stop )) || { echo "ABORT: window swap-out grew by $((now-swap_at_stop)) pages"; return 1; }
}
# Linux uptime is monotonic (including suspend), in centiseconds. Use wall
# timestamps for human logs only. A clock read failure must never allow a leg.
window_ticks() {
  local up rest
  read -r up rest </proc/uptime && [[ $up =~ ^[0-9]+\.[0-9]{2}$ ]] || return 1
  printf '%s\n' "$((10#${up/./}))"
}
within_budget() {
  local now
  now=$(window_ticks) && (( now < deadline_cs ))
}
child=; model_pgid=; restore_needed=0; stop_at=; launching=0; pending=0
interrupt() {
  if (( launching )); then pending=$1; return 0; fi
  echo "ABORT: controller interrupted ($1)"; exit "$1"
}
group_members() { ps -eo pgid=,pid=,stat= | awk -v g="$model_pgid" '$1==g && $3 !~ /^Z/ {print}'; }
restore() {
 rc=$?; trap - EXIT; trap '' INT TERM; set +e
 if (( launching )) || [[ -n $child && $model_pgid != "$child" ]]; then
   echo 'RESTORE BLOCKED: uncertain workflow PID/process group'; exit 97
 fi
 if [[ -n $child ]]; then
   echo "$(date -Is) draining workflow pid=$child"
   # The recorded child may not yet have entered setsid(). In that case
   # signal the direct child and still require an empty group after wait.
   kill -TERM -- "-$model_pgid" 2>/dev/null || kill -TERM "$child" 2>/dev/null
   if [[ $mode == parity || $mode == qsa-replay || $mode == parity-align ]]; then
     # The helper allows 15 s for its launcher to drain. Never wait forever
     # or restart over a stuck workflow after a controller timeout or TERM.
     for _ in {1..20}; do kill -0 "$child" 2>/dev/null || break; sleep 1; done
     if kill -0 "$child" 2>/dev/null; then echo "RESTORE BLOCKED: $mode workflow did not drain"; exit 97; fi
   fi
   wait "$child"
   child=
 fi
 if (( restore_needed )); then
   # Never restart while the model-only runner's process group, any model,
   # or any of its transient services may remain alive.
   if [[ -n $model_pgid ]]; then
     members=$(group_members) || { echo 'RESTORE BLOCKED: cannot verify workflow process group'; exit 97; }
     if [[ -n $members ]]; then echo 'RESTORE BLOCKED: workflow process group has live children'; echo "$members"; exit 97; fi
   fi
   model_list=$(models) || { echo 'RESTORE BLOCKED: cannot enumerate models'; exit 97; }
   if [[ -n $model_list ]]; then
     echo 'RESTORE BLOCKED: model process remains; manual intervention required'; echo "$model_list"; exit 97
   fi
   listen=$(ss -Hltn '( sport = :9932 )') || { echo 'RESTORE BLOCKED: cannot verify port'; exit 97; }
   if [[ -n $listen ]]; then echo 'RESTORE BLOCKED: port 9932 unexpectedly occupied'; exit 97; fi
   bench_clear || { echo 'RESTORE BLOCKED: benchmark jobs or units remain or cannot be verified'; exit 97; }
   echo "$(date -Is) restoring originally active $unit"
   svc start "$unit" || { echo 'RESTORE FAILED: start failed'; exit 98; }
   ready=0
   for _ in {1..45}; do if health 2>/dev/null; then ready=1; break; fi; sleep 1; done
   if (( ! ready )); then echo 'RESTORE FAILED: health not ready'; [[ $mode == qsa-replay || $mode == parity-align ]] || svc status --no-pager -n 8 "$unit"; exit 98; fi
   newpid=$(svc show -p MainPID --value "$unit"); cg=$(svc show -p ControlGroup --value "$unit")
   if ! [[ $newpid -gt 1 && $(stat -c %u "/proc/$newpid") = $(id -u) ]] || ! grep -Fxq "0::$cg" "/proc/$newpid/cgroup"; then echo 'RESTORE FAILED: owner or cgroup'; exit 98; fi
   if [[ $mode == qsa-replay || $mode == parity-align ]]; then
     model_list=$(models) && [[ $model_list =~ ^[[:blank:]]*$newpid[[:blank:]]+engine_server$ ]] && bench_clear || {
       echo 'RESTORE FAILED: cannot verify sole restored server and transient drain'; exit 98; }
   fi
   echo "restored_pid=$newpid downtime_seconds=$(( $(date +%s)-stop_at )) workflow_rc=$rc"
   idle && echo 'restored slots idle' || echo 'restored slot busy or unavailable; check clients'
   snapshot restored
 fi
 exit "$rc"
}
trap restore EXIT
trap 'interrupt 130' INT
trap 'interrupt 143' TERM
pressure_ok || { echo 'ABORT: initial host pressure'; exit 10; }
svc is-active --quiet "$unit" || { echo 'ABORT: unit was not active'; exit 10; }
pid=$(svc show -p MainPID --value "$unit"); cg=$(svc show -p ControlGroup --value "$unit")
test "$pid" -gt 1 && test "$(stat -c %u "/proc/$pid")" = "$(id -u)" && grep -Fxq "0::$cg" "/proc/$pid/cgroup" || { echo 'ABORT: ownership or cgroup mismatch'; exit 10; }
model_list=$(models) && [[ $model_list =~ ^[[:blank:]]*$pid[[:blank:]]+engine_server$ ]] || { echo 'ABORT: unexpected model process'; exit 10; }
health && idle || { echo 'ABORT: service unhealthy or busy'; exit 10; }
connections=$(ss -Htn state established '( sport = :9932 )') || { echo 'ABORT: cannot inspect connections'; exit 10; }
test -z "$connections" || { echo 'ABORT: established client connections'; exit 10; }
snapshot before_stop
bench_clear || { echo 'ABORT: benchmark jobs or units not clear'; exit 10; }
start_cs=$(window_ticks) || { echo 'ABORT: cannot read monotonic clock'; exit 10; }
deadline_cs=$((start_cs + max * 100))
stop_at=$(date +%s); restore_needed=1
svc stop "$unit"
model_list=$(models) && listen=$(ss -Hltn '( sport = :9932 )') || { echo 'ABORT: cannot verify drain'; exit 11; }
test -z "$model_list" && test -z "$listen" || { echo 'ABORT: model or port not drained'; exit 11; }
pressure_ok || { echo 'ABORT: pressure after stop'; exit 11; }
snapshot stopped
swap_at_stop=$(read_swap_out) && [[ $swap_at_stop =~ ^[0-9]+$ ]] || { echo 'ABORT: cannot establish window swap-out baseline'; exit 11; }
bench_clear || { echo 'ABORT: benchmark jobs or units not drained'; exit 11; }
if [[ $mode == parity || $mode == qsa-replay || $mode == parity-align ]]; then
 within_budget || { echo "ABORT: window wall budget reached before $mode"; exit 12; }
fi
printf 'workflow:'; printf ' %q' "$@"; printf '\nmax_window_seconds=%s\n' "$max"
# With job control off, setsid execs in the background child's PID. Keep
# INT/TERM pending until both identifiers are available to the EXIT trap.
set +m
launching=1
setsid "$@" &
child=$!
model_pgid=$child
[[ $child =~ ^[1-9][0-9]*$ && $child -gt 1 ]] || exit 97
launching=0
if (( pending )); then interrupt "$pending"; fi
while kill -0 "$child" 2>/dev/null; do
 within_budget || { echo 'ABORT: window wall budget reached'; exit 12; }
 swap_ok || exit 12
 sleep 1
done
workflow_rc=0
wait "$child" || workflow_rc=$?
child=
# A guard violation during the last poll takes precedence over any result,
# including the parity helper's diagnostic mismatch (3). Check both guards.
final_guard_rc=0
swap_ok || final_guard_rc=12
within_budget || { echo 'ABORT: window wall budget reached after wait'; final_guard_rc=12; }
if (( final_guard_rc )); then exit "$final_guard_rc"; fi
if (( workflow_rc )); then echo "ABORT: workflow exit $workflow_rc"; exit "$workflow_rc"; fi
echo 'workflow complete; service restoration follows'
