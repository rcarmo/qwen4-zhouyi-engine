#!/usr/bin/env bash
# Sigma-only service isolation. Only the fixed, budgeted model runner may run in the window.
set -euo pipefail
if [[ $# -lt 4 || $1 != --confirm-service-window || $2 != --max-seconds || ! $3 =~ ^[1-9][0-9]*$ || $4 != -- ]]; then
 echo "Usage: $0 --confirm-service-window --max-seconds N -- timing [staged-cpu options] | train --bundle PATH shard1 shard2 shard3 prose code" >&2; exit 2
fi
max=$3; shift 4; (( $# )) || exit 2
mode=$1; shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
runner="$script_dir/staged-cpu.py"; launcher="$script_dir/cpu-budget-run.sh"
[[ -x $launcher ]] || { echo 'ABORT: missing fixed budget launcher' >&2; exit 2; }
: "${QWEN4_RUN_DIR:?Use project-env.sh exec}" "${PROJECT_TMP_ROOT:?Use project-env.sh exec}"
is_engine() { [[ ${1##*/} == engine_main && -x $1 && -f $1 && $(head -c4 "$1" | od -An -tx1 | tr -d ' \n') == 7f454c46 ]]; }
case $mode in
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
 *) echo 'ABORT: only fixed model-only timing/train are permitted; builds are forbidden' >&2; exit 2;;
esac
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
unit=qwen4-cix-sigma-lan.service
log="$QWEN4_RUN_DIR/window-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee "$log") 2>&1
exec 9>"$PROJECT_TMP_ROOT/runs/sigma-window.lock"; flock -n 9 || { echo 'ABORT: another window controller holds lock'; exit 2; }
svc() { systemctl --user "$@"; }
models() { ps -eo pid=,comm= | awk '$2 ~ /^(engine_server|engine_main|llama-server|ollama|llama_server|llama-cli)$/ {print}'; }
health() { curl -fsS --max-time 3 http://127.0.0.1:9932/health | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["status"]=="ok" and d["mtp_ready"] is True'; }
idle() { curl -fsS --max-time 3 http://127.0.0.1:9932/slots | python3 -c 'import json,sys; s=json.load(sys.stdin); assert s and all(x.get("is_processing") is False for x in s)'; }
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
child=; model_pgid=; restore_needed=0; stop_at=
group_members() { ps -eo pgid=,pid=,stat= | awk -v g="$model_pgid" '$1==g && $3 !~ /^Z/ {print}'; }
restore() {
 rc=$?; trap - EXIT INT TERM; set +e
 if [[ -n $child ]]; then
   echo "$(date -Is) draining workflow pid=$child"
   kill -TERM -- "-$model_pgid" 2>/dev/null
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
   bench_units=$(svc list-units 'qwen4-bench-*.service' --state=active,activating,deactivating --no-legend --plain) || { echo 'RESTORE BLOCKED: cannot verify benchmark units'; exit 97; }
   model_list=$(models) || { echo 'RESTORE BLOCKED: cannot enumerate models'; exit 97; }
   if [[ -n $model_list || -n $bench_units ]]; then
     echo 'RESTORE BLOCKED: model process or benchmark unit remains; manual intervention required'; echo "$model_list"; echo "$bench_units"; exit 97
   fi
   listen=$(ss -Hltn '( sport = :9932 )') || { echo 'RESTORE BLOCKED: cannot verify port'; exit 97; }
   if [[ -n $listen ]]; then echo 'RESTORE BLOCKED: port 9932 unexpectedly occupied'; exit 97; fi
   echo "$(date -Is) restoring originally active $unit"
   svc start "$unit"
   ready=0
   for _ in {1..45}; do if health 2>/dev/null; then ready=1; break; fi; sleep 1; done
   if (( ! ready )); then echo 'RESTORE FAILED: health not ready'; svc status --no-pager -n 8 "$unit"; exit 98; fi
   newpid=$(svc show -p MainPID --value "$unit"); cg=$(svc show -p ControlGroup --value "$unit")
   if ! [[ $newpid -gt 1 && $(stat -c %u "/proc/$newpid") = $(id -u) ]] || ! grep -Fxq "0::$cg" "/proc/$newpid/cgroup"; then echo 'RESTORE FAILED: owner or cgroup'; exit 98; fi
   echo "restored_pid=$newpid downtime_seconds=$(( $(date +%s)-stop_at )) workflow_rc=$rc"
   idle && echo 'restored slots idle' || echo 'restored slot busy or unavailable; check clients'
   snapshot restored
 fi
 exit "$rc"
}
trap restore EXIT
trap 'echo "ABORT: controller interrupted"; exit 130' INT
trap 'echo "ABORT: controller terminated"; exit 143' TERM
pressure_ok || { echo 'ABORT: initial host pressure'; exit 10; }
svc is-active --quiet "$unit" || { echo 'ABORT: unit was not active'; exit 10; }
pid=$(svc show -p MainPID --value "$unit"); cg=$(svc show -p ControlGroup --value "$unit")
test "$pid" -gt 1 && test "$(stat -c %u "/proc/$pid")" = "$(id -u)" && grep -Fxq "0::$cg" "/proc/$pid/cgroup" || { echo 'ABORT: ownership or cgroup mismatch'; exit 10; }
test "$(models | wc -l)" = 1 && models | grep -Eq "^[[:space:]]*$pid[[:space:]]+engine_server$" || { echo 'ABORT: unexpected model process'; models; exit 10; }
health && idle || { echo 'ABORT: service unhealthy or busy'; exit 10; }
connections=$(ss -Htn state established '( sport = :9932 )') || { echo 'ABORT: cannot inspect connections'; exit 10; }
test -z "$connections" || { echo 'ABORT: established client connections'; exit 10; }
snapshot before_stop
restore_needed=1; stop_at=$(date +%s)
svc stop "$unit"
model_list=$(models) && listen=$(ss -Hltn '( sport = :9932 )') || { echo 'ABORT: cannot verify drain'; exit 11; }
test -z "$model_list" && test -z "$listen" || { echo 'ABORT: model or port not drained'; exit 11; }
pressure_ok || { echo 'ABORT: pressure after stop'; exit 11; }
snapshot stopped
swap_at_stop=$(read_swap_out) && [[ $swap_at_stop =~ ^[0-9]+$ ]] || { echo 'ABORT: cannot establish window swap-out baseline'; exit 11; }
printf 'workflow:'; printf ' %q' "$@"; printf '\nmax_window_seconds=%s\n' "$max"
setsid "$@" & child=$!; model_pgid=$child
while kill -0 "$child" 2>/dev/null; do
 if (( $(date +%s) - stop_at >= max )); then echo 'ABORT: window wall budget reached'; exit 12; fi
 swap_ok || exit 12
 sleep 1
done
if wait "$child"; then child=; else rc=$?; child=; echo "ABORT: workflow exit $rc"; exit "$rc"; fi
swap_ok || exit 12
echo 'workflow complete; service restoration follows'
