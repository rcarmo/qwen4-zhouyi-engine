#!/usr/bin/env bash
# One CPU-only leg in a transient cgroup. Never controls the live service.
set -euo pipefail
: "${BENCH_LEG_SECONDS:?}" "${BENCH_MEMORY_MIB:?}" "${BENCH_RESERVE_MIB:?}" "${BENCH_IO_DEVICE:?}" "${BENCH_IO_BYTES_PER_SEC:?}" "${BENCH_IO_IOPS:?}" "${BENCH_CPUSET:?}" "${BENCH_GUARD_LOG:?}" "${TMPDIR:?}" "${OMP_NUM_THREADS:?}"
for v in BENCH_LEG_SECONDS BENCH_MEMORY_MIB BENCH_RESERVE_MIB BENCH_IO_BYTES_PER_SEC BENCH_IO_IOPS OMP_NUM_THREADS; do [[ ${!v} =~ ^[1-9][0-9]*$ ]] || { echo "invalid $v" >&2; exit 2; }; done
[[ $BENCH_CPUSET =~ ^[0-9]+(,[0-9]+)*$ && -b $BENCH_IO_DEVICE ]] || { echo 'invalid CPU list or block device' >&2; exit 2; }
[[ ${*} == *' --cpu-only '* ]] || { echo 'missing --cpu-only' >&2; exit 2; }
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
test -d "$TMPDIR"
major=$((16#$(stat -Lc %t "$BENCH_IO_DEVICE")))
minor=$((16#$(stat -Lc %T "$BENCH_IO_DEVICE")))
disk_stat="/sys/dev/block/$major:$minor/stat"
test -r "$disk_stat"
read_avail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
read_swap() { awk '$1=="pswpout"{print $2}' /proc/vmstat; }
read_load() { cut -d' ' -f1 /proc/loadavg; }
read_cpupsi() { awk '$1=="some" {split($2,a,"=");print a[2]}' /proc/pressure/cpu; }
read_mempsi() { awk '$1=="some" {split($2,a,"=");print a[2]}' /proc/pressure/memory; }
read_iopsi() { awk '$1=="full" {split($2,a,"=");print a[2]}' /proc/pressure/io; }
read_disk() { awk '{print $10}' "$disk_stat"; }
under() { awk -v x="$1" -v n="$2" 'BEGIN {exit !(x+0<n+0)}'; }
unit="qwen4-bench-$$.service"
launcher=
cleanup() {
  rc=$?; trap - EXIT INT TERM; set +e
  if [[ -n "$launcher" ]]; then
    systemctl --user stop "$unit" >&2
    wait "$launcher" 2>/dev/null
    # systemctl stop must have drained the transient service before returning.
    if systemctl --user is-active --quiet "$unit"; then echo "FATAL: transient $unit still active; manual intervention required" >&2; rc=97; fi
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'echo "ABORT: interrupted" >&2; exit 130' INT
trap 'echo "ABORT: terminated" >&2; exit 143' TERM
available=$(read_avail); swap_start=$(read_swap)
(( available >= (BENCH_RESERVE_MIB + BENCH_MEMORY_MIB) * 1024 )) || { echo "ABORT before leg: available ${available} KiB below memory cap plus reserve" >&2; exit 10; }
# A running benchmark contributes runnable and I/O-waiting tasks to load1 even
# when it is capped and no CPU is contended. Keep an absolute cap plus CPU PSI.
under "$(read_load)" 4 && under "$(read_cpupsi)" 3 && under "$(read_mempsi)" 2 || { echo 'ABORT before leg: load, CPU PSI, or memory PSI' >&2; exit 11; }
printf 'time\tavailable_kib\tpswpout\tload1\tcpu_some_avg10\tmemory_some_avg10\tio_full_avg10\tdisk_busy_delta_ms\n' >"$BENCH_GUARD_LOG"
bytes=$((BENCH_MEMORY_MIB * 1024 * 1024))
# Explicit clean process environment: no inherited accelerator or experimental flags.
envargs=(PATH=/usr/bin:/bin HOME="$HOME" LANG=C TMPDIR="$TMPDIR" TMP="$TMPDIR" TEMP="$TMPDIR"
 QWEN4_NO_NPU=1 QWEN4_CPUSET="$BENCH_CPUSET" QWEN4_X86_SIMD="${QWEN4_X86_SIMD:-avx-vnni}"
 OMP_NUM_THREADS="$OMP_NUM_THREADS" OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0)
for name in LD_LIBRARY_PATH QWEN4_TRACE QWEN4_SPEC_ECON QWEN4_BENCH_IDS_ONLY QWEN4_CTX_SIZE; do [[ -z ${!name:-} ]] || envargs+=("$name=${!name}"); done
systemd-run --user --quiet --wait --pipe --collect --unit="$unit" \
 -p "MemoryMax=$bytes" -p MemorySwapMax=0 -p LimitMEMLOCK=0 -p LimitCORE=0 \
 -p "RuntimeMaxSec=${BENCH_LEG_SECONDS}s" -p TimeoutStopSec=3s -p OOMPolicy=kill \
 -p Nice=10 -p CPUWeight=20 -p IOWeight=20 \
 -p "IOReadBandwidthMax=$BENCH_IO_DEVICE $BENCH_IO_BYTES_PER_SEC" -p "IOReadIOPSMax=$BENCH_IO_DEVICE $BENCH_IO_IOPS" \
 /usr/bin/env -i "${envargs[@]}" /usr/bin/bash -c '
   set -eu; g=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
   test "$(cat "$g/memory.max")" = "$1"; test "$(cat "$g/memory.swap.max")" = 0
   awk -v d="$2" -v b="$3" -v i="$4" '\''$1==d && $2=="rbps="b && $4=="riops="i {ok=1} END {exit !ok}'\'' "$g/io.max"
   cpus=$5; shift 5; exec /usr/bin/taskset -c "$cpus" "$@"
 ' cap "$bytes" "$major:$minor" "$BENCH_IO_BYTES_PER_SEC" "$BENCH_IO_IOPS" "$BENCH_CPUSET" "$@" &
launcher=$!
prev=$(read_disk); busy=0
while kill -0 "$launcher" 2>/dev/null; do
 sleep 1
 av=$(read_avail); sw=$(read_swap); load=$(read_load); cp=$(read_cpupsi); mp=$(read_mempsi); io=$(read_iopsi); now=$(read_disk); delta=$((now-prev)); prev=$now
 printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$av" "$sw" "$load" "$cp" "$mp" "$io" "$delta" >>"$BENCH_GUARD_LOG"
 reason=
 if (( av < BENCH_RESERVE_MIB * 1024 )); then reason="available ${av} KiB below reserve";
 elif (( sw > swap_start )); then reason="swap-out grew by $((sw-swap_start)) pages";
 elif ! under "$load" 4; then reason="load1 $load >= 4";
 elif ! under "$cp" 3; then reason="CPU PSI some $cp >= 3%";
 elif ! under "$mp" 2; then reason="memory PSI some $mp >= 2%"; fi
 if (( delta >= 850 )); then busy=$((busy+1)); else busy=0; fi
 if (( busy >= 3 )); then reason="disk busy >=850ms for $busy samples; I/O PSI full $io"; fi
 [[ -z $reason ]] || { echo "ABORT during leg: $reason" >&2; exit 12; }
done
if wait "$launcher"; then launcher=; else rc=$?; launcher=; echo "ABORT: transient leg exit $rc" >&2; exit "$rc"; fi
