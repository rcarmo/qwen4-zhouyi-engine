#!/usr/bin/env bash
# Three explicit phases. prepare/use build only; train loads models but never builds.
set -euo pipefail
usage() {
 cat >&2 <<'USAGE'
Usage:
  pgo-train.sh prepare --id SAFE_ID
  pgo-train.sh train --bundle ABSOLUTE_PATH --confirm-isolated shard1 shard2 shard3 prose-prompt code-prompt
  pgo-train.sh use --bundle ABSOLUTE_PATH
prepare and use compile (-j2, nice/ionice); run them outside the service window.
train is model-only; run it in a separately approved, bounded isolated window.
USAGE
 exit 2
}
[[ $# -ge 1 ]] || usage
phase=$1; shift
source "$(dirname "$0")/project-env.sh"
if [[ $phase == prepare ]]; then
 [[ $# == 2 && $1 == --id && $2 =~ ^[A-Za-z0-9_-]+$ ]] || usage
 id=$2; unset BUILD QWEN4_RUN_DIR
 export BUILD_CONFIG="pgo-$id" RUN_PURPOSE="pgo-$id"
 qwen4_init_paths; qwen4_prepare_paths
 bundle=$QWEN4_RUN_DIR
 [[ ! -e $bundle/prepare.started ]] || { echo 'ABORT: bundle already used; choose a new id' >&2; exit 1; }
 (set -o noclobber; : >"$bundle/prepare.started")
 mkdir "$bundle/profile"
 printf '%s\n' "$BUILD_CONFIG" >"$bundle/build-config"
 printf '%s\n' "$RUN_PURPOSE" >"$bundle/run-purpose"
 printf '%s\n' "$QWEN4_SOURCE_DIR" >"$bundle/source-root"
else
 [[ $# -ge 2 && $1 == --bundle ]] || usage
 bundle=$(realpath -e "$2"); shift 2
 unset BUILD QWEN4_RUN_DIR
 qwen4_init_paths
 case "$bundle" in "$PROJECT_TMP_ROOT"/runs/*) ;; *) echo 'ABORT: bundle outside project run root' >&2; exit 2;; esac
 for f in build-config run-purpose source-root base-build build-path prepared source-files.sha256 head compiler; do [[ -f $bundle/$f ]] || { echo "ABORT: missing bundle/$f" >&2; exit 2; }; done
 [[ $(cat "$bundle/source-root") == "$QWEN4_SOURCE_DIR" ]] || { echo 'ABORT: wrong source checkout' >&2; exit 2; }
 export BUILD_CONFIG="$(cat "$bundle/build-config")" RUN_PURPOSE="$(cat "$bundle/run-purpose")" QWEN4_RUN_DIR="$bundle"
 [[ $BUILD_CONFIG =~ ^pgo-[A-Za-z0-9_-]+$ && $RUN_PURPOSE == "$BUILD_CONFIG" ]] || { echo 'ABORT: invalid bundle configuration' >&2; exit 2; }
 qwen4_init_paths; qwen4_prepare_paths
fi
profile="$bundle/profile"
common=(LTO=1 PGO_DIR="$profile" GPU_BACKEND=none NPU_BACKEND=none)
if [[ $phase == prepare ]]; then
 build=$(bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make --no-print-directory "${common[@]}" PGO=generate print-build-dir)
else
 [[ $(cat "$bundle/base-build") == "$QWEN4_BUILD_DIR" ]] || { echo 'ABORT: base build path changed' >&2; exit 1; }
 build=$(cat "$bundle/build-path")
fi
bin="$build/engine_main"
source_fingerprint() {
 (cd "$QWEN4_SOURCE_DIR"; git ls-files -z --cached --others --exclude-standard -- src tools Makefile scripts/project-env.sh | sort -zu | xargs -0 -r sha256sum)
}
compiler_fingerprint() {
 printf '%s\n' "$QWEN4_CC"
 read -r -a cc <<<"$QWEN4_CC"
 command -v "${cc[0]}" | xargs sha256sum
}
verify_source() {
 [[ $(git -C "$QWEN4_SOURCE_DIR" rev-parse HEAD) == "$(cat "$bundle/head")" ]] || { echo 'ABORT: HEAD changed' >&2; return 1; }
 source_fingerprint >"$bundle/source-files-current.sha256"
 cmp "$bundle/source-files.sha256" "$bundle/source-files-current.sha256" || { echo 'ABORT: build sources changed' >&2; return 1; }
 compiler_fingerprint >"$bundle/compiler-current"
 cmp "$bundle/compiler" "$bundle/compiler-current" || { echo 'ABORT: compiler changed' >&2; return 1; }
 [[ $build == "$(cat "$bundle/build-path")" ]] || { echo 'ABORT: object/build path changed' >&2; return 1; }
}
case $phase in
 prepare)
  [[ $# == 2 ]] || usage
  [[ ! -e $build || ( -d $build && -z $(ls -A "$build") ) ]] || { echo 'ABORT: build path not fresh' >&2; exit 1; }
  printf '%s\n' "$QWEN4_BUILD_DIR" >"$bundle/base-build"
  printf '%s\n' "$build" >"$bundle/build-path"
  git -C "$QWEN4_SOURCE_DIR" rev-parse HEAD >"$bundle/head"
  git -C "$QWEN4_SOURCE_DIR" status --porcelain=v1 >"$bundle/source-status"
  source_fingerprint >"$bundle/source-files.sha256"
  compiler_fingerprint >"$bundle/compiler"
  read -r -a cc <<<"$QWEN4_CC"; "${cc[0]}" --version | head -1 >"$bundle/compiler-version"
  printf 'bundle=%s\nprofile=%s\nbuild=%s\n' "$bundle" "$profile" "$build"
  start=$SECONDS
  nice -n 10 ionice -c 2 -n 7 bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make -j2 "${common[@]}" PGO=generate "$bin" 2>&1 | tee "$bundle/prepare.log"
  verify_source
  sha256sum "$bin" >"$bundle/instrumented.sha256"
  printf 'wall_seconds=%s\n' "$((SECONDS-start))" >"$bundle/prepare.time"
  : >"$bundle/prepared"
  printf 'PREPARED bundle=%s instrumented=%s\n' "$bundle" "$bin"
  ;;
 train)
  [[ $# == 6 && $1 == --confirm-isolated ]] || usage; shift
  : "${PGO_LAUNCHER:?Set the budget launcher}" "${BENCH_LEG_SECONDS:?}" "${BENCH_TRAIN_TOTAL_SECONDS:?}" "${BENCH_MEMORY_MIB:?}" "${BENCH_RESERVE_MIB:?}" "${BENCH_IO_DEVICE:?}" "${BENCH_IO_BYTES_PER_SEC:?}" "${BENCH_IO_IOPS:?}" "${BENCH_CPUSET:?}" "${OMP_NUM_THREADS:?}"
  [[ -x $PGO_LAUNCHER && -x $bin ]] || { echo 'ABORT: missing launcher or instrumented binary' >&2; exit 2; }
  for v in BENCH_LEG_SECONDS BENCH_TRAIN_TOTAL_SECONDS; do [[ ${!v} =~ ^[1-9][0-9]*$ ]] || exit 2; done
  PGO_TOKENS=${PGO_TOKENS:-128}; [[ $PGO_TOKENS =~ ^[1-9][0-9]*$ ]] || exit 2
  for f in "$@"; do [[ -r $f && -f $f ]] || { echo "ABORT: missing input $f" >&2; exit 2; }; done
  shards=("$(realpath "$1")" "$(realpath "$2")" "$(realpath "$3")")
  prompts=("$(realpath "$4")" "$(realpath "$5")")
  verify_source; (cd /; sha256sum -c "$bundle/instrumented.sha256")
  [[ ! -e $bundle/train.started ]] || { echo 'ABORT: training attempted already; prepare a fresh bundle' >&2; exit 1; }
  (set -o noclobber; : >"$bundle/train.started")
  sha256sum "${prompts[@]}" >"$bundle/training-prompts.sha256"
  stat -c '%s %n' "${shards[@]}" >"$bundle/weights-sizes.txt"
  sha256sum "$PGO_LAUNCHER" >"$bundle/launcher.sha256"
  printf 'tokens=%s\nleg_seconds=%s\ntotal_seconds=%s\nmemory_mib=%s\nreserve_mib=%s\nio_device=%s\nio_bytes_per_sec=%s\nio_iops=%s\ncpuset=%s\nthreads=%s\nsimd=%s\n' "$PGO_TOKENS" "$BENCH_LEG_SECONDS" "$BENCH_TRAIN_TOTAL_SECONDS" "$BENCH_MEMORY_MIB" "$BENCH_RESERVE_MIB" "$BENCH_IO_DEVICE" "$BENCH_IO_BYTES_PER_SEC" "$BENCH_IO_IOPS" "$BENCH_CPUSET" "$OMP_NUM_THREADS" "${QWEN4_X86_SIMD:-avx-vnni}" >"$bundle/train-config"
  train_start=$SECONDS; leg_budget=$BENCH_LEG_SECONDS; child=
  train_cleanup() {
    rc=$?; trap - EXIT INT TERM; set +e
    if [[ -n $child ]]; then kill -TERM "$child" 2>/dev/null; wait "$child"; fi
    if (( rc != 0 )); then printf 'aborted rc=%s; no retry with partial profile\n' "$rc" >"$bundle/train.status"; fi
    exit "$rc"
  }
  trap train_cleanup EXIT
  trap 'echo ABORT: training interrupted >&2; exit 130' INT
  trap 'echo ABORT: training terminated >&2; exit 143' TERM
  for i in 0 1; do
    remaining=$((BENCH_TRAIN_TOTAL_SECONDS - (SECONDS - train_start)))
    (( remaining > 0 )) || { echo 'ABORT: training wall budget exhausted' >&2; exit 1; }
    export BENCH_LEG_SECONDS=$(( remaining < leg_budget ? remaining : leg_budget ))
    export BENCH_GUARD_LOG="$bundle/train-$i.guard.tsv"
    mode=none; [[ $i == 1 ]] && mode=ngram-simple
    printf 'training leg=%s mode=%s seconds=%s tokens=%s\n' "$i" "$mode" "$BENCH_LEG_SECONDS" "$PGO_TOKENS"
    "$PGO_LAUNCHER" "$bin" --cpu-only --temp 0 --spec-type "$mode" --prompt-file "${prompts[$i]}" \
      --max-tokens "$PGO_TOKENS" --repeat-warm 1 "${shards[@]}" >"$bundle/train-$i.log" 2>&1 &
    child=$!
    if wait "$child"; then child=; else rc=$?; child=; echo "ABORT: training leg $i exit $rc; see train-$i.log" >&2; exit "$rc"; fi
  done
  verify_source
  find "$profile" -type f -name '*.gcda' -print | sort >"$bundle/profile-files"
  [[ -s $bundle/profile-files ]] || { echo 'ABORT: no generated profile' >&2; exit 1; }
  find "$profile" -type f -name '*.gcda' -print0 | sort -z | xargs -0 -r sha256sum >"$bundle/profile.sha256"
  printf 'complete wall_seconds=%s\n' "$((SECONDS-train_start))" >"$bundle/train.status"
  : >"$bundle/trained"
  trap - EXIT INT TERM
  echo "TRAINED bundle=$bundle"
  ;;
 use)
  [[ $# == 0 ]] || usage
  [[ -f $bundle/trained && ! -e $bundle/use.started ]] || { echo 'ABORT: training incomplete or profile-use attempted already' >&2; exit 1; }
  verify_source
  find "$profile" -type f -name '*.gcda' -print0 | sort -z | xargs -0 -r sha256sum >"$bundle/profile-current.sha256"
  cmp "$bundle/profile.sha256" "$bundle/profile-current.sha256" || { echo 'ABORT: profile contents changed' >&2; exit 1; }
  (set -o noclobber; : >"$bundle/use.started")
  bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make "${common[@]}" PGO=generate clean
  start=$SECONDS
  nice -n 10 ionice -c 2 -n 7 bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make -j2 "${common[@]}" PGO=use "$bin" 2>&1 | tee "$bundle/use.log"
  verify_source
  sha256sum "$bin" >"$bundle/profile-use.sha256"
  stat -c 'bytes=%s path=%n' "$bin" >"$bundle/profile-use.size"
  printf 'wall_seconds=%s\n' "$((SECONDS-start))" >"$bundle/use.time"
  : >"$bundle/used"
  printf 'PROFILE_USE bundle=%s binary=%s\n' "$bundle" "$bin"
  ;;
 *) usage;;
esac
