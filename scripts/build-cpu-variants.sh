#!/usr/bin/env bash
# Fresh CPU-only baseline and LTO builds; no inference or service control.
set -euo pipefail
umask 077
source "$(dirname "$0")/project-env.sh"
if [[ ${1:-} == --study ]]; then
  # Build only the fresh CPU CLI. Never link, compile or generate a receipt in a model window.
  [[ $# == 1 && -n ${BUILD_CONFIG:-} && -z ${BUILD:-} ]] || { echo 'set a fresh BUILD_CONFIG, not BUILD' >&2; exit 2; }
  unset CFLAGS CPPFLAGS ARCH_CFLAGS EXTRA_CFLAGS LDFLAGS LDLIBS MAKEFLAGS MAKEFILES
  qwen4_init_paths; qwen4_prepare_paths
  cd "$QWEN4_SOURCE_DIR"
  b=$QWEN4_BUILD_DIR
  [[ $b == "$PROJECT_TMP_ROOT"/build/* && -z $(ls -A "$b") ]] || { echo 'study build must be fresh' >&2; exit 2; }
  snapshot() {
    python3 -B - "$b" "$1" <<'PYTHON'
import json, runpy, sys
from pathlib import Path
m = runpy.run_path('scripts/staged-cpu.py')
b = Path(sys.argv[1])
source = m['source_identity']()
if sys.argv[2] == 'before':
    (b/'study-inputs.json').write_text(json.dumps(source, sort_keys=True))
else:
    if json.loads((b/'study-inputs.json').read_text()) != source: sys.exit('study build inputs changed')
    receipt = m['build_identity'](b/'engine_main', source)
    (b/'study-build.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')
PYTHON
  }
  snapshot before
  nice -n 15 ionice -c 3 bash scripts/project-env.sh make -j1 GPU_BACKEND=none NPU_BACKEND=none CPU_ISA=x86_64 LTO=0 PGO=off "$b/engine_main" 2>&1 | tee "$b/study-build.log"
  snapshot after
  sha256sum "$b/engine_main" "$b/study-build.json"
  exit 0
fi
[[ $# == 0 ]] || exit 2
unset BUILD QWEN4_RUN_DIR
stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
export BUILD_CONFIG="build-manifest-$stamp" RUN_PURPOSE="cpu-variants-$stamp"
qwen4_init_paths; qwen4_prepare_paths
out=$QWEN4_RUN_DIR
exec > >(tee "$out/builds.log") 2>&1
printf 'source=%s\nmanifest=%s\ncompiler=%s\n' "$QWEN4_SOURCE_DIR" "$out" "$QWEN4_CC"
git -C "$QWEN4_SOURCE_DIR" rev-parse HEAD >"$out/source-head.txt"
git -C "$QWEN4_SOURCE_DIR" status --porcelain=v1 >"$out/source-status.txt"
git -C "$QWEN4_SOURCE_DIR" diff --binary HEAD >"$out/source-tracked.diff"
(cd "$QWEN4_SOURCE_DIR"; git ls-files --others --exclude-standard -z | sort -z | xargs -0 -r sha256sum) >"$out/source-untracked.sha256"
printf 'uname: '; uname -a
printf 'compiler command: %s\n' "$QWEN4_CC"
# First word is the executable; the command and all compiler flags are also in builds.log.
read -r -a cc <<<"$QWEN4_CC"; "${cc[0]}" --version | head -1
for variant in baseline lto; do
  export BUILD_CONFIG="${variant}-${stamp}"
  opts=(GPU_BACKEND=none NPU_BACKEND=none)
  [[ $variant == lto ]] && opts+=(LTO=1)
  build=$(bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make --no-print-directory "${opts[@]}" print-build-dir)
  [[ ! -e $build || ( -d $build && -z $(ls -A "$build") ) ]] || { echo "ABORT: nonfresh build $build" >&2; exit 1; }
  printf 'START %s %s build=%s options=%s\n' "$(date -Is)" "$variant" "$build" "${opts[*]}"
  start=$SECONDS
  nice -n 10 ionice -c 2 -n 7 bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make -j2 "${opts[@]}" all
  printf 'DONE %s wall_seconds=%s\n' "$variant" "$((SECONDS-start))"
  sha256sum "$build/engine_main" | tee "$out/$variant.sha256"
  stat -c 'bytes=%s path=%n' "$build/engine_main"
done
# Warn/fail if tracked or untracked source changed while the variants built.
git -C "$QWEN4_SOURCE_DIR" diff --binary HEAD >"$out/source-tracked-after.diff"
(cd "$QWEN4_SOURCE_DIR"; git ls-files --others --exclude-standard -z | sort -z | xargs -0 -r sha256sum) >"$out/source-untracked-after.sha256"
cmp "$out/source-tracked.diff" "$out/source-tracked-after.diff" && cmp "$out/source-untracked.sha256" "$out/source-untracked-after.sha256" || { echo 'ABORT: source changed during build; variants are not matched' >&2; exit 1; }
printf 'PASS: clean fresh baseline/LTO builds; complete logs and manifest %s\n' "$out"
