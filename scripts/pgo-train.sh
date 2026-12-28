#!/usr/bin/env bash
# Explicit, isolated CPU-only GCC PGO training. Never starts/stops a service.
set -euo pipefail
if [[ $# != 6 || $1 != --confirm-isolated ]]; then
    echo "Usage: $0 --confirm-isolated <shard1> <shard2> <shard3> <prose-prompt-file> <code-prompt-file>" >&2
    echo 'This loads the full model repeatedly; use only in an authorised isolated window.' >&2
    exit 2
fi
shift
for f in "$@"; do [[ -r $f && -f $f ]] || { echo "Not a readable file: $f" >&2; exit 2; }; done
shards=("$(realpath "$1")" "$(realpath "$2")" "$(realpath "$3")")
prompts=("$(realpath "$4")" "$(realpath "$5")")
source "$(dirname "$0")/project-env.sh"
# A unique worktree/config pair prevents cleaning an unrelated build or profile.
unset BUILD QWEN4_RUN_DIR
export BUILD_CONFIG="pgo-$(date -u +%Y%m%dT%H%M%SZ)-$$"
export RUN_PURPOSE="$BUILD_CONFIG"
qwen4_init_paths
qwen4_prepare_paths
profile="$QWEN4_RUN_DIR/profile"
mkdir "$profile"
common=(LTO=1 PGO_DIR="$profile" GPU_BACKEND=none NPU_BACKEND=none)
# Ask Make for the effective path: CIX default-provider hosts append
# -npu-none and other CPU/provider configurations can add suffixes too.
build=$(bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make --no-print-directory "${common[@]}" PGO=generate print-build-dir)
bin="$build/engine_main"
log="$QWEN4_RUN_DIR/workflow.log"
exec > >(tee -a "$log") 2>&1
printf 'Source: %s\nProfile: %s\nBuild: %s\n' "$QWEN4_SOURCE_DIR" "$profile" "$bin"
git -C "$QWEN4_SOURCE_DIR" rev-parse HEAD
printf 'CC: %s\n' "$QWEN4_CC"
bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make -j4 "${common[@]}" PGO=generate "$bin"
sha256sum "$bin"
# Train both prefill and decode with different prompt families; no NPU/GPU.
for i in 0 1; do
    mode=none; [[ $i == 1 ]] && mode=ngram-simple
    "$bin" --cpu-only --temp 0 --spec-type "$mode" --prompt-file "${prompts[$i]}" \
        --max-tokens 128 --repeat-warm 1 "${shards[@]}"
done
if ! find "$profile" -name '*.gcda' -print -quit | grep -q .; then
    echo 'No profile data was generated; refusing profile-use build' >&2; exit 1
fi
bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make "${common[@]}" PGO=generate clean
bash "$QWEN4_SOURCE_DIR/scripts/project-env.sh" make -j4 "${common[@]}" PGO=use "$bin"
sha256sum "$bin"
wc -c "$bin"
printf 'Profile-use binary: %s\nLogs: %s\n' "$bin" "$log"
printf '%s\n' 'Run held-out parity and matched baseline/LTO/PGO measurements before promotion.'
