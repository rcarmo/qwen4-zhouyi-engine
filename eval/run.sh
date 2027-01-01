#!/usr/bin/env bash
set -euo pipefail

EVAL_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$EVAL_DIR/.." && pwd)
# shellcheck source=../scripts/project-env.sh
source "$REPO_ROOT/scripts/project-env.sh" >/dev/null
qwen4_init_paths
qwen4_prepare_paths

BUILD_DIR="$PROJECT_TMP_ROOT/build/eval-container"
CACHE_DIR="$PROJECT_TMP_ROOT/cache/eval-hf"
RUNS_DIR="$PROJECT_TMP_ROOT/runs"
mkdir -p "$BUILD_DIR" "$CACHE_DIR" "$RUNS_DIR" "$EVAL_DIR/outputs"

if docker info >/dev/null 2>&1; then
  CONTAINER=docker
else
  CONTAINER=podman
fi

IMAGE=${IMAGE:-qwen4-eval:local}
BASE_URL=${BASE_URL:-http://127.0.0.1:9932/v1}
MODEL=${MODEL:-qwen4-xe-mtp}
LIMIT=${LIMIT:-24}
MAX_GEN_TOKS=${MAX_GEN_TOKS:-1536}

cmd=${1:-run}
shift || true

case "$cmd" in
  paths)
    printf 'REPO_ROOT=%s\nPROJECT_TMP_ROOT=%s\nBUILD_DIR=%s\nCACHE_DIR=%s\nRUNS_DIR=%s\nCONTAINER=%s\n' \
      "$REPO_ROOT" "$PROJECT_TMP_ROOT" "$BUILD_DIR" "$CACHE_DIR" "$RUNS_DIR" "$CONTAINER"
    ;;
  build)
    TMPDIR="$BUILD_DIR" TMP="$BUILD_DIR" TEMP="$BUILD_DIR" \
      "$CONTAINER" build -t "$IMAGE" "$EVAL_DIR"
    ;;
  test)
    "$CONTAINER" run --rm --network none \
      -e TMPDIR=/tmp_run -e HF_HOME=/hf_cache \
      -v "$EVAL_DIR:/work:ro,Z" \
      -v "$CACHE_DIR:/hf_cache:Z" \
      -v "$BUILD_DIR:/tmp_run:Z" \
      "$IMAGE" python3 /work/harness.py --self-test "$@"
    ;;
  run)
    "$CONTAINER" run --rm --network host \
      -e TMPDIR=/tmp_run -e HF_HOME=/hf_cache -e HF_DATASETS_CACHE=/hf_cache/datasets \
      -v "$EVAL_DIR:/work:Z" \
      -v "$CACHE_DIR:/hf_cache:Z" \
      -v "$RUNS_DIR:/runs:Z" \
      -v "$BUILD_DIR:/tmp_run:Z" \
      "$IMAGE" python3 /work/harness.py \
        --base-url "$BASE_URL" \
        --model "$MODEL" \
        --limit "$LIMIT" \
        --max-gen-toks "$MAX_GEN_TOKS" \
        --output-dir /work/outputs \
        --archive-dir /runs "$@"
    ;;
  *)
    echo "Usage: $0 {paths|build|test|run} [extra args]" >&2
    exit 2
    ;;
esac
