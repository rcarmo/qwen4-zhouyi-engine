#!/usr/bin/env bash
# SCRIPT_JDOC: {"summary":"Resolve and validate workspace-scoped qwen4-zhouyi-engine build/cache/run paths and host toolchain","kind":"mixed","weight":"lightweight","role":"entrypoint"}
set -euo pipefail

qwen4_resolve_workspace() {
    local source_path="$1" common_root="$1" common_dir candidate scan key value
    QWEN4_PICLAW_WORKSPACE=0
    if common_dir=$(git -C "$source_path" rev-parse --git-common-dir 2>/dev/null); then
        [[ $common_dir == /* ]] || common_dir="$source_path/$common_dir"
        common_dir=$(realpath -e "$common_dir") || return 1
        if [[ $(basename "$common_dir") == .git ]]; then common_root=$(dirname "$common_dir"); fi
    fi
    for key in WORKSPACE_ROOT PICLAW_WORKSPACE; do
        value=${!key:-}
        if [[ -n $value && -d $value ]]; then
            candidate=$(realpath -e "$value") || return 1
            if [[ $source_path == "$candidate" || $source_path == "$candidate/"* || $common_root == "$candidate" || $common_root == "$candidate/"* ]]; then
                QWEN4_PICLAW_WORKSPACE=1
                printf '%s\n' "$candidate"; return 0
            fi
        fi
    done
    scan=$source_path
    while [[ $scan != / ]]; do
        if [[ -d $scan/.pi && -d $scan/.piclaw ]]; then
            QWEN4_PICLAW_WORKSPACE=1
            printf '%s\n' "$scan"; return 0
        fi
        scan=$(dirname "$scan")
    done
    for key in GITHUB_WORKSPACE CI_PROJECT_DIR BUILD_SOURCESDIRECTORY; do
        value=${!key:-}
        if [[ -n $value && -d $value ]]; then
            candidate=$(realpath -e "$value") || return 1
            if [[ $source_path == "$candidate" || $source_path == "$candidate/"* || $common_root == "$candidate" || $common_root == "$candidate/"* ]]; then
                printf '%s\n' "$candidate"; return 0
            fi
        fi
    done
    printf '%s\n' "$common_root"
}

qwen4_init_paths() {
    local script_dir source_path workspace namespace source_ref arch tc_root
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    source_path=$(realpath -e "${QWEN4_SOURCE_DIR:-$(dirname "$script_dir")}") || return 1
    QWEN4_PICLAW_WORKSPACE=0
    if [[ -n ${WORKSPACE_ROOT:-} || -n ${PICLAW_WORKSPACE:-} ]]; then
        QWEN4_PICLAW_WORKSPACE=1
    else
        local scan="$source_path"
        while [[ $scan != / ]]; do
            if [[ -d $scan/.pi && -d $scan/.piclaw ]]; then QWEN4_PICLAW_WORKSPACE=1; break; fi
            scan=$(dirname "$scan")
        done
    fi
    workspace=$(qwen4_resolve_workspace "$source_path") || return 1
    workspace=$(realpath -e "$workspace") || return 1
    [[ -d $workspace && $workspace != / && $workspace != /tmp && $workspace != /var/tmp ]] || {
        echo "Refusing unsafe workspace root '$workspace'" >&2; return 1
    }

    case "$source_path" in
        "$workspace/tmp"|"$workspace/tmp/"*|/tmp|/tmp/*|/var/tmp|/var/tmp/*)
            echo "Use a permanent checkout outside temporary directories: $source_path" >&2
            return 1 ;;
    esac

    PROJECT_SLUG=${PROJECT_SLUG:-qwen4-zhouyi-engine}
    arch=$(uname -m 2>/dev/null || printf 'unknown')
    BUILD_CONFIG=${BUILD_CONFIG:-host-${arch}}
    RUN_PURPOSE=${RUN_PURPOSE:-run}
    namespace="$(basename "$source_path")-$(printf '%s' "$source_path" | cksum | awk '{print $1}')"
    source_ref=$(git -C "$source_path" rev-parse --short=12 HEAD 2>/dev/null || printf 'unversioned')

    if [[ -n ${PROJECT_TMP_BASE:-} ]]; then
        PROJECT_TMP_ROOT=$(realpath -m "${PROJECT_TMP_BASE%/}/$PROJECT_SLUG")
    elif [[ -n ${PROJECT_TMP_ROOT:-} ]]; then
        PROJECT_TMP_ROOT=$(realpath -m "$PROJECT_TMP_ROOT")
    elif [[ $QWEN4_PICLAW_WORKSPACE -eq 1 ]]; then
        PROJECT_TMP_ROOT=$(realpath -m "$workspace/tmp/$PROJECT_SLUG")
    elif [[ -d /workspace/tmp && -w /workspace/tmp ]]; then
        PROJECT_TMP_ROOT=$(realpath -m "/workspace/tmp/$PROJECT_SLUG")
    else
        PROJECT_TMP_ROOT=$(realpath -m "/tmp/$PROJECT_SLUG")
    fi
    case "$PROJECT_TMP_ROOT" in
        "$source_path"|"$source_path/"*)
            echo "Refusing PROJECT_TMP_ROOT='$PROJECT_TMP_ROOT' inside source checkout '$source_path'" >&2; return 1 ;;
    esac
    if [[ $QWEN4_PICLAW_WORKSPACE -eq 1 ]]; then
        case "$PROJECT_TMP_ROOT" in
            /tmp|/tmp/*|/var/tmp|/var/tmp/*)
                echo "Refusing unsafe PROJECT_TMP_ROOT='$PROJECT_TMP_ROOT' in system temp" >&2; return 1 ;;
        esac
    fi

    QWEN4_WORKSPACE_ROOT=$workspace
    QWEN4_SOURCE_DIR=$source_path
    QWEN4_BUILD_DIR=$(realpath -m "${BUILD:-$PROJECT_TMP_ROOT/build/$namespace-$BUILD_CONFIG}")
    QWEN4_CACHE_DIR=$(realpath -m "${QWEN4_CACHE_DIR:-$PROJECT_TMP_ROOT/cache/$BUILD_CONFIG}")
    QWEN4_RUN_DIR=$(realpath -m "${QWEN4_RUN_DIR:-$PROJECT_TMP_ROOT/runs/$RUN_PURPOSE-$source_ref/$namespace-$BUILD_CONFIG}")

    TMPDIR="$QWEN4_RUN_DIR/tmp"
    TMP="$TMPDIR"
    TEMP="$TMPDIR"
    BUN_TMPDIR="$TMPDIR"
    CCACHE_DIR="$QWEN4_CACHE_DIR/ccache"
    XDG_CACHE_HOME="$QWEN4_CACHE_DIR/xdg"
    BUN_INSTALL_CACHE_DIR="$QWEN4_CACHE_DIR/bun"
    PIP_CACHE_DIR="$QWEN4_CACHE_DIR/pip"
    HF_HOME="$QWEN4_CACHE_DIR/huggingface"

    # Auto-detect user-space extracted Fedora toolchain on immutable Silverblue hosts when system cc/make are absent.
    QWEN4_TC_ROOT=""
    for tc_root in \
        "$PROJECT_TMP_ROOT/cache/fedora44-toolchain/root" \
        "$workspace/tmp/qwen4-zhouyi-engine/cache/fedora44-toolchain/root" \
        "$workspace/tmp/llama-cpp/cache/fedora44-gcc/root"; do
        if [[ -x "$tc_root/usr/bin/gcc" && -x "$tc_root/usr/libexec/gcc/x86_64-redhat-linux/16/cc1" ]]; then
            QWEN4_TC_ROOT=$tc_root
            break
        fi
    done

    if [[ -z ${QWEN4_CC:-} ]]; then
        if command -v cc >/dev/null 2>&1; then
            QWEN4_CC="cc"
        elif command -v gcc >/dev/null 2>&1; then
            QWEN4_CC="gcc"
        elif command -v clang >/dev/null 2>&1; then
            QWEN4_CC="clang"
        elif [[ -n $QWEN4_TC_ROOT ]]; then
            QWEN4_CC="$QWEN4_TC_ROOT/usr/bin/gcc -B$QWEN4_TC_ROOT/usr/bin/ -B$QWEN4_TC_ROOT/usr/lib64/ -B$QWEN4_TC_ROOT/usr/libexec/gcc/x86_64-redhat-linux/16/ -idirafter $QWEN4_TC_ROOT/usr/include"
            export LD_LIBRARY_PATH="$QWEN4_TC_ROOT/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        else
            QWEN4_CC="cc"
        fi
    fi

    if [[ -z ${QWEN4_MAKE:-} ]]; then
        if command -v make >/dev/null 2>&1; then
            QWEN4_MAKE="make"
        elif [[ -n $QWEN4_TC_ROOT && -x "$QWEN4_TC_ROOT/usr/bin/make" ]]; then
            QWEN4_MAKE="$QWEN4_TC_ROOT/usr/bin/make"
        else
            QWEN4_MAKE="make"
        fi
    fi

    export PROJECT_SLUG BUILD_CONFIG RUN_PURPOSE PROJECT_TMP_ROOT
    export QWEN4_WORKSPACE_ROOT QWEN4_SOURCE_DIR QWEN4_BUILD_DIR QWEN4_CACHE_DIR QWEN4_RUN_DIR
    export QWEN4_TC_ROOT QWEN4_CC QWEN4_MAKE
    export TMPDIR TMP TEMP BUN_TMPDIR CCACHE_DIR XDG_CACHE_HOME BUN_INSTALL_CACHE_DIR PIP_CACHE_DIR HF_HOME
}

qwen4_prepare_paths() {
    mkdir -p "$QWEN4_BUILD_DIR" "$QWEN4_CACHE_DIR" "$QWEN4_RUN_DIR" \
             "$TMPDIR" "$CCACHE_DIR" "$XDG_CACHE_HOME" "$BUN_INSTALL_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    action=${1:-paths}; shift || true
    qwen4_init_paths
    case "$action" in
        paths)
            for k in QWEN4_WORKSPACE_ROOT QWEN4_SOURCE_DIR PROJECT_TMP_ROOT QWEN4_BUILD_DIR QWEN4_CACHE_DIR QWEN4_RUN_DIR TMPDIR CCACHE_DIR QWEN4_CC QWEN4_MAKE; do
                printf '%s=%s\n' "$k" "${!k}"
            done
            ;;
        validate)
            qwen4_prepare_paths
            for d in "$PROJECT_TMP_ROOT" "$QWEN4_BUILD_DIR" "$QWEN4_CACHE_DIR" "$QWEN4_RUN_DIR" "$TMPDIR"; do
                [[ -d $d && -w $d ]] || { echo "Path check failed: $d" >&2; exit 1; }
                case "$d" in "$QWEN4_SOURCE_DIR"|"$QWEN4_SOURCE_DIR/"*) echo "Unsafe in-source path: $d" >&2; exit 1 ;; esac
                if [[ ${QWEN4_PICLAW_WORKSPACE:-0} -eq 1 ]]; then
                    case "$d" in /tmp|/tmp/*|/var/tmp|/var/tmp/*) echo "Unsafe temp path: $d" >&2; exit 1 ;; esac
                fi
            done
            echo "PASS: workspace-scoped paths validated under $PROJECT_TMP_ROOT"
            ;;
        make)
            qwen4_prepare_paths
            exec "$QWEN4_MAKE" -C "$QWEN4_SOURCE_DIR" \
                CC="$QWEN4_CC" \
                PROJECT_TMP_ROOT="$PROJECT_TMP_ROOT" \
                BUILD="$QWEN4_BUILD_DIR" \
                "$@"
            ;;
        exec)
            qwen4_prepare_paths
            exec "$@"
            ;;
        *)
            echo "Usage: $0 [paths|validate|make <targets...>|exec <cmd...>]" >&2
            exit 2
            ;;
    esac
fi
