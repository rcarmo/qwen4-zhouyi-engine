#!/usr/bin/env python3
"""Sigma hardware-only state gate. Launch exactly one model at a time.

Use `make GPU_BACKEND=xe hw-xe-q8-state` via scripts/project-env.sh with
STATE_PROMPTS=<directory containing prompt-{1024,512}.txt>, QWEN4_PLE_PATH
and SHARDS. Stop the live service first. Failures retain private evidence.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

CPUS = (0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15)
CASES = (("cold-A", 0, 1024), ("partial-B", 512, 512), ("replay-A", 1024, 0),
         ("replay-B", 1024, 0), ("cold-512", 0, 512))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_trace(path, pe):
    """Check every dispatch and assignment, not just totals or the env value."""
    require(pe in (240, 340), "invalid policy")
    weights = [pe] * 4 + [100] * 8
    prefix = [sum(weights[:i]) for i in range(13)]

    def assigned(n, tid):
        return n * prefix[tid + 1] // prefix[-1] - n * prefix[tid] // prefix[-1]

    routes = []
    with path.open() as trace:
        events = enumerate(trace, 1)

        def expect(kind, rows, b, phase, /, **fields):
            line, data = next(events, (0, None))
            require(data, f"{path}: missing {kind} block {b}")
            obj = json.loads(data)
            fields.update(event=kind, pass_rows=rows, block=b, phase=phase)
            for key, want in fields.items():
                require(key in obj and obj[key] == want,
                        f"{path}:{line} {kind} block {b}: {key}={obj.get(key)!r}, expected {want!r}")
            return obj

        for name, cached, m in CASES:
            if m:
                for block in range(40):
                    qsa = block % 4 == 3
                    phase = "qsa" if qsa else "gdn"
                    width = 8192 if qsa else 12288
                    xe_out = 164 if m == 1024 else 84
                    xe_rows = (204 if m == 1024 else 104) if qsa else xe_out
                    cpu_rows = m - xe_rows
                    expect("xe_dense", m, block, phase, rc=0, full_m=m, full_n=width,
                           m=xe_rows, n=width, k=2048, ldc=width, split="m",
                           path="q8" if qsa else "f32", phase2_tile_rows=0)
                    if not qsa:
                        expect("cpu_q8_callback", m, block, phase, rc=0, kind="ssm", rows=m)
                    gemm = expect("cpu_q8_gemm", m, block, phase, k=2048, ldc=width,
                                  m0=0, rows=cpu_rows, cols=width, nth=12)
                    for tid, cpu in enumerate(CPUS):
                        expect("cpu_q8_worker", m, block, phase, gemm_ts_ms=gemm["ts_ms"],
                               tid=tid, cpu_start=cpu, cpu_finish=cpu, tiles4=0,
                               tiles8=assigned(width // 8, tid),
                               tail_quads=assigned(width // 4, tid) if cpu_rows % 8 else 0)
                    expect("xe_dense", m, block, phase, rc=0, full_m=m, full_n=2048,
                           m=xe_out, n=2048, k=4096, ldc=2048, split="m", path="f32", phase2_tile_rows=0)
                    moe = expect("xe_moe", m, block, "moe", rows=m, rc=0)
                    require(0 < moe["gpu_count"] <= m * 8, f"{name} block {block}: invalid MoE split")
                    routes.append((name, block, moe["experts"], moe["gpu_count"], moe["q4k_gu"]))
                    expect("layer", m, block, "layer", mixer=phase)
                expect("pass", m, -1, "pass", rc=0, head_ms=0)
            expect("state_request", 0, -1, "other", name=name, cached=cached, evaluated=m)
        require(next(events, None) is None, f"{path}: unexpected trailing events")
    return routes


def validate_log(path, baseline):
    log = path.read_text()
    counters = {}
    for line in log.splitlines():
        if line.startswith("xe: "):
            for key, value in re.findall(r"(\w+)=(\d+)\b", line):
                require(key not in counters, f"{path}: duplicate {key}")
                counters[key] = int(value)
    expected = dict(init_attempts=1, attempts=0, successes=0, skip_shape=0, skip_mapping=0,
                    fallback_unavailable=0, fallback_error=0, fallback_quarantined=0)
    for op, count in (("q8_batch", 240), ("moe", 120)):
        for suffix in ("attempts", "successes", "arena_hits", "skip_mapping", "failures"):
            expected[op + "_" + suffix] = 0 if suffix in ("skip_mapping", "failures") else count
    for key, want in expected.items():
        require(counters.get(key) == want, f"{path}: {key}={counters.get(key)}, expected {want}")
    action = "recorded" if baseline else "matched"
    sizes = re.findall(rf"^state: {action} (\d+) named bytes$", log, re.M)
    require(len(sizes) == 1, f"{path}: missing or duplicate state completion")
    return int(sizes[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", action="store_true", required=True)
    parser.add_argument("driver", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("shards", type=Path, nargs=3)
    args = parser.parse_args()
    root = Path(os.environ["QWEN4_RUN_DIR"]).resolve()
    runs = Path(os.environ["PROJECT_TMP_ROOT"]).resolve() / "runs"
    require(runs in root.parents, f"unsafe run directory: {root}")
    prompts = [args.prompts / f"prompt-{n}.txt" for n in (1024, 512)]
    for p in (args.driver, *prompts, *args.shards, Path(os.environ["QWEN4_PLE_PATH"])):
        require(p.is_file(), f"missing input: {p}")
    require(shutil.disk_usage(root).free >= 1200 * 1024**2, "need 1200 MiB free for reference and evidence")
    run = Path(tempfile.mkdtemp(prefix="xe-q8-state-", dir=root))
    print(f"Private evidence: {run}", flush=True)
    reference = run / "baseline.state"
    env = os.environ.copy()
    for var in list(env):
        if var.startswith("QWEN4_XE_") or var in ("OMP_PLACES", "OMP_PROC_BIND", "QWEN4_NO_HEAD_REPLAY",
                                                  "QWEN4_DISABLE_WY_GDN", "QWEN4_NO_XE"):
            del env[var]
    env.update(OMP_NUM_THREADS="12", OMP_DYNAMIC="FALSE", GOMP_SPINCOUNT="20000",
               GOMP_CPU_AFFINITY=" ".join(map(str, CPUS)), QWEN4_CPUSET=",".join(map(str, CPUS)),
               QWEN4_PE_WEIGHT="240", QWEN4_COMPACT_HC="1", QWEN4_TRACE_Q8_WORKERS="1",
               QWEN4_CTX_SIZE="131072", QWEN4_PREFILL_CHUNK="1024")
    for pe in (240, 340):
        directory = run / str(pe)
        directory.mkdir(mode=0o700)
        trace = directory / "trace.jsonl"
        log = directory / "driver.log"
        baseline = pe == 240
        if not baseline:
            env["QWEN4_XE_Q8_PE_WEIGHT"] = "340"
        env.update(QWEN4_TRACE=str(trace), TMPDIR=str(directory), TMP=str(directory), TEMP=str(directory))
        cmd = [args.driver.resolve(), "--record" if baseline else "--compare", reference, *prompts, *args.shards]
        with log.open("xb") as out:
            subprocess.run(cmd, check=True, env=env, stdout=out, stderr=subprocess.STDOUT)
        size = validate_log(log, baseline)
        require(size == reference.stat().st_size and size > 0, "state reference length mismatch")
        routes = validate_trace(trace, pe)
        if baseline:
            expected_routes = routes
        else:
            require(routes == expected_routes, "MoE geometry changed between policies")
        print(f"{pe}: verified 120 primary projections, 1440 worker assignments, 240 dense + 120 MoE dispatches",
              flush=True)
    reference.unlink()
    print(f"PASS: {size} named bytes identical, 512 restore and A/B replays verified; removed reference")


if __name__ == "__main__":
    main()
