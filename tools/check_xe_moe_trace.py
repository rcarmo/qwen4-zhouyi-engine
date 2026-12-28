"""Check actual JSONL from the CPU-only mock; never touch a device or model."""
import json
import os
import subprocess
import sys


def run(binary, enabled, nth, expect):
    env = dict(os.environ, QWEN4_TRACE="stderr", QWEN4_TRACE_MOE_WORKERS=enabled,
               OMP_NUM_THREADS=str(nth), OMP_DYNAMIC="false", OMP_THREAD_LIMIT="16")
    proc = subprocess.run([binary], env=env, stderr=subprocess.PIPE, text=True)
    assert proc.returncode == 0, proc.stderr
    locked, calls, summaries, workers = False, 0, [], []
    for line in proc.stderr.splitlines():
        if line == "lock":
            assert not locked
            locked = True
        elif line == "unlock":
            assert locked
            locked = False
            calls += 1
        else:
            assert not locked and expect, line
            e = json.loads(line)
            assert (e["pass_rows"], e["block"], e["phase"]) == (192, 3, "moe")
            if e["event"] == "cpu_moe":
                summaries.append(e)
                workers.append([])
            else:
                assert e["event"] == "cpu_moe_worker"
                assert e["ts_ms"] == summaries[-1]["ts_ms"]
                workers[-1].append(e)
            assert len(summaries) == calls
    assert calls == 7 and not locked
    if not expect:
        return
    assert len(summaries) == 7
    for i, t in enumerate(summaries[:2]):
        assert (t["offset"], t["rows"], t["cpu_rows"], t["spans"]) == (96*i, 96, 416, 13)
        assert t["span_hist"] == [1, 2, 1, 1, 1, 1, 6]
        assert t["rc"] == 0 and t["callback_ok"] and t["nth"] == nth
        assert t["shared_ms"] >= 0 and t["span_build_ms"] >= 0 and t["routed_ms"] > 0
        assert t["complete"] == (nth <= 12)
        if nth > 12:
            assert not workers[i]
            continue
        for key, count in (("rows", 416), ("spans", 13), ("singles", 1), ("multi_groups8", 54)):
            assert sum(w[key] for w in workers[i]) == count
        assert len(workers[i]) == nth
        for tid, w in enumerate(workers[i]):
            assert w["tid"] == tid and w["offset"] == 96*i
            stages = [w[s + "_ms"] for s in ("gather", "gate_up", "act_quant", "down", "finite")]
            assert min(stages) >= 0 and sum(stages) <= w["span_ms"] + 0.000004
            if w["spans"]:
                assert 0 <= w["first_ms"] <= w["last_ms"] <= t["routed_ms"]
                assert 0 < w["span_ms"] <= w["last_ms"] - w["first_ms"] + 0.000002
            else:
                assert w["first_ms"] == w["last_ms"] == -1 and w["span_ms"] == 0
    shared = summaries[2]
    assert shared["complete"] and shared["rows"] == 48
    assert shared["nth"] == shared["routed_ms"] == shared["cpu_rows"] == shared["spans"] == 0
    assert not any(workers[2:])
    for t, status in zip(summaries[3:], [(1, 0, 0), (-1, 1, 0), (-1, 1, 0), (-1, 1, 1)]):
        assert (t["rc"], t["called"], t["callback_ok"]) == status
        assert not t["complete"] and "routed_ms" not in t


plain, diagnostic = sys.argv[1:]
run(plain, "1", 4, False)
for flag in ("0", "01"):
    run(diagnostic, flag, 4, False)
for team in (1, 12, 13):
    run(diagnostic, "1", team, True)
print("PASS Xe MoE trace: compile/runtime gates, post-unlock, splits, workers, overflow, failures")
