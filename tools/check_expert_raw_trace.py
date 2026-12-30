#!/usr/bin/env python3
"""Exercise production trace boundaries without weights, devices or inference."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
    for enabled, bypass in ((0, 1), (1, 0), (1, 1)):
        trace = Path(d) / f'{enabled}-{bypass}.jsonl'
        env = dict(os.environ, QWEN4_TRACE=str(trace), QWEN4_EXPERT_RAW_PROFILE=str(enabled),
                   QWEN4_EXPERT_SCAN_BYPASS=str(bypass))
        subprocess.run([sys.argv[1]], env=env, check=True)
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        raw = [e for e in events if e['event'] == 'expert_raw']
        kinds = ['decode', 'prefill', 'verify', 'tree', 'decode', 'decode']
        passes = [e for e in events if e['event'] == 'pass']
        assert len(passes) == len(kinds) and len(raw) == len(kinds) * enabled
        for event, kind, summary in zip(raw, kinds, passes):
            assert event['phase'] == 'pass' and event['block'] == -1
            assert all(event[k] == summary[k] for k in ('pass_rows', 'ts_ms', 'rc'))
            assert event['kind'] == kind and event['rc'] == -1
            assert event['bypass'] == (bypass and kind != 'decode')
            assert event['entry_cap'] == 2 and event['logical_byte_cap'] == 168
            assert not any(event[k] for k in ('hits', 'misses', 'admissions', 'evictions', 'bypasses',
                                              'protected_before', 'protected_after'))
print('PASS: raw-cache trace opt-in, decode/scan classification, bypass and failed-pass cleanup')
