#!/usr/bin/env python3
"""Mock-only orchestration and parser tests; no model or accelerator access."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/heldout-cpu.py'
MOCK = '''#!/usr/bin/env python3
import json, os
from pathlib import Path
trace = Path(os.environ['QWEN4_TRACE'])
with trace.open('w') as f:
    f.write(json.dumps(dict(event='pass', pass_rows=3, rc=0))+'\\n')
    if os.getenv('QWEN4_SPEC_ECON'):
        f.write(json.dumps(dict(event='spec_econ', kind=0, committed=1, plain_us_per_token=10.0,
                ngram_parked=0, mtp_parked=1, mtp_depth=1))+'\\n')
        f.write(json.dumps(dict(event='spec_econ', kind=2, committed=2, plain_us_per_token=10.0,
                ngram_parked=0, mtp_parked=0, mtp_depth=1))+'\\n')
for i in range(2):
    print('token_ids: 11 22')
    print(f'metrics: prompt=5 tokens (cached={4*i}, eval={5-4*i}) prefill=10.000 ms [cpu=9.000 ms] ({500-400*i}.000 tok/s), decoded=2 tokens (post_prefill=1), decode_mean=5.000 ms/token [cpu=4.000 ms] (200.000 tok/s), eos=42')
    if 'none' in __import__('sys').argv:
        print('speculative: target_passes=1 ngram=0/0 (drafts=0) mtp=0/0 (drafts=0) zero_replay=0 tail_replays=0')
    else:
        print('speculative: target_passes=1 ngram=0/0 (drafts=0) mtp=0/1 (drafts=1) zero_replay=1 tail_replays=0')
'''


def main():
    if not os.getenv('TMPDIR') or not os.getenv('QWEN4_RUN_DIR'):
        raise RuntimeError('use project-env.sh exec')
    with tempfile.TemporaryDirectory(prefix='heldout-mock-', dir=os.environ['TMPDIR']) as d:
        root = Path(d)
        mock = root / 'engine_mock'
        mock.write_text(MOCK)
        mock.chmod(0o755)
        files = []
        for i in range(6):
            f = root / str(i)
            f.write_text('mock fixture, no model weights\n')
            files.append(str(f))
        args = [sys.executable, str(SCRIPT), '--binary', 'mock='+str(mock),
                '--shard', files[0], '--shard', files[1], '--shard', files[2],
                '--mtp', files[3], '--low', files[4], '--code', files[5],
                '--cpuset', '0', '--threads', '1', '--tokens', '2', '--repetitions', '1']
        env = dict(os.environ, QWEN4_RUN_DIR=str(root))
        denied = subprocess.run(args + ['--label', 'denied'], env=env, capture_output=True, text=True)
        assert denied.returncode != 0 and not (root / 'denied').exists()
        done = subprocess.run(args + ['--confirm-isolated', '--label', 'mock'], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        rows = json.loads((root / 'mock/results.json').read_text())
        assert len(rows) == 12
        for row in rows:
            assert len(row['rounds']) == 2 and row['rounds'][0]['ids'] == [11, 22]
            assert row['pass_rows'] == {'3': 1}
            assert row['economics_events'] == (2 if row['mode'] == 'econ' else 0)
            # No proof of a reprobe across legacy traces without round boundaries.
            assert row['trace_rounds'] == 0 and not row['candidate_reprobes']
        comparisons = json.loads((root / 'mock/comparisons.json').read_text())
        assert len(comparisons) == 12 and all(c['cold_equal'] and c['warm_equal'] for c in comparisons)
        collision = subprocess.run(args + ['--confirm-isolated', '--label', 'mock'], env=env, capture_output=True, text=True)
        assert collision.returncode != 0
        mock.write_text(MOCK.replace('decoded=2 tokens', 'decoded=3 tokens'))
        bad = subprocess.run(args + ['--confirm-isolated', '--label', 'bad'], env=env, capture_output=True, text=True)
        assert bad.returncode != 0 and 'token count mismatch' in bad.stderr
    print('PASS: held-out orchestration, cold/warm parser, trace and failure controls (mock only; timings are not measurements)')


if __name__ == '__main__': main()
