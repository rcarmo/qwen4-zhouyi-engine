#!/usr/bin/env python3
"""Offline only: synthesize both CLI formats. Never start a model or launcher."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'scripts/parity-cpu.py'
m = runpy.run_path(str(SCRIPT))
stage = m['stage']
SECRET = 'SYNTHETIC_PRIVATE_SENTINEL'


def fixture(case, trace, mismatch=False):
    spec = int(case.endswith('-spec'))
    marked = case.startswith('instrumented-')
    lines, events = [], []
    if spec: events.append('engine_main: MTP blk.40 ready (shares_embd=1, shares_output=1, gate_type=Q2_K)')
    def emit(tag, **kw): events.append(json.dumps(dict(event=tag, **kw)))
    for i in range(2):
        n = 62 if not i else 1
        lines.append(f'prompt tokens: 62; generating up to 64 token(s) (ngram={spec}[n=6,m=127,adaptive=1,rank=1], mtp={spec}[max=2])')
        if not marked: lines.append('output: '+SECRET+'\n'+SECRET)
        ids = list(range(10001, 10065))
        if mismatch and spec: ids[10] += 100
        lines.append('token_ids: '+' '.join(map(str, ids)))
        lines.append(f'metrics: prompt=62 tokens (cached={62-n}, eval={n}) prefill=10 ms [cpu=12 ms] ({n*100} tok/s), decoded=64 tokens (post_prefill=63), decode_mean=10 ms/token [cpu=12 ms] (100 tok/s), eos=248046')
        lines.append(f'speculative: target_passes={63-spec} ngram=0/0 (drafts=0) mtp={spec}/{spec} (drafts={spec}) zero_replay=0 tail_replays=0 engram_hits=0/125 npu_dense=0 npu_moe=0 npu_rows=0/0')
        if marked: lines.append(f'draft_split: round={i} ngram={spec} mtp={spec} econ=0 trace={int(trace)} native={spec}/{spec} ext=0/0')
        lines.append('gpu: sparse_jobs=0 gdn_jobs=0')
        if trace:
            if marked: emit('round_begin',round=i)
            for step, w in enumerate([n,1+spec]+[1]*(62-spec)):
                for b in range(40): emit('layer',block=b,pass_rows=w)
                emit('head',block=-1,pass_rows=w,rows=w if step else 1,rc=0)
                emit('pass',block=-1,pass_rows=w,rc=0)
            if marked: emit('round_end',round=i)
    return '\n'.join(lines)+'\n', '\n'.join(events)+('\n' if events else '')


def rejects(fn,*args):
    try: fn(*args)
    except (ValueError, KeyError, RuntimeError, FileNotFoundError): return
    raise AssertionError('accepted invalid parity evidence')


def check_formats():
    for trace in (False,True):
        plan = json.loads(subprocess.check_output([sys.executable,'-B',SCRIPT,'--trace','on' if trace else 'off']))
        assert plan['trace'] == trace and tuple(plan['cases']) == m['CASES'] and plan['tokens'] == 64
        assert plan['leg_seconds'] == 150 and plan['total_seconds'] == 420
        failed = subprocess.run([sys.executable,'-B',SCRIPT,'--trace','on' if trace else 'off','--execute'], capture_output=True)
        assert failed.returncode == 2 and b'aborted' in failed.stderr
    for case in ('base-spec','instrumented-spec'):
        out, err = fixture(case, True)
        events = err.splitlines()
        heads = [j for j,x in enumerate(events) if x.startswith('{') and json.loads(x)['event'] == 'head']
        # Prefill, two-row verification, one-row decode and warm prefill.
        for j in (heads[0], heads[1], heads[2], heads[len(heads)//2]):
            original = json.loads(events[j])
            for field, invalid in [('rc', (None, False, 0.0, 1)),
                                   ('rows', (None, True, 0, float(original['rows']),
                                             1 if original['rows'] != 1 else max(2, original['pass_rows'])))]:
                for value in invalid:
                    event = original.copy()
                    if value is None: del event[field]
                    else: event[field] = value
                    bad = events.copy()
                    bad[j] = json.dumps(event)
                    rejects(m['parse_leg'],case,True,out,'\n'.join(bad))
        for old,new in (('decoded=64','decoded=63'),('mtp=1[max','mtp=0[max'),('cached=61','cached=0'),
                        ('sparse_jobs=0','sparse_jobs=1'),('npu_dense=0','npu_dense=1'),('10011','248320')):
            rejects(m['parse_leg'], case, True, out.replace(old,new,1), err)
        for bad in (err.replace('"rc": 0','"rc": 1',1), err.replace('"block": 39','"block": 0',1),
                    err.replace('"pass_rows": 62','"pass_rows": 1',1), err[:err.rfind('\n',0,-1)], '', err+'ABORT: '+SECRET):
            rejects(m['parse_leg'],case,True,out,bad)
        rejects(m['parse_leg'],case,False,out,err)
        rejects(m['parse_leg'],case,True,out,fixture(case,False)[1])
        rejects(m['parse_leg'],case,True,*fixture('base-spec' if case.startswith('instrumented') else 'instrumented-spec', True))
    ids = {case:[list(range(64)),list(range(64))] for case in m['CASES']}
    ids['base-spec'][1][-1] += 1
    diff = [x for x in m['comparisons'](ids) if not x['equal']]
    assert len(diff) == 4 and all(x['first_mismatch'] == 63 for x in diff)


def check_run(tmp, trace, fault):
    out = tmp/(str(int(trace))+'-'+fault)
    out.mkdir()
    args = argparse.Namespace(trace=trace,base=tmp/'base/engine_main',instrumented=tmp/'instrumented/engine_main',
                              weights=tmp,base_pin=stage['sha'](tmp/'base/engine_main'),build_pin='a'*64)
    if fault == 'pin': args.base_pin = 'b'*64
    # Exercise the actual receipt gate, not a mock check_build. Simulate a
    # checkpoint with unchanged file contents but a different commit ID.
    source = dict(head='b'*40,root=str(tmp),sha256={'scripts/cpu-budget-run.sh':stage['sha'](m['LAUNCHER'])})
    receipt = args.instrumented.parent/'study-build.json'
    (args.instrumented.parent/'study-build.log').write_text('fixture build')
    reviewed = dict(source,head='a'*40) if fault == 'old-receipt' else source
    receipt.write_text(json.dumps(stage['build_identity'](args.instrumented,reviewed)))
    args.build_pin = stage['sha'](receipt)
    def current_source():
        if fault == 'head-drift' and calls: return dict(source,head='c'*40)
        if fault == 'final-head' and len(calls)==4: return dict(source,head='d'*40)
        if fault == 'file-drift' and calls: return dict(source,sha256=dict(source['sha256'],extra='0'*64))
        return source
    now = datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)
    clock = [0]
    calls = []
    def timestamp(): return (now+datetime.timedelta(seconds=clock[0])).isoformat()
    def snapshot():
        swap = 3 if (fault == 'swap' and clock[0] == 2) or (fault == 'between' and len(calls) == 1 and clock[0] == 3) else 2
        r = dict(timestamp=timestamp(),vmstat=f'pswpout {swap}')
        if fault == 'between' and clock[0] == 2: clock[0] += 1
        return r
    def launch(argv,env,stdout,limit,*,stderr,grace):
        assert grace == 0
        case = m['CASES'][len(calls)]
        calls.append(case)
        assert argv[0] == str(m['LAUNCHER']) and Path(argv[1]).parent.name == case.split('-')[0]
        assert argv[2:12] == ['--cpu-only','--temp','0','--seed','817','--prompt-file',str(m['PROMPT']),'--max-tokens','64','--repeat-warm']
        assert argv[12:14] == ['1','--spec-type']
        assert ('--mtp-model' in argv) == case.endswith('-spec') and ('none' in argv) == case.endswith('-plain')
        assert env.get('QWEN4_TRACE') == ('stderr' if trace else None) and 'QWEN4_SPEC_ECON' not in env
        assert env.get('QWEN4_BENCH_IDS_ONLY') == ('1' if case.startswith('instrumented') else None)
        assert env['BENCH_CPUSET'] == '0,2' and env['OMP_NUM_THREADS'] == '2'
        assert 0 < limit == int(env['BENCH_LEG_SECONDS']) <= 150
        assert all('memfd:' in os.readlink('/proc/self/fd/'+str(f.fileno())) for f in (stdout,stderr))
        clock[0] += 1
        guard = Path(env['BENCH_GUARD_LOG'])
        guard.write_text(stage['GUARD_HEADER']+'\n'+timestamp()+'\t32000000\t2\t1\t0\t0\t0\t10\n')
        if fault == 'guard': guard.write_text(stage['GUARD_HEADER']+'\n')
        log, events = fixture(case,trace,fault == 'mismatch')
        stdout.write(log.encode()); stdout.flush()
        stderr.write(events.encode()); stderr.flush()
        clock[0] += 200 if fault == 'late' else 1
        if fault == 'term': raise RuntimeError(SECRET)
        if fault == 'tamper' and len(calls) == 2: (out/'base-plain.guard.tsv').write_text('changed')
        return 124 if fault == 'timeout' else 0
    read_bytes = Path.read_bytes
    original_digest = []
    def replace_after_read(path):
        raw = read_bytes(path)
        if fault == 'replace' and path == out/'base-plain.guard.tsv' and not original_digest:
            # Replace the guard as soon as the validator has its bytes. The
            # different, still well-formed guard must not be certified.
            original_digest.append(hashlib.sha256(raw).hexdigest())
            replacement = path.with_suffix('.replacement')
            replacement.write_bytes(raw.replace(b'32000000', b'31000000'))
            replacement.replace(path)
        return raw
    report = dict(state='aborted',plan=m['plan'](trace))
    with patch.object(Path,'read_bytes',replace_after_read), patch.dict(
                    stage,run_leg=launch,snapshots=snapshot,source_identity=current_source,
                    weight_identity=lambda _:{}), patch.object(m['time'],'monotonic',lambda:clock[0]):
        if fault in ('valid','mismatch'):
            m['run'](args,out,report)
            assert report['state'] == ('equal' if fault == 'valid' else 'mismatch')
            assert len(report['comparisons']) == 16 and tuple(calls) == m['CASES']
            diff = [x for x in report['comparisons'] if not x['equal']]
            assert len(diff) == (0 if fault == 'valid' else 8) and all(x['first_mismatch'] == 10 for x in diff)
        else:
            rejects(m['run'],args,out,report)
            assert report['state'] == 'aborted' and 'comparisons' not in report
            assert len(calls) == (0 if fault in ('pin','old-receipt') else 4 if fault in ('tamper','replace','final-head') else 1)
            if fault == 'replace':
                assert report['step'] == 'audit'
                assert original_digest == [report['guards']['base-plain']['sha256']]
                assert original_digest[0] != stage['sha'](out/'base-plain.guard.tsv')
    evidence = json.dumps(report)+''.join(p.read_text() for p in out.iterdir())
    assert all(p.name.endswith('.guard.tsv') for p in out.iterdir())
    assert not any(token in evidence for token in (SECRET,'token_ids:', '10001 10002','10001, 10002','prompt tokens:','output:'))


def main():
    check_formats()
    with m['capture']('out') as stdout, m['capture']('err') as stderr:
        rc = stage['run_leg']([sys.executable,'-B','-c','import sys;print("a");print("b",file=sys.stderr)'],os.environ,stdout,3,stderr=stderr)
        assert rc == 0 and m['read_capture'](stdout,16) == 'a\n' and m['read_capture'](stderr,16) == 'b\n'
    with m['capture']('out') as stdout, m['capture']('err') as stderr:
        rejects(lambda: stage['run_leg']([sys.executable,'-B','-c','import time; time.sleep(5)'],
                                         os.environ,stdout,0.1,stderr=stderr,grace=0))
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as work, patch.dict(os.environ,QWEN4_CC=sys.executable):
        tmp = Path(work)
        for build in ('base','instrumented'):
            p = tmp/build/'engine_main'; p.parent.mkdir(); p.write_bytes(b'\x7fELF'+build.encode()); p.chmod(0o700)
        for trace in (False,True):
            for fault in ('valid','mismatch','timeout','late','guard','swap','between','term','tamper','replace','pin',
                          'old-receipt','head-drift','file-drift','final-head'):
                check_run(tmp,trace,fault)
    print('PASS: fresh checkpoint receipt accepted, stale receipt, new HEAD and file drift rejected before legs and at audit')
    print('PASS: offline parity plans, four guarded mocks per trace setting, legacy/current, mismatch, privacy and abort controls')


if __name__ == '__main__': main()
