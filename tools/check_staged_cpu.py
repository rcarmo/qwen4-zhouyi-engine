#!/usr/bin/env python3
"""Offline tests for staged trial planning, parser, summaries and failure gates."""
import itertools
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'scripts/staged-cpu.py'
mod = runpy.run_path(str(SCRIPT))
MOCK = r'''#!/usr/bin/env python3
import json,os,sys,time
from pathlib import Path
args=sys.argv[1:]
if os.getenv('MOCK_SLEEP'):
    signal=__import__('signal')
    signal.signal(signal.SIGTERM, lambda a,b: sys.exit(143))
    print('started',flush=True); time.sleep(30)
if os.getenv('MOCK_FAIL') and '--mtp-model' in args: sys.exit(23)
trace=os.getenv('QWEN4_TRACE')
if trace:
    with open(trace,'w') as f:
        f.write(json.dumps({'event':'pass','pass_rows':3,'rc':0})+'\n')
        if os.getenv('QWEN4_SPEC_ECON'):
            f.write(json.dumps({'event':'spec_econ','kind':0,'committed':1,'plain_us_per_token':10.0,'ngram_parked':0,'mtp_parked':1,'mtp_depth':1})+'\n')
for i in range(2):
 print('token_ids: 11 23' if os.getenv('MOCK_DIVERGE') and '--mtp-model' in args else 'token_ids: 11 22')
 print(f'metrics: prompt=5 tokens (cached={4*i}, eval={5-4*i}) prefill=10.000 ms [cpu=9.000 ms] ({500-400*i}.000 tok/s), decoded=2 tokens (post_prefill=1), decode_mean=5.000 ms/token [cpu=4.000 ms] (200.000 tok/s), eos=42')
 print('speculative: target_passes=1 ngram=0/0 (drafts=0) mtp=0/0 (drafts=0) zero_replay=0 tail_replays=0' if 'none' in args else 'speculative: target_passes=1 ngram=0/0 (drafts=0) mtp=0/1 (drafts=1) zero_replay=1 tail_replays=0')
'''


STUDY_MOCK = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
argv = sys.argv[1:]
assert os.getenv('QWEN4_BENCH_IDS_ONLY') == '1'
assert '--cpu-only' in argv and argv[argv.index('--max-tokens')+1] == '64'
trace = os.getenv('QWEN4_TRACE')
plain = argv[argv.index('--spec-type')+1] == 'none'
assert ('--mtp-model' in argv) != plain
econ = bool(os.getenv('QWEN4_SPEC_ECON'))
low = Path(argv[argv.index('--prompt-file')+1]).name == 'f4'
import datetime
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
swap=dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())['pswpout']
header='time\tavailable_kib\tpswpout\tload1\tcpu_some_avg10\tmemory_some_avg10\tio_full_avg10\tdisk_busy_delta_ms'
Path(os.environ['BENCH_GUARD_LOG']).write_text(header+f'\n{stamp}\t32000000\t{swap}\t1.00\t0.00\t0.00\t13.0\t67\n')
if os.getenv('GUARD_ABORT'):
    print('ABORT during leg: load1 7 >= 4')
    sys.exit(12)
assert not (plain and econ)
for i in range(2):
    n = 0 if plain else 16
    a = 0 if plain else 4 if low else 12
    if os.getenv('NO_OFFERS') and low and not econ: n=a=0
    ext = 2 if n else 0
    tps = 100 if plain else (95 if low else 118) if econ else (80 if low else 120)
    ids = list(range(64))
    if i and econ and os.getenv('DIVERGE'): ids[-1] += 1
    print('token_ids:', *ids)
    print(f'metrics: prompt=5 tokens (cached={i*4}, eval={5-i*4}) prefill=10 ms [cpu=9 ms] ({500-400*i} tok/s), decoded=64 tokens (post_prefill=63), decode_mean={1000/tps:.3f} ms/token [cpu=4 ms] ({tps} tok/s), eos=248046')
    print(f'speculative: target_passes={63-a} ngram=0/0 (drafts=0) mtp={a}/{n+ext} (drafts={n}) zero_replay=0 tail_replays=0')
    print(f'draft_split: round={i} ngram={int(not plain)} mtp={int(not plain)} econ={int(econ)} trace={int(bool(trace))} native={a}/{n} ext=0/{ext}')
    if trace:
        with open(trace,'a') as f:
            def emit(tag, **kw): print(json.dumps(dict(event=tag,**kw)),file=f)
            emit('round_begin',round=i)
            emit('pass',pass_rows=5-i*4,rc=0)
            for step in range(1,64-a):
                mtp = bool(n and 5 <= step <= 20)
                emit('pass',pass_rows=1+int(mtp)+(ext if step==5 else 0),rc=0)
                if econ:
                    # Park at 20, due but forced plain at 32. Miss at 33 and 57.
                    left = 0 if step < 20 else 32-step if step <= 32 else 57-step if step < 57 else 105-step
                    emit('spec_econ',kind=2 if mtp else 0,committed=1+int(mtp and step<=4+a),step=step,
                         plain_us_per_token=10,ngram_parked=0,mtp_parked=int(step>=20),mtp_depth=1,
                         depth_before=1,ngram_probe=0,mtp_probe=int(step in (33,57)),mtp_native=int(mtp),
                         mtp_ext=ext if step==5 else 0,ngram_remaining=0,mtp_remaining=left)
            emit('round_end',round=i)
'''


def rejects(f, *args):
    try: f(*args)
    except ValueError: return
    raise AssertionError('accepted invalid fixture: '+f.__name__)


def governor_tests():
    # Synthetic scheduler checks independent of unlogged sample costs.
    legacy = dict(ngram_parked=0, mtp_parked=0, plain_us_per_token=0, mtp_depth=1)
    mod['heldout']['check_econ_fields'](legacy)
    rejects(mod['heldout']['check_econ_fields'], dict(legacy, ngram_remaining=-9))
    for arm, kind in (('ngram',1), ('mtp',2)):
        governor = mod['heldout']['GovernorTrace']()
        previous = (0,0,1)
        for step in range(1,23):
            # Four baseline samples after one zero-duration startup pass,
            # three losses, park for 12 steps, successful probe, stay active.
            active = step in (6,7,8,20)
            event = dict(legacy, step=step, kind=kind if active else 0,
                         mtp_native=int(active and kind==2), committed=1, ngram_probe=0,
                         mtp_probe=0, ngram_remaining=0, mtp_remaining=0)
            if step > 1: event['plain_us_per_token'] = 1.0
            event[arm+'_parked'] = int(8 <= step < 20)
            event[arm+'_remaining'] = 20-step if 8 <= step < 20 else 0
            event[arm+'_probe'] = int(step==20)
            state = (event['ngram_parked'],event['mtp_parked'],1)
            mod['heldout']['check_econ_fields'](event)
            governor.observe(event,previous,state)
            previous = state
        assert governor.remaining == [0,0] and governor.interval == [12,12]


def guard_tests(root):
    path=root/'samples.tsv'
    def snap(second): return dict(timestamp=f'2026-12-30T00:00:0{second}+00:00',vmstat='pswpout 36')
    rows=[snap(i)['timestamp']+'\t4096\t36\t0.2\t0.1\t0.0\t10\t15' for i in range(1,5)]
    guard=mod['check_guard']
    args=(path,3,snap(0),snap(5))
    header=mod['GUARD_HEADER']
    def put(samples): path.write_text('\n'.join([header]+samples)+'\n')
    put(rows); assert guard(*args)==4
    path.write_text('foo\nbar\n'); rejects(guard,*args)
    for invalid in ([],rows[:1],rows[::-1],rows+rows,[rows[0],rows[0]],['bad']):
        put(invalid); rejects(guard,*args)
    for old,new in (('4096','3000'),('36','37'),('0.2','4'),('0.1','3'),('0.0','2'),('10','nan'),('15','850')):
        put([line.replace('\t'+old,'\t'+new) for line in rows]); rejects(guard,*args)
    put(rows); rejects(guard,*args[:3],dict(snap(5),vmstat='pswpout 37'))


def study_tests(root, args, env):
    mock = root/'launcher'
    mock.write_text(STUDY_MOCK)
    for i in (4,5): (root/f'f{i}').write_text(str(i))
    # Tiny stand-ins, not model files. Use the actual pinned declaration.
    sums = root/'SHA256SUMS'
    sums.write_text("""6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1  Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf
71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f  Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf
92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f  Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf
397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89  mtp-Qwen4-35B-A3B-Q8_0.gguf
""")
    (root/'study-build.log').write_text('mock compile')
    receipt=root/'study-build.json'
    source=mod['source_identity']()
    assert all(x in source['sha256'] for x in ('src/engine.c','src/quant.c','scripts/project-env.sh','src/cpu/x86_64/quant_simd.c'))
    receipt.write_text(json.dumps(mod['build_identity'](mock,source)))
    pin=mod['sha'](receipt)
    args = list(args) + ['--economics-study','--build-pin',pin]
    for i, line in enumerate(sums.read_text().splitlines()):
        fake = root/line.split()[1]
        fake.write_text('fixture')
        args[args.index(str(root/f'f{i}'))]=str(fake)
    args[args.index('--cpuset')+1]='0,2'
    args[args.index('--threads')+1]='2'
    args[args.index('--tokens')+1]='64'
    args[args.index('--baseline')-1]='code='+str(root/'f5')
    def run(label, timing=False, bad='', **changes):
        opts = ['--stage','timing','--repetitions','6','--calibration',str(root/'cal')] if timing else ['--stage','diagnostic']
        proc = subprocess.run(args + opts + ['--label',label,'--confirm-isolated'],env=dict(env,**changes),
                              capture_output=True,text=True,timeout=20)
        assert (proc.returncode != 0) == bool(bad) and bad in proc.stderr, proc.stderr
        return root/label
    def read(path, name): return json.loads((path/(name+'.json')).read_text())
    def classify(n, a, length=64): return mod['classification'](dict(mtp_native_offered=n,mtp_native_accepted=a,decoded=length))
    assert classify(0,0)=='no_offers' and classify(15,0)=='too_few_offers' and classify(16,0)=='low'
    assert classify(16,4)=='low' and classify(16,5)=='intermediate' and classify(16,12)=='high'
    assert classify(16,12,63)=='short_or_wrong_limit' and mod['classification']({})=='unknown_split'
    rejects(mod['check_build'],mock,'0'*64,source)
    rejects(mod['check_build'],mock,pin,dict(source,sha256={}))
    mock.write_text(STUDY_MOCK+'\n'); rejects(mod['check_build'],mock,pin,source)
    mock.write_text(STUDY_MOCK)
    original=sums.read_text(); sums.write_text(original[::-1])
    run('changed-declaration',bad='SHA256SUMS')
    sums.write_text(original)
    aborted=run('bad-guard-exit',bad='ABORT during leg',GUARD_ABORT='1')
    assert 'load1 7' in read(aborted,'status')['reason']
    cal=run('cal')
    assert read(cal,'summary')['study']['calibrated'] and not read(cal,'summary')['paired_throughput']
    result=read(cal,'results'); econ=result[2]
    assert len(econ['candidate_reprobes'])==4 and econ['trace_rounds']==2
    for rr in econ['rounds']:
        assert [(x['step'],x['kind'],x['mtp_remaining']) for x in rr['reprobes']]==[(33,0,24),(57,0,48)]
        assert rr['economics_transitions'][0]['event_index']==0 and rr['mtp_native_offered']==16
    log=next(cal.glob('002-*.log')).read_text(); trace=next(cal.glob('002-*.jsonl')).read_text()
    parse=mod['parse']
    for old,new in (('"pass_rows": 5','"pass_rows": 0'),('"rc": 0','"rc": 1'),
                    ('"pass_rows": 5','"pass_rows": 6'),('"pass_rows": 2','"pass_rows": 1')):
        rejects(parse,log,trace.replace(old,new,1))
    for old,new in (('cached=4, eval=1','cached=0, eval=5'), ('eval=1','eval=2'),
                    ('(95 tok/s)','(200 tok/s)'),('target_passes=59','target_passes=60'),
                    ('target_passes=59','target_passes=58'),('100 tok/s','99 tok/s')):
        assert old in log
        rejects(parse,log.replace(old,new,1),trace)
    assert not mod['heldout']['rates_match'](10,200,1)
    # EOS can be the accepted draft itself. No unexplained extra match.
    spec_rr = result[1]['rounds'][0]
    matched = dict(spec_rr, target_passes=60, ids=spec_rr['ids'][:-1]+[248044])
    assert mod['heldout']['validate_round'](matched,0,5)==1
    rejects(mod['heldout']['validate_round'],dict(matched,target_passes=61),0,5)
    rejects(mod['heldout']['validate_round'],dict(matched,ids=spec_rr['ids']),0,5)
    def mutated(step, **changes):
        events = [json.loads(line) for line in trace.splitlines()]
        next(x for x in events if x.get('step') == step).update(changes)
        return '\n'.join(map(json.dumps,events))
    for step, changes in [(1,dict(ngram_remaining=-9)), (1,dict(mtp_remaining=1)),
                          (1,dict(plain_us_per_token=-1)), (1,dict(mtp_depth=2)),
                          (5,dict(mtp_depth=2)), (9,dict(mtp_depth=2)),
                          (5,dict(mtp_parked=1,mtp_remaining=12)), (20,dict(mtp_remaining=0)),
                          (21,dict(mtp_remaining=257)), (21,dict(mtp_remaining=12)),
                          (22,dict(mtp_probe=1,mtp_remaining=24)), (32,dict(mtp_probe=1,mtp_remaining=24)),
                          (33,dict(mtp_parked=0,mtp_remaining=0)), (33,dict(mtp_remaining=12)),
                          (57,dict(mtp_remaining=24))]:
        rejects(parse,log,mutated(step,**changes))
    rejects(parse,log,trace+trace)
    rejects(parse,log,trace.replace('"round": 1','"round": 0'))
    rejects(parse,log,trace.replace('"step": 2,','"step": 1,',1))
    rejects(parse,log,trace.replace('"depth_before": 1','"depth_before": 2',1))
    rejects(parse,log,trace.replace('"mtp_probe": 0','"mtp_probe": 1',1))
    rejects(parse,log,trace.replace('"mtp_ext": 2','"mtp_ext": 0',1))
    rejects(parse,log.replace('ext=0/2','ext=0/3'),trace)
    # Long history suffix, a real depth transition, then reset at warm.
    longer=log.replace('ext=0/2','ext=0/3').replace('mtp=4/18','mtp=4/19')
    events=[json.loads(line) for line in trace.splitlines()]
    for event in events:
        if event.get('mtp_ext'): event['mtp_ext']=3
        if event.get('pass_rows')==4: event['pass_rows']=5
        if 7 <= event.get('step',0) < 11: event['mtp_depth']=2
        if 8 <= event.get('step',0) <= 11: event['depth_before']=2
    changed=parse(longer,'\n'.join(map(json.dumps,events)))
    assert all(r['depth_changes']==2 and r['parks']['mtp']==1 and r['mtp_native_widths']=={'1':16}
               for r in changed['rounds'])
    rejects(parse,log.replace('round=1','round=0'),trace)
    rejects(parse,log+log,trace)
    # A probe in the first step of warm cannot inherit cold's parked state.
    start,end=trace.split('{"event": "round_begin", "round": 1}')
    rejects(parse,log,start+'{"event": "round_begin", "round": 1}'+end.replace('"mtp_probe": 0','"mtp_probe": 1',1))
    run('diverge-study',bad='IDs differ',DIVERGE='1')
    timed=run('balanced',True)
    summary=read(timed,'summary'); pairs=summary['study']['paired_rounds']
    assert len(pairs)==24 and len(summary['paired_throughput'])==24
    assert all(x['consistent'] and x['hits']==x['n']==6 for x in summary['study']['spread'])
    for prompt in ('low','code'):
        warm=[x for x in pairs if x['phase']=='warm' and x['prompt']==prompt]
        assert {tuple(x['order']) for x in warm}==set(itertools.permutations(mod['MODES']))
        for item in warm:
            if prompt=='code': assert item['gain_retained']==.9 and item['econ_over_spec']==118/120
            else: assert item['gain_retained'] is None and item['econ_over_plain']==.95
    rows=read(timed,'results'); cases=read(timed,'manifest')['cases']
    def report(bad): rejects(mod['study_report'],bad,cases,'timing')
    report(rows[:-1]); report([rows[0],*rows[:-1]]); report([rows[1],rows[0],*rows[2:]])
    rejects(mod['summarize'],rows+rows,'base')
    for key,value in [('decode_tps',0),('trace_enabled',1),('ids',[999]),('decoded',63),('mtp_enabled',1)]:
        row=rows[0]['rounds'][0]; prev=row[key]; row[key]=value; report(rows); row[key]=prev
    rows[2]['rounds'][1].update(decode_tps=94,decode_ms_per_token=1000/94)
    rows[4]['rounds'][1].update(decode_tps=100,decode_ms_per_token=10)  # no positive current gain
    spread=mod['study_report'](rows,cases,'timing')['spread']
    assert all(not x['consistent'] and x['hits']==5 for x in spread if x['phase']=='warm')
    aborted=run('drift',True,bad='lost acceptance',NO_OFFERS='1')
    assert read(aborted,'status')['completed_legs']==2
    guard=next(cal.glob('*.guard.tsv')); original=guard.read_text(); guard.write_text('')
    run('changed-guard',True,bad='changed calibration evidence')
    guard.write_text(original)
    fake.write_text('changed')  # same size, new times
    run('weight-metadata',True,bad='calibration mismatch: weights')
    (cal/'results.json').write_text('[]')
    run('changed',True,bad='changed calibration')
    cal.rename(root/'changed-cal')
    zero=run('cal',NO_OFFERS='1'); assert not read(zero,'summary')['study']['calibrated']
    run('denied-zero',True,bad='uncalibrated')
    print('PASS: #3/#8 mock diagnostics, six orders per prompt, cold/warm paired thresholds and negative controls')


def main():
    tmp = os.environ.get('TMPDIR')
    if not tmp: raise RuntimeError('use project-env.sh exec')
    with tempfile.TemporaryDirectory(prefix='staged-mock-', dir=tmp) as d:
        root = Path(d); mock = root/'launcher'; mock.write_text(MOCK); mock.chmod(0o755)
        files=[]
        for i in range(6):
            f=root/f'f{i}'; f.write_text('fixture no weights\n'); files.append(str(f))
        args=[sys.executable, str(SCRIPT), '--binary', 'base='+str(mock), '--prompt', 'low='+files[4],
              '--prompt', 'high='+files[5], '--baseline','base', '--shard',files[0], '--shard',files[1], '--shard',files[2],
              '--mtp',files[3], '--cpuset','0', '--threads','1','--tokens','2','--leg-seconds','5', '--total-seconds','60',
              '--memory-mib','24','--reserve-mib','3','--io-device','/dev/mock','--io-bytes-per-sec','10','--io-iops','10',
              '--launcher',str(mock)]
        env=dict(os.environ,QWEN4_RUN_DIR=str(root))
        plan=subprocess.run(args+['--stage','timing','--label','plan','--plan-only'], env=env, capture_output=True,text=True,check=True)
        info=json.loads(plan.stdout); assert info['legs']==6 and info['smoke_extrapolation_seconds']==128
        assert [x['mode'] for x in info['cases']]==['plain','spec','econ','econ','spec','plain']
        denied=subprocess.run(args+['--stage','timing','--label','denied'],env=env,capture_output=True,text=True)
        assert denied.returncode and not (root/'denied').exists()
        for stage in ['timing','diagnostic']:
            result=subprocess.run(args+['--stage',stage,'--label',stage,'--confirm-isolated'],env=env,capture_output=True,text=True)
            assert result.returncode==0,result.stderr
            rows=json.loads((root/stage/'results.json').read_text()); assert len(rows)==6
            assert all(len(r['rounds'])==2 for r in rows)
            assert not list((root/stage).glob('*.jsonl')) if stage=='timing' else len(list((root/stage).glob('*.jsonl')))==6
            assert all((r['economics_events']==(1 if r['mode']=='econ' and stage=='diagnostic' else 0)) for r in rows)
            summary=json.loads((root/stage/'summary.json').read_text())
            assert len(summary['comparisons'])==6 and all(r['cold_ids_equal_target'] and r['warm_ids_equal_target'] for r in summary['comparisons'])
            assert any(x['kind']=='mtp' and x['rate']==0 for x in summary['calibration'])
            assert all(x['rate'] is None for x in summary['calibration'] if x['kind']=='ngram' and not x['offered'])
            assert json.loads((root/stage/'status.json').read_text())['state']=='complete'
        failed=subprocess.run(args+['--stage','timing','--label','failed','--confirm-isolated'],env=dict(env,MOCK_FAIL='1'),capture_output=True,text=True)
        assert failed.returncode and 'exit 23' in failed.stderr
        state=json.loads((root/'failed/status.json').read_text()); assert state['state']=='aborted' and state['completed_legs']==1 and 'exit 23' in state['reason']
        missing=subprocess.run(args+['--stage','timing','--label','failed','--confirm-isolated'],env=env,capture_output=True,text=True)
        assert missing.returncode
        divergent=subprocess.run(args+['--stage','timing','--label','divergent','--confirm-isolated','--require-greedy-match'],env=dict(env,MOCK_DIVERGE='1'),capture_output=True,text=True)
        assert divergent.returncode and 'greedy cold/warm IDs differ' in divergent.stderr
        assert json.loads((root/'divergent/status.json').read_text())['state']=='aborted'
        # Test TERM forwarding and recorded interruption without model/systemd.
        child=subprocess.Popen(args+['--stage','timing','--label','interrupted','--confirm-isolated'],env=dict(env,MOCK_SLEEP='1'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        for _ in range(100):
            logs=list((root/'interrupted').glob('*.log')) if (root/'interrupted').exists() else []
            if logs and 'started' in logs[0].read_text(): break
            time.sleep(.02)
        else: child.kill(); raise AssertionError('mock launcher did not start')
        child.send_signal(signal.SIGTERM); _, err=child.communicate(timeout=5)
        assert child.returncode and 'interrupted' in err
        assert json.loads((root/'interrupted/status.json').read_text())['state']=='aborted'
        for script in ('cpu-budget-run.sh','pgo-train.sh','build-cpu-variants.sh'):
            subprocess.run(['bash','-n',str(ROOT/'scripts'/script)],check=True)
        invalid=subprocess.run(['bash',str(ROOT/'scripts/cpu-budget-run.sh')],env=env,capture_output=True,text=True)
        assert invalid.returncode
        governor_tests()
        guard_tests(root)
        study_tests(root, args, env)
    # Optional actual preflight logs are user-owned and read-only; never load weights.
    pre=os.getenv('QWEN4_PREFLIGHT_DIR')
    if pre:
        p=Path(pre); parsed=[]
        for mode in ('plain','spec','econ'):
            result=mod['parse']((p/(mode+'.log')).read_text(),(p/(mode+'.jsonl')).read_text())
            assert [len(r['ids']) for r in result['rounds']]==[8,8]
            parsed.append(result)
        assert all([r['ids'] for r in x['rounds']]==[r['ids'] for r in parsed[0]['rounds']] for x in parsed)
        assert parsed[1]['rounds'][0]['mtp_offered'] == 3 and parsed[2]['economics_events'] == 12
        print('PASS: real preflight output/parser compatibility (not a benchmark)')
    print('PASS: staged planner, mock timing/diagnostic, calibration, abort and TERM drain tests (no measured timings)')

if __name__=='__main__': main()
