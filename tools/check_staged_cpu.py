#!/usr/bin/env python3
"""Offline tests for staged trial planning, parser, summaries and failure gates."""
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
        f.write(json.dumps({'event':'pass','pass_rows':3})+'\n')
        if os.getenv('QWEN4_SPEC_ECON'):
            f.write(json.dumps({'event':'spec_econ','kind':0,'committed':1,'plain_us_per_token':10.0,'ngram_parked':0,'mtp_parked':1,'mtp_depth':1})+'\n')
for i in range(2):
 print('token_ids: 11 23' if os.getenv('MOCK_DIVERGE') and '--mtp-model' in args else 'token_ids: 11 22')
 print('metrics: prompt=5 tokens (cached=0, eval=5) prefill=10.000 ms [cpu=9.000 ms] (500.000 tok/s), decoded=2 tokens (post_prefill=1), decode_mean=5.000 ms/token [cpu=4.000 ms] (200.000 tok/s), eos=42')
 print('speculative: target_passes=1 ngram=0/0 (drafts=0) mtp=0/0 (drafts=0) zero_replay=0 tail_replays=0' if 'none' in args else 'speculative: target_passes=1 ngram=1/2 (drafts=1) mtp=0/1 (drafts=1) zero_replay=0 tail_replays=1')
'''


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
