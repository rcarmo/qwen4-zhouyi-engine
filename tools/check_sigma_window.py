#!/usr/bin/env python3
"""Exercise the service controller against fake commands only; never touches systemd."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]


def check_parity(root, scripts, env, run, calls, state):
    # The copied controller has a fixed, inert parity helper next to it. No
    # launcher, weight file or executable under test is ever run by this mock.
    work=root/'runs/parity'; (work/'tmp').mkdir(parents=True)
    env.update(QWEN4_RUN_DIR=str(work), TMPDIR=str(work/'tmp'), READY=str(work/'ready'))
    helper=scripts/'parity-cpu.py'
    helper.write_text('''import os, signal, sys, time
from pathlib import Path

def plan(trace): pass

def inputs(args):
    assert args.base_pin == 'a'*64 and args.build_pin == 'b'*64
    assert args.base.parent.name == 'clean' and args.instrumented.parent.name == 'study'
    assert args.weights.name == 'weights'
    assert Path(os.environ['STATE']).read_text().strip() == 'active'

if __name__ == '__main__':
    assert sys.argv[1:3] == ['--execute','--confirm-isolated'] and len(sys.argv) == 15
    assert Path(os.environ['STATE']).read_text().strip() == 'stopped'
    with open(os.environ['CALLS'],'a') as f: print('parity',sys.argv[4],file=f)
    act=os.environ.get('FAKE_ACTION')
    if act == 'failure': sys.exit(7)
    if act == 'mismatch': sys.exit(3)
    if act == 'term':
        def stop(*args):
            Path(os.environ['READY']).write_text('drained')
            with open(os.environ['CALLS'],'a') as f: print('drained',file=f)
            sys.exit(143)
        signal.signal(signal.SIGTERM,stop)
        Path(os.environ['READY']).write_text('ready')
        time.sleep(20)
    if act == 'orphan':
        if os.fork() == 0:
            os.close(1); os.close(2)
            Path(os.environ['READY']).write_text(str(os.getpid()))
            time.sleep(20); os._exit(0)
        for _ in range(200):
            if Path(os.environ['READY']).exists(): break
            time.sleep(.01)
        else: sys.exit(9)
''')
    def binary(label):
        path=root/'build'/label/'engine_main'; path.parent.mkdir(parents=True)
        header=bytearray(64); header[:7]=b'\x7fELF\x02\x01\x01'; header[16:20]=b'\x03\x00\x3e\x00'
        suffix=b'draft_split: round=' if label == 'study' else b''
        path.write_bytes(header+b'engine_main: MTP blk.40 ready --repeat-warm'+suffix); path.chmod(0o700)
        return path
    clean=binary('clean'); study=binary('study'); weights=root/'weights'; weights.mkdir()
    bad_elf=binary('bad'); bad_elf.write_bytes(b'\x7fELFmock')
    unrelated=binary('unrelated'); shutil.copy('/usr/bin/true', unrelated)
    link=root/'build/link/engine_main'; link.parent.mkdir(); link.symlink_to(clean)
    args=['--confirm-service-window','--max-seconds','8','--','parity','--trace','off',
          '--base',str(clean),'--base-pin','a'*64,'--instrumented',str(study),'--build-pin','b'*64,
          '--weights',str(weights)]
    def changed(index, value): return args[:index]+[value]+args[index+1:]
    def reject(cmd):
        result=run(cmd)
        assert result.returncode == 2 and not calls.exists(), result.stdout+result.stderr
    for bad in (args[:-1], args+['--execute'], args+['--confirm-isolated'],args+['--trace','on'], args+['--align','on'],
                changed(2,'451'),changed(2,'999999999999999999999'),changed(5,'--trace=off'),
                changed(5,'--launcher'),changed(5,'--runner'),changed(5,'--plan-only'),changed(5,'--base'),
                changed(6,'both'),changed(8,'/usr/bin/true'),changed(8,str(link)),changed(8,str(bad_elf)),
                changed(8,str(unrelated)),changed(8,str(study)),changed(10,'abc'),changed(10,'c'*64),changed(14,'d'*64),
                changed(12,str(study)+';false'),changed(16,'$(false)'),changed(16,str(weights)+'/../weights')):
        reject(bad)
    clean.chmod(0o600); reject(args); clean.chmod(0o700)
    stale=work/'parity-trace-off'; stale.mkdir(); reject(args); stale.rmdir()
    for key in ('BUSY','CLIENT','PRIOR_UNIT','LISTENER'):
        env[key]='1'; result=run(args); del env[key]
        events=calls.read_text(); calls.unlink()
        assert 'parity ' not in events
        if key == 'LISTENER':
            assert result.returncode == 97 and 'start ' not in events and 'port' in result.stdout
            state.write_text('active')
        else: assert result.returncode == 10 and 'stop ' not in events
    for action, expected, trace in [('ok',0,'off'),('failure',7,'on'),('mismatch',3,'off')]:
        env['FAKE_ACTION']=action
        result=run(changed(6,trace)); events=calls.read_text(); calls.unlink()
        assert result.returncode == expected and 'restored_pid=' in result.stdout, result.stdout+result.stderr
        assert events.count('parity '+trace)==events.count('stop ')==events.count('start ')==1
        assert state.read_text().strip()=='active'
    env['FAKE_ACTION']='term'
    ready=Path(env['READY'])
    proc=subprocess.Popen(['bash',str(scripts/'sigma-window.sh')]+args,env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        for _ in range(250):
            if ready.exists() and ready.read_text()=='ready': break
            time.sleep(.02)
        else: raise AssertionError('mock parity runner did not start')
        proc.terminate(); output=proc.communicate(timeout=10)[0]
        assert proc.returncode==143 and 'restored_pid=' in output and ready.read_text()=='drained',output
        assert state.read_text().strip()=='active' and calls.read_text().count('start ')==1
    finally:
        if proc.poll() is None: proc.terminate(); proc.wait(timeout=10)
    calls.unlink(); ready.unlink()
    # Inject into the private controller copy only. No production test hooks.
    # Signal *after* the helper starts, in the exact fork-to-$! assignment gap.
    controller=scripts/'sigma-window.sh'
    original=controller.read_text()
    fork='setsid "$@" &\n'
    assert original.count(fork+'child=$!\nmodel_pgid=$child\n') == 1
    try:
        injection='''for _ in {1..250}; do
  [[ -s $READY ]] && break
  sleep .01
done
[[ -s $READY ]] || exit 89
kill -TERM "$$"
'''
        controller.write_text(original.replace(fork,fork+injection))
        result=run(args); events=calls.read_text(); calls.unlink()
        assert result.returncode==143 and 'draining workflow pid=' in result.stdout, result.stdout+result.stderr
        assert ready.read_text()=='drained' and state.read_text().strip()=='active'
        assert events.count('start ')==1 and events.index('drained') < events.index('start ')
        ready.unlink(); env['FAKE_ACTION']='ok'
        # Even a successful mock must not permit restart if the controller
        # exits before it can register ownership. Reap the mock in the test.
        controller.write_text(original.replace(fork,fork+'wait "$!"; exit 89\n'))
        result=run(args); events=calls.read_text(); calls.unlink()
        assert result.returncode==97 and 'uncertain workflow' in result.stdout, result.stdout+result.stderr
        assert 'start ' not in events and state.read_text().strip()=='stopped'
        state.write_text('active')
        # Inject after the last poll, just before wait. A mismatch alone
        # returned 3 above; each final guard must override it, even together.
        wait='wait "$child" || workflow_rc=$?'
        assert original.count(wait)==1
        for action,late,swap in [('ok',True,False),('mismatch',True,False),
                                 ('mismatch',False,True),('mismatch',True,True)]:
            env['FAKE_ACTION']=action
            injection='window_ticks() { echo "$deadline_cs"; }\n' if late else ''
            if swap: injection+='read_swap_out() { echo 101; }\n'
            controller.write_text(original.replace(wait,injection+wait))
            result=run(args); events=calls.read_text(); calls.unlink()
            assert result.returncode==12 and 'workflow_rc=12' in result.stdout,result.stdout+result.stderr
            assert ('wall budget reached after wait' in result.stdout)==late
            assert ('window swap-out grew' in result.stdout)==swap
            assert 'workflow complete' not in result.stdout and events.count('parity off')==events.count('start ')==1
            assert state.read_text().strip()=='active'
    finally:
        controller.write_text(original)
    print('PASS: injected TERM before PID registration, uncertain launch restore block and final guards override mismatch 3')
    for action in ('active-unit','orphan'):
        state.write_text('active'); calls.unlink(missing_ok=True)
        env['FAKE_ACTION']=action; env['ACTIVE_UNIT']=str(int(action=='active-unit'))
        try:
            result=run(args)
            assert result.returncode==97 and 'RESTORE BLOCKED' in result.stdout,result.stdout+result.stderr
            assert state.read_text().strip()=='stopped' and 'start ' not in calls.read_text()
        finally:
            if ready.exists():
                try: os.kill(int(ready.read_text()),signal.SIGKILL)
                except ProcessLookupError: pass
    print('PASS: parity allowlist and preflight, idle/client/port, one-shot failure/mismatch, TERM drain and restore blocks')


def check_qsa(root, env, calls, state):
    # Copy the real helper and parser into a synthetic workspace. Replace pins
    # ONLY here, for a fake ELF, dummy files and a non-dispatching launcher.
    project=root/'tmp/qwen4-zhouyi-engine'; work=project/'runs/test'
    build=project/'build/test'; build.mkdir(parents=True); (work/'tmp').mkdir(parents=True)
    repo=root/'qsa'; scripts=repo/'scripts'; scripts.mkdir(parents=True)
    for name in ('sigma-window.sh','qsa-window.py','parity-cpu.py','staged-cpu.py','heldout-cpu.py'):
        shutil.copy(ROOT/'scripts'/name,scripts/name)
    def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    def substitute(name, key, value):
        path=scripts/name; text=path.read_text()
        assert text.count(key)==1
        path.write_text(text.replace(key,value))
    prompt=repo/'docs/benchmarks/portable-cpu/heldout-low.txt'; prompt.parent.mkdir(parents=True)
    prompt.write_bytes(b'fixture')
    weights=root/'projects/models/Qwen4-35B-A3B-Q2_K-ggml-org'; weights.mkdir(parents=True)
    names=[f'Qwen4-35B-A3B-Q2_K-0000{i}-of-00003.gguf' for i in range(1,4)]+['mtp-Qwen4-35B-A3B-Q8_0.gguf']
    for name in names: (weights/name).write_bytes(name.encode())
    sums=weights/'SHA256SUMS'; sums.write_text(''.join(f'{digest(weights/name)}  {name}\n' for name in names))
    substitute('parity-cpu.py','02bf2000a2a141957ed74c107b6a361b890d22e2261b35e9c7bc39352fbbac7a',digest(prompt))
    substitute('staged-cpu.py','52c4495a47eb2da0fc5f4e12e379a94c714ff22adeba0e7e4c161895ead65c61',digest(sums))
    substitute('staged-cpu.py','def snapshots():','''def snapshots():
    return dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),vmstat='pswpout 100')
def unused_snapshots():''')
    # Keep the working-file digest real, without querying the host checkout.
    (repo/'Makefile').write_text('fixture')
    head=repo/'fixture-head'; head.write_text('a'*40)
    substitute('staged-cpu.py',"head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, timeout=5).strip()",
               "head = (ROOT/'fixture-head').read_text()")
    exe=build/'qsa_replay'; elf=bytearray(64); elf[:7]=b'\x7fELF\x02\x01\x01'; elf[16:20]=b'\x03\0\x3e\0'
    baseline=elf+b'--qsa-replay --confirm-isolated observer ids_equal= serial block=3 pass=1'
    image=baseline+b' --align QWEN4_QSA_ALIGN_64 align=on'
    exe.write_bytes(image); exe.chmod(0o700)
    action=root/'action'; ready=root/'qsa-ready'; out=work/'qsa-observer'
    launcher=scripts/'cpu-budget-run.sh'
    launcher.write_text(r'''#!/usr/bin/python3 -I
import datetime, os, signal, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
assert (root/'state').read_text().strip()=='stopped'
with (root/'calls').open('a') as f: print('qsa leg',file=f)
act=(root/'action').read_text()
matrix=Path(sys.argv[1]).name=='parity_align'
assert 'QWEN4_QSA_ALIGN_64' not in os.environ
assert all('memfd:' in os.readlink(f'/proc/self/fd/{fd}') for fd in (1,2))
if matrix:
    align,mode=sys.argv[6],sys.argv[8]
    assert sys.argv[2:9]==['--cpu-only','--parity-align','--confirm-isolated','--align',align,'--mode',mode]
    assert align in ('off','on') and mode in ('plain','spec')
    assert Path(sys.argv[9]).name=='heldout-low.txt'
    assert [Path(p).name for p in sys.argv[10:]]==NAMES[int(mode=='plain'):]
    with (root/'calls').open('a') as f: print('matrix',align+'-'+mode,file=f)
else:
    aligned=act.startswith('on-')
    assert sys.argv[2:5]==['--cpu-only','--qsa-replay','--confirm-isolated']
    if aligned:
        assert sys.argv[5:7]==['--align','on']
        del sys.argv[5:7]
    assert len(sys.argv)==10
    assert Path(sys.argv[1]).name=='qsa_replay' and Path(sys.argv[5]).name=='heldout-low.txt'
    assert [Path(p).name for p in sys.argv[6:]]==NAMES
assert not {'QWEN4_TRACE','QSA_CONTROLLER_ISOLATED','QWEN4_SPEC_ECON','LD_LIBRARY_PATH'} & os.environ.keys()
for key,value in dict(CPUSET='0,2',LEG_SECONDS='150' if matrix else '240',MEMORY_MIB='24576',RESERVE_MIB='3072',
                      IO_DEVICE='/dev/nvme0n1',IO_BYTES_PER_SEC='160000000',IO_IOPS='3000').items():
    assert os.environ['BENCH_'+key]==value
assert os.environ['QWEN4_X86_SIMD']=='avx-vnni' and os.environ['OMP_NUM_THREADS']=='2'
if act=='on-source': (root/'qsa/Makefile').write_text('changed')
if act=='on-head': (root/'qsa/fixture-head').write_text('c'*40)
if act=='term':
    def stop(*args):
        with (root/'calls').open('a') as f: print('qsa drained',file=f)
        sys.exit(143)
    signal.signal(signal.SIGTERM,stop); (root/'qsa-ready').touch(); time.sleep(20)
if act=='fail': sys.exit(7)
if act=='drift': Path(sys.argv[1]).write_bytes(b'changed')
guard=Path(os.environ['BENCH_GUARD_LOG'])
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
guard.write_text('time\tavailable_kib\tpswpout\tload1\tcpu_some_avg10\tmemory_some_avg10\tio_full_avg10\tdisk_busy_delta_ms\n'+
                 f'{now}\t4000000\t{101 if act=="swap" else 100}\t0\t0\t0\t0\t0\n')
if matrix:
    last=align=='on' and mode=='spec'
    if last and act=='guard-drift': (guard.parent/'off-plain.guard.tsv').write_text('changed')
    if last and act=='head-drift': (root/'qsa/fixture-head').write_text('c'*40)
    if last and act=='source-drift': (root/'qsa/Makefile').write_text('changed')
    if last and act=='binary-drift': Path(sys.argv[1]).write_bytes(b'changed')
    if last and act=='stderr': print('PRIVATE_SENTINEL',file=sys.stderr)
    for r in range(2):
        mixed=int(mode=='spec'); applied=mixed*int(align=='on'); effective=align
        ids=list(range(111111,111175))
        if mode=='spec' and align=='off':
            if act in ('baseline','late-both','repeat','plain-drift','restore-failed'): ids[10]+=100
            if act=='wrong-baseline': ids[11]+=100
            if act=='repeat' and r: ids[63]+=100  # both first differences still at 10
        if last and act=='late-both': ids[63]+=100
        if align=='on' and act=='plain-drift': ids[63]+=100
        if last and r:
            if act=='late': ids[63]+=100
            if act=='short': ids.pop()
            if act=='missing': break
            if act=='wrong-marker': effective='off'
            if act=='no-mixed': mixed=0
            if act=='not-applied': applied=0
            if act=='wrong-round': r=0
        print(f'parity-align round={r} effective={effective} mode={mode} mixed={mixed} applied={applied}')
        print('token_ids:',*ids)
    sys.exit(0)
tag=' align=on' if aligned != (act in ('bad-tag','on-bad-tag')) else ''
print(f'observer ids_equal={int(act!="on-id")} first_id_index=-1 geometry_equal={int(act!="on-geometry")} first_pass_index=-1'+tag)
print('window tree_passes=0 advanced_positions=2')
print(f'batch block=3 pass=1 equal={int(act!="on-batch")} first_index=-1')
for t in range(3):
    bad=(not aligned and t==1) or (t==0 and act=='anchor') or act==f'on-row{t}'
    print(f'serial block=3 pass=1 row={t} equal={int(not bad)} first_index={7 if bad else -1}')
if act=='extra': print('PRIVATE_SENTINEL')
'''.replace('NAMES',repr(names[-1:]+names[:3])))
    launcher.chmod(0o700)
    substitute('qsa-window.py',digest(ROOT/'scripts/cpu-budget-run.sh'),digest(launcher))
    helper=scripts/'qsa-window.py'; controller=scripts/'sigma-window.sh'
    env.update(PROJECT_TMP_ROOT=str(project),QWEN4_RUN_DIR=str(work),QWEN4_BUILD_DIR=str(build),
               TMPDIR=str(work/'tmp'),QSA_CONTROLLER_ISOLATED='yes',QWEN4_TRACE='forbidden',BENCH_CPUSET='9')
    def helper_run(*args): return subprocess.run(['/usr/bin/python3','-I','-B',helper,*args],env=env,capture_output=True,text=True,timeout=5)
    def run(args): return subprocess.run(['bash',controller,*args],env=env,capture_output=True,text=True,timeout=12)
    verified=helper_run('--verify-weights'); assert not verified.returncode,verified.stderr
    args=['--confirm-service-window','--max-seconds','270','--','qsa-replay','--exe-pin',digest(exe),'--weights-pin',verified.stdout.strip()]
    def change(n,v): return args[:n]+[v]+args[n+1:]
    def reject(cmd):
        res=run(cmd); assert res.returncode==2 and not calls.exists(),res.stdout+res.stderr
    env.pop('QWEN4_QSA_ALIGN_64',None)
    pre=helper_run('--preflight',args[6],args[8],'on'); assert not pre.returncode,pre.stderr
    old_source=pre.stdout.strip(); assert len(old_source)==64
    head.write_text('not-a-commit')
    assert helper_run('--preflight',args[6],args[8],'on').returncode
    head.write_text('b'*40)  # Simulated checkpoint; all working files unchanged.
    pre=helper_run('--preflight',args[6],args[8],'on'); assert not pre.returncode,pre.stderr
    source=pre.stdout.strip(); assert len(source)==64 and source!=old_source
    reject(args); reject(args+['--source-pin',old_source]); reject(args+['--source-pin',old_source,'--align','on'])
    args += ['--source-pin',source]
    on=args+['--align','on']; off=args+['--align','off']; onout=work/'qsa-observer-on'
    assert helper_run('--inside-window',args[6],args[8],'on',source).returncode and not onout.exists()
    assert helper_run('--preflight',args[6],args[8],'1').returncode
    for value in ('','0','1','yes'):
        env['QWEN4_QSA_ALIGN_64']=value
        for cmd in (args,off,on): reject(cmd)
        assert helper_run('--preflight',args[6],args[8],'on').returncode
    del env['QWEN4_QSA_ALIGN_64']
    for bad in (args+['--align'],args+['--align=on'],on+['--align','off'],on+['--env','X=1'],
                args[:5]+['--align','on']+args[5:],args+['--arbitrary','on']): reject(bad)
    for value in ('','1','0','ON','true','both','on ','on;false','--align'):
        reject(args+['--align',value])
    exe.write_bytes(baseline)
    assert not helper_run('--preflight',digest(exe),args[8],'off').returncode
    reject(change(6,digest(exe))+['--align','on']); exe.write_bytes(image)
    onout.mkdir(); reject(on); onout.rmdir()
    # No inherited isolation assertion or caller budget overrides are accepted.
    env['PYTHONOPTIMIZE']='1'
    for bad in (args[:-1],args+['--confirm-isolated'],args+['--launcher','/usr/bin/true'],change(2,'271'),
                change(5,'--runner'),change(5,'--weights-pin'),change(7,'--exe-pin'),change(6,'a'*64),change(6,';false'),change(8,'b'*64)):
        reject(bad)
    for path in (prompt,launcher,sums):
        original=path.read_bytes(); path.write_bytes(original+b'x'); reject(args); path.write_bytes(original)
    exe.write_bytes(elf); reject(change(6,digest(exe))); exe.write_bytes(image)
    exe.chmod(0o600); reject(args); exe.chmod(0o700)
    link=project/'build/link'; link.symlink_to(build); env['QWEN4_BUILD_DIR']=str(link); reject(args); env['QWEN4_BUILD_DIR']=str(build)
    out.mkdir(); reject(args); out.rmdir()
    for key in ('BUSY','CLIENT','PRIOR_UNIT','EXTRA_QSA'):
        env[key]='1'; res=run(args); del env[key]
        assert res.returncode==10 and 'stop ' not in calls.read_text(),res.stdout+res.stderr
        calls.unlink()
    # Inject once at each boundary, with no benchmark process or active
    # unit. A dispatch failure may restore only after a fresh clean check.
    action.write_text('ok')
    for fault in ('queued','jobs-error','units-error'):
        for phase,rc in enumerate((10,11,97),1):
            state.write_text('active'); env['BENCH_FAULT']=f'{fault}-{phase}'
            res=run(args); events=calls.read_text(); calls.unlink()
            assert res.returncode==rc, (fault,phase,res.stdout,res.stderr,events)
            assert events.count('stop ')==int(phase>1) and events.count('qsa leg')==int(phase==3)
            assert events.count('start ')==int(phase==2) and ('RESTORE BLOCKED' in res.stdout)==(phase==3)
            if phase==3: shutil.rmtree(out)
    del env['BENCH_FAULT']
    print('PASS: queued benchmark start and failed job/unit queries before stop, dispatch and restoration')
    for act in ('ok','off','bad-tag','on-ok','on-bad-tag','on-row0','on-row1','on-row2','on-id','on-geometry',
                'on-batch','on-source','on-head','fail','anchor','extra','swap','drift','active-unit','remaining-model','start-failed'):
        aligned=act.startswith('on-')
        destination=onout if aligned else out
        action.write_text(act); state.write_text('active')
        env['ACTIVE_UNIT']=str(int(act=='active-unit')); env['REMAIN_QSA']=str(int(act=='remaining-model'))
        env['START_FAILED']=str(int(act=='start-failed'))
        res=run(on if aligned else off if act=='off' else args); events=calls.read_text(); calls.unlink()
        assert events.count('qsa leg')==events.count('stop ')==1, res.stdout+res.stderr
        assert 'PRIVATE_SENTINEL' not in res.stdout+res.stderr
        if act=='start-failed':
            assert res.returncode==98 and 'restored_pid=' not in res.stdout and state.read_text().strip()=='stopped'
        elif act in ('active-unit','remaining-model'):
            assert res.returncode==97 and 'start ' not in events and state.read_text().strip()=='stopped',res.stdout
        else:
            assert events.count('start ')==1 and 'restored_pid=' in res.stdout, res.stdout
            if act in ('ok','on-ok','off'):
                assert not res.returncode,res.stdout
                result=json.loads((destination/'result.json').read_text())
                assert result['align']==('on' if aligned else 'off') and result['source_sha256']==source
                assert result['first_serial_indices']==([-1]*3 if aligned else [-1,7,-1])
                assert result['guard_sha256']==digest(destination/'guard.tsv')
            else: assert res.returncode and not (destination/'result.json').exists(),res.stdout
        if act=='drift': exe.write_bytes(image)
        if act=='on-source': (repo/'Makefile').write_text('fixture')
        if act=='on-head': head.write_text('b'*40)
        shutil.rmtree(destination)
    print('PASS: QSA default/explicit off, aligned on, inherited flags, mode, ID, geometry, batch, serial and source gates')
    state.write_text('active'); env['START_FAILED']='0'; action.write_text('term')
    proc=subprocess.Popen(['bash',controller,*args],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        for _ in range(250):
            if ready.exists(): break
            time.sleep(.02)
        else: raise AssertionError('mock QSA leg did not start')
        proc.terminate(); output=proc.communicate(timeout=10)[0]; events=calls.read_text()
        assert proc.returncode==143 and 'restored_pid=' in output and events.index('qsa drained')<events.index('start '),output
    finally:
        if proc.poll() is None: proc.terminate(); proc.wait(timeout=10)
    calls.unlink(); shutil.rmtree(out)
    # Same locked controller, but a separate private image and exactly four
    # anonymous, ordered legs. No trace/launcher/leg selection by the caller.
    cli=build/'parity_align'; dest=work/'parity-align'
    matrix_image=elf+b'--parity-align --confirm-isolated --mode --align QWEN4_QSA_ALIGN_64 parity-align round= effective= mixed= applied= token_ids:'
    cli.write_bytes(matrix_image); cli.chmod(0o700)
    matrix=args[:2]+['450','--','parity-align','--exe-pin',digest(cli),'--weights-pin',args[8],'--source-pin',source]
    reject(matrix[:-1]+[old_source])
    for bad in (matrix[:-1],matrix+['--align','on'],matrix+['--trace','off'],matrix+['--launcher','true'],
                matrix[:2]+['451']+matrix[3:],matrix[:-1]+['f'*64],matrix[:6]+['b'*64]+matrix[7:],
                matrix[:8]+['0'*64]+matrix[9:],matrix[:-2]+['--runner',source]): reject(bad)
    for value in ('','0','1'):
        env['QWEN4_QSA_ALIGN_64']=value; reject(matrix)
    del env['QWEN4_QSA_ALIGN_64']
    assert helper_run('--matrix-window',matrix[6],args[8],source).returncode and not dest.exists()
    dest.mkdir(); reject(matrix); dest.rmdir()
    env['EXTRA_ALIGN']='1'; res=run(matrix); del env['EXTRA_ALIGN']
    assert res.returncode==10 and 'stop ' not in calls.read_text(),res.stdout; calls.unlink()
    expected=['off-plain','off-spec','on-plain','on-spec']
    # Isolate each gate: 'repeat' preserves first difference 10 in both
    # phases, and 'plain-drift' keeps aligned plain and spec identical.
    verdicts={
        'baseline': ('pass',True,True,True,True),
        'equal': ('inconclusive',True,True,False,True),
        'wrong-baseline': ('inconclusive',True,True,False,True),
        'late-both': ('fail',True,True,True,False),
        'repeat': ('fail',False,True,True,True),
        'plain-drift': ('fail',True,False,True,True),
        'late': ('fail',False,True,False,False),
        'restore-failed': ('pass',True,True,True,True),  # provisional only
    }
    for act in (*verdicts,'wrong-marker','no-mixed','not-applied','wrong-round','short','missing',
                'stderr','source-drift','head-drift','binary-drift','guard-drift','swap','fail'):
        action.write_text(act)
        env['START_FAILED']=str(int(act=='restore-failed'))
        res=run(matrix); events=calls.read_text(); calls.unlink()
        seq=[x.split()[1] for x in events.splitlines() if x.startswith('matrix ')]
        assert seq==(expected[:1] if act in ('fail','swap') else expected),(act,events,res.stdout,res.stderr)
        assert events.count('stop ')==events.count('start ')==1,res.stdout
        assert ('restored_pid=' in res.stdout)==(act!='restore-failed'),res.stdout
        if act=='restore-failed':
            assert res.returncode==98 and 'RESTORE FAILED' in res.stdout and 'pass' not in res.stdout
            state.write_text('active')
        evidence=res.stdout+res.stderr+''.join(p.read_text() for p in dest.iterdir())
        assert all(word not in evidence for word in ('PRIVATE_SENTINEL','token_ids:','111111','111174'))
        result=dest/'result.json'
        if act in verdicts:
            report=json.loads(result.read_text()); diffs=[v for v in report['comparisons'] if not v['equal']]
            assert res.returncode==(98 if act=='restore-failed' else 0 if act=='equal' else 3)
            assert len(report['comparisons'])==16 and report['state']==('equal' if act=='equal' else 'mismatch')
            verdict,stable,plain,baseline,aligned=verdicts[act]
            assert report['acceptance']==dict(provisional_verdict=verdict,repeats_stable=stable,
                plain_unchanged=plain,baseline_reproduced=baseline,aligned_equal=aligned),act
            if act in ('equal','late','baseline','wrong-baseline'):
                assert len(diffs)=={'equal':0,'late':4,'baseline':6,'wrong-baseline':6}[act]
                assert all(x['first_mismatch']==(63 if act=='late' else 11 if act=='wrong-baseline' else 10) for x in diffs)
            assert report['source_sha256']==source and report['exe_sha256']==digest(cli)
            for case in expected: assert report['guards'][case]['sha256']==digest(dest/(case+'.guard.tsv'))
        else: assert res.returncode and not result.exists(),(act,res.stdout)
        if act=='source-drift': (repo/'Makefile').write_text('fixture')
        if act=='head-drift': head.write_text('b'*40)
        if act=='binary-drift': cli.write_bytes(matrix_image)
        shutil.rmtree(dest)
    print('PASS: observer and matrix at simulated checkpoint, stale source pin and post-dispatch HEAD drift rejected')
    print('PASS: provisional alignment verdict, absent/wrong baseline, late mismatch, repeat and plain drift, failed restoration')
    print('PASS: parity-align pins, isolation, four anonymous legs, 16 comparisons, late drift, mode/mixed gates, privacy and final audit')
    (weights/names[2]).write_bytes(b'wrong'); reject(args); assert helper_run('--verify-weights').returncode
    print('PASS: QSA pins, strict budget/argv, idle/sole-server, malformed guard/output, input drift, TERM and blocked restoration')


def main():
    with tempfile.TemporaryDirectory(prefix='window-mock-',dir=os.environ['TMPDIR']) as d:
        root=Path(d); fake=root/'bin'; fake.mkdir(); (root/'runs').mkdir(); scripts=root/'scripts'; scripts.mkdir()
        controller=scripts/'sigma-window.sh'; shutil.copy(ROOT/'scripts/sigma-window.sh',controller)
        runner=scripts/'staged-cpu.py'; runner.write_text('''import os,signal,subprocess,sys,time
act=os.environ.get("FAKE_ACTION", "ok")
if act in ("slow", "swap"):
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if act == "swap":
        with open(os.environ["SWAP"], "w") as f: f.write("101\\n")
    time.sleep(20)
if act == "orphan":
    code="import os,signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); open(os.environ[\\"READY\\"],\\"w\\").write(str(os.getpid())); time.sleep(30)"
    p=subprocess.Popen([sys.executable,"-c",code],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for _ in range(200):
        if os.path.exists(os.environ["READY"]): break
        time.sleep(.01)
    else: sys.exit(9)
''')
        launcher=scripts/'cpu-budget-run.sh'; launcher.write_text('#!/bin/sh\nexit 1\n'); launcher.chmod(0o755)
        engine=root/'engine_main'; engine.write_bytes(b'\x7fELFmock'); engine.chmod(0o755)
        pgo=scripts/'pgo-train.sh'; pgo.write_text('#!/usr/bin/env bash\n[[ $1 == train && $3 == *train-bundle && $4 == --confirm-isolated ]]\n'); pgo.chmod(0o755)
        bundle=root/'runs/train-bundle'; bundle.mkdir(); (bundle/'prepared').touch(); (bundle/'build-path').write_text(str(root)+'\n')
        state=root/'state'; state.write_text('active'); calls=root/'calls'
        swap=root/'swap'; swap.write_text('100\n')
        def script(name, body):
            p=fake/name; p.write_text('#!/usr/bin/env bash\nset -eu\n'+body+'\n'); p.chmod(0o755)
        script('systemctl', r'''
[[ $1 == --user ]]; shift
cmd=$1; shift
printf '%s\n' "$cmd $*" >>"$CALLS"
if [[ $cmd == list-jobs || $cmd == list-units ]]; then
    [[ $1 == 'qwen4-bench-*.service' ]]
    n=$(grep -c "^$cmd " "$CALLS")
    if [[ ${BENCH_FAULT:-} == "${cmd#list-}-error-$n" ]]; then exit 1; fi
fi
case "$cmd" in
 list-jobs) if [[ ${BENCH_FAULT:-} == "queued-$n" ]]; then echo '23 qwen4-bench-123.service start waiting'; fi;;
 is-active) [[ $(cat "$STATE") == active ]];;
 show) case "$*" in *MainPID*) echo "$FAKE_PID";; *ControlGroup*) echo /fake/unit;; esac;;
 stop) echo stopped >"$STATE";;
 start) [[ ${START_FAILED:-0} == 0 ]] || exit 1; echo active >"$STATE";;
 list-units) if [[ ${PRIOR_UNIT:-0} == 1 ]] || { [[ ${ACTIVE_UNIT:-0} == 1 ]] && grep -Eq '^(parity |qsa leg)' "$CALLS"; }; then echo qwen4-bench-123.service; fi;;
 *) echo unexpected-systemctl >&2; exit 1;;
esac''')
        script('ps', r'''if [[ "$*" == *pgid* ]]; then exec /usr/bin/ps "$@"; fi
if [[ $(cat "$STATE") == active ]]; then printf "%s engine_server\n" "$FAKE_PID"; fi
if [[ ${EXTRA_ALIGN:-0} == 1 ]]; then echo '124 parity_align'; fi
if [[ ${EXTRA_QSA:-0} == 1 ]] || { [[ ${REMAIN_QSA:-0} == 1 ]] && grep -q '^qsa leg' "$CALLS"; }; then echo '123 qsa_replay'; fi''')
        script('ss', '''if [[ $1 == -Htn && ${CLIENT:-0} == 1 ]]; then echo connected;
elif [[ $1 == -Hltn && ${LISTENER:-0} == 1 ]]; then echo occupied; fi''')
        script('cut', 'if [[ "${*: -1}" == /proc/loadavg ]]; then echo "0 0 0"; else exec /usr/bin/cut "$@"; fi')
        script('awk', 'if [[ "${*: -1}" == /proc/pressure/* && "$*" == *some* ]]; then echo 0; elif [[ "${*: -1}" == /proc/vmstat && "$*" == *found* ]]; then cat "$SWAP"; else exec /usr/bin/awk "$@"; fi')
        script('grep', 'if [[ "${*: -1}" == /proc/*/cgroup ]]; then exit 0; fi; exec /usr/bin/grep "$@"')
        script('curl', r'''case "$*" in *health*) echo '{"status":"ok","mtp_ready":true}';; *slots*) [[ ${BUSY:-0} != 1 ]] && echo '[{"is_processing":false}]' || echo '[{"is_processing":true}]';; esac''')
        env=dict(os.environ,PATH=str(fake)+':/usr/bin:/bin',STATE=str(state),CALLS=str(calls),FAKE_PID=str(os.getpid()),QWEN4_RUN_DIR=str(root),PROJECT_TMP_ROOT=str(root),READY=str(root/'ready'),SWAP=str(swap))
        def run(cmd): return subprocess.run(['bash',str(controller)]+cmd,env=env,capture_output=True,text=True,timeout=15)
        base=['--confirm-service-window','--max-seconds','5','--','timing','--binary','base='+str(engine)]
        for badargs in (['--max-seconds','3','--','true'], ['--confirm-service-window','--max-seconds','3','--','/usr/bin/true'],base+['--launcher','/bin/sh'],base+['--binary=base=/bin/sh']):
            bad=run(badargs); assert bad.returncode and not calls.exists(), bad.stdout+bad.stderr
        trained=run(['--confirm-service-window','--max-seconds','5','--','train','--bundle',str(bundle),'s1','s2','s3','p1','p2'])
        assert trained.returncode==0,trained.stdout+trained.stderr
        assert state.read_text().strip()=='active'
        calls.unlink()
        ok=run(base); assert ok.returncode==0,ok.stdout+ok.stderr
        assert state.read_text().strip()=='active'
        events=calls.read_text(); assert 'stop qwen4-cix-sigma-lan.service' in events and 'start qwen4-cix-sigma-lan.service' in events
        calls.unlink(); env['BUSY']='1'
        busy=run(base); assert busy.returncode and 'ABORT' in busy.stdout and 'stop ' not in calls.read_text()
        env.pop('BUSY'); calls.unlink(); env['FAKE_ACTION']='slow'
        timed=run(['--confirm-service-window','--max-seconds','1','--','timing','--binary','base='+str(engine)])
        assert timed.returncode and 'wall budget' in timed.stdout and 'restored_pid=' in timed.stdout, timed.stdout+timed.stderr
        assert state.read_text().strip()=='active'
        calls.unlink(); env['FAKE_ACTION']='swap'
        swapped=run(base)
        assert swapped.returncode==12 and 'window swap-out grew' in swapped.stdout and 'restored_pid=' in swapped.stdout, swapped.stdout+swapped.stderr
        assert state.read_text().strip()=='active'
        calls.unlink(); env.pop('FAKE_ACTION'); swap.write_text('100\n')
        check_qsa(root, env.copy(), calls, state)
        parity_env=env.copy()
        def parity_run(cmd):
            return subprocess.run(['bash',str(controller)]+cmd,env=parity_env,capture_output=True,text=True,timeout=15)
        check_parity(root, scripts, parity_env, parity_run, calls, state)
        state.write_text('active'); calls.unlink(); env['FAKE_ACTION']='orphan'
        try:
            blocked=run(base)
            assert blocked.returncode==97 and 'workflow process group has live children' in blocked.stdout, blocked.stdout+blocked.stderr
            assert state.read_text().strip()=='stopped' and 'start qwen4-cix-sigma-lan.service' not in calls.read_text()
        finally:
            if (root/'ready').exists():
                try: os.kill(int((root/'ready').read_text()),signal.SIGKILL)
                except ProcessLookupError: pass
    print('PASS: mock model-only restriction, timeout/signal, whole-window swap-out guard, orphan-child restore block and service restoration')

if __name__=='__main__': main()
