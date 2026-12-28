#!/usr/bin/env python3
"""Exercise the service controller against fake commands only; never touches systemd."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]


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
shift # --user
cmd=$1; shift
printf '%s\n' "$cmd $*" >>"$CALLS"
case "$cmd" in
 is-active) [[ $(cat "$STATE") == active ]];;
 show) case "$*" in *MainPID*) echo "$FAKE_PID";; *ControlGroup*) echo /fake/unit;; esac;;
 stop) echo stopped >"$STATE";;
 start) echo active >"$STATE";;
 list-units) [[ ${ACTIVE_UNIT:-0} == 1 ]] && echo qwen4-bench-123.service || true;;
 *) echo unexpected-systemctl >&2; exit 1;;
esac''')
        script('ps', 'if [[ "$*" == *pgid* ]]; then exec /usr/bin/ps "$@"; fi; [[ $(cat "$STATE") == active ]] && printf "%s engine_server\\n" "$FAKE_PID" || true')
        script('ss', ':')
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
        calls.unlink(); env['FAKE_ACTION']='orphan'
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
