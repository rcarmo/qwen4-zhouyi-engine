#!/usr/bin/env python3
"""Mock phased PGO; no compiler, model, systemd or service operations."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/pgo-train.sh'
MAKE=r'''#!/usr/bin/env bash
set -eu
printf '%s\n' "$*" >>"$MOCK_MAKE_LOG"
build=; lto=0; pgo=off; profile=; action=
for a in "$@"; do case $a in BUILD=*) build=${a#BUILD=};; LTO=1) lto=1;; PGO=*) pgo=${a#PGO=};; PGO_DIR=*) profile=${a#PGO_DIR=};; print-build-dir|clean|all) action=$a;; esac; done
[[ $lto == 1 ]] && build+=-lto
[[ $pgo != off ]] && build+=-pgo
case $action in
 print-build-dir) echo "$build"; exit;;
 clean) [[ $build == "$PROJECT_TMP_ROOT"/* ]] || exit 3; rm -rf "$build"; exit;;
esac
mkdir -p "$build"
printf '#!/usr/bin/env bash\nset -e\nmkdir -p %q\nprintf mock >%q\necho mock-inference\n# %s\n' "$profile" "$profile/fake.gcda" "$pgo" >"$build/engine_main"
chmod +x "$build/engine_main"
'''


def main():
 with tempfile.TemporaryDirectory(prefix='pgo-mock-',dir=os.environ['TMPDIR']) as d:
  root=Path(d); project=root/'project'; project.mkdir(); make=root/'make'; make.write_text(MAKE); make.chmod(0o755)
  launcher=root/'launcher'; launcher.write_text('#!/usr/bin/env bash\nexec "$@"\n'); launcher.chmod(0o755)
  slow=root/'slow'; slow.write_text('#!/usr/bin/env python3\nimport os,signal,sys,time\nsignal.signal(signal.SIGTERM,lambda *_:sys.exit(143))\nopen(os.environ["READY"],"w").write(str(os.getpid()))\ntime.sleep(30)\n'); slow.chmod(0o755)
  log=root/'make.calls'; files=[]
  for i in range(5):
   f=root/f'input{i}'; f.write_text('mock only\n'); files.append(str(f))
  env=dict(os.environ,PROJECT_TMP_ROOT=str(project),QWEN4_MAKE=str(make),QWEN4_CC='/usr/bin/true',MOCK_MAKE_LOG=str(log),
           PGO_LAUNCHER=str(launcher),BENCH_LEG_SECONDS='5',BENCH_TRAIN_TOTAL_SECONDS='10',BENCH_MEMORY_MIB='24',BENCH_RESERVE_MIB='3',
           BENCH_IO_DEVICE='/dev/mock',BENCH_IO_BYTES_PER_SEC='10',BENCH_IO_IOPS='10',BENCH_CPUSET='0',OMP_NUM_THREADS='1',PGO_TOKENS='2',READY=str(root/'ready'))
  env.pop('BUILD',None); env.pop('QWEN4_RUN_DIR',None)
  def run(*args, **kw): return subprocess.run(['bash',str(SCRIPT),*args],env=env,capture_output=True,text=True,timeout=25,**kw)
  denied=run('prepare','--id','../unsafe'); assert denied.returncode
  prepared=run('prepare','--id','one'); assert not prepared.returncode, prepared.stdout+prepared.stderr
  bundle=next(project.glob('runs/pgo-one-*/*pgo-one')); assert (bundle/'prepared').exists()
  engine=Path((bundle/'build-path').read_text().strip())/'engine_main'; assert engine.is_file()
  assert '-j2' in log.read_text() and '-j4' not in log.read_text()
  before=log.read_text(); assert run('use','--bundle',str(bundle)).returncode
  assert run('train','--bundle',str(bundle),*files).returncode
  trained=run('train','--bundle',str(bundle),'--confirm-isolated',*files)
  assert not trained.returncode, trained.stdout+trained.stderr
  assert log.read_text()==before, 'training must not invoke make or compiler'
  assert (bundle/'trained').exists() and (bundle/'profile/fake.gcda').exists()
  assert run('train','--bundle',str(bundle),'--confirm-isolated',*files).returncode
  profile=bundle/'profile/fake.gcda'; orig=profile.read_bytes(); profile.write_bytes(b'tampered')
  mismatch=run('use','--bundle',str(bundle)); assert mismatch.returncode and 'profile contents changed' in mismatch.stderr
  profile.write_bytes(orig)
  used=run('use','--bundle',str(bundle)); assert not used.returncode,used.stdout+used.stderr
  assert (bundle/'used').exists() and engine.is_file() and (bundle/'profile-use.sha256').exists()
  assert log.read_text().count('-j2')==2 and '-j4' not in log.read_text()
  assert run('use','--bundle',str(bundle)).returncode
  prepared2=run('prepare','--id','two'); assert not prepared2.returncode,prepared2.stderr
  bundle2=next(project.glob('runs/pgo-two-*/*pgo-two')); env['PGO_LAUNCHER']=str(slow)
  proc=subprocess.Popen(['bash',str(SCRIPT),'train','--bundle',str(bundle2),'--confirm-isolated',*files],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
  for _ in range(200):
   if (root/'ready').exists(): break
   time.sleep(.02)
  else: proc.kill(); raise AssertionError('slow launcher did not start')
  proc.send_signal(signal.SIGTERM); stdout,stderr=proc.communicate(timeout=8)
  assert proc.returncode and (bundle2/'train.status').read_text().startswith('aborted') and not (bundle2/'trained').exists(),stdout+stderr
  assert run('train','--bundle',str(bundle2),'--confirm-isolated',*files).returncode
 print('PASS: phased PGO mock prepare/train/use, stable paths, profile tamper, no build in train and signal abort')

if __name__=='__main__': main()
