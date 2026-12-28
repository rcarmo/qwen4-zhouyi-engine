#!/usr/bin/env python3
"""Mock clean baseline/LTO builds and manifests; does not invoke a compiler."""
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
MAKE=runpy.run_path(str(ROOT/'tools/check_pgo_phases.py'))['MAKE']

def main():
 with tempfile.TemporaryDirectory(prefix='cpu-builds-mock-',dir=os.environ['TMPDIR']) as d:
  root=Path(d); project=root/'project'; project.mkdir(); make=root/'make'; make.write_text(MAKE); make.chmod(0o755)
  log=root/'make.calls'
  env=dict(os.environ,PROJECT_TMP_ROOT=str(project),QWEN4_MAKE=str(make),QWEN4_CC='/usr/bin/true',MOCK_MAKE_LOG=str(log))
  env.pop('BUILD',None); env.pop('QWEN4_RUN_DIR',None)
  done=subprocess.run(['bash',str(ROOT/'scripts/build-cpu-variants.sh')],env=env,capture_output=True,text=True,timeout=25)
  assert not done.returncode,done.stdout+done.stderr
  assert log.read_text().count('-j2')==2 and '-j4' not in log.read_text()
  assert len(list(project.glob('runs/*/*/baseline.sha256')))==1 and len(list(project.glob('runs/*/*/lto.sha256')))==1
 print('PASS: mock clean baseline/LTO manifests and capped parallelism (no real build)')

if __name__=='__main__': main()
